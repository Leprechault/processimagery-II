# -*- coding: utf-8 -*-
"""
Tutorial 08 - Processamento de Imagens e Big Data (Cáceres - MT)
Docente: Prof. Alexandre dos Santos | IFMT Campus Cáceres

A cena Sentinel-2 de 4.096 x 3.072 pixels (40,96 km x 30,72 km) é tratada como
um "grande dado": nunca é carregada inteira na memória. Conceitos praticados:
  - volume dos dados de vários sensores (Sentinel-2, Landsat, Sentinel-1, NISAR, drone);
  - divisão em blocos (tiling) e processamento bloco a bloco;
  - paralelismo de dados (mesma tarefa em vários núcleos - joblib);
  - escrita fora da memória (out-of-core) com numpy.memmap;
  - cubo temporal: 12 meses de NDVI processados de forma vetorizada;
  - armazenamento colunar (Parquet) das estatísticas por bloco.
Requer o modelo salvo pelo tutorial 04 (resultados/rf_pixel.joblib).
"""
import glob
import os
import time
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import joblib
from joblib import Parallel, delayed
import matplotlib.pyplot as plt

from pdi2_utils import (listar_tiles, carregar_tile, carregar_s2, linha_coluna, atributos_pixel,
                        atributos_pixel_ms, mostrar_classes, legenda_figura, salvar, ler_raster,
                        FONTE, RESULTADOS, TAM, PIXEL_M, NCLASSES, CLASSES)

# 1. Volume dos dados da disciplina ---------------------------------------------
vol = []
for pasta in ["s2_blocos", "mapbiomas_blocos", "landsat", "sentinel1", "nisar", "s2_ndvi_mensal", "s2_teca_serie",
              "drone_pastagem_ifmt", "drone_parcelas"]:
    arqs = [a for a in glob.glob(os.path.join(FONTE, pasta, "*")) if a.endswith((".tif", ".jpg", ".png"))]
    disco = sum(os.path.getsize(a) for a in arqs) / 1e6
    bruto = 0
    for a in arqs:
        if a.endswith(".tif"):
            m, _ = ler_raster(a)
            bruto += m.nbytes / 1e6
    vol.append((pasta, len(arqs), round(disco, 1), round(bruto, 1)))
vol = pd.DataFrame(vol, columns=["pasta", "arquivos", "MB em disco", "MB na memória (rasters)"])
print(vol.to_string(index=False))

# 2. Classificação bloco a bloco em paralelo --------------------------------------
pacote = joblib.load(os.path.join(RESULTADOS, "rf_pixel.joblib"))
modelo = pacote["modelo"]
modelo.set_params(n_jobs=1)      # o paralelismo será entre blocos, não dentro do modelo
ms = pacote.get("multiespectral", False)
tiles = listar_tiles()
nl = max(linha_coluna(n)[0] for n in tiles) + 1
nc = max(linha_coluna(n)[1] for n in tiles) + 1


def processar(nome):
    """Tarefa independente por bloco: ler, extrair atributos, classificar, resumir."""
    rgb, _, _ = carregar_tile(nome)
    A, _ = atributos_pixel_ms(rgb, carregar_s2(nome)) if ms else atributos_pixel(rgb)
    pred = modelo.predict(A.reshape(-1, A.shape[-1])).reshape(TAM, TAM).astype(np.uint8)
    cont = np.bincount(pred.ravel(), minlength=NCLASSES + 1)[1:]
    return nome, pred, cont


tempos = {}
for nj in [1, 2, 4, 8]:
    t0 = time.time()
    Parallel(n_jobs=nj, backend="loky")(delayed(processar)(n) for n in tiles[:16])
    tempos[nj] = time.time() - t0
    print(f"  {nj} núcleo(s): {tempos[nj]:.1f} s para 16 blocos | aceleração = {tempos[1] / tempos[nj]:.2f}x")

caminho = os.path.join(RESULTADOS, "mosaico_classificado.u8")
mm = np.memmap(caminho, dtype=np.uint8, mode="w+", shape=(nl * TAM, nc * TAM))
t0 = time.time()
linhas = []
for nome, pred, cont in Parallel(n_jobs=8, backend="loky", return_as="generator")(
        delayed(processar)(n) for n in tiles):
    r, c = linha_coluna(nome)
    mm[r * TAM:(r + 1) * TAM, c * TAM:(c + 1) * TAM] = pred
    linhas.append({"bloco": nome, "linha": r, "coluna": c,
                   **{f"ha_classe_{k}": cont[k - 1] * PIXEL_M ** 2 / 1e4 for k in CLASSES}})
mm.flush()
dt = time.time() - t0
mb = nl * TAM * nc * TAM * 6 * 2 / 1e6        # 6 bandas Sentinel-2 de 16 bits
print(f"Cena completa: {len(tiles)} blocos, {mb:.1f} MB de bandas Sentinel-2 em {dt:.1f} s -> vazão = {mb / dt:.2f} MB/s")
tab = pd.DataFrame(linhas).sort_values("bloco")
tab.to_parquet(os.path.join(RESULTADOS, "estatisticas_blocos.parquet"), index=False)
print("Estatísticas salvas em Parquet:", tab.shape)
janela = np.memmap(caminho, dtype=np.uint8, mode="r", shape=(nl * TAM, nc * TAM))[1000:1500, 2000:2600]
print("Janela lida do disco sem abrir a cena inteira:", janela.shape)

# 3. Cubo temporal de NDVI (12 meses de 2024) -------------------------------------
cubo, _ = ler_raster(os.path.join(FONTE, "s2_ndvi_mensal", "s2_ndvi_mensal_2024.tif"))
cubo = np.where(cubo == 0, np.nan, cubo / 10000.0)
t0 = time.time()
amplitude = np.nanmax(cubo, 0) - np.nanmin(cubo, 0)
mes_max = np.nanargmax(np.nan_to_num(cubo, nan=-9), 0) + 1
media_mensal = np.nanmean(cubo.reshape(12, -1), axis=1)
print(f"Cubo NDVI: {cubo.shape} ({cubo.nbytes / 1e6:.1f} MB) processado em {time.time() - t0:.2f} s")
print("NDVI médio da área por mês:", np.round(media_mensal, 3))

fig = plt.figure(figsize=(16, 9))
gs = fig.add_gridspec(2, 3)
ax = fig.add_subplot(gs[0, 0])
nj = list(tempos)
ax.bar([str(n) for n in nj], [tempos[n] for n in nj], color="#4a6a8a")
for i, n in enumerate(nj):
    ax.text(i, tempos[n], f"{tempos[1] / tempos[n]:.1f}x", ha="center", va="bottom")
ax.set_xlabel("Número de núcleos"); ax.set_ylabel("Tempo para 16 blocos (s)")
ax.set_title("(a) Paralelismo de dados")
ax = fig.add_subplot(gs[0, 1:])
mostrar_classes(ax, np.asarray(np.memmap(caminho, dtype=np.uint8, mode="r", shape=(nl * TAM, nc * TAM)))[::4, ::4],
                "(b) Cena classificada bloco a bloco (Random Forest, captura + Sentinel-2)")
ax = fig.add_subplot(gs[1, 0])
ax.plot(range(1, 13), media_mensal, "o-", color="#2f6b3f")
ax.set_xticks(range(1, 13)); ax.set_xlabel("Mês de 2024"); ax.set_ylabel("NDVI médio")
ax.set_title("(c) NDVI médio mensal da área"); ax.grid(alpha=0.3)
ax = fig.add_subplot(gs[1, 1])
im = ax.imshow(amplitude, cmap="viridis", vmin=0, vmax=0.6); ax.axis("off")
ax.set_title("(d) Amplitude anual do NDVI"); fig.colorbar(im, ax=ax, fraction=0.035)
ax = fig.add_subplot(gs[1, 2])
im = ax.imshow(mes_max, cmap="twilight", vmin=1, vmax=12); ax.axis("off")
ax.set_title("(e) Mês do NDVI máximo"); fig.colorbar(im, ax=ax, fraction=0.035)
fig.tight_layout()
from pdi2_utils import legenda_classes
legenda_classes(fig.axes[1], loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=10, frameon=False)
salvar(fig, "fig08_big_data.png")

# 4. Série temporal densa: talhões de teca, 67 datas do Sentinel-2 (2016-2019) -----
serie, _ = ler_raster(os.path.join(FONTE, "s2_teca_serie", "s2_teca_ndvi_2016_2019.tif"))
masc, _ = ler_raster(os.path.join(FONTE, "s2_teca_serie", "mascara_talhoes_teca.tif"))
datas = pd.read_csv(os.path.join(FONTE, "s2_teca_serie", "datas.csv"), parse_dates=["data"])
serie = np.where(serie == -32768, np.nan, serie / 10000.0)
teca = masc[0] == 1
nd_teca = np.array([np.nanmedian(s[teca]) if np.isfinite(s[teca]).mean() > 0.5 else np.nan for s in serie])
datas["NDVI_teca"] = nd_teca
datas["mes"] = datas.data.dt.month
print(f"Série da teca: {serie.shape[0]} datas x {teca.sum()} pixels de talhão ({serie.nbytes / 1e6:.1f} MB); "
      f"datas com menos de 50 % de pixels sem nuvem: {int(np.isnan(nd_teca).sum())}")
sec = datas[datas.mes.isin([8, 9])].NDVI_teca.median()
chu = datas[datas.mes.isin([1, 2, 3])].NDVI_teca.median()
print(f"NDVI mediano da teca: estação chuvosa (jan-mar) = {chu:.4f} | fim da seca (ago-set) = {sec:.4f}")
fig, ax = plt.subplots(figsize=(12, 4))
ok = datas.NDVI_teca.notna()
ax.plot(datas.data[ok], datas.NDVI_teca[ok], "o-", color="#2f6b3f", ms=4)
for ano in [2016, 2017, 2018, 2019]:
    ax.axvspan(pd.Timestamp(f"{ano}-07-01"), pd.Timestamp(f"{ano}-09-30"), color="#c8803e", alpha=0.15)
ax.set_ylabel("NDVI mediano dos talhões"); ax.set_title("Série temporal do Sentinel-2 nos talhões de teca (faixas = estação seca)")
ax.grid(alpha=0.3)
salvar(fig, "fig08_serie_teca.png")
