# -*- coding: utf-8 -*-
"""
Tutorial 10 - Aplicações Práticas com dados reais de Cáceres (MT)
Docente: Prof. Alexandre dos Santos | IFMT Campus Cáceres

  1. Quadro de áreas por classe (mapa classificado x MapBiomas 2024).
  2. Área de Preservação Permanente (APP) do rio Paraguai (Lei 12.651/2012, art. 4º):
     largura do rio medida na imagem, faixa exigida e cobertura florestal da faixa.
  3. Inundação do Pantanal com radar: água aberta (VV baixo) e vegetação alagada (aumento de VV
     por reflexão dupla) no Sentinel-1 (banda C), cheia x seca de 2024, e
     NISAR (banda L) na seca x início das chuvas de 2026.
  4. Mudança em 20 anos: NDVI do Landsat 5 (2004) x Landsat 9 (2024).
  5. Drone: vigor da pastagem do IFMT pelo NDVI multiespectral.
Requer o mosaico classificado do tutorial 08.
"""
import os
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from skimage import measure, filters

from pdi2_utils import (listar_tiles, carregar_tile, montar_mosaico, linha_coluna, mostrar_classes,
                        legenda_figura, ler_raster, carregar_drone, indice_normalizado, esticar,
                        NOMES, CLASSES, NCLASSES, PIXEL_M, FONTE, salvar, RESULTADOS, TAM)

tiles = listar_tiles()
nl = max(linha_coluna(n)[0] for n in tiles) + 1
nc = max(linha_coluna(n)[1] for n in tiles) + 1
mapa = np.asarray(np.memmap(os.path.join(RESULTADOS, "mosaico_classificado.u8"), dtype=np.uint8, mode="r",
                            shape=(nl * TAM, nc * TAM)))
dados = [carregar_tile(n) for n in tiles]
ref = montar_mosaico([d[1] for d in dados], tiles)
rgb = montar_mosaico([d[0] for d in dados], tiles)
ha = PIXEL_M ** 2 / 1e4

# 1. Áreas -----------------------------------------------------------------------
areas = pd.DataFrame({"Mapa (ha)": np.bincount(mapa.ravel(), minlength=NCLASSES + 1)[1:] * ha,
                      "MapBiomas (ha)": np.bincount(ref.ravel(), minlength=NCLASSES + 1)[1:] * ha},
                     index=[NOMES[k] for k in CLASSES])
areas["Diferença (%)"] = 100 * (areas["Mapa (ha)"] - areas["MapBiomas (ha)"]) / areas["MapBiomas (ha)"]
print(areas.round(2).to_string())
areas.round(2).to_csv(os.path.join(RESULTADOS, "areas_por_classe.csv"))

# 2. APP do rio Paraguai -----------------------------------------------------------
agua = ndi.binary_opening(mapa == 1, iterations=2)
lab = measure.label(agua)
maior = max(measure.regionprops(lab), key=lambda p: p.area)     # o rio é o maior corpo d'água conectado
rio = lab == maior.label
esqueleto_dist = ndi.distance_transform_edt(rio)
from skimage.morphology import skeletonize
esq = skeletonize(rio)
larg = 2 * esqueleto_dist[esq] * PIXEL_M
larg_med = float(np.median(larg))


def faixa_app(largura_m):
    """Art. 4º, I, da Lei 12.651/2012: largura mínima da faixa marginal."""
    for lim, faixa in [(10, 30), (50, 50), (200, 100), (600, 200)]:
        if largura_m < lim:
            return faixa
    return 500


faixa = faixa_app(larg_med)
dist = ndi.distance_transform_edt(~rio) * PIXEL_M
app = (dist > 0) & (dist <= faixa)
nativa = np.isin(mapa, [2, 3, 4])                 # floresta, savana e campo natural
pct = 100 * (app & nativa).sum() / app.sum()
uso = (app & np.isin(mapa, [5, 6, 7])).sum() * ha
print(f"Rio Paraguai: {maior.area * ha:.2f} ha de espelho d'água | largura mediana = {larg_med:.0f} m "
      f"(percentil 90 = {np.percentile(larg, 90):.0f} m) -> faixa de APP = {faixa} m")
print(f"APP = {app.sum() * ha:.2f} ha | vegetação nativa = {pct:.2f} % | uso antrópico na APP = {uso:.2f} ha")

# 3. Radar: inundação -------------------------------------------------------------
s1c, _ = ler_raster(os.path.join(FONTE, "sentinel1", "s1_cheia_2024.tif"))
s1s, _ = ler_raster(os.path.join(FONTE, "sentinel1", "s1_seca_2024.tif"))
vv_c, vv_s = s1c[0] / 100.0, s1s[0] / 100.0
pix_s1 = 20.0 ** 2 / 1e4
# água aberta: retroespalhamento especular, muito baixo (VV < -18 dB) nas duas datas
agua_perm = (vv_c < -18) & (vv_s < -18)
# vegetação alagada: na cheia o sinal AUMENTA (reflexão dupla entre a lâmina d'água e os caules)
alagada = (vv_c - vv_s) > 3
# o limiar de Otsu sozinho falha: separa floresta de pastagem, não água de terra
lim_vv = filters.threshold_otsu(np.concatenate([vv_c.ravel(), vv_s.ravel()]))
print(f"Sentinel-1 VV: Otsu = {lim_vv:.2f} dB (separa vegetação densa de aberta, não água) | "
      f"VV < -18 dB: cheia = {(vv_c < -18).sum() * pix_s1:.2f} ha, seca = {(vv_s < -18).sum() * pix_s1:.2f} ha")
print(f"Água aberta permanente = {agua_perm.sum() * pix_s1:.2f} ha | aumento de VV > 3 dB na cheia (vegetação alagada e solo úmido) = "
      f"{alagada.sum() * pix_s1:.2f} ha")
ns, _ = ler_raster(os.path.join(FONTE, "nisar", "nisar_gcov_seca_20260822.tif"))
nc_, _ = ler_raster(os.path.join(FONTE, "nisar", "nisar_gcov_chuvas_20261126.tif"))
hh_s, hv_s, hh_c = ns[0] / 100.0, ns[1] / 100.0, nc_[0] / 100.0
dif_hh = hh_c - hh_s
print(f"NISAR banda L: HH mediano seca = {np.nanmedian(hh_s):.2f} dB, chuvas = {np.nanmedian(hh_c):.2f} dB | "
      f"pixels com aumento de HH > 3 dB = {100 * np.mean(dif_hh > 3):.2f} %")
for k in [1, 2, 5, 7]:
    m = ref[::2, ::2] == k
    print(f"  {NOMES[k]:<22} HH = {np.nanmedian(hh_s[m]):6.2f} dB | HV = {np.nanmedian(hv_s[m]):6.2f} dB")

# 4. Mudança 2004 -> 2024 com Landsat ----------------------------------------------
l5, _ = ler_raster(os.path.join(FONTE, "landsat", "landsat5_2004_seca.tif"))
l9, _ = ler_raster(os.path.join(FONTE, "landsat", "landsat9_2024_seca.tif"))
ndvi04 = indice_normalizado(l5[3].astype(float), l5[2].astype(float))
ndvi24 = indice_normalizado(l9[3].astype(float), l9[2].astype(float))
dn = ndvi24 - ndvi04
pix_ls = 30.0 ** 2 / 1e4
print(f"Landsat: NDVI médio 2004 = {np.nanmean(ndvi04):.4f} | 2024 = {np.nanmean(ndvi24):.4f} | "
      f"queda > 0,2 em {np.sum(dn < -0.2) * pix_ls:.2f} ha | ganho > 0,2 em {np.sum(dn > 0.2) * pix_ls:.2f} ha")

# 5. Drone: pastagem do IFMT -------------------------------------------------------
from skimage.registration import phase_cross_correlation
lin = []
for k in ["0001", "0060", "0130", "0260", "0330", "0400"]:
    _, msd = carregar_drone(k)
    desl, _, _ = phase_cross_correlation(msd["R"], msd["NIR"], upsample_factor=10)
    nd = indice_normalizado(ndi.shift(msd["NIR"], desl, order=1), msd["R"])[40:-40, 40:-40]
    lin.append({"voo": k, "NDVI_medio": round(float(np.nanmean(nd)), 4),
                "pct_NDVI_menor_0_5": round(float(100 * np.mean(nd < 0.5)), 2)})
dr = pd.DataFrame(lin)
print(dr.to_string(index=False))
dr.to_csv(os.path.join(RESULTADOS, "drone_ndvi_pastagem.csv"), index=False)

# Figuras ---------------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(18, 4.9))
ax[0].imshow(rgb[::4, ::4]); ax[0].set_title("(a) Mosaico capturado da tela (Sentinel-2, 19/07/2024)"); ax[0].axis("off")
mostrar_classes(ax[1], mapa[::4, ::4], "(b) Mapa de uso e cobertura (Random Forest)")
viz = np.full(mapa.shape + (3,), 235, np.uint8)
viz[app & nativa] = (31, 141, 73)
viz[app & np.isin(mapa, [5, 6, 7])] = (220, 60, 40)
viz[rio] = (37, 50, 228)
ax[2].imshow(viz[::4, ::4]); ax[2].axis("off")
ax[2].set_title(f"(c) APP de {faixa} m do rio Paraguai: {pct:.1f} % nativa (vermelho = uso)")
legenda_figura(fig, y=-0.12, ncol=7)
salvar(fig, "fig10_aplicacao.png")

fig, ax = plt.subplots(2, 3, figsize=(16, 9.2))
ax[0, 0].imshow(esticar(vv_c), cmap="gray"); ax[0, 0].set_title("(a) Sentinel-1 VV - cheia (março de 2024)")
ax[0, 1].imshow(esticar(vv_s), cmap="gray"); ax[0, 1].set_title("(b) Sentinel-1 VV - seca (julho de 2024)")
inund = np.zeros(vv_c.shape + (3,), np.uint8) + 235
inund[alagada] = (95, 179, 161); inund[agua_perm] = (37, 50, 228)
ax[0, 2].imshow(inund); ax[0, 2].set_title("(c) Água aberta (azul) e aumento de VV > 3 dB na cheia")
comp = np.dstack([esticar(hh_c), esticar(nc_[1] / 100.0), esticar(hh_c - nc_[1] / 100.0)])
ax[1, 0].imshow(comp); ax[1, 0].set_title("(d) NISAR banda L: R=HH, G=HV, B=HH-HV (26/11/2026)")
im = ax[1, 1].imshow(dif_hh, cmap="RdBu_r", vmin=-6, vmax=6); ax[1, 1].set_title("(e) NISAR: HH chuvas - HH seca (dB)")
fig.colorbar(im, ax=ax[1, 1], fraction=0.035)
im = ax[1, 2].imshow(dn, cmap="RdYlGn", vmin=-0.4, vmax=0.4); ax[1, 2].set_title("(f) Landsat: NDVI 2024 - NDVI 2004")
fig.colorbar(im, ax=ax[1, 2], fraction=0.035)
for a in ax.ravel():
    a.axis("off")
fig.tight_layout()
salvar(fig, "fig10_radar_mudanca.png")
