# -*- coding: utf-8 -*-
"""
Tutorial 01 - Fundamentos de Processamento Digital de Imagens (dados reais de Cáceres - MT)
Docente: Prof. Alexandre dos Santos | IFMT Campus Cáceres

Passos:
 1. Ler uma captura de tela (print) do QGIS e recortar a área do mapa.
 2. Inspecionar a matriz de pixels (dimensões, tipo, valores).
 3. Histogramas por banda e espaços de cor (RGB, HSV, Lab).
 4. Realce de contraste e filtragem espacial.
 5. Bandas do Sentinel-2: cor verdadeira, falsa cor e NDVI; ExG da imagem capturada.
 6. Drone sobre a pastagem do IFMT: foto RGB e NDVI das bandas multiespectrais.
"""
import os
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage as ndi
from skimage import color, exposure, filters

from pdi2_utils import (DATASETS, NOMES, CLASSES, carregar_tile, carregar_s2, carregar_drone,
                        indices_rgb, indice_normalizado, esticar, salvar)

# 1. Captura de tela do QGIS e recorte da área do mapa ---------------
import json
tela = np.asarray(Image.open(os.path.join(DATASETS, "telas_qgis", "tela_05.png")).convert("RGB"))
pos = json.load(open(os.path.join(DATASETS, "telas_qgis", "posicao_mapa.json"), encoding="utf-8"))
print("Tela do QGIS capturada:", tela.shape, tela.dtype, "| área do mapa:", pos)
x, y, w, h = pos["x"], pos["y"], pos["largura"], pos["altura"]
mapa = tela[y:y + h, x:x + w]                   # recorte da área do mapa na captura
nb = np.where((mapa < 250).any(axis=2))            # descarta a margem branca do mapa
mapa = mapa[nb[0].min():nb[0].max() + 1, nb[1].min():nb[1].max() + 1]
print("Imagem recortada da tela:", mapa.shape)

fig, ax = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1.9, 1]})
ax[0].imshow(tela)
ax[0].add_patch(plt.Rectangle((x, y), w, h, fill=False, ec="red", lw=2))
ax[0].set_title("(a) Captura de tela do QGIS 3.22 (Sentinel-2 e MapBiomas)")
ax[1].imshow(mapa)
ax[1].set_title("(b) Recorte da área do mapa")
for a in ax:
    a.axis("off")
salvar(fig, "fig01_tela_recorte.png")

# 2. A imagem é uma matriz -----------------------------------------------
nome = "tile_r02_c03.png"
rgb, cls, _ = carregar_tile(nome)
print("Recorte:", rgb.shape, "| mínimo", rgb.min(), "| máximo", rgb.max())
print("Valores (R,G,B) dos pixels [0:2, 0:3]:\n", rgb[:2, :3])

# 3. Histogramas e espaços de cor -----------------------------------------
hsv = color.rgb2hsv(rgb)
lab = color.rgb2lab(rgb)
fig, ax = plt.subplots(1, 4, figsize=(15, 3.6))
ax[0].imshow(rgb); ax[0].set_title("(a) Recorte capturado"); ax[0].axis("off")
for i, (c, n) in enumerate(zip("rgb", ["R", "G", "B"])):
    ax[1].hist(rgb[..., i].ravel(), bins=128, color=c, alpha=0.5, label=n)
ax[1].set_xlabel("Nível digital (0-255)"); ax[1].set_ylabel("Frequência"); ax[1].legend()
ax[1].set_title("(b) Histograma RGB")
ax[2].imshow(hsv[..., 0], cmap="hsv"); ax[2].set_title("(c) Matiz (H) do HSV"); ax[2].axis("off")
ax[3].imshow(lab[..., 1], cmap="RdYlGn_r"); ax[3].set_title("(d) Componente a* do Lab"); ax[3].axis("off")
salvar(fig, "fig01_histograma_cores.png")

# 4. Realce de contraste e filtros ------------------------------------------
p2, p98 = np.percentile(rgb, (2, 98))
estic = exposure.rescale_intensity(rgb, in_range=(p2, p98), out_range=(0, 255)).astype(np.uint8)
equal = (exposure.equalize_hist(rgb) * 255).astype(np.uint8)
cinza = color.rgb2gray(rgb)
media = ndi.uniform_filter(cinza, 5)
mediana = ndi.median_filter(cinza, 5)
sobel = filters.sobel(cinza)
exg, vari, _ = indices_rgb(rgb)
fig, ax = plt.subplots(2, 4, figsize=(13, 6.6))
itens = [(rgb, "(a) Original", None), (estic, "(b) Esticamento 2-98 %", None),
         (equal, "(c) Equalização", None), (cinza, "(d) Tons de cinza", "gray"),
         (media, "(e) Média 5x5", "gray"), (mediana, "(f) Mediana 5x5", "gray"),
         (sobel, "(g) Gradiente de Sobel", "magma"), (exg, "(h) ExG da captura", "RdYlGn")]
for a, (im, t, cm) in zip(ax.ravel(), itens):
    a.imshow(im, cmap=cm); a.set_title(t); a.axis("off")
salvar(fig, "fig01_realce_filtros.png")

# 5. Bandas do Sentinel-2 ---------------------------------------------------
s2 = carregar_s2(nome)                      # B2 B3 B4 B8 B11 B12, reflectância 0-1
b, g, r, nir, sw1, sw2 = s2
ndvi = indice_normalizado(nir, r)
ndwi = indice_normalizado(g, nir)
falsa = np.dstack([esticar(nir), esticar(r), esticar(g)])
fig, ax = plt.subplots(1, 4, figsize=(15, 3.9))
ax[0].imshow(np.dstack([esticar(r), esticar(g), esticar(b)])); ax[0].set_title("(a) Cor verdadeira (B4 B3 B2)")
ax[1].imshow(falsa); ax[1].set_title("(b) Falsa cor (B8 B4 B3)")
im = ax[2].imshow(ndvi, cmap="RdYlGn", vmin=-0.2, vmax=0.9); ax[2].set_title("(c) NDVI")
fig.colorbar(im, ax=ax[2], fraction=0.046)
im = ax[3].imshow(ndwi, cmap="Blues", vmin=-0.6, vmax=0.4); ax[3].set_title("(d) NDWI (McFeeters)")
fig.colorbar(im, ax=ax[3], fraction=0.046)
for a in ax:
    a.axis("off")
salvar(fig, "fig01_sentinel2_bandas.png")
print("Médias por classe (referência MapBiomas):")
print(f"  {'classe':<22} {'ExG captura':>12} {'NDVI S2':>9}")
for k in CLASSES:
    m = cls == k
    if m.sum() > 100:
        print(f"  {NOMES[k]:<22} {exg[m].mean():12.4f} {ndvi[m].mean():9.4f}")

# 6. Drone: pastagem e mata do IFMT ----------------------------------------
fot, ms = carregar_drone("0260")
# as câmeras multiespectrais têm lentes separadas: alinhamos a NIR à R por correlação de fase
from skimage.registration import phase_cross_correlation
desl, _, _ = phase_cross_correlation(ms["R"], ms["NIR"], upsample_factor=10)
nir_al = ndi.shift(ms["NIR"], desl, order=1)
ndvi_d = indice_normalizado(nir_al, ms["R"])
print(f"Drone voo 0260: deslocamento NIR -> R = {desl.round(2)} pixels | NDVI médio = {np.nanmean(ndvi_d):.4f}")
fig, ax = plt.subplots(1, 3, figsize=(14, 3.9))
ax[0].imshow(fot); ax[0].set_title("(a) Foto RGB do drone (pastagem e mata)")
ax[1].imshow(esticar(ms["NIR"]), cmap="gray"); ax[1].set_title("(b) Banda NIR (Mavic 3M)")
im = ax[2].imshow(ndvi_d, cmap="RdYlGn", vmin=0, vmax=1); ax[2].set_title("(c) NDVI do drone")
fig.colorbar(im, ax=ax[2], fraction=0.035)
for a in ax:
    a.axis("off")
salvar(fig, "fig01_drone_ndvi.png")
