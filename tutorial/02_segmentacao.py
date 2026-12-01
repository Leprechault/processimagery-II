# -*- coding: utf-8 -*-
"""
Tutorial 02 - Segmentação de Imagens (Sentinel-2 de Cáceres capturado da tela)
Docente: Prof. Alexandre dos Santos | IFMT Campus Cáceres

Técnicas: limiarização global (Otsu), agrupamento k-médias (k-means),
crescimento de regiões por grafos (Felzenszwalb), superpixels SLIC e
divisor de águas (watershed) com marcadores.
A qualidade é medida pela comparação com a máscara de referência.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from sklearn.cluster import KMeans
from skimage import color, filters, segmentation, morphology

from pdi2_utils import carregar_tile, carregar_s2, indice_normalizado, indices_rgb, mostrar_classes, legenda_figura, salvar

rgb, cls, _ = carregar_tile("tile_r02_c03.png")
exg, vari, brilho = indices_rgb(rgb)

# 1. Otsu sobre o ExG da captura: vegetação nativa x demais --------------------------
t = filters.threshold_otsu(exg)
veg = exg > t
ref_veg = np.isin(cls, [2, 3, 4])   # vegetação nativa: floresta, savana e campo natural
acerto = (veg == ref_veg).mean()
print(f"Otsu: limiar ExG = {t:.4f} | concordância com a referência = {100 * acerto:.2f} %")

# água: NDWI do Sentinel-2 (verde x infravermelho próximo)
s2 = carregar_s2("tile_r02_c03.png")
ndwi = indice_normalizado(s2[1], s2[3])
t_agua = filters.threshold_otsu(ndwi)
agua = morphology.remove_small_objects(ndwi > t_agua, 50)
print(f"Água (NDWI): limiar = {t_agua:.4f} | IoU = "
      f"{(agua & (cls == 1)).sum() / (agua | (cls == 1)).sum():.4f}")
agua0 = morphology.remove_small_objects(ndwi > 0, 50)          # limiar clássico de McFeeters
print(f"Água (NDWI > 0): IoU = {(agua0 & (cls == 1)).sum() / (agua0 | (cls == 1)).sum():.4f}")

# 2. k-means no espaço Lab -------------------------------------------------
lab = color.rgb2lab(rgb)
km = KMeans(n_clusters=7, n_init=4, random_state=0).fit(lab.reshape(-1, 3)[::7])
grupos = km.predict(lab.reshape(-1, 3)).reshape(cls.shape)

# 3. Felzenszwalb, SLIC e watershed ---------------------------------------
fz = segmentation.felzenszwalb(rgb, scale=300, sigma=0.8, min_size=150)
sl = segmentation.slic(rgb, n_segments=250, compactness=12, start_label=1)
grad = filters.sobel(color.rgb2gray(rgb))
marc = ndi.label(grad < np.percentile(grad, 20))[0]
marc = morphology.remove_small_objects(marc, 80)
ws = segmentation.watershed(grad, marc)


def pureza(seg, ref):
    """Fração de pixels que pertencem à classe majoritária do seu segmento."""
    ok = 0
    for s in np.unique(seg):
        m = ref[seg == s]
        ok += np.bincount(m).max()
    return ok / ref.size


for nome, s in [("Felzenszwalb", fz), ("SLIC", sl), ("Watershed", ws)]:
    print(f"{nome:<13} segmentos = {len(np.unique(s)):4d} | pureza = {100 * pureza(s, cls):.2f} %")

fig, ax = plt.subplots(2, 4, figsize=(14, 7.2))
mostrar_classes(ax[0, 0], cls, "(a) Referência")
ax[0, 1].imshow(rgb); ax[0, 1].set_title("(b) Recorte capturado")
ax[0, 2].imshow(veg, cmap="Greens"); ax[0, 2].set_title("(c) Otsu sobre ExG (vegetação nativa)")
ax[0, 3].imshow(agua, cmap="Blues"); ax[0, 3].set_title("(d) Otsu sobre NDWI do Sentinel-2")
ax[1, 0].imshow(grupos, cmap="tab10"); ax[1, 0].set_title("(e) k-means (k = 7, Lab)")
ax[1, 1].imshow(segmentation.mark_boundaries(rgb, fz, color=(1, 1, 0))); ax[1, 1].set_title("(f) Felzenszwalb")
ax[1, 2].imshow(segmentation.mark_boundaries(rgb, sl, color=(1, 1, 0))); ax[1, 2].set_title("(g) SLIC")
ax[1, 3].imshow(segmentation.mark_boundaries(rgb, ws, color=(1, 1, 0))); ax[1, 3].set_title("(h) Watershed")
for a in ax.ravel():
    a.axis("off")
legenda_figura(fig)
salvar(fig, "fig02_segmentacao.png")

# ---------------------------------------------------------------------------
# Parte B - Drone 1 cm: cobertura vegetal nas parcelas experimentais de forrageiras
# ---------------------------------------------------------------------------
from PIL import Image
from pdi2_utils import FONTE
import os
orto = np.asarray(Image.open(os.path.join(FONTE, "drone_parcelas", "ortomosaico_parcelas_1cm_recorte.jpg")).convert("RGB"))
from pdi2_utils import exgr
exg_d, _, _ = indices_rgb(orto)
t_d = filters.threshold_otsu(exg_d)
planta_otsu = exg_d > t_d                             # histograma desbalanceado: o Otsu falha
ind = exgr(orto)
planta = morphology.remove_small_objects(ind > 0, 30)  # ExGR > 0: limiar fixo de Meyer e Neto (2008)
print(f"Drone 1 cm: Otsu no ExG = {t_d:.4f} -> cobertura {100 * planta_otsu.mean():.2f} % (errado) | "
      f"ExGR > 0 -> cobertura vegetal = {100 * planta.mean():.2f} % | solo = {100 * (1 - planta.mean()):.2f} %")
fig, ax = plt.subplots(1, 4, figsize=(18, 4.8))
ax[0].imshow(orto); ax[0].set_title("(a) Ortomosaico 1 cm (20,48 m x 20,48 m)")
ax[1].hist(np.clip(exg_d.ravel(), -0.5, 1.5), bins=200, color="#2f6b3f"); ax[1].axvline(t_d, color="red")
ax[1].set_xlabel("ExG"); ax[1].set_ylabel("Frequência"); ax[1].set_title(f"(b) ExG e limiar de Otsu ({t_d:.3f})")
ax[2].imshow(planta_otsu, cmap="Greens"); ax[2].set_title(f"(c) Otsu: {100 * planta_otsu.mean():.1f} % de planta")
ax[3].imshow(planta, cmap="Greens"); ax[3].set_title(f"(d) ExGR > 0: {100 * planta.mean():.1f} % de planta")
for a in (ax[0], ax[2], ax[3]):
    a.axis("off")
salvar(fig, "fig02_drone_cobertura.png")
