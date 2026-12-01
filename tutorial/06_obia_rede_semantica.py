# -*- coding: utf-8 -*-
"""
Tutorial 06 - Classificação Orientada a Objetos (GEOBIA) e Rede Semântica - Cáceres (MT)
Docente: Prof. Alexandre dos Santos | IFMT Campus Cáceres

Etapas:
 1. Segmentar cada recorte do Sentinel-2 capturado da tela em objetos (Felzenszwalb).
 2. Calcular atributos de objeto: espectrais, de textura e de forma.
 3. Treinar uma Random Forest com objetos dos recortes de treino (referência MapBiomas).
 4. Aplicar uma rede semântica (relações "é-um" e "adjacente-a") com regras de contexto:
      - Água alongada -> Rio; demais águas -> Lagoa/baía
      - Floresta a até 100 m de Rio -> Mata ciliar (APP)
      - Campo natural a até 500 m de Rio -> Campo alagável (Pantanal)
      - Urbano e não vegetado alongado -> Estrada/aeroporto; demais -> Área urbana
 5. Parte B: GEOBIA no ortomosaico de drone das parcelas experimentais de forrageiras.
"""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy import ndimage as ndi
from skimage import segmentation, measure
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

from pdi2_utils import (listar_tiles, carregar_tile, eh_teste, indices_rgb, mostrar_classes, NCLASSES,
                        NOMES, PIXEL_M, salvar, RESULTADOS)

ATR = ["R", "G", "B", "dR", "dG", "dB", "ExG", "dExG", "area_ha", "extensao", "alongamento", "solidez"]


def objetos(rgb, cls=None):
    seg = segmentation.felzenszwalb(rgb, scale=300, sigma=0.8, min_size=150)
    exg, _, _ = indices_rgb(rgb)
    linhas, rot = [], []
    for p in measure.regionprops(seg + 1):
        rr, cc = p.coords[:, 0], p.coords[:, 1]
        v = rgb[rr, cc].astype(float) / 255
        e = exg[rr, cc]
        al = p.major_axis_length / max(p.minor_axis_length, 1)
        linhas.append([*v.mean(0), *v.std(0), e.mean(), e.std(),
                       p.area * PIXEL_M ** 2 / 1e4, p.extent, al, p.solidity])
        if cls is not None:
            rot.append(np.bincount(cls[rr, cc], minlength=NCLASSES + 1).argmax())
    return seg, np.array(linhas), np.array(rot)


# 1-3. Treino com objetos ----------------------------------------------------
Xtr, ytr = [], []
for n in listar_tiles():
    if eh_teste(n):
        continue
    rgb, cls, _ = carregar_tile(n)
    _, X, y = objetos(rgb, cls)
    Xtr.append(X); ytr.append(y)
Xtr, ytr = np.concatenate(Xtr), np.concatenate(ytr)
print(f"Objetos de treino: {len(ytr)}")
rf = RandomForestClassifier(300, n_jobs=-1, random_state=0).fit(Xtr, ytr)
imp = pd.Series(rf.feature_importances_, index=ATR).sort_values(ascending=False)
print("Importância dos atributos de objeto:\n", imp.round(4).to_string())

nome = "tile_r04_c02.png"
rgb, cls, _ = carregar_tile(nome)
seg, X, y = objetos(rgb, cls)
pred_obj = rf.predict(X)
mapa = pred_obj[seg]
print(f"{nome}: {seg.max() + 1} objetos | exatidão por pixel (OBIA) = {100 * (mapa == cls).mean():.2f} %")

# 4. Rede semântica ---------------------------------------------------------
CONC = {1: "Rio", 2: "Lagoa/baía", 3: "Mata ciliar (APP)", 4: "Floresta", 5: "Savana",
        6: "Campo alagável (Pantanal)", 7: "Campo natural", 8: "Pastagem", 9: "Lavoura",
        10: "Estrada/aeroporto", 11: "Área urbana"}
CORC = ["#2532e4", "#6fa8ff", "#0b4f1c", "#1f8d49", "#7dc975", "#5fb3a1", "#d6bc74", "#edde8e",
        "#e974ed", "#7a3b1e", "#d4271e"]
df = pd.DataFrame(X, columns=ATR).assign(classe=pred_obj)
sem = np.zeros(len(df), int)
for i, o in df.iterrows():
    c = o.classe
    if c == 1:
        sem[i] = 1 if o.alongamento > 3 else 2
    elif c == 2:
        sem[i] = 4
    elif c == 3:
        sem[i] = 5
    elif c == 4:
        sem[i] = 7
    elif c == 5:
        sem[i] = 8
    elif c == 6:
        sem[i] = 9
    else:
        sem[i] = 10 if o.alongamento > 6 else 11
# relações espaciais com o rio (transformada de distância euclidiana)
rio = np.isin(seg, np.where(sem == 1)[0])
dist_rio = ndi.distance_transform_edt(~rio) * PIXEL_M
for i in np.where(sem == 4)[0]:
    if dist_rio[seg == i].min() <= 100:
        sem[i] = 3
for i in np.where(sem == 7)[0]:
    if dist_rio[seg == i].min() <= 500:
        sem[i] = 6
mapa_sem = sem[seg]
cont = pd.Series(sem).map(CONC).value_counts()
print("Objetos por conceito da rede semântica:\n", cont.to_string())
df.assign(conceito=pd.Series(sem).map(CONC)).to_csv(f"{RESULTADOS}/objetos_{nome[:-4]}.csv", index=False)

# Figura 1: mapas -----------------------------------------------------------
fig, ax = plt.subplots(1, 4, figsize=(17, 4.4))
ax[0].imshow(segmentation.mark_boundaries(rgb, seg, color=(1, 1, 0)))
ax[0].set_title(f"(a) Objetos ({seg.max() + 1})"); ax[0].axis("off")
mostrar_classes(ax[1], cls, "(b) Referência")
mostrar_classes(ax[2], mapa, f"(c) OBIA + Random Forest ({100 * (mapa == cls).mean():.1f} %)")
ax[3].imshow(mapa_sem - 1, cmap=ListedColormap(CORC), vmin=0, vmax=10, interpolation="nearest")
ax[3].set_title("(d) Após a rede semântica"); ax[3].axis("off")
fig.legend(handles=[Patch(facecolor=CORC[k - 1], edgecolor="k", label=v) for k, v in CONC.items()],
           loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.1))
salvar(fig, "fig06_obia.png")

# Figura 2: diagrama da rede semântica ---------------------------------------
G = nx.DiGraph()
eh_um = [("Rio", "Água"), ("Lagoa/baía", "Água"), ("Mata ciliar (APP)", "Floresta"), ("Floresta", "Vegetação nativa"),
         ("Savana", "Vegetação nativa"), ("Campo alagável", "Campo natural"), ("Campo natural", "Vegetação nativa"),
         ("Pastagem", "Uso antrópico"), ("Lavoura", "Uso antrópico"), ("Estrada/aeroporto", "Urbano"),
         ("Área urbana", "Urbano"), ("Urbano", "Uso antrópico"),
         ("Água", "Cobertura da terra"), ("Vegetação nativa", "Cobertura da terra"), ("Uso antrópico", "Cobertura da terra")]
G.add_edges_from(eh_um, rel="é-um")
G.add_edge("Mata ciliar (APP)", "Rio", rel="adjacente-a (até 100 m)")
G.add_edge("Campo alagável", "Rio", rel="adjacente-a (até 500 m)")
pos = {"Cobertura da terra": (0.5, 3), "Água": (-3.2, 2), "Vegetação nativa": (0.2, 2), "Uso antrópico": (3.6, 2),
       "Rio": (-3.9, 1), "Lagoa/baía": (-2.6, 1), "Floresta": (-1.2, 1), "Savana": (0.2, 1), "Campo natural": (1.5, 1),
       "Pastagem": (2.8, 1), "Lavoura": (3.8, 1), "Urbano": (5.0, 1),
       "Mata ciliar (APP)": (-1.6, 0), "Campo alagável": (1.2, 0), "Estrada/aeroporto": (4.3, 0), "Área urbana": (5.6, 0)}
fig, ax = plt.subplots(figsize=(14, 5.5))
e1 = [(u, v) for u, v, d in G.edges(data=True) if d["rel"] == "é-um"]
e2 = [(u, v) for u, v, d in G.edges(data=True) if d["rel"] != "é-um"]
nx.draw_networkx_edges(G, pos, edgelist=e1, ax=ax, arrows=True, arrowstyle="-|>", edge_color="0.4")
nx.draw_networkx_edges(G, pos, edgelist=e2, ax=ax, arrows=True, arrowstyle="-|>", edge_color="#c00000",
                       style="dashed", connectionstyle="arc3,rad=-0.25", width=1.8)
for n, (x, yv) in pos.items():
    ax.text(x, yv, n, ha="center", va="center", fontsize=11,
            bbox=dict(boxstyle="round,pad=0.35", fc="#eef3e8" if yv < 3 else "#d9e2f3", ec="0.3"))
ax.text(-3.2, 0.1, "adjacente-a\n(até 100 m)", color="#c00000", fontsize=11, ha="center")
ax.text(-0.9, -0.45, "adjacente-a (até 500 m)", color="#c00000", fontsize=11, ha="center")
ax.text(5.3, 2.9, "seta cinza = relação é-um", fontsize=11, ha="center")
ax.set_xlim(-4.6, 6.4); ax.set_ylim(-0.7, 3.4); ax.axis("off")
salvar(fig, "fig06_rede_semantica.png")

# ---------------------------------------------------------------------------
# Parte B - GEOBIA no ortomosaico de drone (5 cm) das parcelas experimentais de forrageiras
# Objetos = superpixels SLIC dentro da área imageada; regras: cobertura e vigor (ExG)
# ---------------------------------------------------------------------------
import os
from PIL import Image
from pdi2_utils import FONTE, exgr
orto = np.asarray(Image.open(os.path.join(FONTE, "drone_parcelas", "ortomosaico_parcelas_5cm.png")))
valido = orto[..., 3] > 0
rgb5 = orto[..., :3].copy()
rgb5[~valido] = 255                                  # fundo branco fora da área imageada
exg5, _, _ = indices_rgb(rgb5)
planta = (exgr(rgb5) > 0) & valido                  # ExGR > 0 (Meyer e Neto, 2008)
obj = segmentation.slic(rgb5, n_segments=600, compactness=10, mask=valido, start_label=1)
lin = []
for p in measure.regionprops(obj):
    rr, cc = p.coords[:, 0], p.coords[:, 1]
    lin.append({"objeto": p.label, "area_m2": round(p.area * 0.05 ** 2, 2),
                "cobertura_pct": round(100 * planta[rr, cc].mean(), 2), "ExG_medio": round(float(exg5[rr, cc].mean()), 4)})
tp = pd.DataFrame(lin)
veg_obj = tp.cobertura_pct >= 50
t1, t2 = tp.loc[veg_obj, "ExG_medio"].quantile([1 / 3, 2 / 3])
tp["classe"] = np.select([~veg_obj, tp.ExG_medio < t1, tp.ExG_medio < t2],
                         ["Solo / carreador", "Vigor baixo", "Vigor médio"], "Vigor alto")
tp.to_csv(f"{RESULTADOS}/objetos_ortomosaico_parcelas.csv", index=False)
print(f"Ortomosaico: {len(tp)} objetos SLIC | área mediana = {tp.area_m2.median():.2f} m² | "
      f"cobertura vegetal total = {100 * planta[valido].mean():.2f} %")
print(tp.groupby("classe").agg(objetos=("objeto", "count"), area_m2=("area_m2", "sum"),
                               ExG=("ExG_medio", "mean")).round(3).to_string())
cores_b = {"Solo / carreador": (0.77, 0.56, 0.38), "Vigor baixo": (0.99, 0.85, 0.35),
           "Vigor médio": (0.55, 0.78, 0.35), "Vigor alto": (0.10, 0.50, 0.20)}
viz = np.ones(obj.shape + (3,))
for _, r in tp.iterrows():
    viz[obj == r.objeto] = cores_b[r.classe]
fig, ax = plt.subplots(1, 3, figsize=(15, 5.8))
ax[0].imshow(rgb5); ax[0].set_title("(a) Ortomosaico das parcelas (5 cm)")
ax[1].imshow(segmentation.mark_boundaries(rgb5, obj, color=(1, 1, 0))); ax[1].set_title(f"(b) {len(tp)} objetos SLIC")
ax[2].imshow(viz); ax[2].set_title("(c) Classes por regras de cobertura e vigor")
for a in ax:
    a.axis("off")
fig.legend(handles=[Patch(facecolor=c, edgecolor="k", label=k) for k, c in cores_b.items()],
           loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))
salvar(fig, "fig06_parcelas_drone.png")
