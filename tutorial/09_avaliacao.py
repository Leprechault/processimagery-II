# -*- coding: utf-8 -*-
"""
Tutorial 09 - Avaliação de Classificações e Modelos (referência MapBiomas Coleção 10, 2024)
Docente: Prof. Alexandre dos Santos | IFMT Campus Cáceres

  - Matriz de confusão, exatidão global, índice Kappa, exatidões do
    produtor e do usuário, F1 e IoU por classe (recortes de teste).
  - Validação cruzada aleatória x validação cruzada espacial (por recorte):
    a aleatória superestima o desempenho porque janelas vizinhas são
    parecidas (autocorrelação espacial).
Requer o mosaico do tutorial 08.
"""
import os
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, cohen_kappa_score, f1_score, jaccard_score
from sklearn.model_selection import KFold, GroupKFold, cross_val_score

from pdi2_utils import (listar_tiles, carregar_tile, linha_coluna, eh_teste, tabela_patches,
                        NOMES, CLASSES, NOMES_ATR_PATCH, salvar, RESULTADOS, TAM)

tiles = listar_tiles()
nl = max(linha_coluna(n)[0] for n in tiles) + 1
nc = max(linha_coluna(n)[1] for n in tiles) + 1
mosaico = np.memmap(os.path.join(RESULTADOS, "mosaico_classificado.u8"), dtype=np.uint8, mode="r",
                    shape=(nl * TAM, nc * TAM))

ref, pred = [], []
for n in tiles:
    if not eh_teste(n):
        continue
    r, c = linha_coluna(n)
    ref.append(carregar_tile(n)[1].ravel())
    pred.append(np.asarray(mosaico[r * TAM:(r + 1) * TAM, c * TAM:(c + 1) * TAM]).ravel())
ref, pred = np.concatenate(ref), np.concatenate(pred)
rot = CLASSES
cm = confusion_matrix(ref, pred, labels=rot)      # linhas = referência, colunas = mapa
eg = np.trace(cm) / cm.sum()
kappa = cohen_kappa_score(ref, pred)
prod = np.diag(cm) / cm.sum(1)
usu = np.diag(cm) / cm.sum(0)
f1 = f1_score(ref, pred, labels=rot, average=None)
iou = jaccard_score(ref, pred, labels=rot, average=None)
tab = pd.DataFrame({"Exatidão do produtor": prod, "Exatidão do usuário": usu, "F1": f1, "IoU": iou},
                   index=[NOMES[k] for k in rot])
print(f"Pixels avaliados: {len(ref)} | Exatidão global = {100 * eg:.2f} % | Kappa = {kappa:.4f}")
print((100 * tab).round(2).to_string())
tab.to_csv(os.path.join(RESULTADOS, "metricas_por_classe.csv"))

# Validação cruzada aleatória x espacial (janelas 32 x 32)
d = tabela_patches()
X, y, g = d["X"], d["y"], d["grupo"]
rf = RandomForestClassifier(200, n_jobs=-1, random_state=0)
aleat = cross_val_score(rf, X, y, cv=KFold(5, shuffle=True, random_state=0))
espac = cross_val_score(rf, X, y, cv=GroupKFold(5), groups=g)
print(f"Validação cruzada aleatória: {100 * aleat.mean():.2f} % (dp {100 * aleat.std():.2f})")
print(f"Validação cruzada espacial : {100 * espac.mean():.2f} % (dp {100 * espac.std():.2f})")

fig, ax = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1.25, 1]})
cmp = cm / cm.sum(1, keepdims=True)
im = ax[0].imshow(cmp, cmap="Greens", vmin=0, vmax=1)
for i in range(len(rot)):
    for j in range(len(rot)):
        ax[0].text(j, i, f"{100 * cmp[i, j]:.1f}", ha="center", va="center",
                   color="white" if cmp[i, j] > 0.6 else "black", fontsize=10)
ax[0].set_xticks(range(len(rot)), [NOMES[k] for k in rot], rotation=35, ha="right")
ax[0].set_yticks(range(len(rot)), [NOMES[k] for k in rot])
ax[0].set_xlabel("Classe no mapa"); ax[0].set_ylabel("Classe de referência")
ax[0].set_title(f"(a) Matriz de confusão (% da linha) - EG = {100 * eg:.1f} %, Kappa = {kappa:.3f}")
fig.colorbar(im, ax=ax[0], fraction=0.046)
ax[1].boxplot([100 * aleat, 100 * espac], tick_labels=["Aleatória\n(KFold)", "Espacial\n(GroupKFold)"])
ax[1].set_ylabel("Exatidão global (%)")
ax[1].set_title("(b) Validação cruzada com 5 dobras")
ax[1].grid(alpha=0.3)
fig.tight_layout()
salvar(fig, "fig09_avaliacao.png")
