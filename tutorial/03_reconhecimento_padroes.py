# -*- coding: utf-8 -*-
"""
Tutorial 03 - Reconhecimento de Padrões (Sentinel-2 de Cáceres capturado da tela)
Docente: Prof. Alexandre dos Santos | IFMT Campus Cáceres

Ideia central: cada janela (patch) de 32 x 32 pixels vira um vetor de
atributos (padrão). Classificadores clássicos decidem a classe pela
posição do padrão no espaço de atributos:
  - distância mínima ao centroide (mínima distância euclidiana)
  - k vizinhos mais próximos (k-NN)
  - máxima verossimilhança gaussiana (análise discriminante quadrática)
"""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import matplotlib.pyplot as plt
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

from pdi2_utils import tabela_patches, eh_teste, NOMES, CORES, CLASSES, NOMES_ATR_PATCH, salvar

print("Extraindo janelas 32 x 32 e atributos (a primeira execução demora)...")
d = tabela_patches()
X, y, g, P = d["X"], d["y"], d["grupo"], d["P"]
teste = np.array([eh_teste(n) for n in g])
print(f"Janelas: {len(y)} (treino {(~teste).sum()}, teste {teste.sum()})")

# padrões usados: 4 atributos espectrais simples
idx = [NOMES_ATR_PATCH.index(n) for n in ["media_R", "media_G", "media_B", "media_ExG"]]
Xs = X[:, idx]

modelos = {
    "Distância mínima": make_pipeline(StandardScaler(), NearestCentroid()),
    "k-NN (k = 5)": make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
    "Máxima verossimilhança": QuadraticDiscriminantAnalysis(reg_param=0.01),
}
res = {}
for nome, m in modelos.items():
    m.fit(Xs[~teste], y[~teste])
    res[nome] = accuracy_score(y[teste], m.predict(Xs[teste]))
    print(f"  {nome:<24} exatidão no teste = {100 * res[nome]:.2f} %")

# com textura (GLCM) a separação melhora?
idx2 = idx + [NOMES_ATR_PATCH.index(n) for n in ["glcm_contraste", "glcm_homogeneidade", "desvio_ExG"]]
m = make_pipeline(StandardScaler(), KNeighborsClassifier(5)).fit(X[~teste][:, idx2], y[~teste])
acc_tex = accuracy_score(y[teste], m.predict(X[teste][:, idx2]))
print(f"  k-NN com cor + textura    exatidão no teste = {100 * acc_tex:.2f} %")

# Figura: exemplos de padrões e espaço de atributos
fig = plt.figure(figsize=(13, 5.2))
gs = fig.add_gridspec(3, 9, width_ratios=[1] * 7 + [0.6, 5])
rng = np.random.default_rng(1)
for col, k in enumerate(CLASSES):
    ids = rng.choice(np.where(y == k)[0], 3, replace=len(np.where(y == k)[0]) < 3)
    for lin, i in enumerate(ids):
        a = fig.add_subplot(gs[lin, col])
        a.imshow(P[i])
        a.set_xticks([]); a.set_yticks([])
        if lin == 0:
            a.set_title(NOMES[k].replace(" e ", "\ne "), fontsize=9)
a = fig.add_subplot(gs[:, 8])
for k in CLASSES:
    s = (y == k) & ~teste
    a.scatter(X[s, NOMES_ATR_PATCH.index("media_ExG")], X[s, NOMES_ATR_PATCH.index("glcm_contraste")],
              s=6, c=CORES[k], label=NOMES[k], alpha=0.6)
a.set_xlabel("ExG médio da janela")
a.set_ylabel("Contraste GLCM")
a.set_yscale("log")
a.legend(markerscale=3, fontsize=10, loc="upper left", bbox_to_anchor=(1.01, 1))
a.set_title("(b) Espaço de atributos")
fig.text(0.27, 0.98, "(a) Exemplos de janelas 32 x 32 por classe", ha="center")
salvar(fig, "fig03_padroes.png")
