# -*- coding: utf-8 -*-
"""
Tutorial 05 - Mineração de Dados e Seleção de Atributos
Docente: Prof. Alexandre dos Santos | IFMT Campus Cáceres

A tabela de atributos das janelas (28 colunas) é minerada para descobrir
quais atributos carregam informação e quais são redundantes:
  - correlação de Pearson entre atributos (redundância)
  - informação mútua com a classe (filtro)
  - importância da Random Forest (embutido)
  - eliminação recursiva de atributos (RFE, envoltório/wrapper)
  - análise de componentes principais (PCA, extração)
  - árvore de decisão: regras legíveis extraídas dos dados
"""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, mutual_info_classif
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import accuracy_score

from pdi2_utils import tabela_patches, eh_teste, NOMES, CORES, CLASSES, NOMES_ATR_PATCH, salvar, RESULTADOS

d = tabela_patches()
X, y, g = d["X"], d["y"], d["grupo"]
teste = np.array([eh_teste(n) for n in g])
df = pd.DataFrame(X, columns=NOMES_ATR_PATCH)
print(df.describe().T[["mean", "std", "min", "max"]].round(3))

# 1. Redundância: pares muito correlacionados
corr = df.corr().abs()
pares = [(a, b, corr.loc[a, b]) for i, a in enumerate(corr) for b in corr.columns[i + 1:] if corr.loc[a, b] > 0.95]
print(f"\nPares com |r| > 0,95: {len(pares)}")
for a, b, r in sorted(pares, key=lambda t: -t[2])[:8]:
    print(f"  {a:<22} x {b:<22} r = {r:.3f}")

# 2. Filtro: informação mútua
mi = pd.Series(mutual_info_classif(X[~teste], y[~teste], random_state=0), index=NOMES_ATR_PATCH)

# 3. Embutido: importância da Random Forest
rf = RandomForestClassifier(300, n_jobs=-1, random_state=0).fit(X[~teste], y[~teste])
imp = pd.Series(rf.feature_importances_, index=NOMES_ATR_PATCH)

# 4. Wrapper: RFE e curva exatidão x número de atributos
curva = []
for k in [1, 2, 3, 4, 6, 8, 12, 16, 20, 28]:
    sel = RFE(RandomForestClassifier(100, n_jobs=-1, random_state=0), n_features_to_select=k, step=2)
    sel.fit(X[~teste], y[~teste])
    m = RandomForestClassifier(200, n_jobs=-1, random_state=0).fit(X[~teste][:, sel.support_], y[~teste])
    acc = accuracy_score(y[teste], m.predict(X[teste][:, sel.support_]))
    curva.append((k, acc, [n for n, s in zip(NOMES_ATR_PATCH, sel.support_) if s]))
    print(f"  RFE k = {k:2d}: exatidão = {100 * acc:.2f} %")
print("Atributos escolhidos com k = 4:", curva[3][2])

# 5. PCA
Z = StandardScaler().fit_transform(X)
pca = PCA().fit(Z)
pc = pca.transform(Z)[:, :2]
print("Variância explicada pelos 3 primeiros componentes:", np.round(pca.explained_variance_ratio_[:3], 4))

# 6. Árvore de decisão rasa: regras mineradas
arv = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X[~teste], y[~teste])
regras = export_text(arv, feature_names=NOMES_ATR_PATCH, class_names=[NOMES[k] for k in arv.classes_])
print("\nRegras da árvore (profundidade 3):\n" + regras)
print(f"Exatidão da árvore no teste: {100 * accuracy_score(y[teste], arv.predict(X[teste])):.2f} %")
with open(f"{RESULTADOS}/regras_arvore.txt", "w", encoding="utf-8") as f:
    f.write(regras)

fig, ax = plt.subplots(2, 2, figsize=(13, 9.5))
top = imp.sort_values().tail(12)
ax[0, 0].barh(top.index, top.values, color="#4a7a3a")
ax[0, 0].set_title("(a) Importância na Random Forest (12 maiores)")
mtop = mi.sort_values().tail(12)
ax[0, 1].barh(mtop.index, mtop.values, color="#3a5a8a")
ax[0, 1].set_title("(b) Informação mútua com a classe (12 maiores)")
ks = [c[0] for c in curva]
ax[1, 0].plot(ks, [100 * c[1] for c in curva], "o-", color="k")
ax[1, 0].set_xlabel("Número de atributos (RFE)")
ax[1, 0].set_ylabel("Exatidão global no teste (%)")
ax[1, 0].set_title("(c) Seleção recursiva de atributos")
ax[1, 0].grid(alpha=0.3)
for k in CLASSES:
    s = y == k
    ax[1, 1].scatter(pc[s, 0], pc[s, 1], s=5, c=CORES[k], label=NOMES[k], alpha=0.6)
ax[1, 1].set_xlabel(f"CP1 ({100 * pca.explained_variance_ratio_[0]:.1f} %)")
ax[1, 1].set_ylabel(f"CP2 ({100 * pca.explained_variance_ratio_[1]:.1f} %)")
ax[1, 1].legend(markerscale=3, fontsize=10)
ax[1, 1].set_title("(d) Componentes principais")
fig.tight_layout()
salvar(fig, "fig05_selecao_atributos.png")
