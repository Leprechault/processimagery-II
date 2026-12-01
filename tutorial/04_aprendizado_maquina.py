# -*- coding: utf-8 -*-
"""
Tutorial 04 - Aprendizado de Máquina Aplicado a Imagens (Cáceres - MT)
Docente: Prof. Alexandre dos Santos | IFMT Campus Cáceres

Classificação supervisionada pixel a pixel com Random Forest, SVM e k-NN.
Atributos por pixel da captura de tela: RGB, HSV, Lab, ExG, VARI e média/desvio local 7 x 7.
Depois, compara a captura RGB com as bandas originais do Sentinel-2 (NIR, SWIR, NDVI...).
Referência: MapBiomas Coleção 10 (2024).
Amostras de treino vêm só dos recortes de treino (divisão espacial).
O modelo Random Forest é salvo em resultados/rf_pixel.joblib e reaproveitado
nos tutoriais 08, 09 e 10.
"""
import os
import time
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

from pdi2_utils import (listar_tiles, carregar_tile, carregar_s2, eh_teste, atributos_pixel, atributos_pixel_ms, CLASSES, mostrar_classes,
                        legenda_figura, salvar, RESULTADOS)

rng = np.random.default_rng(0)


def amostrar(nomes, por_classe=150, ms=False):
    """Sorteia até 'por_classe' pixels de cada classe em cada recorte."""
    X, y = [], []
    for n in nomes:
        rgb, cls, _ = carregar_tile(n)
        A, nomes_atr = atributos_pixel_ms(rgb, carregar_s2(n)) if ms else atributos_pixel(rgb)
        for k in CLASSES:
            ii, jj = np.where(cls == k)
            if len(ii) == 0:
                continue
            s = rng.choice(len(ii), min(por_classe, len(ii)), replace=False)
            X.append(A[ii[s], jj[s]])
            y.append(np.full(len(s), k))
    return np.concatenate(X), np.concatenate(y), nomes_atr


tiles = listar_tiles()
treino = [n for n in tiles if not eh_teste(n)]
teste = [n for n in tiles if eh_teste(n)]
Xtr, ytr, nomes_atr = amostrar(treino)
Xte, yte, _ = amostrar(teste, 300)
print(f"Amostras de treino: {len(ytr)} | teste: {len(yte)} | atributos: {nomes_atr}")

modelos = {
    "Random Forest": RandomForestClassifier(300, min_samples_leaf=2, n_jobs=-1, random_state=0),
    "SVM (RBF)": make_pipeline(StandardScaler(), SVC(C=10, gamma="scale")),
    "k-NN (k = 7)": make_pipeline(StandardScaler(), KNeighborsClassifier(7)),
}
for nome, m in modelos.items():
    t0 = time.time()
    m.fit(Xtr, ytr)
    acc = accuracy_score(yte, m.predict(Xte))
    print(f"  {nome:<15} exatidão global (pixels de teste) = {100 * acc:.2f} %  ({time.time() - t0:.1f} s)")

# Captura RGB x bandas do Sentinel-2 (mesmos pixels sorteados com a mesma semente)
rng = np.random.default_rng(0)
Xtr_ms, ytr_ms, nomes_ms = amostrar(treino, ms=True)
Xte_ms, yte_ms, _ = amostrar(teste, 300, ms=True)
rf_ms = RandomForestClassifier(300, min_samples_leaf=2, n_jobs=-1, random_state=0).fit(Xtr_ms, ytr_ms)
acc_ms = accuracy_score(yte_ms, rf_ms.predict(Xte_ms))
print(f"  Random Forest com captura + bandas do Sentinel-2 (22 atributos) = {100 * acc_ms:.2f} %")
imp = sorted(zip(rf_ms.feature_importances_, nomes_ms), reverse=True)[:5]
print("  5 atributos mais importantes:", [(n, round(float(v), 4)) for v, n in imp])
joblib.dump({"modelo": rf_ms, "atributos": nomes_ms, "multiespectral": True},
            os.path.join(RESULTADOS, "rf_pixel.joblib"))

# Mapa de um recorte de teste
nome = "tile_r03_c03.png"
rgb, cls, _ = carregar_tile(nome)
A, _ = atributos_pixel(rgb)
fig, ax = plt.subplots(1, 5, figsize=(17, 4.2))
ax[0].imshow(rgb); ax[0].set_title("(a) Recorte de teste"); ax[0].axis("off")
mostrar_classes(ax[1], cls, "(b) Referência")
for a, (letra, nm) in zip(ax[2:4], zip("cd", ["Random Forest", "SVM (RBF)"])):
    pred = modelos[nm].predict(A.reshape(-1, A.shape[-1])).reshape(cls.shape)
    mostrar_classes(a, pred, f"({letra}) {nm.split()[0]}, RGB: {100 * (pred == cls).mean():.1f} %")
Am, _ = atributos_pixel_ms(rgb, carregar_s2(nome))
pred = rf_ms.predict(Am.reshape(-1, Am.shape[-1])).reshape(cls.shape)
mostrar_classes(ax[4], pred, f"(e) RF + Sentinel-2: {100 * (pred == cls).mean():.1f} %")
legenda_figura(fig, y=-0.08)
salvar(fig, "fig04_classificacao_pixel.png")
