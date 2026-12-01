# -*- coding: utf-8 -*-
"""
Tutorial 07 - Redes Neurais Artificiais e Deep Learning (Sentinel-2 de Cáceres capturado da tela)
Docente: Prof. Alexandre dos Santos | IFMT Campus Cáceres

Compara:
  - Perceptron multicamadas (MLP) com os 28 atributos calculados à mão;
  - Rede neural convolucional (CNN) em PyTorch, que aprende os próprios
    atributos diretamente das janelas RGB 32 x 32.
Roda em CPU em poucos minutos. Depois gera um mapa por janela deslizante.
"""
import time
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

from pdi2_utils import tabela_patches, eh_teste, carregar_tile, mostrar_classes, legenda_figura, salvar, RESULTADOS, NCLASSES

torch.manual_seed(0)
torch.set_num_threads(8)
d = tabela_patches()
X, y, g, P = d["X"], d["y"], d["grupo"], d["P"]
teste = np.array([eh_teste(n) for n in g])

# 1. MLP -------------------------------------------------------------------
mlp = make_pipeline(StandardScaler(), MLPClassifier((64, 32), max_iter=400, random_state=0))
mlp.fit(X[~teste], y[~teste])
acc_mlp = accuracy_score(y[teste], mlp.predict(X[teste]))
print(f"MLP (28 atributos -> 64 -> 32 -> {NCLASSES}): exatidão = {100 * acc_mlp:.2f} %")


# 2. CNN -------------------------------------------------------------------
class CNN(nn.Module):
    def __init__(self, n=NCLASSES):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),     # 32 -> 16
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),    # 16 -> 8
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1))
        self.c = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, n))

    def forward(self, x):
        return self.c(self.f(x))


def tensor(p):
    return torch.tensor(p, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0


def aumentar(xb):
    """Aumento de dados: giros de 90 graus e espelhamento."""
    k = int(torch.randint(0, 4, (1,)))
    xb = torch.rot90(xb, k, (2, 3))
    return torch.flip(xb, (3,)) if torch.rand(1) < 0.5 else xb


Xtr, ytr = tensor(P[~teste]), torch.tensor(y[~teste] - 1)
Xte, yte = tensor(P[teste]), torch.tensor(y[teste] - 1)
net = CNN()
opt = torch.optim.Adam(net.parameters(), 1e-3)
perda = nn.CrossEntropyLoss()
hist = []
t0 = time.time()
for ep in range(15):
    net.train()
    ordem = torch.randperm(len(ytr))
    soma = 0.0
    for i in range(0, len(ordem), 64):
        b = ordem[i:i + 64]
        opt.zero_grad()
        L = perda(net(aumentar(Xtr[b])), ytr[b])
        L.backward()
        opt.step()
        soma += L.item() * len(b)
    net.eval()
    with torch.no_grad():
        acc_tr = (net(Xtr).argmax(1) == ytr).float().mean().item()
        acc_te = (net(Xte).argmax(1) == yte).float().mean().item()
    hist.append((soma / len(ytr), acc_tr, acc_te))
    print(f"  época {ep + 1:2d}: perda = {hist[-1][0]:.4f} | treino = {100 * acc_tr:.2f} % | teste = {100 * acc_te:.2f} %")
print(f"CNN treinada em {time.time() - t0:.1f} s | parâmetros = {sum(p.numel() for p in net.parameters())}")
torch.save(net.state_dict(), f"{RESULTADOS}/cnn_patches.pt")

# 3. Mapa por janela deslizante ---------------------------------------------
nome = "tile_r03_c03.png"
rgb, cls, _ = carregar_tile(nome)
passo, tam = 8, 32
pad = np.pad(rgb, ((tam // 2, tam // 2), (tam // 2, tam // 2), (0, 0)), mode="reflect")
jan = np.array([pad[i:i + tam, j:j + tam] for i in range(0, 512, passo) for j in range(0, 512, passo)])
with torch.no_grad():
    pr = net(tensor(jan)).argmax(1).numpy() + 1
mapa = np.kron(pr.reshape(512 // passo, 512 // passo), np.ones((passo, passo), int))
print(f"Mapa CNN em {nome}: concordância com a referência = {100 * (mapa == cls).mean():.2f} %")

fig, ax = plt.subplots(1, 4, figsize=(17, 4.3))
h = np.array(hist)
ax[0].plot(range(1, 16), h[:, 0], "k-o", ms=4)
ax[0].set_xlabel("Época"); ax[0].set_ylabel("Perda (entropia cruzada)"); ax[0].set_title("(a) Perda no treino")
ax[1].plot(range(1, 16), 100 * h[:, 1], "o-", ms=4, label="Treino")
ax[1].plot(range(1, 16), 100 * h[:, 2], "s-", ms=4, label="Teste")
ax[1].axhline(100 * acc_mlp, color="gray", ls="--", label="MLP (teste)")
ax[1].set_xlabel("Época"); ax[1].set_ylabel("Exatidão (%)"); ax[1].legend(); ax[1].set_title("(b) Exatidão da CNN")
mostrar_classes(ax[2], cls, "(c) Referência")
mostrar_classes(ax[3], mapa, f"(d) CNN - janela deslizante ({100 * (mapa == cls).mean():.1f} %)")
legenda_figura(fig, y=-0.2)
salvar(fig, "fig07_redes_neurais.png")

# filtros aprendidos na 1a camada
w = net.f[0].weight.detach().numpy()
fig, ax = plt.subplots(2, 8, figsize=(10, 2.8))
for a, k in zip(ax.ravel(), w):
    k = (k - k.min()) / (k.max() - k.min() + 1e-9)
    a.imshow(k.transpose(1, 2, 0), interpolation="nearest"); a.axis("off")
fig.suptitle("Filtros 3 x 3 aprendidos pela primeira camada convolucional")
salvar(fig, "fig07_filtros_cnn.png")
