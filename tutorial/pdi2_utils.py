# -*- coding: utf-8 -*-
"""
Funções de apoio usadas por todos os tutoriais da disciplina.
Dados reais de Cáceres (MT): Sentinel-2 L2A de 19/07/2024 capturado por print-screen,
referência MapBiomas Coleção 10 (2024), Landsat, Sentinel-1, NISAR e drone (pastagem do IFMT).
Processamento Digital de Imagens II - IFMT Campus Cáceres
Docente: Prof. Alexandre dos Santos
"""
import glob
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from PIL import Image
from scipy import ndimage as ndi
from skimage import color
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

AQUI = os.path.dirname(os.path.abspath(__file__))
# Pastas padrão; podem ser trocadas pelas variáveis de ambiente PDI2_DATASETS e PDI2_SAIDA
# (útil para trabalhar com outro recorte ou outra data sem apagar o dataset original)
DATASETS = os.environ.get("PDI2_DATASETS", os.path.join(AQUI, "..", "datasets"))
_SAIDA = os.environ.get("PDI2_SAIDA", os.path.join(AQUI, ".."))
FIGURAS = os.path.join(_SAIDA, "figuras")
RESULTADOS = os.path.join(_SAIDA, "resultados")
os.makedirs(FIGURAS, exist_ok=True)
os.makedirs(RESULTADOS, exist_ok=True)

TAM = 512
PIXEL_M = 10.0
FONTE = os.path.join(DATASETS, "fonte")
# Legenda da disciplina e correspondência com as classes do MapBiomas Coleção 10
NOMES = {1: "Água", 2: "Floresta", 3: "Savana", 4: "Campo natural", 5: "Pastagem",
         6: "Agricultura", 7: "Urbano e não vegetado"}
CORES = {1: "#2532e4", 2: "#1f8d49", 3: "#7dc975", 4: "#d6bc74", 5: "#edde8e",
         6: "#e974ed", 7: "#d4271e"}
MAPBIOMAS = {33: 1, 31: 1, 3: 2, 6: 2, 4: 3, 12: 4, 11: 4, 50: 4, 15: 5, 21: 5,
             39: 6, 41: 6, 20: 6, 40: 6, 62: 6, 46: 6, 47: 6, 48: 6, 35: 6, 9: 6,
             24: 7, 25: 7, 29: 7, 30: 7, 23: 7}
NCLASSES = len(NOMES)
CLASSES = list(range(1, NCLASSES + 1))
CMAP = ListedColormap([CORES[k] for k in CLASSES])
NORM = BoundaryNorm(np.arange(0.5, NCLASSES + 1.5, 1), NCLASSES)

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 12,
    "axes.titlesize": 12,
    "axes.labelsize": 12,
    "legend.fontsize": 12,
    "figure.dpi": 100,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


# ----------------------------------------------------------------------
# Leitura do dataset
# ----------------------------------------------------------------------
def listar_tiles():
    """Lista os nomes dos recortes capturados (tile_rXX_cYY.png)."""
    return sorted(os.path.basename(f) for f in glob.glob(os.path.join(DATASETS, "tiles", "tile_*.png")))


def linha_coluna(nome):
    return int(nome[6:8]), int(nome[10:12])


def carregar_tile(nome):
    """Devolve (rgb uint8 HxWx3 capturado da tela, classe uint8 HxW do MapBiomas, None)."""
    rgb = np.asarray(Image.open(os.path.join(DATASETS, "tiles", nome)).convert("RGB"))
    cls = np.asarray(Image.open(os.path.join(DATASETS, "mascaras", nome)))
    return rgb, cls, None


def eh_teste(nome):
    """Divisão espacial fixa: um a cada três recortes (em diagonal) fica para teste."""
    r, c = linha_coluna(nome)
    return (r + c) % 3 == 0


def montar_mosaico(arrays, nomes):
    """Monta o mosaico 6 x 8 a partir de uma lista de arrays por recorte."""
    rc = [linha_coluna(n) for n in nomes]
    nl = max(r for r, _ in rc) + 1
    nc = max(c for _, c in rc) + 1
    a0 = arrays[0]
    out = np.zeros((nl * TAM, nc * TAM) + a0.shape[2:], a0.dtype)
    for a, (r, c) in zip(arrays, rc):
        out[r * TAM:(r + 1) * TAM, c * TAM:(c + 1) * TAM] = a
    return out


# ----------------------------------------------------------------------
# Atributos de pixel
# ----------------------------------------------------------------------
def atributos_pixel_ms(rgb, s2, janela=7):
    """Atributos da captura (13) + bandas do Sentinel-2 e índices NDVI, NDWI e NDBI (9)."""
    A, nomes = atributos_pixel(rgb, janela)
    b, g, r, nir, sw1, sw2 = s2
    extra = [b, g, r, nir, sw1, sw2, (nir - r) / (nir + r + 1e-6), (g - nir) / (g + nir + 1e-6),
             (sw1 - nir) / (sw1 + nir + 1e-6)]
    return (np.concatenate([A, np.stack(extra, axis=-1).astype(np.float32)], axis=-1),
            nomes + ["S2_B2", "S2_B3", "S2_B4", "S2_B8", "S2_B11", "S2_B12", "NDVI", "NDWI", "NDBI"])


def exgr(rgb):
    """ExGR = ExG - ExR (Meyer e Neto, 2008): planta quando ExGR > 0."""
    f = rgb.astype(np.float32)
    s = f.sum(axis=2) + 1e-6
    r, g, b = f[..., 0] / s, f[..., 1] / s, f[..., 2] / s
    return (2 * g - r - b) - (1.4 * r - g)


def indices_rgb(rgb):
    """Índices de vegetação no visível: ExG e VARI, mais brilho."""
    f = rgb.astype(np.float32)
    s = f.sum(axis=2) + 1e-6
    r, g, b = f[..., 0] / s, f[..., 1] / s, f[..., 2] / s
    exg = 2 * g - r - b
    R, G, B = f[..., 0], f[..., 1], f[..., 2]
    vari = (G - R) / (G + R - B + 1e-6)
    vari = np.clip(vari, -1, 1)
    brilho = f.mean(axis=2) / 255.0
    return exg, vari, brilho


def atributos_pixel(rgb, janela=7):
    """Pilha de atributos por pixel: RGB, HSV, Lab, ExG, VARI, média e desvio local."""
    f = rgb.astype(np.float32) / 255.0
    hsv = color.rgb2hsv(f)
    lab = color.rgb2lab(f)
    exg, vari, brilho = indices_rgb(rgb)
    media = ndi.uniform_filter(brilho, janela)
    desvio = np.sqrt(np.maximum(ndi.uniform_filter(brilho ** 2, janela) - media ** 2, 0))
    camadas = [f[..., 0], f[..., 1], f[..., 2], hsv[..., 0], hsv[..., 1], hsv[..., 2],
               lab[..., 0] / 100, lab[..., 1] / 100, lab[..., 2] / 100, exg, vari, media, desvio]
    nomes = ["R", "G", "B", "H", "S", "V", "L*", "a*", "b*", "ExG", "VARI", "media_7x7", "desvio_7x7"]
    return np.stack(camadas, axis=-1).astype(np.float32), nomes


# ----------------------------------------------------------------------
# Patches (janelas) e atributos de textura
# ----------------------------------------------------------------------
def extrair_patches(rgb, cls, tam=32, passo=32, pureza_min=0.8):
    """Corta janelas tam x tam; rótulo = classe majoritária; descarta janelas mistas."""
    P, y = [], []
    for i in range(0, rgb.shape[0] - tam + 1, passo):
        for j in range(0, rgb.shape[1] - tam + 1, passo):
            m = cls[i:i + tam, j:j + tam]
            cont = np.bincount(m.ravel(), minlength=NCLASSES + 1)
            k = int(cont.argmax())
            if k == 0 or cont[k] / m.size < pureza_min:
                continue
            P.append(rgb[i:i + tam, j:j + tam])
            y.append(k)
    return np.array(P, np.uint8), np.array(y, np.int64)


NOMES_ATR_PATCH = (
    ["media_R", "media_G", "media_B", "desvio_R", "desvio_G", "desvio_B",
     "media_H", "media_S", "media_V", "media_ExG", "desvio_ExG", "media_VARI",
     "glcm_contraste", "glcm_dissimilaridade", "glcm_homogeneidade",
     "glcm_energia", "glcm_correlacao", "glcm_ASM"]
    + [f"lbp_{i}" for i in range(10)]
)


def atributos_patch(p):
    """Atributos espectrais, de textura GLCM (Haralick) e LBP de uma janela RGB."""
    f = p.astype(np.float32) / 255.0
    hsv = color.rgb2hsv(f)
    exg, vari, _ = indices_rgb(p)
    cinza = (color.rgb2gray(f) * 63).astype(np.uint8)
    glcm = graycomatrix(cinza, [1], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=64,
                        symmetric=True, normed=True)
    props = [graycoprops(glcm, k).mean() for k in
             ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]]
    lbp = local_binary_pattern((cinza * 4).astype(np.uint8), 8, 1, "uniform")
    hist, _ = np.histogram(lbp, bins=10, range=(0, 10), density=True)
    v = ([*f.reshape(-1, 3).mean(0), *f.reshape(-1, 3).std(0),
          *hsv.reshape(-1, 3).mean(0), exg.mean(), exg.std(), vari.mean()]
         + props + list(hist))
    return np.nan_to_num(np.array(v, np.float32))


def tabela_patches(tam=32, passo=32, pureza_min=0.8, verbose=True):
    """Extrai patches e atributos de todos os recortes; devolve dicionário."""
    import pandas as pd
    cache = os.path.join(RESULTADOS, f"patches_{tam}_{passo}.npz")
    if os.path.exists(cache):
        d = np.load(cache, allow_pickle=True)
        return {k: d[k] for k in d.files}
    P, Y, X, G = [], [], [], []
    for n in listar_tiles():
        rgb, cls, _ = carregar_tile(n)
        p, y = extrair_patches(rgb, cls, tam, passo, pureza_min)
        if len(y) == 0:
            continue
        P.append(p)
        Y.append(y)
        X.append(np.array([atributos_patch(q) for q in p]))
        G += [n] * len(y)
        if verbose:
            print(f"  {n}: {len(y)} janelas")
    d = {"P": np.concatenate(P), "y": np.concatenate(Y), "X": np.concatenate(X),
         "grupo": np.array(G), "nomes": np.array(NOMES_ATR_PATCH)}
    np.savez_compressed(cache, **d)
    pd.DataFrame(d["X"], columns=NOMES_ATR_PATCH).assign(classe=d["y"], recorte=d["grupo"]).to_csv(
        os.path.join(RESULTADOS, f"atributos_patches_{tam}.csv"), index=False)
    return d


# ----------------------------------------------------------------------
# Figuras
# ----------------------------------------------------------------------
def legenda_classes(ax, classes=CLASSES, **kw):
    from matplotlib.patches import Patch
    h = [Patch(facecolor=CORES[k], edgecolor="k", label=NOMES[k]) for k in classes]
    ax.legend(handles=h, **kw)


def mostrar_classes(ax, cls, titulo=""):
    ax.imshow(np.ma.masked_equal(cls, 0), cmap=CMAP, norm=NORM, interpolation="nearest")
    ax.set_title(titulo)
    ax.axis("off")


def salvar(fig, nome):
    caminho = os.path.join(FIGURAS, nome)
    fig.savefig(caminho)
    plt.close(fig)
    print("  figura:", caminho)
    return caminho


def legenda_figura(fig, classes=CLASSES, ncol=4, y=-0.06):
    """Legenda das classes centralizada abaixo da figura."""
    from matplotlib.patches import Patch
    h = [Patch(facecolor=CORES[k], edgecolor="k", label=NOMES[k]) for k in classes]
    fig.legend(handles=h, loc="lower center", ncol=ncol, frameon=False, bbox_to_anchor=(0.5, y))


# ----------------------------------------------------------------------
# Dados de origem (GeoTIFF): Sentinel-2, Landsat, SAR e drone
# ----------------------------------------------------------------------
BANDAS_S2 = ["B2", "B3", "B4", "B8", "B11", "B12"]   # azul, verde, vermelho, NIR, SWIR1, SWIR2


def ler_raster(caminho):
    """Lê um GeoTIFF e devolve (array bandas x linhas x colunas, perfil do rasterio)."""
    import rasterio
    with rasterio.open(caminho) as r:
        return r.read(), r.profile


def carregar_s2(nome):
    """Reflectância de superfície Sentinel-2 (0-1) do bloco 'tile_rXX_cYY.png' -> (6, 512, 512)."""
    a, _ = ler_raster(os.path.join(FONTE, "s2_blocos", "s2_" + nome[5:12] + ".tif"))
    return a.astype(np.float32) / 10000.0


def indice_normalizado(a, b):
    """(a - b) / (a + b), usado no NDVI, NDWI, NDBI etc."""
    return (a - b) / (a + b + 1e-6)


def remapear_mapbiomas(m):
    """Converte códigos do MapBiomas para a legenda da disciplina (0 = sem classe)."""
    out = np.zeros(m.shape, np.uint8)
    for cod, k in MAPBIOMAS.items():
        out[m == cod] = k
    return out


def esticar(a, p=(2, 98)):
    """Esticamento linear por percentis para visualização (0-255)."""
    lo, hi = np.nanpercentile(a, p)
    return (np.clip((a - lo) / (hi - lo + 1e-9), 0, 1) * 255).astype(np.uint8)


def carregar_drone(k):
    """Captura do drone (pastagem do IFMT): RGB (JPG) e bandas G, R, RE, NIR com correção
    radiométrica pelos metadados da câmera e do sensor de irradiância (reflectância relativa)."""
    d = os.path.join(FONTE, "drone_pastagem_ifmt")
    rgb = np.asarray(Image.open(os.path.join(d, f"voo_{k}_RGB.jpg")).convert("RGB"))
    import pandas as pd
    cal = pd.read_csv(os.path.join(d, "calibracao_radiometrica.csv"), dtype={"voo": str}).set_index(["voo", "banda"])
    ms = {}
    for b in ["G", "R", "RE", "NIR"]:
        dn = ler_raster(os.path.join(d, f"voo_{k}_MS_{b}.tif"))[0][0].astype(np.float32)
        c = cal.loc[(k, b)]
        # correção radiométrica DJI: (ND - nível de preto) / (ganho x exposição) x ajuste / irradiância
        norm = (dn - c.black_level) / (c.sensor_gain * c.exposure_us / 1e6)
        ms[b] = norm * c.sensor_gain_adjustment / c.irradiance
    return rgb, ms
