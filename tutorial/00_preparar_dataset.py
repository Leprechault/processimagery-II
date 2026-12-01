# -*- coding: utf-8 -*-
"""
Processamento Digital de Imagens II - IFMT Campus Cáceres
Docente: Prof. Alexandre dos Santos

Tutorial 00 (parte 2) - Preparação do dataset depois da captura de tela no QGIS

Execute depois de 00_capturar_telas_qgis.py (que roda dentro do QGIS). Este script:
  - gera mascaras/tile_rXX_cYY.png com a classe de referência de cada pixel
    (MapBiomas Coleção 10, 2024, convertido para a legenda da disciplina);
  - confere cada captura da tela contra o arquivo original: aplica às bandas B4, B3 e B2 o mesmo
    esticamento usado no QGIS e mede a diferença pixel a pixel;
  - grava metadados.csv e classes.csv.
"""
import csv
import glob
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pdi2_utils import DATASETS, FONTE, NOMES, CORES, MAPBIOMAS, PIXEL_M, ler_raster, remapear_mapbiomas

est = json.load(open(os.path.join(DATASETS, "esticamento_qgis.json"), encoding="utf-8"))
lo = np.array(est["minimo"])[:, None, None]
hi = np.array(est["maximo"])[:, None, None]
os.makedirs(os.path.join(DATASETS, "mascaras"), exist_ok=True)
meta, difs = [], []
for b in sorted(glob.glob(os.path.join(FONTE, "s2_blocos", "s2_r*_c*.tif"))):
    rc = os.path.basename(b)[3:10]
    nome = f"tile_{rc}.png"
    a, perfil = ler_raster(b)
    # mesmo esticamento linear do QGIS, com o valor truncado para inteiro de 8 bits como na tela
    orig = (np.clip((a[[2, 1, 0]] - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8).transpose(1, 2, 0).astype(float)
    tela = np.asarray(Image.open(os.path.join(DATASETS, "tiles", nome)).convert("RGB")).astype(float)
    dif = np.abs(tela - orig)
    mb, _ = ler_raster(os.path.join(FONTE, "mapbiomas_blocos", f"mapbiomas_{rc}.tif"))
    Image.fromarray(remapear_mapbiomas(mb[0])).save(os.path.join(DATASETS, "mascaras", nome))
    t = perfil["transform"]
    meta.append([nome, int(rc[1:3]), int(rc[5:7]), t.c, t.f, PIXEL_M, round(float(dif.mean()), 4),
                 int(dif.max())])
    difs.append(dif.mean())
    print(f"  {nome}: diferença média captura do QGIS x arquivo = {dif.mean():.3f} níveis digitais")

with open(os.path.join(DATASETS, "metadados.csv"), "w", newline="", encoding="utf-8") as f:
    wr = csv.writer(f)
    wr.writerow(["arquivo", "linha", "coluna", "x_noroeste_m", "y_noroeste_m", "pixel_m",
                 "dif_media_captura", "dif_max_captura"])
    wr.writerows(meta)
with open(os.path.join(DATASETS, "classes.csv"), "w", newline="", encoding="utf-8") as f:
    wr = csv.writer(f)
    wr.writerow(["id", "classe", "cor", "codigos_mapbiomas"])
    for k, n in NOMES.items():
        wr.writerow([k, n, CORES[k], " ".join(str(c) for c, v in MAPBIOMAS.items() if v == k)])
print(f"Diferença média entre a captura do QGIS e o arquivo: {np.mean(difs):.3f} níveis digitais "
      f"(máximo entre os recortes: {np.max(difs):.3f})")
