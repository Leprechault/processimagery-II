# -*- coding: utf-8 -*-
"""
Processamento Digital de Imagens II - IFMT Campus Cáceres
Docente: Prof. Alexandre dos Santos

Tutorial 00 (parte 1) - Visualização no QGIS e captura de tela (print-screen)

Este script roda DENTRO do QGIS (testado no QGIS 3.22.6 LTR). Ele abre as imagens reais de
Cáceres (pasta datasets/fonte) no mapa do QGIS e fotografa a tela:

  tiles/tile_rXX_cYY.png    48 recortes do Sentinel-2 (cor verdadeira, B4-B3-B2) mostrados no mapa
                            do QGIS com tamanho fixo de 512 x 512 pixels: 1 pixel da tela = 1 pixel de 10 m
  telas_qgis/tela_XX.png    capturas da janela inteira do QGIS (painel de camadas, legenda, mapa)
  telas_radar/*.png         mapa do QGIS com o NISAR banda L (R = HH, G = HV, B = HH)
  telas_drone/*.png         mapa do QGIS com o ortomosaico das parcelas e as fotos do drone

Depois, fora do QGIS, execute 00_preparar_dataset.py para gerar as máscaras de referência
(MapBiomas), os metadados e a conferência de cada captura.

Como executar (Prompt de Comando):
  "C:\\Program Files\\QGIS 3.22.6\\bin\\qgis-ltr.bat" --nologo --noplugins --code CAMINHO\\tutorial\\00_capturar_telas_qgis.py
ou, com o QGIS aberto: Complementos > Terminal Python > Mostrar editor > abrir este arquivo > Executar.
Não mexa no mouse durante a execução. O andamento fica em resultados/captura_qgis.log.
"""
import glob
import json
import os
import time

import numpy as np
from osgeo import gdal
from qgis.core import (QgsProject, QgsRasterLayer, QgsMultiBandColorRenderer, QgsContrastEnhancement,
                       QgsPalettedRasterRenderer, QgsCoordinateReferenceSystem)
from qgis.utils import iface
from qgis.PyQt.QtCore import QSize, QTimer
from qgis.PyQt.QtGui import QColor
from qgis.PyQt.QtWidgets import QApplication, QFrame

gdal.PushErrorHandler("CPLQuietErrorHandler")
try:
    AQUI = os.path.dirname(os.path.abspath(__file__))
except NameError:
    # com "--code", o QGIS executa o arquivo sem definir __file__: o caminho vem dos argumentos
    _args = list(QApplication.arguments())
    AQUI = (os.path.dirname(os.path.abspath(_args[_args.index("--code") + 1])) if "--code" in _args
            else os.getcwd())          # Terminal Python: abrir o QGIS a partir da pasta tutorial
DATASETS = os.path.join(AQUI, "..", "datasets")
FONTE = os.path.join(DATASETS, "fonte")
TAM = 512
CORES = {1: "#2532e4", 2: "#1f8d49", 3: "#7dc975", 4: "#d6bc74", 5: "#edde8e", 6: "#e974ed", 7: "#d4271e"}
NOMES = {1: "Água", 2: "Floresta", 3: "Savana", 4: "Campo natural", 5: "Pastagem",
         6: "Agricultura", 7: "Urbano e não vegetado"}
MAPBIOMAS = {33: 1, 31: 1, 3: 2, 6: 2, 4: 3, 12: 4, 11: 4, 50: 4, 15: 5, 21: 5,
             39: 6, 41: 6, 20: 6, 40: 6, 62: 6, 46: 6, 47: 6, 48: 6, 35: 6, 9: 6,
             24: 7, 25: 7, 29: 7, 30: 7, 23: 7}

canvas = iface.mapCanvas()
projeto = QgsProject.instance()
os.makedirs(os.path.join(AQUI, "..", "resultados"), exist_ok=True)
_LOG = open(os.path.join(AQUI, "..", "resultados", "captura_qgis.log"), "w", encoding="utf-8")


def log(*a):
    _LOG.write(" ".join(str(x) for x in a) + "\n")
    _LOG.flush()


def esperar(seg=0.4):
    """Deixa o QGIS terminar de desenhar o mapa antes do print."""
    canvas.refresh()
    canvas.waitWhileRendering()
    t0 = time.time()
    while time.time() - t0 < seg:
        QApplication.processEvents()
        time.sleep(0.02)


def print_tela(widget, caminho, larg=None, alt=None):
    """Captura de tela da área ocupada por um widget, recortada da janela do QGIS, gravada em PNG."""
    janela = iface.mainWindow()
    p = widget.mapTo(janela, widget.rect().topLeft()) if widget is not janela else widget.rect().topLeft()
    larg = larg or widget.width()
    alt = alt or widget.height()
    os.makedirs(os.path.dirname(caminho), exist_ok=True)
    pix = janela.windowHandle().screen().grabWindow(int(janela.winId()), p.x(), p.y(), larg, alt)
    pix.save(caminho, "PNG")
    return pix.width(), pix.height()


def camada_rgb(caminho, nome, bandas, lo, hi):
    """Camada raster em composição colorida com esticamento linear fixo entre lo e hi."""
    lyr = QgsRasterLayer(caminho, nome)
    r = QgsMultiBandColorRenderer(lyr.dataProvider(), *bandas)
    for k, set_ce in enumerate([r.setRedContrastEnhancement, r.setGreenContrastEnhancement, r.setBlueContrastEnhancement]):
        ce = QgsContrastEnhancement(lyr.dataProvider().dataType(bandas[k]))
        ce.setContrastEnhancementAlgorithm(QgsContrastEnhancement.StretchToMinimumMaximum)
        ce.setMinimumValue(float(lo[k]))
        ce.setMaximumValue(float(hi[k]))
        set_ce(ce)
    lyr.setRenderer(r)
    return lyr


def camada_mapbiomas(caminho, nome):
    lyr = QgsRasterLayer(caminho, nome)
    classes = [QgsPalettedRasterRenderer.Class(cod, QColor(CORES[k]), f"{NOMES[k]} ({cod})")
               for cod, k in sorted(MAPBIOMAS.items())]
    lyr.setRenderer(QgsPalettedRasterRenderer(lyr.dataProvider(), 1, classes))
    return lyr


def mostrar(lyr, crs=True, seg=0.4):
    projeto.addMapLayer(lyr)
    canvas.setDestinationCrs(lyr.crs() if crs else QgsCoordinateReferenceSystem())
    canvas.setExtent(lyr.extent())
    esperar(seg)


def capturar():
    blocos = sorted(glob.glob(os.path.join(FONTE, "s2_blocos", "s2_r*_c*.tif")))
    # esticamento único para a cena inteira (percentis 1 e 99 de B4, B3, B2)
    amostra = []
    for b in blocos:
        ds = gdal.Open(b)
        amostra.append(np.stack([ds.GetRasterBand(i).ReadAsArray()[::8, ::8].ravel() for i in (3, 2, 1)]))
        ds = None
    amostra = np.concatenate(amostra, axis=1)
    lo, hi = np.percentile(amostra, 1, axis=1), np.percentile(amostra, 99, axis=1)
    with open(os.path.join(DATASETS, "esticamento_qgis.json"), "w", encoding="utf-8") as f:
        json.dump({"bandas": ["B4", "B3", "B2"], "minimo": lo.tolist(), "maximo": hi.tolist()}, f)
    log("esticamento", lo, hi)

    iface.mainWindow().showMaximized()
    projeto.setCrs(QgsCoordinateReferenceSystem("EPSG:32721"))
    canvas.setCanvasColor(QColor(255, 255, 255))
    canvas.setFrameShape(QFrame.NoFrame)          # sem a moldura de 1 pixel: o mapa ocupa os 512 x 512 pixels
    esperar(1.5)                                  # a janela termina de maximizar antes do primeiro print

    # 1. recortes com o mapa em 512 x 512 pixels
    canvas.setFixedSize(QSize(TAM, TAM))
    esperar(1.0)
    aquec = camada_rgb(blocos[0], "aquecimento", (3, 2, 1), lo, hi)   # o primeiro desenho do QGIS é mais lento
    mostrar(aquec, seg=2.0)
    projeto.removeMapLayer(aquec.id())
    for b in blocos:
        rc = os.path.basename(b)[3:10]
        lyr = camada_rgb(b, f"Sentinel-2 {rc}", (3, 2, 1), lo, hi)
        mostrar(lyr)
        w, h = print_tela(canvas.viewport(), os.path.join(DATASETS, "tiles", f"tile_{rc}.png"), TAM, TAM)
        projeto.removeMapLayer(lyr.id())
        log(f"  tile_{rc}.png {w}x{h}")

    # 2. janela inteira do QGIS com Sentinel-2 e MapBiomas no painel de camadas
    canvas.setMinimumSize(QSize(0, 0))
    canvas.setMaximumSize(QSize(16777215, 16777215))
    QApplication.processEvents()
    for i, b in enumerate(blocos[::4]):
        rc = os.path.basename(b)[3:10]
        mb = camada_mapbiomas(os.path.join(FONTE, "mapbiomas_blocos", f"mapbiomas_{rc}.tif"), f"MapBiomas 2024 {rc}")
        projeto.addMapLayer(mb)
        s2 = camada_rgb(b, f"Sentinel-2 L2A 19/07/2024 {rc}", (3, 2, 1), lo, hi)
        mostrar(s2, seg=0.8)
        print_tela(iface.mainWindow(), os.path.join(DATASETS, "telas_qgis", f"tela_{i:02d}.png"))
        if i == 0:   # posição do mapa dentro da tela, usada no tutorial 01 para recortar o mapa da captura
            p = canvas.viewport().mapTo(iface.mainWindow(), canvas.viewport().rect().topLeft())
            with open(os.path.join(DATASETS, "telas_qgis", "posicao_mapa.json"), "w", encoding="utf-8") as f:
                json.dump({"x": p.x(), "y": p.y(), "largura": canvas.viewport().width(),
                           "altura": canvas.viewport().height()}, f)
        projeto.removeMapLayer(s2.id())
        projeto.removeMapLayer(mb.id())
        log(f"  tela_{i:02d}.png")

    # 3. NISAR banda L
    for n in sorted(glob.glob(os.path.join(FONTE, "nisar", "*.tif"))):
        lyr = camada_rgb(n, os.path.basename(n), (1, 2, 1), (-2000, -2800, -2000), (0, -800, 0))
        mostrar(lyr, seg=0.8)
        print_tela(canvas.viewport(), os.path.join(DATASETS, "telas_radar", os.path.basename(n).replace(".tif", ".png")))
        projeto.removeMapLayer(lyr.id())
        log("  radar", os.path.basename(n))

    # 4. drone: ortomosaico das parcelas e fotos do voo sobre a pastagem do IFMT
    for j in [os.path.join(FONTE, "drone_parcelas", "ortomosaico_parcelas_5cm.png")] + \
            sorted(glob.glob(os.path.join(FONTE, "drone_pastagem_ifmt", "voo_*_RGB.jpg"))):
        lyr = QgsRasterLayer(j, os.path.basename(j))
        mostrar(lyr, crs=False, seg=0.8)
        nome = "ortomosaico_parcelas.png" if "ortomosaico" in j else os.path.basename(j)[:8] + ".png"
        print_tela(canvas.viewport(), os.path.join(DATASETS, "telas_drone", nome))
        projeto.removeMapLayer(lyr.id())
        log("  drone", nome)
    log("Capturas concluídas.")


try:
    capturar()
except Exception as e:
    import traceback
    log("ERRO:", e, traceback.format_exc())
_LOG.close()
if "--code" in list(QApplication.arguments()):
    projeto.clear()
    projeto.setDirty(False)
    QTimer.singleShot(500, iface.actionExit().trigger)
