# -*- coding: utf-8 -*-
"""
Processamento Digital de Imagens II - IFMT Campus Cáceres
Docente: Alexandre dos Santos

Tutorial 00 - Criação do dataset por captura de tela (print-screen) com imagens REAIS

As imagens reais de Cáceres (MT), baixadas pelo script 00a (pasta datasets/fonte), são
mostradas numa janela da própria máquina e fotografadas com PIL.ImageGrab:

  tiles/tile_rXX_cYY.png    48 recortes de 512 x 512 pixels do Sentinel-2 (19/07/2024, cor verdadeira,
                            10 m) capturados da tela
  mascaras/tile_rXX_cYY.png classe de referência de cada pixel (MapBiomas Coleção 10, 2024,
                            convertido para a legenda da disciplina)
  telas_sig/tela_XX.png     capturas de uma janela tipo SIG com recortes, legenda e escala
  telas_drone/voo_XXXX.png  capturas das fotos do drone sobre a pastagem do IFMT e do
                            ortomosaico das parcelas experimentais de forrageiras
  telas_radar/*.png         capturas de composições coloridas do radar NISAR (banda L)
  metadados.csv             posição de cada recorte e diferença entre o desenhado e o capturado
  classes.csv               legenda e correspondência com o MapBiomas

Uso:  python 00_capturar_telas_reais.py
Não mexa no mouse durante a execução: janelas vão abrir e fechar sozinhas.
"""
import csv
import ctypes
import glob
import os
import sys
import time

import numpy as np
from PIL import Image, ImageGrab, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pdi2_utils import (DATASETS, FONTE, NOMES, CORES, MAPBIOMAS, TAM, PIXEL_M, ler_raster,
                        remapear_mapbiomas, esticar)


class Capturador:
    """Abre uma janela sem borda, desenha a imagem e faz o print da área."""

    def __init__(self, x0=200, y0=60):
        try:  # sem isso o Windows escala a janela e a captura sai distorcida
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            pass
        import tkinter as tk
        from PIL import ImageTk
        self.ImageTk = ImageTk
        self.root = tk.Tk()
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.x0, self.y0 = x0, y0
        self.lbl = tk.Label(self.root, bd=0, highlightthickness=0)
        self.lbl.pack()

    def capturar(self, arr, espera=0.25):
        h, w = arr.shape[:2]
        self.root.geometry(f"{w}x{h}+{self.x0}+{self.y0}")
        foto = self.ImageTk.PhotoImage(Image.fromarray(arr))
        self.lbl.configure(image=foto, width=w, height=h)
        self.lbl.image = foto
        self.root.update()
        time.sleep(espera)
        self.root.update()
        x, y = self.lbl.winfo_rootx(), self.lbl.winfo_rooty()
        return np.asarray(ImageGrab.grab(bbox=(x, y, x + w, y + h)).convert("RGB"))

    def fechar(self):
        self.root.destroy()


def hex2rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def tela_sig(rgb, titulo, rodape, fonte):
    W, H = 1000, 700
    tela = Image.new("RGB", (W, H), (240, 240, 240))
    d = ImageDraw.Draw(tela)
    d.rectangle([0, 0, W, 30], fill=(45, 62, 80))
    d.text((10, 6), titulo, fill=(255, 255, 255), font=fonte)
    d.rectangle([0, 30, W, 58], fill=(225, 225, 225))
    for i, b in enumerate(["Abrir", "Zoom +", "Zoom -", "Pan", "Medir", "Classificar"]):
        d.rectangle([8 + i * 95, 34, 96 + i * 95, 54], outline=(150, 150, 150), fill=(250, 250, 250))
        d.text((14 + i * 95, 36), b, fill=(30, 30, 30), font=fonte)
    tela.paste(Image.fromarray(rgb), (14, 72))
    d.rectangle([13, 71, 14 + rgb.shape[1], 72 + rgb.shape[0]], outline=(0, 0, 0))
    x0 = 560
    d.text((x0, 76), "Legenda (MapBiomas 2024)", fill=(0, 0, 0), font=fonte)
    for i, (k, nome) in enumerate(NOMES.items()):
        d.rectangle([x0, 104 + i * 30, x0 + 26, 122 + i * 30], fill=hex2rgb(CORES[k]), outline=(0, 0, 0))
        d.text((x0 + 36, 104 + i * 30), nome, fill=(0, 0, 0), font=fonte)
    d.line([x0, 360, x0 + 250, 360], fill=(0, 0, 0), width=3)
    d.text((x0, 366), "0                1,25              2,5 km", fill=(0, 0, 0), font=fonte)
    d.polygon([(x0 + 330, 320), (x0 + 345, 360), (x0 + 315, 360)], fill=(0, 0, 0))
    d.text((x0 + 324, 364), "N", fill=(0, 0, 0), font=fonte)
    d.rectangle([0, H - 26, W, H], fill=(225, 225, 225))
    d.text((10, H - 22), rodape, fill=(30, 30, 30), font=fonte)
    return np.asarray(tela)


def main():
    for sub in ["tiles", "mascaras", "telas_sig", "telas_drone", "telas_radar"]:
        os.makedirs(os.path.join(DATASETS, sub), exist_ok=True)
    with open(os.path.join(DATASETS, "classes.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["id", "classe", "cor", "codigos_mapbiomas"])
        for k, n in NOMES.items():
            wr.writerow([k, n, CORES[k], " ".join(str(c) for c, v in MAPBIOMAS.items() if v == k)])

    # cor verdadeira com um único esticamento para toda a cena (blocos comparáveis entre si)
    blocos = sorted(glob.glob(os.path.join(FONTE, "s2_blocos", "s2_r*_c*.tif")))
    amostra = np.concatenate([ler_raster(b)[0][[2, 1, 0], ::8, ::8].reshape(3, -1) for b in blocos], axis=1)
    lo = np.percentile(amostra, 1, axis=1)[:, None, None]
    hi = np.percentile(amostra, 99, axis=1)[:, None, None]

    cap = Capturador()
    meta = []
    try:
        fonte = ImageFont.truetype("arial.ttf", 14)
    except OSError:
        fonte = ImageFont.load_default()
    try:
        for b in blocos:
            rc = os.path.basename(b)[3:10]
            nome = f"tile_{rc}.png"
            a, perfil = ler_raster(b)
            rgb = (np.clip((a[[2, 1, 0]] - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8).transpose(1, 2, 0)
            shot = cap.capturar(rgb)
            dif = np.abs(shot.astype(int) - rgb.astype(int))
            Image.fromarray(shot).save(os.path.join(DATASETS, "tiles", nome))
            mb, _ = ler_raster(os.path.join(FONTE, "mapbiomas_blocos", f"mapbiomas_{rc}.tif"))
            Image.fromarray(remapear_mapbiomas(mb[0])).save(os.path.join(DATASETS, "mascaras", nome))
            t = perfil["transform"]
            meta.append([nome, int(rc[1:3]), int(rc[5:7]), t.c, t.f, PIXEL_M, round(float(dif.mean()), 4), int(dif.max())])
            print(f"  {nome}  diferença média tela x original = {dif.mean():.3f}")

        # janelas tipo SIG com recortes reais
        for i, b in enumerate(blocos[::4]):
            a, perfil = ler_raster(b)
            rgb = (np.clip((a[[2, 1, 0]] - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8).transpose(1, 2, 0)
            t = perfil["transform"]
            rod = f"Sentinel-2 L2A 19/07/2024 | canto NO: E {t.c:.0f} m, N {t.f:.0f} m | WGS 84 / UTM 21S | pixel 10 m"
            shot = cap.capturar(tela_sig(rgb, f"Visualizador SIG - Cáceres (MT) - bloco {os.path.basename(b)[3:10]}", rod, fonte))
            Image.fromarray(shot).save(os.path.join(DATASETS, "telas_sig", f"tela_{i:02d}.png"))
            print(f"  tela_{i:02d}.png")

        # fotos do drone (pastagem do IFMT), reduzidas para caber na tela
        for j in sorted(glob.glob(os.path.join(FONTE, "drone_pastagem_ifmt", "voo_*_RGB.jpg"))):
            im = Image.open(j).convert("RGB")
            im.thumbnail((1320, 990))
            k = os.path.basename(j)[4:8]
            Image.fromarray(cap.capturar(np.asarray(im))).save(os.path.join(DATASETS, "telas_drone", f"voo_{k}.png"))
            print(f"  voo_{k}.png")

        # ortomosaico das parcelas experimentais de forrageiras (drone RGB, reduzido para a tela)
        om = Image.open(os.path.join(FONTE, "drone_parcelas", "ortomosaico_parcelas_5cm.png"))
        fundo = Image.new("RGB", om.size, (255, 255, 255))
        fundo.paste(om, mask=om.split()[3])
        fundo.thumbnail((900, 980))
        Image.fromarray(cap.capturar(np.asarray(fundo))).save(os.path.join(DATASETS, "telas_drone", "ortomosaico_parcelas.png"))
        print("  ortomosaico_parcelas.png")

        # composições coloridas do NISAR (R = HH, G = HV, B = HH - HV)
        for n in sorted(glob.glob(os.path.join(FONTE, "nisar", "*.tif"))):
            a, _ = ler_raster(n)
            hh, hv = a[0, ::2, ::2] / 100.0, a[1, ::2, ::2] / 100.0
            comp = np.dstack([esticar(hh), esticar(hv), esticar(hh - hv)])
            nome = os.path.basename(n).replace(".tif", ".png")
            Image.fromarray(cap.capturar(comp)).save(os.path.join(DATASETS, "telas_radar", nome))
            print(f"  {nome}")
    finally:
        cap.fechar()

    with open(os.path.join(DATASETS, "metadados.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["arquivo", "linha", "coluna", "x_noroeste_m", "y_noroeste_m", "pixel_m",
                     "dif_media_captura", "dif_max_captura"])
        wr.writerows(meta)
    cls = np.concatenate([np.asarray(Image.open(os.path.join(DATASETS, "mascaras", m[0]))).ravel() for m in meta])
    cont = np.bincount(cls, minlength=len(NOMES) + 1)
    print("Proporção das classes de referência:")
    for k, n in NOMES.items():
        print(f"  {n:<22} {100 * cont[k] / cls.size:6.2f} %")
    print(f"  sem classe             {100 * cont[0] / cls.size:6.2f} %")


if __name__ == "__main__":
    sys.exit(main())
