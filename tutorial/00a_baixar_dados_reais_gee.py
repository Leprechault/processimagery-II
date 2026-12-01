# -*- coding: utf-8 -*-
"""
Processamento Digital de Imagens II - IFMT Campus Cáceres
Docente: Prof. Alexandre dos Santos

Tutorial 00a - Download dos dados orbitais reais de Cáceres (MT) no Google Earth Engine

USO DO DOCENTE: os arquivos gerados já estão no repositório (datasets/fonte).
Para repetir o download é preciso uma conta no Google Earth Engine
(https://earthengine.google.com) e o pacote earthengine-api autenticado.

Área de estudo: retângulo de 40,96 km x 30,72 km centrado na cidade de Cáceres,
com o rio Paraguai, a área urbana, pastagens, remanescentes de cerrado e floresta e
o início da planície do Pantanal. Grade: UTM 21S (EPSG:32721), 10 m, 6 x 8 blocos de 512 pixels.

Produtos:
  - Sentinel-2 L2A (reflectância de superfície), 19/07/2024 (grânulo T21LVC, 0 % de nuvens), bandas B2 B3 B4 B8 B11 B12, 10 m, por bloco
  - MapBiomas Coleção 10, ano 2024 (mapa de referência), 10 m (vizinho mais próximo), por bloco
  - Landsat 5 TM (2004) e Landsat 9 OLI-2 (2024), reflectância de superfície Coleção 2, 30 m
  - Sentinel-1 GRD (VV e VH, dB), estação seca e estação cheia de 2024, 20 m
  - NISAR L2 GCOV banda L (HH e HV), passagens de 22/08/2026 (seca) e 26/11/2026 (início das chuvas), 20 m
  - NDVI mensal do Sentinel-2 em 2024 (mediana mensal), 60 m
"""
import os
import sys
import time
import requests
import ee
from pyproj import Transformer

PROJETO_EE = os.environ.get("EE_PROJECT", "secure-electron-303919")
SAIDA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "datasets", "fonte")
CRS = "EPSG:32721"
TAM, PIX, NL, NC = 512, 10, 6, 8

ee.Initialize(project=PROJETO_EE)
tr = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
cx, cy = tr.transform(-57.68, -16.07)
X0 = round((cx - NC * TAM * PIX / 2) / PIX) * PIX
Y1 = round((cy + NL * TAM * PIX / 2) / PIX) * PIX     # borda norte
X1, Y0 = X0 + NC * TAM * PIX, Y1 - NL * TAM * PIX
ROI = ee.Geometry.Rectangle([X0, Y0, X1, Y1], ee.Projection(CRS), False)


def baixar(img, caminho, escala, regiao=None, x0=X0, y1=Y1, larg=None, alt=None):
    """Baixa um GeoTIFF alinhado à grade (x0, y1) com pixel 'escala'."""
    if os.path.exists(caminho) and not os.environ.get("FORCAR"):
        return
    larg = larg or int((X1 - X0) / escala)
    alt = alt or int((Y1 - Y0) / escala)
    reg = ee.Geometry.Rectangle([x0, y1 - alt * escala, x0 + larg * escala, y1], ee.Projection(CRS), False)
    params = {"format": "GEO_TIFF", "crs": CRS, "crs_transform": [escala, 0, x0, 0, -escala, y1], "region": reg}
    for tent in range(5):
        try:
            url = img.getDownloadURL(params)
            r = requests.get(url, timeout=600)
            r.raise_for_status()
            with open(caminho, "wb") as f:
                f.write(r.content)
            print("  ok", os.path.basename(caminho), len(r.content) // 1024, "kB")
            return
        except Exception as e:
            print("  nova tentativa", os.path.basename(caminho), str(e)[:120])
            time.sleep(5 * (tent + 1))
    raise RuntimeError(caminho)


def main():
    for sub in ["s2_blocos", "mapbiomas_blocos", "landsat", "sentinel1", "nisar", "s2_ndvi_mensal"]:
        os.makedirs(os.path.join(SAIDA, sub), exist_ok=True)
    print(f"Grade UTM 21S: x {X0}-{X1}, y {Y0}-{Y1}")

    # Sentinel-2 L2A de uma única passagem: o grânulo T21LVC de 19/07/2024 cobre toda a área
    s2 = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(ROI)
          .filterDate("2024-07-19", "2024-07-20").filter(ee.Filter.eq("MGRS_TILE", "21LVC")).first())
    s2 = (ee.Image(s2)
          .select(["B2", "B3", "B4", "B8", "B11", "B12"]).toInt16())
    mb = ee.Image("projects/mapbiomas-public/assets/brazil/lulc/collection10/"
                  "mapbiomas_brazil_collection10_integration_v2").select("classification_2024").toUint8()
    for r in range(NL):
        for c in range(NC):
            x0, y1 = X0 + c * TAM * PIX, Y1 - r * TAM * PIX
            nome = f"r{r:02d}_c{c:02d}"
            baixar(s2, os.path.join(SAIDA, "s2_blocos", f"s2_{nome}.tif"), PIX, x0=x0, y1=y1, larg=TAM, alt=TAM)
            baixar(mb, os.path.join(SAIDA, "mapbiomas_blocos", f"mapbiomas_{nome}.tif"), PIX, x0=x0, y1=y1, larg=TAM, alt=TAM)

    # Landsat 5 (2004) e Landsat 9 (2024), estação seca, mediana sem nuvens, reflectância x 10000
    def ls_sr(colecao, b, ini, fim):
        def prep(i):
            qa = i.select("QA_PIXEL")
            ok = qa.bitwiseAnd(1 << 3).eq(0).And(qa.bitwiseAnd(1 << 4).eq(0))
            sr = i.select(b).multiply(0.0000275).add(-0.2).multiply(10000)
            return sr.updateMask(ok).rename(["B", "G", "R", "NIR", "SWIR1", "SWIR2"])
        return ee.ImageCollection(colecao).filterBounds(ROI).filterDate(ini, fim).map(prep).median().toInt16()
    baixar(ls_sr("LANDSAT/LT05/C02/T1_L2", ["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B7"], "2004-06-01", "2004-09-30"),
           os.path.join(SAIDA, "landsat", "landsat5_2004_seca.tif"), 30)
    baixar(ls_sr("LANDSAT/LC09/C02/T1_L2", ["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"], "2024-06-01", "2024-09-30"),
           os.path.join(SAIDA, "landsat", "landsat9_2024_seca.tif"), 30)

    # Sentinel-1 GRD (dB x 100): estação seca (julho) e cheia (março) de 2024
    for rot, ini, fim in [("seca", "2024-07-01", "2024-07-31"), ("cheia", "2024-03-01", "2024-03-31")]:
        s1 = (ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(ROI).filterDate(ini, fim)
              .filter(ee.Filter.eq("instrumentMode", "IW"))
              .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
              .select(["VV", "VH"]).median().multiply(100).toInt16())
        baixar(s1, os.path.join(SAIDA, "sentinel1", f"s1_{rot}_2024.tif"), 20)

    # NISAR L2 GCOV, banda L, frequência A: HH e HV (gama0 linear -> dB x 100); quadros vizinhos da mesma passagem são mosaicados
    col = ee.ImageCollection("NASA/NISAR/L2_GCOV_LSAR").filterBounds(ROI)
    for rot, data in [("seca", "2026-08-22"), ("chuvas", "2026-11-26")]:
        d0 = ee.Date(data)
        im = (col.filterDate(d0, d0.advance(1, "day")).filter(ee.Filter.stringContains("system:index", "DHDH"))
              .mosaic().select(["frequencyA_HHHH", "frequencyA_HVHV"]))
        im = im.log10().multiply(1000).rename(["HH", "HV"]).toInt16()
        baixar(im, os.path.join(SAIDA, "nisar", f"nisar_gcov_{rot}_{data.replace('-', '')}.tif"), 20)

    # NDVI mensal do Sentinel-2 (mediana; nuvens removidas pelo Cloud Score+), 60 m, x 10000
    cs = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
    s2c = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(ROI).filterDate("2024-01-01", "2025-01-01")
           .linkCollection(cs, ["cs_cdf"]).map(lambda i: i.updateMask(i.select("cs_cdf").gte(0.6))))
    meses = [s2c.filter(ee.Filter.calendarRange(m, m, "month")).median().normalizedDifference(["B8", "B4"])
             .multiply(10000).rename(f"m{m:02d}") for m in range(1, 13)]
    baixar(ee.Image.cat(meses).toInt16(), os.path.join(SAIDA, "s2_ndvi_mensal", "s2_ndvi_mensal_2024.tif"), 60)


if __name__ == "__main__":
    sys.exit(main())
