"""
Paso 1. Descarga las etiquetas y un recorte aereo por manzana.

RECONSTRUIDO el 16 de diciembre de 2026: el archivo original se perdio por un dano
del disco. Se rehizo a partir de la guia de sustentacion y del articulo (ver README).

Uso:
    python 01_descargar_datos.py                        # toda la ciudad (39.150 manzanas, unos 21 GB)
    python 01_descargar_datos.py --limite 50            # prueba corta
    python 01_descargar_datos.py --desde-catalogo RUTA  # solo las 7.830 manzanas de la muestra original
"""

import argparse
import csv
import io
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from PIL import Image

# configuracion
URL_ESTRATOS = ("https://datosabiertos.bogota.gov.co/dataset/55467552-0af4-4524-a390-a2956035744e/"
                "resource/cde22374-35e8-4c7d-abf9-903cd82faa42/download/manzanaestratificacion.gpkg")
URL_ORTOIMAGEN = ("https://serviciosgis.catastrobogota.gov.co/image/rest/services/imagenesfunciones/"
                  "orthourbana2025funcion/ImageServer/exportImage")
LADO_VENTANA_M = 120
TAMANO_PX = 384
MAXIMO_SIN_COBERTURA = 0.30
HILOS = 6
SEMILLA = 42
CLASE_POR_ESTRATO = {1: "BAJO", 2: "BAJO", 3: "MEDIO", 4: "MEDIO", 5: "ALTO", 6: "ALTO"}

CARPETA_PROYECTO = Path(__file__).resolve().parents[2]
CARPETA_DATOS = CARPETA_PROYECTO / "datos"
CARPETA_CRUDO = CARPETA_DATOS / "crudo"
RUTA_ESTRATOS = CARPETA_DATOS / "manzanaestratificacion.gpkg"
RUTA_MANZANAS = CARPETA_DATOS / "manzanas.csv"
RUTA_LOG = CARPETA_DATOS / "descarga_log.csv"


def pedir_con_reintentos(url, parametros=None, intentos=5):
    for intento in range(1, intentos + 1):
        try:
            respuesta = requests.get(url, params=parametros, timeout=90)
            respuesta.raise_for_status()
            return respuesta
        except requests.RequestException:
            if intento == intentos:
                raise
            time.sleep(2 * intento)


def descargar_capa_estratos():
    if not RUTA_ESTRATOS.exists():
        print("Descargando la capa de estratos (40 MB)...")
        contenido = pedir_con_reintentos(URL_ESTRATOS).content
        RUTA_ESTRATOS.write_bytes(contenido)


def preparar_tabla_manzanas():
    capa = gpd.read_file(RUTA_ESTRATOS)

    # el estrato 0 es no residencial
    capa = capa[capa["ESTRATO"].between(1, 6)].copy()

    # el punto representativo siempre cae dentro de la manzana; el centroide no
    puntos = capa.geometry.representative_point().to_crs(epsg=3857)

    tabla = pd.DataFrame({
        "codigo": capa["CODIGO_MANZANA"].astype(str).values,
        "estrato": capa["ESTRATO"].astype(int).values,
        "x_3857": puntos.x.round(2).values,
        "y_3857": puntos.y.round(2).values,
    })
    tabla["clase"] = tabla["estrato"].map(CLASE_POR_ESTRATO)
    tabla["sector"] = tabla["codigo"].str[:6]

    # orden aleatorio fijo: una descarga parcial ya es una muestra al azar
    tabla["orden_descarga"] = np.random.default_rng(SEMILLA).permutation(len(tabla))
    tabla = tabla.sort_values("orden_descarga")
    return tabla[["codigo", "estrato", "clase", "sector", "x_3857", "y_3857", "orden_descarga"]]


def fraccion_sin_dato(imagen):
    # sin dato: R, G y B valen todos 0 o todos 255
    rgb = imagen[..., :3]
    vacios = (rgb == 0).all(axis=-1) | (rgb == 255).all(axis=-1)
    return float(vacios.mean())


def descargar_recorte(x, y):
    mitad = LADO_VENTANA_M / 2
    parametros = {
        "bbox": f"{x - mitad},{y - mitad},{x + mitad},{y + mitad}",
        "bboxSR": 3857,
        "imageSR": 3857,
        "size": f"{TAMANO_PX},{TAMANO_PX}",
        "format": "tiff",
        "pixelType": "U8",
        "f": "image",
    }
    respuesta = pedir_con_reintentos(URL_ORTOIMAGEN, parametros)
    imagen = np.array(Image.open(io.BytesIO(respuesta.content)))      # 384 x 384 x 4: R, G, B, NIR
    if imagen.shape != (TAMANO_PX, TAMANO_PX, 4):
        raise ValueError(f"recorte con forma inesperada: {imagen.shape}")
    if fraccion_sin_dato(imagen) > MAXIMO_SIN_COBERTURA:
        return None
    return imagen


def procesar_manzana(manzana):
    try:
        imagen = descargar_recorte(manzana.x_3857, manzana.y_3857)
    except Exception as error:
        return manzana.codigo, f"error: {type(error).__name__}"
    if imagen is None:
        return manzana.codigo, "sin_cobertura"
    np.save(CARPETA_CRUDO / f"{manzana.codigo}.npy", imagen)
    return manzana.codigo, "ok"


def codigos_ya_resueltos():
    # los errores no cuentan como resueltos: se vuelven a intentar
    if not RUTA_LOG.exists():
        return set()
    registro = pd.read_csv(RUTA_LOG, dtype=str)
    return set(registro.loc[registro["estado"].isin(["ok", "sin_cobertura"]), "codigo"])


def main():
    argumentos = argparse.ArgumentParser()
    argumentos.add_argument("--limite", type=int, default=None)
    argumentos.add_argument("--desde-catalogo", type=Path, default=None)
    argumentos = argumentos.parse_args()

    CARPETA_CRUDO.mkdir(parents=True, exist_ok=True)
    if argumentos.desde_catalogo:
        tabla = pd.read_csv(argumentos.desde_catalogo, dtype={"codigo": str, "sector": str})
    else:
        descargar_capa_estratos()
        tabla = preparar_tabla_manzanas()
        tabla.to_csv(RUTA_MANZANAS, index=False)
    print(tabla["clase"].value_counts())

    resueltos = codigos_ya_resueltos()
    pendientes = tabla[~tabla["codigo"].isin(resueltos)]
    if argumentos.limite:
        pendientes = pendientes.head(argumentos.limite)
    print(f"Resueltas: {len(resueltos):,} | pendientes: {len(pendientes):,}")

    # descargar en paralelo
    inicio = time.time()
    log_nuevo = not RUTA_LOG.exists()
    with open(RUTA_LOG, "a", newline="", encoding="utf-8") as archivo_log:
        escritor = csv.writer(archivo_log)
        if log_nuevo:
            escritor.writerow(["codigo", "estado"])
        with ThreadPoolExecutor(max_workers=HILOS) as hilos:
            resultados = hilos.map(procesar_manzana, pendientes.itertuples())
            for numero, (codigo, estado) in enumerate(resultados, start=1):
                escritor.writerow([codigo, estado])
                if numero % 200 == 0:
                    archivo_log.flush()
                    print(f"{numero:,}/{len(pendientes):,} | {numero / (time.time() - inicio):.1f} recortes por segundo")

    print(pd.read_csv(RUTA_LOG, dtype=str).drop_duplicates("codigo", keep="last")["estado"].value_counts())


if __name__ == "__main__":
    main()
