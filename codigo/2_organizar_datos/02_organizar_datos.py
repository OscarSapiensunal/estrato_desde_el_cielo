"""
Paso 2. Control de calidad, muestreo, particion por sector y empaquetado para Colab.

RECONSTRUIDO el 16 de diciembre de 2026: el archivo original se perdio por un dano
del disco. Se rehizo a partir de la guia de sustentacion y del articulo (ver README).

Uso:
    python 02_organizar_datos.py --tope-por-clase 3000
    python 02_organizar_datos.py --desde-catalogo RUTA   # misma muestra y particion del articulo
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

# configuracion
SEMILLA = 42
TAMANO_PX = 224
MAXIMO_SIN_DATO = 0.05
CLASES = ["BAJO", "MEDIO", "ALTO"]
COLUMNAS = ["codigo", "estrato", "clase", "sector", "x_3857", "y_3857", "orden_descarga",
            "fraccion_sin_dato", "particion", "indice_imagen"]

CARPETA_DATOS = Path(__file__).resolve().parents[2] / "datos"
CARPETA_CRUDO = CARPETA_DATOS / "crudo"
RUTA_MANZANAS = CARPETA_DATOS / "manzanas.csv"


def fraccion_sin_dato(imagen):
    # sin dato: R, G y B valen todos 0 o todos 255
    rgb = imagen[..., :3]
    vacios = (rgb == 0).all(axis=-1) | (rgb == 255).all(axis=-1)
    return float(vacios.mean())


def control_de_calidad(tabla):
    tabla = tabla[[(CARPETA_CRUDO / f"{codigo}.npy").exists() for codigo in tabla["codigo"]]].copy()
    tabla["fraccion_sin_dato"] = [fraccion_sin_dato(np.load(CARPETA_CRUDO / f"{codigo}.npy"))
                                  for codigo in tabla["codigo"]]
    buenas = tabla[tabla["fraccion_sin_dato"] <= MAXIMO_SIN_DATO]
    print(f"Recortes: {len(tabla):,} | descartados por calidad: {len(tabla) - len(buenas):,}")
    return buenas


def seleccionar_muestra(tabla, tope_por_clase):
    # las primeras N de cada clase en el orden aleatorio de la descarga
    tabla = tabla.sort_values("orden_descarga")
    return tabla.groupby("clase").head(tope_por_clase).reset_index(drop=True)


def particion_por_sector(tabla):
    # sectores completos: grupos 0-2 prueba, 3-5 validacion, resto entrenamiento
    separador = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEMILLA)
    grupo = np.zeros(len(tabla), dtype=int)
    for numero, (_, posiciones) in enumerate(separador.split(tabla, tabla["clase"], groups=tabla["sector"])):
        grupo[posiciones] = numero

    tabla = tabla.copy()
    tabla["particion"] = "entrenamiento"
    tabla.loc[grupo <= 2, "particion"] = "prueba"
    tabla.loc[(grupo >= 3) & (grupo <= 5), "particion"] = "validacion"
    return tabla


def verificar_sectores(tabla):
    # ningun sector puede estar en dos conjuntos
    conjuntos_por_sector = tabla.groupby("sector")["particion"].nunique()
    assert (conjuntos_por_sector == 1).all(), "hay sectores compartidos entre conjuntos"


def reducir_imagen(imagen):
    # 384 -> 224 px por banda, promediando pixeles
    bandas = [np.array(Image.fromarray(imagen[..., banda]).resize((TAMANO_PX, TAMANO_PX), Image.BOX))
              for banda in range(4)]
    return np.stack(bandas, axis=-1)


def empaquetar(tabla, carpeta_paquete):
    carpeta_paquete.mkdir(parents=True, exist_ok=True)
    tabla = tabla.reset_index(drop=True)
    tabla["indice_imagen"] = tabla.index
    imagenes = np.lib.format.open_memmap(carpeta_paquete / "imagenes.npy", mode="w+", dtype=np.uint8,
                                         shape=(len(tabla), TAMANO_PX, TAMANO_PX, 4))
    for indice, codigo in enumerate(tabla["codigo"]):
        imagenes[indice] = reducir_imagen(np.load(CARPETA_CRUDO / f"{codigo}.npy"))
    imagenes.flush()
    tabla[COLUMNAS].to_csv(carpeta_paquete / "catalogo.csv", index=False)
    return tabla, imagenes


def tablas_resumen(tabla):
    print(pd.crosstab(tabla["clase"], tabla["particion"], margins=True))
    print("Sectores por conjunto:")
    print(tabla.groupby("particion")["sector"].nunique())
    print("Manzanas por estrato:")
    print(tabla["estrato"].value_counts().sort_index())


def hoja_de_contactos(tabla, imagenes, carpeta_paquete, por_clase=6):
    # ejemplos en color real y en falso color (NIR, R, G)
    figura, ejes = plt.subplots(6, por_clase, figsize=(2 * por_clase, 12.5))
    for numero, clase in enumerate(CLASES):
        indices = tabla.loc[tabla["clase"] == clase, "indice_imagen"].head(por_clase)
        for columna, indice in enumerate(indices):
            ejes[2 * numero, columna].imshow(imagenes[indice][..., :3])
            ejes[2 * numero + 1, columna].imshow(imagenes[indice][..., [3, 0, 1]])
        ejes[2 * numero, 0].set_title(f"{clase} · color real", loc="left", fontsize=9)
        ejes[2 * numero + 1, 0].set_title(f"{clase} · falso color NIR", loc="left", fontsize=9)
    for eje in ejes.ravel():
        eje.axis("off")
    figura.tight_layout()
    figura.savefig(carpeta_paquete / "ejemplos.png", dpi=130)
    plt.close(figura)


def main():
    argumentos = argparse.ArgumentParser()
    argumentos.add_argument("--tope-por-clase", type=int, default=3000)
    argumentos.add_argument("--desde-catalogo", type=Path, default=None)
    argumentos = argumentos.parse_args()

    if argumentos.desde_catalogo:
        # muestra y particion originales
        tabla = pd.read_csv(argumentos.desde_catalogo, dtype={"codigo": str, "sector": str})
        tabla = tabla.sort_values("indice_imagen")
    else:
        tabla = pd.read_csv(RUTA_MANZANAS, dtype={"codigo": str, "sector": str})
        tabla = control_de_calidad(tabla)
        tabla = seleccionar_muestra(tabla, argumentos.tope_por_clase)
        tabla = particion_por_sector(tabla)
    carpeta_paquete = CARPETA_DATOS / f"paquete_tope{argumentos.tope_por_clase}"

    verificar_sectores(tabla)
    tabla, imagenes = empaquetar(tabla, carpeta_paquete)
    tablas_resumen(tabla)
    hoja_de_contactos(tabla, imagenes, carpeta_paquete)
    print("Paquete listo en", carpeta_paquete)


if __name__ == "__main__":
    main()
