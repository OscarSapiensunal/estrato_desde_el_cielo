# ¿Se puede ver el estrato desde el cielo?

Clasificación del estrato socioeconómico de las manzanas de Bogotá con ortoimágenes y redes convolucionales.

**Inteligencia Artificial · Universidad Nacional de Colombia · 2026-2**
Sergio David Motta Romero · Oscar Javier Saavedra Montero · Julián Santiago Becerra Pulido

Cada manzana residencial se clasifica en **BAJO** (estratos 1–2), **MEDIO** (3–4) o **ALTO** (5–6) a partir de un recorte aéreo de 120 m × 120 m. El mejor resultado en barrios que ningún modelo vio es **86,6 % de exactitud balanceada** (el azar da 33,3 %).

## Aviso: parte de este repositorio es ingeniería inversa

El disco donde estaba el proyecto se dañó y se perdió la carpeta ordenada. Sobrevivieron el notebook de entrenamiento, los resultados, los pesos, el catálogo de datos, el artículo y el póster. Lo demás se **reconstruyó el 16 de diciembre de 2026** a partir de esos materiales y de la guía de sustentación del equipo. Por la carga de otras materias no hubo tiempo de repetir todo el proceso desde cero: los modelos **no se volvieron a entrenar**.

Este repositorio contiene solo el código y los pesos de los modelos. Los datos, el artículo, y el póster no se publican aquí.

| Parte | Estado |
|---|---|
| `codigo/3_entrenar_y_evaluar/` | Original, sin cambios y con sus salidas |
| `resultados/modelos/` (pesos `.pt`) | Original |
| `codigo/1_descargar_datos/` | **Reconstruido** |
| `codigo/2_organizar_datos/` | **Reconstruido** |
| `codigo/4_analisis_estadistico/` | **Reconstruido** |
| Este README | Nuevo: reemplaza al `LEEME.md` que citan el artículo y el notebook que narraba las decisiones técnicas tomadas por el equipo desde comienzos de octubre|

### Qué se comprobó de lo reconstruido

| Comprobación | Resultado |
|---|---|
| Manzanas residenciales, clases y sectores de la capa oficial | 39.150 manzanas y 1.016 sectores, igual que en la guía |
| Orden aleatorio de descarga contra el catálogo original del equipo (no publicado) | idéntico en 7.830 de 7.830 |
| Punto central de cada recorte | a menos de 5 cm en 7.807 de 7.830 |
| Fracción sin dato, descargando de nuevo 12 recortes | idéntica en 12 de 12 |
| Partición entrenamiento / validación / prueba | idéntica en 7.830 de 7.830 |
| Métricas recalculadas desde las matrices de confusión | iguales a las del artículo |
| Valores p de McNemar desde los conteos publicados | iguales a los del artículo |

El orden, los puntos y la partición se comprobaron con una réplica del mismo algoritmo, no ejecutando los scripts completos.


## Estructura

```
estrato_desde_el_cielo/
├── codigo/
│   ├── 1_descargar_datos/               capa de estratos y un recorte aéreo por manzana
│   ├── 2_organizar_datos/               calidad, muestreo, partición y empaquetado
│   ├── 3_entrenar_y_evaluar/            los modelos, la evaluación y Grad-CAM
│   └── 4_analisis_estadistico/          intervalos de confianza y prueba de McNemar sugerida por la IA y dejada en el proyecto después de entender su funcionamiento
└── resultados/
    └── modelos/                         pesos de los cinco modelos
```

Los datos no se incluyen: se descargan de las fuentes públicas con los pasos 1 y 2, que crean la carpeta `datos/`.

## Cómo reproducirlo

Los pasos 1 y 2 van en un PC con Python 3; el 3 y el 4, en Google Colab con GPU T4.

```
pip install -r requirements.txt
```

**Paso 1.** Descargar la capa de estratos y un recorte por manzana: 39.150 manzanas, unos 21 GB y 2,7 horas. Si se interrumpe, al repetir el comando continúa donde iba.

```
python codigo/1_descargar_datos/01_descargar_datos.py
```

**Paso 2.** Control de calidad, muestra de hasta 3.000 por clase y partición por sector. Crea `datos/paquete_tope3000/` con `catalogo.csv` e `imagenes.npy` (1,57 GB).

```
python codigo/2_organizar_datos/02_organizar_datos.py --tope-por-clase 3000
```

Con la misma semilla salen la misma muestra y la misma partición del artículo, siempre que el servidor entregue la misma cobertura. Quien tenga el catálogo original del equipo puede pasarlo con `--desde-catalogo RUTA` en los dos pasos: así solo baja las 7.830 manzanas de la muestra (unos 5 GB).

**Paso 3.** Subir `datos/paquete_tope3000/` a Drive, en `Mi unidad/estrato_desde_el_cielo/datos/`, y correr `03_entrenar_y_evaluar.ipynb`. **Vuelve a entrenar y sobrescribe** lo que haya en `resultados/` de Drive.

**Paso 4.** Correr `04_analisis_estadistico.ipynb`. No entrena: usa los pesos de `resultados/modelos/`. Para revisar los resultados sin volver a entrenar, basta subir a Drive el paquete de datos y esa carpeta de este repositorio, y saltarse el paso 3.

## Resultados

1.174 manzanas de prueba, en 131 sectores que ningún modelo vio. En %.

| Modelo | Exactitud | Exactitud balanceada (IC 95 %) | F1 macro | Error extremo (BAJO ↔ ALTO) |
|---|---|---|---|---|
| Azar | 33,3 | 33,3 | – | – |
| Siempre BAJO | 38,2 | 33,3 | 18,4 | – |
| M1 · CNN propia | 86,0 | 86,2 (79,8–89,5) | 86,5 | 0,3 |
| M2 · CNN propia regularizada | 79,4 | 79,4 (72,0–83,7) | 79,1 | 1,5 |
| M3 · ResNet18 congelada | 79,1 | 80,8 (76,7–84,3) | 79,4 | 1,4 |
| M4 · ResNet18 con fine-tuning | 83,8 | 84,9 (78,6–89,0) | 84,2 | 0,3 |
| M4 + NIR | 85,8 | **86,6** (81,8–89,8) | 86,5 | 0,2 |

| Comparación | Solo acierta el 1.º / el 2.º | p (McNemar) | Diferencia (IC 95 %) | Lectura |
|---|---|---|---|---|
| M4 vs M3 | 126 / 71 | < 0,001 | +4,1 (0,0 a 7,1) | el fine-tuning supera a la red congelada |
| M1 vs M2 | 146 / 68 | < 0,001 | +6,8 (2,2 a 11,2) | M2 quedó corto de entrenamiento |
| M4 + NIR vs M4 | 79 / 56 | 0,058 | +1,7 (−0,9 a 4,5) | no concluyente |
| M1 vs M4 | 108 / 82 | 0,069 | +1,3 (−3,2 a 5,2) | empate estadístico |
| M1 vs M4 + NIR | 98 / 95 | 0,886 | −0,3 (−4,7 a 3,0) | empate estadístico |

## Decisiones echas por el equipo rescatadas de la guía de sustentación que recopilaba lo echo durante los 2 meses 

### Datos

**Tres clases y no seis estratos.** Los estratos 5 y 6 juntos son menos del 5 % de las manzanas, y entre estratos contiguos (3 y 4, por ejemplo) la diferencia visual es muy sutil. Agrupar de a dos deja datos suficientes en cada clase y conserva el orden. El estrato 0 se excluye porque es no residencial. El costo: no se distingue, por ejemplo, un 5 de un 6.

**Ventana fija de 120 m.** La mediana del lado mayor de las manzanas es 88 m y el 77 % cabe completo. Con ventana fija todas las imágenes quedan a la misma escala. El costo: entra parte de las manzanas vecinas, así que el modelo clasifica la apariencia del entorno y no solo la manzana.

**Punto representativo y no centroide.** En una manzana en forma de L el centroide puede caer por fuera; el punto representativo siempre cae dentro.

**Calidad.** Un recorte con más del 30 % vacío se considera sin cobertura y no se guarda (1.393 manzanas, 1.334 de ellas BAJO, sobre todo en la periferia). Al empaquetar se descartan los que tienen más del 5 % sin dato (200).

**Máximo 3.000 manzanas por clase.** Por tiempo de cómputo en Colab y para que ALTO, que solo tiene 1.830, no quede tan en minoría. Se usaron 7.830 de 37.557.

**Partición por sector catastral.** Las manzanas de un mismo sector se parecen en construcción, trazado y arborización. Repartidas al azar, la red podría acertar por reconocer el barrio. Por eso cada sector va completo a un solo conjunto, y el código lo verifica con `assert`. Con 20 grupos, tres son prueba y tres validación: 70 / 15 / 15 %.

### Entrenamiento

**Cuatro modelos, cada uno para responder algo.**

| Modelo | Qué muestra |
|---|---|
| M1 · CNN propia, 980.003 parámetros | hasta dónde llega una red desde cero y cómo se ve el sobreajuste |
| M2 · la misma red con regularización | qué cambia al regularizar |
| M3 · ResNet18 congelada + capa lineal (1.539 entrenables) | si los rasgos de ImageNet sirven tal cual |
| M4 · ResNet18 con fine-tuning | si conviene ajustarlos a fotos aéreas |
| M4 + NIR | si el infrarrojo aporta algo, dejando lo demás igual |

**M1 sin regularización ni *early stopping*.** Es a propósito: corre las 40 épocas para que el sobreajuste se vea. Llega a 99,6 % en entrenamiento mientras la pérdida de validación pasa de 0,449 (época 19) a 0,635 (época 40), con picos de hasta 4.

**Regularización en M2.** *Data augmentation* (rotaciones de 90° y volteos: una foto aérea no tiene "arriba"), *dropout* 0,5 y *weight decay* 5×10⁻⁴. Las tres dificultan que la red memorice. En M3 y M4 solo se usa un *weight decay* suave (10⁻⁴), y en M4 también *augmentation*.

***Early stopping*.** Evita gastar cómputo y seguir entrenando cuando la validación ya no mejora. Se vigila la pérdida de validación, con paciencia de 7 épocas en M2 y M3, y 5 en M4.

**Guardar la mejor época.** En todos los modelos se evalúa en prueba la época con menor pérdida de validación, no la última. En M1 esto funcionó como un *early stopping* implícito, y por eso queda entre los mejores aunque haya sobreajustado.

**Tasa de aprendizaje.** 0,01 cuando se entrena desde cero (y para la capa lineal de M3) y 0,001 en el fine-tuning, para ajustar lo que la ResNet ya sabe sin borrarlo.

**Pesos por clase.** 0,87 / 0,87 / 1,43 en la pérdida, para que la red no ignore ALTO.

**El NIR arranca con los pesos del rojo.** ImageNet no tiene infrarrojo y el rojo es la banda más cercana en el espectro.

### Evaluación

**Exactitud balanceada como métrica principal.** Responder siempre BAJO da 38 % de exactitud, pero solo 33 % balanceada.

**Error extremo.** Confundir BAJO con ALTO es más grave que confundir clases vecinas, y la exactitud no los distingue.

**La prueba se usó una sola vez.** Las épocas se eligieron con validación. Elegir con la prueba daría un resultado optimista.

***Bootstrap* por sector.** Las manzanas de un sector no son independientes, así que se remuestrean sectores completos (2.000 veces).

## Lo que no se hizo, y por qué

### La ronda de ajuste de M2 y M3

Lo natural después de ver los resultados era ajustar M2 y M3 y ver si se acercaban a M1 o a M4. **No se hizo.** Cada modelo se corrió una sola vez, con hiperparámetros fijados de antemano y sin búsqueda.

**Por qué no.** Por tiempo: cada configuración es otro entrenamiento en Colab, y para separar una mejora real del azar harían falta varias semillas por configuración. Además, los resultados que motivan el ajuste son los de prueba. Ajustar M2 y M3 mirando esa misma prueba habría invalidado la comparación.

**Qué se sabe sin entrenar de nuevo.** La distancia entre matrices de confusión (diferencia media por casilla, en puntos porcentuales) da una idea:

| | Distancia a M1 | Distancia a M4 |
|---|---|---|
| M2 | 6,5 | 7,1 |
| M3 | 5,8 | **3,1** |

- **M3 se parece a M4.** Aciertan igual en ALTO (92,4 %) y comparten la ResNet18. M3 falla más en MEDIO (69 % contra 80 %).
- **M2 no se parece claramente a ninguno.** Tiene la red de M1, pero se detuvo en la época 12 con 80 % en entrenamiento, y su mejor época fue la 5. Es **subajuste**: la validación, muy ruidosa, agotó la paciencia antes de tiempo. No demuestra que regularizar empeore.

Esto es descriptivo y se calculó después, para este repositorio; no está en el artículo.

**Cómo se haría.** Decidiendo solo con validación y con al menos tres semillas por configuración:

| Modelo | Qué probar | Qué se espera |
|---|---|---|
| M2 | paciencia 15, tasa 0,001 o decreciente, *dropout* 0,3 | que entrene más y alcance o supere a M1 |
| M3 | tasa 0,001, o descongelar solo `layer4` | quedar entre M3 y M4 |

Lo esperado es hipótesis, no resultado. La prueba se usaría una vez al final, con una partición nueva por sectores: la actual ya se miró, y de ALTO no quedan manzanas por fuera de la muestra.

### Lo demás

| No se hizo | Por qué | Consecuencia |
|---|---|---|
| Varias semillas por modelo | tiempo de cómputo | los intervalos miden el cambio de barrios, no el del entrenamiento |
| Usar las 37.557 imágenes | tiempo de cómputo y balance | los modelos podrían mejorar con más datos pero en modelos anteriores la desigualdad de datos generaba sobre ajuste |
| Separar el efecto de cada regularización | M2 las aplica juntas, en una sola corrida | no se sabe cuál ayudó o estorbó |
| Predecir los seis estratos en orden | pocos datos en 4, 5 y 6 | queda como trabajo futuro |
| Ventana proporcional a la manzana | se prefirió una escala fija | las manzanas grandes salen cortadas |
| Volver a entrenar para esta versión | daño del disco y falta de tiempo | se entregan los pesos y salidas originales |

## Qué se puede afirmar y qué no

**Sí:** el estrato deja huella visible desde el aire; los errores son casi siempre entre clases vecinas; MEDIO es la clase más difícil; el fine-tuning supera a la red congelada; una CNN de un millón de parámetros empata con una ResNet18 de once millones en este problema.

**No:** que el infrarrojo mejore el resultado; que regularizar empeore; que funcione en la periferia sin cobertura, en otra ciudad o en otro año; ni que reemplace la estratificación oficial, que usa criterios que no se ven desde el aire. Un modelo así puede reproducir sesgos. Su uso razonable es señalar manzanas para revisión.

## Fuentes de datos

- **Estratos:** Secretaría Distrital de Planeación, *Estratificación por manzana de Bogotá D.C.* (Decreto 532 de 2025). [Datos Abiertos Bogotá](https://datosabiertos.bogota.gov.co/dataset/55467552-0af4-4524-a390-a2956035744e), CC BY 4.0.
- **Ortoimagen urbana 2025** (RGB + infrarrojo): propiedad de la SDP, producida por SIGLA S.A.S. y publicada por IDECA – UAECD. [Servicio ImageServer](https://serviciosgis.catastrobogota.gov.co/image/rest/services/imagenesfunciones/orthourbana2025funcion/ImageServer), CC BY 4.0.

## Uso de inteligencia artificial

El código original y el análisis estadístico se escribieron con apoyo de Claude (Anthropic, Opus 5, Opus 5.5) entre el 4 de octubre y el 10 de diciembre de 2026; las decisiones de diseño se discutieron y aprobaron en el equipo. La reconstrucción y este README se hicieron con Claude (Opus 5.5), el 16 de diciembre de 2026.
