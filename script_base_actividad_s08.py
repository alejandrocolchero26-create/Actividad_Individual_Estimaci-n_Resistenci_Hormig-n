# DECLARACIÓN DE USO DE IA
# Herramienta: Gemini
# Para qué la usé: lo he usado para buscar el comando de instalación para ucimlrepo porque no me funcionaba correctamente. La usé para cuando no sabía como llenar un metodo sin completar
# y lo comparaba con el cuaderno de Google Colab del profesor y no sabía como proceder, le pasaba el metodo del Google colab para que me lo explicase, entenderlo y poder implementar corractemente la funcion
# Qué cambié o rechacé, y por qué: Cuando no entendía algo y le pedia explicaciones o completar una parte que yo tenia mal, rechazaba codigo que no entendia o que yo veía que no tuviese sentido.
# Si no la usé: "No he usado IA en esta entrega."

"""
Regresión lineal y evaluación: resistencia a compresión del hormigón

Script base de la actividad individual. Los bloques ya resueltos cargan los
datos, fijan la partición y preparan el pipeline: no los modifiques. Completa
únicamente los bloques marcados como TAREA 1 a TAREA 7. Donde aparezca
`...`, sustitúyelo por tu código.

Las interpretaciones se escriben como comentarios estructurados (líneas que
empiezan por #) o como salidas rotuladas con print.

TAREA 1 · CONTRATO DE PREDICCIÓN (completa cada campo en este bloque)

Necesidad: estimación preliminar de la resistencia de una mezcla antes de
ensayarla en laboratorio.
Unidad de análisis: una mezcla de hormigón con ocho características (kg/m³ y días).
Variable objetivo y unidad: resistencia a compresión (MPa).
Características y su unidad: cemento, escoria de alto horno, ceniza volante, agua, superplastificante, árido grueso, árido fino (kg/m³) y edad (días).
Momento de predicción: antes de ensayar la mezcla en laboratorio.
Exclusiones y motivo: mezclas con componentes no contemplados en las ocho variables del dataset o con valores fuera del rango.
Uso permitido de la predicción: orientación y priorización de qué hormigón conviene fabricar antes y ensayar primero en laboratorio.
Uso que no puede justificarse: uso para tomar decisiones críticas sin validación experimental.
"""

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

RANDOM_STATE = 42
TEST_SIZE = 0.20
VALIDATION_SIZE_WITHIN_DEVELOPMENT = 0.25

# Palabras clave de las ocho características, en el orden en que las publica UCI.
# Sirven para comprobar el esquema descargado sin traducir los nombres originales.
EXPECTED_FEATURE_KEYWORDS = [
    "cement",
    "slag",
    "fly ash",
    "water",
    "superplasticizer",
    "coarse",
    "fine",
    "age",
]


# ---------------------------------------------------------------------------
# BLOQUE RESUELTO · CARGA DEL DATASET OFICIAL
# ---------------------------------------------------------------------------
try:
    from ucimlrepo import fetch_ucirepo

    # Descarga del dataset oficial UCI Concrete Compressive Strength.
    concrete = fetch_ucirepo(id=165)
except Exception as error:  # Sin red, sin ucimlrepo o fallo del repositorio.
    sys.exit(
        "No se ha podido descargar el dataset 165 de UCI. Comprueba la conexión "
        f"y que ucimlrepo está instalado. Detalle: {error}"
    )

# UCI entrega las características y el objetivo como DataFrames de Pandas.
X = concrete.data.features.copy()
y_frame = concrete.data.targets.copy()

# Para scikit-learn se utiliza el objetivo como Serie unidimensional.
target_name = y_frame.columns[0]
y = y_frame[target_name].copy()

# Comprobación del esquema: ocho características esperadas y un único objetivo.
feature_names = list(X.columns)
schema_ok = (
    len(feature_names) == len(EXPECTED_FEATURE_KEYWORDS)
    and y_frame.shape[1] == 1
    and all(
        keyword in name.lower()
        for keyword, name in zip(EXPECTED_FEATURE_KEYWORDS, feature_names)
    )
)
if not schema_ok:
    sys.exit(
        "El esquema descargado no coincide con el esperado. "
        f"Características recibidas: {feature_names}; objetivo: {list(y_frame.columns)}"
    )

print("DATASET")
print("UCI Concrete Compressive Strength (id=165)")
print(f"Filas: {len(X)} · características: {X.shape[1]} · objetivo: {target_name}")
print(f"Características: {feature_names}")
print(f"Valores ausentes en X: {int(X.isna().sum().sum())} · en y: {int(y.isna().sum())}")


# ---------------------------------------------------------------------------
# BLOQUE RESUELTO · PARTICIÓN FIJA
# ---------------------------------------------------------------------------
# Primera separación: la prueba reservada queda cerrada.
X_development, X_test, y_development, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
)

# Segunda separación: entrenamiento para ajustar y validación para comparar.
X_train, X_validation, y_train, y_validation = train_test_split(
    X_development,
    y_development,
    test_size=VALIDATION_SIZE_WITHIN_DEVELOPMENT,
    random_state=RANDOM_STATE,
)

assert set(X_train.index).isdisjoint(X_validation.index)
assert set(X_train.index).isdisjoint(X_test.index)
assert set(X_validation.index).isdisjoint(X_test.index)

print("\nPARTICIONES")
print(f"Entrenamiento: {len(X_train)} filas")
print(f"Validación: {len(X_validation)} filas")
print(f"Prueba reservada: {len(X_test)} filas (no se utiliza en este script)")

# A partir de aquí no se usan X_test ni y_test.


# ---------------------------------------------------------------------------
# BLOQUE RESUELTO · PIPELINE
# ---------------------------------------------------------------------------
# Las ocho características son cantidades y no necesitan codificación. Se
# conservan en su escala original para poder interpretar los coeficientes.
model = Pipeline(
    steps=[
        ("regression", LinearRegression()),
    ]
)

# Nombres de las dos características que se representan en la TAREA 2.
cement_column = feature_names[0]
age_column = feature_names[7]


# ---------------------------------------------------------------------------
# TAREA 2 · VALORACIÓN INICIAL DE LOS CRITERIOS DE LINEALIDAD
# ---------------------------------------------------------------------------
# Representa, solo con datos de entrenamiento, dos nubes de puntos:
#   - cement_column frente a la resistencia;
#   - age_column frente a la resistencia.
# Rotula los ejes con la variable y su unidad. No añadas rectas ni métricas.

# Creamos una figura con 1 fila y 2 columnas de graficos (axes[0] es el izquierdo y axes[1] el derecho)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

# Grafico 1 - Cemento frente a resistencia (solo entrenamiento)
axes[0].scatter(X_train[cement_column], y_train, alpha=0.6) # Dibujamos los puntos
# Indicamos los nombres de las variables en los ejes con su unidad
axes[0].set_xlabel(f"{cement_column} (kg/m3)") 
axes[0].set_ylabel(f"{target_name} (MPa)")
axes[0].set_title("Resistencia vs. Cemento (entrenamiento)")

# Grafico 2 - Edad frente a resistencia (solo entrenamiento)
axes[1].scatter(X_train[age_column], y_train, alpha=0.6)
axes[1].set_xlabel(f"{age_column} (días)")
axes[1].set_ylabel(f"{target_name} (MPa)")
axes[1].set_title("Resistencia vs. Edad (entrenamiento)")

plt.tight_layout()
plt.show()

# VALORACIÓN INICIAL (indicios, no pruebas). Completa cada línea:
# Forma de la relación con el cemento: en la nube de puntos de entrenamiento se aprecia un indicio de tendencia creciente a medida de que ayumenta el cemento , aunque los puntos se van dispersando bastante verticalmente.
# Forma de la relación con la edad: en la nube de puntos de entrenamiento podemos ver un indicio de subida en los primeros rangos de dias con bastantes puntos agrupados, pero luego en dias mas lejanos, podemos observar menos puntos.
# Dispersión a lo largo del rango: podemos observar que las dispersiones cada vez son mas amplias segun las zonas de los ejes que estemos observando.
# Aditividad (dos variables que podrían actuar conjuntamente): teniendo estos dos graficos que actuan como variables frente a la objetivo de forma independiente en este caso, no podemos comprobar si dos variables pueden actuar conjuntamente.
# Independencia de las filas (qué sabemos de su procedencia): sabemos que estamos trabajando con datos de entrenamiento y los nombres de las variables con sus unidades. En cuanto a su procedencia no la sabemos en este bloque.
# Ausencia de dependencia exacta entre características: No podemos observar actualmente una dependencia entre características ya que solo estamos trabajando con dos variables frente a la resistencia en este bloque.
# ¿Es razonable intentar una regresión lineal como primer modelo?: Pienso que se podría usar como punto de partida estas dos nubes de puntos para poder avanzar paso a paso en la regresión.


# ---------------------------------------------------------------------------
# TAREA 3 · AJUSTE DEL MODELO E INSPECCIÓN DE COEFICIENTES
# ---------------------------------------------------------------------------
# Ajusta `model` solo con entrenamiento. Después imprime el intercepto y una
# tabla con cada característica y su coeficiente.

model.fit(X_train, y_train)

regression = model.named_steps["regression"]
coefficient_table = pd.DataFrame(
    {
        "feature" : feature_names,
        "coefficient" : regression.coef_,
    }
)  # pd.DataFrame con columnas "feature" y "coefficient"

print("\nMODELO DE REGRESIÓN LINEAL MÚLTIPLE")
print(f"Intercepto: {regression.intercept_:.4f} MPa")
print(coefficient_table.to_string(index = False))


# ---------------------------------------------------------------------------
# TAREA 4 · INTERPRETACIÓN DE DOS COEFICIENTES
# ---------------------------------------------------------------------------
# Elige dos coeficientes. Para cada uno, escribe una frase con: la condición
# sobre las demás características, el cambio de la característica con su
# unidad y el cambio asociado en la predicción en MPa. Explica después por qué
# no demuestran un efecto causal.
#
# Coeficiente 1: en Water, si mantenemos iguales las demas características, aumentar 1 kg/m3 se asocia con un cambio de -0.1259 Mpa en la resistencia predicha.
# Coeficiente 2: en Cement, si mantenemos iguales las demás característiccas, aumentar 1 kg/m3 se asocia con un cambio de +0.1141 MPa en la resistencia predicha
# Por qué no prueban causalidad: estos valores muestran cómo se asocian las variables en la ecuación ajustada con los datos de entrenamiento, pero no prueban causalidad porque en las mezclas reales las variables interactúan (como la relación agua/cemento) y el modelo lineal es solo una aproximación numérica sobre registros de ensayos, no una prueba experimental


# ---------------------------------------------------------------------------
# TAREA 5 · BASELINE Y MÉTRICAS SOBRE VALIDACIÓN
# ---------------------------------------------------------------------------
# 1. Construye el baseline de la media: la media de y_train asignada a todas
#    las filas de validación.
# 2. Calcula las predicciones del modelo para validación.
# 3. Calcula MAE, RMSE y R² del modelo y del baseline sobre validación.
# 4. Muestra una tabla comparativa rotulada.

baseline_validation_predictions = np.full(
    shape = len(X_validation), fill_value = y_train.mean(),
)

model_validation_predictions = model.predict(X_validation)
mae = mean_absolute_error(y_validation, baseline_validation_predictions)
rmse = np.sqrt(mean_squared_error(y_validation, baseline_validation_predictions))
r2 = r2_score(y_validation, baseline_validation_predictions)

model_mae = mean_absolute_error(y_validation, model_validation_predictions)
model_rmse = np.sqrt(mean_squared_error(y_validation, model_validation_predictions))
model_r2 = r2_score(y_validation, model_validation_predictions)

tabla_metricas = pd.DataFrame(
    {
        "modelo" : ["Baseline (media y_train)", "Modelo (regresión lineal)"],
        "MAE (MPa)" : [mae, model_mae],
        "RMSE (MPa)" : [rmse, model_rmse],
        "R2" : [r2, model_r2]
    }
)

print("\nTABLA COMPARATIVA ROTULADA")
print(tabla_metricas.to_string(index = False))

# INTERPRETACIÓN DE LAS MÉTRICAS. Completa cada línea:
# ¿Supera el modelo al baseline?: si lo supera, porque podemos ver que reduce el MAE de 14.15 a 8.61 MPa, reduce también el RMSE de 17.46 a 10.68 MPa y finalmente reduce el R2 de -0.000166 a 0.6256.
# Qué dice el MAE, en MPa: de media el modelo se equivoca en unos 8.61 MPa respecto al valor real de validacion, osea, frente a 14.14 MPa del baseline.
# Qué añade el RMSE frente al MAE: podemos ver que RMSE también va en MPa, pero castiga mas los errores grandes al elevarlos al cuadrado, y al ser mayor que el MAE nos indica que hay errorees grandes que suben el promedio.
# Qué dice el R² y qué no dice: el R al cuadrado de 0.625 nos indica cuánto mejora el modelo en error cuadratico frente a predecir la media, pero no nos dice el error en MPa por ejemplo.


# ---------------------------------------------------------------------------
# TAREA 6 · RESIDUOS FRENTE A PREDICCIÓN
# ---------------------------------------------------------------------------
# Calcula los residuos de validación (observado menos predicho) y represéntalos
# frente a la predicción, con una línea horizontal en cero y los ejes rotulados.

validation_residuals = y_validation - model_validation_predictions

plt.figure(figsize = (7, 4.5)) # (gráfico de residuos)
plt.scatter(model_validation_predictions, validation_residuals, alpha = 0.6)
plt.xlabel(f"Predicción de {target_name} (MPa)")
plt.ylabel("Residuo: observado - predicho (MPa)")
plt.title("Residuos frente a predicción (validación)")
plt.tight_layout()
plt.show()

# LECTURA DE LOS RESIDUOS. Completa cada línea:
# Patrón observado (sin patrón aparente, curvatura o abanico): podemos observar que tiene un patrón de abanico, osea, la dispersión creece con la predicción
# Qué podría indicar (hipótesis prudente): puede indicar que el error no se reparte de formas iguales en todo el rango de predicciones y que quedan relaciones no lineales sin recoger por la recta.
# Con qué criterio de linealidad se relaciona: con si los errores mantienen una dispersión parecida en todo el rango y con si la relación sigue una forma lineal o deja interacciones sin capturar.


# ---------------------------------------------------------------------------
# TAREA 7 · PREDICCIÓN DE DOS MEZCLAS NUEVAS Y LÍMITES
# ---------------------------------------------------------------------------
# Valores en el orden de las características de UCI:
# cemento, escoria, ceniza volante, agua, superplastificante,
# árido grueso, árido fino (kg/m³) y edad (días).
new_mixtures = pd.DataFrame(
    [
        [350, 100, 0, 180, 8, 1000, 750, 28],
        [300, 0, 100, 190, 6, 980, 780, 56],
    ],
    columns=feature_names,
    index=["Mezcla A", "Mezcla B"],
)

# 1. Comprueba, para cada valor, si está dentro del rango de X_train.
# 2. Predice la resistencia de ambas mezclas con el modelo ajustado.
# 3. Muestra las predicciones en MPa, rotuladas.

# ...

# LÍMITES DEL MODELO. Completa con dos límites concretos:
# Límite 1: ...
# Límite 2: ...
