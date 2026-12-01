# DECLARACIÓN DE USO DE IA
# Herramienta: ...
# Para qué la usé: ...
# Qué cambié o rechacé, y por qué: ...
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
Exclusiones y motivo: no se incluyen mezclas con características fuera del rango de validación.
Uso permitido de la predicción: estimación de la resistencia para planificación y diseño.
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

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
# ... (completa los dos gráficos en axes[0] y axes[1])
plt.tight_layout()
plt.show()

# VALORACIÓN INICIAL (indicios, no pruebas). Completa cada línea:
# Forma de la relación con el cemento: ...
# Forma de la relación con la edad: ...
# Dispersión a lo largo del rango: ...
# Aditividad (dos variables que podrían actuar conjuntamente): ...
# Independencia de las filas (qué sabemos de su procedencia): ...
# Ausencia de dependencia exacta entre características: ...
# ¿Es razonable intentar una regresión lineal como primer modelo?: ...


# ---------------------------------------------------------------------------
# TAREA 3 · AJUSTE DEL MODELO E INSPECCIÓN DE COEFICIENTES
# ---------------------------------------------------------------------------
# Ajusta `model` solo con entrenamiento. Después imprime el intercepto y una
# tabla con cada característica y su coeficiente.

...  # model.fit(...)

regression = model.named_steps["regression"]
coefficient_table = ...  # pd.DataFrame con columnas "feature" y "coefficient"

print("\nMODELO DE REGRESIÓN LINEAL MÚLTIPLE")
# ... (imprime el intercepto y coefficient_table)


# ---------------------------------------------------------------------------
# TAREA 4 · INTERPRETACIÓN DE DOS COEFICIENTES
# ---------------------------------------------------------------------------
# Elige dos coeficientes. Para cada uno, escribe una frase con: la condición
# sobre las demás características, el cambio de la característica con su
# unidad y el cambio asociado en la predicción en MPa. Explica después por qué
# no demuestran un efecto causal.
#
# Coeficiente 1: ...
# Coeficiente 2: ...
# Por qué no prueban causalidad: ...


# ---------------------------------------------------------------------------
# TAREA 5 · BASELINE Y MÉTRICAS SOBRE VALIDACIÓN
# ---------------------------------------------------------------------------
# 1. Construye el baseline de la media: la media de y_train asignada a todas
#    las filas de validación.
# 2. Calcula las predicciones del modelo para validación.
# 3. Calcula MAE, RMSE y R² del modelo y del baseline sobre validación.
# 4. Muestra una tabla comparativa rotulada.

baseline_validation_predictions = ...
model_validation_predictions = ...

# ... (cálculo de métricas y tabla comparativa)

# INTERPRETACIÓN DE LAS MÉTRICAS. Completa cada línea:
# ¿Supera el modelo al baseline?: ...
# Qué dice el MAE, en MPa: ...
# Qué añade el RMSE frente al MAE: ...
# Qué dice el R² y qué no dice: ...


# ---------------------------------------------------------------------------
# TAREA 6 · RESIDUOS FRENTE A PREDICCIÓN
# ---------------------------------------------------------------------------
# Calcula los residuos de validación (observado menos predicho) y represéntalos
# frente a la predicción, con una línea horizontal en cero y los ejes rotulados.

validation_residuals = ...

# ... (gráfico de residuos)

# LECTURA DE LOS RESIDUOS. Completa cada línea:
# Patrón observado (sin patrón aparente, curvatura o abanico): ...
# Qué podría indicar (hipótesis prudente): ...
# Con qué criterio de linealidad se relaciona: ...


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
