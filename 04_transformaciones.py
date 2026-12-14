
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split


# ==========================================
# 1. CARGAR LOS DATOS PREPARADOS
# ==========================================

datos = pd.read_csv("datos/bank_marketing_preparado.csv")

print("Dataset cargado:", datos.shape)


# ==========================================
# 2. DEFINIR VARIABLES NUMERICAS Y CATEGORICAS
# ==========================================

columnas_numericas = [
    "age",
    "campaign",
    "previous",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed",
    "previously_contacted",
    "days_since_previous"
]

columnas_categoricas = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "day_of_week",
    "poutcome"
]


# ==========================================
# 3. SEPARAR VARIABLES PREDICTORAS Y OBJETIVO
# ==========================================

X = datos[columnas_numericas + columnas_categoricas]
y = datos["y"]

print("\nVariables predictoras:", X.shape)
print("Variable objetivo:", y.shape)


# ==========================================
# 4. DIVIDIR DATOS PARA CLASIFICACION
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n===== DIVISION DE CLASIFICACION =====")
print("Entrenamiento:", X_train.shape)
print("Prueba:", X_test.shape)


# ==========================================
# 5. CREAR TRANSFORMADOR
# ==========================================

transformador = ColumnTransformer(
    transformers=[
        (
            "numericas",
            StandardScaler(),
            columnas_numericas
        ),
        (
            "categoricas",
            OneHotEncoder(handle_unknown="ignore"),
            columnas_categoricas
        )
    ]
)


# ==========================================
# 6. TRANSFORMAR DATOS DE CLASIFICACION
# ==========================================

# El transformador aprende solamente de entrenamiento.
X_train_transformado = transformador.fit_transform(X_train)

# En prueba solamente aplica las transformaciones aprendidas.
X_test_transformado = transformador.transform(X_test)

print("\n===== CLASIFICACION TRANSFORMADA =====")
print("Entrenamiento transformado:", X_train_transformado.shape)
print("Prueba transformada:", X_test_transformado.shape)


# ==========================================
# 7. PREPARAR DATOS PARA CLUSTERING
# ==========================================

# Se excluye la variable objetivo y.
X_clustering = datos[columnas_numericas + columnas_categoricas]

transformador_clustering = ColumnTransformer(
    transformers=[
        (
            "numericas",
            StandardScaler(),
            columnas_numericas
        ),
        (
            "categoricas",
            OneHotEncoder(handle_unknown="ignore"),
            columnas_categoricas
        )
    ]
)

X_clustering_transformado = (
    transformador_clustering.fit_transform(X_clustering)
)

print("\n===== CLUSTERING TRANSFORMADO =====")
print("Datos para clustering:", X_clustering_transformado.shape)



# ==========================================
# 8. GUARDAR RESULTADOS
# ==========================================

import numpy as np

np.save(
    "datos/X_train_transformado.npy",
    X_train_transformado
)

np.save(
    "datos/X_test_transformado.npy",
    X_test_transformado
)

np.save(
    "datos/X_clustering_transformado.npy",
    X_clustering_transformado
)

pd.DataFrame({
    "y_train": y_train
}).to_csv("datos/y_train.csv", index=False)

pd.DataFrame({
    "y_test": y_test
}).to_csv("datos/y_test.csv", index=False)


# Guardar los nombres de las columnas resultantes.

nombres_variables = transformador.get_feature_names_out()

pd.DataFrame({
    "variable_transformada": nombres_variables
}).to_csv(
    "datos/nombres_variables_transformadas.csv",
    index=False
)

# ==========================================
# 9. COMPROBACIONES FINALES
# ==========================================

print("\n===== COMPROBACIONES FINALES =====")

print("Cantidad de variables transformadas:",
      len(nombres_variables))

print("\nDistribucion de y en entrenamiento:")
print(y_train.value_counts(normalize=True).round(4))

print("\nDistribucion de y en prueba:")
print(y_test.value_counts(normalize=True).round(4))

print("\nTodos los archivos fueron guardados correctamente.")
