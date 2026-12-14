
# ============================================
# TRABAJO MINERIA DE DATOS - SEMANA 4
# Dataset: Bank Marketing
# Etapa 1: Exploracion de datos
# ============================================

# 1. Importar libreria para trabajar con datos
import pandas as pd

# 2. Cargar el conjunto de datos
ruta_archivo = "datos/bank-additional-full.csv"

df = pd.read_csv(ruta_archivo, sep=";")

# 3. Mostrar los primeros registros
print("\n===== PRIMEROS 5 REGISTROS =====")
print(df.head())

# 4. Mostrar cantidad de filas y columnas
print("\n===== DIMENSIONES DEL DATASET =====")
print("Cantidad de registros y columnas:", df.shape)

# 5. Mostrar informacion general
print("\n===== INFORMACION GENERAL =====")
df.info()

# 6. Revisar valores faltantes
print("\n===== VALORES FALTANTES =====")
print(df.isnull().sum())


# 7. Identificar valores desconocidos (unknown)
print("\n===== VALORES DESCONOCIDOS =====")

for columna in df.columns:
    cantidad = (df[columna] == "unknown").sum()

    if cantidad > 0:
        porcentaje = (cantidad / len(df)) * 100
        print(
            f"{columna}: {cantidad} "
            f"({porcentaje:.2f}%)"
        )

# 8. Analizar la variable objetivo
print("\n===== DISTRIBUCION DE LA VARIABLE OBJETIVO =====")

cantidad_clientes = df["y"].value_counts()
porcentaje_clientes = df["y"].value_counts(normalize=True) * 100

for categoria in cantidad_clientes.index:
    print(
        f"{categoria}: {cantidad_clientes[categoria]} "
        f"({porcentaje_clientes[categoria]:.2f}%)"
    )


# 9. Analizar estadisticas de variables numericas

print("\n===== ESTADISTICAS DE VARIABLES NUMERICAS =====")

print(df.describe().T)

# 10. Analizar las variables categoricas

print("\n===== CANTIDAD DE CATEGORIAS POR VARIABLE =====")

columnas_categoricas = df.select_dtypes(
    include=["object", "str"]
).columns

for columna in columnas_categoricas:
    print(f"\nVariable: {columna}")
    print(df[columna].value_counts().head(10))


# 11. Deteccion de posibles valores extremos (IQR)

print("\n===== DETECCION DE POSIBLES OUTLIERS =====")

# Variables numericas que analizaremos.
# Excluimos duration por posible fuga de informacion.
# Excluimos pdays porque el valor 999 tiene un significado especial.

columnas_analizar = [
    "age",
    "campaign",
    "previous",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed"
]

for columna in columnas_analizar:

    q1 = df[columna].quantile(0.25)
    q3 = df[columna].quantile(0.75)

    iqr = q3 - q1

    limite_inferior = q1 - 1.5 * iqr
    limite_superior = q3 + 1.5 * iqr

    outliers = df[
        (df[columna] < limite_inferior) |
        (df[columna] > limite_superior)
    ]

    print(f"\nVariable: {columna}")
    print("Limite inferior:", round(limite_inferior, 2))
    print("Limite superior:", round(limite_superior, 2))
    print("Posibles outliers:", len(outliers))


# 12. Revision de valores especiales en pdays

print("\n===== REVISION DE PDAYS =====")

print("\nFrecuencia de valores en pdays:")
print(df["pdays"].value_counts().sort_index().head(20))

print("\nCantidad de clientes con pdays = 999:")
print((df["pdays"] == 999).sum())

print("\nCantidad de clientes con pdays diferente de 999:")
print((df["pdays"] != 999).sum())
