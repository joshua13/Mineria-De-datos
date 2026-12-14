
import pandas as pd

# ==========================================
# 1. CARGAR EL DATASET ORIGINAL
# ==========================================

ruta_archivo = "datos/bank-additional-full.csv"

df = pd.read_csv(ruta_archivo, sep=";")

print("Dataset original:", df.shape)


# ==========================================
# 2. CREAR UNA COPIA PARA TRABAJAR
# ==========================================

datos = df.copy()


# ==========================================
# 3. TRATAR LA VARIABLE PDAYS
# ==========================================

# Identificar si el cliente tuvo contacto anterior.
datos["previously_contacted"] = (
    datos["pdays"] != 999
).astype(int)

# Conservar los días transcurridos solo cuando
# existió un contacto anterior.
# Para los demás casos se utiliza 0 y se conserva
# la información mediante previously_contacted.

datos["days_since_previous"] = datos["pdays"].replace(
    999, 0
)

# Eliminar la variable original porque contiene
# el código especial 999.
datos = datos.drop(columns=["pdays"])


# ==========================================
# 4. ELIMINAR DURATION
# ==========================================

# Duration se conoce después de realizar la llamada.
# Se excluye para evitar fuga de información.

datos = datos.drop(columns=["duration"])


# ==========================================
# 5. REVISAR VALORES UNKNOWN
# ==========================================

print("\n===== VALORES UNKNOWN =====")

for columna in datos.select_dtypes(include=["str"]).columns:

    cantidad = (datos[columna] == "unknown").sum()

    if cantidad > 0:
        print(f"{columna}: {cantidad}")


# ==========================================
# 6. CODIFICAR LA VARIABLE OBJETIVO
# ==========================================

# no = 0
# yes = 1

datos["y"] = datos["y"].map({
    "no": 0,
    "yes": 1
})


# ==========================================
# 7. COMPROBAR LOS DATOS PREPARADOS
# ==========================================

print("\n===== INFORMACION DEL DATASET PREPARADO =====")

print("Dimensiones:", datos.shape)

print("\nPrimeros registros:")
print(datos.head())

print("\nValores nulos:")
print(datos.isnull().sum().sum())

print("\nDistribución de la variable objetivo:")
print(datos["y"].value_counts())

print("\nColumnas del dataset:")
print(datos.columns.tolist())


# ==========================================
# 8. GUARDAR EL DATASET PREPARADO
# ==========================================

ruta_salida = "datos/bank_marketing_preparado.csv"

datos.to_csv(ruta_salida, index=False)

print("\nDataset preparado guardado correctamente.")
print("Archivo:", ruta_salida)


# ==========================================
# 9. REVISION DE VARIABLES CATEGORICAS
# ==========================================

print("\n===== REVISION DE VARIABLES CATEGORICAS =====")

columnas_categoricas = datos.select_dtypes(
    include=["str"]
).columns

for columna in columnas_categoricas:

    print(f"\nVariable: {columna}")
    print("Cantidad de categorias:", datos[columna].nunique())
    print("Categorias:", sorted(datos[columna].unique()))
