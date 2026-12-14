
import pandas as pd

# ==========================================
# 1. CARGAR LOS DATOS
# ==========================================

datos = pd.read_csv("datos/bank_marketing_preparado.csv")
clusters = pd.read_csv("datos/asignaciones_clusters.csv")

# Incorporar la asignacion de K = 3
datos["cluster"] = clusters["cluster_k3"]

print("Datos cargados correctamente")
print("Cantidad de registros:", len(datos))

# ==========================================
# 2. TAMANO Y CONTRATACION POR CLUSTER
# ==========================================

print("\n===== TAMANO Y CONTRATACION POR CLUSTER =====")

resumen = datos.groupby("cluster").agg(
    clientes=("y", "count"),
    contrataciones=("y", "sum"),
    tasa_contratacion=("y", "mean")
)

resumen["porcentaje_clientes"] = (
    resumen["clientes"] / len(datos) * 100
)

resumen["tasa_contratacion"] *= 100

print(resumen.round(2))

resumen.to_csv("datos/resumen_clusters.csv")

# ==========================================
# 3. PERFIL DE VARIABLES NUMERICAS
# ==========================================

variables_numericas = [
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

print("\n===== PERFIL DE VARIABLES NUMERICAS =====")

perfil_numerico = datos.groupby("cluster")[
    variables_numericas
].agg(["mean", "median"])

print(perfil_numerico.round(2).to_string())

perfil_numerico.to_csv(
    "datos/perfil_numerico_clusters.csv"
)

# ==========================================
# 4. PERFIL DE VARIABLES CATEGORICAS
# ==========================================

variables_categoricas = [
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

print("\n===== PERFIL DE VARIABLES CATEGORICAS =====")

resultados_categoricos = []

for variable in variables_categoricas:

    print("\n" + "=" * 55)
    print(f"VARIABLE: {variable}")
    print("=" * 55)

    tabla = pd.crosstab(
        datos["cluster"],
        datos[variable],
        normalize="index"
    ) * 100

    print(tabla.round(2).to_string())

    # Guardar resultados en formato largo
    tabla_larga = (
        tabla.reset_index()
        .melt(
            id_vars="cluster",
            var_name="categoria",
            value_name="porcentaje"
        )
    )

    tabla_larga["variable"] = variable

    resultados_categoricos.append(tabla_larga)

# Unir resultados de todas las variables
perfil_categorico = pd.concat(
    resultados_categoricos,
    ignore_index=True
)

perfil_categorico.to_csv(
    "datos/perfil_categorico_clusters.csv",
    index=False
)

print("\n=========================================")
print("PERFIL DE CLUSTERS FINALIZADO")
print("Archivos guardados en la carpeta datos.")
print("=========================================")
