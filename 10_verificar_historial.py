
import pandas as pd

datos = pd.read_csv("datos/bank_marketing_preparado.csv")

print("===== VERIFICACION DE HISTORIAL =====")

print("\n1. Distribucion de previously_contacted:")
print(datos["previously_contacted"].value_counts(dropna=False))

print("\n2. Distribucion de poutcome:")
print(datos["poutcome"].value_counts(dropna=False))

print("\n3. Cruce entre previously_contacted y poutcome:")
tabla = pd.crosstab(
    datos["previously_contacted"],
    datos["poutcome"],
    margins=True
)

print(tabla)

print("\n4. Cruce porcentual:")
tabla_pct = pd.crosstab(
    datos["previously_contacted"],
    datos["poutcome"],
    normalize="index"
) * 100

print(tabla_pct.round(2))

print("\n5. Promedio de previous por poutcome:")
print(datos.groupby("poutcome")["previous"].agg(["count", "mean", "median"]))

print("\n6. Verificacion por cluster K=3:")
clusters = pd.read_csv("datos/asignaciones_clusters.csv")
datos["cluster"] = clusters["cluster_k3"]

print(
    pd.crosstab(
        datos["cluster"],
        datos["previously_contacted"]
    )
)

print("\nCruce de poutcome por cluster:")
print(
    pd.crosstab(
        datos["cluster"],
        datos["poutcome"]
    )
)
