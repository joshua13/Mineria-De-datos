
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans

# =====================================================
# 1. PREPARAR CARPETA DE RESULTADOS
# =====================================================

os.makedirs("resultados", exist_ok=True)

# =====================================================
# 2. CARGAR DATOS Y GENERAR CLUSTERS
# =====================================================

X = np.load("datos/X_clustering_transformado.npy")
datos = pd.read_csv("datos/bank_marketing_preparado.csv")

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

datos["cluster"] = kmeans.fit_predict(X)

print("Clusters generados:")
print(datos["cluster"].value_counts().sort_index())

# =====================================================
# 3. RESUMEN DE LOS CLUSTERS
# =====================================================

resumen = datos.groupby("cluster").agg(
    clientes=("y", "count"),
    contratacion=("y", "mean")
)

resumen["contratacion"] *= 100

print("\nResumen de clusters:")
print(resumen.round(2))

# =====================================================
# 4. GRAFICO: CANTIDAD DE CLIENTES POR CLUSTER
# =====================================================

plt.figure(figsize=(8, 5))

resumen["clientes"].plot(kind="bar")

plt.title("Cantidad de clientes por segmento")
plt.xlabel("Cluster")
plt.ylabel("Cantidad de clientes")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    "resultados/01_cantidad_clientes_clusters.png",
    dpi=300
)

plt.close()

# =====================================================
# 5. GRAFICO: CONTRATACION POR CLUSTER
# =====================================================

plt.figure(figsize=(8, 5))

resumen["contratacion"].plot(kind="bar")

plt.title("Porcentaje de contratación por segmento")
plt.xlabel("Cluster")
plt.ylabel("Clientes que contrataron (%)")
plt.xticks(rotation=0)
plt.ylim(0, 100)
plt.tight_layout()

plt.savefig(
    "resultados/02_contratacion_clusters.png",
    dpi=300
)

plt.close()

# =====================================================
# 6. GRAFICO: IMPORTANCIA DE ATRIBUTOS
# =====================================================

importancias = pd.read_csv(
    "datos/importancia_por_variable_original.csv"
)

importancias = importancias.sort_values(
    "importancia",
    ascending=False
).head(10)

plt.figure(figsize=(10, 6))

plt.barh(
    importancias["variable_original"],
    importancias["importancia"] * 100
)

plt.title("Diez atributos más importantes para la clasificación")
plt.xlabel("Importancia (%)")
plt.ylabel("Variable")
plt.gca().invert_yaxis()
plt.tight_layout()

plt.savefig(
    "resultados/03_importancia_atributos.png",
    dpi=300
)

plt.close()

# =====================================================
# 7. GRAFICO: COMPARACION DE MODELOS
# =====================================================

modelos = pd.DataFrame({
    "Modelo": ["Regresión Logística", "Random Forest"],
    "Accuracy": [0.8354, 0.8891],
    "Precision": [0.3684, 0.5074],
    "Recall": [0.6455, 0.5172],
    "F1": [0.4691, 0.5123]
})

metricas = modelos.set_index("Modelo")

metricas.plot(
    kind="bar",
    figsize=(10, 6)
)

plt.title("Comparación de modelos de clasificación")
plt.xlabel("Modelo")
plt.ylabel("Valor de la métrica")
plt.xticks(rotation=0)
plt.ylim(0, 1)
plt.legend(title="Métricas")
plt.tight_layout()

plt.savefig(
    "resultados/04_comparacion_modelos.png",
    dpi=300
)

plt.close()

# =====================================================
# 8. GUARDAR RESUMEN DE CLUSTERS
# =====================================================

resumen.to_csv(
    "resultados/resumen_clusters.csv",
    encoding="utf-8-sig"
)

print("\nVisualizaciones generadas correctamente.")
print("Revisa la carpeta resultados.")
