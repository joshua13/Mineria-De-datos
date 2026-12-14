
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score

# =====================================================
# 1. CARGAR LOS DATOS
# =====================================================

X = np.load("datos/X_clustering_transformado.npy")
datos = pd.read_csv("datos/bank_marketing_preparado.csv")

print("Dataset completo:", X.shape)

# =====================================================
# 2. TOMAR LA MISMA MUESTRA DE 5.000 REGISTROS
# =====================================================

muestra = datos.sample(n=5000, random_state=42)
indices = muestra.index.to_numpy()

X_muestra = X[indices]
y_muestra = muestra["y"].to_numpy()

print("Muestra utilizada:", X_muestra.shape)

# =====================================================
# 3. EVALUAR K-MEANS CON LA MISMA MUESTRA
# =====================================================

print("\n===== K-MEANS: 3 CLUSTERS =====")

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

etiquetas_kmeans = kmeans.fit_predict(X_muestra)

sil_kmeans = silhouette_score(X_muestra, etiquetas_kmeans)
db_kmeans = davies_bouldin_score(X_muestra, etiquetas_kmeans)

print("Silhouette:", round(sil_kmeans, 4))
print("Davies-Bouldin:", round(db_kmeans, 4))

# =====================================================
# 4. EVALUAR CLUSTERING JERARQUICO
# =====================================================

print("\n===== CLUSTERING JERARQUICO: 3 CLUSTERS =====")

jerarquico = AgglomerativeClustering(
    n_clusters=3,
    linkage="ward"
)

etiquetas_jerarquico = jerarquico.fit_predict(X_muestra)

sil_jerarquico = silhouette_score(
    X_muestra,
    etiquetas_jerarquico
)

db_jerarquico = davies_bouldin_score(
    X_muestra,
    etiquetas_jerarquico
)

print("Silhouette:", round(sil_jerarquico, 4))
print("Davies-Bouldin:", round(db_jerarquico, 4))

# =====================================================
# 5. COMPARAR LOS RESULTADOS
# =====================================================

comparacion = pd.DataFrame({
    "Algoritmo": ["K-Means", "Jerarquico Aglomerativo"],
    "Silhouette": [sil_kmeans, sil_jerarquico],
    "Davies-Bouldin": [db_kmeans, db_jerarquico]
})

print("\n===== COMPARACION DE ALGORITMOS =====")
print(comparacion.to_string(index=False))

# =====================================================
# 6. DISTRIBUCION DE CLIENTES POR CLUSTER
# =====================================================

print("\n===== TAMAÑO DE LOS CLUSTERS =====")

print("\nK-Means:")
print(pd.Series(etiquetas_kmeans).value_counts().sort_index())

print("\nJerarquico:")
print(pd.Series(etiquetas_jerarquico).value_counts().sort_index())

# =====================================================
# 7. RELACION ENTRE CLUSTERS Y CONTRATACION
# =====================================================

print("\n===== CONTRATACION POR CLUSTER: K-MEANS =====")

tabla_kmeans = pd.crosstab(
    etiquetas_kmeans,
    y_muestra,
    normalize="index"
) * 100

print(tabla_kmeans.round(2))

print("\n===== CONTRATACION POR CLUSTER: JERARQUICO =====")

tabla_jerarquico = pd.crosstab(
    etiquetas_jerarquico,
    y_muestra,
    normalize="index"
) * 100

print(tabla_jerarquico.round(2))

print("\nAnalisis de clustering finalizado.")
