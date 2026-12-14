
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score

# ==========================================
# 1. CARGAR LOS DATOS
# ==========================================

X = np.load("datos/X_clustering_transformado.npy")

datos = pd.read_csv("datos/bank_marketing_preparado.csv")

print("Datos transformados:", X.shape)
print("Datos originales preparados:", datos.shape)

# ==========================================
# 2. SELECCIONAR MUESTRA PARA METRICAS
# ==========================================

rng = np.random.RandomState(42)

indices = rng.choice(
    len(X),
    size=min(5000, len(X)),
    replace=False
)

X_muestra = X[indices]

# ==========================================
# 3. COMPARAR K = 2 Y K = 3
# ==========================================

resultados = []
asignaciones = pd.DataFrame()

for k in [2, 3]:

    print("\n" + "=" * 45)
    print(f"ENTRENANDO K-MEANS CON K = {k}")
    print("=" * 45)

    modelo = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    # Entrenar con todos los registros
    etiquetas_completas = modelo.fit_predict(X)

    # Obtener etiquetas de la muestra
    etiquetas_muestra = etiquetas_completas[indices]

    # Calcular metricas sobre la misma muestra
    silhouette = silhouette_score(
        X_muestra,
        etiquetas_muestra
    )

    davies = davies_bouldin_score(
        X_muestra,
        etiquetas_muestra
    )

    print(f"Inercia: {modelo.inertia_:.4f}")
    print(f"Silhouette: {silhouette:.4f}")
    print(f"Davies-Bouldin: {davies:.4f}")

    # ======================================
    # 4. TAMAÑO DE CADA CLUSTER
    # ======================================

    conteos = pd.Series(etiquetas_completas).value_counts().sort_index()

    print("\nCantidad de clientes por cluster:")

    for cluster, cantidad in conteos.items():
        porcentaje = cantidad / len(X) * 100

        print(
            f"Cluster {cluster}: {cantidad} clientes "
            f"({porcentaje:.2f}%)"
        )

    # ======================================
    # 5. DISTRIBUCION DE LA VARIABLE Y
    # ======================================

    tabla = pd.crosstab(
        etiquetas_completas,
        datos["y"],
        normalize="index"
    ) * 100

    print("\nDistribucion porcentual de y por cluster:")
    print(tabla.round(2))

    # Guardar resultados
    resultados.append({
        "k": k,
        "inercia": modelo.inertia_,
        "silhouette": silhouette,
        "davies_bouldin": davies
    })

    asignaciones[f"cluster_k{k}"] = etiquetas_completas

# ==========================================
# 6. GUARDAR RESULTADOS
# ==========================================

asignaciones["y"] = datos["y"].values

asignaciones.to_csv(
    "datos/asignaciones_clusters.csv",
    index=False
)

pd.DataFrame(resultados).to_csv(
    "datos/comparacion_clusters_final.csv",
    index=False
)

print("\n=========================================")
print("COMPARACION FINALIZADA")
print("Archivos guardados en la carpeta datos.")
print("=========================================")
