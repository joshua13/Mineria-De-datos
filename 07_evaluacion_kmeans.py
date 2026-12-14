
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score

# ==========================================
# 1. CARGAR LOS DATOS
# ==========================================

X = np.load("datos/X_clustering_transformado.npy")

print("Dataset cargado correctamente")
print("Dimensiones:", X.shape)

# ==========================================
# 2. TOMAR UNA MUESTRA
# ==========================================

# Evaluaremos los grupos utilizando una muestra aleatoria
# para reducir el tiempo de cálculo de las métricas.

rng = np.random.RandomState(42)

cantidad_muestra = min(5000, len(X))
indices = rng.choice(len(X), size=cantidad_muestra, replace=False)

X_muestra = X[indices]

print("\nMuestra seleccionada:", X_muestra.shape)

# ==========================================
# 3. EVALUAR DISTINTOS VALORES DE K
# ==========================================

resultados = []

valores_k = range(2, 9)

for k in valores_k:

    print(f"\nEvaluando K = {k}...")

    modelo = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    etiquetas = modelo.fit_predict(X_muestra)

    inercia = modelo.inertia_

    silhouette = silhouette_score(
        X_muestra,
        etiquetas
    )

    davies_bouldin = davies_bouldin_score(
        X_muestra,
        etiquetas
    )

    resultados.append({
        "k": k,
        "inercia": inercia,
        "silhouette": silhouette,
        "davies_bouldin": davies_bouldin
    })

# ==========================================
# 4. MOSTRAR RESULTADOS
# ==========================================

df_resultados = pd.DataFrame(resultados)

print("\n===== RESULTADOS EVALUACION K-MEANS =====")
print(df_resultados.to_string(index=False))

df_resultados.to_csv(
    "datos/evaluacion_kmeans.csv",
    index=False
)

# ==========================================
# 5. GRAFICO DEL METODO DEL CODO
# ==========================================

plt.figure(figsize=(9, 5))

plt.plot(
    df_resultados["k"],
    df_resultados["inercia"],
    marker="o"
)

plt.title("Metodo del codo - K-Means")
plt.xlabel("Cantidad de clusters (K)")
plt.ylabel("Inercia")
plt.xticks(list(valores_k))
plt.grid(True)

plt.savefig(
    "datos/metodo_del_codo.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ==========================================
# 6. GRAFICO SILHOUETTE
# ==========================================

plt.figure(figsize=(9, 5))

plt.plot(
    df_resultados["k"],
    df_resultados["silhouette"],
    marker="o"
)

plt.title("Evaluacion Silhouette - K-Means")
plt.xlabel("Cantidad de clusters (K)")
plt.ylabel("Coeficiente Silhouette")
plt.xticks(list(valores_k))
plt.grid(True)

plt.savefig(
    "datos/evaluacion_silhouette.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ==========================================
# 7. GRAFICO DAVIES-BOULDIN
# ==========================================

plt.figure(figsize=(9, 5))

plt.plot(
    df_resultados["k"],
    df_resultados["davies_bouldin"],
    marker="o"
)

plt.title("Evaluacion Davies-Bouldin - K-Means")
plt.xlabel("Cantidad de clusters (K)")
plt.ylabel("Indice Davies-Bouldin")
plt.xticks(list(valores_k))
plt.grid(True)

plt.savefig(
    "datos/evaluacion_davies_bouldin.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nEvaluacion de K-Means finalizada.")
print("Resultados y graficos guardados en la carpeta datos.")
