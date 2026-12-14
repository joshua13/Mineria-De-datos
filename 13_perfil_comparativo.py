
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans, AgglomerativeClustering

# =====================================================
# 1. CARGAR Y SELECCIONAR LA MISMA MUESTRA
# =====================================================

X = np.load("datos/X_clustering_transformado.npy")
datos = pd.read_csv("datos/bank_marketing_preparado.csv")

muestra = datos.sample(n=5000, random_state=42).copy()
indices = muestra.index.to_numpy()
X_muestra = X[indices]

# =====================================================
# 2. GENERAR LOS CLUSTERS
# =====================================================

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

jerarquico = AgglomerativeClustering(
    n_clusters=3,
    linkage="ward"
)

muestra["cluster_kmeans"] = kmeans.fit_predict(X_muestra)
muestra["cluster_jerarquico"] = jerarquico.fit_predict(X_muestra)

# =====================================================
# 3. VARIABLES PARA PERFILAR LOS SEGMENTOS
# =====================================================

numericas = [
    "age",
    "campaign",
    "previous",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed"
]

categoricas = [
    "job",
    "marital",
    "education",
    "contact",
    "month",
    "poutcome"
]

# =====================================================
# 4. FUNCION PARA ANALIZAR CADA ALGORITMO
# =====================================================

def analizar_perfiles(df, columna_cluster, nombre):

    print("\n" + "=" * 60)
    print("PERFILES:", nombre)
    print("=" * 60)

    for cluster in sorted(df[columna_cluster].unique()):

        grupo = df[df[columna_cluster] == cluster]

        print(f"\n--- CLUSTER {cluster} ---")
        print("Cantidad de clientes:", len(grupo))

        contratacion = grupo["y"].mean() * 100
        print("Contratación:", round(contratacion, 2), "%")

        print("\nPromedios de variables numéricas:")
        print(grupo[numericas].mean().round(2).to_string())

        print("\nCategorías más frecuentes:")

        for variable in categoricas:

            porcentajes = (
                grupo[variable]
                .value_counts(normalize=True)
                .head(3) * 100
            )

            print(f"\n{variable}:")
            print(porcentajes.round(2).to_string())

# =====================================================
# 5. PERFILAR AMBOS ALGORITMOS
# =====================================================

analizar_perfiles(
    muestra,
    "cluster_kmeans",
    "K-MEANS"
)

analizar_perfiles(
    muestra,
    "cluster_jerarquico",
    "JERARQUICO AGLOMERATIVO"
)

print("\nComparación de perfiles finalizada.")
