
import os
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay

# ============================================================
# CONFIGURACION
# ============================================================

CARPETA_RESULTADOS = "resultados"

os.makedirs(CARPETA_RESULTADOS, exist_ok=True)

print("=" * 60)
print("GENERACION DE GRAFICOS PARA EL INFORME")
print("=" * 60)


def guardar_grafico(nombre):
    ruta = os.path.join(CARPETA_RESULTADOS, nombre)
    plt.tight_layout()
    plt.savefig(ruta, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Grafico guardado: {ruta}")


# ============================================================
# 1. METODO DEL CODO
# ============================================================

k_values = [2, 3, 4, 5, 6, 7, 8]

inertias = [
    59524.870832,
    49487.870306,
    46203.398578,
    43435.601948,
    41078.483219,
    39403.189908,
    37667.680297
]

plt.figure(figsize=(9, 5))

plt.plot(
    k_values,
    inertias,
    marker="o",
    linewidth=2
)

plt.title("Metodo del codo para seleccionar clusters")
plt.xlabel("Cantidad de clusters (K)")
plt.ylabel("Inercia")
plt.xticks(k_values)
plt.grid(True, alpha=0.3)

guardar_grafico("05_metodo_codo.png")


# ============================================================
# 2. COEFICIENTE SILHOUETTE
# ============================================================

silhouette_values = [
    0.289306,
    0.286046,
    0.148159,
    0.157674,
    0.161775,
    0.159427,
    0.151502
]

plt.figure(figsize=(9, 5))

plt.plot(
    k_values,
    silhouette_values,
    marker="o",
    linewidth=2
)

plt.title("Comparacion del coeficiente Silhouette")
plt.xlabel("Cantidad de clusters (K)")
plt.ylabel("Coeficiente Silhouette")
plt.xticks(k_values)
plt.grid(True, alpha=0.3)

guardar_grafico("06_silhouette_clusters.png")


# ============================================================
# 3. MATRIZ DE CONFUSION - REGRESION LOGISTICA
# ============================================================

matriz_logistica = np.array([
    [6283, 1027],
    [329, 599]
])

plt.figure(figsize=(7, 6))

disp = ConfusionMatrixDisplay(
    confusion_matrix=matriz_logistica,
    display_labels=["No contrata", "Contrata"]
)

disp.plot(
    cmap="Blues",
    values_format="d",
    colorbar=False
)

plt.title("Matriz de confusion - Regresion Logistica")

guardar_grafico("07_matriz_logistica.png")


# ============================================================
# 4. MATRIZ DE CONFUSION - RANDOM FOREST
# ============================================================

matriz_random_forest = np.array([
    [6844, 466],
    [448, 480]
])

plt.figure(figsize=(7, 6))

disp = ConfusionMatrixDisplay(
    confusion_matrix=matriz_random_forest,
    display_labels=["No contrata", "Contrata"]
)

disp.plot(
    cmap="Greens",
    values_format="d",
    colorbar=False
)

plt.title("Matriz de confusion - Random Forest")

guardar_grafico("08_matriz_random_forest.png")


# ============================================================
# 5. COMPARACION DE MODELOS DE CLASIFICACION
# ============================================================

metricas = ["Accuracy", "Precision", "Recall", "F1"]

logistica = [0.8354, 0.3684, 0.6455, 0.4691]
random_forest = [0.8891, 0.5074, 0.5172, 0.5123]

x = np.arange(len(metricas))
ancho = 0.35

plt.figure(figsize=(10, 6))

plt.bar(
    x - ancho / 2,
    logistica,
    ancho,
    label="Regresion Logistica"
)

plt.bar(
    x + ancho / 2,
    random_forest,
    ancho,
    label="Random Forest"
)

plt.title("Comparacion de modelos de clasificacion")
plt.xlabel("Metricas")
plt.ylabel("Resultado")
plt.xticks(x, metricas)
plt.ylim(0, 1)
plt.legend()
plt.grid(axis="y", alpha=0.3)

guardar_grafico("09_comparacion_modelos.png")


# ============================================================
# FINAL
# ============================================================

print("\n" + "=" * 60)
print("GENERACION DE GRAFICOS FINALIZADA")
print("=" * 60)

print("\nArchivos generados:")
for archivo in sorted(os.listdir(CARPETA_RESULTADOS)):
    if archivo.endswith(".png"):
        print("-", archivo)
