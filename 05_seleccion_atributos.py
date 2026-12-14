
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier


# ==========================================
# 1. CARGAR LOS DATOS DE ENTRENAMIENTO
# ==========================================

X_train = np.load("datos/X_train_transformado.npy")

y_train = pd.read_csv("datos/y_train.csv")["y_train"]

nombres = pd.read_csv(
    "datos/nombres_variables_transformadas.csv"
)["variable_transformada"]

print("Datos de entrenamiento:", X_train.shape)
print("Variable objetivo:", y_train.shape)
print("Nombres de variables:", len(nombres))


# ==========================================
# 2. ENTRENAR RANDOM FOREST PRELIMINAR
# ==========================================

modelo = RandomForestClassifier(
    n_estimators=300,
    class_weight="balanced_subsample",
    max_features="sqrt",
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

print("\nEntrenando Random Forest para evaluar atributos...")

modelo.fit(X_train, y_train)


# ==========================================
# 3. CALCULAR IMPORTANCIA DE ATRIBUTOS
# ==========================================

importancias = modelo.feature_importances_

resultados = pd.DataFrame({
    "variable": nombres,
    "importancia": importancias
})

resultados = resultados.sort_values(
    by="importancia",
    ascending=False
).reset_index(drop=True)

resultados["importancia_acumulada"] = (
    resultados["importancia"].cumsum()
)


# ==========================================
# 4. MOSTRAR LAS 20 VARIABLES MAS IMPORTANTES
# ==========================================

print("\n===== 20 VARIABLES MAS IMPORTANTES =====")

print(
    resultados.head(20).to_string(
        index=False,
        formatters={
            "importancia": "{:.5f}".format,
            "importancia_acumulada": "{:.4f}".format
        }
    )
)


# ==========================================
# 5. REVISAR IMPORTANCIA ACUMULADA
# ==========================================

print("\n===== IMPORTANCIA ACUMULADA =====")

for cantidad in [10, 15, 20, 30]:

    acumulada = resultados.head(cantidad)[
        "importancia"
    ].sum()

    print(
        f"Primeras {cantidad} variables: "
        f"{acumulada:.4f} "
        f"({acumulada * 100:.2f}%)"
    )


# ==========================================
# 6. GUARDAR RESULTADOS
# ==========================================

resultados.to_csv(
    "datos/importancia_atributos.csv",
    index=False
)


# ==========================================
# 7. GENERAR GRAFICO
# ==========================================

top_15 = resultados.head(15).sort_values(
    by="importancia",
    ascending=True
)

plt.figure(figsize=(10, 7))

plt.barh(
    top_15["variable"],
    top_15["importancia"]
)

plt.title("15 atributos con mayor importancia - Random Forest")
plt.xlabel("Importancia")
plt.ylabel("Variables")

plt.tight_layout()

plt.savefig(
    "datos/importancia_atributos.png",
    dpi=300
)

plt.show()


print("\nProceso de selección de atributos finalizado.")
print("Resultados guardados correctamente.")


# ==========================================
# 8. AGRUPAR IMPORTANCIA POR VARIABLE ORIGINAL
# ==========================================

print("\n===== IMPORTANCIA POR VARIABLE ORIGINAL =====")

variables_originales = [
    "age",
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "day_of_week",
    "campaign",
    "previous",
    "poutcome",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed",
    "previously_contacted",
    "days_since_previous"
]

def obtener_variable_original(nombre):

    if nombre.startswith("numericas__"):
        return nombre.replace("numericas__", "", 1)

    if nombre.startswith("categoricas__"):

        nombre_categoria = nombre.replace(
            "categoricas__", "", 1
        )

        for variable in variables_originales:
            if nombre_categoria.startswith(variable + "_"):
                return variable

    return nombre


resultados["variable_original"] = (
    resultados["variable"].apply(obtener_variable_original)
)

importancia_agrupada = (
    resultados.groupby("variable_original")["importancia"]
    .sum()
    .sort_values(ascending=False)
    .reset_index()
)

importancia_agrupada["porcentaje"] = (
    importancia_agrupada["importancia"] * 100
)

print(
    importancia_agrupada.to_string(
        index=False,
        formatters={
            "importancia": "{:.5f}".format,
            "porcentaje": "{:.2f}%".format
        }
    )
)

importancia_agrupada.to_csv(
    "datos/importancia_por_variable_original.csv",
    index=False
)

print("\nImportancia agrupada guardada correctamente.")
