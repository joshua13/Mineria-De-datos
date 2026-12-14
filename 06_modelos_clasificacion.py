
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)


# ==========================================
# 1. CARGAR EL DATASET PREPARADO
# ==========================================

datos = pd.read_csv("datos/bank_marketing_preparado.csv")

print("Dataset cargado:", datos.shape)


# ==========================================
# 2. DEFINIR VARIABLES
# ==========================================

columnas_numericas = [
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

columnas_categoricas = [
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

X = datos[columnas_numericas + columnas_categoricas]
y = datos["y"]

print("\nVariables predictoras:", X.shape)
print("Variable objetivo:", y.shape)


# ==========================================
# 3. DIVIDIR ENTRENAMIENTO Y PRUEBA
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n===== DIVISION DE DATOS =====")
print("Entrenamiento:", X_train.shape)
print("Prueba:", X_test.shape)


# ==========================================
# 4. CREAR PREPROCESADOR
# ==========================================

preprocesador = ColumnTransformer(
    transformers=[
        (
            "numericas",
            StandardScaler(),
            columnas_numericas
        ),
        (
            "categoricas",
            OneHotEncoder(handle_unknown="ignore"),
            columnas_categoricas
        )
    ]
)


# ==========================================
# 5. DEFINIR LOS MODELOS
# ==========================================

modelos = {

    "Regresion Logistica": LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced_subsample",
        max_features="sqrt",
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
}


# ==========================================
# 6. CONFIGURAR VALIDACION CRUZADA
# ==========================================

validacion = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

metricas_cv = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1"
}


# ==========================================
# 7. ENTRENAR Y EVALUAR LOS MODELOS
# ==========================================

resultados_cv = []
resultados_prueba = []

for nombre, modelo in modelos.items():

    print("\n" + "=" * 55)
    print("MODELO:", nombre)
    print("=" * 55)

    # Crear pipeline para evitar fuga de información.
    pipeline = Pipeline([
        ("preprocesamiento", preprocesador),
        ("modelo", modelo)
    ])

    # --------------------------------------
    # VALIDACION CRUZADA
    # --------------------------------------

    print("\nEjecutando validacion cruzada de 5 pliegues...")

    resultados = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=validacion,
        scoring=metricas_cv,
        n_jobs=1
    )

    promedio = {}

    for metrica in metricas_cv:

        valores = resultados["test_" + metrica]

        media = valores.mean()
        desviacion = valores.std()

        promedio[metrica] = media

        print(
            f"{metrica}: {media:.4f} "
            f"(desviacion: {desviacion:.4f})"
        )

    resultados_cv.append({
        "modelo": nombre,
        **promedio
    })

    # --------------------------------------
    # ENTRENAMIENTO FINAL
    # --------------------------------------

    print("\nEntrenando modelo con todo el conjunto de entrenamiento...")

    pipeline.fit(X_train, y_train)

    # --------------------------------------
    # EVALUACION CON DATOS DE PRUEBA
    # --------------------------------------

    predicciones = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predicciones)
    precision = precision_score(
        y_test, predicciones, zero_division=0
    )
    recall = recall_score(
        y_test, predicciones, zero_division=0
    )
    f1 = f1_score(
        y_test, predicciones, zero_division=0
    )

    print("\n===== RESULTADOS EN PRUEBA =====")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")

    print("\n===== INFORME DE CLASIFICACION =====")

    print(
        classification_report(
            y_test,
            predicciones,
            target_names=["No contrato", "Si contrato"],
            zero_division=0
        )
    )

    resultados_prueba.append({
        "modelo": nombre,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    })

    # --------------------------------------
    # MATRIZ DE CONFUSION
    # --------------------------------------

    matriz = confusion_matrix(y_test, predicciones)

    print("\n===== MATRIZ DE CONFUSION =====")
    print(matriz)

    visualizacion = ConfusionMatrixDisplay(
        confusion_matrix=matriz,
        display_labels=["No contrato", "Si contrato"]
    )

    visualizacion.plot(cmap="Blues", values_format="d")

    plt.title("Matriz de confusion - " + nombre)
    plt.tight_layout()

    nombre_archivo = (
        "datos/matriz_confusion_"
        + nombre.lower().replace(" ", "_")
        + ".png"
    )

    plt.savefig(nombre_archivo, dpi=300)
    plt.close()

    print("Grafico guardado:", nombre_archivo)


# ==========================================
# 8. COMPARAR RESULTADOS
# ==========================================

tabla_cv = pd.DataFrame(resultados_cv)
tabla_prueba = pd.DataFrame(resultados_prueba)

print("\n===== COMPARACION VALIDACION CRUZADA =====")
print(tabla_cv.round(4).to_string(index=False))

print("\n===== COMPARACION CONJUNTO DE PRUEBA =====")
print(tabla_prueba.round(4).to_string(index=False))


# ==========================================
# 9. GUARDAR RESULTADOS
# ==========================================

tabla_cv.to_csv(
    "datos/resultados_validacion_cruzada.csv",
    index=False
)

tabla_prueba.to_csv(
    "datos/resultados_clasificacion_prueba.csv",
    index=False
)

print("\n=========================================")
print("EVALUACION DE CLASIFICACION FINALIZADA")
print("Resultados guardados correctamente.")
print("=========================================")
