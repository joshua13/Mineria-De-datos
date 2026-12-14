
import pandas as pd

# ==========================================
# 1. CARGAR ARCHIVOS
# ==========================================

original = pd.read_csv(
    "datos/bank-additional-full.csv",
    sep=";"
)

preparado = pd.read_csv(
    "datos/bank_marketing_preparado.csv"
)

print("Original:", original.shape)
print("Preparado:", preparado.shape)

# ==========================================
# 2. REVISAR VARIABLES ORIGINALES
# ==========================================

print("\n===== ORIGINAL: PDAYS =====")
print(original["pdays"].value_counts().head(10))

print("\n===== ORIGINAL: PREVIOUS =====")
print(original["previous"].value_counts().sort_index())

print("\n===== ORIGINAL: POUTCOME =====")
print(original["poutcome"].value_counts())

# ==========================================
# 3. CRUZAR VARIABLES ORIGINALES
# ==========================================

print("\n===== PDAYS VS POUTCOME =====")

print(
    pd.crosstab(
        original["pdays"] == 999,
        original["poutcome"],
        rownames=["pdays_es_999"]
    )
)

print("\n===== PREVIOUS VS POUTCOME =====")

print(
    pd.crosstab(
        original["previous"] > 0,
        original["poutcome"],
        rownames=["previous_mayor_cero"]
    )
)

# ==========================================
# 4. COMPARAR TRANSFORMACION
# ==========================================

esperado = (original["pdays"] != 999).astype(int)

print("\n===== COMPARACION DE previously_contacted =====")

comparacion = pd.DataFrame({
    "esperado_desde_original": esperado,
    "guardado_en_preparado": preparado["previously_contacted"]
})

print(
    pd.crosstab(
        comparacion["esperado_desde_original"],
        comparacion["guardado_en_preparado"],
        rownames=["Calculado desde pdays"],
        colnames=["Guardado en preparado"]
    )
)

print("\n===== RESULTADO DE LA AUDITORIA =====")

print(
    "Diferencias:",
    (comparacion["esperado_desde_original"] !=
     comparacion["guardado_en_preparado"]).sum()
)

print("\nAuditoria finalizada.")

