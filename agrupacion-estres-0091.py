# ==========================================================
# EJERCICIO No. 25: AGRUPACION DE NIVELES DE ESTRES LABORAL
# Nombre: Ian Gutierrez Saucedo
# NC: 0091
# Aprendizaje No Supervisado - K-Means
# Python - Pandas - NumPy - Scikit-learn
# Matplotlib - Seaborn
# ==========================================================
# ==========================================================
# 1. IMPORTACION DE LIBRERIAS
# ==========================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import os
# ==========================================================
# 2. CREACION DEL DATASET DE EMPLEADOS
# ==========================================================
os.makedirs("datos", exist_ok=True)
datos_estres = {
    "Empleado_ID": [f"EMP-{i:03d}" for i in range(1, 19)],

    "Nivel_Cortisol": [
        8, 9, 7, 10, 26, 29, 25, 30, 16, 18, 15, 17,
        6, 12, 22, 32, 20, 11
    ],

    "Horas_Trabajo_Sem": [
        38, 40, 36, 40, 62, 68, 60, 65, 48, 50, 46, 49,
        35, 42, 55, 70, 53, 41
    ],

    "Estado_Bienestar": [
        "Equilibrado", "Relajado", "Equilibrado", "Saludable",
        "Burnout", "Sobrecarga", "Burnout", "Sobrecarga",
        "Tensión Leve", "Normal", "Tensión Leve", "Normal",
        "Saludable", "Relajado", "Sobrecarga", "Burnout",
        "Tensión Leve", "Normal"
    ]
}
df = pd.DataFrame(datos_estres)
df.to_csv("datos/empleados_estres.csv", index=False)
print("\n--- DATOS ORIGINALES DE EMPLEADOS ---")
print(df)
# ==========================================================
# 3. PREPROCESAMIENTO Y ESCALADO DE DATOS
# ==========================================================
X = df[["Nivel_Cortisol", "Horas_Trabajo_Sem"]]
scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)
print("\n--- DATOS ESCALADOS ---")
print(X_escalado)
# ==========================================================
# 4. ENTRENAMIENTO DEL MODELO K-MEANS
# ==========================================================
modelo_kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)
df["Segmento"] = modelo_kmeans.fit_predict(X_escalado)
print("\n--- EMPLEADOS AGRUPADOS ---")
print(df[
    ["Empleado_ID", "Nivel_Cortisol",
     "Horas_Trabajo_Sem", "Segmento"]
])
# ==========================================================
# 5. IDENTIFICACION DE LOS GRUPOS
# ==========================================================
# Calculamos los promedios de cada grupo
promedios = df.groupby("Segmento")[
    ["Nivel_Cortisol", "Horas_Trabajo_Sem"]
].mean()
print("\n--- PROMEDIOS POR GRUPO ---")
print(promedios)
# ==========================================================
# 6. SISTEMA DE RECOMENDACIONES DE BIENESTAR
# ==========================================================
catalogo_recomendaciones = {
    0: "Mantener habitos saludables y descanso adecuado",
    1: "Reducir la carga laboral y mejorar los descansos",
    2: "Realizar pausas activas y actividades de relajacion",
    3: "Buscar apoyo profesional y revisar las condiciones laborales"
}
# Asignamos recomendaciones segun el grupo
df["Recomendacion"] = df["Segmento"].map(
    catalogo_recomendaciones
)
print("\n--- SISTEMA DE RECOMENDACION DE BIENESTAR ---")
for _, fila in df.iterrows():
    print(
        f"Empleado: {fila['Empleado_ID']} "
        f"| Grupo: {fila['Segmento']} "
        f"| Recomendacion: {fila['Recomendacion']}"
    )
# ==========================================================
# 7. VISUALIZACION GRAFICA DE LOS CLUSTERS
# ==========================================================
plt.figure(figsize=(10, 6))
sns.scatterplot(
    data=df,
    x="Horas_Trabajo_Sem",
    y="Nivel_Cortisol",
    hue="Segmento",
    palette="viridis",
    s=150
)
plt.title(
    "Agrupacion de Niveles de Estres Laboral 0091",
    fontsize=14
)
plt.xlabel("Horas de Trabajo por Semana")
plt.ylabel("Nivel de Cortisol")
plt.legend(title="Grupo Asignado")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("datos/grafica_estres.png")
plt.show()
# ==========================================================
# 8. PREDICCION DE UN NUEVO EMPLEADO
# ==========================================================
def predecir_empleado():
    print("\n--- EVALUACION DE UN NUEVO EMPLEADO ---")
    gasto = float(input("Ingresa el nivel de cortisol: "))
    frecuencia = float(input("Ingresa las horas de trabajo por semana: "))
    datos_nuevos = scaler.transform([[gasto, frecuencia]])
    grupo = modelo_kmeans.predict(datos_nuevos)[0]
    recomendacion = catalogo_recomendaciones[grupo]
    print("\n--- RESULTADO DE LA PREDICCION ---")
    print("Grupo asignado:", grupo)
    print("Recomendacion:", recomendacion)
# ==========================================================
# 9. EJECUCION DEL SISTEMA
# ==========================================================
opcion = input(
    "\n¿Deseas evaluar un nuevo empleado? (si/no): "
).lower()

if opcion == "si":

    predecir_empleado()

else:

    print("\nPrograma finalizado.")
# ==========================================================
# FIN DEL EJERCICIO No. 25
# ==========================================================
print("programa realizado por ian gutierrez NC = 0091")