Análisis de Datos: Marketing Bancario

1. Descripción del proyecto

Este proyecto corresponde a un encargo de la asignatura **Minería de Datos**. Su objetivo es analizar información de campañas de marketing telefónico de una institución bancaria, aplicando técnicas de aprendizaje supervisado y no supervisado.

Se utilizaron técnicas de clasificación para estimar si un cliente contrataría un depósito a plazo y algoritmos de clustering para identificar grupos de clientes con características similares.

 2. Fuente de los datos

El conjunto de datos utilizado corresponde a Bank Marketing, disponible en UCI Machine Learning Repository.

- Fuente: https://doi.org/10.24432/C5K306
- Registros: 41.188
- Variables: 20 predictoras y una variable objetivo (`y`).
- Periodo de los datos: campañas realizadas entre 2008 y 2010.

La variable objetivo `y` indica si el cliente contrató (`yes`) o no (`no`) un depósito a plazo.

 3. Tecnologías utilizadas

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Visual Studio Code

4. Desarrollo del proyecto

El trabajo se organizó en las siguientes etapas:

1. Exploración inicial del conjunto de datos.
2. Preparación y limpieza de la información.
3. Transformación de variables numéricas y categóricas.
4. Selección y análisis de importancia de atributos.
5. Entrenamiento y evaluación de modelos de clasificación.
6. Evaluación de algoritmos de clustering.
7. Comparación de resultados y análisis de perfiles de clientes.
8. Generación de gráficos para apoyar la interpretación de los resultados.

5. Modelos utilizados

Clasificación supervisada

Se utilizaron dos algoritmos:

- Regresión Logística.
- Random Forest.

La evaluación consideró validación cruzada de 5 particiones y métricas como accuracy, precision, recall y F1-score, además de matrices de confusión.

Clustering no supervisado

Se utilizaron:

- K-Means.
- Clustering jerárquico aglomerativo.

Para analizar los agrupamientos se utilizaron las métricas Silhouette y Davies-Bouldin, junto con la revisión de los perfiles obtenidos.

La variable objetivo `y` no se utilizó para construir los clusters, sino posteriormente para analizar la tasa de contratación de cada segmento.

 6. Consideraciones del procesamiento

- Se revisaron los valores faltantes y las categorías desconocidas (`unknown`).
- Se trató el valor `999` de la variable `pdays` como un código que representa la ausencia de un contacto previo registrado.
- Se generaron las variables `previously_contacted` y `days_since_previous`.
- Se excluyó la variable `duration` para evitar utilizar información que solamente se conoce después de realizar la llamada.
- Se aplicó codificación One-Hot a las variables categóricas y escalamiento a las variables numéricas.

 7. Estructura del repositorio

- datos/: archivos de datos y resultados del procesamiento.
- resultados/: gráficos y visualizaciones generados.
- evidencias/: capturas representativas del desarrollo.
- Archivos .py: scripts utilizados en las distintas etapas del análisis.
- requirements.txt: dependencias necesarias para ejecutar el proyecto.

 8. Instalación y ejecución

Se recomienda utilizar Python 3 y crear un entorno virtual.

Instalar las dependencias:

bash
pip install -r requirements.txt


Ejecutar un script desde la carpeta principal:

bash
python 01_exploracion.py


Los demás scripts se pueden ejecutar siguiendo la numeración de sus nombres, respetando las etapas del procesamiento.

Importante:antes de ejecutar el proyecto, se debe descargar el archivo `bank-additional-full.csv` desde la fuente UCI y ubicarlo dentro de la carpeta `datos/`, si no se encuentra incluido.

 9. Resultados

Los resultados muestran diferencias en las tasas de contratación entre los segmentos, lo que permite analizar características asociadas a una mayor o menor respuesta a las campañas.
