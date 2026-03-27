# Predicción de Deserción de Clientes Bancarios con Machine Learning

Este proyecto desarrolla un modelo de clasificación binaria para predecir si un cliente abandonará el banco (`churn = 1`) o permanecerá activo (`churn = 0`). El trabajo fue realizado como proyecto final del curso **Introducción a la Ciencia de Datos y Machine Learning** de la Facultad de Ingeniería de la **Universidad de San Carlos de Guatemala (USAC)**.

El objetivo principal es identificar clientes con mayor riesgo de fuga para apoyar decisiones de retención. Para ello se realizó análisis exploratorio, preparación de datos, ingeniería de características, entrenamiento de múltiples modelos, evaluación comparativa y registro de experimentos con MLflow.

## Dataset

- **Nombre:** Bank Customer Churn Prediction
- **Fuente:** Dataset público de churn bancario incluido en el repositorio en [`data/bank_customer_churn_prediction.csv`]
- **Registros:** 10,000 filas
- **Variables originales:** 12 columnas
- **Variable objetivo:** `churn`
- **Distribución de clases:** aproximadamente 80% no churn y 20% churn

Variables principales del dataset:

- `customer_id`
- `credit_score`
- `country`
- `gender`
- `age`
- `tenure`
- `balance`
- `products_number`
- `credit_card`
- `active_member`
- `estimated_salary`
- `churn`

## Enfoque de Modelado

Se entrenaron tres algoritmos de clasificación:

- **Regresión Logística** como modelo baseline
- **Random Forest**
- **Árbol de Decisión**

El mejor modelo fue el **Árbol de Decisión**, porque logró el mejor equilibrio para este problema entre **recall de la clase churn**, **F1-score** e **interpretabilidad**. Aunque Random Forest obtuvo mejor accuracy y ROC-AUC, el Árbol de Decisión detectó una mayor proporción de clientes que realmente abandonan el banco, lo cual es más importante en un problema de retención.

## Estructura del Repositorio

```text
proyecto/
├── data/
│   ├── bank_customer_churn_prediction.csv
│   └── processed/
│       ├── X_train.csv
│       ├── X_test.csv
│       ├── y_train.csv
│       └── y_test.csv
├── mlruns/
├── models/
│   ├── feature_columns.json
│   ├── modelo_decision_tree.pkl
│   ├── modelo_logistic_regression.pkl
│   ├── modelo_random_forest.pkl
│   └── scaler.pkl
├── decision_tree.png
├── notebook_01_eda_limpieza.ipynb
├── notebook_02_feature_engineering.ipynb
├── notebook_03_modelado_evaluacion.ipynb
├── notebook_04_mlflow.ipynb
├── predict.py
└── requirments.txt
```

## Instalación

Instala las dependencias del proyecto con:

```bash
pip install -r requirments.txt
```

Si renombraras el archivo a `requirements.txt`, el comando estándar sería:

```bash
pip install -r requirements.txt
```

## Ejecución de Notebooks

Ejecuta los notebooks en este orden:

1. [`notebook_01_eda_limpieza.ipynb`](proyecto/notebook_01_eda_limpieza.ipynb)
   Realiza carga del dataset, inspección inicial, revisión de nulos, duplicados y exploración básica.

2. [`notebook_02_feature_engineering.ipynb`](proyecto/notebook_02_feature_engineering.ipynb)
   Aplica encoding, crea nuevas variables, divide los datos en entrenamiento/prueba, escala variables continuas y guarda artefactos procesados.

3. [`notebook_03_modelado_evaluacion.ipynb`](proyecto/notebook_03_modelado_evaluacion.ipynb)
   Entrena los modelos, compara métricas, genera matrices de confusión, curvas ROC, importancia de variables y guarda los modelos finales.

4. [`notebook_04_mlflow.ipynb`](notebook_04_mlflow.ipynb)
   Registra experimentos con MLflow, guarda parámetros y métricas, y carga el mejor modelo desde los runs registrados.

## MLflow

Para levantar la interfaz de MLflow, ejecuta en la raíz del proyecto:

```bash
mlflow ui
```

Luego abre en tu navegador:

[http://127.0.0.1:5000](http://127.0.0.1:5000)


## Uso de `predict.py`

El script permite generar predicciones sobre nuevos clientes usando el modelo guardado en `models/`.

Ejemplo de uso:

```bash
python predict.py --input nuevos_clientes.csv --output predicciones.csv
```

Flujo del script:

- Carga el modelo desde `models/modelo_random_forest.pkl`
- Carga `feature_columns.json` para mantener el orden correcto de variables
- Carga `scaler.pkl` si existe
- Aplica el mismo preprocesamiento del notebook 2
- Genera un CSV con:
  - `customer_id`
  - `churn_prediction`
  - `churn_probability`

## Resultados Principales

| Modelo              | Accuracy | ROC-AUC   | F1 (churn) | Recall (churn) |
| Regresión Logística | 0.7140   | 0.7768    | 0.5000     | 0.7027 |
| Random Forest       | 0.8615   | 0.8559    | 0.5624     | 0.4373 |
| Árbol de Decisión   | 0.7705   | 0.8401    | 0.5762     | 0.7666 |

Interpretación breve:

- **Random Forest** obtuvo el mejor `Accuracy` y `ROC-AUC`.
- **Árbol de Decisión** obtuvo el mejor `Recall` para churn y el mejor `F1-score` entre los modelos evaluados.
- **Regresión Logística** funcionó como línea base y permitió una comparación clara frente a modelos no lineales.

## Conclusiones

- El problema presenta desbalance de clases, por lo que métricas como `recall`, `F1-score` y `ROC-AUC` son más útiles que la exactitud por sí sola.
- El **Árbol de Decisión** resultó especialmente valioso porque detecta mejor a los clientes con churn y además es fácil de interpretar.
- **Random Forest** mostró gran capacidad predictiva global, pero sacrificó sensibilidad en la clase churn frente al Árbol de Decisión.
- La ingeniería de características y el uso consistente del mismo preprocesamiento fueron claves para entrenar, evaluar y reutilizar correctamente los modelos.

## Autor y Contexto Académico
Jherson Sazo
Proyecto final del curso **Introducción a la Ciencia de Datos y Machine Learning**  
Facultad de Ingeniería  
**Universidad de San Carlos de Guatemala (USAC)**
