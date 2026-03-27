# Reporte Final
## Predicción de Deserción de Clientes Bancarios con Machine Learning

**Curso:** Introducción a la Ciencia de Datos y Machine Learning  
**Facultad:** Ingeniería  
**Universidad:** Universidad de San Carlos de Guatemala (USAC)  

## 1. Comprensión del problema de negocio

La deserción de clientes o *customer churn* representa un problema importante para una institución bancaria, ya que perder clientes implica reducción de ingresos, mayores costos de adquisición y menor estabilidad comercial. En este proyecto se trabajó con un dataset de clientes del banco ABC Multistate con el objetivo de predecir si un cliente abandonará el banco (`churn = 1`) o permanecerá activo (`churn = 0`).

Desde el punto de vista del negocio, anticipar la salida de clientes permite diseñar campañas de retención más focalizadas, priorizar recursos comerciales y apoyar decisiones basadas en datos. Por tratarse de un problema de clasificación binaria desbalanceado, no fue suficiente evaluar el modelo solo con `accuracy`; fue necesario considerar métricas que reflejaran mejor la capacidad de detectar clientes en riesgo.

## 2. Recolección de datos

Se utilizó el dataset **Bank Customer Churn Prediction**, incluido en el repositorio en `data/bank_customer_churn_prediction.csv`.

Características generales del dataset:

- 10,000 registros
- 12 columnas originales
- 0 valores nulos

Variables principales:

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

La variable objetivo fue `churn`, donde `1` indica que el cliente abandonó el banco y `0` indica que permaneció.

## 3. Limpieza y preparación de datos

En la etapa inicial se realizó la inspección general del dataset mediante:

- revisión de dimensiones
- tipos de datos
- primeras observaciones
- estadísticas descriptivas
- conteo de nulos
- conteo de duplicados

Se confirmó que el dataset no presentaba valores nulos y que no existían duplicados problemáticos para el análisis. Posteriormente se eliminó la columna `customer_id`, ya que es un identificador único y no aporta valor predictivo.

También se analizaron rangos y posibles outliers en variables numéricas como `credit_score`, `age`, `balance` y `estimated_salary`. Finalmente, se estudió la distribución de la variable objetivo y se confirmó un desbalance aproximado de **80/20**, lo cual fue clave para la selección de métricas de evaluación.

## 4. Análisis exploratorio de datos

El análisis exploratorio permitió comprender mejor la estructura y el comportamiento de las variables. Se utilizaron estadísticas descriptivas, visualizaciones de distribuciones, boxplots y matriz de correlación entre variables numéricas.

Entre los hallazgos principales se observó que:

- `churn` está claramente desbalanceada
- variables como `age`, `balance`, `active_member` y `products_number` mostraban señales útiles para el análisis
- la matriz de correlación ayudó a identificar relaciones lineales entre variables numéricas y su posible asociación con la variable objetivo

Estos hallazgos sirvieron de base para la ingeniería de características y la posterior interpretación de los modelos.

## 5. Ingeniería de características

En esta etapa se transformaron las variables categóricas y se construyeron nuevas características para mejorar el desempeño del modelo.

### 5.1 Codificación de variables categóricas

Se aplicó:

- **Label Encoding** a `gender`
  - `Female = 0`
  - `Male = 1`

- **One-Hot Encoding** a `country` con `drop_first=True`

La elección se justificó porque `gender` es una variable binaria, mientras que `country` es una variable categórica nominal sin orden natural.

### 5.2 Nuevas variables creadas

Se construyeron dos variables adicionales:

- `balance_salary_ratio = balance / (estimated_salary + 1)`
- `is_zero_balance = (balance == 0).astype(int)`

Estas variables buscaban capturar señales relevantes sobre el comportamiento financiero del cliente y reforzar patrones detectados en el análisis exploratorio.

balance_salary_ratio:
Esta variable se creó para medir el peso relativo del saldo del cliente respecto a su salario estimado. Usar solo balance de forma aislada puede ser engañoso, porque un mismo saldo no significa lo mismo para clientes con ingresos distintos.

is_zero_balance:
Esta variable se creó para identificar explícitamente a los clientes con saldo igual a cero. Aunque el valor ya está contenido en la columna balance, convertirlo en una variable binaria ayuda al modelo a detectar este patrón de forma más directa.


### 5.3 División y escalamiento

Se separaron las variables predictoras (`X`) y la variable objetivo (`y`). Después se aplicó un `train_test_split` con:

- 80% entrenamiento
- 20% prueba
- `random_state = 42`
- partición estratificada por `y`

Posteriormente se utilizó `StandardScaler` sobre las variables numéricas continuas:

- `credit_score`
- `age`
- `tenure`
- `balance`
- `estimated_salary`
- `balance_salary_ratio`

El escalamiento se ajustó únicamente sobre `X_train` y luego se transformó `X_train` y `X_test`.

Además, se guardaron artefactos reutilizables:

- `X_train.csv`
- `X_test.csv`
- `y_train.csv`
- `y_test.csv`
- `scaler.pkl`
- `feature_columns.json`

## 6. Modelado

Se entrenaron tres algoritmos de clasificación:

### 6.1 Regresión Logística

Se utilizó como **modelo baseline** por tratarse de un algoritmo clásico para clasificación binaria, interpretable y útil como punto de comparación frente a modelos más complejos.

### 6.2 Random Forest

Se seleccionó por su robustez en datos tabulares, su capacidad para capturar relaciones no lineales y su resistencia al sobreajuste en comparación con un árbol individual.

### 6.3 Árbol de Decisión

Se eligió por su alta interpretabilidad, facilidad para explicar reglas de decisión y utilidad en una presentación académica. Se limitó con `max_depth = 5` para controlar el sobreajuste.

## 7. Evaluación y comparación de modelos

Debido al desbalance de clases, se evaluaron los modelos con varias métricas:

- `Accuracy`
- `Precision`
- `Recall`
- `F1-score`
- `ROC-AUC`

### 7.1 Justificación de métricas

- **Precision:** indica de todos los clientes predichos como churn, cuántos realmente abandonaron el banco.
- **Recall:** indica de todos los churners reales, cuántos logró detectar el modelo.
- **F1-score:** resume el equilibrio entre precision y recall.
- **ROC-AUC:** mide la capacidad global del modelo para distinguir entre churn y no churn.

En este problema, el `recall` de la clase churn fue especialmente importante porque es más costoso no detectar a un cliente que realmente se va.

### 7.2 Resultados obtenidos

| Modelo | Accuracy | ROC-AUC | F1 (churn) | Recall (churn) |
|---|---:|---:|---:|---:|
| Regresión Logística | 0.7140 | 0.7768 | 0.5000 | 0.7027 |
| Random Forest | 0.8615 | 0.8559 | 0.5624 | 0.4373 |
| Árbol de Decisión | 0.7705 | 0.8401 | 0.5762 | 0.7666 |

### 7.3 Interpretación

- **Random Forest** obtuvo el mejor `accuracy` y `ROC-AUC`, lo que indica mejor desempeño global.
- **Árbol de Decisión** obtuvo el mejor `recall` de churn y el mejor `F1-score`, lo cual fue clave para la selección del modelo.
- **Regresión Logística** cumplió su rol de línea base y permitió comparar modelos más complejos.

Se complementó la evaluación con:

- matrices de confusión
- curvas ROC comparativas
- importancia de variables para Random Forest y Árbol de Decisión

Las variables más relevantes coincidieron con patrones del EDA, especialmente edad, balance, actividad del cliente, número de productos y saldo cero.

## 8. Selección del mejor modelo

El modelo seleccionado fue el **Árbol de Decisión**, ya que:

- obtuvo el mayor `recall` de la clase churn (`0.7666`)
- obtuvo el mejor `F1-score` (`0.5762`)
- es altamente interpretable
- permite visualizar reglas claras de decisión

Aunque Random Forest mostró mejor desempeño global, el Árbol de Decisión resultó más adecuado para un contexto donde interesa detectar la mayor cantidad posible de clientes en riesgo y explicar las decisiones del modelo.

## 9. Registro de experimentos con MLflow

Como parte del bonus del proyecto, se utilizó **MLflow** para registrar experimentos de los tres modelos. Para cada run se almacenó:

- tipo de modelo
- parámetros
- métricas
- modelo entrenado

El experimento se configuró como:

`bank_churn_prediction`

Esto permitió trazabilidad, comparación visual de resultados y recuperación posterior del mejor modelo.

## 10. Script de predicción con nuevos datos

Se desarrolló el script `predict.py` para predecir churn sobre nuevos clientes. El flujo del script consiste en:

1. cargar el modelo desde `models/`
2. cargar `feature_columns.json`
3. cargar `scaler.pkl` de forma condicional
4. aplicar el mismo preprocesamiento usado en el notebook 2
5. generar un archivo CSV de salida con:
   - `customer_id`
   - `churn_prediction`
   - `churn_probability`

Ejemplo de uso:

```bash
python predict.py --input data/sample_input.csv --output data/sample_output.csv
```

## 11. Conclusiones

1. El problema se abordó correctamente como una tarea de clasificación binaria supervisada, con énfasis en métricas adecuadas para datos desbalanceados.

2. La calidad del dataset permitió enfocarse en el análisis, la ingeniería de características y el modelado, sin necesidad de una limpieza compleja por valores nulos o duplicados.

3. La creación de variables derivadas como `balance_salary_ratio` e `is_zero_balance` fortaleció la etapa de preparación y aportó señales útiles al modelo.

4. Random Forest fue el mejor modelo en desempeño global, pero el Árbol de Decisión resultó más conveniente para el objetivo del proyecto por su mejor recall de churn y su interpretabilidad.

5. La integración de MLflow y `predict.py` agregó valor práctico al proyecto al mejorar la trazabilidad y la reutilización del modelo.

## 12. Recomendaciones

- Probar técnicas específicas para manejo de desbalance, como ajuste de umbral o sobremuestreo.
- Incorporar validación cruzada para obtener estimaciones más robustas.
- Comparar con modelos de boosting como XGBoost o LightGBM.
- Diseñar nuevas variables derivadas relacionadas con comportamiento financiero y antigüedad.

## 13. Referencias

- Dataset: Bank Customer Churn Prediction
- Documentación oficial de scikit-learn
- Documentación oficial de MLflow
