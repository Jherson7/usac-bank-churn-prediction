import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd


MODELS_DIR = Path("models")
MODEL_PATH = MODELS_DIR / "modelo_random_forest.pkl"
FEATURE_COLUMNS_PATH = MODELS_DIR / "feature_columns.json"
SCALER_PATH = MODELS_DIR / "scaler.pkl"


def cargar_recursos():
    print("Cargando modelo desde models/...")

    try:
        modelo = joblib.load(MODEL_PATH)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"No se encontro el modelo en '{MODEL_PATH}'. Ejecuta primero el notebook de modelado."
        )

    try:
        with open(FEATURE_COLUMNS_PATH, "r", encoding="utf-8") as f:
            feature_columns = json.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"No se encontro '{FEATURE_COLUMNS_PATH}'. Guarda las columnas desde el notebook de modelado."
        )

    try:
        scaler = joblib.load(SCALER_PATH)
        usar_scaler = True
    except FileNotFoundError:
        scaler = None
        usar_scaler = False
        print("Advertencia: scaler.pkl no encontrado — se omite escalado.")

    return modelo, feature_columns, scaler, usar_scaler


def validar_columnas(df, columnas_requeridas):
    faltantes = [col for col in columnas_requeridas if col not in df.columns]
    if faltantes:
        raise ValueError(
            "El archivo de entrada no contiene todas las columnas requeridas. "
            f"Faltan: {faltantes}"
        )


def preprocesar_datos(df, feature_columns, scaler=None, usar_scaler=False):
    print(f"Preprocesando {len(df)} registros...")

    columnas_base = [
        "credit_score",
        "country",
        "gender",
        "age",
        "tenure",
        "balance",
        "products_number",
        "credit_card",
        "active_member",
        "estimated_salary",
    ]
    validar_columnas(df, columnas_base)

    if "customer_id" in df.columns:
        customer_ids = df["customer_id"].copy()
        X = df.drop(columns=["customer_id"]).copy()
    else:
        customer_ids = pd.Series(range(1, len(df) + 1), name="customer_id")
        X = df.copy()

    X["gender"] = X["gender"].map({"Female": 0, "Male": 1})
    if X["gender"].isnull().any():
        raise ValueError(
            "La columna 'gender' contiene valores inesperados. Usa solamente 'Male' o 'Female'."
        )

    X = pd.get_dummies(X, columns=["country"], drop_first=True, dtype=int)

    X["balance_salary_ratio"] = X["balance"] / (X["estimated_salary"] + 1)
    X["is_zero_balance"] = (X["balance"] == 0).astype(int)

    X = X.reindex(columns=feature_columns, fill_value=0)

    if usar_scaler:
        columnas_a_escalar = [
            "credit_score",
            "age",
            "tenure",
            "balance",
            "estimated_salary",
            "balance_salary_ratio",
        ]
        columnas_presentes = [col for col in columnas_a_escalar if col in X.columns]
        X = X.copy()
        X[columnas_presentes] = scaler.transform(X[columnas_presentes])

    return customer_ids, X


def generar_predicciones(modelo, X):
    predicciones = modelo.predict(X)

    if hasattr(modelo, "predict_proba"):
        probabilidades = modelo.predict_proba(X)[:, 1]
    else:
        raise AttributeError(
            "El modelo cargado no soporta predict_proba, por lo que no se puede generar churn_probability."
        )

    return predicciones, probabilidades


def guardar_resultados(customer_ids, predicciones, probabilidades, output_path):
    resultado = pd.DataFrame(
        {
            "customer_id": customer_ids,
            "churn_prediction": predicciones,
            "churn_probability": probabilidades,
        }
    )
    resultado.to_csv(output_path, index=False)
    print(f"Predicciones guardadas en {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Genera predicciones de churn para nuevos clientes."
    )
    parser.add_argument("--input", required=True, help="Ruta del CSV de entrada.")
    parser.add_argument("--output", required=True, help="Ruta del CSV de salida.")
    args = parser.parse_args()

    try:
        modelo, feature_columns, scaler, usar_scaler = cargar_recursos()

        input_path = Path(args.input)
        if not input_path.exists():
            raise FileNotFoundError(
                f"No se encontro el archivo de entrada '{input_path}'."
            )

        df_nuevos = pd.read_csv(input_path)
        customer_ids, X_procesado = preprocesar_datos(
            df_nuevos,
            feature_columns,
            scaler=scaler,
            usar_scaler=usar_scaler,
        )
        predicciones, probabilidades = generar_predicciones(modelo, X_procesado)
        guardar_resultados(customer_ids, predicciones, probabilidades, args.output)

    except FileNotFoundError as e:
        print(f"Error de archivo: {e}")
        sys.exit(1)
    except ValueError as e:
        print(f"Error de validacion: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"Error inesperado: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
