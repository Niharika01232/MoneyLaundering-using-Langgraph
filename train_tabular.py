import os
import argparse
import pandas as pd
import numpy as np
from typing import List, Tuple
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score, f1_score, classification_report
from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier
import joblib


def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    return df


def infer_columns(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    return numeric_cols, categorical_cols


def build_preprocessor(numeric_cols: List[str], categorical_cols: List[str]) -> ColumnTransformer:
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler(with_mean=False)),
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )
    return preprocessor


DEF_RISK_COL = "Money Laundering Risk Score"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="Big_Black_Money_Dataset (1).csv")
    parser.add_argument("--outdir", default="artifacts")
    parser.add_argument("--risk_threshold", type=int, default=7)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    df = load_data(args.csv)

    # Basic cleaning: ensure default risk column exists
    if DEF_RISK_COL not in df.columns:
        raise ValueError(f"Expected column '{DEF_RISK_COL}' not found in dataset. Columns: {list(df.columns)}")

    # Drop ID-like columns that do not generalize
    drop_cols = [c for c in df.columns if c.lower() in ["transaction id", "id"]]
    df_model = df.drop(columns=drop_cols) if drop_cols else df.copy()

    # Parse date if present
    if "Date of Transaction" in df_model.columns:
        # Extract useful date features
        dt = pd.to_datetime(df_model["Date of Transaction"], errors="coerce")
        df_model["tx_year"] = dt.dt.year
        df_model["tx_month"] = dt.dt.month
        df_model["tx_day"] = dt.dt.day
        df_model["tx_hour"] = dt.dt.hour
        df_model = df_model.drop(columns=["Date of Transaction"])  # drop raw string date

    # Targets
    y_reg = df_model[DEF_RISK_COL].astype(float)
    y_cls = (y_reg >= args.risk_threshold).astype(int)

    X = df_model.drop(columns=[DEF_RISK_COL])

    numeric_cols, categorical_cols = infer_columns(X)

    preprocessor = build_preprocessor(numeric_cols, categorical_cols)

    # Regression pipeline
    reg_model = Pipeline(steps=[
        ("prep", preprocessor),
        ("reg", GradientBoostingRegressor(random_state=42)),
    ])

    # Classification pipeline
    cls_model = Pipeline(steps=[
        ("prep", preprocessor),
        ("clf", GradientBoostingClassifier(random_state=42)),
    ])

    X_train, X_test, y_reg_train, y_reg_test, y_cls_train, y_cls_test = train_test_split(
        X, y_reg, y_cls, test_size=0.2, random_state=42, stratify=y_cls
    )

    # Train regression
    reg_model.fit(X_train, y_reg_train)
    y_reg_pred = reg_model.predict(X_test)
    reg_mae = mean_absolute_error(y_reg_test, y_reg_pred)
    reg_r2 = r2_score(y_reg_test, y_reg_pred)

    # Cross-validate regression
    reg_cv_mae = -cross_val_score(reg_model, X, y_reg, cv=5, scoring="neg_mean_absolute_error").mean()

    # Train classification
    cls_model.fit(X_train, y_cls_train)
    y_cls_pred = cls_model.predict(X_test)
    y_cls_proba = getattr(cls_model.named_steps["clf"], "predict_proba", lambda X: None)
    acc = accuracy_score(y_cls_test, y_cls_pred)
    f1 = f1_score(y_cls_test, y_cls_pred)

    # Cross-validate classification
    cls_cv_f1 = cross_val_score(cls_model, X, y_cls, cv=5, scoring="f1").mean()

    print("Regression Metrics")
    print("MAE:", round(reg_mae, 4), "R2:", round(reg_r2, 4), "CV_MAE:", round(reg_cv_mae, 4))

    print("\nClassification Metrics (threshold >=", args.risk_threshold, ")")
    print("Accuracy:", round(acc, 4), "F1:", round(f1, 4), "CV_F1:", round(cls_cv_f1, 4))
    print("\nClassification Report:\n", classification_report(y_cls_test, y_cls_pred, digits=4))

    # Save artifacts
    reg_path = os.path.join(args.outdir, "risk_regressor.joblib")
    cls_path = os.path.join(args.outdir, "risk_classifier.joblib")
    joblib.dump(reg_model, reg_path)
    joblib.dump(cls_model, cls_path)
    print(f"Saved: {reg_path}\nSaved: {cls_path}")


if __name__ == "__main__":
    main() 