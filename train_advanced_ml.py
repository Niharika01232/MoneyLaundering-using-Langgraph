import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score, f1_score, classification_report
from sklearn.ensemble import IsolationForest
import joblib

# ML Models
from xgboost import XGBRegressor, XGBClassifier
from lightgbm import LGBMRegressor, LGBMClassifier

# Deep learning
import tensorflow as tf
from tensorflow.keras import layers, models

# Explainability
import shap

# ======================
# Load & preprocess data
# ======================
csv_path = "Big_Black_Money_Dataset (1).csv"
df = pd.read_csv(csv_path)

DEF_RISK_COL = "Money Laundering Risk Score"

if DEF_RISK_COL not in df.columns:
    raise ValueError(f"Expected '{DEF_RISK_COL}' column not found. Found: {df.columns}")

# Drop ID-like columns
drop_cols = [c for c in df.columns if c.lower() in ["transaction id", "id"]]
df_model = df.drop(columns=drop_cols) if drop_cols else df.copy()

# Handle dates
if "Date of Transaction" in df_model.columns:
    dt = pd.to_datetime(df_model["Date of Transaction"], errors="coerce")
    df_model["tx_year"] = dt.dt.year
    df_model["tx_month"] = dt.dt.month
    df_model["tx_day"] = dt.dt.day
    df_model["tx_hour"] = dt.dt.hour
    df_model = df_model.drop(columns=["Date of Transaction"])

# Targets
y_reg = df_model[DEF_RISK_COL].astype(float)
y_cls = (y_reg >= 7).astype(int)  # binary classification
X = df_model.drop(columns=[DEF_RISK_COL])

# Split numeric vs categorical
num_cols = X.select_dtypes(include=["number"]).columns.tolist()
cat_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

# Preprocessor
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True))
])
preprocessor = ColumnTransformer([
    ("num", numeric_transformer, num_cols),
    ("cat", categorical_transformer, cat_cols)
])

# =====================
# Train/Test Split
# =====================
X_train, X_test, y_reg_train, y_reg_test, y_cls_train, y_cls_test = train_test_split(
    X, y_reg, y_cls, test_size=0.2, random_state=42, stratify=y_cls
)

# =====================
# XGBoost + LightGBM
# =====================
# Regression
xgb_reg = Pipeline([
    ("prep", preprocessor),
    ("model", XGBRegressor(random_state=42, n_estimators=200, max_depth=5))
])
lgbm_reg = Pipeline([
    ("prep", preprocessor),
    ("model", LGBMRegressor(random_state=42, n_estimators=200, max_depth=-1))
])

# Classification
xgb_cls = Pipeline([
    ("prep", preprocessor),
    ("model", XGBClassifier(random_state=42, n_estimators=200, max_depth=5, eval_metric="logloss"))
])
lgbm_cls = Pipeline([
    ("prep", preprocessor),
    ("model", LGBMClassifier(random_state=42, n_estimators=200))
])

# Train & Evaluate
for name, model, y_train, y_test, task in [
    ("XGB Regressor", xgb_reg, y_reg_train, y_reg_test, "reg"),
    ("LGBM Regressor", lgbm_reg, y_reg_train, y_reg_test, "reg"),
    ("XGB Classifier", xgb_cls, y_cls_train, y_cls_test, "cls"),
    ("LGBM Classifier", lgbm_cls, y_cls_train, y_cls_test, "cls"),
]:
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    if task == "reg":
        print(f"\n{name}: MAE={mean_absolute_error(y_test, preds):.3f}, R2={r2_score(y_test, preds):.3f}")
    else:
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds)
        print(f"\n{name}: Accuracy={acc:.3f}, F1={f1:.3f}")
        print(classification_report(y_test, preds, digits=3))

# =====================
# Anomaly Detection
# =====================
X_full_prep = preprocessor.fit_transform(X)

# ---- Isolation Forest ----
iso = IsolationForest(contamination=0.05, random_state=42)
iso_flags = iso.fit_predict(X_full_prep)
iso_flags = (iso_flags == -1).astype(int)
print("\nIsolation Forest anomalies detected:", np.sum(iso_flags))

# ---- Autoencoder ----
# Convert sparse → dense
if hasattr(X_full_prep, "toarray"):
    X_full_prep_dense = X_full_prep.toarray().astype("float32")
else:
    X_full_prep_dense = np.array(X_full_prep, dtype="float32")

input_dim = X_full_prep_dense.shape[1]
autoencoder = models.Sequential([
    layers.Input(shape=(input_dim,)),
    layers.Dense(64, activation="relu"),
    layers.Dense(32, activation="relu"),
    layers.Dense(64, activation="relu"),
    layers.Dense(input_dim, activation="linear")
])
autoencoder.compile(optimizer="adam", loss="mse")
autoencoder.fit(X_full_prep_dense, X_full_prep_dense, epochs=10, batch_size=32, verbose=0)

reconstructions = autoencoder.predict(X_full_prep_dense, verbose=0)
losses = np.mean(np.square(X_full_prep_dense - reconstructions), axis=1)
threshold = np.percentile(losses, 95)
auto_flags = (losses > threshold).astype(int)
print("Autoencoder anomalies detected:", np.sum(auto_flags))

# =====================
# SHAP Explainability
# =====================
# Refit simple XGB Classifier for explainability
xgb_cls.fit(X_train, y_cls_train)
X_test_prep = preprocessor.transform(X_test)

# Get OHE feature names
ohe = preprocessor.named_transformers_["cat"].named_steps["onehot"]
ohe_features = ohe.get_feature_names_out(cat_cols)
feature_names = num_cols + list(ohe_features)

explainer = shap.Explainer(xgb_cls.named_steps["model"], X_test_prep, feature_names=feature_names)
shap_values = explainer(X_test_prep)

# Global summary
shap.summary_plot(shap_values, X_test_prep, feature_names=feature_names)

# Single prediction
idx = 5
shap.force_plot(
    explainer.expected_value,
    shap_values[idx].values,
    feature_names=feature_names,
    matplotlib=True
)

# =====================
# Save Models
# =====================
os.makedirs("artifacts", exist_ok=True)

# Save the best models
joblib.dump(xgb_reg, "artifacts/xgb_regressor.joblib")
joblib.dump(xgb_cls, "artifacts/xgb_classifier.joblib")
joblib.dump(lgbm_reg, "artifacts/lgbm_regressor.joblib")
joblib.dump(lgbm_cls, "artifacts/lgbm_classifier.joblib")
joblib.dump(iso, "artifacts/isolation_forest.joblib")
autoencoder.save("artifacts/autoencoder.h5")
joblib.dump(preprocessor, "artifacts/preprocessor.joblib")

print("\nModels saved to artifacts/ directory")
