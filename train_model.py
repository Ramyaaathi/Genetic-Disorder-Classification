import os, json, warnings
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

warnings.filterwarnings("ignore")
DATA_PATH = os.path.join("data", "train_genetic_disorders.csv")
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError("Put train_genetic_disorders.csv inside the data folder.")

df = pd.read_csv(DATA_PATH)
df.columns = [c.strip() for c in df.columns]
target = "Genetic Disorder"
if target not in df.columns:
    raise ValueError(f"Target column '{target}' not found. Available columns: {list(df.columns)}")

# Remove duplicate rows and rows without target
df = df.drop_duplicates()
df = df.dropna(subset=[target])
df[target] = df[target].astype(str).str.strip()
df = df[df[target] != ""]

# Remove identifier / personal-information columns if present
drop_cols = [
    "Patient Id", "Patient ID", "Patient First Name", "Family Name",
    "Father's name", "Institute Name", "Location of Institute",
    "Disorder Subclass"
]
X = df.drop(columns=[target] + [c for c in drop_cols if c in df.columns], errors="ignore")
y = df[target]

# Remove columns that have no usable values
X = X.dropna(axis=1, how="all")
# Convert obvious numeric-like object columns to numeric where possible
for c in X.columns:
    if X[c].dtype == "object":
        converted = pd.to_numeric(X[c], errors="coerce")
        if converted.notna().sum() > 0.85 * max(1, X[c].notna().sum()):
            X[c] = converted

numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
categorical_cols = X.select_dtypes(exclude=["number"]).columns.tolist()

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])
preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_cols),
    ("cat", categorical_pipeline, categorical_cols)
])
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced"))
])

# Stratified split when feasible
try:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
except ValueError:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

pipeline.fit(X_train, y_train)
pred = pipeline.predict(X_test)
probs = pipeline.predict_proba(X_test)

labels = pipeline.named_steps["classifier"].classes_.tolist()
acc = float(accuracy_score(y_test, pred))
report = classification_report(y_test, pred, labels=labels, output_dict=True, zero_division=0)
cm = confusion_matrix(y_test, pred, labels=labels).tolist()

# Cross-validation (use up to 5 folds, limited by smallest class count)
min_class = int(y_train.value_counts().min())
cv_n = min(5, min_class)
cv_scores = []
if cv_n >= 2:
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv_n, scoring="accuracy").tolist()

joblib.dump(pipeline, os.path.join(MODEL_DIR, "model.pkl"))
with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
    json.dump({
        "accuracy": acc, "report": report, "confusion_matrix": cm,
        "labels": labels, "cv_scores": cv_scores,
        "cv_mean": float(np.mean(cv_scores)) if cv_scores else None,
        "test_rows": int(len(X_test)), "train_rows": int(len(X_train))
    }, f, indent=2)
with open(os.path.join(MODEL_DIR, "feature_info.json"), "w") as f:
    json.dump({
        "features": X.columns.tolist(),
        "numeric": numeric_cols,
        "categorical": categorical_cols,
        "defaults": {
            c: (float(X[c].median()) if c in numeric_cols and pd.notna(X[c].median())
                else (str(X[c].mode().iloc[0]) if c in categorical_cols and not X[c].mode().empty
                      else (0 if c in numeric_cols else "")))
            for c in X.columns
        },
        "category_options": {
            c: sorted([str(v) for v in X[c].dropna().unique().tolist()])[:300]
            for c in categorical_cols
        }
    }, f, indent=2)

print("Training complete.")
print(f"Accuracy: {acc:.4f}")
print(classification_report(y_test, pred, zero_division=0))
if cv_scores:
    print("Cross-validation scores:", cv_scores)
    print("Mean CV accuracy:", np.mean(cv_scores))
