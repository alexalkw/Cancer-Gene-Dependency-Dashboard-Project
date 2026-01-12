from dotenv import load_dotenv
load_dotenv()

import pandas as pd
from sqlalchemy import create_engine
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import os

# ----------------------------
# Config
# ----------------------------
DATA_PATH = "../data/processed/gene_dependency_filtered.parquet"

# PostgreSQL credentials (update or use environment variables)
DB_USER = os.environ["PGUSER"]
DB_PASS = os.environ["PGPASS"]
DB_NAME = os.environ["PGDB"]
DB_HOST = os.environ.get("PGHOST", "localhost")  
DB_PORT = os.environ.get("PGPORT", 5432)

DB_URL = f"postgresql://{DB_USER}:{DB_PASS}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

FEATURES = ["Expression", "CNV", "lof", "high_impact"]
TARGET = "GeneEffect"
TEST_SIZE = 0.2
RANDOM_STATE = 42

# ----------------------------
# Load filtered dataset
# ----------------------------
print("Loading filtered dataset...")
df = pd.read_parquet(DATA_PATH)

# Keep features + target + identifiers
df = df[FEATURES + [TARGET, "ModelID", "Gene", "OncotreeLineage"]].dropna(subset=[TARGET])

# Fill sparse features
df["lof"] = df["lof"].fillna(0)
df["high_impact"] = df["high_impact"].fillna(0)

# Features and target
X = df[FEATURES]
y = df[TARGET]

# ----------------------------
# Split data
# ----------------------------
print("Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
)

# ----------------------------
# Train ElasticNet
# ----------------------------
print("Training global ElasticNet baseline model...")
pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=5000))
])

pipeline.fit(X_train, y_train)

# ----------------------------
# Evaluate
# ----------------------------
y_pred = pipeline.predict(X_test)
r2 = r2_score(y_test, y_pred)
print(f"Global baseline R²: {r2:.4f}")

print("\nModel coefficients:")
for f, c in zip(FEATURES, pipeline.named_steps["model"].coef_):
    print(f"{f}: {c:.4f}")

# ----------------------------
# Save predictions for Power BI
# ----------------------------
df_test = X_test.copy()
df_test["GeneEffect_true"] = y_test
df_test["GeneEffect_pred"] = y_pred
df_test["ModelID"] = df.loc[X_test.index, "ModelID"]
df_test["Gene"] = df.loc[X_test.index, "Gene"]
df_test["OncotreeLineage"] = df.loc[X_test.index, "OncotreeLineage"]

# Save CSV for Power BI
csv_path = "../data/processed/baseline_predictions_global.csv"
df_test.to_csv(csv_path, index=False)
print(f"\nPredictions saved to {csv_path}")

# Save to PostgreSQL
engine = create_engine(DB_URL)
df_test.to_sql("ml_predictions_baseline_global", engine, if_exists="replace", index=False)
print("Predictions saved to PostgreSQL table: ml_predictions_baseline_global")
