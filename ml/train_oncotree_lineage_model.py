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
# Load data
# ----------------------------
print("Loading filtered dataset...")
df = pd.read_parquet(DATA_PATH)

# Keep features + target + identifiers
df = df[FEATURES + [TARGET, "ModelID", "Gene", "OncotreeLineage"]].dropna(subset=[TARGET])

# Fill sparse features
df["lof"] = df["lof"].fillna(0)
df["high_impact"] = df["high_impact"].fillna(0)

# ----------------------------
# Prepare PostgreSQL
# ----------------------------
engine = create_engine(DB_URL)

# ----------------------------
# Train lineage-aware baseline models
# ----------------------------
all_predictions = []

lineages = df["OncotreeLineage"].unique()
print(f"Found {len(lineages)} lineages: {lineages}")

for lineage in lineages:
    print(f"\nTraining ElasticNet for lineage: {lineage}")
    df_lineage = df[df["OncotreeLineage"] == lineage]
    
    X = df_lineage[FEATURES]
    y = df_lineage[TARGET]
    
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    
    # ML pipeline
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=5000))
    ])
    
    pipeline.fit(X_train, y_train)
    
    # Predict
    y_pred = pipeline.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    print(f"R² score for {lineage}: {r2:.4f}")
    
    # Prepare predictions with identifiers
    df_pred = X_test.copy()
    df_pred["ModelID"] = df_lineage.loc[X_test.index, "ModelID"]
    df_pred["Gene"] = df_lineage.loc[X_test.index, "Gene"]
    df_pred["OncotreeLineage"] = lineage
    df_pred["GeneEffect_true"] = y_test
    df_pred["GeneEffect_pred"] = y_pred
    
    all_predictions.append(df_pred)

# ----------------------------
# Combine all predictions and save to PostgreSQL
# ----------------------------
df_all_preds = pd.concat(all_predictions, ignore_index=True)
print(f"\nTotal predictions: {df_all_preds.shape[0]} rows")

df_all_preds.to_sql("ml_predictions_oncotree_lineage", engine, if_exists="replace", index=False)
print("Predictions saved to PostgreSQL table: ml_predictions_oncotree_lineage")
