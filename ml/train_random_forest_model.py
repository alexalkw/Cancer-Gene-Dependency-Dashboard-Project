from dotenv import load_dotenv
load_dotenv()

import pandas as pd
from sqlalchemy import create_engine
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.impute import SimpleImputer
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

# Keep relevant columns
df = df[FEATURES + [TARGET, "OncotreeLineage", "ModelID", "Gene"]].dropna(subset=[TARGET])

# Fill sparse features
df["lof"] = df["lof"].fillna(0)
df["high_impact"] = df["high_impact"].fillna(0)

# ----------------------------
# Prepare PostgreSQL
# ----------------------------
engine = create_engine(DB_URL)

# ----------------------------
# Train lineage-specific Random Forest
# ----------------------------
all_predictions = []

lineages = df["OncotreeLineage"].unique()
print(f"Found {len(lineages)} lineages: {lineages}")

for lineage in lineages:
    print(f"\nTraining Random Forest for lineage: {lineage}")
    df_lineage = df[df["OncotreeLineage"] == lineage]
    
    X = df_lineage[FEATURES]
    y = df_lineage[TARGET]
    
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    
    # Impute missing values (Random Forest can handle NaNs poorly)
    imputer = SimpleImputer(strategy="median")
    X_train = imputer.fit_transform(X_train)
    X_test = imputer.transform(X_test)
    
    # Random Forest regressor
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=None,
        n_jobs=-1,
        random_state=RANDOM_STATE
    )
    
    model.fit(X_train, y_train)
    
    # Predict
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    print(f"R² score for {lineage}: {r2:.4f}")
    
    # Save predictions
    df_pred = pd.DataFrame({
        "ModelID": df_lineage.loc[X_test.index, "ModelID"],
        "Gene": df_lineage.loc[X_test.index, "Gene"],
        "OncotreeLineage": lineage,
        "GeneEffect_true": y_test,
        "GeneEffect_pred": y_pred
    })
    
    all_predictions.append(df_pred)

# ----------------------------
# Combine all predictions
# ----------------------------
df_all_preds = pd.concat(all_predictions, ignore_index=True)
print(f"\nTotal predictions: {df_all_preds.shape[0]} rows")

# Save to PostgreSQL
df_all_preds.to_sql("ml_predictions_rf_lineage", engine, if_exists="replace", index=False)
print("Saved all Random Forest lineage-specific predictions to PostgreSQL table: ml_predictions_rf_lineage")
