# Cancer Gene Dependency Dashboard

Applied machine learning to large-scale functional genomics data from DepMap to model cancer gene dependencies. 
Implemented data preprocessing pipelines, trained both global and lineage-specific predictive models, and compared linear and non-linear approaches. 
Integrated model outputs into a PostgreSQL database and designed Power BI-ready outputs to support exploratory analysis and hypothesis generation for cancer research.
---

## Overview

Cancer gene dependency scores (GeneEffect), which quantify how essential a gene is for cancer cell survival.  
Using genomic features from DepMap, this project trains machine learning models to predict gene dependency and prepares the results for downstream analytics and visualization.

This project demonstrates:
- Applied machine learning on real biological data
- Reproducible data pipelines
- Secure database integration
- Power BI-ready outputs for dashboarding

---
## Machine Learning Models

### 1. Global Baseline Model (ElasticNet)
- **Model**: ElasticNet Regression
- **Scope**: All cancer types combined
- **Purpose**: Establish a linear baseline
- **Evaluation Metric**: R² score (~0.07)

**Features**
- Gene expression
- Copy number variation (CNV)
- Loss-of-function mutations
- High-impact mutations

### 2. Lineage-Specific Models (Cancer Type–Specific)
- **Model**: ElasticNet Regression
- **Scope**: Trained separately for each cancer lineage (e.g., Lung, Breast, Lymphoid)
- **Purpose**:
  - Measure how predictability varies by cancer type
  - Compare model performance across lineages
- **Output**:
  - Per-lineage R² scores
  - Per-lineage predictions
 
### 3. Global Non-Linear Model (Random Forest)
- **Model**: Random Forest Regressor
- **Scope**: All cancer types combined
- **Purpose**: Capture non-linear interactions between genomic features
- **Comparison**: Evaluated against ElasticNet baseline

---

## Data Outputs

### CSV Files (Power BI Ready)
- Global baseline predictions
- Random Forest predictions
- Lineage-specific predictions

### PostgreSQL Tables
- `ml_predictions_baseline_global`
- `ml_predictions_random_forest`
- `ml_predictions_baseline_lineage`

These tables are designed for direct consumption by Power BI.

---

