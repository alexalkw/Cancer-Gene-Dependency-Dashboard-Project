import pandas as pd

PATH_EFFECT = "../data/raw/CRISPRGeneEffect.csv"
PATH_EXPR = "../data/raw/OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv"
PATH_CNV = "../data/raw/OmicsCNGeneWGS.csv"
PATH_MUT = "../data/raw/OmicsSomaticMutations.csv"
PATH_MODEL = "../data/raw/Model.csv"

print("Loading files...")

# Load main tables
gene_effect = pd.read_csv(PATH_EFFECT)
expression = pd.read_csv(PATH_EXPR)
cnv = pd.read_csv(PATH_CNV)
model = pd.read_csv(PATH_MODEL)

# Metadata
meta_cols = [
    "ModelID",
    "StrippedCellLineName",
    "OncotreeLineage",
    "OncotreePrimaryDisease"
]
metadata = model[meta_cols]

# -------------------------
# CRISPR Gene Effect (label)
# -------------------------
gene_effect_long = gene_effect.melt(
    id_vars=["ModelID"],
    var_name="Gene",
    value_name="GeneEffect"
)

# -------------------------
# Expression
# -------------------------
expr_long = expression.melt(
    id_vars=["ModelID"],
    var_name="Gene",
    value_name="Expression"
)

# -------------------------
# CNV
# -------------------------
cnv_long = cnv.melt(
    id_vars=["ModelID"],
    var_name="Gene",
    value_name="CNV"
)

print("Loading mutation file (this may take a few minutes)...")

# -------------------------
# Mutations (aggregated)
# -------------------------
mut_usecols = ["ModelID", "HugoSymbol", "LikelyLoF", "VepImpact"]

mut_chunks = []
for chunk in pd.read_csv(
    PATH_MUT,
    usecols=mut_usecols,
    chunksize=200_000,
    low_memory=False
):
    mut_chunks.append(chunk)

mut = pd.concat(mut_chunks, ignore_index=True)

mut_gene = (
    mut.groupby(["ModelID", "HugoSymbol"])
       .agg(
           n_mut=("HugoSymbol", "count"),
           lof=("LikelyLoF", "sum"),
           high_impact=("VepImpact", lambda x: (x == "HIGH").sum())
       )
       .reset_index()
       .rename(columns={"HugoSymbol": "Gene"})
)

# -------------------------
# Merge everything
# -------------------------
merged = (
    gene_effect_long
        .merge(expr_long, on=["ModelID", "Gene"], how="left")
        .merge(cnv_long, on=["ModelID", "Gene"], how="left")
        .merge(mut_gene, on=["ModelID", "Gene"], how="left")
        .merge(metadata, on="ModelID", how="left")
)

print("Final merged shape:", merged.shape)

# -------------------------
# Save
# -------------------------
merged.to_parquet("../data/processed/gene_dependency_long.parquet")
merged.to_csv("../data/processed/gene_dependency_long.csv", index=False)

print("Saved processed dataset")
