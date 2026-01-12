import pandas as pd

print("Loading merged dataset...")
df = pd.read_parquet("../data/processed/gene_dependency_long.parquet")

print("Original shape:", df.shape)

# Keep only expressed genes
df = df[df["Expression"] > 1]

print("After expression filter:", df.shape)

# Keep top 2000 most essential genes
essential_genes = (
    df.groupby("Gene")["GeneEffect"]
      .mean()
      .nsmallest(2000)
      .index
)

df = df[df["Gene"].isin(essential_genes)]

print("After essential gene filter:", df.shape)

# Save filtered dataset
df.to_parquet("../data/processed/gene_dependency_filtered.parquet")
df.to_csv("../data/processed/gene_dependency_filtered.csv", index=False)

print("Saved filtered dataset")
