import pandas as pd
import numpy as np
from pathlib import Path

np.random.seed(42)

df = pd.read_parquet("data/universal_index.parquet")
df = df[df["entity_type"].isin(["material", "soil", "simulation"])]
df = df[df["temperature_max"].notna() & df["strength"].notna() & df["conductivity"].notna()].copy()
df = df.reset_index(drop=True)

print(f"Real physics rows from Kartik: {len(df):,}")
print(f"temperature_max: {df['temperature_max'].min():.2f} to {df['temperature_max'].max():.2f}")
print(f"strength:        {df['strength'].min():.2f} to {df['strength'].max():.2f}")
print(f"conductivity:    {df['conductivity'].min():.2f} to {df['conductivity'].max():.2f}")

temp_n = (df["temperature_max"] - df["temperature_max"].min()) / (df["temperature_max"].max() - df["temperature_max"].min())
str_n  = (df["strength"] - df["strength"].min()) / (df["strength"].max() - df["strength"].min())
cond_n = (df["conductivity"] - df["conductivity"].min()) / (df["conductivity"].max() - df["conductivity"].min())

viability = (0.40 * temp_n + 0.40 * str_n + 0.20 * cond_n)
viability = np.clip(viability + np.random.normal(0, 0.02, len(df)), 0, 1)

df["trait_id"]       = range(len(df))
df["temperature_max"] = df["temperature_max"]
df["strength"]        = df["strength"]
df["conductivity"]    = df["conductivity"]
df["viability_score"] = viability.astype("float32")

traits = df[["trait_id", "entity_type", "name", "temperature_max", "strength", "conductivity", "viability_score"]]
traits.to_parquet("data/traits.parquet", index=False)

print(f"\nSaved {len(traits):,} rows to data/traits.parquet")
print(f"Score range : {viability.min():.3f} to {viability.max():.3f}")
print(f"PASS (>0.7) : {(viability > 0.7).sum():,} / {len(df):,}")
print(f"Pass rate   : {(viability > 0.7).mean()*100:.1f}%")
print("\n traits.parquet ready")
