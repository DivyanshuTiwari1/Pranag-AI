import numpy as np
import pandas as pd
import time
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [MULTI_SIM] %(message)s")
logger = logging.getLogger(__name__)

FEATURE_COLS   = ["temperature_max", "strength", "conductivity"]
PASS_THRESHOLD = 0.7
DOMAIN_WEIGHTS = {"heat": 0.25, "stress": 0.25, "growth": 0.20, "biology": 0.15, "chemistry": 0.15}


class MultiDomainSimulator:
    def __init__(self):
        from surrogate_trainer import SurrogateTrainer
        self.trainer = SurrogateTrainer()
        loaded = self.trainer.load_all()
        if not loaded:
            logger.warning("Models not found. Train first.")
        logger.info("MultiDomainSimulator ready")

    def simulate(self, df: pd.DataFrame) -> pd.DataFrame:
        feature_cols = [c for c in FEATURE_COLS if c in df.columns]
        X            = df[feature_cols].values.astype("float32")
        trait_ids    = df["trait_id"].values if "trait_id" in df.columns else range(len(df))

        result = {"trait_id": trait_ids}
        for domain, surrogate in self.trainer.surrogates.items():
            result[f"{domain}_score"] = surrogate.predict(X)

        result_df     = pd.DataFrame(result)
        score_cols    = [f"{d}_score" for d in DOMAIN_WEIGHTS]
        weights       = np.array([DOMAIN_WEIGHTS[d] for d in DOMAIN_WEIGHTS])
        weights       = weights / weights.sum()
        result_df["overall_score"] = (result_df[score_cols].values * weights).sum(axis=1).astype("float32")

        if "name" in df.columns:
            result_df["name"] = df["name"].values
        if "entity_type" in df.columns:
            result_df["entity_type"] = df["entity_type"].values

        return result_df

    def simulate_large(self, data_file: str, output_file: str = "outputs/multi_domain_results.parquet", batch_size: int = 200) -> pd.DataFrame:
        from data_loader import TraitDataLoader
        loader    = TraitDataLoader()
        total     = loader.count(data_file)
        logger.info(f"Multi-domain simulation: {total:,} traits")

        all_results = []
        t_start     = time.time()

        for batch_num, batch in enumerate(loader.load_batches(data_file, batch_size=batch_size)):
            result = self.simulate(batch)
            all_results.append(result)
            processed = min((batch_num + 1) * batch_size, total)
            rate      = processed / max(time.time() - t_start, 1e-9)
            logger.info(f"Batch {batch_num+1}: {processed:,}/{total:,} | {rate:,.0f}/s")

        final = pd.concat(all_results, ignore_index=True)
        Path(output_file).parent.mkdir(parents=True, exist_ok=True)
        final.to_parquet(output_file, index=False)

        self._summary(final)
        logger.info(f"Saved to {output_file}")
        return final

    def _summary(self, df: pd.DataFrame):
        score_cols = [c for c in df.columns if c.endswith("_score")]
        print("\n" + "="*60)
        print("  MULTI-DOMAIN SCORE SUMMARY")
        print("="*60)
        for col in score_cols:
            vals      = df[col]
            pass_rate = (vals >= PASS_THRESHOLD).mean() * 100
            status    = "✅" if pass_rate >= 20 else "⚠️ "
            print(f"  {status} {col:22s}: mean={vals.mean():.3f} | pass={pass_rate:.1f}%")
        print("="*60 + "\n")


if __name__ == "__main__":
    from data_loader import TraitDataLoader
    loader  = TraitDataLoader()
    df      = loader.load("data/traits.parquet")

    sim     = MultiDomainSimulator()
    t0      = time.time()
    results = sim.simulate(df)
    print(f"\nSimulated {len(results):,} traits in {time.time()-t0:.2f}s")
    print(results.head())
    sim._summary(results)
    print(" multi_domain_simulator.py passed")
