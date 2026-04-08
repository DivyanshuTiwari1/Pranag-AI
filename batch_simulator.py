import numpy as np
import pandas as pd
import time
import logging
import json
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [BATCH_SIM] %(message)s")
logger = logging.getLogger(__name__)

FEATURE_COLS   = ["temperature_max", "strength", "conductivity"]
PASS_THRESHOLD = 0.7


class BatchSimulator:
    def __init__(self, batch_size: int = 500, output_dir: str = "outputs/", checkpoint_dir: str = "checkpoints/"):
        self.batch_size      = batch_size
        self.output_dir      = Path(output_dir)
        self.checkpoint_dir  = Path(checkpoint_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.trainer         = None
        logger.info(f"BatchSimulator ready | batch_size={batch_size:,}")

    def load_models(self):
        from surrogate_trainer import SurrogateTrainer
        self.trainer = SurrogateTrainer()
        loaded = self.trainer.load_all()
        if not loaded:
            logger.warning("Models not found. Train first using surrogate_trainer.py")
        return loaded

    def _score_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        X      = df[[c for c in FEATURE_COLS if c in df.columns]].values.astype("float32")
        scores = self.trainer.predict(df)
        result = pd.DataFrame({
            "trait_id":        df["trait_id"].values if "trait_id" in df.columns else range(len(df)),
            "name":            df["name"].values if "name" in df.columns else [""] * len(df),
            "entity_type":     df["entity_type"].values if "entity_type" in df.columns else [""] * len(df),
            "viability_score": scores,
        })
        return result

    def run(self, data_file: str, output_file: str = "outputs/simulation_results.parquet", resume: bool = True) -> pd.DataFrame:
        from data_loader import TraitDataLoader
        loader   = TraitDataLoader()
        df_full  = loader.load(data_file)
        total    = len(df_full)
        logger.info(f"Simulating {total:,} traits")

        checkpoint_file = self.checkpoint_dir / "sim_checkpoint.json"
        start_idx       = 0
        all_results     = []

        if resume and checkpoint_file.exists():
            with open(checkpoint_file) as f:
                ckpt      = json.load(f)
            start_idx = ckpt.get("processed", 0)
            partial   = self.checkpoint_dir / "partial.parquet"
            if partial.exists() and start_idx > 0:
                all_results = [pd.read_parquet(partial)]
                logger.info(f"Resuming from row {start_idx:,}")

        n_batches = (total - start_idx + self.batch_size - 1) // self.batch_size
        processed = 0
        t_start   = time.time()

        for batch_num, i in enumerate(range(start_idx, total, self.batch_size)):
            batch   = df_full.iloc[i: i + self.batch_size].copy()
            result  = self._score_batch(batch)
            all_results.append(result)
            processed += len(batch)

            rate    = processed / max(time.time() - t_start, 1e-9)
            eta     = (total - start_idx - processed) / max(rate, 1)
            logger.info(f"Batch {batch_num+1}/{n_batches} | {processed:,}/{total-start_idx:,} | {rate:,.0f}/s | ETA {eta:.0f}s")

            if (batch_num + 1) % 10 == 0:
                pd.concat(all_results, ignore_index=True).to_parquet(self.checkpoint_dir / "partial.parquet", index=False)
                with open(checkpoint_file, "w") as f:
                    json.dump({"processed": start_idx + processed}, f)

        final = pd.concat(all_results, ignore_index=True)
        final.to_parquet(output_file, index=False)

        if checkpoint_file.exists():
            checkpoint_file.unlink()

        total_time = time.time() - t_start
        pass_count = (final["viability_score"] > PASS_THRESHOLD).sum()
        logger.info(f"\n Done: {len(final):,} traits in {total_time:.1f}s")
        logger.info(f"   PASS: {pass_count:,} | FAIL: {len(final)-pass_count:,}")
        logger.info(f"   Saved to {output_file}")
        return final


if __name__ == "__main__":
    sim = BatchSimulator(batch_size=100)
    sim.load_models()
    results = sim.run("data/traits.parquet")
    print(f"\nResults: {len(results):,} traits")
    print(f"PASS: {(results['viability_score'] > PASS_THRESHOLD).sum():,}")
    print(f"FAIL: {(results['viability_score'] <= PASS_THRESHOLD).sum():,}")
    print(results.head())
    print("\n batch_simulator.py passed")
