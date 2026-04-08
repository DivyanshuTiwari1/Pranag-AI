import pandas as pd
import numpy as np
import pickle
import time
import logging
from pathlib import Path
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, r2_score

logging.basicConfig(level=logging.INFO, format="%(asctime)s [SURROGATE] %(message)s")
logger = logging.getLogger(__name__)

FEATURE_COLS   = ["temperature_max", "strength", "conductivity"]
SCORE_COL      = "viability_score"
PASS_THRESHOLD = 0.7
DOMAINS        = ["heat", "stress", "growth", "biology", "chemistry"]


class SurrogateModel:
    def __init__(self, domain: str, model_dir: str = "models/"):
        self.domain     = domain
        self.model_dir  = Path(model_dir)
        self.model      = None
        self.scaler     = None
        self.is_trained = False
        self._path      = self.model_dir / f"surrogate_{domain}.pkl"

    def train(self, X: np.ndarray, y: np.ndarray) -> dict:
        logger.info(f"[{self.domain}] Training on {len(X):,} samples...")
        t0 = time.time()

        self.scaler  = StandardScaler()
        X_scaled     = self.scaler.fit_transform(X)

        X_tr, X_val, y_tr, y_val = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

        self.model = GradientBoostingRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            min_samples_leaf=3,
            random_state=42
        )
        self.model.fit(X_tr, y_tr)

        y_pred    = self.model.predict(X_val)
        mae       = mean_absolute_error(y_val, y_pred)
        r2        = r2_score(y_val, y_pred)
        clf_acc   = ((y_val > PASS_THRESHOLD) == (y_pred > PASS_THRESHOLD)).mean() * 100

        t1 = time.time()
        self.model.predict(X_val)
        ms_per = (time.time() - t1) / len(X_val) * 1000

        logger.info(f"[{self.domain}] {time.time()-t0:.1f}s | MAE={mae:.4f} | R²={r2:.4f} | acc={clf_acc:.1f}% | {ms_per:.4f}ms/sample")

        self.is_trained = True
        self.save()
        return {"mae": mae, "r2": r2, "accuracy": clf_acc, "ms_per_sample": ms_per}

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_trained:
            raise RuntimeError(f"[{self.domain}] not trained.")
        return np.clip(self.model.predict(self.scaler.transform(X)), 0, 1).astype("float32")

    def save(self):
        self.model_dir.mkdir(parents=True, exist_ok=True)
        with open(self._path, "wb") as f:
            pickle.dump({"model": self.model, "scaler": self.scaler}, f)
        logger.info(f"[{self.domain}] Saved to {self._path}")

    def load(self) -> bool:
        if self._path.exists():
            with open(self._path, "rb") as f:
                d = pickle.load(f)
            self.model      = d["model"]
            self.scaler     = d["scaler"]
            self.is_trained = True
            return True
        return False


class SurrogateTrainer:
    def __init__(self, model_dir: str = "models/"):
        self.model_dir  = model_dir
        self.surrogates = {d: SurrogateModel(d, model_dir) for d in DOMAINS}

    def train(self, data_file: str = "data/traits.parquet") -> dict:
        from data_loader import TraitDataLoader
        df = TraitDataLoader().load(data_file)
        X  = df[FEATURE_COLS].values.astype("float32")
        y  = df[SCORE_COL].values.astype("float32")

        logger.info(f"Training on {len(X):,} rows | PASS: {(y > PASS_THRESHOLD).sum()}/{len(y)}")

        reports = {}
        for domain in DOMAINS:
            reports[domain] = self.surrogates[domain].train(X, y)

        self._summary(reports)
        self._accuracy_check(X, y)
        return reports

    def load_all(self) -> bool:
        return all(s.load() for s in self.surrogates.values())

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = df[[c for c in FEATURE_COLS if c in df.columns]].values.astype("float32")
        return np.stack([s.predict(X) for s in self.surrogates.values()], axis=1).mean(axis=1)

    def filter(self, df: pd.DataFrame) -> pd.DataFrame:
        scores              = self.predict(df)
        result              = df.copy()
        result["predicted_score"] = scores
        before              = len(result)
        result              = result[result["predicted_score"] >= PASS_THRESHOLD].reset_index(drop=True)
        logger.info(f"Filter: kept {len(result):,} / {before:,} ({len(result)/before*100:.1f}%)")
        return result

    def _summary(self, reports: dict):
        print("\n" + "="*60)
        print("  SURROGATE TRAINING SUMMARY")
        print("="*60)
        for domain, r in reports.items():
            status = "✅" if r["accuracy"] >= 95 else "⚠️ "
            print(f"  {status} {domain:12s}: acc={r['accuracy']:.1f}% | MAE={r['mae']:.4f} | R²={r['r2']:.4f}")
        print("="*60)

    def _accuracy_check(self, X: np.ndarray, y: np.ndarray):
        print("\n" + "="*60)
        print("  FINAL ACCURACY ON ALL DATA")
        print("="*60)
        real_pass = (y > PASS_THRESHOLD)
        for domain, s in self.surrogates.items():
            pred      = s.predict(X)
            pred_pass = (pred > PASS_THRESHOLD)
            acc       = (real_pass == pred_pass).mean() * 100
            status    = "✅" if acc >= 95 else "⚠️ "
            print(f"  {status} {domain:12s}: real={real_pass.sum()} | pred={pred_pass.sum()} | acc={acc:.1f}%")
        print("="*60 + "\n")


if __name__ == "__main__":
    trainer = SurrogateTrainer()
    trainer.train("data/traits.parquet")

    from data_loader import TraitDataLoader
    df     = TraitDataLoader().load("data/traits.parquet")
    passed = trainer.filter(df)

    print(f"Real  PASS: {(df['viability_score'] > PASS_THRESHOLD).sum()}")
    print(f"Our   PASS: {len(passed)}")
    print(f"Diff      : {abs(len(passed) - (df['viability_score'] > PASS_THRESHOLD).sum())}")
    print("\n surrogate_trainer.py passed")
