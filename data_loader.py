import duckdb
import pandas as pd
import numpy as np
import time
import logging
from pathlib import Path
from typing import Optional, List, Iterator

logging.basicConfig(level=logging.INFO, format="%(asctime)s [DATA_LOADER] %(message)s")
logger = logging.getLogger(__name__)

FEATURE_COLS = ["temperature_max", "strength", "conductivity"]
SCORE_COL = "viability_score"
PASS_THRESHOLD = 0.7


class TraitDataLoader:
    def __init__(self, data_dir: str = "data/"):
        self.data_dir = Path(data_dir)
        self.con = duckdb.connect()
        logger.info(f"TraitDataLoader ready. Data dir: {self.data_dir}")

    def _path(self, filename: str) -> str:
        p = Path(filename)
        if p.is_absolute() or p.exists():
            return str(p)
        return str(self.data_dir / filename)

    def load(self, filename: str, columns: Optional[List[str]] = None, limit: Optional[int] = None) -> pd.DataFrame:
        path = self._path(filename)
        col_clause = ", ".join(columns) if columns else "*"
        limit_clause = f"LIMIT {limit}" if limit else ""
        query = f"SELECT {col_clause} FROM read_parquet('{path}') {limit_clause}"
        t0 = time.time()
        df = self.con.execute(query).df()
        logger.info(f"Loaded {len(df):,} rows in {time.time()-t0:.2f}s")
        return df

    def load_batches(self, filename: str, batch_size: int = 100_000, columns: Optional[List[str]] = None) -> Iterator[pd.DataFrame]:
        path = self._path(filename)
        col_clause = ", ".join(columns) if columns else "*"
        total = self.count(filename)
        logger.info(f"Batch loading {total:,} rows | batch={batch_size:,}")
        offset = 0
        batch_num = 0
        while offset < total:
            query = f"SELECT {col_clause} FROM read_parquet('{path}') LIMIT {batch_size} OFFSET {offset}"
            df = self.con.execute(query).df()
            if df.empty:
                break
            batch_num += 1
            logger.info(f"  Batch {batch_num}: rows {offset:,} to {offset+len(df):,}")
            yield df
            offset += batch_size

    def count(self, filename: str) -> int:
        path = self._path(filename)
        return self.con.execute(f"SELECT COUNT(*) FROM read_parquet('{path}')").fetchone()[0]

    def schema(self, filename: str) -> dict:
        path = self._path(filename)
        result = self.con.execute(f"DESCRIBE SELECT * FROM read_parquet('{path}') LIMIT 1").df()
        return result.set_index("column_name")["column_type"].to_dict()

    def stats(self, filename: str):
        df = self.load(filename)
        print("\n" + "="*55)
        print("  DATA STATS")
        print("="*55)
        print(f"  Rows       : {len(df):,}")
        print(f"  Columns    : {df.columns.tolist()}")
        if SCORE_COL in df.columns:
            print(f"  Score range: {df[SCORE_COL].min():.3f} to {df[SCORE_COL].max():.3f}")
            print(f"  PASS (>0.7): {(df[SCORE_COL] > PASS_THRESHOLD).sum():,}")
            print(f"  FAIL       : {(df[SCORE_COL] <= PASS_THRESHOLD).sum():,}")
            print(f"  Pass rate  : {(df[SCORE_COL] > PASS_THRESHOLD).mean()*100:.1f}%")
        print("="*55 + "\n")
        return df


if __name__ == "__main__":
    loader = TraitDataLoader(data_dir="data/")
    loader.stats("traits.parquet")
    total = 0
    for batch in loader.load_batches("traits.parquet", batch_size=200):
        total += len(batch)
    print(f"Batch total: {total:,} rows")
    print(f"Schema: {loader.schema('traits.parquet')}")
    print("\n data_loader.py passed")
