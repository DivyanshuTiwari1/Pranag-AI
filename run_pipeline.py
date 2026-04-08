import argparse
import time
import json
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [PIPELINE] %(message)s")
logger = logging.getLogger(__name__)


def run(input_file: str = "data/traits.parquet", output_dir: str = "outputs/", train: bool = True):
    from data_loader import TraitDataLoader
    from surrogate_trainer import SurrogateTrainer
    from multi_domain_simulator import MultiDomainSimulator
    from performance_monitor import PerformanceMonitor

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    loader = TraitDataLoader()
    logger.info(f"Input: {input_file} | {loader.count(input_file):,} traits")
    logger.info(f"Schema: {loader.schema(input_file)}")

    logger.info("\n── STEP 1: Surrogate Models ──")
    trainer = SurrogateTrainer()
    if train:
        trainer.train(input_file)
    else:
        if not trainer.load_all():
            logger.warning("No saved models found. Training now...")
            trainer.train(input_file)

    logger.info("\n── STEP 2: Filter Traits (score < 0.7 removed) ──")
    with PerformanceMonitor(log_dir="logs/", run_name="filter_run") as mon:
        df      = loader.load(input_file)
        passed  = trainer.filter(df)
        passed.to_parquet(f"{output_dir}/filtered_traits.parquet", index=False)
    mon.report()

    logger.info(f"\n── STEP 3: Multi-Domain Simulation on {len(passed):,} traits ──")
    with PerformanceMonitor(log_dir="logs/", run_name="multidomain_run") as mon:
        sim     = MultiDomainSimulator()
        results = sim.simulate(passed)
        results.to_parquet(f"{output_dir}/multi_domain_results.parquet", index=False)
        sim._summary(results)
    mon.report()

    total_time = time.time() - t_start
    summary    = {
        "input_file":          input_file,
        "total_input_traits":  loader.count(input_file),
        "after_filter":        len(passed),
        "filter_pass_rate_pct": round(len(passed) / loader.count(input_file) * 100, 1),
        "total_time_seconds":  round(total_time, 1),
        "outputs": {
            "filtered_traits":      f"{output_dir}/filtered_traits.parquet",
            "multi_domain_results": f"{output_dir}/multi_domain_results.parquet",
        }
    }

    with open(f"{output_dir}/pipeline_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "="*60)
    print("  PIPELINE COMPLETE")
    print("="*60)
    print(f"  Input traits   : {summary['total_input_traits']:,}")
    print(f"  After filter   : {summary['after_filter']:,} ({summary['filter_pass_rate_pct']}%)")
    print(f"  Total time     : {total_time:.1f}s")
    print(f"  Results saved  : {output_dir}")
    print("="*60 + "\n")

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Div's Simulation Pipeline")
    parser.add_argument("--input",    default="data/traits.parquet")
    parser.add_argument("--output",   default="outputs/")
    parser.add_argument("--no-train", action="store_true")
    args = parser.parse_args()

    run(input_file=args.input, output_dir=args.output, train=not args.no_train)
