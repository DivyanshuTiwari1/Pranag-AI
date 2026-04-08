import time
import logging
import json
import threading
import psutil
from pathlib import Path
from datetime import datetime
from typing import Optional

logging.basicConfig(level=logging.INFO, format="%(asctime)s [MONITOR] %(message)s")
logger = logging.getLogger(__name__)


def _gpu_stats():
    try:
        import subprocess
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=2
        )
        if r.returncode == 0:
            p = r.stdout.strip().split(",")
            return int(p[0].strip()), int(p[1].strip()), int(p[2].strip())
    except Exception:
        pass
    return None


class PerformanceMonitor:
    def __init__(self, interval_s: float = 2.0, log_dir: str = "logs/", run_name: Optional[str] = None):
        self.interval_s  = interval_s
        self.log_dir     = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.run_name    = run_name or datetime.now().strftime("run_%Y%m%d_%H%M%S")
        self._samples    = []
        self._thread     = None
        self._stop       = threading.Event()
        self._start_time = None
        self._end_time   = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *_):
        self.stop()

    def start(self):
        self._start_time = time.time()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        logger.info(f"Monitor started ({self.run_name})")

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        self._end_time = time.time()
        logger.info(f"Monitor stopped. Duration: {self._end_time - self._start_time:.1f}s | Samples: {len(self._samples)}")
        self._save()

    def _loop(self):
        while not self._stop.is_set():
            self._samples.append(self._sample())
            self._stop.wait(self.interval_s)

    def _sample(self) -> dict:
        mem = psutil.virtual_memory()
        s   = {
            "elapsed_s":   time.time() - self._start_time,
            "cpu_pct":     psutil.cpu_percent(),
            "ram_used_mb": round(mem.used / 1024 / 1024, 1),
            "ram_pct":     mem.percent,
        }
        gpu = _gpu_stats()
        if gpu:
            s["gpu_mem_used_mb"]      = gpu[0]
            s["gpu_mem_total_mb"]     = gpu[1]
            s["gpu_utilization_pct"]  = gpu[2]
        return s

    def _save(self):
        path = self.log_dir / f"{self.run_name}_metrics.json"
        with open(path, "w") as f:
            json.dump({"run_name": self.run_name, "duration_s": self._end_time - self._start_time, "samples": self._samples}, f, indent=2)
        logger.info(f"Metrics saved to {path}")

    def report(self) -> dict:
        if not self._samples:
            return {}
        import statistics
        cpu  = [s["cpu_pct"] for s in self._samples]
        ram  = [s["ram_used_mb"] for s in self._samples]
        dur  = (self._end_time or time.time()) - self._start_time
        summ = {
            "run_name":    self.run_name,
            "duration_s":  round(dur, 1),
            "cpu_avg_pct": round(statistics.mean(cpu), 1),
            "cpu_max_pct": round(max(cpu), 1),
            "ram_avg_mb":  round(statistics.mean(ram), 1),
            "ram_peak_mb": round(max(ram), 1),
        }
        if "gpu_utilization_pct" in self._samples[0]:
            gpu_u = [s.get("gpu_utilization_pct", 0) for s in self._samples]
            gpu_m = [s.get("gpu_mem_used_mb", 0) for s in self._samples]
            summ["gpu_avg_pct"]    = round(statistics.mean(gpu_u), 1)
            summ["gpu_peak_mb"]    = round(max(gpu_m), 1)

        print("\n" + "="*50)
        print(f"  PERFORMANCE REPORT — {self.run_name}")
        print("="*50)
        for k, v in summ.items():
            print(f"  {k:20s}: {v}")
        print("="*50 + "\n")
        return summ


class SpeedTracker:
    def __init__(self, name: str = "pipeline"):
        self.name    = name
        self._t0     = time.time()
        self._total  = 0

    def tick(self, n: int = 1):
        self._total += n

    @property
    def rate(self) -> float:
        return self._total / max(time.time() - self._t0, 1e-9)

    def log(self, total: Optional[int] = None):
        msg = f"[{self.name}] {self._total:,} | {self.rate:,.0f}/s | {time.time()-self._t0:.1f}s"
        if total:
            msg += f" | ETA={(total-self._total)/max(self.rate,1):.0f}s"
        logger.info(msg)


if __name__ == "__main__":
    import math
    with PerformanceMonitor(interval_s=0.5, run_name="test_run") as mon:
        for _ in range(4):
            _ = [math.sqrt(i) for i in range(500_000)]
            time.sleep(0.5)
    mon.report()
    print("\n performance_monitor.py passed")
