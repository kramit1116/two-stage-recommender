"""Latency and throughput of the serving pipeline in one process (no HTTP): per-stage percentiles, cache off.

usage: python scripts/serve_bench.py --out results/serve_bench_synthetic.json [--synthetic --users 3000 --videos 800 | --raw data/raw]
The cache is disabled so every request runs every stage. Threads show how the pipeline scales on this machine; the numbers
belong to the machine in `environment` and are not comparable across machines.
"""

from __future__ import annotations

import argparse
import threading
import time
from pathlib import Path

import numpy as np

from tsr import cli, data, demo, report, serve_core


def pct(v: list[float]) -> dict[str, float]:
    a = np.array(v)
    return {"p50": round(float(np.percentile(a, 50)), 2), "p95": round(float(np.percentile(a, 95)), 2), "p99": round(float(np.percentile(a, 99)), 2)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--users", type=int, default=3000)
    ap.add_argument("--videos", type=int, default=800)
    ap.add_argument("--requests", type=int, default=600)
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t = cli.tables(a)
    s = data.split(t)
    rec = demo.build(t, s, epochs=3, rounds=100)
    rec.cache = serve_core.TTLCache(ttl=0)  # every request runs every stage
    warm = [u for u, h in rec.histories.items() if h]
    rng = np.random.default_rng(0)
    out: dict[str, object] = {"environment": report.environment({"data": "synthetic" if a.synthetic else "KuaiRand-Pure"}),
                              "users_with_history": len(warm), "items": int(rec.holder.current()[1].shape[0]), "runs": {}}  # fmt: skip
    for n_threads in a.threads:
        users = [int(u) for u in rng.choice(warm, a.requests)]
        stage: dict[str, list[float]] = {}
        degraded = 0
        lock = threading.Lock()

        def work(chunk: list[int]) -> None:
            nonlocal degraded
            for u in chunk:
                r = rec.recommend(u, 10)
                with lock:  # noqa: B023  (threads are joined inside the loop iteration)
                    degraded += bool(r.degraded)
                    for k, v in r.timings_ms.items():
                        stage.setdefault(k, []).append(v)  # noqa: B023

        for u in users[:20]:
            rec.recommend(u, 10)  # warm up
        t0 = time.perf_counter()
        th = [threading.Thread(target=work, args=(users[i::n_threads],)) for i in range(n_threads)]
        for x in th:
            x.start()
        for x in th:
            x.join()
        wall = time.perf_counter() - t0
        out["runs"][f"threads_{n_threads}"] = {  # type: ignore[index]
            "requests": a.requests, "requests_per_second": round(a.requests / wall, 1), "degraded_responses": degraded,
            "stage_ms": {k: pct(v) for k, v in stage.items()},
        }  # fmt: skip
    cold = [rec.recommend(10**7 + i, 10).timings_ms["total"] for i in range(100)]
    out["cold_start_total_ms"] = pct(cold)
    out["budget_ms"] = {k: v for k, v in rec.budgets.__dict__.items()}
    report.write(Path(a.out), out)  # type: ignore[arg-type]
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
