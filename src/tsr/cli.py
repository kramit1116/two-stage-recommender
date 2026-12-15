"""`python -m tsr.cli <command>`: download, report, baselines. `--synthetic` runs on the generator instead of the real files."""

from __future__ import annotations

import argparse
import json
import tarfile
from pathlib import Path

from tsr import data, report
from tsr.synth import SynthConfig, generate


def tables(a: argparse.Namespace) -> data.Tables:
    if a.synthetic:
        return data.from_synth(generate(SynthConfig(seed=a.seed, n_users=a.users, n_videos=a.videos, days_early=14, days_late=14)))
    folder = Path(a.raw)
    for candidate in [folder, *folder.rglob("log_random_*_pure.csv")]:
        root = candidate.parent if candidate.is_file() else candidate
        if (root / "user_features_pure.csv").exists():
            return data.load_raw(root)
    raise SystemExit(f"no KuaiRand-Pure csv files under {folder}; run `make data` first")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tsr")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download", help="download the archive from zenodo, verify its md5 and unpack it")
    d.add_argument("--out", default="data/raw")
    ps = sub.add_parser("position-sim", help="position-bias tower on simulated slates with a known curve")
    ps.add_argument("--out", required=True)
    ib = sub.add_parser("index-bench", help="HNSW recall and latency on a synthetic catalogue of N items")
    ib.add_argument("--items", type=int, default=1_000_000)
    ib.add_argument("--out", required=True)
    for name in ("report", "baselines", "retrieval", "ranking"):
        p = sub.add_parser(name)
        p.add_argument("--raw", default="data/raw")
        p.add_argument("--synthetic", action="store_true")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--users", type=int, default=3000)
        p.add_argument("--videos", type=int, default=800)
        p.add_argument("--out", required=True)
        if name == "ranking":
            p.add_argument("--eval-users", type=int, default=3000)
            p.add_argument("--rounds", type=int, default=300)
            p.add_argument("--threads", type=int, default=1)
            p.add_argument("--tower-epochs", type=int, default=6)
        if name == "retrieval":
            p.add_argument("--epochs", type=int, default=8)
            p.add_argument("--batch", type=int, default=1024)
    a = ap.parse_args(argv)
    if a.cmd == "download":
        rec = data.download(Path(a.out))
        with tarfile.open(Path(a.out) / rec["file"]) as tf:
            tf.extractall(a.out, filter="data")
        print(json.dumps(rec))
        return 0
    if a.cmd == "position-sim":
        report.write(Path(a.out), {"environment": report.environment({"data": "simulated slates"}), **report.position_experiment()})
        print("wrote", a.out)
        return 0
    if a.cmd == "index-bench":
        report.write(Path(a.out), {"environment": report.environment(), **report.index_benchmark(a.items)})
        print("wrote", a.out)
        return 0
    t = tables(a)
    s = data.split(t)
    env = report.environment({"data": "synthetic" if a.synthetic else "KuaiRand-Pure"})
    if a.cmd == "report":
        report.write(Path(a.out), {"environment": env, **report.data_report(t, s)})
    elif a.cmd == "retrieval":
        from tsr.two_tower import TowerConfig

        report.write(Path(a.out), {"environment": env, **report.run_retrieval(t, s, TowerConfig(epochs=a.epochs, batch=a.batch))})
    elif a.cmd == "ranking":
        run = report.run_ranking(t, s, n_eval_users=a.eval_users, rounds=a.rounds, threads=a.threads, tower_epochs=a.tower_epochs)
        report.write(Path(a.out), {"environment": env, **run})
    else:
        report.write(Path(a.out), {"environment": env, **report.run_baselines(t, s)})
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
