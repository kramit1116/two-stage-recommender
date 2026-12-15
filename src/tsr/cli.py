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
    for name in ("report", "baselines"):
        p = sub.add_parser(name)
        p.add_argument("--raw", default="data/raw")
        p.add_argument("--synthetic", action="store_true")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--users", type=int, default=3000)
        p.add_argument("--videos", type=int, default=800)
        p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "download":
        rec = data.download(Path(a.out))
        with tarfile.open(Path(a.out) / rec["file"]) as tf:
            tf.extractall(a.out, filter="data")
        print(json.dumps(rec))
        return 0
    t = tables(a)
    s = data.split(t)
    env = report.environment({"data": "synthetic" if a.synthetic else "KuaiRand-Pure"})
    if a.cmd == "report":
        report.write(Path(a.out), {"environment": env, **report.data_report(t, s)})
    else:
        report.write(Path(a.out), {"environment": env, **report.run_baselines(t, s)})
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
