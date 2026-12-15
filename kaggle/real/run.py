"""Kaggle kernel: download KuaiRand-Pure (md5 checked), write the data report and the baseline results.

Steps are the same commands as on any machine (`python -m tsr.cli ...`). Small files only go to /kaggle/working/out.
Environment overrides for a local test: TSR_INPUT (folder holding repo.bundle), TSR_WORK, TSR_SYNTHETIC=1 (skip the download).
"""

import glob
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

INPUT = Path(os.environ.get("TSR_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("TSR_WORK", "/kaggle/working"))
OUT = WORK / "out"
OUT.mkdir(parents=True, exist_ok=True)
steps: dict[str, dict] = {}
# Steps to run, comma separated; empty means all. The 2026-12-15 rerun asks only for "ranking": the other results were already
# collected and their code did not change (ranking now also trains the two-tower and uses it as a candidate source).
ONLY = {x for x in os.environ.get("TSR_ONLY", "ranking").split(",") if x}


def sh(name: str, *cmd: str, cwd: Path | None = None, check: bool = True) -> str:
    if ONLY and name in {"report", "baselines", "retrieval", "index-bench"} and name not in ONLY:
        return ""
    print("+", " ".join(cmd), flush=True)
    t0 = time.time()
    done = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True)
    print(done.stdout[-3000:], done.stderr[-3000:], flush=True)
    steps[name] = {"exit": done.returncode, "seconds": round(time.time() - t0, 1)}
    (OUT / "steps.json").write_text(json.dumps(steps, indent=2))
    if check and done.returncode:
        raise SystemExit(f"failed: {name}")
    return done.stdout


bundle = next(iter(glob.glob(str(INPUT / "**" / "repo.bundle"), recursive=True)))
repo = WORK / "repo"
shutil.rmtree(repo, ignore_errors=True)
sh("clone", "git", "clone", "-q", bundle, str(repo))
py = sys.executable
sh("install", py, "-m", "pip", "install", "-q", "-e", ".", cwd=repo)
raw = WORK / "raw"
synthetic = os.environ.get("TSR_SYNTHETIC") == "1"
mode = ["--synthetic"] if synthetic else ["--raw", str(raw)]
if not synthetic:
    record = sh("download", py, "-m", "tsr.cli", "download", "--out", str(raw), cwd=repo)
    (OUT / "download.json").write_text(record)
    sh("listing", "find", str(raw), "-maxdepth", "3", "-name", "*.csv", cwd=repo, check=False)
sh("report", py, "-m", "tsr.cli", "report", *mode, "--out", str(OUT / "data_report.json"), cwd=repo)
sh("baselines", py, "-m", "tsr.cli", "baselines", *mode, "--out", str(OUT / "baselines.json"), cwd=repo, check=False)
sh("install-models", py, "-m", "pip", "install", "-q", "-e", ".[models]", cwd=repo, check=False)
sh("retrieval", py, "-m", "tsr.cli", "retrieval", *mode, "--epochs", "6", "--out", str(OUT / "retrieval.json"), cwd=repo, check=False)
sh("ranking", py, "-m", "tsr.cli", "ranking", *mode, "--eval-users", "3000", "--rounds", "300", "--tower-epochs", "6", "--threads", str(os.cpu_count() or 1), "--out", str(OUT / "ranking.json"), cwd=repo, check=False)
sh("index-bench", py, "-m", "tsr.cli", "index-bench", "--items", "1000000", "--out", str(OUT / "index_bench_1m.json"), cwd=repo, check=False)
print("done", flush=True)
