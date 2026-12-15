"""`python -m tsr.serve --synthetic` trains the small models on the generator and serves them on http://127.0.0.1:8000."""

from __future__ import annotations

import argparse
import os
from types import SimpleNamespace

import uvicorn

from tsr import cli, data, demo
from tsr.serve_app import create_app


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tsr.serve")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--users", type=int, default=3000)
    ap.add_argument("--videos", type=int, default=800)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args(argv)
    t = cli.tables(SimpleNamespace(**vars(a)))  # type: ignore[arg-type]
    rec = demo.build(t, data.split(t))
    uvicorn.run(create_app(rec, admin_token=os.environ.get("TSR_ADMIN_TOKEN")), host=a.host, port=a.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
