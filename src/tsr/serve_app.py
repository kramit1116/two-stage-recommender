"""HTTP layer of the recommender: /recommend, /healthz, /readyz, /metrics, /admin/swap-index. Logs are JSON, one line per request."""

from __future__ import annotations

import hmac
import json
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, Header, HTTPException, Query, Response
from fastapi.responses import HTMLResponse
from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest

from tsr.serve_core import Recommender

log = logging.getLogger("tsr.serve")


def create_app(
    rec: Recommender, admin_token: str | None = None, vector_source: Callable[[], np.ndarray] | None = None,
) -> FastAPI:
    """`admin_token` guards /admin/swap-index; with no token the route refuses every call (it is never open). The vectors for a
    swap come from `vector_source` (for example "load the newly trained embeddings"); without one, the route rebuilds the
    index from the vectors in use."""
    app = FastAPI(title="tsr", docs_url=None, redoc_url=None)
    reg = CollectorRegistry()
    stage_ms = Histogram("tsr_stage_seconds", "time per stage", ["stage"], registry=reg,
                         buckets=(0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 1.0))  # fmt: skip
    requests = Counter("tsr_requests_total", "requests", ["outcome"], registry=reg)
    degraded = Counter("tsr_degraded_total", "responses with a stage cut short or skipped", registry=reg)
    cold = Counter("tsr_cold_start_total", "responses for users without history", registry=reg)
    swaps = Counter("tsr_index_swaps_total", "index swaps", ["result"], registry=reg)

    page = (Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8")

    @app.get("/", response_class=HTMLResponse)
    def home() -> str:
        return page

    @app.get("/users")
    def users(n: int = Query(40, ge=1, le=200)) -> dict[str, Any]:
        """A few users with history, for the demo picker. Only ids and history length are shown."""
        warm = [(u, len(h)) for u, h in rec.histories.items() if h][:n]
        return {"users": [{"user_id": u, "history": c} for u, c in warm]}

    @app.get("/history/{user_id}")
    def history(user_id: int) -> dict[str, Any]:
        return {"user_id": user_id, "recent": list(rec.histories.get(user_id, ()))[-12:]}

    @app.post("/click/{user_id}/{item_id}")
    def click(user_id: int, item_id: int) -> dict[str, str]:
        try:
            rec.record_click(user_id, item_id)
        except ValueError as e:
            raise HTTPException(422, str(e)) from None
        return {"status": "recorded"}

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz() -> dict[str, Any]:
        _, vectors, version = rec.holder.current()
        return {"status": "ready", "index_version": version, "items": int(vectors.shape[0])}

    @app.get("/recommend/{user_id}")
    def recommend(
        user_id: int, k: int = Query(10, ge=1, le=100), tab: int = Query(0, ge=0, le=20), hour: int = Query(12, ge=0, le=23)
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            r = rec.recommend(user_id, k, tab, hour)
        except Exception:
            requests.labels("error").inc()
            log.exception("recommend failed")
            raise HTTPException(500, "recommendation failed") from None
        for stage, ms in r.timings_ms.items():
            if stage != "total":
                stage_ms.labels(stage).observe(ms / 1000)
        stage_ms.labels("total").observe(r.timings_ms["total"] / 1000)
        requests.labels("cached" if r.cached else "ok").inc()
        degraded.inc(1 if r.degraded else 0)
        cold.inc(1 if r.cold_start else 0)
        log.info(json.dumps({"event": "recommend", "user": user_id, "k": k, "tab": tab, "hour": hour,
                             "ms": round((time.perf_counter() - t0) * 1000, 2),
                             "cold": r.cold_start, "degraded": r.degraded, "cached": r.cached, "index": r.index_version}))  # fmt: skip
        return {
            "user_id": r.user_id, "cold_start": r.cold_start, "degraded": r.degraded, "cached": r.cached,
            "index_version": r.index_version, "timings_ms": r.timings_ms,
            "items": [{"item_id": i.item_id, "score": round(i.score, 5), "source": i.source, "why": i.reason} for i in r.items],
        }  # fmt: skip

    @app.post("/admin/swap-index")
    def swap(authorization: str | None = Header(default=None)) -> dict[str, Any]:
        """Build a new index from `vector_source` (or the current vectors), check it against the old one, and swap it in."""
        if admin_token is None:
            raise HTTPException(403, "admin routes are disabled: set TSR_ADMIN_TOKEN")
        if not hmac.compare_digest(authorization or "", f"Bearer {admin_token}"):
            raise HTTPException(403, "not allowed")
        new = vector_source() if vector_source else rec.holder.current()[1].copy()
        try:
            out = rec.holder.swap(new)
        except ValueError as e:
            swaps.labels("refused").inc()
            raise HTTPException(409, str(e)) from None
        swaps.labels("ok").inc()
        return out

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(reg), media_type="text/plain; version=0.0.4")

    return app
