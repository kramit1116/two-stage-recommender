"""Approximate nearest-neighbour search with HNSW, and the measurement that justifies using it: recall against exact search."""

from __future__ import annotations

import time
from typing import Any

import hnswlib
import numpy as np


class HNSWIndex:
    """Inner-product HNSW over L2-normalised vectors (so inner product is cosine similarity)."""

    def __init__(self, vectors: np.ndarray, m: int = 16, ef_construction: int = 200, ef: int = 64, seed: int = 0, threads: int = 1) -> None:
        self.n, self.dim = vectors.shape
        self.index = hnswlib.Index(space="ip", dim=self.dim)
        self.index.init_index(max_elements=self.n, ef_construction=ef_construction, M=m, random_seed=seed)
        self.index.set_num_threads(threads)
        self.index.add_items(np.ascontiguousarray(vectors, dtype=np.float32), np.arange(self.n))
        self.index.set_ef(ef)
        self.params = {"M": m, "ef_construction": ef_construction}

    def set_ef(self, ef: int) -> None:
        self.index.set_ef(ef)

    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """(ids, similarities), best first. ids are -1 where fewer than k were found."""
        k = min(k, self.n)
        ids, dist = self.index.knn_query(np.ascontiguousarray(queries, dtype=np.float32), k=k)
        return ids.astype(np.int64), 1.0 - dist


def exact_search(vectors: np.ndarray, queries: np.ndarray, k: int, batch: int = 256) -> np.ndarray:
    """The true top-k by inner product (a matrix product per batch)."""
    out = []
    v = vectors.astype(np.float32)
    for s in range(0, len(queries), batch):
        sc = queries[s : s + batch].astype(np.float32) @ v.T
        kk = min(k, sc.shape[1])
        part = np.argpartition(-sc, kk - 1, axis=1)[:, :kk]
        order = np.argsort(-np.take_along_axis(sc, part, axis=1), axis=1)
        out.append(np.take_along_axis(part, order, axis=1))
    return np.concatenate(out).astype(np.int64)


def recall_vs_exact(index: HNSWIndex, vectors: np.ndarray, queries: np.ndarray, k: int, efs: list[int]) -> list[dict[str, Any]]:
    """For each `ef`: mean share of the exact top-k that the index returns, and per-query latency (single thread, one query at a time)."""
    truth = exact_search(vectors, queries, k)
    rows = []
    for ef in efs:
        index.set_ef(max(ef, k))
        t0 = time.perf_counter()
        lat = []
        got = []
        for q in queries:
            t = time.perf_counter()
            ids, _ = index.search(q[None, :], k)
            lat.append((time.perf_counter() - t) * 1000)
            got.append(ids[0])
        wall = time.perf_counter() - t0
        hits = [len(set(g.tolist()) & set(t.tolist())) / k for g, t in zip(got, truth, strict=True)]
        rows.append(
            {
                "ef": ef, "ef_effective": max(ef, k),
                "k": k, "recall_vs_exact": round(float(np.mean(hits)), 4), "p50_ms": round(float(np.percentile(lat, 50)), 3),
                "p95_ms": round(float(np.percentile(lat, 95)), 3), "qps_single_thread": round(len(queries) / wall, 1),
            }
        )  # fmt: skip
    return rows


def synthetic_catalogue(n: int, dim: int = 32, clusters: int = 200, seed: int = 0) -> np.ndarray:
    """Clustered unit vectors, a stand-in for learned item embeddings at a size the real pool does not have."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(0, 1, (clusters, dim))
    x = centres[rng.integers(0, clusters, n)] + 0.5 * rng.normal(0, 1, (n, dim))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x.astype(np.float32)
