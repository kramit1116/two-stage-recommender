import numpy as np

from tsr import index as ix


def test_exact_search_hand_case() -> None:
    v = np.array([[1, 0], [0, 1], [0.6, 0.8]], dtype=np.float32)
    q = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    assert ix.exact_search(v, q, 2).tolist() == [[0, 2], [1, 2]]


def test_hnsw_recall_rises_with_ef_and_matches_exact_on_a_small_set() -> None:
    v = ix.synthetic_catalogue(3000, dim=16, clusters=30, seed=1)
    q = v[:100] + 0.05 * np.random.default_rng(2).normal(size=(100, 16)).astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    idx = ix.HNSWIndex(v, m=8, ef_construction=100)
    rows = ix.recall_vs_exact(idx, v, q, 10, [10, 50, 200])
    r = [x["recall_vs_exact"] for x in rows]
    assert r == sorted(r) and r[-1] >= 0.95
    assert rows[0]["p50_ms"] > 0 and rows[-1]["ef"] == 200


def test_search_returns_similarities_best_first() -> None:
    v = ix.synthetic_catalogue(500, dim=8, clusters=5, seed=3)
    idx = ix.HNSWIndex(v, m=8, ef_construction=100, ef=100)
    ids, sim = idx.search(v[:3], 5)
    assert ids[:, 0].tolist() == [0, 1, 2] and (np.diff(sim, axis=1) <= 1e-6).all() and sim[:, 0].min() > 0.99
