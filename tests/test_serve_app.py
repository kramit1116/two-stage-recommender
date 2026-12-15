import numpy as np
from fastapi.testclient import TestClient

from test_serve_core import FakeUsers, world
from tsr import serve_app
from tsr import serve_core as sc


def client(**kw):
    vecs, pop, holder = world()
    rec = sc.Recommender(holder, FakeUsers(vecs), {1: [3, 4, 5]}, pop, category=np.arange(len(pop)) % 5)
    return TestClient(serve_app.create_app(rec, **kw)), rec


def test_health_ready_and_recommend() -> None:
    c, _ = client()
    assert c.get("/healthz").json() == {"status": "ok"}
    assert c.get("/readyz").json()["index_version"] == 1
    r = c.get("/recommend/1?k=5").json()
    assert len(r["items"]) == 5 and not r["cold_start"] and {"item_id", "score", "source", "why"} <= set(r["items"][0])
    assert c.get("/recommend/1?k=5").json()["cached"] is True
    assert c.get("/recommend/777?k=3").json()["cold_start"] is True


def test_bad_k_is_rejected() -> None:
    c, _ = client()
    assert c.get("/recommend/1?k=0").status_code == 422 and c.get("/recommend/1?k=1000").status_code == 422


def test_metrics_count_requests_stages_and_swaps() -> None:
    c, _ = client(admin_token="t")
    c.get("/recommend/1")
    c.get("/recommend/999")
    assert c.post("/admin/swap-index", headers={"Authorization": "Bearer t"}).json()["version"] == 2
    text = c.get("/metrics").text
    assert 'tsr_requests_total{outcome="ok"} 2.0' in text and "tsr_cold_start_total 1.0" in text
    assert 'tsr_stage_seconds_count{stage="candidates"} 2.0' in text and 'tsr_index_swaps_total{result="ok"} 1.0' in text


def test_admin_route_needs_the_token_when_one_is_set() -> None:
    c, rec = client(admin_token="s3cret")
    assert c.post("/admin/swap-index").status_code == 403
    assert c.post("/admin/swap-index", headers={"Authorization": "Bearer s3cret"}).status_code == 200
    assert rec.holder.version == 2


def test_page_user_list_history_and_click() -> None:
    c, rec = client()
    page = c.get("/")
    assert page.status_code == 200 and "Recommender inspector" in page.text and "<html lang=\"en\">" in page.text
    assert c.get("/users?n=5").json()["users"][0] == {"user_id": 1, "history": 3}
    assert c.get("/history/1").json()["recent"] == [3, 4, 5]
    assert c.post("/click/1/9").json() == {"status": "recorded"} and rec.histories[1][-1] == 9


def test_click_with_an_unknown_item_is_refused_and_the_user_keeps_working() -> None:
    c, rec = client()
    n = rec.holder.current()[1].shape[0]
    for bad in (n, 999999, -1):
        assert c.post(f"/click/1/{bad}").status_code == 422
    assert c.post("/click/-5/3").status_code == 422
    assert rec.histories[1] == [3, 4, 5]
    assert c.get("/recommend/1?k=5").status_code == 200
    assert c.post(f"/click/1/{n - 1}").status_code == 200


def test_history_per_user_and_number_of_users_are_bounded() -> None:
    vecs, pop, holder = world()
    rec = sc.Recommender(holder, FakeUsers(vecs), {}, pop, max_history=5, max_users=3)
    c = TestClient(serve_app.create_app(rec))
    for i in range(12):
        assert c.post(f"/click/1/{i}").status_code == 200
    assert rec.histories[1] == [7, 8, 9, 10, 11]
    assert c.post("/click/2/1").status_code == 200 and c.post("/click/3/1").status_code == 200
    assert c.post("/click/4/1").status_code == 422 and 4 not in rec.histories
    assert c.post("/click/2/9").status_code == 200  # a known user is still served when the table is full


def test_swap_route_is_closed_without_a_token() -> None:
    c, rec = client()
    assert c.post("/admin/swap-index").status_code == 403
    assert c.post("/admin/swap-index", headers={"Authorization": "Bearer "}).status_code == 403
    assert rec.holder.version == 1


def test_swap_of_unrelated_vectors_is_refused_and_counted() -> None:
    rng = np.random.default_rng(5)
    vecs, pop, holder = world()
    noise = rng.normal(size=vecs.shape).astype(np.float32)
    noise /= np.linalg.norm(noise, axis=1, keepdims=True)
    rec = sc.Recommender(holder, FakeUsers(vecs), {1: [3, 4, 5]}, pop)
    c = TestClient(serve_app.create_app(rec, admin_token="t", vector_source=lambda: noise))
    r = c.post("/admin/swap-index", headers={"Authorization": "Bearer t"})
    assert r.status_code == 409 and "unrelated" in r.json()["detail"] and rec.holder.version == 1
    assert 'tsr_index_swaps_total{result="refused"} 1.0' in c.get("/metrics").text
