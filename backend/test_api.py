"""Tests for the Research RAG Scheduling API.

Run from this folder:
    python -m pytest test_api.py -q

Important: APP_DB_PATH is pointed at a temp file BEFORE main is imported,
so tests use a throwaway SQLite database, never the real app.db.
"""

import os
import tempfile

# Must happen before `import main` (main/database read this env var).
_tmp_dir = tempfile.mkdtemp(prefix="rag-scheduling-test-")
os.environ["APP_DB_PATH"] = os.path.join(_tmp_dir, "test_app.db")

from fastapi.testclient import TestClient  # noqa: E402

from main import app  # noqa: E402


def test_health():
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "rag-scheduling-research",
    }


def test_route_low_complexity_uses_semantic_cache():
    with TestClient(app) as client:
        response = client.post("/api/route", json={"query": "What is RAG?"})
    assert response.status_code == 200
    data = response.json()
    assert data["route"] == "semantic_cache"
    assert 0.0 <= data["complexity_score"] < 0.35
    assert data["estimated_tokens"] == 0
    assert data["baseline_tokens"] == 1800
    assert data["token_saving_percent"] == 100.0
    assert data["reason"]


def test_route_medium_complexity_uses_bm25():
    query = "How does BM25 ranking work for keyword search in documents?"
    with TestClient(app) as client:
        response = client.post("/api/route", json={"query": query})
    assert response.status_code == 200
    data = response.json()
    assert data["route"] == "bm25"
    assert 0.35 <= data["complexity_score"] < 0.65
    assert data["estimated_tokens"] < data["baseline_tokens"]
    assert 0 < data["token_saving_percent"] < 100


def test_route_high_complexity_uses_dense_reranker():
    query = (
        "Compare BM25 and dense retrieval and explain why reranking helps "
        "multi-hop questions in HotpotQA style benchmarks?"
    )
    with TestClient(app) as client:
        response = client.post("/api/route", json={"query": query})
    assert response.status_code == 200
    data = response.json()
    assert data["route"] == "dense_reranker"
    assert data["complexity_score"] >= 0.65
    assert data["estimated_tokens"] == data["baseline_tokens"]
    assert data["token_saving_percent"] == 0.0


def test_route_rejects_blank_query():
    with TestClient(app) as client:
        response = client.post("/api/route", json={"query": "   "})
    assert response.status_code == 422


def test_speculative_defaults_and_seed_is_reproducible():
    payload = {"num_tokens": 50, "acceptance_rate": 0.8, "seed": 7}
    with TestClient(app) as client:
        first = client.post("/api/speculative", json=payload).json()
        second = client.post("/api/speculative", json=payload).json()
    assert first == second  # same seed -> same simulation
    assert first["draft_tokens"] == 50
    assert len(first["tokens"]) == 50
    assert first["tokens"][0]["token_index"] == 0
    accepted = sum(1 for t in first["tokens"] if t["accepted"])
    assert first["accepted_tokens"] == accepted
    assert first["acceptance_rate_actual"] == round(accepted / 50, 3)
    assert first["speedup_estimate"] >= 1.0


def test_speculative_empty_body_uses_defaults():
    with TestClient(app) as client:
        response = client.post("/api/speculative", json={})
    assert response.status_code == 200
    assert response.json()["draft_tokens"] == 50


def test_speculative_caps_num_tokens_at_200():
    with TestClient(app) as client:
        response = client.post(
            "/api/speculative",
            json={"num_tokens": 500, "acceptance_rate": 1.0, "seed": 1},
        )
    data = response.json()
    assert data["draft_tokens"] == 200
    assert len(data["tokens"]) == 200
    assert data["accepted_tokens"] == 200
    assert data["acceptance_rate_actual"] == 1.0


def test_benchmarks_table_is_labelled_demo():
    with TestClient(app) as client:
        response = client.get("/api/benchmarks")
    assert response.status_code == 200
    data = response.json()
    assert "simulated" in data["note"].lower()
    metrics = {row["metric"]: row for row in data["benchmarks"]}
    for name in (
        "faithfulness",
        "context_precision",
        "p95_latency_ms",
        "token_reduction_percent",
    ):
        assert name in metrics
        row = metrics[name]
        assert "baseline" in row and "optimized" in row
        assert row["improvement"]
    # Optimized latency should be lower than the baseline.
    assert (
        metrics["p95_latency_ms"]["optimized"]
        < metrics["p95_latency_ms"]["baseline"]
    )


def test_queries_log_and_history():
    with TestClient(app) as client:
        created = client.post("/api/queries", json={"query": "What is RAG?"})
        assert created.status_code == 201
        entry = created.json()
        assert isinstance(entry["id"], int) and entry["id"] >= 1
        assert entry["query"] == "What is RAG?"
        assert entry["route"] == "semantic_cache"
        assert entry["created_at"]

        client.post(
            "/api/queries",
            json={
                "query": (
                    "Compare BM25 and dense retrieval and explain why "
                    "reranking helps multi-hop questions in HotpotQA "
                    "style benchmarks?"
                )
            },
        )

        history = client.get("/api/queries")
    assert history.status_code == 200
    data = history.json()
    assert data["total"] == len(data["queries"]) >= 2
    # Newest first: ids must be in descending order.
    ids = [q["id"] for q in data["queries"]]
    assert ids == sorted(ids, reverse=True)
    # Route distribution covers all three routes and adds up to total.
    distribution = data["route_distribution"]
    assert set(distribution) == {"semantic_cache", "bm25", "dense_reranker"}
    assert sum(distribution.values()) == data["total"]
    assert distribution["semantic_cache"] >= 1
    assert distribution["dense_reranker"] >= 1
