"""FastAPI backend for the Research RAG Scheduling demo.

Adaptive Speculative Decoding & Cost-Aware RAG Scheduling.

Idea in simple words: not every query needs the expensive pipeline.
This API first scores how complex a query is, then routes it to the
cheapest path that can still answer it well:

    low complexity    -> semantic_cache   (replay a cached answer)
    medium complexity -> bm25             (cheap keyword search)
    high complexity   -> dense_reranker   (dense vectors + reranker)

It also simulates speculative decoding (a small draft model proposes
tokens, a big target model accepts or rejects them) and serves a
benchmark table. Benchmark numbers are demo/simulated figures based on
resume claims -- no real model is called by this backend.

Run:
    pip install -r requirements.txt
    uvicorn main:app --reload --port 8005
    open http://127.0.0.1:8005/docs
"""

import random
import re
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

import database

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# What the "always use the full pipeline" baseline would spend per query.
BASELINE_TOKENS = 1800

# Estimated cost of each route (demo figures, same spirit as scheduler.py).
ROUTE_COSTS = {
    "semantic_cache": {"estimated_latency_ms": 5, "estimated_tokens": 0},
    "bm25": {"estimated_latency_ms": 120, "estimated_tokens": 400},
    "dense_reranker": {"estimated_latency_ms": 650, "estimated_tokens": 1800},
}

# Words that usually mean the question needs reasoning over several facts
# ("multi-hop"), so it deserves the expensive route.
MULTI_HOP_SIGNALS = {
    "compare", "comparison", "difference", "differences", "versus", "vs",
    "why", "explain", "both", "relationship", "relate", "related",
    "cause", "effect", "impact", "tradeoff", "tradeoffs", "and",
}

QUESTION_WORDS = {
    "what", "when", "where", "who", "whom", "which", "how", "why",
}

MAX_DRAFT_TOKENS = 200


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------

class RouteRequest(BaseModel):
    """Body for POST /api/route and POST /api/queries."""

    query: str = Field(..., min_length=1, examples=["What is RAG?"])

    @field_validator("query")
    @classmethod
    def query_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("query must not be blank")
        return value


class RouteResponse(BaseModel):
    query: str
    complexity_score: float          # 0.0 (trivial) to 1.0 (very complex)
    route: str                       # semantic_cache | bm25 | dense_reranker
    reason: str
    estimated_latency_ms: int
    estimated_tokens: int
    baseline_tokens: int
    token_saving_percent: float


class SpeculativeRequest(BaseModel):
    """Body for POST /api/speculative. All fields are optional."""

    num_tokens: int = Field(default=50, ge=1, examples=[50])
    acceptance_rate: float = Field(default=0.8, ge=0.0, le=1.0, examples=[0.8])
    seed: int | None = Field(default=None, examples=[7])


class TokenResult(BaseModel):
    token_index: int
    accepted: bool


class SpeculativeResponse(BaseModel):
    draft_tokens: int
    accepted_tokens: int
    acceptance_rate_actual: float
    speedup_estimate: float
    tokens: list[TokenResult]


class BenchmarkMetric(BaseModel):
    metric: str
    baseline: float
    optimized: float
    improvement: str


class BenchmarksResponse(BaseModel):
    note: str
    benchmarks: list[BenchmarkMetric]


class QueryLogEntry(BaseModel):
    id: int
    query: str
    route: str
    complexity_score: float
    estimated_latency_ms: int
    estimated_tokens: int
    created_at: str


class QueryHistoryResponse(BaseModel):
    queries: list[QueryLogEntry]
    total: int
    route_distribution: dict[str, int]


# ---------------------------------------------------------------------------
# Core logic: complexity scoring + routing
# ---------------------------------------------------------------------------

def score_complexity(query: str) -> tuple[float, list[str]]:
    """Score query complexity from 0.0 to 1.0 using simple signals.

    Signals (each adds a little to the score):
      - length: longer queries are usually harder      (up to 0.40)
      - question words: what/how/why/...               (up to 0.15)
      - multi-hop words: compare/why/and/explain/...   (up to 0.36)
      - entities: Capitalized words like "HotpotQA"    (up to 0.15)

    Returns (score, reasons) where reasons explains what was found.
    """
    words = re.findall(r"[a-z0-9]+", query.lower())
    word_set = set(words)
    reasons: list[str] = []

    # 1. Length: 15+ words maxes this part out.
    length_score = min(len(words) / 15, 1.0) * 0.40
    reasons.append(f"{len(words)} words")

    # 2. Question words.
    found_questions = sorted(QUESTION_WORDS & word_set)
    question_score = 0.0
    if found_questions:
        question_score = 0.10 + (0.05 if len(found_questions) >= 2 else 0.0)
        reasons.append("question words: " + ", ".join(found_questions))

    # 3. Multi-hop signals: each distinct signal adds 0.12, capped.
    found_signals = sorted(MULTI_HOP_SIGNALS & word_set)
    multi_hop_score = min(len(found_signals) * 0.12, 0.36)
    if found_signals:
        reasons.append("multi-hop signals: " + ", ".join(found_signals))

    # 4. Entities: capitalized words after the first word suggest named
    #    things (people, places, products) the retriever must match.
    raw_words = query.split()
    entities = [
        w.strip("?.!,") for w in raw_words[1:]
        if w[:1].isupper() and any(c.isalpha() for c in w)
    ]
    entity_score = min(len(entities) * 0.05, 0.15)
    if entities:
        reasons.append("entities: " + ", ".join(entities))

    total = length_score + question_score + multi_hop_score + entity_score
    return round(min(total, 1.0), 3), reasons


def route_query(query: str) -> RouteResponse:
    """Pick the cheapest route that fits the query's complexity."""
    score, reasons = score_complexity(query)

    if score < 0.35:
        route = "semantic_cache"
        verdict = "low complexity, a cached answer should be enough"
    elif score < 0.65:
        route = "bm25"
        verdict = "medium complexity, keyword search is enough"
    else:
        route = "dense_reranker"
        verdict = "high complexity, needs dense retrieval + reranker"

    costs = ROUTE_COSTS[route]
    estimated_tokens = costs["estimated_tokens"]
    saving = round(
        (BASELINE_TOKENS - estimated_tokens) / BASELINE_TOKENS * 100, 1
    )

    return RouteResponse(
        query=query,
        complexity_score=score,
        route=route,
        reason=f"score {score}: {'; '.join(reasons)} -> {verdict}",
        estimated_latency_ms=costs["estimated_latency_ms"],
        estimated_tokens=estimated_tokens,
        baseline_tokens=BASELINE_TOKENS,
        token_saving_percent=saving,
    )


def simulate_speculative(
    num_tokens: int, acceptance_rate: float, seed: int | None
) -> SpeculativeResponse:
    """Simulate speculative decoding.

    A small draft model proposes `num_tokens` tokens; the big target
    model accepts each one with probability `acceptance_rate`. The
    speedup estimate is a simple demo formula: 1 + actual acceptance
    (so 80% acceptance is roughly a 1.8x speedup). Pass `seed` to get
    the same result every time.
    """
    draft_tokens = min(num_tokens, MAX_DRAFT_TOKENS)  # hard cap
    rng = random.Random(seed)
    tokens = [
        TokenResult(token_index=i, accepted=rng.random() < acceptance_rate)
        for i in range(draft_tokens)
    ]
    accepted = sum(1 for t in tokens if t.accepted)
    actual_rate = round(accepted / draft_tokens, 3) if draft_tokens else 0.0
    return SpeculativeResponse(
        draft_tokens=draft_tokens,
        accepted_tokens=accepted,
        acceptance_rate_actual=actual_rate,
        speedup_estimate=round(1 + actual_rate, 2),
        tokens=tokens,
    )


# Demo/simulated benchmark figures (resume-claim style, not measured here).
BENCHMARKS = [
    BenchmarkMetric(metric="faithfulness", baseline=0.82, optimized=0.91,
                    improvement="+0.09"),
    BenchmarkMetric(metric="context_precision", baseline=0.79, optimized=0.88,
                    improvement="+0.09"),
    BenchmarkMetric(metric="answer_relevancy", baseline=0.84, optimized=0.90,
                    improvement="+0.06"),
    BenchmarkMetric(metric="p95_latency_ms", baseline=1180, optimized=640,
                    improvement="-45.8%"),
    BenchmarkMetric(metric="avg_tokens_per_query", baseline=1800, optimized=1116,
                    improvement="-38.0%"),
    BenchmarkMetric(metric="token_reduction_percent", baseline=0, optimized=38,
                    improvement="+38%"),
    BenchmarkMetric(metric="speculative_speedup", baseline=1.0, optimized=1.72,
                    improvement="1.72x"),
    BenchmarkMetric(metric="cache_hit_rate_percent", baseline=0, optimized=24,
                    improvement="+24%"),
]


# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Create the SQLite table when the server starts."""
    database.init_db()
    yield


app = FastAPI(
    title="Research RAG Scheduling API",
    description=(
        "Adaptive Speculative Decoding & Cost-Aware RAG Scheduling demo. "
        "Benchmark numbers are demo/simulated figures from resume claims."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Allow the static demo page (any origin) to call this API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health() -> dict:
    """Simple health check."""
    return {"status": "ok", "service": "rag-scheduling-research"}


@app.post("/api/route", response_model=RouteResponse)
def route(request: RouteRequest) -> RouteResponse:
    """Score a query's complexity and pick the cheapest good route."""
    return route_query(request.query)


@app.post("/api/speculative", response_model=SpeculativeResponse)
def speculative(request: SpeculativeRequest) -> SpeculativeResponse:
    """Simulate speculative decoding (draft tokens, accept/reject)."""
    return simulate_speculative(
        request.num_tokens, request.acceptance_rate, request.seed
    )


@app.get("/api/benchmarks", response_model=BenchmarksResponse)
def benchmarks() -> BenchmarksResponse:
    """Benchmark table: baseline vs optimized (demo/simulated numbers)."""
    return BenchmarksResponse(
        note=(
            "Demo/simulated benchmark figures based on resume claims "
            "(HotpotQA / MuSiQue-style multi-hop queries, RAGAS metrics). "
            "Not measured by this backend; no real model is called."
        ),
        benchmarks=BENCHMARKS,
    )


@app.post("/api/queries", response_model=QueryLogEntry, status_code=201)
def create_query(request: RouteRequest) -> QueryLogEntry:
    """Route a query and save it to the SQLite log. Returns the log entry."""
    result = route_query(request.query)
    entry = database.log_query(
        query=result.query,
        route=result.route,
        complexity_score=result.complexity_score,
        estimated_latency_ms=result.estimated_latency_ms,
        estimated_tokens=result.estimated_tokens,
    )
    return QueryLogEntry(**entry)


@app.get("/api/queries", response_model=QueryHistoryResponse)
def list_queries() -> QueryHistoryResponse:
    """History of logged queries (newest first) + route distribution."""
    rows = database.list_queries()
    return QueryHistoryResponse(
        queries=[QueryLogEntry(**row) for row in rows],
        total=len(rows),
        route_distribution=database.route_distribution(),
    )
