# research-rag-scheduling
Research RAG Scheduling - wired vanilla JS frontend + FastAPI/SQLite backend (port 8005)

## Project
Research RAG scheduling system: query routing and speculative execution for retrieval-augmented generation workloads, with benchmarks. The `index.html` frontend (vanilla JS) is wired to the real FastAPI backend in `backend/` (SQLite storage). When the backend is reachable the UI shows a **LIVE BACKEND** badge; otherwise it falls back to simulated/demo data.

## Tech Stack
- FastAPI + Uvicorn (Python) backend in `backend/`
- SQLite database (`backend/database.py`)
- Vanilla JS frontend (`index.html`)
- Tests: `backend/test_api.py`

## Run Instructions
```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --port 8005
```
Then open `index.html` in your browser. The **LIVE BACKEND** badge confirms the frontend is talking to the backend on port 8005.

## Main Endpoints
- `POST /api/route` — route a query to the appropriate retrieval strategy
- `POST /api/speculative` — speculative execution of RAG scheduling
- Benchmark endpoints — scheduling benchmark results
