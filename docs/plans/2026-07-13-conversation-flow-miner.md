# Conversation Flow Miner Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Ship a working local product that ingests 10–50 customer-support conversation files (audio or text), mines the dominant "main flow" and the off-path "edge cases" using an extractive process-mining pipeline, and presents them in a polished browser UI with live success-metrics.

**Architecture:** Deterministic backbone (embeddings → clustering → sequence mining) with Gemini as a bounded assist for cluster naming. Everything displayed is *extractive* (a real turn from a real file, with provenance) so nothing is invented. FastAPI backend serves a JSON API and a build-free SPA. Precomputed cache + LLM cache + fallback key + deterministic fallback keep the live demo quota-safe and crash-proof.

**Tech Stack:** Python 3.12, FastAPI/uvicorn, langchain-google-genai (Gemini flash + embeddings + audio), scikit-learn, numpy, pydantic, pytest. Frontend: vanilla HTML/CSS/JS + SVG.

---

## Conventions

- Package root: `flowminer/`. Tests: `tests/`. Run tests with `pytest -q`.
- Use a venv at `.venv`. Deps in `requirements.txt`.
- Determinism: fixed random seeds; clustering is deterministic; representatives chosen by nearest-centroid (ties broken by turn index). This is what makes the pipeline testable.
- Grounding invariant (enforced in code + tests): every `verbatim` string returned to the UI is a literal substring of a real source turn's text.

---

### Task 0: Scaffold + config

**Files:** Create `requirements.txt`, `flowminer/__init__.py`, `flowminer/config.py`, `.env`, `Makefile`, `README.md` (stub).

- `requirements.txt`: fastapi, uvicorn[standard], python-dotenv, pydantic, pydantic-settings, langchain-google-genai, langchain-community, scikit-learn, numpy, python-multipart, gTTS.
- `flowminer/config.py`: pydantic-settings `Settings` reading `GOOGLE_API_KEY`, `GOOGLE_API_KEY_FALLBACK`, `FM_SMART_MODEL=gemini-2.5-flash`, `FM_FAST_MODEL=gemini-2.5-flash-lite`, `FM_EMBED_MODEL=models/gemini-embedding-001`, data dirs. Mirror datalens `.env` keys.
- `.env`: copy the two working Gemini keys + models from datalens.
- Create venv, install deps.
- Commit.

### Task 1: Domain model

**Files:** Create `flowminer/models.py`, `tests/test_models.py`.

- Pydantic models: `Turn{speaker: Literal["agent","customer"], text, idx}`, `Conversation{id, source_file, turns}`, `FlowStep{order, name, speaker_focus, agent_verbatim, customer_verbatim, coverage, provenance}`, `EdgeCase{id, name, question, answer, frequency, provenance}`, `Provenance{conversation_id, turn_idx}`, `Metrics{main_flow_coverage, edge_coverage, redundancy_score, grounding_ok, ...}`, `AnalysisResult{steps, edges, metrics, conversation_count, ...}`.
- Test: construct models, assert serialization round-trips.
- Commit.

### Task 2: Synthetic dataset + ground truth

**Files:** Create `scripts/generate_dataset.py`, `data/conversations/*.txt` (+ a few `.json`), `data/ground_truth.json`.

- Broadband/ISP support. Define one canonical MAIN flow (7 steps) and 5 planted edge-case types.
- Generator emits ~28 calls: ~20 "happy path" (main flow with light paraphrase variation), ~8 containing one planted edge case each mid-call. Vary wording so clustering is non-trivial but intent is stable.
- Transcript format: plain text, lines `Agent: ...` / `Customer: ...`. Two files as `.json` (list of `{speaker,text}`) to prove multi-format ingest.
- `ground_truth.json` records the intended main steps + edge types for verification in Task 9/15.
- Commit dataset.

### Task 3: Ingestion (auto-detect + parsers)

**Files:** Create `flowminer/ingest.py`, `tests/test_ingest.py`.

- `load_conversation(path)` dispatches by suffix: `.txt` → line parser (`Speaker: text`), `.json` → list parser, `.csv` → columns, audio → `transcribe_audio` (Task 4b).
- Speaker normalization: map {rep, agent, support, cs} → "agent"; {customer, caller, cust, user} → "customer".
- Tests: parse a text fixture and a json fixture → correct Turn list; unknown speaker raises clear error.
- Commit.

### Task 4: Gemini client + audio transcription

**Files:** Create `flowminer/llm.py`, `flowminer/embeddings.py`, `tests/test_llm_offline.py`.

- `llm.py`: `get_chat(model)` with fallback-key `with_fallbacks` (datalens pattern); install SQLite LLM cache; `label_clusters(examples)` batched structured call returning `{cluster_id: name}`; ALL functions have a deterministic offline fallback path toggled by missing key / exception.
- `embeddings.py`: `embed_texts(list[str]) -> np.ndarray` via Gemini embeddings with on-disk cache keyed by text hash; offline fallback = hashing vectorizer / TF-IDF so clustering still works with no network.
- `transcribe_audio(path)`: Gemini multimodal → diarized turns; result cached to `data/cache/transcripts/<hash>.json`.
- Tests: offline fallbacks produce deterministic output with no network (monkeypatch key empty).
- Commit.

### Task 5: Clustering

**Files:** Create `flowminer/cluster.py`, `tests/test_cluster.py`.

- `cluster_turns(turns, embeddings)`: agglomerative (cosine, distance threshold) → cluster ids; merge near-duplicate clusters by centroid similarity (redundancy control).
- `representative(cluster)`: turn nearest centroid, tie-break lowest idx (extractive + deterministic).
- Tests: synthetic embeddings with 3 obvious groups → 3 clusters; representative is a member.
- Commit.

### Task 6: Main-flow mining

**Files:** Create `flowminer/mainflow.py`, `tests/test_mainflow.py`.

- Build per-conversation intent traces; compute per-intent conversation-frequency; a "main step" = intent present in ≥ `MAIN_MIN_FRACTION` (default 0.5) of conversations. Order steps by median normalized position across traces + transition-majority tie-break.
- Attach agent + customer representative verbatim per step (from the turns of that intent, split by speaker).
- Tests: hand-built traces → expected ordered backbone; a rare intent is excluded.
- Commit.

### Task 7: Edge-case mining

**Files:** Create `flowminer/edges.py`, `tests/test_edges.py`.

- Off-path intents (not in backbone) → edge groups. Each edge = representative customer "question" + agent "answer" (adjacent turn pair around the off-path turn), deduped by embedding similarity. Frequency = #conversations containing it.
- Tests: traces with 2 distinct off-path intents → 2 edges, no dup; frequency correct.
- Commit.

### Task 8: Metrics + grounding

**Files:** Create `flowminer/metrics.py`, `tests/test_metrics.py`.

- `main_flow_coverage`: fraction of conversations all of whose "on-path" turns map to a main step (scenario coverage). Also turn-level coverage.
- `edge_coverage`: fraction of off-path occurrences represented by a listed edge.
- `redundancy_score`: max pairwise cosine among listed items (lower is better); assert below threshold.
- `grounding_ok`: assert every verbatim is a substring of some real turn; return offenders.
- Tests: crafted result → known metric values; a planted non-substring verbatim → grounding fails.
- Commit.

### Task 9: Orchestrator + precompute

**Files:** Create `flowminer/pipeline.py`, `scripts/precompute.py`, `tests/test_pipeline_e2e.py`.

- `analyze(conversations) -> AnalysisResult` wires stages 2–8. Deterministic.
- `scripts/precompute.py` runs analyze over `data/conversations/` once (using Gemini), writes `data/cache/analysis.json` (committed) so the server serves it instantly.
- E2E test on the synthetic set (offline fallback path) asserts: main_flow_coverage ≥ 0.95, edge_coverage ≥ 0.75, grounding_ok, redundancy under threshold, and recovered steps ≈ ground truth (no invented steps).
- Commit.

### Task 10: FastAPI backend

**Files:** Create `flowminer/api.py`, `tests/test_api.py`.

- Endpoints: `POST /api/analyze` (multipart files OR `use_sample=true`) → runs pipeline (or returns precomputed cache for sample) → AnalysisResult JSON; `GET /api/sample` → precomputed; `GET /healthz`; mount static SPA at `/`.
- Background-safe: sample path never calls Gemini.
- Tests (TestClient): `/api/sample` returns valid result; `/healthz` ok.
- Commit.

### Task 11: Frontend SPA

**Files:** Create `flowminer/static/index.html`, `static/app.js`, `static/styles.css`.

- Landing: drag/drop upload + "Load sample dataset" button + "Analyze".
- Results: (a) main-flow vertical diagram — each step card shows step name, agent verbatim, customer verbatim, coverage badge, provenance chips; SVG connectors. (b) Edge-case section — cards with question/answer, frequency, source calls. (c) Metrics dashboard — 4 gauges vs targets (95/75/redundancy/grounding), green/red.
- Polished, responsive, no external CDNs (offline-safe).
- Manual verify in browser via Playwright.
- Commit.

### Task 12: Demo audio + full verification

**Files:** `scripts/make_demo_audio.py`, `data/conversations/audio/*.mp3`, cached transcripts.

- Render 2–3 transcripts to mp3 (gTTS), transcribe once via Gemini, cache + commit transcripts so audio path is proven without live quota.
- Run precompute against Gemini; verify metrics meet targets with real labels.
- Update README with architecture, run steps, and a "how each success criterion is met" section.
- Final commit.

---

## Verification gate (must all pass before "done")

1. `pytest -q` green.
2. `data/cache/analysis.json` exists; `/api/sample` renders full UI in browser.
3. Metrics on sample: main_flow_coverage ≥ 0.95, edge_coverage ≥ 0.75, grounding_ok true, redundancy below threshold.
4. Recovered main steps and edge types match `ground_truth.json` with no extras (criterion #4).
5. Uploading a fresh file through the UI produces a result (Gemini or offline fallback).
