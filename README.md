# Conversation Flow Miner

> Upload 10–50 customer-support conversations (voice or text). The system mines the
> **dominant call flow** and the **edge cases** that fall outside it, and shows both —
> with real, quoted transcript for each side and a live scorecard against the four
> success criteria.

<p align="center"><em>FastAPI + Gemini + scikit-learn · build-free single-page UI · runs fully offline as a fallback</em></p>

---

## The one idea that matters

This looks like an LLM-summarization task. It isn't. If you hand a model 40 transcripts
and ask "what's the main flow?", it will happily narrate a *plausible* flow — including
steps that never happened — and give you no reproducible way to measure coverage. That
directly violates the hardest success criterion: **no self-created steps or edge cases.**

So the backbone here is **process mining**, and the LLM is a bounded assistant:

1. Every conversation is segmented into **exchanges** (one agent line + the customer line
   it pairs with).
2. Exchanges are **embedded** (Gemini embeddings) and **clustered** into intents.
3. Paraphrase-splits of the same once-per-call move are **canonicalized** back together;
   near-duplicates are merged (this is what kills redundancy).
4. A cluster becomes a **main-flow step** only if it *actually recurs* across a high
   fraction of calls. Steps are ordered by their median position in the call.
5. Everything off the backbone is an **edge case** (a real customer question + agent
   answer).
6. The LLM is called **once**, only to put a human-readable *name* on each cluster of
   real utterances. It never authors flow content.

**Consequence:** every step name, every quote, and every edge is *extractive* — a literal
span from a real uploaded file, carrying provenance (`call_11, turn 2`). A grounding check
asserts this on every field before anything reaches the UI.

## Does it work? (measured on the bundled 28-call dataset)

| Success criterion (from the brief) | Target | Result |
|---|---|---|
| 1. Main flow covers the conversational scenarios | > 95% | **100%** scenario · 96.1% turn-level |
| 2. Edge cases cover the uploaded ones | > 75% | **100%** of off-path turns represented |
| 3. No redundancy / duplication | — | **0.16** max token-overlap between listings |
| 4. No self-created steps / edge cases | — | **grounding = 100%**; recovers exactly the 7 planted steps, no extras |

These four numbers are computed by the system itself and rendered live in the UI. Criterion
#4 is additionally verified in an automated test that checks the mined output against the
dataset's known ground truth (`tests/test_pipeline_e2e.py`).

## Screenshot

Load the sample dataset and you get a metrics scorecard (all green), a 7-step flow timeline
with the agent and customer verbatim per step, and a grid of edge-case Q&A cards. See
`docs/` for the walkthrough.

---

## Quickstart

```bash
make install         # create .venv and install dependencies
make serve           # start the app on http://127.0.0.1:8000
```

Open the browser, click **Load sample dataset** — it renders instantly from a precomputed,
committed result (zero API usage). Or drop your own `.txt` / `.json` / `.wav` / `.mp3` files
into the uploader and click **Analyze**.

### Regenerating things (optional)

```bash
make dataset         # regenerate the synthetic ISP dataset + ground truth
make audio           # render demo voice files (gTTS) and cache their transcripts
make precompute      # re-run analysis over the sample and cache data/analysis.json
make test            # run the full test suite (offline, deterministic)
```

The Gemini keys live in `.env` (reused from the sibling `datalens` project). If no key is
present — or the free-tier quota is exhausted — every stage falls back to a deterministic
offline path (TF-IDF embeddings + keyword labels) and still produces a full, grounded result.

---

## Demo script (for a live walkthrough)

1. **Load sample dataset.** Point at the scorecard: 100% / 100% / low redundancy / grounded.
2. **Walk the main flow.** 7 steps, greeting → verification → describe issue → line check →
   reboot → resolution → close. Each step shows *what the agent says* and *how the customer
   responds*, quoted verbatim, with a `call, turn` provenance chip. Note every step recurs in
   100% of calls — that's the ">95% coverage".
3. **Scroll to edge cases.** Billing dispute, cancellation, house move, complaint, engineer
   visit — none of which are in the main flow, each a real Q&A with its source calls.
4. **Prove it's not hallucinating.** Open any quoted line, then open the named source file in
   `data/conversations/` — it's there, word for word.
5. **Show the voice path.** Drag the files from `data/demo_upload/` (3 are real `.mp3`s) into
   the uploader → they're transcribed and diarized, then mined alongside the text calls.

---

## Architecture

```
Upload (audio/text)
      │
      ▼
┌─────────────────────────── FastAPI (flowminer/api.py) ───────────────────────────┐
│  ingest ─► segment ─► embed ─► cluster ─► canonicalize ─► label ─► mine main flow │
│  (auto-detect)  (exchanges)  (Gemini)   (silhouette)    (merge)    (LLM×1)         │
│                                                            └─► mine edges ─► metrics│
└───────────────────────────────────────────────────────────────────────────────────┘
      │  JSON (AnalysisResult)
      ▼
Build-free SPA (flowminer/static): scorecard · flow timeline · edge grid
```

| Module | Responsibility |
|---|---|
| `flowminer/ingest.py` | Auto-detect + parse `.txt/.json/.csv`; dispatch audio to transcription |
| `flowminer/transcribe.py` | Gemini multimodal audio → diarized turns, cached to disk |
| `flowminer/embeddings.py` | Gemini embeddings with cache; TF-IDF offline fallback |
| `flowminer/segment.py` | Turns → exchanges (agent line + paired customer line) |
| `flowminer/cluster.py` | Auto-`k` clustering + dedup + canonicalization |
| `flowminer/llm.py` | One batched cluster-naming call; keyword fallback |
| `flowminer/mainflow.py` | Recurrence + ordering → main-flow steps |
| `flowminer/edges.py` | Off-path clusters → deduped Q&A edge cases |
| `flowminer/metrics.py` | The 4 success metrics + grounding assertion |
| `flowminer/pipeline.py` | Orchestrates the stages into `AnalysisResult` |

## Design decisions & trade-offs

- **Extractive over generative.** The single most important choice; it's what makes
  criterion #4 provable instead of aspirational.
- **Exchange as the unit** (not the individual turn). Gives each step both a grounded agent
  quote and a grounded customer quote for free, and makes edge Q&A pairs fall out naturally.
- **Auto-`k` via silhouette**, then a **mutual-exclusivity-guarded merge** to fold
  paraphrase-splits of one phase back together. This avoids a brittle hand-tuned distance
  threshold and adapts to both dense (Gemini) and sparse (offline) embeddings.
- **Lexical, not cosine, redundancy metric.** Same-domain utterances all sit at ~0.9 cosine
  regardless of duplication, so cosine can't tell "different step" from "duplicate". Token
  overlap can.
- **Demo resilience is a feature.** Precomputed result + embedding/LLM caches + a second
  Gemini key for quota fallback + a full offline path. A live demo should never hard-fail on
  a rate limit.

## Limitations / what I'd do next

- Thresholds (main-flow recurrence fraction, merge similarity) are sensible defaults tuned on
  this domain; a production version would learn them per-dataset or expose them.
- Single dominant flow. Real support lines have several (sales vs support vs retention); the
  next step is mining *multiple* flows via trace clustering before backbone extraction.
- Diarization of single-voice synthetic audio leans on content, not acoustics; real two-party
  recordings would diarize more cleanly.

## Project layout

```
flowminer/            core package (pipeline stages + FastAPI + SPA)
scripts/              generate_dataset · make_demo_audio · precompute
data/conversations/   28 synthetic ISP calls (.txt + .json)  ← the sample
data/demo_upload/     mixed audio+text set for the "upload your own" demo
data/audio_src/       3 real .mp3 demo files
data/analysis.json    committed precomputed result (served by /api/sample)
data/transcripts/     committed audio transcripts (so audio needs no live quota)
docs/plans/           design doc + implementation plan
tests/                31 tests: unit + offline e2e vs ground truth
```
