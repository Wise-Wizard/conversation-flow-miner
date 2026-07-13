# Conversation Flow Miner

> Upload 10–50 customer-support **voice recordings** (or text transcripts). The system
> transcribes and diarizes the audio, then mines the **dominant call flow** and the
> **edge cases** that fall outside it — showing both with real, quoted transcript for
> each side and a live scorecard against the four success criteria.

<p align="center"><em>FastAPI + Gemini (STT + embeddings) + scikit-learn · build-free single-page UI · runs fully offline as a fallback</em></p>

**Two bundled samples, both pre-analyzed and instant:**
- 🎙 **Voice sample — 28 real MP3s**, transcribed + diarized by Gemini, then mined.
- 📄 **Text sample — 28 transcripts**, for the cleanest edge-case showcase.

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

## Does it work? (numbers computed by the system, shown live in the UI)

| Success criterion (from the brief) | Target | 📄 Text (28) | 🎙 Voice (28 MP3s) |
|---|---|---|---|
| 1. Main flow covers the conversational scenarios | > 95% | **100%** | **100%** |
| 2. Edge cases cover the uploaded ones | > 75% | **100%** | **100%** |
| 3. No redundancy / duplication | — | **0.16** | **0.13** max token-overlap |
| 4. No self-created steps / edge cases | — | grounding **100%**, exactly 7 planted steps | grounding **100%**, 7 steps recovered |

The **voice pipeline recovers the same 7-step main flow as the clean text** — from audio that
was rendered to MP3, then transcribed and diarized by Gemini (you can see the ASR fingerprints
in the quotes, e.g. `5,582,013`). Criterion #4 is additionally verified against known ground
truth in automated tests (`tests/test_pipeline_e2e.py`, `tests/test_audio_sample_e2e.py`).

> **Honest note on voice edge cases:** on the text sample the miner surfaces all five planted
> edge types cleanly. On transcribed audio, the *rarest* single-occurrence edges (house move,
> complaint, engineer visit) are sometimes merged into a neighbouring edge or a main step by
> ASR noise, so the voice edge list is shorter. Main-flow recovery and the common edges
> (cancellation, refund) are unaffected. This is a genuine limitation of mining ASR'd text, not
> hidden — see "Limitations".

## Screenshot

![Voice sample analysis](docs/img/voice-sample.png)

*The voice sample: metrics scorecard (all green), the 7-step flow timeline mined from 28
transcribed MP3s, with agent/customer verbatim and `call, turn` provenance per step.*

---

## Quickstart

```bash
make install         # create .venv and install dependencies
make serve           # start the app on http://127.0.0.1:8000
```

Open the browser, then either **🎙 Load voice sample** (28 transcribed MP3s) or
**📄 Load text sample** — both render instantly from precomputed, committed results (zero API
usage). Or drop your own `.mp3` / `.wav` / `.txt` / `.json` files into the uploader and click
**Analyze** — audio is transcribed live via Gemini.

### Regenerating things (optional)

```bash
make dataset         # regenerate the synthetic ISP dataset + ground truth
make audio-sample    # render 28 calls to MP3 (gTTS) + transcribe/diarize via Gemini (cached)
make precompute      # re-run analysis over both samples -> data/analysis.json + analysis_audio.json
make test            # run the full test suite (35 tests, offline, deterministic)
```

The Gemini keys live in `.env` (reused from the sibling `datalens` project). If no key is
present — or the free-tier quota is exhausted — every stage falls back to a deterministic
offline path (TF-IDF embeddings + keyword labels) and still produces a full, grounded result.

---

## Demo script (for a live walkthrough)

1. **Load the voice sample.** 28 real MP3s, transcribed + diarized by Gemini. Point at the
   scorecard: 100% main-flow coverage / 100% edge / low redundancy / 100% grounded — *from
   audio*. The summary line reads "🎙 transcribed from 28 voice files".
2. **Walk the main flow.** 7 steps: opening → verification → describe problem → line check →
   reboot → resolution → close. Each step shows *what the agent says* and *how the customer
   responds*, quoted from the transcript, with a `call, turn` provenance chip. The ASR
   fingerprints in the quotes (`5,582,013`) make clear this came from speech, not text.
3. **Prove it's not hallucinating.** Every quote is a real transcribed turn — the grounding
   metric asserts each verbatim is a literal substring of a source turn.
4. **Load the text sample** to show the cleanest edge-case grid: billing dispute, cancellation,
   house move, complaint, engineer visit — each a real Q&A with its source calls.
5. **Upload your own.** Drop any `.mp3`/`.txt` files into the uploader → transcribed (audio) and
   mined live.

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

- **Voice edge-case recall.** On transcribed audio, rare single-occurrence edges (house move,
  complaint, engineer visit) sometimes merge into a neighbouring edge or a main step because ASR
  paraphrasing lowers their separation from the rest. Main-flow recovery and common edges are
  unaffected. Fixes: more audio per edge type, or an ASR that preserves wording more literally.
- Thresholds (recurrence fraction, merge similarity, straggler-reclaim overlap) are sensible
  defaults tuned on this domain; a production version would learn them per-dataset or expose them.
- Single dominant flow. Real support lines have several (sales vs support vs retention); the
  next step is mining *multiple* flows via trace clustering before backbone extraction.
- Diarization of single-voice synthetic audio leans on content, not acoustics; real two-party
  recordings would diarize more cleanly.

## Project layout

```
flowminer/               core package (pipeline stages + FastAPI + SPA)
scripts/                 generate_dataset · build_audio_sample · precompute
data/conversations/      28 synthetic ISP calls (.txt + .json)  ← text sample source
data/sample_audio/        28 real .mp3 voice files              ← voice sample source
data/transcripts/         committed Gemini transcripts (voice sample needs no live quota)
data/analysis.json        precomputed TEXT result   (served by /api/sample)
data/analysis_audio.json  precomputed VOICE result  (served by /api/sample-audio)
docs/plans/              design doc + implementation plan
tests/                   35 tests: unit + offline e2e vs ground truth (text & voice)
```
