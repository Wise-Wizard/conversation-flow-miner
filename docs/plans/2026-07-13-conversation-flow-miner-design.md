# Conversation Flow Miner — Design

**Date:** 2026-07-13
**Status:** Approved

## Problem

Given 10–50 uploaded customer-support conversation files (voice or text), automatically
discover and present:

1. **The main conversation flow** — the dominant sequence of steps, each with a
   *representative verbatim* for what the agent says and how the customer responds (or
   vice-versa).
2. **The edge cases** — question/answer turn-combinations that fall *outside* the main
   flow.

Displayed in a front end: main flow diagram + transcripts (both sides) + edge-case Q&A.

## Success criteria (from the brief) and how we hit each

| # | Criterion | Mechanism |
|---|-----------|-----------|
| 1 | Main flow covers **>95%** of conversational scenarios | Coverage computed as the fraction of conversations whose turns are explained by a main-flow step. A step is "main" only if it recurs across a high fraction of calls. Reported live. |
| 2 | Edge cases cover **>75%** of uploaded ones | Every off-path turn is assigned to an edge-case group; coverage = fraction of off-path occurrences represented by a listed edge case. Reported live. |
| 3 | **No redundancy / duplication** | Both main steps and edge cases are formed by embedding-based clustering; near-duplicate groups (cosine sim above threshold) are merged. A redundancy score is reported. |
| 4 | **No self-created steps / edge cases** | The pipeline is *extractive*, not generative. Every step and every verbatim is a real turn drawn from a real uploaded file, with provenance (file + turn index). A grounding check asserts each displayed verbatim is a literal substring of its source turn. The LLM only *labels* and *orders* clusters of real turns; it never authors flow content. |

Criterion #4 is the design's central constraint and the reason for the architecture below.

## Key insight

This is a **process-mining / sequence-alignment** problem, not a "summarize with an LLM"
problem. A free-form LLM asked to "describe the flow" will hallucinate plausible-but-absent
steps (violating #4) and cannot produce reproducible coverage numbers (#1, #2). So the
backbone is deterministic; the LLM is a bounded assist for naming and ordering clusters of
real turns.

## Architecture

```
              ┌──────────────────────── FastAPI backend ───────────────────────┐
 Upload ────► │ 1 Ingest+Transcribe → 2 Turn embeddings → 3 Cluster → 4 Label   │
 (audio/text) │ → 5 Per-call traces → 6 Main-flow mine → 7 Edge mine → 8 Metrics│ ──► JSON
              └─────────────────────────────────────────────────────────────────┘
                                        ▲                                    │
                                Gemini (chat+embed+audio)             Static SPA (flow
                                + SQLite LLM cache + fallback key      diagram, edges, metrics)
```

### Stages

1. **Ingest & transcribe.** Auto-detect by extension/content. Audio (`.wav/.mp3/.m4a`)
   → Gemini multimodal transcription with speaker diarization (agent vs customer).
   Text (`.txt`, `.json`, `.csv`) → parsed directly. Normalize to
   `Conversation = [Turn{speaker, text, idx}]`. Transcripts are cached to disk so audio is
   never re-transcribed (quota + demo speed).
2. **Turn embeddings.** Embed every turn with Gemini embeddings (higher free-tier quota
   than chat). Cached.
3. **Cluster.** Agglomerative clustering of turn embeddings → intents. Near-duplicate
   clusters merged (criterion #3).
4. **Label.** One bounded batched LLM call names each intent cluster from its real
   members; representative verbatim = turn text nearest the cluster centroid (extractive).
5. **Per-call traces.** Each conversation → ordered list of intent labels.
6. **Main-flow mining.** Frequency of each intent across calls + transition graph +
   median position → the ordered backbone of steps present in a high fraction of calls.
7. **Edge mining.** Turns whose intent is not in the backbone → grouped, deduped,
   representative Q&A pair chosen with provenance.
8. **Metrics / self-eval.** Compute and expose all four success metrics, plus a grounding
   assertion that every verbatim substring-matches a real source turn.

### Graceful degradation (live-demo resilience)

- **Precomputed cache** of the bundled dataset's analysis → renders instantly, zero live
  quota.
- **SQLite LLM cache** + **fallback API key** (mirrors the datalens pattern).
- **Deterministic fallback:** if Gemini is unreachable, labels come from TF-IDF keywords
  and representatives stay extractive — a full result is still produced. Never hard-fails.

## Stack

- **Backend:** Python 3.12, FastAPI, `langchain_google_genai` (Gemini chat + embeddings +
  audio), scikit-learn / numpy (clustering, alignment), pydantic.
- **Frontend:** build-free single-page app (HTML/CSS/vanilla JS + SVG connectors), served
  as static files by FastAPI. No npm/build step → no live-demo build risk, works offline.
- **Config:** `.env` reusing the datalens Gemini keys + models.

## Synthetic dataset (ground truth for verification)

~25–30 broadband/ISP tech-support calls. The majority follow one main troubleshooting flow
(greeting → identity/account verify → describe fault → line checks → guided reboot →
resolution/confirm → close). Planted edge cases: billing dispute, cancellation request,
house-move/relocation, complaint escalation, engineer-visit scheduling. Because the ground
truth is known, we can verify the miner recovers exactly those steps/edges and nothing
invented (criterion #4). A few calls are rendered to real audio to exercise the audio path
end-to-end.

## Out of scope (YAGNI)

Auth, multi-tenant storage, real broker/telephony integration, streaming/live-call
analysis, model fine-tuning. Single-user local demo only.
