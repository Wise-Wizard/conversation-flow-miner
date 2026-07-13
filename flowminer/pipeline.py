"""End-to-end analysis pipeline: conversations -> AnalysisResult.

Wires the stages together deterministically:
  segment -> embed -> cluster -> canonicalize -> label -> mine main flow ->
  mine edges -> self-evaluate.

The only non-deterministic dependency is the (cached) LLM label call; with the
offline fallback the whole thing is reproducible with no network.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from flowminer.cluster import (
    canonicalize_clusters,
    cluster_embeddings,
)
from flowminer.config import settings
from flowminer.edges import mine_edge_cases
from flowminer.embeddings import embed_texts
from flowminer.llm import label_clusters
from flowminer.mainflow import cluster_members, mine_main_flow
from flowminer.cluster import representative_index
from flowminer.metrics import (
    _tokens,
    check_grounding,
    coverage_metrics,
    edge_coverage_against_offpath,
    redundancy_score,
)
from flowminer.ingest import AUDIO_SUFFIXES
from flowminer.models import AnalysisResult, Conversation, Metrics
from flowminer.segment import build_all_exchanges


def _source_counts(conversations: list[Conversation]) -> tuple[int, int]:
    audio = sum(
        1 for c in conversations
        if Path(c.source_file).suffix.lower() in AUDIO_SUFFIXES
    )
    return audio, len(conversations) - audio


def _examples_for_naming(members, embeddings, exchanges, k=5):
    """Top-k nearest-centroid members per cluster, as readable strings."""
    out = {}
    for c, idxs in members.items():
        sub = embeddings[idxs]
        cent = sub.mean(axis=0)
        n = np.linalg.norm(cent)
        cent = cent / n if n else cent
        order = np.argsort(-(sub @ cent))[:k]
        out[c] = [
            f"{exchanges[idxs[o]].agent_text} / {exchanges[idxs[o]].customer_text}".strip(" /")
            for o in order
        ]
    return out


def _main_ids(members, exchanges, min_fraction):
    n_conv = len({e.conversation_id for e in exchanges})
    out = set()
    for c, idxs in members.items():
        frac = len({exchanges[i].conversation_id for i in idxs}) / (n_conv or 1)
        if frac >= min_fraction:
            out.add(c)
    return out


def _reclaim_stragglers(labels, exchanges, embeddings, min_fraction, min_overlap=0.3):
    """Fold off-path clusters that are really fragments of a main step back into it.

    A main phase (e.g. account verification) can split under transcription noise so
    one fragment dips below the recurrence threshold and masquerades as an edge —
    duplicating a main step in the edge list (violates "no redundancy"). We detect
    this by TOKEN OVERLAP between an off-path cluster's representative and each main
    step's. Token overlap (not embedding cosine) because in dense embedding space
    every same-domain utterance sits ~0.88 and a cosine test wrongly absorbs true
    edges; word overlap cleanly separates "same move" from "different topic".
    """
    members = cluster_members(labels)
    main_ids = _main_ids(members, exchanges, min_fraction)
    if not main_ids:
        return labels
    rep_tokens = {}
    for c, idxs in members.items():
        e = exchanges[representative_index(idxs, embeddings)]
        rep_tokens[c] = _tokens(f"{e.agent_text} {e.customer_text}")

    new = labels.copy()
    for c, idxs in members.items():
        if c in main_ids or not rep_tokens[c]:
            continue
        best_c, best_j = None, 0.0
        for mc in main_ids:
            mt = rep_tokens[mc]
            if not mt:
                continue
            j = len(rep_tokens[c] & mt) / len(rep_tokens[c] | mt)
            if j > best_j:
                best_j, best_c = j, mc
        if best_c is not None and best_j >= min_overlap:
            for i in idxs:
                new[i] = best_c
    return new


def analyze(conversations: list[Conversation], allow_gemini: bool = True) -> AnalysisResult:
    exchanges = build_all_exchanges(conversations)
    cids = [e.conversation_id for e in exchanges]
    n_conv = len(conversations)

    texts = [e.embed_text for e in exchanges]
    embeddings, used_gemini = embed_texts(texts, allow_gemini=allow_gemini)

    labels = cluster_embeddings(embeddings, dedup_similarity=settings.fm_dedup_similarity)
    same_move_sim = (
        settings.fm_same_move_sim_dense if used_gemini
        else settings.fm_same_move_sim_sparse
    )
    labels = canonicalize_clusters(
        labels, embeddings, cids, same_move_sim, settings.fm_same_move_overlap_max
    )
    # fold main-phase stragglers (created by transcription noise) back into their
    # step so they don't masquerade as edge cases.
    labels = _reclaim_stragglers(labels, exchanges, embeddings, settings.fm_main_min_fraction)

    members = cluster_members(labels)
    examples = _examples_for_naming(members, embeddings, exchanges)
    names, used_llm = label_clusters(examples)

    steps, main_ids = mine_main_flow(
        exchanges, labels, embeddings, names, settings.fm_main_min_fraction
    )
    edges, surfaced = mine_edge_cases(exchanges, labels, embeddings, names, main_ids)

    cov = coverage_metrics(exchanges, labels, main_ids, n_conv)
    edge_cov = edge_coverage_against_offpath(exchanges, labels, main_ids, surfaced)

    item_texts = (
        [f"{s.agent_verbatim} {s.customer_verbatim}" for s in steps]
        + [f"{e.question} {e.answer}" for e in edges]
    )
    redundancy = redundancy_score(item_texts)

    grounding_ok, offenders = check_grounding(steps, edges, conversations)

    metrics = Metrics(
        main_flow_coverage=cov["main_flow_coverage"],
        main_flow_turn_coverage=cov["main_flow_turn_coverage"],
        edge_coverage=edge_cov,
        redundancy_score=redundancy,
        grounding_ok=grounding_ok,
        grounding_offenders=offenders,
        conversation_count=n_conv,
        turn_count=sum(len(c.turns) for c in conversations),
        used_gemini=used_gemini and used_llm,
    )
    audio_count, text_count = _source_counts(conversations)
    return AnalysisResult(
        steps=steps, edges=edges, metrics=metrics,
        audio_count=audio_count, text_count=text_count,
    )


def analyze_paths(paths, allow_gemini: bool = True) -> AnalysisResult:
    from flowminer.ingest import load_conversation
    convs = [load_conversation(p) for p in paths]
    return analyze(convs, allow_gemini=allow_gemini)
