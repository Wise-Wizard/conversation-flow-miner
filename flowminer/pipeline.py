"""End-to-end analysis pipeline: conversations -> AnalysisResult.

Wires the stages together deterministically:
  segment -> embed -> cluster -> canonicalize -> label -> mine main flow ->
  mine edges -> self-evaluate.

The only non-deterministic dependency is the (cached) LLM label call; with the
offline fallback the whole thing is reproducible with no network.
"""
from __future__ import annotations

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
from flowminer.metrics import (
    check_grounding,
    coverage_metrics,
    edge_coverage_against_offpath,
    redundancy_score,
)
from flowminer.models import AnalysisResult, Conversation, Metrics
from flowminer.segment import build_all_exchanges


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
    return AnalysisResult(steps=steps, edges=edges, metrics=metrics)


def analyze_paths(paths, allow_gemini: bool = True) -> AnalysisResult:
    from flowminer.ingest import load_conversation
    convs = [load_conversation(p) for p in paths]
    return analyze(convs, allow_gemini=allow_gemini)
