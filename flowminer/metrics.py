"""Self-evaluation: compute the four success criteria and a grounding check.

These are honest, self-contained measurements over the mined output — they do NOT
peek at any ground truth. (Ground-truth validation lives in the e2e test.)
"""
from __future__ import annotations

import numpy as np

from flowminer.models import AnalysisResult, Conversation, EdgeCase, FlowStep, Provenance
from flowminer.segment import Exchange


def coverage_metrics(
    exchanges: list[Exchange],
    labels: np.ndarray,
    main_ids: set[int],
    n_conversations: int,
) -> dict:
    """Main-flow scenario & turn coverage, plus edge coverage.

    - main_flow_coverage (scenario): share of conversations the main flow explains
      the majority of (on-path exchange ratio >= 0.5).
    - main_flow_turn_coverage (content): share of ALL exchanges that are on-path.
    """
    total = len(exchanges)
    on_path = sum(1 for i, c in enumerate(labels.tolist()) if int(c) in main_ids)
    turn_cov = on_path / total if total else 0.0

    per_conv_on = {}
    per_conv_total = {}
    for i, c in enumerate(labels.tolist()):
        cid = exchanges[i].conversation_id
        per_conv_total[cid] = per_conv_total.get(cid, 0) + 1
        if int(c) in main_ids:
            per_conv_on[cid] = per_conv_on.get(cid, 0) + 1
    covered = sum(
        1 for cid in per_conv_total
        if per_conv_on.get(cid, 0) / per_conv_total[cid] >= 0.5
    )
    scenario_cov = covered / n_conversations if n_conversations else 0.0

    return {
        "main_flow_coverage": round(scenario_cov, 4),
        "main_flow_turn_coverage": round(turn_cov, 4),
    }


def edge_coverage_against_offpath(
    exchanges: list[Exchange],
    labels: np.ndarray,
    main_ids: set[int],
    surfaced_edge_clusters: set[int],
) -> float:
    """Fraction of off-path exchanges represented by a *surfaced* edge cluster."""
    off = [i for i, c in enumerate(labels.tolist()) if int(c) not in main_ids]
    if not off:
        return 1.0
    represented = sum(1 for i in off if int(labels[i]) in surfaced_edge_clusters)
    return round(represented / len(off), 4)


def redundancy_score(representative_vectors: np.ndarray) -> float:
    """Max pairwise cosine similarity among listed items (lower is better)."""
    n = representative_vectors.shape[0]
    if n < 2:
        return 0.0
    v = representative_vectors
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    v = v / norms
    sims = v @ v.T
    np.fill_diagonal(sims, -1.0)
    return round(float(sims.max()), 4)


def _grounded(quote: str, prov: Provenance | None, convs: dict[str, Conversation]) -> bool:
    """True if `quote` is a literal substring of its provenance turn."""
    if not quote:
        return True  # nothing displayed
    if prov is None:
        # no provenance -> must still match some real turn somewhere
        return any(quote in t.text for c in convs.values() for t in c.turns)
    conv = convs.get(prov.conversation_id)
    if conv is None or not (0 <= prov.turn_idx < len(conv.turns)):
        return False
    return quote in conv.turns[prov.turn_idx].text


def check_grounding(
    steps: list[FlowStep],
    edges: list[EdgeCase],
    conversations: list[Conversation],
) -> tuple[bool, list[str]]:
    """Assert every displayed verbatim is a real substring of a source turn."""
    convs = {c.id: c for c in conversations}
    offenders: list[str] = []

    for s in steps:
        if not _grounded(s.agent_verbatim, s.agent_provenance, convs):
            offenders.append(f"step[{s.name}].agent: {s.agent_verbatim!r}")
        if not _grounded(s.customer_verbatim, s.customer_provenance, convs):
            offenders.append(f"step[{s.name}].customer: {s.customer_verbatim!r}")
    for e in edges:
        if not _grounded(e.question, e.question_provenance, convs):
            offenders.append(f"edge[{e.name}].question: {e.question!r}")
        if not _grounded(e.answer, e.answer_provenance, convs):
            offenders.append(f"edge[{e.name}].answer: {e.answer!r}")

    return (len(offenders) == 0), offenders
