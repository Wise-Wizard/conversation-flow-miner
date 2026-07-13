"""Mine edge cases: question/answer exchanges that fall outside the main flow.

Every cluster the main-flow miner did not claim is an off-path situation. Each
becomes one edge case: the customer's utterance is the question, the agent's is
the answer, both taken verbatim from the exchange nearest the cluster centroid.
Near-duplicate and paraphrase-split clusters were already merged upstream
(clustering dedup + canonicalization), so the listing is free of duplicates.
"""
from __future__ import annotations

import numpy as np

from flowminer.cluster import representative_index
from flowminer.mainflow import cluster_members
from flowminer.models import EdgeCase, Provenance
from flowminer.segment import Exchange


def mine_edge_cases(
    exchanges: list[Exchange],
    labels: np.ndarray,
    embeddings: np.ndarray,
    names: dict[int, str],
    main_ids: set[int],
) -> tuple[list[EdgeCase], set[int]]:
    """Return (edge cases, set of source cluster ids actually surfaced)."""
    members = cluster_members(labels)
    edges: list[EdgeCase] = []
    surfaced: set[int] = set()

    for c, idxs in members.items():
        if c in main_ids:
            continue
        rep_i = representative_index(idxs, embeddings)
        rep = exchanges[rep_i]
        # An off-path exchange with no customer side isn't a Q&A edge case.
        if not rep.customer_text and not rep.agent_text:
            continue
        surfaced.add(c)
        convs = sorted({exchanges[i].conversation_id for i in idxs})

        q_prov = (
            Provenance(conversation_id=rep.conversation_id, turn_idx=rep.customer_idx)
            if rep.customer_idx >= 0 else None
        )
        a_prov = (
            Provenance(conversation_id=rep.conversation_id, turn_idx=rep.agent_idx)
            if rep.agent_idx >= 0 else None
        )
        edges.append(
            EdgeCase(
                id=f"edge_{c}",
                name=names.get(c, "Edge case"),
                question=rep.customer_text,
                answer=rep.agent_text,
                question_provenance=q_prov,
                answer_provenance=a_prov,
                frequency=len(convs),
                source_conversations=convs,
            )
        )

    # Most frequent first; stable secondary sort by name for determinism.
    edges.sort(key=lambda e: (-e.frequency, e.name))
    # Reassign stable display ids after sorting.
    for i, e in enumerate(edges):
        e.id = f"edge_{i + 1}"
    return edges, surfaced
