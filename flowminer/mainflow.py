"""Mine the main conversation flow from clustered exchanges.

An intent cluster becomes a main-flow step when it recurs in at least
`min_fraction` of the conversations. Steps are ordered by their median position
within a call, so the output reads as the dominant end-to-end flow. Every step's
verbatims are the agent/customer lines of the exchange nearest the cluster
centroid — real, quoted, and traceable (criterion #4).
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from flowminer.cluster import representative_index
from flowminer.models import FlowStep, Provenance
from flowminer.segment import Exchange


def cluster_members(labels: np.ndarray) -> dict[int, list[int]]:
    members: dict[int, list[int]] = {}
    for i, c in enumerate(labels.tolist()):
        members.setdefault(int(c), []).append(i)
    return members


def cluster_coverage(
    members: dict[int, list[int]], exchanges: list[Exchange], n_conversations: int
) -> dict[int, tuple[int, float]]:
    """cluster_id -> (distinct-conversation count, coverage fraction)."""
    out = {}
    for c, idxs in members.items():
        convs = {exchanges[i].conversation_id for i in idxs}
        out[c] = (len(convs), len(convs) / n_conversations if n_conversations else 0.0)
    return out


def mine_main_flow(
    exchanges: list[Exchange],
    labels: np.ndarray,
    embeddings: np.ndarray,
    names: dict[int, str],
    min_fraction: float,
) -> tuple[list[FlowStep], set[int]]:
    """Return (ordered main-flow steps, set of main cluster ids)."""
    members = cluster_members(labels)
    n_conv = len({e.conversation_id for e in exchanges})
    cov = cluster_coverage(members, exchanges, n_conv)

    main_ids = {c for c, (_, frac) in cov.items() if frac >= min_fraction}

    def median_pos(c: int) -> float:
        return float(np.median([exchanges[i].order for i in members[c]]))

    ordered = sorted(main_ids, key=median_pos)

    steps: list[FlowStep] = []
    for order, c in enumerate(ordered):
        idxs = members[c]
        rep_i = representative_index(idxs, embeddings)
        rep = exchanges[rep_i]
        occurrences, coverage = cov[c]
        initiator = Counter(exchanges[i].initiator for i in idxs).most_common(1)[0][0]

        agent_prov = (
            Provenance(conversation_id=rep.conversation_id, turn_idx=rep.agent_idx)
            if rep.agent_idx >= 0 else None
        )
        cust_prov = (
            Provenance(conversation_id=rep.conversation_id, turn_idx=rep.customer_idx)
            if rep.customer_idx >= 0 else None
        )
        steps.append(
            FlowStep(
                order=order,
                name=names.get(c, f"Step {order + 1}"),
                initiator=initiator,
                agent_verbatim=rep.agent_text,
                customer_verbatim=rep.customer_text,
                agent_provenance=agent_prov,
                customer_provenance=cust_prov,
                coverage=round(coverage, 4),
                occurrences=occurrences,
            )
        )
    return steps, main_ids
