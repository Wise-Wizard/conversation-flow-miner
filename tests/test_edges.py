import numpy as np

from flowminer.edges import mine_edge_cases
from flowminer.segment import Exchange


def _make(cid, order, a, c):
    return Exchange(conversation_id=cid, order=order, agent_text=a, agent_idx=order * 2,
                    customer_text=c, customer_idx=order * 2 + 1)


def test_two_distinct_edges_no_dup_and_frequency():
    exchanges, labels, embs = [], [], []

    def add(cid, order, cluster, a, c, vec):
        exchanges.append(_make(cid, order, a, c))
        labels.append(cluster)
        embs.append(vec)

    # cluster 0 = main (ignored). clusters 5,6 = two distinct edges.
    add("A", 0, 0, "greet", "hi", [1, 0, 0])
    add("B", 0, 0, "greet", "hi", [1, 0, 0])
    # billing edge appears in A and C (frequency 2)
    add("A", 1, 5, "I'll refund that", "I was charged twice", [0, 1, 0])
    add("C", 1, 5, "I'll refund that", "charged twice again", [0, 1, 0])
    # cancellation edge appears once (frequency 1)
    add("B", 1, 6, "I can cancel it", "I want to cancel", [0, 0, 1])

    labels = np.array(labels)
    embs = np.array(embs, dtype=np.float32)
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)
    names = {5: "Billing dispute", 6: "Cancellation"}

    edges, surfaced = mine_edge_cases(exchanges, labels, embs, names, main_ids={0})

    assert surfaced == {5, 6}
    assert len(edges) == 2                       # no duplication
    # sorted by frequency desc: billing (2) before cancellation (1)
    assert edges[0].name == "Billing dispute"
    assert edges[0].frequency == 2
    assert edges[0].question in ("I was charged twice", "charged twice again")
    assert edges[0].answer == "I'll refund that"
    assert edges[1].frequency == 1
    assert {e.id for e in edges} == {"edge_1", "edge_2"}
