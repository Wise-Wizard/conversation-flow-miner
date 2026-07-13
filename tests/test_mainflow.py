import numpy as np

from flowminer.mainflow import mine_main_flow
from flowminer.segment import Exchange


def _make(cid, order, a, c, a_idx, c_idx):
    return Exchange(conversation_id=cid, order=order, agent_text=a, agent_idx=a_idx,
                    customer_text=c, customer_idx=c_idx)


def test_main_flow_orders_and_excludes_rare():
    # 4 conversations. Clusters: 0=greet (all), 1=verify (all), 2=close (all),
    # 3=rare edge (only conv A). Positions encode order greet<verify<close.
    exchanges, labels, embs = [], [], []

    def add(cid, order, cluster, vec):
        exchanges.append(_make(cid, order, f"agent {cluster}", f"cust {cluster}",
                               order * 2, order * 2 + 1))
        labels.append(cluster)
        embs.append(vec)

    base = {0: [1, 0, 0], 1: [0, 1, 0], 2: [0, 0, 1], 3: [1, 1, 0]}
    for cid in ["A", "B", "C", "D"]:
        add(cid, 0, 0, base[0])
        add(cid, 1, 1, base[1])
        if cid == "A":
            add(cid, 2, 3, base[3])   # rare edge appears once
            add(cid, 3, 2, base[2])
        else:
            add(cid, 2, 2, base[2])

    labels = np.array(labels)
    embs = np.array(embs, dtype=np.float32)
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)
    names = {0: "Greeting", 1: "Verify", 2: "Close", 3: "Edge"}

    steps, main_ids = mine_main_flow(exchanges, labels, embs, names, min_fraction=0.5)

    assert [s.name for s in steps] == ["Greeting", "Verify", "Close"]
    assert 3 not in main_ids                      # rare edge excluded
    assert all(s.coverage == 1.0 for s in steps)  # each in all 4 conversations
    assert steps[0].agent_verbatim == "agent 0"   # extractive
    assert steps[0].agent_provenance is not None
