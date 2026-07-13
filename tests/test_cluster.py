import numpy as np

from flowminer.cluster import (
    canonicalize_clusters,
    cluster_embeddings,
    representative_index,
)
from flowminer.models import Conversation, Turn
from flowminer.segment import build_exchanges


def _three_groups():
    rng = np.random.RandomState(0)
    groups = []
    centers = np.eye(3) * 5  # far-apart centers in 3-D
    for c in centers:
        pts = c + rng.randn(8, 3) * 0.1
        groups.append(pts)
    mat = np.vstack(groups).astype(np.float32)
    mat /= np.linalg.norm(mat, axis=1, keepdims=True)
    return mat


def test_cluster_finds_three_groups():
    mat = _three_groups()
    labels = cluster_embeddings(mat, dedup_similarity=0.99, k_min=2, k_max=6)
    assert len(set(labels.tolist())) == 3


def test_representative_is_a_member():
    mat = _three_groups()
    members = list(range(0, 8))
    rep = representative_index(members, mat)
    assert rep in members


def test_canonicalize_merges_exclusive_similar_not_cooccurring():
    # cl0 & cl1: near-identical direction, appear in DISJOINT calls -> merge.
    # cl2: same calls as cl0 (co-occurs) and different direction -> keep separate.
    v_move = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    v_move2 = np.array([0.98, 0.02, 0.0], dtype=np.float32)
    v_other = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    emb = np.vstack([v_move, v_move, v_move2, v_move2, v_other, v_other])
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    labels = np.array([0, 0, 1, 1, 2, 2])
    convs = ["a", "b", "c", "d", "a", "b"]  # cl0 in {a,b}, cl1 in {c,d} disjoint; cl2 in {a,b}
    out = canonicalize_clusters(labels, emb, convs, same_move_sim=0.9, overlap_max=0.2)
    # cl0 and cl1 merged, cl2 stays separate -> 2 groups
    assert len(set(out.tolist())) == 2
    assert out[0] == out[2]      # cl0 member merged with cl1 member
    assert out[0] != out[4]      # cl2 (co-occurring) not merged


def test_build_exchanges_pairs_sides():
    conv = Conversation(
        id="c1", source_file="c1.txt",
        turns=[
            Turn(speaker="agent", text="How can I help?", idx=0),
            Turn(speaker="customer", text="Internet down.", idx=1),
            Turn(speaker="agent", text="Let me verify you.", idx=2),
            Turn(speaker="customer", text="Sure.", idx=3),
        ],
    )
    ex = build_exchanges(conv)
    assert len(ex) == 2
    assert ex[0].agent_text == "How can I help?"
    assert ex[0].customer_text == "Internet down."
    assert ex[0].initiator == "agent"


def test_build_exchanges_isolates_reversed_edge():
    # customer question then agent answer breaking agent->customer rhythm
    conv = Conversation(
        id="c2", source_file="c2.txt",
        turns=[
            Turn(speaker="agent", text="What's wrong?", idx=0),
            Turn(speaker="customer", text="No internet.", idx=1),
            Turn(speaker="customer", text="Also, cancel my plan.", idx=2),
            Turn(speaker="agent", text="I can start a cancellation.", idx=3),
            Turn(speaker="agent", text="Try rebooting.", idx=4),
            Turn(speaker="customer", text="Done.", idx=5),
        ],
    )
    ex = build_exchanges(conv)
    # exchange 0: fault, exchange 1: the reversed edge pair, exchange 2: reboot
    assert len(ex) == 3
    assert ex[1].customer_text == "Also, cancel my plan."
    assert ex[1].agent_text == "I can start a cancellation."
    assert ex[1].initiator == "customer"
