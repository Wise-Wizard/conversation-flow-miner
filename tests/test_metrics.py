import numpy as np

from flowminer.metrics import (
    check_grounding,
    coverage_metrics,
    edge_coverage_against_offpath,
    redundancy_score,
)
from flowminer.models import Conversation, EdgeCase, FlowStep, Provenance, Turn
from flowminer.segment import Exchange


def _ex(cid, order, cluster):
    return Exchange(conversation_id=cid, order=order, agent_text="a", agent_idx=0,
                    customer_text="c", customer_idx=1)


def test_coverage_metrics():
    # 2 conversations, 3 exchanges each. main clusters {0,1}. cluster 2 off-path.
    exchanges, labels = [], []
    for cid in ["A", "B"]:
        for order, cl in enumerate([0, 1, 2]):
            exchanges.append(_ex(cid, order, cl))
            labels.append(cl)
    labels = np.array(labels)
    m = coverage_metrics(exchanges, labels, main_ids={0, 1}, n_conversations=2)
    # each conv: 2/3 on-path >= 0.5 -> scenario coverage 1.0
    assert m["main_flow_coverage"] == 1.0
    # 4 on-path of 6 total
    assert abs(m["main_flow_turn_coverage"] - 4 / 6) < 1e-3


def test_edge_coverage_against_offpath():
    exchanges, labels = [], []
    for order, cl in enumerate([0, 2, 3]):  # 0 main, 2 & 3 off-path
        exchanges.append(_ex("A", order, cl))
        labels.append(cl)
    labels = np.array(labels)
    # only cluster 2 surfaced -> 1 of 2 off-path represented
    cov = edge_coverage_against_offpath(exchanges, labels, main_ids={0},
                                        surfaced_edge_clusters={2})
    assert cov == 0.5


def test_redundancy_score():
    # two near-duplicate listings share most tokens -> high score
    dup = redundancy_score([
        "please restart the router now",
        "please restart the router again now",
        "thanks for calling support today",
    ])
    assert dup > 0.6
    # distinct listings share few tokens -> low score
    distinct = redundancy_score([
        "please restart the router",
        "your account is now verified",
        "goodbye and take care",
    ])
    assert distinct < 0.3


def test_grounding_detects_fabrication():
    convs = [Conversation(id="A", source_file="A.txt", turns=[
        Turn(speaker="agent", text="Thanks for calling support.", idx=0),
        Turn(speaker="customer", text="My internet is down.", idx=1),
    ])]
    good_step = FlowStep(
        order=0, name="Greeting", initiator="agent",
        agent_verbatim="Thanks for calling support.",
        customer_verbatim="My internet is down.",
        agent_provenance=Provenance(conversation_id="A", turn_idx=0),
        customer_provenance=Provenance(conversation_id="A", turn_idx=1),
        coverage=1.0, occurrences=1,
    )
    ok, offenders = check_grounding([good_step], [], convs)
    assert ok and offenders == []

    # a fabricated (not-in-source) verbatim must be caught
    bad_step = good_step.model_copy(update={"agent_verbatim": "Have you tried yoga?"})
    ok2, offenders2 = check_grounding([bad_step], [], convs)
    assert ok2 is False and offenders2
