from flowminer.models import (
    AnalysisResult,
    Conversation,
    EdgeCase,
    FlowStep,
    Metrics,
    Provenance,
    Turn,
)


def test_conversation_roundtrip():
    conv = Conversation(
        id="c1",
        source_file="c1.txt",
        turns=[
            Turn(speaker="agent", text="Hello, thanks for calling.", idx=0),
            Turn(speaker="customer", text="My internet is down.", idx=1),
        ],
    )
    dumped = conv.model_dump()
    restored = Conversation(**dumped)
    assert restored == conv
    assert restored.text_of(1) == "My internet is down."


def test_metrics_meets_targets():
    good = Metrics(
        main_flow_coverage=0.97,
        main_flow_turn_coverage=0.9,
        edge_coverage=0.8,
        redundancy_score=0.4,
        grounding_ok=True,
    )
    assert good.meets_targets is True

    bad = good.model_copy(update={"edge_coverage": 0.5})
    assert bad.meets_targets is False

    ungrounded = good.model_copy(update={"grounding_ok": False})
    assert ungrounded.meets_targets is False


def test_analysis_result_serialization():
    result = AnalysisResult(
        steps=[
            FlowStep(
                order=0,
                name="Greeting",
                initiator="agent",
                agent_verbatim="Thanks for calling support.",
                customer_verbatim="Hi, I need help.",
                agent_provenance=Provenance(conversation_id="c1", turn_idx=0),
                coverage=1.0,
                occurrences=28,
            )
        ],
        edges=[
            EdgeCase(
                id="e1",
                name="Billing dispute",
                question="Why was I charged twice?",
                answer="Let me check your billing history.",
                frequency=3,
                source_conversations=["c5", "c9", "c14"],
            )
        ],
        metrics=Metrics(
            main_flow_coverage=0.96,
            main_flow_turn_coverage=0.88,
            edge_coverage=0.8,
            redundancy_score=0.3,
            grounding_ok=True,
        ),
    )
    js = result.model_dump_json()
    restored = AnalysisResult.model_validate_json(js)
    assert restored.steps[0].name == "Greeting"
    assert restored.edges[0].frequency == 3
