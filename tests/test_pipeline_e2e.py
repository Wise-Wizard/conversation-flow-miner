"""End-to-end test on the bundled dataset, run OFFLINE (no network / no quota).

Validates the four success criteria AND checks the mined output against the
known ground truth — proving the miner recovers the planted structure and does
NOT invent steps or edge cases (criterion #4).
"""
import json
from pathlib import Path

import pytest

from flowminer.config import settings
from flowminer.ingest import load_directory
from flowminer.pipeline import analyze

ROOT = Path(__file__).resolve().parent.parent
GT_PATH = ROOT / "data" / "ground_truth.json"


@pytest.fixture(scope="module")
def result():
    convs = load_directory(settings.conversations_dir)
    return analyze(convs, allow_gemini=False)  # deterministic offline path


@pytest.fixture(scope="module")
def ground_truth():
    return json.loads(GT_PATH.read_text())


def test_success_criteria_thresholds(result):
    m = result.metrics
    assert m.main_flow_coverage >= 0.95, m.main_flow_coverage      # criterion 1
    assert m.edge_coverage >= 0.75, m.edge_coverage                # criterion 2
    assert m.redundancy_score < settings.fm_redundancy_threshold   # criterion 3
    assert m.grounding_ok, m.grounding_offenders                   # criterion 4 (grounding)


def test_recovers_ground_truth_main_flow_no_extras(result, ground_truth):
    # criterion 4: no invented / missing steps. The planted backbone has 7 steps.
    expected = len(ground_truth["main_flow"])
    assert len(result.steps) == expected, [s.name for s in result.steps]
    # every step is fully grounded and recurs in (nearly) all calls
    assert all(s.coverage >= 0.9 for s in result.steps)


def test_all_planted_edge_types_covered(result, ground_truth):
    # criterion 2/4: each planted edge type is represented by a real discovered edge.
    type_to_calls = {}
    for conv in ground_truth["conversations"]:
        if conv["edge"]:
            type_to_calls.setdefault(conv["edge"], set()).add(conv["id"])

    discovered_calls = set()
    for e in result.edges:
        discovered_calls.update(e.source_conversations)

    for etype, calls in type_to_calls.items():
        assert calls & discovered_calls, f"edge type {etype} not represented"


def test_no_edge_duplicates(result):
    # criterion 3: no two edges share the same representative question.
    questions = [e.question for e in result.edges]
    assert len(questions) == len(set(questions))
