"""End-to-end validation of the VOICE pipeline on the committed audio-sample result.

Proves the brief's core flow — "user uploads voice files" — meets the success
criteria after real Gemini transcription (not just clean text). Runs against the
committed analysis_audio.json so it needs no network.
"""
import json
from pathlib import Path

import pytest

from flowminer.models import AnalysisResult

ROOT = Path(__file__).resolve().parent.parent
AUDIO_ANALYSIS = ROOT / "data" / "analysis_audio.json"


@pytest.fixture(scope="module")
def result():
    if not AUDIO_ANALYSIS.exists():
        pytest.skip("audio analysis not precomputed (run scripts.build_audio_sample + precompute)")
    return AnalysisResult.model_validate_json(AUDIO_ANALYSIS.read_text())


def test_derived_from_voice_files(result):
    # every source conversation was a transcribed audio file
    assert result.audio_count >= 10
    assert result.text_count == 0


def test_voice_sample_meets_success_criteria(result):
    m = result.metrics
    assert m.main_flow_coverage >= 0.95, m.main_flow_coverage
    assert m.edge_coverage >= 0.75, m.edge_coverage
    assert m.grounding_ok, m.grounding_offenders
    assert m.redundancy_score < 0.6


def test_voice_sample_has_flow_and_edges(result):
    # the transcribed flow still recovers the backbone and multiple edge types
    assert len(result.steps) >= 5
    assert len(result.edges) >= 3
    # verbatims are drawn from the transcribed turns (extractive, grounded)
    assert result.metrics.grounding_ok
