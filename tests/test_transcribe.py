"""Audio ingestion path, exercised via the committed transcript cache (no network)."""
from pathlib import Path

import pytest

from flowminer.ingest import load_conversation

ROOT = Path(__file__).resolve().parent.parent
AUDIO = ROOT / "data" / "sample_audio" / "call_01.mp3"


@pytest.mark.skipif(not AUDIO.exists(), reason="demo audio not generated")
def test_audio_loads_diarized_turns_from_cache():
    conv = load_conversation(AUDIO)
    assert conv.source_file.endswith(".mp3")
    assert len(conv.turns) >= 5
    # diarization produced both roles
    speakers = {t.speaker for t in conv.turns}
    assert speakers == {"agent", "customer"}
    # first turn is the agent greeting
    assert conv.turns[0].speaker == "agent"
