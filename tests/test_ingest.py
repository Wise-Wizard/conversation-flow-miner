import json

import pytest

from flowminer.ingest import (
    load_conversation,
    load_directory,
    normalize_speaker,
    parse_text,
)


def test_normalize_speaker_aliases():
    assert normalize_speaker("Agent") == "agent"
    assert normalize_speaker("Rep") == "agent"
    assert normalize_speaker("Support ") == "agent"
    assert normalize_speaker("Customer") == "customer"
    assert normalize_speaker("Caller") == "customer"
    assert normalize_speaker("Agent (Ravi)") == "agent"


def test_normalize_speaker_unknown_raises():
    with pytest.raises(ValueError):
        normalize_speaker("Robot")


def test_parse_text_skips_blank_and_headerless():
    content = "Agent: hi\n\nrandom line without colon\nCustomer: hello\n"
    pairs = parse_text(content)
    assert pairs == [("Agent", " hi"), ("Customer", " hello")]


def test_load_text_conversation(tmp_path):
    f = tmp_path / "c1.txt"
    f.write_text("Rep: How can I help?\nCaller: My net is down.\n")
    conv = load_conversation(f)
    assert conv.id == "c1"
    assert [t.speaker for t in conv.turns] == ["agent", "customer"]
    assert conv.turns[0].text == "How can I help?"
    assert conv.turns[1].idx == 1


def test_load_json_conversation(tmp_path):
    f = tmp_path / "c2.json"
    f.write_text(json.dumps([
        {"speaker": "agent", "text": "Hello"},
        {"speaker": "customer", "text": "Hi"},
    ]))
    conv = load_conversation(f)
    assert len(conv.turns) == 2
    assert conv.turns[0].speaker == "agent"


def test_load_directory_multi_format(tmp_path):
    (tmp_path / "a.txt").write_text("Agent: one\nCustomer: two\n")
    (tmp_path / "b.json").write_text(json.dumps(
        [{"speaker": "agent", "text": "x"}, {"speaker": "customer", "text": "y"}]))
    convs = load_directory(tmp_path)
    assert len(convs) == 2
    assert {c.id for c in convs} == {"a", "b"}
