"""Load conversation files of various formats into the canonical `Conversation`.

Auto-detects by file extension:
  .txt / .log  -> "Speaker: text" lines
  .json        -> list of {"speaker","text"} (or {"role","content"})
  .csv         -> speaker,text columns
  .wav/.mp3/... -> Gemini multimodal transcription (see flowminer.transcribe)

Speaker labels are normalized to exactly {"agent","customer"} so downstream
stages never see raw aliases like "Rep" or "Caller".
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from flowminer.models import Conversation, Turn

AUDIO_SUFFIXES = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".aac"}

_AGENT_ALIASES = {
    "agent", "rep", "representative", "support", "cs", "csr", "advisor",
    "operator", "assistant", "help", "helpdesk", "service",
}
_CUSTOMER_ALIASES = {
    "customer", "caller", "cust", "client", "user", "member", "subscriber",
}


def normalize_speaker(raw: str) -> str:
    """Map a raw speaker label to 'agent' or 'customer'.

    Unknown labels raise ValueError with a clear message rather than guessing —
    silently mislabeling a speaker would corrupt the whole flow.
    """
    key = raw.strip().lower().rstrip(":").strip()
    # strip a trailing name in parentheses e.g. "Agent (Ravi)"
    key = key.split("(")[0].strip()
    if key in _AGENT_ALIASES:
        return "agent"
    if key in _CUSTOMER_ALIASES:
        return "customer"
    raise ValueError(
        f"Unknown speaker label {raw!r}. Expected one of "
        f"agent/rep/support or customer/caller."
    )


def _turns_from_pairs(pairs) -> list[Turn]:
    return [
        Turn(speaker=normalize_speaker(sp), text=str(tx).strip(), idx=i)
        for i, (sp, tx) in enumerate(pairs)
        if str(tx).strip()
    ]


def parse_text(content: str) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for line in content.splitlines():
        line = line.strip()
        if not line or ":" not in line:
            continue
        speaker, text = line.split(":", 1)
        pairs.append((speaker, text))
    return pairs


def parse_json(content: str) -> list[tuple[str, str]]:
    data = json.loads(content)
    if isinstance(data, dict) and "turns" in data:
        data = data["turns"]
    pairs = []
    for item in data:
        sp = item.get("speaker") or item.get("role") or item.get("who")
        tx = item.get("text") or item.get("content") or item.get("utterance")
        pairs.append((sp, tx))
    return pairs


def parse_csv(content: str) -> list[tuple[str, str]]:
    reader = csv.DictReader(content.splitlines())
    pairs = []
    for row in reader:
        low = {k.lower(): v for k, v in row.items()}
        sp = low.get("speaker") or low.get("role") or low.get("who")
        tx = low.get("text") or low.get("content") or low.get("utterance")
        pairs.append((sp, tx))
    return pairs


def load_conversation(path: str | Path) -> Conversation:
    path = Path(path)
    suffix = path.suffix.lower()
    cid = path.stem

    if suffix in AUDIO_SUFFIXES:
        # Imported lazily so text-only runs don't require the Gemini stack.
        from flowminer.transcribe import transcribe_audio
        turns = transcribe_audio(path)
        return Conversation(id=cid, source_file=path.name, turns=turns)

    content = path.read_text(encoding="utf-8")
    if suffix == ".json":
        pairs = parse_json(content)
    elif suffix == ".csv":
        pairs = parse_csv(content)
    else:  # .txt, .log, anything line-based
        pairs = parse_text(content)

    turns = _turns_from_pairs(pairs)
    if not turns:
        raise ValueError(f"No turns parsed from {path.name}")
    return Conversation(id=cid, source_file=path.name, turns=turns)


def load_directory(dir_path: str | Path) -> list[Conversation]:
    dir_path = Path(dir_path)
    convs = []
    for p in sorted(dir_path.rglob("*")):
        if p.is_file() and (p.suffix.lower() in AUDIO_SUFFIXES
                            or p.suffix.lower() in {".txt", ".log", ".json", ".csv"}):
            convs.append(load_conversation(p))
    return convs
