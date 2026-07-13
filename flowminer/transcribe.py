"""Audio -> diarized turns via Gemini multimodal, with an on-disk transcript cache.

The first time an audio file is seen it is uploaded to Gemini and transcribed into
{speaker, text} turns; the result is cached under data/cache/transcripts/<hash>.json.
Subsequent runs (including the live demo) read the cache and never re-transcribe —
so audio support is real but costs no quota at demo time.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from flowminer.config import settings
from flowminer.ingest import normalize_speaker
from flowminer.models import Turn

_PROMPT = (
    "This is a recording of a customer-support phone call. Transcribe it verbatim and "
    "diarize it by role. Return ONLY a JSON array of objects with keys 'speaker' and "
    "'text', where 'speaker' is exactly 'agent' (the support representative) or "
    "'customer' (the caller), in chronological order. Do not summarize or invent content."
)


def _file_hash(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()[:16]


def _cache_path(path: Path) -> Path:
    return settings.transcript_cache_dir / f"{path.stem}_{_file_hash(path)}.json"


def _turns_from_payload(payload) -> list[Turn]:
    turns = []
    idx = 0
    for item in payload:
        sp = item.get("speaker", "")
        tx = (item.get("text") or "").strip()
        if not tx:
            continue
        turns.append(Turn(speaker=normalize_speaker(sp), text=tx, idx=idx))
        idx += 1
    return turns


def transcribe_audio(path: str | Path) -> list[Turn]:
    path = Path(path)
    settings.ensure_dirs()
    cache = _cache_path(path)
    if cache.exists():
        return _turns_from_payload(json.loads(cache.read_text()))

    if not settings.has_gemini:
        raise RuntimeError(
            f"Cannot transcribe {path.name}: no cached transcript and no Gemini key set."
        )

    import google.generativeai as genai

    keys = [k for k in (settings.google_api_key, settings.google_api_key_fallback) if k]
    last_err = None
    # A few attempts over both keys with exponential backoff, so a batch of 10-20
    # files survives the free-tier per-minute rate limit instead of failing.
    for attempt in range(4):
        for key in keys:
            try:
                genai.configure(api_key=key)
                model = genai.GenerativeModel(settings.fm_smart_model)
                uploaded = genai.upload_file(str(path))
                resp = model.generate_content([_PROMPT, uploaded])
                text = resp.text
                start, end = text.find("["), text.rfind("]")
                payload = json.loads(text[start:end + 1])
                cache.write_text(json.dumps(payload, indent=2))
                return _turns_from_payload(payload)
            except Exception as e:
                last_err = e
                msg = str(e).lower()
                rate_limited = "429" in msg or "quota" in msg or "rate" in msg
                if not rate_limited:
                    break  # a non-quota error won't be fixed by waiting; try next key
        else:
            # both keys rate-limited -> back off and retry
            time.sleep(2 ** attempt * 5)
            continue
        # broke out on a hard error with the current key set; try backoff once more
        time.sleep(2 ** attempt)
    raise RuntimeError(f"Transcription failed for {path.name}: {last_err}")
