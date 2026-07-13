"""Build the primary VOICE sample: render the ISP calls to real MP3 audio.

This is the dataset the brief centers on — "user uploads voice files". We render
the synthetic ISP calls to speech (gTTS), then transcribe + diarize each through
Gemini exactly as a real upload would be. Transcripts are cached and committed, so
/api/sample-audio and the "Load voice sample" button replay them instantly with
zero live quota, while a fresh upload still transcribes for real.

Robust to free-tier limits: a call whose transcription can't complete is dropped
from the audio set (its MP3 removed) rather than breaking the whole sample.
"""
from __future__ import annotations

import time
from pathlib import Path

from gtts import gTTS

from flowminer.config import settings
from flowminer.ingest import load_conversation

ROOT = Path(__file__).resolve().parent.parent
CONV_DIR = settings.conversations_dir
SAMPLE_AUDIO_DIR = ROOT / "data" / "sample_audio"


def source_path(stem: str) -> Path:
    for ext in (".txt", ".json"):
        p = CONV_DIR / f"{stem}{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(stem)


def narration(stem: str) -> str:
    conv = load_conversation(source_path(stem))
    return "  ".join(t.text.strip() for t in conv.turns)


def call_stems() -> list[str]:
    stems = set()
    for p in CONV_DIR.iterdir():
        if p.suffix in (".txt", ".json"):
            stems.add(p.stem)
    return sorted(stems)


def main():
    SAMPLE_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    settings.ensure_dirs()
    stems = call_stems()

    print(f"Rendering {len(stems)} calls to MP3 (skips existing)...")
    for stem in stems:
        mp3 = SAMPLE_AUDIO_DIR / f"{stem}.mp3"
        if mp3.exists():
            continue
        gTTS(narration(stem), lang="en", tld="co.uk").save(str(mp3))
        print(f"  wrote {mp3.name} ({mp3.stat().st_size // 1024} KB)")
        time.sleep(1)

    print("\nTranscribing via Gemini (cached after first run)...")
    ok, dropped = 0, []
    for i, stem in enumerate(stems):
        mp3 = SAMPLE_AUDIO_DIR / f"{stem}.mp3"
        try:
            conv = load_conversation(mp3)
            roles = sorted({t.speaker for t in conv.turns})
            print(f"  [{i+1:2}/{len(stems)}] {stem}: {len(conv.turns)} turns, roles={roles}")
            ok += 1
        except Exception as e:
            print(f"  [{i+1:2}/{len(stems)}] {stem}: FAILED ({str(e)[:60]}); dropping from set")
            mp3.unlink(missing_ok=True)
            dropped.append(stem)
        time.sleep(1)

    print(f"\nDone. {ok} voice files transcribed in {SAMPLE_AUDIO_DIR.relative_to(ROOT)}")
    if dropped:
        print(f"Dropped (quota/errors): {dropped}")


if __name__ == "__main__":
    main()
