"""Generate real audio files to exercise the voice-ingestion path end to end.

Renders a few sample dialogues to MP3 with gTTS (no speaker labels spoken), then
transcribes them ONCE via Gemini so the diarized transcript is cached and
committed. Dragging these files into the UI later hits the cache — proving audio
support works with zero live quota.

Also assembles data/demo_upload/: a mixed audio+text set the user can drag in to
demo the full pipeline on "voice files".
"""
from __future__ import annotations

import shutil
from pathlib import Path

from gtts import gTTS

from flowminer.config import settings
from flowminer.ingest import load_conversation, parse_text

ROOT = Path(__file__).resolve().parent.parent
CONV_DIR = settings.conversations_dir
# Persistent source audio, kept OUT of the sample conversations dir so it never
# contaminates the 28-call text sample that /api/sample analyzes.
AUDIO_DIR = ROOT / "data" / "audio_src"
DEMO_DIR = ROOT / "data" / "demo_upload"

# Which sample calls to voice (mix of happy-path + edge-bearing).
AUDIO_SOURCES = ["call_01", "call_07", "call_20"]
# Text calls to include in the mixed demo-upload set (enough for flow mining;
# a larger text majority keeps coverage high despite audio-transcription noise).
TEXT_SOURCES = ["call_02", "call_03", "call_04", "call_06", "call_08", "call_09",
                "call_10", "call_11", "call_13", "call_14", "call_16", "call_17",
                "call_18", "call_19", "call_21", "call_22", "call_23", "call_25",
                "call_26", "call_27", "call_28"]


def narration_from_txt(path: Path) -> str:
    pairs = parse_text(path.read_text())
    # Drop speaker labels; Gemini diarizes by role from content.
    return "  ".join(text.strip() for _, text in pairs)


def main():
    settings.ensure_dirs()
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    if DEMO_DIR.exists():
        shutil.rmtree(DEMO_DIR)
    DEMO_DIR.mkdir(parents=True, exist_ok=True)

    print("Rendering audio with gTTS (skips files that already exist)...")
    for name in AUDIO_SOURCES:
        mp3 = AUDIO_DIR / f"{name}.mp3"
        # Idempotent: don't re-render (changes bytes -> new hash -> re-transcribe
        # -> wasted quota + stale committed transcript).
        if not mp3.exists():
            narration = narration_from_txt(CONV_DIR / f"{name}.txt")
            gTTS(narration, lang="en", tld="co.uk").save(str(mp3))
            print(f"  wrote {mp3.relative_to(ROOT)} ({mp3.stat().st_size} bytes)")
        else:
            print(f"  reuse {mp3.relative_to(ROOT)}")
        shutil.copy(mp3, DEMO_DIR / f"{name}.mp3")

    print("\nTranscribing audio via Gemini (cached after first run)...")
    for name in AUDIO_SOURCES:
        conv = load_conversation(AUDIO_DIR / f"{name}.mp3")
        print(f"  {name}.mp3 -> {len(conv.turns)} diarized turns; "
              f"first: [{conv.turns[0].speaker}] {conv.turns[0].text[:50]!r}")

    print("\nAssembling data/demo_upload/ (mixed audio + text)...")
    for name in TEXT_SOURCES:
        for ext in (".txt", ".json"):
            src = CONV_DIR / f"{name}{ext}"
            if src.exists():
                shutil.copy(src, DEMO_DIR / src.name)
                break
    n = len(list(DEMO_DIR.iterdir()))
    print(f"  demo_upload has {n} files "
          f"({len(AUDIO_SOURCES)} audio + {n - len(AUDIO_SOURCES)} text)")


if __name__ == "__main__":
    main()
