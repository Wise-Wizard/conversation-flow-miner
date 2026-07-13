"""Run the full analysis over the bundled datasets once and cache the results.

The API serves these cached AnalysisResults so the live demo renders instantly and
never spends Gemini quota:
  - data/analysis.json        text sample (28 calls)   -> /api/sample
  - data/analysis_audio.json  voice sample (16 calls)  -> /api/sample-audio
"""
from __future__ import annotations

from pathlib import Path

from flowminer.config import settings
from flowminer.ingest import load_directory
from flowminer.pipeline import analyze

ROOT = Path(__file__).resolve().parent.parent


def _run(source_dir: Path, out_path: Path, title: str) -> None:
    convs = load_directory(source_dir)
    if not convs:
        print(f"[skip] {title}: no files in {source_dir}")
        return
    print(f"\n=== {title}: {len(convs)} conversations "
          f"({sum(len(c.turns) for c in convs)} turns) ===")
    result = analyze(convs, allow_gemini=True)
    out_path.write_text(result.model_dump_json(indent=2))
    m = result.metrics
    print(f"  cached -> {out_path.relative_to(ROOT)}")
    print(f"  used_gemini={m.used_gemini}  steps={len(result.steps)}  edges={len(result.edges)}")
    print(f"  main_flow_coverage={m.main_flow_coverage:.1%} (>95%)  "
          f"edge_coverage={m.edge_coverage:.1%} (>75%)")
    print(f"  redundancy={m.redundancy_score:.3f}  grounding_ok={m.grounding_ok}")
    print("  main flow: " + " -> ".join(s.name for s in result.steps))
    print("  edges: " + ", ".join(f"{e.name}(x{e.frequency})" for e in result.edges))


def main():
    settings.ensure_dirs()
    _run(settings.conversations_dir, settings.analysis_cache_path, "TEXT sample")
    audio_dir = ROOT / "data" / "sample_audio"
    _run(audio_dir, ROOT / "data" / "analysis_audio.json", "VOICE sample (transcribed)")


if __name__ == "__main__":
    main()
