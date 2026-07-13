"""Run the full analysis over the bundled dataset once and cache the result.

The API serves this cached AnalysisResult for the "sample dataset" button, so the
live demo renders instantly and never spends Gemini quota. Uses Gemini when a key
is set (for nice labels + best clustering); otherwise the offline fallback.
"""
from __future__ import annotations

import json

from flowminer.config import settings
from flowminer.ingest import load_directory
from flowminer.pipeline import analyze


def main():
    settings.ensure_dirs()
    convs = load_directory(settings.conversations_dir)
    print(f"Loaded {len(convs)} conversations "
          f"({sum(len(c.turns) for c in convs)} turns). Analyzing...")
    result = analyze(convs, allow_gemini=True)

    settings.analysis_cache_path.write_text(result.model_dump_json(indent=2))
    m = result.metrics
    print(f"\nCached -> {settings.analysis_cache_path}")
    print(f"  used_gemini            : {m.used_gemini}")
    print(f"  main-flow steps        : {len(result.steps)}")
    print(f"  edge cases             : {len(result.edges)}")
    print(f"  main_flow_coverage     : {m.main_flow_coverage:.1%}  (target >95%)")
    print(f"  main_flow_turn_coverage: {m.main_flow_turn_coverage:.1%}")
    print(f"  edge_coverage          : {m.edge_coverage:.1%}  (target >75%)")
    print(f"  redundancy_score       : {m.redundancy_score:.3f}  (lower better)")
    print(f"  grounding_ok           : {m.grounding_ok}")
    print("\nMain flow:")
    for s in result.steps:
        print(f"  {s.order + 1}. {s.name}  ({s.coverage:.0%} of calls)")
    print("\nEdge cases:")
    for e in result.edges:
        print(f"  - {e.name}  (x{e.frequency})")


if __name__ == "__main__":
    main()
