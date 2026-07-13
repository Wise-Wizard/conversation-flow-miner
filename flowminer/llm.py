"""Bounded LLM assist: name intent clusters from their real member utterances.

The LLM never authors flow content — it only assigns a short human-readable name
to a cluster of *real* turns. That keeps the pipeline extractive (criterion #4).

One batched call names every cluster at once to conserve free-tier quota. A
deterministic keyword-based fallback runs if Gemini is unavailable, so labeling
always succeeds.
"""
from __future__ import annotations

import json
import re

from flowminer.config import settings

_CACHE_INSTALLED = False


def install_llm_cache() -> None:
    global _CACHE_INSTALLED
    if _CACHE_INSTALLED:
        return
    try:
        from langchain_community.cache import SQLiteCache
        from langchain_core.globals import set_llm_cache

        settings.ensure_dirs()
        set_llm_cache(SQLiteCache(database_path=str(settings.llm_cache_path)))
        _CACHE_INSTALLED = True
    except Exception:
        pass


def _get_chat(model: str):
    """Gemini chat with automatic fallback to the second key on quota errors."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    primary = ChatGoogleGenerativeAI(
        model=model, google_api_key=settings.google_api_key, temperature=0.0
    )
    if not settings.google_api_key_fallback:
        return primary
    fallback = ChatGoogleGenerativeAI(
        model=model, google_api_key=settings.google_api_key_fallback, temperature=0.0
    )
    try:
        return primary.with_fallbacks([fallback])
    except Exception:
        return primary


_STOP = set(
    "the a an and or but so is are was were be been being to of in on at for with "
    "you your i me my we our it this that these those have has had do does did will "
    "would can could should please thank thanks hello hi yes no okay ok just now "
    "about from as if then there here what when how can't cant not so let let's am "
    "they them he she his her got get getting im i'm going go".split()
)


def _keyword_label(examples: list[str]) -> str:
    """Deterministic fallback label: most salient shared words in the cluster."""
    counts: dict[str, int] = {}
    for ex in examples:
        seen = set()
        for w in re.findall(r"[a-zA-Z']+", ex.lower()):
            if len(w) < 3 or w in _STOP or w in seen:
                continue
            seen.add(w)
            counts[w] = counts.get(w, 0) + 1
    if not counts:
        return "Misc"
    top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:2]
    return " / ".join(w.capitalize() for w, _ in top)


def _gemini_label_clusters(clusters: dict[int, list[str]]) -> dict[int, str] | None:
    if not settings.has_gemini:
        return None
    install_llm_cache()
    blocks = []
    for cid, exs in clusters.items():
        sample = "\n".join(f"    - {e}" for e in exs[:5])
        blocks.append(f"Cluster {cid}:\n{sample}")
    prompt = (
        "You are labeling clusters of utterances from customer-support phone calls. "
        "For each cluster below, give a SHORT (2-4 word) label naming the conversational "
        "step or topic the utterances share. Do not invent topics; base the label only on "
        "the utterances shown.\n\n"
        + "\n\n".join(blocks)
        + '\n\nReturn ONLY a JSON object mapping the cluster number (as a string) to its '
          'label, e.g. {"0": "Greeting", "1": "Verify account"}.'
    )
    try:
        chat = _get_chat(settings.fm_smart_model)
        resp = chat.invoke(prompt)
        content = resp.content if hasattr(resp, "content") else str(resp)
        m = re.search(r"\{.*\}", content, re.DOTALL)
        if not m:
            return None
        raw = json.loads(m.group(0))
        return {int(k): str(v).strip() for k, v in raw.items()}
    except Exception:
        return None


def label_clusters(clusters: dict[int, list[str]]) -> tuple[dict[int, str], bool]:
    """Name each cluster. Returns (labels, used_gemini).

    `clusters` maps cluster_id -> representative member texts.
    """
    if not clusters:
        return {}, False
    labels = _gemini_label_clusters(clusters)
    if labels is not None:
        # backfill any cluster the model skipped
        for cid, exs in clusters.items():
            labels.setdefault(cid, _keyword_label(exs))
        return labels, True
    return {cid: _keyword_label(exs) for cid, exs in clusters.items()}, False
