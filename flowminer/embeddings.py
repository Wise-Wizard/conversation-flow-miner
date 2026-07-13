"""Turn embeddings with an on-disk cache and a deterministic offline fallback.

Primary path: Gemini embeddings (`models/gemini-embedding-001`). Higher free-tier
quota than chat, and results are cached by text hash so re-runs cost nothing.

Fallback path: a TF-IDF vectorizer fit on the corpus. Fully offline, deterministic,
and good enough to cluster same-intent utterances (they share vocabulary). This is
what makes the whole pipeline runnable — and testable — with no network.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

from flowminer.config import settings

_EMBED_BATCH = 50


def _row_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


def _offline_embed(texts: list[str]) -> np.ndarray:
    from sklearn.feature_extraction.text import TfidfVectorizer

    vec = TfidfVectorizer(
        ngram_range=(1, 2), min_df=1, sublinear_tf=True, stop_words="english"
    )
    mat = vec.fit_transform(texts).toarray().astype(np.float32)
    return _row_normalize(mat)


def _cache_key(model: str, text: str) -> str:
    return hashlib.sha256(f"{model}::{text}".encode()).hexdigest()


def _load_cache() -> dict:
    p = settings.embed_cache_path
    if p.exists():
        try:
            return json.loads(p.read_text())
        except Exception:
            return {}
    return {}


def _save_cache(cache: dict) -> None:
    settings.ensure_dirs()
    settings.embed_cache_path.write_text(json.dumps(cache))


def _gemini_embed(texts: list[str]) -> np.ndarray | None:
    """Return an (n, d) array from Gemini, or None if all keys fail."""
    try:
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
    except Exception:
        return None

    keys = [k for k in (settings.google_api_key, settings.google_api_key_fallback) if k]
    if not keys:
        return None

    model = settings.fm_embed_model
    cache = _load_cache()
    vectors: dict[int, list[float]] = {}
    missing = [(i, t) for i, t in enumerate(texts) if _cache_key(model, t) not in cache]

    # serve cached
    for i, t in enumerate(texts):
        ck = _cache_key(model, t)
        if ck in cache:
            vectors[i] = cache[ck]

    # fetch missing in batches, trying each key on failure
    for start in range(0, len(missing), _EMBED_BATCH):
        batch = missing[start:start + _EMBED_BATCH]
        batch_texts = [t for _, t in batch]
        got = None
        for key in keys:
            try:
                emb = GoogleGenerativeAIEmbeddings(model=model, google_api_key=key)
                got = emb.embed_documents(batch_texts)
                break
            except Exception:
                continue
        if got is None:
            return None  # give up -> caller uses offline path
        for (i, t), v in zip(batch, got):
            vectors[i] = v
            cache[_cache_key(model, t)] = v

    _save_cache(cache)
    mat = np.array([vectors[i] for i in range(len(texts))], dtype=np.float32)
    return _row_normalize(mat)


def embed_texts(texts: list[str], allow_gemini: bool = True) -> tuple[np.ndarray, bool]:
    """Embed `texts`.

    Returns (matrix, used_gemini). Falls back to offline TF-IDF if Gemini is
    disabled, keyless, or errors. `matrix` rows are L2-normalized so a dot
    product is cosine similarity.
    """
    if not texts:
        return np.zeros((0, 1), dtype=np.float32), False
    if allow_gemini and settings.has_gemini:
        mat = _gemini_embed(texts)
        if mat is not None:
            return mat, True
    return _offline_embed(texts), False
