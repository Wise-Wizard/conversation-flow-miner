"""Cluster exchange embeddings into intents.

Cluster count is chosen automatically by silhouette score over a range, so the
same code adapts to both dense Gemini embeddings and sparse offline TF-IDF
vectors without a brittle hand-tuned distance threshold. Near-duplicate clusters
are then merged by centroid similarity — this is the mechanism behind the
"no redundancy" success criterion.
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score


def choose_k(embeddings: np.ndarray, k_min: int = 6, k_max: int = 18) -> int:
    n = embeddings.shape[0]
    k_max = min(k_max, n - 1)
    if n <= 2 or k_max < 2:
        return max(1, min(n, 1))
    k_min = max(2, min(k_min, k_max))
    best_k, best_score = k_min, -1.0
    for k in range(k_min, k_max + 1):
        labels = AgglomerativeClustering(
            n_clusters=k, metric="cosine", linkage="average"
        ).fit_predict(embeddings)
        if len(set(labels)) < 2:
            continue
        score = silhouette_score(embeddings, labels, metric="cosine")
        if score > best_score:
            best_k, best_score = k, score
    return best_k


def _merge_similar(labels: np.ndarray, embeddings: np.ndarray,
                   threshold: float) -> np.ndarray:
    """Merge clusters whose centroids exceed `threshold` cosine similarity."""
    unique = sorted(set(labels.tolist()))
    centroids = {}
    for c in unique:
        v = embeddings[labels == c].mean(axis=0)
        n = np.linalg.norm(v)
        centroids[c] = v / n if n else v

    parent = {c: c for c in unique}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, a in enumerate(unique):
        for b in unique[i + 1:]:
            if float(centroids[a] @ centroids[b]) >= threshold:
                parent[find(b)] = find(a)

    remap, nxt = {}, 0
    new = np.empty_like(labels)
    for idx, c in enumerate(labels):
        root = find(int(c))
        if root not in remap:
            remap[root] = nxt
            nxt += 1
        new[idx] = remap[root]
    return new


def cluster_embeddings(embeddings: np.ndarray, dedup_similarity: float = 0.9,
                       k_min: int = 6, k_max: int = 18) -> np.ndarray:
    """Return an integer cluster label per row of `embeddings`."""
    n = embeddings.shape[0]
    if n == 0:
        return np.zeros(0, dtype=int)
    if n == 1:
        return np.zeros(1, dtype=int)
    k = choose_k(embeddings, k_min, k_max)
    labels = AgglomerativeClustering(
        n_clusters=k, metric="cosine", linkage="average"
    ).fit_predict(embeddings)
    labels = _merge_similar(labels, embeddings, dedup_similarity)
    return labels


def canonicalize_clusters(
    labels: np.ndarray,
    embeddings: np.ndarray,
    conversation_ids: list[str],
    same_move_sim: float,
    overlap_max: float = 0.2,
) -> np.ndarray:
    """Fold paraphrase-splits of a single conversational move back together.

    A once-per-call move (e.g. "describe the fault") can split into several tight
    clusters when its wording varies a lot. Such splits are (a) highly similar and
    (b) *mutually exclusive* across calls — the same call almost never contains two
    of them. We merge cluster pairs meeting both conditions. Distinct moves that
    co-occur every call (greeting vs verify) are never merged because their call
    sets overlap heavily; genuinely different rare edges stay apart because their
    similarity is below `same_move_sim`.
    """
    unique = sorted(set(labels.tolist()))
    if len(unique) < 2:
        return labels

    centroids, conv_sets = {}, {}
    for c in unique:
        idx = [i for i, l in enumerate(labels) if l == c]
        v = embeddings[idx].mean(axis=0)
        n = np.linalg.norm(v)
        centroids[c] = v / n if n else v
        conv_sets[c] = {conversation_ids[i] for i in idx}

    parent = {c: c for c in unique}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    # Merge highest-similarity qualifying pairs first for stable results.
    pairs = []
    for i, a in enumerate(unique):
        for b in unique[i + 1:]:
            sim = float(centroids[a] @ centroids[b])
            inter = len(conv_sets[a] & conv_sets[b])
            overlap = inter / min(len(conv_sets[a]), len(conv_sets[b]))
            if sim >= same_move_sim and overlap < overlap_max:
                pairs.append((sim, a, b))
    for _, a, b in sorted(pairs, reverse=True):
        parent[find(b)] = find(a)

    remap, nxt = {}, 0
    new = np.empty_like(labels)
    for idx, c in enumerate(labels):
        root = find(int(c))
        if root not in remap:
            remap[root] = nxt
            nxt += 1
        new[idx] = remap[root]
    return new


def representative_index(member_indices: list[int], embeddings: np.ndarray) -> int:
    """Global index of the member nearest its cluster centroid.

    Tie-broken by lowest member index for determinism. The returned exchange is a
    *real* one → representatives are always extractive.
    """
    if not member_indices:
        raise ValueError("empty cluster")
    sub = embeddings[member_indices]
    centroid = sub.mean(axis=0)
    n = np.linalg.norm(centroid)
    centroid = centroid / n if n else centroid
    sims = sub @ centroid
    best = int(np.argmax(sims))
    # argmax already returns the first max on ties (lowest local index)
    return member_indices[best]
