"""Offline-path tests: force Gemini off and assert deterministic behavior."""
import numpy as np

from flowminer.embeddings import embed_texts
from flowminer.llm import _keyword_label, label_clusters


def test_embed_offline_shapes_and_similarity():
    texts = [
        "my internet is down",
        "my broadband has stopped working",
        "I want to cancel my contract",
    ]
    mat, used = embed_texts(texts, allow_gemini=False)
    assert used is False
    assert mat.shape[0] == 3
    # rows are normalized
    norms = np.linalg.norm(mat, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)
    # the two connectivity utterances are more similar than either is to cancel
    sim_related = float(mat[0] @ mat[1])
    sim_unrelated = float(mat[0] @ mat[2])
    assert sim_related >= sim_unrelated


def test_embed_deterministic():
    texts = ["reboot the router", "restart your hub", "hello there"]
    a, _ = embed_texts(texts, allow_gemini=False)
    b, _ = embed_texts(texts, allow_gemini=False)
    assert np.allclose(a, b)


def test_keyword_label_picks_shared_terms():
    examples = [
        "I want to cancel my broadband contract",
        "please cancel my service",
        "I'd like to cancel the contract",
    ]
    label = _keyword_label(examples)
    assert "cancel" in label.lower()


def test_label_clusters_offline_fallback(monkeypatch):
    import flowminer.llm as llm
    monkeypatch.setattr(llm.settings, "google_api_key", "", raising=False)
    clusters = {
        0: ["thank you for calling support", "thanks for calling, how can I help"],
        1: ["I want to cancel", "please cancel my contract"],
    }
    labels, used = label_clusters(clusters)
    assert used is False
    assert set(labels.keys()) == {0, 1}
    assert "cancel" in labels[1].lower()
