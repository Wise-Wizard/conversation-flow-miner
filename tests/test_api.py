from fastapi.testclient import TestClient

from flowminer.api import app
from flowminer.models import AnalysisResult

client = TestClient(app)


def test_healthz():
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_sample_returns_valid_analysis():
    r = client.get("/api/sample")
    assert r.status_code == 200
    result = AnalysisResult.model_validate(r.json())
    assert len(result.steps) >= 5
    assert len(result.edges) >= 3
    assert result.metrics.main_flow_coverage >= 0.95
    assert result.metrics.grounding_ok is True


def test_analyze_uploaded_text_offline(tmp_path):
    # a tiny 2-call upload through the live endpoint (offline embeddings kick in
    # only if no key; with a key it uses Gemini — either way returns a result)
    files = []
    for i in range(3):
        p = tmp_path / f"c{i}.txt"
        p.write_text(
            "Agent: Thanks for calling, how can I help?\n"
            "Customer: My internet is down.\n"
            "Agent: Let me run a line test.\n"
            "Customer: Okay.\n"
            "Agent: Please reboot your router.\n"
            "Customer: Done, it works now. Bye.\n"
        )
        files.append(("files", (p.name, p.read_bytes(), "text/plain")))
    r = client.post("/api/analyze", files=files, data={"use_gemini": "false"})
    assert r.status_code == 200, r.text
    result = AnalysisResult.model_validate(r.json())
    assert result.metrics.conversation_count == 3
    assert len(result.steps) >= 1
