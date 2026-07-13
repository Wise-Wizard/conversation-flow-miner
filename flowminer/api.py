"""FastAPI backend: serves the SPA and the analysis API.

- GET  /healthz        liveness
- GET  /api/sample     precomputed analysis of the bundled dataset (zero quota)
- POST /api/analyze    analyze uploaded files (audio or text) live
- GET  /               single-page app (static)
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from flowminer.config import settings

app = FastAPI(title="Conversation Flow Miner", version="0.1.0")

_STATIC_DIR = Path(__file__).resolve().parent / "static"


@app.get("/healthz")
def healthz():
    return {"status": "ok", "has_gemini": settings.has_gemini}


@app.get("/api/sample")
def api_sample():
    """Return the committed, precomputed analysis of the bundled dataset."""
    path = settings.analysis_cache_path
    if path.exists():
        return JSONResponse(json.loads(path.read_text()))
    # Fallback: compute on the fly from the sample dir (offline, deterministic).
    from flowminer.ingest import load_directory
    from flowminer.pipeline import analyze
    convs = load_directory(settings.conversations_dir)
    if not convs:
        raise HTTPException(404, "No sample dataset found. Run scripts.generate_dataset.")
    return JSONResponse(json.loads(analyze(convs, allow_gemini=False).model_dump_json()))


@app.post("/api/analyze")
async def api_analyze(
    files: list[UploadFile] = File(...),
    use_gemini: bool = Form(True),
):
    """Analyze uploaded conversation files. Auto-detects audio vs text."""
    from flowminer.pipeline import analyze_paths

    if not files:
        raise HTTPException(400, "No files uploaded.")

    with tempfile.TemporaryDirectory() as td:
        paths = []
        for f in files:
            dest = Path(td) / Path(f.filename or "upload").name
            dest.write_bytes(await f.read())
            paths.append(dest)
        try:
            result = analyze_paths(paths, allow_gemini=use_gemini)
        except Exception as e:  # surface a clean error to the UI
            raise HTTPException(422, f"Analysis failed: {e}")
    return JSONResponse(json.loads(result.model_dump_json()))


# Mount the SPA last so it doesn't shadow the API routes above.
if _STATIC_DIR.exists():
    app.mount("/", StaticFiles(directory=str(_STATIC_DIR), html=True), name="spa")
