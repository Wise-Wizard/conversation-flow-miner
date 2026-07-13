"""Central configuration loaded from environment / .env.

Reuses the Gemini keys from the sibling `datalens` project. Two keys are
supported so every LLM/embedding call can transparently fall back to a second
Google project on a 429/quota error — this doubles the realistic free-tier
budget and keeps a live demo resilient (same trick datalens uses).
"""
from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()

_PKG_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # Gemini (Google AI Studio)
    google_api_key: str = ""
    google_api_key_fallback: str = ""

    # Models
    fm_smart_model: str = "gemini-2.5-flash"
    fm_fast_model: str = "gemini-2.5-flash-lite"
    fm_embed_model: str = "models/gemini-embedding-001"

    # Pipeline knobs
    fm_main_min_fraction: float = 0.5   # intent must appear in >= this share of calls to be "main"
    fm_dedup_similarity: float = 0.94   # merge near-duplicate clusters above this cosine sim
    fm_redundancy_threshold: float = 0.6   # listed items must stay below this token-Jaccard
    # "Same move" merge: fold paraphrase-splits of one once-per-call phase back
    # together. Guarded by mutual-exclusivity across calls, so it only ever merges
    # clusters that never co-occur. Thresholds differ because dense (Gemini) and
    # sparse (TF-IDF) embeddings live on different similarity scales.
    fm_same_move_sim_dense: float = 0.88
    fm_same_move_sim_sparse: float = 0.18
    fm_same_move_overlap_max: float = 0.2  # candidates must share < this fraction of calls

    # Paths
    fm_data_dir: Path = _PKG_ROOT / "data"

    @property
    def conversations_dir(self) -> Path:
        return self.fm_data_dir / "conversations"

    @property
    def cache_dir(self) -> Path:
        return self.fm_data_dir / "cache"

    @property
    def analysis_cache_path(self) -> Path:
        # committed: lets the demo serve the sample result with zero quota
        return self.fm_data_dir / "analysis.json"

    @property
    def embed_cache_path(self) -> Path:
        return self.cache_dir / "embeddings.json"  # volatile, gitignored

    @property
    def transcript_cache_dir(self) -> Path:
        # committed: audio demo works without re-transcribing
        return self.fm_data_dir / "transcripts"

    @property
    def llm_cache_path(self) -> Path:
        return self.cache_dir / "llm_cache.db"

    @property
    def has_gemini(self) -> bool:
        return bool(self.google_api_key)

    def ensure_dirs(self) -> None:
        for d in (self.fm_data_dir, self.conversations_dir, self.cache_dir,
                  self.transcript_cache_dir, self.fm_data_dir / "conversations" / "audio"):
            d.mkdir(parents=True, exist_ok=True)


settings = Settings()
