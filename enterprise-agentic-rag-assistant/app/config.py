"""Application settings loaded from environment variables and an optional .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _path_from_env(name: str, default: str) -> Path:
    value = Path(os.getenv(name, default)).expanduser()
    return value if value.is_absolute() else (PROJECT_ROOT / value).resolve()


@dataclass(frozen=True, slots=True)
class Settings:
    app_name: str = "Enterprise Support & Policy AI Agent"
    version: str = "1.0.0"
    groq_api_key: str | None = os.getenv("GROQ_API_KEY")
    google_api_key: str | None = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    groq_model: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    database_path: Path = _path_from_env("DATABASE_PATH", "data/support.db")
    data_dir: Path = _path_from_env("DATA_DIR", "data")
    faiss_index_dir: Path = _path_from_env("FAISS_INDEX_DIR", "data/faiss_index")
    log_level: str = os.getenv("LOG_LEVEL", "INFO").upper()
    max_upload_bytes: int = int(os.getenv("MAX_UPLOAD_BYTES", str(15 * 1024 * 1024)))


settings = Settings()
