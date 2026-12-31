"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field


def _parse_int(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    value = int(raw.strip())
    if value < minimum:
        raise ValueError(f"Environment variable {name} must be >= {minimum}, got {value}")
    return value


def _parse_float(name: str, default: float, minimum: float = 0.1) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    value = float(raw.strip())
    if value < minimum:
        raise ValueError(f"Environment variable {name} must be >= {minimum}, got {value}")
    return value


class Settings(BaseModel):
    """Runtime settings for the Enterprise Support & Policy AI Agent."""

    model_config = ConfigDict(frozen=True)

    app_name: str = "Enterprise Support & Policy AI Agent"
    app_version: str = "1.0.0"

    groq_api_key: str = ""
    google_api_key: str = ""
    api_key: str = ""

    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)

    data_dir: Path = Path("data")
    vector_store_path: Path = Path("data/faiss_index")
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_device: str = "cpu"
    log_level: str = "INFO"

    max_upload_size_mb: int = Field(default=10, ge=1, le=100)
    max_query_length: int = Field(default=2000, ge=10, le=10000)
    chunk_size: int = Field(default=500, ge=50, le=4000)
    chunk_overlap: int = Field(default=50, ge=0, le=1000)
    top_k_results: int = Field(default=3, ge=1, le=20)

    groq_model: str = "llama-3.1-8b-instant"
    gemini_model: str = "gemini-2.5-flash"
    llm_timeout_seconds: float = Field(default=30.0, gt=0)
    request_timeout_seconds: float = Field(default=45.0, gt=0)

    @property
    def db_path(self) -> Path:
        return self.data_dir / "support.db"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def groq_configured(self) -> bool:
        return bool(self.groq_api_key and self.groq_api_key.strip())

    @property
    def gemini_configured(self) -> bool:
        return bool(self.google_api_key and self.google_api_key.strip())

    @property
    def api_key_enabled(self) -> bool:
        return bool(self.api_key and self.api_key.strip())

    def secret_values(self) -> list[str]:
        """Return non-empty secrets so logging filters can redact them."""
        return [
            secret.strip()
            for secret in (self.groq_api_key, self.google_api_key, self.api_key)
            if secret and len(secret.strip()) >= 6
        ]


def load_settings(env_file: Path | str | None = None) -> Settings:
    """Load settings from optional .env file and current process environment."""
    load_dotenv(dotenv_path=env_file, override=False)
    data_dir = Path(os.getenv("DATA_DIR", "data").strip() or "data")
    default_vs_path = str(data_dir / "faiss_index")
    vector_store_path = Path(
        os.getenv("VECTOR_STORE_PATH", default_vs_path).strip() or default_vs_path
    )
    return Settings(
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        google_api_key=os.getenv("GOOGLE_API_KEY", "").strip(),
        api_key=os.getenv("API_KEY", "").strip(),
        host=os.getenv("HOST", "0.0.0.0").strip() or "0.0.0.0",
        port=_parse_int("PORT", 8000, minimum=1),
        data_dir=data_dir,
        vector_store_path=vector_store_path,
        embedding_model=(
            os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2").strip()
            or "sentence-transformers/all-MiniLM-L6-v2"
        ),
        embedding_device=os.getenv("EMBEDDING_DEVICE", "cpu").strip() or "cpu",
        log_level=(os.getenv("LOG_LEVEL", "INFO").strip() or "INFO").upper(),
        max_upload_size_mb=_parse_int("MAX_UPLOAD_SIZE_MB", 10, minimum=1),
        llm_timeout_seconds=_parse_float("LLM_TIMEOUT_SECONDS", 30.0, minimum=1.0),
        request_timeout_seconds=_parse_float("REQUEST_TIMEOUT_SECONDS", 45.0, minimum=1.0),
    )
