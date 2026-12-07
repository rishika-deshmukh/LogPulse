"""Runtime settings loaded from environment / .env."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    llm_providers: str = "groq,gemini"
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    llm_timeout_s: float = 30.0
    llm_cache_dir: Path = Path(".cache/llm")
    logpulse_no_llm: bool = False

    logpulse_data_dir: Path = Path("data")
    logpulse_output_dir: Path = Path("outputs")
    logpulse_chunk_lines: int = 200_000
    logpulse_max_upload_mb: int = 2048

    @property
    def raw_dir(self) -> Path:
        return self.logpulse_data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.logpulse_data_dir / "processed"

    @property
    def samples_dir(self) -> Path:
        return self.logpulse_data_dir / "samples"


@lru_cache
def get_settings() -> Settings:
    return Settings()
