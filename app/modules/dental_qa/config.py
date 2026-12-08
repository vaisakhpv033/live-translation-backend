"""
Configuration settings for the Dental QA Engine module.
Resilient loader: binds to app.core.config.get_settings(), with automatic
fallback to backend .env and os.environ.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Ensure backend root .env is loaded regardless of process working directory
BACKEND_DIR = Path(__file__).resolve().parents[3]
env_path = BACKEND_DIR / ".env"
if env_path.exists():
    load_dotenv(env_path)


class DentalQAConfig:
    def __init__(self):
        self._app_settings = None

    def _get_app_settings(self):
        if self._app_settings is None:
            try:
                from app.core.config import get_settings
                self._app_settings = get_settings()
            except Exception:
                self._app_settings = None
        return self._app_settings

    @property
    def GEMINI_API_KEY(self) -> str:
        s = self._get_app_settings()
        if s and getattr(s, "GEMINI_API_KEY", None):
            return s.GEMINI_API_KEY
        return os.getenv("GEMINI_API_KEY", "")

    @property
    def GEMINI_MODEL(self) -> str:
        s = self._get_app_settings()
        if s and getattr(s, "GEMINI_EVALUATION_MODEL", None):
            return s.GEMINI_EVALUATION_MODEL
        return os.getenv("GEMINI_EVALUATION_MODEL", "gemini-4-hydrogen")

    GEMINI_THINKING_LEVEL: str = "low"
    HTTP_TIMEOUT_SECONDS: float = 120.0
    MAX_RETRIES: int = 5
    BACKOFF_FACTOR: float = 2.0

    @property
    def MAX_CONCURRENT_GEMINI_CALLS(self) -> int:
        return int(os.getenv("MAX_CONCURRENT_GEMINI_CALLS", "10"))

    GEMINI_API_BASE_URL: str = "https://generativelanguage.googleapis.com/v1beta/models"
    GEMINI_DECISIONS_API_URL: str = "https://generativelanguage.googleapis.com/v1beta/decisions"

    STAGE1C_MODE: str = os.getenv("STAGE1C_MODE", "decisions")  # "decisions" | "legacy"
    STAGE1C_DECISION_MODEL: str = os.getenv("STAGE1C_DECISION_MODEL", "gemini-decision-1")

    @property
    def GEMINI_TTS_MODEL(self) -> str:
        s = self._get_app_settings()
        if s and getattr(s, "GEMINI_TTS_MODEL", None):
            return s.GEMINI_TTS_MODEL
        return os.getenv("GEMINI_TTS_MODEL", "gemini-3.8-flash-lite-tts")

    @property
    def GEMINI_TTS_VOICE(self) -> str:
        s = self._get_app_settings()
        if s and getattr(s, "GEMINI_TTS_VOICE", None):
            return s.GEMINI_TTS_VOICE
        return os.getenv("GEMINI_TTS_VOICE", "Fola")


settings = DentalQAConfig()
