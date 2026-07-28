"""core/config.py — app settings, default fusion weights, CORS, .env loading."""
from __future__ import annotations
from pathlib import Path
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent.parent
APP_DIR = BACKEND_DIR / "app"

DEFAULT_WEIGHTS = {"metadata": 0.35, "text": 0.30, "layout": 0.20, "behaviour": 0.15}

MODULE_NAMES = ["metadata", "text", "layout", "behaviour"]

MODEL_FILES = {
    "metadata": "module1_model.pkl",
    "text": "module2_model.pkl",
    "layout": "module3_model.pkl",
    "behaviour": "module4_model.pkl",
    "fusion": "fusion_model.pkl",
    "comment_spam": "comment_spam_model.pkl",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=str(BACKEND_DIR / ".env"), extra="ignore")

    models_dir: Path = BACKEND_DIR / "models"
    screenshots_dir: Path = BACKEND_DIR / "screenshots"
    sessions_dir: Path = BACKEND_DIR / "sessions"
    results_dir: Path = BACKEND_DIR / "results"

    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]

    instagram_url: str = "https://www.instagram.com/"
    instagram_username: str | None = None
    instagram_password: str | None = None
    facebook_url: str = "https://web.facebook.com/"
    facebook_username: str | None = None
    facebook_password: str | None = None

    collector_headless: bool = True
    collector_min_delay_s: float = 1.5
    collector_max_delay_s: float = 4.0
    collector_auto_login: bool = False


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.screenshots_dir.mkdir(parents=True, exist_ok=True)
    s.sessions_dir.mkdir(parents=True, exist_ok=True)
    return s
