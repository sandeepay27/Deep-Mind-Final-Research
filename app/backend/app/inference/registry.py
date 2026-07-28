"""registry.py — loads the 6 trained pipelines once and holds them for app lifetime."""
from __future__ import annotations
import logging
import sys

import joblib

from app.core.config import get_settings, MODEL_FILES

log = logging.getLogger("registry")

# fusion_model.pkl pickles sklearn's Cython loss module under the bare name "_loss"
# (an artifact of the training environment) instead of "sklearn._loss._loss"; alias it
# so joblib.load can resolve the reference without needing to retrain the artifact.
try:
    import sklearn._loss._loss as _sk_loss
    sys.modules.setdefault("_loss", _sk_loss)
except Exception:  # noqa: BLE001 — best-effort compatibility shim
    pass


class ModelRegistry:
    def __init__(self) -> None:
        self._models: dict[str, object] = {}
        self._load_errors: dict[str, str] = {}

    def load_all(self) -> None:
        settings = get_settings()
        for key, filename in MODEL_FILES.items():
            path = settings.models_dir / filename
            try:
                self._models[key] = joblib.load(path)
                log.info("loaded %s from %s", key, path)
            except Exception as e:  # noqa: BLE001 — missing/broken artifact must not crash startup
                self._load_errors[key] = str(e)
                log.warning("failed to load %s from %s: %s", key, path, e)

    def get(self, key: str):
        return self._models.get(key)

    def available(self, key: str) -> bool:
        return key in self._models

    def status(self) -> dict[str, bool | dict]:
        return {
            "loaded": {k: (k in self._models) for k in MODEL_FILES},
            "errors": self._load_errors,
        }


registry = ModelRegistry()
