"""scorer.py — per-module scoring + transparent weighted fusion with missing-module handling.

Default scoring strategy (per project brief): a transparent weighted average, NOT the
raw GBM meta-learner, because live-scraped profiles routinely lack Module 4 inputs.
The GBM `fusion_model.pkl` is offered as an opt-in "experimental (synthetic-trained)"
mode, only when all four modules are available.
"""
from __future__ import annotations
import logging
from typing import Any

import numpy as np
import pandas as pd

from app.core.config import DEFAULT_WEIGHTS, MODULE_NAMES
from app.inference.registry import registry
from app.inference.feature_mapper import build_module_frame, MIN_NON_NULL
from app.inference.features import engineer_module1, engineer_module2, engineer_module3

log = logging.getLogger("scorer")

_ENGINEER = {
    "metadata": engineer_module1,
    "text": engineer_module2,
    "layout": engineer_module3,
    "behaviour": None,
}

# Indicative top features per module (from training-time permutation importance —
# see results/module*_importance.png). Static, not recomputed per-request.
TOP_FEATURES = {
    "metadata": ["follower_following_ratio", "account_age_days", "very_new_account",
                 "follower_deficit", "activity_index"],
    "text": ["spam_score", "username_randomness", "hashtag_density",
             "digit_ratio", "bio_completeness"],
    "layout": ["profile_pic_available", "layout_completeness", "account_public",
               "story_highlights_available"],
    "behaviour": ["spam_comments_rate", "follow_unfollow_rate",
                  "caption_similarity_score", "generic_comment_rate"],
}

MODEL_KEY = {"metadata": "metadata", "text": "text", "layout": "layout", "behaviour": "behaviour"}


class ModuleResult(dict):
    """dict subclass purely for readability at call sites; behaves like a plain dict."""


def score_module(module: str, platform: str, features: dict[str, Any]) -> ModuleResult:
    """Run one module's pipeline on raw (pre-engineering) features. NaN-safe."""
    model = registry.get(MODEL_KEY[module])
    frame, non_null = build_module_frame(module, platform, features)

    if model is None:
        log.error("model not loaded for module '%s'", module)
        return ModuleResult(probability=None, verdict=None, confidence=None,
                             available=False, top_features=TOP_FEATURES[module],
                             note="This check is temporarily unavailable.")

    engineer = _ENGINEER[module]
    X = engineer(frame) if engineer else frame

    try:
        prob = float(model.predict_proba(X)[:, 1][0])
    except Exception as e:  # noqa: BLE001 — a single bad module must not sink /api/analyze
        log.warning("module %s scoring failed: %s", module, e)
        return ModuleResult(probability=None, verdict=None, confidence=None,
                             available=False, top_features=TOP_FEATURES[module],
                             note="We couldn't score this check for this profile.")

    available = non_null >= MIN_NON_NULL[module]
    verdict = "FAKE" if prob >= 0.5 else "REAL"
    confidence = "HIGH" if abs(prob - 0.5) > 0.30 else "MEDIUM"
    result = ModuleResult(probability=round(prob, 4), verdict=verdict, confidence=confidence,
                           available=available, top_features=TOP_FEATURES[module])
    if not available:
        result["note"] = "Not enough information was available for a confident result here."
    return result


def fuse(module_results: dict[str, ModuleResult], weights: dict[str, float]) -> dict[str, Any]:
    """Transparent weighted average over AVAILABLE modules, renormalised."""
    available = {m: r for m, r in module_results.items()
                 if r.get("available") and r.get("probability") is not None}
    if not available:
        # nothing usable — fall back to averaging whatever probabilities exist at all,
        # so the endpoint still returns a number rather than erroring out.
        scored = {m: r for m, r in module_results.items() if r.get("probability") is not None}
        available = scored if scored else module_results

    weight_sum = sum(weights.get(m, 0.0) for m in available) or 1.0
    final_prob = sum(weights.get(m, 0.0) * available[m]["probability"] for m in available) / weight_sum
    verdict = "FAKE" if final_prob >= 0.5 else "REAL"
    confidence = "HIGH" if abs(final_prob - 0.5) > 0.30 else "MEDIUM"
    return {
        "final_probability": round(final_prob, 4),
        "verdict": verdict,
        "confidence": confidence,
        "weights_used": {m: weights.get(m, 0.0) for m in module_results},
        "fusion_mode": "weighted_average",
    }


def fuse_gbm(module_results: dict[str, ModuleResult]) -> dict[str, Any] | None:
    """Optional experimental path: raw GBM meta-learner. Only valid when all four
    modules produced a probability (it was trained on synthetic, fully-populated rows)."""
    model = registry.get("fusion")
    if model is None:
        return None
    if not all(module_results.get(m, {}).get("probability") is not None for m in MODULE_NAMES):
        return None

    probs = {m: module_results[m]["probability"] for m in MODULE_NAMES}
    # fusion_model.pkl was trained with columns M1..M4 matching module1..module4
    # (metadata, text, layout, behaviour respectively).
    M_ALIAS = {"M1": "metadata", "M2": "text", "M3": "layout", "M4": "behaviour"}
    expected = getattr(model, "feature_names_in_", None)
    try:
        if expected is not None:
            row = {col: probs.get(M_ALIAS.get(col, ""), np.nan) for col in expected}
            X = pd.DataFrame([row], columns=list(expected))
        else:
            X = pd.DataFrame([[probs["metadata"], probs["text"], probs["layout"], probs["behaviour"]]],
                              columns=["metadata", "text", "layout", "behaviour"])
        prob = float(model.predict_proba(X)[:, 1][0])
    except Exception as e:  # noqa: BLE001 — experimental path, must degrade silently
        log.warning("GBM fusion failed: %s", e)
        return None

    verdict = "FAKE" if prob >= 0.5 else "REAL"
    confidence = "HIGH" if abs(prob - 0.5) > 0.30 else "MEDIUM"
    return {
        "final_probability": round(prob, 4),
        "verdict": verdict,
        "confidence": confidence,
        "fusion_mode": "gbm_experimental",
        "note": "Experimental combined-score mode (still being validated).",
    }
