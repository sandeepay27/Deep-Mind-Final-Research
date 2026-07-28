"""pipeline.py — shared orchestration used by both /api/module/{name} and /api/analyze.

Resolves a request's (mode, platform, target, features, comments) into a single flat
`extracted_features` dict, running the Playwright collector for live mode and folding
in the Path B comment-spam rate when comments are supplied.
"""
from __future__ import annotations
from typing import Any

from app.schemas.collect import CollectRequest
from app.inference.registry import registry
from app.inference.feature_mapper import map_collected_to_features


class GatherResult(dict):
    pass


async def gather_features(mode: str, platform: str, target: str | None,
                           features: dict[str, Any], comments: list[str]) -> GatherResult:
    extracted: dict[str, Any] = {}
    screenshots: list[str] = []
    steps: list[dict] = []
    collector_status: str | None = None
    warnings: list[str] = []

    if mode == "live":
        if not target:
            warnings.append("Please enter a profile username or URL to fetch a live profile.")
        elif platform == "x":
            warnings.append("Live fetching isn't available for X yet. Please use a sample or enter details manually.")
        else:
            from app.api.collect import collect as run_collect  # local import avoids a circular import at module load
            resp = await run_collect(CollectRequest(platform=platform, target=target))
            collector_status = resp.status
            screenshots = resp.screenshots
            steps = [s.model_dump() for s in resp.steps]
            warnings.extend(resp.errors)
            extracted.update(map_collected_to_features(resp.raw_fields))
            if resp.status != "ok":
                warnings.append("We couldn't retrieve every detail automatically. You can fill in any missing fields manually below.")

    # manual features always take precedence / fill gaps left by live collection
    for k, v in features.items():
        if v is not None and v != "":
            extracted[k] = v

    if comments:
        spam_model = registry.get("comment_spam")
        if spam_model is not None:
            clean = [c for c in comments if str(c).strip()]
            if clean:
                probs = spam_model.predict_proba(clean)[:, 1]
                extracted.setdefault("spam_comments_rate", round(float(probs.mean()) * 100, 2))

    return GatherResult(extracted_features=extracted, screenshots=screenshots, steps=steps,
                         collector_status=collector_status, warnings=warnings)
