from __future__ import annotations
import asyncio
from pathlib import Path
from fastapi import APIRouter

from app.core.config import get_settings
from app.schemas.collect import CollectRequest, CollectResponse
from app.collector.profile_collector import ProfileCollector

router = APIRouter(prefix="/api", tags=["collect"])


def _run_collector_sync(collector: ProfileCollector, target: str) -> dict:
    # uvicorn --reload forces WindowsSelectorEventLoopPolicy for its main loop (see
    # app/main.py), and that loop can't create subprocesses, which Playwright's
    # chromium.launch() needs. asyncio.run() here executes in its own OS thread (via
    # asyncio.to_thread below) and picks up the WindowsProactorEventLoopPolicy that
    # app/main.py sets process-wide at import time, giving Playwright a loop that
    # supports subprocesses without touching uvicorn's main loop.
    return asyncio.run(collector.collect(target))


def _to_public_paths(paths: list[str]) -> list[str]:
    settings = get_settings()
    out = []
    for p in paths:
        try:
            name = Path(p).name
        except Exception:
            continue
        out.append(f"/screenshots/{name}")
    return out


@router.post("/collect", response_model=CollectResponse)
async def collect(req: CollectRequest) -> CollectResponse:
    if req.platform == "x":
        return CollectResponse(status="unsupported", platform=req.platform, identifier=req.target,
                                raw_fields={}, screenshots=[], steps=[],
                                errors=["Live collection for X is not implemented; use manual/test-data mode."])

    settings = get_settings()
    collector = ProfileCollector(req.platform, headless=settings.collector_headless)
    result = await asyncio.to_thread(_run_collector_sync, collector, req.target)
    result["screenshots"] = _to_public_paths(result["screenshots"])
    for step in result["steps"]:
        if step.get("screenshot"):
            step["screenshot"] = f"/screenshots/{Path(step['screenshot']).name}"
    return CollectResponse(**result)
