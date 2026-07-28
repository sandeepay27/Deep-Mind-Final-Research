from __future__ import annotations
import asyncio
import logging
import sys
from contextlib import asynccontextmanager

if sys.platform == "win32":
    # With --reload, uvicorn's Config.setup_event_loop() forces WindowsSelectorEventLoopPolicy
    # for its *main* loop before this module is even imported (config.load() happens inside
    # Server.serve(), after asyncio.run() already created that loop) — so this call can no
    # longer switch the main loop's type, and SelectorEventLoop can't create subprocesses,
    # which breaks Playwright's chromium.launch() with `NotImplementedError`. What this call
    # DOES do is set the process-wide default policy going forward, so any event loop created
    # later in a *separate* thread (see app/api/collect.py's asyncio.to_thread + asyncio.run()
    # wrapper around the Playwright collector) picks up ProactorEventLoopPolicy and can spawn
    # subprocesses fine, without needing to touch uvicorn's main loop at all.
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.core.config import get_settings
from app.inference.registry import registry
from app.api import analyze, modules, collect, comment_spam, meta

logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(app: FastAPI):
    registry.load_all()
    yield


app = FastAPI(title="Fake Account Detector API", version="1.0.0", lifespan=lifespan)

settings = get_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(analyze.router)
app.include_router(modules.router)
app.include_router(collect.router)
app.include_router(comment_spam.router)
app.include_router(meta.router)

app.mount("/screenshots", StaticFiles(directory=str(settings.screenshots_dir)), name="screenshots")
app.mount("/results", StaticFiles(directory=str(settings.results_dir)), name="results")


@app.get("/")
def root():
    return {"name": "Fake Account Detector API", "docs": "/docs"}
