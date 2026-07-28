from __future__ import annotations
from typing import Any, Literal
from pydantic import BaseModel, Field

Platform = Literal["instagram", "facebook", "x"]
Mode = Literal["manual", "live"]
ModuleName = Literal["metadata", "text", "layout", "behaviour"]


class Weights(BaseModel):
    metadata: float = 0.35
    text: float = 0.30
    layout: float = 0.20
    behaviour: float = 0.15


class StepInfo(BaseModel):
    step: str
    screenshot: str | None = None
    ok: bool = True
    error: str | None = None


class ModuleResult(BaseModel):
    probability: float | None = None
    verdict: Literal["FAKE", "REAL"] | None = None
    confidence: Literal["HIGH", "MEDIUM"] | None = None
    available: bool = False
    top_features: list[str] = Field(default_factory=list)
    note: str | None = None
