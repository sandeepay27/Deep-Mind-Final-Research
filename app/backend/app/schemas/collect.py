from __future__ import annotations
from typing import Any
from pydantic import BaseModel, Field

from app.schemas.common import Platform, StepInfo


class CollectRequest(BaseModel):
    platform: Platform
    target: str


class CollectResponse(BaseModel):
    status: str
    platform: Platform
    identifier: str
    raw_fields: dict[str, Any]
    screenshots: list[str] = Field(default_factory=list)
    steps: list[StepInfo] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
