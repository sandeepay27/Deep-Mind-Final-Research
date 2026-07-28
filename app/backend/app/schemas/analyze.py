from __future__ import annotations
from typing import Any
from pydantic import BaseModel, Field

from app.schemas.common import Platform, Mode, ModuleName, Weights, StepInfo, ModuleResult


class AnalyzeRequest(BaseModel):
    mode: Mode
    platform: Platform
    target: str | None = None
    features: dict[str, Any] = Field(default_factory=dict)
    comments: list[str] = Field(default_factory=list)
    weights: Weights = Field(default_factory=Weights)
    use_gbm_fusion: bool = False


class AnalyzeResponse(BaseModel):
    final_probability: float
    verdict: str
    confidence: str
    platform: Platform
    source: Mode
    modules: dict[ModuleName, ModuleResult]
    weights_used: dict[str, float]
    fusion_mode: str
    gbm_fusion: dict[str, Any] | None = None
    extracted_features: dict[str, Any] | None = None
    screenshots: list[str] = Field(default_factory=list)
    steps: list[StepInfo] = Field(default_factory=list)
    collector_status: str | None = None
    warnings: list[str] = Field(default_factory=list)


class ModuleRequest(BaseModel):
    mode: Mode
    platform: Platform
    target: str | None = None
    features: dict[str, Any] = Field(default_factory=dict)
    comments: list[str] = Field(default_factory=list)


class ModuleResponse(BaseModel):
    module: ModuleName
    result: ModuleResult
    extracted_features: dict[str, Any] | None = None
    screenshots: list[str] = Field(default_factory=list)
    steps: list[StepInfo] = Field(default_factory=list)
    collector_status: str | None = None
    warnings: list[str] = Field(default_factory=list)
