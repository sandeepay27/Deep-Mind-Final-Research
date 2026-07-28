from __future__ import annotations
from typing import Any
from pydantic import BaseModel


class SampleProfile(BaseModel):
    id: str
    label: str
    platform: str
    is_fake_label: str
    features: dict[str, Any]
    comments: list[str] = []


class MetricRow(BaseModel):
    module: str
    auc: float
    accuracy: float
    f1: float
    precision: float
    recall: float
    n_test: int


class MetricsResponse(BaseModel):
    rows: list[MetricRow]
    figures: list[str]
    results_md_url: str


class HealthResponse(BaseModel):
    status: str
    models: dict[str, bool]
    errors: dict[str, str]
