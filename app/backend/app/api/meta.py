from __future__ import annotations
import csv
from fastapi import APIRouter

from app.core.config import get_settings
from app.inference.registry import registry
from app.api.samples_data import SAMPLES
from app.schemas.meta import SampleProfile, MetricsResponse, MetricRow, HealthResponse

router = APIRouter(prefix="/api", tags=["meta"])


@router.get("/samples", response_model=list[SampleProfile])
def samples() -> list[SampleProfile]:
    return [SampleProfile(**s) for s in SAMPLES]


@router.get("/metrics", response_model=MetricsResponse)
def metrics() -> MetricsResponse:
    settings = get_settings()
    csv_path = settings.results_dir / "metrics_summary.csv"
    rows: list[MetricRow] = []
    if csv_path.exists():
        with open(csv_path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows.append(MetricRow(
                    module=r["module"], auc=float(r["auc"]), accuracy=float(r["accuracy"]),
                    f1=float(r["f1"]), precision=float(r["precision"]),
                    recall=float(r["recall"]), n_test=int(r["n_test"]),
                ))
    figures = sorted(p.name for p in settings.results_dir.glob("*.png")) if settings.results_dir.exists() else []
    return MetricsResponse(
        rows=rows,
        figures=[f"/results/{f}" for f in figures],
        results_md_url="/results/RESULTS.md",
    )


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    status = registry.status()
    all_ok = all(status["loaded"].values())
    return HealthResponse(status="ok" if all_ok else "degraded",
                           models=status["loaded"], errors=status["errors"])
