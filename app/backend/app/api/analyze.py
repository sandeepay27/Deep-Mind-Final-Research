from __future__ import annotations
from fastapi import APIRouter

from app.core.config import MODULE_NAMES
from app.schemas.analyze import AnalyzeRequest, AnalyzeResponse
from app.schemas.common import StepInfo, ModuleResult as ModuleResultSchema
from app.inference.pipeline import gather_features
from app.inference.scorer import score_module, fuse, fuse_gbm

router = APIRouter(prefix="/api", tags=["analyze"])


@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze(req: AnalyzeRequest) -> AnalyzeResponse:
    gathered = await gather_features(req.mode, req.platform, req.target, req.features, req.comments)
    features = gathered["extracted_features"]

    modules = {m: score_module(m, req.platform, features) for m in MODULE_NAMES}
    weights = req.weights.model_dump()

    fusion = fuse(modules, weights)
    gbm_result = fuse_gbm(modules) if req.use_gbm_fusion else None

    final = gbm_result if (req.use_gbm_fusion and gbm_result) else fusion

    warnings = list(gathered["warnings"])
    if req.use_gbm_fusion and gbm_result is None:
        warnings.append("The combined-score mode needs results from all four checks, so we used the standard weighted average instead.")

    return AnalyzeResponse(
        final_probability=final["final_probability"],
        verdict=final["verdict"],
        confidence=final["confidence"],
        platform=req.platform,
        source=req.mode,
        modules={m: ModuleResultSchema(**modules[m]) for m in MODULE_NAMES},
        weights_used=fusion["weights_used"],
        fusion_mode=final["fusion_mode"],
        gbm_fusion=gbm_result,
        extracted_features=features if req.mode == "live" else None,
        screenshots=gathered["screenshots"],
        steps=[StepInfo(**s) for s in gathered["steps"]],
        collector_status=gathered["collector_status"],
        warnings=warnings,
    )
