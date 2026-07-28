from __future__ import annotations
from fastapi import APIRouter, HTTPException

from app.schemas.analyze import ModuleRequest, ModuleResponse
from app.schemas.common import StepInfo
from app.inference.pipeline import gather_features
from app.inference.scorer import score_module

router = APIRouter(prefix="/api", tags=["modules"])

VALID_MODULES = {"metadata", "text", "layout", "behaviour"}


@router.post("/module/{name}", response_model=ModuleResponse)
async def run_one_module(name: str, req: ModuleRequest) -> ModuleResponse:
    if name not in VALID_MODULES:
        raise HTTPException(status_code=404, detail=f"unknown module '{name}'")

    gathered = await gather_features(req.mode, req.platform, req.target, req.features, req.comments)
    result = score_module(name, req.platform, gathered["extracted_features"])

    return ModuleResponse(
        module=name,
        result=result,
        extracted_features=gathered["extracted_features"] if req.mode == "live" else None,
        screenshots=gathered["screenshots"],
        steps=[StepInfo(**s) for s in gathered["steps"]],
        collector_status=gathered["collector_status"],
        warnings=gathered["warnings"],
    )
