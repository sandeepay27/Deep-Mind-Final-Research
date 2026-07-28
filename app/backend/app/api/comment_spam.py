from __future__ import annotations
from fastapi import APIRouter

from app.inference.registry import registry
from app.schemas.comment_spam import CommentSpamRequest, CommentSpamResponse, CommentResult

router = APIRouter(prefix="/api", tags=["comment-spam"])


@router.post("/comment-spam", response_model=CommentSpamResponse)
def comment_spam(req: CommentSpamRequest) -> CommentSpamResponse:
    model = registry.get("comment_spam")
    comments = [c for c in req.comments if str(c).strip()]
    if model is None or not comments:
        return CommentSpamResponse(results=[], mean_spam_prob=None, fraction_flagged=None, n=0)

    probs = model.predict_proba(comments)[:, 1]
    results = [
        CommentResult(comment=c, spam_probability=round(float(p), 4),
                      label="spam" if p >= 0.5 else "ham")
        for c, p in zip(comments, probs)
    ]
    mean_spam_prob = round(float(probs.mean()), 4)
    fraction_flagged = round(float((probs >= 0.5).mean()), 4)
    return CommentSpamResponse(results=results, mean_spam_prob=mean_spam_prob,
                                fraction_flagged=fraction_flagged, n=len(comments))
