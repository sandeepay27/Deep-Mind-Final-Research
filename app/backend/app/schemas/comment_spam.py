from __future__ import annotations
from pydantic import BaseModel, Field


class CommentSpamRequest(BaseModel):
    comments: list[str] = Field(default_factory=list)


class CommentResult(BaseModel):
    comment: str
    spam_probability: float
    label: str


class CommentSpamResponse(BaseModel):
    results: list[CommentResult]
    mean_spam_prob: float | None
    fraction_flagged: float | None
    n: int
