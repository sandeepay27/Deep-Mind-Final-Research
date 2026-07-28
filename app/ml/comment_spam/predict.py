"""
predict.py — Inference for the real-data comment spam classifier.

Two levels:
  1. classify_comment(text)            -> per-comment spam probability + label
  2. account_spam_ratio(comments)      -> account-level feature for Module 4

The account_spam_ratio is exactly the value that fills Module 4's
`spam_comments_rate` slot when real comment text is available (Path B):
instead of a synthetic number, it is COMPUTED from the account's comments.

    from predict import CommentSpamModel
    m = CommentSpamModel("comment_spam_model.pkl")
    m.classify_comment("check out my channel http://bit.ly/x")
    # -> {'label': 'spam', 'spam_probability': 0.99}
    m.account_spam_ratio(list_of_comments)
    # -> {'mean_spam_prob': 0.55, 'fraction_flagged': 0.5, 'n': 4}
"""
from __future__ import annotations
from typing import Sequence
import joblib


class CommentSpamModel:
    def __init__(self, model_path: str = "comment_spam_model.pkl", threshold: float = 0.5):
        self.pipe = joblib.load(model_path)
        self.threshold = threshold

    def classify_comment(self, text: str) -> dict:
        p = float(self.pipe.predict_proba([str(text)])[0, 1])
        return {"label": "spam" if p >= self.threshold else "ham",
                "spam_probability": round(p, 4)}

    def classify_comments(self, comments: Sequence[str]) -> list[dict]:
        comments = [str(c) for c in comments]
        probs = self.pipe.predict_proba(comments)[:, 1]
        return [{"comment": c,
                 "spam_probability": round(float(p), 4),
                 "label": "spam" if p >= self.threshold else "ham"}
                for c, p in zip(comments, probs)]

    def account_spam_ratio(self, comments: Sequence[str]) -> dict:
        """Account-level behavioural feature feeding Module 4.

        mean_spam_prob   : average P(spam) across the account's comments
                           (smooth; recommended as the Module 4 input)
        fraction_flagged : share of comments predicted spam at the threshold
                           (matches the literal 'spam_comments_rate' meaning)
        """
        comments = [str(c) for c in comments if str(c).strip()]
        if not comments:
            return {"mean_spam_prob": None, "fraction_flagged": None, "n": 0}
        probs = self.pipe.predict_proba(comments)[:, 1]
        return {"mean_spam_prob": round(float(probs.mean()), 4),
                "fraction_flagged": round(float((probs >= self.threshold).mean()), 4),
                "n": len(comments)}


if __name__ == "__main__":
    m = CommentSpamModel()
    demo = [
        "Check out my new channel and subscribe!!! http://bit.ly/xyz",
        "This song always makes my day, thanks for posting",
        "FREE iPhone click here now www.promo-win.com",
        "I love the guitar solo at 2:35",
    ]
    for r in m.classify_comments(demo):
        print(f"{r['spam_probability']:.2f} {r['label']:4s}  {r['comment'][:55]}")
    print("account:", m.account_spam_ratio(demo))
