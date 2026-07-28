# Comment-Spam Classifier (Path B) — trained on REAL data

This is the one component of the project grounded in **real, human-labeled data**, not synthetic.

## Data (real)
**YouTube Spam Collection** — Alberto, Lochter & Almeida (2015), UCI ML Repository (id 380), CC BY 4.0.
1,956 real comments hand-labeled spam/ham (1,005 spam / 951 ham) across 5 popular music videos.
Shipped here as `youtube_spam_real.csv` (columns: `COMMENT_ID, AUTHOR, DATE, CONTENT, CLASS`; `CLASS` 1=spam, 0=ham).

## Model
TF-IDF (word 1–2 grams **+** char_wb 3–5 grams) → Logistic Regression.
5-fold CV on the real data: **accuracy 0.963, F1 0.964, ROC-AUC 0.995.**
Artifact: `comment_spam_model.pkl` (an sklearn Pipeline, raw text → P(spam)).

## Files
- `youtube_spam_real.csv` — the real training data
- `train.py` — reproduces the model (`python train.py`)
- `predict.py` — inference API (`CommentSpamModel`)
- `comment_spam_model.pkl` — trained model

## The two levels (why this matters)
1. **Comment level** — `classify_comment(text) → {label, spam_probability}`. Solved, ~96% on real data.
2. **Account level** — `account_spam_ratio(comments) → {mean_spam_prob, fraction_flagged, n}`. This is the value that fills **Module 4's `spam_comments_rate`** slot when real comments are available — *computed*, not synthetic.

```python
from predict import CommentSpamModel
m = CommentSpamModel("comment_spam_model.pkl")
m.account_spam_ratio(["check out my channel http://bit.ly/x", "great video, love it"])
# -> {'mean_spam_prob': 0.53, 'fraction_flagged': 0.5, 'n': 2}
```

## How it integrates (Path B)
The blocker for a *real* account-level spam rate was always "where do the comments come from" — you can't reliably scrape them. Path B sidesteps this by making comment entry a **user action**:

- In the frontend Module 4 page (and the whole-project page), add an optional **"paste a few of this account's recent comments"** box.
- If comments are provided → run this classifier → `account_spam_ratio` → feed the result into Module 4's `spam_comments_rate` feature (real signal).
- If not provided → fall back to the synthetic/default value, exactly as today.

This gives you a genuine, defensible research contribution for the report: a real-data comment-spam sub-model wired into the behavioural module, with graceful degradation when comment text isn't available. Report it as trained on real data (with the citation above), separate from the synthetic module datasets.

## Backend wiring (FastAPI)
Load once at startup alongside the module models; expose e.g. `POST /api/comment-spam` returning per-comment scores + the account ratio, and let the Module 4 / analyze endpoints accept an optional `comments: list[str]` field.
