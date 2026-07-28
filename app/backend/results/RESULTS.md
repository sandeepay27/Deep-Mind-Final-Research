# Model Training Results (for the report)

Modules 1-3 evaluated on a frozen **real holdout** (real accounts only; synthetic only in train).
Module 4 and Fusion evaluated on **synthetic** (no real per-account multimodal data exists).
Comment-spam model evaluated on a real 20% test split. Threshold 0.5. Figures in `results/`.

## Full metrics

| Component | Train set | Eval set | AUC | Accuracy | F1 | Precision | Recall |
|---|---|---|---|---|---|---|---|
| M1 Metadata — Stacking(XGB+LGB+CatBoost)→LR + Optuna | real+synthetic | REAL holdout | 0.972 | 0.912 | 0.904 | 0.895 | 0.913 |
| M2 Text/NLP — Soft-vote(LGB+CatBoost+XGB) + TF-IDF/SVD | real+synthetic | REAL holdout | 0.951 | 0.923 | 0.912 | 0.891 | 0.935 |
| M3 Layout — Hybrid SVM+XGB+RF (soft-vote) | real only | REAL holdout | 0.834 | 0.787 | 0.804 | 0.730 | 0.895 |
| M4 Behaviour — Comparative→LogReg (best of LR/SVM/RF/XGB) + BSS | synthetic | synthetic holdout | 0.816 | 0.773 | 0.647 | 0.741 | 0.575 |
| Fusion — GBM meta-learner over module scores | synthetic (OOF) | synthetic holdout | 1.000 | 1.000 | 0.999 | 1.000 | 0.999 |
| Path B — Comment-spam TF-IDF + LogReg | REAL (YouTube) | REAL test | 0.990 | 0.964 | 0.965 | 0.975 | 0.955 |

## Real-holdout module performance
Chart: `module_comparison.png` (M1-M3).

## KEY FINDING — synthetic does not transfer to real
Chart: `synthetic_vs_real_transfer.png`. Models trained on real score 0.83-0.97;
trained on synthetic and tested on real they fall to 0.51-0.71 (M2 text ≈ chance).

## Module 4 (Behaviour)
- Comparative selection: `module4_model_comparison.png` (LogReg best).
- BSS distribution real vs fake: `module4_bss_distribution.png`.
- ROC/PR/confusion/importance: `module4_*.png`.
- **Caveat:** synthetic data only. Its real-world signal comes from Path B feeding
  `spam_comments_rate` from real comment text.

## Fusion layer
- `fusion_comparison.png`, `fusion_roc/pr/confusion.png`.
- **Caveat (important):** on synthetic data the modules already saturate (~0.99-1.0),
  so GBM fusion (1.000) is indistinguishable from simple averaging (1.000). This
  validates the fusion *mechanism* but does NOT prove the meta-learner beats averaging.
  A fair comparison requires real accounts with all four modalities aligned, which no
  public dataset provides. Report the fusion figure as a mechanism check, not a result.

## Path B — Comment-spam model (REAL data)
- Held-out: AUC 0.990, F1 0.965, Acc 0.964.
- `comment_spam_roc/pr/confusion.png`, classifier comparison `comment_spam_model_comparison.png`,
  top spam tokens `comment_spam_top_tokens.png`.

## One-line honesty summary for the report
Real, held-out numbers: **M1 0.97 · M2 0.95 · M3 0.83 AUC**,
plus a real-data comment-spam model at **0.99 AUC**. Module 4 and fusion are
synthetic-validated (real multimodal-per-account data does not exist publicly).
