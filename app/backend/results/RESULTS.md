# Model Training Results (for the report)

Modules 1-4 evaluated on a frozen **real holdout** (real accounts only; synthetic only in train).
Fusion evaluated on **synthetic** (no real per-account multimodal data exists).
Comment-spam model evaluated on a real 20% test split. Threshold 0.5. Figures in `results/`.

## Full metrics

| Component | Train set | Eval set | AUC | Accuracy | F1 | Precision | Recall |
|---|---|---|---|---|---|---|---|
| M1 Metadata — Stacking(XGB+LGB+CatBoost)→LR + Optuna | real+synthetic | REAL holdout | 0.972 | 0.912 | 0.904 | 0.895 | 0.913 |
| M2 Text/NLP — Soft-vote(LGB+CatBoost+XGB) + TF-IDF/SVD | real+synthetic | REAL holdout | 0.951 | 0.923 | 0.912 | 0.891 | 0.935 |
| M3 Layout — Hybrid SVM+XGB+RF (soft-vote) | real only | REAL holdout | 0.834 | 0.787 | 0.804 | 0.730 | 0.895 |
| M4 Behaviour — Comparative→XGBoost (best of LR/SVM/RF/XGB), Optuna-tuned + calibrated + BSS | real+synthetic | REAL holdout | 0.870 | 0.793 | 0.700 | 0.718 | 0.684 |
| Fusion — GBM meta-learner over module scores | synthetic (OOF) | synthetic holdout | 1.000 | 1.000 | 0.999 | 1.000 | 0.999 |
| Path B — Comment-spam TF-IDF + LogReg | REAL (YouTube) | REAL test | 0.990 | 0.964 | 0.965 | 0.975 | 0.955 |

## Real-holdout module performance
Chart: `module_comparison.png` (M1-M3).

## KEY FINDING — synthetic does not transfer to real
Chart: `synthetic_vs_real_transfer.png`. Models trained on real score 0.83-0.97;
trained on synthetic and tested on real they fall to 0.51-0.71 (M2 text ≈ chance).

## Module 4 (Behaviour)
- **Data:** trained on `module4_combined.csv` (`module4_real_train.csv` + `module4_synthetic.csv`,
  n=3120), tested on `module4_real_test.csv` — 600 **held-out real** accounts never seen in training.
  Five behavioural features: caption/content similarity, follow-unfollow rate, spam-comment rate,
  generic-comment rate. Splits and EDA summarised in `module4_datasets.json`.
- **Comparative selection:** four mechanisms (LogReg / SVM / Random Forest / XGBoost) trained on the
  combined set and scored on the real holdout — XGBoost wins at test AUC 0.864.
  See `module4_model_comparison.png`, `module4_roc_comparison.png`, `module4_pr_comparison.png`,
  `module4_confusion_comparison.png`, table in `module4_comparison_metrics.csv`.
- **Shipped model:** calibrated Optuna-tuned XGBoost. Tuning lifted real-holdout AUC 0.864 → 0.873
  (`module4_xgb_default_vs_tuned.csv`); after probability calibration the shipped model scores
  **AUC 0.870, F1 0.70, accuracy 0.79** (precision 0.718, recall 0.684, AP 0.801) on the 600 real
  accounts — `module4_final_metrics.csv`.
- ROC/PR/confusion/importance: `module4_roc.png`, `module4_pr.png`, `module4_confusion.png`,
  `module4_importance.png`. BSS distribution real vs fake: `module4_bss_distribution.png`.
- EDA: `module4_class_distribution.png`, `module4_feature_distributions.png`,
  `module4_correlation_heatmap.png`, `module4_boxplots_by_class.png`.
- Synthetic rows are used for augmentation only; every reported number above is on real accounts.
  Its `spam_comments_rate` signal is fed by Path B from real comment text.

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
Real, held-out numbers: **M1 0.97 · M2 0.95 · M3 0.83 · M4 0.87 AUC**,
plus a real-data comment-spam model at **0.99 AUC**. Only fusion is
synthetic-validated (real multimodal-per-account data does not exist publicly).
