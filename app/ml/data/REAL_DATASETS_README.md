# Real + Combined Module Datasets

Built from the real datasets you uploaded, harmonised into the four-module schema.
Reproduce with: `python build_real_datasets.py`

## Files per module
- `module{1,2,3}_real.csv` — **real rows only**, with a `data_source` column
- `module{1,2,3,4}_combined.csv` — real + synthetic, `data_source` tagged
- Module 4: `module4_combined.csv` is **synthetic only** (no real source exists for its schema)

## Real data sources (what's actually real now)
| Source | Platform | Rows | Feeds |
|---|---|---|---|
| Cresci Twitter (`real_users`/`fake_users`, E13 genuine / INT fake-followers) | Twitter | 5,000 | M1, **M2 (real bio text)**, M3 |
| InstaFake | Instagram | 2,594 | M1, M2, M3 |
| IG fake-spammer (`train`/`test`) | Instagram | 696 | M1, M2, M3 |
| IG final-v1 | Instagram | 785 | M2, M3 |

Real rows per module: **M1 8,290 · M2 9,075 · M3 9,075 · M4 0.**

## THE KEY FINDING — put this in your report
Trained on **synthetic only**, tested on **real** (domain transfer) vs. **real-only** 5-fold CV:

| Module | real-only CV AUC | synthetic→real transfer AUC |
|---|---|---|
| M1 metadata | 0.964 | 0.692 |
| M2 text/NLP | 0.849 | **0.509 (≈ random)** |
| M3 layout | 0.806 | 0.593 |

**Interpretation:** a model trained on the synthetic data collapses on real accounts (M2 text is no better than chance). The real data is highly learnable on its own. This is empirical proof that (a) the synthetic-only numbers reported earlier (~0.99) were an artefact, and (b) the real data was necessary. It's a genuine, defensible research result.

## How to use these (methodology)
1. **Train on real** (or real+synthetic combined), **always evaluate on a held-out real split.** Never report synthetic-only performance as real-world performance.
2. Use `data_source` to control experiments: real-only, synthetic-augmented, or per-platform (`platform` column). If you augment with synthetic, verify it *helps* the real holdout — if transfer AUC is low (M2/M3), synthetic augmentation may hurt.
3. Keep the global train/test split fixed before any training.

## Caveats (disclose these)
- **Cross-platform mixing:** real rows are Twitter + Instagram; your target adds Facebook (no real FB source was reachable). `platform` lets you stratify.
- **Cresci numeric columns are pre-scaled floats** (not raw counts). Fake/real signal is intact (fake-followers are dormant), but don't interpret absolute magnitudes.
- **Coverage is partial per module** — real sources fill mapped columns; unmapped columns are NaN (models impute). E.g. M3 has real pic/cover-photo/location/privacy/highlights but no real `pinned_posts`/`video_count`.
- **TwiBot-20 sample was excluded** — it has no label field, so it isn't trainable. (Its profiles/tweets duplicate what the labeled Cresci set already provides.)
- **Module 4 stays synthetic.** No uploaded source carries spam/generic-comment rates or caption similarity. Its real signal comes from the **Path B comment-spam model** (`comment_spam/`), which computes `spam_comments_rate` from real comment text when available.

## Not reachable / still missing (real M4 behaviour)
Fakebook (real Facebook behaviour) was paper-only — no downloadable file — so Module 4 has no real behavioural source. Options: adopt a behaviour proxy from the Cresci activity fields (statuses/age, favourites) as a redefined M4, or rely on Path B for the spam-rate feature. Say so explicitly in the limitations section.
