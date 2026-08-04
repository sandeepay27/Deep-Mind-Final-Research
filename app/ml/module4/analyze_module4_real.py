"""
analyze_module4_real.py
------------------------
STEP 1 of the Module 4 pipeline.

Purpose:
    Load ONLY the real behavioural dataset (module4_real.csv) and produce a
    focused exploratory data analysis (EDA): missing values, duplicates,
    outliers, statistics, correlations, class balance.

    All numeric findings print to the console/log only (no CSV files are
    saved). Only the MOST USEFUL images are saved, combined into grids
    instead of one image per feature, to avoid clutter:

        1. module4_feature_distributions.png
           - Histogram of every feature, split by is_fake (real vs fake),
             in one grid. Shows whether classes actually separate.

        2. module4_boxplots_by_class.png
           - Boxplot of every feature, split by is_fake, in one grid.
             Shows outliers AND class differences together.

        3. module4_correlation_heatmap.png
           - Correlation between features and is_fake.

        4. module4_class_distribution.png
           - Real vs fake class balance.

    This script does NOT split data and does NOT generate synthetic data.
    Those are Step 2 and Step 3.

Run from inside app/ml/:
    python analyze_module4_real.py

Expected input:
    app/ml/data/module4_real.csv
"""

import os
import logging
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
log = logging.getLogger(__name__)

DATA_PATH = os.path.join("data", "module4_real.csv")
RESULTS_DIR = "results"
PREFIX = "module4_"

# These are the ONLY columns used as ML features later.
# platform and data_source are metadata, is_fake is the target.
FEATURES = [
    "caption_similarity_score",
    "content_similarity_score",
    "follow_unfollow_rate",
    "spam_comments_rate",
    "generic_comment_rate",
]
TARGET = "is_fake"


def ensure_results_dir() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)


def load_data() -> pd.DataFrame:
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Could not find {DATA_PATH}. Make sure module4_real.csv is inside app/ml/data/"
        )
    df = pd.read_csv(DATA_PATH)
    log.info(f"Loaded {len(df)} rows, {len(df.columns)} columns from {DATA_PATH}")
    return df


# ---------------- Console-only numeric findings ----------------

def log_basic_summary(df: pd.DataFrame) -> None:
    log.info("--- Column dtypes & null counts ---")
    for col in df.columns:
        n_null = df[col].isnull().sum()
        pct = round(n_null / len(df) * 100, 2)
        log.info(f"{col:30s} dtype={str(df[col].dtype):10s} nulls={n_null} ({pct}%)")


def log_duplicates(df: pd.DataFrame) -> None:
    n_dup = df.duplicated().sum()
    log.info(f"Duplicate rows: {n_dup}")


def log_descriptive_stats(df: pd.DataFrame) -> None:
    log.info("--- Descriptive statistics (features only) ---")
    log.info("\n" + df[FEATURES].describe().T.to_string())


def log_outliers(df: pd.DataFrame) -> None:
    log.info("--- Outlier counts (IQR method) ---")
    for col in FEATURES:
        series = df[col].dropna()
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_outliers = ((series < lower) | (series > upper)).sum()
        pct = round(n_outliers / len(series) * 100, 2)
        log.info(f"{col:30s} bounds=({lower:.3f}, {upper:.3f}) outliers={n_outliers} ({pct}%)")


def log_class_distribution(df: pd.DataFrame) -> pd.DataFrame:
    dist = df[TARGET].value_counts().reset_index()
    dist.columns = ["is_fake", "count"]
    dist["pct"] = (dist["count"] / len(df) * 100).round(2)
    log.info("--- Class distribution (is_fake) ---")
    log.info("\n" + dist.to_string(index=False))
    return dist


def compute_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    corr = df[FEATURES + [TARGET]].corr()
    log.info("--- Correlation with is_fake ---")
    log.info("\n" + corr[TARGET].drop(TARGET).to_string())
    return corr


def log_mean_by_class(df: pd.DataFrame) -> None:
    means = df.groupby(TARGET)[FEATURES].mean()
    log.info("--- Mean feature value by class ---")
    log.info("\n" + means.to_string())


# ---------------- The only 4 images this script saves ----------------

def plot_feature_distributions(df: pd.DataFrame) -> None:
    """One grid: histogram of each feature, split by class (real vs fake)."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()

    for i, col in enumerate(FEATURES):
        ax = axes[i]
        real_vals = df.loc[df[TARGET] == 0, col].dropna()
        fake_vals = df.loc[df[TARGET] == 1, col].dropna()
        ax.hist(real_vals, bins=25, alpha=0.6, label="Real (0)", color="#55A868")
        ax.hist(fake_vals, bins=25, alpha=0.6, label="Fake (1)", color="#C44E52")
        ax.set_title(col)
        ax.legend(fontsize=8)

    axes[-1].axis("off")  # 6th grid cell unused (only 5 features)
    fig.suptitle("Feature Distributions by Class", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, f"{PREFIX}feature_distributions.png"))
    plt.close()


def plot_boxplots_by_class(df: pd.DataFrame) -> None:
    """One grid: boxplot of each feature, split by class (real vs fake)."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()

    for i, col in enumerate(FEATURES):
        ax = axes[i]
        real_vals = df.loc[df[TARGET] == 0, col].dropna()
        fake_vals = df.loc[df[TARGET] == 1, col].dropna()
        try:
            ax.boxplot([real_vals, fake_vals], tick_labels=["Real", "Fake"])
        except TypeError:
            # Older matplotlib versions use 'labels' instead of 'tick_labels'
            ax.boxplot([real_vals, fake_vals], labels=["Real", "Fake"])
        ax.set_title(col)

    axes[-1].axis("off")
    fig.suptitle("Boxplots by Class (outliers + class spread)", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, f"{PREFIX}boxplots_by_class.png"))
    plt.close()


def plot_correlation_heatmap(corr: pd.DataFrame) -> None:
    plt.figure(figsize=(7, 6))
    im = plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar(im)
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
    plt.yticks(range(len(corr.columns)), corr.columns)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, f"{PREFIX}correlation_heatmap.png"))
    plt.close()


def plot_class_distribution(dist: pd.DataFrame) -> None:
    plt.figure(figsize=(5, 4))
    plt.bar(dist["is_fake"].astype(str), dist["count"], color=["#55A868", "#C44E52"])
    plt.title("Class Distribution (is_fake)")
    plt.xlabel("is_fake")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, f"{PREFIX}class_distribution.png"))
    plt.close()


def main() -> None:
    ensure_results_dir()
    df = load_data()

    # All numeric findings go to the console/log only.
    log_basic_summary(df)
    log_duplicates(df)
    log_descriptive_stats(df)
    log_outliers(df)
    dist = log_class_distribution(df)
    corr = compute_correlation_matrix(df)
    log_mean_by_class(df)

    # Only the 4 most useful images are saved.
    plot_feature_distributions(df)
    plot_boxplots_by_class(df)
    plot_correlation_heatmap(corr)
    plot_class_distribution(dist)

    log.info("Done. 4 image files saved in 'results/', all prefixed with 'module4_':")
    log.info("  module4_feature_distributions.png")
    log.info("  module4_boxplots_by_class.png")
    log.info("  module4_correlation_heatmap.png")
    log.info("  module4_class_distribution.png")


if __name__ == "__main__":
    main()