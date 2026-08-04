"""
preprocess_module4.py
---------------------
STEP 1.5 of the Module 4 pipeline - Preprocessing.

Purpose:
    Load the real behavioural dataset (module4_real.csv) and apply
    a clean, documented preprocessing pipeline:

        1. Remove duplicate rows
        2. Handle missing values (imputation with median for numeric features)
        3. Handle outliers (capping at 1.5 * IQR)
        4. Save the cleaned dataset

    Also generates comparison reports and visualizations showing
    before/after preprocessing.

Usage:
    python preprocess_module4.py

Expected input:
    app/ml/data/module4_real.csv

Output:
    app/ml/data/module4_real_clean.csv
    app/ml/results/preprocessing/
"""

import os
import logging
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
log = logging.getLogger(__name__)

# Paths
DATA_DIR = "data"
RESULTS_DIR = "results"
PREPROCESS_DIR = os.path.join(RESULTS_DIR, "preprocessing")
INPUT_FILE = os.path.join(DATA_DIR, "module4_real.csv")
OUTPUT_FILE = os.path.join(DATA_DIR, "module4_real_clean.csv")

# Feature columns (ML features only)
FEATURES = [
    "caption_similarity_score",
    "content_similarity_score",
    "follow_unfollow_rate",
    "spam_comments_rate",
    "generic_comment_rate",
]
TARGET = "is_fake"
METADATA_COLS = ["platform", "data_source"]


def ensure_dirs() -> None:
    """Create required directories."""
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(PREPROCESS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)


def load_data() -> pd.DataFrame:
    """Load the real behavioural dataset."""
    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(f"Could not find {INPUT_FILE}")
    df = pd.read_csv(INPUT_FILE)
    log.info(f"Loaded {len(df)} rows, {len(df.columns)} columns")
    return df


# ==================== Preprocessing Functions ====================

def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate rows."""
    before = len(df)
    df = df.drop_duplicates()
    after = len(df)
    log.info(f"Duplicates removed: {before - after} rows")
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing values in feature columns.
    
    Strategy:
        - Numeric features: median imputation
        - Target (is_fake): drop rows (shouldn't happen)
        - Metadata (platform, data_source): most frequent imputation
    """
    df_clean = df.copy()
    
    # Check missing in target
    target_missing = df_clean[TARGET].isnull().sum()
    if target_missing > 0:
        log.warning(f"Dropping {target_missing} rows with missing target")
        df_clean = df_clean.dropna(subset=[TARGET])
    
    # Impute numeric features with median
    for col in FEATURES:
        if col in df_clean.columns:
            missing = df_clean[col].isnull().sum()
            if missing > 0:
                median_val = df_clean[col].median()
                df_clean[col] = df_clean[col].fillna(median_val)
                log.info(f"  {col}: imputed {missing} missing values with median={median_val:.4f}")
    
    # Impute metadata with mode
    for col in METADATA_COLS:
        if col in df_clean.columns:
            missing = df_clean[col].isnull().sum()
            if missing > 0:
                mode_val = df_clean[col].mode()[0]
                df_clean[col] = df_clean[col].fillna(mode_val)
                log.info(f"  {col}: imputed {missing} missing values with mode='{mode_val}'")
    
    return df_clean


def handle_outliers(df: pd.DataFrame, method: str = "cap") -> pd.DataFrame:
    """
    Handle outliers using IQR method.
    
    Args:
        method: 'cap' (winsorize) or 'remove'
    """
    df_clean = df.copy()
    outliers_count = {}
    
    for col in FEATURES:
        if col not in df_clean.columns:
            continue
            
        series = df_clean[col]
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        
        # Count outliers before handling
        n_outliers = ((series < lower) | (series > upper)).sum()
        outliers_count[col] = n_outliers
        
        if method == "cap":
            # Cap (winsorize) outliers
            df_clean[col] = series.clip(lower=lower, upper=upper)
            log.info(f"  {col}: capped {n_outliers} outliers (bounds: {lower:.4f}, {upper:.4f})")
        elif method == "remove":
            # Remove outliers
            mask = (series >= lower) & (series <= upper)
            df_clean = df_clean[mask]
            log.info(f"  {col}: removed {n_outliers} outliers")
    
    if method == "remove":
        log.info(f"Total rows after removing outliers: {len(df_clean)}")
    
    return df_clean


def save_dataset(df: pd.DataFrame, filepath: str) -> None:
    """Save the preprocessed dataset."""
    df.to_csv(filepath, index=False)
    log.info(f"Saved preprocessed dataset to {filepath}")
    log.info(f"  Shape: {df.shape}")
    log.info(f"  Columns: {list(df.columns)}")


# ==================== Visualization Functions ====================

def plot_comparison_histograms(df_before: pd.DataFrame, df_after: pd.DataFrame) -> None:
    """
    Create before/after histograms for each feature.
    """
    features = [f for f in FEATURES if f in df_before.columns and f in df_after.columns]
    n_features = len(features)
    
    fig, axes = plt.subplots(n_features, 2, figsize=(14, 4 * n_features))
    if n_features == 1:
        axes = axes.reshape(1, -1)
    
    for i, col in enumerate(features):
        # Before
        ax = axes[i, 0]
        ax.hist(df_before[col].dropna(), bins=30, color='#4A90D9', alpha=0.7)
        ax.set_title(f"{col} - BEFORE")
        ax.set_xlabel(col)
        ax.set_ylabel("Count")
        
        # After
        ax = axes[i, 1]
        ax.hist(df_after[col].dropna(), bins=30, color='#2ECC71', alpha=0.7)
        ax.set_title(f"{col} - AFTER")
        ax.set_xlabel(col)
        ax.set_ylabel("Count")
    
    plt.suptitle("Feature Distributions: Before vs After Preprocessing", fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(PREPROCESS_DIR, "preprocess_histograms.png"), dpi=150)
    plt.close()
    log.info(f"  Saved: preprocess_histograms.png")


def plot_comparison_boxplots(df_before: pd.DataFrame, df_after: pd.DataFrame) -> None:
    """
    Create before/after boxplots for each feature.
    """
    features = [f for f in FEATURES if f in df_before.columns and f in df_after.columns]
    n_features = len(features)
    
    fig, axes = plt.subplots(n_features, 2, figsize=(14, 4 * n_features))
    if n_features == 1:
        axes = axes.reshape(1, -1)
    
    for i, col in enumerate(features):
        # Before
        ax = axes[i, 0]
        bp1 = ax.boxplot(df_before[col].dropna(), patch_artist=True)
        bp1['boxes'][0].set_facecolor('#4A90D9')
        ax.set_title(f"{col} - BEFORE")
        ax.set_ylabel(col)
        
        # After
        ax = axes[i, 1]
        bp2 = ax.boxplot(df_after[col].dropna(), patch_artist=True)
        bp2['boxes'][0].set_facecolor('#2ECC71')
        ax.set_title(f"{col} - AFTER")
        ax.set_ylabel(col)
    
    plt.suptitle("Boxplots: Before vs After Preprocessing", fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(PREPROCESS_DIR, "preprocess_boxplots.png"), dpi=150)
    plt.close()
    log.info(f"  Saved: preprocess_boxplots.png")


def plot_comparison_summary(df_before: pd.DataFrame, df_after: pd.DataFrame) -> None:
    """
    Create a summary table visualization showing before/after statistics.
    """
    features = [f for f in FEATURES if f in df_before.columns and f in df_after.columns]
    
    # Prepare data for summary plot
    before_stats = df_before[features].describe().T
    after_stats = df_after[features].describe().T
    
    # Create a figure with text table
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.axis('off')
    
    # Build table data
    table_data = []
    table_data.append(["Feature", "Status", "Count", "Mean", "Std", "Min", "25%", "50%", "75%", "Max"])
    
    for col in features:
        before = before_stats.loc[col]
        after = after_stats.loc[col]
        table_data.append([
            col, "Before",
            f"{before['count']:.0f}",
            f"{before['mean']:.4f}", f"{before['std']:.4f}",
            f"{before['min']:.4f}", f"{before['25%']:.4f}",
            f"{before['50%']:.4f}", f"{before['75%']:.4f}",
            f"{before['max']:.4f}"
        ])
        table_data.append([
            col, "After",
            f"{after['count']:.0f}",
            f"{after['mean']:.4f}", f"{after['std']:.4f}",
            f"{after['min']:.4f}", f"{after['25%']:.4f}",
            f"{after['50%']:.4f}", f"{after['75%']:.4f}",
            f"{after['max']:.4f}"
        ])
    
    # Create table
    table = ax.table(cellText=table_data, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 1.5)
    
    # Color header
    for i in range(len(table_data[0])):
        table[(0, i)].set_facecolor('#2C3E50')
        table[(0, i)].set_text_props(color='white', fontweight='bold')
    
    plt.title("Feature Statistics: Before vs After Preprocessing", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(PREPROCESS_DIR, "preprocess_stats_table.png"), dpi=150)
    plt.close()
    log.info(f"  Saved: preprocess_stats_table.png")


def plot_duplicate_comparison(df_before: pd.DataFrame, df_after: pd.DataFrame) -> None:
    """
    Create a bar chart showing duplicates removed.
    """
    before_dup = df_before.duplicated().sum()
    after_dup = df_after.duplicated().sum()
    
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(["Before", "After"], [before_dup, after_dup], color=['#E74C3C', '#2ECC71'])
    
    ax.set_title("Duplicate Rows Removed")
    ax.set_ylabel("Number of Duplicate Rows")
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{int(height)}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig(os.path.join(PREPROCESS_DIR, "preprocess_duplicates.png"), dpi=150)
    plt.close()
    log.info(f"  Saved: preprocess_duplicates.png")


def plot_missing_comparison(df_before: pd.DataFrame, df_after: pd.DataFrame) -> None:
    """
    Create a bar chart showing missing values before/after.
    """
    before_missing = df_before[FEATURES + [TARGET]].isnull().sum()
    after_missing = df_after[FEATURES + [TARGET]].isnull().sum()
    
    fig, ax = plt.subplots(figsize=(10, 5))
    
    x = np.arange(len(FEATURES) + 1)  # +1 for target
    width = 0.35
    
    bars1 = ax.bar(x - width/2, before_missing.values, width, label='Before', color='#E74C3C')
    bars2 = ax.bar(x + width/2, after_missing.values, width, label='After', color='#2ECC71')
    
    ax.set_title("Missing Values: Before vs After Preprocessing")
    ax.set_ylabel("Number of Missing Values")
    ax.set_xticks(x)
    ax.set_xticklabels(FEATURES + [TARGET])
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(PREPROCESS_DIR, "preprocess_missing.png"), dpi=150)
    plt.close()
    log.info(f"  Saved: preprocess_missing.png")


def plot_class_distribution_comparison(df_before: pd.DataFrame, df_after: pd.DataFrame) -> None:
    """
    Compare class distribution before/after.
    """
    before_dist = df_before[TARGET].value_counts().sort_index()
    after_dist = df_after[TARGET].value_counts().sort_index()
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Before
    axes[0].bar([0, 1], before_dist.values, color=['#55A868', '#C44E52'])
    axes[0].set_title(f"BEFORE (Total: {len(df_before)})")
    axes[0].set_xlabel("is_fake")
    axes[0].set_ylabel("Count")
    axes[0].set_xticks([0, 1])
    
    # After
    axes[1].bar([0, 1], after_dist.values, color=['#55A868', '#C44E52'])
    axes[1].set_title(f"AFTER (Total: {len(df_after)})")
    axes[1].set_xlabel("is_fake")
    axes[1].set_ylabel("Count")
    axes[1].set_xticks([0, 1])
    
    plt.suptitle("Class Distribution: Before vs After Preprocessing", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(PREPROCESS_DIR, "preprocess_class_distribution.png"), dpi=150)
    plt.close()
    log.info(f"  Saved: preprocess_class_distribution.png")


# ==================== Main Function ====================

def main() -> None:
    """Run the preprocessing pipeline."""
    log.info("=" * 60)
    log.info("MODULE 4 - PREPROCESSING PIPELINE")
    log.info("=" * 60)
    
    ensure_dirs()
    
    # 1. Load data
    df_before = load_data()
    log.info(f"Initial shape: {df_before.shape}")
    
    # 2. Remove duplicates
    df = remove_duplicates(df_before)
    
    # 3. Handle missing values
    df = handle_missing_values(df)
    
    # 4. Handle outliers (capping method)
    df = handle_outliers(df, method="cap")
    
    # 5. Save the preprocessed dataset
    save_dataset(df, OUTPUT_FILE)
    
    # 6. Generate comparison visualizations
    log.info("\nGenerating before/after comparison figures...")
    plot_comparison_histograms(df_before, df)
    plot_comparison_boxplots(df_before, df)
    plot_comparison_summary(df_before, df)
    plot_duplicate_comparison(df_before, df)
    plot_missing_comparison(df_before, df)
    plot_class_distribution_comparison(df_before, df)
    
    # 7. Summary
    log.info("\n" + "=" * 60)
    log.info("PREPROCESSING COMPLETE")
    log.info("=" * 60)
    log.info(f"Original rows: {len(df_before)}")
    log.info(f"Cleaned rows:  {len(df)}")
    log.info(f"Rows removed:  {len(df_before) - len(df)}")
    log.info(f"\nOutput files:")
    log.info(f"  - Clean dataset: {OUTPUT_FILE}")
    log.info(f"  - Figures: {PREPROCESS_DIR}/")
    log.info("\nNext step: Run 'python split_module4.py' to create train/test splits.")


if __name__ == "__main__":
    main()