"""
generate_synthetic_module4.py
============================================================

MODULE 4 - CONDITIONAL GAUSSIAN COPULA SYNTHETIC DATA

Purpose
-------
Generate synthetic behavioural-account data using a
Conditional Gaussian Copula and validate whether the
synthetic data preserves the statistical characteristics
of the real training data.

IMPORTANT RESEARCH DESIGN
-------------------------
1. Synthetic data is generated ONLY from real training data.
2. Test data is NEVER used for synthetic generation.
3. Synthetic data is augmentation, NOT replacement.
4. Statistical validation compares REAL TRAINING vs SYNTHETIC.
5. Downstream ML validation must use an untouched TEST set.

OUTPUT DATA
-----------
data/module4_synthetic.csv
data/module4_combined.csv

OUTPUT VALIDATION
-----------------
results/synthetic_validation/
    01_feature_distributions.png
    02_feature_statistics.png
    03_correlation_comparison.png
    04_ks_test.png
    05_class_distribution.png

    group_counts.csv
    feature_statistics.csv
    correlation_comparison.csv
    ks_statistics.csv
    generation_summary.txt
"""

# ============================================================
# IMPORTS
# ============================================================

import os
import logging
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import norm, rankdata, ks_2samp
from sklearn.impute import SimpleImputer


# ============================================================
# SETTINGS
# ============================================================

warnings.filterwarnings("ignore")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

log = logging.getLogger(__name__)


# ============================================================
# PATHS
# ============================================================

DATA_DIR = "data"

RESULTS_DIR = "results"

VALIDATION_DIR = os.path.join(
    RESULTS_DIR,
    "synthetic_validation"
)

INPUT_FILE = os.path.join(
    DATA_DIR,
    "module4_real_train.csv"
)

SYNTHETIC_FILE = os.path.join(
    DATA_DIR,
    "module4_synthetic.csv"
)

COMBINED_FILE = os.path.join(
    DATA_DIR,
    "module4_combined.csv"
)


# ============================================================
# RANDOM STATE
# ============================================================

RANDOM_STATE = 42


# ============================================================
# COLUMNS
# ============================================================

PLATFORM_COLUMN = "platform"

TARGET = "is_fake"

FEATURES = [
    "caption_similarity_score",
    "content_similarity_score",
    "follow_unfollow_rate",
    "spam_comments_rate",
    "generic_comment_rate",
]


# ============================================================
# DISPLAY NAMES
# ============================================================

FEATURE_LABELS = {
    "caption_similarity_score":
        "Caption Similarity",

    "content_similarity_score":
        "Content Similarity",

    "follow_unfollow_rate":
        "Follow-Unfollow Rate",

    "spam_comments_rate":
        "Spam Comment Rate",

    "generic_comment_rate":
        "Generic Comment Rate",
}


# ============================================================
# SYNTHETIC DATA SETTINGS
# ============================================================

# Generate approximately 30% additional samples
# in every valid (platform, class) group.

SYNTHETIC_RATIO = 0.30

MIN_SYNTHETIC_PER_GROUP = 10

MAX_SYNTHETIC_RATIO = 1.00


# ============================================================
# COPULA SETTINGS
# ============================================================

CORRELATION_SHRINKAGE = 0.10

GAUSSIAN_CLIP = 0.999


# ============================================================
# FEATURE BOUNDS
# ============================================================

FEATURE_BOUNDS = {

    "caption_similarity_score":
        (0.0, 1.0),

    "content_similarity_score":
        (0.0, 1.0),

    "follow_unfollow_rate":
        (0.0, None),

    "spam_comments_rate":
        (0.0, None),

    "generic_comment_rate":
        (0.0, None),
}


# ============================================================
# CREATE DIRECTORIES
# ============================================================

def ensure_directories():

    os.makedirs(
        DATA_DIR,
        exist_ok=True
    )

    os.makedirs(
        RESULTS_DIR,
        exist_ok=True
    )

    os.makedirs(
        VALIDATION_DIR,
        exist_ok=True
    )


# ============================================================
# LOAD REAL TRAINING DATA
# ============================================================

def load_real_data():

    if not os.path.exists(INPUT_FILE):

        raise FileNotFoundError(
            f"\nCould not find:\n{INPUT_FILE}\n"
            f"\nCurrent directory:\n{os.getcwd()}\n"
        )

    df = pd.read_csv(
        INPUT_FILE
    )

    log.info(
        f"Loaded real training data: {len(df)} rows"
    )

    required_columns = (
        [PLATFORM_COLUMN]
        + FEATURES
        + [TARGET]
    )

    missing = [
        col
        for col in required_columns
        if col not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing required columns: {missing}"
        )

    # --------------------------------------------------------
    # Target
    # --------------------------------------------------------

    df[TARGET] = pd.to_numeric(
        df[TARGET],
        errors="coerce"
    )

    df = df.dropna(
        subset=[TARGET]
    ).copy()

    df[TARGET] = df[TARGET].astype(int)

    classes = sorted(
        df[TARGET].unique().tolist()
    )

    if classes != [0, 1]:

        raise ValueError(
            f"Expected classes [0, 1], found {classes}"
        )

    # --------------------------------------------------------
    # Features
    # --------------------------------------------------------

    for feature in FEATURES:

        df[feature] = pd.to_numeric(
            df[feature],
            errors="coerce"
        )

    # --------------------------------------------------------
    # Platform
    # --------------------------------------------------------

    df[PLATFORM_COLUMN] = (
        df[PLATFORM_COLUMN]
        .fillna("Unknown")
        .astype(str)
    )

    # --------------------------------------------------------
    # IMPORTANT:
    # Explicitly mark source
    # --------------------------------------------------------

    df["data_source"] = "real"

    log.info("")
    log.info("REAL TRAINING DATA")

    log.info(
        f"Total rows : {len(df)}"
    )

    log.info(
        f"Real      : {(df[TARGET] == 0).sum()}"
    )

    log.info(
        f"Fake      : {(df[TARGET] == 1).sum()}"
    )

    return df.reset_index(
        drop=True
    )


# ============================================================
# FEATURE PREPARATION
# ============================================================

def prepare_feature_matrix(df):

    imputer = SimpleImputer(
        strategy="median"
    )

    X = imputer.fit_transform(
        df[FEATURES]
    )

    return X, imputer


# ============================================================
# GAUSSIAN COPULA TRANSFORMATION
# ============================================================

def empirical_gaussian_transform(X):

    X = np.asarray(
        X,
        dtype=float
    )

    n, d = X.shape

    Z = np.zeros_like(X)

    for j in range(d):

        column = X[:, j]

        ranks = rankdata(
            column,
            method="average"
        )

        probabilities = (
            ranks - 0.5
        ) / n

        probabilities = np.clip(
            probabilities,
            1e-6,
            1 - 1e-6
        )

        Z[:, j] = norm.ppf(
            probabilities
        )

    return Z


# ============================================================
# STABLE CORRELATION MATRIX
# ============================================================

def stable_correlation_matrix(Z):

    if len(Z) < 3:

        return np.eye(
            Z.shape[1]
        )

    correlation = np.corrcoef(
        Z,
        rowvar=False
    )

    correlation = np.nan_to_num(
        correlation,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    np.fill_diagonal(
        correlation,
        1.0
    )

    identity = np.eye(
        correlation.shape[0]
    )

    correlation = (
        (1.0 - CORRELATION_SHRINKAGE)
        * correlation
        +
        CORRELATION_SHRINKAGE
        * identity
    )

    eigenvalues, eigenvectors = np.linalg.eigh(
        correlation
    )

    eigenvalues = np.maximum(
        eigenvalues,
        1e-6
    )

    correlation = (
        eigenvectors
        @ np.diag(eigenvalues)
        @ eigenvectors.T
    )

    diagonal = np.sqrt(
        np.diag(correlation)
    )

    correlation = (
        correlation
        / np.outer(
            diagonal,
            diagonal
        )
    )

    np.fill_diagonal(
        correlation,
        1.0
    )

    return correlation


# ============================================================
# EMPIRICAL INVERSE CDF
# ============================================================

def empirical_inverse_cdf(
    original_values,
    probabilities
):

    values = np.asarray(
        original_values,
        dtype=float
    )

    values = values[
        np.isfinite(values)
    ]

    if len(values) == 0:

        return np.zeros(
            len(probabilities)
        )

    values = np.sort(
        values
    )

    unique_values = np.unique(
        values
    )

    if len(unique_values) == 1:

        return np.full(
            len(probabilities),
            unique_values[0]
        )

    empirical_p = np.linspace(
        0.0,
        1.0,
        len(values)
    )

    probabilities = np.clip(
        probabilities,
        0.0,
        1.0
    )

    return np.interp(
        probabilities,
        empirical_p,
        values
    )


# ============================================================
# GENERATE ONE GROUP
# ============================================================

def generate_group_samples(
    group_df,
    n_samples,
    rng
):

    if n_samples <= 0:

        return pd.DataFrame()

    if len(group_df) < 5:

        log.warning(
            f"Skipping group with only "
            f"{len(group_df)} rows."
        )

        return pd.DataFrame()

    X, _ = prepare_feature_matrix(
        group_df
    )

    Z = empirical_gaussian_transform(
        X
    )

    correlation = stable_correlation_matrix(
        Z
    )

    generated_Z = rng.multivariate_normal(
        mean=np.zeros(
            len(FEATURES)
        ),
        cov=correlation,
        size=n_samples
    )

    lower = norm.ppf(
        1.0 - GAUSSIAN_CLIP
    )

    upper = norm.ppf(
        GAUSSIAN_CLIP
    )

    generated_Z = np.clip(
        generated_Z,
        lower,
        upper
    )

    generated_P = norm.cdf(
        generated_Z
    )

    generated_X = np.zeros_like(
        generated_P
    )

    for j, feature in enumerate(FEATURES):

        generated_X[:, j] = (
            empirical_inverse_cdf(
                X[:, j],
                generated_P[:, j]
            )
        )

    synthetic = pd.DataFrame(
        generated_X,
        columns=FEATURES
    )

    # --------------------------------------------------------
    # Apply realistic boundaries
    # --------------------------------------------------------

    for feature in FEATURES:

        lower_bound, upper_bound = (
            FEATURE_BOUNDS[feature]
        )

        if lower_bound is not None:

            synthetic[feature] = (
                synthetic[feature]
                .clip(lower=lower_bound)
            )

        if upper_bound is not None:

            synthetic[feature] = (
                synthetic[feature]
                .clip(upper=upper_bound)
            )

    # --------------------------------------------------------
    # Remove invalid values
    # --------------------------------------------------------

    synthetic = synthetic.replace(
        [np.inf, -np.inf],
        np.nan
    )

    synthetic = synthetic.fillna(
        group_df[FEATURES].median()
    )

    return synthetic


# ============================================================
# CALCULATE SYNTHETIC TARGETS
# ============================================================

def calculate_targets(real_df):

    targets = {}

    group_counts = (
        real_df
        .groupby(
            [PLATFORM_COLUMN, TARGET]
        )
        .size()
        .to_dict()
    )

    platforms = sorted(
        real_df[PLATFORM_COLUMN]
        .unique()
    )

    for platform in platforms:

        for class_label in [0, 1]:

            key = (
                platform,
                class_label
            )

            count = int(
                group_counts.get(
                    key,
                    0
                )
            )

            if count < 5:

                targets[key] = 0
                continue

            requested = int(
                round(
                    count
                    * SYNTHETIC_RATIO
                )
            )

            requested = max(
                requested,
                MIN_SYNTHETIC_PER_GROUP
            )

            maximum = int(
                np.floor(
                    count
                    * MAX_SYNTHETIC_RATIO
                )
            )

            requested = min(
                requested,
                maximum
            )

            targets[key] = requested

    return targets


# ============================================================
# GENERATE ALL SYNTHETIC DATA
# ============================================================

def generate_synthetic_data(real_df):

    log.info("")
    log.info("=" * 70)
    log.info("GENERATING SYNTHETIC DATA")
    log.info("=" * 70)

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    targets = calculate_targets(
        real_df
    )

    synthetic_parts = []

    for key, n_samples in targets.items():

        platform, class_label = key

        if n_samples <= 0:

            continue

        group_df = real_df[
            (real_df[PLATFORM_COLUMN] == platform)
            &
            (real_df[TARGET] == class_label)
        ].copy()

        log.info(
            f"{platform} | "
            f"class={class_label} | "
            f"real={len(group_df)} | "
            f"synthetic={n_samples}"
        )

        try:

            generated = generate_group_samples(
                group_df,
                n_samples,
                rng
            )

            if generated.empty:

                continue

            generated[
                PLATFORM_COLUMN
            ] = platform

            generated[
                TARGET
            ] = class_label

            # ------------------------------------------------
            # IMPORTANT:
            # Synthetic must be labelled synthetic
            # ------------------------------------------------

            generated[
                "data_source"
            ] = "synthetic"

            synthetic_parts.append(
                generated
            )

        except Exception as exc:

            log.exception(
                f"Generation failed for {key}: {exc}"
            )

    if not synthetic_parts:

        raise RuntimeError(
            "No synthetic data generated."
        )

    synthetic = pd.concat(
        synthetic_parts,
        ignore_index=True
    )

    # --------------------------------------------------------
    # Remove exact duplicate rows
    # --------------------------------------------------------

    before = len(synthetic)

    synthetic = synthetic.drop_duplicates(
        subset=(
            [PLATFORM_COLUMN]
            + FEATURES
            + [TARGET]
        )
    )

    duplicates_removed = (
        before - len(synthetic)
    )

    log.info(
        f"Exact duplicates removed: "
        f"{duplicates_removed}"
    )

    synthetic = synthetic.sample(
        frac=1.0,
        random_state=RANDOM_STATE
    ).reset_index(
        drop=True
    )

    return synthetic


# ============================================================
# GROUP COUNT VALIDATION
# ============================================================

def validate_group_counts(
    real_df,
    synthetic_df
):

    real_counts = (
        real_df
        .groupby(
            [PLATFORM_COLUMN, TARGET]
        )
        .size()
        .rename("real_count")
    )

    synthetic_counts = (
        synthetic_df
        .groupby(
            [PLATFORM_COLUMN, TARGET]
        )
        .size()
        .rename("synthetic_count")
    )

    result = pd.concat(
        [
            real_counts,
            synthetic_counts
        ],
        axis=1
    ).fillna(0)

    result["real_count"] = (
        result["real_count"]
        .astype(int)
    )

    result["synthetic_count"] = (
        result["synthetic_count"]
        .astype(int)
    )

    result["combined_count"] = (
        result["real_count"]
        +
        result["synthetic_count"]
    )

    result.reset_index().to_csv(
        os.path.join(
            VALIDATION_DIR,
            "group_counts.csv"
        ),
        index=False
    )

    return result


# ============================================================
# FEATURE STATISTICS
# ============================================================

def calculate_feature_statistics(
    real_df,
    synthetic_df
):

    rows = []

    for feature in FEATURES:

        real_values = (
            real_df[feature]
            .dropna()
            .astype(float)
        )

        synthetic_values = (
            synthetic_df[feature]
            .dropna()
            .astype(float)
        )

        rows.append({

            "feature":
                FEATURE_LABELS[feature],

            "real_mean":
                real_values.mean(),

            "synthetic_mean":
                synthetic_values.mean(),

            "real_median":
                real_values.median(),

            "synthetic_median":
                synthetic_values.median(),

            "real_std":
                real_values.std(),

            "synthetic_std":
                synthetic_values.std(),

            "real_min":
                real_values.min(),

            "synthetic_min":
                synthetic_values.min(),

            "real_max":
                real_values.max(),

            "synthetic_max":
                synthetic_values.max(),

        })

    result = pd.DataFrame(
        rows
    )

    result.to_csv(
        os.path.join(
            VALIDATION_DIR,
            "feature_statistics.csv"
        ),
        index=False
    )

    return result


# ============================================================
# KS TEST
# ============================================================

def calculate_ks_statistics(
    real_df,
    synthetic_df
):

    rows = []

    for feature in FEATURES:

        real_values = (
            real_df[feature]
            .dropna()
            .astype(float)
            .values
        )

        synthetic_values = (
            synthetic_df[feature]
            .dropna()
            .astype(float)
            .values
        )

        statistic, p_value = ks_2samp(
            real_values,
            synthetic_values
        )

        rows.append({

            "feature":
                FEATURE_LABELS[feature],

            "ks_statistic":
                statistic,

            "p_value":
                p_value,

            "distribution_similar":
                bool(statistic < 0.10)

        })

    result = pd.DataFrame(
        rows
    )

    result.to_csv(
        os.path.join(
            VALIDATION_DIR,
            "ks_statistics.csv"
        ),
        index=False
    )

    return result


# ============================================================
# CORRELATION COMPARISON
# ============================================================

def calculate_correlation_comparison(
    real_df,
    synthetic_df
):

    real_corr = (
        real_df[FEATURES]
        .corr()
    )

    synthetic_corr = (
        synthetic_df[FEATURES]
        .corr()
    )

    rows = []

    for i in range(
        len(FEATURES)
    ):

        for j in range(
            i + 1,
            len(FEATURES)
        ):

            feature_a = FEATURES[i]

            feature_b = FEATURES[j]

            real_value = real_corr.loc[
                feature_a,
                feature_b
            ]

            synthetic_value = synthetic_corr.loc[
                feature_a,
                feature_b
            ]

            rows.append({

                "feature_a":
                    FEATURE_LABELS[feature_a],

                "feature_b":
                    FEATURE_LABELS[feature_b],

                "real_correlation":
                    real_value,

                "synthetic_correlation":
                    synthetic_value,

                "absolute_difference":
                    abs(
                        real_value
                        -
                        synthetic_value
                    )

            })

    result = pd.DataFrame(
        rows
    )

    result.to_csv(
        os.path.join(
            VALIDATION_DIR,
            "correlation_comparison.csv"
        ),
        index=False
    )

    return result


# ============================================================
# IMAGE 1
# FEATURE DISTRIBUTIONS
# ============================================================

def plot_feature_distributions(
    real_df,
    synthetic_df
):

    fig, axes = plt.subplots(
        3,
        2,
        figsize=(13, 13)
    )

    axes = axes.flatten()

    for i, feature in enumerate(FEATURES):

        ax = axes[i]

        real_values = (
            real_df[feature]
            .dropna()
        )

        synthetic_values = (
            synthetic_df[feature]
            .dropna()
        )

        ax.hist(
            real_values,
            bins=25,
            alpha=0.55,
            label="Real",
            density=True
        )

        ax.hist(
            synthetic_values,
            bins=25,
            alpha=0.55,
            label="Synthetic",
            density=True
        )

        ax.set_title(
            FEATURE_LABELS[feature],
            fontsize=12,
            fontweight="bold"
        )

        ax.set_xlabel(
            "Value"
        )

        ax.set_ylabel(
            "Density"
        )

        ax.legend()

        ax.grid(
            alpha=0.2
        )

    # Remove unused sixth subplot

    axes[-1].axis(
        "off"
    )

    fig.suptitle(
        "Real vs Synthetic Feature Distributions",
        fontsize=16,
        fontweight="bold"
    )

    plt.tight_layout(
        rect=[0, 0, 1, 0.96]
    )

    output = os.path.join(
        VALIDATION_DIR,
        "01_feature_distributions.png"
    )

    plt.savefig(
        output,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    log.info(
        f"Saved: {output}"
    )


# ============================================================
# IMAGE 2
# FEATURE STATISTICS
# ============================================================

def plot_feature_statistics(
    statistics
):

    # --------------------------------------------------------
    # IMPORTANT:
    # Five separate feature groups.
    #
    # For EVERY feature:
    # Mean
    # Median
    # Std
    # Min
    # Max
    #
    # Both Real and Synthetic are shown.
    # --------------------------------------------------------

    metrics = [
        "Mean",
        "Median",
        "Std",
        "Min",
        "Max"
    ]

    metric_columns_real = [
        "real_mean",
        "real_median",
        "real_std",
        "real_min",
        "real_max"
    ]

    metric_columns_synthetic = [
        "synthetic_mean",
        "synthetic_median",
        "synthetic_std",
        "synthetic_min",
        "synthetic_max"
    ]

    # --------------------------------------------------------
    # Create one large, clear figure.
    #
    # 5 rows = 5 features
    # 5 columns = 5 statistics
    #
    # Each cell contains:
    # Real value
    # Synthetic value
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        nrows=5,
        ncols=5,
        figsize=(18, 14)
    )

    for row in range(5):

        feature_name = statistics.iloc[
            row
        ]["feature"]

        for col in range(5):

            ax = axes[
                row,
                col
            ]

            real_value = statistics.iloc[
                row
            ][
                metric_columns_real[col]
            ]

            synthetic_value = statistics.iloc[
                row
            ][
                metric_columns_synthetic[col]
            ]

            # ------------------------------------------------
            # Two bars
            # ------------------------------------------------

            bars = ax.bar(
                ["Real", "Synthetic"],
                [
                    real_value,
                    synthetic_value
                ]
            )

            ax.set_title(
                metrics[col],
                fontsize=10,
                fontweight="bold"
            )

            # ------------------------------------------------
            # Show exact values above bars
            # ------------------------------------------------

            max_value = max(
                abs(real_value),
                abs(synthetic_value),
                1e-9
            )

            for bar, value in zip(
                bars,
                [
                    real_value,
                    synthetic_value
                ]
            ):

                ax.text(
                    bar.get_x()
                    +
                    bar.get_width() / 2,

                    bar.get_height()
                    +
                    max_value * 0.03,

                    f"{value:.3f}",

                    ha="center",
                    va="bottom",
                    fontsize=8
                )

            ax.grid(
                axis="y",
                alpha=0.2
            )

            # ------------------------------------------------
            # Feature name on left side
            # ------------------------------------------------

            if col == 0:

                ax.set_ylabel(
                    feature_name,
                    fontsize=9,
                    fontweight="bold"
                )

    fig.suptitle(
        "Real vs Synthetic Feature Statistics",
        fontsize=17,
        fontweight="bold"
    )

    # --------------------------------------------------------
    # Explain the image directly inside it
    # --------------------------------------------------------

    fig.text(
        0.5,
        0.015,
        "Each cell compares Real and Synthetic values. "
        "Statistics: Mean, Median, Standard Deviation, "
        "Minimum and Maximum.",
        ha="center",
        fontsize=10
    )

    plt.tight_layout(
        rect=[0, 0.04, 1, 0.96]
    )

    output = os.path.join(
        VALIDATION_DIR,
        "02_feature_statistics.png"
    )

    plt.savefig(
        output,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    log.info(
        f"Saved: {output}"
    )


# ============================================================
# IMAGE 3
# CORRELATION COMPARISON
# ============================================================

def plot_correlation_comparison(
    real_df,
    synthetic_df
):

    real_corr = (
        real_df[FEATURES]
        .corr()
    )

    synthetic_corr = (
        synthetic_df[FEATURES]
        .corr()
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 6)
    )

    # --------------------------------------------------------
    # Short labels
    # --------------------------------------------------------

    short_labels = [
        "Caption",
        "Content",
        "Follow-Unfollow",
        "Spam",
        "Generic"
    ]

    # --------------------------------------------------------
    # Real
    # --------------------------------------------------------

    im1 = axes[0].imshow(
        real_corr.values,
        vmin=-1,
        vmax=1
    )

    axes[0].set_title(
        "REAL DATA",
        fontsize=13,
        fontweight="bold"
    )

    axes[0].set_xticks(
        range(5)
    )

    axes[0].set_yticks(
        range(5)
    )

    axes[0].set_xticklabels(
        short_labels,
        rotation=45,
        ha="right"
    )

    axes[0].set_yticklabels(
        short_labels
    )

    for i in range(5):

        for j in range(5):

            axes[0].text(
                j,
                i,
                f"{real_corr.iloc[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=9
            )

    # --------------------------------------------------------
    # Synthetic
    # --------------------------------------------------------

    im2 = axes[1].imshow(
        synthetic_corr.values,
        vmin=-1,
        vmax=1
    )

    axes[1].set_title(
        "SYNTHETIC DATA",
        fontsize=13,
        fontweight="bold"
    )

    axes[1].set_xticks(
        range(5)
    )

    axes[1].set_yticks(
        range(5)
    )

    axes[1].set_xticklabels(
        short_labels,
        rotation=45,
        ha="right"
    )

    axes[1].set_yticklabels(
        short_labels
    )

    for i in range(5):

        for j in range(5):

            axes[1].text(
                j,
                i,
                f"{synthetic_corr.iloc[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=9
            )

    fig.colorbar(
        im2,
        ax=axes,
        shrink=0.8,
        label="Correlation"
    )

    fig.suptitle(
        "Correlation Structure: Real vs Synthetic",
        fontsize=16,
        fontweight="bold"
    )

    plt.tight_layout(
        rect=[0, 0, 1, 0.95]
    )

    output = os.path.join(
        VALIDATION_DIR,
        "03_correlation_comparison.png"
    )

    plt.savefig(
        output,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    log.info(
        f"Saved: {output}"
    )


# ============================================================
# IMAGE 4
# KS TEST
# ============================================================

def plot_ks_test(
    ks_results
):

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    labels = ks_results[
        "feature"
    ]

    values = ks_results[
        "ks_statistic"
    ]

    bars = ax.bar(
        labels,
        values
    )

    # --------------------------------------------------------
    # Reference threshold
    # --------------------------------------------------------

    ax.axhline(
        0.10,
        linestyle="--",
        linewidth=2,
        label="KS = 0.10 reference"
    )

    # --------------------------------------------------------
    # Exact values
    # --------------------------------------------------------

    for bar, value in zip(
        bars,
        values
    ):

        ax.text(
            bar.get_x()
            +
            bar.get_width() / 2,

            bar.get_height()
            +
            0.01,

            f"{value:.3f}",

            ha="center",
            fontsize=9
        )

    ax.set_title(
        "Distribution Similarity Using KS Statistic",
        fontsize=15,
        fontweight="bold"
    )

    ax.set_ylabel(
        "KS Statistic"
    )

    ax.set_xlabel(
        "Behavioural Feature"
    )

    ax.tick_params(
        axis="x",
        rotation=25
    )

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.2
    )

    plt.tight_layout()

    output = os.path.join(
        VALIDATION_DIR,
        "04_ks_test.png"
    )

    plt.savefig(
        output,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    log.info(
        f"Saved: {output}"
    )


# ============================================================
# IMAGE 5
# CLASS DISTRIBUTION
# ============================================================

def plot_class_distribution(
    real_df,
    synthetic_df
):

    real_counts = (
        real_df[TARGET]
        .value_counts()
        .sort_index()
    )

    synthetic_counts = (
        synthetic_df[TARGET]
        .value_counts()
        .sort_index()
    )

    x = np.arange(2)

    width = 0.35

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    bars1 = ax.bar(
        x - width / 2,
        [
            real_counts.get(0, 0),
            real_counts.get(1, 0)
        ],
        width,
        label="Real"
    )

    bars2 = ax.bar(
        x + width / 2,
        [
            synthetic_counts.get(0, 0),
            synthetic_counts.get(1, 0)
        ],
        width,
        label="Synthetic"
    )

    ax.set_xticks(
        x
    )

    ax.set_xticklabels(
        [
            "Real Accounts (0)",
            "Fake Accounts (1)"
        ]
    )

    ax.set_ylabel(
        "Number of Samples"
    )

    ax.set_title(
        "Class Distribution: Real vs Synthetic",
        fontsize=15,
        fontweight="bold"
    )

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.2
    )

    # --------------------------------------------------------
    # Add numbers
    # --------------------------------------------------------

    for bars in [
        bars1,
        bars2
    ]:

        for bar in bars:

            height = bar.get_height()

            ax.text(
                bar.get_x()
                +
                bar.get_width() / 2,

                height,

                f"{int(height)}",

                ha="center",
                va="bottom",
                fontsize=9
            )

    plt.tight_layout()

    output = os.path.join(
        VALIDATION_DIR,
        "05_class_distribution.png"
    )

    plt.savefig(
        output,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    log.info(
        f"Saved: {output}"
    )


# ============================================================
# CREATE COMBINED DATASET
# ============================================================

def create_combined_dataset(
    real_df,
    synthetic_df
):

    # --------------------------------------------------------
    # Explicitly ensure source labels
    # --------------------------------------------------------

    real_output = real_df.copy()

    real_output[
        "data_source"
    ] = "real"

    synthetic_output = synthetic_df.copy()

    synthetic_output[
        "data_source"
    ] = "synthetic"

    combined = pd.concat(
        [
            real_output,
            synthetic_output
        ],
        ignore_index=True
    )

    combined = combined.sample(
        frac=1.0,
        random_state=RANDOM_STATE
    ).reset_index(
        drop=True
    )

    combined.to_csv(
        COMBINED_FILE,
        index=False
    )

    return combined


# ============================================================
# FINAL VALIDATION
# ============================================================

def final_validation(
    real_df,
    synthetic_df,
    combined_df
):

    log.info("")
    log.info("=" * 70)
    log.info("FINAL VALIDATION")
    log.info("=" * 70)

    # --------------------------------------------------------
    # Synthetic source label
    # --------------------------------------------------------

    if not (
        synthetic_df["data_source"]
        == "synthetic"
    ).all():

        raise RuntimeError(
            "Synthetic dataset contains incorrect "
            "data_source values."
        )

    # --------------------------------------------------------
    # Real source label
    # --------------------------------------------------------

    if not (
        real_df["data_source"]
        == "real"
    ).all():

        raise RuntimeError(
            "Real dataset contains incorrect "
            "data_source values."
        )

    # --------------------------------------------------------
    # Classes
    # --------------------------------------------------------

    if sorted(
        synthetic_df[TARGET]
        .unique()
        .tolist()
    ) != [0, 1]:

        raise RuntimeError(
            "Synthetic data does not contain both classes."
        )

    # --------------------------------------------------------
    # Missing values
    # --------------------------------------------------------

    missing = (
        synthetic_df[FEATURES]
        .isna()
        .sum()
        .sum()
    )

    if missing > 0:

        raise RuntimeError(
            f"Synthetic data contains {missing} "
            f"missing feature values."
        )

    # --------------------------------------------------------
    # Infinite
    # --------------------------------------------------------

    infinite = np.isinf(
        synthetic_df[FEATURES].values
    ).sum()

    if infinite > 0:

        raise RuntimeError(
            "Synthetic data contains infinite values."
        )

    # --------------------------------------------------------
    # Similarity bounds
    # --------------------------------------------------------

    for feature in [
        "caption_similarity_score",
        "content_similarity_score"
    ]:

        if (
            synthetic_df[feature].min() < 0
            or
            synthetic_df[feature].max() > 1
        ):

            raise RuntimeError(
                f"{feature} outside [0,1]"
            )

    # --------------------------------------------------------
    # Non-negative features
    # --------------------------------------------------------

    for feature in [
        "follow_unfollow_rate",
        "spam_comments_rate",
        "generic_comment_rate"
    ]:

        if (
            synthetic_df[feature] < 0
        ).any():

            raise RuntimeError(
                f"{feature} contains negative values."
            )

    log.info(
        "✓ Source labels correct"
    )

    log.info(
        "✓ Both classes present"
    )

    log.info(
        "✓ No missing values"
    )

    log.info(
        "✓ No infinite values"
    )

    log.info(
        "✓ Feature bounds valid"
    )

    log.info(
        f"✓ Real rows      : {len(real_df)}"
    )

    log.info(
        f"✓ Synthetic rows : {len(synthetic_df)}"
    )

    log.info(
        f"✓ Combined rows  : {len(combined_df)}"
    )


# ============================================================
# WRITE TEXT SUMMARY
# ============================================================

def write_summary(
    real_df,
    synthetic_df,
    ks_results,
    correlation_results
):

    real_count = len(
        real_df
    )

    synthetic_count = len(
        synthetic_df
    )

    combined_count = (
        real_count
        +
        synthetic_count
    )

    average_ks = (
        ks_results["ks_statistic"]
        .mean()
    )

    passed_ks = int(
        (
            ks_results["ks_statistic"]
            < 0.10
        ).sum()
    )

    mean_corr_difference = (
        correlation_results[
            "absolute_difference"
        ]
        .mean()
    )

    summary = f"""
MODULE 4 - SYNTHETIC DATA VALIDATION
====================================

Generation Method
------------------
Conditional Gaussian Copula

Random State
------------
{RANDOM_STATE}

Synthetic Augmentation Ratio
-----------------------------
{SYNTHETIC_RATIO * 100:.1f}%

Dataset Sizes
-------------
Real training data      : {real_count}
Synthetic data           : {synthetic_count}
Combined data            : {combined_count}

Data Source Labels
------------------
Real rows                : data_source = "real"
Synthetic rows           : data_source = "synthetic"

Class Distribution
------------------
Real accounts in real data
: {(real_df[TARGET] == 0).sum()}

Fake accounts in real data
: {(real_df[TARGET] == 1).sum()}

Real accounts in synthetic data
: {(synthetic_df[TARGET] == 0).sum()}

Fake accounts in synthetic data
: {(synthetic_df[TARGET] == 1).sum()}

Statistical Validation
----------------------

Average KS statistic
: {average_ks:.4f}

Features with KS < 0.10
: {passed_ks}/{len(FEATURES)}

Mean absolute correlation difference
: {mean_corr_difference:.4f}

Interpretation
--------------
A lower KS statistic indicates greater similarity
between real and synthetic feature distributions.

A smaller absolute correlation difference indicates
better preservation of relationships between behavioural
features.

The feature-statistics image compares:
- Mean
- Median
- Standard deviation
- Minimum
- Maximum

for all five behavioural features.

Research Data Leakage Control
-----------------------------
Synthetic data was generated exclusively from the
real training dataset.

The test dataset was not used during synthetic
data generation or synthetic-data validation.

The untouched test dataset should be used only for
final downstream ML evaluation.

Important
---------
Good statistical similarity does not automatically
mean that synthetic data improves classification.

The appropriate research question is whether adding
synthetic data to the training data improves or
maintains model generalization on an untouched test set.
"""

    output = os.path.join(
        VALIDATION_DIR,
        "generation_summary.txt"
    )

    with open(
        output,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            summary.strip()
        )

    log.info(
        f"Saved: {output}"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    log.info("")
    log.info("=" * 70)
    log.info(
        "MODULE 4 - CONDITIONAL GAUSSIAN COPULA"
    )
    log.info("=" * 70)

    # --------------------------------------------------------
    # Directories
    # --------------------------------------------------------

    ensure_directories()

    # --------------------------------------------------------
    # Load REAL TRAINING DATA
    # --------------------------------------------------------

    real_df = load_real_data()

    # --------------------------------------------------------
    # Generate SYNTHETIC DATA
    # --------------------------------------------------------

    synthetic_df = generate_synthetic_data(
        real_df
    )

    # --------------------------------------------------------
    # Ensure synthetic source label
    # --------------------------------------------------------

    synthetic_df[
        "data_source"
    ] = "synthetic"

    # --------------------------------------------------------
    # Group validation
    # --------------------------------------------------------

    validate_group_counts(
        real_df,
        synthetic_df
    )

    # --------------------------------------------------------
    # Statistical calculations
    # --------------------------------------------------------

    feature_statistics = (
        calculate_feature_statistics(
            real_df,
            synthetic_df
        )
    )

    ks_results = (
        calculate_ks_statistics(
            real_df,
            synthetic_df
        )
    )

    correlation_results = (
        calculate_correlation_comparison(
            real_df,
            synthetic_df
        )
    )

    # --------------------------------------------------------
    # Save synthetic data
    # --------------------------------------------------------

    synthetic_columns = (
        [PLATFORM_COLUMN]
        +
        FEATURES
        +
        [
            TARGET,
            "data_source"
        ]
    )

    synthetic_df = synthetic_df[
        synthetic_columns
    ]

    synthetic_df.to_csv(
        SYNTHETIC_FILE,
        index=False
    )

    # --------------------------------------------------------
    # Create combined dataset
    # --------------------------------------------------------

    combined_df = create_combined_dataset(
        real_df,
        synthetic_df
    )

    # --------------------------------------------------------
    # Final validation
    # --------------------------------------------------------

    final_validation(
        real_df,
        synthetic_df,
        combined_df
    )

    # ========================================================
    # CREATE IMPORTANT PNG IMAGES
    # ========================================================

    log.info("")
    log.info("=" * 70)
    log.info("CREATING RESEARCH VALIDATION IMAGES")
    log.info("=" * 70)

    # 1. All five feature distributions

    plot_feature_distributions(
        real_df,
        synthetic_df
    )

    # 2. All five feature statistics
    #    Mean, Median, Std, Min, Max

    plot_feature_statistics(
        feature_statistics
    )

    # 3. Correlation comparison

    plot_correlation_comparison(
        real_df,
        synthetic_df
    )

    # 4. KS test

    plot_ks_test(
        ks_results
    )

    # 5. Class distribution

    plot_class_distribution(
        real_df,
        synthetic_df
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    write_summary(
        real_df,
        synthetic_df,
        ks_results,
        correlation_results
    )

    # --------------------------------------------------------
    # FINAL OUTPUT
    # --------------------------------------------------------

    log.info("")
    log.info("=" * 70)
    log.info("GENERATION AND VALIDATION COMPLETE")
    log.info("=" * 70)

    log.info(
        f"Real data      : {len(real_df)} rows"
    )

    log.info(
        f"Synthetic data : {len(synthetic_df)} rows"
    )

    log.info(
        f"Combined data  : {len(combined_df)} rows"
    )

    log.info("")
    log.info(
        f"Synthetic CSV:\n{SYNTHETIC_FILE}"
    )

    log.info(
        f"Combined CSV:\n{COMBINED_FILE}"
    )

    log.info("")
    log.info(
        f"Validation folder:\n{VALIDATION_DIR}"
    )

    log.info("")
    log.info("IMPORTANT PNG FILES:")

    log.info(
        "01_feature_distributions.png"
    )

    log.info(
        "02_feature_statistics.png"
    )

    log.info(
        "03_correlation_comparison.png"
    )

    log.info(
        "04_ks_test.png"
    )

    log.info(
        "05_class_distribution.png"
    )

    log.info("")
    log.info(
        "NEXT STEP:"
    )

    log.info(
        "Train models separately on REAL, "
        "SYNTHETIC and COMBINED training datasets "
        "and evaluate all of them on the SAME "
        "untouched test set."
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()