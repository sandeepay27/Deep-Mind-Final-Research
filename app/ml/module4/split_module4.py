"""
split_module4.py
----------------
STEP 2 of the Module 4 pipeline.

Purpose:
    Split the preprocessed REAL dataset into:
        - 80% Training set (used for synthetic generation AND model training)
        - 20% Test set (NEVER used until final evaluation)

    The test set must remain completely untouched throughout the entire
    synthetic generation and model selection process.

Input:
    app/ml/data/module4_real_clean.csv

Output:
    app/ml/data/module4_real_train.csv
    app/ml/data/module4_real_test.csv

Usage:
    python split_module4.py
"""

import os
import logging
import pandas as pd
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
log = logging.getLogger(__name__)

# Paths
DATA_DIR = "data"
INPUT_FILE = os.path.join(DATA_DIR, "module4_real_clean.csv")
TRAIN_FILE = os.path.join(DATA_DIR, "module4_real_train.csv")
TEST_FILE = os.path.join(DATA_DIR, "module4_real_test.csv")

# Features and target
FEATURES = [
    "caption_similarity_score",
    "content_similarity_score",
    "follow_unfollow_rate",
    "spam_comments_rate",
    "generic_comment_rate",
]
TARGET = "is_fake"

# Split parameters
TEST_SIZE = 0.20
RANDOM_STATE = 42  # Fixed for reproducibility


def load_data() -> pd.DataFrame:
    """Load the preprocessed dataset."""
    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(f"Could not find {INPUT_FILE}")
    df = pd.read_csv(INPUT_FILE)
    log.info(f"Loaded {len(df)} rows from {INPUT_FILE}")
    return df


def split_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split data into train and test sets.
    
    Uses stratified splitting to maintain class balance.
    """
    # Separate features and target for stratification
    X = df[FEATURES]
    y = df[TARGET]
    
    # Perform stratified split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE
    )
    
    # Reconstruct full DataFrames with all columns
    train_df = df.loc[X_train.index].copy()
    test_df = df.loc[X_test.index].copy()
    
    log.info(f"Split complete:")
    log.info(f"  Train: {len(train_df)} rows ({len(train_df)/len(df)*100:.1f}%)")
    log.info(f"  Test:  {len(test_df)} rows ({len(test_df)/len(df)*100:.1f}%)")
    
    return train_df, test_df


def save_splits(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """Save train and test datasets."""
    os.makedirs(DATA_DIR, exist_ok=True)
    
    train_df.to_csv(TRAIN_FILE, index=False)
    test_df.to_csv(TEST_FILE, index=False)
    
    log.info(f"Saved train set: {TRAIN_FILE}")
    log.info(f"Saved test set:  {TEST_FILE}")


def verify_class_distribution(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """Verify that class distribution is preserved."""
    log.info("\n--- Class Distribution ---")
    log.info("Train:")
    for val, count in train_df[TARGET].value_counts().sort_index().items():
        pct = count / len(train_df) * 100
        log.info(f"  is_fake={val}: {count} ({pct:.1f}%)")
    
    log.info("Test:")
    for val, count in test_df[TARGET].value_counts().sort_index().items():
        pct = count / len(test_df) * 100
        log.info(f"  is_fake={val}: {count} ({pct:.1f}%)")


def main() -> None:
    log.info("=" * 60)
    log.info("STEP 2: SPLIT REAL DATASET")
    log.info("=" * 60)
    
    # 1. Load the cleaned dataset
    df = load_data()
    
    # 2. Split into train/test
    train_df, test_df = split_data(df)
    
    # 3. Save the splits
    save_splits(train_df, test_df)
    
    # 4. Verify class distribution
    verify_class_distribution(train_df, test_df)
    
    log.info("\n" + "=" * 60)
    log.info("SPLIT COMPLETE")
    log.info("=" * 60)
    log.info("\nNEXT STEP: Generate synthetic data from the TRAINING set only.")
    log.info("Run: python generate_synthetic_module4.py")
    log.info("\nREMINDER: The test set must NEVER be used for training or synthetic generation!")


if __name__ == "__main__":
    main()