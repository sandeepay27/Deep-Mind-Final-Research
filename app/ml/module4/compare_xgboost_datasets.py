"""
compare_xgboost_datasets.py
---------------------------
Compare XGBoost trained on 3 different datasets (Real, Synthetic, Combined)
and test ALL on the REAL Test Set.

Outputs saved to:
    - results/dataset_comparison/
"""

import os
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, precision_recall_curve,
    confusion_matrix, ConfusionMatrixDisplay
)
import xgboost as xgb

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
log = logging.getLogger(__name__)

# ==================== PATHS ====================

DATA_DIR = "data"
RESULTS_DIR = "results/dataset_comparison"  # <--- CHANGED TO DATASET COMPARISON FOLDER

# Create the specific output folder
os.makedirs(RESULTS_DIR, exist_ok=True)

# Files
TRAIN_REAL = os.path.join(DATA_DIR, "module4_real_train.csv")
TRAIN_SYNTHETIC = os.path.join(DATA_DIR, "module4_synthetic.csv")
TRAIN_COMBINED = os.path.join(DATA_DIR, "module4_combined.csv")
TEST_FILE = os.path.join(DATA_DIR, "module4_real_test.csv")

# ==================== CONSTANTS ====================

FEATURES = [
    "caption_similarity_score",
    "content_similarity_score",
    "follow_unfollow_rate",
    "spam_comments_rate",
    "generic_comment_rate",
]
TARGET = "is_fake"
RANDOM_STATE = 42
CV_FOLDS = 5

# Models to compare (Fixed XGBoost settings)
XGB_DEFAULT_PARAMS = {
    'n_estimators': 100, 
    'learning_rate': 0.1, 
    'random_state': RANDOM_STATE,
    'use_label_encoder': False,
    'eval_metric': 'logloss'
}

MODELS = {
    "Trained on REAL Data": xgb.XGBClassifier(**XGB_DEFAULT_PARAMS),
    "Trained on SYNTHETIC Data": xgb.XGBClassifier(**XGB_DEFAULT_PARAMS),
    "Trained on COMBINED Data": xgb.XGBClassifier(**XGB_DEFAULT_PARAMS)
}

# Colors for plotting
COLORS = {
    "Trained on REAL Data": "#2E86C1",      # Blue
    "Trained on SYNTHETIC Data": "#E67E22", # Orange
    "Trained on COMBINED Data": "#8E44AD"   # Purple
}

# ==================== DATA LOADING ====================

def load_data(filepath: str) -> tuple:
    """Load data and return features, target, and full DataFrame."""
    df = pd.read_csv(filepath)
    X = df[FEATURES].values
    y = df[TARGET].values
    return X, y, df

def load_test_data() -> tuple:
    """Load the real test set."""
    X_test, y_test, df_test = load_data(TEST_FILE)
    log.info(f"Loaded test set: {len(df_test)} rows")
    log.info(f"  Real (is_fake=0): {len(df_test[df_test[TARGET]==0])}")
    log.info(f"  Fake (is_fake=1): {len(df_test[df_test[TARGET]==1])}")
    return X_test, y_test, df_test

# ==================== TRAINING ====================

def train_and_evaluate(X_train, y_train, X_test, y_test, model_name, model):
    """Train a model and return metrics and predictions."""
    log.info(f"\nTraining: {model_name} (n={len(X_train)})")
    
    # Create pipeline with scaling
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', model)
    ])
    
    # Cross-validation
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring='roc_auc')
    log.info(f"  CV AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    
    # Fit and predict
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    
    metrics = {
        'model': model_name,
        'cv_roc_auc': cv_scores.mean(),
        'test_accuracy': accuracy_score(y_test, y_pred),
        'test_precision': precision_score(y_test, y_pred),
        'test_recall': recall_score(y_test, y_pred),
        'test_f1': f1_score(y_test, y_pred),
        'test_roc_auc': roc_auc_score(y_test, y_proba)
    }
    
    log.info(f"  Test AUC: {metrics['test_roc_auc']:.4f}, F1: {metrics['test_f1']:.4f}")
    
    return metrics, y_proba, y_pred, pipeline.named_steps['classifier']

# ==================== COMPARISON PLOTS ====================

def plot_model_comparison(results_df: pd.DataFrame) -> None:
    """PLOT 1: Bar chart comparing all 3 XGBoost models."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    metrics = ['test_accuracy', 'test_precision', 'test_recall', 'test_f1', 'test_roc_auc']
    labels = ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC']
    x = np.arange(len(results_df['model']))
    width = 0.15
    
    colors = ['#2E86C1', '#E74C3C', '#27AE60', '#F39C12', '#8E44AD']
    
    for i, (metric, label) in enumerate(zip(metrics, labels)):
        values = results_df[metric].values
        bars = ax.bar(x + i * width, values, width, label=label, color=colors[i])
        
        # Add value labels
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                   f'{val:.3f}', ha='center', va='bottom', fontsize=8)
    
    ax.set_xlabel('XGBoost Model (Trained On)', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('XGBOOST COMPARISON: Real vs Synthetic vs Combined Data\n(Tested on REAL Test Set)', 
                fontsize=14, fontweight='bold')
    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(results_df['model'], fontsize=10)
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0, 1.05)
    
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'xgboost_data_comparison.png'), dpi=150)
    plt.close()
    log.info(f"[OK] Saved: {RESULTS_DIR}/xgboost_data_comparison.png")


def plot_roc_comparison(y_test, y_probas, model_names) -> None:
    """PLOT 2: ROC curves of all 3 models."""
    plt.figure(figsize=(8, 7))
    
    for name, y_proba in zip(model_names, y_probas):
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc = roc_auc_score(y_test, y_proba)
        plt.plot(fpr, tpr, label=f'{name} (AUC = {auc:.3f})', 
                linewidth=2, color=COLORS.get(name, 'gray'))
    
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random (AUC = 0.500)')
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC CURVE COMPARISON: XGBoost Data Sources', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'xgboost_roc_comparison.png'), dpi=150)
    plt.close()
    log.info(f"[OK] Saved: {RESULTS_DIR}/xgboost_roc_comparison.png")


def plot_pr_comparison(y_test, y_probas, model_names) -> None:
    """PLOT 3: Precision-Recall curves."""
    plt.figure(figsize=(8, 7))
    
    for name, y_proba in zip(model_names, y_probas):
        prec, rec, _ = precision_recall_curve(y_test, y_proba)
        plt.plot(rec, prec, label=name, linewidth=2, color=COLORS.get(name, 'gray'))
    
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title('PRECISION-RECALL CURVE COMPARISON: XGBoost Data Sources', fontsize=14, fontweight='bold')
    plt.legend(loc='lower left', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'xgboost_pr_comparison.png'), dpi=150)
    plt.close()
    log.info(f"[OK] Saved: {RESULTS_DIR}/xgboost_pr_comparison.png")


def plot_confusion_comparison(y_test, y_preds, model_names) -> None:
    """PLOT 4: Confusion matrices (1 row of 3 plots)."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    
    for i, (name, y_pred) in enumerate(zip(model_names, y_preds)):
        ax = axes[i]
        cm = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Real', 'Fake'])
        disp.plot(ax=ax, colorbar=False)
        ax.set_title(f'{name}', fontsize=12, fontweight='bold')
    
    plt.suptitle('CONFUSION MATRIX COMPARISON: XGBoost Data Sources', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'xgboost_confusion_comparison.png'), dpi=150)
    plt.close()
    log.info(f"[OK] Saved: {RESULTS_DIR}/xgboost_confusion_comparison.png")


def plot_feature_importance_comparison(trained_models, model_names) -> None:
    """PLOT 5: Compare Feature Importances side-by-side."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    for i, (model, name) in enumerate(zip(trained_models, model_names)):
        ax = axes[i]
        importance = model.feature_importances_
        indices = np.argsort(importance)[::-1]
        
        ax.barh(range(len(indices)), importance[indices], align='center', color=COLORS.get(name, 'gray'))
        ax.set_yticks(range(len(indices)))
        ax.set_yticklabels([FEATURES[j] for j in indices])
        ax.set_xlabel('Importance Score')
        ax.set_title(f'{name}', fontsize=12, fontweight='bold')
        ax.invert_yaxis()
    
    plt.suptitle('FEATURE IMPORTANCE COMPARISON: XGBoost Data Sources', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'xgboost_feature_importance.png'), dpi=150)
    plt.close()
    log.info(f"[OK] Saved: {RESULTS_DIR}/xgboost_feature_importance.png")


# ==================== MAIN ====================

def main() -> None:
    log.info("=" * 60)
    log.info("XGBOOST DATA SOURCE COMPARISON")
    log.info(f"Outputs saving to: {RESULTS_DIR}/")
    log.info("=" * 60)
    
    # 1. Load Test Data (Locked for all)
    log.info("\nLoading Real Test Set...")
    X_test, y_test, df_test = load_test_data()
    
    # 2. Load Training Datasets
    log.info("\nLoading Training Datasets...")
    X_real, y_real, df_real = load_data(TRAIN_REAL)
    X_syn, y_syn, df_syn = load_data(TRAIN_SYNTHETIC)
    X_comb, y_comb, df_comb = load_data(TRAIN_COMBINED)
    
    log.info(f"Real Train: {len(X_real)} rows")
    log.info(f"Synthetic Train: {len(X_syn)} rows")
    log.info(f"Combined Train: {len(X_comb)} rows")
    
    # 3. Train and evaluate 3 XGBoost models
    log.info("\n" + "=" * 60)
    log.info("TRAINING 3 XGBOOST MODELS")
    log.info("=" * 60)
    
    # Dataset mapping
    TRAIN_DATASETS = {
        "Trained on REAL Data": (X_real, y_real),
        "Trained on SYNTHETIC Data": (X_syn, y_syn),
        "Trained on COMBINED Data": (X_comb, y_comb)
    }
    
    all_results = []
    y_probas = []
    y_preds = []
    model_names = []
    trained_models = []
    
    for name, (X_train, y_train) in TRAIN_DATASETS.items():
        # Create a new model instance for each one
        model = xgb.XGBClassifier(**XGB_DEFAULT_PARAMS)
        
        metrics, y_proba, y_pred, trained_model = train_and_evaluate(
            X_train, y_train, X_test, y_test, name, model
        )
        all_results.append(metrics)
        y_probas.append(y_proba)
        y_preds.append(y_pred)
        model_names.append(name)
        trained_models.append(trained_model)
    
    # 4. Results DataFrame
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(os.path.join(RESULTS_DIR, 'xgboost_metrics_summary.csv'), index=False)
    log.info(f"\n[OK] Saved: {RESULTS_DIR}/xgboost_metrics_summary.csv")
    
    # 5. Generate all comparison plots
    log.info("\n" + "=" * 60)
    log.info("GENERATING COMPARISON PLOTS")
    log.info("=" * 60)
    
    plot_model_comparison(results_df)
    plot_roc_comparison(y_test, y_probas, model_names)
    plot_pr_comparison(y_test, y_probas, model_names)
    plot_confusion_comparison(y_test, y_preds, model_names)
    plot_feature_importance_comparison(trained_models, model_names)
    
    # 6. Final Summary
    log.info("\n" + "=" * 60)
    log.info("FINAL RESULTS SUMMARY")
    log.info("=" * 60)
    
    log.info("\nXGBoost Performance on REAL Test Set:")
    log.info("-" * 55)
    log.info(f"{'Model':25s} | {'AUC':6s} | {'F1':6s} | {'Acc':6s}")
    log.info("-" * 55)
    for _, row in results_df.iterrows():
        log.info(f"{row['model']:25s} | {row['test_roc_auc']:.4f} | {row['test_f1']:.4f} | {row['test_accuracy']:.4f}")
    
    # Find best
    best_idx = results_df['test_roc_auc'].idxmax()
    best_name = results_df.loc[best_idx, 'model']
    best_auc = results_df.loc[best_idx, 'test_roc_auc']
    
    log.info("\n" + "=" * 60)
    log.info(f"[WINNER] Best Performing Model: {best_name}")
    log.info(f"          Test AUC: {best_auc:.4f}")
    log.info("=" * 60)
    
    log.info("\n[OK] Output files:")
    log.info(f"  1. {RESULTS_DIR}/xgboost_data_comparison.png")
    log.info(f"  2. {RESULTS_DIR}/xgboost_roc_comparison.png")
    log.info(f"  3. {RESULTS_DIR}/xgboost_pr_comparison.png")
    log.info(f"  4. {RESULTS_DIR}/xgboost_confusion_comparison.png")
    log.info(f"  5. {RESULTS_DIR}/xgboost_feature_importance.png")
    log.info(f"  6. {RESULTS_DIR}/xgboost_metrics_summary.csv")
    
    log.info("\n[OK] COMPARE COMPLETE!")


if __name__ == "__main__":
    main()