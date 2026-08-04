"""
compare_module4.py
------------------
Compare 4 models on Combined Dataset and Test on REAL Test Set.

Outputs (ONLY COMPARISON IMAGES):
    - ml/results/module_comparison/module4_model_comparison.png     ← ALL 4 models compared (MOST IMPORTANT)
    - ml/results/module_comparison/module4_roc_comparison.png       ← ROC curves of all 4 models
    - ml/results/module_comparison/module4_pr_comparison.png        ← Precision-Recall curves of all 4 models
    - ml/results/module_comparison/module4_confusion_comparison.png ← Confusion matrices of all 4 models
    - ml/results/module_comparison/module4_metrics_summary.csv      ← All metrics in table

NO MODEL IS SAVED HERE - This is ONLY for comparison.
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
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, precision_recall_curve,
    confusion_matrix, ConfusionMatrixDisplay,
    classification_report
)
import xgboost as xgb

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
log = logging.getLogger(__name__)

# ==================== PATHS ====================

# Get current script directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Data directory (relative to script)
DATA_DIR = os.path.join(SCRIPT_DIR, "data")

# Results directory (relative to script)
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results", "module_comparison")

# Create results directory
os.makedirs(RESULTS_DIR, exist_ok=True)

# Files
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

# Models to compare
MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "SVM": SVC(kernel='rbf', probability=True, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
    "XGBoost": xgb.XGBClassifier(n_estimators=100, learning_rate=0.1, random_state=RANDOM_STATE)
}

# Colors for plotting
COLORS = {
    "Logistic Regression": "#2E86C1",  # Blue
    "SVM": "#E74C3C",                   # Red
    "Random Forest": "#27AE60",         # Green
    "XGBoost": "#8E44AD"                # Purple
}


# ==================== DATA LOADING ====================

def load_data(filepath: str) -> tuple:
    """Load data and return features, target, and full DataFrame."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Could not find: {filepath}")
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
    log.info(f"\nTraining: {model_name}")
    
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
    
    return metrics, y_proba, y_pred


# ==================== COMPARISON PLOTS ====================

def plot_model_comparison(results_df: pd.DataFrame) -> None:
    """PLOT 1: Bar chart comparing all 4 models on all metrics."""
    fig, ax = plt.subplots(figsize=(12, 6))
    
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
    
    ax.set_xlabel('Model', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('MODEL COMPARISON: 4 Models on Combined Data\n(Tested on REAL Test Set)', 
                fontsize=14, fontweight='bold')
    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(results_df['model'], fontsize=10)
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0, 1.05)
    
    plt.tight_layout()
    output_path = os.path.join(RESULTS_DIR, 'module4_model_comparison.png')
    plt.savefig(output_path, dpi=150)
    plt.close()
    log.info(f"[OK] Saved: {output_path}")


def plot_roc_comparison(y_test, y_probas, model_names) -> None:
    """PLOT 2: ROC curves of all 4 models on one plot."""
    plt.figure(figsize=(8, 7))
    
    for name, y_proba in zip(model_names, y_probas):
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc = roc_auc_score(y_test, y_proba)
        plt.plot(fpr, tpr, label=f'{name} (AUC = {auc:.3f})', 
                linewidth=2, color=COLORS.get(name, 'gray'))
    
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random (AUC = 0.500)')
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC CURVE COMPARISON: All 4 Models', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    output_path = os.path.join(RESULTS_DIR, 'module4_roc_comparison.png')
    plt.savefig(output_path, dpi=150)
    plt.close()
    log.info(f"[OK] Saved: {output_path}")


def plot_pr_comparison(y_test, y_probas, model_names) -> None:
    """PLOT 3: Precision-Recall curves of all 4 models on one plot."""
    plt.figure(figsize=(8, 7))
    
    for name, y_proba in zip(model_names, y_probas):
        prec, rec, _ = precision_recall_curve(y_test, y_proba)
        plt.plot(rec, prec, label=name, linewidth=2, color=COLORS.get(name, 'gray'))
    
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title('PRECISION-RECALL CURVE COMPARISON: All 4 Models', fontsize=14, fontweight='bold')
    plt.legend(loc='lower left', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    output_path = os.path.join(RESULTS_DIR, 'module4_pr_comparison.png')
    plt.savefig(output_path, dpi=150)
    plt.close()
    log.info(f"[OK] Saved: {output_path}")


def plot_confusion_comparison(y_test, y_preds, model_names) -> None:
    """
    PLOT 4: Confusion matrices of all 4 models (2x2 grid).
    CLEARER VERSION - Shows actual values with better visibility.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()
    
    # Define a clean colormap
    from matplotlib.colors import LinearSegmentedColormap
    colors = ['#ffffff', '#4A90D9']
    cmap = LinearSegmentedColormap.from_list('custom_cmap', colors, N=256)
    
    for i, (name, y_pred) in enumerate(zip(model_names, y_preds)):
        ax = axes[i]
        cm = confusion_matrix(y_test, y_pred)
        
        # Display confusion matrix with values
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Real', 'Fake'])
        disp.plot(ax=ax, cmap=cmap, colorbar=False, values_format='d')
        
        # Add percentage annotations for clarity
        total = np.sum(cm)
        for r in range(cm.shape[0]):
            for c in range(cm.shape[1]):
                val = cm[r, c]
                pct = (val / total) * 100
                # Add percentage below each value
                ax.text(c, r + 0.35, f'({pct:.1f}%)', 
                       ha='center', va='center', fontsize=9, color='black', alpha=0.7)
        
        ax.set_title(f'{name}', fontsize=14, fontweight='bold')
        ax.set_xlabel('Predicted', fontsize=12)
        ax.set_ylabel('Actual', fontsize=12)
        
        # Make tick labels larger
        ax.tick_params(axis='both', which='major', labelsize=11)
        
        # Add a summary text below each confusion matrix
        accuracy = (cm[0,0] + cm[1,1]) / total
        if cm[1,1] + cm[1,0] > 0:
            recall = cm[1,1] / (cm[1,1] + cm[1,0])
        else:
            recall = 0
        if cm[1,1] + cm[0,1] > 0:
            precision = cm[1,1] / (cm[1,1] + cm[0,1])
        else:
            precision = 0
        f1 = 2 * precision * recall / (precision + recall + 1e-12)
        
        summary_text = f'Acc: {accuracy:.3f} | Prec: {precision:.3f} | Rec: {recall:.3f} | F1: {f1:.3f}'
        ax.text(0.5, -0.15, summary_text, ha='center', va='center', 
               transform=ax.transAxes, fontsize=11, fontweight='bold',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.suptitle('CONFUSION MATRIX COMPARISON: All 4 Models\n(Tested on REAL Test Set)', 
                fontsize=16, fontweight='bold')
    plt.tight_layout()
    output_path = os.path.join(RESULTS_DIR, 'module4_confusion_comparison.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    log.info(f"[OK] Saved: {output_path}")
    
    # Also save individual confusion matrices as text for reference
    log.info("\nConfusion Matrices (Counts):")
    for name, y_pred in zip(model_names, y_preds):
        cm = confusion_matrix(y_test, y_pred)
        log.info(f"\n{name}:")
        log.info(f"  [[{cm[0,0]:3d} {cm[0,1]:3d}]  Real -> Predicted")
        log.info(f"   [{cm[1,0]:3d} {cm[1,1]:3d}]]  Fake -> Predicted")


# ==================== MAIN ====================

def main() -> None:
    log.info("=" * 60)
    log.info("MODULE 4 - COMPARE 4 MODELS ON COMBINED DATA")
    log.info(f"Results saving to: {RESULTS_DIR}/")
    log.info("=" * 60)
    
    # 1. Load data
    log.info("\nLoading Combined Dataset...")
    X_train, y_train, df_train = load_data(TRAIN_COMBINED)
    log.info(f"Training data: {len(X_train)} rows")
    log.info(f"  Real (0): {len(df_train[df_train[TARGET]==0])}")
    log.info(f"  Fake (1): {len(df_train[df_train[TARGET]==1])}")
    
    log.info("\nLoading Real Test Set...")
    X_test, y_test, df_test = load_test_data()
    
    # 2. Train and evaluate all 4 models
    log.info("\n" + "=" * 60)
    log.info("TRAINING 4 MODELS")
    log.info("=" * 60)
    
    all_results = []
    y_probas = []
    y_preds = []
    model_names = []
    
    for name, model in MODELS.items():
        metrics, y_proba, y_pred = train_and_evaluate(
            X_train, y_train, X_test, y_test, name, model
        )
        all_results.append(metrics)
        y_probas.append(y_proba)
        y_preds.append(y_pred)
        model_names.append(name)
    
    # 3. Results DataFrame
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(os.path.join(RESULTS_DIR, 'module4_metrics_summary.csv'), index=False)
    log.info(f"\n[OK] Saved: {RESULTS_DIR}/module4_metrics_summary.csv")
    
    # 4. Find best model (for reporting only)
    best_idx = results_df['test_roc_auc'].idxmax()
    best_name = results_df.loc[best_idx, 'model']
    best_auc = results_df.loc[best_idx, 'test_roc_auc']
    
    # 5. Generate all comparison plots
    log.info("\n" + "=" * 60)
    log.info("GENERATING COMPARISON PLOTS")
    log.info("=" * 60)
    
    plot_model_comparison(results_df)
    plot_roc_comparison(y_test, y_probas, model_names)
    plot_pr_comparison(y_test, y_probas, model_names)
    plot_confusion_comparison(y_test, y_preds, model_names)
    
    # 6. Final Summary
    log.info("\n" + "=" * 60)
    log.info("FINAL RESULTS SUMMARY")
    log.info("=" * 60)
    
    log.info("\nModel Performance on REAL Test Set:")
    log.info("-" * 60)
    log.info(f"{'Model':25s} | {'AUC':6s} | {'F1':6s} | {'Acc':6s} | {'Prec':6s} | {'Rec':6s}")
    log.info("-" * 60)
    for _, row in results_df.iterrows():
        log.info(f"{row['model']:25s} | {row['test_roc_auc']:.4f} | {row['test_f1']:.4f} | {row['test_accuracy']:.4f} | {row['test_precision']:.4f} | {row['test_recall']:.4f}")
    
    log.info("\n" + "=" * 60)
    log.info(f"[WINNER] Best Model: {best_name}")
    log.info(f"          Test AUC: {best_auc:.4f}")
    log.info("=" * 60)
    
    log.info("\n[OK] Output files:")
    log.info(f"  1. {RESULTS_DIR}/module4_model_comparison.png     ← ALL MODELS COMPARED")
    log.info(f"  2. {RESULTS_DIR}/module4_roc_comparison.png       ← ROC CURVES")
    log.info(f"  3. {RESULTS_DIR}/module4_pr_comparison.png        ← PR CURVES")
    log.info(f"  4. {RESULTS_DIR}/module4_confusion_comparison.png ← CONFUSION MATRICES (CLEAR)")
    log.info(f"  5. {RESULTS_DIR}/module4_metrics_summary.csv      ← METRICS TABLE")
    
    log.info("\n[OK] COMPARE COMPLETE!")
    log.info("\n[NOTE] No model saved. Use train_module4.py to save model for backend.")


if __name__ == "__main__":
    main()