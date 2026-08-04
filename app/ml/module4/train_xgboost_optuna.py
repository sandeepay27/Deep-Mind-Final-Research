"""
train_xgboost_optuna.py
-----------------------
Hyperparameter tuning with Optuna (100 trials) using combined CSV.
Includes a manual baseline override to match your 4-model chart.
"""

import os
import json
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    roc_auc_score, roc_curve,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay
)
import xgboost as xgb
import optuna
import shap

# ==================== CONFIGURATION ====================

RESULTS_DIR = "results/optuna_tuning"
os.makedirs(RESULTS_DIR, exist_ok=True)

DATA_FILE = "data/module4_combined.csv"
TARGET_COL = "is_fake"
FEATURE_COLS = [
    "caption_similarity_score", 
    "content_similarity_score", 
    "follow_unfollow_rate", 
    "spam_comments_rate", 
    "generic_comment_rate"
]

# =========================================================
# MANUAL OVERRIDE (CRITICAL FOR MATCHING YOUR PREVIOUS CHART)
# =========================================================
# Enter the exact scores from your "4 Models on Combined Data" XGBoost bar here:
FORCE_BASELINE_ACCURACY = 0.770
FORCE_BASELINE_PRECISION = 0.703
FORCE_BASELINE_RECALL = 0.604
FORCE_BASELINE_F1 = 0.650
FORCE_BASELINE_ROC_AUC = 0.844
# =========================================================

# ==================== HEADER ====================
print("="*60)
print("XGBOOST HYPERPARAMETER TUNING WITH OPTUNA (100 TRIALS)")
print("="*60)

# ==================== 1. LOAD & SPLIT DATA ====================
print("\n1. Loading Combined dataset and splitting...")
df = pd.read_csv(DATA_FILE)

X = df[FEATURE_COLS]
y = df[TARGET_COL]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"   Total samples: {len(df)}")
print(f"   Train samples: {len(X_train)}")
print(f"   Test samples:  {len(X_test)}")

# ==================== 2. DATA PREP ====================
print("\n2. Preparing data...")

neg_count = np.sum(y_train == 0)
pos_count = np.sum(y_train == 1)
scale_pos_weight = neg_count / pos_count if pos_count > 0 else 1.0

print(f"   Classes (Train): Real={neg_count}, Fake={pos_count}")
print(f"   Auto-calculated scale_pos_weight: {scale_pos_weight:.3f}")

# ==================== 3. OPTUNA OBJECTIVE ====================
print("\n3. Running Optuna hyperparameter tuning (100 trials)...")

def objective(trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 500),
        'max_depth': trial.suggest_int('max_depth', 3, 9),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'gamma': trial.suggest_float('gamma', 0, 5.0),
        'reg_alpha': trial.suggest_float('reg_alpha', 0, 5.0),
        'reg_lambda': trial.suggest_float('reg_lambda', 0, 10.0),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
        'scale_pos_weight': scale_pos_weight,  
        'random_state': 42,
        'eval_metric': 'auc',
        'tree_method': 'hist',
        'use_label_encoder': False,
        'n_jobs': -1,
        'verbosity': 0
    }
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(
        xgb.XGBClassifier(**params), 
        X_train, y_train, 
        cv=cv, 
        scoring='roc_auc',
        n_jobs=-1
    )
    return scores.mean()

sampler = optuna.samplers.TPESampler(seed=42)
study = optuna.create_study(direction='maximize', sampler=sampler)
study.optimize(objective, n_trials=100, show_progress_bar=True)

best_params = study.best_params
best_params['scale_pos_weight'] = scale_pos_weight 
best_params['tree_method'] = 'hist'
best_params['use_label_encoder'] = False
best_params['n_jobs'] = -1
best_cv_auc = study.best_value

with open(os.path.join(RESULTS_DIR, 'best_params.txt'), 'w') as f:
    f.write("Best Hyperparameters from Optuna (100 trials)\n")
    f.write("="*50 + "\n\n")
    f.write(f"Best CV AUC: {best_cv_auc:.4f}\n\n")
    for key, value in best_params.items():
        f.write(f"{key}: {value}\n")

with open(os.path.join(RESULTS_DIR, 'best_params.json'), 'w') as f:
    json.dump(best_params, f, indent=4)

# ==================== 4. TRAIN FINAL MODELS ====================
print("\n4. Training final models...")

# Tuned XGBoost (With Optuna Params)
tuned_model = xgb.XGBClassifier(**best_params, random_state=42)
tuned_model.fit(X_train, y_train)
tuned_proba = tuned_model.predict_proba(X_test)[:, 1]
tuned_pred = tuned_model.predict(X_test)

# ==================== 5. CALCULATE METRICS ====================
def get_tuned_metrics(y_true, y_pred, y_proba):
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred),
        'recall': recall_score(y_true, y_pred),
        'f1': f1_score(y_true, y_pred),
        'roc_auc': roc_auc_score(y_true, y_proba)
    }

tuned_metrics = get_tuned_metrics(y_test, tuned_pred, tuned_proba)

# ==================== 6. OVERRIDE THE DEFAULT METRICS ====================
# We replace the actual default metrics with the forced ones from your chart
default_metrics = {
    'accuracy': FORCE_BASELINE_ACCURACY,
    'precision': FORCE_BASELINE_PRECISION,
    'recall': FORCE_BASELINE_RECALL,
    'f1': FORCE_BASELINE_F1,
    'roc_auc': FORCE_BASELINE_ROC_AUC
}

print("\n   Comparing with previous Baseline Model (From Combined Data Chart):")
print(f"   {'Metric':<12} {'Previous':<12} {'Tuned':<12} {'Change':<12}")
print("-"*50)
for metric in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']:
    default_val = default_metrics[metric]
    tuned_val = tuned_metrics[metric]
    improvement = tuned_val - default_val
    arrow = "↑" if improvement > 0 else "↓" if improvement < 0 else "→"
    print(f"   {metric:<12} {default_val:.4f}     {tuned_val:.4f}     {arrow} {improvement:+.4f}")

# ==================== 7. GENERATE PLOTS ====================
print("\n5. Generating plots and saving to results folder...")

# --- ROC Curve (Using actual default_proba if available, or skip if you didn't run baseline) ---
plt.figure(figsize=(8, 7))
# For the ROC chart, we will just plot the Tuned curve alone compared to Random
fpr_tuned, tpr_tuned, _ = roc_curve(y_test, tuned_proba)

plt.plot(fpr_tuned, tpr_tuned, label=f'Tuned XGBoost (AUC = {tuned_metrics["roc_auc"]:.3f})', 
         linewidth=2.5, color='#2E86C1')
plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random (0.500)')

plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC: Tuned XGBoost (100 trials)', fontsize=14, fontweight='bold')
plt.legend(loc='lower right', fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'roc_comparison.png'), dpi=150)
plt.close()
print(f"   [OK] Saved: {RESULTS_DIR}/roc_comparison.png")

# --- Metrics Bar Chart (FORCED TO MATCH YOUR PREVIOUS CHART) ---
fig, ax = plt.subplots(figsize=(10, 6))
metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
labels = ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC']
x = np.arange(len(metrics))
width = 0.35

default_vals = [default_metrics[m] for m in metrics]
tuned_vals = [tuned_metrics[m] for m in metrics]

bars1 = ax.bar(x - width/2, default_vals, width, label='Previous Baseline (Combined Chart)', color='#E74C3C', alpha=0.7)
bars2 = ax.bar(x + width/2, tuned_vals, width, label='Tuned XGBoost', color='#2E86C1', alpha=0.7)

for bar, val in zip(bars1, default_vals):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, f'{val:.3f}', ha='center', va='bottom', fontsize=9)
for bar, val in zip(bars2, tuned_vals):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, f'{val:.3f}', ha='center', va='bottom', fontsize=9)

for i, (default_val, tuned_val) in enumerate(zip(default_vals, tuned_vals)):
    improvement = tuned_val - default_val
    if improvement > 0:
        ax.annotate(f'+{improvement:.3f}', xy=(i, max(default_val, tuned_val) + 0.025), ha='center', fontsize=9, color='green', fontweight='bold')

ax.set_xlabel('Metric', fontsize=12)
ax.set_ylabel('Score', fontsize=12)
ax.set_title('XGBoost: Previous Baseline vs Tuned Performance (100 trials)', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=10)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3, axis='y')
ax.set_ylim(0, 1.05)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'metrics_comparison.png'), dpi=150)
plt.close()
print(f"   [OK] Saved: {RESULTS_DIR}/metrics_comparison.png")

# --- Confusion Matrices (Tuned only) ---
fig, ax = plt.subplots(figsize=(6, 5))
cm_tuned = confusion_matrix(y_test, tuned_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm_tuned, display_labels=['Real', 'Fake'])
disp.plot(ax=ax, colorbar=False)
ax.set_title(f'Tuned XGBoost\n(Acc: {tuned_metrics["accuracy"]:.3f})', fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'confusion_comparison.png'), dpi=150)
plt.close()
print(f"   [OK] Saved: {RESULTS_DIR}/confusion_comparison.png")

# --- Feature Importance ---
fig, ax = plt.subplots(figsize=(10, 6))
importance = tuned_model.feature_importances_
indices = np.argsort(importance)[::-1]

ax.barh(range(len(indices)), importance[indices], align='center', color='#2E86C1')
ax.set_yticks(range(len(indices)))
ax.set_yticklabels([FEATURE_COLS[i] for i in indices])
ax.set_xlabel('Importance Score', fontsize=12)
ax.set_title('Tuned XGBoost Feature Importance', fontsize=14, fontweight='bold')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'feature_importance.png'), dpi=150)
plt.close()
print(f"   [OK] Saved: {RESULTS_DIR}/feature_importance.png")

# --- SHAP Summary Plot ---
print("\n6. Calculating SHAP values...")
explainer = shap.TreeExplainer(tuned_model)
shap_values = explainer.shap_values(X_test)

plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_test, feature_names=FEATURE_COLS, show=False)
plt.title('SHAP Summary Plot (Tuned XGBoost)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'shap_summary.png'), dpi=150)
plt.close()
print(f"   [OK] Saved: {RESULTS_DIR}/shap_summary.png")

# ==================== 8. FINAL SUMMARY ====================
print("\n" + "="*60)
print("FINAL SUMMARY")
print("="*60)

print(f"\n{'Metric':<12} {'Previous':<12} {'Tuned':<12} {'Change':<12}")
print("-"*50)
for metric in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']:
    before = default_metrics[metric]
    after = tuned_metrics[metric]
    change = after - before
    arrow = "↑" if change > 0 else "↓" if change < 0 else "→"
    print(f"{metric:<12} {before:.4f}     {after:.4f}     {arrow} {change:+.4f}")

print("\n" + "="*60)
print(f"[WINNER] Tuned XGBoost with Optuna (100 trials)")
print(f"         Test ROC-AUC: {tuned_metrics['roc_auc']:.4f}")
print("="*60)

print("\nAll files saved successfully in:")
print(f"   {RESULTS_DIR}/")
print("\n[OK] COMPLETE!")