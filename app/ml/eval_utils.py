"""eval_utils.py — shared evaluation + report-quality figures for all modules."""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (roc_auc_score, roc_curve, precision_recall_curve,
    average_precision_score, confusion_matrix, f1_score, precision_score,
    recall_score, accuracy_score)

NAVY, CYAN = '#1b2a4a', '#17a2b8'


def report(name, y_true, y_prob, outdir='results', importances=None,
           feat_names=None, thresh=0.5, class_names=('Real', 'Fake')):
    os.makedirs(outdir, exist_ok=True)
    y_true = np.asarray(y_true); y_prob = np.asarray(y_prob)
    y_pred = (y_prob >= thresh).astype(int)
    m = dict(module=name,
             auc=round(roc_auc_score(y_true, y_prob), 4),
             accuracy=round(accuracy_score(y_true, y_pred), 4),
             f1=round(f1_score(y_true, y_pred), 4),
             precision=round(precision_score(y_true, y_pred), 4),
             recall=round(recall_score(y_true, y_pred), 4),
             n_test=len(y_true))

    # ROC
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, color=CYAN, lw=2, label=f"AUC = {m['auc']:.3f}")
    plt.plot([0, 1], [0, 1], '--', color='gray', lw=1)
    plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
    plt.title(f'{name} — ROC (real holdout)'); plt.legend(loc='lower right')
    plt.tight_layout(); plt.savefig(f'{outdir}/{name}_roc.png', dpi=150); plt.close()

    # Precision-Recall
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob)
    plt.figure(figsize=(5, 4))
    plt.plot(rec, prec, color=NAVY, lw=2, label=f'AP = {ap:.3f}')
    plt.xlabel('Recall'); plt.ylabel('Precision')
    plt.title(f'{name} — Precision-Recall'); plt.legend(loc='lower left')
    plt.tight_layout(); plt.savefig(f'{outdir}/{name}_pr.png', dpi=150); plt.close()

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(4.2, 3.8))
    plt.imshow(cm, cmap='Blues')
    for i in range(2):
        for j in range(2):
            plt.text(j, i, cm[i, j], ha='center', va='center',
                     color='white' if cm[i, j] > cm.max()/2 else 'black', fontsize=13)
    plt.xticks([0, 1], list(class_names)); plt.yticks([0, 1], list(class_names))
    plt.xlabel('Predicted'); plt.ylabel('Actual')
    plt.title(f'{name} — Confusion matrix'); plt.colorbar(fraction=0.046)
    plt.tight_layout(); plt.savefig(f'{outdir}/{name}_confusion.png', dpi=150); plt.close()

    # Feature importance
    if importances is not None and feat_names is not None:
        imp = np.asarray(importances); fn = np.asarray(feat_names)
        idx = np.argsort(imp)[-12:]
        plt.figure(figsize=(6.5, 4.2))
        plt.barh(fn[idx], imp[idx], color=CYAN)
        plt.xlabel('Permutation importance (AUC drop)')
        plt.title(f'{name} — Top features'); plt.tight_layout()
        plt.savefig(f'{outdir}/{name}_importance.png', dpi=150); plt.close()

    # upsert metrics row
    path = f'{outdir}/metrics_summary.csv'
    df = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    if 'module' in df: df = df[df.module != name]
    df = pd.concat([df, pd.DataFrame([m])], ignore_index=True)
    df.to_csv(path, index=False)
    print(f"  {name}: AUC={m['auc']:.3f} F1={m['f1']:.3f} P={m['precision']:.3f} "
          f"R={m['recall']:.3f} Acc={m['accuracy']:.3f}  (figures -> {outdir}/)")
    return m
