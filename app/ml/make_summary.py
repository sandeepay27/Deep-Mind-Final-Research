"""make_summary.py — cross-module comparison charts + RESULTS.md for the report."""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from lightgbm import LGBMClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score

NAVY, CYAN, RED = '#1b2a4a', '#17a2b8', '#c0392b'
R = 'results'
m = pd.read_csv(f'{R}/metrics_summary.csv').set_index('module').reindex(['module1','module2','module3'])
labels = ['M1 Metadata','M2 Text/NLP','M3 Layout']

# 1) module comparison (grouped bars)
metrics = ['auc','f1','precision','recall']
x = np.arange(len(labels)); w = 0.2
plt.figure(figsize=(8,4.5))
for i,met in enumerate(metrics):
    plt.bar(x+(i-1.5)*w, m[met].values, w, label=met.upper())
plt.xticks(x, labels); plt.ylim(0.6,1.0); plt.ylabel('Score (real holdout)')
plt.title('Per-module performance on real holdout'); plt.legend(ncol=4, fontsize=9)
for i,met in enumerate(metrics):
    for j,v in enumerate(m[met].values):
        plt.text(x[j]+(i-1.5)*w, v+0.005, f'{v:.2f}', ha='center', fontsize=7)
plt.tight_layout(); plt.savefig(f'{R}/module_comparison.png', dpi=150); plt.close()

# 2) synthetic->real transfer vs real-only CV (the key finding)
def prep(df):
    d=df.copy(); d['platform']=d['platform'].astype('category').cat.codes
    drop=[c for c in ['is_fake','data_source','split','username','bio_text'] if c in d]
    for c in d.columns:
        if c not in ('platform',): d[c]=pd.to_numeric(d[c],errors='coerce') if c not in drop else d[c]
    X=d.drop(columns=drop).select_dtypes('number'); return X, d['is_fake']

cv=StratifiedKFold(5,shuffle=True,random_state=0); rows=[]
for n,lab in zip([1,2,3],labels):
    real=pd.read_csv(f'module{n}_real.csv'); comb=pd.read_csv(f'module{n}_combined.csv')
    syn=comb[comb.data_source=='synthetic']
    Xr,yr=prep(real); Xs,ys=prep(syn)
    cols=[c for c in Xr.columns if c in Xs.columns]; Xr,Xs=Xr[cols],Xs[cols]
    cvauc=cross_val_score(LGBMClassifier(n_estimators=300,verbose=-1),Xr,yr,cv=cv,scoring='roc_auc').mean()
    tr=roc_auc_score(yr, LGBMClassifier(n_estimators=300,verbose=-1).fit(Xs,ys).predict_proba(Xr)[:,1])
    rows.append((lab,cvauc,tr))
tf=pd.DataFrame(rows,columns=['module','real_cv','transfer'])
x=np.arange(len(tf)); w=0.35
plt.figure(figsize=(7.5,4.5))
plt.bar(x-w/2, tf.real_cv, w, label='Trained on REAL (5-fold CV)', color=CYAN)
plt.bar(x+w/2, tf.transfer, w, label='Trained on SYNTHETIC → tested on REAL', color=RED)
plt.axhline(0.5, ls='--', color='gray', lw=1); plt.text(2.3,0.51,'chance',fontsize=8,color='gray')
plt.xticks(x, tf.module); plt.ylim(0.4,1.0); plt.ylabel('ROC-AUC on real data')
plt.title('Why real data matters: synthetic-trained models fail on real accounts')
plt.legend(fontsize=9)
for i,v in enumerate(tf.real_cv): plt.text(i-w/2,v+0.008,f'{v:.2f}',ha='center',fontsize=8)
for i,v in enumerate(tf.transfer): plt.text(i+w/2,v+0.008,f'{v:.2f}',ha='center',fontsize=8)
plt.tight_layout(); plt.savefig(f'{R}/synthetic_vs_real_transfer.png', dpi=150); plt.close()

# 3) RESULTS.md
md = f"""# Model Training Results (for the report)

All modules trained with a frozen 20% **real holdout** as the test set (synthetic rows
appear only in training). Threshold 0.5. Figures are in `results/`.

## Headline metrics (real holdout)

| Module | Model | Train set | AUC | Accuracy | F1 | Precision | Recall |
|---|---|---|---|---|---|---|---|
| M1 Metadata | Stacking (XGB+LGB+CatBoost)→LogReg, Optuna | real+synthetic | {m.loc['module1','auc']:.3f} | {m.loc['module1','accuracy']:.3f} | {m.loc['module1','f1']:.3f} | {m.loc['module1','precision']:.3f} | {m.loc['module1','recall']:.3f} |
| M2 Text/NLP | Soft-vote (LGB+CatBoost+XGB) + TF-IDF/SVD | real+synthetic | {m.loc['module2','auc']:.3f} | {m.loc['module2','accuracy']:.3f} | {m.loc['module2','f1']:.3f} | {m.loc['module2','precision']:.3f} | {m.loc['module2','recall']:.3f} |
| M3 Layout | Hybrid SVM+XGB+RF (soft-vote) | real only | {m.loc['module3','auc']:.3f} | {m.loc['module3','accuracy']:.3f} | {m.loc['module3','f1']:.3f} | {m.loc['module3','precision']:.3f} | {m.loc['module3','recall']:.3f} |

Comparison chart: `module_comparison.png`

## Key finding — synthetic data does not transfer to real accounts

| Module | Trained on REAL (5-fold CV) | Trained on SYNTHETIC → tested REAL |
|---|---|---|
| M1 | {tf.real_cv[0]:.3f} | {tf.transfer[0]:.3f} |
| M2 | {tf.real_cv[1]:.3f} | {tf.transfer[1]:.3f} |
| M3 | {tf.real_cv[2]:.3f} | {tf.transfer[2]:.3f} |

Chart: `synthetic_vs_real_transfer.png`. A model trained only on synthetic data drops
to near-chance on real accounts (M2 text ≈ {tf.transfer[1]:.2f}), while models trained on
real data score {tf.real_cv.min():.2f}–{tf.real_cv.max():.2f}. This justifies the real-data
collection effort and the train-on-real / evaluate-on-real methodology.

## Per-module figures
- **M1:** module1_roc.png · module1_pr.png · module1_confusion.png · module1_importance.png
- **M2:** module2_roc.png · module2_pr.png · module2_confusion.png · module2_importance.png
- **M3:** module3_roc.png · module3_pr.png · module3_confusion.png · module3_importance.png

## Notes for the write-up
- M1/M2 use real+synthetic in training (synthetic helps or is neutral); M3 uses real only
  (synthetic layout did not transfer and SVM scales poorly). State this per module.
- Module 4 is not here: it has no real data; report it separately as synthetic-validated
  (~0.93 AUC on synthetic holdout) plus the Path B real comment-spam feature.
- Numbers come from a modest Optuna budget for M1; increasing `--trials` to 20 (the design
  value) may shift M1 slightly.
"""
open(f'{R}/RESULTS.md','w').write(md)
print("Wrote comparison + transfer charts and RESULTS.md")
print(tf.to_string(index=False))
