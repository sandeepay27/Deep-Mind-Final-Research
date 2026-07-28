"""train_module3.py — Layout & Asset Consistency module (clones the M1 pattern).

Hybrid soft-voting ensemble: SVM (RBF) + XGBoost + Random Forest on layout flags.
Default trains on real-only layout data (module3_real.csv): synthetic layout did
not transfer to real (transfer AUC ~0.59) and SVM scales poorly, so real-only is
the honest, tractable choice. Evaluated on the real holdout (split == 'test').
"""
import argparse, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, joblib
warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'backend' / 'app'))
from inference.features import engineer_module3 as engineer  # noqa: E402

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import VotingClassifier, RandomForestClassifier
from sklearn.svm import SVC
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier
from eval_utils import report

FLAGS = ['profile_pic_available','cover_photo_available','account_public',
         'tagged_posts_available','story_highlights_available','pinned_posts_available',
         'location_available','has_video','layout_completeness']

def build(num_cols):
    pre = ColumnTransformer([
        ('num', Pipeline([('i',SimpleImputer(strategy='median')),('s',StandardScaler())]), num_cols),
        ('plat', Pipeline([('i',SimpleImputer(strategy='most_frequent')),
                           ('o',OneHotEncoder(handle_unknown='ignore'))]), ['platform']),
    ], remainder='drop')
    base = [('svm', SVC(kernel='rbf', C=2.0, probability=True, cache_size=500)),
            ('xgb', XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05, eval_metric='logloss')),
            ('rf',  RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=0))]
    return Pipeline([('pre',pre),('vote',VotingClassifier(base, voting='soft'))])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='module3_real.csv')
    ap.add_argument('--out', default='module3_model.pkl')
    a = ap.parse_args()
    df = engineer(pd.read_csv(a.data))
    tr, te = df[df.split=='train'], df[df.split=='test']
    drop=[c for c in ['is_fake','data_source','split'] if c in df]
    Xtr,ytr = tr.drop(columns=drop), tr['is_fake']
    Xte,yte = te.drop(columns=drop), te['is_fake']
    print(f"train={len(tr)}  test={len(te)} (REAL holdout)")
    num_cols=[c for c in FLAGS if c in Xtr.columns]
    pipe=build(num_cols); pipe.fit(Xtr,ytr)
    p=pipe.predict_proba(Xte)[:,1]
    pi=permutation_importance(pipe,Xte,yte,n_repeats=5,random_state=0,scoring='roc_auc')
    report('module3', yte, p, outdir='results',
           importances=pi.importances_mean, feat_names=list(Xte.columns))
    joblib.dump(pipe,a.out); print("Saved:",a.out)

if __name__=='__main__': main()
