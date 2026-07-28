"""
train_module1.py  —  TEMPLATE that Modules 2-4 clone.

Recipe (per the DeepMind design):
  feature engineering -> ColumnTransformer -> Optuna-tuned LightGBM
  -> Stacking(XGBoost + LightGBM + CatBoost) with LogisticRegression meta
  -> evaluate on the FROZEN REAL HOLDOUT (split == 'test')
  -> SHAP top features -> save pipeline artifact.

Honesty rule baked in: we fit on `split=='train'` and report metrics ONLY on
`split=='test'` (real accounts). Synthetic rows live only in train.

Usage:
  python train_module1.py --data module1_combined.csv --trials 20
  python train_module1.py --data module1_real.csv     --trials 20   # real-only
"""
import argparse, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, joblib
warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'backend' / 'app'))
from inference.features import engineer_module1 as engineer  # noqa: E402  shared with serving

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import StackingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)
try:
    from catboost import CatBoostClassifier
    HAVE_CAT = True
except Exception:
    HAVE_CAT = False


def build_stack(lgb_params: dict, num_cols: list) -> Pipeline:
    pre = ColumnTransformer([
        ('num', Pipeline([('imp', SimpleImputer(strategy='median')),
                          ('sc', StandardScaler())]), num_cols),
        ('cat', Pipeline([('imp', SimpleImputer(strategy='most_frequent')),
                          ('oh', OneHotEncoder(handle_unknown='ignore'))]), ['platform']),
    ], remainder='drop')

    base = [
        ('xgb', XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05,
                              subsample=0.9, eval_metric='logloss', n_jobs=-1)),
        ('lgb', LGBMClassifier(**lgb_params, verbose=-1)),
    ]
    if HAVE_CAT:
        base.append(('cat', CatBoostClassifier(iterations=300, depth=5,
                     learning_rate=0.05, verbose=0)))
    stack = StackingClassifier(estimators=base,
                               final_estimator=LogisticRegression(max_iter=1000),
                               cv=StratifiedKFold(5, shuffle=True, random_state=0),
                               n_jobs=-1)
    return Pipeline([('eng_pre', pre), ('stack', stack)])


def tune_lgb(X, y, n_trials):
    """Optuna Bayesian search on LightGBM (AUC, 5-fold CV)."""
    num_pre = ColumnTransformer([
        ('num', SimpleImputer(strategy='median'),
         [c for c in X.columns if X[c].dtype != object and c != 'platform']),
    ], remainder='drop')

    def objective(t):
        params = dict(
            n_estimators=t.suggest_int('n_estimators', 100, 400),
            max_depth=t.suggest_int('max_depth', 3, 8),
            learning_rate=t.suggest_float('learning_rate', 0.01, 0.2, log=True),
            num_leaves=t.suggest_int('num_leaves', 15, 63),
            subsample=t.suggest_float('subsample', 0.6, 1.0),
            colsample_bytree=t.suggest_float('colsample_bytree', 0.6, 1.0),
        )
        pipe = Pipeline([('p', num_pre), ('m', LGBMClassifier(**params, verbose=-1))])
        return cross_val_score(pipe, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0),
                               scoring='roc_auc').mean()

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study.best_params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='module1_combined.csv')
    ap.add_argument('--trials', type=int, default=20)
    ap.add_argument('--out', default='module1_model.pkl')
    args = ap.parse_args()

    df = engineer(pd.read_csv(args.data))
    tr, te = df[df.split == 'train'], df[df.split == 'test']
    ycol = 'is_fake'
    drop = [c for c in [ycol, 'data_source', 'split'] if c in df]
    Xtr, ytr = tr.drop(columns=drop), tr[ycol]
    Xte, yte = te.drop(columns=drop), te[ycol]

    print(f"train={len(tr)} (real+synth)  test={len(te)} (REAL holdout)")
    Xtr_tune = Xtr.drop(columns=[c for c in ['data_source', 'split', 'username', 'bio_text']
                                 if c in Xtr], errors='ignore')
    best = tune_lgb(Xtr_tune, ytr, args.trials)
    print("Optuna best LGB:", best)

    num = ['followers', 'following', 'follower_following_ratio', 'account_age_days',
           'posts', 'posts_per_day', 'num_friends', 'num_likes', 'verified',
           'followers_log', 'following_log', 'posts_log', 'account_age_days_log',
           'num_likes_log', 'activity_index', 'follower_deficit', 'very_new_account']
    num_cols = [c for c in num if c in Xtr.columns]
    pipe = build_stack(best, num_cols)
    pipe.fit(Xtr, ytr)
    p = pipe.predict_proba(Xte)[:, 1]

    from sklearn.inspection import permutation_importance
    from eval_utils import report
    pi = permutation_importance(pipe, Xte, yte, n_repeats=5, random_state=0, scoring='roc_auc')
    report('module1', yte, p, outdir='results',
           importances=pi.importances_mean, feat_names=list(Xte.columns))

    joblib.dump(pipe, args.out)
    print("Saved:", args.out)


if __name__ == '__main__':
    main()
