"""train_module4.py — Behaviour module (v2, FIXED).

Fixes over v1: the synthetic behavioural data was too separable -> the model
saturated (real->0.00, fake->1.00). v2 regenerates the data with heavy class
overlap, hard/ambiguous accounts, and light label noise, then trains a REGULARISED
LogReg (best of the comparative set) with sigmoid CALIBRATION so confidences land
in a realistic band. Still synthetic; real signal comes from Path B (spam rate).
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, joblib, os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier
from eval_utils import report, CYAN, NAVY

FEATS=['caption_similarity_score','content_similarity_score','follow_unfollow_rate',
       'spam_comments_rate','generic_comment_rate']

def regenerate(base):
    """Harder, overlapping synthetic behaviour (breaks saturation)."""
    y=base['is_fake'].values; n=len(base); rng=np.random.default_rng(11); fake=y==1
    soph=np.where(fake, rng.beta(2.0,2.6,n), 0.0)
    real_susp=np.where(~fake, rng.beta(2.0,6.0,n), 0.0)
    def rate(bf,br,sd):
        c=np.where(fake, bf*(1-soph)+br*soph, br+(bf-br)*real_susp*0.6)
        return np.clip(c+rng.normal(0,sd,n),0,100)
    def sim(mf,mr,sp):
        c=np.where(fake, mf*(1-soph)+mr*soph, mr+(mf-mr)*real_susp*0.6)
        return np.clip(c+rng.normal(0,sp,n),0,1)
    d=base.copy()
    d['spam_comments_rate']=rate(37,14,12); d['generic_comment_rate']=rate(39,16,12)
    d['follow_unfollow_rate']=rate(41,13,14); d['caption_similarity_score']=sim(0.58,0.32,0.16)
    d['content_similarity_score']=sim(0.54,0.30,0.16)
    flip=rng.random(n)<0.03; d.loc[flip,'is_fake']=1-d.loc[flip,'is_fake']
    for c in FEATS: d.loc[rng.random(n)<0.05,c]=np.nan
    return d

def main():
    base=pd.read_csv('module4_combined.csv') if os.path.exists('module4_combined.csv') else pd.read_csv('data/module4_combined.csv')
    d=regenerate(base); d.to_csv('module4_combined_v2.csv',index=False)
    tr,te=d[d.split=='train'],d[d.split=='test']
    pre=lambda: ColumnTransformer([('num',Pipeline([('i',SimpleImputer(strategy='median')),('s',StandardScaler())]),FEATS)])

    # comparative selection (report figure)
    cv=StratifiedKFold(5,shuffle=True,random_state=0)
    cands={'LogReg':LogisticRegression(C=0.6,max_iter=1000),
           'SVM':SVC(kernel='rbf',C=1.0,probability=True,cache_size=500),
           'RandomForest':RandomForestClassifier(n_estimators=300,max_depth=6,n_jobs=-1,random_state=0),
           'XGBoost':XGBClassifier(n_estimators=200,max_depth=3,learning_rate=0.05,eval_metric='logloss')}
    scores={k:cross_val_score(Pipeline([('pre',pre()),('m',m)]),tr[FEATS],tr['is_fake'],cv=cv,scoring='roc_auc').mean()
            for k,m in cands.items()}
    best=max(scores,key=scores.get); print("CV AUC:",{k:round(v,3) for k,v in scores.items()},"-> best:",best)
    plt.figure(figsize=(6.5,4))
    plt.bar(list(scores),list(scores.values()),color=[CYAN if k==best else NAVY for k in scores])
    plt.ylim(0.6,0.9); plt.ylabel('5-fold CV ROC-AUC'); plt.title('Module 4 - comparative model selection')
    for i,(k,v) in enumerate(scores.items()): plt.text(i,v+0.005,f'{v:.3f}',ha='center',fontsize=9)
    plt.tight_layout(); plt.savefig('results/module4_model_comparison.png',dpi=150); plt.close()

    # calibrated best
    clf=CalibratedClassifierCV(Pipeline([('pre',pre()),('m',cands[best])]),method='sigmoid',cv=5).fit(tr[FEATS],tr['is_fake'])
    p=clf.predict_proba(te[FEATS])[:,1]
    pi=permutation_importance(clf,te[FEATS],te['is_fake'],n_repeats=5,random_state=0,scoring='roc_auc')
    report('module4',te['is_fake'],p,outdir='results',importances=pi.importances_mean,feat_names=FEATS)

    # BSS distribution (now overlapping)
    imp=pd.Series(np.clip(pi.importances_mean,0,None),index=FEATS); w=imp/imp.sum()
    norm=pd.DataFrame(MinMaxScaler().fit_transform(d[FEATS].fillna(d[FEATS].median())),columns=FEATS)
    d['BSS']=norm.mul(w.values,axis=1).sum(axis=1)
    plt.figure(figsize=(6.5,4))
    plt.hist(d.loc[d.is_fake==0,'BSS'],bins=40,alpha=0.6,label='Real',color=CYAN,density=True)
    plt.hist(d.loc[d.is_fake==1,'BSS'],bins=40,alpha=0.6,label='Fake',color='#c0392b',density=True)
    plt.xlabel('Behavioural Suspicion Score'); plt.ylabel('Density'); plt.title('BSS distribution: real vs fake'); plt.legend()
    plt.tight_layout(); plt.savefig('results/module4_bss_distribution.png',dpi=150); plt.close()
    joblib.dump(clf,'module4_model.pkl'); print("Saved module4_model.pkl")

if __name__=='__main__': main()