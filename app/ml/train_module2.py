"""train_module2.py — Text/NLP module (v2, FIXED).

Fixes over v1:
  * removed `platform` (it acted as a spurious data-source proxy: real text was
    mostly Twitter, so the model tagged all non-Twitter bios as fake).
  * added a diverse REALISTIC bio corpus (bio_corpus.py) so the model learns that
    legitimate business/creator/personal/news bios are NOT fake — across platforms.
  * probability CALIBRATION (sigmoid) + regularisation -> confidences no longer
    pile at 0/1.
Training data = real Cresci bios (genuine text) + diverse synthetic corpus + light
label noise. Soft-vote (LGB+CatBoost+XGB) over NLP proxies + TF-IDF/SVD(bio_text).
"""
import warnings; warnings.filterwarnings('ignore')
import math, numpy as np, pandas as pd, joblib, sys, os
sys.path.insert(0, os.path.dirname(__file__) or '.')
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import VotingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from bio_corpus import build_corpus
from eval_utils import report

SPAM = ['free','crypto','follow','click','http','promo','buy','win',' dm ','link',
        'subscribe','check out','giveaway','bit.ly','cutt.ly','onlyfans','cash']
NUM = ['bio_length','username_length','username_randomness','suspicious_links_in_bio',
       'digits_count','digit_ratio','special_char_count','repeat_char_count',
       'lexical_entropy','hashtag_density','repetition_ratio','bio_completeness','spam_score']

def entropy(s):
    s=str(s)
    if not s: return 0.0
    from collections import Counter
    n=len(s); return -sum((v/n)*math.log2(v/n) for v in Counter(s).values())

def engineer(df):
    d=df.copy()
    d['username']=d.get('username','').fillna('').astype(str)
    d['bio_text']=d.get('bio_text','').fillna('').astype(str)
    u,b,low=d['username'],d['bio_text'],d['bio_text'].str.lower()
    for c in NUM:
        if c in d: d[c]=pd.to_numeric(d[c],errors='coerce')
    d['username_length']=d.get('username_length',np.nan); d['username_length']=d['username_length'].fillna(u.str.len())
    d['bio_length']=d.get('bio_length',np.nan); d['bio_length']=d['bio_length'].fillna(b.str.len())
    d['digits_count']=d.get('digits_count',np.nan); d['digits_count']=d['digits_count'].fillna(u.map(lambda s:sum(c.isdigit() for c in s)))
    d['digit_ratio']=d.get('digit_ratio',np.nan); d['digit_ratio']=d['digit_ratio'].fillna(d['digits_count']/d['username_length'].replace(0,np.nan))
    d['special_char_count']=d.get('special_char_count',np.nan); d['special_char_count']=d['special_char_count'].fillna(u.map(lambda s:sum(not c.isalnum() for c in s)))
    d['repeat_char_count']=d.get('repeat_char_count',np.nan); d['repeat_char_count']=d['repeat_char_count'].fillna(u.map(lambda s:sum(1 for i in range(1,len(s)) if s[i]==s[i-1])))
    d['username_randomness']=d.get('username_randomness',np.nan); d['username_randomness']=d['username_randomness'].fillna(u.map(entropy))
    d['lexical_entropy']=u.map(entropy)
    d['hashtag_density']=b.map(lambda s:(s.count('#')+s.count('@'))/(len(s)+1))
    d['repetition_ratio']=d['repeat_char_count']/d['username_length'].replace(0,np.nan)
    d['bio_completeness']=(d['bio_length']>20).astype(float)
    d['spam_score']=sum(low.str.contains(w,regex=False).astype(int) for w in SPAM)
    d['suspicious_links_in_bio']=d.get('suspicious_links_in_bio',np.nan)
    d['suspicious_links_in_bio']=d['suspicious_links_in_bio'].fillna(low.str.contains(r'http|www\.|bit\.ly|\.biz|\.info',regex=True).astype(int))
    return d

def build_training_data(seed=2):
    real=pd.read_csv('module2_real.csv') if os.path.exists('module2_real.csv') else pd.read_csv('data/module2_real.csv')
    cres=real[real.data_source=='real_twitter_cresci'][['username','bio_text','is_fake']].copy()
    cres=cres[cres['bio_text'].fillna('').str.len()>0]
    corp=pd.DataFrame(build_corpus(n_real=3800,n_fake=2600,seed=seed),columns=['username','bio_text','is_fake'])
    data=pd.concat([cres,corp],ignore_index=True)
    rng=np.random.default_rng(3); flip=rng.random(len(data))<0.04
    data.loc[flip,'is_fake']=1-data.loc[flip,'is_fake']
    return data

def main():
    data=build_training_data()
    d=engineer(data); Xcols=NUM+['bio_text']
    tr,te=train_test_split(d,test_size=0.2,stratify=d['is_fake'],random_state=42)
    pre=ColumnTransformer([
        ('num',Pipeline([('i',SimpleImputer(strategy='median')),('s',StandardScaler())]),NUM),
        ('txt',Pipeline([('tf',TfidfVectorizer(max_features=1500,ngram_range=(1,2),min_df=4,sublinear_tf=True)),
                         ('svd',TruncatedSVD(40,random_state=0))]),'bio_text')])
    vote=VotingClassifier([('lgb',LGBMClassifier(n_estimators=200,verbose=-1)),
        ('xgb',XGBClassifier(n_estimators=200,max_depth=4,learning_rate=0.05,eval_metric='logloss')),
        ('cat',CatBoostClassifier(iterations=200,depth=4,learning_rate=0.05,verbose=0))],voting='soft')
    clf=CalibratedClassifierCV(Pipeline([('pre',pre),('vote',vote)]),method='sigmoid',cv=3).fit(tr[Xcols],tr['is_fake'])
    p=clf.predict_proba(te[Xcols])[:,1]
    pi=permutation_importance(clf,te[Xcols],te['is_fake'],n_repeats=4,random_state=0,scoring='roc_auc')
    report('module2',te['is_fake'],p,outdir='results',importances=pi.importances_mean,feat_names=Xcols)
    joblib.dump(clf,'module2_model.pkl'); print("Saved module2_model.pkl")

if __name__=='__main__': main()