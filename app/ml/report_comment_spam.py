"""report_comment_spam.py — results + figures for the Path B comment-spam model.

Real data: YouTube Spam Collection (1,956 labeled comments). Proper 80/20
stratified split; report on the held-out test set. Also: classifier comparison
and top spam-indicative tokens.
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB
from sklearn.calibration import CalibratedClassifierCV
from eval_utils import report, CYAN, NAVY

R = 'results'
df = pd.read_csv('comment_spam/youtube_spam_real.csv')
X = df['CONTENT'].astype(str); y = df['CLASS'].astype(int)   # 1=spam, 0=ham
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

def feats():
    return FeatureUnion([
        ('word', TfidfVectorizer(ngram_range=(1,2), min_df=2, sublinear_tf=True)),
        ('char', TfidfVectorizer(analyzer='char_wb', ngram_range=(3,5), min_df=2, sublinear_tf=True)),
    ])

# main model: held-out evaluation + ROC/PR/confusion
pipe = Pipeline([('f', feats()), ('clf', LogisticRegression(max_iter=2000, C=4.0))]).fit(Xtr, ytr)
p = pipe.predict_proba(Xte)[:, 1]
report('comment_spam', yte, p, outdir=R, class_names=('Ham', 'Spam'))

# classifier comparison (5-fold CV on full data)
cv = StratifiedKFold(5, shuffle=True, random_state=0)
models = {'LogReg': LogisticRegression(max_iter=2000, C=4.0),
          'LinearSVC': CalibratedClassifierCV(LinearSVC(C=1.0), cv=3),
          'ComplementNB': ComplementNB()}
names, accs, f1s = [], [], []
for nm, mdl in models.items():
    pp = Pipeline([('f', feats()), ('c', mdl)])
    accs.append(cross_val_score(pp, X, y, cv=cv, scoring='accuracy').mean())
    f1s.append(cross_val_score(pp, X, y, cv=cv, scoring='f1').mean())
    names.append(nm)
xx = np.arange(len(names)); w = 0.35
plt.figure(figsize=(6.5, 4))
plt.bar(xx-w/2, accs, w, label='Accuracy', color=CYAN)
plt.bar(xx+w/2, f1s, w, label='F1', color=NAVY)
plt.xticks(xx, names); plt.ylim(0.9, 1.0); plt.ylabel('5-fold CV score')
plt.title('Comment-spam classifier comparison (real data)'); plt.legend()
for i,v in enumerate(accs): plt.text(i-w/2, v+0.002, f'{v:.3f}', ha='center', fontsize=8)
for i,v in enumerate(f1s): plt.text(i+w/2, v+0.002, f'{v:.3f}', ha='center', fontsize=8)
plt.tight_layout(); plt.savefig(f'{R}/comment_spam_model_comparison.png', dpi=150); plt.close()

# top spam-indicative tokens (word-level LogReg coefficients)
wv = TfidfVectorizer(ngram_range=(1,2), min_df=2, sublinear_tf=True)
Xw = wv.fit_transform(X); lr = LogisticRegression(max_iter=2000, C=4.0).fit(Xw, y)
coef = lr.coef_[0]; vocab = np.array(wv.get_feature_names_out())
top = np.argsort(coef)[-15:]
plt.figure(figsize=(6.5, 4.5))
plt.barh(vocab[top], coef[top], color=CYAN)
plt.xlabel('LogReg coefficient (toward SPAM)')
plt.title('Top spam-indicative tokens (real YouTube comments)')
plt.tight_layout(); plt.savefig(f'{R}/comment_spam_top_tokens.png', dpi=150); plt.close()
print("comment_spam: figures + comparison + top tokens written")
