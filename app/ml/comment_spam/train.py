"""
train.py — Comment-level spam classifier (Path B), trained on REAL data.

Data: YouTube Spam Collection (Alberto, Lochter & Almeida, 2015; UCI id=380),
1,956 human-labeled comments (1,005 spam / 951 ham). CC BY 4.0.
This is genuine real-world labeled data — NOT synthetic.

Model: TF-IDF (word 1-2 grams + char_wb 3-5 grams) + Logistic Regression.
5-fold CV on this data: ~0.963 accuracy, ~0.964 F1, ~0.995 ROC-AUC.

Output: comment_spam_model.pkl  (an sklearn Pipeline: raw text -> P(spam))

Usage:
    # option A: point at the 5 UCI CSVs in a folder
    python train.py --data_dir ./youtube_csvs
    # option B: use the combined CSV shipped here
    python train.py --csv youtube_spam_real.csv
"""
import argparse, glob, os
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate, StratifiedKFold


def load_data(args) -> pd.DataFrame:
    if args.csv:
        return pd.read_csv(args.csv)
    files = sorted(glob.glob(os.path.join(args.data_dir, "*.csv")))
    if not files:
        raise SystemExit(f"No CSVs found in {args.data_dir}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def build_pipeline() -> Pipeline:
    return Pipeline([
        ('feat', FeatureUnion([
            ('word', TfidfVectorizer(analyzer='word', ngram_range=(1, 2),
                                     min_df=2, sublinear_tf=True)),
            ('char', TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5),
                                     min_df=2, sublinear_tf=True)),
        ])),
        ('clf', LogisticRegression(max_iter=2000, C=4.0)),
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', default='youtube_spam_real.csv')
    ap.add_argument('--data_dir', default=None)
    ap.add_argument('--out', default='comment_spam_model.pkl')
    args = ap.parse_args()

    df = load_data(args)
    X = df['CONTENT'].astype(str)
    y = df['CLASS'].astype(int)  # 1 = spam, 0 = ham

    pipe = build_pipeline()
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    r = cross_validate(pipe, X, y, cv=cv, scoring=['accuracy', 'f1', 'roc_auc'])
    print(f"5-fold CV  acc={r['test_accuracy'].mean():.3f}  "
          f"f1={r['test_f1'].mean():.3f}  auc={r['test_roc_auc'].mean():.3f}")

    pipe.fit(X, y)
    joblib.dump(pipe, args.out)
    print("Saved:", args.out)


if __name__ == '__main__':
    main()
