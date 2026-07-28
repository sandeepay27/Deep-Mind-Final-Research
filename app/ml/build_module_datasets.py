"""
build_module_datasets.py
------------------------
Splits the expanded synthetic dataset into FOUR disjoint per-module datasets
for the DeepMind fake-account detection project, and regenerates Module 4's
behavioural features so they actually carry signal.

Rule enforced: no two modules share a *discriminative* column.
`platform` is a shared context key (used by every module's encoder) and is
exempt; `is_fake` is the label and appears in every file.

Usage:
    python build_module_datasets.py --input fake_social_media_Expanded.csv --outdir .

Reproducible: fixed RNG seed (42). Re-running yields identical Module 4 values.
"""
import argparse, os
import numpy as np
import pandas as pd

SEED = 42

# ----------------------------------------------------------------------
# Disjoint column partition
# ----------------------------------------------------------------------
M1_METADATA = ['platform', 'followers', 'following', 'follower_following_ratio',
               'account_age_days', 'posts', 'posts_per_day', 'num_friends',
               'num_likes', 'verified', 'is_fake']

M2_TEXT = ['platform', 'username', 'bio_text', 'bio_length', 'username_length',
           'username_randomness', 'suspicious_links_in_bio', 'digits_count',
           'digit_ratio', 'special_char_count', 'repeat_char_count', 'is_fake']

M3_LAYOUT = ['platform', 'profile_pic_available', 'cover_photo_available',
             'account_public', 'tagged_posts_available', 'story_highlights_available',
             'pinned_posts_available', 'location_available', 'video_count', 'is_fake']

M4_BEHAVIOUR = ['platform', 'caption_similarity_score', 'content_similarity_score',
                'follow_unfollow_rate', 'spam_comments_rate', 'generic_comment_rate',
                'is_fake']


def regenerate_module4(df: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Replace Module 4 behavioural columns with signal-bearing values.

    Why: in the original synthetic data these columns are pure noise
    (fake vs real class means are identical, univariate AUC ~0.50).

    Model: each account has a latent 'sophistication' in [0,1].
      - real accounts -> sophistication = 1 (baseline human behaviour)
      - fake accounts -> sophistication ~ Beta(2, 2.5)  (mean ~0.44)
    A fake's behavioural rate interpolates from a 'bot' centre (soph=0)
    toward the human centre (soph=1). This produces realistic overlap:
    sophisticated fakes look almost human, so the module is good but not
    trivially perfect (target univariate AUC ~0.77-0.83).
    """
    rng = np.random.default_rng(seed)
    n = len(df)
    fake = df['is_fake'].values == 1
    soph = np.where(fake, rng.beta(2.0, 2.5, n), 1.0)

    def rate(base_fake, base_real, sd):
        centre = base_fake * (1 - soph) + base_real * soph
        return np.clip(centre + rng.normal(0, sd, n), 0, 100)

    def sim(mean_fake, mean_real, spread):
        centre = mean_fake * (1 - soph) + mean_real * soph
        return np.clip(centre + rng.normal(0, spread, n), 0, 1)

    df = df.copy()
    df['spam_comments_rate']       = rate(40, 12, 11)
    df['generic_comment_rate']     = rate(42, 14, 11)
    df['follow_unfollow_rate']     = rate(44, 12, 13)
    df['caption_similarity_score'] = sim(0.62, 0.30, 0.15)
    df['content_similarity_score'] = sim(0.58, 0.28, 0.15)

    # ~5% MCAR missingness (modules impute at preprocessing time)
    for c in ['spam_comments_rate', 'generic_comment_rate', 'follow_unfollow_rate',
              'caption_similarity_score', 'content_similarity_score']:
        df.loc[rng.random(n) < 0.05, c] = np.nan
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', default='fake_social_media_Expanded.csv')
    ap.add_argument('--outdir', default='.')
    ap.add_argument('--encoding', default='latin-1')
    args = ap.parse_args()

    df = pd.read_csv(args.input, encoding=args.encoding)

    # verify disjointness
    from itertools import combinations
    groups = {'M1': set(M1_METADATA), 'M2': set(M2_TEXT),
              'M3': set(M3_LAYOUT), 'M4': set(M4_BEHAVIOUR)}
    for a, b in combinations(groups, 2):
        shared = (groups[a] & groups[b]) - {'platform', 'is_fake'}
        assert not shared, f'Column overlap between {a} and {b}: {shared}'

    df = regenerate_module4(df)

    os.makedirs(args.outdir, exist_ok=True)
    df[M1_METADATA].to_csv(f'{args.outdir}/module1_metadata.csv', index=False)
    df[M2_TEXT].to_csv(f'{args.outdir}/module2_text_nlp.csv', index=False)
    df[M3_LAYOUT].to_csv(f'{args.outdir}/module3_layout.csv', index=False)
    df[M4_BEHAVIOUR].to_csv(f'{args.outdir}/module4_behaviour.csv', index=False)
    print('Wrote 4 module datasets to', args.outdir, '| rows:', len(df))


if __name__ == '__main__':
    main()
