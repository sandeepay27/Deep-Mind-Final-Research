"""features.py — shared feature-engineering functions.

These are lifted verbatim from train_module1.py / train_module2.py / train_module3.py
so that training and serving can never drift. Module 4 has no engineering step: its
pipeline consumes the raw FEATS columns directly (see MODULE4_FEATS below).

DO NOT edit the per-module engineer() functions independently in the training
scripts — those scripts import from here.
"""
from __future__ import annotations
import math
from collections import Counter

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Module 1 — Metadata
# ---------------------------------------------------------------------------
def engineer_module1(df: pd.DataFrame) -> pd.DataFrame:
    """Metadata feature engineering (NaN-safe; works on real + synthetic)."""
    d = df.copy()
    # coerce any numeric column that leaked in as string (mixed/pre-scaled sources)
    for c in d.columns:
        if c not in ('platform', 'data_source', 'split', 'username', 'bio_text'):
            d[c] = pd.to_numeric(d[c], errors='coerce')
    for c in ['followers', 'following', 'posts', 'account_age_days', 'num_likes']:
        if c in d:
            d[f'{c}_log'] = np.log1p(d[c].clip(lower=0))
    if {'followers', 'posts_per_day'} <= set(d.columns):
        d['activity_index'] = d['followers'].fillna(0) * d['posts_per_day'].fillna(0)
    if {'followers', 'following'} <= set(d.columns):
        d['follower_deficit'] = (d['following'] - d['followers']).clip(lower=0)
    if 'account_age_days' in d:
        d['very_new_account'] = (d['account_age_days'] < 30).astype(float)
    return d


MODULE1_NUM_COLS = [
    'followers', 'following', 'follower_following_ratio', 'account_age_days',
    'posts', 'posts_per_day', 'num_friends', 'num_likes', 'verified',
    'followers_log', 'following_log', 'posts_log', 'account_age_days_log',
    'num_likes_log', 'activity_index', 'follower_deficit', 'very_new_account',
]


# ---------------------------------------------------------------------------
# Module 2 — Text / NLP
# ---------------------------------------------------------------------------
SPAM = ['free', 'crypto', 'follow', 'click', 'http', 'promo', 'buy', 'win', ' dm ', 'link',
        'subscribe', 'check out', 'giveaway', 'bit.ly', 'cutt.ly', 'onlyfans', 'cash']


def entropy(s) -> float:
    s = str(s)
    if not s:
        return 0.0
    n = len(s)
    return -sum((v / n) * math.log2(v / n) for v in Counter(s).values())


def engineer_module2(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d['username'] = d['username'].fillna('').astype(str)
    d['bio_text'] = d['bio_text'].fillna('').astype(str)
    u, b, low = d['username'], d['bio_text'], d['bio_text'].str.lower()
    for c in ['bio_length', 'username_length', 'username_randomness', 'suspicious_links_in_bio',
              'digits_count', 'digit_ratio', 'special_char_count', 'repeat_char_count']:
        if c in d:
            d[c] = pd.to_numeric(d[c], errors='coerce')
    d['username_length'] = d.get('username_length', np.nan)
    d['username_length'] = d['username_length'].fillna(u.str.len())
    d['bio_length'] = d.get('bio_length', np.nan)
    d['bio_length'] = d['bio_length'].fillna(b.str.len())
    d['digits_count'] = d.get('digits_count', np.nan)
    d['digits_count'] = d['digits_count'].fillna(u.map(lambda s: sum(c.isdigit() for c in s)))
    d['digit_ratio'] = d.get('digit_ratio', np.nan)
    d['digit_ratio'] = d['digit_ratio'].fillna(d['digits_count'] / d['username_length'].replace(0, np.nan))
    d['special_char_count'] = d.get('special_char_count', np.nan)
    d['special_char_count'] = d['special_char_count'].fillna(u.map(lambda s: sum(not c.isalnum() for c in s)))
    d['repeat_char_count'] = d.get('repeat_char_count', np.nan)
    d['repeat_char_count'] = d['repeat_char_count'].fillna(
        u.map(lambda s: sum(1 for i in range(1, len(s)) if s[i] == s[i - 1])))
    d['username_randomness'] = d.get('username_randomness', np.nan)
    d['username_randomness'] = d['username_randomness'].fillna(u.map(entropy))
    d['lexical_entropy'] = u.map(entropy)
    d['hashtag_density'] = b.map(lambda s: (s.count('#') + s.count('@')) / (len(s) + 1))
    d['repetition_ratio'] = d['repeat_char_count'] / d['username_length'].replace(0, np.nan)
    d['bio_completeness'] = (d['bio_length'] > 20).astype(float)
    d['spam_score'] = sum(low.str.contains(w, regex=False).astype(int) for w in SPAM)
    if 'suspicious_links_in_bio' in d:
        d['suspicious_links_in_bio'] = d['suspicious_links_in_bio'].fillna(low.str.contains('http').astype(int))
    return d


MODULE2_NUM_COLS = [
    'bio_length', 'username_length', 'username_randomness', 'suspicious_links_in_bio',
    'digits_count', 'digit_ratio', 'special_char_count', 'repeat_char_count',
    'lexical_entropy', 'hashtag_density', 'repetition_ratio', 'bio_completeness', 'spam_score',
]


# ---------------------------------------------------------------------------
# Module 3 — Layout & Asset Consistency
# ---------------------------------------------------------------------------
MODULE3_FLAGS = [
    'profile_pic_available', 'cover_photo_available', 'account_public',
    'tagged_posts_available', 'story_highlights_available', 'pinned_posts_available',
    'location_available', 'has_video', 'layout_completeness',
]


def engineer_module3(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    for c in ['profile_pic_available', 'cover_photo_available', 'account_public',
              'tagged_posts_available', 'story_highlights_available', 'pinned_posts_available',
              'location_available', 'video_count']:
        if c in d:
            d[c] = pd.to_numeric(d[c], errors='coerce')
    d['has_video'] = (d['video_count'].fillna(0) > 0).astype(float) if 'video_count' in d else 0.0
    present = [c for c in ['profile_pic_available', 'cover_photo_available', 'account_public',
               'tagged_posts_available', 'story_highlights_available', 'pinned_posts_available',
               'location_available'] if c in d]
    d['layout_completeness'] = d[present].sum(axis=1, min_count=1)
    return d


# ---------------------------------------------------------------------------
# Module 4 — Behaviour (no engineering step; raw FEATS consumed directly)
# ---------------------------------------------------------------------------
MODULE4_FEATS = [
    'caption_similarity_score', 'content_similarity_score', 'follow_unfollow_rate',
    'spam_comments_rate', 'generic_comment_rate',
]
