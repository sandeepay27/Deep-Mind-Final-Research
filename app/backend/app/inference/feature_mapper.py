"""feature_mapper.py — raw collected profile / manual form input -> per-module raw frames.

Each trained pipeline expects a specific set of RAW (pre-engineer()) columns, mirrored
here from the training CSV headers:

  module1_combined.csv : platform, followers, following, follower_following_ratio,
                          account_age_days, posts, posts_per_day, num_friends,
                          num_likes, verified
  module2_combined.csv : platform, username, bio_text, bio_length, username_length,
                          username_randomness, suspicious_links_in_bio, digits_count,
                          digit_ratio, special_char_count, repeat_char_count
  module3_real.csv     : platform, profile_pic_available, cover_photo_available,
                          account_public, tagged_posts_available,
                          story_highlights_available, pinned_posts_available,
                          location_available, video_count
  module4_combined.csv : platform, caption_similarity_score, content_similarity_score,
                          follow_unfollow_rate, spam_comments_rate, generic_comment_rate

Unavailable columns are filled with NaN — every module pipeline imputes (median /
most-frequent) internally, so partial input degrades gracefully rather than failing.
"""
from __future__ import annotations
from typing import Any

import pandas as pd

RAW_COLUMNS: dict[str, list[str]] = {
    "metadata": ["followers", "following", "follower_following_ratio", "account_age_days",
                 "posts", "posts_per_day", "num_friends", "num_likes", "verified"],
    "text": ["username", "bio_text", "bio_length", "username_length", "username_randomness",
             "suspicious_links_in_bio", "digits_count", "digit_ratio", "special_char_count",
             "repeat_char_count"],
    "layout": ["profile_pic_available", "cover_photo_available", "account_public",
               "tagged_posts_available", "story_highlights_available",
               "pinned_posts_available", "location_available", "video_count"],
    "behaviour": ["caption_similarity_score", "content_similarity_score",
                  "follow_unfollow_rate", "spam_comments_rate", "generic_comment_rate"],
}

TEXT_COLUMNS = {"username", "bio_text"}

# Minimum raw signal required before we consider a module "available" for a live/manual
# request. Modules with fewer than this many non-null raw inputs are still scored (the
# pipeline can impute), but are flagged unavailable/low-confidence in the response.
MIN_NON_NULL = {"metadata": 3, "text": 1, "layout": 2, "behaviour": 1}


def build_module_frame(module: str, platform: str, features: dict[str, Any]) -> tuple[pd.DataFrame, int]:
    """Build the one-row raw DataFrame a module pipeline expects.

    `features` is a flat dict keyed by the module's raw column names (extra keys are
    ignored; missing keys become NaN). Returns (frame, non_null_count).
    """
    cols = RAW_COLUMNS[module]
    row: dict[str, Any] = {"platform": platform}
    non_null = 0
    for c in cols:
        v = features.get(c)
        if v is None or v == "":
            v = "" if c in TEXT_COLUMNS else float("nan")
        else:
            non_null += 1
        row[c] = v
    return pd.DataFrame([row]), non_null


# ---------------------------------------------------------------------------
# Live collector raw fields -> module raw column names
# ---------------------------------------------------------------------------
def map_collected_to_features(raw: dict[str, Any]) -> dict[str, Any]:
    """Translate ProfileCollector output (`raw_fields`) into the union of raw column
    names used across all four modules, so a single dict can feed every module."""
    out: dict[str, Any] = {}

    # Module 1 — metadata
    out["followers"] = raw.get("followers")
    out["following"] = raw.get("following")
    followers, following = raw.get("followers"), raw.get("following")
    if followers is not None and following:
        out["follower_following_ratio"] = followers / following if following else None
    out["posts"] = raw.get("posts")
    out["verified"] = 1.0 if raw.get("is_verified") else (0.0 if raw.get("is_verified") is False else None)
    # account_age_days, posts_per_day, num_friends, num_likes: not publicly scrapable

    # Module 2 — text/NLP
    out["username"] = raw.get("username")
    out["bio_text"] = raw.get("bio_text")

    # Module 3 — layout/asset
    out["profile_pic_available"] = _bool01(raw.get("has_profile_pic"))
    out["cover_photo_available"] = _bool01(raw.get("has_cover_photo"))
    if "is_private" in raw:
        out["account_public"] = _bool01(not raw.get("is_private"))
    out["story_highlights_available"] = _bool01(raw.get("has_highlights"))
    # tagged_posts_available, pinned_posts_available, location_available, video_count:
    # not reliably scrapable from a public profile page load

    return {k: v for k, v in out.items() if v is not None}


def _bool01(v: Any):
    if v is None:
        return None
    return 1.0 if bool(v) else 0.0
