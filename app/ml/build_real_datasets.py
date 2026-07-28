"""
build_real_datasets.py
----------------------
Harmonises every REACHABLE real dataset into the four-module schema and
produces, per module:
  - module{n}_real.csv      (real rows only, with data_source provenance)
  - module{n}_combined.csv  (real + synthetic, data_source tagged)

Real sources used:
  R1 InstaFake            (real Instagram; JSON)         -> M1,M2,M3
  R2 IG fake-spammer      (train.csv+test.csv)           -> M1,M2,M3
  R3 IG final-v1          (final-v1.csv)                  -> M1,M3
  R4 Cresci Twitter       (real_users.csv+fake_users.csv)-> M1,M2(real text!),M3
Module 4 has NO real source in this schema -> combined = synthetic only.
TwiBot-20 sample is unlabeled -> excluded from training data.

Numeric caveat: R3 uses normalised edge ratios and R4 uses pre-scaled floats;
these are kept but tagged by data_source so models/evaluation can filter.
"""
import json, math, os, re
import numpy as np
import pandas as pd
from datetime import datetime, timezone

UP = "/mnt/user-data/uploads"
IF = "/home/claude/instafake/data"
OUT = "/mnt/user-data/outputs"

M1_COLS = ['platform','followers','following','follower_following_ratio','account_age_days',
           'posts','posts_per_day','num_friends','num_likes','verified','is_fake','data_source']
M2_COLS = ['platform','username','bio_text','bio_length','username_length','username_randomness',
           'suspicious_links_in_bio','digits_count','digit_ratio','special_char_count',
           'repeat_char_count','is_fake','data_source']
M3_COLS = ['platform','profile_pic_available','cover_photo_available','account_public',
           'tagged_posts_available','story_highlights_available','pinned_posts_available',
           'location_available','video_count','is_fake','data_source']

# ---------- text helpers (for real strings) ----------
def char_entropy(s):
    s = str(s)
    if not s: return np.nan
    from collections import Counter
    c = Counter(s); n = len(s)
    return -sum((v/n)*math.log2(v/n) for v in c.values())

def digits(s): return sum(ch.isdigit() for ch in str(s))
def specials(s): return sum(not ch.isalnum() and not ch.isspace() for ch in str(s))
def repeats(s):
    s = str(s); return sum(1 for i in range(1,len(s)) if s[i]==s[i-1])

def frame(cols, **series):
    df = pd.DataFrame({k: series.get(k, np.nan) for k in cols})
    return df

# =====================================================================
# R4  Cresci real Twitter
# =====================================================================
def load_r4():
    r = pd.read_csv(f"{UP}/real_users.csv", engine='python', on_bad_lines='skip')
    f = pd.read_csv(f"{UP}/fake_users.csv", engine='python', on_bad_lines='skip')
    r['is_fake']=0; f['is_fake']=1
    d = pd.concat([r,f], ignore_index=True)
    num = lambda c: pd.to_numeric(d[c], errors='coerce')
    # account age from created_at, relative to latest account in the set
    ca = pd.to_datetime(d['created_at'], errors='coerce', utc=True)
    ref = ca.max()
    age = (ref - ca).dt.days
    sn = d['screen_name'].fillna('').astype(str)
    desc = d['description'].fillna('').astype(str)
    binflag = lambda c: (pd.to_numeric(d[c], errors='coerce').fillna(0) > 0.5).astype(int)
    m1 = frame(M1_COLS, platform='Twitter', followers=num('followers_count'),
               following=num('friends_count'), posts=num('statuses_count'),
               num_likes=num('favourites_count'), verified=binflag('verified'),
               account_age_days=age, is_fake=d['is_fake'], data_source='real_twitter_cresci')
    m1['follower_following_ratio']=m1['followers']/(m1['following']+1)
    m1['posts_per_day']=m1['posts']/(m1['account_age_days']+1)
    m2 = frame(M2_COLS, platform='Twitter', username=sn, bio_text=desc,
               bio_length=desc.str.len(), username_length=sn.str.len(),
               username_randomness=sn.map(char_entropy),
               suspicious_links_in_bio=desc.str.contains('http', case=False).astype(int),
               digits_count=sn.map(digits), special_char_count=sn.map(specials),
               repeat_char_count=sn.map(repeats), is_fake=d['is_fake'],
               data_source='real_twitter_cresci')
    m2['digit_ratio']=m2['digits_count']/m2['username_length'].replace(0,np.nan)
    m3 = frame(M3_COLS, platform='Twitter',
               profile_pic_available=1-binflag('default_profile_image'),
               cover_photo_available=d['profile_banner_url'].notna().astype(int),
               account_public=1-binflag('protected'),
               location_available=binflag('geo_enabled'),
               is_fake=d['is_fake'], data_source='real_twitter_cresci')
    return m1,m2,m3

# =====================================================================
# R1 InstaFake
# =====================================================================
def load_r1():
    def sub(path,label,src):
        d=pd.DataFrame(json.load(open(path))); d['is_fake']=d[label].astype(int); d['src']=src; return d
    d=pd.concat([
        sub(f"{IF}/fake-v1.0/fakeAccountData.json","isFake","real_instafake"),
        sub(f"{IF}/fake-v1.0/realAccountData.json","isFake","real_instafake"),
        sub(f"{IF}/automated-v1.0/automatedAccountData.json","automatedBehaviour","real_instafake"),
        sub(f"{IF}/automated-v1.0/nonautomatedAccountData.json","automatedBehaviour","real_instafake"),
    ], ignore_index=True)
    g=lambda c: d[c] if c in d else np.nan
    m1=frame(M1_COLS, platform='Instagram', followers=g('userFollowerCount'),
             following=g('userFollowingCount'), posts=g('userMediaCount'),
             num_likes=g('mediaLikeNumbers'), is_fake=d['is_fake'], data_source=d['src'])
    m1['follower_following_ratio']=m1['followers']/(m1['following']+1)
    m2=frame(M2_COLS, platform='Instagram', bio_length=g('userBiographyLength'),
             username_length=g('usernameLength'), digits_count=g('usernameDigitCount'),
             suspicious_links_in_bio=g('userHasExternalUrl'),
             is_fake=d['is_fake'], data_source=d['src'])
    m2['digit_ratio']=m2['digits_count']/m2['username_length'].replace(0,np.nan)
    tags=g('userTagsCount')
    m3=frame(M3_COLS, platform='Instagram', profile_pic_available=g('userHasProfilPic'),
             account_public=(1-g('userIsPrivate')) if 'userIsPrivate' in d else np.nan,
             story_highlights_available=g('userHasHighlighReels'),
             location_available=g('mediaHasLocationInfo'),
             tagged_posts_available=(tags>0).astype('float') if 'userTagsCount' in d else np.nan,
             is_fake=d['is_fake'], data_source=d['src'])
    return m1,m2,m3

# =====================================================================
# R2 IG fake-spammer  (train+test)
# =====================================================================
def load_r2():
    d=pd.concat([pd.read_csv(f"{UP}/train.csv"), pd.read_csv(f"{UP}/test.csv")], ignore_index=True)
    m1=frame(M1_COLS, platform='Instagram', followers=d['#followers'],
             following=d['#follows'], posts=d['#posts'], is_fake=d['fake'],
             data_source='real_ig_spammer')
    m1['follower_following_ratio']=m1['followers']/(m1['following']+1)
    m2=frame(M2_COLS, platform='Instagram', bio_length=d['description length'],
             digit_ratio=d['nums/length username'],
             suspicious_links_in_bio=d['external URL'], is_fake=d['fake'],
             data_source='real_ig_spammer')
    m3=frame(M3_COLS, platform='Instagram', profile_pic_available=d['profile pic'],
             account_public=1-d['private'], is_fake=d['fake'], data_source='real_ig_spammer')
    return m1,m2,m3

# =====================================================================
# R3 IG final-v1  (M3 flags + M2 username; numeric edges normalised -> skip in M1)
# =====================================================================
def load_r3():
    d=pd.read_csv(f"{UP}/final-v1.csv")
    m2=frame(M2_COLS, platform='Instagram', username_length=d['username_length'],
             digits_count=d['username_has_number'],
             suspicious_links_in_bio=d['has_external_url'], is_fake=d['is_fake'],
             data_source='real_ig_finalv1')
    m3=frame(M3_COLS, platform='Instagram', account_public=1-d['is_private'],
             is_fake=d['is_fake'], data_source='real_ig_finalv1')
    return m2,m3

def main():
    r4m1,r4m2,r4m3 = load_r4()
    r1m1,r1m2,r1m3 = load_r1()
    r2m1,r2m2,r2m3 = load_r2()
    r3m2,r3m3       = load_r3()

    real_m1 = pd.concat([r4m1,r1m1,r2m1], ignore_index=True)[M1_COLS]
    real_m2 = pd.concat([r4m2,r1m2,r2m2,r3m2], ignore_index=True)[M2_COLS]
    real_m3 = pd.concat([r4m3,r1m3,r2m3,r3m3], ignore_index=True)[M3_COLS]

    # synthetic module datasets (built earlier) + data_source tag
    syn = {n: pd.read_csv(f"{OUT}/module{n}.csv" if os.path.exists(f"{OUT}/module{n}.csv")
                          else f"{OUT}/{fn}")
           for n,fn in [(1,'module1_metadata.csv'),(2,'module2_text_nlp.csv'),
                        (3,'module3_layout.csv'),(4,'module4_behaviour.csv')]}
    for n in syn:
        syn[n]['data_source']='synthetic'

    def save(real, syn_df, cols, n):
        real.to_csv(f"{OUT}/module{n}_real.csv", index=False)
        combined = pd.concat([real, syn_df[[c for c in cols if c in syn_df.columns]]],
                             ignore_index=True)
        combined.to_csv(f"{OUT}/module{n}_combined.csv", index=False)
        print(f"M{n}: real={len(real):5d}  synthetic={len(syn_df):5d}  combined={len(combined):5d}")
        return combined

    save(real_m1, syn[1], M1_COLS, 1)
    save(real_m2, syn[2], M2_COLS, 2)
    save(real_m3, syn[3], M3_COLS, 3)
    # M4: no real source -> combined is synthetic only, tagged
    syn[4].to_csv(f"{OUT}/module4_combined.csv", index=False)
    print(f"M4: real=    0  synthetic={len(syn[4]):5d}  combined={len(syn[4]):5d}  (synthetic only)")

    print("\nReal rows by source per module:")
    for n,r in [(1,real_m1),(2,real_m2),(3,real_m3)]:
        print(f"  M{n}:", dict(r['data_source'].value_counts()))

if __name__ == '__main__':
    main()
