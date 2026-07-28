"""bio_corpus.py — generate a diverse, realistic bio corpus (real + fake).

Fixes Module 2's failure mode: real human bios in the original training set came
almost only from Twitter, so genuine Instagram/Facebook bios were read as fake.
This produces varied LEGITIMATE bios (business, creator, personal, news, community,
professional) and varied SPAM bios, with deliberate overlap (real bios that use
links/CTAs; mild fake bios), so the text model learns that normal bios are not fake.
"""
import numpy as np

def build_corpus(n_real=3600, n_fake=2600, seed=0):
    rng = np.random.default_rng(seed)
    cities=['Colombo','London','Austin','Berlin','Toronto','Sydney','Nairobi','Lisbon','Denver','Manila']
    products=['coffee','bread','gear','prints','candles','jewellery','plants','sneakers','books','pastries']
    hobbies=['travel','coffee','hiking','photography','baking','running','gaming','gardening','yoga','cycling']
    roles=['correspondent','editor','reporter','analyst','columnist','producer']
    jobs=['engineer','teacher','designer','nurse','chef','architect','photographer']
    teams=['United','City','Rovers','Lakers','Tigers']

    real_templates=[
        "Official account. {prod} for every day. Shop link below.",
        "{city} based {job}. {h1} + {h2}. DM for collabs.",
        "Monthly meetups, book reviews and author Q&As.",
        "Fresh {prod} daily. Order ahead for weekend pickup.",
        "Senior {role}, foreign desk. Views my own. DMs open for tips.",
        "{h1} + {h2}. collab: hello@mail.com",
        "We make {prod}. Est. 2015. {city}.",
        "Photographer | {city} | prints available",
        "Helping small businesses grow. New posts weekly.",
        "Dad. {job}. {team} fan. Opinions my own.",
        "Handmade {prod}, shipped worldwide. Link in bio.",
        "Community page for {city} locals. Events + news.",
        "Sharing {h1} tips and honest reviews since 2018.",
        "{job} by day, {h1} by night. Based in {city}.",
        "Nonprofit supporting {h1} education. Donate via link.",
        "Your local {prod} shop. Open Tue-Sun. Order online.",
        "Writer and {role}. Newsletter link below.",
        "{h1} enthusiast documenting the journey. No DMs for promo.",
        "Family-run since 1998. Quality {prod}, fair prices.",
        "Studio for {h1} and {h2}. Bookings open.",
        "Shop now, link in bio. New {prod} drops every Friday.",   # sales-y but real (overlap)
        "DM for prices and collabs. {city}-based {job}.",           # DM but real (overlap)
        "Win a free {prod} this month — details on our page.",      # giveaway but real (overlap)
    ]
    fake_templates=[
        "FREE crypto giveaway!! click link in bio to win now",
        "WIN CASH NOW!! follow + share to enter giveaway",
        "100x gains guaranteed. Follow back always. link in bio $$$",
        "DM me for crypto investment tips, guaranteed returns",
        "Get 10k followers FAST!! link below, don't miss out",
        "Make money from home $$$ DM me ASAP to start",
        "Hot deals click here www.promo-win.biz limited time",
        "Follow back 100% !!! f4f l4l instant follow",
        "Bitcoin doubler, send 0.1 get 0.2 back, link in bio",
        "Giveaway giveaway giveaway click now to claim your prize",
        "Free followers and likes, tap the link, no login needed",
        "Earn $500/day working online, message me for details",
        "CLICK LINK to WIN iPhone 15 today only!!!",
        "Investment guru. Turn $100 into $10000. DM now.",
        "Adult content link in bio 🔥 tap now",
        "Best signals group, 90% win rate, join free link below",
        "Follow for daily motivation and tips. Link in bio.",       # mild, ambiguous (overlap)
        "Entrepreneur. DM me to grow your account fast.",           # mild scam (overlap)
        "Digital marketer helping you earn online. Link below.",    # mild (overlap)
    ]
    def fill(t):
        return t.format(city=rng.choice(cities),prod=rng.choice(products),
                        h1=rng.choice(hobbies),h2=rng.choice(hobbies),
                        role=rng.choice(roles),job=rng.choice(jobs),team=rng.choice(teams))
    def real_user():
        a=rng.choice(hobbies+products); b=rng.choice(['studio','official','co','hq','daily','store','life','club'])
        sep=rng.choice(['_','.','.','']); u=f"{a}{sep}{b}"
        if rng.random()<0.35: u+=rng.choice(['_','','.'])+str(rng.integers(1,999))  # reals sometimes have digits
        return u
    def fake_user():
        a=rng.choice(['free','win','crypto','cash','promo','followers','deal','bot','official','trader'])
        b=rng.choice(['now','win','official','fast','money','x','trader','giveaway','deals'])
        sep=rng.choice(['_','.','.',''])
        u=f"{a}{sep}{b}"
        if rng.random()<0.5: u+=str(rng.integers(10,9999))   # only ~half of fakes have digits
        return u

    rows=[]
    for _ in range(n_real):
        bio=fill(rng.choice(real_templates))
        # some real bios include a link/CTA (overlap with fake)
        if rng.random()<0.35: bio+=" link in bio"
        rows.append((real_user(), bio, 0))
    for _ in range(n_fake):
        bio=fill(rng.choice(fake_templates))
        if rng.random()<0.2: bio=bio.lower()   # some mild/lowercase spam (overlap)
        rows.append((fake_user(), bio, 1))
    rng.shuffle(rows)
    return rows

if __name__=='__main__':
    c=build_corpus(); print(len(c),"bios"); [print(r) for r in c[:6]]