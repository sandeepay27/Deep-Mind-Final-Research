# Fake Account Detector

A multi-modal fake social-media account detection system for Instagram, Facebook, and X.
Four independent ML modules score different signal families — account **metadata**,
**text/NLP** (username + bio), profile **layout/asset** consistency, and **behaviour**
(spam/similarity patterns) — and are combined into a single verdict by a transparent,
weight-adjustable fusion layer. A live Playwright collector can scrape a public profile
in real time (with step-by-step screenshots) as an alternative to manual/test-data input.

This is a research/demo system, not a production moderation tool. See
[Honesty notes](#honesty-notes--known-limitations) below for what's real-data-validated
vs. synthetic-validated.

## Project layout

```
app/
├── backend/           FastAPI service — model serving, feature engineering, Playwright collector
│   ├── app/
│   ├── models/         the 6 trained .pkl pipelines (module1-4, fusion, comment_spam)
│   ├── results/         metrics_summary.csv + report figures, served at /results
│   ├── screenshots/      runtime Playwright captures, served at /screenshots (gitignored)
│   ├── sessions/         saved login sessions for the collector (gitignored)
│   └── requirements.txt
├── frontend/          React + TypeScript SPA (Vite)
├── ml/                Original training scripts, datasets, and reference notebooks
└── docker-compose.yml  api + frontend, for a one-command run
```

## Tech stack

**Backend** — Python 3.12 · FastAPI · Uvicorn · Pydantic v2 · scikit-learn · XGBoost ·
LightGBM · CatBoost · joblib · pandas · numpy · Playwright (async, Chromium).

**Frontend** — React 19 + TypeScript · Vite 8 · React Router 7 · TanStack Query 5 ·
Tailwind CSS v4 · Recharts · Zod · openapi-typescript / openapi-fetch (typed API client
generated from the backend's OpenAPI schema).

**Infra** — Docker + docker-compose (nginx reverse-proxies the built frontend to the API
container). No database — see [Database](#database) below.

## Database

**None is used or required.** The service is stateless: the six trained model
pipelines are loaded from `backend/models/*.pkl` at process startup and held in memory;
there is no persistence layer, no user accounts, and nothing is written except transient
Playwright screenshots (`backend/screenshots/`) and optional saved login sessions
(`backend/sessions/`), both plain files on disk. If a future feature needs one (e.g.
caching scrape history), add `infrastructure/docker-compose.db.yml` at that point — it
isn't needed for anything currently in this repo.

---

## Requirements (exact versions this was built and verified against)

| Tool | Version | Notes |
|---|---|---|
| Python | **3.12.x** (built with 3.12.1) | **Do not use 3.13** — CatBoost/LightGBM wheel availability and the pinned `xgboost==2.1.4` are not guaranteed on 3.13 at time of writing. |
| Node.js | 22.x (built with 22.19.0) | 20.x should also work (Vite 8 requires Node ≥ 20). |
| npm | 10.x | ships with the Node version above. |
| Docker / Docker Compose | any recent version | only needed for the containerized run. |

**Windows-specific:** `app/main.py` forces `asyncio.WindowsProactorEventLoopPolicy()` at
import time. Without it, uvicorn on Windows can end up on `SelectorEventLoop`, which
doesn't implement subprocess creation — Playwright's `chromium.launch()` then fails with
`NotImplementedError` on every live request. If you ever see that error, check this
policy is still set before anything else in `app/main.py`.

**If `pip install` succeeds but the server won't start** (e.g.
`ModuleNotFoundError: No module named 'pydantic_core._pydantic_core'`), your venv's
`pyvenv.cfg` most likely points at the wrong Python version — compiled extensions like
`pydantic_core` are built for one specific interpreter ABI. Check
`backend/venv/pyvenv.cfg` → `home = ...`; if it's not your Python 3.12 install, delete
`backend/venv` and recreate it explicitly with the 3.12 interpreter (`py -3.12 -m venv
venv` on Windows), not a bare `python -m venv venv` that might resolve to a different
default Python on `PATH`.

Backend Python packages are pinned/floored in `backend/requirements.txt`; the key pin is
**`xgboost==2.1.4` exactly** — the shipped `.pkl` models were serialized with a newer
XGBoost binary format that only 2.1.4+ can deserialize reliably in this environment
(later 3.x installs raised `XGBoostError: input stream corrupted` on load). `scikit-learn`,
`numpy`, `lightgbm`, and `catboost` are floored at the versions below because the models
were pickled with newer library builds than older pins support:

```
fastapi==0.115.6
uvicorn[standard]==0.34.0
pydantic==2.10.4
pydantic-settings==2.7.1
python-dotenv==1.0.1
python-multipart==0.0.20
scikit-learn>=1.9.0
xgboost==2.1.4
lightgbm>=4.6.0
catboost>=1.2.10
joblib>=1.4.2
pandas>=2.2.3
numpy>=2.5.1
playwright==1.49.1
```

Frontend package versions are pinned in `frontend/package.json` (React 19, Vite 8,
Tailwind v4, TypeScript ~6.0). `npm install` needs `--legacy-peer-deps` because
`openapi-typescript`'s peer range hasn't caught up to TypeScript 6 yet.

---

## Setup & running — backend and frontend separately

### 1. Backend (FastAPI)

```bash
cd app/backend

# create a Python 3.12 virtual environment (use the exact 3.12 interpreter path if you
# have multiple Python versions installed, e.g. `py -3.12 -m venv venv` on Windows)
python3.12 -m venv venv

# activate it
source venv/bin/activate          # macOS/Linux
venv\Scripts\activate             # Windows cmd
venv\Scripts\Activate.ps1         # Windows PowerShell
source venv/Scripts/activate      # windows git bash

# Below commands run only in initial running
python -m pip install --upgrade pip
pip install -r requirements.txt

# one-time: download the Chromium binary Playwright drives
playwright install chromium       # add --with-deps on a fresh Linux host

# secrets: create backend/.env (gitignored) — see "Configuration" below

# To run application
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Backend is now at **http://127.0.0.1:8000** — interactive API docs at `/docs`, OpenAPI
schema at `/openapi.json`, health check at `/api/health`.

### 2. Frontend (React + Vite)

```bash
cd app/frontend
npm install --legacy-peer-deps
npm run dev
```

Frontend dev server is at **http://localhost:5173**. Vite's dev proxy (`vite.config.ts`)
forwards `/api`, `/screenshots`, and `/results` to `http://127.0.0.1:8000`, so the backend
must already be running on port 8000 (step 1) before you load the page.

To regenerate the typed API client after changing a backend Pydantic schema:

```bash
cd app/frontend
npx openapi-typescript http://127.0.0.1:8000/openapi.json -o src/api/schema.d.ts
```

### 3. Everything at once via Docker

```bash
cd app
docker compose up --build
```

This builds and runs two containers: `api` (FastAPI + Playwright/Chromium, port 8000)
and `frontend` (static build served by nginx, which reverse-proxies `/api`,
`/screenshots`, `/results` to `api:8000`, port 5173 → container port 80). Open
**http://localhost:5173**. Credentials are read from `backend/.env` via `env_file:` in
`docker-compose.yml`; screenshots/sessions are bind-mounted so they persist across
container restarts.

---

## Configuration

Create `app/backend/.env` (gitignored — never commit it). The collector reads these; all
are optional except when you enable live Instagram/Facebook auto-login:

```bash
## Facebook
FACEBOOK_URL=https://web.facebook.com/
FACEBOOK_USERNAME=your_fb_username_or_phone
FACEBOOK_PASSWORD=your_fb_password

## Instagram
INSTAGRAM_URL=https://www.instagram.com/
INSTAGRAM_USERNAME=your_ig_username
INSTAGRAM_PASSWORD=your_ig_password

## Collector behaviour
COLLECTOR_AUTO_LOGIN=true      # attempt scripted login with the creds above when no
                                # saved session exists yet (see "Live login" below)
COLLECTOR_HEADLESS=true
```

`COLLECTOR_AUTO_LOGIN` is read via `app/core/config.py` → `pydantic-settings` (which
parses `.env` directly) — **not** via a raw `os.getenv()` call, so it only takes effect
if it's actually a field on `Settings` in `core/config.py`. If you add new collector env
vars, add them there too, or they'll be silently ignored.

### Live login: what actually happens (read this before relying on it)

With `COLLECTOR_AUTO_LOGIN=true` and no `backend/sessions/<platform>.json` yet, the
collector — on the first live request for that platform — navigates to the login page,
fills the credentials from `.env`, and submits. From there:

- **If the platform accepts the login outright** (no checkpoint): the collector uses the
  in-app search bar to find and open the target profile (search selectors are
  best-effort/unverified — see limitations below), then **saves the session** to
  `backend/sessions/<platform>.json`. Every later request for that platform reuses the
  session file directly and skips login entirely — confirmed working for Facebook in
  testing (session saved, reused on the next run, no repeated login).
- **If the platform throws a device/code verification checkpoint** (a QR-code "scan with
  your phone" prompt on Facebook, or an SMS/email code-entry page on Instagram) — this is
  standard Meta anti-bot behaviour for any brand-new automated browser session, not a bug
  or a selector problem. The collector detects it, logs a clear warning, and **falls back
  to the existing anonymous-profile scrape** rather than hanging (bounded to well under a
  minute either way). Observed in testing: Facebook logged in cleanly on most runs;
  Instagram consistently threw a code-entry checkpoint.

**To get past a checkpoint once and for all**, run the one-time manual flow yourself in a
normal desktop environment (needs a real browser window and, for Instagram, access to
whatever inbox/phone receives the verification code):

```bash
cd app/backend
venv\Scripts\python.exe app\collector\profile_collector.py --save-session instagram
venv\Scripts\python.exe app\collector\profile_collector.py --save-session facebook
```

This opens a **headful** Chromium window, you log in (and complete whatever checkpoint
appears) manually, then press Enter in the terminal — it saves
`backend/sessions/<platform>.json`, which every later run (scripted login or not) reuses
automatically, skipping login and any checkpoint for good. This is the same file the
auto-login path writes on a clean login, so both routes converge on the same reusable
session. `sessions/` is gitignored — never commit these files, they contain live cookies.

CORS origins, model/results/screenshots paths, and fusion weight defaults live in
`backend/app/core/config.py` if you need to change them (e.g. a different frontend
origin in production).

---

## How to test the system — step by step

### A. Smoke-test the backend alone

```bash
curl http://127.0.0.1:8000/api/health
# {"status":"ok","models":{"metadata":true,"text":true,"layout":true,"behaviour":true,
#  "fusion":true,"comment_spam":true},"errors":{}}
```
If any model shows `false`, check the `errors` object — most commonly a Python/library
version mismatch (see the exact pins above).

```bash
curl http://127.0.0.1:8000/api/samples          # built-in demo profiles
curl http://127.0.0.1:8000/api/metrics          # metrics table + figure URLs
```

Or just open **http://127.0.0.1:8000/docs** and try any endpoint from the Swagger UI.

### B. Manual / test-data mode (no network access needed)

1. Open **http://localhost:5173** → **Complete System** (default page).
2. Click **Use test data / manual**, pick a sample from **Load a sample profile** — 8
   built-in profiles across Instagram/Facebook/X, spanning obvious-real, obvious-fake,
   and two deliberately borderline/medium-confidence cases.
3. Click **Run analysis** → this navigates to `/analyze/result`, a dedicated results page
   with a verdict card (FAKE/REAL + confidence + probability gauge), a radar chart of the
   4 module scores, editable weight sliders, and per-module breakdown cards. Use **New
   analysis** (top right) to go back and run another.
4. Drag a weight slider on the result page — the verdict/gauge/radar recompute instantly
   client-side, no new request.
5. Tick **Use experimental GBM fusion** (only does something once you've loaded a
   sample that populates all 4 modules) — `fusion_mode` switches to `gbm_experimental`.
6. Repeat with each of the four **Module N** sidebar pages — each runs only that module
   via `POST /api/module/{name}` and navigates to `/module/{name}/result`, showing a
   probability gauge and indicator bars for that module alone.
7. **Comment-Spam (Path B)** page: click one of the four labelled sample sets (mixed /
   obvious spam / clean / borderline) → **Score comments** → check the per-comment spam
   labels and the account-level `mean_spam_prob` / `fraction_flagged` summary.
8. **Results & Metrics** page: confirm the metrics table and all report figures
   (ROC/PR/confusion/importance per module, fusion comparison, synthetic-vs-real
   transfer chart) render.
9. Toggle light/dark via the switch in the sidebar header (desktop) or mobile top bar —
   persists across reloads (`localStorage`), no flash on load.
10. Error handling: trigger an error (e.g. stop the backend and click **Run analysis**),
    confirm the red error banner appears, then change any input (edit a field, pick a
    different sample, switch platform) and confirm the banner clears immediately rather
    than lingering until you navigate away.

### C. Live mode (Playwright collection against a real profile)

Requires outbound internet access from the machine running the backend. Public
profiles only — this is research/demo use and automated access may violate the target
platform's Terms of Service (a disclaimer is shown in the UI).

1. On **Complete System** (or any Module page), click **Fetch live profile**.
2. Pick a platform and enter a username or full profile URL. Known-good public test
   targets used while building this:
   - Instagram: `nasa`
   - Facebook: `NASA`, `BBCNews`
   - X: not implemented yet — returns a graceful "unsupported" message, not a crash.
3. Click **Fetch** → the **Live collection steps** card appears immediately showing
   navigate → profile loaded → extracted, each with its screenshot once captured.
4. On success you'll see the extracted-features table, then the same verdict/module
   breakdown as manual mode, with **Module 4 (Behaviour)** typically flagged
   unavailable (`only 0 raw input(s) present`) — behavioural signals aren't scrapable
   from a public page, which is expected and handled via renormalised fusion weights.
5. To exercise **Path B** in live mode: paste some comments into the textarea below the
   form before fetching (Behaviour module page) or before running on the Complete
   System page — they're scored and folded into `spam_comments_rate` automatically.
6. To test the graceful-degradation path: fetch a profile that's likely to be blocked
   or heavily gated (a personal Facebook profile rather than a Page is a good example)
   and confirm `status` comes back `partial`, the UI shows a warning banner, and you
   can still see whatever fields were extracted plus fall back to editing the manual
   form pre-filled with what was captured.
7. (Optional, more reliable) Set up a saved session first — see [Live login](#live-login-what-actually-happens-read-this-before-relying-on-it)
   above — then re-run the same target: you should see richer data (e.g. real Instagram
   bio text instead of the generic "See Instagram photos and videos from…" fallback
   anonymous viewers get, plus Facebook's About-tab supplementary fields).
8. If a login attempt hits a verification checkpoint, look for a `login` step in the
   response `steps` array with `ok: false` and an explanatory `errors[]` entry — this is
   expected (see the Configuration section) and the request still completes with real
   scraped data via the fallback, just slower (well under a minute either way; every
   Playwright action in the login/search path has an explicit timeout so it can't hang).

### D. Direct API calls (useful for CI or debugging without the UI)

```bash
# whole system, manual mode
curl -X POST http://127.0.0.1:8000/api/analyze -H "Content-Type: application/json" -d '{
  "mode": "manual", "platform": "instagram",
  "features": {"followers": 41, "following": 4820, "account_age_days": 12,
               "username": "free_crypto_win2847", "bio_text": "FREE crypto giveaway"},
  "weights": {"metadata": 0.35, "text": 0.30, "layout": 0.20, "behaviour": 0.15}
}'

# whole system, live mode
curl -X POST http://127.0.0.1:8000/api/analyze -H "Content-Type: application/json" \
  -d '{"mode": "live", "platform": "instagram", "target": "nasa"}'

# one module only
curl -X POST http://127.0.0.1:8000/api/module/metadata -H "Content-Type: application/json" \
  -d '{"mode": "manual", "platform": "instagram", "features": {"followers": 41, "following": 4820}}'

# collector only (no scoring)
curl -X POST http://127.0.0.1:8000/api/collect -H "Content-Type: application/json" \
  -d '{"platform": "facebook", "target": "NASA"}'

# comment spam
curl -X POST http://127.0.0.1:8000/api/comment-spam -H "Content-Type: application/json" \
  -d '{"comments": ["FREE iPhone click here now www.promo-win.com", "great post!"]}'
```

### E. Frontend build/typecheck/lint (CI-equivalent checks)

```bash
cd app/frontend
npx tsc -b        # typecheck
npx oxlint src    # lint
npm run build     # production build (tsc -b && vite build)
```

---

## Honesty notes / known limitations

- **Real, held-out metrics:** M1 Metadata 0.97 AUC · M2 Text/NLP 0.90 · M3 Layout 0.83 ·
  Comment-spam (Path B) 0.99 — all on real, frozen holdout data. See the Results page /
  `backend/results/RESULTS.md`.
- **Module 4 (Behaviour) and the GBM fusion model are synthetic-trained** — no public
  dataset has real, per-account multimodal data. Module 4's real-world signal comes from
  Path B (`spam_comments_rate` computed from actual comment text when provided).
- **GBM fusion is opt-in and experimental** — the default scoring is a transparent
  weighted average with missing-module renormalisation, per the project brief; GBM only
  activates when all 4 modules have usable input, and on synthetic data it's
  indistinguishable from simple averaging (see `RESULTS.md`'s fusion caveat).
- **Live scraping is best-effort.** Instagram/Facebook selectors were tuned and verified
  against real profiles during development (Instagram: `nasa`; Facebook: `NASA`,
  `BBCNews`) but both platforms change their DOM frequently and may show different
  layouts by region/experiment/login-wall variant — expect occasional `partial` results,
  which the system is designed to degrade into gracefully rather than crash on.
  Instagram's `has_highlights` flag in particular is a low-confidence best-effort guess.
- **Scripted login works but checkpoints are a real, unavoidable ceiling.** Credentials
  submit and are accepted by both platforms (confirmed: correct field names, correct
  submit method). Facebook logged in cleanly in testing, session saved and reused
  successfully. Instagram consistently required a code sent to an inbox/phone this
  environment has no access to — that's Meta's own anti-automation defence for a
  brand-new browser session, not something a selector change can fix. The one-time
  manual `--save-session` flow is the practical way past it (see Configuration). The
  in-app search-bar selectors used after a clean login are implemented but could not be
  verified end-to-end for the same reason (no fully authenticated session to test
  against) — `TODO(selector)` in `profile_collector.py`'s `_search_and_open`.
- **X (Twitter) live collection is not implemented** — manual/test-data mode still works
  fully for X; `/api/collect` and live mode return a clear "unsupported" message instead
  of attempting scraping.
- **xgboost is pinned to exactly 2.1.4**, not floored — a version mismatch is the most
  likely cause of a fresh `pip install` failing to load the models (see Requirements).
