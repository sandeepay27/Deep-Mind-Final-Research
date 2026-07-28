"""
profile_collector.py — Playwright profile collector (SCAFFOLD).

Given a public Instagram/Facebook profile URL or username, this launches a real
Chromium browser, navigates to the profile, captures a SCREENSHOT AT EACH STEP,
and extracts best-effort public fields that the four detection modules consume.

DIVISION OF LABOUR (read this):
  * The ARCHITECTURE here is complete and correct: step logging, screenshot
    capture per step, storage_state session reuse, graceful per-field failure,
    rate limiting, raw->nothing-lost output shape.
  * The CSS/XPath SELECTORS are best-effort and WILL need live tuning against the
    real accounts — Instagram/Facebook change their DOM often and actively block
    bots. Tune the `# TODO(selector)` spots in a real run. This is expected.

ETHICS / ToS: public profiles only, research/demo use. Automated access may
violate platform Terms of Service. Use a throwaway account, rate-limit, and treat
any block as a normal outcome (the system falls back to manual input).

SESSION: prefer a one-time manual login saved to storage_state.json over
automating password login every run (far more reliable, avoids checkpoints).
Create it once with `python profile_collector.py --save-session instagram`.

Run:  python profile_collector.py --platform instagram --target nasa
"""
from __future__ import annotations
import argparse, asyncio, logging, os, random, re, time, json
from pathlib import Path
from playwright.async_api import async_playwright

log = logging.getLogger("collector")

try:
    # when imported inside the FastAPI app, reuse the shared settings/dirs
    from app.core.config import get_settings
    _settings = get_settings()
    SHOT_DIR = _settings.screenshots_dir
    SESSION_DIR = _settings.sessions_dir
    _CREDS = {
        "instagram": (_settings.instagram_username, _settings.instagram_password),
        "facebook": (_settings.facebook_username, _settings.facebook_password),
    }
    _LOGIN_URL = {"instagram": _settings.instagram_url, "facebook": _settings.facebook_url}
    # pydantic-settings parses .env directly into Settings fields — it does NOT export
    # those values into os.environ, so this must come from get_settings(), not
    # os.getenv("COLLECTOR_AUTO_LOGIN"), or a .env-only value would silently be ignored.
    AUTO_LOGIN = _settings.collector_auto_login
except Exception:
    # standalone CLI usage (python profile_collector.py ...) outside the app package
    SHOT_DIR = Path(os.getenv("COLLECTOR_SHOT_DIR", "screenshots"))
    SESSION_DIR = Path(os.getenv("COLLECTOR_SESSION_DIR", "sessions"))
    _CREDS = {
        "instagram": (os.getenv("INSTAGRAM_USERNAME"), os.getenv("INSTAGRAM_PASSWORD")),
        "facebook": (os.getenv("FACEBOOK_USERNAME"), os.getenv("FACEBOOK_PASSWORD")),
    }
    _LOGIN_URL = {"instagram": "https://www.instagram.com/", "facebook": "https://web.facebook.com/"}
    AUTO_LOGIN = os.getenv("COLLECTOR_AUTO_LOGIN", "false").lower() == "true"

SHOT_DIR.mkdir(parents=True, exist_ok=True)
SESSION_DIR.mkdir(parents=True, exist_ok=True)


def parse_target(platform: str, target: str) -> tuple[str, str]:
    """Return (username, url) from either a URL or a bare username."""
    if target.startswith("http"):
        username = re.sub(r"/+$", "", target).split("/")[-1].split("?")[0]
        return username, target
    base = {"instagram": "https://www.instagram.com/",
            "facebook": "https://www.facebook.com/"}[platform]
    return target, base + target + "/"


class ProfileCollector:
    def __init__(self, platform: str, headless: bool = True):
        self.platform = platform
        self.headless = headless
        self.steps: list[dict] = []
        self.shots: list[str] = []
        self.errors: list[str] = []

    async def _shot(self, page, name: str):
        ts = int(time.time() * 1000)
        path = SHOT_DIR / f"{self.platform}_{name}_{ts}.png"
        try:
            await page.screenshot(path=str(path), full_page=False)
            self.shots.append(str(path))
            self.steps.append({"step": name, "screenshot": str(path), "ok": True})
        except Exception as e:
            self.steps.append({"step": name, "screenshot": None, "ok": False, "error": str(e)})

    async def _text(self, page, selector: str):
        try:
            el = await page.query_selector(selector)
            return (await el.inner_text()).strip() if el else None
        except Exception:
            return None

    async def _attr(self, page, selector: str, attr: str):
        # query_selector (unlike page.get_attribute) does not wait for the element,
        # so a selector that doesn't match on this profile can't hang/timeout the
        # whole extraction — it just yields None for that one field.
        try:
            el = await page.query_selector(selector)
            return await el.get_attribute(attr) if el else None
        except Exception:
            return None

    async def _has(self, page, selector: str) -> bool:
        try:
            return bool(await page.query_selector(selector))
        except Exception:
            return False

    async def _dismiss_overlay(self, page):
        """Best-effort close of the anonymous-viewer login-wall modal both platforms show.
        Closing it (rather than just scraping around it) both unblocks more of the page
        for extraction and gives a cleaner demo screenshot instead of a login prompt."""
        for sel in ['div[role="dialog"] [aria-label="Close"]', '[aria-label="Close"]']:
            try:
                el = await page.query_selector(sel)
                if el:
                    await el.click(timeout=2000)
                    await page.wait_for_timeout(500)
                    return True
            except Exception:
                continue
        return False

    async def collect(self, target: str) -> dict:
        username, url = parse_target(self.platform, target)
        session_file = SESSION_DIR / f"{self.platform}.json"
        raw: dict = {"username": username, "platform": self.platform, "profile_url": url}

        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=self.headless)
            ctx_kwargs = {"viewport": {"width": 1280, "height": 900},
                          "user_agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                                         "AppleWebKit/537.36 (KHTML, like Gecko) "
                                         "Chrome/120.0 Safari/537.36")}
            have_session = session_file.exists()
            if have_session:
                ctx_kwargs["storage_state"] = str(session_file)
            ctx = await browser.new_context(**ctx_kwargs)
            page = await ctx.new_page()
            try:
                logged_in = have_session
                if not have_session and AUTO_LOGIN:
                    try:
                        # hard ceiling on the whole login+search attempt so a stuck
                        # selector can never block a live-analyze request indefinitely —
                        # falling back to the anonymous scrape below is always safe.
                        logged_in = await asyncio.wait_for(
                            self._login_and_search(ctx, page, session_file, username), timeout=45)
                    except asyncio.TimeoutError:
                        log.warning("%s login+search timed out; falling back to anonymous scrape", self.platform)
                        self.errors.append("Sign-in took too long, so we're showing the public profile view instead.")
                        self.steps.append({"step": "login", "screenshot": None, "ok": False, "error": "timed out"})
                        logged_in = False

                await asyncio.sleep(random.uniform(1.5, 4.0))   # rate-limit / avoid bursty requests
                # once logged in via search, we're most likely already sitting on the
                # target profile (search selected it) — a direct nav is still cheap and
                # guarantees we're on the exact profile URL either way.
                await page.goto(url, wait_until="domcontentloaded", timeout=30000)
                await self._shot(page, "navigate")
                try:
                    # best-effort: don't extract before the client-rendered header exists,
                    # or verified/profile-pic/etc selectors race the hydration and read false
                    await page.wait_for_selector("header, div[role='main']", timeout=8000)
                except Exception:
                    pass
                await page.wait_for_timeout(2500)          # let dynamic content settle
                await self._shot(page, "profile_loaded")
                await self._dismiss_overlay(page)

                if self.platform == "instagram":
                    await self._extract_instagram(page, raw)
                else:
                    # extract from the main profile view FIRST — its DOM structure is the
                    # one the selectors above are tuned against. The About tab (below) has
                    # a different layout and must never overwrite these proven-good fields.
                    await self._extract_facebook(page, raw)
                    if logged_in:
                        await self._extract_facebook_about(page, raw)

                await self._shot(page, "extracted")
            except Exception as e:
                log.warning("navigation/extract failed for %s/%s: %s", self.platform, username, e)
                self.errors.append("We couldn't load this profile right now. Please try again, or enter its details manually.")
                try: await self._shot(page, "error")
                except Exception: pass
            finally:
                await ctx.close(); await browser.close()

        return {"status": "ok" if not self.errors else "partial",
                "platform": self.platform, "identifier": username,
                "raw_fields": raw, "screenshots": self.shots,
                "steps": self.steps, "errors": self.errors}

    CHECKPOINT_URL_MARKERS = ("checkpoint", "codeentry", "two_factor", "challenge")
    CHECKPOINT_TEXT_MARKERS = (
        "logged in on your phone", "scan with your phone", "confirm it's you",
        "enter the code we", "we sent a code", "suspicious login", "verify your identity",
        "enter the confirmation code", "unusual activity",
    )

    async def _looks_like_checkpoint(self, page) -> bool:
        url = page.url.lower()
        if any(m in url for m in self.CHECKPOINT_URL_MARKERS):
            return True
        try:
            text = (await page.inner_text("body")).lower()
        except Exception:
            return False
        return any(m in text for m in self.CHECKPOINT_TEXT_MARKERS)

    async def _login_and_search(self, ctx, page, session_file: Path, search_term: str) -> bool:
        """Log in with the .env credentials, then use the platform's own search bar to
        find and open `search_term`'s profile (per the requested flow), saving the
        resulting session so future runs skip straight to reusing it.

        Returns True on a clean login (no verification checkpoint hit); False if
        Instagram/Facebook threw a device- or code-verification checkpoint at the
        login, in which case the caller falls back to the existing anonymous-viewer
        scrape rather than failing outright — this is EXPECTED for a brand-new/
        automated browser session (both platforms show this to any fresh login
        attempt, not something a selector fix can bypass) and mirrors what happens
        if the operator hasn't completed the one-time manual `--save-session` login.
        """
        user, pw = _CREDS.get(self.platform, (None, None))
        if not user or not pw:
            log.warning("no %s credentials configured in .env", self.platform)
            self.errors.append("Signed-in browsing isn't set up for this platform, so we're showing the public profile view instead.")
            return False

        login_url = ("https://www.instagram.com/accounts/login/" if self.platform == "instagram"
                     else _LOGIN_URL[self.platform])
        try:
            await page.goto(login_url, wait_until="domcontentloaded", timeout=30000)
            await page.wait_for_timeout(2000)
            await self._shot(page, "login_page")
            # both platforms currently share the same Meta login-form field names
            await page.fill('input[name="email"]', user, timeout=8000)
            await page.fill('input[name="pass"]', pw, timeout=8000)
            await page.press('input[name="pass"]', "Enter", timeout=8000)
            try:
                await page.wait_for_url(lambda u: "login" not in u.lower(), timeout=15000)
            except Exception:
                pass
            await page.wait_for_timeout(2500)
            await self._shot(page, "login_submitted")

            if await self._looks_like_checkpoint(page):
                log.warning(
                    "%s requested a device/code verification checkpoint on this session; "
                    "run `python profile_collector.py --save-session %s` once locally "
                    "(headful) to complete it manually and save a reusable session.",
                    self.platform, self.platform,
                )
                self.errors.append(
                    f"{self.platform.capitalize()} asked for extra identity verification during "
                    "sign-in, which we can't complete automatically. Showing the public profile "
                    "view instead."
                )
                self.steps.append({"step": "login", "screenshot": None, "ok": False,
                                   "error": "blocked by verification checkpoint"})
                return False

            await self._dismiss_overlay(page)  # "Save login info?" / notifications prompts
            self.steps.append({"step": "login", "screenshot": None, "ok": True})
        except Exception as e:
            log.warning("%s login failed: %s", self.platform, e)
            self.errors.append("Sign-in didn't go through, so we're showing the public profile view instead.")
            self.steps.append({"step": "login", "screenshot": None, "ok": False, "error": str(e)})
            return False

        try:
            # hard cap: selector actions default to a 30s actionability wait each, and a
            # best-effort/unverified search flow (see docstring below) must never be able
            # to block the whole request for minutes if a selector matches a non-
            # interactable element. Search failure here is harmless and not user-facing:
            # the caller always does a direct page.goto(url) to the target profile
            # afterwards regardless of whether the in-app search found it first.
            found = await asyncio.wait_for(self._search_and_open(page, search_term), timeout=12)
            self.steps.append({"step": "search", "screenshot": None, "ok": found})
            if not found:
                log.debug("search for '%s' did not find a result to open", search_term)
        except asyncio.TimeoutError:
            log.debug("search for '%s' timed out", search_term)
            self.steps.append({"step": "search", "screenshot": None, "ok": False, "error": "timed out"})
        except Exception as e:
            log.debug("search failed: %s", e)
            self.steps.append({"step": "search", "screenshot": None, "ok": False, "error": str(e)})

        try:
            await ctx.storage_state(path=str(session_file))
        except Exception as e:
            log.warning("could not save %s session: %s", self.platform, e)
        return True

    async def _search_and_open(self, page, query: str) -> bool:
        """Use the platform's in-app search bar, then open the first matching result.
        Selectors are best-effort (TODO(selector) — tune against a fully authenticated
        session; this environment could not complete the verification checkpoint above
        to test this end-to-end, see `_login_and_search`'s docstring)."""
        if self.platform == "instagram":
            search_input_selectors = ['input[placeholder="Search"]', 'input[aria-label="Search input"]']
            nav_selectors = ['a[href="#"] svg[aria-label="Search"]', 'svg[aria-label="Search"]']
            result_selector = 'a[role="link"][href^="/"]'
        else:
            search_input_selectors = ['input[aria-label="Search Facebook"]', 'input[placeholder="Search Facebook"]']
            nav_selectors = []
            result_selector = 'a[role="link"][href*="facebook.com/"]'

        search_input = None
        for sel in nav_selectors:
            nav = await page.query_selector(sel)
            if nav:
                try:
                    await nav.click(timeout=2000)
                    await page.wait_for_timeout(600)
                except Exception:
                    pass
                break
        for sel in search_input_selectors:
            search_input = await page.query_selector(sel)
            if search_input:
                break
        if not search_input:
            return False

        await search_input.click(timeout=3000)
        await search_input.fill(query, timeout=3000)
        await page.wait_for_timeout(1800)  # let the suggestions dropdown populate
        await self._shot(page, "search_results")

        result = await page.query_selector(result_selector)
        if not result:
            return False
        try:
            await result.click(timeout=3000)
        except Exception:
            return False
        await page.wait_for_timeout(2000)
        return True

    async def _extract_facebook_about(self, page, raw):
        """Click the "About" tab on a Facebook Page/profile for supplementary data —
        only reachable (and only attempted) when actually logged in; the anonymous view
        used otherwise doesn't reliably expose this tab.

        IMPORTANT: the About tab's DOM is a different layout (a sub-nav of
        About/Intro/Category/Details/... links) than the main profile page the rest of
        `_extract_facebook`'s selectors are tuned against, so this only ever ADDS the
        new `about_details` field — it must never overwrite `full_name`/`bio_text`."""
        try:
            about_tab = await page.query_selector('a:has-text("About")')  # TODO(selector)
            if not about_tab:
                return
            await about_tab.click(timeout=3000)
            await page.wait_for_timeout(1500)
            await self._shot(page, "about_section")

            # the category/details rows sit in the left-hand panel; grab whatever
            # free text is there beyond the "About/Intro/.../Privacy" tab labels.
            text = await page.evaluate(
                "() => { const main = document.querySelector(\"div[role='main']\"); "
                "return main ? main.innerText : ''; }"
            )
            skip = {"about", "intro", "category", "details", "links", "contact info",
                    "privacy and legal info", "see your about info", "edit"}
            lines = [l.strip() for l in (text or "").split("\n") if l.strip()]
            details = [l for l in lines if l.lower() not in skip]
            if details:
                raw["about_details"] = " | ".join(details[:15])
        except Exception as e:
            log.debug("fb about-tab: %s", e)

    # ---- platform extractors (SELECTORS: tune live) ----
    async def _extract_instagram(self, page, raw):
        # IG exposes counts in the meta description reliably; parse it first.
        try:
            desc = await page.get_attribute('meta[property="og:description"]', "content")
            if desc:  # e.g. "1.2M Followers, 52 Following, 300 Posts - ..."
                m = re.search(r"([\d.,KM]+)\s+Followers.*?([\d.,KM]+)\s+Following.*?([\d.,KM]+)\s+Posts", desc)
                if m:
                    raw["followers"] = _num(m.group(1))
                    raw["following"] = _num(m.group(2))
                    raw["posts"] = _num(m.group(3))
                raw["bio_text"] = desc.split(" - ")[-1] if " - " in desc else None
        except Exception as e:
            log.debug("ig meta: %s", e)
        # visual/layout signals (TODO(selector): verify against live DOM). Each field is
        # independently guarded so one missing/renamed selector can't abort extraction.
        try:
            raw["is_verified"] = await self._has(page, 'svg[aria-label="Verified"]')
            raw["has_profile_pic"] = await self._has(page, 'header img')
            raw["is_private"] = "This Account is Private" in (await page.content())
            raw["external_url"] = await self._attr(page, 'header a[href^="http"]', "href")
            # story highlights present?
            raw["has_highlights"] = await self._has(page, 'ul li button img')  # TODO(selector)
        except Exception as e:
            log.debug("ig layout: %s", e)

    async def _extract_facebook(self, page, raw):
        # FB is heavily gated; public Pages work better than personal profiles. Selectors
        # verified live against facebook.com/<PublicPage> (anonymous viewer, login-wall
        # dismissed by _dismiss_overlay) — see class docstring for the caveats.
        try:
            h1_text = (await self._text(page, "h1")) or ""
            # the h1 sometimes carries "\xa0Verified account" as literal (a11y) text when the
            # Page has a blue tick; when it doesn't, fall back to the badge icon, which
            # exposes it via a `title` attribute (not aria-label) on an inline svg.
            raw["is_verified"] = ("Verified account" in h1_text
                                   or await self._has(page, 'svg[title*="Verified" i]')
                                   or await self._has(page, '[aria-label*="Verified" i]'))
            raw["full_name"] = h1_text.replace("Verified account", "").strip() or None
        except Exception as e:
            log.debug("fb name: %s", e)

        try:
            raw["bio_text"] = await self._facebook_intro_text(page)
        except Exception as e:
            log.debug("fb intro: %s", e)

        try:
            raw["has_cover_photo"] = await self._has(page, 'img[data-imgperflogname="profileCoverPhoto"]')  # TODO(selector)
            raw["has_profile_pic"] = await self._has(page, "image, svg image")
        except Exception as e:
            log.debug("fb layout: %s", e)

        try:
            # follower/friend counts appear as free text on FB — extract with regex over visible text
            body = await page.inner_text("body")
            m = re.search(r"([\d.,KM]+)\s+followers", body, re.I)
            if m:
                raw["followers"] = _num(m.group(1))
        except Exception as e:
            log.debug("fb followers: %s", e)

    async def _facebook_intro_text(self, page) -> str | None:
        """Facebook Pages render an "Intro" panel: a heading whose rendered text is "Intro",
        followed by 1-2 description lines, then metadata rows ("Page · <category>", the
        Page name again, contact links). Walk up from the "Intro" label to a container
        with that full block, then keep only the free-text description lines.

        Scans every span/div for one whose exact textContent is "Intro" (there are usually
        several identical matches — Facebook duplicates the block for layout variants) and
        walks up 4 ancestors to the panel containing the description + metadata rows."""
        try:
            blocks = await page.evaluate(
                "() => Array.from(document.querySelectorAll('span, div'))"
                ".filter(e => e.textContent.trim() === 'Intro')"
                ".map(e => { let p = e; for (let i = 0; i < 4 && p.parentElement; i++) p = p.parentElement; "
                "return p.innerText; })"
            )
        except Exception:
            return None
        block = blocks[0] if blocks else None
        lines = [l.strip() for l in (block or "").split("\n") if l.strip()]
        if lines and lines[0] == "Intro":
            lines = lines[1:]
        desc_lines = []
        for line in lines:
            low = line.lower()
            if low.startswith("page ") or low.startswith("page·") or "·" in line or "@" in line \
                    or re.match(r"^(https?://|www\.|[a-z0-9.-]+\.[a-z]{2,}(/|$))", low):
                break
            desc_lines.append(line)
        return " ".join(desc_lines) if desc_lines else None


def _num(s: str) -> float | None:
    if s is None: return None
    s = s.replace(",", "").strip().upper()
    mult = {"K": 1e3, "M": 1e6, "B": 1e9}
    try:
        return float(s[:-1]) * mult[s[-1]] if s and s[-1] in mult else float(s)
    except Exception:
        return None


async def save_session(platform: str):
    """One-time: opens a headful browser, you log in manually, session is saved."""
    url = {"instagram": "https://www.instagram.com/accounts/login/",
           "facebook": "https://www.facebook.com/login/"}[platform]
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=False)
        ctx = await browser.new_context()
        page = await ctx.new_page()
        await page.goto(url)
        print("Log in manually in the opened window, then press Enter here...")
        input()
        await ctx.storage_state(path=str(SESSION_DIR / f"{platform}.json"))
        print("Saved session:", SESSION_DIR / f"{platform}.json")
        await browser.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", choices=["instagram", "facebook"], default="instagram")
    ap.add_argument("--target", help="username or profile URL")
    ap.add_argument("--save-session", metavar="PLATFORM", help="one-time manual-login session save")
    ap.add_argument("--headful", action="store_true")
    a = ap.parse_args()
    if a.save_session:
        asyncio.run(save_session(a.save_session))
    else:
        out = asyncio.run(ProfileCollector(a.platform, headless=not a.headful).collect(a.target))
        print(json.dumps(out, indent=2)[:2000])
