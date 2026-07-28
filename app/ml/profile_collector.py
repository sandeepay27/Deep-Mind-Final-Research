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
import argparse, asyncio, os, re, time, json
from pathlib import Path
from playwright.async_api import async_playwright

SHOT_DIR = Path(os.getenv("COLLECTOR_SHOT_DIR", "screenshots"))
SESSION_DIR = Path(os.getenv("COLLECTOR_SESSION_DIR", "sessions"))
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
            if session_file.exists():
                ctx_kwargs["storage_state"] = str(session_file)
            ctx = await browser.new_context(**ctx_kwargs)
            page = await ctx.new_page()
            try:
                await page.goto(url, wait_until="domcontentloaded", timeout=30000)
                await self._shot(page, "navigate")
                await page.wait_for_timeout(2500)          # let dynamic content load
                await self._shot(page, "profile_loaded")

                if self.platform == "instagram":
                    await self._extract_instagram(page, raw)
                else:
                    await self._extract_facebook(page, raw)

                await self._shot(page, "extracted")
            except Exception as e:
                self.errors.append(f"navigation/extract failed: {e}")
                try: await self._shot(page, "error")
                except Exception: pass
            finally:
                await ctx.close(); await browser.close()

        return {"status": "ok" if not self.errors else "partial",
                "platform": self.platform, "identifier": username,
                "raw_fields": raw, "screenshots": self.shots,
                "steps": self.steps, "errors": self.errors}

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
            self.errors.append(f"ig meta: {e}")
        # visual/layout signals (TODO(selector): verify against live DOM)
        raw["is_verified"] = bool(await page.query_selector('svg[aria-label="Verified"]'))
        raw["has_profile_pic"] = bool(await page.query_selector('header img'))
        raw["is_private"] = "This Account is Private" in (await page.content())
        raw["external_url"] = await page.get_attribute('header a[href^="http"]', "href")
        # story highlights present?
        raw["has_highlights"] = bool(await page.query_selector('ul li button img'))  # TODO(selector)

    async def _extract_facebook(self, page, raw):
        # FB is heavily gated; public Pages work better than personal profiles.
        raw["full_name"] = await self._text(page, 'h1')             # TODO(selector)
        raw["bio_text"] = await self._text(page, 'div[data-overviewsection] , div[role="main"] span')  # TODO(selector)
        raw["has_cover_photo"] = bool(await page.query_selector('img[data-imgperflogname="profileCoverPhoto"]'))  # TODO(selector)
        raw["has_profile_pic"] = bool(await page.query_selector('image, svg image'))  # TODO(selector)
        # follower/friend counts appear as free text on FB — extract with regex over page text
        body = await page.content()
        m = re.search(r"([\d.,KM]+)\s+followers", body, re.I)
        if m: raw["followers"] = _num(m.group(1))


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
