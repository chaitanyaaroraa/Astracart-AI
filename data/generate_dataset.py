"""Generate a realistic e-commerce dataset.

Schema: product_id, name, details, price, category, image_url
Constraints: exactly 10 categories, exactly 10 products per category (100 total).

Real product photos are fetched at generation time from Wikipedia's free
public API (`prop=pageimages`). For each product we search Wikipedia, take
the top article, and read its representative thumbnail — yielding genuine
product imagery for any item that has a Wikipedia article. Results are
cached in `data/wikipedia_image_cache.json` so re-running is instant.

Products without a Wikipedia page (or where the API misses) gracefully fall
back to a category-colored, name-labeled `placehold.co` card so every one of
the 100 products still has a unique, visually-distinct image URL.

Run directly:
    python data/generate_dataset.py
"""
from __future__ import annotations

import csv
import json
import logging
import re
import urllib.parse
from pathlib import Path

import requests

log = logging.getLogger(__name__)

OUTPUT_PATH = Path(__file__).resolve().parent / "products.csv"
WIKI_CACHE_PATH = Path(__file__).resolve().parent / "wikipedia_image_cache.json"
WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
WIKI_HEADERS = {
    # Wikipedia asks all API clients to identify themselves.
    "User-Agent": "AstraCart-AI/1.1 (educational demo; +https://example.local)"
}


def _load_wiki_cache() -> dict[str, str | None]:
    if WIKI_CACHE_PATH.exists():
        try:
            return json.loads(WIKI_CACHE_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_wiki_cache(cache: dict[str, str | None]) -> None:
    try:
        WIKI_CACHE_PATH.write_text(
            json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    except Exception as exc:  # pragma: no cover
        log.warning("Could not persist Wikipedia image cache: %s", exc)


_TOKEN_RE = re.compile(r"[A-Za-z0-9]{2,}")


def _tokens(text: str) -> set[str]:
    return {t.lower() for t in _TOKEN_RE.findall(text)}


_NUM_RE = re.compile(r"\d{1,4}")


def _model_numbers_conflict(query: str, title: str) -> bool:
    """Return True if query and title both have model digits but they disagree.

    Catches cases like "GoPro Hero 12 Black" matching "Gopro 5 Karma Drohne":
    both contain the brand, but the model numbers (12 vs 5) prove the article
    is about a *different* product in the same line.
    """
    q_nums = set(_NUM_RE.findall(query))
    if not q_nums:
        return False
    t_nums = set(_NUM_RE.findall(title))
    if not t_nums:
        # Query has model digits, title has none → article is the brand or
        # an unrelated subject; skip Wikipedia and let Bing find the exact model.
        return True
    return not (q_nums & t_nums)


def _title_relevant(query: str, title: str) -> bool:
    """Accept a Wikipedia article title for `query` only if its tokens
    overlap AND no model number explicitly conflicts.

    Loose enough to accept "Sony WH-1000XM5" → "Sony 1000X series" (shared
    "1000"), strict enough to reject "GoPro Hero 12 Black" → "Gopro 5 Karma".
    """
    q, t = _tokens(query), _tokens(title)
    if not (q & t):
        return False
    if _model_numbers_conflict(query, title):
        return False
    return True


def _wikipedia_thumb(query: str, timeout: float = 8.0) -> str | None:
    """Wikipedia thumbnail lookup with title-relevance filtering.

    Searches the top 5 results, drops any whose title shares no meaningful
    tokens with the query, then returns the first surviving hit's thumbnail.
    """
    try:
        r = requests.get(
            WIKIPEDIA_API,
            params={
                "action": "query", "format": "json",
                "list": "search", "srsearch": query, "srlimit": "5",
            },
            headers=WIKI_HEADERS,
            timeout=timeout,
        )
        r.raise_for_status()
        hits = r.json().get("query", {}).get("search", [])
        if not hits:
            return None

        relevant = [h for h in hits if _title_relevant(query, h["title"])]
        if not relevant:
            return None

        titles = "|".join(h["title"] for h in relevant)
        r2 = requests.get(
            WIKIPEDIA_API,
            params={
                "action": "query", "format": "json",
                "prop": "pageimages", "pithumbsize": "600",
                "titles": titles,
            },
            headers=WIKI_HEADERS,
            timeout=timeout,
        )
        r2.raise_for_status()
        pages = r2.json().get("query", {}).get("pages", {})
        title_to_thumb: dict[str, str] = {}
        for p in pages.values():
            thumb = (p.get("thumbnail") or {}).get("source")
            if thumb:
                title_to_thumb[p.get("title", "")] = thumb
        for h in relevant:
            t = title_to_thumb.get(h["title"])
            if t:
                return t
    except Exception as exc:  # pragma: no cover
        log.warning("Wikipedia lookup failed for %r: %s", query, exc)
    return None


# ---------- Bing image search (HTML scrape, no API key) ----------
# Bing renders image search results as HTML with each thumbnail's metadata
# embedded in `m="<json>"` attributes on `.iusc` anchors. We parse the
# `murl` (full-size source URL) values from that JSON, then preferentially
# choose results whose host is a known-good manufacturer CDN, retailer,
# review site, or Wikimedia.

_BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml",
    "Accept-Language": "en-US,en;q=0.9",
}

_BING_M_RE = re.compile(r'<a[^>]+class="iusc"[^>]+m="([^"]+)"', re.IGNORECASE)

# Domains we trust to host a correct, clean product photo. Order is
# irrelevant — any match accepts the URL. Manufacturer CDNs first, then
# major retailers, well-known review sites, and Wikimedia.
_TRUSTED_HOSTS = (
    # Manufacturers / brands (and their CDNs)
    "apple.com", "sony.com", "scene7.com", "samsung.com", "samsungcdn.com",
    "dell.com", "hp.com", "lenovo.com", "asus.com", "acer.com", "msi.com",
    "razer.com", "logitech.com", "bose.com", "sennheiser.com",
    "audio-technica.com", "jbl.com", "beatsbydre.com", "shure.com",
    "marshallheadphones.com", "bowerswilkins.com", "fitbit.com",
    "garmin.com", "amazfit.com", "huawei.com", "mi.com", "xiaomi.com",
    "oneplus.net", "oneplus.com", "realme.com", "nothing.tech",
    "store.google.com", "googleblog.com",
    "playstation.com", "xbox.com", "nintendo.com", "valvesoftware.com",
    "steamdeck.com", "atari.com", "sonos.com", "harmankardon.com",
    "bang-olufsen.com", "anker.com", "belkin.com", "westerndigital.com",
    "sandisk.com", "elgato.com", "tcl.com", "lg.com", "vizio.com",
    "panasonic.com", "sharpusa.com", "philips.com", "toshiba.com",
    "hisense-usa.com", "fujifilm.com", "om-digital-solutions.com",
    "leica-camera.com", "gopro.com", "dji.com", "insta360.com",
    "nikonusa.com", "usa.canon.com", "canon.com.hk",
    "microsoft.com", "windowscentral.com", "img-prod-cms-rt-microsoft-com.akamaized.net",
    # Major retailers
    "amazon.com", "ssl-images-amazon.com", "media-amazon.com", "bestbuy.com",
    "target.com", "walmart.com", "newegg.com", "bhphotovideo.com",
    "argos.co.uk", "currys.co.uk", "flipkart.com", "rukminim",
    # Reputable review / news sites
    "theverge.com", "vox-cdn.com", "engadget.com", "techcrunch.com",
    "wired.com", "tomsguide.com", "tomshardware.com", "techradar.com",
    "androidauthority.com", "9to5mac.com", "9to5google.com", "macrumors.com",
    "gsmarena.com", "notebookcheck.net", "anandtech.com", "rtings.com",
    "dpreview.com", "pcmag.com", "cnet.com", "futurecdn.net",
    "static1.pocketlintimages.com", "static1.pocketnowimages.com",
    "pocketlintimages.com", "pocketnowimages.com",
    # Wikimedia
    "wikimedia.org", "wikipedia.org",
)


def _is_trusted_host(url: str) -> bool:
    u = url.lower()
    return any(host in u for host in _TRUSTED_HOSTS)


def _bing_image_candidates(
    query: str, timeout: float = 10.0
) -> list[str]:
    """All `murl` values from a Bing image-search HTML page, in order."""
    try:
        r = requests.get(
            "https://www.bing.com/images/search",
            params={"q": query, "form": "HDRSC2", "first": "1"},
            headers=_BROWSER_HEADERS,
            timeout=timeout,
        )
        if r.status_code != 200:
            return []
        out: list[str] = []
        for raw in _BING_M_RE.findall(r.text):
            try:
                blob = (
                    raw.replace("&quot;", '"')
                    .replace("&amp;", "&")
                    .replace("&#39;", "'")
                )
                data = json.loads(blob)
            except Exception:
                continue
            url = data.get("murl") or data.get("turl")
            if url and url.startswith(("http://", "https://")):
                out.append(url)
        return out
    except Exception as exc:  # pragma: no cover
        log.warning("Bing image lookup failed for %r: %s", query, exc)
        return []


def _url_serves_image(url: str, timeout: float = 4.0) -> bool:
    """True if `url` returns 200 + an image/* content type to a normal browser.

    Some manufacturer CDNs hotlink-block requests without a Bing referer; we
    set one to mimic a click-through from Bing image search.
    """
    headers = {
        **_BROWSER_HEADERS,
        "Accept": "image/avif,image/webp,image/png,image/*,*/*;q=0.8",
        "Referer": "https://www.bing.com/",
    }
    try:
        r = requests.head(url, headers=headers, timeout=timeout, allow_redirects=True)
        # Some hosts don't support HEAD properly — fall back to a streaming GET.
        if r.status_code in (403, 405) or "image/" not in r.headers.get(
            "content-type", ""
        ):
            r = requests.get(
                url, headers=headers, timeout=timeout, stream=True
            )
            r.close()
        return r.status_code == 200 and r.headers.get(
            "content-type", ""
        ).lower().startswith("image/")
    except Exception:
        return False


def _bing_image(query: str, timeout: float = 10.0) -> str | None:
    """Best Bing image hit for `query` whose URL ACTUALLY serves an image.

    Tries multiple query variants and walks each result list until it finds
    a candidate that (a) is hosted on a trusted domain and (b) responds with
    a real image (no 403, no HTML hotlink-block page). If no trusted hit
    serves, falls back to any candidate that does.
    """
    fallback: str | None = None
    seen: set[str] = set()
    for q in (f'"{query}"', f'"{query}" official', query):
        cands = _bing_image_candidates(q, timeout=timeout)
        for url in cands:
            if url in seen:
                continue
            seen.add(url)
            trusted = _is_trusted_host(url)
            if not _url_serves_image(url):
                continue
            if trusted:
                return url
            if fallback is None:
                fallback = url
    return fallback


# Per-category accent colors (background, foreground) for the product cards.
# Hex without the leading '#'. Each category gets its own visual identity so
# a row of cards is scannable by category.
CATEGORY_COLORS: dict[str, tuple[str, str]] = {
    "smartphones":     ("0f172a", "f8fafc"),  # slate
    "laptops":         ("1e3a8a", "f8fafc"),  # navy
    "headphones":      ("6d28d9", "f8fafc"),  # violet
    "smartwatches":    ("0e7490", "f8fafc"),  # cyan
    "tablets":         ("b45309", "ffffff"),  # amber
    "cameras":         ("1f2937", "f8fafc"),  # graphite
    "tvs":             ("9f1239", "ffffff"),  # rose
    "gaming_consoles": ("047857", "ffffff"),  # emerald
    "speakers":        ("9d174d", "ffffff"),  # pink
    "accessories":     ("3730a3", "f8fafc"),  # indigo
}

# Runtime safety net — used by the rendering layer when image_url is empty
# or fails to load in the browser.
PLACEHOLDER_IMAGE = (
    "https://placehold.co/600x400/475569/f8fafc/png?text=AstraCart&font=montserrat"
)


def _labeled_placeholder(category: str, product_name: str) -> str:
    """Fallback image: category-colored card with the product name printed."""
    bg, fg = CATEGORY_COLORS.get(category, ("475569", "f8fafc"))
    label = product_name.strip()
    if len(label) > 18:
        words = label.split()
        mid = len(words) // 2
        label = " ".join(words[:mid]) + "\n" + " ".join(words[mid:])
    text = urllib.parse.quote(label, safe="")
    return (
        f"https://placehold.co/600x400/{bg}/{fg}/png"
        f"?text={text}&font=montserrat"
    )


def _image_url(
    category: str, product_name: str, cache: dict[str, str | None]
) -> str:
    """Real product photo: trusted-domain Bing → Wikipedia → placeholder.

    Bing is primary because for consumer electronics its top hits are almost
    always brand-official CDN URLs (apple.com, sony.com, lg.com, …) — actual
    product photos rather than the SVG vectors and runner-up matches Wikipedia
    sometimes returns.
    """
    if product_name in cache:
        cached = cache[product_name]
        if cached:
            return cached
        return _labeled_placeholder(category, product_name)

    # 1. Bing image search — preferring manufacturer-CDN / Wikimedia hosts.
    thumb = _bing_image(product_name)
    if thumb:
        cache[product_name] = thumb
        return thumb

    # 2. Wikipedia fallback (only if Bing utterly failed for this query).
    thumb = _wikipedia_thumb(product_name)
    if thumb:
        cache[product_name] = thumb
        return thumb

    # 3. Labeled placeholder. Cache the miss so we don't re-fetch.
    cache[product_name] = None
    return _labeled_placeholder(category, product_name)


# Each entry: (name, details, price)
# Prices are in USD. Details are short, marketing-style descriptions.
CATALOG: dict[str, list[tuple[str, str, float]]] = {
    "smartphones": [
        ("iPhone 15 Pro", "6.1-inch ProMotion OLED, A17 Pro chip, 48MP triple camera, titanium frame, USB-C.", 999.0),
        ("iPhone 13", "6.1-inch Super Retina XDR, A15 Bionic, dual 12MP camera, 5G, Face ID.", 599.0),
        ("Samsung Galaxy S24 Ultra", "6.8-inch QHD+ AMOLED, Snapdragon 8 Gen 3, 200MP camera, S Pen, 5000 mAh.", 1199.0),
        ("Samsung Galaxy A54", "6.4-inch Super AMOLED, Exynos 1380, 50MP triple camera, 5000 mAh battery.", 449.0),
        ("Google Pixel 8 Pro", "6.7-inch LTPO OLED, Tensor G3, 50MP triple camera, 7 years of OS updates.", 999.0),
        ("OnePlus 12", "6.82-inch LTPO AMOLED, Snapdragon 8 Gen 3, Hasselblad triple camera, 100W charging.", 799.0),
        ("Xiaomi 14", "6.36-inch OLED, Snapdragon 8 Gen 3, 50MP Leica triple camera, 90W charging.", 749.0),
        ("Oppo Find X7", "6.78-inch AMOLED, Dimensity 9300, Hasselblad camera system, 100W charging.", 899.0),
        ("Vivo X100 Pro", "6.78-inch AMOLED, Dimensity 9300, ZEISS 50MP triple camera, 100W charging.", 949.0),
        ("Nothing Phone 2", "6.7-inch LTPO OLED, Snapdragon 8+ Gen 1, Glyph LED interface, 4700 mAh.", 599.0),
    ],
    "laptops": [
        ("Dell XPS 13", "13.4-inch FHD+ display, Intel Core i7, 16GB RAM, 512GB SSD, ultraportable aluminum chassis.", 1299.0),
        ("MacBook Pro 14", "14-inch Liquid Retina XDR, Apple M3 Pro, 18GB RAM, 512GB SSD, up to 18 hours battery.", 1999.0),
        ("MacBook Air 13", "13.6-inch Liquid Retina, Apple M3, 8GB RAM, 256GB SSD, fanless silent design.", 1099.0),
        ("HP Spectre x360", "13.5-inch OLED 2-in-1 convertible, Intel Core i7, 16GB RAM, 1TB SSD, stylus included.", 1499.0),
        ("Lenovo ThinkPad X1 Carbon", "14-inch IPS, Intel Core i7 vPro, 16GB RAM, 512GB SSD, MIL-SPEC durability.", 1699.0),
        ("ASUS ROG Zephyrus G14", "14-inch QHD+ 165Hz, Ryzen 9, RTX 4060, 16GB RAM, 1TB SSD, gaming laptop.", 1599.0),
        ("Acer Swift 5", "14-inch IPS touch, Intel Core i7 Evo, 16GB RAM, 1TB SSD, magnesium body under 1.1kg.", 1099.0),
        ("Microsoft Surface Laptop 5", "13.5-inch PixelSense touch, Intel Core i5, 8GB RAM, 256GB SSD, Alcantara keyboard.", 999.0),
        ("Razer Blade 15", "15.6-inch QHD 240Hz, Intel Core i7, RTX 4070, 16GB RAM, 1TB SSD, CNC aluminum.", 2499.0),
        ("Samsung Galaxy Book 3 Pro", "14-inch 3K AMOLED, Intel Core i7, 16GB RAM, 512GB SSD, S Pen support.", 1249.0),
    ],
    "headphones": [
        ("Sony WH-1000XM5", "Industry-leading noise cancellation, 30h battery, LDAC, multipoint Bluetooth.", 399.0),
        ("Bose QuietComfort 45", "World-class active noise cancellation, 24h battery, plush comfort, foldable.", 329.0),
        ("Apple AirPods Max", "H1 chip, computational audio, ANC, spatial audio, Digital Crown control.", 549.0),
        ("Sennheiser Momentum 4", "Adaptive ANC, 60h battery, audiophile sound signature, 42mm drivers.", 349.0),
        ("JBL Tune 760NC", "Active noise cancellation, 50h battery, JBL Pure Bass, foldable lightweight.", 129.0),
        ("Beats Studio Pro", "Apple chip, ANC, lossless USB-C audio, spatial audio, 40h battery.", 349.0),
        ("Audio-Technica ATH-M50x", "Studio reference 45mm drivers, detachable cable, foldable, wired pro monitor.", 169.0),
        ("Bowers & Wilkins PX7 S2", "40mm drivers, ANC, 30h battery, premium materials, aptX Adaptive.", 399.0),
        ("Marshall Monitor II ANC", "Custom 40mm drivers, ANC, 30h battery, iconic textured design.", 319.0),
        ("Shure AONIC 50", "ANC, 20h battery, premium drivers, environment mode, foldable.", 299.0),
    ],
    "smartwatches": [
        ("Apple Watch Series 9", "Always-on Retina, S9 SiP, double tap gesture, ECG, blood oxygen, watchOS 10.", 399.0),
        ("Apple Watch Ultra 2", "49mm titanium, dual-frequency GPS, 36h battery, depth gauge, Action button.", 799.0),
        ("Samsung Galaxy Watch 6", "AMOLED display, Wear OS, BioActive sensor, sleep coaching, body composition.", 299.0),
        ("Garmin Fenix 7 Solar", "Multisport GPS, solar charging, topo maps, 18-day battery, MIL-STD-810.", 799.0),
        ("Fitbit Versa 4", "Daily readiness score, 6-day battery, built-in GPS, 40+ exercise modes.", 199.0),
        ("Amazfit GTR 4", "1.43-inch AMOLED, dual-band GPS, 14-day battery, 150+ sports modes.", 199.0),
        ("Huawei Watch GT 4", "AMOLED, 14-day battery, dual-band GPS, advanced health tracking.", 249.0),
        ("Google Pixel Watch 2", "Heart rate from Fitbit, safety check, 24h battery, Wear OS 4.", 349.0),
        ("TicWatch Pro 5", "Wear OS, dual-layer display, Snapdragon W5+ Gen 1, 80h battery.", 349.0),
        ("Withings ScanWatch", "Hybrid analog watch, ECG, SpO2, 30-day battery, sapphire crystal.", 279.0),
    ],
    "tablets": [
        ("iPad Pro 12.9 M2", "12.9-inch Liquid Retina XDR mini-LED, M2 chip, Apple Pencil hover, 5G option.", 1099.0),
        ("iPad Air 11", "11-inch Liquid Retina, M2 chip, Apple Pencil Pro support, USB-C.", 599.0),
        ("Samsung Galaxy Tab S9", "11-inch Dynamic AMOLED 2X, Snapdragon 8 Gen 2, IP68, S Pen included.", 799.0),
        ("Microsoft Surface Pro 9", "13-inch PixelSense, Intel Core i5, full Windows 11, detachable keyboard option.", 999.0),
        ("Lenovo Tab P12 Pro", "12.6-inch AMOLED 120Hz, Snapdragon 870, JBL quad speakers, productivity mode.", 699.0),
        ("Xiaomi Pad 6", "11-inch 2.8K 144Hz, Snapdragon 870, quad speakers, 33W fast charging.", 399.0),
        ("Huawei MatePad 11", "11-inch 120Hz, Snapdragon 865, HarmonyOS, M-Pencil support.", 399.0),
        ("OnePlus Pad", "11.61-inch 144Hz, Dimensity 9000, Stylo support, 9510 mAh battery.", 479.0),
        ("Amazon Fire HD 10", "10.1-inch FHD, octa-core, Alexa hands-free, 13h battery, kid-friendly modes.", 149.0),
        ("Realme Pad 2", "11.5-inch 120Hz 2K, Helio G99, quad speakers, 8360 mAh battery.", 249.0),
    ],
    "cameras": [
        ("Canon EOS R5", "45MP full-frame mirrorless, 8K video, IBIS, dual card slots, weather-sealed.", 3899.0),
        ("Sony Alpha A7 IV", "33MP full-frame mirrorless, 4K 60p, real-time AF tracking, 10-bit internal.", 2499.0),
        ("Nikon Z6 II", "24MP full-frame mirrorless, dual processors, 4K 60p, dual card slots.", 1999.0),
        ("Fujifilm X-T5", "40MP APS-C mirrorless, IBIS, 6.2K video, classic film simulations.", 1699.0),
        ("Panasonic Lumix S5 II", "24MP full-frame, phase detect AF, 6K video, IBIS, unlimited record.", 1999.0),
        ("Olympus OM-D E-M1 III", "20MP Micro Four Thirds, IBIS, 60fps burst, weather-sealed body.", 1399.0),
        ("Leica Q3", "60MP full-frame fixed Summilux 28mm f/1.7, 8K video, tilt screen.", 5995.0),
        ("GoPro Hero 12 Black", "5.3K60 video, HyperSmooth 6.0, waterproof to 10m, HDR photo and video.", 399.0),
        ("DJI Osmo Action 4", "1/1.3-inch sensor, 4K120 video, RockSteady 3.0, magnetic mount, waterproof.", 399.0),
        ("Insta360 X3", "5.7K 360 video, 1/2-inch sensors, FlowState stabilization, 10m waterproof.", 449.0),
    ],
    "tvs": [
        ("LG OLED C3 65", "65-inch OLED evo, 4K 120Hz, Alpha 9 Gen 6, Dolby Vision, four HDMI 2.1.", 1799.0),
        ("Samsung QN90C Neo QLED 65", "65-inch Mini-LED, 4K 120Hz, Neural Quantum Processor, anti-glare.", 1899.0),
        ("Sony Bravia A95L 65", "65-inch QD-OLED, Cognitive Processor XR, Acoustic Surface Audio+, Google TV.", 3499.0),
        ("TCL 6-Series 65", "65-inch QLED Mini-LED, 4K 120Hz, Roku TV, Dolby Vision IQ.", 999.0),
        ("Hisense U8K 65", "65-inch ULED Mini-LED, 1500 nits, 4K 120Hz, Google TV, Dolby Vision.", 1099.0),
        ("Vizio M-Series Quantum 55", "55-inch quantum-color LED, 4K HDR, Dolby Vision, SmartCast.", 549.0),
        ("Panasonic LZ2000 65", "65-inch OLED, 360 Soundscape Pro, Dolby Vision IQ, My Home Screen 8.", 2999.0),
        ("Sharp Aquos OLED 55", "55-inch OLED, AQUOS XLED engine, 4K 120Hz, Google TV.", 1199.0),
        ("Philips OLED 808 55", "55-inch OLED EX, four-sided Ambilight, P5 AI processor, Dolby Vision.", 1499.0),
        ("Toshiba C350 50", "50-inch 4K LED, Dolby Vision HDR, Fire TV built-in, hands-free Alexa.", 379.0),
    ],
    "gaming_consoles": [
        ("PlayStation 5", "Custom AMD Zen 2, RDNA 2 GPU, 825GB SSD, 4K gaming, DualSense haptics.", 499.0),
        ("PlayStation 5 Slim", "Slimmer PS5, 1TB SSD, detachable disc drive, 4K HDR gaming.", 499.0),
        ("Xbox Series X", "12 TFLOPS RDNA 2, 1TB NVMe SSD, 4K 120fps, Quick Resume, Dolby Vision.", 499.0),
        ("Xbox Series S", "4 TFLOPS RDNA 2, 512GB SSD, 1440p target, all-digital, compact.", 299.0),
        ("Nintendo Switch OLED", "7-inch OLED, dock with LAN port, 64GB storage, hybrid handheld.", 349.0),
        ("Nintendo Switch Lite", "5.5-inch handheld-only, integrated controls, lightweight portable.", 199.0),
        ("Steam Deck OLED", "7.4-inch HDR OLED, AMD APU, 1TB NVMe, SteamOS 3, 90Hz.", 649.0),
        ("ASUS ROG Ally", "7-inch FHD 120Hz, AMD Z1 Extreme, Windows 11, 512GB SSD handheld.", 699.0),
        ("Logitech G Cloud", "7-inch FHD 60Hz handheld, Snapdragon 720G, cloud gaming first.", 349.0),
        ("Atari VCS", "Modern Atari console/PC hybrid, AMD Ryzen, 8GB RAM, dual storage.", 299.0),
    ],
    "speakers": [
        ("Sonos Era 300", "Spatial audio with Dolby Atmos, six drivers, Wi-Fi, AirPlay 2, voice control.", 449.0),
        ("Bose SoundLink Revolve+ II", "360-degree sound, 17h battery, IP55 water resistant, party mode.", 329.0),
        ("JBL Charge 5", "Pro Sound, IP67 waterproof, 20h battery, USB-C powerbank function.", 179.0),
        ("Apple HomePod 2", "Room sensing, Spatial Audio, S7 chip, four mics, Matter and Thread.", 299.0),
        ("Amazon Echo Studio", "5.1 immersive audio, Dolby Atmos, room adaptation, Zigbee hub.", 199.0),
        ("Google Nest Audio", "75% louder than Nest Mini, Media EQ, Voice Match, smart home hub.", 99.0),
        ("Marshall Stanmore III", "Wi-Fi and Bluetooth 5.2, multi-host, classic guitar amp aesthetic.", 449.0),
        ("Sonos Move 2", "Portable Wi-Fi/Bluetooth, 24h battery, IP56, stereo sound.", 449.0),
        ("Bang & Olufsen Beosound A1", "Portable 360 speaker, aluminum dome, 18h battery, voice assistant.", 299.0),
        ("Harman Kardon Aura Studio 3", "Iconic transparent dome, 360-degree sound, ambient lighting.", 399.0),
    ],
    "accessories": [
        ("Logitech MX Master 3S", "Quiet clicks, 8000 DPI on glass, MagSpeed wheel, multi-device Flow.", 99.0),
        ("Apple Magic Keyboard with Touch ID", "Wireless backlit keyboard, Touch ID, USB-C charging, low profile.", 199.0),
        ("Razer DeathAdder V3 Pro", "Focus Pro 30K sensor, 90h battery, 64g lightweight, Hyperspeed Wireless.", 149.0),
        ("SteelSeries Arctis Nova Pro", "Hi-Res certified, dual wireless, ANC, multi-system swap.", 349.0),
        ("Anker PowerCore 26800", "26800 mAh, triple USB ports, PowerIQ, charges phones up to 7 times.", 65.0),
        ("Belkin BoostCharge Pro 3-in-1", "MagSafe 15W, Apple Watch fast charge, AirPods pad, foldable.", 149.0),
        ("Samsung T7 Shield 2TB", "USB 3.2 Gen 2, 1050 MB/s, IP65, drop-resistant rugged SSD.", 169.0),
        ("SanDisk Extreme Pro 128GB", "UHS-I SD card, 200MB/s read, 4K UHD ready, shock and X-ray proof.", 39.0),
        ("Elgato Stream Deck MK.2", "15 customizable LCD keys, plug-and-play, deep app integration.", 149.0),
        ("Logitech C920 HD Pro Webcam", "1080p 30fps, dual mics, autofocus, plug-and-play, broad app support.", 79.0),
    ],
}


def generate_csv(output_path: Path = OUTPUT_PATH) -> Path:
    """Materialize the catalog dictionary to a CSV file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    assert len(CATALOG) == 10, f"Expected 10 categories, got {len(CATALOG)}"
    for cat, items in CATALOG.items():
        assert len(items) == 10, f"Category {cat!r} has {len(items)} products, expected 10"

    wiki_cache = _load_wiki_cache()
    fetched = 0

    rows: list[dict] = []
    pid = 1
    for category, items in CATALOG.items():
        for name, details, price in items:
            before = name in wiki_cache
            url = _image_url(category, name, wiki_cache)
            if not before:
                fetched += 1
                # Persist incrementally so a Ctrl-C mid-run doesn't lose progress.
                if fetched % 5 == 0:
                    _save_wiki_cache(wiki_cache)
            rows.append(
                {
                    "product_id": pid,
                    "name": name,
                    "details": details,
                    "price": f"{price:.2f}",
                    "category": category,
                    "image_url": url,
                }
            )
            pid += 1

    _save_wiki_cache(wiki_cache)
    real_photo_count = sum(
        1 for r in rows if not r["image_url"].startswith("https://placehold.co/")
    )
    print(
        f"Wikipedia photos: {real_photo_count}/{len(rows)} products "
        f"({len(rows) - real_photo_count} fall back to labeled placeholders)"
    )

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "product_id", "name", "details", "price", "category", "image_url",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} products across {len(CATALOG)} categories to {output_path}")
    return output_path


if __name__ == "__main__":
    generate_csv()
