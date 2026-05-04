"""LangChain agent for AstraCart AI.

Pipeline: cache → heuristic route → ChatGoogleGenerativeAI.bind_tools.invoke.
Tool calls extracted from `response.tool_calls` and dispatched via
`tool.invoke(args)`. Final answer composed locally — no second LLM call.
"""
from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool, tool
from langchain_google_genai import ChatGoogleGenerativeAI

from backend import database as db
from backend import tools as tool_impl
from backend.cache import AnswerCache
from backend.config import settings
from backend.memory import memory

log = logging.getLogger(__name__)


@tool
def get_product_details(name: str, category: str) -> dict[str, Any]:
    """Look up the top 3 most similar products to `name` within `category`.

    Use this when the user asks about a specific product, wants details on a
    product, or describes a feature ('a phone with great camera'). The
    category MUST be one of: smartphones, laptops, headphones, smartwatches,
    tablets, cameras, tvs, gaming_consoles, speakers, accessories.
    """
    return tool_impl.get_product_details(name=name, category=category)


@tool
def compare_products(
    product_name_1: str,
    product_name_2: str,
    category_1: str,
    category_2: str,
) -> dict[str, Any]:
    """Compare two products side-by-side. Use whenever the user asks to
    compare, contrast, or pick between two named items. Each `category_*`
    must be one of: smartphones, laptops, headphones, smartwatches, tablets,
    cameras, tvs, gaming_consoles, speakers, accessories.
    """
    return tool_impl.compare_products(
        product_name_1=product_name_1,
        product_name_2=product_name_2,
        category_1=category_1,
        category_2=category_2,
    )


TOOLS: list[BaseTool] = [get_product_details, compare_products]
TOOLS_BY_NAME: dict[str, BaseTool] = {t.name: t for t in TOOLS}

SYSTEM_PROMPT = """You are AstraCart AI, an Indian e-commerce shopping agent.

Pick exactly one tool every turn the user asks about products:
  - `compare_products` if the user wants to compare two named items.
  - `get_product_details` for everything else product-related.

The catalog has EXACTLY these 10 categories — no others exist:
  smartphones, laptops, headphones, smartwatches, tablets, cameras, tvs,
  gaming_consoles, speakers, accessories.

If the user asks about a product type NOT in the list above (e.g. earbuds,
drones, refrigerators, printers, ACs, projectors), DO NOT call a tool with a
near-match category. Instead reply in plain text: apologise that AstraCart
doesn't carry that type yet, and list the 10 available categories.

Otherwise, always infer the most likely category from the query — don't ask
the user. Don't write any narrative when a tool is called; the application
renders the tool output. Only respond in plain text for greetings or when
the requested product type is unsupported.
"""

# Each Gemini model has its own daily free-tier bucket; chaining multiplies it.
MODEL_FALLBACK: list[str] = []
for _m in (
    settings.GEMINI_MODEL,
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
):
    if _m and _m not in MODEL_FALLBACK:
        MODEL_FALLBACK.append(_m)

answer_cache = AnswerCache(Path(settings.DB_PATH).parent / "answer_cache.json")


def _make_llm(model_name: str) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=settings.GEMINI_API_KEY,
        temperature=0.2,
        max_output_tokens=512,
    )


def _make_agent(model_name: str):
    return _make_llm(model_name).bind_tools(TOOLS)


def _is_quota_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code == 429:
        return True
    msg = str(exc).lower()
    return "resource_exhausted" in msg or "quota" in msg or "rate limit" in msg


def _suggested_retry_seconds(exc: Exception) -> float:
    m = re.search(r"retryDelay['\"]?\s*:\s*['\"]?(\d+(?:\.\d+)?)s", str(exc))
    if not m:
        return 0.0
    try:
        return max(0.0, min(30.0, float(m.group(1))))
    except ValueError:
        return 0.0


def _friendly_api_error(
    exc: Exception, trace: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if _is_quota_error(exc):
        msg = (
            "⚠️ **All Gemini models are temporarily exhausted on this API key.** "
            "Please retry in a minute. For unlimited usage, enable billing at "
            "https://aistudio.google.com/app/apikey."
        )
    elif code in (401, 403):
        msg = (
            "⚠️ **Gemini auth failed.** Generate a new key at "
            "https://aistudio.google.com/app/apikey and update `.env`."
        )
    else:
        msg = f"⚠️ AstraCart AI hit an API error. Please retry shortly.\n\n_{exc}_"
    log.warning("LLM error surfaced: %s", code)
    return {"answer": msg, "trace": trace or []}


# ---------- Local heuristic router (Gemini-optional fast path) ----------

_COMPARE_RE = re.compile(
    r"(?ix)\bcompare\s+(?P<a>.+?)\s+(?:and|with|vs\.?|versus)\s+(?P<b>.+?)(?:\?|$)"
)
_VS_RE = re.compile(
    r"(?ix)^\s*(?P<a>[\w\s\-\+\.]+?)\s+(?:vs\.?|versus)\s+(?P<b>[\w\s\-\+\.]+?)\s*\??\s*$"
)
_DETAILS_PREFIX_RE = re.compile(
    r"""(?ix)^(?:
        please\s+|
        can\s+you\s+(?:please\s+)?(?:tell|show|give|find)\s+me\s+|
        could\s+you\s+(?:please\s+)?(?:tell|show|give)\s+me\s+|
        tell\s+me\s+(?:about|something\s+about|more\s+about)\s+|
        show\s+me\s+(?:a|an|the|some)?\s*|
        find\s+me\s+(?:a|an|the|some)?\s*|
        give\s+me\s+(?:a|an|the|some|details?\s+(?:on|of|about|for))\s*|
        i\s+(?:want|need|am\s+looking\s+for)\s+(?:a|an|the|some)?\s*|
        what\s+(?:is|are|about)\s+(?:the\s+|a\s+|an\s+)?|
        details?\s+(?:on|of|about|for)\s+|
        info(?:rmation)?\s+(?:on|of|about)\s+|
        recommend\s+(?:me\s+)?(?:a|an|the|some)?\s*|
        suggest\s+(?:me\s+)?(?:a|an|the|some)?\s*
    )"""
)

_CATEGORY_KEYWORDS: list[tuple[str, list[str]]] = [
    ("laptops", ["macbook", "thinkpad", "xps", "spectre", "rog zephyrus",
                 "razer blade", "swift 5", "surface laptop", "galaxy book", "laptop"]),
    ("smartphones", ["iphone", "galaxy s", "galaxy a", "galaxy note", "pixel 8",
                     "pixel 7", "oneplus", "xiaomi", "oppo", "vivo",
                     "nothing phone", "smartphone", "phone"]),
    ("headphones", ["wh-1000", "1000xm", "quietcomfort", "airpods max",
                    "momentum 4", "tune 760nc", "studio pro", "ath-m50x",
                    "px7", "monitor ii", "aonic 50", "headphone", "headphones"]),
    ("smartwatches", ["apple watch", "galaxy watch", "fenix", "versa", "amazfit",
                      "watch gt", "pixel watch", "ticwatch", "scanwatch",
                      "smartwatch", "smart watch"]),
    ("tablets", ["ipad", "galaxy tab", "surface pro", "tab p12", "matepad",
                 "fire hd", "realme pad", "oneplus pad", "xiaomi pad", "tablet"]),
    ("cameras", ["eos r", "alpha a7", "z6 ii", "x-t5", "lumix s", "om-d",
                 "leica q", "hero 12", "osmo action", "insta360",
                 "full-frame", "mirrorless", "camera"]),
    ("tvs", ["oled c3", "qn90c", "bravia", "6-series", "u8k", "m-series",
             "lz2000", "aquos", "philips oled", "c350",
             "television", " tv ", " tvs", "smart tv"]),
    ("gaming_consoles", ["playstation", "ps5", "xbox", "nintendo switch",
                         "switch oled", "switch lite", "steam deck", "rog ally",
                         "g cloud", "atari vcs", "gaming console", "console"]),
    ("speakers", ["sonos", "soundlink", "charge 5", "homepod", "echo studio",
                  "nest audio", "stanmore", "beosound", "aura studio", "speaker"]),
    ("accessories", ["mx master", "magic keyboard", "deathadder", "arctis nova",
                     "powercore", "boostcharge", "t7 shield", "sandisk extreme",
                     "stream deck", "c920", "webcam", "keyboard", "mouse",
                     "ssd", "charger"]),
]


def _infer_category(text: str) -> str:
    # Longest matching keyword wins so "headphone" beats "phone" inside it.
    t = " " + text.lower() + " "
    best_cat, best_len = "smartphones", 0
    for cat, keywords in _CATEGORY_KEYWORDS:
        for kw in keywords:
            if kw in t and len(kw) > best_len:
                best_cat, best_len = cat, len(kw)
    return best_cat


def _has_product_signal(text: str) -> bool:
    t = " " + text.lower() + " "
    return any(kw in t for _, kws in _CATEGORY_KEYWORDS for kw in kws)


# Common product types NOT in our 10-category catalog. When a query mentions
# one of these AND no supported category matches, we surface a polite
# "we don't carry that" response listing what we do have.
_UNSUPPORTED_TYPES: tuple[str, ...] = (
    "earbud", "earbuds", "earphone", "earphones", "in-ear", "true wireless",
    "drone", "drones", "quadcopter",
    "refrigerator", "refrigerators", "fridge",
    "microwave", "oven", "stove", "cooktop", "induction",
    "washing machine", "washer", "dryer", "dishwasher",
    "vacuum cleaner", "vacuum", "robot vacuum", "roomba",
    "smart bulb", "smart light", "light bulb", "led bulb",
    "router", "routers", "mesh wifi",
    "printer", "printers", "scanner",
    "ebook reader", "kindle", "e-reader",
    "fitness band", "fitness tracker",
    "vr headset", "ar glasses", "smart glasses",
    "monitor stand", "mouse pad", "mousepad",
    "ac", "air conditioner", "geyser", "water heater",
    "projector", "projectors",
)


def _detect_unsupported_term(text: str) -> str | None:
    """If the query mentions a product type we don't carry AND no supported
    category matches, return the matched term. Otherwise return None."""
    if _has_product_signal(text):
        return None
    t = " " + text.lower() + " "
    for term in _UNSUPPORTED_TYPES:
        if re.search(r"\b" + re.escape(term) + r"\b", t):
            return term
    return None


def _unsupported_response(term: str) -> dict[str, Any]:
    """Friendly 'category not available' reply listing what we do support."""
    cats = [c.replace("_", " ").title() for c in db.list_categories()]
    return {
        "answer": (
            f"⚠️ Sorry — **{term}** isn't part of the AstraCart catalog yet.\n\n"
            f"**Available categories:**\n"
            + "\n".join(f"- {c}" for c in cats)
            + "\n\nTry asking about a product in one of these categories — for "
            f'example, *"Show me a noise-cancelling headphone"* or '
            f'*"Compare iPhone 15 Pro and Galaxy S24 Ultra"*.'
        ),
        "trace": [],
        "source": "unsupported-category",
    }


def _local_route(user_question: str) -> tuple[str, dict[str, Any]] | None:
    q = user_question.strip()
    if not q or not _has_product_signal(q):
        return None
    for pat in (_COMPARE_RE, _VS_RE):
        m = pat.search(q)
        if not m:
            continue
        a = m.group("a").strip(" ?.,").strip()
        b = m.group("b").strip(" ?.,").strip()
        if a and b and a.lower() != b.lower():
            return "compare_products", {
                "product_name_1": a,
                "product_name_2": b,
                "category_1": _infer_category(a),
                "category_2": _infer_category(b),
            }
    name = _DETAILS_PREFIX_RE.sub("", q).strip(" ?.,!").strip()
    if not name:
        return None
    return "get_product_details", {"name": name, "category": _infer_category(q)}


def _compose_answer_locally(trace: list[dict[str, Any]]) -> str | None:
    """compare_products → tool's markdown verbatim. get_product_details →
    tool's cards + a deterministic AI-summary line.
    """
    if not trace:
        return None

    for entry in reversed(trace):
        out = entry.get("output") or {}
        if entry.get("tool") == "compare_products" and out.get("ok"):
            return out.get("markdown") or None

    for entry in reversed(trace):
        out = entry.get("output") or {}
        if entry.get("tool") == "get_product_details" and out.get("ok"):
            md = out.get("markdown") or ""
            matches = out.get("matches") or []
            if not matches:
                return md
            top = matches[0]
            from backend.tools import _format_price  # avoid circular import

            first_feature = top.get("details", "").split(",")[0].strip().rstrip(".")
            runner_up = (
                f"\n\n_Also strong: **{matches[1]['name']}** at "
                f"{_format_price(matches[1]['price'])}._"
                if len(matches) > 1 else ""
            )
            summary = (
                "\n\n---\n\n### 🤖 AI summary\n\n"
                f"**Best pick:** **{top['name']}** at "
                f"{_format_price(top['price'])} — the closest match for your query."
            )
            if first_feature:
                summary += f" Notable for its {first_feature}."
            return md + summary + runner_up

    return None


def _build_messages(user_question: str, session_id: str) -> list:
    msgs: list = [SystemMessage(content=SYSTEM_PROMPT)]
    for turn in memory.get(session_id):
        msgs.append(HumanMessage(content=turn["user"]))
        msgs.append(AIMessage(content=turn["assistant"]))
    msgs.append(HumanMessage(content=user_question))
    return msgs


def _run_with_model(
    model_name: str, user_question: str, session_id: str
) -> dict[str, Any]:
    """One LLM round-trip: bind_tools → invoke → extract tool_calls → tool.invoke."""
    agent = _make_agent(model_name)
    response: AIMessage = agent.invoke(_build_messages(user_question, session_id))

    trace: list[dict[str, Any]] = []
    for tc in response.tool_calls or []:
        name, args = tc["name"], tc["args"]
        selected_tool = TOOLS_BY_NAME.get(name)
        if selected_tool is None:
            output = {"ok": False, "error": f"Unknown tool {name!r}"}
        else:
            try:
                output = selected_tool.invoke(args)
            except Exception as exc:
                log.exception("%s.invoke() failed", name)
                output = {"ok": False, "error": f"Tool failed: {exc}"}
        trace.append({"tool": name, "input": args, "output": output})

    final_text = (
        _compose_answer_locally(trace) or ""
        if trace
        else (response.content or "").strip()
    )
    if not final_text:
        final_text = "Sorry — I couldn't compose an answer this turn. Please rephrase."
    return {"answer": final_text, "trace": trace, "model": model_name}


def _run_locally(
    user_question: str, session_id: str
) -> dict[str, Any] | None:
    """Heuristic router → tool.invoke() directly, no LLM."""
    routed = _local_route(user_question)
    if not routed:
        return None
    name, args = routed
    selected_tool = TOOLS_BY_NAME.get(name)
    if selected_tool is None:
        return None
    try:
        output: dict[str, Any] = selected_tool.invoke(args)
    except Exception as exc:
        log.warning("Local-route .invoke() failed for %s: %s", name, exc)
        return None
    if not output.get("ok"):
        return None
    trace = [{"tool": selected_tool.name, "input": args, "output": output}]
    final_text = _compose_answer_locally(trace)
    if not final_text:
        return None
    return {"answer": final_text, "trace": trace, "source": "local-route"}


def run_agent(user_question: str, session_id: str = "default") -> dict[str, Any]:
    cached = answer_cache.get(user_question)
    if cached is not None:
        memory.add(session_id, user_question, cached["answer"])
        return {**cached, "from_cache": True}

    # Catch unsupported product types (earbuds, drones, fridges, …) early so
    # we don't misroute them to the closest-matching category.
    unsupported = _detect_unsupported_term(user_question)
    if unsupported:
        result = _unsupported_response(unsupported)
        memory.add(session_id, user_question, result["answer"])
        answer_cache.put(user_question, {"answer": result["answer"], "trace": []})
        return result

    local = _run_locally(user_question, session_id)
    if local is not None:
        memory.add(session_id, user_question, local["answer"])
        answer_cache.put(user_question, {"answer": local["answer"], "trace": local["trace"]})
        return local

    if not settings.GEMINI_API_KEY:
        return {
            "answer": (
                "I can search for products and compare them. Try: "
                "*\"Tell me about the iPhone 15 Pro\"* or "
                "*\"Compare MacBook Pro 14 and Dell XPS 13\"*."
            ),
            "trace": [],
        }

    last_exc: Exception | None = None
    for idx, model_name in enumerate(MODEL_FALLBACK):
        try:
            result = _run_with_model(model_name, user_question, session_id)
        except Exception as exc:
            last_exc = exc
            if not _is_quota_error(exc):
                return _friendly_api_error(exc)
            log.info("Model %s exhausted; falling back.", model_name)
            if idx == len(MODEL_FALLBACK) - 1:
                time.sleep(_suggested_retry_seconds(exc) or 1.5)
                try:
                    result = _run_with_model(model_name, user_question, session_id)
                except Exception as retry_exc:  # pragma: no cover
                    last_exc = retry_exc
                    continue
            else:
                continue

        memory.add(session_id, user_question, result["answer"])
        answer_cache.put(
            user_question,
            {"answer": result["answer"], "trace": result.get("trace", [])},
        )
        return result

    fallback = _run_locally(user_question, session_id)
    if fallback is not None:
        memory.add(session_id, user_question, fallback["answer"])
        answer_cache.put(
            user_question,
            {"answer": fallback["answer"], "trace": fallback["trace"]},
        )
        return fallback

    return _friendly_api_error(last_exc or RuntimeError("All Gemini models unavailable"))
