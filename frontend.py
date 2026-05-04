"""Gradio chatbot UI for AstraCart AI — Intelligent E-commerce Agent.

Talks to the FastAPI backend over HTTP.
"""
from __future__ import annotations

import os
import uuid

import gradio as gr
import requests
from dotenv import load_dotenv

load_dotenv()

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8010")
FRONTEND_HOST = os.getenv("FRONTEND_HOST", "127.0.0.1")
FRONTEND_PORT = int(os.getenv("FRONTEND_PORT", "7870"))
TIMEOUT_SECONDS = 90


CATEGORY_META: dict[str, tuple[str, str]] = {
    "smartphones":     ("📱", "Smartphones"),
    "laptops":         ("💻", "Laptops"),
    "headphones":      ("🎧", "Headphones"),
    "smartwatches":    ("⌚", "Smartwatches"),
    "tablets":         ("📲", "Tablets"),
    "cameras":         ("📷", "Cameras"),
    "tvs":             ("📺", "TVs"),
    "gaming_consoles": ("🎮", "Gaming"),
    "speakers":        ("🔊", "Speakers"),
    "accessories":     ("🧰", "Accessories"),
}


# ----------------------------- backend calls -----------------------------

def _post_chat(message: str, session_id: str) -> str:
    try:
        r = requests.post(
            f"{BACKEND_URL}/chat",
            json={"message": message, "session_id": session_id},
            timeout=TIMEOUT_SECONDS,
        )
        r.raise_for_status()
        return r.json().get("answer", "(empty response)")
    except requests.HTTPError as exc:
        try:
            detail = exc.response.json().get("detail", str(exc))
        except Exception:
            detail = str(exc)
        return f"⚠️ Backend error: {detail}"
    except requests.RequestException as exc:
        return (
            f"⚠️ Could not reach backend at `{BACKEND_URL}`. "
            f"Is the FastAPI server running?\n\nDetails: {exc}"
        )


def _fetch_categories() -> list[str]:
    try:
        r = requests.get(f"{BACKEND_URL}/categories", timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception:
        return list(CATEGORY_META.keys())


def _render_category_strip() -> str:
    cats = _fetch_categories()
    chips: list[str] = []
    for c in cats:
        emoji, label = CATEGORY_META.get(c, ("🛒", c.replace("_", " ").title()))
        chips.append(
            '<span class="cat-chip">'
            f'<span class="cat-emoji">{emoji}</span>'
            f'<span class="cat-label">{label}</span>'
            '</span>'
        )
    return '<div class="cat-strip">' + "".join(chips) + "</div>"


# ----------------------------- chat callbacks ----------------------------

def respond(message: str, history: list[dict], session_id: str):
    if not message.strip():
        return history, session_id, ""
    if not session_id:
        session_id = str(uuid.uuid4())

    answer = _post_chat(message, session_id)
    history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": answer},
    ]
    return history, session_id, ""


def reset_chat():
    return [], str(uuid.uuid4()), ""


# --------------------------------- CSS -----------------------------------
# Theming uses CSS custom properties scoped to data-theme attributes on the
# top-level container. The theme switcher just sets that attribute via JS.

CUSTOM_CSS = """
/* ---------- THEME TOKENS ---------- */
.gradio-container {
    --bg-1: #f6f7fb;
    --bg-2: #eef0f7;
    --surface: #ffffff;
    --surface-2: #fafafe;
    --border: #e5e7ef;
    --text: #16181d;
    --text-soft: #5b6374;
    --text-mute: #98a0b3;
    --accent: #6366f1;
    --accent-2: #8b5cf6;
    --accent-soft: #eef0ff;
    --user-bubble: #6366f1;
    --user-text: #ffffff;
    --asst-bubble: #ffffff;
    --asst-border: #e8e9f1;
    --shadow: 0 1px 2px rgba(15, 17, 26, 0.04), 0 8px 24px rgba(15, 17, 26, 0.05);
    --shadow-sm: 0 1px 3px rgba(15, 17, 26, 0.06);
}
.gradio-container[data-theme="dark"] {
    --bg-1: #0f1117;
    --bg-2: #0a0c12;
    --surface: #161924;
    --surface-2: #1c1f2c;
    --border: #2a2e3d;
    --text: #f1f3fa;
    --text-soft: #a8b0c2;
    --text-mute: #6b7387;
    --accent: #818cf8;
    --accent-2: #a78bfa;
    --accent-soft: #1e2238;
    --user-bubble: #6366f1;
    --user-text: #ffffff;
    --asst-bubble: #1c1f2c;
    --asst-border: #2a2e3d;
    --shadow: 0 1px 2px rgba(0,0,0,0.5), 0 8px 24px rgba(0,0,0,0.35);
}
.gradio-container[data-theme="ocean"] {
    --bg-1: #f0f9ff;
    --bg-2: #e0f2fe;
    --surface: #ffffff;
    --surface-2: #f6fbff;
    --border: #cfe6f5;
    --text: #0c2233;
    --text-soft: #3f5e74;
    --text-mute: #87a3b9;
    --accent: #0891b2;
    --accent-2: #06b6d4;
    --accent-soft: #e0f7fa;
    --user-bubble: #0891b2;
    --user-text: #ffffff;
    --asst-bubble: #ffffff;
    --asst-border: #d4eaf5;
}
.gradio-container[data-theme="sunset"] {
    --bg-1: #fff7f1;
    --bg-2: #ffeede;
    --surface: #ffffff;
    --surface-2: #fffaf6;
    --border: #f7d9c2;
    --text: #2b1a10;
    --text-soft: #6b4a37;
    --text-mute: #b89274;
    --accent: #ea580c;
    --accent-2: #f97316;
    --accent-soft: #ffedd5;
    --user-bubble: #ea580c;
    --user-text: #ffffff;
    --asst-bubble: #ffffff;
    --asst-border: #f4d6bc;
}
.gradio-container[data-theme="forest"] {
    --bg-1: #f4faf5;
    --bg-2: #e7f4ea;
    --surface: #ffffff;
    --surface-2: #f7fbf8;
    --border: #cfe7d3;
    --text: #0f1f15;
    --text-soft: #3d5a44;
    --text-mute: #87a48f;
    --accent: #16a34a;
    --accent-2: #22c55e;
    --accent-soft: #e8f5ec;
    --user-bubble: #16a34a;
    --user-text: #ffffff;
    --asst-bubble: #ffffff;
    --asst-border: #d4ead8;
}

/* ---------- BASE ---------- */
.gradio-container {
    background: var(--bg-1) !important;
    min-height: 100vh;
    color: var(--text) !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
    max-width: 1200px !important;
    margin: 0 auto !important;
    padding: 24px !important;
}
.gradio-container * {
    color: inherit;
}

/* ---------- HEADER ---------- */
.brand-bar {
    align-items: center !important;
    padding: 6px 4px 18px !important;
    border-bottom: 1px solid var(--border) !important;
    margin-bottom: 18px !important;
    gap: 16px !important;
}
.theme-col {
    display: flex !important;
    justify-content: flex-end !important;
    align-items: center !important;
}
.brand {
    display: flex;
    align-items: center;
    gap: 12px;
}
.brand-logo {
    width: 38px;
    height: 38px;
    border-radius: 10px;
    background: linear-gradient(135deg, var(--accent) 0%, var(--accent-2) 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 20px;
    color: #fff;
    box-shadow: 0 6px 18px rgba(99, 102, 241, 0.25);
}
.brand-text { line-height: 1.1; }
.brand-name {
    font-size: 19px;
    font-weight: 700;
    letter-spacing: -0.3px;
    color: var(--text);
}
.brand-tag {
    font-size: 12.5px;
    color: var(--text-mute);
    margin-top: 3px;
}

/* theme picker — small label + native-feeling pills */
.theme-host { display: flex; align-items: center; gap: 8px; }
.theme-host-label {
    font-size: 11.5px;
    color: var(--text-mute);
    text-transform: uppercase;
    letter-spacing: 0.6px;
    font-weight: 600;
}
.theme-host fieldset {
    border: none !important;
    background: transparent !important;
    padding: 0 !important;
    margin: 0 !important;
}
.theme-host .wrap, .theme-host .form { background: transparent !important; border: none !important; padding: 0 !important;}
.theme-host label {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    padding: 6px 12px !important;
    font-size: 12px !important;
    font-weight: 500 !important;
    color: var(--text-soft) !important;
    cursor: pointer;
    transition: all 0.15s ease;
}
.theme-host label:hover {
    border-color: var(--accent) !important;
    color: var(--text) !important;
}
.theme-host label:has(input:checked) {
    background: var(--accent) !important;
    border-color: var(--accent) !important;
    color: #fff !important;
    box-shadow: 0 2px 8px rgba(99, 102, 241, 0.25);
}
.theme-host label input { display: none !important; }

/* ---------- CATEGORY STRIP ---------- */
.cat-strip {
    display: flex;
    flex-wrap: nowrap;
    gap: 8px;
    overflow-x: auto;
    padding: 4px 2px 12px;
    margin-bottom: 14px;
    scrollbar-width: thin;
}
.cat-strip::-webkit-scrollbar { height: 4px; }
.cat-strip::-webkit-scrollbar-thumb { background: var(--border); border-radius: 4px; }
.cat-chip {
    flex: 0 0 auto;
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 7px 14px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 999px;
    font-size: 13px;
    font-weight: 500;
    color: var(--text-soft);
    white-space: nowrap;
    font-family: inherit;
    user-select: none;
}
.cat-emoji { font-size: 14px; }

/* ---------- CHAT SURFACE ---------- */
.chat-shell {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 16px !important;
    box-shadow: var(--shadow) !important;
    padding: 0 !important;
    overflow: hidden;
}

#chatbot {
    border: none !important;
    background: transparent !important;
    box-shadow: none !important;
    padding: 0 !important;
}
#chatbot .message-wrap, #chatbot .message-row { background: transparent !important; }

/* user bubble */
#chatbot [data-testid="user"], #chatbot .user, #chatbot .role-user .message,
#chatbot .message.user {
    background: var(--user-bubble) !important;
    color: var(--user-text) !important;
    border-radius: 16px 16px 4px 16px !important;
    padding: 12px 16px !important;
    border: none !important;
    max-width: 75% !important;
    margin-left: auto !important;
    box-shadow: 0 2px 8px rgba(99, 102, 241, 0.18);
}
#chatbot [data-testid="user"] *, #chatbot .user *,
#chatbot .role-user .message *, #chatbot .message.user * {
    color: var(--user-text) !important;
}

/* assistant bubble — wider so comparison tables get real estate */
#chatbot [data-testid="bot"], #chatbot .bot, #chatbot .role-assistant .message,
#chatbot .message.bot {
    background: var(--asst-bubble) !important;
    color: var(--text) !important;
    border: 1px solid var(--asst-border) !important;
    border-radius: 16px 16px 16px 4px !important;
    padding: 12px 16px !important;
    max-width: 92% !important;
    width: fit-content !important;
    box-shadow: var(--shadow-sm);
}

#chatbot .message {
    font-size: 14.5px !important;
    line-height: 1.6 !important;
}
#chatbot p { margin: 0 0 8px 0 !important; }
#chatbot p:last-child { margin-bottom: 0 !important; }
#chatbot ul, #chatbot ol { margin: 6px 0 !important; padding-left: 22px !important; }
#chatbot strong { font-weight: 600; }

/* ---------- PRODUCT IMAGE CARDS ---------- */
/* Output of get_product_details: a horizontally-flowing grid of cards,
   image on top, text below. Cards collapse onto multiple rows on narrow
   bubbles. */
#chatbot .ac-product-grid {
    display: flex !important;
    flex-wrap: wrap !important;
    gap: 12px !important;
    margin: 10px 0 !important;
}
#chatbot .ac-product-card {
    flex: 1 1 220px !important;
    max-width: 260px !important;
    min-width: 200px !important;
    background: var(--surface) !important;
    border: 1px solid var(--asst-border) !important;
    border-radius: 14px !important;
    overflow: hidden !important;
    box-shadow: var(--shadow-sm) !important;
    display: flex !important;
    flex-direction: column !important;
    transition: transform 0.15s, box-shadow 0.15s;
}
#chatbot .ac-product-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 18px rgba(15, 17, 26, 0.10);
}
#chatbot .ac-product-img {
    width: 100% !important;
    height: 150px !important;
    object-fit: cover !important;
    display: block !important;
    background: var(--surface-2) !important;
    border-bottom: 1px solid var(--asst-border) !important;
}
#chatbot .ac-product-body {
    padding: 12px 14px !important;
    display: flex !important;
    flex-direction: column !important;
    gap: 4px !important;
}
#chatbot .ac-product-name {
    font-size: 14.5px !important;
    font-weight: 600 !important;
    line-height: 1.3 !important;
    color: var(--text) !important;
}
#chatbot .ac-product-price {
    color: var(--accent) !important;
    font-weight: 700 !important;
    font-size: 14.5px !important;
}
#chatbot .ac-product-desc {
    color: var(--text-soft) !important;
    font-size: 12.5px !important;
    line-height: 1.45 !important;
    margin-top: 2px !important;
}
#chatbot .ac-product-score {
    display: inline-block !important;
    margin-top: 4px !important;
    padding: 2px 8px !important;
    background: var(--accent-soft) !important;
    color: var(--accent) !important;
    border-radius: 999px !important;
    font-size: 11px !important;
    font-weight: 600 !important;
    width: fit-content !important;
}

/* ---------- COMPARISON IMAGE ROW ---------- */
#chatbot .ac-compare-row {
    display: flex !important;
    gap: 14px !important;
    margin: 10px 0 14px 0 !important;
}
#chatbot .ac-compare-cell {
    flex: 1 1 0 !important;
    background: var(--surface) !important;
    border: 1px solid var(--asst-border) !important;
    border-radius: 14px !important;
    overflow: hidden !important;
    box-shadow: var(--shadow-sm) !important;
    display: flex !important;
    flex-direction: column !important;
    align-items: stretch !important;
}
#chatbot .ac-compare-img {
    width: 100% !important;
    height: 160px !important;
    object-fit: cover !important;
    display: block !important;
    background: var(--surface-2) !important;
    border-bottom: 1px solid var(--asst-border) !important;
}
#chatbot .ac-compare-name {
    padding: 10px 12px 2px !important;
    font-weight: 600 !important;
    font-size: 14px !important;
    text-align: center !important;
    color: var(--text) !important;
}
#chatbot .ac-compare-price {
    padding: 0 12px 12px !important;
    text-align: center !important;
    color: var(--accent) !important;
    font-weight: 700 !important;
    font-size: 13.5px !important;
}

/* Comparison tables rendered inside chat bubbles. Without this, gradio's
   default table layout collapses each column to ~1ch and the heading row
   wraps letter-by-letter. */
#chatbot table {
    width: 100% !important;
    border-collapse: collapse !important;
    margin: 10px 0 !important;
    font-size: 13.5px !important;
    table-layout: auto !important;
    display: table !important;
}
#chatbot thead { display: table-header-group !important; }
#chatbot tbody { display: table-row-group !important; }
#chatbot tr { display: table-row !important; }
#chatbot th,
#chatbot td {
    display: table-cell !important;
    padding: 9px 12px !important;
    border: 1px solid var(--asst-border) !important;
    text-align: left !important;
    vertical-align: top !important;
    white-space: normal !important;
    word-break: normal !important;
    overflow-wrap: anywhere !important;
    line-height: 1.5 !important;
}
#chatbot th {
    background: var(--surface-2) !important;
    font-weight: 600 !important;
    color: var(--text) !important;
}
#chatbot tr:nth-child(even) td {
    background: var(--surface-2) !important;
}
#chatbot h2, #chatbot h3 {
    margin: 8px 0 6px 0 !important;
    font-weight: 700 !important;
    color: var(--text) !important;
}
#chatbot h2 { font-size: 16px !important; }
#chatbot h3 { font-size: 15px !important; }

/* ---------- INPUT ROW ---------- */
.input-shell {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 14px !important;
    padding: 8px 8px 8px 14px !important;
    margin-top: 14px !important;
    box-shadow: var(--shadow-sm) !important;
    display: flex;
    align-items: center;
    gap: 8px;
    transition: border-color 0.15s;
}
.input-shell:focus-within {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px var(--accent-soft) !important;
}
#message-input, #message-input > div, #message-input .wrap {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
}
#message-input textarea {
    border: none !important;
    box-shadow: none !important;
    background: transparent !important;
    color: var(--text) !important;
    font-size: 14.5px !important;
    padding: 8px 0 !important;
    resize: none !important;
    font-family: inherit !important;
}
#message-input textarea::placeholder { color: var(--text-mute) !important; }

/* primary send button */
.send-btn button {
    background: linear-gradient(135deg, var(--accent) 0%, var(--accent-2) 100%) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    padding: 10px 18px !important;
    font-size: 14px !important;
    transition: transform 0.06s, box-shadow 0.15s !important;
    box-shadow: 0 4px 14px rgba(99, 102, 241, 0.25) !important;
    min-width: auto !important;
}
.send-btn button:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 18px rgba(99, 102, 241, 0.35) !important;
}

/* secondary new-chat button */
.clear-btn button {
    background: transparent !important;
    color: var(--text-soft) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    padding: 9px 14px !important;
    font-size: 13px !important;
    font-weight: 500 !important;
}
.clear-btn button:hover {
    background: var(--accent-soft) !important;
    color: var(--accent) !important;
    border-color: var(--accent) !important;
}

/* ---------- SIDEBAR ---------- */
.side-panel {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 16px !important;
    padding: 18px !important;
    box-shadow: var(--shadow) !important;
}
.side-h {
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1px;
    color: var(--text-mute);
    margin: 0 0 12px 0;
}
.example-card {
    display: block !important;
    width: 100% !important;
    text-align: left !important;
    background: var(--surface-2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    padding: 11px 13px !important;
    margin-bottom: 8px !important;
    font-size: 13px !important;
    color: var(--text) !important;
    cursor: pointer;
    transition: all 0.15s;
    line-height: 1.45;
    font-weight: 500 !important;
    font-family: inherit !important;
    box-shadow: none !important;
}
.example-card:hover {
    border-color: var(--accent) !important;
    background: var(--accent-soft) !important;
    transform: translateY(-1px);
}

/* hide gradio's default footer / "Use via API" / settings / built-with panels */
footer,
.gradio-container > .footer,
.gradio-container .footer,
.gradio-container .api-docs,
.gradio-container .show-api,
.gradio-container .built-with,
.gradio-container .settings,
a[href*="gradio.app"],
a[href*="/?view=api"],
a[href*="gradio_api"],
button[aria-label="API"],
button[aria-label="Settings"],
.svelte-1ipelgc,
.svelte-mpyp5e {
    display: none !important;
}

/* hide labels we don't want */
.gradio-container .label-wrap > .label { display: none !important; }

/* ---------- LAYOUT ALIGNMENT ---------- */
.gradio-container > .main,
.gradio-container .contain {
    gap: 0 !important;
}
/* keep brand row and theme picker baseline-aligned */
.brand-bar { width: 100%; }
.theme-host {
    justify-content: flex-end;
    flex-wrap: wrap;
    row-gap: 6px;
}
/* equalise top alignment between chat column and sidebar */
.chat-shell, .side-panel { margin-top: 0 !important; }
/* tidy any stray gradio padding that breaks symmetry */
.gradio-container .block { box-shadow: none; }
"""


HEADER_HTML = """
<div class="brand">
  <div class="brand-logo">🪐</div>
  <div class="brand-text">
    <div class="brand-name">AstraCart AI</div>
    <div class="brand-tag">Intelligent E-commerce Agent — discover, compare, and pick smarter</div>
  </div>
</div>
"""


EXAMPLES = [
    ("📱", "Tell me about the iPhone 15 Pro"),
    ("⚖️", "Compare MacBook Pro 14 and Dell XPS 13"),
    ("🎧", "Show me a noise-cancelling headphone"),
    ("⚖️", "Compare Sony WH-1000XM5 and Bose QuietComfort Ultra"),
    ("📷", "Tell me about a full-frame camera"),
    ("⌚", "Compare Apple Watch Ultra 2 and Galaxy Watch 6"),
]


with gr.Blocks(
    title="AstraCart AI",
    fill_height=True,
    analytics_enabled=False,
    css=CUSTOM_CSS,
    theme=gr.themes.Soft(
        primary_hue="indigo",
        secondary_hue="violet",
        neutral_hue="slate",
    ),
) as demo:
    # --- header row: brand on the left, theme picker on the right ---
    with gr.Row(elem_classes=["brand-bar"], equal_height=True):
        with gr.Column(scale=5, min_width=300):
            gr.HTML(HEADER_HTML)
        with gr.Column(scale=4, min_width=340, elem_classes=["theme-col"]):
            with gr.Row(elem_classes=["theme-host"]):
                gr.HTML('<span class="theme-host-label">Theme</span>')
                theme_picker = gr.Radio(
                    choices=[
                        ("Light", "light"),
                        ("Dark", "dark"),
                        ("Ocean", "ocean"),
                        ("Sunset", "sunset"),
                        ("Forest", "forest"),
                    ],
                    value="light",
                    show_label=False,
                    container=False,
                )

    # --- horizontal category strip (replaces the old sidebar list) ---
    gr.HTML(_render_category_strip())

    session_state = gr.State(value=str(uuid.uuid4()))

    with gr.Row(equal_height=False):
        # main chat
        with gr.Column(scale=3):
            with gr.Group(elem_classes=["chat-shell"]):
                chatbot = gr.Chatbot(
                    elem_id="chatbot",
                    height=540,
                    show_label=False,
                    avatar_images=(None, None),
                    placeholder=(
                        "<div style='text-align:center; padding:60px 20px;'>"
                        "<div style='font-size:46px; margin-bottom:14px;'>🪐</div>"
                        "<div style='font-size:18px; font-weight:600; color:var(--text);'>"
                        "Welcome to AstraCart AI — what are you shopping for?"
                        "</div>"
                        "<div style='font-size:13.5px; margin-top:8px; max-width:420px; "
                        "margin-left:auto; margin-right:auto; color:var(--text-soft); "
                        "line-height:1.55;'>"
                        "Ask me about a product, compare two items, set a budget, "
                        "or request a recommendation."
                        "</div></div>"
                    ),
                )

            with gr.Row(elem_classes=["input-shell"]):
                msg = gr.Textbox(
                    elem_id="message-input",
                    placeholder="Message AstraCart AI…",
                    show_label=False,
                    scale=10,
                    container=False,
                    autofocus=True,
                    lines=1,
                    max_lines=4,
                )
                send_btn = gr.Button("Send", variant="primary", scale=0,
                                     elem_classes=["send-btn"])
                clear_btn = gr.Button("New", scale=0, elem_classes=["clear-btn"])

        # sidebar: examples only
        with gr.Column(scale=1, min_width=260, elem_classes=["side-panel"]):
            gr.HTML('<div class="side-h">Suggested prompts</div>')
            example_buttons: list[gr.Button] = []
            for emoji, text in EXAMPLES:
                btn = gr.Button(f"{emoji}  {text}", elem_classes=["example-card"])
                example_buttons.append(btn)

    # ---------------- wiring ----------------
    send_btn.click(respond, [msg, chatbot, session_state], [chatbot, session_state, msg])
    msg.submit(respond, [msg, chatbot, session_state], [chatbot, session_state, msg])
    clear_btn.click(reset_chat, None, [chatbot, session_state, msg])

    def _make_example_handler(prompt_text: str):
        # Closure over `prompt_text` — avoids the default-arg pitfall where
        # Gradio's positional inputs override `t=text`, replacing the prompt
        # with the chat-history list.
        def handler(history, session_id):
            return respond(prompt_text, history or [], session_id or str(uuid.uuid4()))
        return handler

    for btn, (_, text) in zip(example_buttons, EXAMPLES):
        btn.click(
            _make_example_handler(text),
            [chatbot, session_state],
            [chatbot, session_state, msg],
        )

    # Theme switcher: pure JS — no Python round-trip needed.
    theme_picker.change(
        fn=lambda x: x,
        inputs=[theme_picker],
        outputs=[theme_picker],
        js="""
        (name) => {
            const root = document.querySelector('.gradio-container');
            if (root && name) {
                root.setAttribute('data-theme', name);
                try { localStorage.setItem('astracart-theme', name); } catch(e) {}
            }
            return name;
        }
        """,
    )

    # Apply saved theme + wire up category-chip → input helper on initial load.
    demo.load(
        fn=None,
        inputs=None,
        outputs=None,
        js="""
        () => {
            const root = document.querySelector('.gradio-container');
            if (!root) return;
            let saved = 'light';
            try { saved = localStorage.getItem('astracart-theme') || 'light'; } catch(e) {}
            root.setAttribute('data-theme', saved);
            window._fillInput = function(text) {
                const ta = document.querySelector('#message-input textarea');
                if (!ta) return;
                ta.value = text;
                ta.dispatchEvent(new Event('input', { bubbles: true }));
                ta.focus();
            };
        }
        """,
    )


if __name__ == "__main__":
    demo.launch(
        server_name=FRONTEND_HOST,
        server_port=FRONTEND_PORT,
        quiet=True,
    )
