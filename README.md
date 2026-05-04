# 🪐 AstraCart AI: Intelligent E-commerce Agent

A production-style, modular AI shopping agent. A Gradio chatbot talks to a
FastAPI backend that runs a Google Gemini agent with tool-calling over a
100-product SQLite catalog. Similarity search uses sentence-transformers
(cosine), with RapidFuzz as a fallback.

The retrieval flow is **category-restricted**: the agent first identifies the
category from the user query, the backend loads *only* that category's product
subset from an in-memory index, and similarity matching runs strictly within it.
The full catalog is never scanned per query.

---

## 1. Folder structure

```
e_commerce chatbot/
├── backend/
│   ├── __init__.py
│   ├── config.py          # env-driven settings (Settings class)
│   ├── models.py          # SQLAlchemy models: Product, ChatHistory
│   ├── database.py        # engine, session, CSV loader, parameterized queries
│   ├── similarity.py      # SBERT + cosine, RapidFuzz fallback
│   ├── tools.py           # tool functions (get_product_details, compare_products, ...)
│   ├── memory.py          # short-term per-session memory (deque, last N turns)
│   ├── agent.py           # Claude agent loop with tool calling
│   ├── schemas.py         # Pydantic request/response models
│   └── main.py            # FastAPI app: /chat, /products, /history, ...
├── data/
│   ├── generate_dataset.py  # 10 categories × 10 products = 100 rows
│   └── products.csv         # generated on first run
├── frontend.py            # Gradio chat UI (talks to FastAPI over HTTP)
├── run.py                 # convenience launcher
├── requirements.txt
├── .env.example
└── README.md
```

---

## 2. Architecture

```
   ┌────────────┐       HTTP        ┌───────────────────┐
   │  Gradio    │  POST /chat       │  FastAPI backend  │
   │  frontend  │ ────────────────► │  (backend/main)   │
   └────────────┘                   └─────────┬─────────┘
                                              │
                                              ▼
                                   ┌─────────────────────┐
                                   │   Agent (Gemini)    │
                                   │  + tool-calling     │
                                   └─────────┬───────────┘
                                             │ tool_use
                                ┌────────────┴────────────┐
                                ▼                         ▼
                     get_product_details        compare_products
                     (category subset →         (parallel category-
                      top-3 similarity)          restricted matching)
                                │                         │
                                └────────────┬────────────┘
                                  ▼
                       ┌─────────────────────┐
                       │ SQLite (SQLAlchemy) │
                       │  products           │
                       │  chat_history       │
                       └─────────────────────┘
```

Each layer is independent:

| Concern              | Module                |
|----------------------|-----------------------|
| Config / env         | `backend/config.py`   |
| ORM models           | `backend/models.py`   |
| DB session + queries | `backend/database.py` |
| Similarity scoring   | `backend/similarity.py` |
| Tools                | `backend/tools.py`    |
| Memory               | `backend/memory.py`   |
| Agent loop           | `backend/agent.py`    |
| HTTP API             | `backend/main.py`     |
| UI                   | `frontend.py`         |

---

## 3. Setup

### Local (Python)

```bash
# 1. clone / cd into the directory
pip install -r requirements.txt

# 2. configure
cp .env.example .env
# edit .env and set GEMINI_API_KEY

# 3. generate the dataset (also auto-generated on first backend launch)
python run.py generate

# 4. start everything
python run.py all
# or, in two terminals:
#   python run.py backend
#   python run.py frontend
```

Frontend: <http://127.0.0.1:7870>
Backend docs: <http://127.0.0.1:8010/docs>

### Docker

Production-ready single-container image — runs FastAPI (8010) and Gradio
(7870) in one process. `tini` handles signals; runs as non-root; healthcheck
hits `/` on the backend; SQLite DB + answer cache persist on a named volume.
Container files live in [`docker/`](docker/).

**Always run Docker commands from the project root** (the build context must
be the repo root so `.dockerignore` and the `COPY` statements resolve).

**Option A — `docker run` directly:**

```bash
docker build -t astracart-ai -f docker/Dockerfile .

docker run --rm \
  -p 8010:8010 -p 7870:7870 \
  -e GEMINI_API_KEY=YOUR_KEY_HERE \
  -v astracart-data:/app/data \
  --name astracart \
  astracart-ai
```

**Option B — `docker compose` (recommended):**

```bash
# Once: put your key in .env  →  GEMINI_API_KEY=...
docker compose -f docker/docker-compose.yml up --build       # foreground
docker compose -f docker/docker-compose.yml up -d --build    # detached
docker compose -f docker/docker-compose.yml logs -f          # tail logs
docker compose -f docker/docker-compose.yml down             # stop + remove
```

Inside the container:
- backend on `0.0.0.0:8010`, frontend on `0.0.0.0:7870`
- frontend talks to backend via `BACKEND_URL=http://127.0.0.1:8010` (loopback inside the container)
- `/app/data` is a volume — SQLite DB and answer cache persist across runs

Open <http://127.0.0.1:7870> after startup.

---

## 4. Dataset

`data/generate_dataset.py` materializes a CSV with **exactly 10 categories × 10
products = 100 rows**:

```
smartphones, laptops, headphones, smartwatches, tablets,
cameras, tvs, gaming_consoles, speakers, accessories
```

Schema: `product_id, name, details, price, category`. On first backend launch,
the CSV is generated (if missing) and bulk-loaded into SQLite via SQLAlchemy
ORM (parameterized inserts).

---

## 5. Database design

```sql
-- products
CREATE TABLE products (
  product_id INTEGER PRIMARY KEY,
  name       VARCHAR(255) NOT NULL,
  details    TEXT NOT NULL,
  price      FLOAT NOT NULL,
  category   VARCHAR(64) NOT NULL
);
CREATE INDEX ix_products_name ON products(name);
CREATE INDEX ix_products_category ON products(category);

-- chat_history
CREATE TABLE chat_history (
  message_id    INTEGER PRIMARY KEY AUTOINCREMENT,
  user_question TEXT NOT NULL,
  agent_answer  TEXT NOT NULL,
  timestamp     DATETIME NOT NULL
);
```

Every `/chat` call persists `(user_question, agent_answer, timestamp)` to
`chat_history`. All queries use SQLAlchemy `select(...)` constructs with bound
parameters — no string-interpolated SQL anywhere.

---

## 6. Similarity matching

Retrieval is **category-restricted**. `backend/database.py` builds a
`category → list[Product]` index once at startup, so each tool call:

1. Resolves the user's free-text category to a known ID.
2. Pulls *only* that category's subset from the in-memory dict.
3. Runs similarity ranking against that subset only — the full catalog is
   never scanned per query.

Within the subset, `backend/similarity.py::rank_products` ranks candidates:

- **Primary**: `sentence-transformers/all-MiniLM-L6-v2` embeddings + cosine.
  We embed `name + ". " + details` so feature-style queries
  ("phone with great camera") still match semantically.
- **Fallback**: `rapidfuzz.fuzz.token_set_ratio` (75% name) +
  `partial_ratio` (25% details).
- **Last resort**: naive substring score.

Tools always return the **top 3** matches (Tool 1) or **top 1 per side** (Tool 2).
We never use SQL `LIKE` for fuzzy matching — fuzziness lives entirely in the
embedding / RapidFuzz layer.

---

## 7. Tools

The agent has **exactly two tools**:

| Tool                  | Inputs                                                         | Returns                                  |
|-----------------------|----------------------------------------------------------------|------------------------------------------|
| `get_product_details` | `name`, `category`                                             | top 3 similar products + markdown card   |
| `compare_products`    | `product_name_1`, `product_name_2`, `category_1`, `category_2` | best match per side + markdown table     |

Both tools resolve fuzzy category aliases (e.g. "smart phones" → `smartphones`).
Both return **structured fields** plus a **`markdown`** field with
pre-formatted output the agent can render directly.

`compare_products` runs the two similarity searches in parallel via a
`ThreadPoolExecutor`, so a comparison costs roughly the latency of one lookup
rather than two sequential ones.

---

## 8. Agent design

`backend/agent.py::run_agent` runs a tool-calling loop against Claude:

1. Build messages: short-term memory → current user turn.
2. Call `client.messages.create(...)` with `tools=TOOL_SCHEMAS` and a strong
   system prompt that defines available tools, categories, and when to use them.
3. If `stop_reason == "tool_use"`, execute each tool block locally and feed the
   results back as `tool_result`. Repeat (up to `MAX_STEPS=6`).
4. On `end_turn`, return the final text and a tool trace.

The system prompt forces tool usage for any factual product question (no
hallucinated specs), enforces concise output, and tells the model to suggest
the best option / user fit.

---

## 9. Memory

`backend/memory.py::ShortTermMemory` is a thread-safe per-session
`deque(maxlen=N)` (default `MEMORY_WINDOW=5`, configurable to 3–5). Only those
last N turns are rendered into the model's chat history — full conversation
history is never re-sent. The complete record lives only in the SQL
`chat_history` table.

---

## 10. API

| Method | Path             | Purpose                                     |
|--------|------------------|---------------------------------------------|
| GET    | `/`              | Service info + categories                   |
| POST   | `/chat`          | Send a user message, get an agent reply     |
| GET    | `/products`      | Dynamic filter: `category`, `min_price`, `max_price`, `limit` |
| GET    | `/categories`    | List of category IDs                        |
| GET    | `/history`       | Recent chat history rows                    |
| POST   | `/admin/reload`  | Force-reload products from CSV              |

Example:

```bash
curl -X POST http://127.0.0.1:8010/chat \
  -H 'content-type: application/json' \
  -d '{"message": "Compare iPhone 15 Pro and Galaxy S24 Ultra", "session_id": "demo"}'
```

---

## 11. Frontend

A clean Gradio `Blocks` UI:

- ChatGPT-style `gr.Chatbot(type="messages")`.
- Per-tab `session_id` (UUID) so memory is scoped to that browser tab.
- Example prompts panel.
- Live category list pulled from the backend on load.

---

## 12. Production notes

- All user input flows through Pydantic validation and parameterized ORM
  queries — no SQL injection surface.
- Tool execution is wrapped in `try/except` so a tool crash never crashes the
  agent loop.
- `MAX_STEPS=6` caps runaway tool calls.
- SBERT model is lazy-loaded via `@lru_cache` so the first call pays the cost
  once.
- Replace SQLite with Postgres for production by swapping `DATABASE_URL`.
