
# Multi-Agent AI Customer Support Assistant

A working, runnable implementation of a multi-agent AI customer support
system using **Retrieval-Augmented Generation (RAG)**, an **agent router**,
and **conversation memory** — built with Python and FastAPI.

**Backend and frontend run together as ONE process, on ONE port** —
there's nothing to keep in sync and nothing to misconfigure.

```
Customer -> Chat UI (served by FastAPI) -> /api/chat -> Intent Detection -> Agent Router
   -> [Billing | Technical | Product | Complaint | FAQ] Agent(s)
   -> RAG Retrieval over Knowledge Base -> LLM -> Final Response
```

## Why this version installs and runs cleanly everywhere

- **Zero compiled/native dependencies.** No numpy, no scikit-learn, no
  Rust/C build step. RAG retrieval is implemented as pure-Python TF-IDF +
  cosine similarity (`backend/rag/retriever.py`, standard library only).
  This is the #1 cause of Windows install failures (`meson`/`cargo`/
  `link.exe not found` errors) in earlier versions of this kind of
  project — it's fully eliminated here.
- **One server, one port.** `backend/main.py` serves the chat UI (static
  HTML/JS) *and* the JSON API from the same FastAPI app. Open one URL,
  no CORS setup, no "frontend can't reach backend" mismatches.
- **LLM generation** uses OpenAI if you set `OPENAI_API_KEY` in `.env`,
  and otherwise automatically falls back to a template-based generator
  grounded in the retrieved knowledge-base context — so you always get a
  useful, working answer with zero API cost.
- **Conversation memory** is stored in a local SQLite file
  (`conversations.db`), created automatically — no external database
  server needed to get started.
- **Unpinned dependency versions** (`fastapi>=0.111`, etc.) so pip always
  picks a version with a ready-made wheel for your Python/OS, instead of
  a specific old version that might force a from-source build.

## Project structure

```
customer-support-ai/
├── backend/
│   ├── main.py                # FastAPI app: serves /api/* AND the frontend at "/"
│   ├── config.py               # Central settings, loaded from .env
│   ├── agents/
│   │   ├── base_agent.py       # Shared agent behavior (RAG + LLM call)
│   │   ├── billing.py
│   │   ├── technical.py
│   │   ├── product.py
│   │   ├── complaint.py
│   │   ├── faq.py
│   │   └── router.py           # Intent detection + Agent Router (orchestrator)
│   ├── rag/
│   │   └── retriever.py        # Pure-Python chunking, TF-IDF indexing, retrieval
│   ├── memory/
│   │   └── conversation.py     # SQLite-backed conversation history
│   ├── llm/
│   │   └── llm_client.py       # OpenAI call + offline fallback
│   └── models/
│       └── schemas.py          # Pydantic request/response models
├── knowledge_base/              # Company documents used for RAG (.txt for zero-setup;
│                                 # swap in real PDFs + a PDF loader for production)
├── frontend/
│   └── index.html                # Chat UI (vanilla JS, no build step, no npm)
├── test_agents.py                 # CLI script to test the pipeline without the server
├── requirements.txt
├── .env.example
└── README.md
```

## Setup (VS Code)

**Recommended Python version: 3.11 or 3.12.** (Very new releases like
3.13/3.14 sometimes lag behind on prebuilt wheels for some libraries —
3.11/3.12 has the widest, most reliable compatibility.)

Also: put the project somewhere like `C:\Projects\customer-support-ai`
rather than inside `Downloads` — some Windows security policies restrict
running code from `Downloads`/`Temp`.

1. **Open the folder in VS Code**
   `File > Open Folder... > customer-support-ai`

2. **Create and activate a virtual environment**

   Windows:
   ```
   python -m venv venv
   venv\Scripts\activate
   ```

   macOS / Linux:
   ```
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies** (fast — no compiler needed)
   ```
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **(Optional) Configure a real LLM**
   ```
   cp .env.example .env
   ```
   Add your `OPENAI_API_KEY` in `.env` if you have one. Leave it empty
   to use the built-in offline fallback generator instead — the whole
   system still works end to end without any API key.

5. **Run the app** (this starts backend AND frontend together)
   ```
   uvicorn backend.main:app --reload
   ```
   Then open **http://127.0.0.1:8000** in your browser — that's the chat
   UI. Interactive API docs: **http://127.0.0.1:8000/docs**

That's it — one command, one URL. No separate frontend server to start.

6. **(Optional) Run the CLI test script** (no server needed)
   ```
   python test_agents.py
   ```
   Exercises intent detection, routing, RAG retrieval, and response
   generation for five sample queries directly in the terminal.

## Example queries to try

| Message | Expected routing |
|---|---|
| "I paid yesterday but Premium is still locked." | Billing + Technical |
| "How do I reset my password?" | Technical |
| "What's the price of the Wireless Earbuds X1?" | Product |
| "This is the worst service ever, I want a manager!" | Complaint (escalated) |
| "What are your store hours?" | FAQ |

## Troubleshooting

**`pip install` fails compiling a package** — with this version there is
nothing left in `requirements.txt` that needs a compiler, so this
shouldn't happen. If it still does, run `pip install --upgrade pip` first
(older pip sometimes ignores available prebuilt wheels), then retry.

**Frontend loads but shows "Can't reach the backend API"** — this means
you opened `frontend/index.html` directly from disk (`file://...`)
instead of through the server. Don't open the HTML file directly — start
the server (`uvicorn backend.main:app --reload`) and go to
**http://127.0.0.1:8000** instead; the same FastAPI app serves both.

**`ImportError: DLL load failed ... blocked by Application Control
policy`** — a Windows security policy is blocking a downloaded DLL, often
because the project sits inside `Downloads` (flagged with "Mark of the
Web"). Move the folder to e.g. `C:\Projects\customer-support-ai`, delete
`venv`, recreate it, and reinstall.

**Port 8000 already in use** — run on a different port:
```
uvicorn backend.main:app --reload --port 8080
```
then open `http://127.0.0.1:8080`.

## Extending this project

- **Add more agents**: create a new file in `backend/agents/` subclassing
  `BaseAgent`, then register it in `backend/agents/router.py`.
- **Add more knowledge**: drop more `.txt` files into `knowledge_base/`
  (or extend `retriever.py` to load PDFs with `pypdf`) and restart the
  server — the index rebuilds on startup.
- **Swap in a smarter intent classifier**: replace the keyword matching
  in `base_agent.py`/`router.py` with a trained classifier or an
  LLM-based classifier call.
- **Swap in real embeddings + FAISS**: see the comment block at the
  bottom of `backend/rag/retriever.py` for the exact steps.
- **Add authentication, an analytics dashboard, or a React/Next.js
  frontend**: the FastAPI backend already exposes clean JSON endpoints
  under `/api/*` (`/api/chat`, `/api/history/{session_id}`, `/api/agents`)
  that any frontend framework can consume directly.

## Deployment notes

- Deploy the single FastAPI app (backend + frontend together) to
  Render/Railway: `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`.
- For production conversation storage at scale, swap SQLite for
  MongoDB/PostgreSQL.
