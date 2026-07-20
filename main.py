"""
Multi-Agent AI Customer Support Assistant
Backend API Server (FastAPI) -- serves the API *and* the chat frontend
from a single process, on a single port. No second server, no CORS
setup needed.

Run with (from the project root folder):
    uvicorn backend.main:app --reload

Then open:
    http://127.0.0.1:8000            -> the chat UI
    http://127.0.0.1:8000/docs       -> interactive API docs
    http://127.0.0.1:8000/api/health -> health check

API endpoints:
    POST /api/chat              -> send a message, get a routed multi-agent reply
    GET  /api/history/{sid}     -> get conversation history for a session
    GET  /api/agents            -> list available agents
    GET  /api/health            -> health check
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI # type: ignore
from fastapi.middleware.cors import CORSMiddleware # type: ignore
from fastapi.staticfiles import StaticFiles # type: ignore

from backend.agents.router import router as agent_router, AGENTS
from backend.memory import conversation
from backend.models.schemas import (
    ChatRequest,
    ChatResponse,
    HistoryResponse,
    HistoryTurn,
    SourceChunk,
)

app = FastAPI(
    title="Multi-Agent AI Customer Support Assistant",
    description="Routes customer queries to specialized AI agents using RAG.",
    version="1.0.0",
)

# CORS is left open so the frontend can also be hosted separately/deployed
# elsewhere if you choose to later. When served from this same app (the
# default setup below), it isn't even needed since everything is same-origin.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/agents")
def list_agents():
    return [{"name": a.name, "description": a.description} for a in AGENTS]


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    conversation.add_turn(request.session_id, "user", request.message)

    result = agent_router.route(request.message)

    conversation.add_turn(request.session_id, "assistant", result["reply"])

    return ChatResponse(
        session_id=request.session_id,
        reply=result["reply"],
        detected_intents=result["detected_intents"],
        handled_by=result["handled_by"],
        escalated=result["escalated"],
        sources=[SourceChunk(**s) for s in result["sources"]],
    )


@app.get("/api/history/{session_id}", response_model=HistoryResponse)
def history(session_id: str):
    turns = conversation.get_history(session_id)
    return HistoryResponse(
        session_id=session_id,
        turns=[HistoryTurn(**t) for t in turns],
    )


# --- Serve the chat frontend at "/" -----------------------------------
# This must be added AFTER the /api routes above, and mounted last, so
# it acts as a catch-all for the root and doesn't shadow the API routes.
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
