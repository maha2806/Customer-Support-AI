from typing import List, Optional
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    session_id: str = Field(..., description="Unique id identifying the conversation/session")
    message: str = Field(..., description="The customer's message")


class SourceChunk(BaseModel):
    document: str
    text: str
    score: float


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    detected_intents: List[str]
    handled_by: List[str]
    escalated: bool
    sources: List[SourceChunk] = []


class HistoryTurn(BaseModel):
    role: str
    content: str
    timestamp: str


class HistoryResponse(BaseModel):
    session_id: str
    turns: List[HistoryTurn]
