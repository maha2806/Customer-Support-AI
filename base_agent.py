"""Base class for all specialized customer-support agents."""

from __future__ import annotations

from typing import List

from backend.llm.llm_client import generate
from backend.rag.retriever import retriever


class BaseAgent:
    name: str = "base"
    description: str = "Base agent"
    # Keywords used by the (rule-based) intent detector to route queries
    # to this agent. Feel free to expand these lists or replace the whole
    # detector with a trained ML/LLM classifier later.
    keywords: List[str] = []

    system_prompt: str = (
        "You are a helpful, concise customer support assistant for "
        "TechMart Electronics. Answer using the provided context when "
        "possible. If you are not sure, say so honestly."
    )

    def matches(self, message: str) -> bool:
        message_lower = message.lower()
        return any(kw in message_lower for kw in self.keywords)

    def handle(self, message: str) -> dict:
        """Retrieve relevant context and generate a grounded reply."""
        results = retriever.retrieve(message)
        context = "\n---\n".join(r["text"] for r in results)
        reply = generate(self.system_prompt, message, context)
        return {
            "agent": self.name,
            "reply": reply,
            "sources": results,
        }
