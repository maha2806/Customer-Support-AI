"""
Intent Detection Agent + Agent Router.

The Intent Detection Agent inspects the customer's message and decides
which specialized agent(s) should handle it. This implementation uses a
transparent, easy-to-extend keyword-based classifier so the whole system
is deterministic and debuggable in a student project. It can later be
swapped for an ML/LLM-based classifier without changing the router logic.

The Agent Router then dispatches the message to every matching agent
(a single query like "I paid yesterday but Premium is still locked" can
match both Billing and Technical) and aggregates their replies.
"""

from __future__ import annotations

from typing import List

from backend.agents.base_agent import BaseAgent
from backend.agents.billing import BillingAgent
from backend.agents.technical import TechnicalAgent
from backend.agents.product import ProductAgent
from backend.agents.complaint import ComplaintAgent
from backend.agents.faq import FAQAgent

# Registry of all specialized agents, in priority order.
AGENTS: List[BaseAgent] = [
    ComplaintAgent(),   # checked first: an angry billing question should still be
    BillingAgent(),      # treated with empathy, but also gets routed to Billing
    TechnicalAgent(),
    ProductAgent(),
    FAQAgent(),
]


def detect_intents(message: str) -> List[BaseAgent]:
    """Return the list of agents whose keywords match the message."""
    matched = [agent for agent in AGENTS if agent.matches(message)]
    return matched


class AgentRouter:
    """Central orchestrator: detects intent(s) and routes the query to the
    correct specialized agent(s), then aggregates the responses."""

    def route(self, message: str) -> dict:
        matched_agents = detect_intents(message)

        # No keyword matched anything specific -> default to FAQ agent so
        # the customer always gets *some* answer.
        if not matched_agents:
            matched_agents = [next(a for a in AGENTS if isinstance(a, FAQAgent))]

        replies = []
        all_sources = []
        escalated = False

        for agent in matched_agents:
            result = agent.handle(message)
            replies.append(f"[{agent.description}]\n{result['reply']}")
            all_sources.extend(result.get("sources", []))
            if result.get("escalate"):
                escalated = True

        aggregated_reply = "\n\n".join(replies)

        return {
            "reply": aggregated_reply,
            "detected_intents": [a.name for a in matched_agents],
            "handled_by": [a.name for a in matched_agents],
            "escalated": escalated,
            "sources": all_sources,
        }


router = AgentRouter()
