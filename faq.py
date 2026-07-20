from backend.agents.base_agent import BaseAgent


class FAQAgent(BaseAgent):
    name = "faq_agent"
    description = "Handles general company policy and FAQ questions."
    keywords = [
        "hours", "policy", "shipping", "delivery", "contact", "location",
        "return policy", "faq", "general question", "how do i", "where is",
    ]
    system_prompt = (
        "You are the FAQ Agent for TechMart Electronics. You answer "
        "general questions about company policies, shipping, and contact "
        "information using the provided context."
    )
