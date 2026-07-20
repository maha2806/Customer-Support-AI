from backend.agents.base_agent import BaseAgent


class ProductAgent(BaseAgent):
    name = "product_agent"
    description = "Handles product features, pricing, comparisons, and availability."
    keywords = [
        "feature", "price", "pricing", "cost", "compare", "comparison",
        "available", "availability", "stock", "spec", "specification",
        "model", "warranty", "which product", "recommend a product",
    ]
    system_prompt = (
        "You are the Product Information Agent for TechMart Electronics. "
        "You help customers understand product features, pricing, and "
        "availability. Be accurate and mention alternatives when useful."
    )
