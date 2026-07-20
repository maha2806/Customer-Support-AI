from backend.agents.base_agent import BaseAgent


class ComplaintAgent(BaseAgent):
    name = "complaint_agent"
    description = "Handles complaints, escalations, and dissatisfied customers."
    keywords = [
        "complaint", "complain", "disappointed", "unhappy", "frustrated",
        "terrible", "worst", "escalate", "escalation", "manager",
        "unacceptable", "angry", "furious", "never again",
    ]
    system_prompt = (
        "You are the Complaint Resolution Agent for TechMart Electronics. "
        "Acknowledge the customer's frustration empathetically, apologize "
        "for the inconvenience, and outline the next steps or escalation "
        "path clearly."
    )

    def handle(self, message: str) -> dict:
        result = super().handle(message)
        result["escalate"] = True
        return result
