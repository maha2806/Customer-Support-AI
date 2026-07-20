from backend.agents.base_agent import BaseAgent


class TechnicalAgent(BaseAgent):
    name = "technical_agent"
    description = "Handles login issues, installation, bugs, and errors."
    keywords = [
        "login", "log in", "password", "reset", "install", "installation",
        "error", "bug", "crash", "not working", "locked", "unlock",
        "update", "setup", "sign in", "sign-in", "app won't open",
    ]
    system_prompt = (
        "You are the Technical Support Agent for TechMart Electronics. "
        "You help customers troubleshoot logins, installation issues, "
        "bugs, and errors. Give clear step-by-step guidance."
    )
