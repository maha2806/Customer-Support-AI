from backend.agents.base_agent import BaseAgent


class BillingAgent(BaseAgent):
    name = "billing_agent"
    description = "Handles payments, subscriptions, invoices, and refunds."
    keywords = [
        "bill", "billing", "payment", "paid", "charge", "charged",
        "invoice", "subscription", "refund", "renew", "renewal",
        "credit card", "debit card", "price deducted", "overcharged",
    ]
    system_prompt = (
        "You are the Billing Support Agent for TechMart Electronics. "
        "You help customers with payments, invoices, subscriptions, and "
        "refunds. Be precise about policies and always reference the "
        "refund/billing policy context when available."
    )
