"""
Quick manual test script for the multi-agent pipeline.
Run this directly to see intent detection, routing, and RAG-grounded
responses working end to end, without starting the FastAPI server.

Usage:
    python test_agents.py
"""

from backend.agents.router import router

SAMPLE_QUERIES = [
    "I paid yesterday but Premium is still locked.",
    "How do I reset my password?",
    "What's the price of the Wireless Earbuds X1?",
    "This is the worst service ever, I want to speak to a manager!",
    "What are your store hours?",
]


def main():
    print("=" * 70)
    print("Multi-Agent AI Customer Support Assistant - Pipeline Test")
    print("=" * 70)

    for query in SAMPLE_QUERIES:
        print(f"\nCustomer: {query}")
        result = router.route(query)
        print(f"Detected intents: {result['detected_intents']}")
        print(f"Escalated: {result['escalated']}")
        print(f"Reply:\n{result['reply']}")
        print("-" * 70)


if __name__ == "__main__":
    main()
