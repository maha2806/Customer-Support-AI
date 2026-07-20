"""
Thin wrapper around the LLM provider.

If OPENAI_API_KEY is configured, real completions from OpenAI are used.
Otherwise, a deterministic template-based fallback generates a reasonable
answer from the retrieved context so the whole pipeline (routing -> RAG ->
generation) can be demoed and graded without needing any paid API key.

Swapping providers
-------------------
To use Google Gemini or a local Llama model (via Ollama/Groq) instead,
implement the same `generate(system_prompt, user_prompt)` interface in a
new file and swap the import in agents/base_agent.py.
"""

from __future__ import annotations

from backend import config


def _fallback_generate(system_prompt: str, user_prompt: str, context: str) -> str:
    """A simple, deterministic response generator used when no LLM API key
    is configured. It surfaces the most relevant retrieved context so the
    reply is still grounded and useful."""
    if context.strip():
        return (
            "Based on our knowledge base, here is what I found:\n\n"
            f"{context.strip()}\n\n"
            "If this doesn't fully answer your question, let me know and "
            "I can escalate this to a human support agent."
        )
    return (
        "I couldn't find a specific answer in our knowledge base for that. "
        "I've noted your question and, if you'd like, I can escalate this "
        "to a human support agent for further help."
    )


def generate(system_prompt: str, user_prompt: str, context: str = "") -> str:
    """Generate a reply. Uses OpenAI if configured, otherwise falls back to
    a template-based generator."""
    if not config.USE_REAL_LLM:
        return _fallback_generate(system_prompt, user_prompt, context)

    try:
        from openai import OpenAI

        client = OpenAI(api_key=config.OPENAI_API_KEY)
        full_user_prompt = user_prompt
        if context.strip():
            full_user_prompt = (
                f"Relevant company knowledge base context:\n{context}\n\n"
                f"Customer question:\n{user_prompt}"
            )

        response = client.chat.completions.create(
            model=config.OPENAI_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": full_user_prompt},
            ],
            temperature=0.3,
        )
        return response.choices[0].message.content.strip()
    except Exception as exc:  # network issues, bad key, quota, etc.
        # Fail gracefully instead of crashing the whole request.
        fallback = _fallback_generate(system_prompt, user_prompt, context)
        return f"{fallback}\n\n(Note: live LLM call failed: {exc})"
