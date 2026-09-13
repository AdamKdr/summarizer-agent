"""
Thin client for a locally self-hosted LLM served via Ollama.

Ollama exposes a REST API on localhost:11434 once you've run:
    ollama pull llama3.1:8b
    ollama serve   (usually already running as a service after install)

No API key, no external network call — everything happens on your machine.
"""

import os
import requests

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.1:8b")

# Generous timeout: local inference on CPU can be slow for long prompts.
REQUEST_TIMEOUT_SECONDS = 300


class LLMError(RuntimeError):
    pass


def chat(prompt: str, system: str | None = None, temperature: float = 0.3) -> str:
    """
    Send a single-turn prompt to the locally hosted model and return the text response.
    """
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    try:
        resp = requests.post(
            f"{OLLAMA_HOST}/api/chat",
            json={
                "model": OLLAMA_MODEL,
                "messages": messages,
                "stream": False,
                "options": {"temperature": temperature},
            },
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        resp.raise_for_status()
    except requests.exceptions.ConnectionError as e:
        raise LLMError(
            f"Could not reach Ollama at {OLLAMA_HOST}. "
            "Is Ollama running? Try `ollama serve` in a terminal."
        ) from e
    except requests.exceptions.Timeout as e:
        raise LLMError("The local model timed out generating a response.") from e
    except requests.exceptions.HTTPError as e:
        raise LLMError(f"Ollama returned an error: {e}") from e

    data = resp.json()
    content = data.get("message", {}).get("content", "").strip()
    if not content:
        raise LLMError("Ollama returned an empty response.")
    return content
