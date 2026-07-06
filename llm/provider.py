import os
from typing import TYPE_CHECKING

from google import genai
from groq import Groq
from ollama import Client as OllamaClient

from config.model_config import default_model_for_provider

if TYPE_CHECKING:
    from utils.logger import RunLogger


def call_llm(
    prompt: str,
    provider: str,
    model: str | None = None,
    logger: "RunLogger | None" = None,
    caller: str = "unknown",
) -> str:
    """Call the configured LLM provider.

    Args:
        prompt:   The full prompt string.
        provider: One of groq | gemini | ollama_cloud | ollama_local.
        model:    Optional model override; falls back to provider default.
        logger:   RunLogger instance for verbose tracing (optional).
        caller:   Human-readable label identifying which module is calling
                  (e.g. "decision", "insights") — shown in log headers.
    """
    model_name = model or default_model_for_provider(provider)
    provider = provider.lower()

    if logger:
        logger.llm_request(caller, provider, model_name, prompt)

    try:
        raw = _call(prompt, provider, model_name)
    except Exception as exc:
        if logger:
            logger.llm_error(caller, exc)
        raise

    if logger:
        logger.llm_response(caller, raw)

    return raw


def _call(prompt: str, provider: str, model_name: str) -> str:
    """Inner dispatch — no logging here, caller handles it."""
    if provider == "groq":
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY is not set.")
        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            response_format={"type": "json_object"},
        )
        return response.choices[0].message.content or "{}"

    if provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not set.")
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(model=model_name, contents=prompt)
        return response.text

    if provider == "ollama_cloud":
        api_key = os.getenv("OLLAMA_API_KEY")
        if not api_key:
            raise ValueError("OLLAMA_API_KEY is not set.")
        client = OllamaClient(
            host="https://ollama.com",
            headers={"Authorization": f"Bearer {api_key}"},
        )
        response = client.chat(model=model_name, messages=[{"role": "user", "content": prompt}])
        return response["message"]["content"]

    if provider in {"ollama", "ollama_local"}:
        client = OllamaClient(host="http://localhost:11434")
        response = client.chat(model=model_name, messages=[{"role": "user", "content": prompt}])
        return response["message"]["content"]

    raise ValueError(f"Unsupported provider: {provider}")
