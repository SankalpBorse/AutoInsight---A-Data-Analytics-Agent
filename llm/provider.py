import os
import time
from typing import TYPE_CHECKING

from google import genai
from groq import Groq
from ollama import Client as OllamaClient

from config.model_config import default_model_for_provider, validate_model_choice
from config.settings import LLM_MAX_COMPLETION_TOKENS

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

    try:
        validate_model_choice(provider, model_name)
        if logger:
            logger.llm_request(caller, provider, model_name, prompt)
        raw = _call_with_retry(prompt, provider, model_name, logger=logger, caller=caller)
    except Exception as exc:
        if logger:
            logger.llm_error(caller, exc)
        raise

    if logger:
        logger.llm_response(caller, raw)

    return raw


# Free-tier providers (Groq in particular: 30 RPM on most chat models) can
# transiently 429 under concurrent web-session load even though the request
# itself is fine. Retry a small, bounded number of times with backoff before
# giving up and letting the caller fall back to the deterministic path.
_RATE_LIMIT_MAX_RETRIES = 2
_RATE_LIMIT_BASE_DELAY_SECONDS = 5.0


def _is_rate_limit_error(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    text = str(exc).lower()
    return status == 429 or "429" in text or "rate limit" in text or "too many requests" in text


def _call_with_retry(prompt: str, provider: str, model_name: str, logger: "RunLogger | None", caller: str) -> str:
    attempt = 0
    while True:
        try:
            return _call(prompt, provider, model_name)
        except Exception as exc:
            if not _is_rate_limit_error(exc) or attempt >= _RATE_LIMIT_MAX_RETRIES:
                raise
            delay = _RATE_LIMIT_BASE_DELAY_SECONDS * (2**attempt)
            if logger:
                logger.write(
                    f"[{caller}] Hit a transient rate limit, retrying in {delay:.0f}s "
                    f"(attempt {attempt + 1}/{_RATE_LIMIT_MAX_RETRIES})..."
                )
            time.sleep(delay)
            attempt += 1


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
            max_completion_tokens=LLM_MAX_COMPLETION_TOKENS,
        )
        return response.choices[0].message.content or "{}"

    if provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not set.")
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=genai.types.GenerateContentConfig(max_output_tokens=LLM_MAX_COMPLETION_TOKENS),
        )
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
