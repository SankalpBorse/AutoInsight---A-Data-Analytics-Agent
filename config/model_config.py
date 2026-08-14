from config.settings import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GROQ_MODEL,
    DEFAULT_OLLAMA_CLOUD_MODEL,
    DEFAULT_OLLAMA_LOCAL_MODEL,
)


def default_model_for_provider(provider: str) -> str:
    if provider == "groq":
        return DEFAULT_GROQ_MODEL
    if provider == "gemini":
        return DEFAULT_GEMINI_MODEL
    if provider == "ollama_cloud":
        return DEFAULT_OLLAMA_CLOUD_MODEL
    return DEFAULT_OLLAMA_LOCAL_MODEL


# Groq's "compound" / "compound-mini" models are agentic tool-orchestration
# systems (they can transparently call web search / code execution) rather
# than plain chat-completion models. They do not reliably honor
# response_format={"type": "json_object"} and are known to return a bare
# "413 Request Entity Too Large" even for very small prompts once their
# internal tool round-trips kick in. AutoInsight needs strict, tool-free JSON
# out of every LLM call, so these models are not compatible with this
# pipeline regardless of how small the prompt is.
INCOMPATIBLE_GROQ_MODELS = {"groq/compound", "groq/compound-mini"}


def validate_model_choice(provider: str, model: str) -> None:
    """Raise a clear, actionable error for provider/model combinations that
    are known not to work with AutoInsight's strict-JSON decision prompts,
    instead of letting the request fail with an opaque API error."""
    if provider == "groq" and model in INCOMPATIBLE_GROQ_MODELS:
        raise ValueError(
            f"Model '{model}' is a Groq agentic/tool-use model and does not support "
            "the structured JSON output this pipeline requires (it can also return "
            "413 'Request Entity Too Large' on very small prompts). Use a plain chat "
            "completion model instead, e.g. 'llama-3.3-70b-versatile' or "
            "'openai/gpt-oss-120b'."
        )
