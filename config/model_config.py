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
