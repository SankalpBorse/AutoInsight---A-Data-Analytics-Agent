from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
MAX_DATASET_MB = 25
MAX_DATASET_BYTES = MAX_DATASET_MB * 1024 * 1024

SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls", ".json"}

LOG_DIR = BASE_DIR / "logs"
CHART_DIR = BASE_DIR / "outputs" / "charts"
REPORT_DIR = BASE_DIR / "outputs" / "reports"
CACHE_DIR = BASE_DIR / "outputs" / "cache"

DEFAULT_PROVIDER = "groq"

DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash-lite"
DEFAULT_OLLAMA_CLOUD_MODEL = "gpt-oss:120b"
DEFAULT_OLLAMA_LOCAL_MODEL = ""

MAX_PROFILE_COLUMNS_FOR_LLM = 40
DATA_HEAD_ROWS_FOR_LLM = 6
DEFAULT_TOP_N = 10

# Groq's free tier enforces a strict tokens-per-minute (TPM) budget per model
# (as low as 6K-8K TPM on the free tier), and that budget is checked against
# prompt tokens + the REQUESTED max output tokens -- not just what's actually
# generated. Leaving max_completion_tokens unset lets the SDK default to a
# very large ceiling, which alone can exceed the TPM budget and return a
# bare "413 Request Entity Too Large" even for a tiny prompt. Every decision/
# insight response in this pipeline is compact structured JSON, so a modest
# explicit cap is always enough headroom while keeping requests well inside
# free-tier limits.
LLM_MAX_COMPLETION_TOKENS = 1536
