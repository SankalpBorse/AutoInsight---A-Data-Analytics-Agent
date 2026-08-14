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

DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash-lite"
DEFAULT_OLLAMA_CLOUD_MODEL = "gpt-oss:120b"
DEFAULT_OLLAMA_LOCAL_MODEL = ""

MAX_PROFILE_COLUMNS_FOR_LLM = 40
DATA_HEAD_ROWS_FOR_LLM = 10
DEFAULT_TOP_N = 10
