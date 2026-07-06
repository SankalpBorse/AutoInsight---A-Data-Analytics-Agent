import argparse
import os
from pathlib import Path

from config.model_config import default_model_for_provider
from config.settings import CHART_DIR, DEFAULT_PROVIDER, REPORT_DIR
from graph.workflow import run_workflow
from utils.logger import RunLogger, ensure_output_dirs


def load_env_file() -> None:
    env_path = Path(".env")
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AutoInsight terminal analytics pipeline")
    parser.add_argument("--file", required=True, help="Path to CSV, Excel, or JSON dataset. Max 25 MB.")
    parser.add_argument("--prompt", required=True, help="Business analysis question or objective.")
    parser.add_argument("--provider", default=DEFAULT_PROVIDER, choices=["groq", "gemini", "ollama_cloud", "ollama_local"], help="LLM provider.")
    parser.add_argument("--model", default="", help="Optional model name. Leave blank for provider default.")
    return parser.parse_args()


def main() -> None:
    load_env_file()
    args = parse_args()
    ensure_output_dirs([CHART_DIR, REPORT_DIR])

    logger = RunLogger()
    model = args.model or default_model_for_provider(args.provider)

    logger.section("AUTOINSIGHT RUN STARTED")
    logger.write(f"Dataset: {args.file}")
    logger.write(f"Prompt: {args.prompt}")
    logger.write(f"Provider: {args.provider}")
    logger.write(f"Model: {model}")

    try:
        final_state = run_workflow(args.file, args.prompt, args.provider, model, logger)
        logger.section("RUN FINISHED")
        status = final_state.get("status", "completed")
        if status == "completed" and final_state.get("llm_fallback_used"):
            status = "completed_with_llm_fallback"
        logger.write(f"Status: {status}")
        logger.write(f"Run log saved to: {logger.path}")
    except Exception as exc:
        logger.section("RUN FAILED")
        logger.write(str(exc))
        logger.write(f"Run log saved to: {logger.path}")
        raise


if __name__ == "__main__":
    main()
