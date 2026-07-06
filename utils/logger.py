from datetime import datetime
from pathlib import Path

from config.settings import LOG_DIR


class RunLogger:
    def __init__(self) -> None:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y_%m_%d_%H%M%S")
        self.path = LOG_DIR / f"run_{stamp}.log"

    def section(self, title: str) -> None:
        self.write("")
        self.write("=" * 60)
        self.write(title)
        self.write("=" * 60)

    def write(self, message: str) -> None:
        timestamp = datetime.now().strftime("%H:%M:%S")
        line = f"[{timestamp}] {message}"
        print(line)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def llm_request(self, caller: str, provider: str, model: str, prompt: str) -> None:
        """Log the full prompt being sent to the LLM."""
        self.write("")
        self.write("-" * 60)
        self.write(f"LLM REQUEST  |  caller={caller}  provider={provider}  model={model}")
        self.write("-" * 60)
        # Write multi-line prompt without per-line timestamps to keep it readable
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(f"[PROMPT START — {caller}]\n")
            handle.write(prompt)
            handle.write("\n[PROMPT END]\n")
        # Also print to console (truncated to 2000 chars so terminal stays usable)
        preview = prompt if len(prompt) <= 2000 else prompt[:2000] + f"\n... [truncated, full prompt in log — {len(prompt)} chars total]"
        for line in preview.splitlines():
            print(f"  PROMPT | {line}")

    def llm_response(self, caller: str, raw: str) -> None:
        """Log the raw LLM response."""
        self.write("")
        self.write(f"LLM RESPONSE  |  caller={caller}  ({len(raw)} chars)")
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(f"[RESPONSE START — {caller}]\n")
            handle.write(raw)
            handle.write("\n[RESPONSE END]\n")
        preview = raw if len(raw) <= 1000 else raw[:1000] + f"\n... [truncated — {len(raw)} chars total]"
        for line in preview.splitlines():
            print(f"  REPLY  | {line}")
        self.write("-" * 60)

    def llm_error(self, caller: str, exc: Exception) -> None:
        """Log an LLM call failure."""
        self.write(f"LLM ERROR  |  caller={caller}  reason={exc}")


def ensure_output_dirs(paths: list[Path]) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)
