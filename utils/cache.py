from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from config.settings import CACHE_DIR
from utils.json_utils import to_json_text


def dataset_hash(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cache_dir_for(content_hash: str) -> Path:
    return CACHE_DIR / content_hash[:16]


def load_dataset_cache(content_hash: str) -> dict[str, Any]:
    root = cache_dir_for(content_hash)
    result: dict[str, Any] = {"cache_dir": str(root), "cache_hit": False}
    if not root.exists():
        return result

    context_path = root / "dataset_context.json"
    profile_path = root / "profile_report.json"
    clean_path = root / "cleaned_dataframe.pkl"

    if context_path.exists():
        result["dataset_context"] = json.loads(context_path.read_text(encoding="utf-8"))
    if profile_path.exists():
        result["profile_report"] = json.loads(profile_path.read_text(encoding="utf-8"))
    if clean_path.exists():
        result["cleaned_dataframe"] = pd.read_pickle(clean_path)

    result["cache_hit"] = any(key in result for key in ("dataset_context", "profile_report", "cleaned_dataframe"))
    return result


def save_dataset_context(content_hash: str, context: dict[str, Any]) -> Path:
    root = cache_dir_for(content_hash)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "dataset_context.json"
    path.write_text(to_json_text(context), encoding="utf-8")
    return path


def save_cleaned_dataframe(content_hash: str, df: pd.DataFrame) -> Path:
    root = cache_dir_for(content_hash)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "cleaned_dataframe.pkl"
    df.to_pickle(path)
    return path


def save_profile_report(content_hash: str, profile: dict[str, Any]) -> Path:
    root = cache_dir_for(content_hash)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "profile_report.json"
    path.write_text(to_json_text(profile), encoding="utf-8")
    return path
