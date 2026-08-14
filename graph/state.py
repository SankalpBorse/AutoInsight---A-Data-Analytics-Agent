from typing import Any, TypedDict

import pandas as pd

from utils.logger import RunLogger


class AutoInsightState(TypedDict, total=False):
    file_path: str
    file_type: str
    user_prompt: str
    provider: str
    model: str
    logger: RunLogger

    raw_dataframe: pd.DataFrame
    cleaned_dataframe: pd.DataFrame
    analysis_dataframe: pd.DataFrame

    current_stage: str
    dataset_hash: str
    dataset_cache: dict[str, Any]
    dataset_context: dict[str, Any]
    profile_report: dict[str, Any]
    analysis_decision: dict[str, Any]
    visualization_decision: dict[str, Any]
    decision_report: dict[str, Any]
    cleaning_report: dict[str, Any]
    analytics_report: dict[str, Any]
    visualization_report: dict[str, Any]
    insight_report: dict[str, Any]

    profiling_rounds: int
    errors: list[str]
    status: str
    llm_fallback_used: bool

    # Optional per-session output overrides (used by the FastAPI backend so
    # concurrent sessions never collide on outputs/charts or outputs/reports).
    chart_dir: Any
    report_dir: Any
    html_report_path: str
