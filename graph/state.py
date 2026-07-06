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

    current_stage: str
    profile_report: dict[str, Any]
    decision_report: dict[str, Any]
    cleaning_report: dict[str, Any]
    analytics_report: dict[str, Any]
    visualization_report: dict[str, Any]
    insight_report: dict[str, Any]

    profiling_rounds: int
    errors: list[str]
    status: str
    llm_fallback_used: bool
