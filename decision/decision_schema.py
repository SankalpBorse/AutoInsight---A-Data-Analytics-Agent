from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


NextNode = Literal["profiling", "cleaning", "analytics", "visualization", "insights", "stop"]


class CleaningAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal[
        "drop_duplicates",
        "handle_missing_values",
        "convert_data_types",
        "handle_outliers",
        "standardize_categories",
        "drop_useless_columns",
        "create_datetime_features",
    ]
    columns: list[str] = Field(default_factory=list)
    method: str = "auto"
    reason: str


class AnalyticsAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal[
        "descriptive_summary",
        "category_comparison",
        "time_trend",
        "correlation_analysis",
        "distribution_analysis",
        "anomaly_detection",
        "clustering",
        "regression_prediction",
    ]
    columns: list[str] = Field(default_factory=list)
    target: str | None = None
    reason: str


class VisualizationAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chart_type: Literal[
        "bar_chart",
        "line_chart",
        "histogram",
        "boxplot",
        "scatterplot",
        "heatmap",
        "pie_chart",
        "area_chart",
        "pairplot",
        "missing_value_chart",
    ]
    x: str | None = None
    y: str | None = None
    columns: list[str] = Field(default_factory=list)
    reason: str


class DecisionReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt_answerable: bool
    system_can_handle: bool
    dataset_domain: str
    analysis_goal: str
    next_node: NextNode
    needs_more_profiling: bool = False
    cleaning_strategy: list[CleaningAction] = Field(default_factory=list)
    analytics_strategy: list[AnalyticsAction] = Field(default_factory=list)
    visualization_strategy: list[VisualizationAction] = Field(default_factory=list)
    reasoning_summary: str
