from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


NextNode = Literal["profiling", "cleaning", "analytics", "visualization", "insights", "stop"]

AnalysisGoal = Literal[
    "descriptive_summary",
    "category_comparison",
    "time_trend",
    "correlation_analysis",
    "segmentation",
    "prediction",
]


class ColumnRename(BaseModel):
    model_config = ConfigDict(extra="ignore")

    original_name: str
    new_name: str
    reason: str


class ColumnTransformation(BaseModel):
    model_config = ConfigDict(extra="ignore")

    column: str
    transformation: Literal[
        "parse_datetime",
        "parse_numeric",
        "standardize_category",
        "trim_text",
        "none",
    ]
    reason: str


class DatasetUnderstanding(BaseModel):
    model_config = ConfigDict(extra="ignore")

    prompt_answerable: bool = True
    system_can_handle: bool = True
    dataset_domain: str = "generic"
    dataset_summary: list[str] = Field(default_factory=list)
    profiling_checklist: list[str] = Field(default_factory=list)
    column_renames: list[ColumnRename] = Field(default_factory=list)
    transformations: list[ColumnTransformation] = Field(default_factory=list)
    relevant_columns: list[str] = Field(default_factory=list)
    irrelevant_columns: list[str] = Field(default_factory=list)
    top_n: int = 10
    reasoning_summary: str = "Dataset understanding generated."


class CleaningAction(BaseModel):
    model_config = ConfigDict(extra="ignore")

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
    model_config = ConfigDict(extra="ignore")

    action: Literal[
        "descriptive_summary",
        "category_comparison",
        "time_trend",
        "correlation_analysis",
        "distribution_analysis",
        "clustering",
        "regression_prediction",
    ]
    columns: list[str] = Field(default_factory=list)
    target: str | None = None
    reason: str


class VisualizationAction(BaseModel):
    model_config = ConfigDict(extra="ignore")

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
    model_config = ConfigDict(extra="ignore")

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

    @field_validator("cleaning_strategy", mode="before")
    @classmethod
    def normalize_cleaning_strategy(cls, value):
        if not isinstance(value, list):
            return []
        normalized = []
        for item in value:
            if isinstance(item, str):
                normalized.append({"action": item, "columns": [], "method": "auto", "reason": "LLM returned action name only."})
            else:
                normalized.append(item)
        return normalized


class AnalysisDecision(BaseModel):
    model_config = ConfigDict(extra="ignore")

    prompt_answerable: bool = True
    system_can_handle: bool = True
    analysis_goal: AnalysisGoal
    analytics_strategy: list[AnalyticsAction] = Field(default_factory=list)
    reasoning_summary: str


class VisualizationDecision(BaseModel):
    model_config = ConfigDict(extra="ignore")

    visualization_strategy: list[VisualizationAction] = Field(default_factory=list)
    reasoning_summary: str
