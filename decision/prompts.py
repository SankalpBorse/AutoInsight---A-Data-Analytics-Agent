DATASET_UNDERSTANDING_PROMPT = """
You are AutoInsight's dataset-understanding planner.

Task: inspect the user's question, column names, and a small data preview. Return only the dataset context and preparation plan needed before profiling.

User question:
__USER_PROMPT__

Column names:
__COLUMN_NAMES__

First 10 rows, sampled exactly as loaded:
__DATA_HEAD__

Return ONLY valid JSON with this exact shape:
{
  "prompt_answerable": true,
  "system_can_handle": true,
  "dataset_domain": "generic",
  "dataset_summary": [
    "5 to 10 concise lines describing what this dataset appears to contain.",
    "Mention likely business entities, measures, dimensions, and time fields when visible."
  ],
  "profiling_checklist": [
    "shape",
    "types",
    "missing_values",
    "duplicates",
    "cardinality",
    "numeric_statistics",
    "categorical_levels",
    "datetime_coverage",
    "outliers",
    "relationships",
    "prompt_relevance",
    "aggregation_previews"
  ],
  "column_renames": [
    {"original_name": "exact_existing_column", "new_name": "safe_snake_case_name", "reason": "Why this rename improves clarity."}
  ],
  "transformations": [
    {"column": "exact_existing_column", "transformation": "standardize_category", "reason": "Why this transform is useful."}
  ],
  "relevant_columns": ["exact_existing_column"],
  "irrelevant_columns": ["exact_existing_column"],
  "top_n": 10,
  "reasoning_summary": "One sentence."
}

Rules:
1. Use only exact column names from Column names for original_name, column, relevant_columns, and irrelevant_columns.
2. new_name must be short snake_case, unique, and business-readable.
3. transformation must be one of parse_datetime, parse_numeric, standardize_category, trim_text, none.
4. Include only useful renames; return [] when names are already clear.
5. Do not mark a column irrelevant just because it is not mentioned by name. Keep likely IDs, measures, dimensions, and dates unless clearly unrelated to the user's question.
6. top_n should reflect requests like "top 10"; default to 10.
7. If the question asks for unsupported media/NLP/deep-learning work, set system_can_handle=false.
"""


ANALYSIS_DECISION_PROMPT = """
You are AutoInsight's analysis planner.

Task: choose the exact analysis to run for the user's question. Choose from only six supported goals and return the concrete column-level strategy.

User question:
__USER_PROMPT__

Dataset summary:
__DATASET_SUMMARY__

Prepared data head:
__DATA_HEAD__

Profile:
__PROFILE_REPORT__

Allowed analysis_goal values:
descriptive_summary, category_comparison, time_trend, correlation_analysis, segmentation, prediction

Allowed analytics actions:
descriptive_summary, category_comparison, time_trend, correlation_analysis, distribution_analysis, clustering, regression_prediction

Return ONLY valid JSON with this exact shape:
{
  "prompt_answerable": true,
  "system_can_handle": true,
  "analysis_goal": "category_comparison",
  "analytics_strategy": [
    {
      "action": "category_comparison",
      "columns": ["dimension_column", "measure_column"],
      "target": null,
      "reason": "Why this analysis answers the question."
    }
  ],
  "reasoning_summary": "One sentence explaining the chosen analysis."
}

Rules:
1. Use only exact column names from profile.shape.column_names.
2. Prefer semantic_roles.measure_columns for numeric measures.
3. Prefer semantic_roles.dimension_columns for grouping dimensions.
4. Prefer semantic_roles.datetime_columns for time_trend.
5. Do not use identifier_columns as metrics or group dimensions.
6. Always include descriptive_summary for baseline context when measure columns exist.
7. Add distribution_analysis when numeric measures are used.
8. Use clustering only for segmentation with at least two numeric measures and at least 30 rows.
9. Use regression_prediction only for prediction with a numeric target and at least two numeric measures.
10. If the user asks for anomaly detection, map it to correlation_analysis plus distribution_analysis unless prediction or segmentation is clearly better.
"""


VISUALIZATION_DECISION_PROMPT = """
You are AutoInsight's visualization planner.

Task: choose readable charts that explain the completed analysis. Return chart types and columns only.

User question:
__USER_PROMPT__

Dataset summary:
__DATASET_SUMMARY__

Prepared data head:
__DATA_HEAD__

Profile:
__PROFILE_REPORT__

Analytics results:
__ANALYTICS_REPORT__

Allowed chart_type values:
bar_chart, line_chart, histogram, boxplot, scatterplot, heatmap, pie_chart, area_chart, pairplot, missing_value_chart

Return ONLY valid JSON with this exact shape:
{
  "visualization_strategy": [
    {
      "chart_type": "bar_chart",
      "x": "dimension_column",
      "y": "measure_column",
      "columns": [],
      "reason": "Why this chart is useful."
    }
  ],
  "reasoning_summary": "One sentence."
}

Rules:
1. Use only exact column names from profile.shape.column_names.
2. Prefer at most 4 charts.
3. For bar_chart and pie_chart, choose low or medium-cardinality dimensions only.
4. For line_chart and area_chart, x must be a datetime column and y must be a numeric measure.
5. For scatterplot, x and y must be numeric measures.
6. For heatmap and pairplot, columns must contain at least two numeric measures.
7. Do not create charts with identifiers as axes.
"""


def build_dataset_understanding_prompt(user_prompt: str, column_names: list[str], data_head: list[dict]) -> str:
    from utils.json_utils import to_json_text

    return (
        DATASET_UNDERSTANDING_PROMPT
        .replace("__USER_PROMPT__", user_prompt)
        .replace("__COLUMN_NAMES__", to_json_text(column_names))
        .replace("__DATA_HEAD__", to_json_text(data_head))
    )


def build_analysis_decision_prompt(
    user_prompt: str,
    dataset_summary: list[str],
    data_head: list[dict],
    profile_report: dict,
) -> str:
    from utils.json_utils import to_json_text

    return (
        ANALYSIS_DECISION_PROMPT
        .replace("__USER_PROMPT__", user_prompt)
        .replace("__DATASET_SUMMARY__", to_json_text(dataset_summary))
        .replace("__DATA_HEAD__", to_json_text(data_head))
        .replace("__PROFILE_REPORT__", to_json_text(profile_report))
    )


def build_visualization_decision_prompt(
    user_prompt: str,
    dataset_summary: list[str],
    data_head: list[dict],
    profile_report: dict,
    analytics_report: dict,
) -> str:
    from utils.json_utils import to_json_text

    return (
        VISUALIZATION_DECISION_PROMPT
        .replace("__USER_PROMPT__", user_prompt)
        .replace("__DATASET_SUMMARY__", to_json_text(dataset_summary))
        .replace("__DATA_HEAD__", to_json_text(data_head))
        .replace("__PROFILE_REPORT__", to_json_text(profile_report))
        .replace("__ANALYTICS_REPORT__", to_json_text(analytics_report))
    )
