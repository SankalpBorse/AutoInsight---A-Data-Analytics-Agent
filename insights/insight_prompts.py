INSIGHT_PROMPT = """
You are AutoInsight's insight writer.

Answer the user's business question using ONLY the data provided below.
Do not invent numbers. Use exact figures from the analytics. Be specific.

User prompt:
__USER_PROMPT__

Dataset profile (compact):
__PROFILE_REPORT__

Dataset summary:
__DATASET_SUMMARY__

Prepared data head:
__DATA_HEAD__

Cleaning summary:
__CLEANING_REPORT__

Analytics results:
__ANALYTICS_REPORT__

Charts generated:
__VISUALIZATION_REPORT__

──────────────────────────────────────────
RESPONSE FORMAT — return ONLY valid JSON, no markdown fences
──────────────────────────────────────────

{
  "executive_summary": [
    "One or two sentences directly answering the user prompt with specific numbers."
  ],
  "key_findings": [
    "Finding with exact numbers (e.g. 'X grew 23% from Y to Z', 'A accounts for 47% of total').",
    "Finding 2.",
    "Finding 3."
  ],
  "data_quality_notes": [
    "Any data quality issues that affect the findings."
  ],
  "visualization_explanations": [
    "What each chart shows and what to look for."
  ],
  "ml_findings": [
    "Any ML results (anomaly counts, cluster sizes, R² scores)."
  ],
  "limitations": [
    "What this analysis cannot tell you and why."
  ],
  "recommended_next_questions": [
    "Follow-up question 1.",
    "Follow-up question 2.",
    "Follow-up question 3."
  ]
}

──────────────────────────────────────────
RULES
──────────────────────────────────────────
1. All lists must contain at least one item.
2. categorical_aggregates contains count, sum, and mean per dimension×metric pair.
   - Use SUM when the metric is additive (e.g. total sales, total cost, total quantity).
   - Use MEAN when the metric is a rate or score (e.g. satisfaction score, conversion rate, error rate).
   - Use COUNT only for frequency statements ("most common category").
   - Never rank categories by count when the question is about a numeric metric total.
3. Use real numbers with context (units, time periods, row counts where relevant).
4. If ml_results is empty, write ["No ML tasks were run for this analysis."].
5. Keep each bullet to 1–2 sentences.
6. The dataset domain and metric types are determined by semantic_roles in the profile —
   do not assume sales/revenue/finance unless the profile confirms it.
"""


def build_insight_prompt(state: dict) -> str:
    from profiling.summary_builder import compact_analytics_for_llm, compact_profile_for_llm
    from utils.json_utils import to_json_text

    top_n = state.get("dataset_context", {}).get("top_n", 10)
    compact_profile = compact_profile_for_llm(state["profile_report"], strip_deeper=True)
    compact_analytics = compact_analytics_for_llm(state.get("analytics_report", {}), top_n=top_n)

    cleaning = state.get("cleaning_report", {})
    compact_cleaning = {
        "rows_after_cleaning": cleaning.get("rows"),
        "columns_after_cleaning": cleaning.get("columns"),
        "fixed_actions": [
            item.get("action") if isinstance(item, dict) else item
            for item in cleaning.get("fixed", [])
        ],
        "variable_actions": [
            item.get("action") if isinstance(item, dict) else item
            for item in cleaning.get("variable", [])
        ],
    }

    charts = state.get("visualization_report", {}).get("charts", [])
    compact_viz = [
        {k: v for k, v in chart.items() if k in {"chart_type", "x", "y", "columns"}}
        for chart in charts
    ]

    return (
        INSIGHT_PROMPT
        .replace("__USER_PROMPT__", state["user_prompt"])
        .replace("__PROFILE_REPORT__", to_json_text(compact_profile))
        .replace("__DATASET_SUMMARY__", to_json_text(state.get("dataset_context", {}).get("dataset_summary", [])))
        .replace("__DATA_HEAD__", to_json_text(_data_head_for_prompt(state)))
        .replace("__CLEANING_REPORT__", to_json_text(compact_cleaning))
        .replace("__ANALYTICS_REPORT__", to_json_text(compact_analytics))
        .replace("__VISUALIZATION_REPORT__", to_json_text(compact_viz))
    )


def _data_head_for_prompt(state: dict) -> list[dict]:
    df = state.get("analysis_dataframe")
    if df is None:
        df = state.get("cleaned_dataframe")
    if df is None:
        return []
    from config.settings import DATA_HEAD_ROWS_FOR_LLM

    preview = df.head(DATA_HEAD_ROWS_FOR_LLM).copy()
    for column in preview.columns:
        if str(preview[column].dtype).startswith("datetime"):
            preview[column] = preview[column].astype(str)
    return preview.where(preview.notna(), None).to_dict(orient="records")
