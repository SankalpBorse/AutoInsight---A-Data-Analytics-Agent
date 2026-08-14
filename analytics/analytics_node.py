from analytics.fixed_analytics import run_fixed_analytics
from analytics.ml_tasks import run_ml_tasks
from analytics.variable_analytics import run_variable_analytics


def run_analytics_node(state: dict) -> dict:
    logger = state["logger"]
    logger.section("ANALYTICS")
    logger.progress("analytics", "started", "Running fixed analytics, selected analysis actions, and supported ML tasks.")
    df = state.get("analysis_dataframe", state["cleaned_dataframe"])
    strategy = (state.get("decision_report") or {}).get("analytics_strategy", [])

    fixed = run_fixed_analytics(df, state["profile_report"], state["user_prompt"])
    variable = run_variable_analytics(df, strategy)
    ml = run_ml_tasks(df, strategy)

    logger.write("Fixed analytics completed:")
    for key in fixed:
        logger.write(f"- {key}")
    logger.write("Variable analytics completed:")
    for key in variable:
        logger.write(f"- {key}")
    logger.write("ML tasks completed:")
    for key in ml:
        logger.write(f"- {key}")
    logger.progress(
        "analytics",
        "completed",
        "Analytics completed.",
        fixed_sections=list(fixed.keys()),
        variable_sections=list(variable.keys()),
        ml_sections=list(ml.keys()),
    )

    return {
        "analytics_report": {"fixed": fixed, "variable": variable, "ml": ml},
        "current_stage": "analytics",
    }
