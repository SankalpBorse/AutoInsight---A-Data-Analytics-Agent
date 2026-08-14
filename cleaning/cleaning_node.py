from cleaning.fixed_cleaners import apply_fixed_cleaning
from cleaning.variable_cleaners import apply_variable_cleaning


def run_cleaning_node(state: dict) -> dict:
    logger = state["logger"]
    logger.section("CLEANING")
    df = state["raw_dataframe"]
    decision = state.get("decision_report") or {"cleaning_strategy": []}

    fixed_df, fixed_report = apply_fixed_cleaning(df)
    variable_df, variable_report = apply_variable_cleaning(fixed_df, decision.get("cleaning_strategy", []))

    logger.write("Fixed cleaning applied:")
    for item in fixed_report:
        logger.write(f"- {item['action']}: {item}")
    logger.write("Variable cleaning selected:")
    for item in variable_report:
        logger.write(f"- {item['action']}: {item}")

    return {
        "cleaned_dataframe": variable_df,
        "cleaning_report": {"fixed": fixed_report, "variable": variable_report, "rows": len(variable_df), "columns": len(variable_df.columns)},
        "current_stage": "cleaning",
    }
