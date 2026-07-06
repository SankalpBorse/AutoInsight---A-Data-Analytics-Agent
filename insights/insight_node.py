from insights.insight_prompts import build_insight_prompt
from insights.report_builder import build_fallback_insights, save_report
from insights.insight_schema import InsightReport
from llm.provider import call_llm
from utils.json_utils import extract_json_object


def run_insight_node(state: dict) -> dict:
    logger = state["logger"]
    logger.section("INSIGHTS")

    try:
        prompt = build_insight_prompt(state)
        raw = call_llm(
            prompt,
            state.get("provider", "groq"),
            state.get("model"),
            logger=logger,
            caller="insights",
        )
        report = InsightReport.model_validate(extract_json_object(raw)).model_dump()
        logger.write("LLM insight report generated successfully.")
        used_fallback = False
    except Exception as exc:
        logger.write(f"LLM insight generation failed; using deterministic summary. Reason: {exc}")
        report = build_fallback_insights(state)
        used_fallback = True

    path = save_report(report)
    print_report(logger, report)
    logger.write(f"Report saved to: {path}")
    return {
        "insight_report": report,
        "status": "completed",
        "current_stage": "insights",
        "llm_fallback_used": bool(state.get("llm_fallback_used", False) or used_fallback),
    }


def print_report(logger, report: dict) -> None:
    for section in [
        "executive_summary",
        "key_findings",
        "data_quality_notes",
        "visualization_explanations",
        "ml_findings",
        "limitations",
        "recommended_next_questions",
    ]:
        logger.write("")
        logger.write(section.replace("_", " ").title())
        values = report.get(section, [])
        if not values:
            logger.write("- None")
        for value in values:
            logger.write(f"- {value}")
