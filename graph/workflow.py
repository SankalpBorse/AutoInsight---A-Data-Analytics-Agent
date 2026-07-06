from pathlib import Path

from langgraph.graph import END, START, StateGraph

from analytics.analytics_node import run_analytics_node
from cleaning.cleaning_node import run_cleaning_node
from decision.decision_node import make_decision
from graph.routing import route_after_decision
from graph.state import AutoInsightState
from ingestion.loader import load_dataset
from ingestion.validators import validate_dataset_path
from insights.insight_node import run_insight_node
from profiling.profiler import profile_dataframe
from visualization.visualization_node import run_visualization_node


def build_workflow():
    graph = StateGraph(AutoInsightState)

    graph.add_node("ingestion", ingestion_node)
    graph.add_node("profiling", profiling_node)
    graph.add_node("decision", decision_node)
    graph.add_node("cleaning", run_cleaning_node)
    graph.add_node("analytics", run_analytics_node)
    graph.add_node("visualization", run_visualization_node)
    graph.add_node("insights", run_insight_node)
    graph.add_node("stop", stop_node)

    graph.add_edge(START, "ingestion")
    graph.add_edge("ingestion", "profiling")
    graph.add_edge("profiling", "decision")

    graph.add_conditional_edges(
        "decision",
        route_after_decision,
        {
            "cleaning": "cleaning",
            "analytics": "analytics",
            "visualization": "visualization",
            "insights": "insights",
            "stop": "stop",
        },
    )
    graph.add_edge("cleaning", "decision")
    graph.add_edge("analytics", "decision")
    graph.add_edge("visualization", "decision")
    graph.add_edge("insights", END)
    graph.add_edge("stop", END)

    return graph.compile()


def ingestion_node(state: AutoInsightState) -> dict:
    logger = state["logger"]
    logger.section("INGESTION")
    path = validate_dataset_path(state["file_path"])
    df = load_dataset(path)
    size_mb = path.stat().st_size / (1024 * 1024)
    logger.write(f"File: {path}")
    logger.write(f"Type: {path.suffix.lower()}")
    logger.write(f"Size: {size_mb:.2f} MB")
    logger.write(f"Rows: {len(df)}")
    logger.write(f"Columns: {len(df.columns)}")
    logger.write("Status: Success")
    return {
        "file_path": str(path),
        "file_type": path.suffix.lower(),
        "raw_dataframe": df,
        "current_stage": "ingestion",
        "profiling_rounds": 0,
    }


def profiling_node(state: AutoInsightState) -> dict:
    logger = state["logger"]
    logger.section("PROFILING")
    df = state.get("cleaned_dataframe", state["raw_dataframe"])
    profile = profile_dataframe(df, state["user_prompt"])

    steps = [
        "Shape profiling",
        "Column type detection",
        "Missing value profiling",
        "Duplicate profiling",
        "Cardinality profiling",
        "Numeric statistical profiling",
        "Categorical profiling",
        "Datetime profiling",
        "Outlier profiling",
        "Relationship profiling",
        "Prompt relevance profiling",
        "Aggregation previews (deeper profile)",
    ]
    for index, step in enumerate(steps, start=1):
        logger.write(f"Step {index}/12: {step} completed")
    logger.write(f"Quality Score: {profile['quality']['score']}/100")
    for issue in profile["quality"]["issues"]:
        logger.write(f"- {issue}")

    return {"profile_report": profile, "current_stage": "profiling", "profiling_rounds": 1}


def decision_node(state: AutoInsightState) -> dict:
    result = make_decision(state)
    return {**result, "current_stage": state.get("current_stage", "decision")}


def stop_node(state: AutoInsightState) -> dict:
    logger = state["logger"]
    decision = state.get("decision_report", {})
    logger.section("STOPPED")
    logger.write("AutoInsight stopped before completing the pipeline.")
    logger.write(f"Reason: {decision.get('reasoning_summary', 'No reason available.')}")
    logger.write(f"Prompt Answerable: {decision.get('prompt_answerable')}")
    logger.write(f"System Can Handle: {decision.get('system_can_handle')}")
    return {"status": "stopped"}


def run_workflow(file_path: str, prompt: str, provider: str, model: str | None, logger) -> AutoInsightState:
    workflow = build_workflow()
    initial_state: AutoInsightState = {
        "file_path": str(Path(file_path)),
        "user_prompt": prompt,
        "provider": provider,
        "model": model or "",
        "logger": logger,
        "errors": [],
        "status": "running",
        "llm_fallback_used": False,
    }
    return workflow.invoke(initial_state)
