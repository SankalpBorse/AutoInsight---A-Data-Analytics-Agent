from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from langgraph.graph import END, START, StateGraph

from analytics.analytics_node import run_analytics_node
from cleaning.cleaning_node import run_cleaning_node
from config.settings import CACHE_DIR
from decision.decision_node import make_analysis_decision, make_dataset_understanding, make_visualization_decision
from graph.state import AutoInsightState
from ingestion.loader import load_dataset, normalize_column_name
from ingestion.validators import validate_dataset_path
from insights.insight_node import run_insight_node
from profiling.profiler import profile_dataframe
from utils.cache import (
    dataset_hash,
    load_dataset_cache,
    save_cleaned_dataframe,
    save_dataset_context,
    save_profile_report,
)
from visualization.visualization_node import run_visualization_node


def build_workflow():
    graph = StateGraph(AutoInsightState)

    graph.add_node("ingestion", ingestion_node)
    graph.add_node("dataset_understanding", dataset_understanding_node)
    graph.add_node("cleaning", cleaning_node)
    graph.add_node("profiling", profiling_node)
    graph.add_node("analysis_decision", analysis_decision_node)
    graph.add_node("analytics", run_analytics_node)
    graph.add_node("visualization_decision", visualization_decision_node)
    graph.add_node("visualization", run_visualization_node)
    graph.add_node("insights", run_insight_node)

    graph.add_edge(START, "ingestion")
    graph.add_edge("ingestion", "dataset_understanding")
    graph.add_edge("dataset_understanding", "cleaning")
    graph.add_edge("cleaning", "profiling")
    graph.add_edge("profiling", "analysis_decision")
    graph.add_edge("analysis_decision", "analytics")
    graph.add_edge("analytics", "visualization_decision")
    graph.add_edge("visualization_decision", "visualization")
    graph.add_edge("visualization", "insights")
    graph.add_edge("insights", END)

    return graph.compile()


def ingestion_node(state: AutoInsightState) -> dict:
    logger = state["logger"]
    logger.section("INGESTION")
    logger.progress("ingestion", "started", "Validating and loading dataset.")
    path = validate_dataset_path(state["file_path"])
    content_hash = dataset_hash(path)
    cache = load_dataset_cache(content_hash)
    df = load_dataset(path)
    size_mb = path.stat().st_size / (1024 * 1024)

    logger.write(f"File: {path}")
    logger.write(f"Type: {path.suffix.lower()}")
    logger.write(f"Size: {size_mb:.2f} MB")
    logger.write(f"Rows: {len(df)}")
    logger.write(f"Columns: {len(df.columns)}")
    logger.write(f"Dataset hash: {content_hash[:16]}")
    logger.write(f"Cache hit: {cache.get('cache_hit', False)}")
    logger.write("Status: Success")
    logger.progress(
        "ingestion",
        "completed",
        "Dataset loaded.",
        rows=len(df),
        columns=len(df.columns),
        cache_hit=cache.get("cache_hit", False),
    )
    return {
        "file_path": str(path),
        "file_type": path.suffix.lower(),
        "dataset_hash": content_hash,
        "dataset_cache": cache,
        "raw_dataframe": df,
        "current_stage": "ingestion",
        "profiling_rounds": 0,
    }


def dataset_understanding_node(state: AutoInsightState) -> dict:
    logger = state["logger"]
    logger.section("DATASET UNDERSTANDING")
    logger.progress("dataset_understanding", "started", "Selecting profiling checklist, rename map, and prompt-specific analysis columns.")
    result = make_dataset_understanding(state)
    save_dataset_context(state["dataset_hash"], result["dataset_context"])
    logger.progress(
        "dataset_understanding",
        "completed",
        "Dataset context is ready.",
        top_n=result["dataset_context"].get("top_n"),
        relevant_columns=result["dataset_context"].get("relevant_columns", []),
        irrelevant_columns=result["dataset_context"].get("irrelevant_columns", []),
    )
    return {**result, "current_stage": "dataset_understanding"}


def cleaning_node(state: AutoInsightState) -> dict:
    logger = state["logger"]
    logger.progress("cleaning", "started", "Applying standard cleaning and LLM-approved column standardization.")

    cached_df = state.get("dataset_cache", {}).get("cleaned_dataframe")
    if cached_df is not None:
        cleaned = cached_df
        rename_map = _safe_rename_map(state["raw_dataframe"].columns, state.get("dataset_context", {}).get("column_renames", []))
        _rewrite_context_columns(state.get("dataset_context", {}), rename_map)
        report = {
            "fixed": [{"action": "load_cleaned_dataframe_from_cache"}],
            "variable": [],
            "renames": rename_map,
            "excluded_from_analysis": [],
            "rows": len(cleaned),
            "columns": len(cleaned.columns),
            "cache_used": True,
        }
        analysis_df = _analysis_view(cleaned, state.get("dataset_context", {}))
        logger.write("Loaded cleaned dataframe from cache.")
    else:
        standardized = _apply_context_standardization(state["raw_dataframe"], state.get("dataset_context", {}))
        cleaning_result = run_cleaning_node(
            {
                **state,
                "raw_dataframe": standardized["dataframe"],
                "decision_report": {"cleaning_strategy": []},
            }
        )
        cleaned = cleaning_result["cleaned_dataframe"]
        save_cleaned_dataframe(state["dataset_hash"], cleaned)
        analysis_df = _analysis_view(cleaned, state.get("dataset_context", {}))
        save_dataset_context(state["dataset_hash"], state.get("dataset_context", {}))
        report = {
            **cleaning_result["cleaning_report"],
            "renames": standardized["renames"],
            "transformations": standardized["transformations"],
            "excluded_from_analysis": [c for c in state.get("dataset_context", {}).get("irrelevant_columns", []) if c in cleaned.columns],
            "analysis_columns": list(analysis_df.columns),
            "cache_used": False,
        }

    logger.progress(
        "cleaning",
        "completed",
        "Cleaning finished and prompt-specific analysis view created.",
        rows=len(cleaned),
        columns=len(cleaned.columns),
        analysis_columns=len(analysis_df.columns),
    )
    return {
        "cleaned_dataframe": cleaned,
        "analysis_dataframe": analysis_df,
        "cleaning_report": report,
        "current_stage": "cleaning",
    }


def profiling_node(state: AutoInsightState) -> dict:
    logger = state["logger"]
    logger.section("PROFILING")
    logger.progress("profiling", "started", "Profiling prompt-specific analysis columns.")
    cached_profile = state.get("dataset_cache", {}).get("profile_report")
    if cached_profile and set(cached_profile.get("shape", {}).get("column_names", [])) == set(state["analysis_dataframe"].columns):
        profile = cached_profile
        logger.write("Using cached profile for this analysis view.")
    else:
        profile = profile_dataframe(
            state["analysis_dataframe"],
            state["user_prompt"],
            profiling_strategy=state.get("dataset_context", {}).get("profiling_checklist", []),
            dataset_context=state.get("dataset_context", {}),
        )
        save_profile_report(state["dataset_hash"], profile)

    for index, step in enumerate(profile.get("profiling_steps_completed", []), start=1):
        logger.write(f"Step {index}: {step} completed")
    logger.write(f"Quality Score: {profile['quality']['score']}/100")
    for issue in profile["quality"]["issues"]:
        logger.write(f"- {issue}")
    logger.progress(
        "profiling",
        "completed",
        "Profile generated.",
        quality_score=profile["quality"]["score"],
        measure_columns=profile.get("semantic_roles", {}).get("measure_columns", []),
        dimension_columns=profile.get("semantic_roles", {}).get("dimension_columns", []),
    )

    return {"profile_report": profile, "current_stage": "profiling", "profiling_rounds": 1}


def analysis_decision_node(state: AutoInsightState) -> dict:
    logger = state["logger"]
    logger.section("ANALYSIS DECISION")
    logger.progress("analysis_decision", "started", "Choosing one of the six supported analysis goals and concrete columns.")
    result = make_analysis_decision(state)
    logger.progress(
        "analysis_decision",
        "completed",
        "Analysis strategy selected.",
        analysis_goal=result.get("analysis_decision", {}).get("analysis_goal"),
        actions=[a.get("action") for a in result.get("analysis_decision", {}).get("analytics_strategy", [])],
    )
    return result


def visualization_decision_node(state: AutoInsightState) -> dict:
    logger = state["logger"]
    logger.section("VISUALIZATION DECISION")
    logger.progress("visualization_decision", "started", "Choosing readable charts for the analysis results.")
    result = make_visualization_decision(state)
    logger.progress(
        "visualization_decision",
        "completed",
        "Visualization strategy selected.",
        charts=[a.get("chart_type") for a in result.get("visualization_decision", {}).get("visualization_strategy", [])],
    )
    return result


def _apply_context_standardization(df: pd.DataFrame, context: dict[str, Any]) -> dict[str, Any]:
    cleaned = df.copy()
    rename_map = _safe_rename_map(cleaned.columns, context.get("column_renames", []))
    if rename_map:
        cleaned = cleaned.rename(columns=rename_map)

    transformations = []
    reverse_renames = {old: new for old, new in rename_map.items()}
    for item in context.get("transformations", []):
        original = item.get("column")
        column = reverse_renames.get(original, original)
        if column not in cleaned.columns:
            continue
        action = item.get("transformation")
        if action == "parse_numeric":
            cleaned[column] = pd.to_numeric(cleaned[column].astype(str).str.replace(",", "", regex=False), errors="coerce")
        elif action == "parse_datetime":
            cleaned[column] = pd.to_datetime(cleaned[column], errors="coerce")
        elif action in {"standardize_category", "trim_text"} and cleaned[column].dtype == "object":
            cleaned[column] = cleaned[column].astype(str).str.strip()
        transformations.append({"column": column, "transformation": action, "reason": item.get("reason", "")})

    context["applied_renames"] = rename_map
    _rewrite_context_columns(context, rename_map)
    return {"dataframe": cleaned, "renames": rename_map, "transformations": transformations}


def _safe_rename_map(columns: pd.Index, requested: list[dict[str, Any]]) -> dict[str, str]:
    existing = set(columns)
    used = set(columns)
    rename_map: dict[str, str] = {}
    for item in requested:
        old = item.get("original_name")
        new = normalize_column_name(item.get("new_name", ""))
        if not old or old not in existing or not new or old == new:
            continue
        if new in used and new != old:
            continue
        rename_map[old] = new
        used.discard(old)
        used.add(new)
    return rename_map


def _rewrite_context_columns(context: dict[str, Any], rename_map: dict[str, str]) -> None:
    for key in ("relevant_columns", "irrelevant_columns"):
        context[key] = [rename_map.get(col, col) for col in context.get(key, [])]
    for item in context.get("transformations", []):
        if item.get("column") in rename_map:
            item["column"] = rename_map[item["column"]]


def _analysis_view(df: pd.DataFrame, context: dict[str, Any]) -> pd.DataFrame:
    exclude = [col for col in context.get("irrelevant_columns", []) if col in df.columns]
    if not exclude or len(exclude) >= len(df.columns) - 1:
        return df.copy()
    return df.drop(columns=exclude).copy()


def run_workflow(file_path: str, prompt: str, provider: str, model: str | None, logger) -> AutoInsightState:
    workflow = build_workflow()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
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
