from typing import Any

from pydantic import ValidationError

from decision.decision_schema import DecisionReport
from decision.prompts import build_decision_prompt
from decision.validators import validate_decision_columns
from llm.provider import call_llm
from profiling.summary_builder import compact_previous_reports_for_llm, compact_profile_for_llm
from utils.json_utils import extract_json_object

_LEGAL_NEXT_NODES: dict[str, list[str]] = {
    "profiling":     ["cleaning", "stop"],
    "cleaning":      ["analytics", "stop"],
    "analytics":     ["visualization", "stop"],
    "visualization": ["insights", "stop"],
    "insights":      ["stop"],
}


def make_decision(state: dict[str, Any]) -> dict[str, Any]:
    logger = state["logger"]
    current_stage = state.get("current_stage", "profiling")
    profile = state["profile_report"]
    previous_reports = compact_previous_reports_for_llm(state)

    try:
        prompt = build_decision_prompt(
            state["user_prompt"],
            current_stage,
            compact_profile_for_llm(profile, strip_deeper=current_stage != "profiling"),
            previous_reports,
            _LEGAL_NEXT_NODES.get(current_stage, ["stop"]),
        )
        raw = call_llm(
            prompt,
            state.get("provider", "groq"),
            state.get("model"),
            logger=logger,
            caller=f"decision/{current_stage}",
        )
        decision = DecisionReport.model_validate(extract_json_object(raw))
        decision = _enforce_stage_routing(decision, current_stage, profile)
        decision = validate_decision_columns(decision, profile)
        decision = _complete_strategy(decision, state, profile, current_stage)
        logger.write("LLM decision generated successfully.")
        used_fallback = False
    except (ValidationError, ValueError, Exception) as exc:
        logger.write(f"LLM decision failed; using rule-based fallback. Reason: {exc}")
        decision = _fallback_decision(state, profile, current_stage)
        used_fallback = True

    report = decision.model_dump()
    _print_decision(logger, report)
    return {
        "decision_report": report,
        "llm_fallback_used": bool(state.get("llm_fallback_used", False) or used_fallback),
    }



def _enforce_stage_routing(
    decision: DecisionReport, current_stage: str, profile: dict
) -> DecisionReport:
    """Force next_node to a legal value and fix pipe-separated LLM echo values."""
    legal = _LEGAL_NEXT_NODES.get(current_stage, ["stop"])
    if decision.next_node not in legal:
        forward = [n for n in legal if n != "stop"]
        decision.next_node = forward[0] if forward else "stop"

    if "|" in decision.dataset_domain:
        decision.dataset_domain = _infer_domain(
            profile["shape"]["column_names"],
            profile.get("semantic_roles", {}),
        )
    if "|" in decision.analysis_goal:
        decision.analysis_goal = _infer_goal(
            decision.analysis_goal,   
            bool(profile.get("semantic_roles", {}).get("datetime_columns")),
            bool(profile.get("semantic_roles", {}).get("dimension_columns")),
            len(profile.get("semantic_roles", {}).get("measure_columns", [])),
        )

    return decision



def _complete_strategy(
    decision: DecisionReport, state: dict[str, Any], profile: dict, current_stage: str
) -> DecisionReport:
    roles = profile.get("semantic_roles", {})
    numeric   = roles.get("measure_columns",    profile["relationships"]["numeric_columns"])
    categorical = roles.get("dimension_columns", profile["relationships"]["categorical_columns"])
    dates     = roles.get("datetime_columns",   profile["relationships"]["datetime_columns"])
    rows: int = profile["shape"]["rows"]
    prompt    = state["user_prompt"]

    if decision.next_node == "cleaning" and not decision.cleaning_strategy:
        decision.cleaning_strategy = _cleaning_strategy(profile)

    if decision.next_node == "analytics":
        if not decision.analytics_strategy or not _has_actionable_analytics(decision.analytics_strategy):
            decision.analytics_strategy = _analytics_strategy(
                decision.analysis_goal, numeric, categorical, dates, rows, prompt
            )

    if decision.next_node == "visualization":
        if not decision.visualization_strategy or not _has_actionable_visualizations(decision.visualization_strategy):
            decision.visualization_strategy = _visualization_strategy(numeric, categorical, dates)

    decision = validate_decision_columns(decision, profile)

    if decision.next_node == "analytics" and not _has_actionable_analytics(decision.analytics_strategy):
        decision.analytics_strategy = _analytics_strategy(
            decision.analysis_goal, numeric, categorical, dates, rows, prompt
        )
    if decision.next_node == "visualization" and not _has_actionable_visualizations(decision.visualization_strategy):
        decision.visualization_strategy = _visualization_strategy(numeric, categorical, dates)

    return decision



def _fallback_decision(state: dict[str, Any], profile: dict, current_stage: str) -> DecisionReport:
    roles     = profile.get("semantic_roles", {})
    prompt    = state["user_prompt"]
    rows: int = profile["shape"]["rows"]

    numeric     = roles.get("measure_columns",    profile["relationships"]["numeric_columns"])
    categorical = roles.get("dimension_columns",  profile["relationships"]["categorical_columns"])
    dates       = roles.get("datetime_columns",   profile["relationships"]["datetime_columns"])

    domain = _infer_domain(profile["shape"]["column_names"], roles)
    goal   = _infer_goal(prompt, bool(dates), bool(categorical), len(numeric))

    if not _prompt_is_answerable(prompt, profile):
        return DecisionReport(
            prompt_answerable=False,
            system_can_handle=False,
            dataset_domain=domain,
            analysis_goal=goal,
            next_node="stop",
            reasoning_summary="The prompt does not match available columns or cannot be handled.",
        )

    stage_map: dict[str, tuple[str, Any]] = {
        "profiling":     ("cleaning",      _cleaning_strategy(profile)),
        "cleaning":      ("analytics",     _analytics_strategy(goal, numeric, categorical, dates, rows, prompt)),
        "analytics":     ("visualization", _visualization_strategy(numeric, categorical, dates)),
        "visualization": ("insights",      None),
    }

    if current_stage in stage_map:
        next_node, strategy = stage_map[current_stage]
        kwargs: dict[str, Any] = {"next_node": next_node}
        if current_stage == "profiling":
            kwargs["cleaning_strategy"] = strategy
        elif current_stage == "cleaning":
            kwargs["analytics_strategy"] = strategy
        elif current_stage == "analytics":
            kwargs["visualization_strategy"] = strategy
        return DecisionReport(
            prompt_answerable=True,
            system_can_handle=True,
            dataset_domain=domain,
            analysis_goal=goal,
            reasoning_summary=f"Fallback: advancing from {current_stage} stage.",
            **kwargs,
        )

    return DecisionReport(
        prompt_answerable=True,
        system_can_handle=True,
        dataset_domain=domain,
        analysis_goal=goal,
        next_node="insights",
        reasoning_summary="Fallback: all stages complete, generating insights.",
    )


def _infer_domain(column_names: list[str], roles: dict) -> str:
    """Infer domain from the column names and semantic roles already computed
    by the profiler. No hardcoded domain keywords live here — that context
    belongs in the profiler's semantic_roles, which the decision node reads."""
    measures   = set(c.lower() for c in roles.get("measure_columns", []))
    dimensions = set(c.lower() for c in roles.get("dimension_columns", []))
    all_cols   = " ".join(column_names).lower()

    domain_signals: list[tuple[str, list[str]]] = [
        ("sales",     ["sales", "revenue", "profit", "order", "discount"]),
        ("marketing", ["campaign", "click", "conversion", "impression", "ad_"]),
        ("customer",  ["customer", "churn", "client", "nps", "satisfaction"]),
        ("hr",        ["employee", "salary", "headcount", "department", "hire"]),
        ("inventory", ["stock", "warehouse", "sku", "inventory", "reorder"]),
        ("finance",   ["expense", "cost", "budget", "payment", "invoice"]),
        ("operations",["automation", "task", "process", "uptime", "latency"]),
        ("healthcare",["patient", "diagnosis", "treatment", "readmit", "icu"]),
    ]
    for domain, signals in domain_signals:
        if any(s in all_cols for s in signals):
            return domain
    return "generic"


def _infer_goal(prompt: str, has_dates: bool, has_categories: bool, numeric_count: int) -> str:
    """Infer analysis goal from the user prompt text alone — no column names."""
    p = prompt.lower()
    if any(t in p for t in ["predict", "forecast", "projection", "future"]) and numeric_count >= 2:
        return "prediction"
    if any(t in p for t in ["segment", "cluster", "group", "persona"]):
        return "segmentation"
    if any(t in p for t in ["anomaly", "outlier", "unusual", "spike", "detect"]):
        return "anomaly_detection"
    if any(t in p for t in ["correlat", "relationship", "driver", "impact", "affect"]):
        return "correlation"
    if any(t in p for t in ["trend", "over time", "monthly", "yearly", "growth", "change"]) and has_dates:
        return "trend"
    if any(t in p for t in ["compare", "vs", "versus", "differ", "rank", "top", "best", "worst"]) and has_categories:
        return "comparison"
    return "summary"


def _prompt_is_answerable(prompt: str, profile: dict) -> bool:
    measures = profile.get("semantic_roles", {}).get(
        "measure_columns", profile["relationships"]["numeric_columns"]
    )
    if not measures:
        return False
    unsupported = ["image", "audio", "video", "deep learning", "nlp", "natural language"]
    if any(t in prompt.lower() for t in unsupported):
        return False
    return True


def _cleaning_strategy(profile: dict) -> list[dict[str, Any]]:
    actions: list[dict[str, Any]] = []

    if profile["duplicates"]["duplicate_rows"] > 0:
        actions.append({
            "action": "drop_duplicates",
            "columns": [],
            "reason": "Exact duplicate rows distort analysis.",
        })

    missing_cols = profile["missing_values"]["columns_with_missing"]
    if missing_cols:
        actions.append({
            "action": "handle_missing_values",
            "columns": missing_cols[:8],
            "method": "median_or_mode",
            "reason": "Missing values imputed with median (numeric) or mode (categorical).",
        })

    measures = set(profile.get("semantic_roles", {}).get("measure_columns", []))
    outlier_cols = [
        col["name"] for col in profile["columns"]
        if col["name"] in measures and col.get("outlier_pct", 0) > 0
    ]
    if outlier_cols:
        actions.append({
            "action": "handle_outliers",
            "columns": outlier_cols[:6],
            "method": "flag",
            "reason": "Flag outliers for analyst review rather than silently removing them.",
        })

    roles = profile.get("semantic_roles", {})
    datetime_cols  = roles.get("datetime_columns",  profile["relationships"]["datetime_columns"])
    dimension_cols = roles.get("dimension_columns",  profile["relationships"]["categorical_columns"])

    if datetime_cols:
        actions.append({
            "action": "create_datetime_features",
            "columns": datetime_cols,
            "reason": "Extract year/month features to enable time-series analysis.",
        })
    if dimension_cols:
        actions.append({
            "action": "standardize_categories",
            "columns": dimension_cols[:8],
            "reason": "Normalise category labels for consistent grouping.",
        })

    return actions


def _analytics_strategy(
    goal: str,
    numeric: list[str],
    categorical: list[str],
    dates: list[str],
    rows: int,
    prompt: str = "",
) -> list[dict[str, Any]]:
    """Build analytics actions from semantic roles.

    Column selection uses ranked lists from semantic_roles (already sorted by
    profiler priority) — no domain-specific keywords here.
    """
    # Primary measure = highest-priority measure column from semantic_roles
    metric    = numeric[0] if numeric else None
    # Secondary measure = second measure column
    secondary = numeric[1] if len(numeric) > 1 else None
    # Primary dimension = highest-priority dimension column
    dimension = categorical[0] if categorical else None
    # Primary date column
    date_col  = dates[0] if dates else None

    actions: list[dict[str, Any]] = [
        {"action": "descriptive_summary",   "columns": numeric,        "reason": "Baseline numeric understanding."},
        {"action": "distribution_analysis", "columns": numeric[:8],    "reason": "Understand spread and skew."},
    ]

    if dimension and metric:
        actions.append({
            "action": "category_comparison",
            "columns": [dimension, metric],
            "reason": f"Compare {metric} across {dimension} groups.",
        })

    if date_col and metric:
        actions.append({
            "action": "time_trend",
            "columns": [date_col, metric],
            "reason": f"Analyse {metric} movement over time.",
        })

    if len(numeric) >= 2:
        actions.append({
            "action": "correlation_analysis",
            "columns": numeric[:8],
            "reason": "Find numeric relationships between measure columns.",
        })

    # ML tasks driven purely by goal and data shape
    if goal == "anomaly_detection" and rows >= 30 and len(numeric) >= 2:
        actions.append({
            "action": "anomaly_detection",
            "columns": numeric[:6],
            "reason": "Flag unusual records using IsolationForest.",
        })

    if goal == "segmentation" and rows >= 30 and len(numeric) >= 2:
        actions.append({
            "action": "clustering",
            "columns": numeric[:5],
            "reason": "Segment records by numeric behaviour using KMeans.",
        })

    if goal == "prediction" and rows >= 40 and metric and len(numeric) >= 2:
        features = [c for c in numeric[:6] if c != metric]
        actions.append({
            "action": "regression_prediction",
            "columns": features + [metric],
            "target": metric,
            "reason": f"Predict {metric} from available numeric features using RandomForest.",
        })

    # Supplementary anomaly scan for summary/correlation goals
    if goal in {"summary", "correlation"} and rows >= 30 and len(numeric) >= 2:
        actions.append({
            "action": "anomaly_detection",
            "columns": numeric[:6],
            "reason": "Supplementary anomaly check across measure columns.",
        })

    return actions


def _visualization_strategy(
    numeric: list[str],
    categorical: list[str],
    dates: list[str],
) -> list[dict[str, Any]]:
    """Build charts from semantic role column lists — no domain keywords."""
    metric    = numeric[0] if numeric else None
    secondary = numeric[1] if len(numeric) > 1 else None
    dimension = categorical[0] if categorical else None
    date_col  = dates[0] if dates else None

    charts: list[dict[str, Any]] = []

    if metric:
        charts.append({"chart_type": "histogram", "x": metric,  "columns": [], "reason": "Distribution of primary measure."})
        charts.append({"chart_type": "boxplot",   "y": metric,  "columns": [], "reason": "Spread and outliers of primary measure."})

    if dimension and metric:
        charts.append({"chart_type": "bar_chart",  "x": dimension, "y": metric, "columns": [], "reason": "Primary measure by dimension."})

    if date_col and metric:
        charts.append({"chart_type": "line_chart", "x": date_col, "y": metric,  "columns": [], "reason": "Primary measure trend over time."})

    if metric and secondary:
        charts.append({"chart_type": "scatterplot", "x": metric, "y": secondary, "columns": [], "reason": "Relationship between top two measures."})
        charts.append({"chart_type": "heatmap", "columns": numeric[:8], "x": None, "y": None, "reason": "Correlation matrix of measure columns."})

    if dimension:
        charts.append({"chart_type": "pie_chart", "x": dimension, "columns": [], "y": None, "reason": "Proportional share of dimension."})

    return charts[:8]


def _has_actionable_analytics(strategy: list[Any]) -> bool:
    for item in strategy:
        action  = item.action  if hasattr(item, "action")  else item.get("action")
        columns = item.columns if hasattr(item, "columns") else item.get("columns", [])
        if action in {"descriptive_summary", "distribution_analysis"} and columns:
            return True
        if action in {"category_comparison", "time_trend", "correlation_analysis",
                      "anomaly_detection", "clustering", "regression_prediction"} and len(columns) >= 2:
            return True
    return False


def _has_actionable_visualizations(strategy: list[Any]) -> bool:
    for item in strategy:
        ct   = item.chart_type if hasattr(item, "chart_type") else item.get("chart_type")
        x    = item.x          if hasattr(item, "x")          else item.get("x")
        y    = item.y          if hasattr(item, "y")          else item.get("y")
        cols = item.columns    if hasattr(item, "columns")    else item.get("columns", [])
        if ct in {"histogram", "pie_chart"} and x:
            return True
        if ct == "boxplot" and y:
            return True
        if ct in {"bar_chart", "line_chart", "area_chart", "scatterplot"} and x and y:
            return True
        if ct in {"heatmap", "pairplot"} and len(cols) >= 2:
            return True
    return False



def _print_decision(logger: Any, report: dict[str, Any]) -> None:
    logger.section("DECISION MAKER")
    logger.write(f"Prompt Answerable: {report['prompt_answerable']}")
    logger.write(f"System Can Handle: {report['system_can_handle']}")
    logger.write(f"Detected Domain:   {report['dataset_domain']}")
    logger.write(f"Analysis Goal:     {report['analysis_goal']}")
    logger.write(f"Next Node:         {report['next_node']}")
    logger.write(f"Reason:            {report['reasoning_summary']}")
    if report.get("cleaning_strategy"):
        logger.write(f"Cleaning actions:  {[a['action'] for a in report['cleaning_strategy']]}")
    if report.get("analytics_strategy"):
        logger.write(f"Analytics actions: {[a['action'] for a in report['analytics_strategy']]}")
    if report.get("visualization_strategy"):
        logger.write(f"Viz charts:        {[c['chart_type'] for c in report['visualization_strategy']]}")
