from typing import Any

from config.settings import MAX_PROFILE_COLUMNS_FOR_LLM


def compact_profile_for_llm(profile: dict[str, Any], strip_deeper: bool = False) -> dict[str, Any]:
    """Return a token-safe subset of the profile for LLM consumption.

    Args:
        profile:      Raw dict from profile_dataframe().
        strip_deeper: Exclude deeper_profile on all stages after the first
                      profiling decision — avoids resending it every call.
    """
    columns = []
    for col in profile["columns"][:MAX_PROFILE_COLUMNS_FOR_LLM]:
        compact_col: dict[str, Any] = {
            "name": col["name"],
            "type": col["type"],
            "missing_pct": col["missing_pct"],
            "unique_pct": col["unique_pct"],
        }
        for key in ["mean", "median", "min", "max", "outlier_pct", "top_values", "min_date", "max_date"]:
            if key in col:
                compact_col[key] = col[key]
        columns.append(compact_col)

    compact: dict[str, Any] = {
        "shape": profile["shape"],
        "quality": profile["quality"],
        "semantic_roles": profile.get("semantic_roles", {}),
        "columns": columns,
        "duplicates": profile["duplicates"],
        "missing_values": profile["missing_values"],
        "prompt_relevance": profile["prompt_relevance"],
        "top_correlations": profile["relationships"].get("top_correlations", []),
    }

    if not strip_deeper and "deeper_profile" in profile:
        compact["deeper_profile"] = profile["deeper_profile"]

    return compact


def compact_analytics_for_llm(analytics: dict[str, Any], top_n: int = 10) -> dict[str, Any]:
    fixed = analytics.get("fixed", {})
    variable = analytics.get("variable", {})
    ml = analytics.get("ml", {})
    top_n = max(1, min(int(top_n or 10), 50))

    compact: dict[str, Any] = {
        "dataset_summary": fixed.get("dataset_summary", {}),
    }

    # Core numeric stats
    numeric_summary = fixed.get("numeric_summary", {})
    compact["numeric_summary"] = {
        stat: vals
        for stat, vals in numeric_summary.items()
        if stat in {"count", "mean", "std", "min", "max", "50%"}
    }

    # Category entry counts - top values, max 6 dims (for frequency context)
    cat_summary = fixed.get("categorical_summary", {})
    compact["categorical_entry_counts"] = {
        col: dict(list(vals.items())[:top_n])
        for col, vals in list(cat_summary.items())[:6]
    }


    cat_agg = fixed.get("categorical_aggregates", {})
    compact["categorical_aggregates"] = {
        key: {
            "_note": "count=rows, sum=total of metric, mean=average of metric",
            f"top_{top_n}": rows[:top_n],
        }
        for key, rows in cat_agg.items()
    }

    # Distribution: skewness only
    dist = fixed.get("distribution_analysis", {})
    compact["distribution_skewness"] = {col: v.get("skewness") for col, v in dist.items()}

    # Top 6 correlation pairs
    corr_matrix = fixed.get("correlation_analysis", {})
    compact["top_correlations"] = _top_correlations(corr_matrix, n=6)

    compact["prompt_focused_columns"] = fixed.get("prompt_focused_columns", [])

    # Variable analytics: summaries only, no raw row arrays
    variable_compact: dict[str, Any] = {}
    for name, data in variable.items():
        if name.endswith("_monthly_trend") and isinstance(data, list) and data:
            values = [v for row in data for k, v in row.items() if isinstance(v, (int, float))]
            variable_compact[name] = {
                "periods": len(data),
                "first": data[0],
                "last": data[-1],
                "peak_value": round(max(values), 4) if values else None,
                "trough_value": round(min(values), 4) if values else None,
            }
        elif "_by_" in name and isinstance(data, list) and data:
            variable_compact[name] = {f"top_{top_n}": data[:top_n]}
        else:
            variable_compact[name] = data

    compact["variable_analytics"] = variable_compact
    compact["ml_results"] = ml

    return compact


def _top_correlations(matrix: dict[str, Any], n: int = 6) -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    seen: set[frozenset] = set()
    for col_a, row in matrix.items():
        if not isinstance(row, dict):
            continue
        for col_b, value in row.items():
            if col_a == col_b or value is None:
                continue
            key = frozenset([col_a, col_b])
            if key in seen:
                continue
            seen.add(key)
            try:
                pairs.append({"columns": [col_a, col_b], "correlation": round(float(value), 4)})
            except (TypeError, ValueError):
                continue
    pairs.sort(key=lambda p: abs(p["correlation"]), reverse=True)
    return pairs[:n]


def compact_previous_reports_for_llm(state: dict[str, Any]) -> dict[str, Any]:
    cleaning = state.get("cleaning_report", {})
    analytics = state.get("analytics_report", {})
    visualization = state.get("visualization_report", {})
    return {
        "cleaning_summary": {
            "rows": cleaning.get("rows"),
            "columns": cleaning.get("columns"),
            "fixed_actions": [
                item.get("action") if isinstance(item, dict) else item
                for item in cleaning.get("fixed", [])
            ],
            "variable_actions": [
                item.get("action") if isinstance(item, dict) else item
                for item in cleaning.get("variable", [])
            ],
        },
        "analytics_summary": {
            "fixed_sections": list(analytics.get("fixed", {}).keys()),
            "variable_sections": list(analytics.get("variable", {}).keys()),
            "ml_sections": list(analytics.get("ml", {}).keys()),
        },
        "visualization_summary": {
            "charts": [
                {"chart_type": c.get("chart_type"), "x": c.get("x"), "y": c.get("y")}
                for c in visualization.get("charts", [])
            ]
        },
    }
