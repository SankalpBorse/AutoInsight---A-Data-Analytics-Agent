import re
from difflib import SequenceMatcher
from typing import Any

import numpy as np
import pandas as pd

from profiling.quality_score import calculate_quality_score
from profiling.type_detector import detect_column_type


def profile_dataframe(
    df: pd.DataFrame,
    user_prompt: str,
    deeper: bool = False,
    profiling_strategy: list[str] | None = None,
    dataset_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    report: dict[str, Any] = {}
    dataset_context = dataset_context or {}
    profiling_strategy = profiling_strategy or [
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
        "aggregation_previews",
    ]
    report["profiling_strategy"] = profiling_strategy

    report["shape"] = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "memory_mb": round(float(df.memory_usage(deep=True).sum() / (1024 * 1024)), 3),
        "column_names": list(df.columns),
    }

    columns = []
    type_map = {}
    for column in df.columns:
        series = df[column]
        col_type = adjust_column_type(column, detect_column_type(series))
        type_map[column] = col_type
        missing_pct = round(float(series.isna().mean() * 100), 2)
        unique_count = int(series.nunique(dropna=True))
        unique_pct = round(float(unique_count / max(len(series), 1) * 100), 2)

        column_report: dict[str, Any] = {
            "name": column,
            "type": col_type,
            "pandas_dtype": str(series.dtype),
            "missing_count": int(series.isna().sum()),
            "missing_pct": missing_pct,
            "unique_count": unique_count,
            "unique_pct": unique_pct,
            "sample_values": series.dropna().astype(str).head(3).tolist(),
        }

        numeric = pd.to_numeric(series, errors="coerce")
        if col_type == "numeric" and numeric.notna().sum() > 0:
            q1 = numeric.quantile(0.25)
            q3 = numeric.quantile(0.75)
            iqr = q3 - q1
            outliers = ((numeric < q1 - 1.5 * iqr) | (numeric > q3 + 1.5 * iqr)) if iqr else numeric == np.inf
            column_report.update(
                {
                    "min": safe_float(numeric.min()),
                    "max": safe_float(numeric.max()),
                    "mean": safe_float(numeric.mean()),
                    "median": safe_float(numeric.median()),
                    "std": safe_float(numeric.std()),
                    "q1": safe_float(q1),
                    "q3": safe_float(q3),
                    "skewness": safe_float(numeric.skew()),
                    "zero_count": int((numeric == 0).sum()),
                    "negative_count": int((numeric < 0).sum()),
                    "outlier_pct": round(float(outliers.mean() * 100), 2),
                }
            )
        elif col_type in {"categorical", "boolean"}:
            values = series.astype(str).value_counts(dropna=True).head(5)
            column_report["top_values"] = {str(k): int(v) for k, v in values.items()}
            column_report["dominant_value_pct"] = round(float(values.iloc[0] / len(series) * 100), 2) if not values.empty else 0
        elif col_type == "datetime":
            parsed = pd.to_datetime(series, errors="coerce")
            column_report.update(
                {
                    "min_date": str(parsed.min()) if parsed.notna().any() else None,
                    "max_date": str(parsed.max()) if parsed.notna().any() else None,
                    "valid_date_pct": round(float(parsed.notna().mean() * 100), 2),
                }
            )

        columns.append(column_report)

    report["type_summary"] = count_types(type_map)
    report["columns"] = columns
    report["missing_values"] = {
        "columns_with_missing": [col["name"] for col in columns if col["missing_count"] > 0],
        "high_missing_columns": [col["name"] for col in columns if col["missing_pct"] > 30],
    }
    report["duplicates"] = {
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_pct": round(float(df.duplicated().mean() * 100), 2),
    }
    report["cardinality"] = {
        "low_cardinality_columns": [col["name"] for col in columns if col["unique_pct"] <= 10 and col["type"] == "categorical"],
        "high_cardinality_columns": [col["name"] for col in columns if col["unique_pct"] >= 90],
    }
    report["relationships"] = relationship_profile(df, columns)
    report["semantic_roles"] = semantic_roles(columns)
    report["prompt_relevance"] = prompt_relevance(user_prompt, columns, dataset_context)

    report["deeper_profile"] = deeper_profile(df, columns)

    report["need_more_insight_signal"] = {"needs_deeper_profile": False, "recommended_extra_checks": []}

    report["quality"] = calculate_quality_score(report)
    report["profiling_steps_completed"] = [step for step in profiling_strategy]
    return report


def safe_float(value: Any) -> float | None:
    if pd.isna(value):
        return None
    return round(float(value), 4)


def count_types(type_map: dict[str, str]) -> dict[str, int]:
    result: dict[str, int] = {}
    for value in type_map.values():
        result[value] = result.get(value, 0) + 1
    return result


def relationship_profile(df: pd.DataFrame, columns: list[dict[str, Any]]) -> dict[str, Any]:
    roles = semantic_roles(columns)
    numeric_cols = roles["measure_columns"]
    categorical_cols = roles["dimension_columns"]
    date_cols = [col["name"] for col in columns if col["type"] == "datetime"]
    correlations = []
    if len(numeric_cols) >= 2:
        corr = df[numeric_cols].corr(numeric_only=True).abs()
        for i, left in enumerate(numeric_cols):
            for right in numeric_cols[i + 1:]:
                value = corr.loc[left, right]
                if not pd.isna(value):
                    correlations.append({"columns": [left, right], "abs_correlation": round(float(value), 4)})
    correlations = sorted(correlations, key=lambda item: item["abs_correlation"], reverse=True)[:8]
    return {
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "datetime_columns": date_cols,
        "identifier_columns": roles["identifier_columns"],
        "top_correlations": correlations,
        "possible_measure_columns": numeric_cols[:10],
        "possible_dimension_columns": categorical_cols[:10],
        "possible_time_columns": date_cols[:5],
    }


def adjust_column_type(column: str, detected_type: str) -> str:
    name = column.lower()
    identifier_terms = ["id", "row", "postal", "zip", "code", "number", "no"]
    if name in {"row_id", "postal_code", "zip_code"}:
        return "id_like"
    if name.endswith("_id") or name.endswith("_code"):
        return "id_like"
    if any(term in name for term in ["customer_id", "product_id", "order_id"]):
        return "id_like"
    if detected_type == "numeric" and any(term in name for term in identifier_terms):
        return "id_like"
    return detected_type


def semantic_roles(columns: list[dict[str, Any]]) -> dict[str, list[str]]:
    measure_keywords = [
        "sales", "revenue", "profit", "amount", "price", "cost",
        "quantity", "discount", "margin", "total", "value",
    ]
    dimension_keywords = [
        "region", "category", "segment", "market", "country", "state",
        "city", "mode", "department", "channel", "product",
    ]
    identifier_columns = [col["name"] for col in columns if col["type"] == "id_like"]
    datetime_columns = [col["name"] for col in columns if col["type"] == "datetime"]
    numeric_candidates = [
        col["name"] for col in columns
        if col["type"] == "numeric"
        and col["name"] not in identifier_columns
        and col.get("unique_count", 0) > 2
    ]
    categorical_candidates = [
        col["name"] for col in columns
        if col["type"] in {"categorical", "boolean"} or (col["type"] == "numeric" and col.get("unique_count", 0) <= 12)
        and col["name"] not in identifier_columns
        and col["unique_pct"] <= 60
    ]
    measure_columns = sorted(numeric_candidates, key=lambda name: priority_rank(name, measure_keywords))
    dimension_columns = sorted(categorical_candidates, key=lambda name: priority_rank(name, dimension_keywords))
    text_columns = [col["name"] for col in columns if col["type"] == "text"]
    return {
        "measure_columns": measure_columns,
        "dimension_columns": dimension_columns,
        "datetime_columns": datetime_columns,
        "identifier_columns": identifier_columns,
        "text_columns": text_columns,
    }


def priority_rank(name: str, keywords: list[str]) -> tuple[int, str]:
    lowered = name.lower()
    for index, keyword in enumerate(keywords):
        if keyword in lowered:
            return index, lowered
    return len(keywords), lowered


def prompt_relevance(user_prompt: str, columns: list[dict[str, Any]], dataset_context: dict[str, Any] | None = None) -> dict[str, Any]:
    dataset_context = dataset_context or {}
    prompt_terms = _expand_terms(_tokens(user_prompt))
    matches = []
    business_terms = {
        "sales": ["sales", "revenue", "amount", "profit", "price"],
        "customer": ["customer", "client", "user"],
        "time": ["date", "month", "year", "time", "trend"],
        "region": ["region", "country", "state", "city"],
        "product": ["product", "category", "item", "sku"],
        "automation": ["automation", "automated", "ai", "task", "process"],
        "impact": ["impact", "affected", "effect", "driver", "influence"],
        "industry": ["industry", "industries", "sector"],
    }
    llm_relevant = [c for c in dataset_context.get("relevant_columns", [])]
    for col in columns:
        readable_terms = _tokens(col["name"])
        samples = _tokens(" ".join(col.get("sample_values", [])))
        score = len(prompt_terms & (readable_terms | samples))
        if col["name"] in llm_relevant:
            score += 3
        if not score:
            score = max(
                SequenceMatcher(None, term, col_term).ratio()
                for term in prompt_terms or {""}
                for col_term in readable_terms or {""}
            )
        if score and score >= 0.72:
            matches.append(col["name"])
        elif isinstance(score, int) and score > 0:
            matches.append(col["name"])
    inferred_topics = [topic for topic, words in business_terms.items() if any(word in user_prompt.lower() for word in words)]
    return {"matched_columns": matches[:12], "inferred_topics": inferred_topics}


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", str(text).lower().replace("_", " ")))


def _expand_terms(terms: set[str]) -> set[str]:
    groups = [
        {"affected", "impact", "effect", "influence", "driver", "change", "risk"},
        {"automation", "automated", "ai", "task", "tasks", "process"},
        {"industry", "industries", "sector"},
        {"sales", "revenue", "amount", "profit", "price"},
        {"customer", "client", "user"},
        {"date", "month", "year", "time", "trend"},
    ]
    expanded = set(terms)
    for group in groups:
        if terms & group:
            expanded |= group
    return expanded


def deeper_profile(df: pd.DataFrame, columns: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute quick aggregation previews in the first (and only) profiling pass."""
    relationships = relationship_profile(df, columns)
    result: dict[str, Any] = {}

    if relationships["datetime_columns"] and relationships["numeric_columns"]:
        date_col = relationships["datetime_columns"][0]
        metric = relationships["numeric_columns"][0]
        temp = df[[date_col, metric]].copy()
        temp[date_col] = pd.to_datetime(temp[date_col], errors="coerce")
        trend = temp.dropna().set_index(date_col).resample("ME")[metric].sum().head(12).round(4)
        result["monthly_preview"] = {str(k.date()): float(v) for k, v in trend.items()}

    if relationships["categorical_columns"] and relationships["numeric_columns"]:
        cat = relationships["categorical_columns"][0]
        metric = relationships["numeric_columns"][0]
        grouped = df.groupby(cat, dropna=False)[metric].sum().sort_values(ascending=False).head(10).round(4)
        result["top_category_preview"] = {str(k): float(v) for k, v in grouped.items()}

    return result
