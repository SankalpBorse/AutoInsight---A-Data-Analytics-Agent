from typing import Any

import numpy as np
import pandas as pd


def run_fixed_analytics(df: pd.DataFrame, profile: dict[str, Any], user_prompt: str) -> dict[str, Any]:
    roles = profile.get("semantic_roles", {})
    numeric_cols = [c for c in roles.get("measure_columns", []) if c in df.columns]
    categorical_cols = [c for c in roles.get("dimension_columns", []) if c in df.columns]
    if not numeric_cols:
        numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    if not categorical_cols:
        categorical_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    report: dict[str, Any] = {
        "dataset_summary": {
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "missing_cells": int(df.isna().sum().sum()),
            "duplicate_rows": int(df.duplicated().sum()),
        },
        "numeric_summary": {},
        "categorical_summary": {},
        "categorical_aggregates": {},
        "distribution_analysis": {},
        "correlation_analysis": {},
        "prompt_focused_columns": prompt_focused_columns(user_prompt, list(df.columns)),
    }

    if numeric_cols:
        report["numeric_summary"] = (
            df[numeric_cols].describe().round(4).replace({np.nan: None}).to_dict()
        )
        report["distribution_analysis"] = {
            col: {
                "skewness": safe_float(df[col].skew()),
                "kurtosis": safe_float(df[col].kurtosis()),
            }
            for col in numeric_cols[:10]
        }

    if categorical_cols:
        for col in categorical_cols[:10]:
            counts = df[col].astype(str).value_counts().head(8)
            report["categorical_summary"][col] = {str(k): int(v) for k, v in counts.items()}
        for dim in categorical_cols[:5]:
            for metric in numeric_cols[:3]:
                key = f"{metric}_by_{dim}"
                try:
                    grouped = (
                        df.groupby(dim, dropna=False)[metric]
                        .agg(["count", "sum", "mean"])
                        .sort_values("sum", ascending=False)
                        .head(10)
                        .round(4)
                        .reset_index()
                    )
                    grouped.columns = [dim, "count", "sum", "mean"]
                    report["categorical_aggregates"][key] = grouped.to_dict(orient="records")
                except Exception:
                    pass

    if len(numeric_cols) >= 2:
        report["correlation_analysis"] = (
            df[numeric_cols[:10]].corr(numeric_only=True).round(4).replace({np.nan: None}).to_dict()
        )

    return report


def prompt_focused_columns(prompt: str, columns: list[str]) -> list[str]:
    terms = set(prompt.lower().replace("_", " ").split())
    return [c for c in columns if any(t in c.lower().replace("_", " ") for t in terms)][:10]


def safe_float(value: Any) -> float | None:
    if pd.isna(value):
        return None
    return round(float(value), 4)
