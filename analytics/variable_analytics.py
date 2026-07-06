from typing import Any

import pandas as pd


def run_variable_analytics(df: pd.DataFrame, strategy: list[dict]) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for item in strategy:
        action = item.get("action")
        columns = [column for column in item.get("columns", []) if column in df.columns]

        if action == "category_comparison" and len(columns) >= 2:
            category, metric = columns[0], columns[1]
            if pd.api.types.is_numeric_dtype(df[metric]):
                grouped = df.groupby(category, dropna=False)[metric].agg(["count", "sum", "mean"]).sort_values("sum", ascending=False).head(15).round(4)
                results[f"{metric}_by_{category}"] = grouped.reset_index().to_dict(orient="records")

        elif action == "time_trend" and len(columns) >= 2:
            date_col, metric = columns[0], columns[1]
            temp = df[[date_col, metric]].copy()
            temp[date_col] = pd.to_datetime(temp[date_col], errors="coerce")
            temp = temp.dropna()
            if not temp.empty and pd.api.types.is_numeric_dtype(temp[metric]):
                trend = temp.set_index(date_col).resample("ME")[metric].sum().round(4).reset_index()
                trend[date_col] = trend[date_col].astype(str)
                results[f"{metric}_monthly_trend"] = trend.to_dict(orient="records")

        elif action == "correlation_analysis" and len(columns) >= 2:
            numeric = [column for column in columns if pd.api.types.is_numeric_dtype(df[column])]
            if len(numeric) >= 2:
                results["selected_correlation_matrix"] = df[numeric].corr(numeric_only=True).round(4).to_dict()

    return results
