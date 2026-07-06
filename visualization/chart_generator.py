from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px


def generate_chart(df: pd.DataFrame, chart: dict[str, Any], output_dir: Path, index: int) -> dict[str, Any] | None:
    chart_type = chart.get("chart_type")
    x = chart.get("x")
    y = chart.get("y")
    columns = chart.get("columns", [])
    fig = None

    if chart_type == "missing_value_chart":
        missing = df.isna().mean().mul(100).sort_values(ascending=False)
        plot_df = missing[missing > 0].reset_index()
        if plot_df.empty:
            return None
        plot_df.columns = ["column", "missing_pct"]
        fig = px.bar(plot_df, x="column", y="missing_pct", title="Missing Values by Column")

    elif chart_type == "histogram" and x in df.columns:
        fig = px.histogram(df, x=x, title=f"Distribution of {x}")

    elif chart_type == "boxplot" and y in df.columns:
        fig = px.box(df, y=y, title=f"Boxplot of {y}")

    elif chart_type == "bar_chart" and x in df.columns and y in df.columns:
        grouped = df.groupby(x, dropna=False)[y].sum().sort_values(ascending=False).head(20).reset_index()
        fig = px.bar(grouped, x=x, y=y, title=f"{y} by {x}")

    elif chart_type == "line_chart" and x in df.columns and y in df.columns:
        temp = df[[x, y]].copy()
        temp[x] = pd.to_datetime(temp[x], errors="coerce")
        temp = temp.dropna()
        if temp.empty:
            return None
        trend = temp.set_index(x).resample("ME")[y].sum().reset_index()
        fig = px.line(trend, x=x, y=y, markers=True, title=f"{y} Trend by {x}")

    elif chart_type == "scatterplot" and x in df.columns and y in df.columns:
        fig = px.scatter(df, x=x, y=y, title=f"{x} vs {y}")

    elif chart_type == "heatmap":
        numeric = [column for column in columns if column in df.columns and pd.api.types.is_numeric_dtype(df[column])]
        if len(numeric) < 2:
            return None
        fig = px.imshow(df[numeric].corr(numeric_only=True), text_auto=True, title="Correlation Heatmap", aspect="auto")

    elif chart_type == "pie_chart" and x in df.columns:
        counts = df[x].astype(str).value_counts().head(8).reset_index()
        counts.columns = [x, "count"]
        fig = px.pie(counts, names=x, values="count", title=f"{x} Share")

    elif chart_type == "area_chart" and x in df.columns and y in df.columns:
        temp = df[[x, y]].copy()
        temp[x] = pd.to_datetime(temp[x], errors="coerce")
        temp = temp.dropna()
        if temp.empty:
            return None
        trend = temp.set_index(x).resample("ME")[y].sum().cumsum().reset_index()
        fig = px.area(trend, x=x, y=y, title=f"Cumulative {y} by {x}")

    if fig is None:
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    safe_name = chart_type.replace("_", "-")
    path = output_dir / f"{index:02d}_{safe_name}.html"
    fig.write_html(path)
    return {"chart_type": chart_type, "path": str(path), "reason": chart.get("reason", "")}
