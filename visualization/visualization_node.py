from config.settings import CHART_DIR
from utils.logger import ensure_output_dirs
from visualization.chart_generator import generate_chart


def run_visualization_node(state: dict) -> dict:
    logger = state["logger"]
    logger.section("VISUALIZATION")
    logger.progress("visualization", "started", "Validating chart readability and rendering Plotly HTML charts.")
    # A caller (e.g. the web backend) can supply a per-session chart directory
    # via state["chart_dir"] so concurrent sessions never overwrite each other's
    # charts. The CLI keeps using the shared CHART_DIR by default.
    chart_dir = state.get("chart_dir") or CHART_DIR
    ensure_output_dirs([chart_dir])

    df = state.get("analysis_dataframe", state["cleaned_dataframe"])
    strategy = (state.get("decision_report") or {}).get("visualization_strategy", [])
    charts = []
    skipped = []
    for index, chart in enumerate(strategy, start=1):
        valid, reason = validate_chart(df, chart)
        if not valid:
            skipped.append({"chart": chart, "reason": reason})
            logger.write(f"- Skipped {chart.get('chart_type')}: {reason}")
            continue
        result = generate_chart(df, chart, chart_dir, index)
        if result:
            charts.append(result)
            logger.write(f"- {result['chart_type']} saved to {result['path']}")
        else:
            skipped.append({"chart": chart, "reason": "Chart generator requirements were not met."})

    if not charts:
        logger.write("No charts were generated because selected chart requirements were not met.")
    logger.progress(
        "visualization",
        "completed",
        "Visualization rendering finished.",
        chart_count=len(charts),
        skipped_count=len(skipped),
    )

    return {
        "visualization_report": {"charts": charts, "chart_count": len(charts), "skipped": skipped},
        "current_stage": "visualization",
    }


def validate_chart(df, chart: dict) -> tuple[bool, str]:
    chart_type = chart.get("chart_type")
    x = chart.get("x")
    y = chart.get("y")
    columns = chart.get("columns", [])

    if chart_type in {"bar_chart", "pie_chart"}:
        if x not in df.columns:
            return False, "x column is missing."
        cardinality = int(df[x].nunique(dropna=True))
        if cardinality > 40:
            return False, f"{x} has {cardinality} unique values; grouped chart would be unreadable."
        if chart_type == "bar_chart" and y not in df.columns:
            return False, "y column is missing."

    if chart_type in {"line_chart", "area_chart"}:
        if x not in df.columns or y not in df.columns:
            return False, "time chart requires existing x and y columns."

    if chart_type == "scatterplot":
        if x not in df.columns or y not in df.columns:
            return False, "scatterplot requires existing x and y columns."

    if chart_type in {"heatmap", "pairplot"}:
        numeric = [column for column in columns if column in df.columns]
        if len(numeric) < 2:
            return False, "heatmap/pairplot requires at least two numeric columns."

    return True, "ok"
