from config.settings import CHART_DIR
from utils.logger import ensure_output_dirs
from visualization.chart_generator import generate_chart


def run_visualization_node(state: dict) -> dict:
    logger = state["logger"]
    logger.section("VISUALIZATION")
    ensure_output_dirs([CHART_DIR])

    df = state["cleaned_dataframe"]
    strategy = state["decision_report"].get("visualization_strategy", [])
    charts = []
    for index, chart in enumerate(strategy, start=1):
        result = generate_chart(df, chart, CHART_DIR, index)
        if result:
            charts.append(result)
            logger.write(f"- {result['chart_type']} saved to {result['path']}")

    if not charts:
        logger.write("No charts were generated because selected chart requirements were not met.")

    return {
        "visualization_report": {"charts": charts, "chart_count": len(charts)},
        "current_stage": "visualization",
    }
