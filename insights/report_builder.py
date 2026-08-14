from pathlib import Path
from typing import Any
from html import escape

from config.settings import REPORT_DIR
from utils.json_utils import to_json_text


def build_fallback_insights(state: dict) -> dict[str, Any]:
    profile = state["profile_report"]
    analytics = state.get("analytics_report", {})
    charts = state.get("visualization_report", {}).get("charts", [])
    ml = analytics.get("ml", {})
    fixed = analytics.get("fixed", {})
    variable = analytics.get("variable", {})

    key_findings = []
    for name, rows in variable.items():
        if name.endswith("_trend") and rows:
            first = rows[0]
            last = rows[-1]
            metric = name.replace("_monthly_trend", "")
            values = [value for row in rows for key, value in row.items() if key != list(row.keys())[0] and isinstance(value, (int, float))]
            if values:
                peak = max(values)
                key_findings.append(f"{metric} trend was computed across {len(rows)} periods; peak observed value was {round(float(peak), 2)}.")
            if first and last:
                key_findings.append(f"{metric} trend starts at {first} and ends at {last}.")
        elif "_by_" in name and rows:
            metric, dimension = name.split("_by_", 1)
            top = rows[0]
            key_findings.append(f"Top {dimension} by {metric} is {top.get(dimension)} with total {metric} of {round(float(top.get('sum', 0)), 2)}.")

    correlations = fixed.get("correlation_analysis", {})
    strongest = strongest_correlation(correlations)
    if strongest:
        key_findings.append(f"Strongest measured correlation is between {strongest[0]} and {strongest[1]} at {strongest[2]}.")

    if not key_findings:
        focused = fixed.get("prompt_focused_columns", [])
        key_findings = [f"Prompt-relevant columns identified: {', '.join(focused)}."] if focused else ["Core summaries and charts were generated from available business columns."]

    return {
        "executive_summary": [
            f"The dataset has {profile['shape']['rows']} rows and {profile['shape']['columns']} columns.",
            f"Data quality score is {profile['quality']['score']}/100.",
        ],
        "key_findings": key_findings,
        "data_quality_notes": profile["quality"]["issues"],
        "visualization_explanations": [f"{chart['chart_type']} saved at {chart['path']}" for chart in charts],
        "ml_findings": [f"{name}: {details}" for name, details in ml.items()],
        "limitations": ["Insights are based on a simple autonomous pipeline and should be reviewed before business use."],
        "recommended_next_questions": [
            "Which segment contributes most to the main metric?",
            "Are there time-based changes worth investigating further?",
            "Which columns explain unusual records?",
        ],
    }


def save_report(report: dict[str, Any], report_dir: Path | None = None) -> Path:
    report_dir = report_dir or REPORT_DIR
    report_dir.mkdir(parents=True, exist_ok=True)
    path = report_dir / "latest_report.json"
    path.write_text(to_json_text(report), encoding="utf-8")
    return path


def save_html_report(report: dict[str, Any], state: dict[str, Any], report_dir: Path | None = None) -> Path:
    report_dir = report_dir or REPORT_DIR
    report_dir.mkdir(parents=True, exist_ok=True)
    path = report_dir / "latest_report.html"
    charts = state.get("visualization_report", {}).get("charts", [])
    sections = [
        ("Executive Summary", report.get("executive_summary", [])),
        ("Key Findings", report.get("key_findings", [])),
        ("Data Quality Notes", report.get("data_quality_notes", [])),
        ("Visualization Explanations", report.get("visualization_explanations", [])),
        ("ML Findings", report.get("ml_findings", [])),
        ("Limitations", report.get("limitations", [])),
        ("Recommended Next Questions", report.get("recommended_next_questions", [])),
    ]
    chart_links = "\n".join(
        f'<li><a href="{escape(chart.get("path", ""))}">{escape(chart.get("chart_type", "chart"))}</a></li>'
        for chart in charts
    ) or "<li>No charts generated.</li>"
    section_html = "\n".join(
        f"<section><h2>{escape(title)}</h2><ul>{''.join(f'<li>{escape(str(item))}</li>' for item in values or ['None'])}</ul></section>"
        for title, values in sections
    )
    summary = state.get("dataset_context", {}).get("dataset_summary", [])
    summary_html = "".join(f"<li>{escape(str(item))}</li>" for item in summary)
    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>AutoInsight Report</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 0; background: #f7f7f8; color: #1f2933; }}
    main {{ max-width: 980px; margin: 0 auto; padding: 32px 20px 48px; background: #fff; }}
    h1 {{ font-size: 30px; margin: 0 0 8px; }}
    h2 {{ font-size: 18px; margin: 28px 0 8px; border-bottom: 1px solid #dde2e8; padding-bottom: 6px; }}
    ul {{ padding-left: 22px; line-height: 1.55; }}
    .meta {{ color: #52606d; margin-bottom: 24px; }}
    .prompt {{ background: #eef2f7; padding: 12px 14px; border-radius: 6px; }}
    a {{ color: #1d4ed8; }}
  </style>
</head>
<body>
<main>
  <h1>AutoInsight Report</h1>
  <p class="meta">Rows: {escape(str(state.get("profile_report", {}).get("shape", {}).get("rows", "")))} | Columns: {escape(str(state.get("profile_report", {}).get("shape", {}).get("columns", "")))}</p>
  <p class="prompt"><strong>Question:</strong> {escape(state.get("user_prompt", ""))}</p>
  <section><h2>Dataset Summary</h2><ul>{summary_html or '<li>No dataset summary available.</li>'}</ul></section>
  {section_html}
  <section><h2>Interactive Charts</h2><ul>{chart_links}</ul></section>
</main>
</body>
</html>"""
    path.write_text(html, encoding="utf-8")
    return path


def strongest_correlation(correlation_matrix: dict[str, Any]) -> tuple[str, str, float] | None:
    best: tuple[str, str, float] | None = None
    for left, values in correlation_matrix.items():
        if not isinstance(values, dict):
            continue
        for right, value in values.items():
            if left == right or value is None:
                continue
            try:
                score = abs(float(value))
            except (TypeError, ValueError):
                continue
            if best is None or score > abs(best[2]):
                best = (left, right, round(float(value), 4))
    return best
