from typing import Any


def calculate_quality_score(profile: dict[str, Any]) -> dict[str, Any]:
    rows = max(profile["shape"]["rows"], 1)
    cols = max(profile["shape"]["columns"], 1)

    missing_avg = sum(col["missing_pct"] for col in profile["columns"]) / cols
    duplicate_pct = profile["duplicates"]["duplicate_pct"]
    type_issues = len([col for col in profile["columns"] if col["type"] == "unknown"])
    outlier_columns = len([col for col in profile["columns"] if col.get("outlier_pct", 0) > 10])

    score = 100
    score -= min(35, missing_avg * 0.7)
    score -= min(20, duplicate_pct)
    score -= min(15, type_issues * 3)
    score -= min(15, outlier_columns * 3)
    score -= 5 if rows < 50 else 0

    issues = []
    if missing_avg > 10:
        issues.append("Dataset has notable missing values.")
    if duplicate_pct > 1:
        issues.append("Dataset contains duplicate rows.")
    if type_issues:
        issues.append("Some columns have unknown data types.")
    if outlier_columns:
        issues.append("Some numeric columns contain many potential outliers.")
    if rows < 50:
        issues.append("Dataset is small, so statistical conclusions may be weak.")

    return {"score": int(max(0, min(100, round(score)))), "issues": issues}
