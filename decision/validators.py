

from decision.decision_schema import AnalyticsAction, CleaningAction, DecisionReport, VisualizationAction


def validate_decision_columns(decision: DecisionReport, profile_report: dict) -> DecisionReport:
    """Strip invalid column references from every strategy in the decision.

    Args:
        decision: Pydantic DecisionReport object (attributes, not dict keys).
        profile_report: Raw dict returned by profile_dataframe(). Always a dict.
    """
    allowed: set[str] = set(profile_report["shape"]["column_names"])
    roles: dict = profile_report.get("semantic_roles", {})
    identifiers: set[str] = set(roles.get("identifier_columns", []))
    measures: set[str] = set(roles.get("measure_columns", []))
    dimensions: set[str] = set(roles.get("dimension_columns", []))
    datetimes: set[str] = set(roles.get("datetime_columns", []))

    _derived = set()
    for col in list(datetimes):
        for suffix in ("_year", "_month", "_day", "_quarter", "_dayofweek"):
            _derived.add(col + suffix)
    datetimes = datetimes | _derived

    clean_actions: list[CleaningAction] = []
    for action in decision.cleaning_strategy:
        if isinstance(action, dict):
            action = CleaningAction.model_validate(action)
        action.columns = [c for c in action.columns if c in allowed]
        clean_actions.append(action)
    decision.cleaning_strategy = clean_actions

    analytics_actions: list[AnalyticsAction] = []
    for action in decision.analytics_strategy:
        if isinstance(action, dict):
            action = AnalyticsAction.model_validate(action)
        action.columns = [c for c in action.columns if c in allowed]

        if action.action in {"descriptive_summary", "distribution_analysis", "correlation_analysis",
                              "anomaly_detection", "clustering"}:
            action.columns = [c for c in action.columns if c in measures]

        elif action.action == "category_comparison":
            action.columns = [c for c in action.columns if c in dimensions or c in measures]

        elif action.action == "time_trend":
            action.columns = [c for c in action.columns if c in datetimes or c in measures]

        elif action.action == "regression_prediction":
            action.columns = [c for c in action.columns if c in measures]
            if action.target and action.target not in measures:
                action.target = None

        action.columns = [c for c in action.columns if c not in identifiers]

        if action.target and action.target not in allowed:
            action.target = None

        analytics_actions.append(action)
    decision.analytics_strategy = analytics_actions

    viz_actions: list[VisualizationAction] = []
    for chart in decision.visualization_strategy:
        if isinstance(chart, dict):
            chart = VisualizationAction.model_validate(chart)
        chart.columns = [c for c in chart.columns if c in allowed]

        if chart.x and chart.x not in allowed:
            chart.x = None
        if chart.y and chart.y not in allowed:
            chart.y = None

        if chart.chart_type in {"histogram", "boxplot"}:
            if chart.x and chart.x not in measures:
                chart.x = None
            if chart.y and chart.y not in measures:
                chart.y = None

        elif chart.chart_type in {"bar_chart", "pie_chart"}:
            if chart.x and chart.x not in dimensions:
                chart.x = None
            if chart.y and chart.y not in measures:
                chart.y = None

        elif chart.chart_type in {"line_chart", "area_chart"}:
            if chart.x and chart.x not in datetimes:
                chart.x = None
            if chart.y and chart.y not in measures:
                chart.y = None

        elif chart.chart_type in {"scatterplot", "heatmap", "pairplot"}:
            chart.columns = [c for c in chart.columns if c in measures]
            if chart.x and chart.x not in measures:
                chart.x = None
            if chart.y and chart.y not in measures:
                chart.y = None

        viz_actions.append(chart)
    decision.visualization_strategy = viz_actions

    return decision
