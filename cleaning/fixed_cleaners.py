import pandas as pd

from ingestion.loader import normalize_column_name


def apply_fixed_cleaning(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    cleaned = df.copy()
    report = []

    before_shape = cleaned.shape
    cleaned = cleaned.dropna(how="all").dropna(axis=1, how="all")
    report.append({"action": "remove_empty_rows_columns", "before_shape": before_shape, "after_shape": cleaned.shape})

    old_columns = list(cleaned.columns)
    cleaned.columns = [normalize_column_name(column) for column in cleaned.columns]
    report.append({"action": "normalize_column_names", "before": old_columns, "after": list(cleaned.columns)})

    before_rows = len(cleaned)
    cleaned = cleaned.drop_duplicates()
    report.append({"action": "drop_exact_duplicates", "rows_removed": before_rows - len(cleaned)})

    converted = []
    for column in cleaned.columns:
        series = cleaned[column]
        if series.dtype == "object":
            numeric = pd.to_numeric(series.astype(str).str.replace(",", "", regex=False), errors="coerce")
            if numeric.notna().mean() > 0.9:
                cleaned[column] = numeric
                converted.append({"column": column, "type": "numeric"})
                continue
            dates = pd.to_datetime(series, errors="coerce")
            if dates.notna().mean() > 0.8:
                cleaned[column] = dates
                converted.append({"column": column, "type": "datetime"})
    report.append({"action": "basic_type_correction", "converted": converted})

    missing = cleaned.isna().sum()
    report.append({"action": "missing_value_report", "columns": {str(k): int(v) for k, v in missing[missing > 0].items()}})
    return cleaned, report
