import warnings

import pandas as pd


def detect_column_type(series: pd.Series) -> str:
    non_null = series.dropna()
    if non_null.empty:
        return "unknown"

    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_numeric_dtype(series):
        if series.nunique(dropna=True) == len(non_null) and len(non_null) > 20:
            return "id_like"
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"

    text = non_null.astype(str).str.strip()
    if text.str.lower().isin(["true", "false", "yes", "no", "0", "1"]).mean() > 0.9:
        return "boolean"

    parsed_numeric = pd.to_numeric(text.str.replace(",", "", regex=False), errors="coerce")
    if parsed_numeric.notna().mean() > 0.9:
        return "numeric"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        parsed_dates = pd.to_datetime(text.head(200), errors="coerce")
    if parsed_dates.notna().mean() > 0.8:
        return "datetime"

    unique_ratio = series.nunique(dropna=True) / max(len(series), 1)
    avg_len = text.str.len().mean()
    if unique_ratio > 0.9 and len(series) > 20:
        return "id_like"
    if unique_ratio <= 0.3:
        return "categorical"
    if avg_len > 40:
        return "text"
    return "categorical"
