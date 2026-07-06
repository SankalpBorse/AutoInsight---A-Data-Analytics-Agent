from pathlib import Path

import pandas as pd


def normalize_column_name(name: object) -> str:
    text = str(name).strip().lower()
    text = text.replace(" ", "_").replace("-", "_").replace("/", "_")
    return "".join(ch for ch in text if ch.isalnum() or ch == "_").strip("_") or "unnamed"


def load_dataset(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(path)
    elif suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    elif suffix == ".json":
        df = pd.read_json(path)
    else:
        raise ValueError(f"Unsupported file extension: {suffix}")

    df = df.dropna(how="all").dropna(axis=1, how="all")
    df.columns = [normalize_column_name(column) for column in df.columns]
    if df.empty:
        raise ValueError("Dataset is empty after removing empty rows and columns.")
    if df.shape[1] < 2:
        raise ValueError("Dataset must contain at least two usable columns.")
    if df.shape[0] < 5:
        raise ValueError("Dataset must contain at least five rows for useful analysis.")
    return df
