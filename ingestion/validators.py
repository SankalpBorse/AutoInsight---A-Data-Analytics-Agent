from pathlib import Path

from config.settings import MAX_DATASET_BYTES, MAX_DATASET_MB, SUPPORTED_EXTENSIONS


def validate_dataset_path(file_path: str) -> Path:
    path = Path(file_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported file type. Allowed: {allowed}")
    size = path.stat().st_size
    if size > MAX_DATASET_BYTES:
        raise ValueError(f"Dataset is {size / (1024 * 1024):.2f} MB. Limit is {MAX_DATASET_MB} MB.")
    return path
