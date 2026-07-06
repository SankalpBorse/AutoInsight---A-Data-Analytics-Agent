from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def run_ml_tasks(df: pd.DataFrame, strategy: list[dict]) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for item in strategy:
        action = item.get("action")
        columns = [column for column in item.get("columns", []) if column in df.columns and pd.api.types.is_numeric_dtype(df[column])]

        if action == "anomaly_detection" and len(columns) >= 2 and len(df) >= 30:
            sample = df[columns].dropna()
            if len(sample) >= 30:
                scaled = StandardScaler().fit_transform(sample)
                labels = IsolationForest(random_state=42, contamination="auto").fit_predict(scaled)
                results["anomaly_detection"] = {
                    "method": "IsolationForest",
                    "rows_evaluated": int(len(sample)),
                    "anomaly_count": int((labels == -1).sum()),
                }

        elif action == "clustering" and len(columns) >= 2 and len(df) >= 30:
            sample = df[columns].dropna()
            if len(sample) >= 30:
                k = min(4, max(2, int(np.sqrt(len(sample) / 2))))
                labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(StandardScaler().fit_transform(sample))
                counts = pd.Series(labels).value_counts().sort_index().to_dict()
                results["clustering"] = {"method": "KMeans", "k": k, "cluster_sizes": {str(k): int(v) for k, v in counts.items()}}

        elif action == "regression_prediction" and item.get("target") in columns and len(columns) >= 2 and len(df) >= 40:
            target = item["target"]
            features = [column for column in columns if column != target]
            sample = df[features + [target]].dropna()
            if len(sample) >= 40:
                x_train, x_test, y_train, y_test = train_test_split(sample[features], sample[target], test_size=0.25, random_state=42)
                model = RandomForestRegressor(n_estimators=50, random_state=42)
                model.fit(x_train, y_train)
                preds = model.predict(x_test)
                results["regression_prediction"] = {
                    "method": "RandomForestRegressor",
                    "target": target,
                    "features": features,
                    "r2_score": round(float(r2_score(y_test, preds)), 4),
                }
    return results
