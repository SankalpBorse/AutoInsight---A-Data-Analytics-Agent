import pandas as pd


def apply_variable_cleaning(df: pd.DataFrame, strategy: list[dict]) -> tuple[pd.DataFrame, list[dict]]:
    cleaned = df.copy()
    report = []

    for item in strategy:
        action = item.get("action")
        columns = [column for column in item.get("columns", []) if column in cleaned.columns]

        if action == "handle_missing_values":
            affected = {}
            for column in columns:
                missing_before = int(cleaned[column].isna().sum())
                if missing_before == 0:
                    continue
                if pd.api.types.is_numeric_dtype(cleaned[column]):
                    value = cleaned[column].median()
                else:
                    mode = cleaned[column].mode(dropna=True)
                    value = mode.iloc[0] if not mode.empty else "Unknown"
                cleaned[column] = cleaned[column].fillna(value)
                affected[column] = missing_before
            report.append({"action": action, "method": "median_or_mode", "affected": affected, "reason": item.get("reason")})

        elif action == "handle_outliers":
            flagged = {}
            for column in columns:
                if not pd.api.types.is_numeric_dtype(cleaned[column]):
                    continue
                q1 = cleaned[column].quantile(0.25)
                q3 = cleaned[column].quantile(0.75)
                iqr = q3 - q1
                if iqr == 0:
                    continue
                flag_col = f"{column}_outlier_flag"
                cleaned[flag_col] = (cleaned[column] < q1 - 1.5 * iqr) | (cleaned[column] > q3 + 1.5 * iqr)
                flagged[column] = int(cleaned[flag_col].sum())
            report.append({"action": action, "method": "flag", "flagged": flagged, "reason": item.get("reason")})

        elif action == "standardize_categories":
            changed = []
            for column in columns:
                if cleaned[column].dtype == "object":
                    cleaned[column] = cleaned[column].astype(str).str.strip()
                    changed.append(column)
            report.append({"action": action, "columns": changed, "reason": item.get("reason")})

        elif action == "create_datetime_features":
            created = []
            for column in columns:
                parsed = pd.to_datetime(cleaned[column], errors="coerce")
                if parsed.notna().mean() > 0.8:
                    cleaned[f"{column}_year"] = parsed.dt.year
                    cleaned[f"{column}_month"] = parsed.dt.month
                    created.extend([f"{column}_year", f"{column}_month"])
            report.append({"action": action, "created_columns": created, "reason": item.get("reason")})

        elif action == "drop_useless_columns":
            dropped = []
            for column in columns:
                if cleaned[column].nunique(dropna=True) <= 1 or cleaned[column].isna().mean() > 0.8:
                    cleaned = cleaned.drop(columns=[column])
                    dropped.append(column)
            report.append({"action": action, "dropped": dropped, "reason": item.get("reason")})

    return cleaned, report
