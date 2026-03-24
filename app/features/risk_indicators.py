from typing import Dict

import pandas as pd


def compute_historical_pattern(
    incidents_df: pd.DataFrame,
    region: str,
    transport_type: str,
) -> Dict[str, float]:
    if incidents_df.empty:
        return {
            "historical_incident_rate": 1.0,
            "historical_trend": 0.0,
            "historical_risk_index": 0.3,
        }

    filtered = incidents_df.copy()
    if "region" in filtered.columns:
        filtered = filtered[filtered["region"].str.lower() == region.lower()] if region else filtered
    if "transport_type" in filtered.columns:
        filtered = filtered[filtered["transport_type"].str.lower() == transport_type.lower()] if transport_type else filtered
    if filtered.empty:
        filtered = incidents_df

    avg_rate = float(filtered["incident_count"].mean())

    grouped = filtered.sort_values("date")[["date", "incident_count"]]
    mid = max(1, len(grouped) // 2)
    early_mean = float(grouped.iloc[:mid]["incident_count"].mean())
    late_mean = float(grouped.iloc[mid:]["incident_count"].mean()) if len(grouped.iloc[mid:]) > 0 else early_mean
    trend = late_mean - early_mean

    risk_index = min(1.0, max(0.0, (avg_rate / 5.0) + (max(0.0, trend) / 3.0)))

    return {
        "historical_incident_rate": round(avg_rate, 4),
        "historical_trend": round(trend, 4),
        "historical_risk_index": round(risk_index, 4),
    }
