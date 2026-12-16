"""Deteccao estatistica de Drift (Evidently AI + PSI + Kolmogorov-Smirnov)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset
from scipy.stats import ks_2samp


def compute_psi(
    reference: pd.Series,
    current: pd.Series,
    bins: int = 10,
) -> float:
    """Calcula o Population Stability Index (PSI) entre distribuicoes de referencia e atual."""
    ref_values = reference.dropna().to_numpy()
    cur_values = current.dropna().to_numpy()

    if pd.api.types.is_numeric_dtype(reference):
        quantiles = np.linspace(0, 100, bins + 1)
        bin_edges = np.unique(np.percentile(ref_values, quantiles))
        if len(bin_edges) < 2:
            return 0.0
        bin_edges[0] = -np.inf
        bin_edges[-1] = np.inf
        ref_counts, _ = np.histogram(ref_values, bins=bin_edges)
        cur_counts, _ = np.histogram(cur_values, bins=bin_edges)
    else:
        categories = sorted(set(ref_values).union(set(cur_values)))
        ref_series = pd.Series(ref_values).value_counts()
        cur_series = pd.Series(cur_values).value_counts()
        ref_counts = np.array([ref_series.get(cat, 0) for cat in categories])
        cur_counts = np.array([cur_series.get(cat, 0) for cat in categories])

    eps = 1e-6
    ref_pct = np.clip(ref_counts / max(len(ref_values), 1), eps, None)
    cur_pct = np.clip(cur_counts / max(len(cur_values), 1), eps, None)
    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return round(max(psi, 0.0), 4)


def compute_ks_pvalue(reference: pd.Series, current: pd.Series) -> float:
    """Calcula o p-valor do teste Kolmogorov-Smirnov para features numericas."""
    if not pd.api.types.is_numeric_dtype(reference):
        return 1.0
    stat = ks_2samp(reference.dropna().to_numpy(), current.dropna().to_numpy())
    return round(float(stat.pvalue), 6)


def detect_and_report_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    feature_columns: list[str],
    report_html_path: str | Path,
    summary_json_path: str | Path,
    drift_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Executa Evidently DataDriftPreset + PSI/KS por feature e exporta HTML e JSON."""
    ref_subset = reference_df[feature_columns].copy()
    cur_subset = current_df[feature_columns].copy()

    psi_threshold = float(drift_cfg.get("psi_threshold", 0.20))
    ks_threshold = float(drift_cfg.get("ks_pvalue_threshold", 0.05))
    alert_share_threshold = float(drift_cfg.get("share_drifted_features_alert", 0.30))

    report = Report([DataDriftPreset()])
    snapshot = report.run(reference_data=ref_subset, current_data=cur_subset)

    html_path = Path(report_html_path)
    html_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(html_path))

    feature_results: list[dict[str, Any]] = []
    drifted_count = 0

    for col in feature_columns:
        psi = compute_psi(ref_subset[col], cur_subset[col])
        ks_pval = compute_ks_pvalue(ref_subset[col], cur_subset[col])
        is_numeric = pd.api.types.is_numeric_dtype(ref_subset[col])
        drift_detected = bool(
            psi >= psi_threshold or (is_numeric and ks_pval < ks_threshold)
        )
        if drift_detected:
            drifted_count += 1
        feature_results.append(
            {
                "feature": col,
                "psi": psi,
                "ks_pvalue": ks_pval,
                "drift_detected": drift_detected,
            }
        )

    total_features = len(feature_columns)
    drifted_share = round(drifted_count / max(total_features, 1), 4)
    alert_triggered = drifted_share >= alert_share_threshold

    summary = {
        "dataset_drift_detected": drifted_count > 0,
        "drifted_features_count": drifted_count,
        "total_features": total_features,
        "drifted_features_share": drifted_share,
        "drift_alert_triggered": alert_triggered,
        "thresholds": {
            "psi_threshold": psi_threshold,
            "ks_pvalue_threshold": ks_threshold,
            "share_drifted_features_alert": alert_share_threshold,
        },
        "report_html_path": str(html_path),
        "summary_json_path": str(summary_json_path),
        "features": feature_results,
    }

    json_path = Path(summary_json_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    return summary
