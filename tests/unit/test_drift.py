"""Testes unitarios de simulacao e deteccao estatistica de Drift."""

from pathlib import Path

from src.data.loader import generate_synthetic_credit_dataset, split_reference_and_production
from src.drift.detector import compute_psi, detect_and_report_drift
from src.drift.simulator import simulate_production_drift
from src.models.trainer import FEATURE_COLUMNS
from src.utils.config import load_config


def test_simulate_and_detect_drift(tmp_path: Path) -> None:
    cfg = load_config()
    raw_df = generate_synthetic_credit_dataset(n_samples=1000, random_state=42)
    ref_df, prod_base_df = split_reference_and_production(raw_df, reference_ratio=0.6)
    drifted_df = simulate_production_drift(prod_base_df, drift_cfg=cfg["drift_simulation"])

    html_out = tmp_path / "drift_report.html"
    json_out = tmp_path / "drift_summary.json"
    summary = detect_and_report_drift(
        reference_df=ref_df,
        current_df=drifted_df,
        feature_columns=FEATURE_COLUMNS,
        report_html_path=html_out,
        summary_json_path=json_out,
        drift_cfg=cfg["drift_detection"],
    )

    assert html_out.exists()
    assert json_out.exists()
    assert summary["drift_alert_triggered"] is True
    assert summary["drifted_features_count"] >= 2

    psi_income = compute_psi(ref_df["income"], drifted_df["income"])
    assert psi_income > cfg["drift_detection"]["psi_threshold"]
