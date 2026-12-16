"""Teste de integracao do pipeline completo (Etapas 1, 2 e 3)."""

from copy import deepcopy
from pathlib import Path

from pipelines.stage1_validation_and_train import run_stage1
from pipelines.stage2_drift_detection import run_stage2
from pipelines.stage3_observability import run_stage3
from src.utils.config import load_config


def test_end_to_end_mlops_pipeline(tmp_path: Path) -> None:
    cfg = deepcopy(load_config())
    cfg["data"]["n_samples"] = 500
    cfg["paths"] = {
        "raw_data": str(tmp_path / "raw.csv"),
        "reference_data": str(tmp_path / "reference.csv"),
        "production_data": str(tmp_path / "production.csv"),
        "corrupted_data": str(tmp_path / "corrupted.csv"),
        "predictions_data": str(tmp_path / "predictions.csv"),
        "model_artifact": str(tmp_path / "model.joblib"),
        "drift_report_html": str(tmp_path / "drift_report.html"),
        "drift_summary_json": str(tmp_path / "drift_summary.json"),
        "observability_report_html": str(tmp_path / "observability.html"),
        "log_file": str(tmp_path / "pipeline.log"),
    }
    cfg["observability"]["mlflow_tracking_uri"] = f"sqlite:///{tmp_path / 'mlflow.db'}"

    s1 = run_stage1(config=cfg)
    assert s1["contract_blocked"] is True
    assert Path(s1["model_path"]).exists()

    s2 = run_stage2(config=cfg)
    assert s2["drift_summary"]["drift_alert_triggered"] is True
    assert Path(cfg["paths"]["drift_report_html"]).exists()

    s3 = run_stage3(stage1_result=s1, stage2_result=s2, config=cfg)
    assert s3["status"] == "SUCCESS"
    assert Path(s3["observability_dashboard"]).exists()
