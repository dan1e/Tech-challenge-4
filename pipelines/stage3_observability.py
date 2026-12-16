"""Etapa 3: Centralizacao de logs, metricas Prometheus, MLflow e dashboard de saude."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from src.monitoring.observability import (
    PipelineMetricsCollector,
    generate_observability_dashboard,
    log_run_to_mlflow,
    read_pipeline_logs,
)
from src.utils.config import load_config
from src.utils.logger import get_logger


def run_stage3(
    stage1_result: dict[str, Any] | None = None,
    stage2_result: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Consolida metricas operacionais, registra no MLflow e gera dashboard HTML."""
    cfg = config or load_config()
    paths = cfg["paths"]
    obs_cfg = cfg["observability"]
    logger = get_logger("stage3.observability", log_file=paths["log_file"])

    start = time.perf_counter()
    logger.info("Iniciando Etapa 3: Observabilidade de Pipelines, MLflow e Prometheus.")

    drift_summary_path = Path(paths["drift_summary_json"])
    drift_summary = (
        stage2_result["drift_summary"]
        if stage2_result and "drift_summary" in stage2_result
        else json.loads(drift_summary_path.read_text(encoding="utf-8"))
    )

    collector = PipelineMetricsCollector.create()

    stages_summary: list[dict[str, Any]] = []
    if stage1_result:
        stages_summary.append(stage1_result)
        collector.pipeline_runs_total.labels(stage="stage1", status=stage1_result["status"]).inc()
        collector.pipeline_stage_duration_seconds.labels(stage="stage1").observe(
            stage1_result["duration_seconds"]
        )
        collector.records_processed_total.labels(stage="stage1").inc(
            stage1_result["records_processed"]
        )
        collector.data_contract_failures_total.inc(
            stage1_result.get("contract_failures_blocked", 0)
        )

    if stage2_result:
        stages_summary.append(stage2_result)
        collector.pipeline_runs_total.labels(stage="stage2", status=stage2_result["status"]).inc()
        collector.pipeline_stage_duration_seconds.labels(stage="stage2").observe(
            stage2_result["duration_seconds"]
        )
        collector.records_processed_total.labels(stage="stage2").inc(
            stage2_result["records_processed"]
        )

    if drift_summary.get("drift_alert_triggered"):
        collector.drift_alerts_total.inc()
    collector.drifted_features_share.set(float(drift_summary.get("drifted_features_share", 0.0)))

    stage3_duration = round(time.perf_counter() - start, 4)
    stages_summary.append(
        {
            "stage": "stage3_observability",
            "status": "SUCCESS",
            "duration_seconds": stage3_duration,
            "records_processed": len(drift_summary.get("features", [])),
        }
    )
    collector.pipeline_runs_total.labels(stage="stage3", status="SUCCESS").inc()
    collector.pipeline_stage_duration_seconds.labels(stage="stage3").observe(stage3_duration)

    prometheus_text = collector.export_text()

    baseline_metrics = (stage1_result or {}).get("model_metrics", {})
    mlflow_metrics = {
        **{f"baseline_{k}": v for k, v in baseline_metrics.items()},
        "drifted_features_count": float(drift_summary.get("drifted_features_count", 0)),
        "drifted_features_share": float(drift_summary.get("drifted_features_share", 0.0)),
        "contract_failures_blocked": float(
            (stage1_result or {}).get("contract_failures_blocked", 0)
        ),
    }

    summary_payload = {
        "overall_status": "ALERT_DRIFT"
        if drift_summary.get("drift_alert_triggered")
        else "HEALTHY",
        "baseline_roc_auc": float(baseline_metrics.get("roc_auc", 0.0)),
        "stages": stages_summary,
        "alerts": {
            "contract_failures_blocked": (stage1_result or {}).get(
                "contract_failures_blocked", 0
            ),
            "drift_alerts_triggered": 1 if drift_summary.get("drift_alert_triggered") else 0,
            "drifted_features_share": float(drift_summary.get("drifted_features_share", 0.0)),
        },
        "drift_features": drift_summary.get("features", []),
    }

    recent_logs = read_pipeline_logs(paths["log_file"])
    dashboard_path = generate_observability_dashboard(
        output_path=paths["observability_report_html"],
        summary_data=summary_payload,
        prometheus_text=prometheus_text,
        recent_logs=recent_logs,
    )
    logger.info("Dashboard de observabilidade salvo em %s", dashboard_path)

    artifacts = [
        Path(paths["drift_report_html"]),
        Path(paths["drift_summary_json"]),
        dashboard_path,
        Path(paths["log_file"]),
    ]
    run_id = log_run_to_mlflow(
        tracking_uri=obs_cfg["mlflow_tracking_uri"],
        experiment_name=obs_cfg["mlflow_experiment_name"],
        run_name="credit_scoring_observability_run",
        params={
            "model_algorithm": cfg["model"]["algorithm"],
            "psi_threshold": cfg["drift_detection"]["psi_threshold"],
            "ks_pvalue_threshold": cfg["drift_detection"]["ks_pvalue_threshold"],
        },
        metrics=mlflow_metrics,
        artifacts=artifacts,
    )
    logger.info("Execucao registrada no MLflow (run_id=%s).", run_id)

    return {
        "stage": "stage3_observability",
        "status": "SUCCESS",
        "mlflow_run_id": run_id,
        "observability_dashboard": str(dashboard_path),
    }


if __name__ == "__main__":
    summary = run_stage3()
    print(summary)
