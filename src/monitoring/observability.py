"""Observabilidade operacional: MLflow, metricas Prometheus e dashboard consolidado."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from html import escape
from pathlib import Path
from typing import Any

import mlflow
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest


@dataclass
class PipelineMetricsCollector:
    """Coletor de metricas operacionais compativel com Prometheus."""

    registry: CollectorRegistry
    pipeline_runs_total: Counter
    pipeline_stage_duration_seconds: Histogram
    records_processed_total: Counter
    data_contract_failures_total: Counter
    drift_alerts_total: Counter
    drifted_features_share: Gauge

    @classmethod
    def create(cls) -> PipelineMetricsCollector:
        """Inicializa um registry isolado com metricas operacionais do pipeline."""
        registry = CollectorRegistry()
        return cls(
            registry=registry,
            pipeline_runs_total=Counter(
                "credit_pipeline_runs_total",
                "Total de execucoes por etapa e status",
                ["stage", "status"],
                registry=registry,
            ),
            pipeline_stage_duration_seconds=Histogram(
                "credit_pipeline_stage_duration_seconds",
                "Latencia de execucao de cada etapa do pipeline em segundos",
                ["stage"],
                registry=registry,
            ),
            records_processed_total=Counter(
                "credit_records_processed_total",
                "Volume total de registros processados por etapa",
                ["stage"],
                registry=registry,
            ),
            data_contract_failures_total=Counter(
                "credit_data_contract_failures_total",
                "Quantidade de violacoes interceptadas pelo contrato de dados",
                registry=registry,
            ),
            drift_alerts_total=Counter(
                "credit_drift_alerts_total",
                "Quantidade de alertas de drift disparados",
                registry=registry,
            ),
            drifted_features_share=Gauge(
                "credit_drifted_features_share",
                "Proporcao de features com drift detectado (0.0 a 1.0)",
                registry=registry,
            ),
        )

    def export_text(self) -> str:
        """Serializa metricas no formato texto OpenMetrics/Prometheus."""
        return generate_latest(self.registry).decode("utf-8")


def log_run_to_mlflow(
    tracking_uri: str,
    experiment_name: str,
    run_name: str,
    params: dict[str, Any],
    metrics: dict[str, float],
    artifacts: list[Path] | None = None,
) -> str:
    """Registra parametros, metricas e artefatos no MLflow e retorna o run_id."""
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({k: str(v) for k, v in params.items()})
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
        for artifact in artifacts or []:
            if artifact.exists():
                mlflow.log_artifact(str(artifact))
        return run.info.run_id


def read_pipeline_logs(log_file: str | Path, limit: int = 50) -> list[dict[str, Any]]:
    """Le os registros JSON mais recentes do arquivo de logs centralizado."""
    path = Path(log_file)
    if not path.exists():
        return []

    entries: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                entries.append({"message": line, "level": "INFO"})
    return entries[-limit:]


def generate_observability_dashboard(
    output_path: str | Path,
    summary_data: dict[str, Any],
    prometheus_text: str,
    recent_logs: list[dict[str, Any]],
) -> Path:
    """Gera dashboard HTML consolidado com saude do pipeline, alertas e logs."""
    resolved = Path(output_path)
    resolved.parent.mkdir(parents=True, exist_ok=True)

    stage_rows = "\n".join(
        f"<tr><td>{escape(str(s['stage']))}</td>"
        f"<td><strong>{escape(str(s['status']))}</strong></td>"
        f"<td>{s['duration_seconds']:.3f}s</td>"
        f"<td>{s['records_processed']}</td></tr>"
        for s in summary_data.get("stages", [])
    )

    feature_rows = "\n".join(
        f"<tr><td>{escape(str(f['feature']))}</td>"
        f"<td>{f['psi']:.4f}</td>"
        f"<td>{f['ks_pvalue']:.6f}</td>"
        f"<td>{'SIM' if f['drift_detected'] else 'NAO'}</td></tr>"
        for f in summary_data.get("drift_features", [])
    )

    log_rows = "\n".join(
        f"<tr><td>{escape(str(entry.get('timestamp', '-')))}</td>"
        f"<td>{escape(str(entry.get('level', 'INFO')))}</td>"
        f"<td>{escape(str(entry.get('logger', '-')))}</td>"
        f"<td>{escape(str(entry.get('message', '')))}</td></tr>"
        for entry in recent_logs[-20:]
    )

    alerts = summary_data.get("alerts", {})
    status_val = escape(str(summary_data.get("overall_status", "OK")))
    blocked_val = alerts.get("contract_failures_blocked", 0)
    drift_alerts_val = alerts.get("drift_alerts_triggered", 0)
    drifted_share_val = f"{alerts.get('drifted_features_share', 0.0):.1%}"
    roc_auc_val = f"{summary_data.get('baseline_roc_auc', 0.0):.4f}"
    generated_at = datetime.now(UTC).isoformat()

    html = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="utf-8" />
  <title>Observabilidade MLOps - Credit Scoring</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; background: #f7f9fc; color: #1f2937; }}
    h1, h2 {{ color: #0f172a; }}
    .cards {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
      gap: 12px;
      margin-bottom: 24px;
    }}
    .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 14px; }}
    .card .label {{ font-size: 12px; color: #64748b; text-transform: uppercase; }}
    .card .value {{ font-size: 22px; font-weight: bold; margin-top: 6px; }}
    table {{ width: 100%; border-collapse: collapse; background: #fff; margin-bottom: 24px; }}
    th, td {{ border: 1px solid #e2e8f0; padding: 8px 10px; text-align: left; font-size: 13px; }}
    th {{ background: #f1f5f9; }}
    pre {{
      background: #0f172a; color: #e2e8f0; padding: 14px;
      border-radius: 8px; overflow-x: auto; font-size: 12px;
    }}
  </style>
</head>
<body>
  <h1>Dashboard de Observabilidade - Credit Scoring MLOps</h1>
  <p>Gerado em: {generated_at}</p>

  <div class="cards">
    <div class="card">
      <div class="label">Status Geral</div>
      <div class="value">{status_val}</div>
    </div>
    <div class="card">
      <div class="label">Bloqueios de Contrato</div>
      <div class="value">{blocked_val}</div>
    </div>
    <div class="card">
      <div class="label">Alertas de Drift</div>
      <div class="value">{drift_alerts_val}</div>
    </div>
    <div class="card">
      <div class="label">Share Features c/ Drift</div>
      <div class="value">{drifted_share_val}</div>
    </div>
    <div class="card">
      <div class="label">ROC-AUC Baseline</div>
      <div class="value">{roc_auc_val}</div>
    </div>
  </div>

  <h2>Saude das Etapas do Pipeline</h2>
  <table>
    <thead>
      <tr><th>Etapa</th><th>Status</th><th>Latencia</th><th>Registros Processados</th></tr>
    </thead>
    <tbody>{stage_rows}</tbody>
  </table>

  <h2>Testes Estatisticos de Drift (PSI &amp; Kolmogorov-Smirnov)</h2>
  <table>
    <thead><tr><th>Feature</th><th>PSI</th><th>KS p-value</th><th>Drift Detectado</th></tr></thead>
    <tbody>{feature_rows}</tbody>
  </table>

  <h2>Metricas Prometheus (Snapshot)</h2>
  <pre>{escape(prometheus_text)}</pre>

  <h2>Logs Centralizados Recentes</h2>
  <table>
    <thead><tr><th>Timestamp</th><th>Nivel</th><th>Modulo</th><th>Mensagem</th></tr></thead>
    <tbody>{log_rows}</tbody>
  </table>
</body>
</html>
"""
    resolved.write_text(html, encoding="utf-8")
    return resolved
