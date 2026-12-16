"""Etapa 2: Simulacao de Drift em producao, inferencia e relatorio Evidently AI."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pandas as pd

from src.contracts.credit_schema import validate_credit_data
from src.data.loader import save_dataframe
from src.drift.detector import detect_and_report_drift
from src.drift.simulator import simulate_production_drift
from src.models.predictor import generate_predictions
from src.models.trainer import FEATURE_COLUMNS
from src.utils.config import load_config
from src.utils.logger import get_logger


def run_stage2(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Executa Etapa 2: simula drift, gera predicoes e detecta degradacao estatistica."""
    cfg = config or load_config()
    paths = cfg["paths"]
    logger = get_logger("stage2.drift_detection", log_file=paths["log_file"])

    start = time.perf_counter()
    logger.info("Iniciando Etapa 2: Simulacao de Drift, Predicoes e Deteccao Estatistica.")

    reference_df = pd.read_csv(paths["reference_data"])
    base_prod_path = Path(paths["production_data"]).with_name("credit_production_base.csv")
    production_base_df = pd.read_csv(base_prod_path)

    # 1) Simular passagem do tempo com Data Drift e Concept Drift
    production_drifted_df = simulate_production_drift(
        production_base_df,
        drift_cfg=cfg["drift_simulation"],
        random_state=int(cfg["project"]["random_state"]),
    )

    # Garante que o lote de producao respeita o schema basico de qualidade
    validate_credit_data(
        production_drifted_df,
        contracts_cfg=cfg["contracts"],
        include_target=True,
        raise_on_error=True,
    )
    save_dataframe(production_drifted_df, paths["production_data"])

    # 2) Gerar predicoes para o dataset de producao
    predictions_df = generate_predictions(
        production_drifted_df,
        model_path=paths["model_artifact"],
    )
    save_dataframe(predictions_df, paths["predictions_data"])
    logger.info(
        "Predicoes geradas para %d registros em producao (taxa prevista de default: %.2f%%).",
        len(predictions_df),
        predictions_df["predicted_default"].mean() * 100,
    )

    # 3) Comparar Referencia vs Producao com Evidently AI + testes PSI e KS
    drift_summary = detect_and_report_drift(
        reference_df=reference_df,
        current_df=production_drifted_df,
        feature_columns=FEATURE_COLUMNS,
        report_html_path=paths["drift_report_html"],
        summary_json_path=paths["drift_summary_json"],
        drift_cfg=cfg["drift_detection"],
    )

    if drift_summary["drift_alert_triggered"]:
        logger.warning(
            "ALERTA DE DRIFT: %d/%d features degradadas (share=%.1f%%). Relatorio: %s",
            drift_summary["drifted_features_count"],
            drift_summary["total_features"],
            drift_summary["drifted_features_share"] * 100,
            drift_summary["report_html_path"],
        )
    else:
        logger.info("Nenhum alerta critico de drift disparado.")

    duration = round(time.perf_counter() - start, 4)
    return {
        "stage": "stage2_drift_detection",
        "status": "SUCCESS",
        "duration_seconds": duration,
        "records_processed": len(production_drifted_df),
        "predicted_default_rate": round(float(predictions_df["predicted_default"].mean()), 4),
        "drift_summary": drift_summary,
    }


if __name__ == "__main__":
    summary = run_stage2()
    print(summary)
