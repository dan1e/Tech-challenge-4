"""Etapa 1: Validacao de dados com Data Contracts (Pandera) e treino do modelo baseline."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from src.contracts.credit_schema import DataContractViolationError, validate_credit_data
from src.data.loader import (
    create_corrupted_batch,
    generate_synthetic_credit_dataset,
    save_dataframe,
    split_reference_and_production,
)
from src.models.trainer import train_baseline_model
from src.utils.config import load_config
from src.utils.logger import get_logger


def run_stage1(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Executa Etapa 1 e retorna telemetria da etapa."""
    cfg = config or load_config()
    paths = cfg["paths"]
    data_cfg = cfg["data"]
    logger = get_logger("stage1.validation_train", log_file=paths["log_file"])

    start = time.perf_counter()
    logger.info("Iniciando Etapa 1: Geracao/Carga, Data Contracts e Modelo Baseline.")

    raw_df = generate_synthetic_credit_dataset(
        n_samples=int(data_cfg["n_samples"]),
        random_state=int(cfg["project"]["random_state"]),
    )
    save_dataframe(raw_df, paths["raw_data"])

    reference_df, production_base_df = split_reference_and_production(
        raw_df,
        reference_ratio=float(data_cfg["reference_ratio"]),
        random_state=int(cfg["project"]["random_state"]),
    )
    save_dataframe(reference_df, paths["reference_data"])
    base_prod_path = Path(paths["production_data"]).with_name("credit_production_base.csv")
    save_dataframe(production_base_df, base_prod_path)

    # 1) Valida Dataset de Referencia (deve passar)
    ref_validation = validate_credit_data(
        reference_df,
        contracts_cfg=cfg["contracts"],
        include_target=True,
        raise_on_error=True,
    )
    logger.info(
        "Contrato validado com sucesso no Dataset de Referencia (%d linhas).",
        ref_validation.total_rows,
    )

    # 2) Forca lote corrompido para comprovar bloqueio de ingestao
    corrupted_df = create_corrupted_batch(reference_df)
    save_dataframe(corrupted_df, paths["corrupted_data"])
    blocked_failures = 0
    contract_blocked = False

    try:
        validate_credit_data(
            corrupted_df,
            contracts_cfg=cfg["contracts"],
            include_target=True,
            raise_on_error=True,
        )
    except DataContractViolationError as exc:
        contract_blocked = True
        blocked_failures = len(exc.failure_cases) if exc.failure_cases is not None else 1
        logger.warning(
            "Bloqueio de ingestao comprovado pelo Data Contract: %s",
            str(exc),
        )

    if not contract_blocked:
        raise RuntimeError("O lote corrompido deveria ter sido bloqueado pelo contrato.")

    # 3) Treina classificador baseline apenas com dados validos de Referencia
    train_result = train_baseline_model(
        reference_df=reference_df,
        model_path=paths["model_artifact"],
        model_cfg=cfg["model"],
        target_column=data_cfg["target_column"],
        random_state=int(cfg["project"]["random_state"]),
    )
    logger.info(
        "Modelo baseline treinado e salvo em %s | Metricas: %s",
        train_result.model_path,
        train_result.metrics,
    )

    duration = round(time.perf_counter() - start, 4)
    return {
        "stage": "stage1_validation_train",
        "status": "SUCCESS",
        "duration_seconds": duration,
        "records_processed": len(reference_df) + len(corrupted_df),
        "reference_rows": len(reference_df),
        "production_base_rows": len(production_base_df),
        "contract_blocked": contract_blocked,
        "contract_failures_blocked": blocked_failures,
        "model_path": str(train_result.model_path),
        "model_metrics": train_result.metrics,
    }


if __name__ == "__main__":
    summary = run_stage1()
    print(summary)
