"""Orquestrador completo das Etapas 1, 2 e 3 do Tech Challenge 4."""

from __future__ import annotations

from typing import Any

from pipelines.stage1_validation_and_train import run_stage1
from pipelines.stage2_drift_detection import run_stage2
from pipelines.stage3_observability import run_stage3
from src.utils.config import load_config


def run_all() -> dict[str, Any]:
    """Executa sequencialmente validacao/treino, drift/evidently e observabilidade."""
    cfg = load_config()
    stage1_result = run_stage1(config=cfg)
    stage2_result = run_stage2(config=cfg)
    stage3_result = run_stage3(
        stage1_result=stage1_result,
        stage2_result=stage2_result,
        config=cfg,
    )
    return {
        "stage1": stage1_result,
        "stage2": stage2_result,
        "stage3": stage3_result,
    }


if __name__ == "__main__":
    results = run_all()
    print("Pipeline MLOps finalizado com sucesso:", results["stage3"])
