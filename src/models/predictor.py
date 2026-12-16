"""Inferencia com o modelo baseline em lotes de producao."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from src.models.trainer import FEATURE_COLUMNS


def generate_predictions(
    production_df: pd.DataFrame,
    model_path: str | Path,
) -> pd.DataFrame:
    """Carrega o modelo salvo e gera classes e probabilidades preditas."""
    resolved_path = Path(model_path)
    if not resolved_path.exists():
        raise FileNotFoundError(f"Artefato do modelo nao encontrado: {resolved_path}")

    pipeline = joblib.load(resolved_path)
    features = production_df[FEATURE_COLUMNS]

    result_df = production_df.copy()
    result_df["predicted_default"] = pipeline.predict(features).astype(int)
    result_df["predicted_probability"] = pipeline.predict_proba(features)[:, 1].round(4)
    return result_df
