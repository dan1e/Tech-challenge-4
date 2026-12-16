"""Simulacao controlada de Data Drift e Concept Drift em producao."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def simulate_production_drift(
    production_base_df: pd.DataFrame,
    drift_cfg: dict[str, Any],
    random_state: int = 42,
) -> pd.DataFrame:
    """Simula degradacao temporal alterando distribuicao de features e conceito de risco.

    Alteracoes aplicadas (Data Drift):
    - Reducao da renda media (`income`) simulando perda de poder aquisitivo/inflacao.
    - Aumento da taxa de desemprego (`employment_status == 'unemployed'`).
    - Elevacao na utilizacao de credito (`credit_utilization`) e `debt_to_income`.

    Alteracao na relacao X -> y (Concept Drift):
    - Mesmo clientes com perfil intermediario passam a apresentar maior inadimplencia
      sob cenario macroeconomico adverso.
    """
    rng = np.random.default_rng(random_state)
    drifted = production_base_df.copy().reset_index(drop=True)

    income_mult = float(drift_cfg.get("income_shift_multiplier", 0.65))
    unemp_boost = float(drift_cfg.get("unemployment_rate_boost", 0.25))
    util_add = float(drift_cfg.get("utilization_shift_add", 0.22))
    concept_strength = float(drift_cfg.get("concept_drift_strength", 0.30))

    # 1) Data Drift: compressao de renda + ruido
    noise = rng.normal(1.0, 0.08, size=len(drifted))
    drifted["income"] = np.clip(
        np.round(drifted["income"] * income_mult * noise, 2),
        500.0,
        500000.0,
    )

    # 2) Data Drift: aumento da proporcao de desempregados
    employed_mask = drifted["employment_status"].isin(["employed", "self_employed"])
    flip_mask = employed_mask & (rng.random(len(drifted)) < unemp_boost)
    drifted.loc[flip_mask, "employment_status"] = "unemployed"

    # 3) Data Drift: maior utilizacao de limite e comprometimento de renda
    drifted["credit_utilization"] = np.clip(
        np.round(drifted["credit_utilization"] + util_add, 4),
        0.01,
        0.99,
    )
    drifted["debt_to_income"] = np.clip(
        np.round(drifted["debt_to_income"] + util_add * 0.8, 4),
        0.02,
        1.95,
    )

    # 4) Concept Drift: aumento estrutural da inadimplencia para o mesmo perfil historico
    if "default" in drifted.columns:
        stress_prob = np.clip(
            concept_strength
            + 0.25 * (drifted["employment_status"] == "unemployed").astype(float)
            + 0.20 * (drifted["credit_utilization"] > 0.70).astype(float),
            0.0,
            0.85,
        )
        flip_to_default = (drifted["default"] == 0) & (rng.random(len(drifted)) < stress_prob)
        drifted.loc[flip_to_default, "default"] = 1

    return drifted
