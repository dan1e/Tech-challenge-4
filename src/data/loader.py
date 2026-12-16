"""Geracao, carga e separacao entre Dataset de Referencia e Producao."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def generate_synthetic_credit_dataset(
    n_samples: int = 6000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Gera dataset tabular de Credit Scoring (>= 5.000 amostras) sem PII real."""
    rng = np.random.default_rng(random_state)

    customer_ids = [f"CUST_{i:06d}" for i in range(1, n_samples + 1)]
    age = rng.integers(19, 76, size=n_samples)

    employment_statuses = rng.choice(
        ["employed", "self_employed", "unemployed", "retired"],
        size=n_samples,
        p=[0.62, 0.20, 0.08, 0.10],
    )

    base_income = rng.lognormal(mean=8.6, sigma=0.55, size=n_samples)
    income_factor = np.where(
        employment_statuses == "unemployed",
        0.38,
        np.where(employment_statuses == "retired", 0.68, 1.0),
    )
    income = np.clip(np.round(base_income * income_factor, 2), 800.0, 250000.0)

    credit_utilization = np.clip(rng.beta(a=2.2, b=3.8, size=n_samples), 0.01, 0.99)
    credit_amount = np.clip(
        np.round(income * rng.uniform(0.3, 3.5, size=n_samples), 2),
        500.0,
        300000.0,
    )
    debt_to_income = np.clip(
        np.round(credit_utilization * 0.55 + rng.normal(0.15, 0.08, size=n_samples), 4),
        0.02,
        1.5,
    )
    existing_loans = rng.poisson(lam=1.6, size=n_samples)
    payment_history_score = np.clip(
        np.round(78.0 - 25.0 * credit_utilization + rng.normal(0, 10.0, size=n_samples), 2),
        5.0,
        100.0,
    )

    # Log-odds realista para inadimplencia (target binario)
    logit = (
        -2.3
        + 2.4 * credit_utilization
        + 1.5 * debt_to_income
        + 0.9 * (employment_statuses == "unemployed").astype(float)
        - 0.035 * (payment_history_score - 60.0)
        - 0.25 * np.log1p(income / 3000.0)
        + 0.15 * existing_loans
    )
    probs = 1.0 / (1.0 + np.exp(-logit))
    default = rng.binomial(1, probs)

    return pd.DataFrame(
        {
            "customer_id": customer_ids,
            "age": age.astype(int),
            "income": income.astype(float),
            "employment_status": employment_statuses.astype(str),
            "credit_amount": credit_amount.astype(float),
            "credit_utilization": np.round(credit_utilization, 4).astype(float),
            "debt_to_income": debt_to_income.astype(float),
            "existing_loans": existing_loans.astype(int),
            "payment_history_score": payment_history_score.astype(float),
            "default": default.astype(int),
        }
    )


def split_reference_and_production(
    df: pd.DataFrame,
    reference_ratio: float = 0.6,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separa claramente o dataset de Referencia (treino) do de Producao."""
    shuffled = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    split_idx = int(len(shuffled) * reference_ratio)
    reference_df = shuffled.iloc[:split_idx].copy().reset_index(drop=True)
    production_df = shuffled.iloc[split_idx:].copy().reset_index(drop=True)
    return reference_df, production_df


def create_corrupted_batch(reference_df: pd.DataFrame, n_rows: int = 50) -> pd.DataFrame:
    """Forca lote com erros intencionais para validar o bloqueio pelo Data Contract."""
    corrupted = reference_df.head(n_rows).copy().reset_index(drop=True)
    # Regra 1: Idade invalida (<= 18)
    corrupted.loc[0, "age"] = 15
    corrupted.loc[1, "age"] = 17
    # Regra 2: Renda nula e renda negativa
    corrupted.loc[2, "income"] = np.nan
    corrupted.loc[3, "income"] = -500.0
    # Regra 3: Duplicata de identificador
    corrupted.loc[5, "customer_id"] = corrupted.loc[4, "customer_id"]
    # Regra 4: Status de emprego fora do dominio permitido
    corrupted.loc[6, "employment_status"] = "unknown_status"
    # Regra 5: Utilizacao de credito acima de 1.0
    corrupted.loc[7, "credit_utilization"] = 1.85
    return corrupted


def save_dataframe(df: pd.DataFrame, path: str | Path) -> Path:
    """Persiste DataFrame em CSV garantindo que o diretorio pai exista."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path
