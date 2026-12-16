"""Contrato rigoroso de dados de credito usando Pandera."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd
import pandera.pandas as pa
from pandera.errors import SchemaErrors


class DataContractViolationError(ValueError):
    """Excecao lancada quando um lote viola o contrato de dados em modo estrito."""

    def __init__(self, message: str, failure_cases: pd.DataFrame | None = None) -> None:
        super().__init__(message)
        self.failure_cases = failure_cases


@dataclass
class ValidationResult:
    """Resultado consolidado da validacao de qualidade de dados."""

    passed: bool
    total_rows: int
    failed_cases_count: int
    errors: list[dict[str, Any]] = field(default_factory=list)


def build_credit_schema(
    contracts_cfg: dict[str, Any], include_target: bool = True
) -> pa.DataFrameSchema:
    """Constroi o DataFrameSchema Pandera com regras rigidas de qualidade."""
    min_age = int(contracts_cfg.get("min_age", 18))
    max_age = int(contracts_cfg.get("max_age", 100))
    min_income = float(contracts_cfg.get("min_income", 500.0))
    max_income = float(contracts_cfg.get("max_income", 500000.0))
    min_credit_amount = float(contracts_cfg.get("min_credit_amount", 100.0))
    max_utilization = float(contracts_cfg.get("max_credit_utilization", 1.0))
    allowed_statuses = list(
        contracts_cfg.get(
            "allowed_employment_statuses",
            ["employed", "self_employed", "unemployed", "retired"],
        )
    )

    columns: dict[str, pa.Column] = {
        "customer_id": pa.Column(
            str,
            nullable=False,
            unique=True,
            coerce=True,
            description="Identificador pseudonimizado unico do cliente (sem duplicatas).",
        ),
        "age": pa.Column(
            int,
            nullable=False,
            checks=[
                pa.Check.gt(min_age, error=f"Idade deve ser maior que {min_age}"),
                pa.Check.le(max_age, error=f"Idade deve ser menor ou igual a {max_age}"),
            ],
            coerce=True,
        ),
        "income": pa.Column(
            float,
            nullable=False,
            checks=[
                pa.Check.ge(min_income, error=f"Renda deve ser >= {min_income}"),
                pa.Check.le(max_income, error=f"Renda deve ser <= {max_income}"),
            ],
            coerce=True,
        ),
        "employment_status": pa.Column(
            str,
            nullable=False,
            checks=pa.Check.isin(
                allowed_statuses,
                error=f"Status de emprego deve estar em {allowed_statuses}",
            ),
        ),
        "credit_amount": pa.Column(
            float,
            nullable=False,
            checks=pa.Check.ge(min_credit_amount),
            coerce=True,
        ),
        "credit_utilization": pa.Column(
            float,
            nullable=False,
            checks=pa.Check.in_range(0.0, max_utilization),
            coerce=True,
        ),
        "debt_to_income": pa.Column(
            float,
            nullable=False,
            checks=pa.Check.in_range(0.0, 2.0),
            coerce=True,
        ),
        "existing_loans": pa.Column(
            int,
            nullable=False,
            checks=pa.Check.ge(0),
            coerce=True,
        ),
        "payment_history_score": pa.Column(
            float,
            nullable=False,
            checks=pa.Check.in_range(0.0, 100.0),
            coerce=True,
        ),
    }

    if include_target:
        columns["default"] = pa.Column(
            int,
            nullable=False,
            checks=pa.Check.isin([0, 1]),
            coerce=True,
        )

    return pa.DataFrameSchema(columns=columns, strict=False, coerce=False)


def validate_credit_data(
    df: pd.DataFrame,
    contracts_cfg: dict[str, Any],
    include_target: bool = True,
    raise_on_error: bool = True,
) -> ValidationResult:
    """Executa o contrato de dados com lazy validation e bloqueia ingestao se falhar."""
    schema = build_credit_schema(contracts_cfg, include_target=include_target)
    try:
        schema.validate(df, lazy=True)
        return ValidationResult(
            passed=True,
            total_rows=len(df),
            failed_cases_count=0,
            errors=[],
        )
    except SchemaErrors as exc:
        failure_df = exc.failure_cases
        errors = failure_df.to_dict(orient="records")
        result = ValidationResult(
            passed=False,
            total_rows=len(df),
            failed_cases_count=len(failure_df),
            errors=errors,
        )
        if raise_on_error:
            raise DataContractViolationError(
                f"Contrato de dados violado: {len(failure_df)} falha(s) detectada(s). "
                "Ingestao bloqueada.",
                failure_cases=failure_df,
            ) from exc
        return result
