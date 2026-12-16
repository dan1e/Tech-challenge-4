"""Testes unitarios dos Data Contracts com Pandera."""

import pytest

from src.contracts.credit_schema import DataContractViolationError, validate_credit_data
from src.data.loader import create_corrupted_batch, generate_synthetic_credit_dataset
from src.utils.config import load_config


def test_valid_reference_data_passes_contract() -> None:
    cfg = load_config()
    df = generate_synthetic_credit_dataset(n_samples=200, random_state=42)
    result = validate_credit_data(df, contracts_cfg=cfg["contracts"], include_target=True)
    assert result.passed is True
    assert result.failed_cases_count == 0
    assert result.total_rows == 200


def test_corrupted_batch_is_blocked_by_contract() -> None:
    cfg = load_config()
    df = generate_synthetic_credit_dataset(n_samples=100, random_state=42)
    corrupted = create_corrupted_batch(df, n_rows=30)

    with pytest.raises(DataContractViolationError) as exc_info:
        validate_credit_data(
            corrupted,
            contracts_cfg=cfg["contracts"],
            include_target=True,
            raise_on_error=True,
        )

    assert exc_info.value.failure_cases is not None
    assert len(exc_info.value.failure_cases) >= 3
