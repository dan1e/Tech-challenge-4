"""Carregamento centralizado de configuracoes YAML."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path("configs/config.yaml")


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Carrega o arquivo de configuracao YAML do projeto."""
    resolved_path = Path(
        config_path or os.getenv("CONFIG_PATH") or DEFAULT_CONFIG_PATH
    )
    if not resolved_path.exists():
        raise FileNotFoundError(f"Arquivo de configuracao nao encontrado: {resolved_path}")

    with resolved_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)
