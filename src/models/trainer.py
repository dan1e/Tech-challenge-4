"""Treinamento do modelo baseline de Credit Scoring (XGBoost / Scikit-Learn)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

NUMERIC_FEATURES = [
    "age",
    "income",
    "credit_amount",
    "credit_utilization",
    "debt_to_income",
    "existing_loans",
    "payment_history_score",
]
CATEGORICAL_FEATURES = ["employment_status"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


@dataclass
class TrainingResult:
    """Metricas e caminho do artefato do modelo baseline treinado."""

    model_path: Path
    metrics: dict[str, float]
    train_rows: int
    val_rows: int


def build_training_pipeline(model_cfg: dict[str, Any]) -> Pipeline:
    """Cria pipeline Scikit-Learn com preprocessamento e XGBClassifier."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )

    params = dict(model_cfg.get("params", {}))
    classifier = XGBClassifier(**params)

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def train_baseline_model(
    reference_df: pd.DataFrame,
    model_path: str | Path,
    model_cfg: dict[str, Any],
    target_column: str = "default",
    random_state: int = 42,
) -> TrainingResult:
    """Treina o modelo baseline no Dataset de Referencia e persiste o artefato."""
    X = reference_df[FEATURE_COLUMNS]
    y = reference_df[target_column]

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=random_state,
        stratify=y,
    )

    pipeline = build_training_pipeline(model_cfg)
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_val)
    y_prob = pipeline.predict_proba(X_val)[:, 1]

    metrics = {
        "accuracy": round(float(accuracy_score(y_val, y_pred)), 4),
        "precision": round(float(precision_score(y_val, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_val, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_val, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_val, y_prob)), 4),
    }

    output_path = Path(model_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, output_path)

    return TrainingResult(
        model_path=output_path,
        metrics=metrics,
        train_rows=len(X_train),
        val_rows=len(X_val),
    )
