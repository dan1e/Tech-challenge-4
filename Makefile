.PHONY: install lint test stage1 stage2 stage3 pipeline mlflow-ui clean

install:
	poetry install

lint:
	poetry run ruff check src pipelines tests

format:
	poetry run ruff format src pipelines tests

test:
	poetry run pytest

stage1:
	poetry run python -m pipelines.stage1_validation_and_train

stage2:
	poetry run python -m pipelines.stage2_drift_detection

stage3:
	poetry run python -m pipelines.stage3_observability

pipeline:
	poetry run python -m pipelines.run_all

mlflow-ui:
	poetry run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

clean:
	rm -rf .pytest_cache .ruff_cache mlruns mlartifacts logs/*.log
