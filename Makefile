.PHONY: install lint test train-baseline train-transformer serve docker-up clean

install:
	pip install -e ".[dev]"
	pre-commit install
	python -m spacy download en_core_web_sm

lint:
	ruff check src/ scripts/ tests/
	mypy src/

test:
	pytest tests/ -v --cov=src

train-baseline:
	python scripts/train.py model=baseline

train-transformer:
	python scripts/train.py model=transformer

evaluate:
	python scripts/evaluate.py

serve:
	uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

mlflow-ui:
	mlflow ui --host 0.0.0.0 --port 5000

docker-up:
	docker-compose up --build

docker-down:
	docker-compose down

clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	rm -rf .pytest_cache .mypy_cache .ruff_cache dist build *.egg-info htmlcov
