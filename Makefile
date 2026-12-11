.PHONY: setup test benchmark run clean

setup:
	python3 -m venv .venv
	.venv/bin/pip install -r requirements.txt

test:
	.venv/bin/ruff check .
	.venv/bin/pytest -v

benchmark:
	.venv/bin/python -m benchmarks.load_test

run:
	.venv/bin/uvicorn api.main:app --reload --port 8000

clean:
	rm -rf .pytest_cache .ruff_cache __pycache__
