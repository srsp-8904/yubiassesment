PY ?= python3

.PHONY: run test bench docker-build docker-run clean

run:
	PYTHONPATH=src $(PY) -m yubi_pricer demo

test:
	PYTHONPATH=src $(PY) -m pytest

bench:
	PYTHONPATH=src $(PY) -m yubi_pricer benchmark --sizes 10000 100000 --json docs/benchmark_results.json

docker-build:
	docker build -t yubi-pricer .

docker-run: docker-build
	docker run --rm yubi-pricer

clean:
	rm -rf out .pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
