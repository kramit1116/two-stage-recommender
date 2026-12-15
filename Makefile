.PHONY: install lint type test check data
install:
	pip install -e '.[dev,models,serve]'
lint:
	ruff check src tests scripts
type:
	mypy
test:
	pytest -q
check: lint type test
data:
	python -m tsr.data download --out data/raw
