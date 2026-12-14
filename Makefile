PYTHON ?= python3
RESULTS ?= results

.PHONY: setup lint typecheck test cov bench bench-real plots demo clean

setup:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e ".[dev]"

lint:
	$(PYTHON) -m ruff check src tests

typecheck:
	$(PYTHON) -m mypy

test:
	$(PYTHON) -m pytest --cov=btplanner.verifier --cov-report=term-missing --cov-fail-under=80

cov:
	$(PYTHON) -m pytest --cov=btplanner --cov-report=term-missing

# Offline benchmark with the deterministic MockLLM (what CI runs).
bench:
	$(PYTHON) -m btplanner.bench.tasks --out bench/commands.jsonl
	$(PYTHON) -m btplanner.bench.run --llm mock --out $(RESULTS)/mock
	$(PYTHON) -m btplanner.bench.plot $(RESULTS)/mock

# Real model. Needs ANTHROPIC_API_KEY (or `ant auth login`). Costs money.
bench-real:
	$(PYTHON) -m btplanner.bench.run --llm anthropic --out $(RESULTS)/anthropic
	$(PYTHON) -m btplanner.bench.plot $(RESULTS)/anthropic

plots:
	$(PYTHON) -m btplanner.bench.plot $(RESULTS)/mock

demo:
	$(PYTHON) -m btplanner.cli serve --host 0.0.0.0 --port 8000

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov runs/*.json runs/*.jsonl
