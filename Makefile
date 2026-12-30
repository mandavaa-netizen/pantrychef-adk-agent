.PHONY: install lint format typecheck test eval demo run-api run-a2a adk-web docker-build security-check clean

PYTHON ?= .venv/bin/python
PYTEST ?= .venv/bin/pytest
RUFF ?= .venv/bin/ruff
MYPY ?= .venv/bin/mypy

install:
	uv venv .venv --python 3.12
	uv pip install --python .venv/bin/python -e ".[dev]"

lint:
	$(RUFF) check pantrychef_agent tests eval deploy
	$(RUFF) format --check pantrychef_agent tests eval deploy

format:
	$(RUFF) format pantrychef_agent tests eval deploy
	$(RUFF) check --fix pantrychef_agent tests eval deploy

typecheck:
	$(MYPY) pantrychef_agent

test:
	$(PYTEST) --cov=pantrychef_agent --cov-report=term-missing

eval:
	$(PYTHON) eval/run_eval.py --model synthetic

demo:
	$(PYTHON) -m pantrychef_agent.cli demo --budget 25

run-api:
	PANTRYCHEF_MODEL=$${PANTRYCHEF_MODEL:-synthetic} $(PYTHON) -m pantrychef_agent.cli serve-api --port 8080

run-a2a:
	PANTRYCHEF_MODEL=$${PANTRYCHEF_MODEL:-synthetic} $(PYTHON) -m pantrychef_agent.cli serve-a2a --port 8081

adk-web:
	.venv/bin/adk web .

docker-build:
	docker build -t pantrychef-adk-agent:local .

security-check:
	@echo "Checking repository for accidental secret patterns..."
	@! grep -rnE "AIza[0-9A-Za-z_-]{30,}|gh[pousr]_[0-9A-Za-z]{30,}|sk-[0-9A-Za-z]{30,}|BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY" pantrychef_agent tests eval deploy .github README.md ARCHITECTURE.md
	@echo "Security pattern check passed."

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov .pantrychef_data
