# Contributing to PantryChef ADK Agent

Thank you for your interest in contributing!

## Development Workflow

1. Install dev dependencies:
   ```bash
   make install
   ```
2. Keep all fixtures, examples, and tests **100% synthetic** — never commit API keys, `.env` files, real user data, or proprietary URLs.
3. Before opening a pull request, run all local quality gates:
   ```bash
   make format
   make lint
   make typecheck
   make test
   make eval
   make security-check
   ```

## Coding Standards

- Follow PEP 8 formatting enforced by `ruff` (100-char line length).
- Provide complete type annotations checked by `mypy`.
- Every ADK tool must return a standardized `ToolEnvelope` dictionary and validate its arguments cleanly.
- New orchestration or guardrail features must include deterministic offline tests in `tests/` and scenario coverage in `eval/eval_cases.json`.
