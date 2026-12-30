# PantryChef ADK Agent

> **Track:** Concierge Agents  
> **Stack:** Google ADK (Python 2.x) · A2A Protocol · OpenTelemetry · FastAPI · Docker · GitHub Actions CI/CD  
> **Notice:** 100% synthetic/toy demonstration project. Uses only fictional pantry fixtures, recipes, and mock neighborhood stores (`SynthMart`, `PixelFresh`, `ByteGrocer`). Contains zero internal code, production/customer data, internal URLs, or committed API keys.

---

## Problem & Solution

**Problem:** Household meal planning is tedious and fragmented. People routinely forget perishable ingredients sitting in their fridge (causing food waste), struggle to simultaneously juggle dietary restrictions, allergies, and daily nutrition targets, and overspend by buying unoptimized grocery carts without comparing neighborhood promotions.

**Solution:** **PantryChef** is a multi-agent **Concierge Agent** built with the [Google Agent Development Kit (ADK)](https://google.github.io/adk-docs/) and the [Agent2Agent (A2A) Protocol](https://a2a-protocol.org/latest/). It tracks synthetic pantry inventory with FIFO expiration priority, remembers user allergies and budgets across conversations, runs parallel recipe and store-deal discovery, iteratively critiques and refines meal plans inside a deterministic audit loop until zero-allergen and budget rules are guaranteed, and outputs an optimized split-store shopping list plus downloadable Markdown/JSON artifacts.

---

## Multi-Agent Architecture

```mermaid
flowchart TD
    U["User / A2A Client / REST API"] --> G["Safety & Policy Guardrails<br/>(before_model / before_tool / on_tool_error)"]
    G --> RC["pantrychef_concierge<br/>(Root Coordinator LlmAgent)"]
    RC <--> MEM["PersistentFileMemoryService<br/>(Cross-Session Recall)"]
    RC <--> SESS["SessionService<br/>(SQLite / InMemory + Scoped State)"]

    RC -->|"transfer_to_agent"| SEQ["meal_plan_pipeline (SequentialAgent)"]

    subgraph Pipeline["Multi-Agent Meal Planning Pipeline"]
        direction TB
        E["1. pantry_context_enricher<br/>(Custom BaseAgent — 0 LLM tokens)"]
        E --> PAR["2. parallel_discovery (ParallelAgent)"]
        PAR --> RS["recipe_scout_agent<br/>(FIFO & Allergen-Safe Search)"]
        PAR --> SD["store_deals_agent<br/>(SynthMart / PixelFresh / ByteGrocer)"]
        RS --> LOOP["3. plan_refinement_loop (LoopAgent, max=3)"]
        SD --> LOOP
        LOOP --> D["meal_plan_drafter_agent"]
        D --> A["plan_auditor_agent<br/>(Deterministic audit_meal_plan + approve_meal_plan escalate gate)"]
        A -->|"Failed audit: critique feedback"| D
        A -->|"Passed audit: escalate=True"| C["4. checkout_summary_agent<br/>(Split-Store Cart + ADK Artifact Export)"]
    end

    Pipeline -.->|"Spans, Metrics & Structured Logs"| OTEL["PantryChefObservabilityPlugin<br/>(OpenTelemetry -> JSONL / Console / OTLP Jaeger)"]
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for sequence diagrams, state schemas, and design tradeoffs.

---

## Evaluation Criteria Alignment

| Evaluation Area | How PantryChef Implements It | Key Files |
| :--- | :--- | :--- |
| **Tool & Interface Design** | 12+ strongly-typed ADK tools returning uniform `ToolEnvelope` schemas (`status`, `tool`, `data`, `error`, `hint`), Pydantic domain validation, `ToolContext` state & artifact export, **A2A Protocol server (`to_a2a`)** publishing `/.well-known/agent-card.json`, **FastAPI OpenAPI REST API**, CLI (`pantrychef`), and native `adk web` / `adk run` discovery. | `pantrychef_agent/tools/`, `models.py`, `a2a_server.py`, `api_server.py`, `cli.py` |
| **Context & Memory** | Multi-tier state scoping (`user:profile`, `user:pantry`, `app:store_promos`, session pipeline keys), pluggable `SessionService` (In-Memory & SQLite `DatabaseSessionService`), custom **`PersistentFileMemoryService(BaseMemoryService)`** persisting across restarts, automatic `after_agent_callback` session archival, `recall_user_memories` + `load_memory`, ADK `EventsCompactionConfig`, and a zero-LLM `PantryContextEnricherAgent`. | `pantrychef_agent/memory/persistent_memory.py`, `app_factory.py`, `callbacks/guardrails.py` |
| **Orchestration & Logic** | Hybrid multi-agent workflow combining `LlmAgent` Coordinator + `SequentialAgent` + custom zero-token `BaseAgent` + `ParallelAgent` + `LoopAgent` with a **code-enforced escalation gate** (`approve_meal_plan` refuses `escalate=True` unless deterministic `audit_meal_plan` passes!), plus prompt-injection, secret-redaction, and medical-scope guardrails. | `pantrychef_agent/agent.py`, `tools/audit_tools.py`, `callbacks/guardrails.py` |
| **Observability & Tracing** | Real OpenTelemetry `TracerProvider` & `MeterProvider` supporting JSONL, Console, and OTLP/HTTP (Jaeger), custom ADK **`PantryChefObservabilityPlugin(BasePlugin)`** emitting per-run/agent/LLM/tool spans, GenAI token & latency metrics, trace-correlated JSON logs, `/v1/metrics` endpoint, and deterministic trajectory evaluation harness (`eval/run_eval.py`). | `pantrychef_agent/observability/`, `eval/run_eval.py`, `eval/eval_cases.json` |
| **Infrastructure & CI/CD** | Clone-ready root repository (`pyproject.toml`, `Makefile`), multi-stage non-root `Dockerfile` with `HEALTHCHECK`, `docker-compose.yml` with Jaeger OTel UI, GitHub Actions `ci.yml` (Ruff, Mypy, Pytest + coverage, trajectory eval gate, secret hygiene scan, Docker smoke test), `cd.yml` (Workload Identity Federation), Cloud Run manifest, Vertex AI Agent Engine deploy script, and Terraform IaC. | `Dockerfile`, `docker-compose.yml`, `.github/workflows/`, `deploy/` |

---

## Quickstart

### 1. Clone & Install

```bash
git clone https://github.com/mandavaa-netizen/pantrychef-adk-agent.git
cd pantrychef-adk-agent

# Using uv (recommended)
make install
```

### 2. Zero-Key Offline Demo (Runs Immediately!)

PantryChef includes a deterministic offline `SyntheticDemoLlm(BaseLlm)` so you can execute the **entire real ADK multi-agent pipeline**—including parallel scouting, a real 2-iteration `LoopAgent` budget critique-and-refine cycle, deterministic escalation, artifact export, cross-session memory recall, and OpenTelemetry JSONL trace export—with **no API key required**:

```bash
make demo
```

### 3. Run with Live Gemini (Google AI Studio or Vertex AI)

Copy `.env.example` to `.env` (never commit `.env`) and add your Gemini API key:

```bash
cp .env.example .env
# Edit .env and set GOOGLE_API_KEY=... (or GOOGLE_GENAI_USE_VERTEXAI=TRUE)

# Launch Google ADK interactive Web UI (discovers pantrychef_agent/ automatically)
make adk-web

# Or run a single CLI prompt against Gemini
.venv/bin/pantrychef chat "Generate a 2-day vegetarian meal plan under $30"
```

### 4. Run REST API, A2A Server, and Jaeger Trace UI

```bash
# Option A: Local servers (synthetic or live Gemini)
make run-api   # FastAPI OpenAPI docs at http://localhost:8080/docs
make run-a2a   # A2A AgentCard at http://localhost:8081/.well-known/agent-card.json

# Option B: Full observability stack with Jaeger via Docker Compose
docker compose up --build
# - PantryChef API : http://localhost:8080/docs
# - PantryChef A2A : http://localhost:8081/.well-known/agent-card.json
# - Jaeger UI      : http://localhost:16686
```

---

## Testing, Linting & Trajectory Evaluation

```bash
make lint            # Ruff lint & format check
make typecheck       # Mypy static type verification
make test            # Unit, integration, OTel, SQLite session, A2A & API tests with coverage
make eval            # Deterministic multi-agent trajectory & guardrail evaluation gate
make security-check  # Verify no accidental secret patterns exist
```

---

## Deployment Templates

Strictly parameterized deployment templates (no hardcoded projects or credentials) live under [`deploy/`](deploy/):

- **Cloud Run:** [`deploy/cloudrun.yaml`](deploy/cloudrun.yaml)
- **Terraform (Artifact Registry + Cloud Run v2 + Least-Privilege SA):** [`deploy/terraform/`](deploy/terraform/)
- **Vertex AI Agent Engine:** [`deploy/deploy_agent_engine.py`](deploy/deploy_agent_engine.py)
- **GitHub Actions CD (Workload Identity Federation):** [`.github/workflows/cd.yml`](.github/workflows/cd.yml)

---

## Security & Synthetic-Data Policy

See [SECURITY.md](SECURITY.md). This project is strictly synthetic and public-safe: all recipes, pantry stocks, and neighborhood store prices are fabricated fixtures, `.env` is excluded by `.gitignore`, secret-pattern hygiene is verified in CI, and user inputs are filtered by `before_model_callback` guardrails.
