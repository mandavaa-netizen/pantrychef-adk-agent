# PantryChef ADK Agent

> **Track:** Concierge Agents  
> **Stack:** Google ADK (Python 2.x) · Strategic Model Routing · Native ADK Human-in-the-Loop (HITL) · A2A Protocol · OpenTelemetry · FastAPI · Docker · GitHub Actions CI/CD  
> **Notice:** 100% synthetic/toy demonstration project. Uses only fictional pantry fixtures, recipes, and mock neighborhood stores (`SynthMart`, `PixelFresh`, `ByteGrocer`). Contains zero internal code, production/customer data, internal URLs, or committed API keys.

---

## Problem & Solution

**Problem:** Household meal planning is tedious and fragmented. People routinely forget perishable ingredients sitting in their fridge (causing food waste), struggle to simultaneously juggle dietary restrictions, allergies, and daily nutrition targets, and overspend by buying unoptimized grocery carts without comparing neighborhood promotions.

**Solution:** **PantryChef** is a multi-agent **Concierge Agent** built with the [Google Agent Development Kit (ADK)](https://google.github.io/adk-docs/) and the [Agent2Agent (A2A) Protocol](https://a2a-protocol.org/latest/). It tracks synthetic pantry inventory with FIFO expiration priority, remembers user allergies and budgets across conversations, **strategically routes each agent and runtime request across tiered models (`fast` / `standard` / `reasoning`)**, runs parallel recipe and store-deal discovery, iteratively critiques and refines meal plans inside a deterministic audit loop, and **explicitly pauses execution at native ADK Human-in-the-Loop (HITL) stops** (`ResumabilityConfig` + `request_confirmation`) before placing any synthetic grocery order or raising high spending caps.

---

## Multi-Agent Architecture

```mermaid
flowchart TD
    U["User / A2A Client / REST API"] --> G["Safety Guardrails + Dynamic Model Router<br/>(before_model / before_tool / on_tool_error)"]
    G --> RC["pantrychef_concierge<br/>(Standard Tier -> Fast on simple reads)"]
    RC <--> MEM["PersistentFileMemoryService<br/>(Cross-Session Recall)"]
    RC <--> SESS["SessionService<br/>(SQLite / InMemory + Scoped State)"]
    RC -.->|"High Budget Override"| HITL2["HITL Stop: request_budget_override_approval<br/>(ADK request_confirmation -> Pause/Resume)"]

    RC -->|"transfer_to_agent"| SEQ["meal_plan_pipeline (SequentialAgent)"]

    subgraph Pipeline["Multi-Agent Meal Planning Pipeline (Resumable ADK App)"]
        direction TB
        E["1. pantry_context_enricher<br/>(Custom BaseAgent — 0 LLM tokens)"]
        E --> PAR["2. parallel_discovery (ParallelAgent)"]
        PAR --> RS["recipe_scout_agent<br/>(Fast Tier: gemini-2.5-flash-lite)"]
        PAR --> SD["store_deals_agent<br/>(Fast Tier: gemini-2.5-flash-lite)"]
        RS --> LOOP["3. plan_refinement_loop (LoopAgent, max=3)"]
        SD --> LOOP
        LOOP --> D["meal_plan_drafter_agent<br/>(Reasoning Tier: gemini-2.5-pro)"]
        D --> A["plan_auditor_agent<br/>(Standard -> Dynamically Reasoning on Retry)"]
        A -->|"Failed audit: critique feedback"| D
        A -->|"Passed audit: escalate=True"| C["4. checkout_summary_agent<br/>(Fast Tier: Split-Store Cart + Artifacts)"]
        C --> HITL1["5. HITL Execution Stop: place_synthetic_grocery_order<br/>(ADK request_confirmation -> Pause until Approve / Reject)"]
    end

    Pipeline -.->|"Spans, Routing Tiers, HITL Events & JSON Logs"| OTEL["PantryChefObservabilityPlugin<br/>(OpenTelemetry -> JSONL / Console / OTLP Jaeger)"]
```

---

## Strategic Model Routing & Human-in-the-Loop Governance

### Strategic Model Routing (`pantrychef_agent/model_router.py`)
Rather than sharing a single monolithic model instance across all agents, [`StrategicModelRouter`](pantrychef_agent/model_router.py) assigns distinct tier models per role and dynamically escalates or downgrades at runtime inside `before_model_callback`:

| Tier | Default Gemini Model | Offline Synthetic Model | Assigned Agents & Dynamic Triggers |
| :--- | :--- | :--- | :--- |
| **Fast** | `gemini-2.5-flash-lite` | `synthetic-fast-lite-v1` | `recipe_scout_agent`, `store_deals_agent`, `checkout_summary_agent`, plus **dynamic downgrade** of `pantrychef_concierge` on simple pantry/memory read queries |
| **Standard** | `gemini-2.5-flash` | `synthetic-standard-flash-v1` | `pantrychef_concierge`, `plan_auditor_agent` (first-pass auditing) |
| **Reasoning** | `gemini-2.5-pro` | `synthetic-reasoning-pro-v1` | `meal_plan_drafter_agent`, plus **dynamic escalation** on `LoopAgent` refinement retries (`iteration >= 1`), tight budgets (`<= $25`) with allergies, or high constraint density |

Every routing choice is recorded in `state["model_routing_log"]`, exported on OpenTelemetry `pantrychef.llm.generate` spans (`pantrychef.model.tier`, `pantrychef.model.escalated`, `gen_ai.request.model`), and aggregated in `/v1/metrics`.

### Explicit Human-in-the-Loop (HITL) Execution Stops (`pantrychef_agent/tools/hitl_tools.py`)
The ADK `App` is configured with `ResumabilityConfig(is_resumable=True)`, enabling real execution pauses via `tool_context.request_confirmation(...)` (`adk_request_confirmation`):
1. **Checkout Approval Stop (`place_synthetic_grocery_order`):** After optimizing the split-store cart and exporting plan artifacts, the pipeline **halts execution** and returns a structured `pending_confirmation` payload (`invocation_id`, `confirmation_call_id`, total cost, stores, delivery window). Execution resumes only after explicit human approval (`confirmed=True` -> deterministic synthetic receipt `SYNTH-ORD-...` with optional `max_spend_usd` cap enforcement) or rejection (`confirmed=False` -> clean cancellation, zero order placed).
2. **High-Impact Budget Override Stop (`request_budget_override_approval`):** Raising the user's weekly spending cap by >50% or >= `$100` pauses execution for explicit human sign-off before mutating `user:profile`.
3. **Full Surface Support:** Resume via `runtime.resume_confirmation(...)`, REST `POST /v1/confirm`, interactive CLI prompt (`pantrychef demo --decision approve|reject|prompt`), or `adk web`'s built-in confirmation UI.

See [ARCHITECTURE.md](ARCHITECTURE.md) for sequence diagrams, state schemas, and design tradeoffs.

---

## Evaluation Criteria Alignment

| Evaluation Area | How PantryChef Implements It | Key Files |
| :--- | :--- | :--- |
| **Tool & Interface Design** | 15 strongly-typed ADK tools returning uniform `ToolEnvelope` schemas (`status`, `tool`, `data`, `error`, `hint`), Pydantic domain validation, `ToolContext` state & artifact export, **A2A Protocol server (`to_a2a`)** publishing `/.well-known/agent-card.json`, **FastAPI OpenAPI REST API** (including `/v1/confirm`), CLI (`pantrychef`), and native `adk web` / `adk run` discovery. | `pantrychef_agent/tools/`, `models.py`, `a2a_server.py`, `api_server.py`, `cli.py` |
| **Context & Memory** | Multi-tier state scoping (`user:profile`, `user:pantry`, `app:store_promos`, session pipeline keys), pluggable `SessionService` (In-Memory & SQLite `DatabaseSessionService`), custom **`PersistentFileMemoryService(BaseMemoryService)`** persisting across restarts, automatic `after_agent_callback` session archival, `recall_user_memories` + `load_memory`, ADK `EventsCompactionConfig` + `ContextCacheConfig`, and zero-LLM `PantryContextEnricherAgent`. | `pantrychef_agent/memory/persistent_memory.py`, `app_factory.py`, `callbacks/guardrails.py` |
| **Orchestration & Logic** | Hybrid multi-agent workflow (`LlmAgent` Coordinator + `SequentialAgent` + zero-LLM `BaseAgent` + `ParallelAgent` + `LoopAgent` with deterministic `escalate=True` gate), **Strategic Tiered & Dynamic Model Routing** (`fast`/`standard`/`reasoning` + complexity/retry escalation), **Explicit Resumable ADK HITL Execution Stops** (`ResumabilityConfig` + `request_confirmation`), and prompt-injection/secret/medical guardrails. | `pantrychef_agent/agent.py`, `model_router.py`, `tools/hitl_tools.py`, `tools/audit_tools.py`, `callbacks/guardrails.py` |
| **Observability & Tracing** | Real OpenTelemetry `TracerProvider` & `MeterProvider` supporting JSONL, Console, and OTLP/HTTP (Jaeger), custom ADK **`PantryChefObservabilityPlugin(BasePlugin)`** emitting per-run/agent/LLM/tool spans, model routing tier & HITL event metrics, trace-correlated JSON logs, `/v1/metrics`, and 7-scenario deterministic trajectory evaluation harness (`eval/run_eval.py`). | `pantrychef_agent/observability/`, `eval/run_eval.py`, `eval/eval_cases.json` |
| **Infrastructure & CI/CD** | Clone-ready root repository (`pyproject.toml`, `Makefile`), multi-stage non-root `Dockerfile` with `HEALTHCHECK`, `docker-compose.yml` with Jaeger OTel UI, GitHub Actions `ci.yml` (Ruff, Mypy, Pytest + coverage, trajectory eval gate, secret hygiene scan, Docker smoke test), `cd.yml` (Workload Identity Federation), Cloud Run manifest, Vertex AI Agent Engine script, and Terraform IaC. | `Dockerfile`, `docker-compose.yml`, `.github/workflows/`, `deploy/` |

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

PantryChef's offline `SyntheticDemoLlm` supports all three model routing tiers (`synthetic-fast-lite-v1`, `synthetic-standard-flash-v1`, `synthetic-reasoning-pro-v1`) and full HITL pause-and-resume with **no API key required**:

```bash
make demo
# Or test the HITL rejection branch:
.venv/bin/pantrychef demo --budget 25 --decision reject
```

### 3. Run with Live Gemini (Google AI Studio or Vertex AI)

Copy `.env.example` to `.env` (never commit `.env`) and add your Gemini API key:

```bash
cp .env.example .env
# Edit .env and set GOOGLE_API_KEY=... (or GOOGLE_GENAI_USE_VERTEXAI=TRUE)

# Launch Google ADK interactive Web UI (with native HITL confirmation dialogs)
make adk-web

# Or run a single CLI prompt against tiered Gemini models
.venv/bin/pantrychef chat "Generate a 2-day vegetarian meal plan under $30"
```

### 4. Run REST API (`/v1/chat` + `/v1/confirm`), A2A Server, and Jaeger Trace UI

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
make test            # Unit, integration, routing, HITL, OTel, SQLite, A2A & API tests + coverage
make eval            # 7-scenario deterministic trajectory, routing & HITL evaluation gate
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
