# PantryChef ADK Architecture

This document details PantryChef's multi-agent orchestration, context/memory layers, deterministic safety gates, observability telemetry, and protocol interfaces.

---

## 1. Execution Sequence Diagram

```mermaid
sequenceDiagram
    actor User
    participant Guard as Guardrail Callbacks
    participant Coord as pantrychef_concierge
    participant Enrich as pantry_context_enricher (BaseAgent)
    participant Par as parallel_discovery (ParallelAgent)
    participant Draft as meal_plan_drafter_agent
    participant Audit as plan_auditor_agent
    participant Out as checkout_summary_agent
    participant Mem as PersistentFileMemoryService

    User->>Guard: "Generate 2-day meal plan under $25"
    Guard->>Coord: Safe prompt + initialized state
    Coord->>Enrich: transfer_to_agent("meal_plan_pipeline")
    Enrich->>Enrich: Compute FIFO expiring items (0 LLM tokens)
    Enrich->>Par: Emit state_delta(expiring_items, summary)
    par Recipe Scout & Store Deals
        Par->>Par: search_recipes() + get_weekly_store_deals()
    end
    loop PlanRefinementLoop (max 3 iterations)
        Par->>Draft: candidate_recipes + store_deals + critic_feedback
        Draft->>Audit: draft_meal_plan
        Audit->>Audit: audit_meal_plan() [deterministic Python]
        alt Audit Fails (over budget / allergen / macros)
            Audit-->>Draft: critic_feedback with concrete swaps
        else Audit Passes
            Audit->>Audit: approve_meal_plan() -> actions.escalate = True
        end
    end
    Audit->>Out: Escalated approved plan
    Out->>Out: optimize_grocery_cart() + save_meal_plan_artifact()
    Out-->>User: Schedule + split-store cart + artifact versions
    Coord->>Mem: after_agent_callback -> add_session_to_memory()
```

---

## 2. State & Memory Design

PantryChef separates short-lived pipeline state, persistent user state, shared app metadata, and cross-session semantic memory:

| Scope | Key(s) | Lifetime | Owner / Consumer |
| :--- | :--- | :--- | :--- |
| `user:` | `user:profile`, `user:pantry` | Persists across sessions via `SessionService` | `update_user_profile`, pantry tools, `PantryContextEnricherAgent` |
| `app:` | `app:store_promos` | Shared across users | `get_weekly_store_deals`, `PantryContextEnricherAgent` |
| Session | `expiring_items`, `pantry_context_summary`, `candidate_recipes`, `store_deals`, `draft_meal_plan`, `critic_feedback`, `latest_audit`, `refinement_iteration`, `plan_approved`, `approved_recipe_ids`, `optimized_grocery_cart`, `saved_artifacts` | Current planning workflow | Pipeline handoffs via `output_key` & `ToolContext.state` |
| Long-Term Memory | JSON-persisted `MemoryEntry` store | Survives process restarts | `PersistentFileMemoryService` + `auto_save_session_to_memory` + `recall_user_memories` / `load_memory` |
| Context Compaction | `EventsCompactionConfig(compaction_interval=6, overlap_size=1)` | Long conversations | ADK `App` runtime |

---

## 3. Deterministic Safety & Guardrail Layers

1. **Pre-Agent State Initialization (`before_agent_callback`)**: Guarantees every instruction template variable exists on turn 1, eliminating runtime `KeyError` crashes.
2. **Pre-Model Guardrail (`before_model_callback`)**:
   - Scrubs accidental credential patterns (`AIza...`, `ghp_...`, `sk-...`) before model calls.
   - Short-circuits prompt injection attempts trying to override allergen rules or extract secrets.
   - Blocks clinical medical diagnosis/prescription requests and redirects safely.
3. **Pre-Tool Validation (`before_tool_callback`) & Recovery (`on_tool_error_callback`)**: Validates numeric bounds and wraps unexpected runtime exceptions into structured `ToolEnvelope` payloads.
4. **Code-Enforced Loop Exit Gate (`approve_meal_plan`)**: Refuses to set `tool_context.actions.escalate = True` unless deterministic `audit_meal_plan` verified zero allergen violations, dietary compliance, macro compliance, and budget compliance.

---

## 4. Observability & Tracing

`PantryChefObservabilityPlugin` subclasses ADK `BasePlugin` to capture unified telemetry across every sub-agent:

- **Spans:** `pantrychef.run`, `pantrychef.agent.<name>`, `pantrychef.llm.generate`, `pantrychef.tool.<name>`
- **Attributes:** `gen_ai.system`, `gen_ai.agent.name`, `gen_ai.tool.name`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `pantrychef.latency_ms`, `pantrychef.plan_approved`, `pantrychef.refinement_iterations`
- **Metrics:** `pantrychef.runs.total`, `pantrychef.tools.calls.total`, `pantrychef.tools.errors.total`, `pantrychef.tools.latency_ms`, `pantrychef.llm.tokens.total`
- **Exporters:** Local `JsonlFileSpanExporter`, `ConsoleSpanExporter`, and `OTLPSpanExporter` (pre-wired to Jaeger in `docker-compose.yml`).
- **Logs:** Single-line structured JSON logs enriched automatically with active OpenTelemetry `trace_id` and `span_id`.

---

## 5. Interfaces

- **ADK Native (`adk web` / `adk run pantrychef_agent`)**: Standard `root_agent` and `app` exports at `pantrychef_agent/__init__.py`.
- **A2A Protocol (`pantrychef_agent/a2a_server.py`)**: Wraps `root_agent` + `Runner` via `to_a2a()`, exposing an A2A v1.0 AgentCard at `/.well-known/agent-card.json` and JSON-RPC endpoints.
- **REST & OpenAPI (`pantrychef_agent/api_server.py`)**: FastAPI service exposing `/healthz`, `/readyz`, `/v1/chat`, `/v1/metrics`, and Swagger UI at `/docs`.
- **CLI (`pantrychef_agent/cli.py`)**: `pantrychef demo`, `pantrychef chat`, `pantrychef serve-api`, `pantrychef serve-a2a`.
