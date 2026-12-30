# PantryChef ADK Architecture

This document details PantryChef's multi-agent orchestration, **strategic model routing**, **explicit Human-in-the-Loop (HITL) execution stops**, context/memory layers, deterministic safety gates, observability telemetry, and protocol interfaces.

---

## 1. Execution Sequence Diagram (With Model Routing & HITL Pause/Resume)

```mermaid
sequenceDiagram
    actor Human as Human User
    participant Guard as Guardrails + StrategicModelRouter
    participant Coord as pantrychef_concierge [Standard / Fast]
    participant Enrich as pantry_context_enricher [0-Token BaseAgent]
    participant Par as parallel_discovery [Fast Tier]
    participant Draft as meal_plan_drafter_agent [Reasoning Tier]
    participant Audit as plan_auditor_agent [Standard -> Reasoning on Retry]
    participant Out as checkout_summary_agent [Fast Tier]
    participant Mem as PersistentFileMemoryService

    Human->>Guard: "Generate 2-day meal plan under $25"
    Guard->>Coord: Safe prompt + routed model
    Coord->>Enrich: transfer_to_agent("meal_plan_pipeline")
    Enrich->>Enrich: Compute FIFO expiring items (0 LLM tokens)
    Enrich->>Par: Emit state_delta(expiring_items, summary)
    par Fast-Tier Parallel Discovery
        Par->>Par: search_recipes() + get_weekly_store_deals()
    end
    loop PlanRefinementLoop (max 3 iterations)
        Par->>Draft: candidate_recipes + store_deals + critic_feedback
        Draft->>Audit: draft_meal_plan
        Audit->>Audit: audit_meal_plan() [deterministic Python]
        alt Audit Fails (over budget / allergen / macros)
            Audit-->>Draft: critic_feedback (next iteration escalates to Reasoning tier)
        else Audit Passes
            Audit->>Audit: approve_meal_plan() -> actions.escalate = True
        end
    end
    Audit->>Out: Escalated approved plan
    Out->>Out: optimize_grocery_cart() + save_meal_plan_artifact()
    Out->>Out: place_synthetic_grocery_order() -> request_confirmation()
    Out-->>Human: PAUSED (adk_request_confirmation: invocation_id, payload)
    Human->>Out: Resume via /v1/confirm or CLI (confirmed=True / False)
    alt Human Approves
        Out-->>Human: Synthetic Receipt (SYNTH-ORD-...) + Saved Artifacts
    else Human Rejects
        Out-->>Human: Clean Cancellation (No Order Placed) + Saved Artifacts
    end
    Coord->>Mem: after_agent_callback -> add_session_to_memory()
```

---

## 2. Strategic Model Routing Policy

Implemented in `pantrychef_agent/model_router.py` (`StrategicModelRouter`):

1. **Static Role-Based Tiering (Distinct Model Instances per Agent):**
   - **Fast (`gemini-2.5-flash-lite` / `synthetic-fast-lite-v1`):** `recipe_scout_agent`, `store_deals_agent`, `checkout_summary_agent`
   - **Standard (`gemini-2.5-flash` / `synthetic-standard-flash-v1`):** `pantrychef_concierge`, `plan_auditor_agent`
   - **Reasoning (`gemini-2.5-pro` / `synthetic-reasoning-pro-v1`):** `meal_plan_drafter_agent`
2. **Dynamic Runtime Routing (`before_model_callback`):**
   - **Retry Escalation:** When `refinement_iteration >= 1`, `plan_auditor_agent` and `meal_plan_drafter_agent` dynamically route to the `reasoning` tier to resolve deterministic critique feedback.
   - **Constraint-Density Escalation:** High allergy/dietary density (`>= 3` constraints) or tight budget caps (`<= $25` with allergies) automatically escalate planning/auditing requests to `reasoning`.
   - **Cost-Saving Downgrade:** Simple pantry/expiry/memory read queries on `pantrychef_concierge` dynamically downgrade from `standard` to `fast`.
   - Every decision is logged to `state["model_routing_log"]` and exported onto OpenTelemetry `pantrychef.llm.generate` spans.

---

## 3. Native ADK Human-in-the-Loop (HITL) Execution Stops

Implemented via `App(..., resumability_config=ResumabilityConfig(is_resumable=True))` and `pantrychef_agent/tools/hitl_tools.py`:

| HITL Stop Tool | Trigger Policy | Pause Signal | Resume Outcomes |
| :--- | :--- | :--- | :--- |
| `place_synthetic_grocery_order` | Always on checkout (or order >= `PANTRYCHEF_HITL_THRESHOLD_USD`, default `$15`) | `tool_context.request_confirmation(hint, payload)` -> `adk_request_confirmation` event | `confirmed=True` issues synthetic receipt (enforcing optional reviewer `max_spend_usd` cap); `confirmed=False` cancels cleanly |
| `request_budget_override_approval` | Weekly budget cap increase >50% or >= `$100` | `tool_context.request_confirmation(hint, payload)` -> `adk_request_confirmation` event | `confirmed=True` updates `user:profile.weekly_budget_usd`; `confirmed=False` preserves prior cap |

Resume is wired across `PantryChefRuntime.resume_confirmation(...)`, REST `POST /v1/confirm`, CLI `pantrychef demo` / `chat`, and `adk web`.

---

## 4. State & Memory Design

| Scope | Key(s) | Lifetime | Owner / Consumer |
| :--- | :--- | :--- | :--- |
| `user:` | `user:profile`, `user:pantry` | Persists across sessions via `SessionService` | `update_user_profile`, `request_budget_override_approval`, pantry tools |
| `app:` | `app:store_promos` | Shared across users | `get_weekly_store_deals`, `PantryContextEnricherAgent` |
| Session | `expiring_items`, `candidate_recipes`, `store_deals`, `draft_meal_plan`, `critic_feedback`, `latest_audit`, `refinement_iteration`, `plan_approved`, `approved_recipe_ids`, `optimized_grocery_cart`, `saved_artifacts`, `model_routing_log`, `hitl:status`, `synthetic_order_receipt` | Current workflow / resumable invocation | Pipeline handoffs via `output_key` & `ToolContext.state` |
| Long-Term Memory | JSON-persisted `MemoryEntry` store | Survives restarts | `PersistentFileMemoryService` + `auto_save_session_to_memory` + `recall_user_memories` / `load_memory` |
| Compaction & Caching | `EventsCompactionConfig(compaction_interval=6, overlap_size=1)` + `ContextCacheConfig(min_tokens=2048, ttl_seconds=1800)` | Multi-turn & multi-agent transfers | ADK `App` runtime |

---

## 5. Observability & Tracing

`PantryChefObservabilityPlugin` (`BasePlugin`) instruments:
- **Spans:** `pantrychef.run`, `pantrychef.agent.<name>`, `pantrychef.llm.generate`, `pantrychef.tool.<name>`
- **Attributes:** `gen_ai.request.model`, `gen_ai.response.model`, `pantrychef.model.tier`, `pantrychef.model.escalated`, `pantrychef.model.downgraded`, `pantrychef.hitl.paused`, `pantrychef.hitl.status`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `pantrychef.latency_ms`
- **Metrics:** `pantrychef.runs.total`, `pantrychef.tools.calls.total`, `pantrychef.tools.latency_ms`, `pantrychef.llm.tokens.total`, `pantrychef.model.routes.total`, `pantrychef.hitl.events.total`
- **Exporters:** Local `JsonlFileSpanExporter`, `ConsoleSpanExporter`, and `OTLPSpanExporter` (pre-wired to Jaeger in `docker-compose.yml`).
