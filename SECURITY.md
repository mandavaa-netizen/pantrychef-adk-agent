# Security Policy

## Public Synthetic-Data Policy

This repository is a **strictly synthetic, educational demonstration** built for public distribution:

- All pantry inventories, recipes, nutritional values, user personas, and grocery store names (`SynthMart`, `PixelFresh`, `ByteGrocer`) are **100% fictional**.
- No real customer data, production services, internal URLs, or credentials are included anywhere in this codebase.
- API keys (`GOOGLE_API_KEY`) must only be provided locally via environment variables or untracked `.env` files (ignored by `.gitignore`).

## Built-In Runtime Guardrails

- **Secret Redaction:** `before_model_callback` automatically scrubs credential-like tokens before forwarding prompts to any LLM.
- **Prompt Injection Defense:** Attempts to override allergen/safety rules or exfiltrate configuration are short-circuited deterministically.
- **Allergen Hard-Blocks:** Both `search_recipes` and `audit_meal_plan` enforce user allergen exclusions in deterministic Python code, and `approve_meal_plan` refuses to exit the refinement loop if any violation exists.
- **CI Hygiene Checks:** `.github/workflows/ci.yml` fails automatically if secret patterns or `.env` files appear in the repository.

## Reporting Issues

If you discover a security concern in this sample project, please open a private report or issue without including any live keys or credentials.
