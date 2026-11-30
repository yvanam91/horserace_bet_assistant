# PMU.fr Lot 1 V1.2 (Refonte UX Streamlit, Recommandation 3 Niveaux & Copilote IA) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upgrade the Streamlit « Analyse de course » tab to a full-width 6-block vertical layout with 3-tier recommendations (`OPPORTUNITE` / `TICKET_PLAISIR` / `A_EVITER`), always-computed Quinté+/Super Pick 5 tickets, explicit winning payout vs expected return metrics, and an auto-generated `gemini-4-argon` race briefing + strictly-bounded tool-calling mini-chat.

**Architecture:** Extend `core/schemas.py`, `core/betting/decision.py`, and `core/tools.py` with backward-compatible tiered recommendation and conditional payout fields without altering strict ROI backtest accounting; add a pure-Python `core/llm/race_analyst.py` module calling `google-genai >= 3.5.0` Interactions API (`store=False`, `model="gemini-4-argon"`) with 3-layer domain/prompt-injection guardrails and read-only tool calling (`explain_runner`, `simulate_ticket`, `get_domain_insight`); keep `app/streamlit_app.py` strictly presentation-only.

**Tech Stack:** Python 3.12+, Pydantic v2, Streamlit, `google-genai>=3.5.0` (Interactions API, May-2026 `steps` schema), pytest (`-W error`).

**Spec:** `docs/superpowers/specs/2026-11-30-streamlit-v12-llm-ux-design.md`

## Global Constraints

- Gemini model default: `DEFAULT_GEMINI_MODEL = "gemini-4-argon"` (overrideable via `GEMINI_MODEL` env var); never use deprecated `gemini-2.5-*` / `gemini-2.0-*` / `gemini-1.5-*` models.
- Gemini SDK: `google-genai>=3.5.0` using `client.interactions.create(..., store=False)` (never `google-generativeai`, never `store=True`).
- Secret file: create `.env` once with `GEMINI_API_KEY=` placeholder, add `.env` to `.gitignore`, NEVER read `.env` in any agent tool after creation, NEVER log or display the API key in UI or exceptions.
- Strict backtest isolation: `Recommendation.bet_type` MUST remain `"NO_BET"` for both `TICKET_PLAISIR` and `A_EVITER` so `core/backtest/evaluator.py` counts ONLY `OPPORTUNITE` bets in ROI backtests.
- Strict decoupling: zero `streamlit` imports anywhere in `core/` (including `core/llm/`); `app/streamlit_app.py` stays thin presentation layer (no imports from `core.models`, `core.betting`, `core.features`, `core.ingestion`, `core.backtest`, `lightgbm`, `shap`, `scipy`, `sklearn`).
- Exact vertical order in Tab 1 (« Analyse de course »), all full-width stacked: (1) Configuration du programme → (2) Recommandation & Avis de l'IA (+ mini-chat) → (3) Détail cheval sélectionné → (4) Simulateur de ticket → (5) Tableau des partants → (6) Trace complète de décision.
- All tests run with `.venv/bin/pytest -v -W error` (zero warnings).

## Review Focus

1. **Missing / blank `GEMINI_API_KEY` or transient Gemini API failure:** Streamlit must render the full race analysis cleanly with an informative banner instead of crashing or leaking secrets/tracebacks (pinned in Task 2 & Task 3 tests).
2. **Off-topic / prompt-injection user message in mini-chat:** System instruction + `<USER_MESSAGE>` framing + input length cap (`600` chars) + turn cap (`12` messages) + tool whitelist must bound behavior strictly to the loaded race; unknown tool names or bad tool args returned by the model must return structured error dicts instead of crashing (pinned in Task 2 tests).
3. **Race supporting BOTH Quinté+ and Super Pick 5, or Q+/SP5 disabled on `T2` on an `A_EVITER` race:** `recommendation.event_tickets` must still populate valid structured tickets within `budget_eur` while `BetCandidate` trace keeps `DISABLED_ON_T2` compatibility and `recommendation.bet_type` stays `"NO_BET"` (pinned in Task 1 tests).
4. **Zero-probability or ineligible ticket (`p_hit == 0.0`):** `estimated_win_payout` must cleanly equal `0.0` with no `ZeroDivisionError` or `NaN`/`inf` (pinned in Task 1 tests).
5. **Streamlit reruns on runner dropdown or ticket simulator changes:** Auto-generated AI briefing must be cached in `st.session_state` by `(race_id, mode, budget_eur)` so UI interactions never trigger duplicate Gemini API calls, and chat history must reset when switching race or mode (pinned in Task 3 verification).

---

## File Structure

- **Modify:** `core/schemas.py` — Add `RecommendationTier`, `SuggestedTicket`, and optional backward-compatible fields (`estimated_win_payout`, `tier`, `pleasure_ticket`, `event_tickets`).
- **Modify:** `core/betting/decision.py` — Compute `estimated_win_payout`, implement 3-tier `OPPORTUNITE` / `TICKET_PLAISIR` / `A_EVITER` evaluation and always-present `event_tickets` for Q+/SP5 races.
- **Modify:** `core/tools.py` — Populate `estimated_win_payout` in `simulate_ticket()` and pass `readability_score` in `analyze_race()` `eval_meta`.
- **Modify:** `pyproject.toml`, `.gitignore` — Add `google-genai>=3.5.0` dependency and ignore `.env`.
- **Create:** `.env` — Empty template with `GEMINI_API_KEY=` (created once, never read again).
- **Create:** `core/llm/__init__.py`, `core/llm/race_analyst.py` — Decoupled Gemini `gemini-4-argon` briefing & tool-calling mini-chat module with 3-layer guardrails.
- **Modify:** `app/streamlit_app.py` — Full-width 6-block stacked Tab 1 layout, 3-tier banner, dedicated Q+/SP5 card, auto-cached AI briefing + bounded mini-chat, clarified simulator/trace payout labels.
- **Modify / Create Tests:** `tests/test_betting_decision.py`, `tests/test_tools_and_decoupling.py`, `tests/test_llm_race_analyst.py`.

---

### Task 1: Schemas, 3-Tier Decision Logic, Mandatory Q+/SP5 Event Tickets & `estimated_win_payout`

**Files:**
- Modify: `core/schemas.py:15-155`
- Modify: `core/betting/decision.py:310-335,460-545,750-940`
- Modify: `core/tools.py:580-605,910-965`
- Test: `tests/test_betting_decision.py`, `tests/test_tools_and_decoupling.py`

**Interfaces:**
- Consumes: `RaceSimulator.evaluate_ticket_returns`, `HIT_RATE_GUARDRAILS`, `BASE_STAKES`, `FLEXI_OPTIONS`.
- Produces:
  - `RecommendationTier = Literal["OPPORTUNITE", "TICKET_PLAISIR", "A_EVITER"]`
  - `SuggestedTicket(bet_type, selection_label, bases, associes, flexi, ticket_cost, p_hit, p_hit_breakdown, estimated_win_payout, expected_payout, expected_roi, reason)`
  - `Recommendation.tier`, `Recommendation.estimated_win_payout`, `Recommendation.pleasure_ticket`, `Recommendation.event_tickets`
  - `BetCandidate.estimated_win_payout`, `TicketSimulation.estimated_win_payout`

- [ ] **Step 1: Write failing tests in `tests/test_betting_decision.py` and `tests/test_tools_and_decoupling.py`**

Add tests covering:
1. `test_three_tier_recommendation_opportunite_pleasure_and_a_eviter`:
   - Strict ROI qualifying race → `rec.tier == "OPPORTUNITE"`, `rec.bet_type != "NO_BET"`, `rec.pleasure_ticket is None`, `rec.estimated_win_payout > 0`.
   - Readable race (`readability_score >= 0.12`) where strict ROI fails (`ev_margin` too high or families in `disabled_bet_types`) but a non-event family hits `p_hit >= HIT_RATE_GUARDRAILS[bt]` and `expected_roi >= -0.20` → `rec.tier == "TICKET_PLAISIR"`, `rec.bet_type == "NO_BET"` (strict backtest invariant!), `rec.pleasure_ticket is not None`, `rec.pleasure_ticket.ticket_cost <= max(3.0, round(0.5 * budget))`, `rec.pleasure_ticket.estimated_win_payout == pytest.approx(rec.pleasure_ticket.expected_payout / rec.pleasure_ticket.p_hit, rel=1e-3)`.
   - Unreadable flat race (`uniform win_probs`, `readability_score == 0.0 < 0.12`) → `rec.tier == "A_EVITER"`, `rec.bet_type == "NO_BET"`, `rec.pleasure_ticket is None`.
2. `test_event_tickets_always_populated_for_quinte_and_pick5_even_when_a_eviter_or_disabled`:
   - 12-runner flat race with `is_quinte=True, is_pick5=True` and `disabled_bet_types={"E_QUINTE_PLUS", "SUPER_PICK_5", ...}` (all disabled):
   - Assert `rec.tier == "A_EVITER"`, `rec.bet_type == "NO_BET"`, `{t.bet_type for t in rec.event_tickets} == {"E_QUINTE_PLUS", "SUPER_PICK_5"}`, each ticket has `ticket_cost <= budget_eur`, non-empty `bases`, `p_hit > 0`, `estimated_win_payout > 0`, and `BetCandidate` rows for disabled families still keep `status == "DISABLED_ON_T2"` and `bases == []`.
3. `test_simulate_ticket_estimated_win_payout_matches_single_odds_and_handles_zero_p_hit` (in `tests/test_tools_and_decoupling.py`):
   - Single `E_SIMPLE_GAGNANT` runner at odds `3.8` for `1.0` € → `sim.estimated_win_payout == pytest.approx(3.8, rel=1e-3)` and `sim.expected_payout == pytest.approx(sim.p_hit * 3.8, rel=1e-3)`.
   - Ineligible ticket (`p_hit == 0.0`) → `sim.estimated_win_payout == 0.0` (no `ZeroDivisionError`).

- [ ] **Step 2: Run new tests to verify they fail**

Run: `.venv/bin/pytest tests/test_betting_decision.py -k "three_tier or event_tickets" tests/test_tools_and_decoupling.py -k "estimated_win_payout" -v`
Expected: FAIL (`AttributeError` / missing fields `tier`, `pleasure_ticket`, `event_tickets`, `estimated_win_payout`).

- [ ] **Step 3: Implement schema extensions in `core/schemas.py`**

Add `RecommendationTier`, `SuggestedTicket`, and optional default fields on `BetCandidate`, `Recommendation`, and `TicketSimulation` matching Section 4.1 of the spec.

- [ ] **Step 4: Implement 3-tier evaluation, mandatory Q+/SP5 `event_tickets`, and `estimated_win_payout` in `core/betting/decision.py` and `core/tools.py`**

In `core/betting/decision.py`:
- Add `estimated_win_payout: float` to `_EvaluatedTicket` (`round(expected_payout / p_hit, 4) if p_hit > 0.0 else 0.0`) and propagate to `BetCandidate` and `Recommendation`.
- Add helper `_compute_readability_from_probs(probs: Sequence[float]) -> float` (`1.0 - H / log(N)`).
- Add helper `_select_best_event_tickets(...) -> list[SuggestedTicket]` for `("E_QUINTE_PLUS", "SUPER_PICK_5")`: if eligible (`is_quinte`/`is_pick5`, `nb_partants >= 10`, `len(odds_map) >= 5`), reuse the `OPPORTUNITE` winner if matching, else enumerate in `budget_eur` and pick best ticket (`p_hit >= HIT_RATE_GUARDRAILS[bt]` maximizing `(expected_roi, p_hit)`, fallback maximizing `(p_hit, expected_roi)`).
- Add helper `_select_pleasure_ticket(...) -> SuggestedTicket | None`: called when no strict ROI `OPPORTUNITE` qualifies; checks `readability_score >= 0.12`; computes reduced budget `pleasure_budget = min(budget_eur, max(1.0, round(0.5 * budget_eur)))` (using `max(pleasure_budget, BASE_STAKES[bt])` when `BASE_STAKES[bt] <= budget_eur`); evaluates `("E_COUPLE_PLACE", "E_DEUX_SUR_QUATRE", "E_SIMPLE_PLACE", "E_COUPLE_GAGNANT", "E_SIMPLE_GAGNANT")` regardless of `disabled_bet_types`; filters `p_hit >= HIT_RATE_GUARDRAILS[bt]` and `expected_roi >= -0.20`; selects max `expected_roi + 0.25 * p_hit`.
- Set `Recommendation.tier` (`"OPPORTUNITE"` / `"TICKET_PLAISIR"` / `"A_EVITER"`), keeping `bet_type="NO_BET"` for non-`OPPORTUNITE` tiers.

In `core/tools.py`:
- Compute `readability_score` before `decision_engine.evaluate_race(...)` and pass `"readability_score": readability_score` in `eval_meta`.
- Compute `estimated_win_payout = round(expected_payout / p_hit, 4) if p_hit > 0.0 else 0.0` in `simulate_ticket()`.

- [ ] **Step 5: Run tests and verify zero regressions**

Run: `.venv/bin/pytest tests/test_betting_decision.py tests/test_tools_and_decoupling.py tests/test_backtest_evaluator.py tests/test_config_and_schemas.py -v -W error`
Expected: ALL PASS with 0 warnings.

- [ ] **Step 6: Commit Task 1**

```bash
git add core/schemas.py core/betting/decision.py core/tools.py tests/test_betting_decision.py tests/test_tools_and_decoupling.py
git commit -m "feat: add 3-tier recommendation, mandatory Q+/SP5 event tickets, and estimated win payout"
```

---

### Task 2: Secret File Setup, `google-genai` Dependency & Core LLM Analyst (`core/llm/race_analyst.py`)

**Files:**
- Modify: `pyproject.toml:10-23`
- Modify: `.gitignore`
- Create: `.env` *(empty placeholder `GEMINI_API_KEY=`, never read again by agent)*
- Create: `core/llm/__init__.py`
- Create: `core/llm/race_analyst.py`
- Test: `tests/test_llm_race_analyst.py`

**Interfaces:**
- Consumes: `RaceReport` (`core/schemas.py`), `explain_runner`, `simulate_ticket`, `get_domain_insight` (`core/tools.py`).
- Produces:
  - `DEFAULT_GEMINI_MODEL: str = "gemini-4-argon"`
  - `MissingApiKeyError(RuntimeError)`, `RaceAnalystError(RuntimeError)`
  - `load_gemini_api_key(env_path: Path = Path(".env")) -> str | None`
  - `build_race_context_payload(report: RaceReport) -> dict[str, Any]`
  - `generate_race_briefing(report: RaceReport, *, api_key: str | None = None, client: Any = None, model: str = DEFAULT_GEMINI_MODEL) -> str`
  - `chat_about_race(report: RaceReport, history: list[dict[str, str]], user_message: str, *, stern_lambda: float = 0.85, payout_estimator: Any = None, api_key: str | None = None, client: Any = None, model: str = DEFAULT_GEMINI_MODEL) -> tuple[str, list[dict[str, str]]]`

- [ ] **Step 1: Add `.env` to `.gitignore`, create empty `.env` template, add `google-genai>=3.5.0` to `pyproject.toml`, and install `google-genai` in `.venv`**

- Append `.env` to `.gitignore`.
- Create `.env` with:
  ```dotenv
  # Clé API Google Gemini (ne jamais commiter)
  GEMINI_API_KEY=
  ```
  *(Strict security rule: NEVER read `.env` again after creating it!)*
- Add `"google-genai>=3.5.0"` to `pyproject.toml` and install into `.venv` via `.venv/bin/pip install "google-genai>=3.5.0"`.

- [ ] **Step 2: Write failing unit tests in `tests/test_llm_race_analyst.py`**

Using injected fake/mock `client` (zero live network calls):
1. `test_load_gemini_api_key_reads_env_var_and_tmp_dotenv_without_leaking`:
   - Reads `GEMINI_API_KEY` from `monkeypatch.setenv` first; falls back to `tmp_path / ".env"` with comments & quoted value; returns `None` on empty/missing file.
2. `test_generate_race_briefing_calls_interactions_create_stateless_with_argon_and_guardrails`:
   - Verifies `client.interactions.create` is called with `model="gemini-4-argon"`, `store=False`, no `tools`, `system_instruction` containing strict race lock + off-topic refusal sentence + anti-injection rule, and `input` containing `<RACE_DATA_JSON>` with runners/tier/event_tickets/Turfin insights.
   - Verifies `MissingApiKeyError` raised when neither `api_key` nor env/dotenv provides a key (and error message contains no secret value).
   - Verifies `RaceAnalystError` wraps unexpected SDK exceptions cleanly without leaking the API key.
3. `test_chat_about_race_executes_whitelisted_tools_and_handles_unknown_tool_and_caps`:
   - Simulates a 2-step `interactions.create` exchange where turn 1 returns a `function_call` step for `simulate_ticket` (and `explain_runner` / `get_domain_insight`) and turn 2 returns final `model_output` text after receiving `function_result` steps in `input` with `store=False`.
   - Verifies unknown tool names return `{"error": ...}` in `function_result` without crashing.
   - Verifies user message > `600` chars is truncated/sanitized, `<USER_MESSAGE>` wrapping is applied, history is capped at `12` messages, and infinite tool loops stop after `3` rounds cleanly.
4. `test_core_llm_has_zero_streamlit_imports`:
   - Verifies `core/llm/race_analyst.py` has zero `streamlit` imports.

- [ ] **Step 3: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_llm_race_analyst.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'core.llm'`).

- [ ] **Step 4: Implement `core/llm/__init__.py` and `core/llm/race_analyst.py`**

Key implementation details:
- Follow the verified `google-genai >= 3.5.0` Interactions API May-2026 `steps` schema:
  - `client = genai.Client(api_key=resolved_key)`
  - `interaction = client.interactions.create(model=model, system_instruction=sys_inst, input=steps_or_text, tools=tool_defs, store=False)`
  - Tool declaration dicts use `{"type": "function", "name": ..., "description": ..., "parameters": {...}}`.
  - On tool loop (`for _ in range(MAX_TOOL_ROUNDS)` where `MAX_TOOL_ROUNDS = 3`), extract `function_call` steps (`step.type == "function_call"`), dispatch ONLY to the 3 whitelisted handlers (`explain_runner`, `simulate_ticket`, `get_domain_insight`), serialize `interaction.steps` back into `steps_input` along with `{"type": "function_result", "name": step.name, "call_id": step.id, "result": [{"type": "text", "text": json.dumps(res, ensure_ascii=False)}]}`, and re-call `interactions.create(..., store=False)`.
- Wrap any SDK error in `RaceAnalystError` scrubbing `resolved_key` if present in the exception string.

- [ ] **Step 5: Run tests**

Run: `.venv/bin/pytest tests/test_llm_race_analyst.py tests/test_tools_and_decoupling.py::test_core_package_has_zero_streamlit_imports -v -W error`
Expected: ALL PASS with 0 warnings.

- [ ] **Step 6: Commit Task 2 (verifying `.env` is ignored and NOT staged)**

```bash
git status --ignored -s
git add pyproject.toml .gitignore core/llm/__init__.py core/llm/race_analyst.py tests/test_llm_race_analyst.py
git commit -m "feat: add gemini-4-argon race analyst with tool calling and strict guardrails"
```

---

### Task 3: Full-Width Stacked Streamlit UI Refactor, 3-Tier Banner, Q+/SP5 Card, Auto AI Briefing & Mini-Chat

**Files:**
- Modify: `app/streamlit_app.py:1-490`
- Test: `tests/test_tools_and_decoupling.py`

**Interfaces:**
- Consumes: `RaceReport` (with `Recommendation.tier`, `pleasure_ticket`, `event_tickets`, `estimated_win_payout`), `TicketSimulation.estimated_win_payout`, `core.llm.race_analyst` (`generate_race_briefing`, `chat_about_race`, `MissingApiKeyError`, `RaceAnalystError`, `DEFAULT_GEMINI_MODEL`).
- Produces: Updated Tab 1 UI in `app/streamlit_app.py` preserving thin-presentation-layer decoupling.

- [ ] **Step 1: Write failing structural test in `tests/test_tools_and_decoupling.py`**

Add `test_streamlit_tab1_renders_six_stacked_sections_in_exact_order`:
- Inspects `_render_tab_analyse` AST/source in `app/streamlit_app.py` to verify:
  1. Thin presentation constraint still passes (no ML/betting imports).
  2. Exact top-to-bottom call order inside `_render_tab_analyse`:
     - `_render_recommendation_and_ai_section` (before runner detail)
     - `_render_runner_detail_section` (before simulator)
     - `_render_ticket_simulator_section` (before runners table)
     - `_render_runners_table` (before decision trace)
     - `_render_decision_trace` (last)
  3. Simulator renders both `"Rapport estimé si gagnant"` and `"Retour moyen (EV)"` (not ambiguous `"Gain espéré"`).
  4. AI briefing uses session-state caching keyed by `cache_key` and resets chat history on race/mode change.

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_tools_and_decoupling.py -k "six_stacked_sections" -v`
Expected: FAIL.

- [ ] **Step 3: Refactor `_render_tab_analyse` and its helpers in `app/streamlit_app.py`**

Implement the exact 6 full-width stacked blocks:
1. **Configuration du programme** *(unchanged controls)*.
2. **Recommandation & Avis de l'IA** (`_render_recommendation_and_ai_section(report, cache_key)`):
   - 3-tier banner:
     - `OPPORTUNITE`: green `st.success` with bet type, selection, cost, `p_hit`, **Rapport estimé si gagnant**, **Retour moyen (EV)**, ROI attendu.
     - `TICKET_PLAISIR`: `st.info` showing readability, `pleasure_ticket` bet type, selection, reduced cost, `p_hit`, **Rapport estimé si gagnant**, ROI attendu, and transparent risk note.
     - `A_EVITER`: `st.warning` explaining why the race is open/unreadable.
   - **Encart Quinté+ / Super Pick 5** *(always rendered when `report.recommendation.event_tickets` is non-empty, even on `A_EVITER`)*: renders each event ticket with bases, associés, Flexi %, cost, `p_hit` (+ Quinté+ breakdown if applicable), **Rapport estimé si gagnant**, **Retour moyen (EV)**, ROI attendu.
   - **Avis de l'IA (`gemini-4-argon`)**: auto-generated on first load of `cache_key` and cached in `st.session_state["ai_briefing_cache"]` (plus *« Régénérer l'avis »* button); graceful `st.info` when `MissingApiKeyError` (instructions to fill `GEMINI_API_KEY` in `.env`) and `st.warning` on `RaceAnalystError`.
   - **Mini-chat sur la course**: resets `st.session_state["ai_chat_history"]` when `ai_chat_race_key != cache_key`; renders conversation via `st.chat_message`, accepts follow-up question via a clean `st.form` (so submitting stays right inside Block 2 rather than pinning to the bottom of the page!), calls `chat_about_race(...)` with loaded `(stern_lambda, payout_estimator)`, and includes a *« Réinitialiser la discussion »* button.
3. **Détail cheval sélectionné (SHAP & Turfin)** (`_render_runner_detail_section(report)`) — full width.
4. **Simulateur de ticket perso** (`_render_ticket_simulator_section(report)`) — full width, 5 metrics: `Coût du ticket`, `Proba de succès`, `Rapport estimé si gagnant`, `Retour moyen (EV)`, `ROI attendu`.
5. **Tableau des partants** (`_render_runners_table(report)`) — full width.
6. **Trace complète de décision** (`_render_decision_trace(report)`) — moved to the bottom in `st.expander`, displaying `Rapport si gagnant (€)` and `Retour moyen EV (€)`.

- [ ] **Step 4: Run decoupling and UI structure tests**

Run: `.venv/bin/pytest tests/test_tools_and_decoupling.py -v -W error`
Expected: ALL PASS with 0 warnings.

- [ ] **Step 5: Commit Task 3**

```bash
git add app/streamlit_app.py tests/test_tools_and_decoupling.py
git commit -m "feat: stack Tab 1 full-width, add 3-tier recommendation banner, Q+/SP5 card, and Gemini AI panel"
```

---

### Task 4: Full Regression Suite & End-to-End Verification

**Files:**
- Verify all modified files & git hygiene (`.env` untracked/ignored).

- [ ] **Step 1: Run complete test suite with warnings as errors**

Run: `.venv/bin/pytest -v -W error`
Expected: ALL PASS (106+ tests, 0 failed, 0 warnings).

- [ ] **Step 2: Verify git hygiene and Streamlit smoke import**

Run: `git status --ignored -s` and `.venv/bin/python -c "import app.streamlit_app; print('OK')"`
Expected: `.env` listed under `!! .env` (ignored, never tracked), `OK` printed cleanly with zero errors.
