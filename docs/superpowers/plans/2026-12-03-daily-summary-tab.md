# PMU.fr Lot 2 V1.3 (Onglet « Synthèse du jour ») Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add a first tab « Synthèse du jour » scanning today's French ATTELE/PLAT races in pure `PREPARATION` mode, surfacing 🟢 positive-ROI opportunities first, then 🟡 pleasure plays, 🎯 Q+/SP5 events, races awaiting morning odds, and a conversational `gemini-4-argon` daily briefing.

**Architecture:** Add `DailyRaceDigest` & `DailySummaryReport` to `core/schemas.py`, a single-load batch scanner `scan_day_races()` to `core/tools.py`, a single-call `generate_daily_briefing()` to `core/llm/race_analyst.py` (`store=False`, `model="gemini-4-argon"`, strict daily-scope guardrails), and render « Synthèse du jour » as Tab 1 in `app/streamlit_app.py` with deep-dive pre-selection into Tab 2.

**Tech Stack:** Python 3.12+, Pydantic v2, Streamlit, `google-genai>=3.5.0`, pytest (`-W error`).

**Spec:** `docs/superpowers/specs/2026-12-03-daily-summary-tab-design.md`

## Global Constraints
- Tab 1 fixed to today (`date.today()`, no date selector) and fixed to `PREPARATION` mode (`cote_live = np.nan`, never live odds).
- Zero `streamlit` imports in `core/`; `app/streamlit_app.py` remains strictly thin presentation layer.
- `generate_daily_briefing` uses `gemini-4-argon` (`store=False`), scrubs API key on error, and locks answers strictly to today's loaded programme.
- Never read `.env`; `.env` remains gitignored.
- All tests pass with `.venv/bin/pytest -v -W error`.

## Review Focus
1. **Races without morning odds (`cote_matin`) early in the day:** must be routed cleanly to `awaiting_odds_races` with readability & Top 3 pure-sport runners instead of crashing or appearing silently as `A_EVITER`.
2. **Single-race PMU API failure during a 30-race day scan:** must record `race_id` in `failed_race_ids` and continue scanning remaining races.
3. **Missing discipline model artifact or zero races today:** must return clean empty/partial `DailySummaryReport` without crashing.
4. **Missing `GEMINI_API_KEY` or Gemini API error on daily briefing:** graceful banner, all tables remain fully usable; briefing cached per `(date_iso, budget_eur)` to prevent redundant API calls on reruns.
5. **Deep-dive pre-selection into Tab 2 (« Analyse de course »):** selecting a race in Tab 1 pre-fills Tab 2's Réunion & Course cleanly even when switching back to a different date.

---

### Task 1: Schemas & `scan_day_races` (`core/schemas.py`, `core/tools.py`)
- [ ] Write failing tests in `tests/test_tools_and_decoupling.py`:
  - `test_scan_day_races_categorizes_opportunities_pleasure_events_awaiting_odds_and_failures`
- [ ] Run RED, implement `DailyRaceDigest`, `DailySummaryReport`, and `scan_day_races`, run GREEN, commit.

### Task 2: Conversational Daily AI Briefing (`core/llm/race_analyst.py`, `core/llm/__init__.py`)
- [ ] Write failing tests in `tests/test_llm_race_analyst.py`:
  - `test_generate_daily_briefing_uses_argon_stateless_with_daily_guardrails_and_key_scrub`
- [ ] Run RED, implement `build_daily_context_payload` and `generate_daily_briefing`, run GREEN, commit.

### Task 3: First Tab « Synthèse du jour » & Deep-Dive Pre-Selection (`app/streamlit_app.py`)
- [ ] Write failing structural test in `tests/test_tools_and_decoupling.py`:
  - `test_streamlit_has_daily_summary_as_first_tab_without_date_picker_or_live_mode`
- [ ] Run RED, implement `_render_tab_synthese` as Tab 1 + pre-selection wiring in `_render_tab_analyse`, run full suite (`pytest -v -W error`), commit.
