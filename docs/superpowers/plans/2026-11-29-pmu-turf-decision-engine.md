# PMU Turf Decision Engine (Trot Attelé & Plat) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a personal, leak-free PMU.fr online decision-support engine for **Trot Attelé** and **Plat** using a 2-stage Modern Benter architecture (LightGBM fundamental strength + race-level Conditional Logit + Stern-adjusted Plackett-Luce Monte-Carlo), validated blind on November 2026, exposed via an agent-ready `RaceReport` JSON/tools layer and a thin local Streamlit V1 app.

**Architecture:** A pure Python package (`core/`) completely decoupled from Streamlit handles polite online PMU API ingestion (`online.turfinfo.api.pmu.fr`), Parquet storage, strictly point-in-time discipline-specific feature engineering (`ATTELE` vs `PLAT`), 2-stage probability calibration (`T1` → `T2` → blind `T3`), multi-bet simulation (including Flexi & Quinté+ Bonus 4sur5/Bonus 3), ROI-gated bet selection at homogeneous 10 € race budgets, and an atomic `core/tools.py` facade. The Streamlit app (`app/streamlit_app.py`) consumes only `core/tools.py` and the persisted November backtest JSON artifact.

**Tech Stack:** Python 3.12+ (or workspace `.venv`), `pydantic>=2`, `pandas`, `pyarrow`, `numpy`, `scipy`, `scikit-learn`, `lightgbm`, `shap`, `requests`, `streamlit`, `pytest`.

**Spec:** `docs/superpowers/specs/2026-11-29-pmu-turf-decision-engine-design.md`

---

## Global Constraints

- **Clean slate:** Do not import, reuse, or modify `Untitled.ipynb` or `dataset_pmu_attele.parquet`. Reference only `doc API pmu` and `turfin-data-etudes-insights.json`.
- **Single PMU pool:** Use ONLY the online PMU.fr pool `https://online.turfinfo.api.pmu.fr/rest/client/61/`. Never query `offline.turfinfo.api.pmu.fr`.
- **Scope:** French races (`pays.code == "FRA"`), disciplines `ATTELE` and `PLAT` only. No Trot Monté, Steeple, Haies, or Super 4.
- **Online base stakes:** `e-Simple` = `1.0 €`, `e-Couplé` = `1.0 €`, `e-2sur4` = `3.0 €`, `e-Quinté+` = `2.0 €` (Flexi 50 % = `1.0 €`, 25 % = `0.50 €`), `Super Pick 5` = `1.0 €` (Flexi 50 % = `0.50 €`, 25 % = `0.25 €`, 10 % = `0.10 €`).
- **Temporal boundaries:** `T1` (Stage 1 train) = `2025-05-01` to `2026-04-30`; `T2` (Stage 2 + Stern λ + payout regressors + decision threshold calibration) = `2026-05-01` to `2026-10-31`; `T3` (blind test) = `2026-11-01` to `2026-11-30`.
- **Zero leakage:** Stage 1 models (`attele_s1`, `plat_s1`) MUST NEVER receive any odds column (`cote_matin`, `cote_live`, `proba_marche_*`, `variation_cote`, `log_ratio_cote`). Historical human stats MUST use strict `date < race_date`. Non-partants (`statut != "PARTANT"`) MUST be excluded before any rank, z-score, or softmax.
- **Strategy-level hit-rate guardrails (calibrated on `T2`):** `e-Simple Placé ≥ 50 %`, `e-Simple Gagnant ≥ 33 %`, `e-Couplé Placé ≥ 33 %`, `e-Couplé Gagnant ≥ 20 %`, `e-2sur4 ≥ 33 %`, `e-Quinté+ (Ordre/Désordre/Bonus 4sur5/Bonus 3) / Super Pick 5 ≥ 15 %`.
- **Staking, selectivity & circuit breaker:** Homogeneous race budget `10.0 €` default (Quinté+/Pick 5 champ réduit target `5.0–10.0 €` with Flexi), target selectivity `20–35 %` of races, single primary recommendation per race (or `NO_BET`), automatic `DISABLED_ON_T2` whenever a bet family cannot achieve `ROI > 0 %` on `T2`.
- **Strict decoupling:** `core/` MUST have zero imports of `streamlit` and zero active LLM API calls in V1.

---

## Review Focus

1. **Late non-partants & small fields (≤ 7 runners):** Removing a late non-partant must re-normalize intra-race z-scores and probabilities to sum to `1.000`, and fields with `≤ 7` runners must switch PMU Place payout rules to **Top 2** (not Top 3) while cleanly marking `e-2sur4`, `e-Quinté+`, and `Super Pick 5` as `REJECTED` (ineligible) without crashing. *(Pinned in Tasks 2, 6, 7.)*
2. **Debutants & missing/404 `performances-detaillees/pretty`:** When a horse has zero past races or the detailed-performances endpoint returns 404/empty, feature builders must fall back cleanly (`ferrure_transition = "INCONNU"`, `rk_meilleure = NaN`, `jours_repos = NaN`) without raising exceptions or dropping the runner. *(Pinned in Tasks 2, 4.)*
3. **Missing, zero, or `1.0` odds (early morning or unopened race):** When `cote_matin` or `cote_live` is `None`, `<= 1.0`, or missing for part of the field, market probability normalization and `variation_cote` must never divide by zero or emit `NaN`/`inf`, and the decision engine must fall back to `p_fondamentale` + `NO_BET` when odds are unavailable. *(Pinned in Tasks 4, 5, 7.)*
4. **Same-day leakage & accidental odds injection into Stage 1:** A driver/trainer/horse racing twice on the same day must never include same-day results in rolling stats (`date < race_date` strict), and passing any forbidden odds column into `Stage1Model.fit` or `predict` must raise `ValueError`. *(Pinned in Tasks 4, 5.)*
5. **Dead-heats (ex-aequo), missing `rapports-definitifs`, and Flexi payout math in backtest:** In November backtesting, missing official payouts for an unavailable bet type must not crash or inflate ROI, dead-heats must match winning selections accurately, and Flexi ticket returns must scale strictly by `rapport_base * flexi * nb_winning_combos`. *(Pinned in Tasks 2, 8.)*

---

## File Structure

| File | Responsibility |
| :--- | :--- |
| `pyproject.toml`, `.gitignore` | Python dependencies, pytest config, ignoring `data/`, `artifacts/`, `.venv/` |
| `core/config.py` | All spec constants: API URL, disciplines, online base stakes, Flexi options, `T1`/`T2`/`T3` dates, hit-rate guardrails, selectivity bounds, forbidden Stage 1 columns |
| `core/schemas.py` | Pydantic v2 schemas (`RaceMeta`, `FactorImpact`, `RunnerAlert`, `RunnerReport`, `BetCandidate`, `Recommendation`, `RaceReport`, `RunnerExplanation`, `TicketSimulation`, `BacktestSummary`) |
| `core/ingestion/pmu_client.py` | Polite HTTP client for `online.turfinfo.api.pmu.fr` with retries, jittered sleep, raw JSON cache, and live T-10 min snapshot logger |
| `core/ingestion/parsers.py` | Pure JSON parsers for programme, course details, participants (filtering non-partants), `performances-detaillees/pretty`, and online `rapports-definitifs` |
| `core/ingestion/store.py` | Historical Parquet store builder/reader (`data/parquet/*.parquet`) + CLI for `2025-05-01` → `2026-11-30` |
| `core/features/common.py` | Musique parser, strict `date < race_date` Bayesian human stats, intra-race z-scores/ranks, market features, and Turfin alert tagger |
| `core/features/attele.py` | Trot Attelé features: shoeing transitions (`D4_1re_fois`, `referre_apres_D4`, etc.), `avis_entraineur`, `recul_metres`, autostart, RK speed, disq rates |
| `core/features/plat.py` | Plat features: weight & value deltas, contextualized draw (`place_corde` × field size × distance), surface/terrain affinity, œillères transitions |
| `core/models/stage1.py` | Discipline-specific LightGBM fundamental strength model + grouped TreeSHAP factor attribution + zero-odds guard |
| `core/models/stage2.py` | Race-level Conditional Logit (`scipy.optimize` L-BFGS) for `p_fondamentale` (`PREPARATION`) and `p_predepart` (`PRE_DEPART` with `T2` anchor selection) |
| `core/models/simulator.py` | Stern-adjusted Plackett-Luce Monte-Carlo simulator (20 000 draws) for `p_place`, `p_top2/4/5`, `e-Couplé`, `e-2sur4`, `Super Pick 5`, and `e-Quinté+` (Ordre/Désordre/B4s5/B3) |
| `core/betting/payout_estimator.py` | `T2`-fitted empirical online payout regressors for Placé, Couplé G/P, 2sur4, Quinté+ per rank, and Super Pick 5 |
| `core/betting/decision.py` | Ticket builder (Flexi + 10 € homogeneous budget), `T2` constrained threshold/selectivity optimizer + `DISABLED_ON_T2` circuit breaker, fractional-Kelly arbitrator |
| `core/backtest/evaluator.py` | Blind November (`T3`) evaluator: Préparation + Pré-départ proxy + `-5 %`/`-10 %` slippage stress-tests, real payout settlement, baselines, calibration bins |
| `core/tools.py` | Streamlit-free agent-ready facade: `list_races`, `analyze_race`, `explain_runner`, `simulate_ticket`, `get_domain_insight` |
| `scripts/train_and_backtest.py` | Reproducible CLI: trains `T1`, calibrates `T2`, audits blind `T3`, saves `artifacts/models/` & `artifacts/backtest_nov2026.json` |
| `app/streamlit_app.py` | Thin 2-tab Streamlit V1 UI consuming only `core/tools.py` and `artifacts/backtest_nov2026.json` |

---

### Task 1: Project Scaffolding, Spec Constants & `RaceReport` Schemas

**Files:**
- Create: `pyproject.toml`, `.gitignore`
- Create: `core/__init__.py`, `core/config.py`, `core/schemas.py`
- Test: `tests/test_config_and_schemas.py`

**Interfaces:**
- Consumes: None
- Produces:
  - `core/config.py`: `ONLINE_API_BASE: str`, `DISCIPLINES: tuple[str, ...]`, `BASE_STAKES: dict[str, float]`, `FLEXI_OPTIONS: dict[str, tuple[float, ...]]`, `HIT_RATE_GUARDRAILS: dict[str, float]`, `FORBIDDEN_STAGE1_COLS: frozenset[str]`, `SPLIT_DATES: dict[str, tuple[str, str]]`, `DEFAULT_BUDGET_EUR: float`, `SELECTIVITY_BOUNDS: tuple[float, float]`, `TURFIN_INSIGHTS_PATH: Path`
  - `core/schemas.py`: `Mode`, `Discipline`, `BetType`, `CandidateStatus`, `RaceMeta`, `FactorImpact`, `RunnerAlert`, `RunnerReport`, `BetCandidate`, `Recommendation`, `RaceReport`, `RunnerExplanation`, `TicketSimulation`, `BacktestSummary`

- [ ] **Step 1: Initialize git repo and write `pyproject.toml` + `.gitignore`**

Initialize git in `/Users/yvan/webdev/PMU data` (if not already a repo), ignore `data/`, `artifacts/`, `.venv/`, `*.parquet`, `.ipynb_checkpoints/`, `.DS_Store`, `Untitled.ipynb`, and pin dependencies in `pyproject.toml` (`pydantic>=2.6`, `pandas>=2.2`, `pyarrow>=15`, `numpy>=1.26`, `scipy>=1.12`, `scikit-learn>=1.4`, `lightgbm>=4.3`, `shap>=0.45`, `requests>=2.31`, `streamlit>=1.35`, `pytest>=8.0`). Install into `.venv`.

- [ ] **Step 2: Write the failing test**

```python
# tests/test_config_and_schemas.py
import json
from core.config import (
    BASE_STAKES,
    DEFAULT_BUDGET_EUR,
    DISCIPLINES,
    FORBIDDEN_STAGE1_COLS,
    HIT_RATE_GUARDRAILS,
    ONLINE_API_BASE,
    SELECTIVITY_BOUNDS,
    SPLIT_DATES,
)
from core.schemas import BetCandidate, RaceMeta, RaceReport, Recommendation, RunnerReport


def test_spec_constants_match_design_doc():
    assert ONLINE_API_BASE == "https://online.turfinfo.api.pmu.fr/rest/client/61"
    assert DISCIPLINES == ("ATTELE", "PLAT")
    assert BASE_STAKES == {
        "E_SIMPLE_GAGNANT": 1.0,
        "E_SIMPLE_PLACE": 1.0,
        "E_COUPLE_GAGNANT": 1.0,
        "E_COUPLE_PLACE": 1.0,
        "E_DEUX_SUR_QUATRE": 3.0,
        "E_QUINTE_PLUS": 2.0,
        "SUPER_PICK_5": 1.0,
    }
    assert HIT_RATE_GUARDRAILS["E_SIMPLE_PLACE"] == 0.50
    assert HIT_RATE_GUARDRAILS["E_SIMPLE_GAGNANT"] == 0.33
    assert HIT_RATE_GUARDRAILS["E_COUPLE_PLACE"] == 0.33
    assert HIT_RATE_GUARDRAILS["E_COUPLE_GAGNANT"] == 0.20
    assert HIT_RATE_GUARDRAILS["E_DEUX_SUR_QUATRE"] == 0.33
    assert HIT_RATE_GUARDRAILS["E_QUINTE_PLUS"] == 0.15
    assert HIT_RATE_GUARDRAILS["SUPER_PICK_5"] == 0.15
    assert DEFAULT_BUDGET_EUR == 10.0
    assert SELECTIVITY_BOUNDS == (0.20, 0.35)
    assert SPLIT_DATES["T1"] == ("2025-05-01", "2026-04-30")
    assert SPLIT_DATES["T2"] == ("2026-05-01", "2026-10-31")
    assert SPLIT_DATES["T3"] == ("2026-11-01", "2026-11-30")
    assert {"cote_matin", "cote_live", "variation_cote", "log_ratio_cote", "proba_marche_live"} <= FORBIDDEN_STAGE1_COLS


def test_race_report_roundtrips_json():
    report = RaceReport(
        race_meta=RaceMeta(
            race_id="29112026_R1_C4",
            date="2026-11-29",
            reunion=1,
            course=4,
            hippodrome="VINCENNES",
            discipline="ATTELE",
            distance=2700,
            nb_partants=14,
            is_quinte=True,
            is_pick5=False,
            mode="PREPARATION",
            timestamp_utc="2026-11-29T08:00:00Z",
            readability_score=0.68,
            entropy_norm=0.72,
        ),
        runners=[
            RunnerReport(
                num_pmu=4,
                nom="JAGUAR",
                driver_jockey="E. RAFFIN",
                entraineur="J.M. BAZIRE",
                p_fondamentale=0.264,
                p_predepart=None,
                p_marche=0.212,
                cote_matin=3.8,
                cote_live=None,
                variation_cote=None,
                edge=0.052,
                ev_sg=0.003,
                p_place=0.58,
                p_top4=0.69,
                top_positive_factors=[],
                top_negative_factors=[],
                alerts=[],
            )
        ],
        bet_candidates=[
            BetCandidate(
                bet_type="E_SIMPLE_GAGNANT",
                bases=[4],
                associes=[],
                flexi=1.0,
                ticket_cost=10.0,
                p_hit=0.264,
                p_hit_breakdown={"win": 0.264},
                expected_payout=10.03,
                expected_roi=0.003,
                risk_adjusted_score=0.01,
                status="REJECTED",
                reason="EV below T2 margin",
            )
        ],
        recommendation=Recommendation(
            bet_type="NO_BET",
            selection_label="Passer son tour",
            ticket_cost=0.0,
            p_hit=0.0,
            expected_roi=0.0,
            summary="Aucun pari ne dépasse la marge de sécurité.",
        ),
    )
    payload = json.loads(report.model_dump_json())
    restored = RaceReport.model_validate(payload)
    assert restored == report
```

- [ ] **Step 3: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_config_and_schemas.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'core'`

- [ ] **Step 4: Implement `core/config.py` and `core/schemas.py`**

Create `core/__init__.py`, `core/config.py` with all constants pinned in Global Constraints, and `core/schemas.py` using Pydantic v2 `BaseModel` with `Literal` enums for `Mode` (`"PREPARATION" | "PRE_DEPART"`), `Discipline` (`"ATTELE" | "PLAT"`), `BetType` (`"E_SIMPLE_GAGNANT" | "E_SIMPLE_PLACE" | "E_COUPLE_GAGNANT" | "E_COUPLE_PLACE" | "E_DEUX_SUR_QUATRE" | "E_QUINTE_PLUS" | "SUPER_PICK_5" | "NO_BET"`), `CandidateStatus` (`"RECOMMENDED" | "REJECTED" | "DISABLED_ON_T2"`), plus `RunnerExplanation`, `TicketSimulation`, and `BacktestSummary`.

- [ ] **Step 5: Run test to verify it passes**

Run: `.venv/bin/pytest tests/test_config_and_schemas.py -v`
Expected: PASS (2 passed)

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml .gitignore core/__init__.py core/config.py core/schemas.py tests/test_config_and_schemas.py
git commit -m "feat: scaffold package, spec constants, and RaceReport schemas"
```

---

### Task 2: Online PMU REST Client, Live Snapshot Logger & JSON Parsers

**Files:**
- Create: `core/ingestion/__init__.py`, `core/ingestion/pmu_client.py`, `core/ingestion/parsers.py`
- Test: `tests/test_ingestion_parsers.py`

**Interfaces:**
- Consumes: `core/config.py` (`ONLINE_API_BASE`, `DISCIPLINES`)
- Produces:
  - `PMUOnlineClient(cache_dir: Path, snapshot_dir: Path, sleep_range: tuple[float, float] = (0.4, 0.9), session: requests.Session | None = None)` with methods:
    - `get_programme(date_str: str, use_cache: bool = True) -> dict | None`
    - `get_course(date_str: str, reunion: int, course: int, use_cache: bool = True) -> dict | None`
    - `get_participants(date_str: str, reunion: int, course: int, use_cache: bool = True, save_snapshot: bool = False) -> dict | None`
    - `get_performances_detaillees(date_str: str, reunion: int, course: int, use_cache: bool = True) -> dict | None`
    - `get_rapports_definitifs(date_str: str, reunion: int, course: int, use_cache: bool = True) -> list[dict] | None`
  - `parse_programme(raw: dict, date_iso: str, finished_only: bool = True) -> list[dict]`
  - `parse_participants(raw: dict, race_meta: dict) -> list[dict]`
  - `parse_performances_detaillees(raw: dict | None, race_id: str) -> list[dict]`
  - `parse_rapports_definitifs(raw: list[dict] | None, race_id: str) -> list[dict]`

- [ ] **Step 1: Write failing tests covering online parsing + Review Focus #1, #2, #5**

```python
# tests/test_ingestion_parsers.py
from pathlib import Path
from unittest.mock import MagicMock
from core.ingestion.parsers import (
    parse_participants,
    parse_performances_detaillees,
    parse_programme,
    parse_rapports_definitifs,
)
from core.ingestion.pmu_client import PMUOnlineClient


def test_parse_programme_filters_fra_attele_and_plat_only():
    raw = {
        "programme": {
            "reunions": [
                {
                    "pays": {"code": "FRA"},
                    "numOfficiel": 1,
                    "hippodrome": {"libelleCourt": "VINCENNES"},
                    "courses": [
                        {"numOrdre": 1, "discipline": "ATTELE", "statut": "FIN_COURSE", "distance": 2700, "corde": "CORDE_GAUCHE", "nombreDeclaresPartants": 14, "montantPrix": 50000, "paris": [{"typePari": "E_QUINTE_PLUS"}]},
                        {"numOrdre": 2, "discipline": "MONTE", "statut": "FIN_COURSE", "distance": 2700, "nombreDeclaresPartants": 10},
                        {"numOrdre": 3, "discipline": "PLAT", "statut": "FIN_COURSE", "distance": 1600, "nombreDeclaresPartants": 12, "paris": [{"typePari": "E_PICK5"}]},
                    ],
                },
                {"pays": {"code": "USA"}, "numOfficiel": 2, "courses": [{"numOrdre": 1, "discipline": "PLAT", "statut": "FIN_COURSE"}]},
            ]
        }
    }
    races = parse_programme(raw, "2026-11-15", finished_only=True)
    assert [r["discipline"] for r in races] == ["ATTELE", "PLAT"]
    assert races[0]["is_quinte"] is True and races[0]["is_pick5"] is False
    assert races[1]["is_pick5"] is True


def test_parse_participants_excludes_non_partants_and_recounts_field():
    race_meta = {"race_id": "2026-11-15_R1_C1", "date": "2026-11-15", "discipline": "ATTELE", "distance": 2700, "hippodrome": "VINCENNES"}
    raw = {
        "participants": [
            {"numPmu": 1, "nom": "A", "statut": "PARTANT", "dernierRapportReference": {"rapport": 3.5}, "dernierRapportDirect": {"rapport": 2.9}, "ordreArrivee": 1},
            {"numPmu": 2, "nom": "B", "statut": "NON_PARTANT", "dernierRapportReference": {"rapport": 5.0}},
            {"numPmu": 3, "nom": "C", "statut": "PARTANT", "dernierRapportReference": {"rapport": 8.0}, "dernierRapportDirect": {"rapport": 9.5}, "ordreArrivee": 2},
        ]
    }
    rows = parse_participants(raw, race_meta)
    assert [r["num_pmu"] for r in rows] == [1, 3]
    assert all(r["nb_partants_effectifs"] == 2 for r in rows)


def test_parse_performances_detaillees_handles_none_or_debutant():
    assert parse_performances_detaillees(None, "2026-11-15_R1_C1") == []
    raw = {"participants": [{"numPmu": 7, "coursesCourues": []}]}
    assert parse_performances_detaillees(raw, "2026-11-15_R1_C1") == []


def test_parse_rapports_definitifs_extracts_quinte_bonuses_and_dead_heats():
    raw = [
        {"typePari": "E_SIMPLE_GAGNANT", "miseBase": 100, "rapports": [{"combinaison": [4], "dividendePourUnEuro": 420}]},
        {"typePari": "E_SIMPLE_PLACE", "miseBase": 100, "rapports": [{"combinaison": [4], "dividendePourUnEuro": 170}, {"combinaison": [7], "dividendePourUnEuro": 230}]},
        {
            "typePari": "E_QUINTE_PLUS",
            "miseBase": 200,
            "rapports": [
                {"libelle": "Ordre", "combinaison": [4, 7, 11, 2, 9], "dividendePourUnEuro": 1200000},
                {"libelle": "Désordre", "combinaison": [4, 7, 11, 2, 9], "dividendePourUnEuro": 18500},
                {"libelle": "Bonus 4sur5", "combinaison": [4, 7, 11, 2, 9], "dividendePourUnEuro": 620},
                {"libelle": "Bonus 3", "combinaison": [4, 7, 11], "dividendePourUnEuro": 310},
            ],
        },
        {"typePari": "E_PICK5", "miseBase": 100, "rapports": [{"combinaison": [4, 7, 11, 2, 9], "dividendePourUnEuro": 42000}]},
    ]
    payouts = parse_rapports_definitifs(raw, "2026-11-15_R1_C1")
    ranks = {(p["bet_type"], p["rank_label"]) for p in payouts}
    assert ("E_QUINTE_PLUS", "BONUS_4SUR5") in ranks
    assert ("E_QUINTE_PLUS", "BONUS_3") in ranks
    assert ("SUPER_PICK_5", "WIN") in ranks
    sg = next(p for p in payouts if p["bet_type"] == "E_SIMPLE_GAGNANT")
    assert sg["payout_per_base_eur"] == 4.2


def test_client_caches_historical_and_logs_live_snapshot(tmp_path: Path):
    session = MagicMock()
    resp = MagicMock(status_code=200)
    resp.json.return_value = {"participants": [{"numPmu": 1, "statut": "PARTANT"}]}
    session.get.return_value = resp
    client = PMUOnlineClient(cache_dir=tmp_path / "cache", snapshot_dir=tmp_path / "snaps", sleep_range=(0.0, 0.0), session=session)
    _ = client.get_participants("29112026", 1, 1, use_cache=True)
    _ = client.get_participants("29112026", 1, 1, use_cache=True)
    assert session.get.call_count == 1
    _ = client.get_participants("29112026", 1, 1, use_cache=False, save_snapshot=True)
    assert session.get.call_count == 2
    assert len(list((tmp_path / "snaps").glob("29112026_R1_C1_*.json"))) == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_ingestion_parsers.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `core/ingestion/pmu_client.py` and `core/ingestion/parsers.py`**

Implement `PMUOnlineClient` querying only `ONLINE_API_BASE` with exponential backoff (3 retries on 429/5xx), polite random jitter, atomic JSON caching, and UTC-timestamped snapshot persistence when `save_snapshot=True`. Implement pure parsers normalizing PMU centimes (`dividendePourUnEuro / 100.0` × `miseBase / 100.0` or exact online dividend field mapping, verifying against real PMU online JSON during Task 3 ingestion), filtering non-partants and setting `nb_partants_effectifs`, parsing `e-Quinté+` ranks (`ORDRE`, `DESORDRE`, `BONUS_4SUR5`, `BONUS_3`), `E_PICK5` → `SUPER_PICK_5`, and handling `None`/404/empty `performances-detaillees` gracefully.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/test_ingestion_parsers.py -v`
Expected: PASS (5 passed)

- [ ] **Step 5: Commit**

```bash
git add core/ingestion/__init__.py core/ingestion/pmu_client.py core/ingestion/parsers.py tests/test_ingestion_parsers.py
git commit -m "feat: add online PMU REST client, snapshot logger, and JSON parsers"
```

---

### Task 3: Historical Parquet Dataset Builder & CLI

**Files:**
- Create: `core/ingestion/store.py`
- Test: `tests/test_ingestion_store.py`

**Interfaces:**
- Consumes: `core/ingestion/pmu_client.py` (`PMUOnlineClient`), `core/ingestion/parsers.py` (`parse_programme`, `parse_participants`, `parse_performances_detaillees`, `parse_rapports_definitifs`)
- Produces:
  - `ingest_date_range(client: PMUOnlineClient, start_date: str, end_date: str, out_dir: Path, resume: bool = True) -> dict[str, Path]` (writes `races.parquet`, `participants.parquet`, `past_perfs.parquet`, `payouts.parquet` idempotently by date partition)
  - `load_historical_tables(parquet_dir: Path) -> dict[str, pd.DataFrame]`
  - CLI: `python -m core.ingestion.store --start 2025-05-01 --end 2026-11-30`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_ingestion_store.py
from pathlib import Path
from unittest.mock import MagicMock
from core.ingestion.store import ingest_date_range, load_historical_tables


def test_ingest_date_range_writes_and_reloads_all_four_tables_idempotently(tmp_path: Path):
    client = MagicMock()
    client.get_programme.return_value = {
        "programme": {
            "reunions": [
                {
                    "pays": {"code": "FRA"},
                    "numOfficiel": 1,
                    "hippodrome": {"libelleCourt": "CHANTILLY"},
                    "courses": [
                        {"numOrdre": 1, "discipline": "PLAT", "statut": "FIN_COURSE", "distance": 1600, "nombreDeclaresPartants": 2, "montantPrix": 30000, "paris": []}
                    ],
                }
            ]
        }
    }
    client.get_course.return_value = {"penetrometre": {"intitule": "BON"}, "typePiste": "GAZON"}
    client.get_participants.return_value = {
        "participants": [
            {"numPmu": 1, "nom": "ALPHA", "statut": "PARTANT", "ordreArrivee": 1, "dernierRapportReference": {"rapport": 2.5}, "dernierRapportDirect": {"rapport": 2.2}},
            {"numPmu": 2, "nom": "BETA", "statut": "PARTANT", "ordreArrivee": 2, "dernierRapportReference": {"rapport": 4.0}, "dernierRapportDirect": {"rapport": 4.5}},
        ]
    }
    client.get_performances_detaillees.return_value = None
    client.get_rapports_definitifs.return_value = [
        {"typePari": "E_SIMPLE_GAGNANT", "miseBase": 100, "rapports": [{"combinaison": [1], "dividendePourUnEuro": 220}]}
    ]

    paths = ingest_date_range(client, "2026-11-01", "2026-11-01", out_dir=tmp_path)
    assert set(paths.keys()) == {"races", "participants", "past_perfs", "payouts"}
    # Re-running with resume=True must not duplicate rows
    _ = ingest_date_range(client, "2026-11-01", "2026-11-01", out_dir=tmp_path, resume=True)
    tables = load_historical_tables(tmp_path)
    assert len(tables["races"]) == 1
    assert len(tables["participants"]) == 2
    assert len(tables["payouts"]) == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_ingestion_store.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `core/ingestion/store.py`**

Implement day-by-day partitioned ingestion (`data/parquet/daily/{YYYY-MM-DD}/`) with `resume=True` skipping completed dates, merging into consolidated `races.parquet`, `participants.parquet`, `past_perfs.parquet`, `payouts.parquet` with stable schemas even when `past_perfs` is empty, plus an `argparse` CLI entrypoint.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/test_ingestion_store.py -v`
Expected: PASS (1 passed)

- [ ] **Step 5: Commit**

```bash
git add core/ingestion/store.py tests/test_ingestion_store.py
git commit -m "feat: add resumable Parquet historical store and ingestion CLI"
```

---

### Task 4: Point-in-Time Feature Engineering (`common`, `attele`, `plat`) & Turfin Alert Tagger

**Files:**
- Create: `core/features/__init__.py`, `core/features/common.py`, `core/features/attele.py`, `core/features/plat.py`
- Test: `tests/test_features.py`

**Interfaces:**
- Consumes: `core/config.py` (`TURFIN_INSIGHTS_PATH`, `FORBIDDEN_STAGE1_COLS`), `participants` & `past_perfs` DataFrames from Task 3
- Produces:
  - `build_common_features(participants_df: pd.DataFrame, past_perfs_df: pd.DataFrame, history_df: pd.DataFrame | None = None) -> pd.DataFrame` (adds musique metrics, rest days, class ratio, strict `date < race_date` smoothed human win/place rates, intra-race z-scores & ranks, market features `proba_marche_matin`/`proba_marche_live`/`variation_cote`/`log_ratio_cote`, and `alerts` list)
  - `build_attele_features(df: pd.DataFrame, past_perfs_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]` (returns enriched DataFrame + exact Stage 1 feature column list, guaranteed disjoint from `FORBIDDEN_STAGE1_COLS`)
  - `build_plat_features(df: pd.DataFrame, past_perfs_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]` (returns enriched DataFrame + exact Stage 1 feature column list, guaranteed disjoint from `FORBIDDEN_STAGE1_COLS`)
  - `tag_turfin_alerts(row: dict, discipline: str) -> list[dict]` (emits `REFERRE_APRES_D4`, `AVIS_ENTRAINEUR_NEGATIF`, `HAUSSE_COTE_30PCT`, `CHUTE_COTE_30PCT`, `D4_1RE_FOIS_OUTSIDER`, `AVIS_POSITIF_PRICED_IN`)

- [ ] **Step 1: Write failing tests covering discipline features + Review Focus #2, #3, #4**

```python
# tests/test_features.py
import numpy as np
import pandas as pd
from core.config import FORBIDDEN_STAGE1_COLS
from core.features.attele import build_attele_features
from core.features.common import build_common_features, tag_turfin_alerts
from core.features.plat import build_plat_features


def test_human_rolling_stats_strictly_exclude_same_day_races():
    # Same driver wins race 1 on 2026-06-10; race 2 on 2026-06-10 MUST NOT see race 1 outcome
    df = pd.DataFrame([
        {"race_id": "2026-06-09_R1_C1", "date": "2026-06-09", "discipline": "ATTELE", "hippodrome": "VINCENNES", "num_pmu": 1, "driver_jockey": "RAFFIN", "entraineur": "BAZIRE", "ordre_arrivee": 5, "musique": "5a", "gains_carriere": 10000, "nb_courses_courues": 5, "nb_victoires": 0, "nb_places": 1, "allocation": 20000, "cote_matin": 5.0, "cote_live": 4.5},
        {"race_id": "2026-06-10_R1_C1", "date": "2026-06-10", "discipline": "ATTELE", "hippodrome": "VINCENNES", "num_pmu": 1, "driver_jockey": "RAFFIN", "entraineur": "BAZIRE", "ordre_arrivee": 1, "musique": "5a", "gains_carriere": 10000, "nb_courses_courues": 6, "nb_victoires": 0, "nb_places": 1, "allocation": 20000, "cote_matin": 3.0, "cote_live": 2.5},
        {"race_id": "2026-06-10_R1_C2", "date": "2026-06-10", "discipline": "ATTELE", "hippodrome": "VINCENNES", "num_pmu": 1, "driver_jockey": "RAFFIN", "entraineur": "BAZIRE", "ordre_arrivee": 4, "musique": "2a", "gains_carriere": 12000, "nb_courses_courues": 6, "nb_victoires": 1, "nb_places": 2, "allocation": 20000, "cote_matin": 4.0, "cote_live": 4.0},
    ])
    out = build_common_features(df, pd.DataFrame())
    r1 = out.loc[out["race_id"] == "2026-06-10_R1_C1", "driver_win_rate_hist"].iloc[0]
    r2 = out.loc[out["race_id"] == "2026-06-10_R1_C2", "driver_win_rate_hist"].iloc[0]
    assert r1 == r2  # Identical because both only see dates < 2026-06-10


def test_missing_or_zero_odds_never_produce_nan_or_inf_market_features():
    df = pd.DataFrame([
        {"race_id": "R1", "date": "2026-11-01", "discipline": "PLAT", "hippodrome": "DEAUVILLE", "num_pmu": 1, "driver_jockey": "J1", "entraineur": "E1", "ordre_arrivee": 1, "musique": "1p", "gains_carriere": 5000, "nb_courses_courues": 2, "nb_victoires": 1, "nb_places": 1, "allocation": 15000, "cote_matin": None, "cote_live": 0.0},
        {"race_id": "R1", "date": "2026-11-01", "discipline": "PLAT", "hippodrome": "DEAUVILLE", "num_pmu": 2, "driver_jockey": "J2", "entraineur": "E2", "ordre_arrivee": 2, "musique": "", "gains_carriere": 0, "nb_courses_courues": 0, "nb_victoires": 0, "nb_places": 0, "allocation": 15000, "cote_matin": 1.0, "cote_live": None},
    ])
    out = build_common_features(df, pd.DataFrame())
    assert not np.isinf(out["variation_cote"].fillna(0)).any()
    assert not np.isinf(out["log_ratio_cote"].fillna(0)).any()
    assert out["proba_marche_live"].isna().all()


def test_attele_shoeing_transitions_debutant_fallback_and_zero_odds_in_feature_list():
    df = pd.DataFrame([
        {"race_id": "R1", "date": "2026-11-01", "discipline": "ATTELE", "hippodrome": "VINCENNES", "distance": 2700, "handicap_distance": 2725, "num_pmu": 1, "deferre": "FERRE", "avis_entraineur": "NEGATIF", "musique": "1aDa", "driver_jockey": "D1", "entraineur": "E1", "gains_carriere": 50000, "nb_courses_courues": 10, "nb_victoires": 2, "nb_places": 5, "allocation": 40000, "cote_matin": 18.0, "cote_live": 25.0, "ordre_arrivee": 99},
        {"race_id": "R1", "date": "2026-11-01", "discipline": "ATTELE", "hippodrome": "VINCENNES", "distance": 2700, "handicap_distance": 2700, "num_pmu": 2, "deferre": "DEFERRE_QUATRE", "avis_entraineur": "NEUTRE", "musique": "", "driver_jockey": "D2", "entraineur": "E2", "gains_carriere": 0, "nb_courses_courues": 0, "nb_victoires": 0, "nb_places": 0, "allocation": 40000, "cote_matin": 20.0, "cote_live": 12.0, "ordre_arrivee": 1},
    ])
    past_perfs = pd.DataFrame([
        {"race_id": "R1", "num_pmu": 1, "perf_idx": 0, "deferre": "DEFERRE_QUATRE", "reduction_km_sec": 73.5, "allocation": 35000, "date_perf": "2026-10-15"},
    ])
    common = build_common_features(df, past_perfs)
    enriched, feat_cols = build_attele_features(common, past_perfs)
    assert set(feat_cols).isdisjoint(FORBIDDEN_STAGE1_COLS)
    assert enriched.loc[enriched["num_pmu"] == 1, "ferrure_transition"].iloc[0] == "REFERRE_APRES_D4"
    assert enriched.loc[enriched["num_pmu"] == 1, "recul_metres"].iloc[0] == 25
    assert enriched.loc[enriched["num_pmu"] == 2, "ferrure_transition"].iloc[0] == "INCONNU"
    codes_1 = {a["code"] for a in tag_turfin_alerts(enriched.iloc[0].to_dict(), "ATTELE")}
    assert {"REFERRE_APRES_D4", "AVIS_ENTRAINEUR_NEGATIF", "HAUSSE_COTE_30PCT"} <= codes_1


def test_plat_draw_field_interactions_and_zero_odds_in_feature_list():
    df = pd.DataFrame([
        {"race_id": "P1", "date": "2026-11-01", "discipline": "PLAT", "hippodrome": "CHANTILLY", "distance": 1200, "nb_partants_effectifs": 16, "num_pmu": 1, "place_corde": 2, "handicap_poids": 58.5, "oeilleres": "OEILLERES_CLASSIQUES", "surface": "GAZON", "terrain": "BON", "musique": "2p3p", "driver_jockey": "J1", "entraineur": "E1", "gains_carriere": 20000, "nb_courses_courues": 5, "nb_victoires": 1, "nb_places": 3, "allocation": 25000, "cote_matin": 6.0, "cote_live": 5.5, "ordre_arrivee": 1},
        {"race_id": "P1", "date": "2026-11-01", "discipline": "PLAT", "hippodrome": "CHANTILLY", "distance": 1200, "nb_partants_effectifs": 16, "num_pmu": 2, "place_corde": 15, "handicap_poids": 56.0, "oeilleres": "SANS_OEILLERES", "surface": "GAZON", "terrain": "BON", "musique": "6p", "driver_jockey": "J2", "entraineur": "E2", "gains_carriere": 10000, "nb_courses_courues": 4, "nb_victoires": 0, "nb_places": 1, "allocation": 25000, "cote_matin": 12.0, "cote_live": 14.0, "ordre_arrivee": 5},
    ])
    common = build_common_features(df, pd.DataFrame())
    enriched, feat_cols = build_plat_features(common, pd.DataFrame())
    assert set(feat_cols).isdisjoint(FORBIDDEN_STAGE1_COLS)
    assert enriched.loc[enriched["num_pmu"] == 1, "corde_relative"].iloc[0] == 2 / 16
    assert enriched.loc[enriched["num_pmu"] == 1, "peloton_bucket"].iloc[0] == "GRAND"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_features.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `core/features/common.py`, `core/features/attele.py`, `core/features/plat.py`**

Implement strictly point-in-time Bayesian-smoothed historical rates (`(wins + m * prior) / (n + m)` grouped by day so all races on date `d` only see cumulative stats from dates `< d`), intra-race z-scores & percentile ranks, safe odds normalization (`cote > 1.0`, normalized to sum to 1 per race), Turfin alert tagging using codes matching §5.4 of the spec, and separate Attelé/Plat feature builders whose returned `feat_cols` are asserted disjoint from `FORBIDDEN_STAGE1_COLS`.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/test_features.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit**

```bash
git add core/features/__init__.py core/features/common.py core/features/attele.py core/features/plat.py tests/test_features.py
git commit -m "feat: add point-in-time common, attele, and plat feature engineering"
```

---

### Task 5: Two-Stage Probability Engine (`Stage1Model` LightGBM + SHAP & `Stage2Calibrator` Conditional Logit)

**Files:**
- Create: `core/models/__init__.py`, `core/models/stage1.py`, `core/models/stage2.py`
- Test: `tests/test_models_two_stage.py`

**Interfaces:**
- Consumes: `core/config.py` (`FORBIDDEN_STAGE1_COLS`), feature DataFrames & `feat_cols` from Task 4
- Produces:
  - `Stage1Model(discipline: str, feature_cols: list[str], feature_groups: dict[str, str])`:
    - `fit(df_t1: pd.DataFrame, valid_df: pd.DataFrame | None = None) -> Stage1Model` (raises `ValueError` if any column in `feature_cols` intersects `FORBIDDEN_STAGE1_COLS`)
    - `predict_scores(df: pd.DataFrame) -> np.ndarray`
    - `explain_race(race_df: pd.DataFrame, top_k: int = 3) -> dict[int, tuple[list[dict], list[dict]]]` (TreeSHAP grouped into human-readable French theme labels per `num_pmu`)
    - `save(path: Path) -> None` / `Stage1Model.load(path: Path) -> Stage1Model`
  - `Stage2Calibrator(discipline: str)`:
    - `fit(df_t2_oof: pd.DataFrame) -> Stage2Calibrator` (fits $\beta_1$ for `PREPARATION`, evaluates `PRE_DEPART` with vs without $\gamma_3 \log P_{i,\text{marche}}$ by cross-validated race log-loss on `T2` and persists `use_market_anchor: bool` + fitted $\gamma$)
    - `predict_probabilities(race_df: pd.DataFrame, mode: str) -> pd.DataFrame` (returns columns `p_fondamentale` and `p_predepart` — `None` in `PREPARATION` — with exact sum `1.0` per `race_id`)
    - `save(path: Path) -> None` / `Stage2Calibrator.load(path: Path) -> Stage2Calibrator`

- [ ] **Step 1: Write failing tests covering zero-odds guard, exact softmax sum = 1, SHAP explanations & Review Focus #3, #4**

```python
# tests/test_models_two_stage.py
import numpy as np
import pandas as pd
import pytest
from core.models.stage1 import Stage1Model
from core.models.stage2 import Stage2Calibrator


def _synthetic_races(n_races: int = 30, runners_per_race: int = 8, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(n_races):
        strength = rng.normal(0, 1, size=runners_per_race)
        probs = np.exp(strength) / np.exp(strength).sum()
        winner = rng.choice(runners_per_race, p=probs)
        for i in range(runners_per_race):
            c_mat = max(1.3, round(1.0 / (probs[i] * 1.18), 1))
            c_live = max(1.2, round(c_mat * (0.85 if i == winner else 1.05), 1))
            rows.append({
                "race_id": f"R{r}",
                "num_pmu": i + 1,
                "f_form": strength[i] + rng.normal(0, 0.3),
                "f_speed": strength[i] * 0.7 + rng.normal(0, 0.4),
                "ordre_arrivee": 1 if i == winner else (2 if i == (winner + 1) % runners_per_race else 6),
                "cote_matin": c_mat,
                "cote_live": c_live,
                "proba_marche_live": (1 / c_live),
                "log_ratio_cote": np.log(c_live / c_mat),
            })
    df = pd.DataFrame(rows)
    df["proba_marche_live"] = df["proba_marche_live"] / df.groupby("race_id")["proba_marche_live"].transform("sum")
    return df


def test_stage1_rejects_any_odds_column():
    df = _synthetic_races(10)
    with pytest.raises(ValueError, match="forbidden"):
        Stage1Model("ATTELE", ["f_form", "cote_matin"], {}).fit(df)


def test_two_stage_produces_calibrated_probs_summing_to_one_and_shap(tmp_path):
    t1 = _synthetic_races(40, seed=1)
    t2 = _synthetic_races(30, seed=2)
    s1 = Stage1Model("ATTELE", ["f_form", "f_speed"], {"f_form": "Forme récente", "f_speed": "Vitesse / RK"}).fit(t1)
    t2["stage1_score"] = s1.predict_scores(t2)

    s2 = Stage2Calibrator("ATTELE").fit(t2)
    race = t2[t2["race_id"] == "R0"].copy()
    prep = s2.predict_probabilities(race, mode="PREPARATION")
    assert np.isclose(prep["p_fondamentale"].sum(), 1.0, atol=1e-6)
    assert prep["p_predepart"].isna().all()

    pre = s2.predict_probabilities(race, mode="PRE_DEPART")
    assert np.isclose(pre["p_fondamentale"].sum(), 1.0, atol=1e-6)
    assert np.isclose(pre["p_predepart"].sum(), 1.0, atol=1e-6)

    # Missing live odds fallback (Review Focus #3)
    race_no_odds = race.copy()
    race_no_odds["proba_marche_live"] = np.nan
    race_no_odds["log_ratio_cote"] = np.nan
    pre_fallback = s2.predict_probabilities(race_no_odds, mode="PRE_DEPART")
    assert np.allclose(pre_fallback["p_predepart"], pre_fallback["p_fondamentale"])

    # SHAP attributions
    shap_map = s1.explain_race(race, top_k=2)
    assert set(shap_map.keys()) == set(race["num_pmu"])

    # Persistence roundtrip
    s1.save(tmp_path / "s1.pkl")
    s2.save(tmp_path / "s2.json")
    assert np.allclose(Stage1Model.load(tmp_path / "s1.pkl").predict_scores(race), race["stage1_score"])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_models_two_stage.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `core/models/stage1.py` and `core/models/stage2.py`**

Implement `Stage1Model` with an explicit `FORBIDDEN_STAGE1_COLS` assertion on both `fit` and `predict_scores`, LightGBM `LGBMRanker` (or binary log-loss with race-grouped target — default to `LGBMRanker` with `lambdarank` relevance `{1: 5, 2: 3, 3: 2, 4: 1, 5: 1}` and small regularized trees `max_depth=4, num_leaves=15, min_child_samples=40`), plus `shap.TreeExplainer` grouped by French theme labels. Implement `Stage2Calibrator` minimizing exact per-race conditional negative log-likelihood via `scipy.optimize.minimize(..., method="L-BFGS-B")`, with automatic fallback to `p_fondamentale` whenever live odds are missing.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/test_models_two_stage.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add core/models/__init__.py core/models/stage1.py core/models/stage2.py tests/test_models_two_stage.py
git commit -m "feat: implement 2-stage LightGBM+SHAP and conditional logit engine"
```

---

### Task 6: Stern-Adjusted Plackett-Luce Monte-Carlo Multi-Bet Simulator

**Files:**
- Create: `core/models/simulator.py`
- Test: `tests/test_simulator.py`

**Interfaces:**
- Consumes: Calibrated win probability vector `dict[int, float]` from Task 5
- Produces:
  - `fit_stern_lambda(df_t2: pd.DataFrame, prob_col: str = "p_fondamentale") -> float` (fits $\lambda \in [0.7, 1.0]$ minimizing place log-loss on `T2`)
  - `RaceSimulator(win_probs: dict[int, float], stern_lambda: float = 0.85, n_draws: int = 20_000, seed: int = 42)`:
    - `runner_position_probs() -> dict[int, dict[str, float]]` (keys: `p_win`, `p_place` [Top-2 if ≤7 runners, Top-3 if ≥8], `p_top2`, `p_top4`, `p_top5`)
    - `ticket_probs(bet_type: str, bases: list[int], associes: list[int] = []) -> dict[str, float]` (for `E_QUINTE_PLUS` returns `{"ordre", "desordre", "bonus_4sur5", "bonus_3", "any_hit"}`; for all others returns `{"hit", "any_hit"}`)

- [ ] **Step 1: Write failing tests covering Top-2 ≤7 rule, Quinté+ Bonus 4sur5/Bonus 3, and performance (<100 ms) — Review Focus #1**

```python
# tests/test_simulator.py
import time
import numpy as np
from core.models.simulator import RaceSimulator


def test_small_field_uses_top2_for_place_rule():
    probs = {i: p for i, p in enumerate([0.35, 0.25, 0.15, 0.10, 0.08, 0.07], start=1)}
    sim = RaceSimulator(probs, stern_lambda=0.85, n_draws=20_000, seed=0)
    pos = sim.runner_position_probs()
    # Sum of Top-2 probabilities across all runners must equal 2.0
    assert np.isclose(sum(v["p_place"] for v in pos.values()), 2.0, atol=0.02)
    assert all(np.isclose(v["p_place"], v["p_top2"], atol=1e-6) for v in pos.values())


def test_standard_field_uses_top3_and_quinte_bonus_hierarchy_is_consistent():
    raw = np.array([0.24, 0.18, 0.14, 0.10, 0.08, 0.06, 0.05, 0.04, 0.03, 0.03, 0.02, 0.02, 0.01])
    probs = {i + 1: float(p) for i, p in enumerate(raw)}
    t0 = time.perf_counter()
    sim = RaceSimulator(probs, stern_lambda=0.85, n_draws=20_000, seed=7)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    assert elapsed_ms < 200  # Fast enough for interactive Streamlit + backtest

    pos = sim.runner_position_probs()
    assert np.isclose(sum(v["p_place"] for v in pos.values()), 3.0, atol=0.03)

    q = sim.ticket_probs("E_QUINTE_PLUS", bases=[1, 2], associes=[3, 4, 5, 6])
    assert 0.0 <= q["ordre"] <= q["desordre"] <= 1.0
    assert q["any_hit"] >= q["desordre"]
    assert q["any_hit"] >= q["bonus_4sur5"]
    assert q["any_hit"] >= q["bonus_3"]
    # Every draw falls into at most one mutually exclusive payout tier (Ordre > Désordre > B4s5 > B3)
    assert np.isclose(q["ordre"] + q["desordre"] + q["bonus_4sur5"] + q["bonus_3"], q["any_hit"], atol=1e-6)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_simulator.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `core/models/simulator.py`**

Implement vectorized Gumbel-top-5 sampling for Plackett-Luce (sampling stage 1 with $P_i$, then stages 2–5 with Stern-attenuated weights $P_i^{\lambda}$ via vectorized `np.argsort` / sequential masking in NumPy for speed). For `E_QUINTE_PLUS` champ réduit (`bases` + `associes`), compute exact PMU online mutually-exclusive highest-tier payout probabilities (`ordre`, `desordre`, `bonus_4sur5`, `bonus_3`) and expected number of winning combinations per tier (crucial for accurate champ réduit EV!). Implement `fit_stern_lambda` via `scipy.optimize.minimize_scalar` over `[0.7, 1.0]`.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/test_simulator.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add core/models/simulator.py tests/test_simulator.py
git commit -m "feat: add Stern-adjusted Plackett-Luce Monte-Carlo multi-bet simulator"
```

---

### Task 7: Empirical Online Payout Regressors & Bet Decision / Selectivity Engine

**Files:**
- Create: `core/betting/__init__.py`, `core/betting/payout_estimator.py`, `core/betting/decision.py`
- Test: `tests/test_betting_decision.py`

**Interfaces:**
- Consumes: `core/config.py` (`BASE_STAKES`, `FLEXI_OPTIONS`, `HIT_RATE_GUARDRAILS`, `DEFAULT_BUDGET_EUR`, `SELECTIVITY_BOUNDS`), `core/schemas.py` (`BetCandidate`, `Recommendation`), `core/models/simulator.py` (`RaceSimulator`)
- Produces:
  - `OnlinePayoutEstimator(discipline: str)`:
    - `fit(races_t2: pd.DataFrame, participants_t2: pd.DataFrame, payouts_t2: pd.DataFrame) -> OnlinePayoutEstimator`
    - `estimate_payout(bet_type: str, selection_odds: list[float], nb_partants: int, rank_label: str = "WIN") -> float` (expected payout per 1 full base stake in €)
    - `save(path: Path) -> None` / `OnlinePayoutEstimator.load(path: Path) -> OnlinePayoutEstimator`
  - `BetDecisionEngine(discipline: str, payout_estimator: OnlinePayoutEstimator)`:
    - `calibrate_on_t2(races_t2: list[dict], real_payouts_t2: pd.DataFrame, budget_eur: float = 10.0) -> BetDecisionEngine` (optimizes per-bet EV margins to meet strategy-level `HIT_RATE_GUARDRAILS` + `20–35 %` target coverage; sets `disabled_bet_types` for any family with `ROI <= 0 %` on `T2`)
    - `evaluate_race(race_meta: dict, runners_df: pd.DataFrame, simulator: RaceSimulator, budget_eur: float = 10.0) -> tuple[list[BetCandidate], Recommendation]`
    - `save(path: Path) -> None` / `BetDecisionEngine.load(path: Path) -> BetDecisionEngine`

- [ ] **Step 1: Write failing tests covering Flexi ticket construction, `DISABLED_ON_T2` circuit breaker, small-field ineligibility, and missing-odds `NO_BET` — Review Focus #1, #3**

```python
# tests/test_betting_decision.py
import numpy as np
import pandas as pd
from core.betting.decision import BetDecisionEngine, build_champ_reduit_cost
from core.betting.payout_estimator import OnlinePayoutEstimator
from core.models.simulator import RaceSimulator


def test_champ_reduit_flexi_cost_matches_user_examples():
    # Quinté+: 3 bases + 3 associés = C(3,2)=3 combos * 2€ = 6€
    assert build_champ_reduit_cost("E_QUINTE_PLUS", n_bases=3, n_associes=3, flexi=1.0) == 6.0
    # Quinté+: 2 bases + 5 associés = C(5,3)=10 combos * 1€ (Flexi 50%) = 10€
    assert build_champ_reduit_cost("E_QUINTE_PLUS", n_bases=2, n_associes=5, flexi=0.5) == 10.0
    # Quinté+: 2 bases + 4 associés = C(4,3)=4 combos * 1€ (Flexi 50%) = 4€
    assert build_champ_reduit_cost("E_QUINTE_PLUS", n_bases=2, n_associes=4, flexi=0.5) == 4.0
    # Super Pick 5: 2 bases + 5 associés = 10 combos * 0.50€ (Flexi 50%) = 5€
    assert build_champ_reduit_cost("SUPER_PICK_5", n_bases=2, n_associes=5, flexi=0.5) == 5.0


def test_disabled_bet_types_and_small_field_and_missing_odds_return_clean_trace():
    est = OnlinePayoutEstimator.default_fallback("ATTELE")
    engine = BetDecisionEngine("ATTELE", est)
    engine.disabled_bet_types = {"E_QUINTE_PLUS"}
    engine.ev_margins = {k: 0.05 for k in ["E_SIMPLE_GAGNANT", "E_SIMPLE_PLACE", "E_COUPLE_GAGNANT", "E_COUPLE_PLACE", "E_DEUX_SUR_QUATRE", "SUPER_PICK_5"]}

    # Small 6-runner race with missing odds -> NO_BET, exotics REJECTED
    race_meta = {"race_id": "R1", "nb_partants": 6, "is_quinte": False, "is_pick5": False, "mode": "PREPARATION"}
    runners = pd.DataFrame([
        {"num_pmu": i, "p_active": p, "cote_active": np.nan}
        for i, p in enumerate([0.30, 0.25, 0.15, 0.12, 0.10, 0.08], start=1)
    ])
    sim = RaceSimulator(dict(zip(runners["num_pmu"], runners["p_active"])), n_draws=5000, seed=1)
    cands, rec = engine.evaluate_race(race_meta, runners, sim, budget_eur=10.0)
    assert rec.bet_type == "NO_BET"
    assert any(c.bet_type == "E_DEUX_SUR_QUATRE" and c.status == "REJECTED" for c in cands)

    # Disabled Quinté+ on eligible 14-runner race must appear as DISABLED_ON_T2
    raw = np.linspace(0.20, 0.02, 14)
    raw = raw / raw.sum()
    runners14 = pd.DataFrame([{"num_pmu": i + 1, "p_active": float(p), "cote_active": float(1.0 / (p * 0.85))} for i, p in enumerate(raw)])
    sim14 = RaceSimulator(dict(zip(runners14["num_pmu"], runners14["p_active"])), n_draws=5000, seed=1)
    cands14, rec14 = engine.evaluate_race({"race_id": "R2", "nb_partants": 14, "is_quinte": True, "is_pick5": False, "mode": "PREPARATION"}, runners14, sim14, budget_eur=10.0)
    assert any(c.bet_type == "E_QUINTE_PLUS" and c.status == "DISABLED_ON_T2" for c in cands14)
    assert rec14.ticket_cost <= 10.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_betting_decision.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `core/betting/payout_estimator.py` and `core/betting/decision.py`**

Implement `OnlinePayoutEstimator` fitting log-linear Ridge regressions on `T2` historical `rapports-definitifs` (predicting log payout from log win odds of the selected runners and `log(nb_partants)`), with sensible analytic fallback priors (`default_fallback`) for tests/sparse tiers. Implement `BetDecisionEngine` with:
- Exact combinatorics & Flexi sizing (`build_champ_reduit_cost`) respecting the 10 € homogeneous budget (`5–10 €` for champs réduits, scaled stake for Simple/Couplé/2sur4).
- PMU eligibility checks (`e-2sur4` requires ≥10 runners, `e-Quinté+` requires `is_quinte`, `Super Pick 5` requires `is_pick5`).
- `calibrate_on_t2` grid-searching EV margins per bet family to enforce `ROI > 0 %` (else adding to `disabled_bet_types`), strategy-level `HIT_RATE_GUARDRAILS`, and overall coverage within `20–35 %`.
- Single-bet arbitration by fractional-Kelly risk-adjusted utility `expected_roi / sqrt(variance_per_euro)` so low-variance value bets aren't systematically drowned out by noisy exotic estimates.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/test_betting_decision.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add core/betting/__init__.py core/betting/payout_estimator.py core/betting/decision.py tests/test_betting_decision.py
git commit -m "feat: add online payout regressors and ROI-gated bet decision engine"
```

---

### Task 8: Blind November Backtest Evaluator & End-to-End Training CLI

**Files:**
- Create: `core/backtest/__init__.py`, `core/backtest/evaluator.py`
- Create: `scripts/train_and_backtest.py`
- Test: `tests/test_backtest_evaluator.py`

**Interfaces:**
- Consumes: `core/config.py` (`SPLIT_DATES`, `BASE_STAKES`), `core/schemas.py` (`BacktestSummary`), Tasks 4–7
- Produces:
  - `settle_ticket(rec: Recommendation, bet_cand: BetCandidate | None, race_payouts: pd.DataFrame) -> tuple[bool, float]` (computes exact hit flag and gross return in € on real online `rapports-definitifs`, scaling Flexi returns and handling missing payouts/dead-heats cleanly)
  - `evaluate_blind_period(races_df: pd.DataFrame, participants_df: pd.DataFrame, payouts_df: pd.DataFrame, reports_by_race: dict[str, RaceReport], slippage_levels: tuple[float, ...] = (0.0, 0.05, 0.10)) -> BacktestSummary`
  - CLI `scripts/train_and_backtest.py` running `T1` → `T2` → blind `T3` (for both `ATTELE` and `PLAT`, both `PREPARATION` and `PRE_DEPART` + slippage stress-tests), saving `artifacts/models/{attele,plat}/` and `artifacts/backtest_nov2026.json`

- [ ] **Step 1: Write failing tests covering Flexi settlement, Quinté+ Bonus 3 hit, missing payouts & slippage stress-test — Review Focus #5**

```python
# tests/test_backtest_evaluator.py
import pandas as pd
from core.backtest.evaluator import settle_ticket
from core.schemas import BetCandidate, Recommendation


def test_settle_ticket_handles_flexi_quinte_bonus3_and_missing_payouts():
    cand = BetCandidate(
        bet_type="E_QUINTE_PLUS",
        bases=[4, 7],
        associes=[11, 2, 9, 1],
        flexi=0.5,
        ticket_cost=4.0,
        p_hit=0.20,
        p_hit_breakdown={"ordre": 0.002, "desordre": 0.01, "bonus_4sur5": 0.05, "bonus_3": 0.138},
        expected_payout=5.2,
        expected_roi=0.30,
        risk_adjusted_score=0.04,
        status="RECOMMENDED",
        reason="OK",
    )
    rec = Recommendation(bet_type="E_QUINTE_PLUS", selection_label="2B+4A F50", ticket_cost=4.0, p_hit=0.20, expected_roi=0.30, summary="OK")
    # Real top 5 = [4, 7, 11, 14, 15] -> with 2 bases [4,7] + 4 associes [11,2,9,1],
    # C(3,2)=3 of the 4 combos contain top-3 [4,7,11] -> Bonus 3 payout = 3 * 0.5 (Flexi 50%) * 6.20€
    payouts = pd.DataFrame([
        {"bet_type": "E_QUINTE_PLUS", "rank_label": "BONUS_3", "combinaison": [4, 7, 11], "payout_per_base_eur": 6.20},
    ])
    hit, gross = settle_ticket(rec, cand, payouts)
    assert hit is True
    assert gross == 3 * 0.5 * 6.20

    # Missing payout table must not crash and returns (False, 0.0)
    hit_empty, gross_empty = settle_ticket(rec, cand, pd.DataFrame(columns=["bet_type", "rank_label", "combinaison", "payout_per_base_eur"]))
    assert hit_empty is False and gross_empty == 0.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_backtest_evaluator.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `core/backtest/evaluator.py` and `scripts/train_and_backtest.py`**

Implement exact PMU ticket settlement across all 7 online bet types (including multi-combo champ réduit multiplicities, Flexi scaling, dead-heat matching where multiple horses share a rank in `rapports-definitifs`, and safe `(False, 0.0)` when a payout is missing). Implement `evaluate_blind_period` reporting Log-loss, Brier score, 10-bin calibration curves, market-only & naive-favorite baselines, net ROI %, total staked/returned, hit-rates vs `HIT_RATE_GUARDRAILS`, race coverage %, and `-5 %` / `-10 %` slippage stress-tests for `PRE_DEPART`. Wire `scripts/train_and_backtest.py` enforcing strict `T1` / `T2` / `T3` date assertions so `T3` rows never enter any `.fit()` call.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/test_backtest_evaluator.py -v`
Expected: PASS (1 passed)

- [ ] **Step 5: Commit**

```bash
git add core/backtest/__init__.py core/backtest/evaluator.py scripts/train_and_backtest.py tests/test_backtest_evaluator.py
git commit -m "feat: add blind November backtest evaluator and training CLI"
```

---

### Task 9: Agent-Ready Tool Facade (`core/tools.py`) & Thin Streamlit V1 App

**Files:**
- Create: `core/tools.py`
- Create: `app/streamlit_app.py`
- Test: `tests/test_tools_and_decoupling.py`

**Interfaces:**
- Consumes: `core/ingestion/pmu_client.py`, `core/ingestion/parsers.py`, `core/features/*`, `core/models/*`, `core/betting/*`, `core/schemas.py`, `turfin-data-etudes-insights.json`
- Produces:
  - `list_races(date_iso: str, disciplines: tuple[str, ...] = ("ATTELE", "PLAT"), client: PMUOnlineClient | None = None) -> list[dict]`
  - `analyze_race(date_iso: str, reunion: int, course: int, mode: str = "PREPARATION", budget_eur: float = 10.0, refresh_live: bool = False, artifacts_dir: Path = Path("artifacts/models"), client: PMUOnlineClient | None = None) -> RaceReport`
  - `explain_runner(report: RaceReport, num_pmu: int) -> RunnerExplanation`
  - `simulate_ticket(report: RaceReport, bet_type: str, bases: list[int], associes: list[int] = [], flexi: float = 1.0) -> TicketSimulation`
  - `get_domain_insight(signal_code: str) -> dict` (reads `turfin-data-etudes-insights.json`)
  - Launchable Streamlit app: `.venv/bin/streamlit run app/streamlit_app.py`

- [ ] **Step 1: Write failing tests verifying tool contracts, zero Streamlit dependency in `core/`, and `get_domain_insight`**

```python
# tests/test_tools_and_decoupling.py
import ast
from pathlib import Path
from core.schemas import RaceMeta, RaceReport, Recommendation, RunnerReport
from core.tools import explain_runner, get_domain_insight, simulate_ticket


def test_core_package_has_zero_streamlit_imports():
    for py_file in Path("core").rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(alias.name != "streamlit" for alias in node.names), str(py_file)
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("streamlit"), str(py_file)


def test_get_domain_insight_reads_turfin_json():
    ins = get_domain_insight("REFERRE_APRES_D4")
    assert ins["etude_id"] == "referre"
    assert "resume" in ins


def test_simulate_ticket_and_explain_runner_work_from_race_report():
    runners = [
        RunnerReport(
            num_pmu=i, nom=f"H{i}", driver_jockey="D", entraineur="E",
            p_fondamentale=p, p_predepart=p, p_marche=p, cote_matin=round(1 / p, 1),
            cote_live=round(1 / p, 1), variation_cote=0.0, edge=0.0, ev_sg=-0.1,
            p_place=min(0.95, p * 2.5), p_top4=min(0.98, p * 3.0),
            top_positive_factors=[], top_negative_factors=[], alerts=[],
        )
        for i, p in enumerate([0.30, 0.22, 0.16, 0.12, 0.10, 0.06, 0.04], start=1)
    ]
    report = RaceReport(
        race_meta=RaceMeta(
            race_id="29112026_R1_C1", date="2026-11-29", reunion=1, course=1,
            hippodrome="VINCENNES", discipline="ATTELE", distance=2700, nb_partants=7,
            is_quinte=False, is_pick5=False, mode="PRE_DEPART",
            timestamp_utc="2026-11-29T12:00:00Z", readability_score=0.7, entropy_norm=0.75,
        ),
        runners=runners,
        bet_candidates=[],
        recommendation=Recommendation(bet_type="NO_BET", selection_label="Passer", ticket_cost=0.0, p_hit=0.0, expected_roi=0.0, summary=""),
    )
    sim = simulate_ticket(report, "E_COUPLE_PLACE", bases=[1, 2], associes=[], flexi=1.0)
    assert sim.ticket_cost == 1.0
    assert 0.0 < sim.p_hit < 1.0
    exp = explain_runner(report, 1)
    assert exp.num_pmu == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_tools_and_decoupling.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `core/tools.py` and `app/streamlit_app.py`**

Implement `core/tools.py` wiring live/cached PMU fetching (with `save_snapshot=True` when `mode == "PRE_DEPART"`), discipline model loading (`attele` vs `plat`), `Stage1Model` + `Stage2Calibrator` + `RaceSimulator` + `BetDecisionEngine`, and `turfin-data-etudes-insights.json` lookup. Implement `app/streamlit_app.py` with the exact 2-tab layout from spec §5.6:
- **Onglet 1 — Analyse de Course**: Date / Réunion / Course selectors (`ATTELE` & `PLAT`), budget input (`10 €`), `Préparation` / `Pré-départ` toggle + `Rafraîchir cotes en direct` button, recommendation banner + expandable decision trace (`bet_candidates`), sortable runners table with alert badges, runner SHAP drawer (for cross-checking heats), and interactive ticket simulator (supporting Flexi & Quinté+ Bonus breakdown).
- **Onglet 2 — Backtest Novembre 2026**: loads `artifacts/backtest_nov2026.json` and displays Attelé vs Plat, Préparation vs Pré-départ + `-5 %` / `-10 %` slippage stress-tests, net ROI, calibration curves, hit-rates vs guardrails, and coverage %.

- [ ] **Step 4: Run full test suite & Streamlit smoke check**

Run: `.venv/bin/pytest -v && .venv/bin/python -m py_compile app/streamlit_app.py`
Expected: All unit & integration tests PASS, zero syntax errors.

- [ ] **Step 5: Commit**

```bash
git add core/tools.py app/streamlit_app.py tests/test_tools_and_decoupling.py
git commit -m "feat: add agent-ready core/tools facade and Streamlit V1 UI"
```

---

## End-to-End Verification Runbook (Post-Task 9)

Once all 9 tasks pass their unit/integration tests, execute the real historical pipeline:
1. **Ingest 19 months online PMU.fr data:** `.venv/bin/python -m core.ingestion.store --start 2025-05-01 --end 2026-11-30` *(confirm on a 2-day smoke test first that live PMU JSON field names for `rapports-definitifs` and `performances-detaillees/pretty` match `parsers.py`!)*.
2. **Train `T1`, calibrate `T2`, audit blind November `T3`:** `.venv/bin/python scripts/train_and_backtest.py`
3. **Inspect `artifacts/backtest_nov2026.json`** and launch the app: `.venv/bin/streamlit run app/streamlit_app.py`.
