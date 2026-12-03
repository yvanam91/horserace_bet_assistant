"""Agent-ready pure-Python tool facade for PMU.fr online race analysis (zero Streamlit, zero LLM)."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from datetime import date, datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from core.betting.decision import (
    BetDecisionEngine,
    build_champ_reduit_cost,
    count_ticket_combos,
)
from core.betting.payout_estimator import OnlinePayoutEstimator, _canonical_bet_type
from core.config import (
    BASE_STAKES,
    DEFAULT_BUDGET_EUR,
    DISCIPLINES,
    FLEXI_OPTIONS,
    TURFIN_INSIGHTS_PATH,
)
from core.features.attele import build_attele_features
from core.features.common import build_common_features
from core.features.plat import build_plat_features
from core.ingestion.parsers import (
    parse_participants,
    parse_performances_detaillees,
    parse_programme,
)
from core.ingestion.pmu_client import PMUOnlineClient
from core.ingestion.store import _merge_course_details
from core.models.simulator import RaceSimulator
from core.models.stage1 import Stage1Model
from core.models.stage2 import Stage2Calibrator
from core.schemas import (
    DailyRaceDigest,
    DailySummaryReport,
    FactorImpact,
    RaceMeta,
    RaceReport,
    RunnerAlert,
    RunnerExplanation,
    RunnerReport,
    TicketSimulation,
)

DEFAULT_CACHE_DIR: Path = Path("data/raw_cache")
DEFAULT_SNAPSHOT_DIR: Path = Path("data/snapshots")
DEFAULT_ARTIFACTS_DIR: Path = Path("artifacts/models")
DEFAULT_HISTORY_DIR: Path = Path("data/parquet")
DEFAULT_BACKTEST_REPORT_PATH: Path = Path("artifacts/backtest_nov2026.json")

_VALID_MODES: frozenset[str] = frozenset({"PREPARATION", "PRE_DEPART"})
_PARIS_TZ = ZoneInfo("Europe/Paris")
_HISTORY_COLS: tuple[str, ...] = (
    "race_id",
    "date",
    "discipline",
    "hippodrome",
    "num_pmu",
    "driver_jockey",
    "entraineur",
    "ordre_arrivee",
)

_QUINTE_TIERS: tuple[tuple[str, str], ...] = (
    ("ordre", "ORDRE"),
    ("desordre", "DESORDRE"),
    ("bonus_4sur5", "BONUS_4SUR5"),
    ("bonus_3", "BONUS_3"),
)

# Maps the 6 explicit Turfin alert codes to (insight_id, hierarchie_categorie)
_SIGNAL_CODE_MAPPING: dict[str, tuple[str, str]] = {
    "REFERRE_APRES_D4": ("ins-referre-01", "signaux_negatifs_forts_elimination"),
    "AVIS_ENTRAINEUR_NEGATIF": ("ins-avis-02", "signaux_negatifs_forts_elimination"),
    "HAUSSE_COTE_30PCT": ("ins-cote-02", "signaux_negatifs_forts_elimination"),
    "CHUTE_COTE_30PCT": ("ins-cote-01", "signaux_positifs_forts_renforcement"),
    "D4_1RE_FOIS_OUTSIDER": ("ins-deferre-01", "signaux_positifs_forts_renforcement"),
    "AVIS_POSITIF_PRICED_IN": ("ins-avis-01", "faux_signaux_ou_deja_integres_par_le_marche"),
}


def _get_client(client: PMUOnlineClient | None) -> PMUOnlineClient:
    if client is not None:
        return client
    return PMUOnlineClient(
        cache_dir=DEFAULT_CACHE_DIR,
        snapshot_dir=DEFAULT_SNAPSHOT_DIR,
    )


def _date_iso_to_pmu(date_iso: str) -> str:
    day = date.fromisoformat(str(date_iso).strip())
    return day.strftime("%d%m%Y")


def _safe_opt_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    return fval if math.isfinite(fval) else None


def _safe_int(*values: Any, default: int = 0) -> int:
    for val in values:
        if val is None:
            continue
        try:
            fval = float(val)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fval):
            return int(fval)
    return int(default)


def _safe_str(*values: Any, default: str = "") -> str:
    for val in values:
        if val is None:
            continue
        if isinstance(val, float) and not math.isfinite(val):
            continue
        text = str(val).strip()
        if text and text.lower() != "nan":
            return text
    return str(default)


def _compute_entropy_readability(probs: Sequence[float]) -> tuple[float, float]:
    n = len(probs)
    if n <= 1:
        return 0.0, 1.0
    arr = np.asarray(probs, dtype=np.float64)
    total = float(np.sum(arr))
    if not np.isfinite(total) or total <= 0.0:
        return 1.0, 0.0
    p = np.clip(arr / total, 1e-12, 1.0)
    h = float(-np.sum(p * np.log(p)))
    h_norm = float(np.clip(h / math.log(float(n)), 0.0, 1.0))
    return h_norm, float(1.0 - h_norm)


def _load_prior_history(history_dir: Path | None, date_iso: str) -> pd.DataFrame | None:
    """Load strictly prior (`date < date_iso`) participant outcomes if local Parquet exists."""
    if history_dir is None:
        return None
    hist_path = Path(history_dir) / "participants.parquet"
    if not hist_path.exists():
        return None
    try:
        schema_names = set(pq.read_schema(hist_path).names)
        cols = [c for c in _HISTORY_COLS if c in schema_names]
        if not cols or "date" not in cols:
            return None
        hist_df = pd.read_parquet(hist_path, columns=cols)
    except Exception:
        return None
    if hist_df.empty:
        return None
    hist_df = hist_df.loc[hist_df["date"].astype(str) < str(date_iso)].copy()
    return hist_df if not hist_df.empty else None


@lru_cache(maxsize=1)
def _load_turfin_insights_payload() -> dict[str, Any]:
    if not TURFIN_INSIGHTS_PATH.exists():
        return {}
    return json.loads(TURFIN_INSIGHTS_PATH.read_text(encoding="utf-8"))


def get_domain_insight(signal_code: str) -> dict[str, Any]:
    """Return structured Turfin Data domain insight for an alert or study code.

    Supports all 6 Turfin alert codes (`REFERRE_APRES_D4`, `AVIS_ENTRAINEUR_NEGATIF`,
    `HAUSSE_COTE_30PCT`, `CHUTE_COTE_30PCT`, `D4_1RE_FOIS_OUTSIDER`,
    `AVIS_POSITIF_PRICED_IN`), as well as direct insight IDs or study IDs.
    Raises ``KeyError`` on unknown codes.
    """
    raw_code = str(signal_code).strip()
    code_upper = raw_code.upper()
    code_lower = raw_code.lower()

    payload = _load_turfin_insights_payload()
    insights_list: list[dict[str, Any]] = payload.get("insights") or []
    insights_by_id = {
        str(item.get("id", "")).lower(): item
        for item in insights_list
        if isinstance(item, dict) and item.get("id")
    }

    if code_upper in _SIGNAL_CODE_MAPPING:
        insight_id, hier_cat = _SIGNAL_CODE_MAPPING[code_upper]
        ins = insights_by_id.get(insight_id.lower())
        if ins is not None:
            return {
                "signal_code": code_upper,
                "insight_id": ins.get("id", insight_id),
                "etude_id": ins.get("etude_id", ""),
                "signal": ins.get("titre", code_upper),
                "resume": ins.get("resume", ""),
                "detail": ins.get("detail", ""),
                "usage_pratique": ins.get("usage_pratique", ""),
                "categorie": ins.get("categorie", hier_cat),
                "hierarchie_categorie": hier_cat,
                "signal_type": ins.get("signal_type", ""),
                "force_signal": ins.get("force_signal", ""),
                "chiffres_cles": dict(ins.get("chiffres_cles") or {}),
                "source_url": ins.get("source_url", ""),
            }

    if code_lower in insights_by_id:
        ins = insights_by_id[code_lower]
        return {
            "signal_code": raw_code,
            "insight_id": ins.get("id", raw_code),
            "etude_id": ins.get("etude_id", ""),
            "signal": ins.get("titre", raw_code),
            "resume": ins.get("resume", ""),
            "detail": ins.get("detail", ""),
            "usage_pratique": ins.get("usage_pratique", ""),
            "categorie": ins.get("categorie", ""),
            "signal_type": ins.get("signal_type", ""),
            "force_signal": ins.get("force_signal", ""),
            "chiffres_cles": dict(ins.get("chiffres_cles") or {}),
            "source_url": ins.get("source_url", ""),
        }

    for etude in payload.get("etudes") or []:
        if isinstance(etude, dict) and str(etude.get("id", "")).lower() == code_lower:
            return {
                "signal_code": raw_code,
                "etude_id": etude.get("id", ""),
                "signal": etude.get("titre", raw_code),
                "resume": etude.get("verdict_en_une_phrase", ""),
                "detail": etude.get("explication_mecanisme", ""),
                "categorie": "etude",
                "source_url": etude.get("url", ""),
            }

    raise KeyError(f"Unknown domain insight signal_code: {signal_code!r}")


def get_model_status(artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR) -> dict[str, bool]:
    """Return whether required trained artifacts exist for each supported discipline."""
    base = Path(artifacts_dir)
    status: dict[str, bool] = {}
    required = ("stage1.pkl", "stage2.json", "stern_lambda.json", "decision_engine.json")
    for disc in DISCIPLINES:
        disc_dir = base / disc.lower()
        status[disc] = all((disc_dir / fname).exists() for fname in required)
    return status


def load_backtest_report(
    report_path: Path = DEFAULT_BACKTEST_REPORT_PATH,
) -> dict[str, Any] | None:
    """Load the consolidated blind November backtest JSON if present, else return None."""
    target = Path(report_path)
    if not target.exists():
        return None
    return json.loads(target.read_text(encoding="utf-8"))


def load_race_sim_params(
    discipline: str,
    mode: str = "PREPARATION",
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
) -> tuple[float, OnlinePayoutEstimator]:
    """Load calibrated ``(stern_lambda, payout_estimator)`` from artifacts with clean fallback."""
    disc = str(discipline).strip().upper()
    mode_norm = str(mode).strip().upper()
    disc_dir = Path(artifacts_dir) / disc.lower()

    stern_lambda = 0.85
    stern_path = disc_dir / "stern_lambda.json"
    if stern_path.exists():
        try:
            stern_payload = json.loads(stern_path.read_text(encoding="utf-8"))
            if mode_norm == "PRE_DEPART" and "stern_lambda_predepart" in stern_payload:
                stern_lambda = float(stern_payload["stern_lambda_predepart"])
            else:
                stern_lambda = float(stern_payload["stern_lambda"])
        except Exception:
            stern_lambda = 0.85

    engine_path = (
        disc_dir / "decision_engine_predepart.json"
        if mode_norm == "PRE_DEPART" and (disc_dir / "decision_engine_predepart.json").exists()
        else disc_dir / "decision_engine.json"
    )
    if engine_path.exists():
        try:
            engine = BetDecisionEngine.load(engine_path)
            return stern_lambda, engine.payout_estimator
        except Exception:
            pass

    return stern_lambda, OnlinePayoutEstimator.default_fallback(disc)


def list_races(
    date_iso: str,
    disciplines: tuple[str, ...] = ("ATTELE", "PLAT"),
    client: PMUOnlineClient | None = None,
    use_cache: bool = True,
) -> list[dict[str, Any]]:
    """Query PMU.fr online programme and return sorted FRA races matching ``disciplines``."""
    date_str = _date_iso_to_pmu(date_iso)
    pmu = _get_client(client)
    raw_prog = pmu.get_programme(date_str, use_cache=use_cache)
    races = parse_programme(raw_prog, date_iso=str(date_iso).strip(), finished_only=False)

    allowed = {str(d).strip().upper() for d in disciplines}
    filtered = [r for r in races if str(r.get("discipline", "")).upper() in allowed]
    filtered.sort(key=lambda r: (int(r.get("reunion", 0)), int(r.get("course", 0))))
    return filtered


def _load_discipline_artifacts(
    discipline: str,
    mode: str,
    artifacts_dir: Path,
) -> tuple[Stage1Model, Stage2Calibrator, float, BetDecisionEngine]:
    disc_dir = Path(artifacts_dir) / discipline.lower()
    stage1_path = disc_dir / "stage1.pkl"
    stage2_path = disc_dir / "stage2.json"
    stern_path = disc_dir / "stern_lambda.json"
    pre_engine_path = disc_dir / "decision_engine_predepart.json"
    prep_engine_path = disc_dir / "decision_engine.json"
    engine_path = (
        pre_engine_path
        if mode == "PRE_DEPART" and pre_engine_path.exists()
        else prep_engine_path
    )

    missing = [
        str(p)
        for p in (stage1_path, stage2_path, stern_path, engine_path)
        if not p.exists()
    ]
    if missing:
        raise FileNotFoundError(
            f"Missing trained model artifact(s) for {discipline} in {disc_dir}: {missing}. "
            "Run `python scripts/train_and_backtest.py` to generate them."
        )

    stage1 = Stage1Model.load(stage1_path)
    stage2 = Stage2Calibrator.load(stage2_path)
    stern_payload = json.loads(stern_path.read_text(encoding="utf-8"))
    if mode == "PRE_DEPART" and "stern_lambda_predepart" in stern_payload:
        stern_lambda = float(stern_payload["stern_lambda_predepart"])
    else:
        stern_lambda = float(stern_payload["stern_lambda"])
    decision_engine = BetDecisionEngine.load(engine_path)
    return stage1, stage2, stern_lambda, decision_engine


def _extract_pays_code(obj: dict[str, Any] | None) -> str | None:
    if not isinstance(obj, dict):
        return None
    pays = obj.get("pays")
    code = pays.get("code") if isinstance(pays, dict) else pays
    if code is None:
        return None
    text = str(code).strip().upper()
    return text or None


def _find_non_fra_country(
    raw_prog: dict[str, Any] | None, reunion_num: int, course_num: int
) -> str | None:
    if not isinstance(raw_prog, dict):
        return None
    reunions = (raw_prog.get("programme") or {}).get("reunions") or []
    for reunion in reunions:
        if not isinstance(reunion, dict):
            continue
        r_num = reunion.get("numOfficiel")
        if r_num is None:
            continue
        try:
            if int(r_num) != reunion_num:
                continue
        except (TypeError, ValueError):
            continue
        pays_code = _extract_pays_code(reunion)
        for course in reunion.get("courses") or []:
            if not isinstance(course, dict):
                continue
            c_num = course.get("numOrdre")
            if c_num is None:
                continue
            try:
                if int(c_num) != course_num:
                    continue
            except (TypeError, ValueError):
                continue
            c_pays = _extract_pays_code(course) or pays_code
            if c_pays is not None and c_pays != "FRA":
                return c_pays
        if pays_code is not None and pays_code != "FRA":
            return pays_code
    return None


def _build_race_meta_from_course_fallback(
    date_iso: str, reunion: int, course: int, raw_course: dict[str, Any] | None
) -> dict[str, Any] | None:
    if not isinstance(raw_course, dict):
        return None
    pays_code = _extract_pays_code(raw_course)
    if pays_code is None and isinstance(raw_course.get("hippodrome"), dict):
        pays_code = _extract_pays_code(raw_course.get("hippodrome"))
    if pays_code is not None and pays_code != "FRA":
        return None
    discipline = str(raw_course.get("discipline") or "").strip().upper()
    if discipline not in DISCIPLINES:
        return None
    paris = raw_course.get("paris") or []
    bet_types = {
        p.get("typePari") for p in paris if isinstance(p, dict) and p.get("typePari")
    }
    hippo = raw_course.get("hippodrome")
    if isinstance(hippo, dict):
        hippo_name = hippo.get("libelleCourt") or hippo.get("libelleLong") or "INCONNU"
    else:
        hippo_name = str(hippo or "INCONNU")
    return {
        "race_id": f"{date_iso}_R{reunion}_C{course}",
        "date": date_iso,
        "reunion": reunion,
        "course": course,
        "hippodrome": hippo_name,
        "discipline": discipline,
        "distance": raw_course.get("distance") or 0,
        "corde": raw_course.get("corde"),
        "allocation": raw_course.get("montantPrix") or raw_course.get("allocation"),
        "nb_partants_declares": raw_course.get("nombreDeclaresPartants"),
        "surface": raw_course.get("typePiste") or raw_course.get("surface"),
        "terrain": None,
        "categorie_particularite": raw_course.get("categorieParticularite"),
        "mode_depart": raw_course.get("modeDepart"),
        "statut": raw_course.get("statut"),
        "is_quinte": bool(bet_types & {"E_QUINTE_PLUS", "QUINTE_PLUS"}),
        "is_pick5": bool(bet_types & {"E_PICK5", "PICK5", "SUPER_PICK_5"}),
        "heure_depart": raw_course.get("heureDepart"),
    }


def analyze_race(
    date_iso: str,
    reunion: int,
    course: int,
    mode: str = "PREPARATION",
    budget_eur: float = DEFAULT_BUDGET_EUR,
    refresh_live: bool = False,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    history_dir: Path | None = DEFAULT_HISTORY_DIR,
    client: PMUOnlineClient | None = None,
    n_draws: int = 20_000,
) -> RaceReport:
    """Analyze a single PMU.fr ATTELE or PLAT race and return a JSON-serializable RaceReport."""
    mode_norm = str(mode).strip().upper()
    if mode_norm not in _VALID_MODES:
        raise ValueError(f"Invalid mode {mode!r}; expected one of {sorted(_VALID_MODES)}.")

    date_clean = str(date_iso).strip()
    date_str = _date_iso_to_pmu(date_clean)
    reunion_num = int(reunion)
    course_num = int(course)
    pmu = _get_client(client)

    is_live_fetch = bool(refresh_live) or (mode_norm == "PRE_DEPART")
    use_static_cache = not bool(refresh_live)

    raw_prog = pmu.get_programme(date_str, use_cache=use_static_cache)
    non_fra_country = _find_non_fra_country(raw_prog, reunion_num, course_num)
    if non_fra_country is not None:
        raise ValueError(
            f"Race {date_clean} R{reunion_num}C{course_num} is outside FRA scope (pays={non_fra_country!r})."
        )
    prog_races = parse_programme(raw_prog, date_iso=date_clean, finished_only=False)
    race_meta = next(
        (
            r
            for r in prog_races
            if int(r["reunion"]) == reunion_num and int(r["course"]) == course_num
        ),
        None,
    )

    raw_course = pmu.get_course(date_str, reunion_num, course_num, use_cache=use_static_cache)
    if race_meta is None:
        race_meta = _build_race_meta_from_course_fallback(
            date_clean, reunion_num, course_num, raw_course
        )
    if race_meta is None:
        raise ValueError(
            f"Race {date_clean} R{reunion_num}C{course_num} not found in PMU FRA ATTELE/PLAT programme."
        )

    race_meta = dict(race_meta)
    _merge_course_details(race_meta, raw_course)

    discipline = str(race_meta.get("discipline", "")).strip().upper()
    if discipline not in DISCIPLINES:
        raise ValueError(f"Unsupported discipline {discipline!r}; expected one of {DISCIPLINES}.")

    stage1, stage2, stern_lambda, decision_engine = _load_discipline_artifacts(
        discipline=discipline,
        mode=mode_norm,
        artifacts_dir=Path(artifacts_dir),
    )

    raw_parts = pmu.get_participants(
        date_str,
        reunion_num,
        course_num,
        use_cache=not is_live_fetch,
        save_snapshot=is_live_fetch,
    )
    part_rows = parse_participants(raw_parts, race_meta)
    if not part_rows:
        raise ValueError(
            f"No active starters found for {date_clean} R{reunion_num}C{course_num}."
        )

    raw_perfs = pmu.get_performances_detaillees(
        date_str, reunion_num, course_num, use_cache=use_static_cache
    )
    perf_rows = parse_performances_detaillees(raw_perfs, str(race_meta["race_id"]))

    participants_df = pd.DataFrame(part_rows)
    if mode_norm == "PREPARATION":
        participants_df["cote_live"] = np.nan
    past_perfs_df = pd.DataFrame(perf_rows) if perf_rows else None
    history_df = _load_prior_history(history_dir, date_clean)

    common_df = build_common_features(participants_df, past_perfs_df, history_df=history_df)
    if discipline == "ATTELE":
        feat_df, _ = build_attele_features(common_df, past_perfs_df, history_df=history_df)
    else:
        feat_df, _ = build_plat_features(common_df, past_perfs_df)

    feat_df = feat_df.copy()
    feat_df["stage1_score"] = stage1.predict_scores(feat_df)
    shap_by_runner = stage1.explain_race(feat_df, top_k=3)
    scored_df = stage2.predict_probabilities(feat_df, mode=mode_norm)

    # Strictly isolate mode-appropriate active probabilities & odds for evaluation
    eval_df = scored_df.copy()
    if mode_norm == "PREPARATION":
        eval_df["p_active"] = pd.to_numeric(eval_df["p_fondamentale"], errors="coerce")
        eval_df["cote_active"] = pd.to_numeric(eval_df.get("cote_matin", np.nan), errors="coerce")
        eval_df["cote_live"] = np.nan
    else:
        p_pre_s = pd.to_numeric(eval_df.get("p_predepart", np.nan), errors="coerce")
        p_fond_s = pd.to_numeric(eval_df["p_fondamentale"], errors="coerce")
        eval_df["p_active"] = p_pre_s.where(p_pre_s.notna(), p_fond_s)
        c_live_s = pd.to_numeric(eval_df.get("cote_live", np.nan), errors="coerce")
        c_mat_s = pd.to_numeric(eval_df.get("cote_matin", np.nan), errors="coerce")
        eval_df["cote_active"] = c_live_s.where(c_live_s.notna() & (c_live_s > 1.0), c_mat_s)

    win_probs = {
        int(r.num_pmu): float(r.p_active)
        for r in eval_df.itertuples(index=False)
        if np.isfinite(r.p_active) and float(r.p_active) >= 0.0
    }
    if len(win_probs) < 2 or sum(win_probs.values()) <= 0.0:
        raise ValueError(
            f"Insufficient valid runner probabilities for {date_clean} R{reunion_num}C{course_num}."
        )

    sim = RaceSimulator(win_probs, stern_lambda=stern_lambda, n_draws=int(n_draws), seed=42)
    pos_probs = sim.runner_position_probs()

    nb_partants = len(scored_df)
    is_quinte = bool(race_meta.get("is_quinte", False))
    is_pick5 = bool(race_meta.get("is_pick5", False))
    entropy_norm, readability_score = _compute_entropy_readability(list(win_probs.values()))

    eval_meta = {
        "race_id": str(race_meta["race_id"]),
        "date": date_clean,
        "nb_partants": nb_partants,
        "is_quinte": is_quinte,
        "is_pick5": is_pick5,
        "mode": mode_norm,
        "readability_score": readability_score,
    }
    candidates, recommendation = decision_engine.evaluate_race(
        eval_meta, eval_df, sim, budget_eur=float(budget_eur)
    )

    runners_out: list[RunnerReport] = []
    for row in scored_df.to_dict(orient="records"):
        num = int(row["num_pmu"])
        p_fond = float(_safe_opt_float(row.get("p_fondamentale")) or 0.0)
        p_pre = _safe_opt_float(row.get("p_predepart")) if mode_norm == "PRE_DEPART" else None
        p_active = p_pre if (mode_norm == "PRE_DEPART" and p_pre is not None) else p_fond

        cote_matin = _safe_opt_float(row.get("cote_matin"))
        cote_live = _safe_opt_float(row.get("cote_live")) if mode_norm == "PRE_DEPART" else None
        variation = (
            _safe_opt_float(row.get("variation_cote")) if mode_norm == "PRE_DEPART" else None
        )

        if mode_norm == "PRE_DEPART":
            p_mkt = _safe_opt_float(row.get("proba_marche_live")) or _safe_opt_float(
                row.get("proba_marche_matin")
            )
            active_odds = (
                cote_live if (cote_live is not None and cote_live > 1.0) else cote_matin
            )
        else:
            p_mkt = _safe_opt_float(row.get("proba_marche_matin"))
            active_odds = cote_matin

        edge = (p_active - p_mkt) if p_mkt is not None else None
        ev_sg = (
            (p_active * active_odds - 1.0)
            if (active_odds is not None and active_odds > 1.0)
            else None
        )

        pos_factors_raw, neg_factors_raw = shap_by_runner.get(num, ([], []))
        pos_factors = [
            FactorImpact(
                label=str(item.get("label") or item.get("feature_group") or ""),
                value=item.get("value"),
                impact=float(item.get("impact", 0.0)),
            )
            for item in pos_factors_raw
        ]
        neg_factors = [
            FactorImpact(
                label=str(item.get("label") or item.get("feature_group") or ""),
                value=item.get("value"),
                impact=float(item.get("impact", 0.0)),
            )
            for item in neg_factors_raw
        ]

        raw_alerts = row.get("alerts")
        parsed_alerts: list[RunnerAlert] = []
        if isinstance(raw_alerts, list):
            for al in raw_alerts:
                if not isinstance(al, dict):
                    continue
                code = str(al.get("code") or "")
                if mode_norm == "PREPARATION" and code in {
                    "HAUSSE_COTE_30PCT",
                    "CHUTE_COTE_30PCT",
                }:
                    continue
                sev = str(al.get("severity") or "info")
                if sev not in {"positive", "negative", "warning", "info"}:
                    sev = "info"
                parsed_alerts.append(
                    RunnerAlert(
                        code=code,
                        severity=sev,  # type: ignore[arg-type]
                        label=str(al.get("label") or ""),
                        message=str(al.get("message") or ""),
                    )
                )

        pp_runner = pos_probs.get(num, {})
        runners_out.append(
            RunnerReport(
                num_pmu=num,
                nom=_safe_str(row.get("nom"), default=f"N°{num}"),
                driver_jockey=_safe_str(row.get("driver_jockey"), default=""),
                entraineur=_safe_str(row.get("entraineur"), default=""),
                p_fondamentale=p_fond,
                p_predepart=p_pre,
                p_marche=p_mkt,
                cote_matin=cote_matin,
                cote_live=cote_live,
                variation_cote=variation,
                edge=edge,
                ev_sg=ev_sg,
                p_place=float(pp_runner.get("p_place", 0.0)),
                p_top4=float(pp_runner.get("p_top4", 0.0)),
                top_positive_factors=pos_factors,
                top_negative_factors=neg_factors,
                alerts=parsed_alerts,
            )
        )

    runners_out.sort(
        key=lambda r: (
            -(r.p_predepart if r.p_predepart is not None else r.p_fondamentale),
            r.num_pmu,
        )
    )

    return RaceReport(
        race_meta=RaceMeta(
            race_id=str(race_meta["race_id"]),
            date=date_clean,
            reunion=reunion_num,
            course=course_num,
            hippodrome=_safe_str(race_meta.get("hippodrome"), default="INCONNU"),
            discipline=discipline,  # type: ignore[arg-type]
            distance=_safe_int(race_meta.get("distance"), default=0),
            nb_partants=nb_partants,
            is_quinte=is_quinte,
            is_pick5=is_pick5,
            mode=mode_norm,  # type: ignore[arg-type]
            timestamp_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            readability_score=readability_score,
            entropy_norm=entropy_norm,
        ),
        runners=runners_out,
        bet_candidates=candidates,
        recommendation=recommendation,
    )


def _format_heure_depart(raw_val: Any) -> str | None:
    if raw_val is None:
        return None
    if isinstance(raw_val, (int, float)):
        fval = float(raw_val)
        if not math.isfinite(fval) or fval <= 0.0:
            return None
        ts_sec = fval / 1000.0 if fval > 1e11 else fval
        try:
            return datetime.fromtimestamp(ts_sec, tz=_PARIS_TZ).strftime("%H:%M")
        except (OverflowError, OSError, ValueError):
            return None
    text = str(raw_val).strip()
    return text or None


def scan_day_races(
    date_iso: str,
    *,
    budget_eur: float = DEFAULT_BUDGET_EUR,
    disciplines: tuple[str, ...] = DISCIPLINES,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    history_dir: Path | None = DEFAULT_HISTORY_DIR,
    client: PMUOnlineClient | None = None,
    n_draws: int = 5_000,
    refresh_programme: bool = False,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> DailySummaryReport:
    """Scan all FRA ATTELE/PLAT races for ``date_iso`` strictly in PREPARATION mode.

    Loads prior Parquet history and trained discipline artifacts once, skips TreeSHAP
    attributions, and isolates per-race errors cleanly so the daily overview never aborts.
    When ``refresh_programme=True``, bypasses stale intraday cache reads for programme and
    participants (updating the cache on disk) while keeping immutable past performances cached.
    """
    date_clean = str(date_iso).strip()
    date_str = _date_iso_to_pmu(date_clean)
    pmu = _get_client(client)

    raw_prog = pmu.get_programme(date_str, use_cache=True, force_refresh=bool(refresh_programme))
    if raw_prog is None and getattr(pmu, "last_request_failed", False):
        raise RuntimeError(
            f"Impossible de récupérer le programme PMU.fr pour le {date_clean} (erreur réseau)."
        )
    allowed = {str(d).strip().upper() for d in disciplines}
    races = [
        r
        for r in parse_programme(raw_prog, date_iso=date_clean, finished_only=False)
        if str(r.get("discipline", "")).upper() in allowed
    ]
    races.sort(key=lambda r: (int(r.get("reunion", 0)), int(r.get("course", 0))))
    n_total = len(races)

    # Pre-load prior history & PREPARATION model bundles once across all races
    history_df = _load_prior_history(history_dir, date_clean)
    bundles: dict[str, tuple[Stage1Model, Stage2Calibrator, float, BetDecisionEngine]] = {}
    for disc in {str(r.get("discipline", "")).strip().upper() for r in races}:
        if disc not in DISCIPLINES:
            continue
        try:
            bundles[disc] = _load_discipline_artifacts(
                discipline=disc,
                mode="PREPARATION",
                artifacts_dir=Path(artifacts_dir),
            )
        except (FileNotFoundError, OSError, ValueError, KeyError):
            continue

    opportunities: list[DailyRaceDigest] = []
    pleasure_plays: list[DailyRaceDigest] = []
    avoid_races: list[DailyRaceDigest] = []
    awaiting_odds_races: list[DailyRaceDigest] = []
    event_races: list[DailyRaceDigest] = []
    failed_race_ids: list[str] = []
    n_scanned = 0

    for idx, base_race in enumerate(races, start=1):
        rid = str(base_race.get("race_id") or f"{date_clean}_R{base_race.get('reunion')}_C{base_race.get('course')}")
        reunion_num = int(base_race["reunion"])
        course_num = int(base_race["course"])
        hippodrome = _safe_str(base_race.get("hippodrome"), default="INCONNU")
        disc = str(base_race.get("discipline", "")).strip().upper()

        if progress_callback is not None:
            progress_callback(idx, n_total, f"R{reunion_num}C{course_num} — {hippodrome} ({disc})")

        bundle = bundles.get(disc)
        if bundle is None:
            failed_race_ids.append(rid)
            continue

        stage1, stage2, stern_lambda, decision_engine = bundle
        try:
            race_meta = dict(base_race)
            raw_course = pmu.get_course(date_str, reunion_num, course_num, use_cache=True)
            _merge_course_details(race_meta, raw_course)

            raw_parts = pmu.get_participants(
                date_str,
                reunion_num,
                course_num,
                use_cache=True,
                save_snapshot=False,
                force_refresh=bool(refresh_programme),
            )
            part_rows = parse_participants(raw_parts, race_meta)
            if len(part_rows) < 2:
                failed_race_ids.append(rid)
                continue

            raw_perfs = pmu.get_performances_detaillees(
                date_str, reunion_num, course_num, use_cache=True
            )
            perf_rows = parse_performances_detaillees(raw_perfs, rid)

            participants_df = pd.DataFrame(part_rows)
            # Strictly isolate PREPARATION mode from live odds
            participants_df["cote_live"] = np.nan
            past_perfs_df = pd.DataFrame(perf_rows) if perf_rows else None

            common_df = build_common_features(
                participants_df, past_perfs_df, history_df=history_df
            )
            if disc == "ATTELE":
                feat_df, _ = build_attele_features(
                    common_df, past_perfs_df, history_df=history_df
                )
            else:
                feat_df, _ = build_plat_features(common_df, past_perfs_df)

            feat_df = feat_df.copy()
            feat_df["stage1_score"] = stage1.predict_scores(feat_df)
            scored_df = stage2.predict_probabilities(feat_df, mode="PREPARATION")

            eval_df = scored_df.copy()
            eval_df["p_active"] = pd.to_numeric(eval_df["p_fondamentale"], errors="coerce")
            cote_mat_raw = (
                eval_df["cote_matin"]
                if "cote_matin" in eval_df.columns
                else pd.Series(np.nan, index=eval_df.index)
            )
            cote_mat_series = pd.to_numeric(cote_mat_raw, errors="coerce")
            eval_df["cote_active"] = cote_mat_series
            eval_df["cote_live"] = np.nan

            cote_mat_arr = cote_mat_series.to_numpy(dtype=np.float64)
            has_morning_odds = bool(np.any(np.isfinite(cote_mat_arr) & (cote_mat_arr > 1.0)))

            win_probs = {
                int(r.num_pmu): float(r.p_active)
                for r in eval_df.itertuples(index=False)
                if np.isfinite(r.p_active) and float(r.p_active) >= 0.0
            }
            if len(win_probs) < 2 or sum(win_probs.values()) <= 0.0:
                failed_race_ids.append(rid)
                continue

            sim = RaceSimulator(win_probs, stern_lambda=stern_lambda, n_draws=int(n_draws), seed=42)
            nb_partants = len(scored_df)
            is_quinte = bool(race_meta.get("is_quinte", False))
            is_pick5 = bool(race_meta.get("is_pick5", False))
            entropy_norm, readability_score = _compute_entropy_readability(list(win_probs.values()))

            eval_meta = {
                "race_id": rid,
                "date": date_clean,
                "nb_partants": nb_partants,
                "is_quinte": is_quinte,
                "is_pick5": is_pick5,
                "mode": "PREPARATION",
                "readability_score": readability_score,
            }
            _, recommendation = decision_engine.evaluate_race(
                eval_meta, eval_df, sim, budget_eur=float(budget_eur)
            )

            # Top 3 pure-sport runners for concise daily display
            ranked_rows = sorted(
                scored_df.to_dict(orient="records"),
                key=lambda row: (-(_safe_opt_float(row.get("p_fondamentale")) or 0.0), int(row["num_pmu"])),
            )
            top_runners = []
            for row in ranked_rows[:3]:
                raw_alerts = row.get("alerts")
                alert_labels = []
                if isinstance(raw_alerts, list):
                    for al in raw_alerts:
                        if isinstance(al, dict):
                            code = str(al.get("code") or "")
                            if code in {"HAUSSE_COTE_30PCT", "CHUTE_COTE_30PCT"}:
                                continue
                            alert_labels.append(str(al.get("label") or code))
                top_runners.append(
                    {
                        "num_pmu": int(row["num_pmu"]),
                        "nom": _safe_str(row.get("nom"), default=f"N°{int(row['num_pmu'])}"),
                        "p_fondamentale": round(float(_safe_opt_float(row.get("p_fondamentale")) or 0.0), 4),
                        "cote_matin": _safe_opt_float(row.get("cote_matin")),
                        "alerts": alert_labels,
                    }
                )

            digest = DailyRaceDigest(
                race_id=rid,
                date=date_clean,
                reunion=reunion_num,
                course=course_num,
                hippodrome=_safe_str(race_meta.get("hippodrome"), default=hippodrome),
                discipline=disc,  # type: ignore[arg-type]
                distance=_safe_int(race_meta.get("distance"), default=0),
                nb_partants=nb_partants,
                heure_depart=_format_heure_depart(race_meta.get("heure_depart")),
                is_quinte=is_quinte,
                is_pick5=is_pick5,
                readability_score=readability_score,
                entropy_norm=entropy_norm,
                has_morning_odds=has_morning_odds,
                top_runners=top_runners,
                recommendation=recommendation,
            )
            n_scanned += 1

            if not has_morning_odds:
                awaiting_odds_races.append(digest)
            elif recommendation.tier == "OPPORTUNITE" and recommendation.bet_type != "NO_BET":
                opportunities.append(digest)
            elif recommendation.tier == "TICKET_PLAISIR" and recommendation.pleasure_ticket is not None:
                pleasure_plays.append(digest)
            else:
                avoid_races.append(digest)

            if recommendation.event_tickets:
                event_races.append(digest)
        except Exception:
            failed_race_ids.append(rid)

    opportunities.sort(
        key=lambda d: (-d.recommendation.expected_roi, -d.readability_score, d.reunion, d.course)
    )
    pleasure_plays.sort(
        key=lambda d: (
            -d.readability_score,
            -(d.recommendation.pleasure_ticket.expected_roi if d.recommendation.pleasure_ticket else -999.0),
            d.reunion,
            d.course,
        )
    )
    event_races.sort(key=lambda d: (d.reunion, d.course))
    awaiting_odds_races.sort(key=lambda d: (-d.readability_score, d.reunion, d.course))
    avoid_races.sort(key=lambda d: (d.reunion, d.course))

    return DailySummaryReport(
        date=date_clean,
        mode="PREPARATION",
        budget_eur=float(budget_eur),
        timestamp_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        n_races_total=n_total,
        n_races_scanned=n_scanned,
        n_races_failed=len(failed_race_ids),
        failed_race_ids=failed_race_ids,
        opportunities=opportunities,
        pleasure_plays=pleasure_plays,
        avoid_races=avoid_races,
        awaiting_odds_races=awaiting_odds_races,
        event_races=event_races,
    )


def explain_runner(report: RaceReport, num_pmu: int) -> RunnerExplanation:
    """Extract SHAP attributions and Turfin-enriched alerts for a single runner."""
    target_num = int(num_pmu)
    runner = next((r for r in report.runners if int(r.num_pmu) == target_num), None)
    if runner is None:
        raise ValueError(
            f"Runner num_pmu={target_num} not found in race {report.race_meta.race_id}."
        )

    enriched_alerts: list[RunnerAlert] = []
    for al in runner.alerts:
        msg = al.message
        label = al.label
        try:
            ins = get_domain_insight(al.code)
            resume = str(ins.get("resume") or "").strip()
            usage = str(ins.get("usage_pratique") or "").strip()
            if not label:
                label = str(ins.get("signal") or al.code)
            if resume:
                msg = f"{resume} — {usage}" if usage else resume
        except KeyError:
            pass
        enriched_alerts.append(
            RunnerAlert(
                code=al.code,
                severity=al.severity,
                label=label,
                message=msg,
            )
        )

    parts: list[str] = [
        f"N°{runner.num_pmu} {runner.nom} — Proba sportive {runner.p_fondamentale * 100:.1f} %"
    ]
    if runner.p_predepart is not None:
        parts[0] += f", pré-départ {runner.p_predepart * 100:.1f} %"
    if runner.p_marche is not None:
        edge_str = f", edge {runner.edge * 100:+.1f} pts" if runner.edge is not None else ""
        parts[0] += f" (marché {runner.p_marche * 100:.1f} %{edge_str})"
    parts[0] += "."

    if runner.top_positive_factors:
        top_pos = runner.top_positive_factors[0]
        parts.append(f"Point fort : {top_pos.label} ({top_pos.impact:+.2f}).")
    if runner.top_negative_factors:
        top_neg = runner.top_negative_factors[0]
        parts.append(f"Point de vigilance : {top_neg.label} ({top_neg.impact:+.2f}).")
    if enriched_alerts:
        alert_labels = ", ".join(a.label or a.code for a in enriched_alerts)
        parts.append(f"Alertes Turfin : {alert_labels}.")

    return RunnerExplanation(
        race_id=report.race_meta.race_id,
        num_pmu=runner.num_pmu,
        nom=runner.nom,
        p_fondamentale=runner.p_fondamentale,
        p_predepart=runner.p_predepart,
        p_marche=runner.p_marche,
        edge=runner.edge,
        top_positive_factors=list(runner.top_positive_factors),
        top_negative_factors=list(runner.top_negative_factors),
        alerts=enriched_alerts,
        summary=" ".join(parts),
    )


def simulate_ticket(
    report: RaceReport,
    bet_type: str,
    bases: list[int],
    associes: list[int] | None = None,
    flexi: float = 1.0,
    stern_lambda: float = 0.85,
    payout_estimator: OnlinePayoutEstimator | None = None,
    n_draws: int = 20_000,
) -> TicketSimulation:
    """Simulate a custom PMU.fr online ticket directly from a RaceReport's active probabilities."""
    bt = _canonical_bet_type(bet_type)
    if bt not in BASE_STAKES:
        raise ValueError(f"Unsupported bet_type: {bet_type!r}")

    flexi_val = float(flexi)
    if not math.isfinite(flexi_val) or flexi_val <= 0.0:
        raise ValueError(f"flexi must be finite and > 0, got {flexi}")

    base_list = [int(x) for x in bases]
    assoc_list = [int(x) for x in (associes if associes is not None else [])]

    if len(set(base_list)) != len(base_list):
        raise ValueError("Duplicate runner(s) in bases.")
    if len(set(assoc_list)) != len(assoc_list):
        raise ValueError("Duplicate runner(s) in associes.")
    overlap = set(base_list) & set(assoc_list)
    if overlap:
        raise ValueError(f"Runners overlap between bases and associes: {sorted(overlap)}")

    runners_by_num = {int(r.num_pmu): r for r in report.runners}
    unknown = [num for num in base_list + assoc_list if num not in runners_by_num]
    if unknown:
        raise ValueError(f"Unknown runner(s) not in race {report.race_meta.race_id}: {unknown}")

    n_combos = count_ticket_combos(bt, len(base_list), len(assoc_list))
    ticket_cost = build_champ_reduit_cost(bt, len(base_list), len(assoc_list), flexi_val)

    nb_partants = len(report.runners)
    allowed_flexi = FLEXI_OPTIONS[bt]
    flexi_ok = any(abs(flexi_val - opt) < 1e-6 for opt in allowed_flexi)

    inelig_reason: str | None = None
    if not flexi_ok:
        opts_str = ", ".join(f"{int(round(opt * 100))}%" for opt in allowed_flexi)
        inelig_reason = f"Flexi {int(round(flexi_val * 100))}% non autorisé pour {bt} (autorisés : {opts_str})."
    elif bt == "E_COUPLE_PLACE" and nb_partants < 8:
        inelig_reason = f"Non éligible PMU : e-Couplé Placé requiert >= 8 partants ({nb_partants})."
    elif bt == "E_DEUX_SUR_QUATRE" and nb_partants < 10:
        inelig_reason = f"Non éligible PMU : e-2sur4 requiert >= 10 partants ({nb_partants})."
    elif bt == "E_QUINTE_PLUS":
        if not report.race_meta.is_quinte:
            inelig_reason = "Non éligible PMU : course non support du e-Quinté+."
        elif nb_partants < 10:
            inelig_reason = f"Non éligible PMU : e-Quinté+ requiert >= 10 partants ({nb_partants})."
    elif bt == "SUPER_PICK_5":
        if not report.race_meta.is_pick5:
            inelig_reason = "Non éligible PMU : course non support du Super Pick 5."
        elif nb_partants < 10:
            inelig_reason = f"Non éligible PMU : Super Pick 5 requiert >= 10 partants ({nb_partants})."

    if inelig_reason is not None:
        return TicketSimulation(
            race_id=report.race_meta.race_id,
            bet_type=bt,  # type: ignore[arg-type]
            bases=base_list,
            associes=assoc_list,
            flexi=flexi_val,
            n_combos=n_combos,
            ticket_cost=ticket_cost,
            p_hit=0.0,
            p_hit_breakdown={},
            expected_payout=0.0,
            expected_roi=-1.0 if ticket_cost > 0.0 else 0.0,
            eligible=False,
            notes=inelig_reason,
        )

    win_probs: dict[int, float] = {}
    odds_map: dict[int, float] = {}
    used_model_odds_fallback = False

    for r in report.runners:
        num = int(r.num_pmu)
        p_val = (
            r.p_predepart
            if (r.p_predepart is not None and math.isfinite(r.p_predepart))
            else r.p_fondamentale
        )
        win_probs[num] = max(0.0, float(p_val))

        cand_odds: tuple[float | None, ...] = (
            (r.cote_live, r.cote_matin)
            if report.race_meta.mode == "PRE_DEPART"
            else (r.cote_matin,)
        )
        for o in cand_odds:
            if o is not None and math.isfinite(o) and o > 1.0:
                odds_map[num] = float(o)
                break

    sim = RaceSimulator(win_probs, stern_lambda=float(stern_lambda), n_draws=int(n_draws), seed=42)

    sel_ids = base_list + assoc_list
    runner_odds: dict[int, float] = {}
    for num in sel_ids:
        if num in odds_map:
            runner_odds[num] = odds_map[num]
        else:
            used_model_odds_fallback = True
            runner_odds[num] = 1.0 / max(win_probs.get(num, 0.01), 0.01)

    est = (
        payout_estimator
        if payout_estimator is not None
        else OnlinePayoutEstimator.default_fallback(report.race_meta.discipline)
    )

    payout_cache: dict[tuple[tuple[int, ...], str], float] = {}

    def _combo_payout(combo_ids: tuple[int, ...], rank_label: str) -> float:
        key = (combo_ids, rank_label)
        cached = payout_cache.get(key)
        if cached is not None:
            return cached
        sel_o = [runner_odds[num] for num in combo_ids if num in runner_odds]
        val = est.estimate_payout(bt, sel_o, nb_partants, rank_label=rank_label)
        payout_cache[key] = val
        return val

    mean_ret_base, _, probs = sim.evaluate_ticket_returns(
        bt, base_list, assoc_list, _combo_payout
    )
    p_hit = float(probs["any_hit"])
    expected_payout = flexi_val * mean_ret_base
    estimated_win_payout = (
        round(float(expected_payout) / p_hit, 4) if p_hit > 0.0 else 0.0
    )

    expected_roi = (
        (expected_payout - ticket_cost) / ticket_cost if ticket_cost > 0.0 else 0.0
    )

    notes = (
        "Cotes PMU absentes sur certains partants — rapports estimés via les probabilités du modèle."
        if used_model_odds_fallback
        else ""
    )

    return TicketSimulation(
        race_id=report.race_meta.race_id,
        bet_type=bt,  # type: ignore[arg-type]
        bases=base_list,
        associes=assoc_list,
        flexi=flexi_val,
        n_combos=n_combos,
        ticket_cost=ticket_cost,
        p_hit=p_hit,
        p_hit_breakdown={k: float(v) for k, v in probs.items()},
        estimated_win_payout=float(estimated_win_payout),
        expected_payout=round(float(expected_payout), 4),
        expected_roi=float(expected_roi),
        eligible=True,
        notes=notes,
    )
