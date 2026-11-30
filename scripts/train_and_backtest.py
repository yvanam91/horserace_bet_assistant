"""End-to-end leak-free T1 -> T2 -> blind T3 training and backtest CLI."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Allow direct execution via `python scripts/train_and_backtest.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core.backtest.evaluator import evaluate_blind_period
from core.betting.decision import BetDecisionEngine
from core.betting.payout_estimator import OnlinePayoutEstimator
from core.config import DEFAULT_BUDGET_EUR, DISCIPLINES, SPLIT_DATES
from core.features.attele import FEATURE_GROUPS_ATTELE, build_attele_features
from core.features.common import build_common_features
from core.features.plat import FEATURE_GROUPS_PLAT, build_plat_features
from core.ingestion.store import load_historical_tables
from core.models.simulator import RaceSimulator, fit_stern_lambda
from core.models.stage1 import Stage1Model
from core.models.stage2 import Stage2Calibrator
from core.schemas import Mode, RaceMeta, RaceReport, RunnerAlert, RunnerReport

logger = logging.getLogger(__name__)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".tmp_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _assert_no_t3_leakage(
    df: pd.DataFrame,
    label: str,
    t3_start: str,
    t3_race_ids: set[str],
    max_allowed_date: str | None = None,
) -> None:
    """Hard runtime guard ensuring zero T3 rows ever enter training or calibration."""
    if df is None or df.empty:
        return
    if "race_id" in df.columns:
        overlap = set(df["race_id"].astype(str).tolist()) & t3_race_ids
        if overlap:
            raise AssertionError(
                f"Temporal leakage detected in {label}: {len(overlap)} T3 race_id(s) present."
            )
    if "date" in df.columns:
        max_dt = str(df["date"].astype(str).max())
        if max_dt >= t3_start:
            raise AssertionError(
                f"Temporal leakage detected in {label}: max date {max_dt} >= T3 start {t3_start}."
            )
        if max_allowed_date is not None and max_dt > max_allowed_date:
            raise AssertionError(
                f"Split boundary violated in {label}: max date {max_dt} > {max_allowed_date}."
            )


def _split_t1_train_val(df_t1: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Chronologically hold out the final 15% of T1 races for LightGBM early stopping."""
    race_order = (
        df_t1[["race_id", "date"]]
        .drop_duplicates(subset=["race_id"])
        .sort_values(["date", "race_id"], kind="mergesort")
    )
    n_races = len(race_order)
    if n_races < 20:
        return df_t1, None
    n_val = max(3, int(round(0.15 * n_races)))
    val_ids = set(race_order["race_id"].iloc[-n_val:].astype(str).tolist())
    is_val = df_t1["race_id"].astype(str).isin(val_ids)
    train_df = df_t1.loc[~is_val].copy()
    val_df = df_t1.loc[is_val].copy()
    if train_df.empty or val_df.empty:
        return df_t1, None
    return train_df, val_df


def _build_discipline_features(
    discipline: str,
    df_common: pd.DataFrame,
    past_perfs_df: pd.DataFrame | None,
    history_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, list[str], dict[str, str]]:
    if discipline == "ATTELE":
        df_feat, feat_cols = build_attele_features(
            df_common, past_perfs_df, history_df=history_df
        )
        return df_feat, feat_cols, dict(FEATURE_GROUPS_ATTELE)
    if discipline == "PLAT":
        df_feat, feat_cols = build_plat_features(df_common, past_perfs_df)
        return df_feat, feat_cols, dict(FEATURE_GROUPS_PLAT)
    raise ValueError(f"Unsupported discipline: {discipline!r}")


def _prepare_mode_race_slice(race_df: pd.DataFrame, mode: Mode) -> pd.DataFrame:
    """Prepare a race DataFrame with mode-appropriate `p_active` and `cote_active`."""
    sub = race_df.copy()
    if mode == "PREPARATION":
        sub["p_active"] = pd.to_numeric(sub["p_fondamentale"], errors="coerce")
        sub["cote_active"] = pd.to_numeric(sub.get("cote_matin", np.nan), errors="coerce")
        # Strictly prevent morning mode from falling back to closing/live odds
        sub["cote_live"] = np.nan
    else:
        p_pre = pd.to_numeric(sub.get("p_predepart", np.nan), errors="coerce")
        p_fond = pd.to_numeric(sub["p_fondamentale"], errors="coerce")
        sub["p_active"] = p_pre.where(p_pre.notna(), p_fond)
        c_live = pd.to_numeric(sub.get("cote_live", np.nan), errors="coerce")
        c_mat = pd.to_numeric(sub.get("cote_matin", np.nan), errors="coerce")
        sub["cote_active"] = c_live.where(c_live.notna() & (c_live > 1.0), c_mat)
    return sub


def _safe_int(*values: Any, default: int = 0) -> int:
    for val in values:
        if val is None or pd.isna(val):
            continue
        try:
            fval = float(val)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fval):
            return int(fval)
    return int(default)


def _safe_bool(*values: Any, default: bool = False) -> bool:
    for val in values:
        if val is None or pd.isna(val):
            continue
        if isinstance(val, str):
            text = val.strip().lower()
            if text in {"true", "1", "yes"}:
                return True
            if text in {"false", "0", "no", ""}:
                return False
        return bool(val)
    return bool(default)


def _safe_str(*values: Any, default: str = "") -> str:
    for val in values:
        if val is None or pd.isna(val):
            continue
        text = str(val).strip()
        if text:
            return text
    return str(default)


def _build_calibration_records(
    races_df: pd.DataFrame,
    df_scored: pd.DataFrame,
    stern_lambda: float,
    mode: Mode,
    n_draws: int,
) -> list[dict[str, Any]]:
    """Build race records with pre-simulated RaceSimulators for T2 BetDecisionEngine calibration."""
    race_meta_map: dict[str, dict[str, Any]] = {}
    if races_df is not None and not races_df.empty:
        for row in races_df.to_dict(orient="records"):
            race_meta_map[str(row["race_id"])] = row

    records: list[dict[str, Any]] = []
    ordered_groups = sorted(
        ((str(rid), sub) for rid, sub in df_scored.groupby("race_id", sort=False)),
        key=lambda item: (str(item[1]["date"].iloc[0]), item[0]),
    )
    for idx, (rid, raw_sub) in enumerate(ordered_groups):
        sub = _prepare_mode_race_slice(raw_sub, mode)
        wp = {
            int(r.num_pmu): float(r.p_active)
            for r in sub.itertuples(index=False)
            if np.isfinite(r.p_active) and float(r.p_active) >= 0.0
        }
        if len(wp) < 2 or sum(wp.values()) <= 0.0:
            continue

        rm = race_meta_map.get(rid, {})
        meta = {
            "race_id": rid,
            "date": _safe_str(rm.get("date"), sub["date"].iloc[0] if "date" in sub.columns else None),
            "nb_partants": int(len(sub)),
            "is_quinte": _safe_bool(
                rm.get("is_quinte"),
                sub["is_quinte"].iloc[0] if "is_quinte" in sub.columns else None,
                default=False,
            ),
            "is_pick5": _safe_bool(
                rm.get("is_pick5"),
                sub["is_pick5"].iloc[0] if "is_pick5" in sub.columns else None,
                default=False,
            ),
            "mode": mode,
        }
        sim = RaceSimulator(wp, stern_lambda=stern_lambda, n_draws=n_draws, seed=1000 + idx)
        records.append({"race_meta": meta, "runners_df": sub, "simulator": sim})
    return records


def _compute_entropy_readability(probs: list[float]) -> tuple[float, float]:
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


def _safe_opt_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    return fval if math.isfinite(fval) else None


def _build_blind_race_reports(
    races_df: pd.DataFrame,
    df_scored: pd.DataFrame,
    stern_lambda: float,
    decision_engine: BetDecisionEngine,
    mode: Mode,
    budget_eur: float,
    n_draws: int,
) -> dict[str, RaceReport]:
    """Generate full RaceReport objects for every blind T3 race in a given mode."""
    race_meta_map: dict[str, dict[str, Any]] = {}
    if races_df is not None and not races_df.empty:
        for row in races_df.to_dict(orient="records"):
            race_meta_map[str(row["race_id"])] = row

    reports: dict[str, RaceReport] = {}
    ordered_groups = sorted(
        ((str(rid), sub) for rid, sub in df_scored.groupby("race_id", sort=False)),
        key=lambda item: (str(item[1]["date"].iloc[0]), item[0]),
    )

    for idx, (rid, raw_sub) in enumerate(ordered_groups):
        sub = _prepare_mode_race_slice(raw_sub, mode)
        wp = {
            int(r.num_pmu): float(r.p_active)
            for r in sub.itertuples(index=False)
            if np.isfinite(r.p_active) and float(r.p_active) >= 0.0
        }
        if len(wp) < 2 or sum(wp.values()) <= 0.0:
            continue

        rm = race_meta_map.get(rid, {})
        date_str = _safe_str(rm.get("date"), sub["date"].iloc[0] if "date" in sub.columns else None)
        discipline = _safe_str(
            rm.get("discipline"),
            sub["discipline"].iloc[0] if "discipline" in sub.columns else None,
            default="ATTELE",
        ).upper()
        reunion = _safe_int(rm.get("reunion"), default=1)
        course = _safe_int(rm.get("course"), default=1)
        hippodrome = _safe_str(
            rm.get("hippodrome"),
            sub["hippodrome"].iloc[0] if "hippodrome" in sub.columns else None,
            default="INCONNU",
        )
        distance = _safe_int(
            rm.get("distance"),
            sub["distance"].iloc[0] if "distance" in sub.columns else None,
            default=0,
        )
        nb_partants = int(len(sub))
        is_quinte = _safe_bool(
            rm.get("is_quinte"),
            sub["is_quinte"].iloc[0] if "is_quinte" in sub.columns else None,
            default=False,
        )
        is_pick5 = _safe_bool(
            rm.get("is_pick5"),
            sub["is_pick5"].iloc[0] if "is_pick5" in sub.columns else None,
            default=False,
        )

        sim = RaceSimulator(wp, stern_lambda=stern_lambda, n_draws=n_draws, seed=5000 + idx)
        pos_probs = sim.runner_position_probs()

        meta_dict = {
            "race_id": rid,
            "date": date_str,
            "nb_partants": nb_partants,
            "is_quinte": is_quinte,
            "is_pick5": is_pick5,
            "mode": mode,
        }
        candidates, recommendation = decision_engine.evaluate_race(
            meta_dict, sub, sim, budget_eur=budget_eur
        )

        entropy_norm, readability_score = _compute_entropy_readability(list(wp.values()))

        runners_out: list[RunnerReport] = []
        for row in raw_sub.to_dict(orient="records"):
            num = int(row["num_pmu"])
            p_fond = float(_safe_opt_float(row.get("p_fondamentale")) or 0.0)
            p_pre = _safe_opt_float(row.get("p_predepart")) if mode == "PRE_DEPART" else None
            p_active = p_pre if (mode == "PRE_DEPART" and p_pre is not None) else p_fond

            cote_matin = _safe_opt_float(row.get("cote_matin"))
            cote_live = _safe_opt_float(row.get("cote_live")) if mode == "PRE_DEPART" else None
            variation = _safe_opt_float(row.get("variation_cote")) if mode == "PRE_DEPART" else None

            if mode == "PRE_DEPART":
                p_mkt = _safe_opt_float(row.get("proba_marche_live")) or _safe_opt_float(
                    row.get("proba_marche_matin")
                )
                active_odds = (
                    cote_live
                    if (cote_live is not None and cote_live > 1.0)
                    else cote_matin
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

            raw_alerts = row.get("alerts")
            parsed_alerts: list[RunnerAlert] = []
            if isinstance(raw_alerts, list):
                for al in raw_alerts:
                    if not isinstance(al, dict):
                        continue
                    code = str(al.get("code") or "")
                    if mode == "PREPARATION" and code in {"HAUSSE_COTE_30PCT", "CHUTE_COTE_30PCT"}:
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
                    top_positive_factors=[],
                    top_negative_factors=[],
                    alerts=parsed_alerts,
                )
            )

        reports[rid] = RaceReport(
            race_meta=RaceMeta(
                race_id=rid,
                date=date_str,
                reunion=reunion,
                course=course,
                hippodrome=hippodrome,
                discipline=discipline,  # type: ignore[arg-type]
                distance=distance,
                nb_partants=nb_partants,
                is_quinte=is_quinte,
                is_pick5=is_pick5,
                mode=mode,
                timestamp_utc=f"{date_str}T08:00:00Z" if mode == "PREPARATION" else f"{date_str}T13:00:00Z",
                readability_score=readability_score,
                entropy_norm=entropy_norm,
            ),
            runners=runners_out,
            bet_candidates=candidates,
            recommendation=recommendation,
        )

    return reports


def _run_predepart_signal_slippage_stress(
    races_t3_disc: pd.DataFrame,
    df_t3_disc: pd.DataFrame,
    payouts_t3_disc: pd.DataFrame,
    stage2: Stage2Calibrator,
    stern_lambda: float,
    decision_engine_pre: BetDecisionEngine,
    budget_eur: float,
    n_draws: int,
    slippage_levels: tuple[float, ...] = (0.05, 0.10),
) -> dict[str, dict[str, float]]:
    """Re-run PRE_DEPART inference with dampened late-odds drift & haircut live odds/payouts."""
    stress_out: dict[str, dict[str, float]] = {}
    for slip in slippage_levels:
        factor = max(0.0, 1.0 - float(slip))
        perturbed = df_t3_disc.copy()
        if "log_ratio_cote" in perturbed.columns:
            perturbed["log_ratio_cote"] = (
                pd.to_numeric(perturbed["log_ratio_cote"], errors="coerce") * factor
            )
        if "cote_live" in perturbed.columns:
            c_live = pd.to_numeric(perturbed["cote_live"], errors="coerce")
            perturbed["cote_live"] = np.where(
                np.isfinite(c_live) & (c_live > 1.0),
                np.maximum(1.01, c_live * factor),
                c_live,
            )

        scored = stage2.predict_probabilities(perturbed, mode="PRE_DEPART")
        reports = _build_blind_race_reports(
            races_t3_disc,
            scored,
            stern_lambda=stern_lambda,
            decision_engine=decision_engine_pre,
            mode="PRE_DEPART",
            budget_eur=budget_eur,
            n_draws=n_draws,
        )
        summary = evaluate_blind_period(
            races_t3_disc,
            scored,
            payouts_t3_disc,
            reports,
            slippage_levels=(slip,),
        )
        key = f"slippage_{int(round(slip * 100))}pct"
        slip_row = summary.slippage_stress_tests[key]
        stress_out[key] = {
            "slippage_pct": float(slip),
            "n_races": float(summary.n_races),
            "n_races_bet": float(summary.n_races_bet),
            "coverage_rate": float(summary.coverage_rate),
            "total_staked_eur": float(slip_row["total_staked_eur"]),
            "total_returned_eur": float(slip_row["total_returned_eur"]),
            "net_roi": float(slip_row["net_roi"]),
            "max_drawdown_eur": float(slip_row["max_drawdown_eur"]),
            "log_loss": float(summary.log_loss),
            "brier_score": float(summary.brier_score),
        }
    return stress_out


def run_train_and_backtest(
    parquet_dir: Path,
    models_dir: Path,
    report_path: Path,
    budget_eur: float = DEFAULT_BUDGET_EUR,
    n_draws: int = 5000,
) -> dict[str, Any]:
    """Execute full leak-free T1 -> T2 -> blind T3 pipeline and persist models + report."""
    parquet_dir = Path(parquet_dir)
    models_dir = Path(models_dir)
    report_path = Path(report_path)

    t1_start, t1_end = SPLIT_DATES["T1"]
    t2_start, t2_end = SPLIT_DATES["T2"]
    t3_start, t3_end = SPLIT_DATES["T3"]

    tables = load_historical_tables(parquet_dir)
    races_all = tables["races"].copy()
    parts_all = tables["participants"].copy()
    past_perfs_all = tables["past_perfs"].copy()
    payouts_all = tables["payouts"].copy()

    races_all["date"] = races_all["date"].astype(str)
    parts_all["date"] = parts_all["date"].astype(str)

    # Strict temporal split masks
    r_t1_mask = (races_all["date"] >= t1_start) & (races_all["date"] <= t1_end)
    r_t2_mask = (races_all["date"] >= t2_start) & (races_all["date"] <= t2_end)
    r_t3_mask = (races_all["date"] >= t3_start) & (races_all["date"] <= t3_end)

    p_t1_mask = (parts_all["date"] >= t1_start) & (parts_all["date"] <= t1_end)
    p_t2_mask = (parts_all["date"] >= t2_start) & (parts_all["date"] <= t2_end)
    p_t3_mask = (parts_all["date"] >= t3_start) & (parts_all["date"] <= t3_end)

    races_t1 = races_all.loc[r_t1_mask].copy()
    races_t2 = races_all.loc[r_t2_mask].copy()
    races_t3 = races_all.loc[r_t3_mask].copy()

    parts_t1 = parts_all.loc[p_t1_mask].copy()
    parts_t2 = parts_all.loc[p_t2_mask].copy()
    parts_t3 = parts_all.loc[p_t3_mask].copy()

    t3_race_ids = set(races_t3["race_id"].astype(str).tolist()) | set(
        parts_t3["race_id"].astype(str).tolist()
    )
    t12_race_ids = set(parts_t1["race_id"].astype(str).tolist()) | set(
        parts_t2["race_id"].astype(str).tolist()
    )
    t2_race_ids = set(parts_t2["race_id"].astype(str).tolist())

    # Leak-free common feature engineering:
    # 1) T1 + T2 built strictly without T3 in memory
    parts_t12 = pd.concat([parts_t1, parts_t2], ignore_index=True)
    _assert_no_t3_leakage(parts_t12, "parts_t12", t3_start, t3_race_ids, max_allowed_date=t2_end)
    pp_t12 = (
        past_perfs_all.loc[past_perfs_all["race_id"].astype(str).isin(t12_race_ids)].copy()
        if not past_perfs_all.empty
        else past_perfs_all
    )
    common_t12 = build_common_features(parts_t12, pp_t12, history_df=None)

    # 2) Blind T3 built with T1 + T2 as strictly prior history_df
    pp_t3 = (
        past_perfs_all.loc[past_perfs_all["race_id"].astype(str).isin(t3_race_ids)].copy()
        if not past_perfs_all.empty
        else past_perfs_all
    )
    common_t3 = build_common_features(parts_t3, pp_t3, history_df=parts_t12)

    payouts_t2 = (
        payouts_all.loc[payouts_all["race_id"].astype(str).isin(t2_race_ids)].copy()
        if not payouts_all.empty
        else payouts_all
    )
    payouts_t3 = (
        payouts_all.loc[payouts_all["race_id"].astype(str).isin(t3_race_ids)].copy()
        if not payouts_all.empty
        else payouts_all
    )
    _assert_no_t3_leakage(payouts_t2, "payouts_t2", t3_start, t3_race_ids)

    discipline_reports: dict[str, Any] = {}
    all_t3_reports_prep: dict[str, RaceReport] = {}
    all_t3_reports_pre: dict[str, RaceReport] = {}

    for disc in DISCIPLINES:
        c_t12_disc = common_t12.loc[
            common_t12["discipline"].astype(str).str.upper() == disc
        ].copy()
        c_t3_disc = common_t3.loc[
            common_t3["discipline"].astype(str).str.upper() == disc
        ].copy()

        df_t12_disc, feat_cols, feat_groups = _build_discipline_features(disc, c_t12_disc, pp_t12)
        df_t3_disc, _, _ = _build_discipline_features(
            disc, c_t3_disc, pp_t3, history_df=c_t12_disc
        )

        df_t1_disc = df_t12_disc.loc[
            (df_t12_disc["date"] >= t1_start) & (df_t12_disc["date"] <= t1_end)
        ].copy()
        df_t2_disc = df_t12_disc.loc[
            (df_t12_disc["date"] >= t2_start) & (df_t12_disc["date"] <= t2_end)
        ].copy()

        if df_t1_disc.empty or df_t2_disc.empty:
            logger.warning(
                "Skipping %s: insufficient data (T1 rows=%d, T2 rows=%d).",
                disc,
                len(df_t1_disc),
                len(df_t2_disc),
            )
            continue

        races_t2_disc = races_t2.loc[
            races_t2["discipline"].astype(str).str.upper() == disc
        ].copy()
        races_t3_disc = races_t3.loc[
            races_t3["discipline"].astype(str).str.upper() == disc
        ].copy()

        t2_disc_ids = set(df_t2_disc["race_id"].astype(str).tolist())
        t3_disc_ids = set(df_t3_disc["race_id"].astype(str).tolist())
        payouts_t2_disc = (
            payouts_t2.loc[payouts_t2["race_id"].astype(str).isin(t2_disc_ids)].copy()
            if not payouts_t2.empty
            else payouts_t2
        )
        payouts_t3_disc = (
            payouts_t3.loc[payouts_t3["race_id"].astype(str).isin(t3_disc_ids)].copy()
            if not payouts_t3.empty
            else payouts_t3
        )

        # Explicit temporal assertions before EVERY fit/calibration call
        _assert_no_t3_leakage(df_t1_disc, f"T1[{disc}]", t3_start, t3_race_ids, max_allowed_date=t1_end)
        _assert_no_t3_leakage(df_t2_disc, f"T2[{disc}]", t3_start, t3_race_ids, max_allowed_date=t2_end)
        _assert_no_t3_leakage(races_t2_disc, f"races_T2[{disc}]", t3_start, t3_race_ids, max_allowed_date=t2_end)
        _assert_no_t3_leakage(payouts_t2_disc, f"payouts_T2[{disc}]", t3_start, t3_race_ids)

        # Stage 1: zero-odds LightGBM LambdaRank on T1
        t1_train, t1_val = _split_t1_train_val(df_t1_disc)
        stage1 = Stage1Model(
            discipline=disc,
            feature_cols=feat_cols,
            feature_groups=feat_groups,
        ).fit(t1_train, valid_df=t1_val)

        # Stage 2: OOF calibration on T2
        df_t2_disc = df_t2_disc.copy()
        df_t2_disc["stage1_score"] = stage1.predict_scores(df_t2_disc)
        stage2 = Stage2Calibrator(discipline=disc).fit(df_t2_disc)

        df_t2_prep = stage2.predict_probabilities(df_t2_disc, mode="PREPARATION")
        df_t2_pre = stage2.predict_probabilities(df_t2_disc, mode="PRE_DEPART")

        # Stern attenuation exponents on T2 (separate for PREPARATION and PRE_DEPART)
        stern_lambda = float(fit_stern_lambda(df_t2_prep, prob_col="p_fondamentale"))
        stern_lambda_predepart = float(
            fit_stern_lambda(df_t2_pre, prob_col="p_predepart")
        )

        # Empirical payout estimator on T2
        payout_est = OnlinePayoutEstimator(discipline=disc).fit(
            races_t2_disc, df_t2_disc, payouts_t2_disc
        )

        # Calibrate BetDecisionEngine on T2 for PREPARATION and PRE_DEPART
        t2_prep_records = _build_calibration_records(
            races_t2_disc, df_t2_prep, stern_lambda, mode="PREPARATION", n_draws=n_draws
        )
        t2_pre_records = _build_calibration_records(
            races_t2_disc,
            df_t2_pre,
            stern_lambda_predepart,
            mode="PRE_DEPART",
            n_draws=n_draws,
        )

        decision_prep = BetDecisionEngine(disc, payout_est).calibrate_on_t2(
            t2_prep_records, payouts_t2_disc, budget_eur=budget_eur
        )
        decision_pre = BetDecisionEngine(
            disc, OnlinePayoutEstimator.from_dict(payout_est.to_dict())
        ).calibrate_on_t2(t2_pre_records, payouts_t2_disc, budget_eur=budget_eur)

        # Save all discipline artifacts
        disc_dir = models_dir / disc.lower()
        disc_dir.mkdir(parents=True, exist_ok=True)
        stage1.save(disc_dir / "stage1.pkl")
        stage2.save(disc_dir / "stage2.json")
        _write_json_atomic(
            disc_dir / "stern_lambda.json",
            {
                "discipline": disc,
                "stern_lambda": stern_lambda,
                "stern_lambda_predepart": stern_lambda_predepart,
            },
        )
        decision_prep.save(disc_dir / "decision_engine.json")
        decision_pre.save(disc_dir / "decision_engine_predepart.json")
        _write_json_atomic(
            disc_dir / "metadata.json",
            {
                "discipline": disc,
                "feature_cols": list(feat_cols),
                "feature_groups": dict(feat_groups),
                "stern_lambda": stern_lambda,
                "stern_lambda_predepart": stern_lambda_predepart,
                "t1_range": [t1_start, t1_end],
                "t2_range": [t2_start, t2_end],
                "t3_range": [t3_start, t3_end],
                "n_races_t1": int(df_t1_disc["race_id"].nunique()),
                "n_races_t2": int(df_t2_disc["race_id"].nunique()),
                "n_races_t3": int(df_t3_disc["race_id"].nunique()) if not df_t3_disc.empty else 0,
                "artifacts": {
                    "stage1": "stage1.pkl",
                    "stage2": "stage2.json",
                    "stern_lambda": "stern_lambda.json",
                    "decision_engine": "decision_engine.json",
                    "decision_engine_predepart": "decision_engine_predepart.json",
                },
            },
        )

        # Blind T3 evaluation (strictly out-of-sample inference only)
        if not df_t3_disc.empty:
            df_t3_disc = df_t3_disc.copy()
            df_t3_disc["stage1_score"] = stage1.predict_scores(df_t3_disc)
            df_t3_prep = stage2.predict_probabilities(df_t3_disc, mode="PREPARATION")
            df_t3_pre = stage2.predict_probabilities(df_t3_disc, mode="PRE_DEPART")

            t3_reports_prep = _build_blind_race_reports(
                races_t3_disc,
                df_t3_prep,
                stern_lambda=stern_lambda,
                decision_engine=decision_prep,
                mode="PREPARATION",
                budget_eur=budget_eur,
                n_draws=n_draws,
            )
            t3_reports_pre = _build_blind_race_reports(
                races_t3_disc,
                df_t3_pre,
                stern_lambda=stern_lambda_predepart,
                decision_engine=decision_pre,
                mode="PRE_DEPART",
                budget_eur=budget_eur,
                n_draws=n_draws,
            )

            all_t3_reports_prep.update(t3_reports_prep)
            all_t3_reports_pre.update(t3_reports_pre)

            sum_prep = evaluate_blind_period(
                races_t3_disc, df_t3_prep, payouts_t3_disc, t3_reports_prep
            )
            sum_pre = evaluate_blind_period(
                races_t3_disc, df_t3_pre, payouts_t3_disc, t3_reports_pre
            )
            signal_slippage = _run_predepart_signal_slippage_stress(
                races_t3_disc,
                df_t3_disc,
                payouts_t3_disc,
                stage2=stage2,
                stern_lambda=stern_lambda_predepart,
                decision_engine_pre=decision_pre,
                budget_eur=budget_eur,
                n_draws=n_draws,
            )
        else:
            sum_prep = evaluate_blind_period(races_t3_disc, df_t3_disc, payouts_t3_disc, {})
            sum_pre = evaluate_blind_period(races_t3_disc, df_t3_disc, payouts_t3_disc, {})
            signal_slippage = {}

        discipline_reports[disc] = {
            "PREPARATION": sum_prep.model_dump(),
            "PRE_DEPART": sum_pre.model_dump(),
            "predepart_signal_slippage": signal_slippage,
            "t2_calibration": {
                "PREPARATION": decision_prep.t2_calibration_summary,
                "PRE_DEPART": decision_pre.t2_calibration_summary,
            },
            "stern_lambda": stern_lambda,
            "stern_lambda_predepart": stern_lambda_predepart,
            "stage2_t2_metrics": stage2.t2_metrics,
        }

    overall_prep = evaluate_blind_period(races_t3, common_t3, payouts_t3, all_t3_reports_prep)
    overall_pre = evaluate_blind_period(races_t3, common_t3, payouts_t3, all_t3_reports_pre)

    report_payload: dict[str, Any] = {
        "splits": {k: list(v) for k, v in SPLIT_DATES.items()},
        "budget_eur": float(budget_eur),
        "n_draws": int(n_draws),
        "disciplines": discipline_reports,
        "overall": {
            "PREPARATION": overall_prep.model_dump(),
            "PRE_DEPART": overall_pre.model_dump(),
        },
    }
    _write_json_atomic(report_path, report_payload)
    return report_payload


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train T1/T2 PMU decision models and evaluate blind T3 November backtest."
    )
    parser.add_argument(
        "--parquet-dir",
        type=Path,
        default=Path("data/parquet"),
        help="Directory containing consolidated historical Parquet tables.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path("artifacts/models"),
        help="Output directory for fitted discipline model artifacts.",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=Path("artifacts/backtest_nov2026.json"),
        help="Output JSON path for the blind November backtest report.",
    )
    parser.add_argument(
        "--budget-eur",
        type=float,
        default=DEFAULT_BUDGET_EUR,
        help="Per-race ticket budget in EUR (default: 10.0).",
    )
    parser.add_argument(
        "--n-draws",
        type=int,
        default=5000,
        help="Monte-Carlo draws per race simulator during T2 calibration & T3 backtest.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for training and blind November backtesting."""
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    report = run_train_and_backtest(
        parquet_dir=args.parquet_dir,
        models_dir=args.models_dir,
        report_path=args.report_path,
        budget_eur=float(args.budget_eur),
        n_draws=int(args.n_draws),
    )
    overall_prep = report["overall"]["PREPARATION"]
    overall_pre = report["overall"]["PRE_DEPART"]
    logger.info(
        "Blind T3 complete | PREPARATION: %d/%d bets, ROI=%.2f%% | PRE_DEPART: %d/%d bets, ROI=%.2f%%",
        overall_prep["n_races_bet"],
        overall_prep["n_races"],
        overall_prep["net_roi"] * 100.0,
        overall_pre["n_races_bet"],
        overall_pre["n_races"],
        overall_pre["net_roi"] * 100.0,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
