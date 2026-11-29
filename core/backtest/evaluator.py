"""Blind backtest ticket settlement and statistical/financial evaluator."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from core.betting.decision import settle_ticket as _settle_candidate_eur
from core.config import HIT_RATE_GUARDRAILS, SPLIT_DATES
from core.schemas import BacktestSummary, BetCandidate, Mode, RaceReport, Recommendation

_PROB_CLIP_MIN: float = 1e-6


def settle_ticket(
    rec: Recommendation,
    bet_cand: BetCandidate | None,
    race_payouts: pd.DataFrame,
) -> tuple[bool, float]:
    """Settle a recommended PMU online ticket against official ``rapports-definitifs``.

    Delegates combinatorics, Flexi scaling, 4-horse 2sur4 matching, Quinté+ multi-tier
    bonuses, and dead-heat resolution to ``core.betting.decision.settle_ticket``.

    Returns:
        ``(hit_flag, gross_return_eur)``; returns ``(False, 0.0)`` for ``NO_BET``,
        missing candidate, or missing/empty official payouts.
    """
    if (
        rec is None
        or rec.bet_type == "NO_BET"
        or float(rec.ticket_cost) <= 0.0
        or bet_cand is None
        or bet_cand.bet_type != rec.bet_type
        or race_payouts is None
        or race_payouts.empty
    ):
        return False, 0.0

    gross = float(_settle_candidate_eur(bet_cand, race_payouts))
    return (gross > 0.0), gross


def _compute_calibration_bins(
    preds: list[float], actuals: list[float], n_bins: int = 10
) -> list[dict[str, float]]:
    """Compute quantile decile calibration bins with bin bounds, counts, and rates."""
    if not preds:
        return []
    p_arr = np.asarray(preds, dtype=np.float64)
    y_arr = np.asarray(actuals, dtype=np.float64)
    order = np.argsort(p_arr, kind="mergesort")
    k_bins = min(int(n_bins), len(order))
    chunks = np.array_split(order, k_bins)

    bins: list[dict[str, float]] = []
    for chunk in chunks:
        if len(chunk) == 0:
            continue
        p_c = p_arr[chunk]
        y_c = y_arr[chunk]
        bins.append(
            {
                "bin_low": float(np.min(p_c)),
                "bin_high": float(np.max(p_c)),
                "n": float(len(chunk)),
                "pred_mean": float(np.mean(p_c)),
                "actual_rate": float(np.mean(y_c)),
            }
        )
    return bins


def _find_recommended_candidate(report: RaceReport) -> BetCandidate | None:
    """Locate the primary recommended BetCandidate matching ``report.recommendation``."""
    rec = report.recommendation
    if rec.bet_type == "NO_BET" or rec.ticket_cost <= 0.0:
        return None
    for cand in report.bet_candidates:
        if cand.status == "RECOMMENDED" and cand.bet_type == rec.bet_type:
            return cand
    for cand in report.bet_candidates:
        if cand.bet_type == rec.bet_type and cand.ticket_cost > 0.0:
            return cand
    return None


def _compute_max_drawdown(bet_pnls: list[float]) -> float:
    """Compute peak-to-trough maximum cumulative drawdown in EUR."""
    cum = 0.0
    peak = 0.0
    max_dd = 0.0
    for pnl in bet_pnls:
        cum += pnl
        if cum > peak:
            peak = cum
        dd = peak - cum
        if dd > max_dd:
            max_dd = dd
    return float(max_dd)


def _extract_market_probs_and_odds(
    report: RaceReport,
    race_parts: pd.DataFrame | None,
) -> tuple[dict[int, float], dict[int, float]]:
    """Extract per-runner market probabilities and usable odds for baselines."""
    mode = report.race_meta.mode
    p_mkt_raw: dict[int, float] = {}
    odds_map: dict[int, float] = {}

    for r in report.runners:
        num = int(r.num_pmu)
        if r.p_marche is not None and np.isfinite(r.p_marche) and r.p_marche > 0.0:
            p_mkt_raw[num] = float(r.p_marche)
        if mode == "PRE_DEPART":
            cand_odds: tuple[float | None, ...] = (r.cote_live, r.cote_matin)
        else:
            cand_odds = (r.cote_matin,)
        for o in cand_odds:
            if o is not None and np.isfinite(o) and o > 1.0:
                odds_map[num] = float(o)
                break

    if race_parts is not None and not race_parts.empty and "num_pmu" in race_parts.columns:
        cols = set(race_parts.columns)
        for row in race_parts.itertuples(index=False):
            num_raw = getattr(row, "num_pmu", None)
            if num_raw is None or not np.isfinite(num_raw):
                continue
            num = int(num_raw)
            if num not in odds_map:
                pref_cols: tuple[str, ...] = (
                    ("cote_live", "cote_matin")
                    if mode == "PRE_DEPART"
                    else ("cote_matin",)
                )
                for c in pref_cols:
                    if c in cols:
                        val = getattr(row, c, None)
                        if val is not None and np.isfinite(val) and float(val) > 1.0:
                            odds_map[num] = float(val)
                            break

    # Fall back to normalized 1/odds if p_marche was omitted on RunnerReport
    if len(p_mkt_raw) < len(report.runners) and len(odds_map) >= 2:
        inv = {num: 1.0 / o for num, o in odds_map.items() if o > 1.0}
        inv_sum = sum(inv.values())
        if inv_sum > 0.0:
            for num, val in inv.items():
                p_mkt_raw.setdefault(num, val / inv_sum)

    if p_mkt_raw:
        total = sum(p_mkt_raw.values())
        if total > 0.0:
            p_mkt = {num: val / total for num, val in p_mkt_raw.items()}
        else:
            p_mkt = {}
    else:
        p_mkt = {}

    return p_mkt, odds_map


def evaluate_blind_period(
    races_df: pd.DataFrame,
    participants_df: pd.DataFrame,
    payouts_df: pd.DataFrame,
    reports_by_race: dict[str, RaceReport],
    slippage_levels: tuple[float, ...] = (0.0, 0.05, 0.10),
) -> BacktestSummary:
    """Evaluate a blind test period on statistical calibration, baselines, P&L, and slippage.

    Args:
        races_df: Historical races table for the blind period.
        participants_df: Historical participants table with official ``ordre_arrivee``.
        payouts_df: Official ``rapports-definitifs`` table.
        reports_by_race: Mapping ``race_id -> RaceReport`` generated by the engine.
        slippage_levels: Gross return haircut fractions for execution slippage stress-tests.

    Returns:
        Consolidated JSON-serializable ``BacktestSummary``.
    """
    default_start, default_end = SPLIT_DATES["T3"]
    if not reports_by_race:
        return BacktestSummary(
            period_name="T3",
            start_date=default_start,
            end_date=default_end,
            n_races=0,
            n_races_bet=0,
            coverage_rate=0.0,
            total_staked_eur=0.0,
            total_returned_eur=0.0,
            net_roi=0.0,
            log_loss=0.0,
            brier_score=0.0,
            max_drawdown_eur=0.0,
        )

    # Index lookup tables by race_id
    race_dates_map: dict[str, str] = {}
    if races_df is not None and not races_df.empty and "race_id" in races_df.columns:
        has_date = "date" in races_df.columns
        for row in races_df.itertuples(index=False):
            rid = str(getattr(row, "race_id"))
            if has_date:
                race_dates_map[rid] = str(getattr(row, "date"))

    parts_by_race: dict[str, pd.DataFrame] = {}
    if (
        participants_df is not None
        and not participants_df.empty
        and "race_id" in participants_df.columns
    ):
        for rid, sub in participants_df.groupby("race_id", sort=False):
            parts_by_race[str(rid)] = sub

    payouts_by_race: dict[str, pd.DataFrame] = {}
    if payouts_df is not None and not payouts_df.empty and "race_id" in payouts_df.columns:
        for rid, sub in payouts_df.groupby("race_id", sort=False):
            payouts_by_race[str(rid)] = sub

    # Chronological race ordering
    ordered_items: list[tuple[str, str, RaceReport]] = []
    for rid, report in reports_by_race.items():
        r_date = race_dates_map.get(str(rid), str(report.race_meta.date))
        ordered_items.append((r_date, str(rid), report))
    ordered_items.sort(key=lambda item: (item[0], item[1]))

    dates_list = [item[0] for item in ordered_items if item[0]]
    start_date = min(dates_list) if dates_list else default_start
    end_date = max(dates_list) if dates_list else default_end

    modes_seen = {item[2].race_meta.mode for item in ordered_items}
    summary_mode: Mode | None = next(iter(modes_seen)) if len(modes_seen) == 1 else None

    # Accumulators
    n_races = len(ordered_items)
    n_races_bet = 0
    total_staked = 0.0
    total_returned = 0.0
    bet_records: list[tuple[float, float]] = []  # (stake, gross_return) in chronological order

    model_race_nlls: list[float] = []
    model_brier_sq: list[float] = []
    cal_preds: list[float] = []
    cal_actuals: list[float] = []

    mkt_race_nlls: list[float] = []
    mkt_brier_sq: list[float] = []

    fav_races = 0
    fav_hits = 0
    fav_staked = 0.0
    fav_returned = 0.0

    bt_stats: dict[str, dict[str, float | int]] = {}
    disc_stats: dict[str, dict[str, Any]] = {}

    for _, rid, report in ordered_items:
        disc = str(report.race_meta.discipline)
        d_acc = disc_stats.setdefault(
            disc,
            {
                "n_races": 0,
                "n_races_bet": 0,
                "staked": 0.0,
                "returned": 0.0,
                "nlls": [],
                "briers": [],
            },
        )
        d_acc["n_races"] += 1

        race_parts = parts_by_race.get(rid)
        race_pay = payouts_by_race.get(rid, pd.DataFrame())

        # Extract actual winner(s) from official ordre_arrivee
        winners: set[int] = set()
        if (
            race_parts is not None
            and not race_parts.empty
            and "num_pmu" in race_parts.columns
            and "ordre_arrivee" in race_parts.columns
        ):
            for row in race_parts.itertuples(index=False):
                rk = getattr(row, "ordre_arrivee", None)
                num_raw = getattr(row, "num_pmu", None)
                if (
                    rk is not None
                    and num_raw is not None
                    and np.isfinite(rk)
                    and np.isfinite(num_raw)
                    and int(rk) == 1
                ):
                    winners.add(int(num_raw))

        # Active model probabilities per runner
        p_model_raw: dict[int, float] = {}
        for r in report.runners:
            p_val = (
                r.p_predepart
                if (
                    report.race_meta.mode == "PRE_DEPART"
                    and r.p_predepart is not None
                    and np.isfinite(r.p_predepart)
                )
                else r.p_fondamentale
            )
            if p_val is not None and np.isfinite(p_val) and p_val >= 0.0:
                p_model_raw[int(r.num_pmu)] = float(p_val)

        p_sum = sum(p_model_raw.values())
        p_model = (
            {num: val / p_sum for num, val in p_model_raw.items()}
            if p_sum > 0.0
            else {}
        )

        # Market baseline probabilities & odds
        p_mkt, odds_map = _extract_market_probs_and_odds(report, race_parts)

        # Statistical calibration metrics (require recorded winner & runners)
        if winners and p_model:
            matched_winners = [w for w in winners if w in p_model]
            if matched_winners:
                w_weight = 1.0 / float(len(matched_winners))
                race_nll = -sum(
                    w_weight * math.log(max(p_model[w], _PROB_CLIP_MIN))
                    for w in matched_winners
                )
                model_race_nlls.append(race_nll)
                d_acc["nlls"].append(race_nll)

                for num, prob in p_model.items():
                    y_val = w_weight if num in winners else 0.0
                    sq_err = (prob - y_val) ** 2
                    model_brier_sq.append(sq_err)
                    d_acc["briers"].append(sq_err)
                    cal_preds.append(prob)
                    cal_actuals.append(y_val)

        if winners and p_mkt:
            matched_mkt_winners = [w for w in winners if w in p_mkt]
            if matched_mkt_winners:
                w_weight = 1.0 / float(len(matched_mkt_winners))
                mkt_nll = -sum(
                    w_weight * math.log(max(p_mkt[w], _PROB_CLIP_MIN))
                    for w in matched_mkt_winners
                )
                mkt_race_nlls.append(mkt_nll)
                for num, prob in p_mkt.items():
                    y_val = w_weight if num in winners else 0.0
                    mkt_brier_sq.append((prob - y_val) ** 2)

        # Naive favorite baseline: 1 EUR E_SIMPLE_GAGNANT on lowest-odds runner
        if odds_map:
            fav_num = min(odds_map.keys(), key=lambda n: (odds_map[n], n))
            fav_cand = BetCandidate(
                bet_type="E_SIMPLE_GAGNANT",
                bases=[fav_num],
                associes=[],
                flexi=1.0,
                ticket_cost=1.0,
                p_hit=p_mkt.get(fav_num, 0.0),
                expected_payout=odds_map[fav_num],
                expected_roi=0.0,
                risk_adjusted_score=0.0,
                status="RECOMMENDED",
                reason="naive_favorite_baseline",
            )
            fav_rec = Recommendation(
                bet_type="E_SIMPLE_GAGNANT",
                selection_label=f"N°{fav_num}",
                ticket_cost=1.0,
                p_hit=p_mkt.get(fav_num, 0.0),
                expected_roi=0.0,
                summary="Naive favorite baseline",
            )
            fav_settled_hit, fav_gross = settle_ticket(fav_rec, fav_cand, race_pay)
            fav_races += 1
            fav_staked += 1.0
            fav_returned += fav_gross
            is_fav_winner = (fav_num in winners) if winners else fav_settled_hit
            if is_fav_winner:
                fav_hits += 1

        # Engine betting recommendation settlement
        rec = report.recommendation
        cand = _find_recommended_candidate(report)
        if rec.bet_type != "NO_BET" and float(rec.ticket_cost) > 0.0 and cand is not None:
            stake = float(rec.ticket_cost)
            hit, gross = settle_ticket(rec, cand, race_pay)
            n_races_bet += 1
            total_staked += stake
            total_returned += gross
            bet_records.append((stake, gross))

            d_acc["n_races_bet"] += 1
            d_acc["staked"] += stake
            d_acc["returned"] += gross

            bt = str(rec.bet_type)
            b_acc = bt_stats.setdefault(
                bt,
                {"n_bets": 0, "n_hits": 0, "staked": 0.0, "returned": 0.0},
            )
            b_acc["n_bets"] = int(b_acc["n_bets"]) + 1
            if hit:
                b_acc["n_hits"] = int(b_acc["n_hits"]) + 1
            b_acc["staked"] = float(b_acc["staked"]) + stake
            b_acc["returned"] = float(b_acc["returned"]) + gross

    coverage_rate = float(n_races_bet / n_races) if n_races > 0 else 0.0
    net_roi = (
        float((total_returned - total_staked) / total_staked)
        if total_staked > 0.0
        else 0.0
    )
    max_drawdown = _compute_max_drawdown([gross - stake for stake, gross in bet_records])

    log_loss = float(np.mean(model_race_nlls)) if model_race_nlls else 0.0
    brier_score = float(np.mean(model_brier_sq)) if model_brier_sq else 0.0
    market_log_loss = float(np.mean(mkt_race_nlls)) if mkt_race_nlls else None
    market_brier = float(np.mean(mkt_brier_sq)) if mkt_brier_sq else None

    naive_fav_roi = (
        float((fav_returned - fav_staked) / fav_staked) if fav_staked > 0.0 else None
    )
    naive_fav_hit_rate = float(fav_hits / fav_races) if fav_races > 0 else None

    calibration_bins = _compute_calibration_bins(cal_preds, cal_actuals, n_bins=10)

    # Per-bet-type summaries + hit-rate guardrail checks
    hit_rate_by_bet_type: dict[str, float] = {}
    roi_by_bet_type: dict[str, float] = {}
    count_by_bet_type: dict[str, int] = {}
    per_bet_type: dict[str, dict[str, float | int | bool]] = {}

    for bt, acc in sorted(bt_stats.items()):
        n_b = int(acc["n_bets"])
        n_h = int(acc["n_hits"])
        st = float(acc["staked"])
        ret = float(acc["returned"])
        hr = float(n_h / n_b) if n_b > 0 else 0.0
        roi_bt = float((ret - st) / st) if st > 0.0 else 0.0
        guardrail = float(HIT_RATE_GUARDRAILS.get(bt, 0.0))

        count_by_bet_type[bt] = n_b
        hit_rate_by_bet_type[bt] = hr
        roi_by_bet_type[bt] = roi_bt
        per_bet_type[bt] = {
            "n_bets": n_b,
            "n_hits": n_h,
            "hit_rate": hr,
            "guardrail": guardrail,
            "meets_guardrail": bool(hr >= guardrail),
            "staked_eur": st,
            "returned_eur": ret,
            "roi": roi_bt,
        }

    # Per-discipline summaries
    metrics_by_discipline: dict[str, dict[str, float]] = {}
    for disc, acc in sorted(disc_stats.items()):
        dn = int(acc["n_races"])
        dnb = int(acc["n_races_bet"])
        dst = float(acc["staked"])
        dret = float(acc["returned"])
        metrics_by_discipline[disc] = {
            "n_races": float(dn),
            "n_races_bet": float(dnb),
            "coverage_rate": float(dnb / dn) if dn > 0 else 0.0,
            "total_staked_eur": dst,
            "total_returned_eur": dret,
            "net_roi": float((dret - dst) / dst) if dst > 0.0 else 0.0,
            "log_loss": float(np.mean(acc["nlls"])) if acc["nlls"] else 0.0,
            "brier_score": float(np.mean(acc["briers"])) if acc["briers"] else 0.0,
        }

    # Slippage stress-tests (haircutting gross returns by 0%, 5%, 10%)
    slippage_stress_tests: dict[str, dict[str, float]] = {}
    for slip in slippage_levels:
        slip_f = float(slip)
        factor = max(0.0, 1.0 - slip_f)
        adj_returned = float(sum(gross * factor for _, gross in bet_records))
        adj_roi = (
            float((adj_returned - total_staked) / total_staked)
            if total_staked > 0.0
            else 0.0
        )
        adj_dd = _compute_max_drawdown(
            [gross * factor - stake for stake, gross in bet_records]
        )
        key = f"slippage_{int(round(slip_f * 100))}pct"
        slippage_stress_tests[key] = {
            "slippage_pct": slip_f,
            "total_staked_eur": float(total_staked),
            "total_returned_eur": adj_returned,
            "net_roi": adj_roi,
            "max_drawdown_eur": adj_dd,
        }

    return BacktestSummary(
        period_name="T3",
        start_date=start_date,
        end_date=end_date,
        n_races=n_races,
        n_races_bet=n_races_bet,
        coverage_rate=coverage_rate,
        total_staked_eur=float(total_staked),
        total_returned_eur=float(total_returned),
        net_roi=net_roi,
        log_loss=log_loss,
        brier_score=brier_score,
        market_baseline_log_loss=market_log_loss,
        market_baseline_brier_score=market_brier,
        naive_favorite_roi=naive_fav_roi,
        naive_favorite_hit_rate=naive_fav_hit_rate,
        max_drawdown_eur=max_drawdown,
        calibration_bins=calibration_bins,
        hit_rate_by_bet_type=hit_rate_by_bet_type,
        roi_by_bet_type=roi_by_bet_type,
        count_by_bet_type=count_by_bet_type,
        per_bet_type=per_bet_type,
        metrics_by_discipline=metrics_by_discipline,
        slippage_stress_tests=slippage_stress_tests,
        mode=summary_mode,
    )
