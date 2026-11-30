"""Tests for blind November backtest evaluator, ticket settlement, and training CLI."""

from __future__ import annotations

import json
import math
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from core.backtest.evaluator import evaluate_blind_period, settle_ticket
from core.betting.decision import BetDecisionEngine
from core.betting.payout_estimator import OnlinePayoutEstimator
from core.config import HIT_RATE_GUARDRAILS, SPLIT_DATES
from core.ingestion.store import TABLE_SCHEMAS
from core.models.simulator import fit_stern_lambda
from core.models.stage1 import Stage1Model
from core.models.stage2 import Stage2Calibrator
from core.schemas import (
    BacktestSummary,
    BetCandidate,
    RaceMeta,
    RaceReport,
    Recommendation,
    RunnerReport,
)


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
    rec = Recommendation(
        bet_type="E_QUINTE_PLUS",
        selection_label="2B+4A F50",
        ticket_cost=4.0,
        p_hit=0.20,
        expected_roi=0.30,
        summary="OK",
    )
    # Real top 5 = [4, 7, 11, 14, 15] -> with 2 bases [4,7] + 4 associes [11,2,9,1],
    # C(3,2)=3 of the 4 combos contain top-3 [4,7,11] -> Bonus 3 payout = 3 * 0.5 (Flexi 50%) * 6.20€
    payouts = pd.DataFrame(
        [
            {
                "bet_type": "E_QUINTE_PLUS",
                "rank_label": "BONUS_3",
                "combinaison": [4, 7, 11],
                "payout_per_base_eur": 6.20,
            },
        ]
    )
    hit, gross = settle_ticket(rec, cand, payouts)
    assert hit is True
    assert gross == pytest.approx(3 * 0.5 * 6.20)

    # Missing payout table must not crash and returns (False, 0.0)
    empty_payouts = pd.DataFrame(
        columns=["bet_type", "rank_label", "combinaison", "payout_per_base_eur"]
    )
    hit_empty, gross_empty = settle_ticket(rec, cand, empty_payouts)
    assert hit_empty is False and gross_empty == 0.0

    # NO_BET or missing candidate returns (False, 0.0)
    no_bet_rec = Recommendation(
        bet_type="NO_BET",
        selection_label="Aucun pari",
        ticket_cost=0.0,
        p_hit=0.0,
        expected_roi=0.0,
        summary="NO_BET",
    )
    assert settle_ticket(no_bet_rec, cand, payouts) == (False, 0.0)
    assert settle_ticket(rec, None, payouts) == (False, 0.0)


def test_settle_ticket_all_families_dead_heats_and_flexi():
    # 1. Dead-heat E_SIMPLE_GAGNANT (scaled to 10€ = 10 base units of 1€)
    cand_sg = BetCandidate(
        bet_type="E_SIMPLE_GAGNANT",
        bases=[3],
        associes=[],
        flexi=1.0,
        ticket_cost=10.0,
        p_hit=0.35,
        expected_payout=12.0,
        expected_roi=0.20,
        risk_adjusted_score=0.1,
        status="RECOMMENDED",
        reason="OK",
    )
    rec_sg = Recommendation(
        bet_type="E_SIMPLE_GAGNANT",
        selection_label="N°3",
        ticket_cost=10.0,
        p_hit=0.35,
        expected_roi=0.20,
        summary="OK",
    )
    payouts_dh = pd.DataFrame(
        [
            {"bet_type": "E_SIMPLE_GAGNANT", "rank_label": "WIN", "combinaison": [3], "payout_per_base_eur": 2.40},
            {"bet_type": "E_SIMPLE_GAGNANT", "rank_label": "WIN", "combinaison": [5], "payout_per_base_eur": 3.10},
        ]
    )
    hit, gross = settle_ticket(rec_sg, cand_sg, payouts_dh)
    assert hit is True
    assert gross == pytest.approx(24.0)

    # 2. E_DEUX_SUR_QUATRE 4-horse PMU row with 3-horse combiné (9€ = 3 combos * 3€)
    cand_2s4 = BetCandidate(
        bet_type="E_DEUX_SUR_QUATRE",
        bases=[1, 2, 3],
        associes=[],
        flexi=1.0,
        ticket_cost=9.0,
        p_hit=0.55,
        expected_payout=11.0,
        expected_roi=0.22,
        risk_adjusted_score=0.2,
        status="RECOMMENDED",
        reason="OK",
    )
    rec_2s4 = Recommendation(
        bet_type="E_DEUX_SUR_QUATRE",
        selection_label="1 - 2 - 3",
        ticket_cost=9.0,
        p_hit=0.55,
        expected_roi=0.22,
        summary="OK",
    )
    payouts_2s4 = pd.DataFrame(
        [
            {"bet_type": "E_DEUX_SUR_QUATRE", "rank_label": "WIN", "combinaison": [1, 2, 7, 9], "payout_per_base_eur": 11.40},
        ]
    )
    hit_2s4, gross_2s4 = settle_ticket(rec_2s4, cand_2s4, payouts_2s4)
    assert hit_2s4 is True
    assert gross_2s4 == pytest.approx(11.40)

    # 3. SUPER_PICK_5 Flexi 25% (2B+5A = 10 combos * 1€ * 0.25 = 2.50€)
    cand_p5 = BetCandidate(
        bet_type="SUPER_PICK_5",
        bases=[1, 2],
        associes=[3, 4, 5, 6, 7],
        flexi=0.25,
        ticket_cost=2.50,
        p_hit=0.18,
        expected_payout=3.50,
        expected_roi=0.40,
        risk_adjusted_score=0.1,
        status="RECOMMENDED",
        reason="OK",
    )
    rec_p5 = Recommendation(
        bet_type="SUPER_PICK_5",
        selection_label="Bases 1-2 / Associés 3-4-5-6-7 (Flexi 25%)",
        ticket_cost=2.50,
        p_hit=0.18,
        expected_roi=0.40,
        summary="OK",
    )
    payouts_p5 = pd.DataFrame(
        [
            {"bet_type": "SUPER_PICK_5", "rank_label": "WIN", "combinaison": [7, 2, 5, 1, 3], "payout_per_base_eur": 120.0},
        ]
    )
    hit_p5, gross_p5 = settle_ticket(rec_p5, cand_p5, payouts_p5)
    assert hit_p5 is True
    assert gross_p5 == pytest.approx(30.0)

    # 4. Dead-heat Bonus 3 in E_QUINTE_PLUS (two BONUS_3 rows for 3rd dead-heat)
    cand_q = BetCandidate(
        bet_type="E_QUINTE_PLUS",
        bases=[4, 7],
        associes=[11, 12, 9, 1],
        flexi=0.5,
        ticket_cost=4.0,
        p_hit=0.20,
        expected_payout=5.0,
        expected_roi=0.25,
        risk_adjusted_score=0.05,
        status="RECOMMENDED",
        reason="OK",
    )
    rec_q = Recommendation(
        bet_type="E_QUINTE_PLUS",
        selection_label="2B+4A F50",
        ticket_cost=4.0,
        p_hit=0.20,
        expected_roi=0.25,
        summary="OK",
    )
    # 3 combos contain {4,7,11}, 3 combos contain {4,7,12} -> 6 * 0.5 * 3.10 = 9.30
    payouts_q_dh = pd.DataFrame(
        [
            {"bet_type": "E_QUINTE_PLUS", "rank_label": "BONUS_3", "combinaison": [4, 7, 11], "payout_per_base_eur": 3.10},
            {"bet_type": "E_QUINTE_PLUS", "rank_label": "BONUS_3", "combinaison": [4, 7, 12], "payout_per_base_eur": 3.10},
        ]
    )
    hit_q_dh, gross_q_dh = settle_ticket(rec_q, cand_q, payouts_q_dh)
    assert hit_q_dh is True
    assert gross_q_dh == pytest.approx(6 * 0.5 * 3.10)


def test_evaluate_blind_period_metrics_baselines_calibration_and_slippage():
    races_rows = []
    parts_rows = []
    payouts_rows = []
    reports_by_race: dict[str, RaceReport] = {}

    # 4 blind November races (2 ATTELE, 2 PLAT), 5 runners each = 20 runner observations
    # Race 1 (ATTELE, bet E_SIMPLE_GAGNANT 10€ on #1 -> WINS @ 3.50 -> +25€ net, cum=+25)
    # Race 2 (ATTELE, bet E_SIMPLE_PLACE 10€ on #2 -> LOSES -> -10€ net, cum=+15, dd=10)
    # Race 3 (PLAT, bet E_SIMPLE_PLACE 10€ on #1 -> WINS @ 1.80 -> +8€ net, cum=+23)
    # Race 4 (PLAT, NO_BET)
    specs = [
        {
            "race_id": "2026-11-05_R1_C1",
            "date": "2026-11-05",
            "discipline": "ATTELE",
            "model_p": [0.45, 0.25, 0.15, 0.10, 0.05],
            "odds": [3.5, 2.2, 5.0, 9.0, 18.0],  # market favorite is #2 (odds 2.2)
            "winner": 1,
            "placed": [1, 3],
            "bet": ("E_SIMPLE_GAGNANT", [1], 10.0),
            "sg_payout": 3.50,
            "sp_payouts": {1: 1.70, 3: 2.30},
        },
        {
            "race_id": "2026-11-12_R1_C2",
            "date": "2026-11-12",
            "discipline": "ATTELE",
            "model_p": [0.30, 0.35, 0.15, 0.12, 0.08],
            "odds": [2.5, 4.0, 5.5, 8.0, 14.0],  # market favorite is #1 (wins!)
            "winner": 1,
            "placed": [1, 4],
            "bet": ("E_SIMPLE_PLACE", [2], 10.0),
            "sg_payout": 2.50,
            "sp_payouts": {1: 1.40, 4: 2.90},
        },
        {
            "race_id": "2026-11-19_R2_C1",
            "date": "2026-11-19",
            "discipline": "PLAT",
            "model_p": [0.40, 0.25, 0.18, 0.10, 0.07],
            "odds": [3.0, 2.8, 5.0, 10.0, 16.0],  # market favorite is #2 (loses)
            "winner": 3,
            "placed": [3, 1],
            "bet": ("E_SIMPLE_PLACE", [1], 10.0),
            "sg_payout": 5.00,
            "sp_payouts": {3: 2.10, 1: 1.80},
        },
        {
            "race_id": "2026-11-26_R2_C2",
            "date": "2026-11-26",
            "discipline": "PLAT",
            "model_p": [0.22, 0.21, 0.20, 0.19, 0.18],
            "odds": [4.0, 4.2, 4.5, 5.0, 5.5],  # market favorite is #1 (wins!)
            "winner": 1,
            "placed": [1, 2],
            "bet": ("NO_BET", [], 0.0),
            "sg_payout": 4.00,
            "sp_payouts": {1: 1.90, 2: 2.00},
        },
    ]

    for s in specs:
        rid = s["race_id"]
        races_rows.append(
            {
                "race_id": rid,
                "date": s["date"],
                "reunion": 1,
                "course": 1,
                "hippodrome": "VINCENNES" if s["discipline"] == "ATTELE" else "LONGCHAMP",
                "discipline": s["discipline"],
                "distance": 2100,
                "nb_partants_declares": 5,
                "is_quinte": False,
                "is_pick5": False,
            }
        )
        inv_odds = [1.0 / o for o in s["odds"]]
        sum_inv = sum(inv_odds)
        p_mkt = [x / sum_inv for x in inv_odds]

        runner_reports = []
        for idx in range(5):
            num = idx + 1
            if num == s["winner"]:
                rank = 1
            elif num in s["placed"]:
                rank = 2
            else:
                rank = 3 + idx
            parts_rows.append(
                {
                    "race_id": rid,
                    "date": s["date"],
                    "discipline": s["discipline"],
                    "num_pmu": num,
                    "cote_matin": s["odds"][idx] * 1.05,
                    "cote_live": s["odds"][idx],
                    "ordre_arrivee": rank,
                }
            )
            runner_reports.append(
                RunnerReport(
                    num_pmu=num,
                    nom=f"HORSE_{num}",
                    driver_jockey="DRIVER",
                    entraineur="TRAINER",
                    p_fondamentale=s["model_p"][idx] * 0.9 + 0.02,
                    p_predepart=s["model_p"][idx],
                    p_marche=p_mkt[idx],
                    cote_matin=s["odds"][idx] * 1.05,
                    cote_live=s["odds"][idx],
                    variation_cote=-0.05,
                    edge=s["model_p"][idx] - p_mkt[idx],
                    ev_sg=s["model_p"][idx] * s["odds"][idx] - 1.0,
                    p_place=min(1.0, s["model_p"][idx] * 1.8),
                    p_top4=min(1.0, s["model_p"][idx] * 2.2),
                )
            )

        payouts_rows.append(
            {
                "race_id": rid,
                "bet_type": "E_SIMPLE_GAGNANT",
                "rank_label": "WIN",
                "combinaison": [s["winner"]],
                "payout_per_base_eur": s["sg_payout"],
                "mise_base_eur": 1.0,
            }
        )
        for p_num, p_val in s["sp_payouts"].items():
            payouts_rows.append(
                {
                    "race_id": rid,
                    "bet_type": "E_SIMPLE_PLACE",
                    "rank_label": "WIN",
                    "combinaison": [p_num],
                    "payout_per_base_eur": p_val,
                    "mise_base_eur": 1.0,
                }
            )

        bt, bases, cost = s["bet"]
        if bt == "NO_BET":
            cands = []
            rec = Recommendation(
                bet_type="NO_BET",
                selection_label="Aucun pari",
                ticket_cost=0.0,
                p_hit=0.0,
                expected_roi=0.0,
                summary="NO_BET",
            )
        else:
            cand = BetCandidate(
                bet_type=bt,
                bases=bases,
                associes=[],
                flexi=1.0,
                ticket_cost=cost,
                p_hit=0.45,
                expected_payout=cost * 1.2,
                expected_roi=0.20,
                risk_adjusted_score=0.15,
                status="RECOMMENDED",
                reason="OK",
            )
            cands = [cand]
            rec = Recommendation(
                bet_type=bt,
                selection_label=f"N°{bases[0]}",
                ticket_cost=cost,
                p_hit=0.45,
                expected_roi=0.20,
                summary="OK",
            )

        reports_by_race[rid] = RaceReport(
            race_meta=RaceMeta(
                race_id=rid,
                date=s["date"],
                reunion=1,
                course=1,
                hippodrome="VINCENNES" if s["discipline"] == "ATTELE" else "LONGCHAMP",
                discipline=s["discipline"],
                distance=2100,
                nb_partants=5,
                is_quinte=False,
                is_pick5=False,
                mode="PRE_DEPART",
                timestamp_utc=f"{s['date']}T13:00:00Z",
                readability_score=0.3,
                entropy_norm=0.7,
            ),
            runners=runner_reports,
            bet_candidates=cands,
            recommendation=rec,
        )

    summary = evaluate_blind_period(
        pd.DataFrame(races_rows),
        pd.DataFrame(parts_rows),
        pd.DataFrame(payouts_rows),
        reports_by_race,
        slippage_levels=(0.0, 0.05, 0.10),
    )

    # Pydantic JSON roundtrip
    roundtripped = BacktestSummary.model_validate_json(summary.model_dump_json())
    assert roundtripped == summary

    # Core counts & P&L: staked 30€, returned 35 + 0 + 18 = 53€, net_roi = (53 - 30) / 30
    assert summary.start_date == "2026-11-05"
    assert summary.end_date == "2026-11-26"
    assert summary.mode == "PRE_DEPART"
    assert summary.n_races == 4
    assert summary.n_races_bet == 3
    assert summary.coverage_rate == pytest.approx(0.75)
    assert summary.total_staked_eur == pytest.approx(30.0)
    assert summary.total_returned_eur == pytest.approx(53.0)
    assert summary.net_roi == pytest.approx(23.0 / 30.0)
    assert summary.max_drawdown_eur == pytest.approx(10.0)

    # Exact model log-loss: mean(-log(p_winner)) across 4 races
    expected_ll = float(np.mean([-math.log(0.45), -math.log(0.30), -math.log(0.18), -math.log(0.22)]))
    assert summary.log_loss == pytest.approx(expected_ll, rel=1e-6)
    assert 0.0 < summary.brier_score < 0.25

    # Market baseline & naive favorite baseline
    # Market favorites: R1=#2 (loses), R2=#1 (wins, pays 2.50), R3=#2 (loses), R4=#1 (wins, pays 4.00)
    assert summary.market_baseline_log_loss is not None and summary.market_baseline_log_loss > 0.0
    assert summary.market_baseline_brier_score is not None and summary.market_baseline_brier_score > 0.0
    assert summary.naive_favorite_hit_rate == pytest.approx(0.50)
    assert summary.naive_favorite_roi == pytest.approx((6.50 - 4.0) / 4.0)

    # 10 decile calibration bins
    assert len(summary.calibration_bins) == 10
    assert sum(b["n"] for b in summary.calibration_bins) == pytest.approx(20.0)
    for b in summary.calibration_bins:
        assert {"bin_low", "bin_high", "n", "pred_mean", "actual_rate"} <= set(b.keys())
        assert b["bin_low"] <= b["pred_mean"] <= b["bin_high"] + 1e-12
        assert 0.0 <= b["actual_rate"] <= 1.0

    # Per-bet-type breakdown & guardrails
    assert summary.count_by_bet_type == {"E_SIMPLE_GAGNANT": 1, "E_SIMPLE_PLACE": 2}
    assert summary.hit_rate_by_bet_type["E_SIMPLE_GAGNANT"] == pytest.approx(1.0)
    assert summary.hit_rate_by_bet_type["E_SIMPLE_PLACE"] == pytest.approx(0.5)
    assert summary.per_bet_type["E_SIMPLE_PLACE"]["guardrail"] == HIT_RATE_GUARDRAILS["E_SIMPLE_PLACE"]
    assert summary.per_bet_type["E_SIMPLE_PLACE"]["meets_guardrail"] is True
    assert summary.per_bet_type["E_SIMPLE_GAGNANT"]["roi"] == pytest.approx(2.50)
    assert summary.per_bet_type["E_SIMPLE_PLACE"]["roi"] == pytest.approx((18.0 - 20.0) / 20.0)

    # Per-discipline breakdown
    assert set(summary.metrics_by_discipline.keys()) == {"ATTELE", "PLAT"}
    assert summary.metrics_by_discipline["ATTELE"]["n_races"] == 2.0
    assert summary.metrics_by_discipline["PLAT"]["n_races"] == 2.0

    # Slippage stress tests at 0%, 5%, 10%
    assert set(summary.slippage_stress_tests.keys()) == {
        "slippage_0pct",
        "slippage_5pct",
        "slippage_10pct",
    }
    s0 = summary.slippage_stress_tests["slippage_0pct"]
    s5 = summary.slippage_stress_tests["slippage_5pct"]
    s10 = summary.slippage_stress_tests["slippage_10pct"]
    assert s0["net_roi"] == pytest.approx(summary.net_roi)
    assert s5["total_returned_eur"] == pytest.approx(53.0 * 0.95)
    assert s10["total_returned_eur"] == pytest.approx(53.0 * 0.90)
    assert s0["net_roi"] > s5["net_roi"] > s10["net_roi"]


def _build_synthetic_parquet_dataset(parquet_dir: Path) -> set[str]:
    """Generate a compact multi-split (T1, T2, T3) Parquet dataset for ATTELE & PLAT."""
    rng = np.random.default_rng(12345)
    races_rows: list[dict[str, Any]] = []
    parts_rows: list[dict[str, Any]] = []
    perfs_rows: list[dict[str, Any]] = []
    payouts_rows: list[dict[str, Any]] = []
    t3_race_ids: set[str] = set()

    split_specs = [
        ("T1", date(2025, 6, 1), 24, 12),   # 24 dates across T1
        ("T2", date(2026, 5, 10), 18, 9),   # 18 dates across T2
        ("T3", date(2026, 11, 2), 10, 2),   # 10 dates across blind T3
    ]

    drivers = ["E. RAFFIN", "J.M. BAZIRE", "A. ABRIVARD", "M. GUYON", "C. SOUMILLON", "T. BACHELOT"]
    trainers = ["T. DUVALDESTIN", "S. GUARATO", "L. BAUDRON", "A. FABRE", "J.C. ROUGET", "F. GRAFFARD"]

    for split_name, start_dt, n_days, day_step in split_specs:
        for d_idx in range(n_days):
            cur_dt = start_dt + timedelta(days=d_idx * day_step)
            date_iso = cur_dt.isoformat()
            for disc_idx, disc in enumerate(("ATTELE", "PLAT")):
                reunion = disc_idx + 1
                course = (d_idx % 4) + 1
                race_id = f"{date_iso}_R{reunion}_C{course}"
                if split_name == "T3":
                    t3_race_ids.add(race_id)

                nb_partants = 10
                is_quinte = course == 1
                is_pick5 = course == 2
                distance = 2700 if disc == "ATTELE" else 1600
                allocation = 35000.0 if is_quinte else 20000.0
                surface = "SABLE" if disc == "ATTELE" else ("PSF" if d_idx % 2 == 0 else "GAZON")
                terrain = "BON"

                races_rows.append(
                    {
                        "race_id": race_id,
                        "date": date_iso,
                        "reunion": reunion,
                        "course": course,
                        "hippodrome": "VINCENNES" if disc == "ATTELE" else "LONGCHAMP",
                        "discipline": disc,
                        "distance": distance,
                        "corde": "GAUCHE" if disc == "ATTELE" else "DROITE",
                        "allocation": allocation,
                        "nb_partants_declares": nb_partants,
                        "surface": surface,
                        "terrain": terrain,
                        "statut": "FIN_COURSE",
                        "is_quinte": is_quinte,
                        "is_pick5": is_pick5,
                        "heure_depart": 135000,
                    }
                )

                # Latent true strength driven by observable Stage 1 features
                strengths = rng.normal(0.0, 1.0, size=nb_partants)
                # Runner strengths determine finish order with noise
                perf_scores = strengths * 1.4 + rng.normal(0.0, 0.7, size=nb_partants)
                order_idx = np.argsort(-perf_scores)
                ranks = np.empty(nb_partants, dtype=int)
                for pos, r_i in enumerate(order_idx, start=1):
                    ranks[r_i] = pos

                # Market probabilities slightly noisy relative to true strength
                logits_matin = strengths * 0.9 + rng.normal(0.0, 0.4, size=nb_partants)
                p_matin = np.exp(logits_matin - np.max(logits_matin))
                p_matin /= p_matin.sum()
                logits_live = strengths * 1.1 + rng.normal(0.0, 0.3, size=nb_partants)
                p_live = np.exp(logits_live - np.max(logits_live))
                p_live /= p_live.sum()

                cote_matin = np.clip(1.0 / (p_matin * 1.12), 1.4, 80.0)
                cote_live = np.clip(1.0 / (p_live * 1.12), 1.4, 80.0)

                for i in range(nb_partants):
                    num = i + 1
                    st = float(strengths[i])
                    musique = "1a2a1a" if st > 0.7 else ("3a4a2a" if st > 0.0 else "6a8aDa")
                    gains = max(5000.0, 40000.0 + st * 25000.0)
                    nb_courses = 15
                    nb_vic = max(0, min(8, int(round(2.5 + st * 1.8))))
                    nb_plc = max(nb_vic, min(12, int(round(5.0 + st * 2.5))))
                    deferre = "DEFERRE_ANTERIEURS_POSTERIEURS" if (disc == "ATTELE" and st > 0.3) else "FERRE"
                    avis = "POSITIF" if st > 0.6 else ("NEGATIF" if st < -0.6 else "NEUTRE")

                    parts_rows.append(
                        {
                            "race_id": race_id,
                            "date": date_iso,
                            "hippodrome": "VINCENNES" if disc == "ATTELE" else "LONGCHAMP",
                            "discipline": disc,
                            "distance": distance,
                            "corde": "GAUCHE" if disc == "ATTELE" else "DROITE",
                            "allocation": allocation,
                            "surface": surface,
                            "terrain": terrain,
                            "is_quinte": is_quinte,
                            "is_pick5": is_pick5,
                            "nb_partants_effectifs": nb_partants,
                            "num_pmu": num,
                            "nom": f"{disc}_{num}",
                            "age": 5,
                            "sexe": "M",
                            "driver_jockey": drivers[i % len(drivers)],
                            "entraineur": trainers[i % len(trainers)],
                            "musique": musique,
                            "deferre": deferre if disc == "ATTELE" else None,
                            "oeilleres": "SANS_OEILLERES" if disc == "PLAT" else None,
                            "avis_entraineur": avis if disc == "ATTELE" else None,
                            "handicap_distance": float(distance + (25 if i >= 7 else 0)) if disc == "ATTELE" else None,
                            "handicap_poids": float(56.0 + (i % 5)) if disc == "PLAT" else None,
                            "valeur_handicap": float(35.0 + st * 4.0) if disc == "PLAT" else None,
                            "place_corde": num if disc == "PLAT" else None,
                            "gains_carriere": gains,
                            "gains_annee_en_cours": gains * 0.4,
                            "nb_courses_courues": nb_courses,
                            "nb_victoires": nb_vic,
                            "nb_places": nb_plc,
                            "cote_matin": float(cote_matin[i]),
                            "cote_live": float(cote_live[i]),
                            "ordre_arrivee": int(ranks[i]),
                            "incident": None,
                        }
                    )

                    prev_dt = (cur_dt - timedelta(days=18)).isoformat()
                    perfs_rows.append(
                        {
                            "race_id": race_id,
                            "num_pmu": num,
                            "perf_idx": 0,
                            "date_perf": prev_dt,
                            "hippodrome": "VINCENNES" if disc == "ATTELE" else "LONGCHAMP",
                            "discipline": disc,
                            "distance": distance,
                            "allocation": allocation * 0.9,
                            "deferre": "FERRE" if disc == "ATTELE" else None,
                            "oeilleres": "SANS_OEILLERES" if disc == "PLAT" else None,
                            "handicap_poids": 57.0 if disc == "PLAT" else None,
                            "place_arrivee": 1 if st > 0.5 else (3 if st > -0.2 else 7),
                            "reduction_km_sec": float(73.5 - st * 1.2) if disc == "ATTELE" else None,
                            "surface": surface,
                            "terrain": terrain,
                        }
                    )

                # Official payouts for winner / top 3 / top 4 / top 5
                top5 = [int(idx + 1) for idx in order_idx[:5]]
                w = top5[0]
                payouts_rows.append(
                    {
                        "race_id": race_id,
                        "bet_type": "E_SIMPLE_GAGNANT",
                        "rank_label": "WIN",
                        "combinaison": [w],
                        "payout_per_base_eur": float(round(cote_live[w - 1] * 1.05, 2)),
                        "mise_base_eur": 1.0,
                    }
                )
                for p_num in top5[:3]:
                    sp_pay = max(1.15, round(1.0 + 0.32 * (cote_live[p_num - 1] - 1.0), 2))
                    payouts_rows.append(
                        {
                            "race_id": race_id,
                            "bet_type": "E_SIMPLE_PLACE",
                            "rank_label": "WIN",
                            "combinaison": [p_num],
                            "payout_per_base_eur": float(sp_pay),
                            "mise_base_eur": 1.0,
                        }
                    )
                payouts_rows.append(
                    {
                        "race_id": race_id,
                        "bet_type": "E_COUPLE_GAGNANT",
                        "rank_label": "WIN",
                        "combinaison": top5[:2],
                        "payout_per_base_eur": float(round(0.6 * cote_live[top5[0] - 1] * cote_live[top5[1] - 1], 2)),
                        "mise_base_eur": 1.0,
                    }
                )
                for a, b in ((top5[0], top5[1]), (top5[0], top5[2]), (top5[1], top5[2])):
                    payouts_rows.append(
                        {
                            "race_id": race_id,
                            "bet_type": "E_COUPLE_PLACE",
                            "rank_label": "WIN",
                            "combinaison": [a, b],
                            "payout_per_base_eur": float(max(1.5, round(0.25 * cote_live[a - 1] * cote_live[b - 1], 2))),
                            "mise_base_eur": 1.0,
                        }
                    )
                payouts_rows.append(
                    {
                        "race_id": race_id,
                        "bet_type": "E_DEUX_SUR_QUATRE",
                        "rank_label": "WIN",
                        "combinaison": top5[:4],
                        "payout_per_base_eur": 9.60,
                        "mise_base_eur": 3.0,
                    }
                )
                if is_quinte:
                    payouts_rows.extend(
                        [
                            {
                                "race_id": race_id,
                                "bet_type": "E_QUINTE_PLUS",
                                "rank_label": "ORDRE",
                                "combinaison": top5,
                                "payout_per_base_eur": 12000.0,
                                "mise_base_eur": 2.0,
                            },
                            {
                                "race_id": race_id,
                                "bet_type": "E_QUINTE_PLUS",
                                "rank_label": "DESORDRE",
                                "combinaison": top5,
                                "payout_per_base_eur": 240.0,
                                "mise_base_eur": 2.0,
                            },
                            {
                                "race_id": race_id,
                                "bet_type": "E_QUINTE_PLUS",
                                "rank_label": "BONUS_4SUR5",
                                "combinaison": top5,
                                "payout_per_base_eur": 16.0,
                                "mise_base_eur": 2.0,
                            },
                            {
                                "race_id": race_id,
                                "bet_type": "E_QUINTE_PLUS",
                                "rank_label": "BONUS_3",
                                "combinaison": top5[:3],
                                "payout_per_base_eur": 6.80,
                                "mise_base_eur": 2.0,
                            },
                        ]
                    )
                if is_pick5:
                    payouts_rows.append(
                        {
                            "race_id": race_id,
                            "bet_type": "SUPER_PICK_5",
                            "rank_label": "WIN",
                            "combinaison": top5,
                            "payout_per_base_eur": 350.0,
                            "mise_base_eur": 1.0,
                        }
                    )

    parquet_dir.mkdir(parents=True, exist_ok=True)
    rows_map = {
        "races": races_rows,
        "participants": parts_rows,
        "past_perfs": perfs_rows,
        "payouts": payouts_rows,
    }
    for name, schema in TABLE_SCHEMAS.items():
        table = pa.Table.from_pylist(rows_map[name], schema=schema)
        pq.write_table(table, parquet_dir / f"{name}.parquet")
    return t3_race_ids


def test_train_and_backtest_end_to_end_synthetic_leak_free(tmp_path, monkeypatch):
    from scripts.train_and_backtest import main, run_train_and_backtest

    parquet_dir = tmp_path / "parquet"
    models_dir = tmp_path / "models"
    report_path = tmp_path / "backtest_nov2026.json"
    t3_race_ids = _build_synthetic_parquet_dataset(parquet_dir)
    t3_start = SPLIT_DATES["T3"][0]

    # Spy on every .fit() / calibrate_on_t2() call to prove zero T3 leakage
    seen_fit_calls: list[str] = []

    orig_s1_fit = Stage1Model.fit
    orig_s2_fit = Stage2Calibrator.fit
    orig_pe_fit = OnlinePayoutEstimator.fit
    orig_de_cal = BetDecisionEngine.calibrate_on_t2

    def spy_s1_fit(self, df_t1, valid_df=None):
        seen_fit_calls.append(f"stage1:{self.discipline}")
        assert set(df_t1["race_id"]).isdisjoint(t3_race_ids)
        assert str(df_t1["date"].max()) < t3_start
        if valid_df is not None and not valid_df.empty:
            assert set(valid_df["race_id"]).isdisjoint(t3_race_ids)
            assert str(valid_df["date"].max()) < t3_start
        return orig_s1_fit(self, df_t1, valid_df=valid_df)

    def spy_s2_fit(self, df_t2_oof):
        seen_fit_calls.append(f"stage2:{self.discipline}")
        assert set(df_t2_oof["race_id"]).isdisjoint(t3_race_ids)
        assert str(df_t2_oof["date"].max()) < t3_start
        return orig_s2_fit(self, df_t2_oof)

    def spy_pe_fit(self, races_t2, participants_t2, payouts_t2):
        seen_fit_calls.append(f"payout:{self.discipline}")
        assert set(races_t2["race_id"]).isdisjoint(t3_race_ids)
        assert set(participants_t2["race_id"]).isdisjoint(t3_race_ids)
        assert set(payouts_t2["race_id"]).isdisjoint(t3_race_ids)
        return orig_pe_fit(self, races_t2, participants_t2, payouts_t2)

    def spy_de_cal(self, races_t2, real_payouts_t2, budget_eur=10.0):
        seen_fit_calls.append(f"decision:{self.discipline}")
        cal_ids = {str(item["race_meta"]["race_id"]) for item in races_t2}
        assert cal_ids.isdisjoint(t3_race_ids)
        assert set(real_payouts_t2["race_id"]).isdisjoint(t3_race_ids)
        return orig_de_cal(self, races_t2, real_payouts_t2, budget_eur=budget_eur)

    import scripts.train_and_backtest as cli_mod

    orig_stern_fit = fit_stern_lambda

    def spy_stern_fit(df_t2, prob_col="p_fondamentale"):
        seen_fit_calls.append("stern_lambda")
        assert set(df_t2["race_id"]).isdisjoint(t3_race_ids)
        assert str(df_t2["date"].max()) < t3_start
        return orig_stern_fit(df_t2, prob_col=prob_col)

    monkeypatch.setattr(Stage1Model, "fit", spy_s1_fit)
    monkeypatch.setattr(Stage2Calibrator, "fit", spy_s2_fit)
    monkeypatch.setattr(OnlinePayoutEstimator, "fit", spy_pe_fit)
    monkeypatch.setattr(BetDecisionEngine, "calibrate_on_t2", spy_de_cal)
    monkeypatch.setattr(cli_mod, "fit_stern_lambda", spy_stern_fit)

    result = run_train_and_backtest(
        parquet_dir=parquet_dir,
        models_dir=models_dir,
        report_path=report_path,
        budget_eur=10.0,
        n_draws=1000,
    )

    # Confirm all fitting stages ran for both disciplines without touching T3
    for disc in ("ATTELE", "PLAT"):
        assert f"stage1:{disc}" in seen_fit_calls
        assert f"stage2:{disc}" in seen_fit_calls
        assert f"payout:{disc}" in seen_fit_calls
        assert f"decision:{disc}" in seen_fit_calls
    assert seen_fit_calls.count("stern_lambda") == 4

    # Verify all model artifacts saved and reload cleanly for both disciplines
    for disc in ("attele", "plat"):
        d_dir = models_dir / disc
        assert (d_dir / "stage1.pkl").exists()
        assert (d_dir / "stage2.json").exists()
        assert (d_dir / "stern_lambda.json").exists()
        assert (d_dir / "decision_engine.json").exists()
        assert (d_dir / "decision_engine_predepart.json").exists()
        assert (d_dir / "metadata.json").exists()

        s1 = Stage1Model.load(d_dir / "stage1.pkl")
        s2 = Stage2Calibrator.load(d_dir / "stage2.json")
        de = BetDecisionEngine.load(d_dir / "decision_engine.json")
        de_pre = BetDecisionEngine.load(d_dir / "decision_engine_predepart.json")
        stern_payload = json.loads((d_dir / "stern_lambda.json").read_text(encoding="utf-8"))
        meta = json.loads((d_dir / "metadata.json").read_text(encoding="utf-8"))

        assert s1.discipline == disc.upper()
        assert s2.discipline == disc.upper() and s2.is_fitted
        assert de.discipline == disc.upper()
        assert de_pre.discipline == disc.upper()
        assert 0.7 <= float(stern_payload["stern_lambda"]) <= 1.0
        assert meta["feature_cols"] == s1.feature_cols
        assert isinstance(meta["feature_groups"], dict) and len(meta["feature_groups"]) > 0
        assert tuple(meta["t1_range"]) == SPLIT_DATES["T1"]
        assert tuple(meta["t2_range"]) == SPLIT_DATES["T2"]

    # Verify consolidated blind November report JSON
    assert report_path.exists()
    loaded_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert loaded_report == result

    for disc in ("ATTELE", "PLAT"):
        assert disc in loaded_report["disciplines"]
        d_rep = loaded_report["disciplines"][disc]
        prep_sum = BacktestSummary.model_validate(d_rep["PREPARATION"])
        pre_sum = BacktestSummary.model_validate(d_rep["PRE_DEPART"])
        assert prep_sum.n_races == 10
        assert pre_sum.n_races == 10
        assert prep_sum.mode == "PREPARATION"
        assert pre_sum.mode == "PRE_DEPART"
        assert set(pre_sum.slippage_stress_tests.keys()) == {
            "slippage_0pct",
            "slippage_5pct",
            "slippage_10pct",
        }
        assert "slippage_5pct" in d_rep["predepart_signal_slippage"]
        assert "slippage_10pct" in d_rep["predepart_signal_slippage"]

    overall_prep = BacktestSummary.model_validate(loaded_report["overall"]["PREPARATION"])
    overall_pre = BacktestSummary.model_validate(loaded_report["overall"]["PRE_DEPART"])
    assert overall_prep.n_races == 20
    assert overall_pre.n_races == 20

    # CLI entrypoint check
    cli_report = tmp_path / "cli_report.json"
    exit_code = main(
        [
            "--parquet-dir",
            str(parquet_dir),
            "--models-dir",
            str(tmp_path / "cli_models"),
            "--report-path",
            str(cli_report),
            "--n-draws",
            "500",
        ]
    )
    assert exit_code == 0
    assert cli_report.exists()

    # Zero Streamlit imports inside core.backtest
    assert "streamlit" not in sys.modules


def test_evaluate_blind_period_empty_and_leakage_guard():
    from scripts.train_and_backtest import _assert_no_t3_leakage

    empty_sum = evaluate_blind_period(
        pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), {}
    )
    assert empty_sum.n_races == 0
    assert empty_sum.n_races_bet == 0
    assert empty_sum.net_roi == 0.0
    assert empty_sum.start_date == SPLIT_DATES["T3"][0]
    assert empty_sum.end_date == SPLIT_DATES["T3"][1]

    # Leakage guard raises AssertionError if any T3 date or race_id leaks into training
    leaked_by_date = pd.DataFrame([{"race_id": "2026-11-01_R1_C1", "date": "2026-11-01"}])
    with pytest.raises(AssertionError, match="Temporal leakage"):
        _assert_no_t3_leakage(leaked_by_date, "T2", "2026-11-01", set())

    leaked_by_id = pd.DataFrame([{"race_id": "T3_RACE", "date": "2026-10-31"}])
    with pytest.raises(AssertionError, match="Temporal leakage"):
        _assert_no_t3_leakage(leaked_by_id, "T2", "2026-11-01", {"T3_RACE"})


def test_nan_race_metadata_and_non_partants_consistency():
    from scripts.train_and_backtest import (
        _build_blind_race_reports,
        _build_calibration_records,
    )

    rid = "2026-11-10_R1_C3"
    races_df = pd.DataFrame(
        [
            {
                "race_id": rid,
                "date": "2026-11-10",
                "reunion": np.nan,
                "course": np.nan,
                "hippodrome": np.nan,
                "discipline": "ATTELE",
                "distance": np.nan,
                "nb_partants_declares": 12.0,  # 3 non-partants vs 9 effective starters
                "is_quinte": np.nan,
                "is_pick5": np.nan,
            }
        ]
    )
    n_effective = 9
    probs = np.linspace(0.22, 0.04, n_effective)
    probs = probs / probs.sum()
    df_scored = pd.DataFrame(
        [
            {
                "race_id": rid,
                "date": "2026-11-10",
                "discipline": "ATTELE",
                "hippodrome": np.nan,
                "distance": np.nan,
                "is_quinte": np.nan,
                "is_pick5": np.nan,
                "num_pmu": i + 1,
                "nom": np.nan if i == 0 else f"HORSE_{i + 1}",
                "driver_jockey": np.nan,
                "entraineur": np.nan,
                "p_fondamentale": float(probs[i]),
                "p_predepart": float(probs[i]),
                "cote_matin": float(1.0 / (probs[i] * 1.1)),
                "cote_live": float(1.0 / (probs[i] * 1.1)),
                "proba_marche_matin": float(probs[i]),
                "proba_marche_live": float(probs[i]),
                "variation_cote": 0.0,
                "alerts": [],
            }
            for i in range(n_effective)
        ]
    )

    cal_records = _build_calibration_records(
        races_df, df_scored, stern_lambda=0.85, mode="PREPARATION", n_draws=500
    )
    assert len(cal_records) == 1
    cal_meta = cal_records[0]["race_meta"]
    assert cal_meta["nb_partants"] == n_effective
    assert cal_meta["is_quinte"] is False
    assert cal_meta["is_pick5"] is False

    engine = BetDecisionEngine("ATTELE", OnlinePayoutEstimator.default_fallback("ATTELE"))
    reports = _build_blind_race_reports(
        races_df,
        df_scored,
        stern_lambda=0.85,
        decision_engine=engine,
        mode="PREPARATION",
        budget_eur=10.0,
        n_draws=500,
    )
    assert rid in reports
    rep = reports[rid]
    assert rep.race_meta.nb_partants == n_effective
    assert rep.race_meta.reunion == 1
    assert rep.race_meta.course == 1
    assert rep.race_meta.distance == 0
    assert rep.race_meta.hippodrome == "INCONNU"
    assert rep.race_meta.is_quinte is False
    assert rep.race_meta.is_pick5 is False
    assert rep.runners[0].nom == "N°1"
    assert rep.runners[0].driver_jockey == ""
    assert rep.runners[0].entraineur == ""


def test_preparation_mode_baselines_never_leak_cote_live():
    rid = "2026-11-15_R1_C1"
    races_df = pd.DataFrame(
        [
            {
                "race_id": rid,
                "date": "2026-11-15",
                "reunion": 1,
                "course": 1,
                "hippodrome": "VINCENNES",
                "discipline": "ATTELE",
                "distance": 2700,
                "nb_partants_declares": 4,
                "is_quinte": False,
                "is_pick5": False,
            }
        ]
    )
    # cote_matin is missing while cote_live IS populated in participants_df
    parts_df = pd.DataFrame(
        [
            {"race_id": rid, "date": "2026-11-15", "discipline": "ATTELE", "num_pmu": 1, "cote_matin": np.nan, "cote_live": 2.1, "ordre_arrivee": 1},
            {"race_id": rid, "date": "2026-11-15", "discipline": "ATTELE", "num_pmu": 2, "cote_matin": np.nan, "cote_live": 3.5, "ordre_arrivee": 2},
            {"race_id": rid, "date": "2026-11-15", "discipline": "ATTELE", "num_pmu": 3, "cote_matin": np.nan, "cote_live": 6.0, "ordre_arrivee": 3},
            {"race_id": rid, "date": "2026-11-15", "discipline": "ATTELE", "num_pmu": 4, "cote_matin": np.nan, "cote_live": 12.0, "ordre_arrivee": 4},
        ]
    )
    payouts_df = pd.DataFrame(
        [
            {"race_id": rid, "bet_type": "E_SIMPLE_GAGNANT", "rank_label": "WIN", "combinaison": [1], "payout_per_base_eur": 2.1, "mise_base_eur": 1.0},
        ]
    )
    runners = [
        RunnerReport(
            num_pmu=num,
            nom=f"H{num}",
            driver_jockey="DRV",
            entraineur="TRN",
            p_fondamentale=p,
            p_predepart=None,
            p_marche=None,
            cote_matin=None,
            cote_live=live_o,  # even if accidentally populated on report, PREPARATION must ignore it
            variation_cote=None,
            edge=None,
            ev_sg=None,
            p_place=min(1.0, p * 1.6),
            p_top4=1.0,
        )
        for num, p, live_o in [(1, 0.40, 2.1), (2, 0.30, 3.5), (3, 0.20, 6.0), (4, 0.10, 12.0)]
    ]
    report = RaceReport(
        race_meta=RaceMeta(
            race_id=rid,
            date="2026-11-15",
            reunion=1,
            course=1,
            hippodrome="VINCENNES",
            discipline="ATTELE",
            distance=2700,
            nb_partants=4,
            is_quinte=False,
            is_pick5=False,
            mode="PREPARATION",
            timestamp_utc="2026-11-15T08:00:00Z",
            readability_score=0.25,
            entropy_norm=0.75,
        ),
        runners=runners,
        bet_candidates=[],
        recommendation=Recommendation(
            bet_type="NO_BET",
            selection_label="Aucun pari",
            ticket_cost=0.0,
            p_hit=0.0,
            expected_roi=0.0,
            summary="NO_BET",
        ),
    )

    summary = evaluate_blind_period(races_df, parts_df, payouts_df, {rid: report})
    assert summary.mode == "PREPARATION"
    assert summary.market_baseline_log_loss is None
    assert summary.market_baseline_brier_score is None
    assert summary.naive_favorite_roi is None
    assert summary.naive_favorite_hit_rate is None


