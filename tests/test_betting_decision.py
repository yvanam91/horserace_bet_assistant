"""Tests for online payout regressors and ROI-gated bet decision engine."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from core.betting.decision import (
    BetDecisionEngine,
    build_champ_reduit_cost,
    settle_ticket,
)
from core.betting.payout_estimator import OnlinePayoutEstimator, _extract_feature_vector
from core.config import BASE_STAKES, HIT_RATE_GUARDRAILS, SELECTIVITY_BOUNDS
from core.models.simulator import RaceSimulator
from core.schemas import BetCandidate, RaceMeta, RaceReport, Recommendation, RunnerReport
from core.tools import simulate_ticket


def test_champ_reduit_flexi_cost_matches_user_examples():
    # Quinté+: 3 bases + 3 associés = C(3,2)=3 combos * 2€ = 6€
    assert build_champ_reduit_cost("E_QUINTE_PLUS", n_bases=3, n_associes=3, flexi=1.0) == 6.0
    # Quinté+: 2 bases + 5 associés = C(5,3)=10 combos * 1€ (Flexi 50%) = 10€
    assert build_champ_reduit_cost("E_QUINTE_PLUS", n_bases=2, n_associes=5, flexi=0.5) == 10.0
    # Quinté+: 2 bases + 4 associés = C(4,3)=4 combos * 1€ (Flexi 50%) = 4€
    assert build_champ_reduit_cost("E_QUINTE_PLUS", n_bases=2, n_associes=4, flexi=0.5) == 4.0
    # Super Pick 5: 2 bases + 5 associés = 10 combos * 0.50€ (Flexi 50%) = 5€
    assert build_champ_reduit_cost("SUPER_PICK_5", n_bases=2, n_associes=5, flexi=0.5) == 5.0


def test_champ_reduit_cost_other_families_and_validation():
    assert build_champ_reduit_cost("E_SIMPLE_GAGNANT", n_bases=1, n_associes=0, flexi=1.0) == 1.0
    assert build_champ_reduit_cost("E_COUPLE_GAGNANT", n_bases=2, n_associes=0, flexi=1.0) == 1.0
    assert build_champ_reduit_cost("E_COUPLE_PLACE", n_bases=3, n_associes=0, flexi=1.0) == 3.0
    assert build_champ_reduit_cost("E_COUPLE_PLACE", n_bases=1, n_associes=4, flexi=1.0) == 4.0
    assert build_champ_reduit_cost("E_DEUX_SUR_QUATRE", n_bases=2, n_associes=0, flexi=1.0) == 3.0
    assert build_champ_reduit_cost("E_DEUX_SUR_QUATRE", n_bases=3, n_associes=0, flexi=1.0) == 9.0
    assert build_champ_reduit_cost("E_QUINTE_PLUS", n_bases=5, n_associes=0, flexi=1.0) == 2.0

    with pytest.raises(ValueError):
        build_champ_reduit_cost("E_QUINTE_PLUS", n_bases=2, n_associes=2, flexi=1.0)
    with pytest.raises(ValueError):
        build_champ_reduit_cost("UNKNOWN_BET", n_bases=1, n_associes=0, flexi=1.0)


def test_disabled_bet_types_and_small_field_and_missing_odds_return_clean_trace():
    est = OnlinePayoutEstimator.default_fallback("ATTELE")
    engine = BetDecisionEngine("ATTELE", est)
    engine.disabled_bet_types = {"E_QUINTE_PLUS"}
    engine.ev_margins = {
        k: 0.05
        for k in [
            "E_SIMPLE_GAGNANT",
            "E_SIMPLE_PLACE",
            "E_COUPLE_GAGNANT",
            "E_COUPLE_PLACE",
            "E_DEUX_SUR_QUATRE",
            "SUPER_PICK_5",
        ]
    }

    # Small 6-runner race with missing odds -> NO_BET, exotics REJECTED
    race_meta = {
        "race_id": "R1",
        "nb_partants": 6,
        "is_quinte": False,
        "is_pick5": False,
        "mode": "PREPARATION",
    }
    runners = pd.DataFrame(
        [
            {"num_pmu": i, "p_active": p, "cote_active": np.nan}
            for i, p in enumerate([0.30, 0.25, 0.15, 0.12, 0.10, 0.08], start=1)
        ]
    )
    sim = RaceSimulator(dict(zip(runners["num_pmu"], runners["p_active"])), n_draws=5000, seed=1)
    cands, rec = engine.evaluate_race(race_meta, runners, sim, budget_eur=10.0)
    assert rec.bet_type == "NO_BET"
    assert len(cands) == len(BASE_STAKES)
    assert any(c.bet_type == "E_DEUX_SUR_QUATRE" and c.status == "REJECTED" for c in cands)
    assert any(c.bet_type == "E_COUPLE_PLACE" and c.status == "REJECTED" for c in cands)
    assert any(
        c.bet_type == "E_SIMPLE_GAGNANT"
        and c.status == "REJECTED"
        and "cote" in c.reason.lower()
        for c in cands
    )

    # Disabled Quinté+ on eligible 14-runner race must appear as DISABLED_ON_T2
    raw = np.linspace(0.20, 0.02, 14)
    raw = raw / raw.sum()
    runners14 = pd.DataFrame(
        [
            {"num_pmu": i + 1, "p_active": float(p), "cote_active": float(1.0 / (p * 0.85))}
            for i, p in enumerate(raw)
        ]
    )
    sim14 = RaceSimulator(
        dict(zip(runners14["num_pmu"], runners14["p_active"])), n_draws=5000, seed=1
    )
    cands14, rec14 = engine.evaluate_race(
        {"race_id": "R2", "nb_partants": 14, "is_quinte": True, "is_pick5": False, "mode": "PREPARATION"},
        runners14,
        sim14,
        budget_eur=10.0,
    )
    assert len(cands14) == len(BASE_STAKES)
    assert any(c.bet_type == "E_QUINTE_PLUS" and c.status == "DISABLED_ON_T2" for c in cands14)
    assert rec14.ticket_cost <= 10.0


def test_payout_estimator_fit_fallback_and_roundtrip(tmp_path):
    # Default fallback checks: exact odds for E_SIMPLE_GAGNANT, monotonic positive priors elsewhere
    fallback = OnlinePayoutEstimator.default_fallback("ATTELE")
    assert fallback.estimate_payout("E_SIMPLE_GAGNANT", [4.7], nb_partants=12) == pytest.approx(4.7)
    p_low = fallback.estimate_payout("E_SIMPLE_PLACE", [2.5], nb_partants=12)
    p_high = fallback.estimate_payout("E_SIMPLE_PLACE", [12.0], nb_partants=12)
    assert 1.1 <= p_low < p_high
    q_ord = fallback.estimate_payout("E_QUINTE_PLUS", [4.0, 6.0, 8.0, 10.0, 12.0], 16, "ORDRE")
    q_des = fallback.estimate_payout("E_QUINTE_PLUS", [4.0, 6.0, 8.0, 10.0, 12.0], 16, "DESORDRE")
    q_b4 = fallback.estimate_payout("E_QUINTE_PLUS", [4.0, 6.0, 8.0, 10.0, 12.0], 16, "BONUS_4SUR5")
    q_b3 = fallback.estimate_payout("E_QUINTE_PLUS", [4.0, 6.0, 8.0, 10.0, 12.0], 16, "BONUS_3")
    assert q_ord > q_des > q_b4 > q_b3 > 0.0

    # Synthetic T2 dataset where E_SIMPLE_PLACE follows a known log-linear law
    rng = np.random.default_rng(7)
    races_rows = []
    parts_rows = []
    payouts_rows = []
    for r_idx in range(40):
        rid = f"2026-06-{(r_idx % 28) + 1:02d}_R1_C{(r_idx % 8) + 1}"
        nb = int(rng.integers(10, 17))
        races_rows.append(
            {
                "race_id": rid,
                "discipline": "ATTELE",
                "nb_partants_declares": nb,
                "is_quinte": False,
                "is_pick5": False,
            }
        )
        odds_list = rng.uniform(2.0, 20.0, size=nb)
        for num in range(1, nb + 1):
            parts_rows.append(
                {
                    "race_id": rid,
                    "discipline": "ATTELE",
                    "nb_partants_effectifs": nb,
                    "num_pmu": num,
                    "cote_matin": float(odds_list[num - 1]),
                    "cote_live": float(odds_list[num - 1]),
                    "ordre_arrivee": num,
                }
            )
        # True law for E_SIMPLE_PLACE: 0.72 * (odds ** 0.65) * (nb / 12.0) ** 0.25
        for num in (1, 2, 3):
            o = float(odds_list[num - 1])
            true_pay = 0.72 * (o**0.65) * ((nb / 12.0) ** 0.25)
            payouts_rows.append(
                {
                    "race_id": rid,
                    "bet_type": "E_SIMPLE_PLACE",
                    "rank_label": "WIN",
                    "combinaison": [num],
                    "payout_per_base_eur": true_pay,
                    "mise_base_eur": 1.0,
                }
            )
        # Sparse tier (only 2 samples for E_COUPLE_GAGNANT) -> must use fallback
        if r_idx < 2:
            payouts_rows.append(
                {
                    "race_id": rid,
                    "bet_type": "E_COUPLE_GAGNANT",
                    "rank_label": "WIN",
                    "combinaison": [1, 2],
                    "payout_per_base_eur": 15.0,
                    "mise_base_eur": 1.0,
                }
            )

    est = OnlinePayoutEstimator("ATTELE", alpha=0.1, min_samples=15).fit(
        pd.DataFrame(races_rows),
        pd.DataFrame(parts_rows),
        pd.DataFrame(payouts_rows),
    )
    assert ("E_SIMPLE_PLACE", "WIN") in est.fitted_tiers
    assert ("E_COUPLE_GAGNANT", "WIN") not in est.fitted_tiers

    # Verify learned regression accurately recovers true law
    pred = est.estimate_payout("E_SIMPLE_PLACE", [8.0], nb_partants=14, rank_label="WIN")
    expected = 0.72 * (8.0**0.65) * ((14.0 / 12.0) ** 0.25)
    assert pred == pytest.approx(expected, rel=0.05)

    # Save / load roundtrip
    out_path = tmp_path / "payout_est_attele.json"
    est.save(out_path)
    loaded = OnlinePayoutEstimator.load(out_path)
    assert loaded.discipline == "ATTELE"
    assert loaded.estimate_payout("E_SIMPLE_PLACE", [8.0], 14, "WIN") == pytest.approx(pred, rel=1e-9)
    assert loaded.estimate_payout("E_COUPLE_GAGNANT", [4.0, 6.0], 14, "WIN") == pytest.approx(
        est.estimate_payout("E_COUPLE_GAGNANT", [4.0, 6.0], 14, "WIN"), rel=1e-9
    )


def test_multi_candidate_arbitration_and_homogeneous_budget():
    est = OnlinePayoutEstimator.default_fallback("PLAT")
    engine = BetDecisionEngine("PLAT", est)
    engine.ev_margins = {bt: 0.05 for bt in BASE_STAKES}

    # Race with strong mispriced favorite (model p=0.45 vs odds 4.0 -> huge EV across multiple families)
    probs = [0.45, 0.20, 0.12, 0.08, 0.05, 0.03, 0.02, 0.015, 0.015, 0.01, 0.005, 0.005]
    odds = [4.0, 5.5, 8.0, 12.0, 16.0, 22.0, 30.0, 35.0, 40.0, 50.0, 60.0, 70.0]
    runners = pd.DataFrame(
        [
            {"num_pmu": i + 1, "p_active": p, "cote_active": o}
            for i, (p, o) in enumerate(zip(probs, odds))
        ]
    )
    sim = RaceSimulator(dict(zip(runners["num_pmu"], runners["p_active"])), n_draws=8000, seed=42)
    race_meta = {
        "race_id": "2026-11-10_R1_C1",
        "nb_partants": 12,
        "is_quinte": True,
        "is_pick5": True,
        "mode": "PRE_DEPART",
    }

    cands, rec = engine.evaluate_race(race_meta, runners, sim, budget_eur=10.0)
    assert len(cands) == len(BASE_STAKES)

    recommended = [c for c in cands if c.status == "RECOMMENDED"]
    assert len(recommended) == 1
    winner = recommended[0]
    assert rec.bet_type == winner.bet_type
    assert 0.0 < rec.ticket_cost <= 10.0
    assert rec.expected_roi > 0.05

    # Other qualifying candidates must be REJECTED with arbitration explanation
    arbitrated_out = [c for c in cands if c.status == "REJECTED" and "écarté au profit de" in c.reason.lower()]
    assert len(arbitrated_out) >= 1
    for other in arbitrated_out:
        assert winner.risk_adjusted_score >= other.risk_adjusted_score - 1e-12

    # Check budget sizing on individual families in trace
    by_type = {c.bet_type: c for c in cands}
    assert by_type["E_SIMPLE_GAGNANT"].ticket_cost == 10.0
    assert by_type["E_SIMPLE_PLACE"].ticket_cost == 10.0
    assert by_type["E_DEUX_SUR_QUATRE"].ticket_cost == 9.0
    assert 5.0 <= by_type["E_QUINTE_PLUS"].ticket_cost <= 10.0
    assert 5.0 <= by_type["SUPER_PICK_5"].ticket_cost <= 10.0


def test_calibrate_on_t2_disables_unprofitable_and_persists(tmp_path):
    """T2 calibration keeps profitable high-hit families and disables losing ones."""
    est = OnlinePayoutEstimator.default_fallback("ATTELE")
    engine = BetDecisionEngine("ATTELE", est)

    races_t2: list[dict] = []
    payout_rows: list[dict] = []

    # Create 30 T2 races where:
    # - Runner #1 is consistently undervalued by the market (p_active=0.35, odds=6.0)
    # - In 20 of 30 races (66.7%), runner #1 places (2nd or 3rd) paying 2.20€ on E_SIMPLE_PLACE -> strong positive ROI & hit rate >= 50%!
    # - Runner #1 NEVER wins (0% hit rate on E_SIMPLE_GAGNANT) -> -100% ROI -> E_SIMPLE_GAGNANT MUST be disabled!
    # - Exotics (Couplé, 2sur4, Quinté+, Pick5) never match runner #1 -> -100% ROI -> MUST be disabled!
    base_probs = [0.35, 0.15, 0.12, 0.10, 0.08, 0.06, 0.05, 0.03, 0.025, 0.015, 0.01, 0.01]
    base_odds = [6.0, 5.0, 6.5, 8.0, 10.0, 13.0, 16.0, 22.0, 28.0, 35.0, 45.0, 55.0]

    for idx in range(30):
        rid = f"2026-08-{(idx % 28) + 1:02d}_R1_C{(idx % 6) + 1}"
        # Vary model probability slightly across races so selectivity can separate top vs weak edges
        p0 = 0.38 if idx < 15 else 0.16
        rem = (1.0 - p0) / sum(base_probs[1:])
        probs = [p0] + [p * rem for p in base_probs[1:]]
        runners = pd.DataFrame(
            [
                {"num_pmu": i + 1, "p_active": p, "cote_active": o}
                for i, (p, o) in enumerate(zip(probs, base_odds))
            ]
        )
        sim = RaceSimulator(dict(zip(runners["num_pmu"], runners["p_active"])), n_draws=3000, seed=100 + idx)
        races_t2.append(
            {
                "race_meta": {
                    "race_id": rid,
                    "nb_partants": 12,
                    "is_quinte": True,
                    "is_pick5": True,
                    "mode": "PREPARATION",
                },
                "runners_df": runners,
                "simulator": sim,
            }
        )

        # Winner is always #10 (longshot not picked); #1 places in first 12 of 15 high-edge races (80%)
        # and misses in low-edge races
        payout_rows.append(
            {
                "race_id": rid,
                "bet_type": "E_SIMPLE_GAGNANT",
                "rank_label": "WIN",
                "combinaison": [10],
                "payout_per_base_eur": 35.0,
                "mise_base_eur": 1.0,
            }
        )
        if idx < 12:
            payout_rows.append(
                {
                    "race_id": rid,
                    "bet_type": "E_SIMPLE_PLACE",
                    "rank_label": "WIN",
                    "combinaison": [1],
                    "payout_per_base_eur": 2.30,
                    "mise_base_eur": 1.0,
                }
            )
        payout_rows.append(
            {
                "race_id": rid,
                "bet_type": "E_SIMPLE_PLACE",
                "rank_label": "WIN",
                "combinaison": [10],
                "payout_per_base_eur": 6.50,
                "mise_base_eur": 1.0,
            }
        )
        payout_rows.append(
            {
                "race_id": rid,
                "bet_type": "E_COUPLE_GAGNANT",
                "rank_label": "WIN",
                "combinaison": [10, 11],
                "payout_per_base_eur": 90.0,
                "mise_base_eur": 1.0,
            }
        )
        payout_rows.append(
            {
                "race_id": rid,
                "bet_type": "E_COUPLE_PLACE",
                "rank_label": "WIN",
                "combinaison": [10, 11],
                "payout_per_base_eur": 30.0,
                "mise_base_eur": 1.0,
            }
        )
        payout_rows.append(
            {
                "race_id": rid,
                "bet_type": "E_DEUX_SUR_QUATRE",
                "rank_label": "WIN",
                "combinaison": [10, 11],
                "payout_per_base_eur": 25.0,
                "mise_base_eur": 3.0,
            }
        )
        payout_rows.append(
            {
                "race_id": rid,
                "bet_type": "E_QUINTE_PLUS",
                "rank_label": "ORDRE",
                "combinaison": [10, 11, 12, 9, 8],
                "payout_per_base_eur": 50000.0,
                "mise_base_eur": 2.0,
            }
        )
        payout_rows.append(
            {
                "race_id": rid,
                "bet_type": "SUPER_PICK_5",
                "rank_label": "WIN",
                "combinaison": [10, 11, 12, 9, 8],
                "payout_per_base_eur": 1500.0,
                "mise_base_eur": 1.0,
            }
        )

    payouts_df = pd.DataFrame(payout_rows)
    engine.calibrate_on_t2(races_t2, payouts_df, budget_eur=10.0)

    # E_SIMPLE_PLACE must remain enabled with positive ROI and hit rate >= guardrail
    assert "E_SIMPLE_PLACE" not in engine.disabled_bet_types
    sp_summary = engine.t2_calibration_summary["per_bet_type"]["E_SIMPLE_PLACE"]
    assert sp_summary["roi"] > 0.0
    assert sp_summary["hit_rate"] >= HIT_RATE_GUARDRAILS["E_SIMPLE_PLACE"]

    # Unprofitable families must be disabled
    for losing_bt in (
        "E_SIMPLE_GAGNANT",
        "E_COUPLE_GAGNANT",
        "E_COUPLE_PLACE",
        "E_DEUX_SUR_QUATRE",
        "E_QUINTE_PLUS",
        "SUPER_PICK_5",
    ):
        assert losing_bt in engine.disabled_bet_types

    # Save and load roundtrip must reproduce identical decisions
    save_path = tmp_path / "decision_attele.json"
    engine.save(save_path)
    loaded = BetDecisionEngine.load(save_path)
    assert loaded.discipline == engine.discipline
    assert loaded.disabled_bet_types == engine.disabled_bet_types
    assert loaded.ev_margins == engine.ev_margins
    assert loaded.min_p_hit == engine.min_p_hit

    sample_race = races_t2[0]
    cands_orig, rec_orig = engine.evaluate_race(
        sample_race["race_meta"], sample_race["runners_df"], sample_race["simulator"], budget_eur=10.0
    )
    cands_loaded, rec_loaded = loaded.evaluate_race(
        sample_race["race_meta"], sample_race["runners_df"], sample_race["simulator"], budget_eur=10.0
    )
    assert rec_loaded == rec_orig
    assert [c.model_dump() for c in cands_loaded] == [c.model_dump() for c in cands_orig]


def test_settle_ticket_multi_combo_couple_and_quinte_flexi():
    # 3-horse Couplé Placé combiné (cost 9€ -> 3 units of 3 combos) hitting all 3 pairs
    cand_cp = BetCandidate(
        bet_type="E_COUPLE_PLACE",
        bases=[1, 2, 3],
        associes=[],
        flexi=1.0,
        ticket_cost=9.0,
        p_hit=0.4,
        expected_payout=10.0,
        expected_roi=0.11,
        risk_adjusted_score=0.2,
        status="RECOMMENDED",
        reason="test",
    )
    payouts_cp = pd.DataFrame(
        [
            {"race_id": "R1", "bet_type": "E_COUPLE_PLACE", "rank_label": "WIN", "combinaison": [1, 2], "payout_per_base_eur": 4.0, "mise_base_eur": 1.0},
            {"race_id": "R1", "bet_type": "E_COUPLE_PLACE", "rank_label": "WIN", "combinaison": [1, 3], "payout_per_base_eur": 5.0, "mise_base_eur": 1.0},
            {"race_id": "R1", "bet_type": "E_COUPLE_PLACE", "rank_label": "WIN", "combinaison": [2, 3], "payout_per_base_eur": 6.0, "mise_base_eur": 1.0},
        ]
    )
    # 3 units * (4 + 5 + 6) = 45.0 EUR
    assert settle_ticket(cand_cp, payouts_cp) == pytest.approx(45.0)

    # Quinté+ champ réduit 3B + 3A Flexi 50% (3 combos * 2€ * 0.5 = 3.0€)
    # Combos: (1,2,3,4,5), (1,2,3,4,6), (1,2,3,5,6)
    # Official arrival: [2, 1, 3, 4, 5] -> 1x DESORDRE (400€) + 2x BONUS_4SUR5 (20€) at 50% = 220€
    cand_q = BetCandidate(
        bet_type="E_QUINTE_PLUS",
        bases=[1, 2, 3],
        associes=[4, 5, 6],
        flexi=0.5,
        ticket_cost=3.0,
        p_hit=0.2,
        expected_payout=4.0,
        expected_roi=0.33,
        risk_adjusted_score=0.1,
        status="RECOMMENDED",
        reason="test",
    )
    payouts_q = pd.DataFrame(
        [
            {"race_id": "R1", "bet_type": "E_QUINTE_PLUS", "rank_label": "ORDRE", "combinaison": [2, 1, 3, 4, 5], "payout_per_base_eur": 20000.0, "mise_base_eur": 2.0},
            {"race_id": "R1", "bet_type": "E_QUINTE_PLUS", "rank_label": "DESORDRE", "combinaison": [2, 1, 3, 4, 5], "payout_per_base_eur": 400.0, "mise_base_eur": 2.0},
            {"race_id": "R1", "bet_type": "E_QUINTE_PLUS", "rank_label": "BONUS_4SUR5", "combinaison": [2, 1, 3, 4, 5], "payout_per_base_eur": 20.0, "mise_base_eur": 2.0},
            {"race_id": "R1", "bet_type": "E_QUINTE_PLUS", "rank_label": "BONUS_3", "combinaison": [2, 1, 3], "payout_per_base_eur": 8.0, "mise_base_eur": 2.0},
        ]
    )
    assert settle_ticket(cand_q, payouts_q) == pytest.approx(0.5 * (400.0 + 2.0 * 20.0))


def test_calibrate_on_t2_selectivity_targets_coverage_band():
    """When T2 has a gradient of edges, global selectivity offset tunes coverage toward 20-35%."""
    est = OnlinePayoutEstimator.default_fallback("PLAT")
    engine = BetDecisionEngine("PLAT", est)

    races_t2: list[dict] = []
    payout_rows: list[dict] = []
    tail = [0.12, 0.10, 0.08, 0.07, 0.06, 0.05, 0.04, 0.03, 0.025, 0.02, 0.015]
    odds_tail = [6.0, 7.5, 9.0, 11.0, 13.0, 16.0, 20.0, 25.0, 30.0, 40.0, 50.0]

    # 40 races with smoothly varying runner #1 edge (odds=5.0, p ranging from 0.42 down to 0.14)
    for idx in range(40):
        rid = f"2026-09-{(idx % 28) + 1:02d}_R2_C{(idx % 8) + 1}"
        p0 = 0.42 - 0.007 * idx  # descending edge
        rem = (1.0 - p0) / sum(tail)
        probs = [p0] + [p * rem for p in tail]
        odds = [5.0] + odds_tail
        runners = pd.DataFrame(
            [
                {"num_pmu": i + 1, "p_active": p, "cote_active": o}
                for i, (p, o) in enumerate(zip(probs, odds))
            ]
        )
        sim = RaceSimulator(dict(zip(runners["num_pmu"], runners["p_active"])), n_draws=2500, seed=200 + idx)
        races_t2.append(
            {
                "race_meta": {
                    "race_id": rid,
                    "nb_partants": 12,
                    "is_quinte": False,
                    "is_pick5": False,
                    "mode": "PRE_DEPART",
                },
                "runners_df": runners,
                "simulator": sim,
            }
        )
        # Runner #1 places in 75% of the top-16 races (and 55% overall), paying 2.20€
        if idx % 4 != 3:
            payout_rows.append(
                {
                    "race_id": rid,
                    "bet_type": "E_SIMPLE_PLACE",
                    "rank_label": "WIN",
                    "combinaison": [1],
                    "payout_per_base_eur": 2.20,
                    "mise_base_eur": 1.0,
                }
            )
        payout_rows.append(
            {
                "race_id": rid,
                "bet_type": "E_SIMPLE_GAGNANT",
                "rank_label": "WIN",
                "combinaison": [11],
                "payout_per_base_eur": 40.0,
                "mise_base_eur": 1.0,
            }
        )

    engine.calibrate_on_t2(races_t2, pd.DataFrame(payout_rows), budget_eur=10.0)
    cov = engine.t2_calibration_summary["coverage_rate"]
    roi = engine.t2_calibration_summary["overall_roi"]
    assert SELECTIVITY_BOUNDS[0] <= cov <= SELECTIVITY_BOUNDS[1]
    assert roi > 0.0
    assert "E_SIMPLE_PLACE" not in engine.disabled_bet_types
    assert "E_SIMPLE_GAGNANT" in engine.disabled_bet_types
    # Verify per_bet_type summary reflects final post-offset realized bets, not stale Step 1 counts
    assert engine.t2_calibration_summary["global_margin_offset"] > 0.0
    sp_post = engine.t2_calibration_summary["per_bet_type"]["E_SIMPLE_PLACE"]
    assert sp_post["n_bets"] == engine.t2_calibration_summary["n_races_bet"]
    assert sp_post["roi"] == pytest.approx(roi, rel=1e-9)
    assert sp_post["standalone_n_bets"] > sp_post["n_bets"]


def test_settle_ticket_deux_sur_quatre_four_horse_pmu_row_and_dead_heat():
    # Official PMU.fr E_DEUX_SUR_QUATRE reports a single 4-horse combinaison row [1st, 2nd, 3rd, 4th]
    payouts_4h = pd.DataFrame(
        [
            {
                "race_id": "R1",
                "bet_type": "E_DEUX_SUR_QUATRE",
                "rank_label": "WIN",
                "combinaison": [1, 2, 3, 4],
                "payout_per_base_eur": 9.5,
                "mise_base_eur": 3.0,
            }
        ]
    )

    # 2-horse unitaire scaled to 9€ (3 base units of 3€) -> 3 * 9.5 = 28.5€
    cand_unit = BetCandidate(
        bet_type="E_DEUX_SUR_QUATRE",
        bases=[1, 4],
        associes=[],
        flexi=1.0,
        ticket_cost=9.0,
        p_hit=0.45,
        expected_payout=10.0,
        expected_roi=0.11,
        risk_adjusted_score=0.2,
        status="RECOMMENDED",
        reason="test",
    )
    assert settle_ticket(cand_unit, payouts_4h) == pytest.approx(28.5)

    # 3-horse combiné (3 pairs * 3€ = 9€, 1 unit) with all 3 horses in Top-4 -> 3 * 9.5 = 28.5€
    cand_comb3 = BetCandidate(
        bet_type="E_DEUX_SUR_QUATRE",
        bases=[1, 2, 3],
        associes=[],
        flexi=1.0,
        ticket_cost=9.0,
        p_hit=0.65,
        expected_payout=11.0,
        expected_roi=0.22,
        risk_adjusted_score=0.3,
        status="RECOMMENDED",
        reason="test",
    )
    assert settle_ticket(cand_comb3, payouts_4h) == pytest.approx(28.5)

    # 3-horse combiné with only 2 horses in Top-4 -> 1 winning pair -> 9.5€
    payouts_partial = pd.DataFrame(
        [
            {
                "race_id": "R1",
                "bet_type": "E_DEUX_SUR_QUATRE",
                "rank_label": "WIN",
                "combinaison": [1, 2, 7, 8],
                "payout_per_base_eur": 9.5,
                "mise_base_eur": 3.0,
            }
        ]
    )
    assert settle_ticket(cand_comb3, payouts_partial) == pytest.approx(9.5)

    # Dead-heat duplicate 4-horse rows must not double-count overlapping pairs
    payouts_dh = pd.DataFrame(
        [
            {
                "race_id": "R1",
                "bet_type": "E_DEUX_SUR_QUATRE",
                "rank_label": "WIN",
                "combinaison": [1, 2, 3, 4],
                "payout_per_base_eur": 9.5,
                "mise_base_eur": 3.0,
            },
            {
                "race_id": "R1",
                "bet_type": "E_DEUX_SUR_QUATRE",
                "rank_label": "WIN",
                "combinaison": [1, 2, 3, 5],
                "payout_per_base_eur": 9.5,
                "mise_base_eur": 3.0,
            },
        ]
    )
    assert settle_ticket(cand_comb3, payouts_dh) == pytest.approx(28.5)


def test_calibrate_on_t2_post_arbitration_roi_enforcement_and_summary_sync():
    """Post-arbitration pruning disables any family whose realized T2 ROI <= 0% and syncs summary."""
    est = OnlinePayoutEstimator.default_fallback("ATTELE")
    engine = BetDecisionEngine("ATTELE", est)

    races_t2: list[dict] = []
    payout_rows: list[dict] = []

    # 18 races:
    # - Races 0..11 (12 runners): E_COUPLE_PLACE on [1, 2] has higher risk-adjusted score than
    #   E_SIMPLE_GAGNANT on [1], so E_COUPLE_PLACE wins arbitration. Runner #1 wins & [1, 2] places
    #   on 10/12 races -> BOTH E_COUPLE_PLACE and E_SIMPLE_GAGNANT pass Step 1 standalone!
    # - Races 12..17 (6 runners): E_COUPLE_PLACE is ineligible (< 8 runners), while E_SIMPLE_GAGNANT
    #   on [1] has even higher p_hit (0.45 > 0.40) and EV (+116% > +80%) so Step 1 cannot filter them
    #   out. Runner #1 NEVER wins on races 12..17 -> post-arbitration realized ROI for E_SIMPLE_GAGNANT
    #   is -100%, so Step 2 pruning MUST disable E_SIMPLE_GAGNANT!
    for idx in range(18):
        rid = f"2026-10-{(idx % 28) + 1:02d}_R1_C{(idx % 6) + 1}"
        if idx < 12:
            probs = [0.40, 0.30, 0.08, 0.05, 0.04, 0.03, 0.025, 0.02, 0.02, 0.015, 0.01, 0.01]
            odds = [4.5, 4.5, 10.0, 14.0, 18.0, 22.0, 28.0, 32.0, 36.0, 42.0, 50.0, 60.0]
            nb = 12
        else:
            probs = [0.45, 0.20, 0.15, 0.10, 0.06, 0.04]
            odds = [4.8, 5.0, 7.0, 10.0, 16.0, 25.0]
            nb = 6

        runners = pd.DataFrame(
            [
                {"num_pmu": i + 1, "p_active": p, "cote_active": o}
                for i, (p, o) in enumerate(zip(probs, odds))
            ]
        )
        sim = RaceSimulator(dict(zip(runners["num_pmu"], runners["p_active"])), n_draws=3000, seed=300 + idx)
        races_t2.append(
            {
                "race_meta": {
                    "race_id": rid,
                    "nb_partants": nb,
                    "is_quinte": False,
                    "is_pick5": False,
                    "mode": "PREPARATION",
                },
                "runners_df": runners,
                "simulator": sim,
            }
        )

        if idx < 10:
            payout_rows.append(
                {"race_id": rid, "bet_type": "E_SIMPLE_GAGNANT", "rank_label": "WIN", "combinaison": [1], "payout_per_base_eur": 4.5, "mise_base_eur": 1.0}
            )
            payout_rows.append(
                {"race_id": rid, "bet_type": "E_COUPLE_PLACE", "rank_label": "WIN", "combinaison": [1, 2], "payout_per_base_eur": 4.5, "mise_base_eur": 1.0}
            )
        else:
            winner_num = 12 if nb == 12 else 6
            payout_rows.append(
                {"race_id": rid, "bet_type": "E_SIMPLE_GAGNANT", "rank_label": "WIN", "combinaison": [winner_num], "payout_per_base_eur": 30.0, "mise_base_eur": 1.0}
            )
            if nb == 12:
                payout_rows.append(
                    {"race_id": rid, "bet_type": "E_COUPLE_PLACE", "rank_label": "WIN", "combinaison": [11, 12], "payout_per_base_eur": 40.0, "mise_base_eur": 1.0}
                )

    engine.calibrate_on_t2(races_t2, pd.DataFrame(payout_rows), budget_eur=10.0)
    summary = engine.t2_calibration_summary
    per_bt = summary["per_bet_type"]

    # E_SIMPLE_GAGNANT passed Step 1 standalone, then must be pruned post-arbitration
    assert per_bt["E_SIMPLE_GAGNANT"]["standalone_roi"] > 0.0
    assert per_bt["E_SIMPLE_GAGNANT"]["standalone_n_bets"] > 0
    assert "E_SIMPLE_GAGNANT" in engine.disabled_bet_types
    assert per_bt["E_SIMPLE_GAGNANT"]["enabled"] is False
    assert per_bt["E_SIMPLE_GAGNANT"]["n_bets"] == 0

    # E_COUPLE_PLACE remains enabled and profitable
    assert "E_COUPLE_PLACE" not in engine.disabled_bet_types
    assert per_bt["E_COUPLE_PLACE"]["enabled"] is True
    assert per_bt["E_COUPLE_PLACE"]["roi"] > 0.0

    # Every active family that fired must have strictly positive realized ROI and meet hit-rate guardrail
    for bt, metrics in per_bt.items():
        if metrics["enabled"] and metrics["n_bets"] > 0:
            assert metrics["roi"] > 0.0
            assert metrics["hit_rate"] >= HIT_RATE_GUARDRAILS[bt]
        if not metrics["enabled"]:
            assert metrics["n_bets"] == 0
            assert metrics["roi"] == 0.0

    # Realized post-arbitration per-family counts must sum exactly to n_races_bet
    total_per_bt_bets = sum(m["n_bets"] for m in per_bt.values())
    assert total_per_bt_bets == summary["n_races_bet"]
    assert summary["n_races_bet"] > 0
    assert summary["overall_roi"] > 0.0


def test_negative_ev_fallback_trace_prefers_near_breakeven_favorite_over_high_variance_longshot():
    """Rejected trace must surface the closest-to-breakeven candidate, not a high-variance longshot."""
    est = OnlinePayoutEstimator.default_fallback("PLAT")
    engine = BetDecisionEngine("PLAT", est)
    engine.ev_margins = {bt: 0.05 for bt in BASE_STAKES}
    engine.disabled_bet_types = {"E_SIMPLE_PLACE", "E_COUPLE_GAGNANT"}

    # All runners have negative EV on E_SIMPLE_GAGNANT:
    # Runner #1: p=0.40, odds=2.20 -> expected_roi = -0.12 (low variance -> more negative Sharpe)
    # Runner #6: p=0.01, odds=50.0 -> expected_roi = -0.50 (huge variance -> Sharpe closer to 0)
    probs = [0.40, 0.25, 0.18, 0.10, 0.06, 0.01]
    odds = [2.20, 3.00, 4.00, 7.00, 10.0, 50.0]
    runners = pd.DataFrame(
        [
            {"num_pmu": i + 1, "p_active": p, "cote_active": o}
            for i, (p, o) in enumerate(zip(probs, odds))
        ]
    )
    sim = RaceSimulator(dict(zip(runners["num_pmu"], runners["p_active"])), n_draws=20_000, seed=42)
    race_meta = {
        "race_id": "R_NEG_EV",
        "nb_partants": 6,
        "is_quinte": False,
        "is_pick5": False,
        "mode": "PREPARATION",
    }

    cands, rec = engine.evaluate_race(race_meta, runners, sim, budget_eur=10.0)
    assert rec.bet_type == "NO_BET"
    sg_cand = next(c for c in cands if c.bet_type == "E_SIMPLE_GAGNANT")
    assert sg_cand.status == "REJECTED"
    assert sg_cand.bases == [1]
    assert sg_cand.expected_roi > -0.20


def test_payout_estimator_aligns_combo_size_and_ticket_tiers_with_longshot_associe():
    """Adding a longshot associé to a Quinté+ champ réduit must not inflate tier payouts beyond constituent sub-combos."""
    rng = np.random.default_rng(19)
    races_rows = []
    parts_rows = []
    payouts_rows = []

    for r_idx in range(35):
        rid = f"2026-07-{(r_idx % 28) + 1:02d}_R1_C{(r_idx % 5) + 1}"
        nb = 16
        races_rows.append(
            {
                "race_id": rid,
                "discipline": "ATTELE",
                "nb_partants_declares": nb,
                "is_quinte": True,
                "is_pick5": False,
            }
        )
        odds_list = rng.uniform(2.5, 45.0, size=nb)
        for num in range(1, nb + 1):
            parts_rows.append(
                {
                    "race_id": rid,
                    "discipline": "ATTELE",
                    "nb_partants_effectifs": nb,
                    "num_pmu": num,
                    "cote_matin": float(odds_list[num - 1]),
                    "cote_live": float(odds_list[num - 1]),
                    "ordre_arrivee": num,
                }
            )

        top3 = np.array([odds_list[0], odds_list[1], odds_list[2]], dtype=float)
        b3_pay = 1.5 * (float(np.exp(np.mean(np.log(top3)))) ** 0.45) * (float(np.max(top3)) ** 0.55)
        payouts_rows.append(
            {
                "race_id": rid,
                "bet_type": "E_QUINTE_PLUS",
                "rank_label": "BONUS_3",
                "combinaison": [1, 2, 3],
                "payout_per_base_eur": b3_pay,
                "mise_base_eur": 2.0,
            }
        )
        top4 = np.array(odds_list[:4], dtype=float)
        b4_pay = 3.0 * (float(np.exp(np.mean(np.log(top4)))) ** 0.50) * (float(np.max(top4)) ** 0.40)
        payouts_rows.append(
            {
                "race_id": rid,
                "bet_type": "E_QUINTE_PLUS",
                "rank_label": "BONUS_4SUR5",
                "combinaison": [1, 2, 3, 4],
                "payout_per_base_eur": b4_pay,
                "mise_base_eur": 2.0,
            }
        )
        top5 = np.array(odds_list[:5], dtype=float)
        des_pay = 20.0 * (float(np.exp(np.mean(np.log(top5)))) ** 0.80) * (float(np.max(top5)) ** 0.40)
        payouts_rows.append(
            {
                "race_id": rid,
                "bet_type": "E_QUINTE_PLUS",
                "rank_label": "DESORDRE",
                "combinaison": [1, 2, 3, 4, 5],
                "payout_per_base_eur": des_pay,
                "mise_base_eur": 2.0,
            }
        )

    est = OnlinePayoutEstimator("ATTELE", alpha=0.05, min_samples=15).fit(
        pd.DataFrame(races_rows),
        pd.DataFrame(parts_rows),
        pd.DataFrame(payouts_rows),
    )
    assert ("E_QUINTE_PLUS", "BONUS_3") in est.fitted_tiers

    # Compare aligned Bonus 3 estimate against the unaligned 6-horse vector prediction
    bases_odds = [3.0, 4.0, 5.0]
    associes_odds = [6.0, 8.0, 200.0]
    all_odds = bases_odds + associes_odds

    # Unaligned feature vector across all 6 horses would apply max_odds=200 to 100% of the prediction
    b3_params = est._models[("E_QUINTE_PLUS", "BONUS_3")]
    unaligned_feat = _extract_feature_vector(all_odds, 16)
    unaligned_log = b3_params["intercept"] + float(np.dot(b3_params["coef"], unaligned_feat))
    unaligned_pay = float(np.exp(np.clip(unaligned_log, b3_params["log_min"], b3_params["log_max"])))

    subcombo_preds = [
        est.estimate_payout("E_QUINTE_PLUS", list(c), 16, rank_label="BONUS_3")
        for c in itertools.combinations(all_odds, 3)
    ]
    aligned_b3 = est.estimate_payout("E_QUINTE_PLUS", all_odds, 16, rank_label="BONUS_3")
    assert aligned_b3 == pytest.approx(float(np.mean(subcombo_preds)), rel=1e-9)
    assert aligned_b3 == pytest.approx(
        est.estimate_payout("E_QUINTE_PLUS", list(reversed(all_odds)), 16, rank_label="BONUS_3"),
        rel=1e-9,
    )
    assert aligned_b3 < max(subcombo_preds)
    assert aligned_b3 < unaligned_pay

    # Ticket-aware tier helper excludes impossible 3-associe combo [6.0, 8.0, 200.0] for 3B+3A
    ticket_b3 = est.estimate_ticket_tier_payout(
        "E_QUINTE_PLUS", "BONUS_3", bases_odds, associes_odds, 16
    )
    assert ticket_b3 < aligned_b3
    assert ticket_b3 < unaligned_pay

    # Wide 2B+6A (> 35 subsets for BONUS_3/BONUS_4SUR5): adding 200.0 as 6th associe does not inflate at all
    wide_bases = [2.5, 3.0]
    wide_assoc_base = [4.0, 5.0, 6.0, 8.0, 10.0, 12.0]
    wide_assoc_longshot = [4.0, 5.0, 6.0, 8.0, 10.0, 200.0]
    assert est.estimate_ticket_tier_payout(
        "E_QUINTE_PLUS", "BONUS_3", wide_bases, wide_assoc_longshot, 16
    ) == pytest.approx(
        est.estimate_payout("E_QUINTE_PLUS", [2.5, 3.0, 4.0], 16, rank_label="BONUS_3"),
        rel=1e-9,
    )
    assert est.estimate_ticket_tier_payout(
        "E_QUINTE_PLUS", "BONUS_4SUR5", wide_bases, wide_assoc_longshot, 16
    ) == pytest.approx(
        est.estimate_payout("E_QUINTE_PLUS", [2.5, 3.0, 4.0, 5.0], 16, rank_label="BONUS_4SUR5"),
        rel=1e-9,
    )
    assert est.estimate_ticket_tier_payout(
        "E_QUINTE_PLUS", "BONUS_3", wide_bases, wide_assoc_base, 16
    ) == pytest.approx(
        est.estimate_ticket_tier_payout(
            "E_QUINTE_PLUS", "BONUS_3", wide_bases, wide_assoc_longshot, 16
        ),
        rel=1e-9,
    )

    # BetDecisionEngine._score_ticket and core.tools.simulate_ticket stay 100% consistent
    probs = [0.22, 0.17, 0.14, 0.11, 0.09, 0.08, 0.06, 0.04, 0.03, 0.025, 0.02, 0.015]
    odds = [3.2, 4.5, 6.0, 8.5, 11.0, 14.0, 18.0, 25.0, 35.0, 45.0, 60.0, 180.0]
    runners_df = pd.DataFrame(
        [{"num_pmu": i + 1, "p_active": p, "cote_active": o} for i, (p, o) in enumerate(zip(probs, odds))]
    )
    odds_map = dict(zip(runners_df["num_pmu"], runners_df["cote_active"]))
    sim = RaceSimulator(dict(zip(runners_df["num_pmu"], runners_df["p_active"])), n_draws=5000, seed=42)
    engine = BetDecisionEngine("ATTELE", est)
    scored = engine._score_ticket(
        "E_QUINTE_PLUS",
        bases=[1, 2],
        associes=[3, 4, 5, 12],
        flexi=0.5,
        ticket_cost=4.0,
        odds_map=odds_map,
        simulator=sim,
        nb_partants=12,
    )
    report = RaceReport(
        race_meta=RaceMeta(
            race_id="2026-11-29_R1_C4",
            date="2026-11-29",
            reunion=1,
            course=4,
            hippodrome="VINCENNES",
            discipline="ATTELE",
            distance=2700,
            nb_partants=12,
            is_quinte=True,
            is_pick5=False,
            mode="PRE_DEPART",
            timestamp_utc="2026-11-29T12:00:00Z",
            readability_score=0.5,
            entropy_norm=0.5,
        ),
        runners=[
            RunnerReport(
                num_pmu=i + 1,
                nom=f"Q{i + 1}",
                driver_jockey="D",
                entraineur="E",
                p_fondamentale=p,
                p_predepart=p,
                p_marche=p,
                cote_matin=o,
                cote_live=o,
                variation_cote=0.0,
                edge=0.0,
                ev_sg=-0.1,
                p_place=min(0.95, p * 2.5),
                p_top4=min(0.98, p * 3.0),
                top_positive_factors=[],
                top_negative_factors=[],
                alerts=[],
            )
            for i, (p, o) in enumerate(zip(probs, odds))
        ],
        bet_candidates=[],
        recommendation=Recommendation(
            bet_type="NO_BET",
            selection_label="Passer",
            ticket_cost=0.0,
            p_hit=0.0,
            expected_roi=0.0,
            summary="",
        ),
    )
    tool_sim = simulate_ticket(
        report,
        "E_QUINTE_PLUS",
        bases=[1, 2],
        associes=[3, 4, 5, 12],
        flexi=0.5,
        stern_lambda=0.85,
        payout_estimator=est,
        n_draws=5000,
    )
    assert scored.expected_payout == pytest.approx(tool_sim.expected_payout, abs=1e-4)
    assert scored.expected_roi == pytest.approx(tool_sim.expected_roi, abs=1e-4)


def test_three_tier_recommendation_opportunite_pleasure_and_a_eviter():
    from core.betting.decision import ALL_BET_TYPES

    # 1) OPPORTUNITE: clear value edge on runner 1 (p=0.45 at odds 4.0 -> +80% EV)
    probs_opp = {1: 0.45, 2: 0.15, 3: 0.10, 4: 0.08, 5: 0.07, 6: 0.06, 7: 0.05, 8: 0.04}
    odds_opp = {1: 4.0, 2: 5.0, 3: 8.0, 4: 10.0, 5: 12.0, 6: 15.0, 7: 18.0, 8: 25.0}
    runners_opp = pd.DataFrame(
        [
            {"num_pmu": k, "p_active": probs_opp[k], "cote_active": odds_opp[k]}
            for k in probs_opp
        ]
    )
    sim_opp = RaceSimulator(probs_opp, stern_lambda=0.80, n_draws=4000, seed=11)
    est = OnlinePayoutEstimator.default_fallback("ATTELE")
    eng_opp = BetDecisionEngine(
        "ATTELE",
        est,
        ev_margins={bt: 0.05 for bt in ALL_BET_TYPES},
        min_p_hit={bt: 0.10 for bt in ALL_BET_TYPES},
        disabled_bet_types={"E_QUINTE_PLUS", "SUPER_PICK_5"},
    )
    meta_opp = {"race_id": "R_OPP", "nb_partants": 8, "is_quinte": False, "is_pick5": False}
    cands_opp, rec_opp = eng_opp.evaluate_race(meta_opp, runners_opp, sim_opp, budget_eur=10.0)
    assert rec_opp.tier == "OPPORTUNITE"
    assert rec_opp.bet_type != "NO_BET"
    assert rec_opp.pleasure_ticket is None
    assert rec_opp.estimated_win_payout > 0.0
    assert any(c.status == "RECOMMENDED" and c.estimated_win_payout > 0.0 for c in cands_opp)

    # 2) TICKET_PLAISIR: readable race (strong favorite -> readability >= 0.12),
    # strict ROI blocked (all families disabled on T2 or high ev_margin),
    # but a non-event bet satisfies guardrail & expected_roi >= -0.20.
    probs_pl = {1: 0.42, 2: 0.24, 3: 0.12, 4: 0.07, 5: 0.05, 6: 0.04, 7: 0.03, 8: 0.03}
    # Slightly below-fair odds (~12% takeout, so ROI ~ -12% >= -20%)
    odds_pl = {k: max(1.3, round(0.88 / p, 2)) for k, p in probs_pl.items()}
    runners_pl = pd.DataFrame(
        [{"num_pmu": k, "p_active": probs_pl[k], "cote_active": odds_pl[k]} for k in probs_pl]
    )
    sim_pl = RaceSimulator(probs_pl, stern_lambda=0.80, n_draws=4000, seed=12)
    eng_pl = BetDecisionEngine(
        "ATTELE",
        est,
        ev_margins={bt: 0.50 for bt in ALL_BET_TYPES},
        min_p_hit={bt: 0.10 for bt in ALL_BET_TYPES},
        disabled_bet_types=set(ALL_BET_TYPES),
    )
    meta_pl = {"race_id": "R_PL", "nb_partants": 8, "is_quinte": False, "is_pick5": False}
    _, rec_pl = eng_pl.evaluate_race(meta_pl, runners_pl, sim_pl, budget_eur=10.0)
    assert rec_pl.tier == "TICKET_PLAISIR"
    assert rec_pl.bet_type == "NO_BET"  # Strict backtest ROI isolation preserved!
    assert rec_pl.pleasure_ticket is not None
    pt = rec_pl.pleasure_ticket
    assert pt.bet_type in {
        "E_COUPLE_PLACE",
        "E_DEUX_SUR_QUATRE",
        "E_SIMPLE_PLACE",
        "E_COUPLE_GAGNANT",
        "E_SIMPLE_GAGNANT",
    }
    assert pt.ticket_cost <= 5.0 + 1e-6
    assert pt.expected_roi >= -0.20
    assert pt.p_hit > 0.0
    assert pt.estimated_win_payout == pytest.approx(pt.expected_payout / pt.p_hit, rel=1e-3)

    # 3) A_EVITER: completely flat unreadable race (readability_score == 0.0 < 0.12)
    probs_flat = {i: 1.0 / 10.0 for i in range(1, 11)}
    odds_flat = {i: 8.5 for i in range(1, 11)}
    runners_flat = pd.DataFrame(
        [{"num_pmu": k, "p_active": probs_flat[k], "cote_active": odds_flat[k]} for k in probs_flat]
    )
    sim_flat = RaceSimulator(probs_flat, stern_lambda=0.85, n_draws=3000, seed=13)
    meta_flat = {"race_id": "R_FLAT", "nb_partants": 10, "is_quinte": False, "is_pick5": False}
    _, rec_flat = eng_pl.evaluate_race(meta_flat, runners_flat, sim_flat, budget_eur=10.0)
    assert rec_flat.tier == "A_EVITER"
    assert rec_flat.bet_type == "NO_BET"
    assert rec_flat.pleasure_ticket is None
    assert rec_flat.event_tickets == []


def test_event_tickets_always_populated_for_quinte_and_pick5_even_when_a_eviter_or_disabled():
    from core.betting.decision import ALL_BET_TYPES

    # 12-runner completely flat race -> readability 0.0 -> A_EVITER, all families disabled on T2
    probs = {i: 1.0 / 12.0 for i in range(1, 13)}
    odds = {i: 10.0 for i in range(1, 13)}
    runners = pd.DataFrame(
        [{"num_pmu": k, "p_active": probs[k], "cote_active": odds[k]} for k in probs]
    )
    sim = RaceSimulator(probs, stern_lambda=0.85, n_draws=3000, seed=19)
    est = OnlinePayoutEstimator.default_fallback("ATTELE")
    engine = BetDecisionEngine(
        "ATTELE",
        est,
        disabled_bet_types=set(ALL_BET_TYPES),
    )
    meta = {
        "race_id": "R_EVENT_FLAT",
        "nb_partants": 12,
        "is_quinte": True,
        "is_pick5": True,
    }
    cands, rec = engine.evaluate_race(meta, runners, sim, budget_eur=10.0)
    assert rec.tier == "A_EVITER"
    assert rec.bet_type == "NO_BET"
    assert {t.bet_type for t in rec.event_tickets} == {"E_QUINTE_PLUS", "SUPER_PICK_5"}
    for t in rec.event_tickets:
        assert 0.0 < t.ticket_cost <= 10.0 + 1e-6
        assert len(t.bases) >= 1
        assert t.p_hit > 0.0
        assert t.estimated_win_payout > 0.0
    # Existing DISABLED_ON_T2 trace contract remains intact
    q_cand = next(c for c in cands if c.bet_type == "E_QUINTE_PLUS")
    assert q_cand.status == "DISABLED_ON_T2"
    assert q_cand.bases == []



