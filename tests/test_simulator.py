"""Tests for Stern-Adjusted Plackett-Luce Monte-Carlo Multi-Bet Simulator."""

from __future__ import annotations

from itertools import combinations
import time

import numpy as np
import pandas as pd
import pytest

from core.models.simulator import (
    RaceSimulator,
    _exact_stern_place_probs,
    fit_stern_lambda,
)


def test_small_field_uses_top2_for_place_rule():
    probs = {i: p for i, p in enumerate([0.35, 0.25, 0.15, 0.10, 0.08, 0.07], start=1)}
    sim = RaceSimulator(probs, stern_lambda=0.85, n_draws=20_000, seed=0)
    pos = sim.runner_position_probs()
    # Sum of Top-2 probabilities across all runners must equal 2.0
    assert np.isclose(sum(v["p_place"] for v in pos.values()), 2.0, atol=0.02)
    assert all(np.isclose(v["p_place"], v["p_top2"], atol=1e-6) for v in pos.values())


def test_standard_field_uses_top3_and_quinte_bonus_hierarchy_is_consistent():
    raw = np.array(
        [0.24, 0.18, 0.14, 0.10, 0.08, 0.06, 0.05, 0.04, 0.03, 0.03, 0.02, 0.02, 0.01]
    )
    probs = {i + 1: float(p) for i, p in enumerate(raw)}
    t0 = time.perf_counter()
    sim = RaceSimulator(probs, stern_lambda=0.85, n_draws=20_000, seed=7)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    assert elapsed_ms < 200  # Fast enough for interactive UI + backtest

    pos = sim.runner_position_probs()
    assert np.isclose(sum(v["p_place"] for v in pos.values()), 3.0, atol=0.03)

    q = sim.ticket_probs("E_QUINTE_PLUS", bases=[1, 2], associes=[3, 4, 5, 6])
    assert 0.0 <= q["ordre"] <= q["desordre"] <= 1.0
    assert q["any_hit"] >= q["desordre"]
    assert q["any_hit"] >= q["bonus_4sur5"]
    assert q["any_hit"] >= q["bonus_3"]
    # Every draw falls into at most one mutually exclusive payout tier (Ordre > Désordre > B4s5 > B3)
    assert np.isclose(
        q["ordre"] + q["desordre"] + q["bonus_4sur5"] + q["bonus_3"],
        q["any_hit"],
        atol=1e-6,
    )


def _brute_force_quinte_eval(
    draws_ids: np.ndarray, bases: list[int], associes: list[int]
) -> tuple[dict[str, float], dict[str, float]]:
    """Reference brute-force evaluator enumerating every 5-horse ordered combo."""
    if len(associes) == 0 and len(bases) > 5:
        combos = list(combinations(bases, 5))
    elif len(bases) == 0:
        combos = list(combinations(associes, 5))
    else:
        r = 5 - len(bases)
        combos = [tuple(bases) + comb for comb in combinations(associes, r)]

    n_draws = len(draws_ids)
    tier_hit = {"ordre": 0, "desordre": 0, "bonus_4sur5": 0, "bonus_3": 0}
    tier_cnt = {"ordre": 0, "desordre": 0, "bonus_4sur5": 0, "bonus_3": 0}

    for row in draws_ids:
        top5_tuple = tuple(int(x) for x in row[:5])
        top5_set = set(top5_tuple)
        top3_set = set(top5_tuple[:3])
        c_ord = c_des = c_b4 = c_b3 = 0
        for combo in combos:
            c_set = set(combo)
            if combo == top5_tuple:
                c_ord += 1
            elif c_set == top5_set:
                c_des += 1
            elif len(c_set & top5_set) == 4:
                c_b4 += 1
            elif top3_set.issubset(c_set):
                c_b3 += 1

        tier_cnt["ordre"] += c_ord
        tier_cnt["desordre"] += c_des
        tier_cnt["bonus_4sur5"] += c_b4
        tier_cnt["bonus_3"] += c_b3

        if c_ord > 0:
            tier_hit["ordre"] += 1
        elif c_des > 0:
            tier_hit["desordre"] += 1
        elif c_b4 > 0:
            tier_hit["bonus_4sur5"] += 1
        elif c_b3 > 0:
            tier_hit["bonus_3"] += 1

    probs = {k: v / n_draws for k, v in tier_hit.items()}
    probs["any_hit"] = sum(probs.values())
    expected = {k: v / n_draws for k, v in tier_cnt.items()}
    return probs, expected


@pytest.mark.parametrize(
    "bases,associes",
    [
        ([1, 2, 3, 4, 5], []),  # Unitaire
        ([1, 2, 3, 4], [5, 6, 7]),  # Champ reduit k=4
        ([1, 2, 3], [4, 5, 6, 7]),  # Champ reduit k=3
        ([1, 2], [3, 4, 5, 6]),  # Champ reduit k=2
        ([1], [2, 3, 4, 5, 6]),  # Champ reduit k=1
        ([1, 2, 3, 4, 5, 6], []),  # Combine 6 via bases
        ([], [1, 2, 3, 4, 5, 6, 7]),  # Combine 7 via associes
    ],
)
def test_quinte_vectorized_matches_brute_force_enumeration(bases, associes):
    raw = np.array([0.22, 0.17, 0.14, 0.11, 0.09, 0.07, 0.06, 0.05, 0.04, 0.03, 0.02])
    probs = {i + 1: float(p) for i, p in enumerate(raw)}
    sim = RaceSimulator(probs, stern_lambda=0.85, n_draws=600, seed=123)

    draws_ids = np.asarray(sim.runner_ids)[sim._draws]
    ref_probs, ref_exp = _brute_force_quinte_eval(draws_ids, bases, associes)

    got_probs = sim.ticket_probs("E_QUINTE_PLUS", bases=bases, associes=associes)
    got_exp = sim.expected_winning_combos("E_QUINTE_PLUS", bases=bases, associes=associes)

    assert set(got_probs.keys()) == {"ordre", "desordre", "bonus_4sur5", "bonus_3", "any_hit"}
    assert set(got_exp.keys()) == {"ordre", "desordre", "bonus_4sur5", "bonus_3"}

    for k, v in ref_probs.items():
        assert np.isclose(got_probs[k], v, atol=1e-12), f"ticket_probs[{k}] mismatch"
    for k, v in ref_exp.items():
        assert np.isclose(got_exp[k], v, atol=1e-12), f"expected[{k}] mismatch"


def test_couple_and_2sur4_probs_expected_combos_and_eligibility():
    raw_12 = np.array([0.22, 0.16, 0.13, 0.10, 0.09, 0.07, 0.06, 0.05, 0.04, 0.03, 0.03, 0.02])
    probs_12 = {i + 1: float(p) for i, p in enumerate(raw_12)}
    sim12 = RaceSimulator(probs_12, stern_lambda=0.85, n_draws=10_000, seed=11)

    # Single pair Couplé Gagnant
    cg_single_p = sim12.ticket_probs("E_COUPLE_GAGNANT", [1, 2])
    cg_single_e = sim12.expected_winning_combos("E_COUPLE_GAGNANT", [1, 2])
    assert cg_single_p["hit"] == cg_single_p["any_hit"]
    assert np.isclose(cg_single_e["hit"], cg_single_p["hit"], atol=1e-12)
    assert 0.0 < cg_single_p["hit"] < 0.5

    # 3-horse combiné Couplé Placé can win 3 pairs when all 3 finish Top-3!
    cp_comb_p = sim12.ticket_probs("E_COUPLE_PLACE", [1, 2, 3])
    cp_comb_e = sim12.expected_winning_combos("E_COUPLE_PLACE", [1, 2, 3])
    assert cp_comb_e["hit"] > cp_comb_p["hit"]  # Multiple pairs win in same draw

    # Champ réduit Couplé Placé: 1 base + 3 associés
    cp_cr_p = sim12.ticket_probs("E_COUPLE_PLACE", bases=[1], associes=[2, 3, 4])
    cp_cr_e = sim12.expected_winning_combos("E_COUPLE_PLACE", bases=[1], associes=[2, 3, 4])
    assert cp_cr_e["hit"] > cp_cr_p["hit"]

    # 4-horse combiné 2sur4 can win up to 6 pairs in Top-4
    d4_comb_p = sim12.ticket_probs("E_DEUX_SUR_QUATRE", bases=[], associes=[1, 2, 3, 4])
    d4_comb_e = sim12.expected_winning_combos("E_DEUX_SUR_QUATRE", bases=[], associes=[1, 2, 3, 4])
    assert d4_comb_e["hit"] > d4_comb_p["hit"]
    assert d4_comb_p["hit"] > cp_comb_p["hit"]

    # Eligibility rules:
    # 7 runners -> E_COUPLE_PLACE ineligible (0.0), E_DEUX_SUR_QUATRE ineligible (0.0), E_COUPLE_GAGNANT eligible
    probs_7 = {i: 1.0 / 7.0 for i in range(1, 8)}
    sim7 = RaceSimulator(probs_7, stern_lambda=0.85, n_draws=5_000, seed=3)
    assert sim7.ticket_probs("E_COUPLE_PLACE", [1, 2]) == {"hit": 0.0, "any_hit": 0.0}
    assert sim7.expected_winning_combos("E_COUPLE_PLACE", [1, 2]) == {"hit": 0.0}
    assert sim7.ticket_probs("E_DEUX_SUR_QUATRE", [1, 2]) == {"hit": 0.0, "any_hit": 0.0}
    assert sim7.expected_winning_combos("E_DEUX_SUR_QUATRE", [1, 2]) == {"hit": 0.0}
    assert sim7.ticket_probs("E_COUPLE_GAGNANT", [1, 2])["hit"] > 0.0

    # 9 runners -> E_COUPLE_PLACE eligible, E_DEUX_SUR_QUATRE ineligible (needs >= 10)
    probs_9 = {i: 1.0 / 9.0 for i in range(1, 10)}
    sim9 = RaceSimulator(probs_9, stern_lambda=0.85, n_draws=5_000, seed=4)
    assert sim9.ticket_probs("E_COUPLE_PLACE", [1, 2])["hit"] > 0.0
    assert sim9.ticket_probs("E_DEUX_SUR_QUATRE", [1, 2]) == {"hit": 0.0, "any_hit": 0.0}
    assert sim9.expected_winning_combos("E_DEUX_SUR_QUATRE", [1, 2]) == {"hit": 0.0}


def test_super_pick5_and_simple_bets():
    raw = np.array([0.22, 0.16, 0.13, 0.10, 0.09, 0.07, 0.06, 0.05, 0.04, 0.04, 0.02, 0.02])
    probs = {i + 1: float(p) for i, p in enumerate(raw)}
    sim = RaceSimulator(probs, stern_lambda=0.85, n_draws=10_000, seed=19)
    pos = sim.runner_position_probs()

    # E_SIMPLE_GAGNANT & E_SIMPLE_PLACE single runner match runner_position_probs exactly
    sg = sim.ticket_probs("E_SIMPLE_GAGNANT", [1])
    sp = sim.ticket_probs("E_SIMPLE_PLACE", [1])
    assert np.isclose(sg["hit"], pos[1]["p_win"], atol=1e-12)
    assert np.isclose(sp["hit"], pos[1]["p_place"], atol=1e-12)

    # Multi-horse E_SIMPLE_PLACE expected combos == sum of individual p_place
    sp2_e = sim.expected_winning_combos("E_SIMPLE_PLACE", [1, 2])
    sp2_p = sim.ticket_probs("E_SIMPLE_PLACE", [1, 2])
    assert np.isclose(sp2_e["hit"], pos[1]["p_place"] + pos[2]["p_place"], atol=1e-12)
    assert sp2_e["hit"] > sp2_p["hit"]

    # SUPER_PICK_5 champ réduit equals Quinté+ ordre + desordre!
    p5_p = sim.ticket_probs("SUPER_PICK_5", bases=[1, 2], associes=[3, 4, 5, 6])
    p5_e = sim.expected_winning_combos("SUPER_PICK_5", bases=[1, 2], associes=[3, 4, 5, 6])
    q_p = sim.ticket_probs("E_QUINTE_PLUS", bases=[1, 2], associes=[3, 4, 5, 6])
    assert np.isclose(p5_p["hit"], q_p["ordre"] + q_p["desordre"], atol=1e-12)
    assert np.isclose(p5_e["hit"], p5_p["hit"], atol=1e-12)

    # SUPER_PICK_5 and E_QUINTE_PLUS ineligible when n_runners < 10
    probs_9 = {i: 1.0 / 9.0 for i in range(1, 10)}
    sim9 = RaceSimulator(probs_9, stern_lambda=0.85, n_draws=2_000, seed=5)
    assert sim9.ticket_probs("SUPER_PICK_5", [1, 2, 3, 4, 5]) == {"hit": 0.0, "any_hit": 0.0}
    assert sim9.expected_winning_combos("SUPER_PICK_5", [1, 2, 3, 4, 5]) == {"hit": 0.0}
    expected_zero_quinte_probs = {
        "ordre": 0.0,
        "desordre": 0.0,
        "bonus_4sur5": 0.0,
        "bonus_3": 0.0,
        "any_hit": 0.0,
    }
    expected_zero_quinte_combos = {
        "ordre": 0.0,
        "desordre": 0.0,
        "bonus_4sur5": 0.0,
        "bonus_3": 0.0,
    }
    assert sim9.ticket_probs("E_QUINTE_PLUS", [1, 2, 3, 4, 5]) == expected_zero_quinte_probs
    assert sim9.expected_winning_combos("E_QUINTE_PLUS", [1, 2, 3, 4, 5]) == expected_zero_quinte_combos
    assert (
        sim9.ticket_probs("E_QUINTE_PLUS", bases=[1, 2], associes=[3, 4, 5, 6])
        == expected_zero_quinte_probs
    )
    assert (
        sim9.expected_winning_combos("E_QUINTE_PLUS", bases=[1, 2], associes=[3, 4, 5, 6])
        == expected_zero_quinte_combos
    )


def test_non_contiguous_num_pmu_and_reproducibility():
    probs_a = {
        14: 0.08,
        2: 0.28,
        7: 0.20,
        11: 0.14,
        5: 0.11,
        18: 0.06,
        16: 0.04,
        20: 0.03,
        9: 0.03,
        3: 0.03,
    }
    probs_b = dict(sorted(probs_a.items()))

    sim_a = RaceSimulator(probs_a, stern_lambda=0.85, n_draws=5_000, seed=42)
    sim_b = RaceSimulator(probs_b, stern_lambda=0.85, n_draws=5_000, seed=42)

    pos_a = sim_a.runner_position_probs()
    pos_b = sim_b.runner_position_probs()
    assert set(pos_a.keys()) == set(probs_a.keys())
    for k in probs_a:
        assert pos_a[k] == pos_b[k]

    qa = sim_a.ticket_probs("E_QUINTE_PLUS", bases=[2, 7], associes=[5, 11, 14, 18])
    qb = sim_b.ticket_probs("E_QUINTE_PLUS", bases=[2, 7], associes=[5, 11, 14, 18])
    assert qa == qb
    assert qa["any_hit"] > 0.0


def test_analytical_stern_place_probs_match_monte_carlo():
    # Small field (Top-2)
    p_small = np.array([0.36, 0.24, 0.16, 0.11, 0.08, 0.05])
    exact_small = _exact_stern_place_probs(p_small, stern_lambda=0.80)
    assert np.isclose(exact_small.sum(), 2.0, atol=1e-12)
    sim_small = RaceSimulator(
        {i + 1: float(p) for i, p in enumerate(p_small)},
        stern_lambda=0.80,
        n_draws=80_000,
        seed=101,
    )
    mc_small = np.array([sim_small.runner_position_probs()[i + 1]["p_place"] for i in range(6)])
    assert np.allclose(exact_small, mc_small, atol=0.01)

    # Standard field (Top-3)
    p_std = np.array([0.28, 0.19, 0.13, 0.10, 0.08, 0.06, 0.05, 0.04, 0.03, 0.02, 0.02])
    exact_std = _exact_stern_place_probs(p_std, stern_lambda=0.78)
    assert np.isclose(exact_std.sum(), 3.0, atol=1e-12)
    sim_std = RaceSimulator(
        {i + 1: float(p) for i, p in enumerate(p_std)},
        stern_lambda=0.78,
        n_draws=80_000,
        seed=202,
    )
    mc_std = np.array(
        [sim_std.runner_position_probs()[i + 1]["p_place"] for i in range(len(p_std))]
    )
    assert np.allclose(exact_std, mc_std, atol=0.01)


def test_fit_stern_lambda_recovers_true_attenuation():
    def _simulate_t2(true_lambda: float, n_races: int = 300, seed: int = 0) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        rows = []
        for r in range(n_races):
            n = 12 if r % 4 != 0 else 6
            # Strong dispersion in win probabilities so lambda has clear signal
            logits = rng.normal(0.0, 1.5, size=n)
            p = np.exp(logits - logits.max())
            p /= p.sum()
            sim = RaceSimulator(
                {i + 1: float(p[i]) for i in range(n)},
                stern_lambda=true_lambda,
                n_draws=1,
                seed=int(rng.integers(0, 1_000_000)),
            )
            order = sim._draws[0]
            rank_by_idx = {int(idx): pos + 1 for pos, idx in enumerate(order)}
            for i in range(n):
                rows.append(
                    {
                        "race_id": f"T2_R{r}",
                        "num_pmu": i + 1,
                        "p_fondamentale": float(p[i]),
                        "ordre_arrivee": rank_by_idx.get(i, 9),
                    }
                )
        return pd.DataFrame(rows)

    df_low = _simulate_t2(true_lambda=0.60, n_races=400, seed=10)
    df_high = _simulate_t2(true_lambda=0.98, n_races=400, seed=20)

    lam_low = fit_stern_lambda(df_low, prob_col="p_fondamentale")
    lam_high = fit_stern_lambda(df_high, prob_col="p_fondamentale")

    assert 0.5 <= lam_low <= 0.72
    assert 0.85 <= lam_high <= 1.0
    assert lam_low < lam_high - 0.15

    # Empty / invalid DataFrame returns sensible default 0.85
    empty_df = pd.DataFrame(columns=["race_id", "num_pmu", "p_fondamentale", "ordre_arrivee"])
    assert fit_stern_lambda(empty_df) == 0.85


def test_validation_errors_and_performance_16_runners():
    raw_16 = np.linspace(16, 1, 16)
    raw_16 = raw_16 / raw_16.sum()
    probs_16 = {i + 1: float(p) for i, p in enumerate(raw_16)}

    t0 = time.perf_counter()
    sim16 = RaceSimulator(probs_16, stern_lambda=0.85, n_draws=20_000, seed=42)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    assert elapsed_ms < 200

    with pytest.raises(ValueError, match="Unknown runner"):
        sim16.ticket_probs("E_SIMPLE_GAGNANT", [99])

    with pytest.raises(ValueError, match="overlap"):
        sim16.ticket_probs("E_QUINTE_PLUS", bases=[1, 2], associes=[2, 3, 4, 5])

    with pytest.raises(ValueError, match="Unsupported bet_type"):
        sim16.ticket_probs("INVALID_BET", [1, 2])

    with pytest.raises(ValueError, match="win_probs"):
        RaceSimulator({})

    with pytest.raises(ValueError, match="stern_lambda"):
        RaceSimulator(probs_16, stern_lambda=0.0)


def test_zero_prob_runners_never_win_or_duplicate_in_draws():
    probs = {1: 0.6, 2: 0.4, 3: 0.0, 4: 0.0, 5: 0.0, 6: 0.0}
    sim = RaceSimulator(probs, stern_lambda=0.85, n_draws=2_000, seed=9)
    # Every draw must contain 5 distinct runners
    for row in sim._draws:
        assert len(set(row.tolist())) == 5
    pos = sim.runner_position_probs()
    assert pos[3]["p_win"] == 0.0
    assert np.isclose(pos[1]["p_win"] + pos[2]["p_win"], 1.0, atol=1e-12)
    assert np.isclose(pos[1]["p_top2"], 1.0, atol=1e-12)
    assert np.isclose(pos[2]["p_top2"], 1.0, atol=1e-12)


@pytest.mark.parametrize(
    "bet_type,cutoff,bases,associes",
    [
        ("E_COUPLE_GAGNANT", 2, [1, 2], []),
        ("E_COUPLE_GAGNANT", 2, [1], [2, 3, 4]),
        ("E_COUPLE_GAGNANT", 2, [1, 2, 3, 4], []),
        ("E_COUPLE_PLACE", 3, [1, 2, 3], []),
        ("E_COUPLE_PLACE", 3, [1], [2, 3, 4, 5]),
        ("E_DEUX_SUR_QUATRE", 4, [1, 2, 3, 4], []),
        ("E_DEUX_SUR_QUATRE", 4, [1], [2, 3, 4, 5]),
    ],
)
def test_pair_bets_match_brute_force_enumeration(bet_type, cutoff, bases, associes):
    raw = np.array([0.20, 0.16, 0.13, 0.11, 0.09, 0.08, 0.07, 0.06, 0.05, 0.03, 0.02])
    probs = {i + 1: float(p) for i, p in enumerate(raw)}
    sim = RaceSimulator(probs, stern_lambda=0.85, n_draws=600, seed=77)
    draws_ids = np.asarray(sim.runner_ids)[sim._draws]

    if len(associes) == 0:
        pairs = list(combinations(bases, 2))
    elif len(bases) == 0:
        pairs = list(combinations(associes, 2))
    else:
        pairs = [(bases[0], a) for a in associes]

    hits = 0
    total_wins = 0
    for row in draws_ids:
        top_set = set(int(x) for x in row[:cutoff])
        w = sum(1 for a, b in pairs if a in top_set and b in top_set)
        if w > 0:
            hits += 1
        total_wins += w

    ref_hit = hits / len(draws_ids)
    ref_exp = total_wins / len(draws_ids)

    got_p = sim.ticket_probs(bet_type, bases=bases, associes=associes)
    got_e = sim.expected_winning_combos(bet_type, bases=bases, associes=associes)
    assert np.isclose(got_p["hit"], ref_hit, atol=1e-12)
    assert np.isclose(got_p["any_hit"], ref_hit, atol=1e-12)
    assert np.isclose(got_e["hit"], ref_exp, atol=1e-12)


def test_evaluate_ticket_returns_eliminates_covariance_bias_and_matches_exact_draws():
    # Favorite (1), medium (2), longshot (10) in a 10-runner field
    probs = {1: 0.35, 2: 0.22, 3: 0.12, 4: 0.08, 5: 0.06, 6: 0.05, 7: 0.04, 8: 0.03, 9: 0.03, 10: 0.02}
    sim = RaceSimulator(probs, stern_lambda=0.75, n_draws=10_000, seed=31)

    pair_payouts = {
        (1, 2): 3.0,
        (1, 10): 14.0,
        (2, 10): 35.0,
    }

    def payout_fn(combo_ids: tuple[int, ...], _rank_label: str) -> float:
        return pair_payouts[tuple(sorted(combo_ids))]

    mean_ret, var_ret, t_probs = sim.evaluate_ticket_returns(
        "E_COUPLE_PLACE", bases=[1, 2, 10], associes=[], combo_payout_fn=payout_fn
    )

    # Exact linearity of expectation: E[sum_p I_p * Y_p] == sum_p P(p) * Y_p
    exact_sum = (
        sim.ticket_probs("E_COUPLE_PLACE", [1, 2])["hit"] * 3.0
        + sim.ticket_probs("E_COUPLE_PLACE", [1, 10])["hit"] * 14.0
        + sim.ticket_probs("E_COUPLE_PLACE", [2, 10])["hit"] * 35.0
    )
    assert np.isclose(mean_ret, exact_sum, atol=1e-12)
    assert var_ret > 0.0
    assert np.isclose(
        t_probs["any_hit"],
        sim.ticket_probs("E_COUPLE_PLACE", [1, 2, 10])["any_hit"],
        atol=1e-12,
    )

    # Naive unweighted-mean formula severely overestimates EV due to negative P/payout covariance
    naive_ev = sim.expected_winning_combos("E_COUPLE_PLACE", [1, 2, 10])["hit"] * np.mean(
        list(pair_payouts.values())
    )
    assert mean_ret < naive_ev * 0.70

    # Also verify exact draw-level Quinté+ returns match tier probabilities
    q_mean, q_var, q_probs = sim.evaluate_ticket_returns(
        "E_QUINTE_PLUS",
        bases=[1, 2, 3],
        associes=[4, 5, 6],
        combo_payout_fn=lambda _c, rl: {
            "ORDRE": 5000.0,
            "DESORDRE": 200.0,
            "BONUS_4SUR5": 20.0,
            "BONUS_3": 8.0,
        }[rl],
    )
    ref_q = sim.ticket_probs("E_QUINTE_PLUS", bases=[1, 2, 3], associes=[4, 5, 6])
    assert q_mean > 0.0 and q_var >= 0.0
    for k, v in ref_q.items():
        assert np.isclose(q_probs[k], v, atol=1e-12)

