"""ROI-gated PMU.fr online bet decision engine, combinatorics, and T2 selectivity calibration."""

from __future__ import annotations

import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from core.betting.payout_estimator import (
    OnlinePayoutEstimator,
    _canonical_bet_type,
    _canonical_rank_label,
    _parse_combo_ids,
)
from core.config import (
    BASE_STAKES,
    DEFAULT_BUDGET_EUR,
    FLEXI_OPTIONS,
    HIT_RATE_GUARDRAILS,
    SELECTIVITY_BOUNDS,
)
from core.models.simulator import RaceSimulator
from core.schemas import BetCandidate, Recommendation, SuggestedTicket

ALL_BET_TYPES: tuple[str, ...] = (
    "E_SIMPLE_GAGNANT",
    "E_SIMPLE_PLACE",
    "E_COUPLE_GAGNANT",
    "E_COUPLE_PLACE",
    "E_DEUX_SUR_QUATRE",
    "E_QUINTE_PLUS",
    "SUPER_PICK_5",
)

_QUINTE_TIERS: tuple[tuple[str, str], ...] = (
    ("ordre", "ORDRE"),
    ("desordre", "DESORDRE"),
    ("bonus_4sur5", "BONUS_4SUR5"),
    ("bonus_3", "BONUS_3"),
)

_CHAMP_REDUIT_5H_SHAPES: tuple[tuple[int, int], ...] = (
    (3, 3),
    (3, 4),
    (2, 4),
    (2, 5),
    (2, 6),
    (1, 5),
    (1, 6),
)

_DEFAULT_EV_MARGIN: float = 0.05
_VARIANCE_FLOOR: float = 1e-6
_PLEASURE_MIN_READABILITY: float = 0.12
_PLEASURE_MIN_ROI: float = -0.20
_PLEASURE_BET_TYPES: tuple[str, ...] = (
    "E_COUPLE_PLACE",
    "E_DEUX_SUR_QUATRE",
    "E_SIMPLE_PLACE",
    "E_COUPLE_GAGNANT",
    "E_SIMPLE_GAGNANT",
)
_EVENT_BET_TYPES: tuple[str, ...] = ("E_QUINTE_PLUS", "SUPER_PICK_5")


def count_ticket_combos(bet_type: str, n_bases: int, n_associes: int) -> int:
    """Return exact number of base combinations for a PMU online ticket structure."""
    bt = _canonical_bet_type(bet_type)
    if bt not in BASE_STAKES:
        raise ValueError(f"Unsupported bet_type: {bet_type!r}")
    if n_bases < 0 or n_associes < 0:
        raise ValueError(
            f"n_bases ({n_bases}) and n_associes ({n_associes}) must be non-negative"
        )

    if bt in ("E_SIMPLE_GAGNANT", "E_SIMPLE_PLACE"):
        total = n_bases + n_associes
        if total < 1:
            raise ValueError(f"{bt} requires at least 1 runner")
        return total

    if bt in ("E_COUPLE_GAGNANT", "E_COUPLE_PLACE", "E_DEUX_SUR_QUATRE"):
        if n_associes == 0:
            if n_bases < 2:
                raise ValueError(f"{bt} requires at least 2 runners, got {n_bases}")
            return math.comb(n_bases, 2)
        if n_bases == 0:
            if n_associes < 2:
                raise ValueError(f"{bt} requires at least 2 runners, got {n_associes}")
            return math.comb(n_associes, 2)
        if n_bases == 1 and n_associes >= 1:
            return math.comb(n_associes, 2 - n_bases)
        raise ValueError(
            f"Invalid 2-horse ticket structure for {bt}: {n_bases} base(s), {n_associes} associe(s)"
        )

    # 5-horse bets: E_QUINTE_PLUS, SUPER_PICK_5
    if n_associes == 0:
        if n_bases < 5:
            raise ValueError(f"{bt} unitaire/combiné requires >= 5 runners, got {n_bases}")
        return math.comb(n_bases, 5)
    if n_bases == 0:
        if n_associes < 5:
            raise ValueError(f"{bt} combiné requires >= 5 runners, got {n_associes}")
        return math.comb(n_associes, 5)
    if 1 <= n_bases <= 4 and n_associes >= 5 - n_bases:
        slots_needed = 5 - n_bases
        return math.comb(n_associes, slots_needed)
    raise ValueError(
        f"Invalid 5-horse ticket structure for {bt}: {n_bases} base(s), {n_associes} associe(s)"
    )


def build_champ_reduit_cost(
    bet_type: str, n_bases: int, n_associes: int, flexi: float = 1.0
) -> float:
    """Compute exact PMU.fr ticket cost in EUR for a ticket (unitaire, combiné, or champ réduit)."""
    bt = _canonical_bet_type(bet_type)
    if bt not in BASE_STAKES:
        raise ValueError(f"Unsupported bet_type: {bet_type!r}")
    flexi_val = float(flexi)
    if not np.isfinite(flexi_val) or flexi_val <= 0.0:
        raise ValueError(f"flexi must be finite and > 0, got {flexi}")
    n_combos = count_ticket_combos(bt, int(n_bases), int(n_associes))
    return round(float(BASE_STAKES[bt]) * float(n_combos) * flexi_val, 4)


def _normalize_5horse_lists(
    bases: list[int], associes: list[int]
) -> tuple[list[int], list[int]]:
    if not associes and len(bases) > 5:
        return [], list(bases)
    if not bases and len(associes) >= 5:
        return [], list(associes)
    if len(bases) == 5 and not associes:
        return list(bases), []
    return list(bases), list(associes)


def settle_ticket(candidate: BetCandidate, race_payouts: pd.DataFrame) -> float:
    """Settle a single BetCandidate against official PMU ``rapports-definitifs`` for one race.

    Returns realized gross return in EUR (0.0 if losing or missing official payouts).
    """
    bt = _canonical_bet_type(candidate.bet_type)
    if bt not in BASE_STAKES or candidate.ticket_cost <= 0.0:
        return 0.0
    if race_payouts is None or race_payouts.empty:
        return 0.0

    base_ticket_cost = build_champ_reduit_cost(
        bt, len(candidate.bases), len(candidate.associes), candidate.flexi
    )
    if base_ticket_cost <= 0.0:
        return 0.0
    n_units = float(candidate.ticket_cost) / base_ticket_cost
    flexi = float(candidate.flexi)

    # Filter rows matching this bet type
    matching_rows: list[tuple[str, list[int], float]] = []
    for row in race_payouts.itertuples(index=False):
        row_bt = _canonical_bet_type(getattr(row, "bet_type", ""))
        if row_bt != bt:
            continue
        pay_raw = getattr(row, "payout_per_base_eur", None)
        if pay_raw is None or not np.isfinite(pay_raw) or float(pay_raw) <= 0.0:
            continue
        rl = _canonical_rank_label(getattr(row, "rank_label", "WIN"))
        combo = _parse_combo_ids(getattr(row, "combinaison", None))
        matching_rows.append((rl, combo, float(pay_raw)))

    if not matching_rows:
        return 0.0

    if bt in ("E_SIMPLE_GAGNANT", "E_SIMPLE_PLACE"):
        ticket_runners = set(candidate.bases) | set(candidate.associes)
        total = 0.0
        for _, combo, pay in matching_rows:
            if len(combo) == 1 and combo[0] in ticket_runners:
                total += n_units * flexi * pay
        return float(total)

    if bt in ("E_COUPLE_GAGNANT", "E_COUPLE_PLACE", "E_DEUX_SUR_QUATRE"):
        if not candidate.associes:
            ticket_pairs = {frozenset(p) for p in itertools.combinations(candidate.bases, 2)}
        elif not candidate.bases:
            ticket_pairs = {frozenset(p) for p in itertools.combinations(candidate.associes, 2)}
        else:
            ticket_pairs = {
                frozenset((b, a)) for b in candidate.bases for a in candidate.associes
            }
        total = 0.0
        if bt == "E_DEUX_SUR_QUATRE":
            paid_pairs: set[frozenset[int]] = set()
            for _, combo, pay in matching_rows:
                cset = frozenset(combo)
                if len(cset) == 2:
                    if cset in ticket_pairs and cset not in paid_pairs:
                        paid_pairs.add(cset)
                        total += n_units * flexi * pay
                elif len(cset) >= 3:
                    for pair in ticket_pairs:
                        if pair not in paid_pairs and pair.issubset(cset):
                            paid_pairs.add(pair)
                            total += n_units * flexi * pay
        else:
            for _, combo, pay in matching_rows:
                cset = frozenset(combo)
                if len(cset) == 2 and cset in ticket_pairs:
                    total += n_units * flexi * pay
        return float(total)

    if bt == "SUPER_PICK_5":
        eff_b, eff_a = _normalize_5horse_lists(candidate.bases, candidate.associes)
        r = 5 - len(eff_b)
        b_set = frozenset(eff_b)
        ticket_sets = {b_set | frozenset(c) for c in itertools.combinations(eff_a, r)}
        total = 0.0
        for _, combo, pay in matching_rows:
            cset = frozenset(combo)
            if len(cset) == 5 and cset in ticket_sets:
                total += n_units * flexi * pay
        return float(total)

    if bt == "E_QUINTE_PLUS":
        ordre_rows: list[tuple[list[int], float]] = []
        desordre_rows: list[tuple[frozenset[int], float]] = []
        bonus4_rows: list[tuple[frozenset[int], float]] = []
        bonus3_rows: list[tuple[frozenset[int], float]] = []

        fallback_order: list[int] = []
        for rl, combo, pay in matching_rows:
            if rl == "ORDRE" and len(combo) >= 5:
                if not fallback_order:
                    fallback_order = combo[:5]
                ordre_rows.append((combo[:5], pay))
            elif rl == "DESORDRE" and len(combo) >= 5:
                if not fallback_order:
                    fallback_order = combo[:5]
                desordre_rows.append((frozenset(combo[:5]), pay))

        for rl, combo, pay in matching_rows:
            if rl == "BONUS_4SUR5":
                if len(combo) >= 5:
                    if not fallback_order:
                        fallback_order = combo[:5]
                    bonus4_rows.append((frozenset(combo[:5]), pay))
                elif len(combo) == 4:
                    bonus4_rows.append((frozenset(combo), pay))
                elif len(fallback_order) >= 5:
                    bonus4_rows.append((frozenset(fallback_order[:5]), pay))
            elif rl == "BONUS_3":
                if len(combo) >= 3:
                    bonus3_rows.append((frozenset(combo[:3]), pay))
                elif len(fallback_order) >= 3:
                    bonus3_rows.append((frozenset(fallback_order[:3]), pay))

        if not (ordre_rows or desordre_rows or bonus4_rows or bonus3_rows):
            return 0.0

        known_top5_sets: list[frozenset[int]] = []
        for c_ord, _ in ordre_rows:
            fs = frozenset(c_ord)
            if fs not in known_top5_sets:
                known_top5_sets.append(fs)
        for fs, _ in desordre_rows:
            if fs not in known_top5_sets:
                known_top5_sets.append(fs)
        for fs, _ in bonus4_rows:
            if len(fs) == 5 and fs not in known_top5_sets:
                known_top5_sets.append(fs)

        eff_b, eff_a = _normalize_5horse_lists(candidate.bases, candidate.associes)
        r = 5 - len(eff_b)
        total = 0.0
        for tail in itertools.combinations(eff_a, r):
            combo_tuple = list(eff_b) + list(tail)
            t_set = frozenset(combo_tuple)

            ord_pay = sum(pay for c_ord, pay in ordre_rows if combo_tuple == c_ord)
            if ord_pay > 0.0:
                total += n_units * flexi * ord_pay
                continue

            des_pay = sum(pay for fs, pay in desordre_rows if t_set == fs)
            if des_pay > 0.0:
                total += n_units * flexi * des_pay
                continue

            b4_pay = sum(
                pay
                for fs, pay in bonus4_rows
                if (len(fs) == 5 and len(t_set & fs) == 4)
                or (len(fs) == 4 and fs.issubset(t_set))
            )
            if b4_pay > 0.0:
                total += n_units * flexi * b4_pay
                continue

            in_higher_top5 = any(len(t_set & top5) >= 4 for top5 in known_top5_sets)
            if not in_higher_top5:
                b3_pay = sum(
                    pay
                    for top3, pay in bonus3_rows
                    if len(top3) == 3 and top3.issubset(t_set)
                )
                if b3_pay > 0.0:
                    total += n_units * flexi * b3_pay

        return float(total)

    return 0.0


@dataclass(frozen=True)
class _EvaluatedTicket:
    bet_type: str
    bases: list[int]
    associes: list[int]
    flexi: float
    ticket_cost: float
    p_hit: float
    p_hit_breakdown: dict[str, float]
    estimated_win_payout: float
    expected_payout: float
    expected_roi: float
    variance_per_euro: float
    risk_adjusted_score: float


def _compute_readability_from_probs(probs: list[float]) -> float:
    n = len(probs)
    if n <= 1:
        return 1.0
    arr = np.asarray(probs, dtype=np.float64)
    total = float(np.sum(arr))
    if not np.isfinite(total) or total <= 0.0:
        return 0.0
    p = np.clip(arr / total, 1e-12, 1.0)
    h = float(-np.sum(p * np.log(p)))
    h_norm = float(np.clip(h / math.log(float(n)), 0.0, 1.0))
    return float(1.0 - h_norm)


def _format_ticket_selection_label(
    bet_type: str, bases: list[int], associes: list[int], flexi: float
) -> str:
    if bet_type in ("E_SIMPLE_GAGNANT", "E_SIMPLE_PLACE"):
        nums = "-".join(str(x) for x in (bases or associes))
        return f"N°{nums}"
    if bet_type in ("E_COUPLE_GAGNANT", "E_COUPLE_PLACE", "E_DEUX_SUR_QUATRE"):
        if associes:
            b_str = "-".join(str(x) for x in bases)
            a_str = "-".join(str(x) for x in associes)
            return f"Base {b_str} / Associés {a_str}"
        nums = " - ".join(str(x) for x in bases)
        if len(bases) > 2:
            return f"{nums} (Combiné {len(bases)} ch.)"
        return nums
    flexi_pct = int(round(flexi * 100))
    flexi_str = f"Flexi {flexi_pct}%" if flexi_pct < 100 else "Mise pleine"
    if associes:
        b_str = "-".join(str(x) for x in bases)
        a_str = "-".join(str(x) for x in associes)
        return f"Bases {b_str} / Associés {a_str} ({flexi_str})"
    nums = "-".join(str(x) for x in bases)
    return f"{nums} ({flexi_str})"


def _format_selection_label(cand: BetCandidate) -> str:
    return _format_ticket_selection_label(
        cand.bet_type, cand.bases, cand.associes, cand.flexi
    )


def _extract_runner_maps(
    runners_df: pd.DataFrame, simulator: RaceSimulator
) -> tuple[dict[int, float], dict[int, float]]:
    """Return ``(p_active_by_num, odds_by_num)`` for runners present in the race."""
    p_map: dict[int, float] = {}
    odds_map: dict[int, float] = {}

    if runners_df is None or runners_df.empty:
        return p_map, odds_map

    cols = set(runners_df.columns)
    for row in runners_df.itertuples(index=False):
        num_raw = getattr(row, "num_pmu", None)
        if num_raw is None or not np.isfinite(num_raw):
            continue
        num = int(num_raw)

        # Active model probability
        p_val: float | None = None
        for col in ("p_active", "p_predepart", "p_fondamentale"):
            if col in cols:
                raw_p = getattr(row, col, None)
                if raw_p is not None and np.isfinite(raw_p) and float(raw_p) >= 0.0:
                    p_val = float(raw_p)
                    break
        if p_val is None:
            p_val = float(simulator.win_probs.get(num, 0.0))
        p_map[num] = p_val

        # Active usable odds (> 1.0)
        o_val: float | None = None
        for col in ("cote_active", "cote_live", "cote_matin"):
            if col in cols:
                raw_o = getattr(row, col, None)
                if raw_o is not None and np.isfinite(raw_o) and float(raw_o) > 1.0:
                    o_val = float(raw_o)
                    break
        if o_val is not None:
            odds_map[num] = o_val

    return p_map, odds_map


class BetDecisionEngine:
    """ROI-gated online bet selection, Flexi sizing, and T2 selectivity engine."""

    def __init__(
        self,
        discipline: str,
        payout_estimator: OnlinePayoutEstimator,
        ev_margins: dict[str, float] | None = None,
        min_p_hit: dict[str, float] | None = None,
        disabled_bet_types: set[str] | None = None,
    ) -> None:
        self.discipline: str = str(discipline).strip().upper()
        self.payout_estimator: OnlinePayoutEstimator = payout_estimator
        self.ev_margins: dict[str, float] = (
            {str(k): float(v) for k, v in ev_margins.items()}
            if ev_margins is not None
            else {bt: _DEFAULT_EV_MARGIN for bt in ALL_BET_TYPES}
        )
        self.min_p_hit: dict[str, float] = (
            {str(k): float(v) for k, v in min_p_hit.items()}
            if min_p_hit is not None
            else {bt: 0.0 for bt in ALL_BET_TYPES}
        )
        self.disabled_bet_types: set[str] = (
            {_canonical_bet_type(bt) for bt in disabled_bet_types}
            if disabled_bet_types is not None
            else set()
        )
        self.t2_calibration_summary: dict[str, Any] = {}

    @staticmethod
    def _check_eligibility(
        bet_type: str,
        nb_partants: int,
        is_quinte: bool,
        is_pick5: bool,
        budget_eur: float,
    ) -> tuple[bool, str]:
        if budget_eur <= 0.0:
            return False, "Budget insuffisant (<= 0 €)"
        if nb_partants < 2:
            return False, f"Nombre de partants insuffisant ({nb_partants} < 2)"

        min_unit_cost = BASE_STAKES[bet_type] * min(FLEXI_OPTIONS[bet_type])
        if budget_eur < min_unit_cost:
            return (
                False,
                f"Budget {budget_eur:.2f} € inférieur à la mise minimale ({min_unit_cost:.2f} €)",
            )

        if bet_type == "E_COUPLE_PLACE" and nb_partants < 8:
            return False, f"Non éligible PMU : e-Couplé Placé requiert >= 8 partants ({nb_partants})"
        if bet_type == "E_DEUX_SUR_QUATRE" and nb_partants < 10:
            return False, f"Non éligible PMU : e-2sur4 requiert >= 10 partants ({nb_partants})"
        if bet_type == "E_QUINTE_PLUS":
            if not is_quinte:
                return False, "Non éligible PMU : course non support du e-Quinté+"
            if nb_partants < 10:
                return False, f"Non éligible PMU : e-Quinté+ requiert >= 10 partants ({nb_partants})"
        if bet_type == "SUPER_PICK_5":
            if not is_pick5:
                return False, "Non éligible PMU : course non support du Super Pick 5"
            if nb_partants < 10:
                return False, f"Non éligible PMU : Super Pick 5 requiert >= 10 partants ({nb_partants})"

        return True, ""

    def _score_ticket(
        self,
        bet_type: str,
        bases: list[int],
        associes: list[int],
        flexi: float,
        ticket_cost: float,
        odds_map: dict[int, float],
        simulator: RaceSimulator,
        nb_partants: int,
    ) -> _EvaluatedTicket:
        base_ticket_cost = build_champ_reduit_cost(
            bet_type, len(bases), len(associes), flexi
        )
        n_units = float(ticket_cost) / base_ticket_cost if base_ticket_cost > 0.0 else 1.0

        payout_cache: dict[tuple[tuple[int, ...], str], float] = {}

        def _combo_payout(combo_ids: tuple[int, ...], rank_label: str) -> float:
            key = (combo_ids, rank_label)
            cached = payout_cache.get(key)
            if cached is not None:
                return cached
            sel_odds = [odds_map[rid] for rid in combo_ids if rid in odds_map]
            val = self.payout_estimator.estimate_payout(
                bet_type, sel_odds, nb_partants, rank_label=rank_label
            )
            payout_cache[key] = val
            return val

        mean_ret_base, var_ret_base, probs = simulator.evaluate_ticket_returns(
            bet_type, bases, associes, _combo_payout
        )
        p_hit = float(probs["any_hit"])
        scale = n_units * flexi
        expected_payout = scale * mean_ret_base
        estimated_win_payout = (
            round(float(expected_payout) / p_hit, 4) if p_hit > 0.0 else 0.0
        )
        variance_per_eur = (
            max(((scale / ticket_cost) ** 2) * var_ret_base, 0.0)
            if ticket_cost > 0.0
            else 0.0
        )

        expected_roi = (expected_payout - ticket_cost) / ticket_cost
        risk_adjusted_score = expected_roi / math.sqrt(max(variance_per_eur, _VARIANCE_FLOOR))

        return _EvaluatedTicket(
            bet_type=bet_type,
            bases=list(bases),
            associes=list(associes),
            flexi=float(flexi),
            ticket_cost=round(float(ticket_cost), 4),
            p_hit=p_hit,
            p_hit_breakdown={k: float(v) for k, v in probs.items()},
            estimated_win_payout=float(estimated_win_payout),
            expected_payout=float(expected_payout),
            expected_roi=float(expected_roi),
            variance_per_euro=float(variance_per_eur),
            risk_adjusted_score=float(risk_adjusted_score),
        )

    def _enumerate_family_tickets(
        self,
        bet_type: str,
        p_map: dict[int, float],
        odds_map: dict[int, float],
        pos_probs: dict[int, dict[str, float]],
        simulator: RaceSimulator,
        nb_partants: int,
        budget_eur: float,
    ) -> list[_EvaluatedTicket]:
        valid_ids = [rid for rid in simulator.runner_ids if rid in odds_map]
        if not valid_ids:
            return []

        tickets: list[_EvaluatedTicket] = []
        base_stake = BASE_STAKES[bet_type]

        if bet_type in ("E_SIMPLE_GAGNANT", "E_SIMPLE_PLACE"):
            n_units = max(1, int(budget_eur // base_stake))
            ticket_cost = round(n_units * base_stake, 4)
            if ticket_cost > budget_eur:
                return []
            for rid in valid_ids:
                tickets.append(
                    self._score_ticket(
                        bet_type,
                        [rid],
                        [],
                        1.0,
                        ticket_cost,
                        odds_map,
                        simulator,
                        nb_partants,
                    )
                )
            return tickets

        if bet_type in ("E_COUPLE_GAGNANT", "E_COUPLE_PLACE", "E_DEUX_SUR_QUATRE"):
            if len(valid_ids) < 2:
                return []
            sort_key_name = (
                "p_win"
                if bet_type == "E_COUPLE_GAGNANT"
                else ("p_place" if bet_type == "E_COUPLE_PLACE" else "p_top4")
            )
            ranked = sorted(
                valid_ids,
                key=lambda rid: (pos_probs.get(rid, {}).get(sort_key_name, 0.0), p_map.get(rid, 0.0)),
                reverse=True,
            )
            pool = ranked[: min(6, len(ranked))]

            # 2-horse unitaires scaled to homogeneous budget
            unit_cost = base_stake
            if unit_cost <= budget_eur:
                n_units = max(1, int(budget_eur // unit_cost))
                scaled_cost = round(n_units * unit_cost, 4)
                for r1, r2 in itertools.combinations(pool, 2):
                    tickets.append(
                        self._score_ticket(
                            bet_type,
                            [r1, r2],
                            [],
                            1.0,
                            scaled_cost,
                            odds_map,
                            simulator,
                            nb_partants,
                        )
                    )

            # 3-horse combiné (3 combos) if affordable within budget
            if len(pool) >= 3:
                comb3_base = base_stake * 3.0
                if comb3_base <= budget_eur:
                    n_units = max(1, int(budget_eur // comb3_base))
                    scaled_cost = round(n_units * comb3_base, 4)
                    tickets.append(
                        self._score_ticket(
                            bet_type,
                            pool[:3],
                            [],
                            1.0,
                            scaled_cost,
                            odds_map,
                            simulator,
                            nb_partants,
                        )
                    )

            # Champ réduit 1 base + 2 or 3 associés
            for n_assoc in (2, 3):
                if len(pool) >= 1 + n_assoc:
                    cr_base = base_stake * float(n_assoc)
                    if cr_base <= budget_eur:
                        n_units = max(1, int(budget_eur // cr_base))
                        scaled_cost = round(n_units * cr_base, 4)
                        tickets.append(
                            self._score_ticket(
                                bet_type,
                                [pool[0]],
                                pool[1 : 1 + n_assoc],
                                1.0,
                                scaled_cost,
                                odds_map,
                                simulator,
                                nb_partants,
                            )
                        )
            return tickets

        # 5-horse bets: E_QUINTE_PLUS, SUPER_PICK_5
        if len(valid_ids) < 5:
            return []

        ranked = sorted(
            valid_ids,
            key=lambda rid: (p_map.get(rid, 0.0), pos_probs.get(rid, {}).get("p_top5", 0.0)),
            reverse=True,
        )

        # Build candidate (n_bases, n_associes, flexi, cost) tuples within budget_eur
        all_configs: list[tuple[int, int, float, float]] = []
        for n_b, n_a in _CHAMP_REDUIT_5H_SHAPES:
            if n_b + n_a > len(ranked):
                continue
            for fl in FLEXI_OPTIONS[bet_type]:
                cost = build_champ_reduit_cost(bet_type, n_b, n_a, fl)
                if cost <= budget_eur + 1e-9:
                    all_configs.append((n_b, n_a, fl, cost))

        # Prefer target 5–10 € band when budget >= 5 €
        if budget_eur >= 5.0:
            in_band = [cfg for cfg in all_configs if cfg[3] >= 5.0 - 1e-9]
            configs = in_band if in_band else all_configs
        else:
            configs = all_configs

        # Fallback to 5-horse unitaire if no champ réduit fits (e.g. tight budget or exactly 5 valid runners)
        if not configs:
            for fl in FLEXI_OPTIONS[bet_type]:
                cost = build_champ_reduit_cost(bet_type, 5, 0, fl)
                if cost <= budget_eur + 1e-9:
                    configs.append((5, 0, fl, cost))

        for n_b, n_a, fl, cost in configs:
            bases = ranked[:n_b]
            associes = ranked[n_b : n_b + n_a]
            tickets.append(
                self._score_ticket(
                    bet_type,
                    bases,
                    associes,
                    fl,
                    cost,
                    odds_map,
                    simulator,
                    nb_partants,
                )
            )
        return tickets

    @staticmethod
    def _pick_family_candidate(
        bet_type: str,
        tickets: list[_EvaluatedTicket],
        ev_margin: float,
        min_p_hit: float,
    ) -> tuple[_EvaluatedTicket, bool, str]:
        qualifying = [
            t
            for t in tickets
            if t.expected_roi >= ev_margin and t.expected_roi > 0.0 and t.p_hit >= min_p_hit
        ]
        if qualifying:
            best = max(
                qualifying,
                key=lambda t: (t.risk_adjusted_score, t.expected_roi, t.p_hit),
            )
            return best, True, (
                f"EV positive (+{best.expected_roi * 100:.1f} % >= +{ev_margin * 100:.1f} %, "
                f"p_hit {best.p_hit * 100:.1f} %)"
            )

        # Pick best non-qualifying ticket for transparent trace.
        # Only use risk_adjusted_score when expected_roi > 0; for non-positive EV
        # tickets, dividing by sqrt(variance) would improperly favor high-variance longshots.
        hit_ok = [t for t in tickets if t.p_hit >= min_p_hit]
        pool = hit_ok if hit_ok else tickets
        pos_ev_pool = [t for t in pool if t.expected_roi > 0.0]
        if pos_ev_pool:
            best = max(
                pos_ev_pool,
                key=lambda t: (t.risk_adjusted_score, t.expected_roi, t.p_hit),
            )
        else:
            best = max(pool, key=lambda t: (t.expected_roi, t.p_hit))
        if best.p_hit < min_p_hit:
            reason = (
                f"Probabilité de succès insuffisante ({best.p_hit * 100:.1f} % "
                f"< seuil {min_p_hit * 100:.1f} %)"
            )
        else:
            reason = (
                f"EV insuffisante (ROI attendu {best.expected_roi * 100:+.1f} % "
                f"< marge +{ev_margin * 100:.1f} %)"
            )
        return best, False, reason

    @staticmethod
    def _to_suggested_ticket(ticket: _EvaluatedTicket, reason: str) -> SuggestedTicket:
        return SuggestedTicket(
            bet_type=ticket.bet_type,  # type: ignore[arg-type]
            selection_label=_format_ticket_selection_label(
                ticket.bet_type, ticket.bases, ticket.associes, ticket.flexi
            ),
            bases=list(ticket.bases),
            associes=list(ticket.associes),
            flexi=float(ticket.flexi),
            ticket_cost=round(float(ticket.ticket_cost), 4),
            p_hit=float(ticket.p_hit),
            p_hit_breakdown={k: float(v) for k, v in ticket.p_hit_breakdown.items()},
            estimated_win_payout=float(ticket.estimated_win_payout),
            expected_payout=float(ticket.expected_payout),
            expected_roi=float(ticket.expected_roi),
            reason=reason,
        )

    def _select_best_event_tickets(
        self,
        nb_partants: int,
        is_quinte: bool,
        is_pick5: bool,
        p_map: dict[int, float],
        odds_map: dict[int, float],
        pos_probs: dict[int, dict[str, float]],
        simulator: RaceSimulator,
        budget_eur: float,
        strict_winner: BetCandidate | None = None,
    ) -> list[SuggestedTicket]:
        """Always build the best structured Q+ / SP5 ticket on eligible event races."""
        event_tickets: list[SuggestedTicket] = []
        if len(odds_map) < 5:
            return event_tickets

        for bt in _EVENT_BET_TYPES:
            eligible, _ = self._check_eligibility(
                bt, nb_partants, is_quinte, is_pick5, float(budget_eur)
            )
            if not eligible:
                continue

            if strict_winner is not None and strict_winner.bet_type == bt:
                event_tickets.append(
                    SuggestedTicket(
                        bet_type=strict_winner.bet_type,
                        selection_label=_format_selection_label(strict_winner),
                        bases=list(strict_winner.bases),
                        associes=list(strict_winner.associes),
                        flexi=float(strict_winner.flexi),
                        ticket_cost=float(strict_winner.ticket_cost),
                        p_hit=float(strict_winner.p_hit),
                        p_hit_breakdown=dict(strict_winner.p_hit_breakdown),
                        estimated_win_payout=float(strict_winner.estimated_win_payout),
                        expected_payout=float(strict_winner.expected_payout),
                        expected_roi=float(strict_winner.expected_roi),
                        reason="Ticket événement validé en Opportunité ROIste.",
                    )
                )
                continue

            tickets = self._enumerate_family_tickets(
                bt, p_map, odds_map, pos_probs, simulator, nb_partants, float(budget_eur)
            )
            if not tickets:
                continue

            guardrail = float(HIT_RATE_GUARDRAILS[bt])
            guard_ok = [t for t in tickets if t.p_hit >= guardrail]
            if guard_ok:
                best = max(guard_ok, key=lambda t: (t.expected_roi, t.p_hit))
                reason = (
                    f"Meilleure structure dans le budget {budget_eur:.0f} € "
                    f"(proba {best.p_hit * 100:.1f} % >= {guardrail * 100:.0f} %)."
                )
            else:
                best = max(tickets, key=lambda t: (t.p_hit, t.expected_roi))
                reason = (
                    f"Meilleure couverture dans le budget {budget_eur:.0f} € "
                    f"(course ouverte, proba {best.p_hit * 100:.1f} %)."
                )
            event_tickets.append(self._to_suggested_ticket(best, reason))

        return event_tickets

    def _select_pleasure_ticket(
        self,
        readability_score: float,
        nb_partants: int,
        is_quinte: bool,
        is_pick5: bool,
        p_map: dict[int, float],
        odds_map: dict[int, float],
        pos_probs: dict[int, dict[str, float]],
        simulator: RaceSimulator,
        budget_eur: float,
    ) -> SuggestedTicket | None:
        """Select a reduced-stake readable 'Ticket plaisir' when strict ROI says NO_BET."""
        if readability_score < _PLEASURE_MIN_READABILITY or budget_eur <= 0.0:
            return None

        base_pleasure_budget = min(float(budget_eur), max(1.0, float(round(0.5 * budget_eur))))
        qualifying: list[_EvaluatedTicket] = []

        for bt in _PLEASURE_BET_TYPES:
            eff_budget = min(float(budget_eur), max(base_pleasure_budget, float(BASE_STAKES[bt])))
            eligible, _ = self._check_eligibility(
                bt, nb_partants, is_quinte, is_pick5, eff_budget
            )
            if not eligible:
                continue
            min_needed = 1 if bt in ("E_SIMPLE_GAGNANT", "E_SIMPLE_PLACE") else 2
            if len(odds_map) < min_needed:
                continue

            tickets = self._enumerate_family_tickets(
                bt, p_map, odds_map, pos_probs, simulator, nb_partants, eff_budget
            )
            guardrail = float(HIT_RATE_GUARDRAILS[bt])
            for t in tickets:
                if t.p_hit >= guardrail and t.expected_roi >= _PLEASURE_MIN_ROI:
                    qualifying.append(t)

        if not qualifying:
            return None

        best = max(
            qualifying,
            key=lambda t: (t.expected_roi + 0.25 * t.p_hit, t.expected_roi, t.p_hit),
        )
        reason = (
            f"Course lisible (indice {readability_score * 100:.0f} %) — "
            f"meilleur compromis proba/rapport ({best.p_hit * 100:.1f} %, "
            f"ROI attendu {best.expected_roi * 100:+.1f} %, mise réduite conseillée)."
        )
        return self._to_suggested_ticket(best, reason)

    def evaluate_race(
        self,
        race_meta: dict[str, Any],
        runners_df: pd.DataFrame,
        simulator: RaceSimulator,
        budget_eur: float = DEFAULT_BUDGET_EUR,
    ) -> tuple[list[BetCandidate], Recommendation]:
        """Evaluate all 7 online PMU bet families and return full trace + tiered recommendation."""
        nb_partants = int(
            race_meta.get("nb_partants")
            or race_meta.get("nb_partants_effectifs")
            or (len(runners_df) if runners_df is not None else 0)
        )
        is_quinte = bool(race_meta.get("is_quinte", False))
        is_pick5 = bool(race_meta.get("is_pick5", False))

        raw_readability = race_meta.get("readability_score")
        if raw_readability is not None and np.isfinite(raw_readability):
            readability_score = float(raw_readability)
        else:
            readability_score = _compute_readability_from_probs(
                list(simulator.win_probs.values())
            )

        p_map, odds_map = _extract_runner_maps(runners_df, simulator)
        pos_probs = simulator.runner_position_probs() if simulator.n_runners > 0 else {}

        candidates: list[BetCandidate] = []
        qualifying_indices: list[int] = []

        for bt in ALL_BET_TYPES:
            eligible, elig_reason = self._check_eligibility(
                bt, nb_partants, is_quinte, is_pick5, float(budget_eur)
            )
            if not eligible:
                candidates.append(
                    BetCandidate(
                        bet_type=bt,  # type: ignore[arg-type]
                        bases=[],
                        associes=[],
                        flexi=1.0,
                        ticket_cost=0.0,
                        p_hit=0.0,
                        p_hit_breakdown={},
                        estimated_win_payout=0.0,
                        expected_payout=0.0,
                        expected_roi=0.0,
                        risk_adjusted_score=0.0,
                        status="REJECTED",
                        reason=elig_reason,
                    )
                )
                continue

            if bt in self.disabled_bet_types:
                candidates.append(
                    BetCandidate(
                        bet_type=bt,  # type: ignore[arg-type]
                        bases=[],
                        associes=[],
                        flexi=1.0,
                        ticket_cost=0.0,
                        p_hit=0.0,
                        p_hit_breakdown={},
                        estimated_win_payout=0.0,
                        expected_payout=0.0,
                        expected_roi=0.0,
                        risk_adjusted_score=0.0,
                        status="DISABLED_ON_T2",
                        reason="Famille désactivée après calibration T2 (ROI <= 0 % ou garde-fou non atteint)",
                    )
                )
                continue

            min_needed = 1 if bt in ("E_SIMPLE_GAGNANT", "E_SIMPLE_PLACE") else (
                5 if bt in ("E_QUINTE_PLUS", "SUPER_PICK_5") else 2
            )
            if len(odds_map) < min_needed:
                candidates.append(
                    BetCandidate(
                        bet_type=bt,  # type: ignore[arg-type]
                        bases=[],
                        associes=[],
                        flexi=1.0,
                        ticket_cost=0.0,
                        p_hit=0.0,
                        p_hit_breakdown={},
                        estimated_win_payout=0.0,
                        expected_payout=0.0,
                        expected_roi=0.0,
                        risk_adjusted_score=0.0,
                        status="REJECTED",
                        reason="Cotes indisponibles",
                    )
                )
                continue

            tickets = self._enumerate_family_tickets(
                bt, p_map, odds_map, pos_probs, simulator, nb_partants, float(budget_eur)
            )
            if not tickets:
                candidates.append(
                    BetCandidate(
                        bet_type=bt,  # type: ignore[arg-type]
                        bases=[],
                        associes=[],
                        flexi=1.0,
                        ticket_cost=0.0,
                        p_hit=0.0,
                        p_hit_breakdown={},
                        estimated_win_payout=0.0,
                        expected_payout=0.0,
                        expected_roi=0.0,
                        risk_adjusted_score=0.0,
                        status="REJECTED",
                        reason="Aucune combinaison valide dans le budget",
                    )
                )
                continue

            ev_margin = float(self.ev_margins.get(bt, _DEFAULT_EV_MARGIN))
            p_floor = float(self.min_p_hit.get(bt, 0.0))
            best, passed, reason = self._pick_family_candidate(bt, tickets, ev_margin, p_floor)

            idx = len(candidates)
            candidates.append(
                BetCandidate(
                    bet_type=bt,  # type: ignore[arg-type]
                    bases=best.bases,
                    associes=best.associes,
                    flexi=best.flexi,
                    ticket_cost=best.ticket_cost,
                    p_hit=best.p_hit,
                    p_hit_breakdown=best.p_hit_breakdown,
                    estimated_win_payout=best.estimated_win_payout,
                    expected_payout=best.expected_payout,
                    expected_roi=best.expected_roi,
                    risk_adjusted_score=best.risk_adjusted_score,
                    status="RECOMMENDED" if passed else "REJECTED",
                    reason=reason,
                )
            )
            if passed:
                qualifying_indices.append(idx)

        if not qualifying_indices:
            event_tickets = self._select_best_event_tickets(
                nb_partants,
                is_quinte,
                is_pick5,
                p_map,
                odds_map,
                pos_probs,
                simulator,
                float(budget_eur),
                strict_winner=None,
            )
            pleasure_ticket = self._select_pleasure_ticket(
                readability_score,
                nb_partants,
                is_quinte,
                is_pick5,
                p_map,
                odds_map,
                pos_probs,
                simulator,
                float(budget_eur),
            )
            if pleasure_ticket is not None:
                rec = Recommendation(
                    bet_type="NO_BET",
                    selection_label="Aucun pari ROIste strict",
                    ticket_cost=0.0,
                    p_hit=0.0,
                    expected_roi=0.0,
                    summary=(
                        f"Pas d'opportunité ROIste stricte, mais course lisible : "
                        f"ticket plaisir suggéré en {pleasure_ticket.bet_type} "
                        f"({pleasure_ticket.selection_label}, {pleasure_ticket.ticket_cost:.2f} €)."
                    ),
                    tier="TICKET_PLAISIR",
                    estimated_win_payout=0.0,
                    pleasure_ticket=pleasure_ticket,
                    event_tickets=event_tickets,
                )
            else:
                rec = Recommendation(
                    bet_type="NO_BET",
                    selection_label="Aucun pari",
                    ticket_cost=0.0,
                    p_hit=0.0,
                    expected_roi=0.0,
                    summary=(
                        "Course à éviter : aucun pari ne franchit les seuils de rentabilité "
                        "ni les critères de lisibilité."
                    ),
                    tier="A_EVITER",
                    estimated_win_payout=0.0,
                    pleasure_ticket=None,
                    event_tickets=event_tickets,
                )
            return candidates, rec

        # Single-bet arbitration by fractional-Kelly risk-adjusted utility
        winner_idx = max(
            qualifying_indices,
            key=lambda i: (
                candidates[i].risk_adjusted_score,
                candidates[i].expected_roi,
                candidates[i].p_hit,
            ),
        )
        winner = candidates[winner_idx]

        for i in qualifying_indices:
            if i == winner_idx:
                continue
            loser = candidates[i]
            candidates[i] = loser.model_copy(
                update={
                    "status": "REJECTED",
                    "reason": (
                        f"Écarté au profit de {winner.bet_type} "
                        f"(score risque-ajusté {loser.risk_adjusted_score:.3f} "
                        f"< {winner.risk_adjusted_score:.3f})"
                    ),
                }
            )

        event_tickets = self._select_best_event_tickets(
            nb_partants,
            is_quinte,
            is_pick5,
            p_map,
            odds_map,
            pos_probs,
            simulator,
            float(budget_eur),
            strict_winner=winner,
        )
        sel_label = _format_selection_label(winner)
        rec = Recommendation(
            bet_type=winner.bet_type,
            selection_label=sel_label,
            ticket_cost=winner.ticket_cost,
            p_hit=winner.p_hit,
            expected_roi=winner.expected_roi,
            summary=(
                f"{winner.bet_type} ({sel_label}) — mise {winner.ticket_cost:.2f} €, "
                f"p_hit {winner.p_hit * 100:.1f} %, ROI attendu {winner.expected_roi * 100:+.1f} %."
            ),
            tier="OPPORTUNITE",
            estimated_win_payout=float(winner.estimated_win_payout),
            pleasure_ticket=None,
            event_tickets=event_tickets,
        )
        return candidates, rec

    def calibrate_on_t2(
        self,
        races_t2: list[dict[str, Any]],
        real_payouts_t2: pd.DataFrame,
        budget_eur: float = DEFAULT_BUDGET_EUR,
    ) -> BetDecisionEngine:
        """Calibrate per-bet EV margins and hit-rate floors on T2 against real PMU payouts.

        Any bet family unable to achieve ``ROI > 0 %`` AND strategy hit rate
        ``>= HIT_RATE_GUARDRAILS[bet_type]`` on T2 is added to ``self.disabled_bet_types``.
        Then adjusts a global margin offset to guide overall coverage toward
        ``SELECTIVITY_BOUNDS`` while strictly preserving positive T2 ROI.
        """
        n_races = len(races_t2)
        if n_races == 0:
            self.disabled_bet_types = set(ALL_BET_TYPES)
            self.t2_calibration_summary = {
                "n_races_t2": 0,
                "n_races_bet": 0,
                "coverage_rate": 0.0,
                "overall_roi": 0.0,
                "disabled_bet_types": sorted(self.disabled_bet_types),
                "per_bet_type": {},
            }
            return self

        # Index real payouts by race_id once
        payouts_by_race: dict[str, pd.DataFrame] = {}
        if real_payouts_t2 is not None and not real_payouts_t2.empty and "race_id" in real_payouts_t2.columns:
            for rid, sub in real_payouts_t2.groupby("race_id", sort=False):
                payouts_by_race[str(rid)] = sub

        # Precompute candidate tickets and their real T2 returns per (race_idx, bet_type)
        # Structure: precomputed[bt][race_idx] = list[(ticket, real_return_eur)]
        precomputed: dict[str, list[list[tuple[_EvaluatedTicket, float]]]] = {
            bt: [] for bt in ALL_BET_TYPES
        }

        for r_idx, item in enumerate(races_t2):
            race_meta = item.get("race_meta", item)
            runners_df = item.get("runners_df")
            if runners_df is None:
                runners_df = item.get("runners")
            if runners_df is None or runners_df.empty:
                for bt in ALL_BET_TYPES:
                    precomputed[bt].append([])
                continue

            sim: RaceSimulator | None = item.get("simulator")
            if sim is None:
                prob_col = next(
                    (c for c in ("p_active", "p_predepart", "p_fondamentale") if c in runners_df.columns),
                    None,
                )
                if prob_col is None:
                    for bt in ALL_BET_TYPES:
                        precomputed[bt].append([])
                    continue
                wp = {
                    int(r.num_pmu): float(getattr(r, prob_col))
                    for r in runners_df.itertuples(index=False)
                    if np.isfinite(getattr(r, prob_col)) and float(getattr(r, prob_col)) >= 0.0
                }
                if not wp or sum(wp.values()) <= 0.0:
                    for bt in ALL_BET_TYPES:
                        precomputed[bt].append([])
                    continue
                sim = RaceSimulator(wp, n_draws=5000, seed=42 + r_idx)

            rid = str(race_meta.get("race_id", f"race_{r_idx}"))
            nb_partants = int(
                race_meta.get("nb_partants")
                or race_meta.get("nb_partants_effectifs")
                or len(runners_df)
            )
            is_quinte = bool(race_meta.get("is_quinte", False))
            is_pick5 = bool(race_meta.get("is_pick5", False))
            p_map, odds_map = _extract_runner_maps(runners_df, sim)
            pos_probs = sim.runner_position_probs()
            race_pay = payouts_by_race.get(rid, pd.DataFrame())

            for bt in ALL_BET_TYPES:
                eligible, _ = self._check_eligibility(
                    bt, nb_partants, is_quinte, is_pick5, float(budget_eur)
                )
                if not eligible:
                    precomputed[bt].append([])
                    continue
                tickets = self._enumerate_family_tickets(
                    bt, p_map, odds_map, pos_probs, sim, nb_partants, float(budget_eur)
                )
                settled: list[tuple[_EvaluatedTicket, float]] = []
                for t in tickets:
                    cand_stub = BetCandidate(
                        bet_type=bt,  # type: ignore[arg-type]
                        bases=t.bases,
                        associes=t.associes,
                        flexi=t.flexi,
                        ticket_cost=t.ticket_cost,
                        p_hit=t.p_hit,
                        p_hit_breakdown=t.p_hit_breakdown,
                        expected_payout=t.expected_payout,
                        expected_roi=t.expected_roi,
                        risk_adjusted_score=t.risk_adjusted_score,
                        status="RECOMMENDED",
                        reason="",
                    )
                    ret_eur = settle_ticket(cand_stub, race_pay)
                    settled.append((t, ret_eur))
                precomputed[bt].append(settled)

        # Step 1: Per-bet-family grid search
        ev_grid = (0.01, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40)
        p_grid_all = (0.0, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50)

        new_ev_margins: dict[str, float] = {}
        new_min_p: dict[str, float] = {}
        new_disabled: set[str] = set()
        per_bet_summary: dict[str, dict[str, Any]] = {}

        for bt in ALL_BET_TYPES:
            race_lists = precomputed[bt]
            n_eligible = sum(1 for lst in race_lists if lst)
            if n_eligible >= 200:
                min_bets = max(20, min(30, int(0.02 * n_eligible)))
            elif n_eligible >= 3:
                min_bets = max(3, min(10, int(0.05 * n_eligible)))
            else:
                min_bets = max(1, n_eligible)
            guardrail = float(HIT_RATE_GUARDRAILS[bt])
            p_grid = tuple(p for p in p_grid_all if p <= guardrail + 0.15)
            half_split = n_races // 2

            best_cfg: tuple[float, float] | None = None
            best_obj = -math.inf
            best_stats: dict[str, float | int] | None = None

            for ev_m in ev_grid:
                for p_min in p_grid:
                    n_bets = 0
                    staked = 0.0
                    returned = 0.0
                    hits = 0
                    h1_bets = 0
                    h1_staked = 0.0
                    h1_ret = 0.0
                    h2_bets = 0
                    h2_staked = 0.0
                    h2_ret = 0.0

                    for r_idx, lst in enumerate(race_lists):
                        if not lst:
                            continue
                        qual = [
                            pair
                            for pair in lst
                            if pair[0].expected_roi >= ev_m
                            and pair[0].expected_roi > 0.0
                            and pair[0].p_hit >= p_min
                        ]
                        if not qual:
                            continue
                        chosen_t, chosen_ret = max(
                            qual,
                            key=lambda pair: (
                                pair[0].risk_adjusted_score,
                                pair[0].expected_roi,
                                pair[0].p_hit,
                            ),
                        )
                        n_bets += 1
                        staked += chosen_t.ticket_cost
                        returned += chosen_ret
                        if chosen_ret > 0.0:
                            hits += 1
                        if r_idx < half_split:
                            h1_bets += 1
                            h1_staked += chosen_t.ticket_cost
                            h1_ret += chosen_ret
                        else:
                            h2_bets += 1
                            h2_staked += chosen_t.ticket_cost
                            h2_ret += chosen_ret

                    if n_bets < min_bets or staked <= 0.0:
                        continue
                    roi = (returned - staked) / staked
                    hit_rate = hits / float(n_bets)
                    if roi <= 0.0 or hit_rate < guardrail:
                        continue

                    # On large T2 panels, require chronological split-half stability so
                    # grid search cannot overfit to a single lucky burst on one half of T2.
                    if n_eligible >= 200 and h1_bets >= 5 and h2_bets >= 5:
                        roi_h1 = (h1_ret - h1_staked) / h1_staked
                        roi_h2 = (h2_ret - h2_staked) / h2_staked
                        if min(roi_h1, roi_h2) < -0.15:
                            continue

                    # Balance ROI and sample volume
                    obj = roi * math.sqrt(float(n_bets))
                    if obj > best_obj:
                        best_obj = obj
                        best_cfg = (ev_m, p_min)
                        best_stats = {
                            "n_bets": n_bets,
                            "hit_rate": hit_rate,
                            "roi": roi,
                            "staked_eur": staked,
                            "returned_eur": returned,
                        }

            if best_cfg is None or best_stats is None:
                new_disabled.add(bt)
                new_ev_margins[bt] = _DEFAULT_EV_MARGIN
                new_min_p[bt] = 0.0
                per_bet_summary[bt] = {
                    "enabled": False,
                    "n_eligible": n_eligible,
                    "n_bets": 0,
                    "hit_rate": 0.0,
                    "roi": 0.0,
                    "ev_margin": _DEFAULT_EV_MARGIN,
                    "min_p_hit": 0.0,
                }
            else:
                new_ev_margins[bt] = float(best_cfg[0])
                new_min_p[bt] = float(best_cfg[1])
                per_bet_summary[bt] = {
                    "enabled": True,
                    "n_eligible": n_eligible,
                    "n_bets": int(best_stats["n_bets"]),
                    "hit_rate": float(best_stats["hit_rate"]),
                    "roi": float(best_stats["roi"]),
                    "ev_margin": float(best_cfg[0]),
                    "min_p_hit": float(best_cfg[1]),
                }

        # Step 2: Post-arbitration ROI/guardrail enforcement & global selectivity tuning
        active_types = [bt for bt in ALL_BET_TYPES if bt not in new_disabled]

        def _simulate_global(
            delta: float, enabled_types: list[str]
        ) -> tuple[int, float, float, dict[str, dict[str, float]]]:
            n_bet = 0
            tot_staked = 0.0
            tot_ret = 0.0
            bt_counts: dict[str, int] = {bt: 0 for bt in enabled_types}
            bt_hits: dict[str, int] = {bt: 0 for bt in enabled_types}
            bt_staked: dict[str, float] = {bt: 0.0 for bt in enabled_types}
            bt_ret: dict[str, float] = {bt: 0.0 for bt in enabled_types}

            for r_idx in range(n_races):
                best_pair: tuple[_EvaluatedTicket, float] | None = None
                for bt in enabled_types:
                    lst = precomputed[bt][r_idx]
                    if not lst:
                        continue
                    eff_m = max(0.005, new_ev_margins[bt] + delta)
                    p_min = new_min_p[bt]
                    qual = [
                        pair
                        for pair in lst
                        if pair[0].expected_roi >= eff_m
                        and pair[0].expected_roi > 0.0
                        and pair[0].p_hit >= p_min
                    ]
                    if not qual:
                        continue
                    fam_best = max(
                        qual,
                        key=lambda pair: (
                            pair[0].risk_adjusted_score,
                            pair[0].expected_roi,
                            pair[0].p_hit,
                        ),
                    )
                    if best_pair is None or (
                        fam_best[0].risk_adjusted_score,
                        fam_best[0].expected_roi,
                        fam_best[0].p_hit,
                    ) > (
                        best_pair[0].risk_adjusted_score,
                        best_pair[0].expected_roi,
                        best_pair[0].p_hit,
                    ):
                        best_pair = fam_best

                if best_pair is not None:
                    t_win, ret_win = best_pair
                    n_bet += 1
                    tot_staked += t_win.ticket_cost
                    tot_ret += ret_win
                    bt_counts[t_win.bet_type] += 1
                    bt_staked[t_win.bet_type] += t_win.ticket_cost
                    bt_ret[t_win.bet_type] += ret_win
                    if ret_win > 0.0:
                        bt_hits[t_win.bet_type] += 1

            cov = n_bet / float(n_races)
            overall_roi = (tot_ret - tot_staked) / tot_staked if tot_staked > 0.0 else 0.0
            bt_metrics: dict[str, dict[str, float]] = {}
            for bt in enabled_types:
                cnt = bt_counts[bt]
                bt_metrics[bt] = {
                    "n_bets": float(cnt),
                    "hit_rate": bt_hits[bt] / float(cnt) if cnt > 0 else 0.0,
                    "roi": (bt_ret[bt] - bt_staked[bt]) / bt_staked[bt] if bt_staked[bt] > 0.0 else 0.0,
                }
            return n_bet, cov, overall_roi, bt_metrics

        def _families_valid(bt_m: dict[str, dict[str, float]]) -> bool:
            return all(
                (
                    m["n_bets"] == 0
                    or (m["roi"] > 0.0 and m["hit_rate"] >= HIT_RATE_GUARDRAILS[bt])
                )
                for bt, m in bt_m.items()
            )

        # Prune any active family whose post-arbitration T2 realized ROI <= 0 or hit rate < guardrail
        while active_types:
            base_n_bet, base_cov, base_roi, base_bt_metrics = _simulate_global(0.0, active_types)
            failing = [
                bt
                for bt, m in base_bt_metrics.items()
                if m["n_bets"] > 0
                and (m["roi"] <= 0.0 or m["hit_rate"] < HIT_RATE_GUARDRAILS[bt])
            ]
            if not failing:
                break
            worst_bt = min(
                failing,
                key=lambda bt: (
                    base_bt_metrics[bt]["roi"],
                    base_bt_metrics[bt]["hit_rate"] - HIT_RATE_GUARDRAILS[bt],
                ),
            )
            active_types.remove(worst_bt)
            new_disabled.add(worst_bt)

        cov_lo, cov_hi = SELECTIVITY_BOUNDS
        cov_mid = 0.5 * (cov_lo + cov_hi)

        def _cov_distance(cov: float) -> float:
            if cov_lo <= cov <= cov_hi:
                return 0.0
            return min(abs(cov - cov_lo), abs(cov - cov_hi))

        best_delta = 0.0
        base_n_bet, base_cov, base_roi, base_bt_metrics = _simulate_global(0.0, active_types)
        best_global = (base_n_bet, base_cov, base_roi, base_bt_metrics)

        if active_types and _cov_distance(base_cov) > 0.0:
            if base_cov > cov_hi:
                # Derive exact candidate positive offsets from observed ROI excesses
                excesses: list[float] = []
                for r_idx in range(n_races):
                    race_max_excess = -math.inf
                    for bt in active_types:
                        p_min = new_min_p[bt]
                        base_m = new_ev_margins[bt]
                        for t, _ in precomputed[bt][r_idx]:
                            if t.p_hit >= p_min and t.expected_roi > 0.0:
                                race_max_excess = max(race_max_excess, t.expected_roi - base_m)
                    if race_max_excess > 0.0 and math.isfinite(race_max_excess):
                        excesses.append(round(race_max_excess + 1e-4, 4))
                grid_pts = [round(0.01 * k, 2) for k in range(1, 31)]
                unique_excess = sorted(set(excesses))
                if len(unique_excess) > 60:
                    idx_samples = np.linspace(0, len(unique_excess) - 1, 60, dtype=int)
                    unique_excess = [unique_excess[i] for i in idx_samples]
                deltas = sorted(set(grid_pts + unique_excess))
            else:
                max_reducible = max((new_ev_margins[bt] - 0.005 for bt in active_types), default=0.0)
                n_steps = max(1, int(math.ceil(max_reducible / 0.01)))
                deltas = [round(-0.01 * k, 2) for k in range(1, min(n_steps, 50) + 1)]

            min_global_bets = max(3, min(10, int(0.05 * n_races))) if n_races >= 3 else 1
            best_dist = _cov_distance(base_cov)

            for d in deltas:
                n_b, cov, roi, bt_m = _simulate_global(d, active_types)
                if n_b < min_global_bets or roi <= 0.0:
                    continue
                # Ensure every firing active bet type preserves positive ROI and hit-rate guardrail
                if not _families_valid(bt_m):
                    continue
                dist = _cov_distance(cov)
                if dist < best_dist - 1e-9 or (
                    abs(dist - best_dist) <= 1e-9
                    and abs(cov - cov_mid) < abs(best_global[1] - cov_mid)
                    and roi >= best_global[2] - 1e-9
                ):
                    best_dist = dist
                    best_delta = d
                    best_global = (n_b, cov, roi, bt_m)

        if best_delta != 0.0:
            for bt in active_types:
                eff_m = round(max(0.005, new_ev_margins[bt] + best_delta), 4)
                new_ev_margins[bt] = eff_m

        # Refresh per_bet_summary with final realized post-offset / post-arbitration metrics
        final_bt_metrics = best_global[3]
        for bt in ALL_BET_TYPES:
            prev = per_bet_summary[bt]
            standalone_n = int(prev["n_bets"])
            standalone_hr = float(prev["hit_rate"])
            standalone_roi = float(prev["roi"])
            if bt in new_disabled:
                per_bet_summary[bt] = {
                    "enabled": False,
                    "n_eligible": int(prev["n_eligible"]),
                    "n_bets": 0,
                    "hit_rate": 0.0,
                    "roi": 0.0,
                    "ev_margin": float(new_ev_margins[bt]),
                    "min_p_hit": float(new_min_p[bt]),
                    "standalone_n_bets": standalone_n,
                    "standalone_hit_rate": standalone_hr,
                    "standalone_roi": standalone_roi,
                }
            else:
                realized = final_bt_metrics.get(bt, {"n_bets": 0.0, "hit_rate": 0.0, "roi": 0.0})
                per_bet_summary[bt] = {
                    "enabled": True,
                    "n_eligible": int(prev["n_eligible"]),
                    "n_bets": int(realized["n_bets"]),
                    "hit_rate": float(realized["hit_rate"]),
                    "roi": float(realized["roi"]),
                    "ev_margin": float(new_ev_margins[bt]),
                    "min_p_hit": float(new_min_p[bt]),
                    "standalone_n_bets": standalone_n,
                    "standalone_hit_rate": standalone_hr,
                    "standalone_roi": standalone_roi,
                }

        self.ev_margins = new_ev_margins
        self.min_p_hit = new_min_p
        self.disabled_bet_types = new_disabled
        self.t2_calibration_summary = {
            "n_races_t2": int(n_races),
            "n_races_bet": int(best_global[0]),
            "coverage_rate": float(best_global[1]),
            "overall_roi": float(best_global[2]),
            "global_margin_offset": float(best_delta),
            "disabled_bet_types": sorted(self.disabled_bet_types),
            "per_bet_type": per_bet_summary,
        }
        return self

    def save(self, path: Path | str) -> None:
        """Persist calibrated BetDecisionEngine and paired OnlinePayoutEstimator as JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "discipline": self.discipline,
            "ev_margins": {k: float(v) for k, v in sorted(self.ev_margins.items())},
            "min_p_hit": {k: float(v) for k, v in sorted(self.min_p_hit.items())},
            "disabled_bet_types": sorted(self.disabled_bet_types),
            "t2_calibration_summary": self.t2_calibration_summary,
            "payout_estimator": self.payout_estimator.to_dict(),
        }
        target.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path | str) -> BetDecisionEngine:
        """Load BetDecisionEngine and paired OnlinePayoutEstimator from JSON."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        estimator = OnlinePayoutEstimator.from_dict(payload["payout_estimator"])
        engine = cls(
            discipline=str(payload["discipline"]),
            payout_estimator=estimator,
            ev_margins=payload.get("ev_margins"),
            min_p_hit=payload.get("min_p_hit"),
            disabled_bet_types=set(payload.get("disabled_bet_types") or ()),
        )
        engine.t2_calibration_summary = dict(payload.get("t2_calibration_summary") or {})
        return engine
