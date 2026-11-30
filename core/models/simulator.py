"""Stern-adjusted Plackett-Luce Monte-Carlo multi-bet race simulator."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

_BET_TYPE_ALIASES: dict[str, str] = {
    "E_PICK5": "SUPER_PICK_5",
    "PICK5": "SUPER_PICK_5",
    "SUPER_PICK5": "SUPER_PICK_5",
}

_SUPPORTED_BET_TYPES: frozenset[str] = frozenset(
    {
        "E_SIMPLE_GAGNANT",
        "E_SIMPLE_PLACE",
        "E_COUPLE_GAGNANT",
        "E_COUPLE_PLACE",
        "E_DEUX_SUR_QUATRE",
        "E_QUINTE_PLUS",
        "SUPER_PICK_5",
    }
)

_DEFAULT_STERN_LAMBDA: float = 0.85
_STERN_LAMBDA_BOUNDS: tuple[float, float] = (0.5, 1.0)
_PROB_CLIP_MIN: float = 1e-6
_MAX_EXACT_RETURN_COMBOS: int = 66


def _build_pascal_table(max_n: int, max_k: int = 5) -> np.ndarray:
    """Build exact integer Pascal triangle of shape ``(max_n + 1, max_k + 1)``."""
    n_rows = max(int(max_n), 0) + 1
    table = np.zeros((n_rows, max_k + 1), dtype=np.int64)
    table[:, 0] = 1
    for n in range(1, n_rows):
        upper = min(n, max_k)
        for k in range(1, upper + 1):
            table[n, k] = table[n - 1, k - 1] + table[n - 1, k]
    return table


def _exact_stern_place_probs(
    win_probs: np.ndarray, stern_lambda: float
) -> np.ndarray:
    """Exact analytical Stern-adjusted Plackett-Luce place probabilities.

    Uses Top-2 for fields with <= 7 starters and Top-3 for fields with >= 8
    starters, matching official PMU.fr online Simple Placé rules.

    Complexity: O(n) for Top-2, O(n^2) vectorized for Top-3.
    """
    p = np.asarray(win_probs, dtype=np.float64)
    n = len(p)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if n <= 2:
        return np.ones(n, dtype=np.float64)

    total_p = float(np.sum(p))
    if not np.isfinite(total_p) or total_p <= 0.0:
        cutoff = 2 if n <= 7 else 3
        return np.full(n, min(cutoff, n) / float(n), dtype=np.float64)
    p = p / total_p

    w = np.power(np.maximum(p, 0.0), float(stern_lambda))
    total_w = float(np.sum(w))
    if not np.isfinite(total_w) or total_w <= 0.0:
        cutoff = 2 if n <= 7 else 3
        return np.full(n, min(cutoff, n) / float(n), dtype=np.float64)

    # Stage 1: P(R_1 = i) = p_i
    p1 = p

    # Stage 2: P(R_2 = i) = w_i * sum_{j != i} p_j / (W - w_j)
    rem1 = total_w - w
    valid1 = rem1 > 0.0
    ratio1 = np.where(valid1, p / np.where(valid1, rem1, 1.0), 0.0)
    sum_ratio1 = float(np.sum(ratio1))
    p2 = np.maximum(w * (sum_ratio1 - ratio1), 0.0)

    if n <= 7:
        return np.clip(p1 + p2, 0.0, 1.0)

    # Stage 3: P(R_3 = i) = w_i * sum_{j != k, j != i, k != i} A_{j, k}
    # where A_{j, k} = p_j * w_k / ((W - w_j) * (W - w_j - w_k)) for j != k.
    rem2 = rem1[:, None] - w[None, :]
    off_diag = ~np.eye(n, dtype=bool)
    valid2 = off_diag & (rem1[:, None] > 0.0) & (rem2 > 0.0)
    denom = np.where(valid2, rem1[:, None] * rem2, 1.0)
    mat_a = np.where(valid2, (p[:, None] * w[None, :]) / denom, 0.0)

    total_a = float(np.sum(mat_a))
    row_sum = np.sum(mat_a, axis=1)
    col_sum = np.sum(mat_a, axis=0)
    p3 = np.maximum(w * (total_a - row_sum - col_sum), 0.0)

    return np.clip(p1 + p2 + p3, 0.0, 1.0)


def fit_stern_lambda(
    df_t2: pd.DataFrame, prob_col: str = "p_fondamentale"
) -> float:
    """Fit Stern attenuation exponent ``lambda`` in ``[0.5, 1.0]`` on T2 races.

    Minimizes runner-level binary place log-loss (Top-2 if <= 7 starters,
    Top-3 if >= 8 starters) using exact analytical Stern-Plackett-Luce
    place probabilities and bounded scalar optimization.
    """
    required_cols = {"race_id", "ordre_arrivee", prob_col}
    missing = required_cols - set(df_t2.columns)
    if missing:
        raise ValueError(f"df_t2 is missing required column(s): {sorted(missing)}")

    races: list[tuple[np.ndarray, np.ndarray]] = []
    for _, sub in df_t2.groupby("race_id", sort=False):
        n = len(sub)
        if n < 2:
            continue
        raw_p = pd.to_numeric(sub[prob_col], errors="coerce").to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(raw_p)) or np.any(raw_p < 0.0):
            continue
        p_sum = float(np.sum(raw_p))
        if p_sum <= 0.0:
            continue
        p = np.clip(raw_p / p_sum, 1e-12, None)
        p /= float(np.sum(p))

        ranks = pd.to_numeric(sub["ordre_arrivee"], errors="coerce").to_numpy(
            dtype=np.float64
        )
        k_place = 2 if n <= 7 else 3
        placed = np.isfinite(ranks) & (ranks >= 1.0) & (ranks <= float(k_place))
        if not np.any(placed):
            continue
        races.append((p, placed.astype(np.float64)))

    if not races:
        return _DEFAULT_STERN_LAMBDA

    def _place_log_loss(lam: float) -> float:
        total_loss = 0.0
        total_obs = 0
        for p, y in races:
            q = np.clip(
                _exact_stern_place_probs(p, lam),
                _PROB_CLIP_MIN,
                1.0 - _PROB_CLIP_MIN,
            )
            total_loss += float(-np.sum(y * np.log(q) + (1.0 - y) * np.log(1.0 - q)))
            total_obs += len(p)
        return total_loss / float(total_obs)

    lo, hi = _STERN_LAMBDA_BOUNDS
    res = minimize_scalar(_place_log_loss, bounds=(lo, hi), method="bounded")
    interior = float(np.clip(res.x, lo, hi))

    # Evaluate endpoints alongside interior optimum to guarantee closed-interval minimum.
    candidates = (lo, interior, hi)
    best_lam = min(candidates, key=_place_log_loss)
    return float(best_lam)


class RaceSimulator:
    """Vectorized Stern-adjusted Plackett-Luce Monte-Carlo multi-bet simulator.

    Stage 1 draws the race winner with calibrated probabilities ``P_i``;
    stages 2..K (``K = min(5, n_runners)``) draw remaining positions without
    replacement with Stern-attenuated weights ``P_i ** stern_lambda`` via
    exact exponential-race order statistics.
    """

    def __init__(
        self,
        win_probs: dict[int, float],
        stern_lambda: float = _DEFAULT_STERN_LAMBDA,
        n_draws: int = 20_000,
        seed: int = 42,
    ) -> None:
        if not win_probs:
            raise ValueError("win_probs must not be empty")
        if not np.isfinite(stern_lambda) or stern_lambda <= 0.0:
            raise ValueError(f"stern_lambda must be finite and > 0, got {stern_lambda}")
        if int(n_draws) <= 0:
            raise ValueError(f"n_draws must be >= 1, got {n_draws}")

        self.runner_ids: list[int] = sorted(int(k) for k in win_probs.keys())
        self._id_to_idx: dict[int, int] = {
            rid: idx for idx, rid in enumerate(self.runner_ids)
        }
        self.n_runners: int = len(self.runner_ids)
        self.stern_lambda: float = float(stern_lambda)
        self.n_draws: int = int(n_draws)
        self.seed: int = int(seed)

        raw = np.array(
            [float(win_probs[rid]) for rid in self.runner_ids], dtype=np.float64
        )
        if not np.all(np.isfinite(raw)) or np.any(raw < 0.0):
            raise ValueError("win_probs values must be finite and non-negative")
        total = float(np.sum(raw))
        if total <= 0.0:
            raise ValueError("win_probs must sum to a positive value")
        probs = raw / total

        self.win_probs: dict[int, float] = {
            rid: float(probs[idx]) for idx, rid in enumerate(self.runner_ids)
        }
        self._top_k: int = min(5, self.n_runners)
        self._pascal: np.ndarray = _build_pascal_table(self.n_runners, max_k=5)
        self._draws: np.ndarray = self._sample_top_k(probs)

    def _sample_top_k(self, probs: np.ndarray) -> np.ndarray:
        """Sample ``(n_draws, K)`` runner indices under Stern-Plackett-Luce."""
        rng = np.random.default_rng(self.seed)
        n = self.n_runners
        k = self._top_k
        n_draws = self.n_draws

        # Stage 1: exact categorical draw with probabilities P_i
        cdf = np.cumsum(probs)
        cdf[-1] = 1.0
        first = np.searchsorted(cdf, rng.random(n_draws), side="right")
        first = np.minimum(first, n - 1).astype(np.int32)

        if k == 1:
            return first[:, None]

        # Stages 2..K: exact without-replacement Plackett-Luce via Exp(w_j) race times
        weights = np.power(probs, self.stern_lambda)
        pos_mask = weights > 0.0
        safe_weights = np.where(pos_mask, weights, 1.0)

        exp_draws = rng.standard_exponential((n_draws, n))
        # Zero-weight runners get large finite times with random tie-break so +inf strictly masks Stage-1 winner
        times = np.where(
            pos_mask[None, :],
            exp_draws / safe_weights[None, :],
            1e200 * (1.0 + np.minimum(exp_draws, 1e6)),
        )
        times[np.arange(n_draws), first] = np.inf

        k_rem = k - 1
        if k_rem < n - 1:
            cand = np.argpartition(times, kth=k_rem - 1, axis=1)[:, :k_rem]
            cand_vals = np.take_along_axis(times, cand, axis=1)
            order = np.argsort(cand_vals, axis=1)
            rest = np.take_along_axis(cand, order, axis=1)
        else:
            rest = np.argsort(times, axis=1)[:, :k_rem]

        draws = np.empty((n_draws, k), dtype=np.int32)
        draws[:, 0] = first
        draws[:, 1:] = rest
        return draws

    def _comb(self, n: np.ndarray, k: np.ndarray | int) -> np.ndarray:
        """Vectorized exact integer binomial coefficient C(n, k) for 0 <= k <= 5."""
        n_arr = np.asarray(n, dtype=np.int64)
        k_arr = np.asarray(k, dtype=np.int64)
        valid = (
            (n_arr >= 0)
            & (n_arr < self._pascal.shape[0])
            & (k_arr >= 0)
            & (k_arr <= 5)
            & (k_arr <= n_arr)
        )
        n_safe = np.where(valid, n_arr, 0)
        k_safe = np.where(valid, k_arr, 0)
        return np.where(valid, self._pascal[n_safe, k_safe], 0)

    def runner_position_probs(self) -> dict[int, dict[str, float]]:
        """Return per-runner Monte-Carlo finish probabilities.

        Keys per runner:
        - ``p_win``: 1st place
        - ``p_place``: Top-2 if ``n_runners <= 7`` else Top-3
        - ``p_top2``, ``p_top3``, ``p_top4``, ``p_top5``
        """
        n = self.n_runners
        k = self._top_k
        inv_draws = 1.0 / float(self.n_draws)

        pos_counts = np.zeros((k, n), dtype=np.int64)
        for pos in range(k):
            pos_counts[pos] = np.bincount(self._draws[:, pos], minlength=n)
        cum_probs = np.cumsum(pos_counts, axis=0) * inv_draws

        p_win = cum_probs[0]
        p_top2 = cum_probs[1] if k >= 2 else np.ones(n, dtype=np.float64)
        p_top3 = cum_probs[2] if k >= 3 else np.ones(n, dtype=np.float64)
        p_top4 = cum_probs[3] if k >= 4 else np.ones(n, dtype=np.float64)
        p_top5 = cum_probs[4] if k >= 5 else np.ones(n, dtype=np.float64)
        p_place = p_top2 if n <= 7 else p_top3

        return {
            rid: {
                "p_win": float(p_win[idx]),
                "p_place": float(p_place[idx]),
                "p_top2": float(p_top2[idx]),
                "p_top3": float(p_top3[idx]),
                "p_top4": float(p_top4[idx]),
                "p_top5": float(p_top5[idx]),
            }
            for idx, rid in enumerate(self.runner_ids)
        }

    def _normalize_ticket(
        self,
        bet_type: str,
        bases: Sequence[int],
        associes: Sequence[int] | None,
    ) -> tuple[str, list[int], list[int]]:
        canonical = _BET_TYPE_ALIASES.get(bet_type, bet_type)
        if canonical not in _SUPPORTED_BET_TYPES:
            raise ValueError(f"Unsupported bet_type: {bet_type!r}")

        base_ids = [int(x) for x in bases]
        assoc_ids = [int(x) for x in (associes if associes is not None else ())]

        if len(set(base_ids)) != len(base_ids):
            raise ValueError("Duplicate runner(s) in bases")
        if len(set(assoc_ids)) != len(assoc_ids):
            raise ValueError("Duplicate runner(s) in associes")
        overlap = set(base_ids) & set(assoc_ids)
        if overlap:
            raise ValueError(f"Runners overlap between bases and associes: {sorted(overlap)}")

        unknown = [rid for rid in base_ids + assoc_ids if rid not in self._id_to_idx]
        if unknown:
            raise ValueError(f"Unknown runner(s) not in race: {unknown}")

        base_idx = [self._id_to_idx[rid] for rid in base_ids]
        assoc_idx = [self._id_to_idx[rid] for rid in assoc_ids]
        return canonical, base_idx, assoc_idx

    @staticmethod
    def _normalize_5horse_structure(
        base_idx: list[int], assoc_idx: list[int]
    ) -> tuple[list[int], list[int]]:
        """Validate and normalize 5-horse ticket into ``(eff_bases, eff_assoc)``."""
        nb = len(base_idx)
        na = len(assoc_idx)
        if na == 0 and nb > 5:
            # Combiné passed via bases
            return [], base_idx
        if nb == 0 and na >= 5:
            # Combiné passed via associes
            return [], assoc_idx
        if nb == 5 and na == 0:
            # Unitaire
            return base_idx, []
        if 1 <= nb <= 4 and na >= 5 - nb:
            # Champ réduit
            return base_idx, assoc_idx
        raise ValueError(
            f"Invalid 5-horse ticket configuration: {nb} base(s) and {na} associe(s)"
        )

    def _eval_quinte_counts(
        self, base_idx: list[int], assoc_idx: list[int]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Exact per-draw winning combo counts for each Quinté+ payout tier."""
        eff_bases, eff_assoc = self._normalize_5horse_structure(base_idx, assoc_idx)
        n_draws = self.n_draws

        if self.n_runners < 10:
            zeros = np.zeros(n_draws, dtype=np.int64)
            return zeros, zeros, zeros, zeros

        k = len(eff_bases)
        m = len(eff_assoc)
        r = 5 - k
        draws5 = self._draws[:, :5]
        draws3 = self._draws[:, :3]

        if k > 0:
            in_b = np.zeros(self.n_runners, dtype=np.int8)
            in_b[eff_bases] = 1
            b5 = in_b[draws5].sum(axis=1, dtype=np.int64)
            b3 = in_b[draws3].sum(axis=1, dtype=np.int64)
        else:
            b5 = np.zeros(n_draws, dtype=np.int64)
            b3 = np.zeros(n_draws, dtype=np.int64)

        if m > 0:
            in_a = np.zeros(self.n_runners, dtype=np.int8)
            in_a[eff_assoc] = 1
            a5 = in_a[draws5].sum(axis=1, dtype=np.int64)
            a3 = in_a[draws3].sum(axis=1, dtype=np.int64)
        else:
            a5 = np.zeros(n_draws, dtype=np.int64)
            a3 = np.zeros(n_draws, dtype=np.int64)

        # Exact ORDRE match: bases in positions 0..k-1, associes in k..4 in ticket order
        if k > 0:
            base_arr = np.asarray(eff_bases, dtype=np.int32)
            bases_match = np.all(draws5[:, :k] == base_arr[None, :], axis=1)
        else:
            bases_match = np.ones(n_draws, dtype=bool)

        if r > 0:
            pos_a = np.full(self.n_runners, -1, dtype=np.int32)
            pos_a[eff_assoc] = np.arange(m, dtype=np.int32)
            tail_pos = pos_a[draws5[:, k:5]]
            all_in_a = np.all(tail_pos >= 0, axis=1)
            if r >= 2:
                strictly_inc = np.all(np.diff(tail_pos, axis=1) > 0, axis=1)
                assoc_match = all_in_a & strictly_inc
            else:
                assoc_match = all_in_a
        else:
            assoc_match = np.ones(n_draws, dtype=bool)

        is_ordre = bases_match & assoc_match
        n_top5 = ((b5 == k) & (a5 == r)).astype(np.int64)
        n_ordre = is_ordre.astype(np.int64)
        n_desordre = n_top5 - n_ordre

        # BONUS_4SUR5: combos with exactly 4 horses in Top-5
        s5_needed = 4 - b5
        out_needed = r - s5_needed
        n_b4s5 = self._comb(a5, s5_needed) * self._comb(m - a5, out_needed)

        # BONUS_3: combos containing all of Top-3 and neither 4th nor 5th
        eligible_b3 = (b3 + a3 == 3) & (b5 == b3)
        n_b3 = np.where(eligible_b3, self._comb(m - a5, r - a3), 0)

        return n_ordre, n_desordre, n_b4s5, n_b3

    def _eval_non_quinte_counts(
        self, bet_type: str, base_idx: list[int], assoc_idx: list[int]
    ) -> np.ndarray:
        """Exact per-draw winning combo counts for non-Quinté+ bet types."""
        n = self.n_runners
        n_draws = self.n_draws

        if bet_type in ("E_SIMPLE_GAGNANT", "E_SIMPLE_PLACE"):
            pool = base_idx + assoc_idx
            if not pool:
                raise ValueError(f"{bet_type} requires at least 1 runner")
            cutoff = 1 if bet_type == "E_SIMPLE_GAGNANT" else (2 if n <= 7 else 3)
            eff_cutoff = min(cutoff, self._top_k)
            in_pool = np.zeros(n, dtype=np.int8)
            in_pool[pool] = 1
            return in_pool[self._draws[:, :eff_cutoff]].sum(axis=1, dtype=np.int64)

        if bet_type in ("E_COUPLE_GAGNANT", "E_COUPLE_PLACE", "E_DEUX_SUR_QUATRE"):
            nb = len(base_idx)
            na = len(assoc_idx)
            if na == 0 and nb >= 2:
                is_combine = True
                pool = base_idx
            elif nb == 0 and na >= 2:
                is_combine = True
                pool = assoc_idx
            elif nb == 1 and na >= 1:
                is_combine = False
                base_single = base_idx[0]
            else:
                raise ValueError(
                    f"Invalid 2-horse ticket configuration for {bet_type}: "
                    f"{nb} base(s) and {na} associe(s)"
                )

            if bet_type == "E_COUPLE_GAGNANT":
                min_runners, cutoff = 2, 2
            elif bet_type == "E_COUPLE_PLACE":
                min_runners, cutoff = 8, 3
            else:  # E_DEUX_SUR_QUATRE
                min_runners, cutoff = 10, 4

            if n < min_runners:
                return np.zeros(n_draws, dtype=np.int64)

            top_m = self._draws[:, :cutoff]
            if is_combine:
                in_pool = np.zeros(n, dtype=np.int8)
                in_pool[pool] = 1
                cnt = in_pool[top_m].sum(axis=1, dtype=np.int64)
                return (cnt * (cnt - 1)) // 2

            base_hit = np.any(top_m == base_single, axis=1).astype(np.int64)
            in_assoc = np.zeros(n, dtype=np.int8)
            in_assoc[assoc_idx] = 1
            assoc_cnt = in_assoc[top_m].sum(axis=1, dtype=np.int64)
            return base_hit * assoc_cnt

        if bet_type == "SUPER_PICK_5":
            eff_bases, eff_assoc = self._normalize_5horse_structure(base_idx, assoc_idx)
            if n < 10:
                return np.zeros(n_draws, dtype=np.int64)
            k = len(eff_bases)
            r = 5 - k
            draws5 = self._draws[:, :5]

            if k > 0:
                in_b = np.zeros(n, dtype=np.int8)
                in_b[eff_bases] = 1
                b5 = in_b[draws5].sum(axis=1, dtype=np.int64)
            else:
                b5 = np.zeros(n_draws, dtype=np.int64)

            if eff_assoc:
                in_a = np.zeros(n, dtype=np.int8)
                in_a[eff_assoc] = 1
                a5 = in_a[draws5].sum(axis=1, dtype=np.int64)
            else:
                a5 = np.zeros(n_draws, dtype=np.int64)

            return ((b5 == k) & (a5 == r)).astype(np.int64)

        raise ValueError(f"Unsupported bet_type: {bet_type!r}")

    def ticket_probs(
        self,
        bet_type: str,
        bases: Sequence[int],
        associes: Sequence[int] | None = None,
    ) -> dict[str, float]:
        """Return ticket-level hit probabilities across Monte-Carlo draws.

        For ``E_QUINTE_PLUS``, returns mutually exclusive highest-tier ticket
        probabilities ``{"ordre", "desordre", "bonus_4sur5", "bonus_3", "any_hit"}``
        where the four tiers sum exactly to ``any_hit``.
        For all other bet types, returns ``{"hit", "any_hit"}``.
        """
        canonical, base_idx, assoc_idx = self._normalize_ticket(
            bet_type, bases, associes
        )
        if canonical == "E_QUINTE_PLUS":
            n_ord, n_des, n_b4, n_b3 = self._eval_quinte_counts(base_idx, assoc_idx)
            h_ord = n_ord > 0
            h_des = (~h_ord) & (n_des > 0)
            h_b4 = (~h_ord) & (~h_des) & (n_b4 > 0)
            h_b3 = (~h_ord) & (~h_des) & (~h_b4) & (n_b3 > 0)
            h_any = h_ord | h_des | h_b4 | h_b3
            return {
                "ordre": float(np.mean(h_ord)),
                "desordre": float(np.mean(h_des)),
                "bonus_4sur5": float(np.mean(h_b4)),
                "bonus_3": float(np.mean(h_b3)),
                "any_hit": float(np.mean(h_any)),
            }

        counts = self._eval_non_quinte_counts(canonical, base_idx, assoc_idx)
        p_hit = float(np.mean(counts > 0))
        return {"hit": p_hit, "any_hit": p_hit}

    def expected_winning_combos(
        self,
        bet_type: str,
        bases: Sequence[int],
        associes: Sequence[int] | None = None,
    ) -> dict[str, float]:
        """Return mean count of winning base combinations per draw.

        Crucial for accurate expected value of champ réduit and combiné tickets,
        which can win multiple combinations in the same race (e.g., 1x Désordre
        + 3x Bonus 4sur5, or 3x Couplé Placé on a 3-horse combiné).

        For ``E_QUINTE_PLUS``, returns ``{"ordre", "desordre", "bonus_4sur5", "bonus_3"}``.
        For all other bet types, returns ``{"hit"}``.
        """
        canonical, base_idx, assoc_idx = self._normalize_ticket(
            bet_type, bases, associes
        )
        if canonical == "E_QUINTE_PLUS":
            n_ord, n_des, n_b4, n_b3 = self._eval_quinte_counts(base_idx, assoc_idx)
            return {
                "ordre": float(np.mean(n_ord)),
                "desordre": float(np.mean(n_des)),
                "bonus_4sur5": float(np.mean(n_b4)),
                "bonus_3": float(np.mean(n_b3)),
            }

        counts = self._eval_non_quinte_counts(canonical, base_idx, assoc_idx)
        return {"hit": float(np.mean(counts))}

    def evaluate_ticket_returns(
        self,
        bet_type: str,
        bases: Sequence[int],
        associes: Sequence[int] | None,
        combo_payout_fn: Callable[[tuple[int, ...], str], float],
    ) -> tuple[float, float, dict[str, float]]:
        """Compute exact combo-weighted expected return, variance (per 1 full base stake), and ticket probs.

        Eliminates covariance bias on combiné / champ réduit tickets by evaluating
        each constituent base combination against its exact Monte-Carlo draw-level
        hit indicator rather than multiplying aggregate winning counts by an
        unweighted average payout.
        """
        canonical, base_idx, assoc_idx = self._normalize_ticket(
            bet_type, bases, associes
        )
        n = self.n_runners
        n_draws = self.n_draws

        if canonical in ("E_SIMPLE_GAGNANT", "E_SIMPLE_PLACE"):
            pool = base_idx + assoc_idx
            if not pool:
                raise ValueError(f"{canonical} requires at least 1 runner")
            cutoff = 1 if canonical == "E_SIMPLE_GAGNANT" else (2 if n <= 7 else 3)
            eff_cutoff = min(cutoff, self._top_k)
            top_slice = self._draws[:, :eff_cutoff]

            draw_returns = np.zeros(n_draws, dtype=np.float64)
            hits_any = np.zeros(n_draws, dtype=bool)
            for idx in pool:
                h = np.any(top_slice == idx, axis=1)
                hits_any |= h
                if np.any(h):
                    pay = float(combo_payout_fn((self.runner_ids[idx],), "WIN"))
                    draw_returns += h.astype(np.float64) * pay
            p_hit = float(np.mean(hits_any))
            return (
                float(np.mean(draw_returns)),
                float(np.var(draw_returns)),
                {"hit": p_hit, "any_hit": p_hit},
            )

        if canonical in ("E_COUPLE_GAGNANT", "E_COUPLE_PLACE", "E_DEUX_SUR_QUATRE"):
            nb = len(base_idx)
            na = len(assoc_idx)
            if na == 0 and nb >= 2:
                pairs_idx = list(itertools.combinations(base_idx, 2))
            elif nb == 0 and na >= 2:
                pairs_idx = list(itertools.combinations(assoc_idx, 2))
            elif nb == 1 and na >= 1:
                pairs_idx = [(base_idx[0], a) for a in assoc_idx]
            else:
                raise ValueError(
                    f"Invalid 2-horse ticket configuration for {canonical}: "
                    f"{nb} base(s) and {na} associe(s)"
                )

            if canonical == "E_COUPLE_GAGNANT":
                min_runners, cutoff = 2, 2
            elif canonical == "E_COUPLE_PLACE":
                min_runners, cutoff = 8, 3
            else:
                min_runners, cutoff = 10, 4

            if n < min_runners:
                return 0.0, 0.0, {"hit": 0.0, "any_hit": 0.0}

            if len(pairs_idx) <= _MAX_EXACT_RETURN_COMBOS:
                top_m = self._draws[:, :cutoff]
                unique_idx = {x for pair in pairs_idx for x in pair}
                present = {u: np.any(top_m == u, axis=1) for u in unique_idx}

                draw_returns = np.zeros(n_draws, dtype=np.float64)
                hits_any = np.zeros(n_draws, dtype=bool)
                for a, b in pairs_idx:
                    h = present[a] & present[b]
                    hits_any |= h
                    if np.any(h):
                        pay = float(
                            combo_payout_fn(
                                (self.runner_ids[a], self.runner_ids[b]), "WIN"
                            )
                        )
                        draw_returns += h.astype(np.float64) * pay
                p_hit = float(np.mean(hits_any))
                return (
                    float(np.mean(draw_returns)),
                    float(np.var(draw_returns)),
                    {"hit": p_hit, "any_hit": p_hit},
                )

            counts = self._eval_non_quinte_counts(canonical, base_idx, assoc_idx)
            all_ids = tuple(self.runner_ids[x] for x in (base_idx + assoc_idx))
            avg_pay = float(combo_payout_fn(all_ids, "WIN"))
            draw_returns = counts.astype(np.float64) * avg_pay
            p_hit = float(np.mean(counts > 0))
            return (
                float(np.mean(draw_returns)),
                float(np.var(draw_returns)),
                {"hit": p_hit, "any_hit": p_hit},
            )

        if canonical == "SUPER_PICK_5":
            eff_bases, eff_assoc = self._normalize_5horse_structure(base_idx, assoc_idx)
            if n < 10:
                return 0.0, 0.0, {"hit": 0.0, "any_hit": 0.0}

            r = 5 - len(eff_bases)
            n_combos = math.comb(len(eff_assoc), r)
            if n_combos <= _MAX_EXACT_RETURN_COMBOS:
                draws5 = self._draws[:, :5]
                unique_idx = set(eff_bases) | set(eff_assoc)
                present5 = {u: np.any(draws5 == u, axis=1) for u in unique_idx}

                base_mask = np.ones(n_draws, dtype=bool)
                for b in eff_bases:
                    base_mask &= present5[b]

                draw_returns = np.zeros(n_draws, dtype=np.float64)
                hits_any = np.zeros(n_draws, dtype=bool)
                for tail in itertools.combinations(eff_assoc, r):
                    h = base_mask.copy()
                    for a in tail:
                        h &= present5[a]
                    hits_any |= h
                    if np.any(h):
                        combo_ids = tuple(
                            self.runner_ids[x] for x in (*eff_bases, *tail)
                        )
                        pay = float(combo_payout_fn(combo_ids, "WIN"))
                        draw_returns += h.astype(np.float64) * pay
                p_hit = float(np.mean(hits_any))
                return (
                    float(np.mean(draw_returns)),
                    float(np.var(draw_returns)),
                    {"hit": p_hit, "any_hit": p_hit},
                )

            counts = self._eval_non_quinte_counts(canonical, base_idx, assoc_idx)
            all_ids = tuple(self.runner_ids[x] for x in (eff_bases + eff_assoc))
            avg_pay = float(combo_payout_fn(all_ids, "WIN"))
            draw_returns = counts.astype(np.float64) * avg_pay
            p_hit = float(np.mean(counts > 0))
            return (
                float(np.mean(draw_returns)),
                float(np.var(draw_returns)),
                {"hit": p_hit, "any_hit": p_hit},
            )

        if canonical == "E_QUINTE_PLUS":
            eff_bases, eff_assoc = self._normalize_5horse_structure(base_idx, assoc_idx)
            if n < 10:
                return (
                    0.0,
                    0.0,
                    {
                        "ordre": 0.0,
                        "desordre": 0.0,
                        "bonus_4sur5": 0.0,
                        "bonus_3": 0.0,
                        "any_hit": 0.0,
                    },
                )

            r = 5 - len(eff_bases)
            n_combos = math.comb(len(eff_assoc), r)
            if n_combos <= _MAX_EXACT_RETURN_COMBOS:
                draws5 = self._draws[:, :5]
                draws3 = self._draws[:, :3]
                unique_idx = set(eff_bases) | set(eff_assoc)
                present5 = {u: np.any(draws5 == u, axis=1) for u in unique_idx}
                present3 = {u: np.any(draws3 == u, axis=1) for u in unique_idx}

                draw_returns = np.zeros(n_draws, dtype=np.float64)
                any_ord = np.zeros(n_draws, dtype=bool)
                any_des = np.zeros(n_draws, dtype=bool)
                any_b4 = np.zeros(n_draws, dtype=bool)
                any_b3 = np.zeros(n_draws, dtype=bool)

                for tail in itertools.combinations(eff_assoc, r):
                    combo = (*eff_bases, *tail)
                    combo_ids = tuple(self.runner_ids[x] for x in combo)

                    c5 = (
                        present5[combo[0]].astype(np.int8)
                        + present5[combo[1]]
                        + present5[combo[2]]
                        + present5[combo[3]]
                        + present5[combo[4]]
                    )
                    c3 = (
                        present3[combo[0]].astype(np.int8)
                        + present3[combo[1]]
                        + present3[combo[2]]
                        + present3[combo[3]]
                        + present3[combo[4]]
                    )
                    is_ord = (
                        (draws5[:, 0] == combo[0])
                        & (draws5[:, 1] == combo[1])
                        & (draws5[:, 2] == combo[2])
                        & (draws5[:, 3] == combo[3])
                        & (draws5[:, 4] == combo[4])
                    )
                    is_des = (c5 == 5) & (~is_ord)
                    is_b4 = c5 == 4
                    is_b3 = (c3 == 3) & (c5 == 3)

                    any_ord |= is_ord
                    any_des |= is_des
                    any_b4 |= is_b4
                    any_b3 |= is_b3

                    if np.any(is_ord):
                        draw_returns += is_ord.astype(np.float64) * float(
                            combo_payout_fn(combo_ids, "ORDRE")
                        )
                    if np.any(is_des):
                        draw_returns += is_des.astype(np.float64) * float(
                            combo_payout_fn(combo_ids, "DESORDRE")
                        )
                    if np.any(is_b4):
                        draw_returns += is_b4.astype(np.float64) * float(
                            combo_payout_fn(combo_ids, "BONUS_4SUR5")
                        )
                    if np.any(is_b3):
                        draw_returns += is_b3.astype(np.float64) * float(
                            combo_payout_fn(combo_ids, "BONUS_3")
                        )

                h_ord = any_ord
                h_des = (~h_ord) & any_des
                h_b4 = (~h_ord) & (~h_des) & any_b4
                h_b3 = (~h_ord) & (~h_des) & (~h_b4) & any_b3
                h_any = h_ord | h_des | h_b4 | h_b3
                probs = {
                    "ordre": float(np.mean(h_ord)),
                    "desordre": float(np.mean(h_des)),
                    "bonus_4sur5": float(np.mean(h_b4)),
                    "bonus_3": float(np.mean(h_b3)),
                    "any_hit": float(np.mean(h_any)),
                }
                return (
                    float(np.mean(draw_returns)),
                    float(np.var(draw_returns)),
                    probs,
                )

            n_ord, n_des, n_b4, n_b3 = self._eval_quinte_counts(base_idx, assoc_idx)
            all_ids = tuple(self.runner_ids[x] for x in (eff_bases + eff_assoc))
            draw_returns = (
                n_ord.astype(np.float64) * float(combo_payout_fn(all_ids, "ORDRE"))
                + n_des.astype(np.float64) * float(combo_payout_fn(all_ids, "DESORDRE"))
                + n_b4.astype(np.float64) * float(combo_payout_fn(all_ids, "BONUS_4SUR5"))
                + n_b3.astype(np.float64) * float(combo_payout_fn(all_ids, "BONUS_3"))
            )
            h_ord = n_ord > 0
            h_des = (~h_ord) & (n_des > 0)
            h_b4 = (~h_ord) & (~h_des) & (n_b4 > 0)
            h_b3 = (~h_ord) & (~h_des) & (~h_b4) & (n_b3 > 0)
            h_any = h_ord | h_des | h_b4 | h_b3
            probs = {
                "ordre": float(np.mean(h_ord)),
                "desordre": float(np.mean(h_des)),
                "bonus_4sur5": float(np.mean(h_b4)),
                "bonus_3": float(np.mean(h_b3)),
                "any_hit": float(np.mean(h_any)),
            }
            return float(np.mean(draw_returns)), float(np.var(draw_returns)), probs

        raise ValueError(f"Unsupported bet_type: {bet_type!r}")
