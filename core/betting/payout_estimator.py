"""Empirical log-linear Ridge payout regressors for PMU.fr online bet families."""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from core.config import BASE_STAKES

_BET_TYPE_ALIASES: dict[str, str] = {
    "E_PICK5": "SUPER_PICK_5",
    "PICK5": "SUPER_PICK_5",
    "SUPER_PICK5": "SUPER_PICK_5",
}

_RANK_LABEL_ALIASES: dict[str, str] = {
    "HIT": "WIN",
    "WIN": "WIN",
    "GAGNANT": "WIN",
    "PLACE": "WIN",
    "ORDRE": "ORDRE",
    "DESORDRE": "DESORDRE",
    "BONUS_4SUR5": "BONUS_4SUR5",
    "BONUS4SUR5": "BONUS_4SUR5",
    "BONUS_3": "BONUS_3",
    "BONUS3": "BONUS_3",
}

_MAX_PAYOUT_CAPS: dict[tuple[str, str], float] = {
    ("E_SIMPLE_GAGNANT", "WIN"): 500.0,
    ("E_SIMPLE_PLACE", "WIN"): 150.0,
    ("E_COUPLE_GAGNANT", "WIN"): 5_000.0,
    ("E_COUPLE_PLACE", "WIN"): 1_500.0,
    ("E_DEUX_SUR_QUATRE", "WIN"): 2_000.0,
    ("E_QUINTE_PLUS", "ORDRE"): 250_000.0,
    ("E_QUINTE_PLUS", "DESORDRE"): 20_000.0,
    ("E_QUINTE_PLUS", "BONUS_4SUR5"): 1_000.0,
    ("E_QUINTE_PLUS", "BONUS_3"): 400.0,
    ("SUPER_PICK_5", "WIN"): 25_000.0,
}

_ODDS_MIN: float = 1.05
_ODDS_MAX: float = 500.0
_MAX_ENUM_SUBCOMBOS: int = 35


def _tier_combo_size(bet_type: str, rank_label: str) -> int:
    if bet_type in ("E_SIMPLE_GAGNANT", "E_SIMPLE_PLACE"):
        return 1
    if bet_type in ("E_COUPLE_GAGNANT", "E_COUPLE_PLACE", "E_DEUX_SUR_QUATRE"):
        return 2
    if bet_type == "E_QUINTE_PLUS":
        if rank_label == "BONUS_3":
            return 3
        if rank_label == "BONUS_4SUR5":
            return 4
        return 5
    if bet_type == "SUPER_PICK_5":
        return 5
    return 1


def _clean_valid_odds(odds: Sequence[float]) -> list[float]:
    out: list[float] = []
    for val in odds:
        if val is None:
            continue
        try:
            fval = float(val)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fval) and fval > 1.0:
            out.append(fval)
    return out


def _canonical_bet_type(bet_type: str) -> str:
    raw = str(bet_type).strip().upper()
    return _BET_TYPE_ALIASES.get(raw, raw)


def _canonical_rank_label(rank_label: str) -> str:
    raw = str(rank_label or "WIN").strip().upper()
    return _RANK_LABEL_ALIASES.get(raw, raw)


def _parse_combo_ids(raw_combo: Any) -> list[int]:
    if raw_combo is None:
        return []
    if isinstance(raw_combo, (list, tuple, np.ndarray)):
        out: list[int] = []
        for item in raw_combo:
            try:
                val = int(item)
            except (TypeError, ValueError):
                continue
            out.append(val)
        return out
    return []


def _extract_feature_vector(
    selection_odds: Sequence[float], nb_partants: int
) -> np.ndarray:
    """Compute `[log(mean_odds), mean(log(odds)), log(max_odds), log(nb_partants), mean(log(odds))^2]`."""
    arr = np.asarray(selection_odds, dtype=np.float64)
    arr = arr[np.isfinite(arr) & (arr > 1.0)]
    if arr.size == 0:
        arr = np.array([5.0], dtype=np.float64)
    clipped = np.clip(arr, _ODDS_MIN, _ODDS_MAX)
    log_odds = np.log(clipped)
    mean_log_odds = float(np.mean(log_odds))
    nb = max(int(nb_partants), 2)
    return np.array(
        [
            math.log(float(np.mean(clipped))),
            mean_log_odds,
            math.log(float(np.max(clipped))),
            math.log(float(nb)),
            mean_log_odds * mean_log_odds,
        ],
        dtype=np.float64,
    )


def _analytic_prior_payout(
    bet_type: str,
    rank_label: str,
    selection_odds: Sequence[float],
    nb_partants: int,
    discipline: str,
) -> float:
    """Analytical pari-mutuel fallback payout per 1 full base stake in EUR."""
    arr = np.asarray(selection_odds, dtype=np.float64)
    arr = arr[np.isfinite(arr) & (arr > 1.0)]
    if arr.size == 0:
        return float(BASE_STAKES.get(bet_type, 1.0))

    clipped = np.clip(arr, _ODDS_MIN, _ODDS_MAX)
    geomean_odds = float(np.exp(np.mean(np.log(clipped))))
    nb = max(int(nb_partants), 2)
    disc_scale = 1.02 if discipline == "PLAT" else 1.0

    if bet_type == "E_SIMPLE_GAGNANT":
        return float(max(1.0, float(arr[0])))

    if bet_type == "E_SIMPLE_PLACE":
        o = float(clipped[0])
        slope = 0.40 if nb <= 7 else 0.26
        return float(max(1.10, (1.0 + slope * (o - 1.0)) * disc_scale))

    if bet_type == "E_COUPLE_GAGNANT":
        val = 0.50 * (geomean_odds**2) * ((nb / 12.0) ** 0.12) * disc_scale
        return float(np.clip(val, 2.0, 5_000.0))

    if bet_type == "E_COUPLE_PLACE":
        val = (1.10 + 0.19 * (geomean_odds**2)) * ((nb / 12.0) ** 0.08) * disc_scale
        return float(np.clip(val, 1.40, 1_500.0))

    if bet_type == "E_DEUX_SUR_QUATRE":
        # Base stake is 3.0 EUR
        per_eur = (1.0 + 0.09 * (geomean_odds**1.85)) * ((nb / 14.0) ** 0.06) * disc_scale
        return float(np.clip(BASE_STAKES["E_DEUX_SUR_QUATRE"] * per_eur, 3.30, 2_000.0))

    if bet_type == "E_QUINTE_PLUS":
        # Base stake is 2.0 EUR
        base = BASE_STAKES["E_QUINTE_PLUS"]
        desordre = (
            base
            * 45.0
            * ((geomean_odds / 5.0) ** 2.6)
            * ((nb / 14.0) ** 0.8)
            * disc_scale
        )
        desordre = float(np.clip(desordre, 15.0, 15_000.0))
        if rank_label == "ORDRE":
            return float(np.clip(50.0 * desordre, 200.0, 250_000.0))
        if rank_label == "DESORDRE":
            return desordre
        if rank_label == "BONUS_4SUR5":
            b4 = (
                base
                * 4.5
                * ((geomean_odds / 5.0) ** 1.2)
                * ((nb / 14.0) ** 0.4)
                * disc_scale
            )
            return float(np.clip(b4, 3.0, 400.0))
        if rank_label == "BONUS_3":
            b3 = (
                base
                * 2.6
                * ((geomean_odds / 5.0) ** 0.9)
                * ((nb / 14.0) ** 0.3)
                * disc_scale
            )
            return float(np.clip(b3, 2.2, 150.0))
        return desordre

    if bet_type == "SUPER_PICK_5":
        # Base stake is 1.0 EUR
        val = (
            BASE_STAKES["SUPER_PICK_5"]
            * 65.0
            * ((geomean_odds / 5.0) ** 2.6)
            * ((nb / 14.0) ** 0.8)
            * disc_scale
        )
        return float(np.clip(val, 10.0, 20_000.0))

    return float(BASE_STAKES.get(bet_type, 1.0))


class OnlinePayoutEstimator:
    """Empirical log-linear Ridge estimator for PMU.fr online payouts per base stake.

    Fits one Ridge regression per ``(bet_type, rank_label)`` on historical ``T2``
    ``rapports-definitifs`` predicting ``log(payout_per_base_eur)`` from
    ``[log(mean_odds), mean(log(odds)), log(max_odds), log(nb_partants)]``.
    For ``E_SIMPLE_GAGNANT``, live/morning odds are returned directly.
    For sparse tiers with fewer than ``min_samples`` observations, falls back cleanly
    to analytical pari-mutuel priors.
    """

    def __init__(
        self,
        discipline: str,
        alpha: float = 1.0,
        min_samples: int = 15,
    ) -> None:
        self.discipline: str = str(discipline).strip().upper()
        self.alpha: float = float(alpha)
        self.min_samples: int = int(min_samples)
        self._models: dict[tuple[str, str], dict[str, Any]] = {}
        self.is_fitted: bool = False

    @property
    def fitted_tiers(self) -> frozenset[tuple[str, str]]:
        """Set of ``(bet_type, rank_label)`` pairs backed by fitted Ridge regressions."""
        return frozenset(self._models.keys())

    @classmethod
    def default_fallback(cls, discipline: str) -> OnlinePayoutEstimator:
        """Create an unfitted estimator using analytical pari-mutuel fallback priors."""
        return cls(discipline=discipline)

    def fit(
        self,
        races_t2: pd.DataFrame,
        participants_t2: pd.DataFrame,
        payouts_t2: pd.DataFrame,
    ) -> OnlinePayoutEstimator:
        """Fit per-tier log-linear Ridge regressions on historical T2 payouts."""
        self._models = {}
        if payouts_t2 is None or payouts_t2.empty or participants_t2 is None or participants_t2.empty:
            self.is_fitted = True
            return self

        # Identify discipline-matching race IDs
        valid_race_ids: set[str] | None = None
        nb_by_race: dict[str, int] = {}

        if races_t2 is not None and not races_t2.empty and "race_id" in races_t2.columns:
            races_sub = races_t2
            if "discipline" in races_sub.columns:
                races_sub = races_sub[
                    races_sub["discipline"].astype(str).str.upper() == self.discipline
                ]
            valid_race_ids = set(races_sub["race_id"].astype(str).tolist())
            for row in races_sub.itertuples(index=False):
                rid = str(getattr(row, "race_id"))
                nb_val = getattr(row, "nb_partants_effectifs", None)
                if nb_val is None or not np.isfinite(nb_val):
                    nb_val = getattr(row, "nb_partants_declares", None)
                if nb_val is None or not np.isfinite(nb_val):
                    nb_val = getattr(row, "nb_partants", None)
                if nb_val is not None and np.isfinite(nb_val) and int(nb_val) >= 2:
                    nb_by_race[rid] = int(nb_val)

        parts_sub = participants_t2
        if "discipline" in parts_sub.columns:
            parts_sub = parts_sub[
                parts_sub["discipline"].astype(str).str.upper() == self.discipline
            ]
        if valid_race_ids is not None and "race_id" in parts_sub.columns:
            parts_sub = parts_sub[parts_sub["race_id"].astype(str).isin(valid_race_ids)]

        if parts_sub.empty:
            self.is_fitted = True
            return self

        # Build (race_id, num_pmu) -> odds and race_id -> nb_partants / top finishers
        odds_lookup: dict[tuple[str, int], float] = {}
        race_counts: dict[str, int] = {}
        race_finishers: dict[str, list[tuple[int, float]]] = {}

        has_live = "cote_live" in parts_sub.columns
        has_matin = "cote_matin" in parts_sub.columns
        has_active = "cote_active" in parts_sub.columns
        has_eff = "nb_partants_effectifs" in parts_sub.columns
        has_rank = "ordre_arrivee" in parts_sub.columns

        for row in parts_sub.itertuples(index=False):
            rid = str(getattr(row, "race_id"))
            num_raw = getattr(row, "num_pmu", None)
            if num_raw is None or not np.isfinite(num_raw):
                continue
            num = int(num_raw)
            race_counts[rid] = race_counts.get(rid, 0) + 1

            if has_eff:
                nb_eff = getattr(row, "nb_partants_effectifs", None)
                if nb_eff is not None and np.isfinite(nb_eff) and int(nb_eff) >= 2:
                    nb_by_race[rid] = int(nb_eff)

            odds_val: float | None = None
            for col_present, col_name in (
                (has_live, "cote_live"),
                (has_active, "cote_active"),
                (has_matin, "cote_matin"),
            ):
                if col_present:
                    raw_o = getattr(row, col_name, None)
                    if raw_o is not None and np.isfinite(raw_o) and float(raw_o) > 1.0:
                        odds_val = float(raw_o)
                        break

            if odds_val is not None:
                odds_lookup[(rid, num)] = odds_val
                if has_rank:
                    rk = getattr(row, "ordre_arrivee", None)
                    if rk is not None and np.isfinite(rk) and int(rk) >= 1:
                        race_finishers.setdefault(rid, []).append((int(rk), odds_val))

        for rid, cnt in race_counts.items():
            if rid not in nb_by_race and cnt >= 2:
                nb_by_race[rid] = cnt

        if valid_race_ids is None:
            valid_race_ids = set(race_counts.keys())

        # Collect training samples per (bet_type, rank_label)
        grouped_x: dict[tuple[str, str], list[np.ndarray]] = {}
        grouped_y: dict[tuple[str, str], list[float]] = {}

        for row in payouts_t2.itertuples(index=False):
            rid = str(getattr(row, "race_id"))
            if rid not in valid_race_ids:
                continue
            bt = _canonical_bet_type(getattr(row, "bet_type", ""))
            if bt not in BASE_STAKES or bt == "E_SIMPLE_GAGNANT":
                continue
            rl = _canonical_rank_label(getattr(row, "rank_label", "WIN"))
            pay_raw = getattr(row, "payout_per_base_eur", None)
            if pay_raw is None or not np.isfinite(pay_raw) or float(pay_raw) <= 0.0:
                continue
            payout_eur = float(pay_raw)
            nb = nb_by_race.get(rid, 0)
            if nb < 2:
                continue

            combo_ids = _parse_combo_ids(getattr(row, "combinaison", None))
            sel_odds = [odds_lookup[(rid, num)] for num in combo_ids if (rid, num) in odds_lookup]

            # Fallback to top finishers if PMU omitted combination for a bonus tier
            if not sel_odds and rid in race_finishers:
                finishers = sorted(race_finishers[rid], key=lambda item: item[0])
                k_needed = 3 if rl == "BONUS_3" else (5 if bt in ("E_QUINTE_PLUS", "SUPER_PICK_5") else 2)
                sel_odds = [o for _, o in finishers[:k_needed]]

            if not sel_odds:
                continue

            feat = _extract_feature_vector(sel_odds, nb)
            key = (bt, rl)
            grouped_x.setdefault(key, []).append(feat)
            grouped_y.setdefault(key, []).append(math.log(max(payout_eur, 0.1)))

        for key, x_list in grouped_x.items():
            y_list = grouped_y[key]
            if len(y_list) < self.min_samples:
                continue
            x_mat = np.vstack(x_list)
            y_vec = np.asarray(y_list, dtype=np.float64)
            model = Ridge(alpha=self.alpha)
            model.fit(x_mat, y_vec)

            bt, rl = key
            base_floor = max(BASE_STAKES.get(bt, 1.0) * 0.5, 0.5)
            cap = _MAX_PAYOUT_CAPS.get(key, 50_000.0)
            log_min = math.log(base_floor)
            log_max = math.log(cap)

            self._models[key] = {
                "coef": [float(c) for c in model.coef_],
                "intercept": float(model.intercept_),
                "n_samples": int(len(y_list)),
                "log_min": float(log_min),
                "log_max": float(log_max),
            }

        self.is_fitted = True
        return self

    def _predict_single_combo(
        self,
        bt: str,
        rl: str,
        combo_odds: Sequence[float],
        nb_partants: int,
    ) -> float:
        if bt == "E_SIMPLE_GAGNANT":
            valid = _clean_valid_odds(combo_odds)
            if not valid:
                return float(BASE_STAKES["E_SIMPLE_GAGNANT"])
            return float(np.clip(valid[0], 1.0, _ODDS_MAX))

        key = (bt, rl)
        params = self._models.get(key)
        if params is not None:
            feat = _extract_feature_vector(combo_odds, nb_partants)
            coef = np.asarray(params["coef"], dtype=np.float64)
            # Backward-compatible with legacy 4-feature serialized payout models
            log_pred = float(params["intercept"]) + float(np.dot(coef, feat[: len(coef)]))
            log_pred = float(np.clip(log_pred, params["log_min"], params["log_max"]))
            return float(math.exp(log_pred))

        return _analytic_prior_payout(bt, rl, combo_odds, nb_partants, self.discipline)

    def estimate_payout(
        self,
        bet_type: str,
        selection_odds: Sequence[float],
        nb_partants: int,
        rank_label: str = "WIN",
    ) -> float:
        """Estimate expected payout in EUR per 1 full base stake, aligned to tier combo size."""
        bt = _canonical_bet_type(bet_type)
        rl = _canonical_rank_label(rank_label)

        if bt == "E_SIMPLE_GAGNANT":
            return self._predict_single_combo(bt, rl, selection_odds, nb_partants)

        valid_odds = _clean_valid_odds(selection_odds)
        k = _tier_combo_size(bt, rl)
        if len(valid_odds) <= k:
            return self._predict_single_combo(bt, rl, valid_odds, nb_partants)

        if math.comb(len(valid_odds), k) <= _MAX_ENUM_SUBCOMBOS:
            preds = [
                self._predict_single_combo(bt, rl, sub, nb_partants)
                for sub in itertools.combinations(valid_odds, k)
            ]
            return float(np.mean(preds))

        return self._predict_single_combo(
            bt, rl, sorted(valid_odds)[:k], nb_partants
        )

    def estimate_ticket_tier_payout(
        self,
        bet_type: str,
        rank_label: str,
        bases_odds: Sequence[float],
        associes_odds: Sequence[float],
        nb_partants: int,
    ) -> float:
        """Estimate payout per base stake over a ticket's constituent ``k``-horse subsets."""
        bt = _canonical_bet_type(bet_type)
        rl = _canonical_rank_label(rank_label)
        b_odds = _clean_valid_odds(bases_odds)
        a_odds = _clean_valid_odds(associes_odds)
        all_odds = b_odds + a_odds

        if bt in ("E_SIMPLE_GAGNANT", "E_SIMPLE_PLACE"):
            if not all_odds:
                return self._predict_single_combo(bt, rl, [], nb_partants)
            preds = [
                self._predict_single_combo(bt, rl, [o], nb_partants) for o in all_odds
            ]
            return float(np.mean(preds))

        if bt in ("E_COUPLE_GAGNANT", "E_COUPLE_PLACE", "E_DEUX_SUR_QUATRE"):
            if not a_odds:
                combos = list(itertools.combinations(b_odds, 2))
            elif not b_odds:
                combos = list(itertools.combinations(a_odds, 2))
            else:
                combos = [(b, a) for b in b_odds for a in a_odds]
            if not combos:
                return self.estimate_payout(bt, all_odds, nb_partants, rank_label=rl)
            if len(combos) <= _MAX_ENUM_SUBCOMBOS:
                preds = [
                    self._predict_single_combo(bt, rl, c, nb_partants) for c in combos
                ]
                return float(np.mean(preds))
            return self._predict_single_combo(
                bt, rl, sorted(all_odds)[:2], nb_partants
            )

        if bt in ("E_QUINTE_PLUS", "SUPER_PICK_5"):
            if not a_odds and len(b_odds) > 5:
                eff_b, eff_a = [], b_odds
            elif not b_odds and len(a_odds) >= 5:
                eff_b, eff_a = [], a_odds
            elif len(b_odds) == 5 and not a_odds:
                eff_b, eff_a = b_odds, []
            else:
                eff_b, eff_a = b_odds, a_odds

            k = _tier_combo_size(bt, rl)
            n_b = len(eff_b)
            n_a = len(eff_a)
            r = max(0, 5 - n_b)

            if n_b + n_a <= k or n_a < r:
                return self.estimate_payout(bt, all_odds, nb_partants, rank_label=rl)

            if k == 5:
                if math.comb(n_a, r) <= _MAX_ENUM_SUBCOMBOS:
                    preds = [
                        self._predict_single_combo(
                            bt, rl, tuple(eff_b) + tail, nb_partants
                        )
                        for tail in itertools.combinations(eff_a, r)
                    ]
                    return float(np.mean(preds))
                return self.estimate_payout(bt, all_odds, nb_partants, rank_label=rl)

            j_lo = max(0, k - r)
            j_hi = min(k, n_b)
            total_subsets = sum(
                math.comb(n_b, j) * math.comb(n_a, k - j)
                for j in range(j_lo, j_hi + 1)
                if k - j <= n_a
            )
            if total_subsets == 0:
                return self.estimate_payout(bt, all_odds, nb_partants, rank_label=rl)
            if total_subsets <= _MAX_ENUM_SUBCOMBOS:
                preds = [
                    self._predict_single_combo(bt, rl, b_sub + a_sub, nb_partants)
                    for j in range(j_lo, j_hi + 1)
                    if k - j <= n_a
                    for b_sub in itertools.combinations(eff_b, j)
                    for a_sub in itertools.combinations(eff_a, k - j)
                ]
                return float(np.mean(preds))
            return self.estimate_payout(bt, all_odds, nb_partants, rank_label=rl)

        return self.estimate_payout(bt, all_odds, nb_partants, rank_label=rl)

    def to_dict(self) -> dict[str, Any]:
        """Serialize estimator state to a JSON-compatible dict."""
        serialized_models = {
            f"{bt}::{rl}": params for (bt, rl), params in sorted(self._models.items())
        }
        return {
            "discipline": self.discipline,
            "alpha": float(self.alpha),
            "min_samples": int(self.min_samples),
            "is_fitted": bool(self.is_fitted),
            "models": serialized_models,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> OnlinePayoutEstimator:
        """Reconstruct estimator from a serialized dict."""
        est = cls(
            discipline=str(payload["discipline"]),
            alpha=float(payload.get("alpha", 1.0)),
            min_samples=int(payload.get("min_samples", 15)),
        )
        est.is_fitted = bool(payload.get("is_fitted", False))
        raw_models = payload.get("models") or {}
        for key_str, params in raw_models.items():
            bt, rl = key_str.split("::", 1)
            est._models[(bt, rl)] = {
                "coef": [float(x) for x in params["coef"]],
                "intercept": float(params["intercept"]),
                "n_samples": int(params["n_samples"]),
                "log_min": float(params["log_min"]),
                "log_max": float(params["log_max"]),
            }
        return est

    def save(self, path: Path | str) -> None:
        """Persist estimator to disk as JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path | str) -> OnlinePayoutEstimator:
        """Load estimator from a JSON file."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(payload)
