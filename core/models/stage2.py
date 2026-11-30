"""Stage 2 race-level conditional multinomial logit calibrator (PREPARATION & PRE_DEPART)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

_VALID_MODES: frozenset[str] = frozenset({"PREPARATION", "PRE_DEPART"})
_PROB_CLIP_MIN: float = 1e-6


def _stable_softmax(u: np.ndarray) -> np.ndarray:
    """Numerically stable softmax guaranteeing exact sum 1.0."""
    u_arr = np.asarray(u, dtype=np.float64)
    shifted = u_arr - float(np.max(u_arr))
    exp_u = np.exp(shifted)
    total = float(np.sum(exp_u))
    if not np.isfinite(total) or total <= 0.0:
        return np.full(len(u_arr), 1.0 / len(u_arr), dtype=np.float64)
    return exp_u / total


def _race_nll_and_grad(
    theta: np.ndarray,
    races_data: list[tuple[np.ndarray, np.ndarray]],
    l2_reg: float = 0.0,
) -> tuple[float, np.ndarray]:
    """Exact per-race conditional logit mean NLL and analytical gradient with optional L2 penalty.

    Each element of `races_data` is `(Z_r, w_r)` where:
      - `Z_r` has shape `(K_r, d)`
      - `w_r` has shape `(K_r,)` with non-negative weights summing to 1.0 (splits dead-heats).
    """
    n_races = len(races_data)
    d = len(theta)
    if n_races == 0:
        return 0.0, np.zeros(d, dtype=np.float64)

    total_nll = 0.0
    total_grad = np.zeros(d, dtype=np.float64)

    for Z_r, w_r in races_data:
        u = Z_r @ theta
        lse = float(logsumexp(u))
        log_p = u - lse
        p = np.exp(log_p)
        total_nll += lse - float(np.dot(w_r, u))
        total_grad += Z_r.T @ (p - w_r)

    mean_nll = total_nll / n_races
    mean_grad = total_grad / n_races

    if l2_reg > 0.0:
        mean_nll += 0.5 * l2_reg * float(np.dot(theta, theta))
        mean_grad = mean_grad + l2_reg * theta

    return float(mean_nll), mean_grad


def _fit_conditional_logit(
    races_data: list[tuple[np.ndarray, np.ndarray]],
    x0: np.ndarray,
    bounds: list[tuple[float | None, float | None]],
    l2_reg: float,
) -> np.ndarray:
    """Optimize per-race conditional multinomial logit via L-BFGS-B."""
    if not races_data:
        return np.asarray(x0, dtype=np.float64)

    res = minimize(
        fun=_race_nll_and_grad,
        x0=np.asarray(x0, dtype=np.float64),
        args=(races_data, l2_reg),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
    )
    return np.asarray(res.x, dtype=np.float64)


def _eval_mean_logloss(
    theta: np.ndarray, races_data: list[tuple[np.ndarray, np.ndarray]]
) -> float:
    """Evaluate unregularized mean race negative log-likelihood."""
    nll, _ = _race_nll_and_grad(theta, races_data, l2_reg=0.0)
    return float(nll)


def _extract_ordered_races(df: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    """Return `(race_id, sub_df)` pairs ordered chronologically by date when available."""
    date_col = None
    for candidate in ("date", "race_date"):
        if candidate in df.columns:
            date_col = candidate
            break

    grouped = list(df.groupby("race_id", sort=False))
    if date_col is not None:
        grouped.sort(
            key=lambda item: (str(item[1][date_col].iloc[0]), str(item[0]))
        )
    return [(str(rid), sub) for rid, sub in grouped]


def _winner_weights(sub: pd.DataFrame) -> np.ndarray | None:
    """Compute winner target weights summing to 1.0 (splitting dead-heats), or None if invalid."""
    if len(sub) < 2:
        return None
    ranks = pd.to_numeric(sub["ordre_arrivee"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    winners = ranks == 1.0
    n_winners = int(np.sum(winners))
    if n_winners == 0:
        return None
    w = np.zeros(len(sub), dtype=np.float64)
    w[winners] = 1.0 / float(n_winners)
    return w


class Stage2Calibrator:
    """Race-level conditional logit calibrator for PREPARATION and PRE_DEPART modes."""

    def __init__(
        self,
        discipline: str,
        *,
        l2_reg: float = 1e-4,
        n_cv_folds: int = 3,
    ) -> None:
        self.discipline: str = str(discipline).strip().upper()
        self.l2_reg: float = float(l2_reg)
        self.n_cv_folds: int = max(2, int(n_cv_folds))

        self.beta_1: float = 1.0
        self.gamma: list[float] = [1.0, 0.0]
        self.use_market_anchor: bool = False
        self.t2_metrics: dict[str, Any] = {}
        self.is_fitted: bool = False

    def fit(self, df_t2_oof: pd.DataFrame) -> Stage2Calibrator:
        """Fit PREPARATION scalar beta_1 and select/fit PRE_DEPART gamma via T2 grouped CV."""
        for req in ("race_id", "stage1_score", "ordre_arrivee"):
            if req not in df_t2_oof.columns:
                raise ValueError(f"Stage2Calibrator.fit requires column '{req}'.")

        ordered_races = _extract_ordered_races(df_t2_oof)

        prep_races: list[tuple[np.ndarray, np.ndarray]] = []
        pre_races_a: list[tuple[np.ndarray, np.ndarray]] = []
        pre_races_b: list[tuple[np.ndarray, np.ndarray]] = []

        has_pml_col = "proba_marche_live" in df_t2_oof.columns
        has_lrc_col = "log_ratio_cote" in df_t2_oof.columns

        for _, sub in ordered_races:
            w = _winner_weights(sub)
            if w is None:
                continue

            s = pd.to_numeric(sub["stage1_score"], errors="coerce").to_numpy(
                dtype=np.float64
            )
            if not np.all(np.isfinite(s)):
                continue

            prep_races.append((s.reshape(-1, 1), w))

            if has_pml_col:
                pml = pd.to_numeric(
                    sub["proba_marche_live"], errors="coerce"
                ).to_numpy(dtype=np.float64)
                if np.all(np.isfinite(pml)) and np.all(pml > 0.0):
                    if has_lrc_col:
                        lrc_raw = pd.to_numeric(
                            sub["log_ratio_cote"], errors="coerce"
                        ).to_numpy(dtype=np.float64)
                        # Missing morning odds (NaN log_ratio_cote) -> neutral 0.0 drift
                        # rather than dropping the race's valid live market probabilities.
                        lrc = np.where(np.isfinite(lrc_raw), lrc_raw, 0.0)
                    else:
                        lrc = np.zeros(len(s), dtype=np.float64)
                    log_pm = np.log(np.clip(pml, _PROB_CLIP_MIN, 1.0))
                    pre_races_a.append((np.column_stack([s, lrc]), w))
                    pre_races_b.append((np.column_stack([s, lrc, log_pm]), w))

        if not prep_races:
            raise ValueError(
                "Stage2Calibrator.fit found zero valid races with >=2 runners and a recorded winner."
            )

        # 1. Fit PREPARATION beta_1
        theta_prep = _fit_conditional_logit(
            prep_races,
            x0=np.array([1.0], dtype=np.float64),
            bounds=[(0.0, 20.0)],
            l2_reg=self.l2_reg,
        )
        self.beta_1 = float(theta_prep[0])
        prep_train_logloss = _eval_mean_logloss(theta_prep, prep_races)

        # 2. Evaluate PRE_DEPART Variant A (no market anchor) vs Variant B (with market anchor)
        n_pre = len(pre_races_a)
        bounds_a: list[tuple[float | None, float | None]] = [
            (0.0, 20.0),
            (-20.0, 20.0),
        ]
        bounds_b: list[tuple[float | None, float | None]] = [
            (0.0, 20.0),
            (-20.0, 20.0),
            (0.0, 20.0),
        ]

        cv_logloss_a: float | None = None
        cv_logloss_b: float | None = None
        pre_train_logloss: float | None = None
        actual_folds = 0

        if n_pre == 0:
            self.use_market_anchor = False
            self.gamma = [self.beta_1, 0.0]
        else:
            if n_pre >= 2:
                actual_folds = min(self.n_cv_folds, n_pre)
                indices = np.arange(n_pre)
                folds = [arr.tolist() for arr in np.array_split(indices, actual_folds)]

                oof_nll_a_sum = 0.0
                oof_nll_b_sum = 0.0
                oof_count = 0

                for val_idx in folds:
                    val_set = set(val_idx)
                    train_a = [
                        pre_races_a[i] for i in range(n_pre) if i not in val_set
                    ]
                    val_a = [pre_races_a[i] for i in val_idx]
                    train_b = [
                        pre_races_b[i] for i in range(n_pre) if i not in val_set
                    ]
                    val_b = [pre_races_b[i] for i in val_idx]

                    th_a = _fit_conditional_logit(
                        train_a,
                        x0=np.array([self.beta_1, 0.0], dtype=np.float64),
                        bounds=bounds_a,
                        l2_reg=self.l2_reg,
                    )
                    th_b = _fit_conditional_logit(
                        train_b,
                        x0=np.array([self.beta_1, 0.0, 0.5], dtype=np.float64),
                        bounds=bounds_b,
                        l2_reg=self.l2_reg,
                    )

                    oof_nll_a_sum += _eval_mean_logloss(th_a, val_a) * len(val_a)
                    oof_nll_b_sum += _eval_mean_logloss(th_b, val_b) * len(val_b)
                    oof_count += len(val_a)

                cv_logloss_a = float(oof_nll_a_sum / oof_count)
                cv_logloss_b = float(oof_nll_b_sum / oof_count)
                self.use_market_anchor = bool(cv_logloss_b < cv_logloss_a)
            else:
                self.use_market_anchor = False

            if self.use_market_anchor:
                theta_pre = _fit_conditional_logit(
                    pre_races_b,
                    x0=np.array([self.beta_1, 0.0, 0.5], dtype=np.float64),
                    bounds=bounds_b,
                    l2_reg=self.l2_reg,
                )
                pre_train_logloss = _eval_mean_logloss(theta_pre, pre_races_b)
            else:
                theta_pre = _fit_conditional_logit(
                    pre_races_a,
                    x0=np.array([self.beta_1, 0.0], dtype=np.float64),
                    bounds=bounds_a,
                    l2_reg=self.l2_reg,
                )
                pre_train_logloss = _eval_mean_logloss(theta_pre, pre_races_a)

            self.gamma = [float(x) for x in theta_pre]

        self.t2_metrics = {
            "n_races_prep": int(len(prep_races)),
            "n_races_predepart": int(n_pre),
            "prep_train_logloss": float(prep_train_logloss),
            "predepart_cv_logloss_no_anchor": cv_logloss_a,
            "predepart_cv_logloss_with_anchor": cv_logloss_b,
            "predepart_train_logloss": pre_train_logloss,
            "selected_variant": (
                "with_market_anchor" if self.use_market_anchor else "no_market_anchor"
            ),
            "cv_folds": int(actual_folds),
        }
        self.is_fitted = True
        return self

    def predict_probabilities(
        self, race_df: pd.DataFrame, mode: str
    ) -> pd.DataFrame:
        """Compute race-normalized `p_fondamentale` and (in PRE_DEPART) `p_predepart`."""
        if not self.is_fitted:
            raise RuntimeError("Stage2Calibrator has not been fitted yet.")
        mode_norm = str(mode).strip().upper()
        if mode_norm not in _VALID_MODES:
            raise ValueError(
                f"Invalid mode '{mode}'; expected one of {sorted(_VALID_MODES)}."
            )

        out = race_df.copy()
        if out.empty:
            out["p_fondamentale"] = pd.Series(dtype=np.float64)
            out["p_predepart"] = pd.Series(dtype=np.float64)
            return out

        for req in ("race_id", "stage1_score"):
            if req not in out.columns:
                raise ValueError(
                    f"Stage2Calibrator.predict_probabilities requires column '{req}'."
                )

        n_rows = len(out)
        p_fond = np.full(n_rows, np.nan, dtype=np.float64)
        p_pre = np.full(n_rows, np.nan, dtype=np.float64)

        has_pml_col = "proba_marche_live" in out.columns
        has_lrc_col = "log_ratio_cote" in out.columns

        # Group by positional indices so any arbitrary DataFrame index is preserved untouched
        pos_groups: dict[Any, list[int]] = {}
        for pos, rid in enumerate(out["race_id"].tolist()):
            pos_groups.setdefault(rid, []).append(pos)

        scores_all = pd.to_numeric(out["stage1_score"], errors="coerce").to_numpy(
            dtype=np.float64
        )
        lrc_all = (
            pd.to_numeric(out["log_ratio_cote"], errors="coerce").to_numpy(
                dtype=np.float64
            )
            if has_lrc_col
            else None
        )
        pml_all = (
            pd.to_numeric(out["proba_marche_live"], errors="coerce").to_numpy(
                dtype=np.float64
            )
            if has_pml_col
            else None
        )

        for pos_list in pos_groups.values():
            idx = np.asarray(pos_list, dtype=np.intp)
            s = scores_all[idx].copy()
            finite_s = np.isfinite(s)
            if not np.all(finite_s):
                fill_val = float(np.mean(s[finite_s])) if np.any(finite_s) else 0.0
                s[~finite_s] = fill_val

            p_f = _stable_softmax(self.beta_1 * s)
            p_fond[idx] = p_f

            if mode_norm == "PRE_DEPART":
                if not has_pml_col or pml_all is None:
                    p_pre[idx] = p_f
                    continue

                pml = pml_all[idx]
                live_valid = np.all(np.isfinite(pml)) and np.all(pml > 0.0)
                if not live_valid:
                    # Clean fallback to Stage 1 fundamental probabilities when live odds are missing
                    p_pre[idx] = p_f
                else:
                    if lrc_all is not None:
                        lrc_raw = lrc_all[idx]
                        lrc = np.where(np.isfinite(lrc_raw), lrc_raw, 0.0)
                    else:
                        lrc = np.zeros(len(idx), dtype=np.float64)

                    if self.use_market_anchor:
                        log_pm = np.log(np.clip(pml, _PROB_CLIP_MIN, 1.0))
                        u_pre = (
                            self.gamma[0] * s
                            + self.gamma[1] * lrc
                            + self.gamma[2] * log_pm
                        )
                    else:
                        u_pre = self.gamma[0] * s + self.gamma[1] * lrc
                    p_pre[idx] = _stable_softmax(u_pre)

        out["p_fondamentale"] = p_fond
        out["p_predepart"] = p_pre
        return out

    def save(self, path: Path | str) -> None:
        """Persist Stage2Calibrator parameters and T2 metrics as clean JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "discipline": self.discipline,
            "beta_1": float(self.beta_1),
            "gamma": [float(x) for x in self.gamma],
            "use_market_anchor": bool(self.use_market_anchor),
            "t2_metrics": self.t2_metrics,
            "l2_reg": float(self.l2_reg),
            "n_cv_folds": int(self.n_cv_folds),
            "is_fitted": bool(self.is_fitted),
        }
        target.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path | str) -> Stage2Calibrator:
        """Load Stage2Calibrator from JSON."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        obj = cls(
            discipline=str(payload["discipline"]),
            l2_reg=float(payload.get("l2_reg", 1e-4)),
            n_cv_folds=int(payload.get("n_cv_folds", 3)),
        )
        obj.beta_1 = float(payload["beta_1"])
        obj.gamma = [float(x) for x in payload["gamma"]]
        obj.use_market_anchor = bool(payload["use_market_anchor"])
        obj.t2_metrics = dict(payload.get("t2_metrics", {}))
        obj.is_fitted = bool(payload.get("is_fitted", True))
        return obj
