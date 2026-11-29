"""Stage 1 fundamental LightGBM LambdaRank model (strictly zero odds) + grouped TreeSHAP."""

from __future__ import annotations

import inspect
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from core.config import FORBIDDEN_STAGE1_COLS

RELEVANCE_MAP: dict[int, int] = {1: 5, 2: 3, 3: 2, 4: 1, 5: 1}
_FORBIDDEN_LOWER: frozenset[str] = frozenset(c.lower() for c in FORBIDDEN_STAGE1_COLS)


def _assert_no_forbidden_columns(feature_cols: Sequence[str]) -> None:
    """Raise ValueError if any Stage 1 feature column is a forbidden odds/market column."""
    bad = sorted(
        {col for col in feature_cols if str(col).strip().lower() in _FORBIDDEN_LOWER}
    )
    if bad:
        raise ValueError(f"Stage1Model received forbidden odds columns: {bad}")


def _map_relevance(series: pd.Series) -> np.ndarray:
    """Map finish order (`ordre_arrivee`) to graded LambdaRank relevance labels 0..5."""
    ranks = pd.to_numeric(series, errors="coerce")
    mapped = np.zeros(len(ranks), dtype=np.int32)
    arr = ranks.to_numpy(dtype=np.float64)
    for rank_val, rel in RELEVANCE_MAP.items():
        mapped[arr == float(rank_val)] = rel
    return mapped


def _format_value(val: Any) -> str:
    """Format a numeric feature value cleanly for French UI / FactorImpact display."""
    if val is None:
        return "N/A"
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return str(val)
    if not np.isfinite(fval):
        return "N/A"
    if abs(fval - round(fval)) < 1e-6:
        return str(int(round(fval)))
    return f"{fval:.2f}"


class Stage1Model:
    """Zero-odds fundamental LightGBM LambdaRank model with theme-grouped TreeSHAP."""

    def __init__(
        self,
        discipline: str,
        feature_cols: list[str],
        feature_groups: dict[str, str] | None = None,
        *,
        n_estimators: int = 150,
        learning_rate: float = 0.05,
        max_depth: int = 4,
        num_leaves: int = 15,
        min_child_samples: int | None = None,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_alpha: float = 1.0,
        reg_lambda: float = 5.0,
        random_state: int = 42,
    ) -> None:
        if not feature_cols:
            raise ValueError("Stage1Model requires at least one feature column.")
        _assert_no_forbidden_columns(feature_cols)

        self.discipline: str = str(discipline).strip().upper()
        self.feature_cols: list[str] = list(feature_cols)
        self.feature_groups: dict[str, str] = dict(feature_groups or {})

        self.n_estimators: int = int(n_estimators)
        self.learning_rate: float = float(learning_rate)
        self.max_depth: int = int(max_depth)
        self.num_leaves: int = int(num_leaves)
        self.min_child_samples: int | None = (
            int(min_child_samples) if min_child_samples is not None else None
        )
        self.subsample: float = float(subsample)
        self.colsample_bytree: float = float(colsample_bytree)
        self.reg_alpha: float = float(reg_alpha)
        self.reg_lambda: float = float(reg_lambda)
        self.random_state: int = int(random_state)

        self.model: lgb.LGBMRanker | None = None

    def _extract_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate zero-odds constraint and extract float64 feature matrix preserving row order."""
        _assert_no_forbidden_columns(self.feature_cols)
        missing = [c for c in self.feature_cols if c not in df.columns]
        if missing:
            raise ValueError(
                f"Stage1Model missing required feature columns in DataFrame: {missing}"
            )
        cols_dict = {
            c: pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64)
            for c in self.feature_cols
        }
        return pd.DataFrame(cols_dict, index=df.index)

    def _prepare_ranker_dataset(
        self, df: pd.DataFrame
    ) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        """Sort rows stably by `race_id`, filter to valid multi-runner races, and build (X, y, group)."""
        for req in ("race_id", "ordre_arrivee"):
            if req not in df.columns:
                raise ValueError(f"Stage1Model.fit requires column '{req}'.")

        race_sizes = df.groupby("race_id", sort=False)["race_id"].transform("size")
        valid_mask = race_sizes >= 2
        work = df.loc[valid_mask].copy()
        if work.empty:
            raise ValueError(
                "Stage1Model.fit requires at least one race with >= 2 runners."
            )

        # Stable sort by race_id so each query group is contiguous without disturbing caller df
        race_keys = work["race_id"].astype(str)
        order = np.argsort(race_keys.to_numpy(), kind="mergesort")
        work = work.iloc[order]
        race_keys_sorted = race_keys.iloc[order]

        X = self._extract_features(work)
        y = _map_relevance(work["ordre_arrivee"])
        groups = (
            race_keys_sorted.groupby(race_keys_sorted, sort=False)
            .size()
            .to_numpy(dtype=np.int32)
        )
        return X, y, groups

    def fit(
        self, df_t1: pd.DataFrame, valid_df: pd.DataFrame | None = None
    ) -> Stage1Model:
        """Fit LightGBM LambdaRank on T1 races (strictly zero odds columns)."""
        _assert_no_forbidden_columns(self.feature_cols)
        X_train, y_train, group_train = self._prepare_ranker_dataset(df_t1)

        eff_min_child = (
            self.min_child_samples
            if self.min_child_samples is not None
            else min(40, max(5, len(X_train) // 10))
        )

        self.model = lgb.LGBMRanker(
            objective="lambdarank",
            metric="ndcg",
            ndcg_eval_at=[1, 3, 5],
            label_gain=[0, 1, 2, 3, 4, 5],
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            num_leaves=self.num_leaves,
            min_child_samples=eff_min_child,
            subsample=self.subsample,
            subsample_freq=1,
            colsample_bytree=self.colsample_bytree,
            reg_alpha=self.reg_alpha,
            reg_lambda=self.reg_lambda,
            random_state=self.random_state,
            n_jobs=1,
            verbosity=-1,
        )

        fit_kwargs: dict[str, Any] = {"group": group_train}
        if valid_df is not None and not valid_df.empty:
            X_val, y_val, group_val = self._prepare_ranker_dataset(valid_df)
            fit_params = inspect.signature(lgb.LGBMRanker.fit).parameters
            if "eval_X" in fit_params and "eval_y" in fit_params:
                fit_kwargs["eval_X"] = (X_val,)
                fit_kwargs["eval_y"] = (y_val,)
            else:
                fit_kwargs["eval_set"] = [(X_val, y_val)]
            fit_kwargs["eval_group"] = [group_val]
            fit_kwargs["callbacks"] = [
                lgb.early_stopping(stopping_rounds=30, verbose=False)
            ]

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, module="lightgbm")
            self.model.fit(X_train, y_train, **fit_kwargs)

        return self

    def predict_scores(self, df: pd.DataFrame) -> np.ndarray:
        """Predict raw Stage 1 ranking scores preserving the exact input row order."""
        _assert_no_forbidden_columns(self.feature_cols)
        if self.model is None:
            raise RuntimeError("Stage1Model has not been fitted yet.")
        if df.empty:
            return np.empty(0, dtype=np.float64)

        X = self._extract_features(df)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, module="lightgbm")
            scores = self.model.predict(X)
        return np.asarray(scores, dtype=np.float64)

    def explain_race(
        self, race_df: pd.DataFrame, top_k: int = 3
    ) -> dict[int, tuple[list[dict[str, Any]], list[dict[str, Any]]]]:
        """Compute TreeSHAP attributions grouped by French theme labels for each `num_pmu`."""
        _assert_no_forbidden_columns(self.feature_cols)
        if self.model is None:
            raise RuntimeError("Stage1Model has not been fitted yet.")
        if race_df.empty:
            return {}
        if "num_pmu" not in race_df.columns:
            raise ValueError("Stage1Model.explain_race requires column 'num_pmu'.")

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            warnings.filterwarnings("ignore", category=FutureWarning)
            import shap

            X = self._extract_features(race_df)
            explainer = shap.TreeExplainer(self.model.booster_)
            raw_shap = explainer.shap_values(X)

        if isinstance(raw_shap, list):
            shap_matrix = np.asarray(raw_shap[0], dtype=np.float64)
        else:
            shap_matrix = np.asarray(raw_shap, dtype=np.float64)
        if shap_matrix.ndim == 1:
            shap_matrix = shap_matrix.reshape(1, -1)

        # Count how many features map to each theme so value display stays clear
        theme_feature_counts: dict[str, int] = {}
        for col in self.feature_cols:
            theme = self.feature_groups.get(col, col)
            theme_feature_counts[theme] = theme_feature_counts.get(theme, 0) + 1

        X_values = X.to_numpy(dtype=np.float64)
        num_pmus = race_df["num_pmu"].to_numpy()
        explanations: dict[int, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}

        for row_idx in range(len(race_df)):
            num_pmu = int(num_pmus[row_idx])
            group_totals: dict[str, float] = {}
            group_dominant: dict[str, tuple[float, str, float]] = {}

            for feat_idx, col in enumerate(self.feature_cols):
                theme = self.feature_groups.get(col, col)
                s_val = float(shap_matrix[row_idx, feat_idx])
                raw_val = float(X_values[row_idx, feat_idx])
                group_totals[theme] = group_totals.get(theme, 0.0) + s_val

                abs_s = abs(s_val)
                prev = group_dominant.get(theme)
                if prev is None or abs_s > prev[0]:
                    group_dominant[theme] = (abs_s, col, raw_val)

            positives: list[dict[str, Any]] = []
            negatives: list[dict[str, Any]] = []
            for theme, total_impact in group_totals.items():
                if total_impact == 0.0:
                    continue
                _, dom_col, dom_val = group_dominant[theme]
                formatted_val = _format_value(dom_val)
                if theme_feature_counts.get(theme, 1) > 1:
                    value_display = f"{dom_col}: {formatted_val}"
                else:
                    value_display = formatted_val

                entry: dict[str, Any] = {
                    "feature_group": theme,
                    "label": theme,
                    "value": value_display,
                    "value_display": value_display,
                    "impact": float(total_impact),
                }
                if total_impact > 0.0:
                    positives.append(entry)
                else:
                    negatives.append(entry)

            positives.sort(key=lambda d: d["impact"], reverse=True)
            negatives.sort(key=lambda d: d["impact"])
            explanations[num_pmu] = (positives[:top_k], negatives[:top_k])

        return explanations

    def save(self, path: Path | str) -> None:
        """Persist fitted Stage1Model artifact via joblib."""
        _assert_no_forbidden_columns(self.feature_cols)
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, target)

    @classmethod
    def load(cls, path: Path | str) -> Stage1Model:
        """Load persisted Stage1Model artifact and re-verify zero-odds constraint."""
        obj = joblib.load(Path(path))
        if not isinstance(obj, cls):
            raise TypeError(f"Expected Stage1Model artifact, got {type(obj).__name__}.")
        _assert_no_forbidden_columns(obj.feature_cols)
        return obj
