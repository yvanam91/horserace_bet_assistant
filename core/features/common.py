"""Point-in-time common feature engineering and Turfin domain alert tagging."""

from __future__ import annotations

import json
import math
import re
import unicodedata
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

from core.config import TURFIN_INSIGHTS_PATH

_YEAR_MARKER_RE = re.compile(r"\(\d+\)")
_MUSIQUE_TOKEN_RE = re.compile(r"([0-9]|[DATRPF])([amphsco])?")
_INEDIT_RE = re.compile(r"^INEDITE?\b")

_RECENCY_WEIGHTS = np.array([1.0, 0.8, 0.65, 0.5, 0.35], dtype=float)

# Empirical Bayes priors for rolling human win / top-3 place rates
_PRIOR_WIN = 0.10
_PRIOR_PLACE = 0.28
_SMOOTH_DRIVER = 20.0
_SMOOTH_TRAINER = 20.0
_SMOOTH_PAIR = 10.0
_SMOOTH_HIPPO_DRIVER = 10.0

COMMON_STAGE1_FEATURES: list[str] = [
    # Forme récente (musique + past perfs)
    "musique_score_5",
    "musique_score_5_zscore",
    "musique_score_5_rank_pct",
    "musique_podium_rate_5",
    "musique_win_rate_5",
    "musique_last_rank",
    "musique_trend",
    "musique_n_runs",
    "is_debutant",
    "jours_repos",
    # Classe & gains
    "gains_par_course",
    "gains_par_course_zscore",
    "gains_par_course_rank_pct",
    "log_gains_carriere",
    "gains_annee_en_cours",
    "career_win_rate",
    "career_win_rate_zscore",
    "career_win_rate_rank_pct",
    "career_place_rate",
    "nb_courses_courues",
    "allocation_ratio",
    "log_allocation",
    # Humains (point-in-time strict date < race_date)
    "driver_win_rate_hist",
    "driver_win_rate_hist_zscore",
    "driver_win_rate_hist_rank_pct",
    "driver_place_rate_hist",
    "trainer_win_rate_hist",
    "trainer_win_rate_hist_zscore",
    "trainer_win_rate_hist_rank_pct",
    "trainer_place_rate_hist",
    "pair_win_rate_hist",
    "hippo_driver_win_rate_hist",
    # Contexte course & profil cheval
    "nb_partants_effectifs",
    "distance",
    "age",
    "is_quinte",
    "is_pick5",
]

COMMON_FEATURE_GROUPS: dict[str, str] = {
    "musique_score_5": "Forme récente",
    "musique_score_5_zscore": "Forme récente",
    "musique_score_5_rank_pct": "Forme récente",
    "musique_podium_rate_5": "Forme récente",
    "musique_win_rate_5": "Forme récente",
    "musique_last_rank": "Forme récente",
    "musique_trend": "Forme récente",
    "musique_n_runs": "Forme récente",
    "is_debutant": "Forme récente",
    "jours_repos": "Délai de repos",
    "gains_par_course": "Classe & gains",
    "gains_par_course_zscore": "Classe & gains",
    "gains_par_course_rank_pct": "Classe & gains",
    "log_gains_carriere": "Classe & gains",
    "gains_annee_en_cours": "Classe & gains",
    "career_win_rate": "Classe & gains",
    "career_win_rate_zscore": "Classe & gains",
    "career_win_rate_rank_pct": "Classe & gains",
    "career_place_rate": "Classe & gains",
    "nb_courses_courues": "Classe & gains",
    "allocation_ratio": "Classe & gains",
    "log_allocation": "Contexte course",
    "driver_win_rate_hist": "Driver / Jockey",
    "driver_win_rate_hist_zscore": "Driver / Jockey",
    "driver_win_rate_hist_rank_pct": "Driver / Jockey",
    "driver_place_rate_hist": "Driver / Jockey",
    "trainer_win_rate_hist": "Entraîneur",
    "trainer_win_rate_hist_zscore": "Entraîneur",
    "trainer_win_rate_hist_rank_pct": "Entraîneur",
    "trainer_place_rate_hist": "Entraîneur",
    "pair_win_rate_hist": "Duo driver × entraîneur",
    "hippo_driver_win_rate_hist": "Affinité hippodrome",
    "nb_partants_effectifs": "Contexte course",
    "distance": "Contexte course",
    "age": "Profil cheval",
    "is_quinte": "Contexte course",
    "is_pick5": "Contexte course",
}


def _safe_float(value: Any) -> float:
    if value is None:
        return math.nan
    try:
        out = float(value)
    except (TypeError, ValueError):
        return math.nan
    return out if math.isfinite(out) else math.nan


def _numeric_series(df: pd.DataFrame, col: str, default: float = np.nan) -> pd.Series:
    if col not in df.columns:
        return pd.Series(default, index=df.index, dtype=float)
    return pd.to_numeric(df[col], errors="coerce").astype(float)


def _string_series(df: pd.DataFrame, col: str, default: str = "") -> pd.Series:
    if col not in df.columns:
        return pd.Series(default, index=df.index, dtype=object)
    return df[col].fillna(default).astype(str).str.strip()


def _token_score_and_rank(code: str) -> tuple[float, float, bool]:
    """Map a single PMU musique code to (score, numeric_rank, is_disq)."""
    if code.isdigit():
        digit = int(code)
        if digit == 0:
            return 0.2, 10.0, False
        if digit == 1:
            return 10.0, 1.0, False
        if digit == 2:
            return 7.0, 2.0, False
        if digit == 3:
            return 5.0, 3.0, False
        if digit == 4:
            return 3.5, 4.0, False
        if digit == 5:
            return 2.5, 5.0, False
        return max(0.5, 2.0 - 0.3 * (digit - 6)), float(digit), False
    return 0.0, 12.0, code == "D"


def _empty_musique_metrics() -> dict[str, float]:
    """Return canonical debutant musique metrics with zero runs and zero disqualifications."""
    return {
        "musique_score_5": np.nan,
        "musique_podium_rate_5": np.nan,
        "musique_win_rate_5": np.nan,
        "musique_last_rank": np.nan,
        "musique_trend": np.nan,
        "musique_n_runs": 0.0,
        "musique_disq_rate_5": 0.0,
        "musique_disq_rate_career": 0.0,
    }


def parse_musique(musique: str | None) -> dict[str, float]:
    """Parse a PMU French musique string into recency-weighted form metrics."""
    if not musique or not isinstance(musique, str):
        return _empty_musique_metrics()

    cleaned = _YEAR_MARKER_RE.sub("", musique.strip()).strip()
    if not cleaned:
        return _empty_musique_metrics()

    ascii_upper = (
        "".join(
            ch
            for ch in unicodedata.normalize("NFKD", cleaned)
            if not unicodedata.combining(ch)
        )
        .strip()
        .upper()
    )
    if _INEDIT_RE.match(ascii_upper):
        return _empty_musique_metrics()

    tokens = [m.group(1) for m in _MUSIQUE_TOKEN_RE.finditer(cleaned)]
    if not tokens:
        return _empty_musique_metrics()

    parsed = [_token_score_and_rank(tok) for tok in tokens]
    scores = np.array([p[0] for p in parsed], dtype=float)
    ranks = np.array([p[1] for p in parsed], dtype=float)
    disqs = np.array([1.0 if p[2] else 0.0 for p in parsed], dtype=float)

    n_recent = min(5, len(parsed))
    recent_scores = scores[:n_recent]
    recent_ranks = ranks[:n_recent]
    recent_disqs = disqs[:n_recent]
    weights = _RECENCY_WEIGHTS[:n_recent]

    score_5 = float(np.dot(recent_scores, weights) / weights.sum())
    podium_rate_5 = float(np.mean(recent_ranks <= 3.0))
    win_rate_5 = float(np.mean(recent_ranks == 1.0))
    disq_rate_5 = float(np.mean(recent_disqs))
    disq_rate_career = float(np.mean(disqs))

    if n_recent >= 3:
        trend = float(np.mean(recent_scores[:2]) - np.mean(recent_scores[2:]))
    elif n_recent == 2:
        trend = float(recent_scores[0] - recent_scores[1])
    else:
        trend = np.nan

    return {
        "musique_score_5": score_5,
        "musique_podium_rate_5": podium_rate_5,
        "musique_win_rate_5": win_rate_5,
        "musique_last_rank": float(ranks[0]),
        "musique_trend": trend,
        "musique_n_runs": float(len(parsed)),
        "musique_disq_rate_5": disq_rate_5,
        "musique_disq_rate_career": disq_rate_career,
    }


def add_intrarace_relative_features(
    df: pd.DataFrame,
    cols: list[str],
    ascending_cols: set[str] | None = None,
) -> pd.DataFrame:
    """Add intra-race z-scores and percentile ranks grouped by ``race_id``."""
    asc_set = ascending_cols if ascending_cols is not None else set(cols)
    for col in cols:
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce").astype(float)
        grouped = series.groupby(df["race_id"])
        mean = grouped.transform("mean")
        std = grouped.transform("std", ddof=0)

        valid_val = series.notna()
        valid_std = valid_val & std.notna() & (std > 1e-12)
        safe_std = np.where(valid_std, std, 1.0)
        zscore = np.where(
            valid_val,
            np.where(valid_std, (series - mean) / safe_std, 0.0),
            np.nan,
        )
        df[f"{col}_zscore"] = zscore.astype(float)
        df[f"{col}_rank_pct"] = grouped.rank(
            pct=True, ascending=(col in asc_set)
        ).astype(float)
    return df


def _prepare_point_in_time_past_perfs(
    df: pd.DataFrame, past_perfs_df: pd.DataFrame | None
) -> pd.DataFrame:
    """Filter ``past_perfs_df`` to strictly prior performances and sort by ``perf_idx``."""
    if past_perfs_df is None or past_perfs_df.empty:
        return pd.DataFrame()
    if "race_id" not in past_perfs_df.columns or "num_pmu" not in past_perfs_df.columns:
        return pd.DataFrame()

    pp = past_perfs_df.copy()
    if "date_perf" in pp.columns and "date" in df.columns:
        race_dates = (
            df[["race_id", "date"]]
            .drop_duplicates(subset=["race_id"])
            .rename(columns={"date": "_race_date"})
        )
        pp = pp.merge(race_dates, on="race_id", how="left")
        perf_dt = pd.to_datetime(pp["date_perf"], errors="coerce")
        race_dt = pd.to_datetime(pp["_race_date"], errors="coerce")
        keep = perf_dt.isna() | race_dt.isna() | (perf_dt < race_dt)
        pp = pp.loc[keep].drop(columns=["_race_date"])

    if "perf_idx" in pp.columns:
        pp = pp.sort_values(["race_id", "num_pmu", "perf_idx"], kind="mergesort")
    else:
        pp = pp.sort_values(["race_id", "num_pmu"], kind="mergesort")
    return pp


def _build_outcome_source(
    participants_df: pd.DataFrame, history_df: pd.DataFrame | None
) -> pd.DataFrame:
    """Assemble deduplicated historical outcomes for strict ``date < race_date`` aggregation."""
    frames: list[pd.DataFrame] = []

    if history_df is not None and not history_df.empty:
        h = history_df.copy()
        h["_from_history"] = True
        frames.append(h)

    p = participants_df.copy()
    p["_from_history"] = False
    frames.append(p)

    cols_needed = [
        "race_id",
        "date",
        "discipline",
        "hippodrome",
        "num_pmu",
        "driver_jockey",
        "entraineur",
        "ordre_arrivee",
        "_from_history",
    ]
    normalized_frames: list[pd.DataFrame] = []
    for frame in frames:
        sub = pd.DataFrame(index=frame.index)
        for col in cols_needed:
            if col in frame.columns:
                sub[col] = frame[col]
            else:
                sub[col] = np.nan
        normalized_frames.append(sub)

    combined = pd.concat(normalized_frames, ignore_index=True)
    # Prefer history rows over participants rows when the same (race_id, num_pmu) appears in both
    combined = combined.sort_values("_from_history", ascending=False, kind="mergesort")
    combined = combined.drop_duplicates(subset=["race_id", "num_pmu"], keep="first")

    ordre = pd.to_numeric(combined["ordre_arrivee"], errors="coerce")
    has_race_outcome = ordre.notna().groupby(combined["race_id"]).transform("any")
    finished = combined["_from_history"].astype(bool) | has_race_outcome
    combined = combined.loc[finished].copy()

    ordre_clean = pd.to_numeric(combined["ordre_arrivee"], errors="coerce")
    combined["_is_win"] = (ordre_clean == 1).astype(float)
    combined["_is_place"] = ((ordre_clean >= 1) & (ordre_clean <= 3)).astype(float)
    combined["_date_dt"] = pd.to_datetime(combined["date"], errors="coerce").astype(
        "datetime64[ns]"
    )
    combined = combined.loc[combined["_date_dt"].notna()].copy()
    return combined


def _compute_strict_pit_rates(
    target_df: pd.DataFrame,
    source_df: pd.DataFrame,
    key_series_target: pd.Series,
    key_series_source: pd.Series,
    smoothing: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Bayesian-smoothed win/place rates strictly using ``source_date < target_date``."""
    n_rows = len(target_df)
    win_rates = np.full(n_rows, _PRIOR_WIN, dtype=float)
    place_rates = np.full(n_rows, _PRIOR_PLACE, dtype=float)
    if n_rows == 0 or source_df.empty:
        return win_rates, place_rates

    target_dates = pd.to_datetime(target_df["date"], errors="coerce").astype(
        "datetime64[ns]"
    )
    valid_target = target_dates.notna() & (key_series_target != "")
    if not valid_target.any():
        return win_rates, place_rates

    valid_source = source_df["_date_dt"].notna() & (key_series_source != "")
    if not valid_source.any():
        return win_rates, place_rates

    src = pd.DataFrame(
        {
            "_key": key_series_source.loc[valid_source].to_numpy(),
            "_date_dt": source_df.loc[valid_source, "_date_dt"].to_numpy(),
            "_n": np.ones(int(valid_source.sum()), dtype=float),
            "_wins": source_df.loc[valid_source, "_is_win"].to_numpy(),
            "_places": source_df.loc[valid_source, "_is_place"].to_numpy(),
        }
    )
    daily = (
        src.groupby(["_key", "_date_dt"], as_index=False)[["_n", "_wins", "_places"]]
        .sum()
        .sort_values(["_key", "_date_dt"], kind="mergesort")
    )
    daily[["_cum_n", "_cum_wins", "_cum_places"]] = daily.groupby("_key")[
        ["_n", "_wins", "_places"]
    ].cumsum()
    daily = daily[["_key", "_date_dt", "_cum_n", "_cum_wins", "_cum_places"]].sort_values(
        "_date_dt", kind="mergesort"
    )

    tgt_positions = np.flatnonzero(valid_target.to_numpy())
    tgt = pd.DataFrame(
        {
            "_pos": tgt_positions,
            "_key": key_series_target.iloc[tgt_positions].to_numpy(),
            "_date_dt": target_dates.iloc[tgt_positions].to_numpy(),
        }
    ).sort_values("_date_dt", kind="mergesort")

    # allow_exact_matches=False mathematically enforces daily._date_dt < tgt._date_dt
    merged = pd.merge_asof(
        tgt,
        daily,
        on="_date_dt",
        by="_key",
        direction="backward",
        allow_exact_matches=False,
    )

    cum_n = merged["_cum_n"].fillna(0.0).to_numpy(dtype=float)
    cum_wins = merged["_cum_wins"].fillna(0.0).to_numpy(dtype=float)
    cum_places = merged["_cum_places"].fillna(0.0).to_numpy(dtype=float)
    positions = merged["_pos"].to_numpy(dtype=int)

    win_rates[positions] = (cum_wins + smoothing * _PRIOR_WIN) / (cum_n + smoothing)
    place_rates[positions] = (cum_places + smoothing * _PRIOR_PLACE) / (
        cum_n + smoothing
    )
    return win_rates, place_rates


def _make_entity_key(
    df: pd.DataFrame, cols: list[str], include_discipline: bool = True
) -> pd.Series:
    parts: list[pd.Series] = []
    for col in cols:
        parts.append(_string_series(df, col).str.upper())
    non_empty = parts[0] != ""
    for part in parts[1:]:
        non_empty = non_empty & (part != "")

    joined = parts[0]
    for part in parts[1:]:
        joined = joined + "||" + part

    if include_discipline:
        disc = _string_series(df, "discipline").str.upper()
        joined = disc + "::" + joined

    return joined.where(non_empty, "")


def _add_market_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add safe normalized market probabilities and odds drift (excluded from Stage 1)."""
    cote_matin = _numeric_series(df, "cote_matin")
    cote_live = _numeric_series(df, "cote_live")
    df["cote_matin"] = cote_matin
    df["cote_live"] = cote_live

    for odds_series, out_col in (
        (cote_matin, "proba_marche_matin"),
        (cote_live, "proba_marche_live"),
    ):
        valid = np.isfinite(odds_series.to_numpy()) & (odds_series.to_numpy() > 1.0)
        safe_odds = np.where(valid, odds_series.to_numpy(), 1.0)
        raw_prob = pd.Series(
            np.where(valid, 1.0 / safe_odds, np.nan), index=df.index, dtype=float
        )
        race_sum = raw_prob.groupby(df["race_id"]).transform("sum", min_count=1)
        valid_sum = raw_prob.notna() & race_sum.notna() & (race_sum > 0.0)
        safe_sum = np.where(valid_sum, race_sum.to_numpy(), 1.0)
        df[out_col] = np.where(
            valid_sum, raw_prob.to_numpy() / safe_sum, np.nan
        ).astype(float)

    both_valid = (
        np.isfinite(cote_matin.to_numpy())
        & (cote_matin.to_numpy() > 1.0)
        & np.isfinite(cote_live.to_numpy())
        & (cote_live.to_numpy() > 1.0)
    )
    safe_matin = np.where(both_valid, cote_matin.to_numpy(), 1.0)
    safe_live = np.where(both_valid, cote_live.to_numpy(), 1.0)
    ratio = safe_live / safe_matin

    df["variation_cote"] = np.where(
        both_valid, (safe_live - safe_matin) / safe_matin, np.nan
    ).astype(float)
    df["log_ratio_cote"] = np.where(
        both_valid, np.log(np.where(both_valid, ratio, 1.0)), np.nan
    ).astype(float)
    return df


@lru_cache(maxsize=1)
def _load_turfin_verdicts() -> dict[str, str]:
    """Load concise study verdicts from ``TURFIN_INSIGHTS_PATH`` keyed by ``etude_id``."""
    verdicts: dict[str, str] = {}
    if not TURFIN_INSIGHTS_PATH.exists():
        return verdicts
    try:
        payload = json.loads(TURFIN_INSIGHTS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return verdicts
    for etude in payload.get("etudes") or []:
        if isinstance(etude, dict) and etude.get("id") and etude.get("verdict_en_une_phrase"):
            verdicts[str(etude["id"])] = str(etude["verdict_en_une_phrase"])
    return verdicts


def tag_turfin_alerts(row: dict[str, Any], discipline: str) -> list[dict[str, Any]]:
    """Emit structured Turfin domain & market alerts compatible with ``RunnerAlert``."""
    disc = str(discipline or row.get("discipline") or "").strip().upper()
    verdicts = _load_turfin_verdicts()
    alerts: list[dict[str, Any]] = []

    ferrure_transition = str(row.get("ferrure_transition") or "").strip().upper()
    avis = str(row.get("avis_entraineur") or "").strip().upper()
    cote_matin = _safe_float(row.get("cote_matin"))
    cote_live = _safe_float(row.get("cote_live"))
    variation = _safe_float(row.get("variation_cote"))

    if math.isnan(variation) and cote_matin > 1.0 and cote_live > 1.0:
        variation = (cote_live - cote_matin) / cote_matin

    if disc == "ATTELE":
        if ferrure_transition == "REFERRE_APRES_D4":
            alerts.append(
                {
                    "code": "REFERRE_APRES_D4",
                    "label": "Referré après D4",
                    "severity": "negative",
                    "etude_id": "referre",
                    "message": verdicts.get(
                        "referre",
                        "Signal négatif majeur : trotteur qui remet ses fers après une sortie D4.",
                    ),
                }
            )
        if avis == "NEGATIF":
            alerts.append(
                {
                    "code": "AVIS_ENTRAINEUR_NEGATIF",
                    "label": "Avis entraîneur négatif",
                    "severity": "negative",
                    "etude_id": "avis-entraineur",
                    "message": verdicts.get(
                        "avis-entraineur",
                        "Critère d'élimination fiable : avis négatif de l'entraîneur au trot.",
                    ),
                }
            )
        if ferrure_transition == "D4_1RE_FOIS" and (
            (not math.isnan(cote_matin) and cote_matin > 15.0)
            or (not math.isnan(cote_live) and cote_live > 15.0)
        ):
            alerts.append(
                {
                    "code": "D4_1RE_FOIS_OUTSIDER",
                    "label": "D4 1re fois (outsider)",
                    "severity": "positive",
                    "etude_id": "deferre",
                    "message": verdicts.get(
                        "deferre",
                        "Signal positif fort : déferré des 4 pieds pour la 1re fois à cote > 15.",
                    ),
                }
            )
        if avis == "POSITIF":
            alerts.append(
                {
                    "code": "AVIS_POSITIF_PRICED_IN",
                    "label": "Avis positif déjà intégré",
                    "severity": "warning",
                    "etude_id": "avis-entraineur",
                    "message": verdicts.get(
                        "avis-entraineur",
                        "Prudence : l'avis positif au trot est généralement déjà intégré dans la cote au départ.",
                    ),
                }
            )

    if not math.isnan(variation):
        if variation >= 0.30:
            alerts.append(
                {
                    "code": "HAUSSE_COTE_30PCT",
                    "label": "Hausse de cote ≥ 30 %",
                    "severity": "negative",
                    "etude_id": "cote-qui-baisse",
                    "message": verdicts.get(
                        "cote-qui-baisse",
                        "Signal négatif de marché : dérive haussière de la cote ≥ +30 % depuis le matin.",
                    ),
                }
            )
        elif variation <= -0.30:
            alerts.append(
                {
                    "code": "CHUTE_COTE_30PCT",
                    "label": "Chute de cote ≥ 30 %",
                    "severity": "positive",
                    "etude_id": "cote-qui-baisse",
                    "message": verdicts.get(
                        "cote-qui-baisse",
                        "Signal positif de marché : forte baisse de cote ≥ 30 % depuis le matin.",
                    ),
                }
            )

    return alerts


_ALERT_RELEVANT_COLS: tuple[str, ...] = (
    "discipline",
    "ferrure_transition",
    "avis_entraineur",
    "cote_matin",
    "cote_live",
    "variation_cote",
)


def attach_alerts_column(df: pd.DataFrame, discipline: str | None = None) -> pd.DataFrame:
    """Compute and attach the ``alerts`` list column for each row in ``df``."""
    if df.empty:
        df["alerts"] = pd.Series(dtype=object)
        return df
    cols = [col for col in _ALERT_RELEVANT_COLS if col in df.columns]
    records = (
        df[cols].to_dict(orient="records")
        if cols
        else [{} for _ in range(len(df))]
    )
    df["alerts"] = [
        tag_turfin_alerts(rec, discipline or str(rec.get("discipline") or ""))
        for rec in records
    ]
    return df


def build_common_features(
    participants_df: pd.DataFrame,
    past_perfs_df: pd.DataFrame | None,
    history_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build point-in-time common features shared across ATTELE and PLAT disciplines."""
    df = participants_df.copy()
    if df.empty:
        for col in COMMON_STAGE1_FEATURES + [
            "musique_disq_rate_5",
            "musique_disq_rate_career",
            "proba_marche_matin",
            "proba_marche_live",
            "variation_cote",
            "log_ratio_cote",
            "alerts",
        ]:
            if col not in df.columns:
                df[col] = pd.Series(dtype=float if col != "alerts" else object)
        return df

    # 1. Context columns with safe defaults
    if "nb_partants_effectifs" not in df.columns:
        df["nb_partants_effectifs"] = (
            df.groupby("race_id")["num_pmu"].transform("count").astype(float)
        )
    else:
        computed_counts = df.groupby("race_id")["num_pmu"].transform("count").astype(float)
        df["nb_partants_effectifs"] = (
            _numeric_series(df, "nb_partants_effectifs").fillna(computed_counts)
        )

    df["distance"] = _numeric_series(df, "distance")
    df["age"] = _numeric_series(df, "age")
    df["is_quinte"] = (
        df["is_quinte"].fillna(False).astype(bool).astype(float)
        if "is_quinte" in df.columns
        else pd.Series(0.0, index=df.index, dtype=float)
    )
    df["is_pick5"] = (
        df["is_pick5"].fillna(False).astype(bool).astype(float)
        if "is_pick5" in df.columns
        else pd.Series(0.0, index=df.index, dtype=float)
    )

    # 2. Musique metrics
    musique_series = _string_series(df, "musique")
    musique_df = pd.DataFrame(
        [parse_musique(val) for val in musique_series.tolist()],
        index=df.index,
    )
    for col in musique_df.columns:
        df[col] = musique_df[col].astype(float)

    # 3. Career & earnings features
    nb_courses = _numeric_series(df, "nb_courses_courues")
    nb_victoires = _numeric_series(df, "nb_victoires")
    nb_places = _numeric_series(df, "nb_places")
    gains_carriere = _numeric_series(df, "gains_carriere")
    gains_annee = _numeric_series(df, "gains_annee_en_cours")
    allocation = _numeric_series(df, "allocation")

    df["nb_courses_courues"] = nb_courses
    df["gains_annee_en_cours"] = gains_annee

    has_runs = nb_courses.notna() & (nb_courses > 0.0)
    safe_runs = np.where(has_runs, nb_courses.to_numpy(), 1.0)
    df["gains_par_course"] = np.where(
        has_runs & gains_carriere.notna(),
        gains_carriere.to_numpy() / safe_runs,
        np.nan,
    ).astype(float)
    df["career_win_rate"] = np.where(
        has_runs & nb_victoires.notna(),
        nb_victoires.to_numpy() / safe_runs,
        np.nan,
    ).astype(float)
    df["career_place_rate"] = np.where(
        has_runs & nb_places.notna(),
        nb_places.to_numpy() / safe_runs,
        np.nan,
    ).astype(float)

    valid_gains = gains_carriere.notna() & (gains_carriere >= 0.0)
    df["log_gains_carriere"] = np.where(
        valid_gains,
        np.log1p(np.where(valid_gains, gains_carriere.to_numpy(), 0.0)),
        np.nan,
    ).astype(float)

    valid_alloc = allocation.notna() & (allocation >= 0.0)
    df["log_allocation"] = np.where(
        valid_alloc,
        np.log1p(np.where(valid_alloc, allocation.to_numpy(), 0.0)),
        np.nan,
    ).astype(float)

    df["is_debutant"] = (
        (nb_courses.fillna(0.0) <= 0.0) & (df["musique_n_runs"] <= 0.0)
    ).astype(float)

    # 4. Past-performance common features (rest days, class ratio)
    pp = _prepare_point_in_time_past_perfs(df, past_perfs_df)
    if not pp.empty:
        # Rest days from strictly the immediately preceding past perf (perf_idx == 0)
        if "date_perf" in pp.columns:
            latest_perf = (
                pp.drop_duplicates(subset=["race_id", "num_pmu"], keep="first")[
                    ["race_id", "num_pmu", "date_perf"]
                ].rename(columns={"date_perf": "_last_date_perf"})
            )
            merged_dates = df[["race_id", "num_pmu", "date"]].merge(
                latest_perf, on=["race_id", "num_pmu"], how="left"
            )
            race_dt = pd.to_datetime(merged_dates["date"], errors="coerce")
            last_dt = pd.to_datetime(merged_dates["_last_date_perf"], errors="coerce")
            delta_days = (race_dt - last_dt).dt.days.astype(float)
            delta_days = delta_days.where(delta_days >= 0.0, np.nan)
            df["jours_repos"] = delta_days.to_numpy()
        else:
            df["jours_repos"] = np.nan

        # Allocation ratio vs average of last 3 races
        if "allocation" in pp.columns:
            pp_alloc = pp[["race_id", "num_pmu", "allocation"]].copy()
            pp_alloc["allocation"] = pd.to_numeric(
                pp_alloc["allocation"], errors="coerce"
            )
            pp_alloc = pp_alloc.loc[pp_alloc["allocation"] > 0.0]
            top3_alloc = (
                pp_alloc.groupby(["race_id", "num_pmu"])
                .head(3)
                .groupby(["race_id", "num_pmu"], as_index=False)["allocation"]
                .mean()
                .rename(columns={"allocation": "_avg_alloc_3"})
            )
            merged_alloc = df[["race_id", "num_pmu"]].merge(
                top3_alloc, on=["race_id", "num_pmu"], how="left"
            )
            avg_alloc_3 = merged_alloc["_avg_alloc_3"].to_numpy(dtype=float)
            valid_ratio = (
                np.isfinite(allocation.to_numpy())
                & (allocation.to_numpy() > 0.0)
                & np.isfinite(avg_alloc_3)
                & (avg_alloc_3 > 0.0)
            )
            safe_denom = np.where(valid_ratio, avg_alloc_3, 1.0)
            df["allocation_ratio"] = np.where(
                valid_ratio, allocation.to_numpy() / safe_denom, np.nan
            ).astype(float)
        else:
            df["allocation_ratio"] = np.nan
    else:
        df["jours_repos"] = np.nan
        df["allocation_ratio"] = np.nan

    # 5. Strict point-in-time human rolling stats (date < race_date)
    source_df = _build_outcome_source(df, history_df)

    drv_win, drv_plc = _compute_strict_pit_rates(
        df,
        source_df,
        _make_entity_key(df, ["driver_jockey"]),
        _make_entity_key(source_df, ["driver_jockey"]),
        _SMOOTH_DRIVER,
    )
    df["driver_win_rate_hist"] = drv_win
    df["driver_place_rate_hist"] = drv_plc

    trn_win, trn_plc = _compute_strict_pit_rates(
        df,
        source_df,
        _make_entity_key(df, ["entraineur"]),
        _make_entity_key(source_df, ["entraineur"]),
        _SMOOTH_TRAINER,
    )
    df["trainer_win_rate_hist"] = trn_win
    df["trainer_place_rate_hist"] = trn_plc

    pair_win, _ = _compute_strict_pit_rates(
        df,
        source_df,
        _make_entity_key(df, ["driver_jockey", "entraineur"]),
        _make_entity_key(source_df, ["driver_jockey", "entraineur"]),
        _SMOOTH_PAIR,
    )
    df["pair_win_rate_hist"] = pair_win

    hippo_drv_win, _ = _compute_strict_pit_rates(
        df,
        source_df,
        _make_entity_key(df, ["hippodrome", "driver_jockey"]),
        _make_entity_key(source_df, ["hippodrome", "driver_jockey"]),
        _SMOOTH_HIPPO_DRIVER,
    )
    df["hippo_driver_win_rate_hist"] = hippo_drv_win

    # 6. Intra-race z-scores & percentile ranks for major common features
    df = add_intrarace_relative_features(
        df,
        cols=[
            "musique_score_5",
            "gains_par_course",
            "career_win_rate",
            "driver_win_rate_hist",
            "trainer_win_rate_hist",
        ],
    )

    # 7. Safe market features (kept strictly out of Stage 1 feat_cols)
    df = _add_market_features(df)

    # 8. Initial Turfin alerts (refreshed in discipline builders once transitions exist)
    df = attach_alerts_column(df)
    return df
