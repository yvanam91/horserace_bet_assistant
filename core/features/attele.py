"""Specialized point-in-time feature engineering for Trot Attelé (ATTELE)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from core.config import FORBIDDEN_STAGE1_COLS
from core.features.common import (
    COMMON_FEATURE_GROUPS,
    COMMON_STAGE1_FEATURES,
    _numeric_series,
    _prepare_point_in_time_past_perfs,
    _string_series,
    add_intrarace_relative_features,
    attach_alerts_column,
)

_D4_CODES = frozenset({"DEFERRE_ANTERIEURS_POSTERIEURS", "DEFERRE_QUATRE", "D4"})
_PARTIEL_CODES = frozenset(
    {
        "DEFERRE_ANTERIEURS",
        "DEFERRE_POSTERIEURS",
        "DA",
        "DP",
        "DEFERRE_PARTIEL",
        "PARTIEL",
        "PROTEGE_ANTERIEURS",
        "PROTEGE_POSTERIEURS",
        "PROTEGE_ANTERIEURS_POSTERIEURS",
    }
)
_FERRE_CODES = frozenset({"FERRE", "NON_DEFERRE", "F"})

_DEFERRE_STATE_CODE: dict[str, float] = {
    "D4": 2.0,
    "PARTIEL": 1.0,
    "FERRE": 0.0,
    "INCONNU": -1.0,
}

ATTELE_ONLY_FEATURES: list[str] = [
    # Ferrure & transition
    "deferre_state_code",
    "is_d4_1re_fois",
    "is_d4_habitude",
    "is_deferre_partiel",
    "is_referre_apres_d4",
    "is_referre_apres_partiel",
    "is_ferre_habitude",
    # Avis entraîneur
    "avis_entraineur_score",
    "is_avis_negatif",
    "is_avis_positif",
    # Distance, recul & mode de départ
    "recul_metres",
    "is_autostart",
    "autostart_num",
    "autostart_seconde_ligne",
    # Vitesse / réduction kilométrique
    "rk_meilleure",
    "rk_meilleure_zscore",
    "rk_meilleure_rank_pct",
    "rk_meilleure_delta_field",
    "rk_derniere",
    "rk_derniere_zscore",
    "rk_derniere_rank_pct",
    "rk_moyenne_3",
    # Régularité / disqualifications
    "disq_rate_5",
    "disq_rate_career",
]

ATTELE_STAGE1_FEATURES: list[str] = COMMON_STAGE1_FEATURES + ATTELE_ONLY_FEATURES

FEATURE_GROUPS_ATTELE: dict[str, str] = {
    **COMMON_FEATURE_GROUPS,
    "deferre_state_code": "Ferrure & transition",
    "is_d4_1re_fois": "Ferrure & transition",
    "is_d4_habitude": "Ferrure & transition",
    "is_deferre_partiel": "Ferrure & transition",
    "is_referre_apres_d4": "Ferrure & transition",
    "is_referre_apres_partiel": "Ferrure & transition",
    "is_ferre_habitude": "Ferrure & transition",
    "avis_entraineur_score": "Avis entraîneur",
    "is_avis_negatif": "Avis entraîneur",
    "is_avis_positif": "Avis entraîneur",
    "recul_metres": "Distance & recul",
    "is_autostart": "Mode de départ",
    "autostart_num": "Mode de départ",
    "autostart_seconde_ligne": "Mode de départ",
    "rk_meilleure": "Chrono (réduction km)",
    "rk_meilleure_zscore": "Chrono (réduction km)",
    "rk_meilleure_rank_pct": "Chrono (réduction km)",
    "rk_meilleure_delta_field": "Chrono (réduction km)",
    "rk_derniere": "Chrono (réduction km)",
    "rk_derniere_zscore": "Chrono (réduction km)",
    "rk_derniere_rank_pct": "Chrono (réduction km)",
    "rk_moyenne_3": "Chrono (réduction km)",
    "disq_rate_5": "Régularité / allure",
    "disq_rate_career": "Régularité / allure",
}


def _classify_deferre(value: Any, *, treat_missing_as_ferre: bool = False) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "FERRE" if treat_missing_as_ferre else "INCONNU"
    text = str(value).strip().upper().replace("DEFERRRE", "DEFERRE")
    if not text or text == "NAN" or text == "NONE":
        return "FERRE" if treat_missing_as_ferre else "INCONNU"
    if text in _D4_CODES:
        return "D4"
    if text in _PARTIEL_CODES:
        return "PARTIEL"
    if text in _FERRE_CODES:
        return "FERRE"
    if "PROTEGE" in text or "DEFERRE" in text:
        return "PARTIEL"
    return "INCONNU"


def _compute_ferrure_transition(curr: str, prev: str) -> str:
    if curr == "INCONNU" or prev == "INCONNU":
        return "INCONNU"
    if curr == "D4":
        return "D4_HABITUDE" if prev == "D4" else "D4_1RE_FOIS"
    if curr == "PARTIEL":
        return "DEFERRE_PARTIEL"
    if curr == "FERRE":
        if prev == "D4":
            return "REFERRE_APRES_D4"
        if prev == "PARTIEL":
            return "REFERRE_APRES_PARTIEL"
        return "FERRE_HABITUDE"
    return "INCONNU"


def _normalize_avis(value: Any) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "NEUTRE"
    text = str(value).strip().upper()
    if text in {"POSITIF", "NEGATIF", "NEUTRE"}:
        return text
    return "NEUTRE"


def _lookup_prior_deferre_from_history(
    out: pd.DataFrame, history_df: pd.DataFrame | None
) -> tuple[list[Any], list[bool]]:
    """Strictly point-in-time (`date < race_date`) prior shoeing lookup by horse name."""
    n = len(out)
    if n == 0 or "nom" not in out.columns or "date" not in out.columns:
        return [None] * n, [False] * n

    frames: list[pd.DataFrame] = []
    if history_df is not None and not history_df.empty and {"nom", "date"}.issubset(history_df.columns):
        hist_sub = history_df[["nom", "date"]].copy()
        hist_sub["deferre"] = history_df["deferre"] if "deferre" in history_df.columns else None
        if "discipline" in history_df.columns:
            hist_sub = hist_sub.loc[
                history_df["discipline"].astype(str).str.upper() == "ATTELE"
            ]
        frames.append(hist_sub)

    cur_sub = out[["nom", "date"]].copy()
    cur_sub["deferre"] = out["deferre"] if "deferre" in out.columns else None
    frames.append(cur_sub)

    hist_all = pd.concat(frames, ignore_index=True)
    hist_all["_horse_key"] = _string_series(hist_all, "nom").str.strip().str.upper()
    hist_all["_dt"] = pd.to_datetime(hist_all["date"], errors="coerce")
    hist_all = hist_all.loc[
        (hist_all["_horse_key"] != "") & hist_all["_dt"].notna()
    ].copy()
    if hist_all.empty:
        return [None] * n, [False] * n

    # One record per (horse, day); keep last entry on that day, sorted ascending by date
    hist_daily = (
        hist_all.sort_values(["_dt", "_horse_key"], kind="mergesort")
        .drop_duplicates(subset=["_horse_key", "_dt"], keep="last")
        .reset_index(drop=True)
    )
    hist_daily["_hist_found"] = True

    left = pd.DataFrame(
        {
            "_row_pos": np.arange(n, dtype=int),
            "_horse_key": _string_series(out, "nom").str.strip().str.upper().to_numpy(),
            "_dt": pd.to_datetime(out["date"], errors="coerce").to_numpy(),
        }
    )
    valid_mask = (left["_horse_key"] != "") & left["_dt"].notna()
    prev_vals: list[Any] = [None] * n
    found_flags: list[bool] = [False] * n
    if not valid_mask.any():
        return prev_vals, found_flags

    left_valid = left.loc[valid_mask].sort_values("_dt", kind="mergesort")
    right_sorted = hist_daily[["_horse_key", "_dt", "deferre", "_hist_found"]].sort_values(
        "_dt", kind="mergesort"
    )
    merged = pd.merge_asof(
        left_valid,
        right_sorted,
        on="_dt",
        by="_horse_key",
        direction="backward",
        allow_exact_matches=False,
    )
    for pos, def_val, h_found in zip(
        merged["_row_pos"].tolist(),
        merged["deferre"].tolist(),
        merged["_hist_found"].tolist(),
    ):
        if h_found is True:
            prev_vals[int(pos)] = def_val
            found_flags[int(pos)] = True
    return prev_vals, found_flags


def build_attele_features(
    df: pd.DataFrame,
    past_perfs_df: pd.DataFrame | None,
    history_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Enrich common features with ATTELE-specific features and return Stage 1 feature list."""
    out = df.copy()
    feat_cols = list(ATTELE_STAGE1_FEATURES)
    assert set(feat_cols).isdisjoint(FORBIDDEN_STAGE1_COLS)

    if out.empty:
        for col in ATTELE_ONLY_FEATURES:
            if col not in out.columns:
                out[col] = pd.Series(dtype=float)
        for col in ("deferre_state", "ferrure_transition"):
            if col not in out.columns:
                out[col] = pd.Series(dtype=object)
        return out, feat_cols

    pp = _prepare_point_in_time_past_perfs(out, past_perfs_df)

    # 1. Shoeing state & transition vs immediately preceding race (perf_idx == 0)
    # Real PMU performances-detaillees/pretty omits `deferre`, so fall back to strictly
    # prior (`date < race_date`) historical participant records when `pp["deferre"]` is absent.
    hist_prev_vals, hist_found = _lookup_prior_deferre_from_history(out, history_df)

    if not pp.empty and "deferre" in pp.columns:
        pp_has_any_deferre = bool(pp["deferre"].notna().any())
        prev_def = (
            pp.drop_duplicates(subset=["race_id", "num_pmu"], keep="first")[
                ["race_id", "num_pmu", "deferre"]
            ]
            .rename(columns={"deferre": "_prev_deferre"})
            .assign(_has_prior_perf=True)
        )
        merged_def = out[["race_id", "num_pmu"]].merge(
            prev_def, on=["race_id", "num_pmu"], how="left"
        )
        has_prior_perf = merged_def["_has_prior_perf"].notna().tolist()
        pp_prev_vals = merged_def["_prev_deferre"].tolist()
    else:
        pp_has_any_deferre = False
        has_prior_perf = [False] * len(out)
        pp_prev_vals = [None] * len(out)

    prev_states: list[str] = []
    for pp_val, has_pp, h_val, has_h in zip(
        pp_prev_vals, has_prior_perf, hist_prev_vals, hist_found
    ):
        pp_cls = _classify_deferre(pp_val, treat_missing_as_ferre=False)
        if pp_cls != "INCONNU":
            prev_states.append(pp_cls)
        elif has_h:
            prev_states.append(_classify_deferre(h_val, treat_missing_as_ferre=True))
        elif has_pp and pp_has_any_deferre:
            prev_states.append("FERRE")
        else:
            prev_states.append("INCONNU")

    nb_courses = _numeric_series(out, "nb_courses_courues").fillna(0.0).tolist()
    curr_raw = (
        out["deferre"].tolist()
        if "deferre" in out.columns
        else [None] * len(out)
    )
    curr_states = [
        _classify_deferre(
            val, treat_missing_as_ferre=(has_prior or has_h or courses > 0.0)
        )
        for val, has_prior, has_h, courses in zip(
            curr_raw, has_prior_perf, hist_found, nb_courses
        )
    ]
    out["deferre_state"] = curr_states
    out["deferre_state_code"] = [
        _DEFERRE_STATE_CODE[s] for s in curr_states
    ]

    transitions = [
        _compute_ferrure_transition(c, p) for c, p in zip(curr_states, prev_states)
    ]
    out["ferrure_transition"] = transitions
    out["is_d4_1re_fois"] = [1.0 if t == "D4_1RE_FOIS" else 0.0 for t in transitions]
    out["is_d4_habitude"] = [1.0 if t == "D4_HABITUDE" else 0.0 for t in transitions]
    out["is_deferre_partiel"] = [
        1.0 if t == "DEFERRE_PARTIEL" else 0.0 for t in transitions
    ]
    out["is_referre_apres_d4"] = [
        1.0 if t == "REFERRE_APRES_D4" else 0.0 for t in transitions
    ]
    out["is_referre_apres_partiel"] = [
        1.0 if t == "REFERRE_APRES_PARTIEL" else 0.0 for t in transitions
    ]
    out["is_ferre_habitude"] = [
        1.0 if t == "FERRE_HABITUDE" else 0.0 for t in transitions
    ]

    # 2. Avis entraîneur
    avis_raw = (
        out["avis_entraineur"].tolist()
        if "avis_entraineur" in out.columns
        else [None] * len(out)
    )
    avis_norm = [_normalize_avis(v) for v in avis_raw]
    out["avis_entraineur"] = avis_norm
    out["avis_entraineur_score"] = [
        1.0 if a == "POSITIF" else (-1.0 if a == "NEGATIF" else 0.0)
        for a in avis_norm
    ]
    out["is_avis_negatif"] = [1.0 if a == "NEGATIF" else 0.0 for a in avis_norm]
    out["is_avis_positif"] = [1.0 if a == "POSITIF" else 0.0 for a in avis_norm]

    # 3. Distance handicap (recul) & start mode (autostart / volté)
    distance = _numeric_series(out, "distance")
    handicap_distance = _numeric_series(out, "handicap_distance")
    has_recul = distance.notna() & handicap_distance.notna()
    out["recul_metres"] = np.where(
        has_recul, handicap_distance.to_numpy() - distance.to_numpy(), 0.0
    ).astype(float)

    mode_auto = (
        _string_series(out, "mode_depart")
        .str.upper()
        .str.contains("AUTOSTART", na=False)
    )
    cat_auto = (
        _string_series(out, "categorie_particularite")
        .str.upper()
        .str.contains("AUTOSTART", na=False)
    )
    is_auto = mode_auto | cat_auto

    num_pmu_num = _numeric_series(out, "num_pmu")
    out["is_autostart"] = is_auto.astype(float)
    out["autostart_num"] = np.where(is_auto, num_pmu_num.to_numpy(), np.nan).astype(
        float
    )
    out["autostart_seconde_ligne"] = (
        is_auto & (num_pmu_num >= 10.0)
    ).astype(float)

    # 4. Réduction kilométrique (best, last, recent 3 mean + intra-race relative)
    if not pp.empty and "reduction_km_sec" in pp.columns:
        pp_rk = pp[["race_id", "num_pmu", "reduction_km_sec"]].copy()
        pp_rk["reduction_km_sec"] = pd.to_numeric(
            pp_rk["reduction_km_sec"], errors="coerce"
        )
        pp_rk = pp_rk.loc[pp_rk["reduction_km_sec"] > 0.0]

        if not pp_rk.empty:
            rk_stats = (
                pp_rk.groupby(["race_id", "num_pmu"], as_index=False)["reduction_km_sec"]
                .agg(rk_meilleure="min", rk_derniere="first")
            )
            rk_mean3 = (
                pp_rk.groupby(["race_id", "num_pmu"])
                .head(3)
                .groupby(["race_id", "num_pmu"], as_index=False)["reduction_km_sec"]
                .mean()
                .rename(columns={"reduction_km_sec": "rk_moyenne_3"})
            )
            merged_rk = (
                out[["race_id", "num_pmu"]]
                .merge(rk_stats, on=["race_id", "num_pmu"], how="left")
                .merge(rk_mean3, on=["race_id", "num_pmu"], how="left")
            )
            out["rk_meilleure"] = merged_rk["rk_meilleure"].to_numpy(dtype=float)
            out["rk_derniere"] = merged_rk["rk_derniere"].to_numpy(dtype=float)
            out["rk_moyenne_3"] = merged_rk["rk_moyenne_3"].to_numpy(dtype=float)
        else:
            out["rk_meilleure"] = np.nan
            out["rk_derniere"] = np.nan
            out["rk_moyenne_3"] = np.nan
    else:
        out["rk_meilleure"] = np.nan
        out["rk_derniere"] = np.nan
        out["rk_moyenne_3"] = np.nan

    # Lower RK is faster -> ascending=False puts fastest horse at rank_pct = 1.0
    out = add_intrarace_relative_features(
        out, cols=["rk_meilleure", "rk_derniere"], ascending_cols=set()
    )
    rk_race_mean = out.groupby("race_id")["rk_meilleure"].transform("mean")
    out["rk_meilleure_delta_field"] = (out["rk_meilleure"] - rk_race_mean).astype(float)

    # 5. Disqualification rates (recent 5 & career from musique)
    out["disq_rate_5"] = _numeric_series(out, "musique_disq_rate_5")
    out["disq_rate_career"] = _numeric_series(out, "musique_disq_rate_career")

    # 6. Refresh Turfin alerts now that ferrure_transition & normalized avis exist
    out = attach_alerts_column(out, discipline="ATTELE")

    assert set(feat_cols).isdisjoint(FORBIDDEN_STAGE1_COLS)
    return out, feat_cols
