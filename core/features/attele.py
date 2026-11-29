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
    text = str(value).strip().upper()
    if not text or text == "NAN" or text == "NONE":
        return "FERRE" if treat_missing_as_ferre else "INCONNU"
    if text in _D4_CODES:
        return "D4"
    if text in _PARTIEL_CODES:
        return "PARTIEL"
    if text in _FERRE_CODES:
        return "FERRE"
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


def build_attele_features(
    df: pd.DataFrame, past_perfs_df: pd.DataFrame | None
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
    if not pp.empty and "deferre" in pp.columns:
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
        prev_states = [
            _classify_deferre(val, treat_missing_as_ferre=True)
            if has_prior
            else "INCONNU"
            for val, has_prior in zip(
                merged_def["_prev_deferre"].tolist(), has_prior_perf
            )
        ]
    else:
        has_prior_perf = [False] * len(out)
        prev_states = ["INCONNU"] * len(out)

    nb_courses = _numeric_series(out, "nb_courses_courues").fillna(0.0).tolist()
    curr_raw = (
        out["deferre"].tolist()
        if "deferre" in out.columns
        else [None] * len(out)
    )
    curr_states = [
        _classify_deferre(
            val, treat_missing_as_ferre=(has_prior or courses > 0.0)
        )
        for val, has_prior, courses in zip(curr_raw, has_prior_perf, nb_courses)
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

    if "mode_depart" in out.columns:
        mode_str = _string_series(out, "mode_depart").str.upper()
        is_auto = mode_str.str.contains("AUTOSTART", na=False)
    elif "categorie_particularite" in out.columns:
        mode_str = _string_series(out, "categorie_particularite").str.upper()
        is_auto = mode_str.str.contains("AUTOSTART", na=False)
    else:
        is_auto = pd.Series(False, index=out.index, dtype=bool)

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
