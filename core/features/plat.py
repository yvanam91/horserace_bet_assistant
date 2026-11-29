"""Specialized point-in-time feature engineering for Plat (PLAT)."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

import numpy as np
import pandas as pd

from core.config import FORBIDDEN_STAGE1_COLS
from core.features.common import (
    COMMON_FEATURE_GROUPS,
    COMMON_STAGE1_FEATURES,
    _numeric_series,
    _prepare_point_in_time_past_perfs,
    add_intrarace_relative_features,
    attach_alerts_column,
)

_PELOTON_CODE: dict[str, float] = {"PETIT": 0.0, "MOYEN": 1.0, "GRAND": 2.0}
_DISTANCE_CODE: dict[str, float] = {
    "SPRINT": 0.0,
    "MILE": 1.0,
    "FOND": 2.0,
    "INCONNU": -1.0,
}

PLAT_ONLY_FEATURES: list[str] = [
    # Poids & valeur handicap
    "handicap_poids",
    "handicap_poids_zscore",
    "handicap_poids_rank_pct",
    "poids_delta_field",
    "poids_delta_prev",
    "valeur_handicap",
    "valeur_handicap_zscore",
    "valeur_handicap_rank_pct",
    # Place à la corde & interactions peloton / distance
    "place_corde",
    "corde_relative",
    "peloton_bucket_code",
    "distance_bucket_code",
    "corde_x_grand_peloton",
    "corde_x_sprint",
    "is_corde_ext_grand_peloton",
    # Surface, terrain & affinité historique
    "is_psf",
    "terrain_souplesse",
    "surface_podium_rate_hist",
    "surface_runs_hist",
    "distance_podium_rate_hist",
    "distance_runs_hist",
    "terrain_podium_rate_hist",
    # Équipement (œillères)
    "has_oeilleres",
    "is_oeilleres_australiennes",
    "is_oeilleres_1re_fois",
    "is_oeilleres_retirees",
]

PLAT_STAGE1_FEATURES: list[str] = COMMON_STAGE1_FEATURES + PLAT_ONLY_FEATURES

FEATURE_GROUPS_PLAT: dict[str, str] = {
    **COMMON_FEATURE_GROUPS,
    "handicap_poids": "Poids & valeur",
    "handicap_poids_zscore": "Poids & valeur",
    "handicap_poids_rank_pct": "Poids & valeur",
    "poids_delta_field": "Poids & valeur",
    "poids_delta_prev": "Poids & valeur",
    "valeur_handicap": "Poids & valeur",
    "valeur_handicap_zscore": "Poids & valeur",
    "valeur_handicap_rank_pct": "Poids & valeur",
    "place_corde": "Place à la corde",
    "corde_relative": "Place à la corde",
    "peloton_bucket_code": "Taille du peloton",
    "distance_bucket_code": "Distance",
    "corde_x_grand_peloton": "Place à la corde",
    "corde_x_sprint": "Place à la corde",
    "is_corde_ext_grand_peloton": "Place à la corde",
    "is_psf": "Surface & terrain",
    "terrain_souplesse": "Surface & terrain",
    "surface_podium_rate_hist": "Affinité surface",
    "surface_runs_hist": "Affinité surface",
    "distance_podium_rate_hist": "Affinité distance",
    "distance_runs_hist": "Affinité distance",
    "terrain_podium_rate_hist": "Affinité terrain",
    "has_oeilleres": "Équipement (œillères)",
    "is_oeilleres_australiennes": "Équipement (œillères)",
    "is_oeilleres_1re_fois": "Équipement (œillères)",
    "is_oeilleres_retirees": "Équipement (œillères)",
}


def _ascii_upper(value: Any) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    raw = str(value).strip()
    if not raw or raw.upper() in {"NAN", "NONE"}:
        return ""
    decomposed = unicodedata.normalize("NFKD", raw)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return stripped.upper()


def _normalize_weight_kg(series: pd.Series) -> pd.Series:
    """Normalize weights from hectograms (e.g. 585 -> 58.5 kg) when > 150."""
    vals = pd.to_numeric(series, errors="coerce").astype(float)
    return vals.where(vals <= 150.0, vals / 10.0)


def _normalize_surface(value: Any) -> str:
    text = _ascii_upper(value)
    if not text:
        return "INCONNU"
    if "PSF" in text or "SABLE" in text or "FIBRE" in text or "POLYTRACK" in text:
        return "PSF"
    if "GAZON" in text or "HERBE" in text or "TURF" in text:
        return "GAZON"
    return text


def _normalize_terrain(value: Any) -> str:
    text = re.sub(r"[_-]+", " ", _ascii_upper(value)).strip()
    text = re.sub(r"\s+", " ", text)
    if not text:
        return "INCONNU"
    if "TRES LOURD" in text or "LOURD" in text:
        return "LOURD"
    if "COLLANT" in text:
        return "COLLANT"
    if "TRES SOUPLE" in text:
        return "TRES_SOUPLE"
    if "BON SOUPLE" in text:
        return "BON_SOUPLE"
    if "SOUPLE" in text:
        return "SOUPLE"
    if "LEGER" in text or "FERME" in text or "SEC" in text:
        return "LEGER"
    if "BON" in text:
        return "BON"
    if "STANDARD" in text or "PSF" in text:
        return "STANDARD"
    return text


_TERRAIN_SOUPLESSE: dict[str, float] = {
    "LEGER": 1.0,
    "BON": 2.0,
    "BON_SOUPLE": 3.0,
    "SOUPLE": 4.0,
    "TRES_SOUPLE": 5.0,
    "COLLANT": 6.0,
    "LOURD": 7.0,
}


def _classify_oeilleres(value: Any) -> str:
    text = _ascii_upper(value)
    if not text:
        return "INCONNU"
    if "AUSTRAL" in text:
        return "AUSTRALIENNES"
    if "SANS" in text:
        return "SANS"
    if "OEILLERE" in text or "CLASSIQ" in text:
        return "CLASSIQUES"
    return "INCONNU"


def _compute_oeilleres_transition(curr: str, prev: str) -> str:
    if curr == "INCONNU" or prev == "INCONNU":
        return "INCONNU"
    curr_has = curr in {"CLASSIQUES", "AUSTRALIENNES"}
    prev_has = prev in {"CLASSIQUES", "AUSTRALIENNES"}
    if curr_has and not prev_has:
        return "OEILLERES_1RE_FOIS"
    if curr_has and prev_has:
        return "OEILLERES_CONSERVEES"
    if not curr_has and prev_has:
        return "OEILLERES_RETIREES"
    return "SANS_OEILLERES_HABITUDE"


def _peloton_bucket(nb_partants: float) -> str:
    if not np.isfinite(nb_partants) or nb_partants <= 10.0:
        return "PETIT"
    if nb_partants <= 14.0:
        return "MOYEN"
    return "GRAND"


def _distance_bucket(distance: float) -> str:
    if not np.isfinite(distance) or distance <= 0.0:
        return "INCONNU"
    if distance <= 1400.0:
        return "SPRINT"
    if distance <= 1900.0:
        return "MILE"
    return "FOND"


def build_plat_features(
    df: pd.DataFrame, past_perfs_df: pd.DataFrame | None
) -> tuple[pd.DataFrame, list[str]]:
    """Enrich common features with PLAT-specific features and return Stage 1 feature list."""
    out = df.copy()
    feat_cols = list(PLAT_STAGE1_FEATURES)
    assert set(feat_cols).isdisjoint(FORBIDDEN_STAGE1_COLS)

    if out.empty:
        for col in PLAT_ONLY_FEATURES:
            if col not in out.columns:
                out[col] = pd.Series(dtype=float)
        for col in ("peloton_bucket", "distance_bucket", "oeilleres_transition"):
            if col not in out.columns:
                out[col] = pd.Series(dtype=object)
        return out, feat_cols

    pp = _prepare_point_in_time_past_perfs(out, past_perfs_df)

    # 1. Weights & official handicap rating
    poids = _normalize_weight_kg(_numeric_series(out, "handicap_poids"))
    out["handicap_poids"] = poids
    poids_mean = out.groupby("race_id")["handicap_poids"].transform("mean")
    out["poids_delta_field"] = (poids - poids_mean).astype(float)

    if not pp.empty and "handicap_poids" in pp.columns:
        prev_poids = pp.drop_duplicates(
            subset=["race_id", "num_pmu"], keep="first"
        )[["race_id", "num_pmu", "handicap_poids"]].copy()
        prev_poids["_prev_poids"] = _normalize_weight_kg(prev_poids["handicap_poids"])
        merged_poids = out[["race_id", "num_pmu"]].merge(
            prev_poids[["race_id", "num_pmu", "_prev_poids"]],
            on=["race_id", "num_pmu"],
            how="left",
        )
        out["poids_delta_prev"] = (
            poids.to_numpy() - merged_poids["_prev_poids"].to_numpy(dtype=float)
        ).astype(float)
    else:
        out["poids_delta_prev"] = np.nan

    out["valeur_handicap"] = _numeric_series(out, "valeur_handicap")
    out = add_intrarace_relative_features(
        out,
        cols=["handicap_poids", "valeur_handicap"],
        ascending_cols={"valeur_handicap"},
    )

    # 2. Draw (place à la corde), field-size & distance buckets + interactions
    place_corde = _numeric_series(out, "place_corde")
    out["place_corde"] = place_corde

    nb_partants = _numeric_series(out, "nb_partants_effectifs")
    computed_counts = out.groupby("race_id")["num_pmu"].transform("count").astype(float)
    nb_partants = nb_partants.fillna(computed_counts)
    out["nb_partants_effectifs"] = nb_partants

    valid_corde = (
        np.isfinite(place_corde.to_numpy())
        & (place_corde.to_numpy() > 0.0)
        & np.isfinite(nb_partants.to_numpy())
        & (nb_partants.to_numpy() > 0.0)
    )
    safe_nb = np.where(valid_corde, nb_partants.to_numpy(), 1.0)
    out["corde_relative"] = np.where(
        valid_corde, place_corde.to_numpy() / safe_nb, np.nan
    ).astype(float)

    peloton_buckets = [_peloton_bucket(v) for v in nb_partants.to_numpy()]
    out["peloton_bucket"] = peloton_buckets
    out["peloton_bucket_code"] = [_PELOTON_CODE[b] for b in peloton_buckets]

    distance = _numeric_series(out, "distance")
    dist_buckets = [_distance_bucket(v) for v in distance.to_numpy()]
    out["distance_bucket"] = dist_buckets
    out["distance_bucket_code"] = [_DISTANCE_CODE[b] for b in dist_buckets]

    is_grand = np.array([b == "GRAND" for b in peloton_buckets], dtype=bool)
    is_sprint = np.array([b == "SPRINT" for b in dist_buckets], dtype=bool)
    corde_rel_arr = out["corde_relative"].to_numpy(dtype=float)

    out["corde_x_grand_peloton"] = np.where(
        np.isfinite(corde_rel_arr),
        corde_rel_arr * is_grand.astype(float),
        np.nan,
    ).astype(float)
    out["corde_x_sprint"] = np.where(
        np.isfinite(corde_rel_arr),
        corde_rel_arr * is_sprint.astype(float),
        np.nan,
    ).astype(float)
    out["is_corde_ext_grand_peloton"] = (
        is_grand & np.isfinite(place_corde.to_numpy()) & (place_corde.to_numpy() >= 9.0)
    ).astype(float)

    # 3. Surface, terrain & historical affinity from past_perfs_df
    surf_raw = (
        out["surface"].tolist() if "surface" in out.columns else [None] * len(out)
    )
    terr_raw = (
        out["terrain"].tolist() if "terrain" in out.columns else [None] * len(out)
    )
    surf_norm = [
        "PSF" if ("PSF" in _ascii_upper(t) or _normalize_surface(s) == "PSF") else _normalize_surface(s)
        for s, t in zip(surf_raw, terr_raw)
    ]
    out["is_psf"] = [1.0 if s == "PSF" else 0.0 for s in surf_norm]

    terr_norm = [_normalize_terrain(v) for v in terr_raw]
    out["terrain_souplesse"] = [
        _TERRAIN_SOUPLESSE.get(t, np.nan) for t in terr_norm
    ]

    if not pp.empty and "place_arrivee" in pp.columns:
        pp_aff = pp.copy()
        pp_aff["_place_num"] = pd.to_numeric(pp_aff["place_arrivee"], errors="coerce")
        pp_aff["_is_podium"] = (
            (pp_aff["_place_num"] >= 1.0) & (pp_aff["_place_num"] <= 3.0)
        ).astype(float)

        race_ctx = pd.DataFrame(
            {
                "race_id": out["race_id"].to_numpy(),
                "num_pmu": out["num_pmu"].to_numpy(),
                "_today_surf": surf_norm,
                "_today_terr": terr_norm,
                "_today_dist": distance.to_numpy(dtype=float),
            }
        ).drop_duplicates(subset=["race_id", "num_pmu"])

        pp_ctx = pp_aff.merge(race_ctx, on=["race_id", "num_pmu"], how="inner")

        # Surface affinity
        if "surface" in pp_ctx.columns:
            pp_ctx["_pp_surf"] = [_normalize_surface(v) for v in pp_ctx["surface"].tolist()]
            surf_match = pp_ctx.loc[
                (pp_ctx["_today_surf"] != "INCONNU")
                & (pp_ctx["_pp_surf"] == pp_ctx["_today_surf"])
            ]
            surf_agg = (
                surf_match.groupby(["race_id", "num_pmu"], as_index=False)["_is_podium"]
                .agg(surface_podium_rate_hist="mean", surface_runs_hist="count")
            )
            m_surf = out[["race_id", "num_pmu"]].merge(
                surf_agg, on=["race_id", "num_pmu"], how="left"
            )
            out["surface_podium_rate_hist"] = m_surf["surface_podium_rate_hist"].to_numpy(
                dtype=float
            )
            out["surface_runs_hist"] = (
                m_surf["surface_runs_hist"].fillna(0.0).to_numpy(dtype=float)
            )
        else:
            out["surface_podium_rate_hist"] = np.nan
            out["surface_runs_hist"] = 0.0

        # Distance affinity (within ±300 m)
        if "distance" in pp_ctx.columns:
            pp_dist = pd.to_numeric(pp_ctx["distance"], errors="coerce")
            dist_match = pp_ctx.loc[
                pp_dist.notna()
                & pp_ctx["_today_dist"].notna()
                & ((pp_dist - pp_ctx["_today_dist"]).abs() <= 300.0)
            ]
            dist_agg = (
                dist_match.groupby(["race_id", "num_pmu"], as_index=False)["_is_podium"]
                .agg(distance_podium_rate_hist="mean", distance_runs_hist="count")
            )
            m_dist = out[["race_id", "num_pmu"]].merge(
                dist_agg, on=["race_id", "num_pmu"], how="left"
            )
            out["distance_podium_rate_hist"] = m_dist[
                "distance_podium_rate_hist"
            ].to_numpy(dtype=float)
            out["distance_runs_hist"] = (
                m_dist["distance_runs_hist"].fillna(0.0).to_numpy(dtype=float)
            )
        else:
            out["distance_podium_rate_hist"] = np.nan
            out["distance_runs_hist"] = 0.0

        # Terrain affinity
        if "terrain" in pp_ctx.columns:
            pp_ctx["_pp_terr"] = [_normalize_terrain(v) for v in pp_ctx["terrain"].tolist()]
            terr_match = pp_ctx.loc[
                (pp_ctx["_today_terr"] != "INCONNU")
                & (pp_ctx["_pp_terr"] == pp_ctx["_today_terr"])
            ]
            terr_agg = (
                terr_match.groupby(["race_id", "num_pmu"], as_index=False)["_is_podium"]
                .mean()
                .rename(columns={"_is_podium": "terrain_podium_rate_hist"})
            )
            m_terr = out[["race_id", "num_pmu"]].merge(
                terr_agg, on=["race_id", "num_pmu"], how="left"
            )
            out["terrain_podium_rate_hist"] = m_terr[
                "terrain_podium_rate_hist"
            ].to_numpy(dtype=float)
        else:
            out["terrain_podium_rate_hist"] = np.nan
    else:
        out["surface_podium_rate_hist"] = np.nan
        out["surface_runs_hist"] = 0.0
        out["distance_podium_rate_hist"] = np.nan
        out["distance_runs_hist"] = 0.0
        out["terrain_podium_rate_hist"] = np.nan

    # 4. Blinkers (œillères) & transition vs prior race
    curr_oeil_raw = (
        out["oeilleres"].tolist() if "oeilleres" in out.columns else [None] * len(out)
    )
    curr_oeil = [_classify_oeilleres(v) for v in curr_oeil_raw]

    if not pp.empty and "oeilleres" in pp.columns:
        prev_oeil_df = (
            pp.drop_duplicates(subset=["race_id", "num_pmu"], keep="first")[
                ["race_id", "num_pmu", "oeilleres"]
            ].rename(columns={"oeilleres": "_prev_oeilleres"})
        )
        m_oeil = out[["race_id", "num_pmu"]].merge(
            prev_oeil_df, on=["race_id", "num_pmu"], how="left"
        )
        prev_oeil = [_classify_oeilleres(v) for v in m_oeil["_prev_oeilleres"].tolist()]
    else:
        prev_oeil = ["INCONNU"] * len(out)

    oeil_transitions = [
        _compute_oeilleres_transition(c, p) for c, p in zip(curr_oeil, prev_oeil)
    ]
    out["oeilleres_transition"] = oeil_transitions
    out["has_oeilleres"] = [
        1.0 if c in {"CLASSIQUES", "AUSTRALIENNES"} else 0.0 for c in curr_oeil
    ]
    out["is_oeilleres_australiennes"] = [
        1.0 if c == "AUSTRALIENNES" else 0.0 for c in curr_oeil
    ]
    out["is_oeilleres_1re_fois"] = [
        1.0 if t == "OEILLERES_1RE_FOIS" else 0.0 for t in oeil_transitions
    ]
    out["is_oeilleres_retirees"] = [
        1.0 if t == "OEILLERES_RETIREES" else 0.0 for t in oeil_transitions
    ]

    # 5. Refresh Turfin alerts
    out = attach_alerts_column(out, discipline="PLAT")

    assert set(feat_cols).isdisjoint(FORBIDDEN_STAGE1_COLS)
    return out, feat_cols
