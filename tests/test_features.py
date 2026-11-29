"""Tests for point-in-time feature engineering (common, attele, plat) and Turfin alerts."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from core.config import FORBIDDEN_STAGE1_COLS
from core.features.attele import FEATURE_GROUPS_ATTELE, build_attele_features
from core.features.common import build_common_features, parse_musique, tag_turfin_alerts
from core.features.plat import FEATURE_GROUPS_PLAT, build_plat_features
from core.schemas import RunnerAlert


def test_human_rolling_stats_strictly_exclude_same_day_races():
    # Same driver wins race 1 on 2026-06-10; race 2 on 2026-06-10 MUST NOT see race 1 outcome
    df = pd.DataFrame([
        {
            "race_id": "2026-06-09_R1_C1",
            "date": "2026-06-09",
            "discipline": "ATTELE",
            "hippodrome": "VINCENNES",
            "num_pmu": 1,
            "driver_jockey": "RAFFIN",
            "entraineur": "BAZIRE",
            "ordre_arrivee": 5,
            "musique": "5a",
            "gains_carriere": 10000,
            "nb_courses_courues": 5,
            "nb_victoires": 0,
            "nb_places": 1,
            "allocation": 20000,
            "cote_matin": 5.0,
            "cote_live": 4.5,
        },
        {
            "race_id": "2026-06-10_R1_C1",
            "date": "2026-06-10",
            "discipline": "ATTELE",
            "hippodrome": "VINCENNES",
            "num_pmu": 1,
            "driver_jockey": "RAFFIN",
            "entraineur": "BAZIRE",
            "ordre_arrivee": 1,
            "musique": "5a",
            "gains_carriere": 10000,
            "nb_courses_courues": 6,
            "nb_victoires": 0,
            "nb_places": 1,
            "allocation": 20000,
            "cote_matin": 3.0,
            "cote_live": 2.5,
        },
        {
            "race_id": "2026-06-10_R1_C2",
            "date": "2026-06-10",
            "discipline": "ATTELE",
            "hippodrome": "VINCENNES",
            "num_pmu": 1,
            "driver_jockey": "RAFFIN",
            "entraineur": "BAZIRE",
            "ordre_arrivee": 4,
            "musique": "2a",
            "gains_carriere": 12000,
            "nb_courses_courues": 6,
            "nb_victoires": 1,
            "nb_places": 2,
            "allocation": 20000,
            "cote_matin": 4.0,
            "cote_live": 4.0,
        },
    ])
    out = build_common_features(df, pd.DataFrame())
    r1 = out.loc[out["race_id"] == "2026-06-10_R1_C1", "driver_win_rate_hist"].iloc[0]
    r2 = out.loc[out["race_id"] == "2026-06-10_R1_C2", "driver_win_rate_hist"].iloc[0]
    assert r1 == r2  # Identical because both only see dates < 2026-06-10

    # Also verify trainer, pair, and hippo_driver stats do not leak same-day outcomes
    for col in [
        "driver_place_rate_hist",
        "trainer_win_rate_hist",
        "trainer_place_rate_hist",
        "pair_win_rate_hist",
        "hippo_driver_win_rate_hist",
    ]:
        v1 = out.loc[out["race_id"] == "2026-06-10_R1_C1", col].iloc[0]
        v2 = out.loc[out["race_id"] == "2026-06-10_R1_C2", col].iloc[0]
        assert v1 == v2


def test_human_rolling_stats_with_external_history_df_for_live_inference():
    history = pd.DataFrame([
        {
            "race_id": "2026-06-08_R1_C1",
            "date": "2026-06-08",
            "discipline": "ATTELE",
            "hippodrome": "VINCENNES",
            "num_pmu": 1,
            "driver_jockey": "RAFFIN",
            "entraineur": "BAZIRE",
            "ordre_arrivee": 1,
        },
        {
            "race_id": "2026-06-09_R1_C1",
            "date": "2026-06-09",
            "discipline": "ATTELE",
            "hippodrome": "VINCENNES",
            "num_pmu": 2,
            "driver_jockey": "RAFFIN",
            "entraineur": "BAZIRE",
            "ordre_arrivee": 1,
        },
        # Same-day entry in history_df MUST still be excluded for 2026-06-10
        {
            "race_id": "2026-06-10_R1_C0",
            "date": "2026-06-10",
            "discipline": "ATTELE",
            "hippodrome": "VINCENNES",
            "num_pmu": 3,
            "driver_jockey": "RAFFIN",
            "entraineur": "BAZIRE",
            "ordre_arrivee": 9,
        },
    ])
    live_race = pd.DataFrame([
        {
            "race_id": "2026-06-10_R1_C1",
            "date": "2026-06-10",
            "discipline": "ATTELE",
            "hippodrome": "VINCENNES",
            "num_pmu": 1,
            "driver_jockey": "RAFFIN",
            "entraineur": "BAZIRE",
            "ordre_arrivee": None,
            "musique": "1a2a",
            "gains_carriere": 25000,
            "nb_courses_courues": 5,
            "nb_victoires": 2,
            "nb_places": 3,
            "allocation": 30000,
            "cote_matin": 3.5,
            "cote_live": 3.0,
        },
        {
            "race_id": "2026-06-10_R1_C1",
            "date": "2026-06-10",
            "discipline": "ATTELE",
            "hippodrome": "VINCENNES",
            "num_pmu": 2,
            "driver_jockey": "UNKNOWN_DRIVER",
            "entraineur": "",
            "ordre_arrivee": None,
            "musique": "4a",
            "gains_carriere": 8000,
            "nb_courses_courues": 3,
            "nb_victoires": 0,
            "nb_places": 1,
            "allocation": 30000,
            "cote_matin": 12.0,
            "cote_live": 14.0,
        },
    ])
    out = build_common_features(live_race, pd.DataFrame(), history_df=history)
    raffin_win = out.loc[out["num_pmu"] == 1, "driver_win_rate_hist"].iloc[0]
    unknown_win = out.loc[out["num_pmu"] == 2, "driver_win_rate_hist"].iloc[0]
    # RAFFIN has 2/2 prior wins (< 2026-06-10), so smoothed rate must exceed prior (unknown driver)
    assert raffin_win > unknown_win
    # Verify exact same-day exclusion: running without the 2026-06-10 history row gives identical result
    out_strict = build_common_features(
        live_race,
        pd.DataFrame(),
        history_df=history[history["date"] < "2026-06-10"],
    )
    assert raffin_win == pytest.approx(
        out_strict.loc[out_strict["num_pmu"] == 1, "driver_win_rate_hist"].iloc[0]
    )


def test_missing_or_zero_odds_never_produce_nan_or_inf_market_features():
    df = pd.DataFrame([
        {
            "race_id": "R1",
            "date": "2026-11-01",
            "discipline": "PLAT",
            "hippodrome": "DEAUVILLE",
            "num_pmu": 1,
            "driver_jockey": "J1",
            "entraineur": "E1",
            "ordre_arrivee": 1,
            "musique": "1p",
            "gains_carriere": 5000,
            "nb_courses_courues": 2,
            "nb_victoires": 1,
            "nb_places": 1,
            "allocation": 15000,
            "cote_matin": None,
            "cote_live": 0.0,
        },
        {
            "race_id": "R1",
            "date": "2026-11-01",
            "discipline": "PLAT",
            "hippodrome": "DEAUVILLE",
            "num_pmu": 2,
            "driver_jockey": "J2",
            "entraineur": "E2",
            "ordre_arrivee": 2,
            "musique": "",
            "gains_carriere": 0,
            "nb_courses_courues": 0,
            "nb_victoires": 0,
            "nb_places": 0,
            "allocation": 15000,
            "cote_matin": 1.0,
            "cote_live": None,
        },
    ])
    out = build_common_features(df, pd.DataFrame())
    assert not np.isinf(out["variation_cote"].fillna(0)).any()
    assert not np.isinf(out["log_ratio_cote"].fillna(0)).any()
    assert out["proba_marche_live"].isna().all()
    assert out["proba_marche_matin"].isna().all()


def test_valid_market_odds_normalize_per_race_and_handle_partial_missing():
    df = pd.DataFrame([
        {
            "race_id": "R1",
            "date": "2026-11-01",
            "discipline": "ATTELE",
            "hippodrome": "VINCENNES",
            "num_pmu": 1,
            "driver_jockey": "D1",
            "entraineur": "E1",
            "musique": "1a",
            "gains_carriere": 10000,
            "nb_courses_courues": 4,
            "nb_victoires": 1,
            "nb_places": 2,
            "allocation": 20000,
            "cote_matin": 2.0,
            "cote_live": 4.0,
        },
        {
            "race_id": "R1",
            "date": "2026-11-01",
            "discipline": "ATTELE",
            "hippodrome": "VINCENNES",
            "num_pmu": 2,
            "driver_jockey": "D2",
            "entraineur": "E2",
            "musique": "2a",
            "gains_carriere": 10000,
            "nb_courses_courues": 4,
            "nb_victoires": 1,
            "nb_places": 2,
            "allocation": 20000,
            "cote_matin": 4.0,
            "cote_live": 2.0,
        },
        {
            "race_id": "R1",
            "date": "2026-11-01",
            "discipline": "ATTELE",
            "hippodrome": "VINCENNES",
            "num_pmu": 3,
            "driver_jockey": "D3",
            "entraineur": "E3",
            "musique": "3a",
            "gains_carriere": 10000,
            "nb_courses_courues": 4,
            "nb_victoires": 0,
            "nb_places": 1,
            "allocation": 20000,
            "cote_matin": -1.0,
            "cote_live": None,
        },
    ])
    out = build_common_features(df, pd.DataFrame())
    assert out["proba_marche_matin"].sum() == pytest.approx(1.0)
    assert out["proba_marche_live"].sum() == pytest.approx(1.0)
    assert out.loc[out["num_pmu"] == 1, "proba_marche_matin"].iloc[0] == pytest.approx(
        (1 / 2.0) / (1 / 2.0 + 1 / 4.0)
    )
    assert out.loc[out["num_pmu"] == 1, "variation_cote"].iloc[0] == pytest.approx(1.0)
    assert out.loc[out["num_pmu"] == 1, "log_ratio_cote"].iloc[0] == pytest.approx(
        math.log(2.0)
    )
    assert pd.isna(out.loc[out["num_pmu"] == 3, "proba_marche_matin"].iloc[0])
    assert pd.isna(out.loc[out["num_pmu"] == 3, "variation_cote"].iloc[0])


def test_attele_shoeing_transitions_debutant_fallback_and_zero_odds_in_feature_list():
    df = pd.DataFrame([
        {
            "race_id": "R1",
            "date": "2026-11-01",
            "discipline": "ATTELE",
            "hippodrome": "VINCENNES",
            "distance": 2700,
            "handicap_distance": 2725,
            "num_pmu": 1,
            "deferre": "FERRE",
            "avis_entraineur": "NEGATIF",
            "musique": "1aDa",
            "driver_jockey": "D1",
            "entraineur": "E1",
            "gains_carriere": 50000,
            "nb_courses_courues": 10,
            "nb_victoires": 2,
            "nb_places": 5,
            "allocation": 40000,
            "cote_matin": 18.0,
            "cote_live": 25.0,
            "ordre_arrivee": 99,
        },
        {
            "race_id": "R1",
            "date": "2026-11-01",
            "discipline": "ATTELE",
            "hippodrome": "VINCENNES",
            "distance": 2700,
            "handicap_distance": 2700,
            "num_pmu": 2,
            "deferre": "DEFERRE_QUATRE",
            "avis_entraineur": "NEUTRE",
            "musique": "",
            "driver_jockey": "D2",
            "entraineur": "E2",
            "gains_carriere": 0,
            "nb_courses_courues": 0,
            "nb_victoires": 0,
            "nb_places": 0,
            "allocation": 40000,
            "cote_matin": 20.0,
            "cote_live": 12.0,
            "ordre_arrivee": 1,
        },
    ])
    past_perfs = pd.DataFrame([
        {
            "race_id": "R1",
            "num_pmu": 1,
            "perf_idx": 0,
            "deferre": "DEFERRE_QUATRE",
            "reduction_km_sec": 73.5,
            "allocation": 35000,
            "date_perf": "2026-10-15",
        },
    ])
    common = build_common_features(df, past_perfs)
    enriched, feat_cols = build_attele_features(common, past_perfs)
    assert set(feat_cols).isdisjoint(FORBIDDEN_STAGE1_COLS)
    assert enriched.loc[enriched["num_pmu"] == 1, "ferrure_transition"].iloc[0] == "REFERRE_APRES_D4"
    assert enriched.loc[enriched["num_pmu"] == 1, "recul_metres"].iloc[0] == 25
    assert enriched.loc[enriched["num_pmu"] == 2, "ferrure_transition"].iloc[0] == "INCONNU"
    assert pd.isna(enriched.loc[enriched["num_pmu"] == 2, "rk_meilleure"].iloc[0])
    assert pd.isna(enriched.loc[enriched["num_pmu"] == 2, "rk_derniere"].iloc[0])
    assert pd.isna(enriched.loc[enriched["num_pmu"] == 2, "jours_repos"].iloc[0])
    assert pd.isna(enriched.loc[enriched["num_pmu"] == 2, "allocation_ratio"].iloc[0])
    codes_1 = {a["code"] for a in tag_turfin_alerts(enriched.iloc[0].to_dict(), "ATTELE")}
    assert {"REFERRE_APRES_D4", "AVIS_ENTRAINEUR_NEGATIF", "HAUSSE_COTE_30PCT"} <= codes_1


def test_attele_all_transitions_alerts_feature_groups_and_numeric_dtypes():
    df = pd.DataFrame([
        # 1: D4_1RE_FOIS outsider + CHUTE_COTE_30PCT + AVIS_POSITIF_PRICED_IN
        {
            "race_id": "A1",
            "date": "2026-11-05",
            "discipline": "ATTELE",
            "hippodrome": "VINCENNES",
            "distance": 2100,
            "handicap_distance": 2100,
            "num_pmu": 1,
            "deferre": "DEFERRE_ANTERIEURS_POSTERIEURS",
            "avis_entraineur": "POSITIF",
            "musique": "4a3a2a",
            "driver_jockey": "D1",
            "entraineur": "E1",
            "gains_carriere": 30000,
            "nb_courses_courues": 12,
            "nb_victoires": 2,
            "nb_places": 6,
            "allocation": 30000,
            "cote_matin": 20.0,
            "cote_live": 12.0,
            "ordre_arrivee": 1,
        },
        # 2: D4_HABITUDE
        {
            "race_id": "A1",
            "date": "2026-11-05",
            "discipline": "ATTELE",
            "hippodrome": "VINCENNES",
            "distance": 2100,
            "handicap_distance": 2100,
            "num_pmu": 2,
            "deferre": "DEFERRE_QUATRE",
            "avis_entraineur": "NEUTRE",
            "musique": "1a1a",
            "driver_jockey": "D2",
            "entraineur": "E2",
            "gains_carriere": 40000,
            "nb_courses_courues": 10,
            "nb_victoires": 4,
            "nb_places": 7,
            "allocation": 30000,
            "cote_matin": 3.0,
            "cote_live": 3.2,
            "ordre_arrivee": 2,
        },
        # 3: DEFERRE_PARTIEL
        {
            "race_id": "A1",
            "date": "2026-11-05",
            "discipline": "ATTELE",
            "hippodrome": "VINCENNES",
            "distance": 2100,
            "handicap_distance": 2100,
            "num_pmu": 3,
            "deferre": "DEFERRE_POSTERIEURS",
            "avis_entraineur": "NEUTRE",
            "musique": "Da5a",
            "driver_jockey": "D3",
            "entraineur": "E3",
            "gains_carriere": 15000,
            "nb_courses_courues": 8,
            "nb_victoires": 1,
            "nb_places": 2,
            "allocation": 30000,
            "cote_matin": 10.0,
            "cote_live": 10.5,
            "ordre_arrivee": 3,
        },
        # 4: REFERRE_APRES_PARTIEL
        {
            "race_id": "A1",
            "date": "2026-11-05",
            "discipline": "ATTELE",
            "hippodrome": "VINCENNES",
            "distance": 2100,
            "handicap_distance": 2100,
            "num_pmu": 4,
            "deferre": "FERRE",
            "avis_entraineur": "NEUTRE",
            "musique": "6a7a",
            "driver_jockey": "D4",
            "entraineur": "E4",
            "gains_carriere": 12000,
            "nb_courses_courues": 9,
            "nb_victoires": 0,
            "nb_places": 2,
            "allocation": 30000,
            "cote_matin": 25.0,
            "cote_live": 26.0,
            "ordre_arrivee": 4,
        },
        # 5: FERRE_HABITUDE
        {
            "race_id": "A1",
            "date": "2026-11-05",
            "discipline": "ATTELE",
            "hippodrome": "VINCENNES",
            "distance": 2100,
            "handicap_distance": 2100,
            "num_pmu": 5,
            "deferre": "FERRE",
            "avis_entraineur": "NEUTRE",
            "musique": "3a4a",
            "driver_jockey": "D5",
            "entraineur": "E5",
            "gains_carriere": 22000,
            "nb_courses_courues": 11,
            "nb_victoires": 1,
            "nb_places": 5,
            "allocation": 30000,
            "cote_matin": 8.0,
            "cote_live": 8.0,
            "ordre_arrivee": 5,
        },
    ])
    past_perfs = pd.DataFrame([
        {"race_id": "A1", "num_pmu": 1, "perf_idx": 0, "deferre": "FERRE", "reduction_km_sec": 74.2, "allocation": 20000, "date_perf": "2026-10-20"},
        {"race_id": "A1", "num_pmu": 1, "perf_idx": 1, "deferre": "FERRE", "reduction_km_sec": 72.8, "allocation": 25000, "date_perf": "2026-10-01"},
        {"race_id": "A1", "num_pmu": 2, "perf_idx": 0, "deferre": "DEFERRE_QUATRE", "reduction_km_sec": 71.5, "allocation": 30000, "date_perf": "2026-10-25"},
        {"race_id": "A1", "num_pmu": 3, "perf_idx": 0, "deferre": "FERRE", "reduction_km_sec": 75.0, "allocation": 18000, "date_perf": "2026-10-18"},
        {"race_id": "A1", "num_pmu": 4, "perf_idx": 0, "deferre": "DEFERRE_ANTERIEURS", "reduction_km_sec": 76.1, "allocation": 15000, "date_perf": "2026-10-10"},
        {"race_id": "A1", "num_pmu": 5, "perf_idx": 0, "deferre": "FERRE", "reduction_km_sec": 73.0, "allocation": 28000, "date_perf": "2026-10-22"},
    ])
    common = build_common_features(df, past_perfs)
    enriched, feat_cols = build_attele_features(common, past_perfs)

    transitions = dict(zip(enriched["num_pmu"], enriched["ferrure_transition"]))
    assert transitions == {
        1: "D4_1RE_FOIS",
        2: "D4_HABITUDE",
        3: "DEFERRE_PARTIEL",
        4: "REFERRE_APRES_PARTIEL",
        5: "FERRE_HABITUDE",
    }

    # Verify best & last RK for runner 1
    assert enriched.loc[enriched["num_pmu"] == 1, "rk_meilleure"].iloc[0] == pytest.approx(72.8)
    assert enriched.loc[enriched["num_pmu"] == 1, "rk_derniere"].iloc[0] == pytest.approx(74.2)

    # Verify alerts for runner 1 and RunnerAlert schema compatibility
    alerts_1 = tag_turfin_alerts(enriched.loc[enriched["num_pmu"] == 1].iloc[0].to_dict(), "ATTELE")
    codes_1 = {a["code"] for a in alerts_1}
    assert {"D4_1RE_FOIS_OUTSIDER", "CHUTE_COTE_30PCT", "AVIS_POSITIF_PRICED_IN"} <= codes_1
    for alert in alerts_1:
        assert {"code", "label", "severity", "etude_id"} <= set(alert.keys())
        validated = RunnerAlert(**alert)
        assert validated.code == alert["code"]

    # Every Stage 1 feature must exist, be numeric, disjoint from forbidden cols, and mapped in FEATURE_GROUPS_ATTELE
    assert set(feat_cols).isdisjoint(FORBIDDEN_STAGE1_COLS)
    assert set(feat_cols) <= set(FEATURE_GROUPS_ATTELE.keys())
    for col in feat_cols:
        assert col in enriched.columns
        assert pd.api.types.is_numeric_dtype(enriched[col]), f"{col} must be numeric"


def test_plat_draw_field_interactions_and_zero_odds_in_feature_list():
    df = pd.DataFrame([
        {
            "race_id": "P1",
            "date": "2026-11-01",
            "discipline": "PLAT",
            "hippodrome": "CHANTILLY",
            "distance": 1200,
            "nb_partants_effectifs": 16,
            "num_pmu": 1,
            "place_corde": 2,
            "handicap_poids": 58.5,
            "oeilleres": "OEILLERES_CLASSIQUES",
            "surface": "GAZON",
            "terrain": "BON",
            "musique": "2p3p",
            "driver_jockey": "J1",
            "entraineur": "E1",
            "gains_carriere": 20000,
            "nb_courses_courues": 5,
            "nb_victoires": 1,
            "nb_places": 3,
            "allocation": 25000,
            "cote_matin": 6.0,
            "cote_live": 5.5,
            "ordre_arrivee": 1,
        },
        {
            "race_id": "P1",
            "date": "2026-11-01",
            "discipline": "PLAT",
            "hippodrome": "CHANTILLY",
            "distance": 1200,
            "nb_partants_effectifs": 16,
            "num_pmu": 2,
            "place_corde": 15,
            "handicap_poids": 56.0,
            "oeilleres": "SANS_OEILLERES",
            "surface": "GAZON",
            "terrain": "BON",
            "musique": "6p",
            "driver_jockey": "J2",
            "entraineur": "E2",
            "gains_carriere": 10000,
            "nb_courses_courues": 4,
            "nb_victoires": 0,
            "nb_places": 1,
            "allocation": 25000,
            "cote_matin": 12.0,
            "cote_live": 14.0,
            "ordre_arrivee": 5,
        },
    ])
    common = build_common_features(df, pd.DataFrame())
    enriched, feat_cols = build_plat_features(common, pd.DataFrame())
    assert set(feat_cols).isdisjoint(FORBIDDEN_STAGE1_COLS)
    assert enriched.loc[enriched["num_pmu"] == 1, "corde_relative"].iloc[0] == 2 / 16
    assert enriched.loc[enriched["num_pmu"] == 1, "peloton_bucket"].iloc[0] == "GRAND"
    assert enriched.loc[enriched["num_pmu"] == 1, "distance_bucket"].iloc[0] == "SPRINT"
    assert enriched.loc[enriched["num_pmu"] == 1, "oeilleres_transition"].iloc[0] == "INCONNU"


def test_plat_weights_buckets_surface_affinity_oeilleres_and_feature_groups():
    df = pd.DataFrame([
        {
            "race_id": "P2",
            "date": "2026-11-02",
            "discipline": "PLAT",
            "hippodrome": "DEAUVILLE",
            "distance": 1600,
            "nb_partants_effectifs": 12,
            "num_pmu": 1,
            "place_corde": 3,
            "handicap_poids": 60.0,
            "valeur_handicap": 38.5,
            "oeilleres": "OEILLERES_AUSTRALIENNES",
            "surface": "PSF",
            "terrain": "STANDARD",
            "musique": "1p3p5p",
            "driver_jockey": "J1",
            "entraineur": "E1",
            "gains_carriere": 40000,
            "nb_courses_courues": 10,
            "nb_victoires": 2,
            "nb_places": 5,
            "allocation": 30000,
            "cote_matin": 4.0,
            "cote_live": 3.5,
            "ordre_arrivee": 1,
        },
        {
            "race_id": "P2",
            "date": "2026-11-02",
            "discipline": "PLAT",
            "hippodrome": "DEAUVILLE",
            "distance": 1600,
            "nb_partants_effectifs": 12,
            "num_pmu": 2,
            "place_corde": 10,
            "handicap_poids": 56.0,
            "valeur_handicap": 35.0,
            "oeilleres": "SANS_OEILLERES",
            "surface": "PSF",
            "terrain": "STANDARD",
            "musique": "4p2p",
            "driver_jockey": "J2",
            "entraineur": "E2",
            "gains_carriere": 15000,
            "nb_courses_courues": 6,
            "nb_victoires": 0,
            "nb_places": 3,
            "allocation": 30000,
            "cote_matin": 10.0,
            "cote_live": 11.0,
            "ordre_arrivee": 2,
        },
        {
            "race_id": "P3",
            "date": "2026-11-02",
            "discipline": "PLAT",
            "hippodrome": "LONGCHAMP",
            "distance": 2400,
            "nb_partants_effectifs": 8,
            "num_pmu": 1,
            "place_corde": 1,
            "handicap_poids": 57.0,
            "valeur_handicap": 42.0,
            "oeilleres": "SANS_OEILLERES",
            "surface": "GAZON",
            "terrain": "SOUPLE",
            "musique": "2p1p",
            "driver_jockey": "J3",
            "entraineur": "E3",
            "gains_carriere": 60000,
            "nb_courses_courues": 8,
            "nb_victoires": 3,
            "nb_places": 6,
            "allocation": 50000,
            "cote_matin": 2.5,
            "cote_live": 2.4,
            "ordre_arrivee": 1,
        },
    ])
    past_perfs = pd.DataFrame([
        {
            "race_id": "P2",
            "num_pmu": 1,
            "perf_idx": 0,
            "date_perf": "2026-10-15",
            "distance": 1600,
            "allocation": 20000,
            "oeilleres": "SANS_OEILLERES",
            "handicap_poids": 58.0,
            "place_arrivee": 2,
            "surface": "PSF",
            "terrain": "STANDARD",
        },
        {
            "race_id": "P2",
            "num_pmu": 1,
            "perf_idx": 1,
            "date_perf": "2026-09-20",
            "distance": 1500,
            "allocation": 20000,
            "oeilleres": "SANS_OEILLERES",
            "handicap_poids": 57.5,
            "place_arrivee": 5,
            "surface": "PSF",
            "terrain": "STANDARD",
        },
        {
            "race_id": "P2",
            "num_pmu": 2,
            "perf_idx": 0,
            "date_perf": "2026-10-10",
            "distance": 2000,
            "allocation": 25000,
            "oeilleres": "OEILLERES_CLASSIQUES",
            "handicap_poids": 57.0,
            "place_arrivee": 4,
            "surface": "GAZON",
            "terrain": "BON",
        },
    ])
    common = build_common_features(df, past_perfs)
    enriched, feat_cols = build_plat_features(common, past_perfs)

    r_p2_1 = enriched[(enriched["race_id"] == "P2") & (enriched["num_pmu"] == 1)].iloc[0]
    r_p2_2 = enriched[(enriched["race_id"] == "P2") & (enriched["num_pmu"] == 2)].iloc[0]
    r_p3_1 = enriched[(enriched["race_id"] == "P3") & (enriched["num_pmu"] == 1)].iloc[0]

    assert r_p2_1["peloton_bucket"] == "MOYEN"
    assert r_p2_1["distance_bucket"] == "MILE"
    assert r_p3_1["peloton_bucket"] == "PETIT"
    assert r_p3_1["distance_bucket"] == "FOND"
    assert r_p2_1["poids_delta_field"] == pytest.approx(2.0)
    assert r_p2_2["poids_delta_field"] == pytest.approx(-2.0)
    assert r_p2_1["poids_delta_prev"] == pytest.approx(2.0)
    assert r_p2_2["poids_delta_prev"] == pytest.approx(-1.0)
    assert r_p2_1["oeilleres_transition"] == "OEILLERES_1RE_FOIS"
    assert r_p2_2["oeilleres_transition"] == "OEILLERES_RETIREES"
    assert r_p2_1["surface_podium_rate_hist"] == pytest.approx(0.5)
    assert r_p2_1["distance_podium_rate_hist"] == pytest.approx(0.5)
    assert pd.isna(r_p2_2["surface_podium_rate_hist"])

    assert set(feat_cols).isdisjoint(FORBIDDEN_STAGE1_COLS)
    assert set(feat_cols) <= set(FEATURE_GROUPS_PLAT.keys())
    for col in feat_cols:
        assert col in enriched.columns
        assert pd.api.types.is_numeric_dtype(enriched[col]), f"{col} must be numeric"


def test_musique_metrics_rest_days_and_class_ratio():
    df = pd.DataFrame([
        {
            "race_id": "M1",
            "date": "2026-11-10",
            "discipline": "ATTELE",
            "hippodrome": "VINCENNES",
            "num_pmu": 1,
            "driver_jockey": "D1",
            "entraineur": "E1",
            "musique": "1a2a(25)5aDa0a",
            "gains_carriere": 30000,
            "nb_courses_courues": 10,
            "nb_victoires": 2,
            "nb_places": 5,
            "allocation": 40000,
            "cote_matin": 4.0,
            "cote_live": 3.8,
        },
    ])
    past_perfs = pd.DataFrame([
        {"race_id": "M1", "num_pmu": 1, "perf_idx": 0, "date_perf": "2026-10-25", "allocation": 20000},
        {"race_id": "M1", "num_pmu": 1, "perf_idx": 1, "date_perf": "2026-10-01", "allocation": 20000},
    ])
    out = build_common_features(df, past_perfs)
    row = out.iloc[0]
    assert row["musique_last_rank"] == 1
    assert row["musique_podium_rate_5"] == pytest.approx(2 / 5)
    assert row["musique_disq_rate_5"] == pytest.approx(1 / 5)
    assert row["musique_trend"] > 0  # Recent 1a, 2a better than older 5a, Da, 0a
    assert row["jours_repos"] == 16
    assert row["allocation_ratio"] == pytest.approx(2.0)


def test_human_rolling_stats_accumulate_on_following_day_and_handle_empty_df():
    df = pd.DataFrame([
        {
            "race_id": "2026-06-09_R1_C1",
            "date": "2026-06-09",
            "discipline": "ATTELE",
            "hippodrome": "VINCENNES",
            "num_pmu": 1,
            "driver_jockey": "RAFFIN",
            "entraineur": "BAZIRE",
            "ordre_arrivee": 5,
            "musique": "5a",
        },
        {
            "race_id": "2026-06-10_R1_C1",
            "date": "2026-06-10",
            "discipline": "ATTELE",
            "hippodrome": "VINCENNES",
            "num_pmu": 1,
            "driver_jockey": "RAFFIN",
            "entraineur": "BAZIRE",
            "ordre_arrivee": 1,
            "musique": "5a",
        },
        {
            "race_id": "2026-06-11_R1_C1",
            "date": "2026-06-11",
            "discipline": "ATTELE",
            "hippodrome": "VINCENNES",
            "num_pmu": 1,
            "driver_jockey": "RAFFIN",
            "entraineur": "BAZIRE",
            "ordre_arrivee": 3,
            "musique": "1a",
        },
    ])
    out = build_common_features(df, pd.DataFrame())
    day2 = out.loc[out["date"] == "2026-06-10", "driver_win_rate_hist"].iloc[0]
    day3 = out.loc[out["date"] == "2026-06-11", "driver_win_rate_hist"].iloc[0]
    assert day3 > day2  # Day 3 sees day 2 win

    # Empty DataFrame round-trip across all three builders
    empty_common = build_common_features(pd.DataFrame(), pd.DataFrame())
    empty_att, att_cols = build_attele_features(empty_common, pd.DataFrame())
    empty_plt, plt_cols = build_plat_features(empty_common, pd.DataFrame())
    assert empty_att.empty and set(att_cols).isdisjoint(FORBIDDEN_STAGE1_COLS)
    assert empty_plt.empty and set(plt_cols).isdisjoint(FORBIDDEN_STAGE1_COLS)


def test_non_contiguous_index_hectogram_weights_and_alert_discipline_scoping():
    df = pd.DataFrame(
        [
            {
                "race_id": "P_HG",
                "date": "2026-11-03",
                "discipline": "PLAT",
                "hippodrome": "SAINT-CLOUD",
                "distance": 1400,
                "nb_partants_effectifs": 10,
                "num_pmu": 1,
                "place_corde": 4,
                "handicap_poids": 585,  # hectograms -> 58.5 kg
                "oeilleres": "SANS_OEILLERES",
                "ferrure_transition": "REFERRE_APRES_D4",
                "avis_entraineur": "NEGATIF",
                "cote_matin": 10.0,
                "cote_live": 6.5,  # -35% -> CHUTE_COTE_30PCT
            },
            {
                "race_id": "P_HG",
                "date": "2026-11-03",
                "discipline": "PLAT",
                "hippodrome": "SAINT-CLOUD",
                "distance": 1400,
                "nb_partants_effectifs": 10,
                "num_pmu": 2,
                "place_corde": 8,
                "handicap_poids": 565,  # hectograms -> 56.5 kg
                "oeilleres": "SANS_OEILLERES",
                "cote_matin": 4.0,
                "cote_live": 4.2,
            },
        ],
        index=[10, 42],
    )
    common = build_common_features(df, pd.DataFrame())
    enriched, _ = build_plat_features(common, pd.DataFrame())
    assert list(enriched.index) == [10, 42]
    assert enriched.loc[10, "handicap_poids"] == pytest.approx(58.5)
    assert enriched.loc[10, "poids_delta_field"] == pytest.approx(1.0)

    # PLAT alerts should NOT emit ATTELE-only alerts, only market alerts
    codes_plat = {a["code"] for a in tag_turfin_alerts(enriched.loc[10].to_dict(), "PLAT")}
    assert codes_plat == {"CHUTE_COTE_30PCT"}

    # Favorite D4_1RE_FOIS (odds <= 15) should NOT emit D4_1RE_FOIS_OUTSIDER
    fav_row = {
        "ferrure_transition": "D4_1RE_FOIS",
        "avis_entraineur": "NEUTRE",
        "cote_matin": 4.5,
        "cote_live": 4.0,
        "variation_cote": (4.0 - 4.5) / 4.5,
    }
    assert tag_turfin_alerts(fav_row, "ATTELE") == []


def test_perf_idx_zero_missing_never_pulls_older_past_perf():
    # ATTELE: perf_idx=0 has deferre=None & date_perf=None; perf_idx=1 has DEFERRE_QUATRE & date_perf
    df_att = pd.DataFrame([
        {
            "race_id": "A_SKIP",
            "date": "2026-11-10",
            "discipline": "ATTELE",
            "hippodrome": "VINCENNES",
            "distance": 2700,
            "handicap_distance": 2700,
            "num_pmu": 1,
            "deferre": "FERRE",
            "avis_entraineur": "NEUTRE",
            "musique": "4a1a",
            "driver_jockey": "D1",
            "entraineur": "E1",
            "nb_courses_courues": 5,
        },
    ])
    pp_att = pd.DataFrame([
        {
            "race_id": "A_SKIP",
            "num_pmu": 1,
            "perf_idx": 0,
            "deferre": None,
            "date_perf": None,
            "reduction_km_sec": None,
            "allocation": 20000,
        },
        {
            "race_id": "A_SKIP",
            "num_pmu": 1,
            "perf_idx": 1,
            "deferre": "DEFERRE_QUATRE",
            "date_perf": "2026-10-01",
            "reduction_km_sec": 73.0,
            "allocation": 20000,
        },
    ])
    common_att = build_common_features(df_att, pp_att)
    enriched_att, _ = build_attele_features(common_att, pp_att)
    # Must NOT pull DEFERRE_QUATRE or date_perf from perf_idx=1
    assert enriched_att["ferrure_transition"].iloc[0] == "FERRE_HABITUDE"
    assert pd.isna(enriched_att["jours_repos"].iloc[0])

    # PLAT: perf_idx=0 has oeilleres=None & handicap_poids=None; perf_idx=1 has values
    df_plt = pd.DataFrame([
        {
            "race_id": "P_SKIP",
            "date": "2026-11-10",
            "discipline": "PLAT",
            "hippodrome": "CHANTILLY",
            "distance": 1600,
            "nb_partants_effectifs": 12,
            "num_pmu": 1,
            "place_corde": 3,
            "handicap_poids": 58.0,
            "oeilleres": "OEILLERES_CLASSIQUES",
            "surface": "GAZON",
            "terrain": "BON",
            "musique": "3p2p",
            "driver_jockey": "J1",
            "entraineur": "E1",
            "nb_courses_courues": 4,
        },
    ])
    pp_plt = pd.DataFrame([
        {
            "race_id": "P_SKIP",
            "num_pmu": 1,
            "perf_idx": 0,
            "oeilleres": None,
            "handicap_poids": None,
            "date_perf": None,
        },
        {
            "race_id": "P_SKIP",
            "num_pmu": 1,
            "perf_idx": 1,
            "oeilleres": "SANS_OEILLERES",
            "handicap_poids": 56.0,
            "date_perf": "2026-10-05",
        },
    ])
    common_plt = build_common_features(df_plt, pp_plt)
    enriched_plt, _ = build_plat_features(common_plt, pp_plt)
    assert enriched_plt["oeilleres_transition"].iloc[0] == "INCONNU"
    assert pd.isna(enriched_plt["poids_delta_prev"].iloc[0])
    assert pd.isna(enriched_plt["jours_repos"].iloc[0])


def test_attele_protege_as_partiel_and_omitted_deferre_as_ferre():
    df = pd.DataFrame([
        # 1: PROTEGE_* today -> PARTIEL -> DEFERRE_PARTIEL
        {
            "race_id": "A_DOM",
            "date": "2026-11-12",
            "discipline": "ATTELE",
            "hippodrome": "VINCENNES",
            "distance": 2700,
            "handicap_distance": 2700,
            "num_pmu": 1,
            "deferre": "PROTEGE_ANTERIEURS_POSTERIEURS",
            "musique": "3a",
            "nb_courses_courues": 6,
        },
        # 2: Omitted deferre (None) on non-debutant today after D4 -> REFERRE_APRES_D4
        {
            "race_id": "A_DOM",
            "date": "2026-11-12",
            "discipline": "ATTELE",
            "hippodrome": "VINCENNES",
            "distance": 2700,
            "handicap_distance": 2700,
            "num_pmu": 2,
            "deferre": None,
            "musique": "2a",
            "nb_courses_courues": 8,
        },
        # 3: Omitted deferre (None) today after PROTEGE_POSTERIEURS (PARTIEL) -> REFERRE_APRES_PARTIEL
        {
            "race_id": "A_DOM",
            "date": "2026-11-12",
            "discipline": "ATTELE",
            "hippodrome": "VINCENNES",
            "distance": 2700,
            "handicap_distance": 2700,
            "num_pmu": 3,
            "deferre": None,
            "musique": "4a",
            "nb_courses_courues": 7,
        },
        # 4: D4 today after omitted deferre (None -> FERRE) at perf_idx=0 -> D4_1RE_FOIS
        {
            "race_id": "A_DOM",
            "date": "2026-11-12",
            "discipline": "ATTELE",
            "hippodrome": "VINCENNES",
            "distance": 2700,
            "handicap_distance": 2700,
            "num_pmu": 4,
            "deferre": "DEFERRE_QUATRE",
            "musique": "5a",
            "nb_courses_courues": 5,
            "cote_matin": 22.0,
            "cote_live": 18.0,
        },
        # 5: Debutant with no past_perfs and deferre=None -> INCONNU
        {
            "race_id": "A_DOM",
            "date": "2026-11-12",
            "discipline": "ATTELE",
            "hippodrome": "VINCENNES",
            "distance": 2700,
            "handicap_distance": 2700,
            "num_pmu": 5,
            "deferre": None,
            "musique": "",
            "nb_courses_courues": 0,
        },
    ])
    pp = pd.DataFrame([
        {"race_id": "A_DOM", "num_pmu": 1, "perf_idx": 0, "deferre": "FERRE", "date_perf": "2026-10-20"},
        {"race_id": "A_DOM", "num_pmu": 2, "perf_idx": 0, "deferre": "DEFERRE_QUATRE", "date_perf": "2026-10-20"},
        {"race_id": "A_DOM", "num_pmu": 3, "perf_idx": 0, "deferre": "PROTEGE_POSTERIEURS", "date_perf": "2026-10-20"},
        {"race_id": "A_DOM", "num_pmu": 4, "perf_idx": 0, "deferre": None, "date_perf": "2026-10-20"},
    ])
    common = build_common_features(df, pp)
    enriched, _ = build_attele_features(common, pp)

    states = dict(zip(enriched["num_pmu"], enriched["deferre_state"]))
    transitions = dict(zip(enriched["num_pmu"], enriched["ferrure_transition"]))
    assert states == {1: "PARTIEL", 2: "FERRE", 3: "FERRE", 4: "D4", 5: "INCONNU"}
    assert transitions == {
        1: "DEFERRE_PARTIEL",
        2: "REFERRE_APRES_D4",
        3: "REFERRE_APRES_PARTIEL",
        4: "D4_1RE_FOIS",
        5: "INCONNU",
    }
    # Verify alerts column on runner 2 and runner 4
    alerts_by_num = dict(zip(enriched["num_pmu"], enriched["alerts"]))
    assert "REFERRE_APRES_D4" in {a["code"] for a in alerts_by_num[2]}
    assert "D4_1RE_FOIS_OUTSIDER" in {a["code"] for a in alerts_by_num[4]}


def test_plat_normalize_terrain_underscore_and_hyphen_codes():
    df = pd.DataFrame([
        {
            "race_id": "P_T1",
            "date": "2026-11-12",
            "discipline": "PLAT",
            "hippodrome": "LONGCHAMP",
            "distance": 2000,
            "nb_partants_effectifs": 10,
            "num_pmu": 1,
            "place_corde": 2,
            "handicap_poids": 57.0,
            "surface": "GAZON",
            "terrain": "TRES_SOUPLE",
            "musique": "1p",
        },
        {
            "race_id": "P_T2",
            "date": "2026-11-12",
            "discipline": "PLAT",
            "hippodrome": "LONGCHAMP",
            "distance": 2000,
            "nb_partants_effectifs": 10,
            "num_pmu": 1,
            "place_corde": 2,
            "handicap_poids": 57.0,
            "surface": "GAZON",
            "terrain": "BON_SOUPLE",
            "musique": "2p",
        },
        {
            "race_id": "P_T3",
            "date": "2026-11-12",
            "discipline": "PLAT",
            "hippodrome": "LONGCHAMP",
            "distance": 2000,
            "nb_partants_effectifs": 10,
            "num_pmu": 1,
            "place_corde": 2,
            "handicap_poids": 57.0,
            "surface": "GAZON",
            "terrain": "BON-SOUPLE",
            "musique": "3p",
        },
        {
            "race_id": "P_T4",
            "date": "2026-11-12",
            "discipline": "PLAT",
            "hippodrome": "LONGCHAMP",
            "distance": 2000,
            "nb_partants_effectifs": 10,
            "num_pmu": 1,
            "place_corde": 2,
            "handicap_poids": 57.0,
            "surface": "GAZON",
            "terrain": "TRES_LOURD",
            "musique": "4p",
        },
    ])
    pp = pd.DataFrame([
        {
            "race_id": "P_T1",
            "num_pmu": 1,
            "perf_idx": 0,
            "date_perf": "2026-10-15",
            "place_arrivee": 1,
            "surface": "GAZON",
            "terrain": "Très souple",
            "distance": 2000,
        },
    ])
    common = build_common_features(df, pp)
    enriched, _ = build_plat_features(common, pp)
    souplesse_by_race = dict(zip(enriched["race_id"], enriched["terrain_souplesse"]))
    assert souplesse_by_race == {
        "P_T1": 5.0,  # TRES_SOUPLE (not 4.0 SOUPLE)
        "P_T2": 3.0,  # BON_SOUPLE (not 4.0 SOUPLE)
        "P_T3": 3.0,  # BON-SOUPLE (not 4.0 SOUPLE)
        "P_T4": 7.0,  # TRES_LOURD -> LOURD
    }
    assert enriched.loc[enriched["race_id"] == "P_T1", "terrain_podium_rate_hist"].iloc[0] == pytest.approx(1.0)


def test_parse_musique_handles_inedit_variants_as_debutant():
    for raw in ("INEDIT", "INÉDIT", "Inédit", ""):
        parsed = parse_musique(raw)
        assert parsed["musique_n_runs"] == 0.0
        assert parsed["musique_disq_rate_5"] == 0.0
        assert parsed["musique_disq_rate_career"] == 0.0
        assert pd.isna(parsed["musique_last_rank"])

    df = pd.DataFrame([
        {
            "race_id": "IN1",
            "date": "2026-11-15",
            "discipline": "ATTELE",
            "hippodrome": "VINCENNES",
            "num_pmu": 1,
            "musique": "INEDIT",
            "nb_courses_courues": 0,
        },
        {
            "race_id": "IN1",
            "date": "2026-11-15",
            "discipline": "ATTELE",
            "hippodrome": "VINCENNES",
            "num_pmu": 2,
            "musique": "INÉDIT",
            "nb_courses_courues": 0,
        },
    ])
    out = build_common_features(df, pd.DataFrame())
    assert (out["musique_n_runs"] == 0.0).all()
    assert (out["musique_disq_rate_5"] == 0.0).all()
    assert (out["is_debutant"] == 1.0).all()


def test_attele_detects_autostart_when_mode_depart_none_and_categorie_particularite_autostart():
    df = pd.DataFrame([
        {
            "race_id": "R_AUTO_CAT",
            "date": "2026-11-15",
            "discipline": "ATTELE",
            "hippodrome": "VINCENNES",
            "distance": 2100,
            "handicap_distance": 2100,
            "num_pmu": 1,
            "musique": "1a",
            "nb_courses_courues": 5,
            "mode_depart": None,
            "categorie_particularite": "AUTOSTART",
        },
        {
            "race_id": "R_AUTO_CAT",
            "date": "2026-11-15",
            "discipline": "ATTELE",
            "hippodrome": "VINCENNES",
            "distance": 2100,
            "handicap_distance": 2100,
            "num_pmu": 12,
            "musique": "2a",
            "nb_courses_courues": 5,
            "mode_depart": None,
            "categorie_particularite": "AUTOSTART",
        },
        {
            "race_id": "R_AUTO_MODE",
            "date": "2026-11-15",
            "discipline": "ATTELE",
            "hippodrome": "ENGHIEN",
            "distance": 2150,
            "handicap_distance": 2150,
            "num_pmu": 5,
            "musique": "3a",
            "nb_courses_courues": 4,
            "mode_depart": "AUTOSTART",
            "categorie_particularite": None,
        },
        {
            "race_id": "R_VOLTE",
            "date": "2026-11-15",
            "discipline": "ATTELE",
            "hippodrome": "VINCENNES",
            "distance": 2700,
            "handicap_distance": 2700,
            "num_pmu": 3,
            "musique": "4a",
            "nb_courses_courues": 6,
            "mode_depart": "VOLTE",
            "categorie_particularite": "COURSE_A_CONDITIONS",
        },
    ])
    common = build_common_features(df, pd.DataFrame())
    enriched, _ = build_attele_features(common, pd.DataFrame())

    r1 = enriched[(enriched["race_id"] == "R_AUTO_CAT") & (enriched["num_pmu"] == 1)].iloc[0]
    r12 = enriched[(enriched["race_id"] == "R_AUTO_CAT") & (enriched["num_pmu"] == 12)].iloc[0]
    r_mode = enriched[enriched["race_id"] == "R_AUTO_MODE"].iloc[0]
    r_volte = enriched[enriched["race_id"] == "R_VOLTE"].iloc[0]

    assert r1["is_autostart"] == 1.0
    assert r1["autostart_num"] == 1.0
    assert r1["autostart_seconde_ligne"] == 0.0

    assert r12["is_autostart"] == 1.0
    assert r12["autostart_num"] == 12.0
    assert r12["autostart_seconde_ligne"] == 1.0

    assert r_mode["is_autostart"] == 1.0
    assert r_mode["autostart_num"] == 5.0
    assert r_mode["autostart_seconde_ligne"] == 0.0

    assert r_volte["is_autostart"] == 0.0
    assert pd.isna(r_volte["autostart_num"])
    assert r_volte["autostart_seconde_ligne"] == 0.0


def test_attele_prev_deferre_historical_fallback_and_three_r_typo():
    # Real PMU past_perfs omits deferre (100% None); prior race in history_df supplies it strictly (< date)
    history = pd.DataFrame([
        {"race_id": "2026-10-01_R1_C1", "date": "2026-10-01", "discipline": "ATTELE", "nom": "JAGUAR", "deferre": "DEFERRE_ANTERIEURS_POSTERIEURS"},
        {"race_id": "2026-10-05_R1_C1", "date": "2026-10-05", "discipline": "ATTELE", "nom": "IDOLE", "deferre": None},  # shod on PMU
    ])
    today = pd.DataFrame([
        # JAGUAR ran D4 on Oct 1 -> now shod (None) => REFERRE_APRES_D4
        {"race_id": "2026-11-27_R1_C1", "date": "2026-11-27", "discipline": "ATTELE", "hippodrome": "VINCENNES", "distance": 2700, "handicap_distance": 2700, "num_pmu": 1, "nom": "JAGUAR", "deferre": None, "nb_courses_courues": 12, "musique": "1a"},
        # IDOLE ran shod (None) on Oct 5 -> now D4 => D4_1RE_FOIS
        {"race_id": "2026-11-27_R1_C1", "date": "2026-11-27", "discipline": "ATTELE", "hippodrome": "VINCENNES", "distance": 2700, "handicap_distance": 2700, "num_pmu": 2, "nom": "IDOLE", "deferre": "DEFERRE_ANTERIEURS_POSTERIEURS", "nb_courses_courues": 8, "musique": "4a"},
        # UNKNOWN_HORSE has null deferre in past_perfs and no history -> INCONNU (never falsely D4_1RE_FOIS)
        {"race_id": "2026-11-27_R1_C1", "date": "2026-11-27", "discipline": "ATTELE", "hippodrome": "VINCENNES", "distance": 2700, "handicap_distance": 2700, "num_pmu": 3, "nom": "NEWCOMER", "deferre": "PROTEGE_ANTERIEURS_DEFERRRE_POSTERIEURS", "nb_courses_courues": 5, "musique": "3a"},
    ])
    past_perfs = pd.DataFrame([
        {"race_id": "2026-11-27_R1_C1", "num_pmu": 1, "perf_idx": 0, "date_perf": "2026-10-01", "deferre": None},
        {"race_id": "2026-11-27_R1_C1", "num_pmu": 2, "perf_idx": 0, "date_perf": "2026-10-05", "deferre": None},
        {"race_id": "2026-11-27_R1_C1", "num_pmu": 3, "perf_idx": 0, "date_perf": "2026-10-10", "deferre": None},
    ])
    common = build_common_features(today, past_perfs)
    enriched, _ = build_attele_features(common, past_perfs, history_df=history)

    assert enriched.loc[enriched["num_pmu"] == 1, "ferrure_transition"].iloc[0] == "REFERRE_APRES_D4"
    assert enriched.loc[enriched["num_pmu"] == 2, "ferrure_transition"].iloc[0] == "D4_1RE_FOIS"
    assert enriched.loc[enriched["num_pmu"] == 3, "deferre_state"].iloc[0] == "PARTIEL"
    assert enriched.loc[enriched["num_pmu"] == 3, "ferrure_transition"].iloc[0] == "INCONNU"


def test_plat_detects_psf_from_terrain_even_when_surface_says_gazon():
    df = pd.DataFrame([
        {"race_id": "P_PSF", "date": "2026-11-27", "discipline": "PLAT", "hippodrome": "PORNICHET", "distance": 1700, "nb_partants_effectifs": 14, "num_pmu": 1, "place_corde": 3, "handicap_poids": 58.0, "surface": "GAZON", "terrain": "PSF STANDARD", "musique": "2p"},
        {"race_id": "P_GAZ", "date": "2026-11-27", "discipline": "PLAT", "hippodrome": "CHANTILLY", "distance": 1600, "nb_partants_effectifs": 14, "num_pmu": 1, "place_corde": 3, "handicap_poids": 58.0, "surface": "GAZON", "terrain": "BON SOUPLE", "musique": "2p"},
    ])
    common = build_common_features(df, pd.DataFrame())
    enriched, _ = build_plat_features(common, pd.DataFrame())
    assert enriched.loc[enriched["race_id"] == "P_PSF", "is_psf"].iloc[0] == 1.0
    assert enriched.loc[enriched["race_id"] == "P_GAZ", "is_psf"].iloc[0] == 0.0



