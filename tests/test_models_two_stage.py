"""Tests for the Two-Stage Probability Engine (Stage1Model + Stage2Calibrator)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import check_grad

from core.models.stage1 import Stage1Model
from core.models.stage2 import Stage2Calibrator, _race_nll_and_grad
from core.schemas import FactorImpact


def _synthetic_races(
    n_races: int = 30, runners_per_race: int = 8, seed: int = 42
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(n_races):
        strength = rng.normal(0, 1, size=runners_per_race)
        probs = np.exp(strength) / np.exp(strength).sum()
        winner = int(rng.choice(runners_per_race, p=probs))
        for i in range(runners_per_race):
            c_mat = max(1.3, round(1.0 / (probs[i] * 1.18), 1))
            c_live = max(1.2, round(c_mat * (0.85 if i == winner else 1.05), 1))
            rows.append(
                {
                    "race_id": f"R{r}",
                    "date": f"2026-06-{(r % 28) + 1:02d}",
                    "num_pmu": i + 1,
                    "f_form": float(strength[i] + rng.normal(0, 0.3)),
                    "f_speed": float(strength[i] * 0.7 + rng.normal(0, 0.4)),
                    "ordre_arrivee": (
                        1
                        if i == winner
                        else (2 if i == (winner + 1) % runners_per_race else 6)
                    ),
                    "cote_matin": c_mat,
                    "cote_live": c_live,
                    "proba_marche_live": 1.0 / c_live,
                    "log_ratio_cote": float(np.log(c_live / c_mat)),
                }
            )
    df = pd.DataFrame(rows)
    df["proba_marche_live"] = df["proba_marche_live"] / df.groupby("race_id")[
        "proba_marche_live"
    ].transform("sum")
    return df


def test_stage1_rejects_any_odds_column():
    df = _synthetic_races(10)
    with pytest.raises(ValueError, match="forbidden"):
        Stage1Model("ATTELE", ["f_form", "cote_matin"], {}).fit(df)


def test_stage1_rejects_forbidden_columns_case_insensitive_and_on_predict():
    df = _synthetic_races(12)
    with pytest.raises(ValueError, match="forbidden"):
        Stage1Model("PLAT", ["f_form", "Cote_Live"], {})

    with pytest.raises(ValueError, match="forbidden"):
        Stage1Model("ATTELE", ["f_form", "PROBA_MARCHE_LIVE"], {})

    model = Stage1Model("ATTELE", ["f_form", "f_speed"], {}).fit(df)
    # Simulate tampering after fit
    model.feature_cols.append("log_ratio_cote")
    with pytest.raises(ValueError, match="forbidden"):
        model.predict_scores(df)


def test_two_stage_produces_calibrated_probs_summing_to_one_and_shap(tmp_path):
    t1 = _synthetic_races(40, seed=1)
    t2 = _synthetic_races(30, seed=2)
    s1 = Stage1Model(
        "ATTELE",
        ["f_form", "f_speed"],
        {"f_form": "Forme récente", "f_speed": "Vitesse / RK"},
    ).fit(t1)
    t2["stage1_score"] = s1.predict_scores(t2)

    s2 = Stage2Calibrator("ATTELE").fit(t2)
    race = t2[t2["race_id"] == "R0"].copy()
    prep = s2.predict_probabilities(race, mode="PREPARATION")
    assert np.isclose(prep["p_fondamentale"].sum(), 1.0, atol=1e-6)
    assert prep["p_predepart"].isna().all()

    pre = s2.predict_probabilities(race, mode="PRE_DEPART")
    assert np.isclose(pre["p_fondamentale"].sum(), 1.0, atol=1e-6)
    assert np.isclose(pre["p_predepart"].sum(), 1.0, atol=1e-6)

    # Missing live odds fallback (Review Focus #3)
    race_no_odds = race.copy()
    race_no_odds["proba_marche_live"] = np.nan
    race_no_odds["log_ratio_cote"] = np.nan
    pre_fallback = s2.predict_probabilities(race_no_odds, mode="PRE_DEPART")
    assert np.allclose(pre_fallback["p_predepart"], pre_fallback["p_fondamentale"])

    # SHAP attributions
    shap_map = s1.explain_race(race, top_k=2)
    assert set(shap_map.keys()) == set(race["num_pmu"])

    # Persistence roundtrip
    s1.save(tmp_path / "s1.pkl")
    s2.save(tmp_path / "s2.json")
    assert np.allclose(
        Stage1Model.load(tmp_path / "s1.pkl").predict_scores(race),
        race["stage1_score"],
    )
    loaded_s2 = Stage2Calibrator.load(tmp_path / "s2.json")
    pre_reloaded = loaded_s2.predict_probabilities(race, mode="PRE_DEPART")
    assert np.allclose(pre_reloaded["p_fondamentale"], pre["p_fondamentale"])
    assert np.allclose(pre_reloaded["p_predepart"], pre["p_predepart"])


def test_stage1_preserves_row_order_handles_nans_and_valid_df():
    t1 = _synthetic_races(35, seed=10)
    val = _synthetic_races(10, seed=11)
    # Shuffle rows across races and inject some NaNs
    t1_shuffled = t1.sample(frac=1.0, random_state=7).copy()
    t1_shuffled.iloc[0, t1_shuffled.columns.get_loc("f_speed")] = np.nan

    model = Stage1Model(
        "PLAT",
        ["f_form", "f_speed"],
        {"f_form": "Forme récente", "f_speed": "Vitesse"},
    ).fit(t1_shuffled, valid_df=val)

    val_shuffled = val.sample(frac=1.0, random_state=99).copy()
    val_shuffled.index = np.arange(1000, 1000 + len(val_shuffled))
    scores_shuffled = model.predict_scores(val_shuffled)
    scores_orig = model.predict_scores(val)

    # Re-align by original row keys (race_id, num_pmu)
    s_map_orig = dict(zip(zip(val["race_id"], val["num_pmu"]), scores_orig))
    s_map_shuf = dict(
        zip(zip(val_shuffled["race_id"], val_shuffled["num_pmu"]), scores_shuffled)
    )
    for k, v in s_map_orig.items():
        assert np.isclose(s_map_shuf[k], v, atol=1e-12)


def test_stage1_explain_race_groups_themes_and_matches_factor_impact():
    t1 = _synthetic_races(40, seed=21)
    t1["f_form_2"] = t1["f_form"] * 0.5 + 0.1
    t1["f_extra"] = -t1["f_speed"] * 0.4

    feature_cols = ["f_form", "f_form_2", "f_speed", "f_extra"]
    feature_groups = {
        "f_form": "Forme récente",
        "f_form_2": "Forme récente",
        "f_speed": "Chrono",
        "f_extra": "Régularité",
    }
    model = Stage1Model("ATTELE", feature_cols, feature_groups).fit(t1)
    race = t1[t1["race_id"] == "R0"].copy()
    shap_map = model.explain_race(race, top_k=2)

    assert set(shap_map.keys()) == set(race["num_pmu"].astype(int))
    for num_pmu, (pos, neg) in shap_map.items():
        assert isinstance(num_pmu, int)
        assert len(pos) <= 2
        assert len(neg) <= 2
        # Verify sorting & signs
        pos_impacts = [d["impact"] for d in pos]
        neg_impacts = [d["impact"] for d in neg]
        assert all(x > 0.0 for x in pos_impacts)
        assert all(x < 0.0 for x in neg_impacts)
        assert pos_impacts == sorted(pos_impacts, reverse=True)
        assert neg_impacts == sorted(neg_impacts)
        # Verify grouped theme deduplication and schema compatibility
        seen_groups = set()
        for item in pos + neg:
            assert {"feature_group", "label", "value_display", "impact"} <= set(
                item.keys()
            )
            assert item["feature_group"] == item["label"]
            assert item["feature_group"] not in seen_groups
            seen_groups.add(item["feature_group"])
            fi = FactorImpact(**item)
            assert fi.label == item["label"]
            assert np.isclose(fi.impact, item["impact"])


def test_stage2_analytical_gradient_matches_finite_difference():
    rng = np.random.default_rng(123)
    races_data = []
    for _ in range(10):
        Z = rng.normal(0, 1, size=(6, 3))
        w = np.zeros(6)
        w[rng.integers(0, 6)] = 1.0
        races_data.append((Z, w))

    # Add a dead-heat race (two co-winners with 0.5 weight each)
    Z_dh = rng.normal(0, 1, size=(5, 3))
    w_dh = np.array([0.5, 0.5, 0.0, 0.0, 0.0])
    races_data.append((Z_dh, w_dh))

    theta0 = np.array([0.7, -0.4, 0.9])
    err = check_grad(
        lambda th: _race_nll_and_grad(th, races_data, l2_reg=1e-3)[0],
        lambda th: _race_nll_and_grad(th, races_data, l2_reg=1e-3)[1],
        theta0,
    )
    assert err < 1e-5


def test_stage2_handles_dead_heats_invalid_races_and_partial_missing_odds(tmp_path):
    t1 = _synthetic_races(40, seed=31)
    t2 = _synthetic_races(25, seed=32)
    s1 = Stage1Model("ATTELE", ["f_form", "f_speed"], {}).fit(t1)
    t2["stage1_score"] = s1.predict_scores(t2)

    # Inject a dead-heat on R0 (two horses finish 1st)
    r0_idx = t2.index[t2["race_id"] == "R0"]
    t2.loc[r0_idx[:2], "ordre_arrivee"] = 1
    # Inject a race with no recorded winner (should be skipped cleanly)
    r1_idx = t2.index[t2["race_id"] == "R1"]
    t2.loc[r1_idx, "ordre_arrivee"] = np.nan
    # Inject a 1-runner race (should be skipped cleanly)
    single_row = t2.iloc[[0]].copy()
    single_row["race_id"] = "R_SINGLE"
    t2_aug = pd.concat([t2, single_row], ignore_index=True)

    s2 = Stage2Calibrator("ATTELE").fit(t2_aug)
    assert s2.is_fitted
    assert s2.t2_metrics["n_races_prep"] == 24  # 25 - R1 (no winner), R_SINGLE skipped

    # Multi-race batch with arbitrary index & missing live odds on ONE race only
    batch = t2[t2["race_id"].isin(["R2", "R3"])].copy()
    batch.index = [100 + i * 3 for i in range(len(batch))]
    batch.loc[batch["race_id"] == "R3", "proba_marche_live"] = np.nan

    res = s2.predict_probabilities(batch, mode="PRE_DEPART")
    assert list(res.index) == list(batch.index)
    # Both races sum to 1.0
    for rid, grp in res.groupby("race_id"):
        assert np.isclose(grp["p_fondamentale"].sum(), 1.0, atol=1e-9)
        assert np.isclose(grp["p_predepart"].sum(), 1.0, atol=1e-9)
    # R3 fell back to p_fondamentale, R2 did NOT (uses live odds)
    r3 = res[res["race_id"] == "R3"]
    r2 = res[res["race_id"] == "R2"]
    assert np.allclose(r3["p_predepart"], r3["p_fondamentale"])
    assert not np.allclose(r2["p_predepart"], r2["p_fondamentale"])

    # JSON artifact structure check
    out_json = tmp_path / "calibrator.json"
    s2.save(out_json)
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["discipline"] == "ATTELE"
    assert isinstance(payload["beta_1"], float)
    assert isinstance(payload["gamma"], list)
    assert isinstance(payload["use_market_anchor"], bool)
    assert "t2_metrics" in payload
    assert len(payload["gamma"]) == (3 if payload["use_market_anchor"] else 2)


def test_stage2_market_anchor_selection_when_market_is_informative():
    """When market probability carries strong orthogonal signal, CV selects Variant B."""
    rng = np.random.default_rng(77)
    rows = []
    for r in range(60):
        # True strength depends heavily on hidden info known to market, weak stage1_score
        hidden_market = rng.normal(0, 1.8, size=8)
        stage1_sig = rng.normal(0, 0.2, size=8)
        true_u = 0.2 * stage1_sig + hidden_market
        probs = np.exp(true_u) / np.exp(true_u).sum()
        winner = int(rng.choice(8, p=probs))
        # Market probability closely mirrors true probs; log_ratio_cote is pure noise
        p_mkt = np.exp(hidden_market) / np.exp(hidden_market).sum()
        for i in range(8):
            rows.append(
                {
                    "race_id": f"M{r}",
                    "date": f"2026-07-{(r % 28) + 1:02d}",
                    "num_pmu": i + 1,
                    "stage1_score": float(stage1_sig[i]),
                    "ordre_arrivee": 1 if i == winner else 5,
                    "proba_marche_live": float(p_mkt[i]),
                    "log_ratio_cote": float(rng.normal(0, 0.05)),
                }
            )
    df_t2 = pd.DataFrame(rows)
    s2 = Stage2Calibrator("PLAT").fit(df_t2)
    assert s2.use_market_anchor is True
    assert len(s2.gamma) == 3
    assert s2.gamma[2] > 0.3
    assert (
        s2.t2_metrics["predepart_cv_logloss_with_anchor"]
        < s2.t2_metrics["predepart_cv_logloss_no_anchor"]
    )


def test_stage2_errors_on_unfitted_or_invalid_mode():
    df = _synthetic_races(5)
    df["stage1_score"] = 0.0
    s2 = Stage2Calibrator("ATTELE")
    with pytest.raises(RuntimeError, match="fitted"):
        s2.predict_probabilities(df, mode="PREPARATION")

    s2.fit(df)
    with pytest.raises(ValueError, match="mode"):
        s2.predict_probabilities(df, mode="INVALID_MODE")


def test_stage2_no_market_anchor_selection_when_market_is_noise():
    """When market probability is pure noise, CV selects Variant A (no market anchor)."""
    rng = np.random.default_rng(88)
    rows = []
    for r in range(60):
        stage1_sig = rng.normal(0, 1.5, size=8)
        probs = np.exp(stage1_sig) / np.exp(stage1_sig).sum()
        winner = int(rng.choice(8, p=probs))
        # Market probability is inverted/uninformative noise
        noisy_mkt = rng.dirichlet(np.ones(8))
        for i in range(8):
            rows.append(
                {
                    "race_id": f"N{r}",
                    "date": f"2026-08-{(r % 28) + 1:02d}",
                    "num_pmu": i + 1,
                    "stage1_score": float(stage1_sig[i]),
                    "ordre_arrivee": 1 if i == winner else 5,
                    "proba_marche_live": float(noisy_mkt[i]),
                    "log_ratio_cote": float(-0.3 if i == winner else 0.05),
                }
            )
    df_t2 = pd.DataFrame(rows)
    s2 = Stage2Calibrator("ATTELE").fit(df_t2)
    assert s2.use_market_anchor is False
    assert len(s2.gamma) == 2
    assert s2.t2_metrics["selected_variant"] == "no_market_anchor"


def test_stage1_integrates_with_task4_feature_groups_and_has_no_streamlit_imports():
    from pathlib import Path
    from core.features.attele import ATTELE_STAGE1_FEATURES, FEATURE_GROUPS_ATTELE
    from core.features.plat import FEATURE_GROUPS_PLAT, PLAT_STAGE1_FEATURES

    # Verify zero Streamlit imports in core/models
    models_dir = Path(__file__).resolve().parent.parent / "core" / "models"
    for py_file in models_dir.glob("*.py"):
        src = py_file.read_text(encoding="utf-8")
        assert "streamlit" not in src.lower()

    # Smoke-fit Stage1Model with full ATTELE and PLAT feature lists & groups
    rng = np.random.default_rng(55)
    for discipline, feat_cols, feat_groups in (
        ("ATTELE", ATTELE_STAGE1_FEATURES, FEATURE_GROUPS_ATTELE),
        ("PLAT", PLAT_STAGE1_FEATURES, FEATURE_GROUPS_PLAT),
    ):
        rows = []
        for r in range(25):
            strength = rng.normal(0, 1, size=6)
            winner = int(np.argmax(strength))
            for i in range(6):
                row = {
                    "race_id": f"{discipline}_R{r}",
                    "num_pmu": i + 1,
                    "ordre_arrivee": 1 if i == winner else 4,
                }
                for c in feat_cols:
                    row[c] = float(strength[i] + rng.normal(0, 0.5))
                rows.append(row)
        df = pd.DataFrame(rows)
        model = Stage1Model(discipline, feat_cols, feat_groups).fit(df)
        race = df[df["race_id"] == f"{discipline}_R0"]
        scores = model.predict_scores(race)
        assert scores.shape == (6,)
        assert np.all(np.isfinite(scores))
        shap_map = model.explain_race(race, top_k=3)
        assert set(shap_map.keys()) == {1, 2, 3, 4, 5, 6}


def test_stage2_imputes_missing_log_ratio_cote_instead_of_full_race_fallback():
    """Missing morning odds (NaN log_ratio_cote) must NOT discard valid live odds."""
    t1 = _synthetic_races(40, seed=61)
    t2 = _synthetic_races(30, seed=62)
    s1 = Stage1Model("ATTELE", ["f_form", "f_speed"], {}).fit(t1)
    t2["stage1_score"] = s1.predict_scores(t2)

    # Inject partial missing cote_matin -> NaN log_ratio_cote on half of T2 races
    t2_partial = t2.copy()
    first_rows = t2_partial.groupby("race_id", sort=False).head(1).index
    t2_partial.loc[first_rows[:15], "log_ratio_cote"] = np.nan

    s2 = Stage2Calibrator("ATTELE").fit(t2_partial)
    # All 30 races must still enter PRE_DEPART fitting since proba_marche_live is valid
    assert s2.t2_metrics["n_races_predepart"] == 30

    # At inference: missing log_ratio_cote on one runner must still use proba_marche_live
    race = t2[t2["race_id"] == "R0"].copy()
    race.iloc[0, race.columns.get_loc("log_ratio_cote")] = np.nan
    pred = s2.predict_probabilities(race, mode="PRE_DEPART")
    assert np.isclose(pred["p_predepart"].sum(), 1.0, atol=1e-9)
    assert not np.allclose(pred["p_predepart"], pred["p_fondamentale"])

    # Also works when log_ratio_cote column is entirely absent
    race_no_lrc = race.drop(columns=["log_ratio_cote"])
    pred_no_lrc = s2.predict_probabilities(race_no_lrc, mode="PRE_DEPART")
    assert np.isclose(pred_no_lrc["p_predepart"].sum(), 1.0, atol=1e-9)
    assert not np.allclose(pred_no_lrc["p_predepart"], pred_no_lrc["p_fondamentale"])

