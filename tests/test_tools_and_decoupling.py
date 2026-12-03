"""Tests for agent-ready core/tools.py facade, Streamlit decoupling, and end-to-end inference."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from core.betting.decision import BetDecisionEngine
from core.betting.payout_estimator import OnlinePayoutEstimator
from core.features.attele import FEATURE_GROUPS_ATTELE, build_attele_features
from core.features.common import build_common_features
from core.ingestion.pmu_client import PMUOnlineClient
from core.models.simulator import RaceSimulator
from core.models.stage1 import Stage1Model
from core.models.stage2 import Stage2Calibrator
from core.schemas import (
    RaceMeta,
    RaceReport,
    Recommendation,
    RunnerAlert,
    RunnerReport,
)
from core.tools import (
    _build_race_meta_from_course_fallback,
    analyze_race,
    explain_runner,
    get_domain_insight,
    list_races,
    simulate_ticket,
)


class _FakeResponse:
    def __init__(self, status_code: int, payload: Any) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> Any:
        return self._payload


class _MockPMUSession:
    """In-memory PMU HTTP session mapping URL suffixes to JSON payloads."""

    def __init__(self, routes: dict[str, Any]) -> None:
        self.routes = routes
        self.calls: list[str] = []

    def get(self, url: str, timeout: float = 15.0) -> _FakeResponse:
        self.calls.append(url)
        for suffix, payload in self.routes.items():
            if url.endswith(suffix):
                return _FakeResponse(200, payload)
        return _FakeResponse(404, None)


def _build_synthetic_attele_artifacts(models_dir: Path) -> Path:
    """Train minimal ATTELE artifacts into `models_dir / 'attele'` for integration tests."""
    rng = np.random.default_rng(7)
    rows: list[dict[str, Any]] = []
    for r_idx in range(36):
        race_id = f"2026-04-{(r_idx % 25) + 1:02d}_R1_C{(r_idx % 4) + 1}"
        date_str = f"2026-04-{(r_idx % 25) + 1:02d}"
        n_runners = 10
        strengths = np.linspace(1.2, -0.6, n_runners) + rng.normal(0.0, 0.75, n_runners)
        order = np.argsort(-strengths)
        ranks = {int(idx): pos + 1 for pos, idx in enumerate(order)}
        probs = np.exp(strengths)
        probs = probs / probs.sum()
        for i in range(n_runners):
            num = i + 1
            cote_m = round(max(1.4, min(60.0, 0.85 / probs[i])), 1)
            cote_l = round(max(1.3, cote_m * float(rng.uniform(0.85, 1.15))), 1)
            rows.append(
                {
                    "race_id": race_id,
                    "date": date_str,
                    "hippodrome": "VINCENNES",
                    "discipline": "ATTELE",
                    "distance": 2700,
                    "corde": "CORDE_GAUCHE",
                    "allocation": 40000.0,
                    "surface": "MACHEFER",
                    "terrain": "BON",
                    "is_quinte": False,
                    "is_pick5": False,
                    "nb_partants_effectifs": n_runners,
                    "num_pmu": num,
                    "nom": f"TROTTEUR_{num}",
                    "age": 5 + (i % 4),
                    "sexe": "HONGRE",
                    "driver_jockey": f"DRV_{i % 5}",
                    "entraineur": f"TRN_{i % 4}",
                    "musique": "1a2a3a" if i < 3 else ("4a5a6a" if i < 6 else "0aDa8a"),
                    "deferre": "DEFERRE_ANTERIEURS_POSTERIEURS" if i < 4 else "FERRE",
                    "oeilleres": None,
                    "avis_entraineur": "POSITIF" if i == 0 else ("NEGATIF" if i == 9 else "NEUTRE"),
                    "handicap_distance": 2700.0,
                    "handicap_poids": None,
                    "valeur_handicap": None,
                    "place_corde": None,
                    "gains_carriere": float(150_000 - i * 12_000),
                    "gains_annee_en_cours": float(45_000 - i * 3_500),
                    "nb_courses_courues": 20 + i,
                    "nb_victoires": max(0, 6 - i // 2),
                    "nb_places": max(1, 10 - i),
                    "cote_matin": cote_m,
                    "cote_live": cote_l,
                    "ordre_arrivee": ranks[i],
                    "incident": None,
                }
            )

    parts_df = pd.DataFrame(rows)
    common_df = build_common_features(parts_df, past_perfs_df=None, history_df=None)
    feat_df, feat_cols = build_attele_features(common_df, past_perfs_df=None)

    split_races = sorted(feat_df["race_id"].unique())
    t1_ids = set(split_races[:18])
    t2_ids = set(split_races[18:])
    df_t1 = feat_df.loc[feat_df["race_id"].isin(t1_ids)].copy()
    df_t2 = feat_df.loc[feat_df["race_id"].isin(t2_ids)].copy()

    stage1 = Stage1Model(
        discipline="ATTELE",
        feature_cols=feat_cols,
        feature_groups=FEATURE_GROUPS_ATTELE,
        n_estimators=25,
        min_child_samples=5,
    ).fit(df_t1)

    df_t2["stage1_score"] = stage1.predict_scores(df_t2)
    stage2 = Stage2Calibrator(discipline="ATTELE", l2_reg=0.1).fit(df_t2)

    payout_est = OnlinePayoutEstimator.default_fallback("ATTELE")
    engine_prep = BetDecisionEngine(
        discipline="ATTELE",
        payout_estimator=payout_est,
    )
    engine_pre = BetDecisionEngine(
        discipline="ATTELE",
        payout_estimator=payout_est,
    )

    disc_dir = models_dir / "attele"
    disc_dir.mkdir(parents=True, exist_ok=True)
    stage1.save(disc_dir / "stage1.pkl")
    stage2.save(disc_dir / "stage2.json")
    (disc_dir / "stern_lambda.json").write_text(
        json.dumps({"discipline": "ATTELE", "stern_lambda": 0.85}),
        encoding="utf-8",
    )
    engine_prep.save(disc_dir / "decision_engine.json")
    engine_pre.save(disc_dir / "decision_engine_predepart.json")
    (disc_dir / "metadata.json").write_text(
        json.dumps({"discipline": "ATTELE", "stern_lambda": 0.85}),
        encoding="utf-8",
    )
    return disc_dir


def test_core_package_has_zero_streamlit_imports():
    for py_file in Path("core").rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(alias.name != "streamlit" for alias in node.names), str(py_file)
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("streamlit"), str(py_file)


def test_get_domain_insight_reads_turfin_json():
    expected_studies = {
        "REFERRE_APRES_D4": "referre",
        "AVIS_ENTRAINEUR_NEGATIF": "avis-entraineur",
        "HAUSSE_COTE_30PCT": "cote-qui-baisse",
        "CHUTE_COTE_30PCT": "cote-qui-baisse",
        "D4_1RE_FOIS_OUTSIDER": "deferre",
        "AVIS_POSITIF_PRICED_IN": "avis-entraineur",
    }
    for code, study_id in expected_studies.items():
        ins = get_domain_insight(code)
        assert ins["etude_id"] == study_id
        assert "resume" in ins and ins["resume"]
        assert "signal" in ins and ins["signal"]
        assert "categorie" in ins and ins["categorie"]

    with pytest.raises(KeyError):
        get_domain_insight("UNKNOWN_SIGNAL_CODE_XYZ")


def test_simulate_ticket_and_explain_runner_work_from_race_report():
    # 8 runners so E_COUPLE_PLACE satisfies official PMU >= 8 runners eligibility
    probs = [0.28, 0.20, 0.15, 0.11, 0.09, 0.07, 0.06, 0.04]
    runners = [
        RunnerReport(
            num_pmu=i,
            nom=f"H{i}",
            driver_jockey="D",
            entraineur="E",
            p_fondamentale=p,
            p_predepart=p,
            p_marche=p,
            cote_matin=round(1 / p, 1),
            cote_live=round(1 / p, 1),
            variation_cote=0.0,
            edge=0.0,
            ev_sg=-0.1,
            p_place=min(0.95, p * 2.5),
            p_top4=min(0.98, p * 3.0),
            top_positive_factors=[],
            top_negative_factors=[],
            alerts=(
                [
                    RunnerAlert(
                        code="REFERRE_APRES_D4",
                        severity="negative",
                        label="Referré après D4",
                        message="",
                    )
                ]
                if i == 1
                else []
            ),
        )
        for i, p in enumerate(probs, start=1)
    ]
    report = RaceReport(
        race_meta=RaceMeta(
            race_id="29112026_R1_C1",
            date="2026-11-29",
            reunion=1,
            course=1,
            hippodrome="VINCENNES",
            discipline="ATTELE",
            distance=2700,
            nb_partants=len(runners),
            is_quinte=False,
            is_pick5=False,
            mode="PRE_DEPART",
            timestamp_utc="2026-11-29T12:00:00Z",
            readability_score=0.7,
            entropy_norm=0.75,
        ),
        runners=runners,
        bet_candidates=[],
        recommendation=Recommendation(
            bet_type="NO_BET",
            selection_label="Passer",
            ticket_cost=0.0,
            p_hit=0.0,
            expected_roi=0.0,
            summary="",
        ),
    )
    sim = simulate_ticket(report, "E_COUPLE_PLACE", bases=[1, 2], associes=[], flexi=1.0)
    assert sim.eligible is True
    assert sim.ticket_cost == 1.0
    assert sim.n_combos == 1
    assert 0.0 < sim.p_hit < 1.0

    exp = explain_runner(report, 1)
    assert exp.num_pmu == 1
    assert exp.nom == "H1"
    assert len(exp.alerts) == 1
    assert "2,8 %" in exp.alerts[0].message or "D4" in exp.alerts[0].message
    assert "H1" in exp.summary


def test_simulate_ticket_quinte_flexi_breakdown_and_pmu_eligibility():
    probs_12 = [0.22, 0.16, 0.13, 0.10, 0.08, 0.07, 0.06, 0.05, 0.04, 0.04, 0.03, 0.02]
    runners_12 = [
        RunnerReport(
            num_pmu=i,
            nom=f"Q{i}",
            driver_jockey="D",
            entraineur="E",
            p_fondamentale=p,
            p_predepart=p,
            p_marche=p,
            cote_matin=round(1 / p, 1),
            cote_live=round(1 / p, 1),
            variation_cote=0.0,
            edge=0.0,
            ev_sg=-0.1,
            p_place=min(0.95, p * 2.5),
            p_top4=min(0.98, p * 3.0),
            top_positive_factors=[],
            top_negative_factors=[],
            alerts=[],
        )
        for i, p in enumerate(probs_12, start=1)
    ]
    quinte_report = RaceReport(
        race_meta=RaceMeta(
            race_id="2026-11-29_R1_C4",
            date="2026-11-29",
            reunion=1,
            course=4,
            hippodrome="VINCENNES",
            discipline="ATTELE",
            distance=2700,
            nb_partants=12,
            is_quinte=True,
            is_pick5=False,
            mode="PRE_DEPART",
            timestamp_utc="2026-11-29T12:00:00Z",
            readability_score=0.25,
            entropy_norm=0.75,
        ),
        runners=runners_12,
        bet_candidates=[],
        recommendation=Recommendation(
            bet_type="NO_BET",
            selection_label="Passer",
            ticket_cost=0.0,
            p_hit=0.0,
            expected_roi=0.0,
            summary="",
        ),
    )
    # 2 bases + 4 associés = C(4,3) = 4 combos * 2 EUR * 0.5 Flexi = 4.0 EUR
    q_sim = simulate_ticket(
        quinte_report,
        "E_QUINTE_PLUS",
        bases=[1, 2],
        associes=[3, 4, 5, 6],
        flexi=0.5,
    )
    assert q_sim.eligible is True
    assert q_sim.n_combos == 4
    assert q_sim.ticket_cost == 4.0
    assert 0.0 < q_sim.p_hit < 1.0
    assert set(q_sim.p_hit_breakdown.keys()) == {
        "ordre",
        "desordre",
        "bonus_4sur5",
        "bonus_3",
        "any_hit",
    }
    assert np.isclose(
        q_sim.p_hit_breakdown["ordre"]
        + q_sim.p_hit_breakdown["desordre"]
        + q_sim.p_hit_breakdown["bonus_4sur5"]
        + q_sim.p_hit_breakdown["bonus_3"],
        q_sim.p_hit,
        atol=1e-6,
    )
    assert q_sim.expected_payout > 0.0

    # Small 7-runner race: E_COUPLE_PLACE is ineligible per PMU rules, E_COUPLE_GAGNANT is eligible
    small_report = quinte_report.model_copy(
        update={
            "race_meta": quinte_report.race_meta.model_copy(
                update={"nb_partants": 7, "is_quinte": False}
            ),
            "runners": runners_12[:7],
        }
    )
    cp_inelig = simulate_ticket(small_report, "E_COUPLE_PLACE", bases=[1, 2], associes=[], flexi=1.0)
    assert cp_inelig.eligible is False
    assert cp_inelig.p_hit == 0.0
    assert "8 partants" in cp_inelig.notes

    cg_elig = simulate_ticket(small_report, "E_COUPLE_GAGNANT", bases=[1, 2], associes=[], flexi=1.0)
    assert cg_elig.eligible is True
    assert 0.0 < cg_elig.p_hit < 1.0


def test_list_races_and_analyze_race_end_to_end_with_mocked_client(tmp_path: Path):
    models_dir = tmp_path / "artifacts" / "models"
    _build_synthetic_attele_artifacts(models_dir)

    date_iso = "2026-11-29"
    date_str = "29112026"

    programme_payload = {
        "programme": {
            "reunions": [
                {
                    "numOfficiel": 2,
                    "pays": {"code": "BEL"},
                    "hippodrome": {"libelleCourt": "MONS"},
                    "courses": [
                        {
                            "numOrdre": 1,
                            "discipline": "ATTELE",
                            "statut": "A_PARTIR",
                            "distance": 2300,
                            "nombreDeclaresPartants": 10,
                            "paris": [],
                        }
                    ],
                },
                {
                    "numOfficiel": 1,
                    "pays": {"code": "FRA"},
                    "hippodrome": {"libelleCourt": "VINCENNES"},
                    "courses": [
                        {
                            "numOrdre": 3,
                            "discipline": "PLAT",
                            "statut": "A_PARTIR",
                            "distance": 1600,
                            "nombreDeclaresPartants": 12,
                            "paris": [],
                        },
                        {
                            "numOrdre": 2,
                            "discipline": "OBSTACLE",
                            "statut": "A_PARTIR",
                            "distance": 3600,
                            "nombreDeclaresPartants": 10,
                            "paris": [],
                        },
                        {
                            "numOrdre": 1,
                            "discipline": "ATTELE",
                            "statut": "A_PARTIR",
                            "distance": 2700,
                            "corde": "CORDE_GAUCHE",
                            "montantPrix": 45000,
                            "nombreDeclaresPartants": 10,
                            "paris": [{"typePari": "E_SIMPLE_GAGNANT"}],
                        },
                    ],
                },
            ]
        }
    }

    course_payload = {
        "typePiste": "MACHEFER",
        "penetrometre": {"intitule": "BON"},
        "corde": "CORDE_GAUCHE",
        "categorieParticularite": "AUTOSTART",
    }

    # 10 active starters + 1 non-partant; #1 has strong live odds drop (-35%), #2 referré après D4 + odds rise (+40%)
    raw_participants: list[dict[str, Any]] = []
    odds_pairs = [
        (4.0, 2.5),  # #1 drop -37.5% -> CHUTE_COTE_30PCT
        (5.0, 7.2),  # #2 rise +44% + REFERRE_APRES_D4
        (6.0, 6.0),
        (8.0, 8.2),
        (10.0, 9.5),
        (12.0, 12.5),
        (15.0, 16.0),
        (20.0, 21.0),
        (25.0, 24.0),
        (35.0, 38.0),
    ]
    for i, (cm, cl) in enumerate(odds_pairs, start=1):
        raw_participants.append(
            {
                "numPmu": i,
                "nom": f"CHEVAL_{i}",
                "statut": "PARTANT",
                "age": 6,
                "sexe": "HONGRE",
                "driver": f"DRV_{i % 5}",
                "entraineur": f"TRN_{i % 4}",
                "musique": "1a2a1a" if i == 1 else "3a4a5a",
                "deferre": "FERRE" if i == 2 else "DEFERRE_ANTERIEURS_POSTERIEURS",
                "avisEntraineur": "NEGATIF" if i == 10 else ("POSITIF" if i == 1 else "NEUTRE"),
                "handicapDistance": 2700,
                "gainsParticipant": {"gainsCarriere": 120000 - i * 8000, "gainsAnneeEnCours": 30000},
                "nombreCourses": 25,
                "nombreVictoires": max(0, 6 - i // 2),
                "nombrePlaces": 10,
                "dernierRapportReference": {"rapport": cm},
                "dernierRapportDirect": {"rapport": cl},
            }
        )
    raw_participants.append({"numPmu": 11, "nom": "NON_PARTANT", "statut": "NON_PARTANT"})

    perfs_payload = {
        "participants": [
            {
                "numPmu": 2,
                "coursesCourues": [
                    {
                        "date": "2026-11-10",
                        "hippodrome": {"libelleCourt": "VINCENNES"},
                        "discipline": "ATTELE",
                        "distance": 2700,
                        "allocation": 40000,
                        "participants": [
                            {
                                "numPmu": 2,
                                "sonNumPmu": True,
                                "deferre": "DEFERRE_ANTERIEURS_POSTERIEURS",
                                "place": {"place": 3},
                                "reductionKilometrique": "1'13\"5",
                            }
                        ],
                    }
                ],
            }
        ]
    }

    routes = {
        f"/programme/{date_str}": programme_payload,
        f"/programme/{date_str}/R1/C1": course_payload,
        f"/programme/{date_str}/R1/C1/participants?specialisation=INTERNET": {"participants": raw_participants},
        f"/programme/{date_str}/R1/C1/performances-detaillees/pretty": perfs_payload,
    }
    session = _MockPMUSession(routes)
    client = PMUOnlineClient(
        cache_dir=tmp_path / "cache",
        snapshot_dir=tmp_path / "snapshots",
        sleep_range=(0.0, 0.0),
        session=session,  # type: ignore[arg-type]
    )

    # 1. list_races returns only FRA ATTELE/PLAT (including A_PARTIR upcoming races), sorted
    races = list_races(date_iso, client=client)
    assert len(races) == 2
    assert [(r["reunion"], r["course"], r["discipline"]) for r in races] == [
        (1, 1, "ATTELE"),
        (1, 3, "PLAT"),
    ]

    # 2. analyze_race in PREPARATION mode (no live snapshot, no cote_live leakage, degrades gracefully without history_dir)
    rep_prep = analyze_race(
        date_iso,
        reunion=1,
        course=1,
        mode="PREPARATION",
        budget_eur=10.0,
        refresh_live=False,
        artifacts_dir=models_dir,
        history_dir=tmp_path / "nonexistent_parquet",
        client=client,
        n_draws=2_000,
    )
    assert isinstance(rep_prep, RaceReport)
    assert rep_prep.race_meta.discipline == "ATTELE"
    assert rep_prep.race_meta.nb_partants == 10
    assert rep_prep.race_meta.mode == "PREPARATION"
    assert 0.0 <= rep_prep.race_meta.entropy_norm <= 1.0
    assert np.isclose(
        rep_prep.race_meta.readability_score, 1.0 - rep_prep.race_meta.entropy_norm, atol=1e-9
    )
    assert len(rep_prep.runners) == 10
    assert np.isclose(sum(r.p_fondamentale for r in rep_prep.runners), 1.0, atol=1e-5)
    assert all(r.p_predepart is None and r.cote_live is None for r in rep_prep.runners)
    # Live drift alerts must NOT appear in PREPARATION mode
    all_prep_codes = {a.code for r in rep_prep.runners for a in r.alerts}
    assert "CHUTE_COTE_30PCT" not in all_prep_codes
    assert "HAUSSE_COTE_30PCT" not in all_prep_codes
    assert "REFERRE_APRES_D4" in all_prep_codes
    assert len(rep_prep.bet_candidates) == 7
    assert list((tmp_path / "snapshots").glob("*.json")) == []

    # JSON roundtrip validation
    roundtripped = RaceReport.model_validate_json(rep_prep.model_dump_json())
    assert roundtripped.race_meta.race_id == rep_prep.race_meta.race_id
    assert len(roundtripped.runners) == 10

    # 3. analyze_race in PRE_DEPART mode writes live snapshot and uses live odds
    calls_before_pre = len(session.calls)
    rep_pre = analyze_race(
        date_iso,
        reunion=1,
        course=1,
        mode="PRE_DEPART",
        budget_eur=10.0,
        refresh_live=False,
        artifacts_dir=models_dir,
        history_dir=tmp_path / "nonexistent_parquet",
        client=client,
        n_draws=2_000,
    )
    assert rep_pre.race_meta.mode == "PRE_DEPART"
    assert all(r.p_predepart is not None for r in rep_pre.runners)
    assert np.isclose(sum(r.p_predepart or 0.0 for r in rep_pre.runners), 1.0, atol=1e-5)
    # Participants endpoint must have bypassed cache on PRE_DEPART
    assert any(
        c.endswith("/participants?specialisation=INTERNET")
        for c in session.calls[calls_before_pre:]
    )
    snapshots = list((tmp_path / "snapshots").glob("*.json"))
    assert len(snapshots) == 1

    all_pre_codes = {a.code for r in rep_pre.runners for a in r.alerts}
    assert "CHUTE_COTE_30PCT" in all_pre_codes
    assert "HAUSSE_COTE_30PCT" in all_pre_codes

    # explain_runner & simulate_ticket work seamlessly on the produced RaceReport
    exp2 = explain_runner(rep_pre, 2)
    assert exp2.num_pmu == 2
    assert any(a.code == "REFERRE_APRES_D4" for a in exp2.alerts)

    sim_2s4 = simulate_ticket(rep_pre, "E_DEUX_SUR_QUATRE", bases=[1, 2], associes=[], flexi=1.0)
    assert sim_2s4.eligible is True
    assert sim_2s4.ticket_cost == 3.0
    assert 0.0 < sim_2s4.p_hit < 1.0

    # 4. refresh_live=True in PREPARATION mode also bypasses cache and saves a live snapshot
    calls_before_refresh = len(session.calls)
    rep_refreshed = analyze_race(
        date_iso,
        reunion=1,
        course=1,
        mode="PREPARATION",
        budget_eur=10.0,
        refresh_live=True,
        artifacts_dir=models_dir,
        history_dir=tmp_path / "nonexistent_parquet",
        client=client,
        n_draws=2_000,
    )
    assert rep_refreshed.race_meta.mode == "PREPARATION"
    assert any(
        c.endswith("/participants?specialisation=INTERNET")
        for c in session.calls[calls_before_refresh:]
    )
    assert len(list((tmp_path / "snapshots").glob("*.json"))) == 2

    # 5. Non-FRA race (BEL R2C1) in programme must raise ValueError and not bypass via course fallback
    with pytest.raises(ValueError, match="FRA"):
        analyze_race(
            date_iso,
            reunion=2,
            course=1,
            mode="PREPARATION",
            artifacts_dir=models_dir,
            client=client,
        )

    # 6. Missing discipline artifacts raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        analyze_race(
            date_iso,
            reunion=1,
            course=3,
            mode="PREPARATION",
            artifacts_dir=models_dir,
            client=client,
        )


def test_simulate_ticket_simple_multi_runner_order_invariant_and_exact_ev():
    probs = [0.40, 0.18, 0.12, 0.10, 0.07, 0.05, 0.04, 0.04]
    odds = [2.5, 5.5, 8.0, 10.0, 14.0, 18.0, 22.0, 25.0]
    runners = [
        RunnerReport(
            num_pmu=i,
            nom=f"S{i}",
            driver_jockey="D",
            entraineur="E",
            p_fondamentale=p,
            p_predepart=p,
            p_marche=p,
            cote_matin=o,
            cote_live=o,
            variation_cote=0.0,
            edge=0.0,
            ev_sg=p * o - 1.0,
            p_place=min(0.95, p * 2.5),
            p_top4=min(0.98, p * 3.0),
            top_positive_factors=[],
            top_negative_factors=[],
            alerts=[],
        )
        for i, (p, o) in enumerate(zip(probs, odds), start=1)
    ]
    report = RaceReport(
        race_meta=RaceMeta(
            race_id="2026-11-29_R1_C2",
            date="2026-11-29",
            reunion=1,
            course=2,
            hippodrome="VINCENNES",
            discipline="ATTELE",
            distance=2700,
            nb_partants=len(runners),
            is_quinte=False,
            is_pick5=False,
            mode="PRE_DEPART",
            timestamp_utc="2026-11-29T12:00:00Z",
            readability_score=0.7,
            entropy_norm=0.75,
        ),
        runners=runners,
        bet_candidates=[],
        recommendation=Recommendation(
            bet_type="NO_BET",
            selection_label="Passer",
            ticket_cost=0.0,
            p_hit=0.0,
            expected_roi=0.0,
            summary="",
        ),
    )

    sim_ab = simulate_ticket(report, "E_SIMPLE_GAGNANT", bases=[1, 8], associes=[], flexi=1.0, n_draws=20_000)
    sim_ba = simulate_ticket(report, "E_SIMPLE_GAGNANT", bases=[8, 1], associes=[], flexi=1.0, n_draws=20_000)
    assert sim_ab.ticket_cost == 2.0
    assert sim_ab.n_combos == 2
    assert sim_ab.expected_payout == sim_ba.expected_payout
    assert sim_ab.expected_roi == sim_ba.expected_roi

    sim_ref = RaceSimulator({i + 1: p for i, p in enumerate(probs)}, stern_lambda=0.85, n_draws=20_000, seed=42)
    pos_probs = sim_ref.runner_position_probs()
    expected_ev = pos_probs[1]["p_win"] * 2.5 + pos_probs[8]["p_win"] * 25.0
    assert np.isclose(sim_ab.expected_payout, round(expected_ev, 4), atol=1e-6)
    assert np.isclose(sim_ab.expected_roi, (expected_ev - 2.0) / 2.0, atol=1e-6)

    place_ab = simulate_ticket(report, "E_SIMPLE_PLACE", bases=[1, 8], associes=[], flexi=1.0, n_draws=20_000)
    place_ba = simulate_ticket(report, "E_SIMPLE_PLACE", bases=[8, 1], associes=[], flexi=1.0, n_draws=20_000)
    assert place_ab.expected_payout == place_ba.expected_payout
    assert place_ab.expected_roi == place_ba.expected_roi


def test_course_fallback_rejects_non_fra_pays():
    bel_course = {
        "pays": {"code": "BEL"},
        "discipline": "ATTELE",
        "hippodrome": {"libelleCourt": "MONS"},
        "distance": 2300,
    }
    assert _build_race_meta_from_course_fallback("2026-11-29", 2, 1, bel_course) is None

    bel_hippo_course = {
        "discipline": "ATTELE",
        "hippodrome": {"libelleCourt": "MONS", "pays": {"code": "BEL"}},
        "distance": 2300,
    }
    assert _build_race_meta_from_course_fallback("2026-11-29", 2, 1, bel_hippo_course) is None


def test_analyze_race_preparation_blocks_cote_live_from_d4_1re_fois_outsider(tmp_path: Path):
    models_dir = tmp_path / "artifacts" / "models"
    _build_synthetic_attele_artifacts(models_dir)

    date_iso = "2026-11-29"
    date_str = "29112026"
    programme_payload = {
        "programme": {
            "reunions": [
                {
                    "numOfficiel": 1,
                    "pays": {"code": "FRA"},
                    "hippodrome": {"libelleCourt": "VINCENNES"},
                    "courses": [
                        {
                            "numOrdre": 1,
                            "discipline": "ATTELE",
                            "statut": "A_PARTIR",
                            "distance": 2700,
                            "nombreDeclaresPartants": 8,
                            "paris": [{"typePari": "E_SIMPLE_GAGNANT"}],
                        }
                    ],
                }
            ]
        }
    }
    course_payload = {"typePiste": "MACHEFER", "corde": "CORDE_GAUCHE"}

    raw_participants: list[dict[str, Any]] = []
    for i in range(1, 9):
        # Runner #3 is D4 for the 1st time with cote_matin <= 15.0 (8.0) and cote_live > 15.0 (22.0)
        cm = 8.0 if i == 3 else float(3 + i * 2)
        cl = 22.0 if i == 3 else float(3 + i * 2)
        raw_participants.append(
            {
                "numPmu": i,
                "nom": f"CHEVAL_{i}",
                "statut": "PARTANT",
                "age": 6,
                "sexe": "HONGRE",
                "driver": f"DRV_{i % 4}",
                "entraineur": f"TRN_{i % 3}",
                "musique": "3a4a5a",
                "deferre": "DEFERRE_ANTERIEURS_POSTERIEURS" if i == 3 else "FERRE",
                "avisEntraineur": "NEUTRE",
                "handicapDistance": 2700,
                "gainsParticipant": {"gainsCarriere": 80000, "gainsAnneeEnCours": 20000},
                "nombreCourses": 20,
                "nombreVictoires": 2,
                "nombrePlaces": 8,
                "dernierRapportReference": {"rapport": cm},
                "dernierRapportDirect": {"rapport": cl},
            }
        )

    perfs_payload = {
        "participants": [
            {
                "numPmu": 3,
                "coursesCourues": [
                    {
                        "date": "2026-11-10",
                        "hippodrome": {"libelleCourt": "VINCENNES"},
                        "discipline": "ATTELE",
                        "distance": 2700,
                        "allocation": 40000,
                        "participants": [
                            {
                                "numPmu": 3,
                                "sonNumPmu": True,
                                "deferre": "FERRE",
                                "place": {"place": 4},
                                "reductionKilometrique": "1'14\"0",
                            }
                        ],
                    }
                ],
            }
        ]
    }

    routes = {
        f"/programme/{date_str}": programme_payload,
        f"/programme/{date_str}/R1/C1": course_payload,
        f"/programme/{date_str}/R1/C1/participants?specialisation=INTERNET": {"participants": raw_participants},
        f"/programme/{date_str}/R1/C1/performances-detaillees/pretty": perfs_payload,
    }
    session = _MockPMUSession(routes)
    client = PMUOnlineClient(
        cache_dir=tmp_path / "cache",
        snapshot_dir=tmp_path / "snapshots",
        sleep_range=(0.0, 0.0),
        session=session,  # type: ignore[arg-type]
    )

    rep_prep = analyze_race(
        date_iso,
        reunion=1,
        course=1,
        mode="PREPARATION",
        artifacts_dir=models_dir,
        history_dir=tmp_path / "nonexistent_parquet",
        client=client,
        n_draws=2_000,
    )
    r3_prep = next(r for r in rep_prep.runners if r.num_pmu == 3)
    assert "D4_1RE_FOIS_OUTSIDER" not in [a.code for a in r3_prep.alerts]

    rep_pre = analyze_race(
        date_iso,
        reunion=1,
        course=1,
        mode="PRE_DEPART",
        artifacts_dir=models_dir,
        history_dir=tmp_path / "nonexistent_parquet",
        client=client,
        n_draws=2_000,
    )
    r3_pre = next(r for r in rep_pre.runners if r.num_pmu == 3)
    assert "D4_1RE_FOIS_OUTSIDER" in [a.code for a in r3_pre.alerts]


def test_streamlit_app_is_strictly_thin_presentation_layer():
    app_path = Path("app/streamlit_app.py")
    assert app_path.exists(), "app/streamlit_app.py must exist"
    tree = ast.parse(app_path.read_text(encoding="utf-8"))
    forbidden_prefixes = (
        "core.models",
        "core.betting",
        "core.features",
        "core.ingestion",
        "core.backtest",
        "lightgbm",
        "shap",
        "scipy",
        "sklearn",
    )
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(forbidden_prefixes), (
                    f"Streamlit app must stay thin and not import {alias.name}"
                )
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(forbidden_prefixes), (
                f"Streamlit app must stay thin and not import from {node.module}"
            )


def test_simulate_ticket_estimated_win_payout_matches_single_odds_and_handles_zero_p_hit():
    from core.schemas import RaceMeta, RaceReport, Recommendation, RunnerReport
    from core.tools import simulate_ticket

    probs = [0.24, 0.20, 0.16, 0.14, 0.12, 0.08, 0.06]
    odds = [3.8, 4.5, 6.0, 7.0, 9.0, 14.0, 18.0]
    report = RaceReport(
        race_meta=RaceMeta(
            race_id="2026-11-30_R1_C1",
            date="2026-11-30",
            reunion=1,
            course=1,
            hippodrome="VINCENNES",
            discipline="ATTELE",
            distance=2700,
            nb_partants=7,
            is_quinte=False,
            is_pick5=False,
            mode="PRE_DEPART",
            timestamp_utc="2026-11-30T12:00:00Z",
            readability_score=0.22,
            entropy_norm=0.78,
        ),
        runners=[
            RunnerReport(
                num_pmu=i + 1,
                nom=f"H{i + 1}",
                driver_jockey="D",
                entraineur="E",
                p_fondamentale=p,
                p_predepart=p,
                p_marche=p,
                cote_matin=o,
                cote_live=o,
                variation_cote=0.0,
                edge=0.0,
                ev_sg=p * o - 1.0,
                p_place=min(0.9, p * 2.0),
                p_top4=min(0.95, p * 3.0),
            )
            for i, (p, o) in enumerate(zip(probs, odds))
        ],
        bet_candidates=[],
        recommendation=Recommendation(
            bet_type="NO_BET",
            selection_label="Aucun pari",
            ticket_cost=0.0,
            p_hit=0.0,
            expected_roi=0.0,
            summary="",
        ),
    )
    sim = simulate_ticket(report, "E_SIMPLE_GAGNANT", bases=[1], n_draws=5000)
    assert sim.eligible is True
    assert sim.estimated_win_payout == pytest.approx(3.8, rel=1e-3)
    assert sim.expected_payout == pytest.approx(sim.p_hit * 3.8, rel=1e-3)

    # Ineligible bet on 7-runner field -> p_hit == 0.0 -> estimated_win_payout == 0.0 cleanly
    sim_inelig = simulate_ticket(report, "E_COUPLE_PLACE", bases=[1, 2], n_draws=2000)
    assert sim_inelig.eligible is False
    assert sim_inelig.p_hit == 0.0
    assert sim_inelig.estimated_win_payout == 0.0


def test_streamlit_tab1_renders_six_stacked_sections_in_exact_order():
    app_path = Path("app/streamlit_app.py")
    src = app_path.read_text(encoding="utf-8")
    tree = ast.parse(src)

    tab_fn = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_render_tab_analyse"
    )
    called_renderers: list[str] = []
    for node in ast.walk(tab_fn):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id.startswith("_render_"):
                called_renderers.append(node.func.id)

    expected_order = [
        "_render_recommendation_and_ai_section",
        "_render_runner_detail_section",
        "_render_ticket_simulator_section",
        "_render_runners_table",
        "_render_decision_trace",
    ]
    assert called_renderers == expected_order
    # Full-width stacked layout (no 2-column split wrapping detail + simulator)
    assert "Rapport estimé si gagnant" in src
    assert "Retour moyen (EV)" in src
    assert "Gain espéré" not in src
    assert "ai_briefing_cache" in src
    assert "ai_chat_race_key" in src


def test_scan_day_races_categorizes_opportunities_pleasure_events_awaiting_odds_and_failures(
    tmp_path, monkeypatch
):
    from core.betting.decision import ALL_BET_TYPES, BetDecisionEngine
    from core.betting.payout_estimator import OnlinePayoutEstimator
    from core.models.stage1 import Stage1Model
    from core.tools import scan_day_races

    date_iso = "2026-12-03"
    date_str = "03122026"
    models_dir = tmp_path / "models"
    _build_synthetic_attele_artifacts(models_dir)

    # Configure ATTELE PREPARATION decision engine with reasonable thresholds so
    # an obvious morning value edge qualifies as OPPORTUNITE while normal odds go to TICKET_PLAISIR
    disc_dir = models_dir / "attele"
    est = OnlinePayoutEstimator.default_fallback("ATTELE")
    eng = BetDecisionEngine(
        "ATTELE",
        est,
        ev_margins={bt: 0.15 for bt in ALL_BET_TYPES},
        min_p_hit={bt: 0.15 for bt in ALL_BET_TYPES},
        disabled_bet_types={"E_QUINTE_PLUS", "SUPER_PICK_5", "E_COUPLE_GAGNANT", "E_DEUX_SUR_QUATRE"},
    )
    eng.save(disc_dir / "decision_engine.json")

    # Guard: scan_day_races must NOT call TreeSHAP (explain_race)
    def _forbid_shap(*_args, **_kwargs):
        raise AssertionError("scan_day_races must skip TreeSHAP explain_race")

    monkeypatch.setattr(Stage1Model, "explain_race", _forbid_shap)

    def _make_runners(n: int, morning_odds: list[float | None], live_odds: list[float | None]):
        rows = []
        for i in range(1, n + 1):
            # Make runner 1 clearly strongest in fundamental features for readable races
            mus = "1a1a1a" if i == 1 else ("2a2a3a" if i == 2 else "6a7a8a")
            row: dict[str, Any] = {
                "numPmu": i,
                "nom": f"H_{i}",
                "statut": "PARTANT",
                "age": 6,
                "sexe": "HONGRE",
                "driver": f"DRV_{i}",
                "entraineur": f"TRN_{i}",
                "musique": mus,
                "deferre": "DEFERRE_ANTERIEURS_POSTERIEURS" if i == 1 else "FERRE",
                "avisEntraineur": "NEUTRE",
                "handicapDistance": 2700,
                "gainsParticipant": {"gainsCarriere": 150000 if i == 1 else 20000, "gainsAnneeEnCours": 50000 if i == 1 else 5000},
                "nombreCourses": 20,
                "nombreVictoires": 8 if i == 1 else 1,
                "nombrePlaces": 14 if i == 1 else 4,
            }
            if morning_odds[i - 1] is not None:
                row["dernierRapportReference"] = {"rapport": morning_odds[i - 1]}
            if live_odds[i - 1] is not None:
                row["dernierRapportDirect"] = {"rapport": live_odds[i - 1]}
            rows.append(row)
        return {"participants": rows}

    # Build 5 races:
    # C1: Huge morning value on #1 (cote_matin=20.0) -> OPPORTUNITE
    # C2: Readable race, tight morning odds (no +15% EV, >= -20% EV) -> TICKET_PLAISIR or OPPORTUNITE
    # C3: 10-runner Quinté+ -> appears in event_races regardless of tier
    # C4: No morning odds at all (only live odds present -> ignored in PREPARATION!) -> awaiting_odds_races
    # C5: Missing participants route -> fails gracefully into failed_race_ids
    programme_payload = {
        "programme": {
            "reunions": [
                {
                    "numOfficiel": 1,
                    "pays": {"code": "FRA"},
                    "hippodrome": {"libelleCourt": "VINCENNES"},
                    "courses": [
                        {
                            "numOrdre": c,
                            "discipline": "ATTELE",
                            "statut": "A_PARTIR",
                            "distance": 2700,
                            "nombreDeclaresPartants": 10 if c == 3 else 8,
                            "heureDepart": 1796295600000 + c * 1800000,
                            "paris": (
                                [{"typePari": "E_QUINTE_PLUS"}, {"typePari": "E_SIMPLE_GAGNANT"}]
                                if c == 3
                                else [{"typePari": "E_SIMPLE_GAGNANT"}, {"typePari": "E_SIMPLE_PLACE"}]
                            ),
                        }
                        for c in range(1, 6)
                    ],
                }
            ]
        }
    }

    routes: dict[str, Any] = {f"/programme/{date_str}": programme_payload}
    course_detail = {"typePiste": "MACHEFER", "corde": "CORDE_GAUCHE"}
    for c in range(1, 5):
        routes[f"/programme/{date_str}/R1/C{c}"] = course_detail
        routes[f"/programme/{date_str}/R1/C{c}/performances-detaillees/pretty"] = {"participants": []}

    routes[f"/programme/{date_str}/R1/C1/participants?specialisation=INTERNET"] = _make_runners(
        8,
        morning_odds=[20.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0],
        live_odds=[1.5, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0],
    )
    routes[f"/programme/{date_str}/R1/C2/participants?specialisation=INTERNET"] = _make_runners(
        8,
        morning_odds=[2.2, 3.8, 6.5, 9.0, 12.0, 16.0, 20.0, 25.0],
        live_odds=[2.2, 3.8, 6.5, 9.0, 12.0, 16.0, 20.0, 25.0],
    )
    routes[f"/programme/{date_str}/R1/C3/participants?specialisation=INTERNET"] = _make_runners(
        10,
        morning_odds=[4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 15.0, 18.0, 22.0],
        live_odds=[4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 15.0, 18.0, 22.0],
    )
    routes[f"/programme/{date_str}/R1/C4/participants?specialisation=INTERNET"] = _make_runners(
        8,
        morning_odds=[None] * 8,
        live_odds=[2.5, 4.0, 5.0, 7.0, 9.0, 12.0, 15.0, 20.0],
    )
    # C5 intentionally has empty participants -> triggers per-race error isolation
    routes[f"/programme/{date_str}/R1/C5"] = course_detail
    routes[f"/programme/{date_str}/R1/C5/participants?specialisation=INTERNET"] = {"participants": []}

    session = _MockPMUSession(routes)
    client = PMUOnlineClient(
        cache_dir=tmp_path / "cache",
        snapshot_dir=tmp_path / "snapshots",
        sleep_range=(0.0, 0.0),
        session=session,  # type: ignore[arg-type]
    )

    progress_events: list[tuple[int, int, str]] = []
    summary = scan_day_races(
        date_iso,
        budget_eur=10.0,
        disciplines=("ATTELE",),
        artifacts_dir=models_dir,
        history_dir=tmp_path / "nonexistent",
        client=client,
        n_draws=2000,
        progress_callback=lambda cur, tot, lbl: progress_events.append((cur, tot, lbl)),
    )

    assert summary.date == date_iso
    assert summary.mode == "PREPARATION"
    assert summary.n_races_total == 5
    assert summary.n_races_scanned == 4
    assert summary.n_races_failed == 1
    assert f"{date_iso}_R1_C5" in summary.failed_race_ids
    assert len(progress_events) == 5

    # C1 must be an OPPORTUNITY (cote_matin=20.0 on #1 ignored cote_live=1.5!)
    assert any(r.race_id == f"{date_iso}_R1_C1" for r in summary.opportunities)
    # C3 (Quinté+) must appear in event_races with a Quinté+ ticket
    c3_ev = next((r for r in summary.event_races if r.race_id == f"{date_iso}_R1_C3"), None)
    assert c3_ev is not None
    assert any(t.bet_type == "E_QUINTE_PLUS" for t in c3_ev.recommendation.event_tickets)
    # C4 has no cote_matin (only cote_live) -> routed cleanly to awaiting_odds_races
    c4_wait = next((r for r in summary.awaiting_odds_races if r.race_id == f"{date_iso}_R1_C4"), None)
    assert c4_wait is not None
    assert c4_wait.has_morning_odds is False
    assert len(c4_wait.top_runners) == 3
    assert c4_wait.heure_depart is not None and ":" in c4_wait.heure_depart


def test_streamlit_has_daily_summary_as_first_tab_without_date_picker_or_live_mode():
    app_path = Path("app/streamlit_app.py")
    src = app_path.read_text(encoding="utf-8")
    tree = ast.parse(src)

    # Check main() tab order: Synthèse du jour is strictly first
    main_fn = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    tab_labels: list[str] = []
    for node in ast.walk(main_fn):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "tabs"
            and node.args
            and isinstance(node.args[0], ast.List)
        ):
            for elt in node.args[0].elts:
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                    tab_labels.append(elt.value)
    assert len(tab_labels) == 3
    assert "synthèse" in tab_labels[0].lower()
    assert "analyse" in tab_labels[1].lower()
    assert "backtest" in tab_labels[2].lower()

    # Check _render_tab_synthese has NO date_input and NO PRE_DEPART mode
    synth_fn = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_render_tab_synthese"
    )
    synth_src = ast.get_source_segment(src, synth_fn) or ""
    assert "date_input" not in synth_src
    assert "PRE_DEPART" not in synth_src
    assert "scan_day_races" in synth_src
    assert "_render_daily_ai_panel" in synth_src
    ai_fn = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_render_daily_ai_panel"
    )
    ai_src = ast.get_source_segment(src, ai_fn) or ""
    assert "generate_daily_briefing" in ai_src
    assert "prefill_race" in src


def test_scan_day_races_refresh_programme_updates_stale_morning_odds_cache(tmp_path):
    from core.betting.decision import ALL_BET_TYPES, BetDecisionEngine
    from core.betting.payout_estimator import OnlinePayoutEstimator
    from core.llm.race_analyst import build_daily_context_payload
    from core.tools import scan_day_races

    date_iso = "2026-12-03"
    date_str = "03122026"
    models_dir = tmp_path / "models"
    _build_synthetic_attele_artifacts(models_dir)
    eng = BetDecisionEngine(
        "ATTELE",
        OnlinePayoutEstimator.default_fallback("ATTELE"),
        ev_margins={bt: 0.15 for bt in ALL_BET_TYPES},
        min_p_hit={bt: 0.15 for bt in ALL_BET_TYPES},
        disabled_bet_types={"E_QUINTE_PLUS", "SUPER_PICK_5", "E_COUPLE_GAGNANT", "E_DEUX_SUR_QUATRE"},
    )
    eng.save(models_dir / "attele" / "decision_engine.json")

    programme_payload = {
        "programme": {
            "reunions": [
                {
                    "numOfficiel": 1,
                    "pays": {"code": "FRA"},
                    "hippodrome": {"libelleCourt": "VINCENNES"},
                    "courses": [
                        {
                            "numOrdre": 1,
                            "discipline": "ATTELE",
                            "statut": "A_PARTIR",
                            "distance": 2700,
                            "nombreDeclaresPartants": 8,
                            "paris": [{"typePari": "E_SIMPLE_GAGNANT"}],
                        }
                    ],
                }
            ]
        }
    }

    def _parts_payload(with_morning_odds: bool) -> dict[str, Any]:
        rows = []
        for i in range(1, 9):
            row: dict[str, Any] = {
                "numPmu": i,
                "nom": f"H_{i}",
                "statut": "PARTANT",
                "age": 6,
                "sexe": "HONGRE",
                "driver": f"DRV_{i}",
                "entraineur": f"TRN_{i}",
                "musique": "1a1a1a" if i == 1 else "6a7a8a",
                "deferre": "DEFERRE_ANTERIEURS_POSTERIEURS" if i == 1 else "FERRE",
                "avisEntraineur": "NEUTRE",
                "handicapDistance": 2700,
                "gainsParticipant": {"gainsCarriere": 150000 if i == 1 else 15000, "gainsAnneeEnCours": 40000 if i == 1 else 3000},
                "nombreCourses": 20,
                "nombreVictoires": 8 if i == 1 else 1,
                "nombrePlaces": 14 if i == 1 else 4,
            }
            if with_morning_odds:
                row["dernierRapportReference"] = {"rapport": 20.0 if i == 1 else float(3 + i)}
            rows.append(row)
        return {"participants": rows}

    routes: dict[str, Any] = {
        f"/programme/{date_str}": programme_payload,
        f"/programme/{date_str}/R1/C1": {"typePiste": "MACHEFER", "corde": "CORDE_GAUCHE"},
        f"/programme/{date_str}/R1/C1/participants?specialisation=INTERNET": _parts_payload(False),
        f"/programme/{date_str}/R1/C1/performances-detaillees/pretty": {"participants": []},
    }
    session = _MockPMUSession(routes)
    client = PMUOnlineClient(
        cache_dir=tmp_path / "cache",
        snapshot_dir=tmp_path / "snapshots",
        sleep_range=(0.0, 0.0),
        session=session,  # type: ignore[arg-type]
    )

    # First scan early morning: no morning odds -> awaiting_odds_races & cached on disk
    s1 = scan_day_races(
        date_iso,
        disciplines=("ATTELE",),
        artifacts_dir=models_dir,
        history_dir=tmp_path / "nonexistent",
        client=client,
        n_draws=2000,
    )
    assert len(s1.awaiting_odds_races) == 1
    ctx1 = build_daily_context_payload(s1)
    assert ctx1["en_attente_cotes_matin"][0]["tier"] == "EN_ATTENTE_COTES"

    # Later morning: PMU publishes morning odds -> refresh_programme=True must bypass stale cache
    routes[f"/programme/{date_str}/R1/C1/participants?specialisation=INTERNET"] = _parts_payload(True)
    s2 = scan_day_races(
        date_iso,
        disciplines=("ATTELE",),
        artifacts_dir=models_dir,
        history_dir=tmp_path / "nonexistent",
        client=client,
        n_draws=2000,
        refresh_programme=True,
    )
    assert len(s2.awaiting_odds_races) == 0
    assert len(s2.opportunities) == 1





