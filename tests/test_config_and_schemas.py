# tests/test_config_and_schemas.py
import json
from pathlib import Path

from core.config import (
    BASE_STAKES,
    DEFAULT_BUDGET_EUR,
    DISCIPLINES,
    FLEXI_OPTIONS,
    FORBIDDEN_STAGE1_COLS,
    HIT_RATE_GUARDRAILS,
    ONLINE_API_BASE,
    SELECTIVITY_BOUNDS,
    SPLIT_DATES,
    TURFIN_INSIGHTS_PATH,
)
from core.schemas import (
    BacktestSummary,
    BetCandidate,
    FactorImpact,
    RaceMeta,
    RaceReport,
    Recommendation,
    RunnerAlert,
    RunnerExplanation,
    RunnerReport,
    TicketSimulation,
)


def test_spec_constants_match_design_doc():
    assert ONLINE_API_BASE == "https://online.turfinfo.api.pmu.fr/rest/client/61"
    assert DISCIPLINES == ("ATTELE", "PLAT")
    assert BASE_STAKES == {
        "E_SIMPLE_GAGNANT": 1.0,
        "E_SIMPLE_PLACE": 1.0,
        "E_COUPLE_GAGNANT": 1.0,
        "E_COUPLE_PLACE": 1.0,
        "E_DEUX_SUR_QUATRE": 3.0,
        "E_QUINTE_PLUS": 2.0,
        "SUPER_PICK_5": 1.0,
    }
    assert FLEXI_OPTIONS["E_QUINTE_PLUS"] == (1.0, 0.5, 0.25)
    assert FLEXI_OPTIONS["SUPER_PICK_5"] == (1.0, 0.5, 0.25, 0.10)
    assert HIT_RATE_GUARDRAILS["E_SIMPLE_PLACE"] == 0.50
    assert HIT_RATE_GUARDRAILS["E_SIMPLE_GAGNANT"] == 0.33
    assert HIT_RATE_GUARDRAILS["E_COUPLE_PLACE"] == 0.33
    assert HIT_RATE_GUARDRAILS["E_COUPLE_GAGNANT"] == 0.20
    assert HIT_RATE_GUARDRAILS["E_DEUX_SUR_QUATRE"] == 0.33
    assert HIT_RATE_GUARDRAILS["E_QUINTE_PLUS"] == 0.15
    assert HIT_RATE_GUARDRAILS["SUPER_PICK_5"] == 0.15
    assert DEFAULT_BUDGET_EUR == 10.0
    assert SELECTIVITY_BOUNDS == (0.20, 0.35)
    assert SPLIT_DATES["T1"] == ("2025-05-01", "2026-04-30")
    assert SPLIT_DATES["T2"] == ("2026-05-01", "2026-10-31")
    assert SPLIT_DATES["T3"] == ("2026-11-01", "2026-11-30")
    assert {
        "cote_matin",
        "cote_live",
        "variation_cote",
        "log_ratio_cote",
        "proba_marche_live",
        "proba_marche_matin",
        "cote_finale",
        "rapport_ref",
        "dernier_rapport",
    } <= FORBIDDEN_STAGE1_COLS
    assert isinstance(TURFIN_INSIGHTS_PATH, Path)
    assert TURFIN_INSIGHTS_PATH.name == "turfin-data-etudes-insights.json"
    assert TURFIN_INSIGHTS_PATH.exists()


def test_race_report_roundtrips_json():
    report = RaceReport(
        race_meta=RaceMeta(
            race_id="29112026_R1_C4",
            date="2026-11-29",
            reunion=1,
            course=4,
            hippodrome="VINCENNES",
            discipline="ATTELE",
            distance=2700,
            nb_partants=14,
            is_quinte=True,
            is_pick5=False,
            mode="PREPARATION",
            timestamp_utc="2026-11-29T08:00:00Z",
            readability_score=0.68,
            entropy_norm=0.72,
        ),
        runners=[
            RunnerReport(
                num_pmu=4,
                nom="JAGUAR",
                driver_jockey="E. RAFFIN",
                entraineur="J.M. BAZIRE",
                p_fondamentale=0.264,
                p_predepart=None,
                p_marche=0.212,
                cote_matin=3.8,
                cote_live=None,
                variation_cote=None,
                edge=0.052,
                ev_sg=0.003,
                p_place=0.58,
                p_top4=0.69,
                top_positive_factors=[FactorImpact(label="Forme récente", value="1a2a", impact=0.04)],
                top_negative_factors=[],
                alerts=[RunnerAlert(code="CHUTE_COTE_30PCT", severity="positive", label="Chute de cote", message="Cote en baisse")],
            )
        ],
        bet_candidates=[
            BetCandidate(
                bet_type="E_SIMPLE_GAGNANT",
                bases=[4],
                associes=[],
                flexi=1.0,
                ticket_cost=10.0,
                p_hit=0.264,
                p_hit_breakdown={"win": 0.264},
                expected_payout=10.03,
                expected_roi=0.003,
                risk_adjusted_score=0.01,
                status="REJECTED",
                reason="EV below T2 margin",
            )
        ],
        recommendation=Recommendation(
            bet_type="NO_BET",
            selection_label="Passer son tour",
            ticket_cost=0.0,
            p_hit=0.0,
            expected_roi=0.0,
            summary="Aucun pari ne dépasse la marge de sécurité.",
        ),
    )
    payload = json.loads(report.model_dump_json())
    restored = RaceReport.model_validate(payload)
    assert restored == report


def test_auxiliary_schemas_roundtrip_json():
    exp = RunnerExplanation(
        race_id="29112026_R1_C4",
        num_pmu=4,
        nom="JAGUAR",
        p_fondamentale=0.264,
        p_predepart=None,
        p_marche=0.212,
        edge=0.052,
        top_positive_factors=[FactorImpact(label="Vitesse / RK", value="1'12\"8", impact=0.03)],
        top_negative_factors=[],
        alerts=[],
        summary="Profil solide.",
    )
    assert RunnerExplanation.model_validate_json(exp.model_dump_json()) == exp

    sim = TicketSimulation(
        race_id="29112026_R1_C4",
        bet_type="E_COUPLE_PLACE",
        bases=[4, 7],
        associes=[],
        flexi=1.0,
        n_combos=1,
        ticket_cost=1.0,
        p_hit=0.42,
        p_hit_breakdown={"hit": 0.42},
        expected_payout=1.35,
        expected_roi=0.35,
        eligible=True,
        notes="OK",
    )
    assert TicketSimulation.model_validate_json(sim.model_dump_json()) == sim

    bt = BacktestSummary(
        period_name="T3",
        start_date="2026-11-01",
        end_date="2026-11-30",
        n_races=100,
        n_races_bet=28,
        coverage_rate=0.28,
        total_staked_eur=280.0,
        total_returned_eur=308.0,
        net_roi=0.10,
        log_loss=1.85,
        brier_score=0.08,
    )
    assert BacktestSummary.model_validate_json(bt.model_dump_json()) == bt
