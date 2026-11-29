"""Specification constants for the PMU.fr online decision-support engine."""

from pathlib import Path

ONLINE_API_BASE: str = "https://online.turfinfo.api.pmu.fr/rest/client/61"

DISCIPLINES: tuple[str, ...] = ("ATTELE", "PLAT")

BASE_STAKES: dict[str, float] = {
    "E_SIMPLE_GAGNANT": 1.0,
    "E_SIMPLE_PLACE": 1.0,
    "E_COUPLE_GAGNANT": 1.0,
    "E_COUPLE_PLACE": 1.0,
    "E_DEUX_SUR_QUATRE": 3.0,
    "E_QUINTE_PLUS": 2.0,
    "SUPER_PICK_5": 1.0,
}

FLEXI_OPTIONS: dict[str, tuple[float, ...]] = {
    "E_SIMPLE_GAGNANT": (1.0,),
    "E_SIMPLE_PLACE": (1.0,),
    "E_COUPLE_GAGNANT": (1.0,),
    "E_COUPLE_PLACE": (1.0,),
    "E_DEUX_SUR_QUATRE": (1.0,),
    "E_QUINTE_PLUS": (1.0, 0.5, 0.25),
    "SUPER_PICK_5": (1.0, 0.5, 0.25, 0.10),
}

HIT_RATE_GUARDRAILS: dict[str, float] = {
    "E_SIMPLE_PLACE": 0.50,
    "E_SIMPLE_GAGNANT": 0.33,
    "E_COUPLE_PLACE": 0.33,
    "E_COUPLE_GAGNANT": 0.20,
    "E_DEUX_SUR_QUATRE": 0.33,
    "E_QUINTE_PLUS": 0.15,
    "SUPER_PICK_5": 0.15,
}

FORBIDDEN_STAGE1_COLS: frozenset[str] = frozenset(
    {
        "cote_matin",
        "cote_live",
        "variation_cote",
        "log_ratio_cote",
        "proba_marche_live",
        "proba_marche_matin",
        "cote_finale",
        "rapport_ref",
        "dernier_rapport",
    }
)

SPLIT_DATES: dict[str, tuple[str, str]] = {
    "T1": ("2025-05-01", "2026-04-30"),
    "T2": ("2026-05-01", "2026-10-31"),
    "T3": ("2026-11-01", "2026-11-30"),
}

DEFAULT_BUDGET_EUR: float = 10.0

SELECTIVITY_BOUNDS: tuple[float, float] = (0.20, 0.35)

TURFIN_INSIGHTS_PATH: Path = (
    Path(__file__).resolve().parent.parent / "turfin-data-etudes-insights.json"
)
