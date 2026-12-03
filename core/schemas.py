"""Pydantic v2 schemas for RaceReport, tool contracts, and backtest summaries."""

from typing import Any, Literal

from pydantic import BaseModel, Field

Mode = Literal["PREPARATION", "PRE_DEPART"]

Discipline = Literal["ATTELE", "PLAT"]

BetType = Literal[
    "E_SIMPLE_GAGNANT",
    "E_SIMPLE_PLACE",
    "E_COUPLE_GAGNANT",
    "E_COUPLE_PLACE",
    "E_DEUX_SUR_QUATRE",
    "E_QUINTE_PLUS",
    "SUPER_PICK_5",
    "NO_BET",
]

CandidateStatus = Literal["RECOMMENDED", "REJECTED", "DISABLED_ON_T2"]

RecommendationTier = Literal["OPPORTUNITE", "TICKET_PLAISIR", "A_EVITER"]


class RaceMeta(BaseModel):
    """Metadata and readability metrics for a single PMU race."""

    race_id: str
    date: str
    reunion: int
    course: int
    hippodrome: str
    discipline: Discipline
    distance: int
    nb_partants: int
    is_quinte: bool
    is_pick5: bool
    mode: Mode
    timestamp_utc: str
    readability_score: float
    entropy_norm: float


class FactorImpact(BaseModel):
    """Human-readable SHAP factor attribution for a runner."""

    label: str
    value: str | float | int | None = None
    impact: float


class RunnerAlert(BaseModel):
    """Explicit domain or market signal attached to a runner."""

    code: str
    severity: Literal["positive", "negative", "warning", "info"] = "info"
    label: str = ""
    message: str = ""


class RunnerReport(BaseModel):
    """Model probabilities, market data, SHAP factors, and alerts for one runner."""

    num_pmu: int
    nom: str
    driver_jockey: str
    entraineur: str
    p_fondamentale: float
    p_predepart: float | None = None
    p_marche: float | None = None
    cote_matin: float | None = None
    cote_live: float | None = None
    variation_cote: float | None = None
    edge: float | None = None
    ev_sg: float | None = None
    p_place: float
    p_top4: float
    top_positive_factors: list[FactorImpact] = Field(default_factory=list)
    top_negative_factors: list[FactorImpact] = Field(default_factory=list)
    alerts: list[RunnerAlert] = Field(default_factory=list)


class BetCandidate(BaseModel):
    """Evaluated bet candidate in the race decision trace."""

    bet_type: BetType
    bases: list[int] = Field(default_factory=list)
    associes: list[int] = Field(default_factory=list)
    flexi: float = 1.0
    ticket_cost: float
    p_hit: float
    p_hit_breakdown: dict[str, float] = Field(default_factory=dict)
    estimated_win_payout: float = 0.0
    expected_payout: float
    expected_roi: float
    risk_adjusted_score: float
    status: CandidateStatus
    reason: str


class SuggestedTicket(BaseModel):
    """Structured ticket proposal for pleasure plays or mandatory Q+/SP5 event bets."""

    bet_type: BetType
    selection_label: str
    bases: list[int] = Field(default_factory=list)
    associes: list[int] = Field(default_factory=list)
    flexi: float = 1.0
    ticket_cost: float
    p_hit: float
    p_hit_breakdown: dict[str, float] = Field(default_factory=dict)
    estimated_win_payout: float = 0.0
    expected_payout: float = 0.0
    expected_roi: float = 0.0
    reason: str = ""


class Recommendation(BaseModel):
    """Single primary bet recommendation (or NO_BET) plus tiered guidance and Q+/SP5 tickets."""

    bet_type: BetType
    selection_label: str
    ticket_cost: float
    p_hit: float
    expected_roi: float
    summary: str
    tier: RecommendationTier = "A_EVITER"
    estimated_win_payout: float = 0.0
    pleasure_ticket: SuggestedTicket | None = None
    event_tickets: list[SuggestedTicket] = Field(default_factory=list)


class RaceReport(BaseModel):
    """Complete JSON-serializable report for one analyzed race."""

    race_meta: RaceMeta
    runners: list[RunnerReport]
    bet_candidates: list[BetCandidate]
    recommendation: Recommendation


class RunnerExplanation(BaseModel):
    """Detailed runner explanation extracted from a RaceReport."""

    race_id: str
    num_pmu: int
    nom: str
    p_fondamentale: float
    p_predepart: float | None = None
    p_marche: float | None = None
    edge: float | None = None
    top_positive_factors: list[FactorImpact] = Field(default_factory=list)
    top_negative_factors: list[FactorImpact] = Field(default_factory=list)
    alerts: list[RunnerAlert] = Field(default_factory=list)
    summary: str = ""


class TicketSimulation(BaseModel):
    """Interactive simulation result for a custom user or agent ticket."""

    race_id: str
    bet_type: BetType
    bases: list[int]
    associes: list[int] = Field(default_factory=list)
    flexi: float = 1.0
    n_combos: int = 1
    ticket_cost: float
    p_hit: float
    p_hit_breakdown: dict[str, float] = Field(default_factory=dict)
    estimated_win_payout: float = 0.0
    expected_payout: float = 0.0
    expected_roi: float = 0.0
    eligible: bool = True
    notes: str = ""


class BacktestSummary(BaseModel):
    """Consolidated blind backtest metrics, calibration, baselines, and stress-tests."""

    period_name: str = "T3"
    start_date: str
    end_date: str
    n_races: int
    n_races_bet: int
    coverage_rate: float
    total_staked_eur: float
    total_returned_eur: float
    net_roi: float
    log_loss: float
    brier_score: float
    market_baseline_log_loss: float | None = None
    market_baseline_brier_score: float | None = None
    naive_favorite_roi: float | None = None
    naive_favorite_hit_rate: float | None = None
    max_drawdown_eur: float = 0.0
    calibration_bins: list[dict[str, float]] = Field(default_factory=list)
    hit_rate_by_bet_type: dict[str, float] = Field(default_factory=dict)
    roi_by_bet_type: dict[str, float] = Field(default_factory=dict)
    count_by_bet_type: dict[str, int] = Field(default_factory=dict)
    per_bet_type: dict[str, dict[str, float | int | bool]] = Field(default_factory=dict)
    metrics_by_discipline: dict[str, dict[str, float]] = Field(default_factory=dict)
    slippage_stress_tests: dict[str, dict[str, float]] = Field(default_factory=dict)
    mode: Mode | None = None


class DailyRaceDigest(BaseModel):
    """Compact PREPARATION-mode summary for one race in the daily programme scan."""

    race_id: str
    date: str
    reunion: int
    course: int
    hippodrome: str
    discipline: Discipline
    distance: int
    nb_partants: int
    heure_depart: str | None = None
    is_quinte: bool = False
    is_pick5: bool = False
    readability_score: float = 0.0
    entropy_norm: float = 1.0
    has_morning_odds: bool = True
    top_runners: list[dict[str, Any]] = Field(default_factory=list)
    recommendation: Recommendation


class DailySummaryReport(BaseModel):
    """Consolidated daily PREPARATION-mode scan grouping opportunities, pleasure plays, and events."""

    date: str
    mode: Mode = "PREPARATION"
    budget_eur: float
    timestamp_utc: str
    n_races_total: int
    n_races_scanned: int
    n_races_failed: int = 0
    failed_race_ids: list[str] = Field(default_factory=list)
    opportunities: list[DailyRaceDigest] = Field(default_factory=list)
    pleasure_plays: list[DailyRaceDigest] = Field(default_factory=list)
    avoid_races: list[DailyRaceDigest] = Field(default_factory=list)
    awaiting_odds_races: list[DailyRaceDigest] = Field(default_factory=list)
    event_races: list[DailyRaceDigest] = Field(default_factory=list)

