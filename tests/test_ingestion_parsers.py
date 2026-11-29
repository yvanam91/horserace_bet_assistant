"""Unit tests for PMUOnlineClient and PMU JSON parsers."""

from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock
from zoneinfo import ZoneInfo

import pytest

from core.ingestion.parsers import (
    parse_participants,
    parse_performances_detaillees,
    parse_programme,
    parse_rapports_definitifs,
)
from core.ingestion.pmu_client import PMUOnlineClient


def test_parse_programme_filters_fra_attele_and_plat_only():
    raw = {
        "programme": {
            "reunions": [
                {
                    "pays": {"code": "FRA"},
                    "numOfficiel": 1,
                    "hippodrome": {"libelleCourt": "VINCENNES"},
                    "courses": [
                        {
                            "numOrdre": 1,
                            "discipline": "ATTELE",
                            "statut": "FIN_COURSE",
                            "distance": 2700,
                            "corde": "CORDE_GAUCHE",
                            "nombreDeclaresPartants": 14,
                            "montantPrix": 50000,
                            "paris": [{"typePari": "E_QUINTE_PLUS"}],
                        },
                        {
                            "numOrdre": 2,
                            "discipline": "MONTE",
                            "statut": "FIN_COURSE",
                            "distance": 2700,
                            "nombreDeclaresPartants": 10,
                        },
                        {
                            "numOrdre": 3,
                            "discipline": "PLAT",
                            "statut": "FIN_COURSE",
                            "distance": 1600,
                            "nombreDeclaresPartants": 12,
                            "paris": [{"typePari": "E_PICK5"}],
                        },
                    ],
                },
                {
                    "pays": {"code": "USA"},
                    "numOfficiel": 2,
                    "courses": [
                        {"numOrdre": 1, "discipline": "PLAT", "statut": "FIN_COURSE"}
                    ],
                },
            ]
        }
    }
    races = parse_programme(raw, "2026-11-15", finished_only=True)
    assert [r["discipline"] for r in races] == ["ATTELE", "PLAT"]
    assert races[0]["race_id"] == "2026-11-15_R1_C1"
    assert races[0]["is_quinte"] is True and races[0]["is_pick5"] is False
    assert races[1]["race_id"] == "2026-11-15_R1_C3"
    assert races[1]["is_pick5"] is True


def test_parse_programme_finished_only_false_keeps_upcoming_races():
    raw = {
        "programme": {
            "reunions": [
                {
                    "pays": {"code": "FRA"},
                    "numOfficiel": 1,
                    "hippodrome": {"libelleCourt": "CHANTILLY"},
                    "courses": [
                        {
                            "numOrdre": 1,
                            "discipline": "PLAT",
                            "statut": "PROGRAMMEE",
                            "distance": 1600,
                            "nombreDeclaresPartants": 10,
                            "montantPrix": 30000,
                        },
                        {
                            "numOrdre": 2,
                            "discipline": "PLAT",
                            "statut": "FIN_COURSE",
                            "distance": 2000,
                            "nombreDeclaresPartants": 8,
                            "montantPrix": 25000,
                        },
                    ],
                }
            ]
        }
    }
    assert len(parse_programme(raw, "2026-11-29", finished_only=True)) == 1
    assert len(parse_programme(raw, "2026-11-29", finished_only=False)) == 2


def test_parse_participants_excludes_non_partants_and_recounts_field():
    race_meta = {
        "race_id": "2026-11-15_R1_C1",
        "date": "2026-11-15",
        "discipline": "ATTELE",
        "distance": 2700,
        "hippodrome": "VINCENNES",
        "corde": "CORDE_GAUCHE",
        "allocation": 50000,
        "surface": "SABLE",
        "terrain": "BON",
        "is_quinte": True,
        "is_pick5": False,
    }
    raw = {
        "participants": [
            {
                "numPmu": 1,
                "nom": "A",
                "age": 5,
                "sexe": "MALES",
                "driver": "E. RAFFIN",
                "entraineur": "J.M. BAZIRE",
                "musique": "1a2a",
                "deferre": "DEFERRE_QUATRE",
                "oeilleres": "SANS_OEILLERES",
                "avisEntraineur": "POSITIF",
                "handicapDistance": 2700,
                "handicapPoids": None,
                "handicapValeur": None,
                "placeCorde": None,
                "gainsParticipant": {"gainsCarriere": 120000, "gainsAnneeEnCours": 40000},
                "nombreCourses": 20,
                "nombreVictoires": 6,
                "nombrePlaces": 12,
                "statut": "PARTANT",
                "dernierRapportReference": {"rapport": 3.5},
                "dernierRapportDirect": {"rapport": 2.9},
                "ordreArrivee": 1,
                "incident": None,
            },
            {
                "numPmu": 2,
                "nom": "B",
                "statut": "NON_PARTANT",
                "dernierRapportReference": {"rapport": 5.0},
            },
            {
                "numPmu": 3,
                "nom": "C",
                "jockey": "M. BARZALONA",
                "handicapValeur": 36.5,
                "placeCorde": 4,
                "statut": "PARTANT",
                "dernierRapportReference": {"rapport": 8.0},
                "dernierRapportDirect": {"rapport": 9.5},
                "ordreArrivee": 2,
            },
        ]
    }
    rows = parse_participants(raw, race_meta)
    assert [r["num_pmu"] for r in rows] == [1, 3]
    assert all(r["nb_partants_effectifs"] == 2 for r in rows)
    assert rows[0]["race_id"] == "2026-11-15_R1_C1"
    assert rows[0]["hippodrome"] == "VINCENNES"
    assert rows[0]["surface"] == "SABLE"
    assert rows[0]["terrain"] == "BON"
    assert rows[0]["is_quinte"] is True
    assert rows[0]["driver_jockey"] == "E. RAFFIN"
    assert rows[0]["gains_carriere"] == 120000
    assert rows[0]["cote_matin"] == 3.5
    assert rows[0]["cote_live"] == 2.9
    assert rows[1]["driver_jockey"] == "M. BARZALONA"
    assert rows[1]["valeur_handicap"] == 36.5
    assert rows[1]["place_corde"] == 4


def test_parse_performances_detaillees_handles_none_or_debutant():
    assert parse_performances_detaillees(None, "2026-11-15_R1_C1") == []
    assert parse_performances_detaillees({}, "2026-11-15_R1_C1") == []
    raw = {"participants": [{"numPmu": 7, "coursesCourues": []}]}
    assert parse_performances_detaillees(raw, "2026-11-15_R1_C1") == []


def test_parse_performances_detaillees_extracts_past_races():
    raw = {
        "participants": [
            {
                "numPmu": 4,
                "coursesCourues": [
                    {
                        "date": 1762041600000,
                        "hippodrome": "VINCENNES",
                        "discipline": "ATTELE",
                        "distance": 2700,
                        "allocation": 45000,
                        "participants": [
                            {
                                "sonNumPmu": True,
                                "numPmu": 4,
                                "deferre": "DEFERRE_QUATRE",
                                "oeilleres": "SANS_OEILLERES",
                                "handicapPoids": None,
                                "place": {"place": 1},
                                "reductionKilometrique": 72800,
                            }
                        ],
                        "typePiste": "CENDREE",
                        "etatTerrain": "BON",
                    },
                    {
                        "date": "2026-10-15",
                        "hippodrome": {"libelleCourt": "ENGHIEN"},
                        "discipline": "ATTELE",
                        "distance": 2150,
                        "montantPrix": 32000,
                        "deferre": "FERRE",
                        "placeArrivee": 3,
                        "reductionKilometrique": "1'13\"5",
                        "surface": "SABLE",
                        "terrain": "SOUPLE",
                    },
                ],
            }
        ]
    }
    rows = parse_performances_detaillees(raw, "2026-11-15_R1_C1")
    assert len(rows) == 2
    assert rows[0]["race_id"] == "2026-11-15_R1_C1"
    assert rows[0]["num_pmu"] == 4
    assert rows[0]["perf_idx"] == 0
    assert rows[0]["hippodrome"] == "VINCENNES"
    assert rows[0]["deferre"] == "DEFERRE_QUATRE"
    assert rows[0]["place_arrivee"] == 1
    assert rows[0]["reduction_km_sec"] == pytest.approx(72.8)
    assert rows[1]["perf_idx"] == 1
    assert rows[1]["date_perf"] == "2026-10-15"
    assert rows[1]["hippodrome"] == "ENGHIEN"
    assert rows[1]["place_arrivee"] == 3
    assert rows[1]["reduction_km_sec"] == pytest.approx(73.5)


def test_parse_performances_detaillees_prefers_son_num_pmu_over_past_saddle_number():
    raw = {
        "participants": [
            {
                "numPmu": 4,
                "coursesCourues": [
                    {
                        "date": "2026-11-01",
                        "hippodrome": "VINCENNES",
                        "discipline": "ATTELE",
                        "distance": 2700,
                        "participants": [
                            {
                                "sonNumPmu": False,
                                "numPmu": 4,
                                "deferre": "FERRE",
                                "place": {"place": 9},
                                "reductionKilometrique": 75500,
                            },
                            {
                                "sonNumPmu": True,
                                "numPmu": 12,
                                "deferre": "DEFERRE_QUATRE",
                                "place": {"place": 2},
                                "reductionKilometrique": 72500,
                            },
                        ],
                    },
                    {
                        "date": "2026-10-20",
                        "hippodrome": "VINCENNES",
                        "discipline": "ATTELE",
                        "distance": 2100,
                        "participants": [
                            {
                                "sonNumPmu": False,
                                "numPmu": 4,
                                "deferre": "FERRE",
                                "place": {"place": 8},
                            }
                        ],
                    },
                ],
            }
        ]
    }
    rows = parse_performances_detaillees(raw, "2026-11-15_R1_C1")
    assert len(rows) == 2
    assert rows[0]["place_arrivee"] == 2
    assert rows[0]["deferre"] == "DEFERRE_QUATRE"
    assert rows[0]["reduction_km_sec"] == pytest.approx(72.5)
    # Must never match an entry explicitly marked sonNumPmu=False
    assert rows[1]["place_arrivee"] is None
    assert rows[1]["deferre"] is None


def test_parse_performances_detaillees_converts_epoch_ms_in_europe_paris():
    paris = ZoneInfo("Europe/Paris")
    winter_midnight_ms = int(datetime(2026, 11, 15, 0, 0, tzinfo=paris).timestamp() * 1000)
    summer_midnight_ms = int(datetime(2026, 7, 1, 0, 0, tzinfo=paris).timestamp() * 1000)
    raw = {
        "participants": [
            {
                "numPmu": 1,
                "coursesCourues": [
                    {"date": winter_midnight_ms, "hippodrome": "VINCENNES", "discipline": "ATTELE"},
                    {"date": summer_midnight_ms, "hippodrome": "CHANTILLY", "discipline": "PLAT"},
                ],
            }
        ]
    }
    rows = parse_performances_detaillees(raw, "2026-11-29_R1_C1")
    assert rows[0]["date_perf"] == "2026-11-15"
    assert rows[1]["date_perf"] == "2026-07-01"


def test_parse_rapports_definitifs_extracts_quinte_bonuses_and_dead_heats():
    raw = [
        {
            "typePari": "E_SIMPLE_GAGNANT",
            "miseBase": 100,
            "rapports": [{"combinaison": [4], "dividendePourUnEuro": 420}],
        },
        {
            "typePari": "E_SIMPLE_PLACE",
            "miseBase": 100,
            "rapports": [
                {"combinaison": [4], "dividendePourUnEuro": 170},
                {"combinaison": [7], "dividendePourUnEuro": 230},
            ],
        },
        {
            "typePari": "E_QUINTE_PLUS",
            "miseBase": 200,
            "rapports": [
                {"libelle": "Ordre", "combinaison": [4, 7, 11, 2, 9], "dividendePourUnEuro": 1200000},
                {"libelle": "Désordre", "combinaison": [4, 7, 11, 2, 9], "dividendePourUnEuro": 18500},
                {"libelle": "Bonus 4sur5", "combinaison": [4, 7, 11, 2, 9], "dividendePourUnEuro": 620},
                {"libelle": "Bonus 3", "combinaison": [4, 7, 11], "dividendePourUnEuro": 310},
            ],
        },
        {
            "typePari": "E_PICK5",
            "miseBase": 100,
            "rapports": [{"combinaison": [4, 7, 11, 2, 9], "dividendePourUnEuro": 42000}],
        },
    ]
    payouts = parse_rapports_definitifs(raw, "2026-11-15_R1_C1")
    ranks = {(p["bet_type"], p["rank_label"]) for p in payouts}
    assert ("E_QUINTE_PLUS", "ORDRE") in ranks
    assert ("E_QUINTE_PLUS", "DESORDRE") in ranks
    assert ("E_QUINTE_PLUS", "BONUS_4SUR5") in ranks
    assert ("E_QUINTE_PLUS", "BONUS_3") in ranks
    assert ("SUPER_PICK_5", "WIN") in ranks
    sg = next(p for p in payouts if p["bet_type"] == "E_SIMPLE_GAGNANT")
    assert sg["payout_per_base_eur"] == 4.2
    # Quinte+ has miseBase=200 (2 EUR), dividendePourUnEuro=620 centimes -> 12.4 EUR per base stake
    b45 = next(
        p for p in payouts if p["bet_type"] == "E_QUINTE_PLUS" and p["rank_label"] == "BONUS_4SUR5"
    )
    assert b45["payout_per_base_eur"] == pytest.approx(12.4)
    # Dead-heat / multiple winning combinations preserved
    sp = [p for p in payouts if p["bet_type"] == "E_SIMPLE_PLACE"]
    assert len(sp) == 2


def test_parse_rapports_definitifs_prefers_dividende_pour_une_mise_de_base():
    raw = [
        {
            "typePari": "E_QUINTE_PLUS",
            "miseBase": 200,
            "rapports": [
                {
                    "libelle": "Bonus 3",
                    "combinaison": [1, 2, 3],
                    "dividendePourUnEuro": 310,
                    "dividendePourUneMiseDeBase": 620,
                }
            ],
        }
    ]
    payouts = parse_rapports_definitifs(raw, "2026-11-15_R1_C1")
    assert len(payouts) == 1
    assert payouts[0]["payout_per_base_eur"] == pytest.approx(6.2)


def test_parse_programme_and_participants_propagate_autostart_fields():
    raw_prog = {
        "programme": {
            "reunions": [
                {
                    "pays": {"code": "FRA"},
                    "numOfficiel": 1,
                    "hippodrome": {"libelleCourt": "VINCENNES"},
                    "courses": [
                        {
                            "numOrdre": 4,
                            "discipline": "ATTELE",
                            "statut": "FIN_COURSE",
                            "distance": 2100,
                            "nombreDeclaresPartants": 12,
                            "categorieParticularite": "AUTOSTART",
                            "modeDepart": None,
                        }
                    ],
                }
            ]
        }
    }
    races = parse_programme(raw_prog, "2026-11-15", finished_only=True)
    assert len(races) == 1
    assert races[0]["categorie_particularite"] == "AUTOSTART"
    assert races[0]["mode_depart"] is None

    raw_parts = {
        "participants": [
            {"numPmu": 1, "nom": "H1", "statut": "PARTANT"},
            {"numPmu": 11, "nom": "H11", "statut": "PARTANT"},
        ]
    }
    parts = parse_participants(raw_parts, races[0])
    assert len(parts) == 2
    assert all(row["categorie_particularite"] == "AUTOSTART" for row in parts)
    assert all(row["mode_depart"] is None for row in parts)


def test_parse_rapports_definitifs_defaults_mise_base_from_base_stakes_when_omitted():
    raw = [
        {
            "typePari": "E_QUINTE_PLUS",
            "rapports": [
                {
                    "libelle": "Bonus 4sur5",
                    "combinaison": [1, 2, 3, 4, 5],
                    "dividendePourUnEuro": 620,
                }
            ],
        },
        {
            "typePari": "E_DEUX_SUR_QUATRE",
            "miseBase": 0,
            "rapports": [
                {
                    "libelle": "2sur4",
                    "combinaison": [1, 2, 3, 4],
                    "dividendePourUnEuro": 350,
                }
            ],
        },
        {
            "typePari": "QUINTE_PLUS",
            "rapports": [
                {
                    "libelle": "Ordre",
                    "combinaison": [1, 2, 3, 4, 5],
                    "dividendePourUnEuro": 50000,
                }
            ],
        },
    ]
    payouts = parse_rapports_definitifs(raw, "2026-11-15_R1_C1")
    q_plus = next(p for p in payouts if p["bet_type"] == "E_QUINTE_PLUS")
    assert q_plus["mise_base_eur"] == pytest.approx(2.0)
    assert q_plus["payout_per_base_eur"] == pytest.approx(12.4)

    d2s4 = next(p for p in payouts if p["bet_type"] == "E_DEUX_SUR_QUATRE")
    assert d2s4["mise_base_eur"] == pytest.approx(3.0)
    assert d2s4["payout_per_base_eur"] == pytest.approx(10.5)

    # Offline QUINTE_PLUS must NOT be aliased to E_QUINTE_PLUS
    assert any(p["bet_type"] == "QUINTE_PLUS" for p in payouts)
    assert sum(1 for p in payouts if p["bet_type"] == "E_QUINTE_PLUS") == 1


def test_client_caches_historical_and_logs_live_snapshot(tmp_path: Path):
    session = MagicMock()
    resp = MagicMock(status_code=200)
    resp.json.return_value = {"participants": [{"numPmu": 1, "statut": "PARTANT"}]}
    session.get.return_value = resp
    client = PMUOnlineClient(
        cache_dir=tmp_path / "cache",
        snapshot_dir=tmp_path / "snaps",
        sleep_range=(0.0, 0.0),
        session=session,
    )
    _ = client.get_participants("29112026", 1, 1, use_cache=True)
    _ = client.get_participants("29112026", 1, 1, use_cache=True)
    assert session.get.call_count == 1
    _ = client.get_participants("29112026", 1, 1, use_cache=False, save_snapshot=True)
    assert session.get.call_count == 2
    assert len(list((tmp_path / "snaps").glob("29112026_R1_C1_*.json"))) == 1


def test_client_handles_404_and_retries_on_transient_errors(tmp_path: Path):
    session = MagicMock()
    resp_404 = MagicMock(status_code=404)
    resp_429 = MagicMock(status_code=429)
    resp_200 = MagicMock(status_code=200)
    resp_200.json.return_value = {"ok": True}
    session.get.side_effect = [resp_404, resp_429, resp_200]

    client = PMUOnlineClient(
        cache_dir=tmp_path / "cache",
        snapshot_dir=tmp_path / "snaps",
        sleep_range=(0.0, 0.0),
        session=session,
    )
    assert client.get_performances_detaillees("29112026", 1, 1, use_cache=False) is None
    res = client.get_programme("29112026", use_cache=False)
    assert res == {"ok": True}
    assert session.get.call_count == 3


def test_client_returns_none_when_retries_exhausted(tmp_path: Path):
    session = MagicMock()
    session.get.return_value = MagicMock(status_code=503)
    client = PMUOnlineClient(
        cache_dir=tmp_path / "cache",
        snapshot_dir=tmp_path / "snaps",
        sleep_range=(0.0, 0.0),
        session=session,
        max_retries=2,
    )
    assert client.get_course("29112026", 1, 1, use_cache=False) is None
    assert client.last_request_failed is True
    assert session.get.call_count == 3


def test_live_pmu_internet_quirks_arrivee_definitive_itshim_super_pick5_and_np():
    # 1. ARRIVEE_DEFINITIVE_COMPLETE & E_SUPER_PICK5
    prog = {
        "programme": {
            "reunions": [
                {
                    "pays": {"code": "FRA"},
                    "numOfficiel": 4,
                    "hippodrome": {"libelleCourt": "PORNICHET"},
                    "courses": [
                        {
                            "numOrdre": 9,
                            "discipline": "PLAT",
                            "statut": "ARRIVEE_DEFINITIVE_COMPLETE",
                            "distance": 1700,
                            "paris": [{"typePari": "E_SUPER_PICK5"}],
                        }
                    ],
                }
            ]
        }
    }
    races = parse_programme(prog, "2026-11-27", finished_only=True)
    assert len(races) == 1 and races[0]["is_pick5"] is True

    # 2. itsHim, oeillere (singular), poidsJockey
    perfs = {
        "participants": [
            {
                "numPmu": 10,
                "coursesCourues": [
                    {
                        "date": 1793919600000,
                        "discipline": "PLAT",
                        "distance": 1700,
                        "participants": [
                            {"numPmu": 10, "itsHim": False, "poidsJockey": 60.0, "oeillere": None},
                            {"numPmu": 3, "itsHim": True, "poidsJockey": 54.5, "oeillere": "OEILLERES_AUSTRALIENNES", "place": {"place": 2}},
                        ],
                    }
                ],
            }
        ]
    }
    parsed_perfs = parse_performances_detaillees(perfs, "2026-11-27_R4_C9")
    assert len(parsed_perfs) == 1
    assert parsed_perfs[0]["place_arrivee"] == 2
    assert parsed_perfs[0]["handicap_poids"] == 54.5
    assert parsed_perfs[0]["oeilleres"] == "OEILLERES_AUSTRALIENNES"

    # 3. Online INTERNET rapports: skip NP/Tirelire/Super Désordre/Ordre on E_SUPER_PICK5, normalize 2€ -> 1€
    rapports = [
        {
            "typePari": "E_QUINTE_PLUS",
            "miseBase": 200,
            "rapports": [
                {"libelle": "e-Quinté+ Ordre + Tirelire", "combinaison": "4-8-10-3-14", "dividendePourUneMiseDeBase": 1300140},
                {"libelle": "e-Quinté+ Ordre", "combinaison": "4-8-10-3-14", "dividendePourUneMiseDeBase": 466800},
                {"libelle": "e-Bonus 4sur5", "combinaison": "4-8-10-3", "dividendePourUneMiseDeBase": 280},
            ],
        },
        {
            "typePari": "E_DEUX_SUR_QUATRE",
            "miseBase": 300,
            "rapports": [
                {"libelle": "e-2sur4", "combinaison": "4-8", "dividendePourUneMiseDeBase": 1020},
                {"libelle": "e-2sur4 1 NP", "combinaison": "4-NP", "dividendePourUneMiseDeBase": 450},
            ],
        },
        {
            "typePari": "E_SUPER_PICK5",
            "miseBase": 200,
            "rapports": [
                {"libelle": "e-Super Pick5 Ordre", "combinaison": "10-8-9-6-1", "dividendePourUneMiseDeBase": 4321620},
                {"libelle": "e-Super Pick5 Super Désordre", "combinaison": "10-8-9-1-6", "dividendePourUneMiseDeBase": 505780},
                {"libelle": "e-Super Pick5 Désordre", "combinaison": "10-8-9-6-1", "dividendePourUneMiseDeBase": 189660},
                {"libelle": "e-Super Pick5 1NP", "combinaison": "10-8-9-6-NP", "dividendePourUneMiseDeBase": 94820},
            ],
        },
    ]
    parsed_raps = parse_rapports_definitifs(rapports, "2026-11-27_R1_C4")
    q_ordre = [p for p in parsed_raps if p["bet_type"] == "E_QUINTE_PLUS" and p["rank_label"] == "ORDRE"]
    assert len(q_ordre) == 1 and q_ordre[0]["payout_per_base_eur"] == pytest.approx(4668.0)
    d2s4 = [p for p in parsed_raps if p["bet_type"] == "E_DEUX_SUR_QUATRE"]
    assert len(d2s4) == 1 and d2s4[0]["combinaison"] == [4, 8]
    p5 = [p for p in parsed_raps if p["bet_type"] == "SUPER_PICK_5"]
    assert len(p5) == 1 and p5[0]["rank_label"] == "WIN" and p5[0]["payout_per_base_eur"] == pytest.approx(948.3)
    assert p5[0]["mise_base_eur"] == pytest.approx(1.0)
