# tests/test_ingestion_store.py
"""Tests for the resumable Parquet historical dataset builder and CLI."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

from core.ingestion.store import ingest_date_range, load_historical_tables, main


def _sample_programme() -> dict:
    return {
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
                            "statut": "FIN_COURSE",
                            "distance": 1600,
                            "nombreDeclaresPartants": 2,
                            "montantPrix": 30000,
                            "paris": [],
                        }
                    ],
                }
            ]
        }
    }


def _sample_participants() -> dict:
    return {
        "participants": [
            {
                "numPmu": 1,
                "nom": "ALPHA",
                "statut": "PARTANT",
                "ordreArrivee": 1,
                "dernierRapportReference": {"rapport": 2.5},
                "dernierRapportDirect": {"rapport": 2.2},
            },
            {
                "numPmu": 2,
                "nom": "BETA",
                "statut": "PARTANT",
                "ordreArrivee": 2,
                "dernierRapportReference": {"rapport": 4.0},
                "dernierRapportDirect": {"rapport": 4.5},
            },
        ]
    }


def test_ingest_date_range_writes_and_reloads_all_four_tables_idempotently(tmp_path: Path):
    client = MagicMock()
    client.get_programme.return_value = _sample_programme()
    client.get_course.return_value = {"penetrometre": {"intitule": "BON"}, "typePiste": "GAZON"}
    client.get_participants.return_value = _sample_participants()
    client.get_performances_detaillees.return_value = None
    client.get_rapports_definitifs.return_value = [
        {"typePari": "E_SIMPLE_GAGNANT", "miseBase": 100, "rapports": [{"combinaison": [1], "dividendePourUnEuro": 220}]}
    ]

    paths = ingest_date_range(client, "2026-11-01", "2026-11-01", out_dir=tmp_path)
    assert set(paths.keys()) == {"races", "participants", "past_perfs", "payouts"}
    # Re-running with resume=True must not duplicate rows
    _ = ingest_date_range(client, "2026-11-01", "2026-11-01", out_dir=tmp_path, resume=True)
    tables = load_historical_tables(tmp_path)
    assert len(tables["races"]) == 1
    assert len(tables["participants"]) == 2
    assert len(tables["payouts"]) == 1


def test_ingest_merges_surface_terrain_and_keeps_empty_past_perfs_schema(tmp_path: Path):
    client = MagicMock()
    client.get_programme.return_value = _sample_programme()
    client.get_course.return_value = {"penetrometre": {"intitule": "TRES SOUPLE"}, "typePiste": "PSF"}
    client.get_participants.return_value = _sample_participants()
    client.get_performances_detaillees.return_value = None
    client.get_rapports_definitifs.return_value = []

    ingest_date_range(client, "2026-11-01", "2026-11-01", out_dir=tmp_path)
    tables = load_historical_tables(tmp_path)

    assert tables["races"].loc[0, "surface"] == "PSF"
    assert tables["races"].loc[0, "terrain"] == "TRES SOUPLE"
    assert set(tables["participants"]["surface"]) == {"PSF"}
    assert set(tables["participants"]["terrain"]) == {"TRES SOUPLE"}
    assert len(tables["past_perfs"]) == 0
    assert {
        "race_id",
        "num_pmu",
        "perf_idx",
        "date_perf",
        "hippodrome",
        "discipline",
        "distance",
        "allocation",
        "place_arrivee",
        "reduction_km_sec",
        "surface",
        "terrain",
    } <= set(tables["past_perfs"].columns)


def test_ingest_resume_skips_completed_partitions_and_fetches_new_dates(tmp_path: Path):
    client = MagicMock()
    client.get_programme.return_value = _sample_programme()
    client.get_course.return_value = {"penetrometre": {"intitule": "BON"}, "typePiste": "GAZON"}
    client.get_participants.return_value = _sample_participants()
    client.get_performances_detaillees.return_value = {
        "participants": [
            {
                "numPmu": 1,
                "coursesCourues": [
                    {
                        "date": "2026-10-15",
                        "hippodrome": {"libelleCourt": "LONGCHAMP"},
                        "discipline": "PLAT",
                        "distance": 1600,
                        "placeArrivee": 1,
                    }
                ],
            }
        ]
    }
    client.get_rapports_definitifs.return_value = [
        {"typePari": "E_SIMPLE_GAGNANT", "miseBase": 100, "rapports": [{"combinaison": [1], "dividendePourUnEuro": 250}]}
    ]

    ingest_date_range(client, "2026-11-01", "2026-11-01", out_dir=tmp_path, resume=True)
    assert client.get_programme.call_args_list[0].args[0] == "01112026"
    assert (tmp_path / "daily" / "2026-11-01").is_dir()

    client.reset_mock()
    ingest_date_range(client, "2026-11-01", "2026-11-02", out_dir=tmp_path, resume=True)
    # 2026-11-01 should be skipped; only 2026-11-02 should be fetched
    assert [c.args[0] for c in client.get_programme.call_args_list] == ["02112026"]

    tables = load_historical_tables(tmp_path)
    assert sorted(tables["races"]["date"].tolist()) == ["2026-11-01", "2026-11-02"]
    assert len(tables["participants"]) == 4
    assert len(tables["past_perfs"]) == 2
    assert len(tables["payouts"]) == 2

    # With resume=False, both dates are re-fetched without duplicating rows
    client.reset_mock()
    ingest_date_range(client, "2026-11-01", "2026-11-02", out_dir=tmp_path, resume=False)
    assert [c.args[0] for c in client.get_programme.call_args_list] == ["01112026", "02112026"]
    tables_re = load_historical_tables(tmp_path)
    assert len(tables_re["races"]) == 2


def test_ingest_handles_empty_programme_day(tmp_path: Path):
    client = MagicMock()
    client.get_programme.return_value = None

    paths = ingest_date_range(client, "2026-11-03", "2026-11-03", out_dir=tmp_path)
    assert all(p.exists() for p in paths.values())
    tables = load_historical_tables(tmp_path)
    assert len(tables["races"]) == 0
    assert "race_id" in tables["races"].columns
    assert len(tables["participants"]) == 0
    assert "num_pmu" in tables["participants"].columns


def test_cli_help_and_main_invocation(tmp_path: Path):
    proc = subprocess.run(
        [sys.executable, "-m", "core.ingestion.store", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--start" in proc.stdout
    assert "--end" in proc.stdout

    with patch("core.ingestion.store.PMUOnlineClient") as mock_client_cls, patch(
        "core.ingestion.store.ingest_date_range"
    ) as mock_ingest:
        mock_ingest.return_value = {
            "races": tmp_path / "races.parquet",
            "participants": tmp_path / "participants.parquet",
            "past_perfs": tmp_path / "past_perfs.parquet",
            "payouts": tmp_path / "payouts.parquet",
        }
        rc = main(
            [
                "--start",
                "2026-11-01",
                "--end",
                "2026-11-02",
                "--out-dir",
                str(tmp_path / "parquet"),
                "--cache-dir",
                str(tmp_path / "cache"),
                "--snapshot-dir",
                str(tmp_path / "snaps"),
            ]
        )
        assert rc == 0
        mock_client_cls.assert_called_once()
        mock_ingest.assert_called_once()
        call_kwargs = mock_ingest.call_args.kwargs
        assert call_kwargs["start_date"] == "2026-11-01"
        assert call_kwargs["end_date"] == "2026-11-02"
        assert call_kwargs["resume"] is True
