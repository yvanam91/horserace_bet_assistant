"""Resumable daily-partitioned Parquet dataset builder and CLI for PMU historical data."""

from __future__ import annotations

import argparse
import logging
import os
import tempfile
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from core.ingestion.parsers import (
    parse_participants,
    parse_performances_detaillees,
    parse_programme,
    parse_rapports_definitifs,
)
from core.ingestion.pmu_client import PMUOnlineClient

logger = logging.getLogger(__name__)

RACES_SCHEMA = pa.schema(
    [
        ("race_id", pa.string()),
        ("date", pa.string()),
        ("reunion", pa.int64()),
        ("course", pa.int64()),
        ("hippodrome", pa.string()),
        ("discipline", pa.string()),
        ("distance", pa.int64()),
        ("corde", pa.string()),
        ("allocation", pa.float64()),
        ("nb_partants_declares", pa.int64()),
        ("surface", pa.string()),
        ("terrain", pa.string()),
        ("categorie_particularite", pa.string()),
        ("mode_depart", pa.string()),
        ("statut", pa.string()),
        ("is_quinte", pa.bool_()),
        ("is_pick5", pa.bool_()),
        ("heure_depart", pa.int64()),
    ]
)

PARTICIPANTS_SCHEMA = pa.schema(
    [
        ("race_id", pa.string()),
        ("date", pa.string()),
        ("hippodrome", pa.string()),
        ("discipline", pa.string()),
        ("distance", pa.int64()),
        ("corde", pa.string()),
        ("allocation", pa.float64()),
        ("surface", pa.string()),
        ("terrain", pa.string()),
        ("categorie_particularite", pa.string()),
        ("mode_depart", pa.string()),
        ("is_quinte", pa.bool_()),
        ("is_pick5", pa.bool_()),
        ("nb_partants_effectifs", pa.int64()),
        ("num_pmu", pa.int64()),
        ("nom", pa.string()),
        ("age", pa.int64()),
        ("sexe", pa.string()),
        ("driver_jockey", pa.string()),
        ("entraineur", pa.string()),
        ("musique", pa.string()),
        ("deferre", pa.string()),
        ("oeilleres", pa.string()),
        ("avis_entraineur", pa.string()),
        ("handicap_distance", pa.float64()),
        ("handicap_poids", pa.float64()),
        ("valeur_handicap", pa.float64()),
        ("place_corde", pa.int64()),
        ("gains_carriere", pa.float64()),
        ("gains_annee_en_cours", pa.float64()),
        ("nb_courses_courues", pa.int64()),
        ("nb_victoires", pa.int64()),
        ("nb_places", pa.int64()),
        ("cote_matin", pa.float64()),
        ("cote_live", pa.float64()),
        ("ordre_arrivee", pa.int64()),
        ("incident", pa.string()),
    ]
)

PAST_PERFS_SCHEMA = pa.schema(
    [
        ("race_id", pa.string()),
        ("num_pmu", pa.int64()),
        ("perf_idx", pa.int64()),
        ("date_perf", pa.string()),
        ("hippodrome", pa.string()),
        ("discipline", pa.string()),
        ("distance", pa.int64()),
        ("allocation", pa.float64()),
        ("deferre", pa.string()),
        ("oeilleres", pa.string()),
        ("handicap_poids", pa.float64()),
        ("place_arrivee", pa.int64()),
        ("reduction_km_sec", pa.float64()),
        ("surface", pa.string()),
        ("terrain", pa.string()),
    ]
)

PAYOUTS_SCHEMA = pa.schema(
    [
        ("race_id", pa.string()),
        ("bet_type", pa.string()),
        ("rank_label", pa.string()),
        ("combinaison", pa.list_(pa.int64())),
        ("payout_per_base_eur", pa.float64()),
        ("mise_base_eur", pa.float64()),
    ]
)

TABLE_SCHEMAS: dict[str, pa.Schema] = {
    "races": RACES_SCHEMA,
    "participants": PARTICIPANTS_SCHEMA,
    "past_perfs": PAST_PERFS_SCHEMA,
    "payouts": PAYOUTS_SCHEMA,
}


def _coerce_value(val: Any, dtype: pa.DataType) -> Any:
    if val is None:
        return [] if pa.types.is_list(dtype) else None
    if pa.types.is_int64(dtype):
        try:
            return int(val)
        except (TypeError, ValueError):
            return None
    if pa.types.is_float64(dtype):
        try:
            return float(val)
        except (TypeError, ValueError):
            return None
    if pa.types.is_boolean(dtype):
        return bool(val)
    if pa.types.is_string(dtype):
        return str(val)
    if pa.types.is_list(dtype):
        out: list[int] = []
        for item in val:
            try:
                out.append(int(item))
            except (TypeError, ValueError):
                continue
        return out
    return val


def _rows_to_table(rows: list[dict[str, Any]], schema: pa.Schema) -> pa.Table:
    if not rows:
        return pa.Table.from_pylist([], schema=schema)
    normalized = [
        {field.name: _coerce_value(row.get(field.name), field.type) for field in schema}
        for row in rows
    ]
    return pa.Table.from_pylist(normalized, schema=schema)


def _write_parquet_atomic(path: Path, table: pa.Table) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".tmp_", suffix=".parquet")
    os.close(fd)
    try:
        pq.write_table(table, tmp_name)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _write_marker_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".tmp_", suffix=".done")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _iter_dates(start_date: str, end_date: str) -> list[date]:
    start = date.fromisoformat(start_date)
    end = date.fromisoformat(end_date)
    if start > end:
        raise ValueError(f"start_date ({start_date}) must be <= end_date ({end_date})")
    days: list[date] = []
    cur = start
    while cur <= end:
        days.append(cur)
        cur += timedelta(days=1)
    return days


def _merge_course_details(race_meta: dict[str, Any], raw_course: dict[str, Any] | None) -> None:
    if not isinstance(raw_course, dict):
        return
    surface = raw_course.get("typePiste") or raw_course.get("surface")
    penetrometre = raw_course.get("penetrometre")
    if isinstance(penetrometre, dict):
        terrain = penetrometre.get("intitule")
    elif penetrometre:
        terrain = str(penetrometre)
    else:
        terrain = None
    terrain = terrain or raw_course.get("terrain") or raw_course.get("etatTerrain")

    if surface:
        race_meta["surface"] = surface
    if terrain:
        race_meta["terrain"] = terrain
    if not race_meta.get("corde") and raw_course.get("corde"):
        race_meta["corde"] = raw_course["corde"]
    if raw_course.get("categorieParticularite"):
        race_meta["categorie_particularite"] = raw_course["categorieParticularite"]
    if raw_course.get("modeDepart"):
        race_meta["mode_depart"] = raw_course["modeDepart"]


def _is_partition_complete(day_dir: Path) -> bool:
    if not (day_dir / ".done").exists():
        return False
    return all((day_dir / f"{table_name}.parquet").exists() for table_name in TABLE_SCHEMAS)


def _ingest_single_day(client: PMUOnlineClient, day: date, day_dir: Path) -> None:
    (day_dir / ".done").unlink(missing_ok=True)
    date_iso = day.isoformat()
    date_str = day.strftime("%d%m%Y")

    raw_prog = client.get_programme(date_str)
    if raw_prog is None and getattr(client, "last_request_failed", False) is True:
        logger.warning("Skipping %s partition completion due to programme fetch failure", date_iso)
        return
    races = parse_programme(raw_prog, date_iso=date_iso, finished_only=True)

    participants: list[dict[str, Any]] = []
    past_perfs: list[dict[str, Any]] = []
    payouts: list[dict[str, Any]] = []

    for race_meta in races:
        reunion = int(race_meta["reunion"])
        course = int(race_meta["course"])
        race_id = str(race_meta["race_id"])

        raw_course = client.get_course(date_str, reunion, course)
        _merge_course_details(race_meta, raw_course)

        raw_parts = client.get_participants(date_str, reunion, course)
        participants.extend(parse_participants(raw_parts, race_meta))

        raw_perfs = client.get_performances_detaillees(date_str, reunion, course)
        past_perfs.extend(parse_performances_detaillees(raw_perfs, race_id))

        raw_rapports = client.get_rapports_definitifs(date_str, reunion, course)
        payouts.extend(parse_rapports_definitifs(raw_rapports, race_id))

    rows_by_table: dict[str, list[dict[str, Any]]] = {
        "races": races,
        "participants": participants,
        "past_perfs": past_perfs,
        "payouts": payouts,
    }
    for table_name, schema in TABLE_SCHEMAS.items():
        table = _rows_to_table(rows_by_table[table_name], schema)
        _write_parquet_atomic(day_dir / f"{table_name}.parquet", table)

    _write_marker_atomic(day_dir / ".done", f"{date_iso}\n")
    logger.info(
        "Ingested %s: %d races, %d participants, %d past_perfs, %d payouts",
        date_iso,
        len(races),
        len(participants),
        len(past_perfs),
        len(payouts),
    )


def _consolidate_tables(out_dir: Path) -> dict[str, Path]:
    daily_root = out_dir / "daily"
    day_dirs = (
        sorted(p for p in daily_root.iterdir() if p.is_dir() and _is_partition_complete(p))
        if daily_root.exists()
        else []
    )

    out_paths: dict[str, Path] = {}
    for table_name, schema in TABLE_SCHEMAS.items():
        parts = [pq.read_table(day_dir / f"{table_name}.parquet") for day_dir in day_dirs]
        combined = pa.concat_tables(parts) if parts else _rows_to_table([], schema)
        target = out_dir / f"{table_name}.parquet"
        _write_parquet_atomic(target, combined)
        out_paths[table_name] = target
    return out_paths


def ingest_date_range(
    client: PMUOnlineClient,
    start_date: str,
    end_date: str,
    out_dir: Path,
    resume: bool = True,
) -> dict[str, Path]:
    """Ingest PMU historical races day-by-day into partitioned and consolidated Parquet tables."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    daily_root = out_dir / "daily"

    days = _iter_dates(start_date, end_date)
    updated = 0
    total_days = len(days)
    for idx, day in enumerate(days, start=1):
        day_dir = daily_root / day.isoformat()
        if resume and _is_partition_complete(day_dir):
            continue
        logger.info("[%d/%d] Processing %s ...", idx, total_days, day.isoformat())
        _ingest_single_day(client, day, day_dir)
        updated += 1

    consolidated_paths = {name: out_dir / f"{name}.parquet" for name in TABLE_SCHEMAS}
    all_consolidated_exist = all(path.exists() for path in consolidated_paths.values())
    if updated > 0 or not all_consolidated_exist:
        return _consolidate_tables(out_dir)
    return consolidated_paths


def load_historical_tables(parquet_dir: Path) -> dict[str, pd.DataFrame]:
    """Load consolidated historical Parquet tables into pandas DataFrames."""
    parquet_dir = Path(parquet_dir)
    return {
        table_name: pd.read_parquet(parquet_dir / f"{table_name}.parquet")
        for table_name in TABLE_SCHEMAS
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build or resume the PMU.fr historical Parquet dataset."
    )
    parser.add_argument("--start", required=True, help="Start date in YYYY-MM-DD format.")
    parser.add_argument("--end", required=True, help="End date in YYYY-MM-DD format.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/parquet"),
        help="Output directory for daily partitions and consolidated Parquet tables.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data/raw_cache"),
        help="Directory for cached PMU JSON responses.",
    )
    parser.add_argument(
        "--snapshot-dir",
        type=Path,
        default=Path("data/snapshots"),
        help="Directory for live API snapshots.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Re-ingest dates even if their daily partition is already marked complete.",
    )
    parser.add_argument(
        "--sleep-min",
        type=float,
        default=0.4,
        help="Minimum polite sleep in seconds between API requests (default: 0.4).",
    )
    parser.add_argument(
        "--sleep-max",
        type=float,
        default=0.9,
        help="Maximum polite sleep in seconds between API requests (default: 0.9).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for historical PMU Parquet ingestion."""
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    client = PMUOnlineClient(
        cache_dir=args.cache_dir,
        snapshot_dir=args.snapshot_dir,
        sleep_range=(args.sleep_min, args.sleep_max),
    )
    paths = ingest_date_range(
        client=client,
        start_date=args.start,
        end_date=args.end,
        out_dir=args.out_dir,
        resume=not args.no_resume,
    )
    logger.info("Ingested tables: %s", {k: str(v) for k, v in paths.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
