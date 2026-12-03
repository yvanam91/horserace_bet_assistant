"""Resilient REST client for the PMU.fr online turf API with atomic caching and live snapshots."""

from __future__ import annotations

import json
import logging
import os
import random
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from core.config import ONLINE_API_BASE

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})


class PMUOnlineClient:
    """HTTP client querying only ``ONLINE_API_BASE`` with caching, backoff, and snapshot logging."""

    def __init__(
        self,
        cache_dir: Path,
        snapshot_dir: Path,
        sleep_range: tuple[float, float] = (0.4, 0.9),
        session: requests.Session | None = None,
        base_url: str = ONLINE_API_BASE,
        max_retries: int = 3,
        timeout: float = 15.0,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.snapshot_dir = Path(snapshot_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self.sleep_range = sleep_range
        self.base_url = base_url.rstrip("/")
        self.max_retries = max_retries
        self.timeout = timeout

        if session is None:
            self.session: Any = requests.Session()
            self.session.headers.update(
                {
                    "Accept": "application/json",
                    "User-Agent": "pmu-turf-decision-engine/0.1",
                }
            )
        else:
            self.session = session
        self.last_request_failed: bool = False

    def get_programme(
        self, date_str: str, use_cache: bool = True, force_refresh: bool = False
    ) -> dict | None:
        """Fetch daily race programme for ``date_str`` (``ddmmyyyy``)."""
        return self._get_json(
            endpoint=f"/programme/{date_str}",
            cache_key=f"programme_{date_str}",
            use_cache=use_cache,
            force_refresh=force_refresh,
        )

    def get_course(
        self, date_str: str, reunion: int, course: int, use_cache: bool = True
    ) -> dict | None:
        """Fetch detailed race metadata (surface, penetrometre, conditions)."""
        return self._get_json(
            endpoint=f"/programme/{date_str}/R{reunion}/C{course}",
            cache_key=f"course_{date_str}_R{reunion}_C{course}",
            use_cache=use_cache,
        )

    def get_participants(
        self,
        date_str: str,
        reunion: int,
        course: int,
        use_cache: bool = True,
        save_snapshot: bool = False,
        force_refresh: bool = False,
    ) -> dict | None:
        """Fetch race participants and online (INTERNET) odds; optionally persist a UTC-timestamped live snapshot."""
        snapshot_prefix = f"{date_str}_R{reunion}_C{course}" if save_snapshot else None
        return self._get_json(
            endpoint=f"/programme/{date_str}/R{reunion}/C{course}/participants?specialisation=INTERNET",
            cache_key=f"participants_internet_{date_str}_R{reunion}_C{course}",
            use_cache=use_cache,
            snapshot_prefix=snapshot_prefix,
            force_refresh=force_refresh,
        )

    def get_performances_detaillees(
        self, date_str: str, reunion: int, course: int, use_cache: bool = True
    ) -> dict | None:
        """Fetch detailed historical performances for all runners in a race."""
        return self._get_json(
            endpoint=f"/programme/{date_str}/R{reunion}/C{course}/performances-detaillees/pretty",
            cache_key=f"perfs_{date_str}_R{reunion}_C{course}",
            use_cache=use_cache,
        )

    def get_rapports_definitifs(
        self, date_str: str, reunion: int, course: int, use_cache: bool = True
    ) -> list[dict] | None:
        """Fetch official online (INTERNET) payouts (rapports définitifs) for a finished race."""
        return self._get_json(
            endpoint=f"/programme/{date_str}/R{reunion}/C{course}/rapports-definitifs?specialisation=INTERNET",
            cache_key=f"rapports_internet_{date_str}_R{reunion}_C{course}",
            use_cache=use_cache,
        )

    def _get_json(
        self,
        endpoint: str,
        cache_key: str,
        use_cache: bool = True,
        snapshot_prefix: str | None = None,
        force_refresh: bool = False,
    ) -> Any | None:
        cache_path = self.cache_dir / f"{cache_key}.json"
        if use_cache and not force_refresh and cache_path.exists():
            with cache_path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            if snapshot_prefix is not None and data is not None:
                self._write_snapshot(snapshot_prefix, data)
            return data

        self._polite_sleep()
        url = f"{self.base_url}{endpoint}"
        data = self._request_with_retries(url)
        if data is None:
            return None

        if use_cache:
            self._write_json_atomic(cache_path, data)
        if snapshot_prefix is not None:
            self._write_snapshot(snapshot_prefix, data)
        return data

    def _request_with_retries(self, url: str) -> Any | None:
        self.last_request_failed = False
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.session.get(url, timeout=self.timeout)
            except requests.RequestException as exc:
                logger.warning("Request error on %s (attempt %d): %s", url, attempt + 1, exc)
                if attempt < self.max_retries:
                    self._backoff_sleep(attempt)
                    continue
                self.last_request_failed = True
                return None

            status = resp.status_code
            if status == 200:
                try:
                    return resp.json()
                except ValueError as exc:
                    logger.warning("Invalid JSON from %s: %s", url, exc)
                    self.last_request_failed = True
                    return None
            if status in (204, 404):
                return None
            if status in _RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                logger.warning("HTTP %d from %s (attempt %d), retrying", status, url, attempt + 1)
                self._backoff_sleep(attempt)
                continue

            logger.warning("HTTP %d from %s, giving up", status, url)
            self.last_request_failed = True
            return None
        self.last_request_failed = True
        return None

    def _polite_sleep(self) -> None:
        low, high = self.sleep_range
        if high > 0:
            time.sleep(random.uniform(low, high))

    def _backoff_sleep(self, attempt: int) -> None:
        if self.sleep_range[1] <= 0:
            return
        delay = (2**attempt) * 0.5 + random.uniform(0.0, 0.25)
        time.sleep(delay)

    def _write_snapshot(self, prefix: str, data: Any) -> Path:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        snap_path = self.snapshot_dir / f"{prefix}_{ts}.json"
        self._write_json_atomic(snap_path, data)
        return snap_path

    @staticmethod
    def _write_json_atomic(path: Path, data: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".tmp_", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(data, fh, ensure_ascii=False)
            os.replace(tmp_name, path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
