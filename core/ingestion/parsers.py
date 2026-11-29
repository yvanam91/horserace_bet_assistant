"""Pure JSON parsers normalizing PMU.fr online API payloads."""

from __future__ import annotations

import math
import re
import unicodedata
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from core.config import BASE_STAKES, DISCIPLINES

_PARIS_TZ = ZoneInfo("Europe/Paris")

_BET_TYPE_ALIASES: dict[str, str] = {
    "E_PICK5": "SUPER_PICK_5",
    "PICK5": "SUPER_PICK_5",
    "SUPER_PICK5": "SUPER_PICK_5",
    "E_SUPER_PICK5": "SUPER_PICK_5",
}

_FINISHED_STATUSES = frozenset({"FIN_COURSE", "ARRIVEE_DEFINITIVE_COMPLETE"})

_RK_STR_RE = re.compile(r"^\s*(\d+)\s*'\s*(\d{1,2})\s*(?:''|\")\s*(\d{1,2})\s*$")


def _extract_label(value: Any, *keys: str) -> str | None:
    if isinstance(value, dict):
        for k in keys:
            if value.get(k):
                return str(value[k])
        return None
    if value is None:
        return None
    return str(value)


def _normalize_ascii_lower(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return stripped.strip().lower()


def _parse_date_perf(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        ts_sec = float(value) / 1000.0 if value > 1e11 else float(value)
        return datetime.fromtimestamp(ts_sec, tz=_PARIS_TZ).strftime("%Y-%m-%d")
    text = str(value).strip()
    if len(text) >= 10:
        return text[:10]
    return text or None


def _parse_reduction_km_sec(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        num = float(value)
        if num <= 0:
            return None
        return num / 1000.0 if num > 1000.0 else num
    text = str(value).strip()
    if not text:
        return None
    match = _RK_STR_RE.match(text)
    if match:
        mins, secs, tenths = match.groups()
        frac = float(tenths) / (10.0 ** len(tenths))
        return int(mins) * 60.0 + int(secs) + frac
    try:
        num = float(text.replace(",", "."))
    except ValueError:
        return None
    if num <= 0:
        return None
    return num / 1000.0 if num > 1000.0 else num


def _parse_combinaison(raw_combo: Any) -> list[int]:
    if isinstance(raw_combo, list):
        out: list[int] = []
        for item in raw_combo:
            try:
                out.append(int(item))
            except (TypeError, ValueError):
                continue
        return out
    if isinstance(raw_combo, str):
        parts = re.split(r"[-,/;\s]+", raw_combo.strip())
        return [int(p) for p in parts if p.isdigit()]
    return []


def _normalize_rank_label(libelle: Any) -> str:
    if not libelle:
        return "WIN"
    norm = _normalize_ascii_lower(str(libelle))
    if "desordre" in norm:
        return "DESORDRE"
    if "ordre" in norm:
        return "ORDRE"
    if "4sur5" in norm or "4/5" in norm or "4 sur 5" in norm:
        return "BONUS_4SUR5"
    if "bonus" in norm and "3" in norm:
        return "BONUS_3"
    return "WIN"


def parse_programme(
    raw: dict | None, date_iso: str, finished_only: bool = True
) -> list[dict]:
    """Parse daily PMU programme into canonical FRA ATTELE/PLAT race dicts."""
    if not raw:
        return []
    reunions = (raw.get("programme") or {}).get("reunions") or []
    races: list[dict] = []

    for reunion in reunions:
        pays = reunion.get("pays")
        pays_code = pays.get("code") if isinstance(pays, dict) else pays
        if pays_code != "FRA":
            continue

        reunion_num = reunion.get("numOfficiel")
        if reunion_num is None:
            continue
        hippodrome = _extract_label(
            reunion.get("hippodrome"), "libelleCourt", "libelleLong"
        ) or ""

        for course in reunion.get("courses") or []:
            discipline = course.get("discipline")
            if discipline not in DISCIPLINES:
                continue
            statut = course.get("statut")
            if finished_only and statut not in _FINISHED_STATUSES:
                continue

            course_num = course.get("numOrdre")
            if course_num is None:
                continue

            paris = course.get("paris") or []
            bet_types = {
                p.get("typePari") for p in paris if isinstance(p, dict) and p.get("typePari")
            }
            is_quinte = bool(bet_types & {"E_QUINTE_PLUS", "QUINTE_PLUS"})
            is_pick5 = bool(
                bet_types & {"E_PICK5", "PICK5", "SUPER_PICK_5", "SUPER_PICK5", "E_SUPER_PICK5"}
            )

            allocation = course.get("montantPrix")
            if allocation is None:
                allocation = course.get("allocation")

            races.append(
                {
                    "race_id": f"{date_iso}_R{int(reunion_num)}_C{int(course_num)}",
                    "date": date_iso,
                    "reunion": int(reunion_num),
                    "course": int(course_num),
                    "hippodrome": hippodrome,
                    "discipline": discipline,
                    "distance": course.get("distance"),
                    "corde": course.get("corde"),
                    "allocation": allocation,
                    "nb_partants_declares": course.get("nombreDeclaresPartants"),
                    "surface": course.get("typePiste") or course.get("surface"),
                    "terrain": _extract_label(
                        course.get("penetrometre"), "intitule"
                    )
                    or course.get("terrain"),
                    "categorie_particularite": course.get("categorieParticularite"),
                    "mode_depart": course.get("modeDepart"),
                    "statut": statut,
                    "is_quinte": is_quinte,
                    "is_pick5": is_pick5,
                    "heure_depart": course.get("heureDepart"),
                }
            )
    return races


def parse_participants(raw: dict | None, race_meta: dict) -> list[dict]:
    """Filter non-partants, recompute ``nb_partants_effectifs``, and copy race metadata."""
    if not raw:
        return []
    raw_participants = raw.get("participants") or []
    starters = [
        p
        for p in raw_participants
        if isinstance(p, dict) and p.get("statut") == "PARTANT"
    ]
    nb_effectifs = len(starters)

    shared_meta = {
        "race_id": race_meta.get("race_id", ""),
        "date": race_meta.get("date", ""),
        "hippodrome": race_meta.get("hippodrome", ""),
        "discipline": race_meta.get("discipline", ""),
        "distance": race_meta.get("distance"),
        "corde": race_meta.get("corde"),
        "allocation": race_meta.get("allocation"),
        "surface": race_meta.get("surface"),
        "terrain": race_meta.get("terrain"),
        "categorie_particularite": race_meta.get("categorie_particularite"),
        "mode_depart": race_meta.get("mode_depart"),
        "is_quinte": bool(race_meta.get("is_quinte", False)),
        "is_pick5": bool(race_meta.get("is_pick5", False)),
        "nb_partants_effectifs": nb_effectifs,
    }

    rows: list[dict] = []
    for p in starters:
        gains = p.get("gainsParticipant")
        gains_dict = gains if isinstance(gains, dict) else {}
        ref_rap = p.get("dernierRapportReference")
        dir_rap = p.get("dernierRapportDirect")
        cote_matin = ref_rap.get("rapport") if isinstance(ref_rap, dict) else None
        cote_live = dir_rap.get("rapport") if isinstance(dir_rap, dict) else None

        gains_carriere = gains_dict.get("gainsCarriere")
        if gains_carriere is None:
            gains_carriere = p.get("gainsCarriere")

        gains_annee = gains_dict.get("gainsAnneeEnCours")
        if gains_annee is None:
            gains_annee = p.get("gainsAnneeEnCours")

        rows.append(
            {
                **shared_meta,
                "num_pmu": p.get("numPmu"),
                "nom": p.get("nom"),
                "age": p.get("age"),
                "sexe": p.get("sexe"),
                "driver_jockey": p.get("driver") or p.get("jockey") or "",
                "entraineur": p.get("entraineur") or "",
                "musique": p.get("musique") or "",
                "deferre": p.get("deferre"),
                "oeilleres": p.get("oeilleres"),
                "avis_entraineur": p.get("avisEntraineur"),
                "handicap_distance": p.get("handicapDistance"),
                "handicap_poids": p.get("handicapPoids"),
                "valeur_handicap": p.get("handicapValeur"),
                "place_corde": p.get("placeCorde"),
                "gains_carriere": gains_carriere,
                "gains_annee_en_cours": gains_annee,
                "nb_courses_courues": p.get("nombreCourses"),
                "nb_victoires": p.get("nombreVictoires"),
                "nb_places": p.get("nombrePlaces"),
                "cote_matin": float(cote_matin) if cote_matin is not None else None,
                "cote_live": float(cote_live) if cote_live is not None else None,
                "ordre_arrivee": p.get("ordreArrivee"),
                "incident": p.get("incident"),
            }
        )
    return rows


def _select_runner_perf_entry(course: dict, num_pmu: int | None) -> dict:
    sub_parts = [sp for sp in (course.get("participants") or []) if isinstance(sp, dict)]
    has_identity_flag = False
    for sp in sub_parts:
        if "itsHim" in sp or "sonNumPmu" in sp:
            has_identity_flag = True
        if sp.get("itsHim") is True or sp.get("sonNumPmu") is True:
            return sp
    if has_identity_flag or num_pmu is None:
        return {}
    for sp in sub_parts:
        if (
            sp.get("numPmu") == num_pmu
            and sp.get("itsHim") is not False
            and sp.get("sonNumPmu") is not False
        ):
            return sp
    return {}


def parse_performances_detaillees(raw: dict | None, race_id: str) -> list[dict]:
    """Parse past race histories from ``performances-detaillees/pretty`` safely."""
    if not raw or not isinstance(raw, dict):
        return []
    participants = raw.get("participants") or []
    rows: list[dict] = []

    for part in participants:
        if not isinstance(part, dict):
            continue
        num_pmu = part.get("numPmu")
        courses = part.get("coursesCourues") or []
        for idx, course in enumerate(courses):
            if not isinstance(course, dict):
                continue
            runner_entry = _select_runner_perf_entry(course, num_pmu)

            place_raw = runner_entry.get("place")
            if isinstance(place_raw, dict):
                place_val = place_raw.get("place")
            elif place_raw is not None:
                place_val = place_raw
            else:
                place_val = (
                    runner_entry.get("placeArrivee")
                    or course.get("placeArrivee")
                    or course.get("ordreArrivee")
                )
            try:
                place_arrivee = int(place_val) if place_val is not None else None
            except (TypeError, ValueError):
                place_arrivee = None

            rk_raw = (
                runner_entry.get("reductionKilometrique")
                if runner_entry.get("reductionKilometrique") is not None
                else course.get("reductionKilometrique")
            )
            allocation = course.get("allocation")
            if allocation is None:
                allocation = course.get("montantPrix")

            terrain = (
                _extract_label(course.get("penetrometre"), "intitule")
                or course.get("etatTerrain")
                or course.get("terrain")
            )

            rows.append(
                {
                    "race_id": race_id,
                    "num_pmu": num_pmu,
                    "perf_idx": idx,
                    "date_perf": _parse_date_perf(course.get("date")),
                    "hippodrome": _extract_label(
                        course.get("hippodrome"), "libelleCourt", "libelleLong"
                    ),
                    "discipline": course.get("discipline"),
                    "distance": course.get("distance"),
                    "allocation": allocation,
                    "deferre": runner_entry.get("deferre") or course.get("deferre"),
                    "oeilleres": (
                        runner_entry.get("oeilleres")
                        or runner_entry.get("oeillere")
                        or course.get("oeilleres")
                        or course.get("oeillere")
                    ),
                    "handicap_poids": (
                        runner_entry.get("handicapPoids")
                        if runner_entry.get("handicapPoids") is not None
                        else (
                            runner_entry.get("poidsJockey")
                            if runner_entry.get("poidsJockey") is not None
                            else course.get("handicapPoids")
                        )
                    ),
                    "place_arrivee": place_arrivee,
                    "reduction_km_sec": _parse_reduction_km_sec(rk_raw),
                    "surface": course.get("typePiste") or course.get("surface"),
                    "terrain": terrain,
                }
            )
    return rows


def parse_rapports_definitifs(
    raw: list[dict] | dict | None, race_id: str
) -> list[dict]:
    """Parse official online payouts into normalized EUR-per-base-stake records."""
    if not raw:
        return []
    if isinstance(raw, dict):
        entries = raw.get("rapportsDefinitifs") or raw.get("rapports") or []
    elif isinstance(raw, list):
        entries = raw
    else:
        return []

    payouts: list[dict] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        raw_type = entry.get("typePari")
        if not raw_type:
            continue
        bet_type = _BET_TYPE_ALIASES.get(raw_type, raw_type)
        raw_mise = entry.get("miseBase")
        try:
            mise_base = float(raw_mise) if raw_mise is not None else 0.0
        except (TypeError, ValueError):
            mise_base = 0.0
        if not math.isfinite(mise_base) or mise_base <= 0.0:
            mise_base = float(BASE_STAKES.get(bet_type, 1.0)) * 100.0
        mise_base_eur = mise_base / 100.0

        for rapport in entry.get("rapports") or []:
            if not isinstance(rapport, dict):
                continue
            raw_combo = rapport.get("combinaison")
            raw_libelle = rapport.get("libelle")
            lib_norm = _normalize_ascii_lower(str(raw_libelle or ""))
            # Skip non-partant substitute rows (e.g. "4-NP", "10-8-9-6-NP", "1 NP")
            if isinstance(raw_combo, str) and "NP" in raw_combo.upper():
                continue
            if re.search(r"\b\d*\s*np\b", lib_norm):
                continue
            # Skip Tirelire jackpot row on Quinté+ so ORDRE is not duplicated
            if bet_type == "E_QUINTE_PLUS" and "tirelire" in lib_norm:
                continue
            # On E_SUPER_PICK5 (unordered 5-of-5 model), keep only the standard Désordre/WIN tier
            if bet_type == "SUPER_PICK_5":
                if "super desordre" in lib_norm or (
                    "ordre" in lib_norm and "desordre" not in lib_norm
                ):
                    continue

            rank_label = (
                "WIN"
                if bet_type == "SUPER_PICK_5"
                else _normalize_rank_label(raw_libelle)
            )
            target_base_eur = float(BASE_STAKES.get(bet_type, mise_base_eur))
            if rapport.get("dividendePourUneMiseDeBase") is not None:
                raw_div_base = float(rapport["dividendePourUneMiseDeBase"]) / 100.0
                if bet_type == "SUPER_PICK_5" and mise_base_eur > 0 and not math.isclose(mise_base_eur, target_base_eur):
                    payout_per_base_eur = raw_div_base * (target_base_eur / mise_base_eur)
                    eff_mise_base_eur = target_base_eur
                else:
                    payout_per_base_eur = raw_div_base
                    eff_mise_base_eur = mise_base_eur
            elif rapport.get("dividendePourUnEuro") is not None:
                eff_mise_base_eur = target_base_eur if bet_type == "SUPER_PICK_5" else mise_base_eur
                payout_per_base_eur = (
                    float(rapport["dividendePourUnEuro"]) / 100.0
                ) * eff_mise_base_eur
            elif rapport.get("dividende") is not None:
                payout_per_base_eur = float(rapport["dividende"]) / 100.0
                eff_mise_base_eur = mise_base_eur
            else:
                continue

            payouts.append(
                {
                    "race_id": race_id,
                    "bet_type": bet_type,
                    "rank_label": rank_label,
                    "combinaison": _parse_combinaison(raw_combo),
                    "payout_per_base_eur": round(payout_per_base_eur, 4),
                    "mise_base_eur": eff_mise_base_eur,
                }
            )
    return payouts
