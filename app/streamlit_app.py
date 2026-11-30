"""Thin Streamlit V1 UI for the PMU.fr online decision-support engine.

Strictly presentation-only: calls `core.tools` and reads `artifacts/backtest_nov2026.json`.
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

# Ensure repo root is importable when launched via `streamlit run app/streamlit_app.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core.config import (
    DEFAULT_BUDGET_EUR,
    DISCIPLINES,
    FLEXI_OPTIONS,
    HIT_RATE_GUARDRAILS,
)
from core.llm.race_analyst import (
    DEFAULT_GEMINI_MODEL,
    MAX_CHAT_HISTORY_MESSAGES,
    MAX_USER_MESSAGE_CHARS,
    MissingApiKeyError,
    RaceAnalystError,
    chat_about_race,
    generate_race_briefing,
)
from core.schemas import BetCandidate, RaceReport, SuggestedTicket
from core.tools import (
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_BACKTEST_REPORT_PATH,
    analyze_race,
    explain_runner,
    get_domain_insight,
    get_model_status,
    list_races,
    load_backtest_report,
    load_race_sim_params,
    simulate_ticket,
)

BET_LABELS: dict[str, str] = {
    "E_SIMPLE_GAGNANT": "e-Simple Gagnant",
    "E_SIMPLE_PLACE": "e-Simple Placé",
    "E_COUPLE_GAGNANT": "e-Couplé Gagnant",
    "E_COUPLE_PLACE": "e-Couplé Placé",
    "E_DEUX_SUR_QUATRE": "e-2sur4",
    "E_QUINTE_PLUS": "e-Quinté+",
    "SUPER_PICK_5": "Super Pick 5",
    "NO_BET": "Passer son tour",
}

ALL_SIM_BET_TYPES: list[str] = [
    "E_SIMPLE_GAGNANT",
    "E_SIMPLE_PLACE",
    "E_COUPLE_GAGNANT",
    "E_COUPLE_PLACE",
    "E_DEUX_SUR_QUATRE",
    "E_QUINTE_PLUS",
    "SUPER_PICK_5",
]

_SEVERITY_ICON: dict[str, str] = {
    "negative": "🔴",
    "positive": "🟢",
    "warning": "🟠",
    "info": "ℹ️",
}


def _readability_label(score: float) -> str:
    if score >= 0.30:
        return "Haute"
    if score >= 0.20:
        return "Moyenne-Haute"
    if score >= 0.12:
        return "Moyenne"
    return "Faible (course ouverte)"


def _format_candidate_selection(cand: BetCandidate) -> str:
    if not cand.bases and not cand.associes:
        return "—"
    if cand.associes:
        b = "-".join(str(x) for x in cand.bases)
        a = "-".join(str(x) for x in cand.associes)
        return f"B: {b} / A: {a}"
    return "-".join(str(x) for x in cand.bases)


def _format_cote_var(
    cote_matin: float | None,
    cote_live: float | None,
    variation: float | None,
    mode: str,
) -> str:
    active = cote_live if (mode == "PRE_DEPART" and cote_live is not None) else cote_matin
    if active is None:
        return "—"
    if mode == "PRE_DEPART" and variation is not None:
        return f"{active:.1f} ({variation * 100:+.0f} %)"
    return f"{active:.1f}"


def _format_alerts_badges(alerts: list[Any]) -> str:
    if not alerts:
        return ""
    return " · ".join(
        f"{_SEVERITY_ICON.get(al.severity, 'ℹ️')} {al.label or al.code}"
        for al in alerts
    )


def _render_event_tickets_card(event_tickets: list[SuggestedTicket]) -> None:
    if not event_tickets:
        return
    for ticket in event_tickets:
        bt_label = BET_LABELS.get(ticket.bet_type, ticket.bet_type)
        with st.container(border=True):
            st.markdown(f"**🎯 Proposition {bt_label}** — `{ticket.selection_label}`")
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Coût du ticket", f"{ticket.ticket_cost:.2f} €")
            c2.metric("Proba de succès", f"{ticket.p_hit * 100:.1f} %")
            c3.metric("Rapport estimé si gagnant", f"{ticket.estimated_win_payout:.2f} €")
            c4.metric("Retour moyen (EV)", f"{ticket.expected_payout:.2f} €")
            c5.metric("ROI attendu", f"{ticket.expected_roi * 100:+.1f} %")
            if ticket.bet_type == "E_QUINTE_PLUS" and ticket.p_hit_breakdown:
                bd = ticket.p_hit_breakdown
                st.caption(
                    f"Décomposition Quinté+ : Ordre {bd.get('ordre', 0.0) * 100:.2f} % · "
                    f"Désordre {bd.get('desordre', 0.0) * 100:.1f} % · "
                    f"Bonus 4sur5 {bd.get('bonus_4sur5', 0.0) * 100:.1f} % · "
                    f"Bonus 3 {bd.get('bonus_3', 0.0) * 100:.1f} %"
                )
            if ticket.reason:
                st.caption(ticket.reason)


def _render_ai_panel(report: RaceReport, cache_key: tuple[Any, ...], force_refresh: bool) -> None:
    briefing_cache: dict[tuple[Any, ...], dict[str, str]] = st.session_state.setdefault(
        "ai_briefing_cache", {}
    )
    if st.session_state.get("ai_chat_race_key") != cache_key:
        st.session_state["ai_chat_race_key"] = cache_key
        st.session_state["ai_chat_history"] = []

    hdr_col, btn_col = st.columns([4.5, 1.2])
    with hdr_col:
        st.markdown(f"#### 🤖 Avis de l'IA (`{DEFAULT_GEMINI_MODEL}`)")
    with btn_col:
        regen_clicked = st.button(
            "🔄 Régénérer l'avis",
            key=f"regen_ai_{report.race_meta.race_id}_{report.race_meta.mode}",
            width="stretch",
        )

    if force_refresh or regen_clicked or cache_key not in briefing_cache:
        with st.spinner(f"Génération de l'avis IA ({DEFAULT_GEMINI_MODEL})..."):
            try:
                text = generate_race_briefing(report)
                briefing_cache[cache_key] = {"status": "ok", "content": text}
            except MissingApiKeyError as exc:
                briefing_cache[cache_key] = {"status": "missing_key", "content": str(exc)}
            except RaceAnalystError as exc:
                briefing_cache[cache_key] = {"status": "error", "content": str(exc)}

    cached = briefing_cache.get(cache_key) or {}
    status = cached.get("status", "error")
    content = cached.get("content", "")

    if status == "missing_key":
        st.info(
            "Clé API Gemini non configurée : ajoutez `GEMINI_API_KEY=votre_cle` dans le "
            "fichier `.env` à la racine du projet puis cliquez sur **Régénérer l'avis** "
            "pour activer la synthèse automatique et le mini-chat."
        )
        return
    if status == "error":
        st.warning(content or "Avis IA momentanément indisponible.")
    else:
        with st.container(border=True):
            st.markdown(content)

    # Mini-chat strictly scoped to the loaded race
    st.markdown("**💬 Interroger l'IA sur cette course**")
    chat_history: list[dict[str, str]] = list(st.session_state.get("ai_chat_history") or [])
    for msg in chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    with st.form(
        key=f"ai_chat_form_{report.race_meta.race_id}_{report.race_meta.mode}",
        clear_on_submit=True,
    ):
        q_col, send_col = st.columns([5.0, 1.0])
        with q_col:
            user_question = st.text_input(
                "Question sur cette course",
                placeholder="Ex. Compare le 4 et le 7, ou simule un Quinté 2 bases 1-2 avec 3-4-5-6 en Flexi 50 %...",
                max_chars=MAX_USER_MESSAGE_CHARS,
                label_visibility="collapsed",
            )
        with send_col:
            submitted = st.form_submit_button("Envoyer", width="stretch")

    if chat_history:
        if st.button(
            "Effacer la discussion",
            key=f"reset_chat_{report.race_meta.race_id}_{report.race_meta.mode}",
        ):
            st.session_state["ai_chat_history"] = []
            st.rerun()

    if submitted and user_question.strip():
        stern_lambda, payout_est = load_race_sim_params(
            report.race_meta.discipline,
            mode=report.race_meta.mode,
            artifacts_dir=DEFAULT_ARTIFACTS_DIR,
        )
        with st.spinner("Analyse de votre question..."):
            try:
                _, updated = chat_about_race(
                    report,
                    history=chat_history,
                    user_message=user_question,
                    stern_lambda=stern_lambda,
                    payout_estimator=payout_est,
                )
                st.session_state["ai_chat_history"] = updated[-MAX_CHAT_HISTORY_MESSAGES:]
                st.rerun()
            except MissingApiKeyError:
                st.info("Renseignez `GEMINI_API_KEY` dans `.env` pour utiliser le mini-chat.")
            except (RaceAnalystError, ValueError) as exc:
                st.warning(str(exc))


def _render_recommendation_and_ai_section(
    report: RaceReport,
    cache_key: tuple[Any, ...],
    force_ai_refresh: bool = False,
) -> None:
    st.subheader("Recommandation")
    rec = report.recommendation
    meta = report.race_meta
    readability_txt = _readability_label(meta.readability_score)
    bet_label = BET_LABELS.get(rec.bet_type, rec.bet_type)

    if rec.tier == "OPPORTUNITE" and rec.bet_type != "NO_BET":
        expected_ret = rec.ticket_cost * (1.0 + rec.expected_roi)
        st.success(
            f"**🟢 OPPORTUNITÉ (ROIste) : {bet_label}** — `{rec.selection_label}` — "
            f"Mise : **{rec.ticket_cost:.2f} €**\n\n"
            f"Lisibilité : **{readability_txt}** ({meta.readability_score * 100:.0f} %) | "
            f"Proba de succès : **{rec.p_hit * 100:.1f} %** | "
            f"Rapport estimé si gagnant : **{rec.estimated_win_payout:.2f} €** | "
            f"Retour moyen (EV) : **{expected_ret:.2f} €** | "
            f"ROI attendu : **{rec.expected_roi * 100:+.1f} %**"
        )
    elif rec.tier == "TICKET_PLAISIR" and rec.pleasure_ticket is not None:
        pt = rec.pleasure_ticket
        pt_label = BET_LABELS.get(pt.bet_type, pt.bet_type)
        st.info(
            f"**🟡 TICKET PLAISIR (pari risqué, course lisible) : {pt_label}** — "
            f"`{pt.selection_label}` — Mise réduite conseillée : **{pt.ticket_cost:.2f} €**\n\n"
            f"Lisibilité : **{readability_txt}** ({meta.readability_score * 100:.0f} %) | "
            f"Proba de succès : **{pt.p_hit * 100:.1f} %** | "
            f"Rapport estimé si gagnant : **{pt.estimated_win_payout:.2f} €** | "
            f"Retour moyen (EV) : **{pt.expected_payout:.2f} €** | "
            f"ROI attendu : **{pt.expected_roi * 100:+.1f} %**\n\n"
            f"*{pt.reason}*"
        )
    else:
        st.warning(
            f"**🔴 COURSE À ÉVITER** — {rec.summary}\n\n"
            f"Lisibilité : **{readability_txt}** (indice {meta.readability_score * 100:.0f} %, "
            f"entropie {meta.entropy_norm * 100:.0f} %)"
        )

    _render_event_tickets_card(rec.event_tickets)
    _render_ai_panel(report, cache_key=cache_key, force_refresh=force_ai_refresh)


def _render_decision_trace(report: RaceReport) -> None:
    st.divider()
    with st.expander("Trace complète de décision (7 familles PMU)"):
        if not report.bet_candidates:
            st.info("Aucun candidat évalué.")
            return
        rows = []
        for c in report.bet_candidates:
            rows.append(
                {
                    "Pari": BET_LABELS.get(c.bet_type, c.bet_type),
                    "Statut": c.status,
                    "Sélection": _format_candidate_selection(c),
                    "Flexi": f"{int(round(c.flexi * 100))} %",
                    "Coût (€)": round(c.ticket_cost, 2),
                    "Proba (%)": round(c.p_hit * 100.0, 1),
                    "Rapport si gagnant (€)": round(c.estimated_win_payout, 2),
                    "Retour moyen EV (€)": round(c.expected_payout, 2),
                    "ROI attendu (%)": round(c.expected_roi * 100.0, 1),
                    "Score risque-ajusté": round(c.risk_adjusted_score, 3),
                    "Motif": c.reason,
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def _render_runners_table(report: RaceReport) -> None:
    st.divider()
    mode = report.race_meta.mode
    rows = []
    for r in report.runners:
        rows.append(
            {
                "N°": r.num_pmu,
                "Cheval": r.nom,
                "Driver / Jockey": r.driver_jockey,
                "P. Sportive (%)": round(r.p_fondamentale * 100.0, 1),
                "P. Pré-départ (%)": (
                    round(r.p_predepart * 100.0, 1) if r.p_predepart is not None else None
                ),
                "Cote (Var)": _format_cote_var(
                    r.cote_matin, r.cote_live, r.variation_cote, mode
                ),
                "P. Marché (%)": (
                    round(r.p_marche * 100.0, 1) if r.p_marche is not None else None
                ),
                "Edge (pts)": round(r.edge * 100.0, 1) if r.edge is not None else None,
                "P. Placé (%)": round(r.p_place * 100.0, 1),
                "Alertes": _format_alerts_badges(r.alerts),
            }
        )
    st.subheader(
        f"Partants — {report.race_meta.hippodrome} R{report.race_meta.reunion}C{report.race_meta.course} "
        f"({report.race_meta.discipline}, {report.race_meta.distance} m, {report.race_meta.nb_partants} partants)"
    )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def _render_runner_detail_section(report: RaceReport) -> None:
    st.divider()
    st.subheader("Détail cheval sélectionné (SHAP & Turfin)")
    runner_options = [r.num_pmu for r in report.runners]
    runner_names = {r.num_pmu: f"N°{r.num_pmu} — {r.nom}" for r in report.runners}
    selected_num = st.selectbox(
        "Cheval à inspecter (croisement heats / échauffement)",
        options=runner_options,
        format_func=lambda n: runner_names[n],
        key=f"runner_detail_{report.race_meta.race_id}",
    )
    if selected_num is None:
        return

    exp = explain_runner(report, int(selected_num))
    st.caption(exp.summary)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("P. Sportive", f"{exp.p_fondamentale * 100:.1f} %")
    c2.metric(
        "P. Pré-départ",
        f"{exp.p_predepart * 100:.1f} %" if exp.p_predepart is not None else "—",
    )
    c3.metric(
        "P. Marché",
        f"{exp.p_marche * 100:.1f} %" if exp.p_marche is not None else "—",
    )
    c4.metric(
        "Edge",
        f"{exp.edge * 100:+.1f} pts" if exp.edge is not None else "—",
    )

    st.markdown("**Facteurs positifs (TreeSHAP)**")
    if exp.top_positive_factors:
        for fac in exp.top_positive_factors:
            val_txt = f" ({fac.value})" if fac.value not in (None, "", "N/A") else ""
            st.markdown(f"- 🟢 **{fac.label}**{val_txt} : `{fac.impact:+.3f}`")
    else:
        st.caption("Aucun facteur positif majeur.")

    st.markdown("**Facteurs négatifs (TreeSHAP)**")
    if exp.top_negative_factors:
        for fac in exp.top_negative_factors:
            val_txt = f" ({fac.value})" if fac.value not in (None, "", "N/A") else ""
            st.markdown(f"- 🔴 **{fac.label}**{val_txt} : `{fac.impact:+.3f}`")
    else:
        st.caption("Aucun facteur négatif majeur.")

    if exp.alerts:
        st.markdown("**Alertes métier Turfin Data**")
        for al in exp.alerts:
            icon = _SEVERITY_ICON.get(al.severity, "ℹ️")
            insight_extra = ""
            try:
                ins = get_domain_insight(al.code)
                if ins.get("etude_id"):
                    insight_extra = f" *(étude `{ins['etude_id']}`)*"
            except KeyError:
                pass
            st.markdown(f"- {icon} **{al.label or al.code}**{insight_extra} : {al.message}")


def _render_ticket_simulator_section(report: RaceReport) -> None:
    st.divider()
    st.subheader("Simulateur de ticket perso")
    race_key = report.race_meta.race_id

    bet_type = st.selectbox(
        "Type de pari en ligne",
        options=ALL_SIM_BET_TYPES,
        format_func=lambda bt: BET_LABELS.get(bt, bt),
        key=f"sim_bt_{race_key}",
    )

    flexi_opts = list(FLEXI_OPTIONS[bet_type])
    flexi = st.selectbox(
        "Flexi",
        options=flexi_opts,
        format_func=lambda f: f"{int(round(f * 100))} %",
        key=f"sim_flexi_{race_key}_{bet_type}",
    )

    runner_nums = [r.num_pmu for r in report.runners]
    runner_labels = {r.num_pmu: f"N°{r.num_pmu} — {r.nom}" for r in report.runners}

    default_bases = runner_nums[:1] if bet_type in ("E_SIMPLE_GAGNANT", "E_SIMPLE_PLACE") else (
        runner_nums[:2] if bet_type in ("E_COUPLE_GAGNANT", "E_COUPLE_PLACE", "E_DEUX_SUR_QUATRE") else runner_nums[:2]
    )
    default_assoc = (
        runner_nums[2:6]
        if bet_type in ("E_QUINTE_PLUS", "SUPER_PICK_5") and len(runner_nums) >= 6
        else []
    )

    bases = st.multiselect(
        "Bases",
        options=runner_nums,
        default=default_bases,
        format_func=lambda n: runner_labels[n],
        key=f"sim_bases_{race_key}_{bet_type}",
    )

    remaining_opts = [n for n in runner_nums if n not in bases]
    valid_default_assoc = [n for n in default_assoc if n in remaining_opts]
    associes = st.multiselect(
        "Associés (champ réduit / combiné)",
        options=remaining_opts,
        default=valid_default_assoc,
        format_func=lambda n: runner_labels[n],
        key=f"sim_assoc_{race_key}_{bet_type}",
    )

    if not bases and not associes:
        st.info("Sélectionnez au moins un cheval pour simuler un ticket.")
        return

    stern_lambda, payout_est = load_race_sim_params(
        report.race_meta.discipline,
        mode=report.race_meta.mode,
        artifacts_dir=DEFAULT_ARTIFACTS_DIR,
    )

    try:
        sim = simulate_ticket(
            report,
            bet_type=bet_type,
            bases=list(bases),
            associes=list(associes),
            flexi=float(flexi),
            stern_lambda=stern_lambda,
            payout_estimator=payout_est,
        )
    except ValueError as exc:
        st.info(f"Sélection incomplète : {exc}")
        return

    if not sim.eligible:
        st.warning(sim.notes or "Ticket non éligible sur cette course.")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Coût du ticket", f"{sim.ticket_cost:.2f} €", f"{sim.n_combos} comb.")
    m2.metric("Proba de succès", f"{sim.p_hit * 100:.1f} %")
    m3.metric("Rapport estimé si gagnant", f"{sim.estimated_win_payout:.2f} €")
    m4.metric("Retour moyen (EV)", f"{sim.expected_payout:.2f} €")
    m5.metric("ROI attendu", f"{sim.expected_roi * 100:+.1f} %")

    if sim.notes and sim.eligible:
        st.caption(sim.notes)

    if sim.bet_type == "E_QUINTE_PLUS" and sim.p_hit_breakdown:
        st.markdown("**Décomposition Quinté+ (rangs mutuellement exclusifs)**")
        bd_rows = [
            {"Rang": "Ordre", "Probabilité (%)": round(sim.p_hit_breakdown.get("ordre", 0.0) * 100, 2)},
            {"Rang": "Désordre", "Probabilité (%)": round(sim.p_hit_breakdown.get("desordre", 0.0) * 100, 2)},
            {"Rang": "Bonus 4sur5", "Probabilité (%)": round(sim.p_hit_breakdown.get("bonus_4sur5", 0.0) * 100, 2)},
            {"Rang": "Bonus 3", "Probabilité (%)": round(sim.p_hit_breakdown.get("bonus_3", 0.0) * 100, 2)},
            {"Rang": "Total (au moins un gain)", "Probabilité (%)": round(sim.p_hit * 100, 2)},
        ]
        st.dataframe(pd.DataFrame(bd_rows), hide_index=True, width="stretch")


def _render_tab_analyse() -> None:
    model_status = get_model_status(DEFAULT_ARTIFACTS_DIR)
    missing_discs = [d for d, ok in model_status.items() if not ok]
    if missing_discs:
        st.warning(
            f"Modèles entraînés absents pour : **{', '.join(missing_discs)}**. "
            "Exécutez d'abord l'ingestion puis l'entraînement :\n"
            "```bash\n"
            ".venv/bin/python -m core.ingestion.store --start 2025-05-01 --end 2026-11-30\n"
            ".venv/bin/python scripts/train_and_backtest.py\n"
            "```"
        )

    col_d, col_r, col_c = st.columns([1.1, 1.4, 2.0])
    with col_d:
        selected_date = st.date_input("Date du programme", value=date.today())
    date_iso = selected_date.isoformat()

    try:
        races = list_races(date_iso, disciplines=DISCIPLINES)
    except Exception as exc:
        st.error(f"Impossible de charger le programme PMU.fr pour le {date_iso} : {exc}")
        return

    if not races:
        st.info(f"Aucune course française Attelé / Plat trouvée pour le {date_iso}.")
        return

    reunions_map: dict[int, str] = {}
    for r in races:
        r_num = int(r["reunion"])
        if r_num not in reunions_map:
            reunions_map[r_num] = f"R{r_num} — {r.get('hippodrome') or 'INCONNU'}"

    reunion_nums = sorted(reunions_map.keys())
    with col_r:
        selected_reunion = st.selectbox(
            "Réunion (FRA)",
            options=reunion_nums,
            format_func=lambda n: reunions_map[n],
        )

    reunion_races = [r for r in races if int(r["reunion"]) == int(selected_reunion)]

    def _course_label(r: dict[str, Any]) -> str:
        tags: list[str] = []
        if r.get("is_quinte"):
            tags.append("Quinté+")
        if r.get("is_pick5"):
            tags.append("Pick 5")
        tag_str = f" [{' · '.join(tags)}]" if tags else ""
        dist = r.get("distance") or "?"
        nb = r.get("nb_partants_declares") or "?"
        return f"C{r['course']} — {r['discipline']} ({dist} m, {nb} part.){tag_str}"

    with col_c:
        selected_race = st.selectbox(
            "Course (Attelé / Plat)",
            options=reunion_races,
            format_func=_course_label,
        )

    ctl_b, ctl_m, ctl_btn = st.columns([1.1, 1.8, 1.3])
    with ctl_b:
        budget_eur = float(
            st.number_input(
                "Budget / course (€)",
                min_value=1.0,
                max_value=500.0,
                value=float(DEFAULT_BUDGET_EUR),
                step=1.0,
            )
        )
    with ctl_m:
        mode_choice = st.radio(
            "Mode d'analyse",
            options=["PREPARATION", "PRE_DEPART"],
            format_func=lambda m: "Préparation (sportif pur)" if m == "PREPARATION" else "Pré-départ (live + cotes)",
            horizontal=True,
        )
    with ctl_btn:
        st.write("")
        refresh_clicked = st.button("🔄 Rafraîchir cotes en direct", width="stretch")

    disc = str(selected_race["discipline"]).upper()
    if not model_status.get(disc, False):
        st.info(
            f"Le modèle **{disc}** n'est pas encore généré dans `{DEFAULT_ARTIFACTS_DIR / disc.lower()}`. "
            "Lancez `python scripts/train_and_backtest.py` pour activer l'analyse."
        )
        return

    cache_key = (
        date_iso,
        int(selected_race["reunion"]),
        int(selected_race["course"]),
        mode_choice,
        round(budget_eur, 2),
    )

    should_run = refresh_clicked or (st.session_state.get("last_report_key") != cache_key)
    if should_run:
        with st.spinner("Analyse de la course en cours..."):
            try:
                report = analyze_race(
                    date_iso=date_iso,
                    reunion=int(selected_race["reunion"]),
                    course=int(selected_race["course"]),
                    mode=mode_choice,
                    budget_eur=budget_eur,
                    refresh_live=bool(refresh_clicked),
                    artifacts_dir=DEFAULT_ARTIFACTS_DIR,
                )
            except FileNotFoundError as exc:
                st.warning(str(exc))
                return
            except Exception as exc:
                st.error(f"Erreur lors de l'analyse de la course : {exc}")
                return
        st.session_state["last_report"] = report
        st.session_state["last_report_key"] = cache_key
        if refresh_clicked:
            st.toast("Cotes live rafraîchies et snapshot T-10 min enregistré.")

    report = st.session_state.get("last_report")
    if report is None:
        return

    _render_recommendation_and_ai_section(
        report,
        cache_key=cache_key,
        force_ai_refresh=bool(refresh_clicked),
    )
    _render_runner_detail_section(report)
    _render_ticket_simulator_section(report)
    _render_runners_table(report)
    _render_decision_trace(report)


def _render_tab_backtest() -> None:
    payload = load_backtest_report(DEFAULT_BACKTEST_REPORT_PATH)
    if payload is None:
        st.info(
            f"Le rapport de backtest aveugle `{DEFAULT_BACKTEST_REPORT_PATH}` n'est pas encore généré.\n\n"
            "Lancez le pipeline complet :\n"
            "```bash\n"
            ".venv/bin/python scripts/train_and_backtest.py\n"
            "```"
        )
        return

    disciplines_data: dict[str, Any] = payload.get("disciplines") or {}
    overall_data: dict[str, Any] = payload.get("overall") or {}

    scope_options: list[str] = [d for d in DISCIPLINES if d in disciplines_data]
    if overall_data:
        scope_options.append("GLOBAL")
    if not scope_options:
        st.warning("Aucune donnée de backtest trouvée dans le rapport JSON.")
        return

    sel_c1, sel_c2 = st.columns(2)
    with sel_c1:
        scope = st.selectbox(
            "Périmètre / Discipline",
            options=scope_options,
            format_func=lambda s: "Global (Attelé + Plat)" if s == "GLOBAL" else s,
        )
    with sel_c2:
        mode = st.radio(
            "Mode évalué",
            options=["PREPARATION", "PRE_DEPART"],
            format_func=lambda m: "Préparation" if m == "PREPARATION" else "Pré-départ",
            horizontal=True,
            key="bt_mode_radio",
        )

    if scope == "GLOBAL":
        summary = overall_data.get(mode) or {}
        signal_slippage: dict[str, Any] = {}
    else:
        disc_block = disciplines_data.get(scope) or {}
        summary = disc_block.get(mode) or {}
        signal_slippage = (
            disc_block.get("predepart_signal_slippage") or {}
            if mode == "PRE_DEPART"
            else {}
        )

    if not summary:
        st.warning(f"Résumé indisponible pour {scope} / {mode}.")
        return

    st.caption(
        f"Période aveugle `{summary.get('period_name', 'T3')}` : "
        f"**{summary.get('start_date', '')} → {summary.get('end_date', '')}** | "
        f"Budget par course : **{payload.get('budget_eur', DEFAULT_BUDGET_EUR):.0f} €**"
    )

    # Row 1 KPIs: Financial & Selectivity
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("ROI net", f"{float(summary.get('net_roi', 0.0)) * 100:+.1f} %")
    k2.metric("Mises totales", f"{float(summary.get('total_staked_eur', 0.0)):.1f} €")
    k3.metric("Retours bruts", f"{float(summary.get('total_returned_eur', 0.0)):.1f} €")
    k4.metric(
        "Couverture",
        f"{float(summary.get('coverage_rate', 0.0)) * 100:.1f} %",
        f"{int(summary.get('n_races_bet', 0))} / {int(summary.get('n_races', 0))} courses",
    )
    k5.metric("Drawdown max", f"{float(summary.get('max_drawdown_eur', 0.0)):.1f} €")

    # Row 2 KPIs: Calibration vs Market & Naive Favorite Baseline
    b1, b2, b3, b4 = st.columns(4)
    ll = float(summary.get("log_loss", 0.0))
    mkt_ll = summary.get("market_baseline_log_loss")
    b1.metric(
        "Log-loss (modèle)",
        f"{ll:.4f}",
        f"{ll - float(mkt_ll):+.4f} vs marché" if mkt_ll is not None else None,
        delta_color="inverse",
    )
    br = float(summary.get("brier_score", 0.0))
    mkt_br = summary.get("market_baseline_brier_score")
    b2.metric(
        "Brier score",
        f"{br:.4f}",
        f"{br - float(mkt_br):+.4f} vs marché" if mkt_br is not None else None,
        delta_color="inverse",
    )
    fav_roi = summary.get("naive_favorite_roi")
    b3.metric(
        "Favori naïf (ROI)",
        f"{float(fav_roi) * 100:+.1f} %" if fav_roi is not None else "—",
    )
    fav_hr = summary.get("naive_favorite_hit_rate")
    b4.metric(
        "Favori naïf (réussite)",
        f"{float(fav_hr) * 100:.1f} %" if fav_hr is not None else "—",
    )

    # Stress-test slippage table (0%, -5%, -10%)
    st.subheader("Stress-tests de slippage (0 %, -5 %, -10 %)")
    slip_map: dict[str, Any] = summary.get("slippage_stress_tests") or {}
    if slip_map:
        slip_rows = []
        for _, row in sorted(slip_map.items(), key=lambda kv: float(kv[1].get("slippage_pct", 0.0))):
            pct = int(round(float(row.get("slippage_pct", 0.0)) * 100))
            slip_rows.append(
                {
                    "Scénario": "Nominal (0 %)" if pct == 0 else f"Slippage -{pct} %",
                    "Mises (€)": round(float(row.get("total_staked_eur", 0.0)), 2),
                    "Retours (€)": round(float(row.get("total_returned_eur", 0.0)), 2),
                    "ROI net (%)": round(float(row.get("net_roi", 0.0)) * 100.0, 2),
                    "Drawdown max (€)": round(float(row.get("max_drawdown_eur", 0.0)), 2),
                }
            )
        st.dataframe(pd.DataFrame(slip_rows), hide_index=True, width="stretch")

    if signal_slippage:
        st.markdown("**Stress-test dégradation signal Pré-départ (cotes & drift atténués)**")
        sig_rows = []
        for _, row in sorted(
            signal_slippage.items(), key=lambda kv: float(kv[1].get("slippage_pct", 0.0))
        ):
            pct = int(round(float(row.get("slippage_pct", 0.0)) * 100))
            sig_rows.append(
                {
                    "Scénario signal": f"Atténuation -{pct} %",
                    "Couverture (%)": round(float(row.get("coverage_rate", 0.0)) * 100.0, 1),
                    "Mises (€)": round(float(row.get("total_staked_eur", 0.0)), 2),
                    "Retours (€)": round(float(row.get("total_returned_eur", 0.0)), 2),
                    "ROI net (%)": round(float(row.get("net_roi", 0.0)) * 100.0, 2),
                    "Log-loss": round(float(row.get("log_loss", 0.0)), 4),
                }
            )
        st.dataframe(pd.DataFrame(sig_rows), hide_index=True, width="stretch")

    # Calibration curve (10 deciles) & Per-bet-type vs Guardrails
    ch_col, bt_col = st.columns([1.0, 1.3])
    with ch_col:
        st.subheader("Courbe de calibration (10 déciles)")
        cal_bins = summary.get("calibration_bins") or []
        if cal_bins:
            cal_df = pd.DataFrame(cal_bins)
            max_val = max(
                0.05,
                float(cal_df["pred_mean"].max()),
                float(cal_df["actual_rate"].max()),
            )
            diag_df = pd.DataFrame({"x": [0.0, max_val], "y": [0.0, max_val]})
            diag = (
                alt.Chart(diag_df)
                .mark_line(strokeDash=[4, 4], color="gray")
                .encode(x="x:Q", y="y:Q")
            )
            curve = (
                alt.Chart(cal_df)
                .mark_line(point=True)
                .encode(
                    x=alt.X("pred_mean:Q", title="Probabilité moyenne prédite"),
                    y=alt.Y("actual_rate:Q", title="Fréquence observée de victoire"),
                    tooltip=["pred_mean", "actual_rate", "n"],
                )
            )
            st.altair_chart(diag + curve, width="stretch")
        else:
            st.caption("Aucun décile de calibration disponible.")

    with bt_col:
        st.subheader("Performance par type de pari vs garde-fous")
        per_bt: dict[str, Any] = summary.get("per_bet_type") or {}
        if per_bt:
            bt_rows = []
            for bt_code, stats in sorted(per_bt.items()):
                hr = float(stats.get("hit_rate", 0.0))
                guard = float(
                    stats.get("guardrail", HIT_RATE_GUARDRAILS.get(bt_code, 0.0))
                )
                meets = bool(stats.get("meets_guardrail", hr >= guard))
                bt_rows.append(
                    {
                        "Type de pari": BET_LABELS.get(bt_code, bt_code),
                        "Nb paris": int(stats.get("n_bets", 0)),
                        "Gagnants": int(stats.get("n_hits", 0)),
                        "Taux réussite (%)": round(hr * 100.0, 1),
                        "Garde-fou (%)": round(guard * 100.0, 1),
                        "Conforme": "✅" if meets else "❌",
                        "Mises (€)": round(float(stats.get("staked_eur", 0.0)), 2),
                        "Retours (€)": round(float(stats.get("returned_eur", 0.0)), 2),
                        "ROI (%)": round(float(stats.get("roi", 0.0)) * 100.0, 1),
                    }
                )
            st.dataframe(pd.DataFrame(bt_rows), hide_index=True, width="stretch")
        else:
            st.caption("Aucun pari engagé sur cette période.")


def main() -> None:
    st.set_page_config(
        page_title="PMU.fr — Moteur d'Aide à la Décision",
        page_icon="🏇",
        layout="wide",
    )
    st.title("🏇 PMU.fr — Moteur d'Aide à la Décision (Attelé & Plat)")

    tab_analyse, tab_backtest = st.tabs(
        ["🔍 Analyse de Course", "📊 Backtest Novembre 2026"]
    )
    with tab_analyse:
        _render_tab_analyse()
    with tab_backtest:
        _render_tab_backtest()


if __name__ == "__main__":
    main()
