# PMU.fr — Lot 2 V1.3 : Onglet « Synthèse du jour » (Préparation matin & Briefing IA global)

**Date :** 2026-12-03  
**Statut :** Approuvé par l'utilisateur  
**Portée :** `core/schemas.py`, `core/tools.py`, `core/llm/race_analyst.py`, `app/streamlit_app.py`.

---

## 1. Intention & périmètre
Fournir un **1er onglet « Synthèse du jour »** (avant *Analyse de course* et *Backtest Novembre 2026*) conçu comme un tableau de bord de préparation matinale avant d'approfondir course par course :
- **Courses du jour uniquement** (`date.today()`, aucun sélecteur de date).
- **Mode `PREPARATION` exclusivement** : probabilités sportives pures `p_fondamentale` (zéro cote live, zéro cote dans Stage 1/Stage 2) ; `cote_matin` sert uniquement à calculer le ROI attendu et les tickets. Si une course tôt le matin n'a pas encore de `cote_matin`, elle apparaît dans un encart séparé *« En attente de cotes matin »* avec son indice de lisibilité et son Top 3 sportif.
- **Ordre d'affichage dans l'onglet** :
  1. Contrôles compacts : Budget (€) + bouton **« 🔍 Scanner les courses du jour »** (scan au clic, barre de progression, cache de session).
  2. Compteurs de synthèse (courses scannées, 🟢 Opportunités, 🟡 Tickets plaisir, 🔴 À éviter, 🎯 Événements Q+/SP5).
  3. **🤖 Synthèse IA globale de la journée** (`gemini-4-argon`, ton conversationnel, 1 seul appel stateless `store=False`, garde-fous stricts bornés au programme du jour).
  4. **🟢 Opportunités du jour (ROI positif)**, triées par ROI attendu décroissant.
  5. **🟡 Tickets plaisir du jour**, triés par lisibilité puis ROI attendu.
  6. **🎯 Événements du jour (Quinté+ & Super Pick 5)** — toujours affichés même si la course est 🔴 *À éviter*.
  7. **⏳ En attente de cotes matin** (si applicable) : lisibilité + Top 3 sportif.
  8. Raccourci **« Pré-sélectionner pour deep-dive »** qui pré-remplit la Réunion et la Course dans l'onglet *Analyse de course*.

## 2. Approche retenue
Une seule architecture convient : une fonction pure `scan_day_races(...)` dans `core/tools.py` qui mutualise le chargement unique de `participants.parquet` et des artefacts `ATTELE`/`PLAT`, saute `TreeSHAP` et simule à `5 000` tirages Monte-Carlo (avec isolation des erreurs par course), couplée à `generate_daily_briefing(...)` dans `core/llm/race_analyst.py` (1 appel `gemini-4-argon` sur l'ensemble du programme scanné). Appeler `analyze_race` ou le LLM par course serait 5–10× trop lent.
