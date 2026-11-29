# Document de Conception — Application d'Aide à la Décision PMU (Trot Attelé & Plat)

- **Date :** 2026-11-29
- **Statut :** Validé (2026-11-29)
- **Utilisateur cible V1 :** Usage personnel quotidien (interface locale Streamlit)
- **Masse cible :** **PMU.fr / PMU Play en ligne (`e-paris`)** uniquement (`online.turfinfo.api.pmu.fr`)
- **Périmètre V1 :** Courses PMU France — **Trot Attelé** (`ATTELE`) et **Plat** (`PLAT`) uniquement (réunions type Vincennes, Chantilly, Deauville, etc.)
- **Base de départ :** Repartir de zéro sur une architecture propre (le prototype existant dans `Untitled.ipynb` n'est pas repris ; la base d'insights `turfin-data-etudes-insights.json` et la documentation `doc API pmu` servent de références métier et techniques).

---

## 1. Intention et Pourquoi

L'objectif est de concevoir une application data d'aide à la décision pour estimer les **probabilités réelles d'arrivée** de chaque partant d'une course PMU, **sans se limiter à la cote brute ni aux pronostics de la presse**, en évaluant chaque cheval face à sa concurrence directe du jour.

L'outil répond à deux constats métier :
1. **La cote PMU reflète la popularité des mises**, mais peut mal évaluer l'opposition réelle du jour ou sous-réagir à certains signaux négatifs (ex. trotteur referré après un déferrage des 4 pieds, avis négatif de l'entraîneur).
2. **Le marché pré-départ reste néanmoins plus pertinent que la presse**, en particulier à travers les mouvements de cote entre le matin et le départ.

L'application est conçue comme un **repère quantitatif objectif quotidien** pour améliorer les estimations personnelles de l'utilisateur — notamment sur les courses où il observe les *heats* pour apporter son propre filtre subjectif (qui reste volontairement hors du modèle). Elle ne cherche pas le challenger à tout prix : elle recommande aussi bien un **favori solide** qu'un **challenger sous-coté**, choisit **le type de pari le plus indiqué** selon la configuration de la course, et recommande de **passer son tour** lorsqu'aucune valeur positive n'existe.

L'application fonctionne en **deux temps** :
- **Mode Préparation** (matin / avant les heats) : estimation sportive indépendante du marché + lecture des cotes de référence du matin.
- **Mode Pré-départ** (5 à 15 minutes avant le départ) : rafraîchissement des cotes en direct sur la masse en ligne PMU.fr, intégration de la dynamique de marché (matin → pré-départ) et recommandation finale du pari.

---

## 2. Objectifs, Hors-Périmètre et Anti-Objectifs

### 2.1 Objectifs V1 et critères de succès

1. **Probabilités calibrées par course** : pour chaque course en Attelé ou en Plat, produire des probabilités de victoire cohérentes qui somment exactement à 100 % et reflètent la concurrence du peloton, puis en dériver les probabilités Placé / Couplé / 2sur4 / Quinté+ / Super Pick 5.
2. **Double lecture transparente** : afficher côte à côte la probabilité sportive pure (`proba_fondamentale`, zéro cote), la probabilité ajustée pré-départ (`proba_predepart`) et la probabilité implicite du marché (`proba_marche`), avec les facteurs explicatifs cheval par cheval.
3. **Validation rigoureuse à l'aveugle sur novembre 2026** : entraîner le moteur sur l'historique antérieur à novembre, puis l'évaluer à l'aveugle sur toutes les courses de novembre 2026 (sans fuite de résultats ni de données post-départ).
4. **Critères de réussite (hiérarchisés)** :
   - **Critère principal — Rentabilité & Calibration :**
     - **ROI net simulé > 0 %** sur les vrais rapports définitifs en ligne PMU.fr de novembre 2026, calculé à **budget homogène par course jouée** (10 € par défaut) et en autorisant la décision **Passer son tour**.
     - **Calibration probabiliste** (Log-loss et Brier score) rigoureusement mesurée et comparée à deux références : le marché PMU seul et le favori naïf.
   - **Critères secondaires — Garde-fous de taux de réussite** *(appliqués en moyenne de stratégie calibrée sur la validation `T2` — choix technique documenté §5.4 — sur les paris recommandés uniquement)* :
     - e-Simple placé : ≥ 50 %
     - e-Simple gagnant : ≥ 33 %
     - e-Couplé placé : ≥ 33 %
     - e-Couplé gagnant : ≥ 20 %
     - e-2sur4 : ≥ 33 %
     - e-Quinté+ *(Ordre, Désordre, Bonus 4sur5 et Bonus 3 comptés comme réussites)* / Super Pick 5 en champ réduit : ≥ 15 %
   - **Activité quotidienne maîtrisée** : sélectivité cible d'environ **20 à 35 % des courses** conseillées (compagnon quotidien sur des réunions comme Vincennes, Chantilly, Deauville), et **désactivation automatique** de tout type de pari incapable de dégager un ROI > 0 % sur `T2`.
5. **Terrain pavé pour une future couche agentique / LLM (Option 1)** : découpler totalement le moteur de Streamlit via un contrat JSON structuré (`RaceReport`) et des fonctions-outils atomiques, sans appeler de LLM en V1.

### 2.2 Hors-périmètre V1 (Non-Goals)

- Disciplines autres que Trot Attelé et Plat (pas de Trot Monté, Steeple, Haies) et courses étrangères hors programme France.
- Masse physique Point de Vente (`offline.turfinfo.api.pmu.fr`) et paris hors liste (ex. pas de Super 4).
- Prise de pari automatisée ou connexion à un compte PMU Play.
- Intégration d'appels LLM ou d'un agent conversationnel actif en V1 (prévu en V2 sur le socle V1).
- Modélisation des observations visuelles subjectives (heats, rond de présentation).
- Fonctions multi-utilisateurs (authentification, base cloud, facturation, déploiement public).

### 2.3 Anti-objectifs (cas d'échec même si l'app fonctionne techniquement)

- **Fuite temporelle (*data leakage*)** : utiliser des données connues après le départ (cote finale en mode Préparation, gains carrière incluant la course du jour, normalisation sur le mois de test, ou réglage des règles sur novembre).
- **Modèle perroquet de la cote** : si la probabilité sportive intègre la cote brute, l'outil perd toute indépendance face au marché.
- **Sur-jeu ou sous-jeu extrême** : forcer un pari sur chaque course (EV négative) ou à l'inverse tomber sur un filtre extrême qui ne joue que 2 % des courses sans signification statistique.
- **Modèle unique indifférencié** : mélanger Attelé et Plat dans un même modèle au lieu de respecter leurs logiques métier propres.
- **Logique métier piégée dans Streamlit** : empêcherait le backtest reproductible et le futur branchement d'un agent LLM.

---

## 3. Contraintes et Données Sources

### 3.1 Source officielle PMU en ligne (`online`)
Toutes les données (historiques et temps réel) proviennent exclusivement de la masse en ligne **PMU.fr / PMU Play** : `https://online.turfinfo.api.pmu.fr/rest/client/61/` :
- Programme journalier : `/programme/{ddmmyyyy}`
- Détail d'une course : `/programme/{ddmmyyyy}/R{r}/C{c}`
- Partants et cotes en ligne : `/programme/{ddmmyyyy}/R{r}/C{c}/participants`
- Historique détaillé des performances : `/programme/{ddmmyyyy}/R{r}/C{c}/performances-detaillees/pretty`
- Rapports définitifs en ligne (e-Simple, e-Couplé, e-2sur4, e-Quinté+ avec Ordre/Désordre/Bonus 4sur5/Bonus 3, Super Pick 5) : `/programme/{ddmmyyyy}/R{r}/C{c}/rapports-definitifs`

**Mises de base en ligne PMU.fr utilisées dans le moteur :**
- `e-Simple` (Gagnant / Placé) : 1 €
- `e-Couplé` (Gagnant / Placé) : 1 €
- `e-2sur4` : 3 €
- `e-Quinté+` : 2 € (Flexi 50 % = 1 €, Flexi 25 % = 0,50 €)
- `Super Pick 5` (`e-Pick 5`) : 1 € (Flexi 50 % = 0,50 €, Flexi 25 % = 0,25 €, Flexi 10 % = 0,10 €)

### 3.2 Intégrité temporelle ("point-in-time") et limite connue sur les cotes historiques
- Seules les courses françaises (`pays.code == "FRA"`) en `ATTELE` et `PLAT` avec statut terminé (`FIN_COURSE`) entrent dans le jeu historique.
- Les non-partants (`statut != "PARTANT"`) sont exclus avant tout calcul de rang ou de z-score intra-course.
- Toutes les statistiques historiques glissantes (taux de réussite driver/jockey/entraîneur, transitions de ferrure/œillères par rapport à la course précédente) sont calculées **strictement sur les courses antérieures** (`date < date_course`) ou depuis `performances-detaillees`.
- Collecte respectueuse des serveurs PMU : mise en cache locale systématique (une journée collectée n'est jamais retéléchargée), pauses aléatoires et reprise sur erreur.
- **Gestion rigoureuse du proxy pré-départ *(décision du concepteur)* :** l'API historique PMU n'expose que `dernierRapportReference` (matin) et `dernierRapportDirect` (cote de départ définitive), et pas de snapshots historiques à T-10 min. Par conséquent :
  1. Le backtest du **Mode Préparation** (`dernierRapportReference`) est **100 % exempt de biais temporel**.
  2. Le backtest historique du **Mode Pré-départ** utilise `dernierRapportDirect` comme proxy **explicitement identifié comme tel**, accompagné d'un **stress-test de slippage** (pénalisation simulée des cotes de -5 % et -10 % et amortissement du signal de variation tardive) pour vérifier que la rentabilité ne repose pas sur les 3 dernières minutes avant le départ.
  3. Dès les utilisations réelles de l'app en live, chaque rafraîchissement pré-départ enregistre automatiquement un snapshot local horodaté (`T-10 min`), afin de constituer au fil du temps un vrai jeu pré-départ sans aucun proxy.

### 3.3 Base métier de référence
Le fichier [turfin-data-etudes-insights.json](file:///Users/yvan/webdev/PMU%20data/turfin-data-etudes-insights.json) (543 648 partants analysés) guide deux aspects du design :
1. **L'ingénierie des variables** : priorité aux *changements* d'une course à l'autre (déferrage 1re fois, remise des fers après D4), aux signaux négatifs sous-évalués par le marché (avis négatif entraîneur, hausse de cote ≥ 30 %), et aux interactions contextuelles (corde × taille de peloton au plat).
2. **Les alertes métier explicites** affichées dans le `RaceReport` (et consultables par un futur agent LLM).

---

## 4. Approches Étudiées et Choix Retenu

### Approches comparées
| Approche | Principe | Forces | Limites |
| :--- | :--- | :--- | :--- |
| **A — Benter classique** | Modèle statistique pur (logit conditionnel par course) | Probabilités nativement calibrées, transparence totale | Capture mal les interactions non-linéaires (ex. D4 1re fois × niveau, corde × peloton) sauf codage manuel exhaustif |
| **B — LightGBM direct** | Gradient Boosting par discipline + softmax calibré | Capte automatiquement les interactions, explicabilité SHAP | Articulation maladroite entre mode Préparation et mode Pré-départ (duplication de modèles ou mixage manuel) |
| **C — Benter moderne en 2 étages *(Retenue)*** | Étage 1 LightGBM sportif pur (sans cote) → Étage 2 Logit conditionnel par course (+ mouvement de cote en Pré-départ) + simulation multi-paris | Combine capture des interactions, calibration mathématique par course, gestion propre des 2 temps et explicabilité complète | Exige un découpage temporel strict entre Étage 1 et Étage 2 pour éviter tout sur-apprentissage |

### Décisions validées par l'utilisateur
- **Moteur de calcul :** **Approche C** (2 étages), avec **deux pipelines discipline indépendants** (`ATTELE` et `PLAT`) partageant un socle commun d'ingestion, de calibration, de simulation et de backtest.
- **Masse & Paris :** **PMU Play en ligne** (`online`), incluant `e-Simple`, `e-Couplé`, `e-2sur4`, `e-Quinté+` (Flexi autorisé, Bonus 4sur5 et Bonus 3 comptés comme réussites) et `Super Pick 5` (Flexi autorisé).
- **Staking & Sélectivité :** Budget fixe homogène par course jouée (**10 € par défaut**, avec champs réduits Quinté+/Pick 5 typiquement entre 5 € et 10 €), 1 pari principal recommandé par course, activité cible quotidienne (~20–35 % des courses), désactivation automatique de tout type de pari à ROI négatif sur `T2`.
- **Couche LLM / Agentique :** **Option 1** — paver complètement le terrain en V1 (`RaceReport` JSON complet, explications SHAP, trace de décision des paris, fonctions-outils atomiques), sans appel LLM actif en V1.
- **Interface :** Application locale **Streamlit**.

---

## 5. Architecture Détaillée du Système V1

```text
API PMU en ligne (online.turfinfo.api.pmu.fr)
        │
        ▼
[1. Ingestion & Cache Local]  (FRA : ATTELE + PLAT, participants, perfs détaillées, rapports en ligne)
        │
        ▼
[2. Feature Engineering Point-in-Time]  (2 modules spécialisés : attele_features / plat_features)
        │
        ▼
[3. Moteur 2 Étages — Approche C]
   ├── Étage 1 : LightGBM Fondamental (zéro cote) ──► Score sportif + Contributions SHAP
   └── Étage 2 : Logit Conditionnel par course
         ├── Mode Préparation ──► proba_fondamentale (somme = 100 %)
         └── Mode Pré-départ  ──► proba_predepart (+ variation de cote matin→départ)
        │
        ▼
[4. Simulation Multi-Paris & Moteur de Décision]
   ├── Probas dérivées : Placé, Couplé G/P, 2sur4, Quinté+ (Ordre/Désordre/B4s5/B3), Super Pick 5
   ├── Comparaison marché en ligne (proba_marche, edge, EV nette à budget homogène) + Alertes Turfin
   └── Sélection du meilleur pari unique (ou "Passer son tour") + Trace complète des arbitrages
        │
        ▼
[5. Contrat RaceReport (JSON) & Couche Outils (core/tools.py)]
        ├──► Interface Streamlit V1 (Préparation, Pré-départ, Simulateur, Backtest Novembre)
        └──► Future Couche Agentique / LLM (V2)
```

---

### 5.1 Protocole Temporel et Backtest Aveugle sur Novembre 2026

Pour garantir **zéro fuite de données** entre Étage 1, Étage 2, calibration des règles de pari et test final :

1. **Fenêtre historique collectée *(décision du concepteur)*** : **18 mois** avant novembre 2026 (**1er mai 2025 → 31 octobre 2026**) + le mois de test (**1er novembre 2026 → 30 novembre 2026**), soit 19 mois au total afin de couvrir les saisonnalités complètes (meeting d'hiver de Vincennes et saison de plat printemps-automne).
2. **Découpage chronologique strict (par discipline)** :
   - **Bloc Train Étage 1 (`T1`)** : Mai 2025 → Avril 2026 (12 mois) — apprentissage des modèles LightGBM sportifs (`attele_s1`, `plat_s1`).
   - **Bloc Validation & Calibration (`T2`)** : Mai 2026 → Octobre 2026 (6 mois) — génération des prédictions *out-of-time* de l'Étage 1, puis apprentissage/calibration sur ces scores hors-échantillon de :
     - l'Étage 2 (Logit conditionnel Préparation & Pré-départ),
     - le paramètre d'ajustement Harville/Stern ($\lambda$) pour les places et combinaisons,
     - les modèles empiriques d'estimation des rapports en ligne (`e-Simple Placé`, `e-Couplé G/P`, `e-2sur4`, `e-Quinté+` Ordre/Désordre/Bonus 4sur5/Bonus 3, `Super Pick 5`),
     - les seuils de décision du moteur de paris (avec contrainte de couverture 20–35 % et désactivation automatique des types de paris à ROI ≤ 0 % sur `T2`).
   - **Bloc Test Aveugle (`T3`)** : **Novembre 2026** (1 mois) — **totalement gelé**. Le modèle reçoit uniquement les données pré-course, émet ses `RaceReport` en mode Préparation et en mode Pré-départ (plus stress-test de slippage), puis un évaluateur indépendant compare aux arrivées réelles et aux rapports définitifs en ligne de novembre.
   - *(Note production après validation : une fois le protocole validé sur novembre, les modèles destinés aux courses futures pourront être ré-entraînés sur une fenêtre glissante incluant novembre selon le même schéma chronologique.)*

---

### 5.2 Règles de Calcul des Variables (Feature Engineering par Discipline)

Toutes les variables numériques majeures sont exprimées en valeur brute **et** en position relative face aux concurrents de la même course (z-score et rang intra-course par `race_id`).

#### Socle commun (Attelé & Plat)
- **Forme récente (musique + performances détaillées)** : score pondéré par récence (5 dernières sorties), taux de podium récent, dernier classement, tendance (progression/régression), jours de repos depuis la dernière course (rentrée longue / enchaînement rapide).
- **Niveau & gains** : gains carrière par course, gains de l'année en cours, ratio allocation du jour vs allocation moyenne des 3 dernières courses (monte ou baisse de catégorie).
- **Humains (glissant strict `date < date_course` avec lissage bayésien)** : taux de victoire et de place du driver/jockey, de l'entraîneur, du couple driver/jockey × entraîneur, et réussite sur l'hippodrome.
- **Contexte course** : nombre de partants, distance, hippodrome, corde, allocation, éligibilité `e-Quinté+` et `Super Pick 5`.

#### Module spécialisé — Trot Attelé (`ATTELE`)
- **Ferrure & transitions** *(calculées vs course précédente dans `performances-detaillees`)* : `D4_1re_fois`, `D4_habitude`, `deferre_partiel`, `referre_apres_D4` *(alerte négative majeure)*, `referre_apres_partiel`, `ferre_habitude`.
- **Avis entraîneur** : encodé (`POSITIF`, `NEUTRE`, `NEGATIF`), avec mise en avant de l'alerte sur `NEGATIF`.
- **Handicap de distance** : `recul_metres` (`handicapDistance - distance`), mode de départ (autostart / volté), numéro derrière l'autostart le cas échéant.
- **Vitesse / chronos** : meilleure et dernière réduction kilométrique (issues de `performances-detaillees`), comparées aux adversaires du jour.
- **Régularité / allure** : taux de disqualification sur les 5 dernières sorties et en carrière.

#### Module spécialisé — Plat (`PLAT`)
- **Poids et valeur handicap** : poids porté (`handicapPoids`), écart au poids moyen de la course, valeur officielle si exposée par l'API, indicateur de décharge (apprenti/femme jockey) et évolution de poids par rapport à la dernière sortie.
- **Place à la corde contextualisée** : numéro de corde brut, corde relative (`placeCorde / nb_partants`), et interactions avec la taille du peloton (petit ≤ 10, moyen 11–14, grand ≥ 15) et la distance (sprint / mile / fond).
- **Surface, terrain et distance** : type de piste (gazon / PSF), état du terrain (pénétromètre / libellé), et historique de réussite du cheval sur distance et surface proches (extrait de `performances-detaillees`).
- **Équipement** : port d'œillères (sans, classiques, australiennes) et transition (1re fois, conservées, retirées).

#### Variables marché *(strictement exclues de l'Étage 1)*
- `cote_matin` (rapport de référence en ligne), `cote_live` (rapport direct pré-départ en ligne).
- `proba_marche_matin` et `proba_marche_live` : `1 / cote` normalisé par course (`somme = 100 %`) pour retirer le prélèvement PMU.
- `variation_cote = (cote_live - cote_matin) / cote_matin` et `log_ratio_cote = log(cote_live / cote_matin)`.

---

### 5.3 Moteur de Probabilités en 2 Étages (Approche C)

1. **Étage 1 — Force sportive fondamentale (`LightGBM`)** :
   - Deux modèles indépendants : `attele_s1` et `plat_s1`, entraînés sur `T1` sans aucune variable de cote.
   - Sortie par cheval $i$ : un score brut de force sportive $s_i$ + les contributions exactes **TreeSHAP** de chaque variable (regroupées par thèmes métier lisibles pour l'affichage et le futur LLM).
2. **Étage 2 — Logit conditionnel par course (calibration intra-course)** :
   - Entraîné sur les scores *out-of-time* de `T2`, pour garantir $\sum_{i \in r} P_i = 1$ sur chaque course $r$ :
     - **Mode Préparation :**
       $$P_i^{\text{fond}} = \frac{\exp(\beta_1 s_i)}{\sum_{j \in r} \exp(\beta_1 s_j)}$$
     - **Mode Pré-départ :**
       $$P_i^{\text{pre}} = \frac{\exp(\gamma_1 s_i + \gamma_2 \log(\text{cote}_{i,\text{live}} / \text{cote}_{i,\text{matin}}) + \gamma_3 \log P_{i,\text{marche}})}{\sum_{j \in r} \exp(\dots)}$$
       *(Validation sur `T2` : comparer la variante avec et sans $\gamma_3 \log P_{i,\text{marche}}$, et ne retenir que la version qui maximise calibration + ROI net sur `T2`, tout en affichant toujours `P_fond` séparément.)*
3. **Probabilités multi-places et exotiques (Plackett-Luce / Harville ajusté)** :
   - À partir des probabilités de victoire calibrées $\{P_i\}$ (avec exposant de Stern $\lambda \in [0.7, 1.0]$ calibré sur `T2`), une simulation Monte-Carlo vectorisée (ex. 20 000 tirages par course, < 30 ms) calcule exactement :
     - $P(\text{Placé / Top 3})$ (ou Top 2 si ≤ 7 partants selon règle PMU),
     - $P(\text{Top 2})$, $P(\text{Top 4})$, $P(\text{Top 5})$,
     - les probabilités exactes de chaque ticket **e-Couplé G/P**, **e-2sur4**, **Super Pick 5** (5 dans le désordre) et **e-Quinté+** décomposé en **$P(\text{Ordre})$, $P(\text{Désordre})$, $P(\text{Bonus 4sur5})$ et $P(\text{Bonus 3})$** afin de calculer fidèlement l'EV cumulée et la probabilité globale de réussite.

---

### 5.4 Moteur de Recommandation de Pari, Staking et Arbitrage

#### Profil de lisibilité et politique de mise
- Pour chaque course, le moteur calcule la concentration des chances : $P_{(1)}$, écart $P_{(1)} - P_{(2)}$, masse cumulée Top 3 / Top 4 et entropie normalisée du peloton.
- **Politique de mise (Option A validée)** : **budget homogène par course jouée** (**10 € par défaut**, paramétrable dans Streamlit).
  - Sur les paris à mise de base faible (`e-Simple`, `e-Couplé`, `e-2sur4`), la mise conseillée et simulée est mise à l'échelle pour atteindre le budget cible (ex. 10 € en Simple, 9 € en 2sur4 combiné 3 chevaux).
  - Sur les champs réduits (`e-Quinté+`, `Super Pick 5`), le constructeur génère des tickets réalistes dans une enveloppe typique de **5 € à 10 €** en utilisant le **Flexi (50 % / 25 % / 10 %)** lorsque cela améliore le ratio coût / probabilité — par exemple :
    - `e-Quinté+` : 3 bases + 3 associés en mise pleine (**6 €**), ou 2 bases + 4–5 associés en **Flexi 50 %** (**5 € à 10 €**),
    - `Super Pick 5` : 2–3 bases + 4–6 associés en mise pleine ou **Flexi 50 % / 25 %** (**5 € à 10 €**).

#### Sémantique des garde-fous et désactivation sur `T2`
- **Garde-fous en moyenne de stratégie *(décision du concepteur)*** : les seuils de réussite (50 % SP, 33 % SG, 33 % CP, 20 % CG, 33 % 2sur4, 15 % Quinté+/Pick 5) sont calibrés sur `T2` comme **moyennes de stratégie par famille de pari** (et non comme un plancher rigide par cheval qui interdirait de jouer tout challenger à cote > 3/1 en Simple Gagnant). Un plancher minimal de probabilité par ticket évite toutefois les tickets loterie.
- **Sélectivité quotidienne & coupe-circuit ROI** : l'optimisation des seuils sur `T2` vise une activité quotidienne réaliste d'environ **20 à 35 % des courses**. Si, pour une discipline donnée, un type de pari ne parvient pas à atteindre **ROI > 0 %** sur `T2`, il est **désactivé automatiquement** (`status = DISABLED_ON_T2`) et la course passe en `Passer son tour` sauf si un autre type de pari qualifié est rentable.

#### Arbitrage entre candidats sur une même course
Quand plusieurs types de paris sont simultanément éligibles (+EV nette, garde-fous respectés, famille active sur `T2`), le moteur sélectionne **un seul pari principal** selon le **meilleur rendement ajusté du risque** *(critère de croissance type Kelly fractionné / ratio EV sur variance — décision du concepteur, calibré sur `T2`)*, afin d'éviter que les paris exotiques très volatils n'écrasent systématiquement un Simple ou un 2sur4 beaucoup plus sûr. Tous les autres candidats évalués restent visibles dans la trace `bet_candidates[]`.

| Type de pari (PMU.fr en ligne) | Profil de course visé | Construction candidate | Règle d'éligibilité |
| :--- | :--- | :--- | :--- |
| **e-Simple Gagnant** | Favori solide ou challenger à forte value | Meilleur cheval à EV positive (budget normalisé 10 €) | EV > marge `T2` + stratégie calibrée ≥ 33 % |
| **e-Simple Placé** | Cheval régulier sous-évalué en place | Meilleur cheval en EV placée (budget normalisé 10 €) | EV > marge `T2` + stratégie calibrée ≥ 50 % |
| **e-Couplé Gagnant / Placé** | 2 à 3 profils qui se détachent nettement | Base 2 chevaux ou combiné 3 chevaux (≤ 10 €) | EV > marge `T2` + stratégie ≥ 20 % CG / ≥ 33 % CP |
| **e-2sur4** | 2 à 4 profils solides concentrant la masse Top 4 | Base 2 chevaux (3 €) ou combiné 3 chevaux (9 €) | EV > marge `T2` + stratégie ≥ 33 % |
| **e-Quinté+ champ réduit** | Course Quinté+ avec noyau lisible | 3 bases + 3–4 associés ou 2 bases + 4–5 associés (mise pleine ou Flexi 50 %/25 %, cible 5–10 €) | EV cumulée (Ordre/Désordre/B4s5/B3) > marge `T2` + taux réussite (incluant B4s5 & B3) ≥ 15 % |
| **Super Pick 5 champ réduit** | Course Pick 5 avec noyau lisible | 2–3 bases + 4–6 associés (mise pleine ou Flexi 50 %/25 %, cible 5–10 €) | EV > marge `T2` + stratégie ≥ 15 % |
| **Passer son tour (`NO_BET`)** | Course illisible ou aucun ticket à EV positive | Aucun ticket | **Choix par défaut** (y compris si tous les paris éligibles ont été désactivés sur `T2`) |

**Alertes métier (issues de `turfin-data-etudes-insights.json`) :**
Chaque partant reçoit des tags explicites dans le rapport et l'UI :
- Alertes négatives : `REFERRE_APRES_D4`, `AVIS_ENTRAINEUR_NEGATIF`, `HAUSSE_COTE_30PCT`.
- Signaux positifs : `CHUTE_COTE_30PCT`, `D4_1RE_FOIS_OUTSIDER`.
- Rappel de prudence : `AVIS_POSITIF_PRICED_IN` (évite de sur-évaluer un avis positif déjà intégré dans la cote).

---

### 5.5 Contrat `RaceReport` (JSON) et Préparation Agentique (Option 1)

La séparation technique est stricte :
- **`core/`** : package Python pur (zéro import Streamlit) contenant ingestion, features, modèles, simulation, moteur de décision et backtest.
- **`core/tools.py`** : façade de fonctions atomiques prêtes à être appelées aussi bien par Streamlit que par un futur agent LLM (via function calling / MCP) :
  - `list_races(date, disciplines=("ATTELE", "PLAT"))`
  - `analyze_race(date, reunion, course, mode="PREPARATION" | "PRE_DEPART", budget_eur=10.0) -> RaceReport`
  - `explain_runner(report: RaceReport, num_pmu: int) -> RunnerExplanation`
  - `simulate_ticket(report: RaceReport, bet_type: str, bases: list[int], associes: list[int] = [], flexi: float = 1.0) -> TicketSimulation`
  - `get_domain_insight(signal_code: str)` *(interroge `turfin-data-etudes-insights.json`)*

**Contenu du schéma `RaceReport` (sérialisable JSON) :**
- `race_meta` : date, réunion, course, hippodrome, discipline, distance, nb_partants, éligibilité `e-Quinté+` / `Super Pick 5`, mode (`PREPARATION`/`PRE_DEPART`), horodatage, indice de lisibilité.
- `runners[]` : numéro, nom, driver/jockey, entraîneur, `p_fondamentale`, `p_predepart`, `p_marche`, `cote_matin`, `cote_live`, `variation_cote`, `edge`, `ev_sg`, `p_place`, `p_top4`, `top_positive_factors[]` (libellé + valeur + impact SHAP), `top_negative_factors[]`, `alerts[]`.
- `bet_candidates[]` : tous les paris évalués avec `bet_type`, `selection` (bases / associés / flexi), `ticket_cost`, `p_hit` *(détaillé par rang pour le Quinté+)*, `expected_payout`, `expected_roi`, `risk_adjusted_score`, `status` (`RECOMMENDED` / `REJECTED` / `DISABLED_ON_T2`), et `reason`.
- `recommendation` : recommandation principale unique (ou `NO_BET`) et résumé structuré.

---

### 5.6 Interface Utilisateur V1 (Streamlit)

L'interface s'organise autour de deux onglets principaux :

```text
┌──────────────────────────────────────────────────────────────────────────┐
│  [Onglet 1 : Analyse de Course]      [Onglet 2 : Backtest Novembre 2026] │
├──────────────────────────────────────────────────────────────────────────┤
│ Date [29/11/2026]  Réunion [R1 - Vincennes]  Course [C4 - ATTELE]        │
│ Budget/course [10 €] | ● Préparation ○ Pré-départ | [🔄 Rafraîchir live] │
├──────────────────────────────────────────────────────────────────────────┤
│ RECOMMANDATION : e-Quinté+ champ réduit (2B + 4A, Flexi 50 %) — 6 €      │
│ Lisibilité : Moyenne-Haute | Proba (incl. B4s5/B3) : 21 % | EV : +16 %   │
│ ▸ Voir pourquoi ce pari (et pourquoi Simple / 2sur4 / Pick 5 écartés)    │
├──────────────────────────────────────────────────────────────────────────┤
│ N° | Cheval     | P.Sport | P.Pré-dép | Cote (Var)  | Edge  | Alertes    │
│ 4  | JAGUAR...  |  26,4 % |   29,1 %  | 3,8 (-18%)  | +5,2% | 🟢 Chute   │
│ 7  | IDOLE...   |  19,2 % |   18,5 %  | 7,5 (+4%)   | +6,4% | 🟢 D4 1re  │
│ 11 | KALINE...  |  15,8 % |   15,0 %  | 8,2 (-5%)   | +3,8% |            │
│ 2  | HARMONIE.. |   4,1 % |    3,2 %  | 9,0 (+22%)  | -6,9% | 🔴 Referré │
├──────────────────────────────────────────────────────────────────────────┤
│ Détail cheval sélectionné (#7 IDOLE...)   │ Simulateur de ticket perso   │
│ + D4 1re fois (+3,4 pts)                  │ Pari : [e-Quinté+ Flexi 50%] │
│ + Réduction km top 2 du lot (+2,1 pts)    │ Bases: [4,7] Assoc: [11,3..] │
│ - Rend 25 m (-1,8 pts)                    │ Coût: 6 € | Proba: 21,4 %    │
└──────────────────────────────────────────────────────────────────────────┘
```

- **Onglet 1 — Analyse de course** : sélection Jour / Réunion / Course (filtré `ATTELE` & `PLAT`), budget configurable (10 € par défaut), bascule Préparation ↔ Pré-départ avec bouton de rafraîchissement live (qui sauvegarde aussi le snapshot T-10 min en local), bandeau recommandation unique + trace de décision dépliable, tableau des partants triable, fiche explicative SHAP par cheval (pour croiser avec les heats), et **simulateur de ticket perso** (incluant Flexi et décomposition des chances Bonus 4sur5/Bonus 3).
- **Onglet 2 — Audit Backtest Novembre** : vue consolidée des performances à l'aveugle sur novembre 2026 (Attelé vs Plat, Préparation vs Pré-départ + stress-test slippage -5 % / -10 %, ROI net à budget homogène, courbes de calibration, taux de réussite par type de pari face aux seuils cibles, taux de courses conseillées vs passées).

---

## 6. Points Laissés au Constructeur (Implementation Calls)

Les choix suivants ne modifient pas le comportement métier et sont laissés à l'étape de planification / implémentation :
- **Stockage local des données historiques** : fichiers Parquet partitionnés par mois/discipline et/ou base DuckDB/SQLite.
- **Détails d'implémentation ML** : choix exact de la fonction de perte LightGBM (ranking vs binary log-loss calibré), grille d'hyperparamètres, encodage des catégories rares, et gestion des valeurs manquantes / ex-aequo / non-partants.
- **Estimation empirique des rapports en ligne** : forme exacte des régressions calibrées sur `T2` pour estimer les rapports attendus (`e-Simple Placé`, `e-Couplé G/P`, `e-2sur4`, `e-Quinté+` par rang, `Super Pick 5`) à partir des cotes gagnantes et de la taille du peloton.
- **Résilience de l'API PMU** : gestion exacte des schémas JSON variables selon les réunions/dates, retries, et mappage des libellés de `rapports-definitifs` de la masse en ligne.
- **Mise en forme visuelle Streamlit** et génération de l'export PDF final du présent document après validation.
