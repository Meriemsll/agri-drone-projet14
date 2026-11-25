"""
spraying.py — Module 3 : impact sur le rendement & plan d'épandage ciblé
========================================================================

Ce module relie les deux modèles précédents :

    images drone ─► CNN ─► carte des maladies ─► foyers (clusters)
                                    │
                    rendement LSTM ─┴─► perte de rendement attendue
                                    │
             météo + stade ─► ARBRE DE DÉCISION ─► action par zone
                                    │
                    plan d'épandage (dose, trajet drone, économies)

Pourquoi un arbre de décision ?
-------------------------------
Il n'existe pas de jeu de données public « zone → traitement optimal ». On
encode donc les recommandations agronomiques (seuils de nuisibilité, délais
avant récolte, règles de vent/pluie pour l'application de produits
phytosanitaires) dans une fonction experte, on génère des situations
simulées étiquetées par cette fonction (avec un bruit d'étiquetage de 3 %
représentant le désaccord entre experts) et on entraîne un arbre de décision.
L'arbre obtenu est :
  * compact et lisible (règles SI … ALORS exportées dans le rapport) ;
  * auditable par un agronome, ce qui est indispensable pour un traitement
    phytosanitaire réglementé ;
  * rapide à exécuter à bord du drone.
Cette démarche (« distillation » de règles expertes) est présentée comme
telle dans le rapport : les performances mesurent la fidélité de l'arbre à
la politique experte, pas une efficacité agronomique mesurée au champ.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

PATHOGENS = ["sain", "fongique", "bactérien", "viral", "ravageur"]
STAGES = ["végétatif", "floraison", "maturation"]

ACTIONS = [
    "Aucun traitement",
    "Surveillance (nouveau survol 48 h)",
    "Fongicide ciblé",
    "Bactéricide cuprique ciblé",
    "Insecticide / acaricide ciblé",
    "Arrachage + lutte anti-vecteurs",
    "Report (météo défavorable)",
    "Traitement préventif (zone tampon)",
]
SPRAY_ACTIONS = {2, 3, 4, 7}      # actions nécessitant un épandage par drone

# Dose de bouillie (L/ha) et efficacité supposée de chaque action sur la perte
# de rendement. Valeurs indicatives, hypothèses de modélisation.
DOSE_L_PER_HA = {2: 15.0, 3: 15.0, 4: 12.0, 7: 10.0}
EFFICACY = {0: 0.0, 1: 0.0, 2: 0.80, 3: 0.50, 4: 0.75, 5: 0.40, 6: 0.0, 7: 0.60}

FEATURES = (["p_" + p for p in PATHOGENS] +
            ["cnn_confidence", "severity", "infected_neighbors", "wind_kmh",
             "rain_forecast_mm", "humidity_pct", "growth_stage", "expected_loss_pct"])


# ---------------------------------------------------------------------------
# 1. Modèle d'impact maladie -> rendement
# ---------------------------------------------------------------------------

def yield_loss_fraction(pathogen: str, severity: float, stage: int = 1) -> float:
    """Perte de rendement relative (0–1) d'une zone.

    Modèle dose-réponse saturant :  L = Lmax · (1 − exp(−4·s)) · f(stade)
      - Lmax : perte maximale par famille de pathogène (config.MAX_YIELD_LOSS),
      - s    : sévérité (fraction de surface foliaire lésée),
      - f    : une infection tardive (maturation) pèse moins sur le rendement
               qu'une infection précoce (0 → 1.0, 1 → 0.9, 2 → 0.5).
    """
    lmax = C.MAX_YIELD_LOSS.get(pathogen, 0.0)
    stage_factor = (1.0, 0.9, 0.5)[int(stage)]
    return float(lmax * (1 - np.exp(-4 * severity)) * stage_factor)


# ---------------------------------------------------------------------------
# 2. Politique experte (source des étiquettes de l'arbre)
# ---------------------------------------------------------------------------

def expert_action(r: dict) -> int:
    """Règles agronomiques -> indice d'action (voir ACTIONS)."""
    pathogen = PATHOGENS[int(np.argmax([r["p_" + p] for p in PATHOGENS]))]
    if pathogen != "sain" and r["cnn_confidence"] < 0.6:
        return 1                                   # diagnostic incertain : on revérifie
    if pathogen == "sain":
        if r["infected_neighbors"] >= 3 and r["humidity_pct"] >= 70:
            action = 7                             # risque de propagation (humidité)
        else:
            return 0
    elif pathogen == "fongique":
        if r["growth_stage"] == 2 and r["expected_loss_pct"] < 5:
            return 0                               # proche récolte : délai avant récolte
        action = 2 if (r["severity"] >= 0.08 or r["humidity_pct"] >= 60) else 1
    elif pathogen == "bactérien":
        action = 3 if r["severity"] >= 0.05 else 1
    elif pathogen == "viral":
        return 5 if r["severity"] >= 0.30 else 4   # pas de curatif : vecteurs / arrachage
    else:  # ravageur
        action = 4 if r["severity"] >= 0.05 else 1
    if action in SPRAY_ACTIONS and (r["wind_kmh"] > C.WIND_MAX_KMH or
                                    r["rain_forecast_mm"] > C.RAIN_FORECAST_MAX_MM):
        return 6                                   # dérive / lessivage
    return action


def simulate_training_set(n: int = 20_000, label_noise: float = 0.03,
                          seed: int = C.SEED) -> pd.DataFrame:
    """Génère n situations réalistes et leur action experte."""
    rng = np.random.default_rng(seed)
    pathogen = rng.choice(len(PATHOGENS), n, p=[0.40, 0.30, 0.12, 0.10, 0.08])
    sev = np.where(pathogen == 0, rng.uniform(0, 0.04, n), rng.beta(2, 5, n))
    stage = rng.integers(0, 3, n)
    df = pd.DataFrame({f"p_{p}": (pathogen == i).astype(int) for i, p in enumerate(PATHOGENS)})
    df["cnn_confidence"] = np.clip(rng.beta(8, 1.5, n), 0.2, 1.0)
    df["severity"] = sev
    # voisinage : uniforme sur 0..8 pour bien couvrir le seuil « ≥ 3 voisins »
    df["infected_neighbors"] = rng.integers(0, 9, n)
    df["wind_kmh"] = rng.gamma(3, 4, n)
    df["rain_forecast_mm"] = rng.exponential(3, n)
    df["humidity_pct"] = rng.uniform(30, 98, n)
    df["growth_stage"] = stage
    df["expected_loss_pct"] = [100 * yield_loss_fraction(PATHOGENS[p], s, g)
                               for p, s, g in zip(pathogen, sev, stage)]
    y = np.array([expert_action(r) for r in df.to_dict("records")])
    noisy = rng.random(n) < label_noise
    y[noisy] = rng.integers(0, len(ACTIONS), noisy.sum())
    df["action"] = y
    return df


# ---------------------------------------------------------------------------
# 3. Arbre de décision
# ---------------------------------------------------------------------------

def train_tree(df: pd.DataFrame, out_dir: Path = C.RESULTS_DIR,
               save_path: Path = C.TREE_MODEL_PATH):
    """Choisit la profondeur par validation croisée (5 plis), entraîne l'arbre
    final, l'évalue sur 20 % de test et exporte règles + figures."""
    import joblib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import accuracy_score, classification_report, f1_score
    from sklearn.model_selection import GridSearchCV, train_test_split
    from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

    X, y = df[FEATURES], df["action"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y,
                                          random_state=C.SEED)
    grid = GridSearchCV(DecisionTreeClassifier(random_state=C.SEED),
                        {"max_depth": [3, 4, 5, 6, 8, 10, 12, None],
                         "min_samples_leaf": [5, 20, 50],
                         # élagage coût-complexité : supprime les branches qui ne
                         # font qu'apprendre le bruit d'étiquetage -> arbre plus lisible
                         "ccp_alpha": [0.0, 2e-4, 5e-4, 1e-3]},
                        cv=5, scoring="f1_macro", n_jobs=-1)
    grid.fit(Xtr, ytr)
    tree = grid.best_estimator_
    pred = tree.predict(Xte)
    present = sorted(set(yte) | set(pred))
    metrics = {
        "best_params": grid.best_params_,
        "cv_f1_macro": float(grid.best_score_),
        "test_accuracy": float(accuracy_score(yte, pred)),
        "test_f1_macro": float(f1_score(yte, pred, average="macro")),
        "n_leaves": int(tree.get_n_leaves()), "depth": int(tree.get_depth()),
        "per_action": classification_report(yte, pred, labels=present,
                                            target_names=[ACTIONS[i] for i in present],
                                            output_dict=True, zero_division=0),
        "feature_importance": dict(sorted(zip(FEATURES, map(float, tree.feature_importances_)),
                                          key=lambda kv: -kv[1])),
        "depth_curve": {str(p["max_depth"]): float(s) for p, s in
                        zip(grid.cv_results_["params"], grid.cv_results_["mean_test_score"])
                        if p["min_samples_leaf"] == grid.best_params_["min_samples_leaf"]
                        and p["ccp_alpha"] == grid.best_params_["ccp_alpha"]},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tree_metrics.json").write_text(json.dumps(metrics, indent=1, ensure_ascii=False))
    (out_dir / "tree_rules.txt").write_text(export_text(tree, feature_names=FEATURES,
                                                        class_names=[ACTIONS[i] for i in tree.classes_],
                                                        decimals=2))
    joblib.dump(tree, save_path)

    # Figure : 3 premiers niveaux de l'arbre (lisible dans le rapport)
    fig, ax = plt.subplots(figsize=(22, 9))
    plot_tree(tree, max_depth=3, feature_names=FEATURES,
              class_names=[ACTIONS[i][:22] for i in tree.classes_],
              filled=True, rounded=True, fontsize=8, ax=ax, impurity=False)
    fig.tight_layout(); fig.savefig(out_dir / "tree_top_levels.png", dpi=110); plt.close(fig)
    return tree, metrics


# ---------------------------------------------------------------------------
# 4. Simulation d'une parcelle survolée par drone
# ---------------------------------------------------------------------------

def simulate_field(grid=C.FIELD_GRID, n_foci: int = 3, seed: int | None = None,
                   pathogen_pool=("fongique", "bactérien", "viral", "ravageur")):
    """Simule l'état sanitaire réel d'une parcelle découpée en zones.

    Les maladies se propagent par foyers : chaque foyer est un point d'origine
    autour duquel la probabilité d'infection décroît de façon gaussienne.
    Renvoie un DataFrame (row, col, true_pathogen, true_severity).
    """
    rng = np.random.default_rng(seed)
    H, W = grid
    rr, cc = np.mgrid[0:H, 0:W]
    prob = np.zeros(grid)
    patho = np.full(grid, "sain", dtype=object)
    for _ in range(n_foci):
        r0, c0 = rng.uniform(0, H), rng.uniform(0, W)
        radius = rng.uniform(1.0, 2.5)
        p_kind = rng.choice(pathogen_pool, p=[0.55, 0.2, 0.1, 0.15][:len(pathogen_pool)]
                            / np.sum([0.55, 0.2, 0.1, 0.15][:len(pathogen_pool)]))
        p = np.exp(-((rr - r0) ** 2 + (cc - c0) ** 2) / (2 * radius ** 2))
        patho[p > prob] = p_kind
        prob = np.maximum(prob, p)
    infected = rng.random(grid) < prob * 0.95
    sev = np.where(infected, np.clip(prob * rng.uniform(0.3, 0.7, grid), 0.02, 0.9), 0.0)
    return pd.DataFrame({"row": rr.ravel(), "col": cc.ravel(),
                         "true_pathogen": np.where(infected, patho, "sain").ravel(),
                         "true_severity": sev.ravel()})


def scan_field(field: pd.DataFrame, cnn_predict=None, images_by_pathogen=None,
               seed: int | None = None) -> pd.DataFrame:
    """Simule le survol : pour chaque zone, le drone photographie une feuille.

    - Si `cnn_predict` (fonction image -> (pathogène, confiance, sévérité)) et
      `images_by_pathogen` (dict pathogène -> liste d'images RGB réelles de
      PlantVillage) sont fournis, on tire une vraie image correspondant à
      l'état de la zone et on la passe au CNN : la carte obtenue reflète
      donc les vraies erreurs du modèle.
    - Sinon, on simule un CNN à 97 % de précision (mode démonstration sans
      modèle entraîné).
    """
    rng = np.random.default_rng(seed)
    out = field.copy()
    preds, confs, sevs = [], [], []
    for r in out.itertuples():
        if cnn_predict is not None and images_by_pathogen:
            pool = images_by_pathogen.get(r.true_pathogen) or images_by_pathogen["sain"]
            p, conf, sev = cnn_predict(pool[rng.integers(len(pool))])
        else:
            correct = rng.random() < 0.97
            p = r.true_pathogen if correct else rng.choice(PATHOGENS)
            conf = float(rng.beta(12, 1.2)) if correct else float(rng.uniform(0.35, 0.75))
            sev = r.true_severity if p != "sain" else 0.0
            sev = float(np.clip(sev + rng.normal(0, 0.03), 0, 1)) if p != "sain" else 0.0
        preds.append(p); confs.append(conf); sevs.append(sev)
    out["pred_pathogen"], out["cnn_confidence"], out["severity"] = preds, confs, sevs
    return out


def detect_hotspots(scan: pd.DataFrame, grid=C.FIELD_GRID) -> pd.DataFrame:
    """Regroupe les zones malades contiguës (8-connexité) en foyers numérotés
    et compte, pour chaque zone, ses voisines malades."""
    from scipy import ndimage
    sick = np.zeros(grid, dtype=bool)
    sick[scan["row"], scan["col"]] = scan["pred_pathogen"] != "sain"
    labels, n = ndimage.label(sick, structure=np.ones((3, 3)))
    neigh = ndimage.convolve(sick.astype(int), np.ones((3, 3), int), mode="constant") - sick
    out = scan.copy()
    out["hotspot_id"] = labels[out["row"], out["col"]]
    out["infected_neighbors"] = neigh[out["row"], out["col"]]
    return out


# ---------------------------------------------------------------------------
# 5. Plan d'épandage
# ---------------------------------------------------------------------------

def _boustrophedon(cells):
    """Ordre de passage en serpentin (aller-retour ligne par ligne), le motif
    standard des drones de pulvérisation."""
    return sorted(cells, key=lambda rc: (rc[0], rc[1] if rc[0] % 2 == 0 else -rc[1]))


def build_spray_plan(scan: pd.DataFrame, tree, weather: dict, stage: int,
                     field_ha: float = 1.0, grid=C.FIELD_GRID) -> dict:
    """Applique l'arbre de décision à chaque zone et calcule le plan.

    weather = {"wind_kmh", "rain_forecast_mm", "humidity_pct"}
    Renvoie : DataFrame des zones avec action, résumé chiffré (surface traitée,
    volume de bouillie, économie vs traitement en plein, longueur du trajet).
    """
    df = detect_hotspots(scan, grid)
    for p in PATHOGENS:
        df["p_" + p] = (df["pred_pathogen"] == p).astype(int)
    df["wind_kmh"] = weather["wind_kmh"]
    df["rain_forecast_mm"] = weather["rain_forecast_mm"]
    df["humidity_pct"] = weather["humidity_pct"]
    df["growth_stage"] = stage
    df["expected_loss_pct"] = [100 * yield_loss_fraction(p, s, stage)
                               for p, s in zip(df["pred_pathogen"], df["severity"])]
    df["action_id"] = tree.predict(df[FEATURES])
    df["action"] = [ACTIONS[i] for i in df["action_id"]]

    cell_ha = field_ha / (grid[0] * grid[1])
    spray = df[df["action_id"].isin(SPRAY_ACTIONS)]
    volume = float(sum(DOSE_L_PER_HA[a] * cell_ha for a in spray["action_id"]))
    blanket = DOSE_L_PER_HA[2] * field_ha     # référence : fongicide sur toute la parcelle
    route = _boustrophedon(list(zip(spray["row"], spray["col"])))
    cell_m = np.sqrt(cell_ha * 10_000)
    path_m = float(sum(np.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(route, route[1:])) * cell_m)
    summary = {
        "zones_total": len(df), "zones_traitees": len(spray),
        "surface_traitee_pct": 100 * len(spray) / len(df),
        "volume_bouillie_L": volume, "volume_plein_champ_L": blanket,
        "economie_produit_pct": 100 * (1 - volume / blanket) if blanket else 0.0,
        "trajet_drone_m": path_m, "nb_foyers": int(df["hotspot_id"].max()),
        "actions": df["action"].value_counts().to_dict(),
    }
    return {"zones": df, "route": route, "summary": summary}


def yield_impact(plan_zones: pd.DataFrame, baseline_t_ha: float, stage: int) -> dict:
    """Rendement de la parcelle sans traitement vs avec le plan.

    baseline_t_ha : rendement attendu sans maladie (prévision LSTM).
    La perte d'une zone traitée est réduite de l'efficacité de l'action. Les
    zones « Report » sont comptées comme non traitées (hypothèse prudente).
    """
    loss = np.array([yield_loss_fraction(p, s, stage)
                     for p, s in zip(plan_zones["true_pathogen"], plan_zones["true_severity"])])
    eff = plan_zones["action_id"].map(EFFICACY).to_numpy()
    no_treat = baseline_t_ha * (1 - loss.mean())
    with_plan = baseline_t_ha * (1 - (loss * (1 - eff)).mean())
    return {"rendement_sain_t_ha": float(baseline_t_ha),
            "rendement_sans_traitement_t_ha": float(no_treat),
            "rendement_avec_plan_t_ha": float(with_plan),
            "perte_sans_traitement_pct": float(100 * loss.mean()),
            "perte_evitee_t_ha": float(with_plan - no_treat)}


def plot_field_maps(plan: dict, grid=C.FIELD_GRID, out_path: Path | None = None):
    """Trois cartes côte à côte : état réel, diagnostic CNN, plan d'action."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    z = plan["zones"]
    pcol = ["#4caf50", "#ff9800", "#2196f3", "#9c27b0", "#e53935"]
    acol = ["#e8f5e9", "#fff59d", "#ff9800", "#2196f3", "#e53935", "#6a1b9a", "#9e9e9e", "#a5d6a7"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4))
    for ax, col, title in [(axes[0], "true_pathogen", "État réel (simulé)"),
                           (axes[1], "pred_pathogen", "Diagnostic CNN par drone")]:
        m = np.zeros(grid, int)
        m[z["row"], z["col"]] = [PATHOGENS.index(p) for p in z[col]]
        ax.imshow(m, cmap=ListedColormap(pcol), vmin=0, vmax=len(PATHOGENS) - 1)
        ax.set_title(title)
    a = np.zeros(grid, int)
    a[z["row"], z["col"]] = z["action_id"]
    axes[2].imshow(a, cmap=ListedColormap(acol), vmin=0, vmax=len(ACTIONS) - 1)
    if plan["route"]:
        r, c = zip(*plan["route"])
        axes[2].plot(c, r, "k-", lw=1, alpha=.6)
        axes[2].plot(c[0], r[0], "k^", ms=9)
    axes[2].set_title("Plan d'action (arbre de décision) + trajet drone")
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    from matplotlib.patches import Patch
    axes[1].legend(handles=[Patch(color=c, label=p) for c, p in zip(pcol, PATHOGENS)],
                   loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=8)
    axes[2].legend(handles=[Patch(color=c, label=l) for c, l in zip(acol, ACTIONS)],
                   loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=7)
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=130, bbox_inches="tight")
    return fig
