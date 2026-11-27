# Projet 14 — Agriculture de précision & traitement par drone

Détection des foyers de maladies végétales par CNN, prévision du rendement par LSTM
et optimisation du plan d'épandage ciblé par arbre de décision.

```
images drone ─► CNN (MobileNetV2) ─► carte des maladies ─► foyers
                                              │
              météo ─► LSTM ─► rendement ─────┼─► perte de rendement attendue
                                              │
       vent / pluie / stade ─► ARBRE DE DÉCISION ─► action par zone ─► plan d'épandage
```

## Structure

| Chemin | Rôle |
|---|---|
| `src/config.py` | Chemins, hyper-paramètres, seuils agronomiques |
| `src/cnn_disease.py` | Module 1 — PlantVillage, MobileNetV2, évaluation, Grad-CAM, sévérité |
| `src/lstm_yield.py` | Module 2 — séquences `yield_df.csv`, LSTM, références, prévision |
| `src/spraying.py` | Module 3 — impact sur le rendement, arbre de décision, simulation drone, plan |
| `notebooks/00_projet_complet` | Les 3 modèles + la démonstration dans un seul notebook |
| `notebooks/01…04` | Les mêmes étapes, un notebook par module |
| `app/streamlit_app.py` | Application de démonstration |
| `tests/smoke_test.py` | Test de bout en bout sur données synthétiques (CPU, ~3 min) |

`data/`, `models/` et `results/` sont remplis automatiquement par les notebooks.

## Exécution sur Google Colab (recommandé)

1. Sur GitHub : **Code › Download ZIP**, puis déposer `agri-drone-projet14-main.zip` (sans le décompresser) à la racine de **Google Drive** (*MyDrive*).
2. Ouvrir chaque notebook dans Colab (*Fichier › Importer*), choisir un GPU T4, exécuter
   toutes les cellules **dans l'ordre** :

| Notebook | Durée (T4) | Produit |
|---|---|---|
| `01_cnn_plantvillage` | 25–35 min | `models/cnn_plantvillage.keras`, matrice de confusion, Grad-CAM |
| `02_lstm_rendement` | ~2 min | `models/lstm_yield.keras`, comparaison LSTM / persistance / Random Forest |
| `03_arbre_epandage` | < 1 min | `models/spray_tree.joblib`, règles de l'arbre |
| `04_demonstration` | ~5 min | chaîne complète + lancement de l'app Streamlit |

Chaque notebook sauvegarde ses sorties dans `MyDrive/agri_drone_outputs/`, et les suivants
les restaurent : on peut donc fermer Colab entre deux notebooks.

**Données** : PlantVillage est téléchargé par `tensorflow-datasets` (repli automatique sur
Kaggle via `kagglehub`) ; `yield_df.csv` par `kagglehub`
(`patelris/crop-yield-prediction-dataset`). Si `kagglehub` demande une authentification,
déposer manuellement `yield_df.csv` dans `data/`.

## Exécution locale

```bash
pip install -r requirements.txt
python -m tests.smoke_test            # vérifie que tout fonctionne
streamlit run app/streamlit_app.py    # après avoir copié models/ et data/ depuis Drive
```

## Choix méthodologiques (résumé)

- **CNN** : transfert d'apprentissage MobileNetV2 (léger → embarquable sur drone), 2 phases
  (tête puis fine-tuning), augmentation simulant la prise de vue aérienne, split 70/15/15.
- **LSTM** : prédit la variation log du rendement Δ = log yₜ − log yₜ₋₁ à partir de 5 ans
  d'historique + météo de l'année cible ; split **temporel** (test ≥ 2010) ; comparé à la
  persistance et à une Random Forest.
- **Arbre de décision** : distillation de règles agronomiques (seuils de sévérité, délai avant
  récolte, vent > 19 km/h, pluie > 5 mm) en un arbre auditable ; profondeur choisie par CV.
- **Limites** : PlantVillage = photos de feuilles isolées sur fond uni (≠ vraies images
  aériennes) ; `yield_df.csv` est national et annuel, sans variable de sol ; le modèle
  d'impact et les étiquettes de l'arbre reposent sur des hypothèses documentées dans
  `src/config.py` et `src/spraying.py`.
