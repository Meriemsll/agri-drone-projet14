"""
config.py — Paramètres globaux du projet
=========================================
Projet 14 : Agriculture de Précision & Traitement par Drone.

Toutes les constantes (chemins, hyper-paramètres, seuils agronomiques) sont
centralisées ici pour que les notebooks, l'application Streamlit et les
scripts utilisent exactement les mêmes valeurs.
"""
from pathlib import Path

# --------------------------------------------------------------------------
# Chemins
# --------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"              # données brutes (non versionnées)
MODELS_DIR = ROOT_DIR / "models"          # modèles entraînés (.keras, .joblib)
RESULTS_DIR = ROOT_DIR / "results"        # métriques JSON + figures PNG
for _d in (DATA_DIR, MODELS_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

CNN_MODEL_PATH = MODELS_DIR / "cnn_plantvillage.keras"
CNN_CLASSES_PATH = MODELS_DIR / "cnn_classes.json"
LSTM_MODEL_PATH = MODELS_DIR / "lstm_yield.keras"
LSTM_SCALER_PATH = MODELS_DIR / "lstm_scalers.joblib"
TREE_MODEL_PATH = MODELS_DIR / "spray_tree.joblib"

SEED = 42

# --------------------------------------------------------------------------
# Module 1 — CNN (PlantVillage)
# --------------------------------------------------------------------------
IMG_SIZE = 224            # résolution d'entrée de MobileNetV2
BATCH_SIZE = 32
CNN_EPOCHS_HEAD = 5       # phase 1 : seule la tête de classification est entraînée
CNN_EPOCHS_FINE = 5       # phase 2 : fine-tuning des dernières couches
CNN_FINE_TUNE_AT = 100    # couches de MobileNetV2 dégelées à partir de cet indice
CNN_LR_HEAD = 1e-3
CNN_LR_FINE = 1e-5
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15

# --------------------------------------------------------------------------
# Module 2 — LSTM (Crop Yield Prediction, Kaggle « patelris »)
# --------------------------------------------------------------------------
YIELD_CSV_NAME = "yield_df.csv"
YIELD_TARGET = "hg/ha_yield"
YIELD_FEATURES = [            # variables météo / intrants, observées chaque année
    "average_rain_fall_mm_per_year",
    "avg_temp",
    "pesticides_tonnes",
]
LSTM_WINDOW = 5               # nb d'années passées utilisées pour prédire l'année suivante
LSTM_TEST_FROM_YEAR = 2010    # années >= 2010 servent de jeu de test (split temporel)
LSTM_EPOCHS = 60
LSTM_BATCH = 64

# Correspondance culture PlantVillage -> culture du dataset de rendement
PV_TO_YIELD_CROP = {
    "Corn": "Maize",
    "Potato": "Potatoes",
    "Soybean": "Soybeans",
}

# --------------------------------------------------------------------------
# Module 3 — Impact maladie & plan d'épandage
# --------------------------------------------------------------------------
# Perte de rendement maximale (fraction) si 100 % de la parcelle est atteinte.
# Ordres de grandeur issus de la littérature phytopathologique (à citer dans le
# rapport comme hypothèses de modélisation, pas comme mesures).
MAX_YIELD_LOSS = {
    "fongique": 0.40,
    "bactérien": 0.30,
    "viral": 0.60,
    "ravageur": 0.25,
    "sain": 0.0,
}

# Contraintes réglementaires/agronomiques d'épandage par drone
WIND_MAX_KMH = 19.0        # au-delà : dérive excessive -> report du traitement
RAIN_FORECAST_MAX_MM = 5.0 # pluie prévue dans les 24 h -> lessivage du produit
FIELD_GRID = (10, 10)      # parcelle découpée en 10 x 10 zones survolées par le drone
