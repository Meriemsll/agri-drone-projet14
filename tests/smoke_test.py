"""
smoke_test.py — Vérifie que tout le pipeline s'exécute de bout en bout, en
quelques minutes sur CPU, SANS télécharger les vrais datasets.

On génère :
  * un faux dossier PlantVillage (6 classes, images synthétiques colorées) ;
  * un faux yield_df.csv au bon format (mêmes colonnes que Kaggle).
Les métriques obtenues n'ont AUCUNE valeur scientifique : seul compte le fait
que chaque étape tourne sans erreur.

Usage :  python -m tests.smoke_test
"""
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src import cnn_disease as cnn, lstm_yield as ly, spraying as sp, config as C

TMP = Path(tempfile.mkdtemp(prefix="agri_smoke_"))
CLASSES = ["Tomato___healthy", "Tomato___Late_blight", "Tomato___Bacterial_spot",
           "Tomato___Tomato_mosaic_virus", "Corn_(maize)___Common_rust_",
           "Tomato___Spider_mites Two-spotted_spider_mite"]


def fake_plantvillage(n_per_class=24, size=96):
    rng = np.random.default_rng(0)
    root = TMP / "plantvillage"
    for k, cname in enumerate(CLASSES):
        d = root / cname
        d.mkdir(parents=True)
        for i in range(n_per_class):
            img = np.zeros((size, size, 3), np.uint8) + 200          # fond gris clair
            yy, xx = np.mgrid[:size, :size]
            leaf = ((yy - size / 2) ** 2 / 1600 + (xx - size / 2) ** 2 / 900) < 1
            img[leaf] = (60, 150, 50)                               # feuille verte
            for _ in range(k * 3):                                  # lésions brunes
                cy, cx = rng.integers(25, size - 25, 2)
                img[(yy - cy) ** 2 + (xx - cx) ** 2 < 30] = (120 + 20 * k % 100, 70, 20)
            img = np.clip(img + rng.normal(0, 8, img.shape), 0, 255).astype(np.uint8)
            Image.fromarray(img).save(d / f"{i}.jpg")
    return root


def fake_yield_csv():
    rng = np.random.default_rng(0)
    rows = []
    for area in ["Algeria", "France", "India", "Kenya", "Brazil", "Spain"]:
        for item, base in [("Potatoes", 150_000), ("Maize", 40_000), ("Wheat", 25_000)]:
            rain, temp = rng.uniform(100, 1500), rng.uniform(10, 28)
            trend, y = rng.uniform(0.005, 0.02), base * rng.uniform(.5, 1.5)
            for year in range(1990, 2014):
                r = rain * rng.uniform(.8, 1.2); t = temp + rng.normal(0, .5)
                y *= np.exp(trend + 0.0002 * (r - rain) - 0.03 * (t - temp) + rng.normal(0, .04))
                rows.append([area, item, year, int(y), r, rng.uniform(100, 5e4), t])
    df = pd.DataFrame(rows, columns=["Area", "Item", "Year", "hg/ha_yield",
                                     "average_rain_fall_mm_per_year", "pesticides_tonnes", "avg_temp"])
    df.insert(0, "Unnamed: 0", range(len(df)))
    p = TMP / "yield_df.csv"; df.to_csv(p, index=False)
    return p


def main():
    out = TMP / "results"
    print("== Module 1 : CNN ==")
    root = fake_plantvillage()
    tr, va, te, names = cnn.load_plantvillage("folder", root, img_size=96, batch_size=16)
    model = cnn.build_model(len(names), img_size=96, weights=None)   # pas de téléchargement
    hist = cnn.train_model(model, tr, va, epochs_head=2, epochs_fine=1, fine_tune_at=120,
                           save_path=TMP / "cnn.keras")
    cnn.plot_history(hist, out_path=TMP / "curves.png")
    m = cnn.evaluate_model(model, te, names, out_dir=out)
    img = np.array(Image.open(next((root / CLASSES[1]).iterdir())))
    print("top-3 :", cnn.predict_leaf(model, img, names))
    print("grad-cam shape :", cnn.grad_cam(model, img).shape,
          "| lésions estimées :", round(cnn.estimate_lesion_ratio(img), 3),
          "| feuille saine :", round(cnn.estimate_lesion_ratio(
              np.array(Image.open(next((root / CLASSES[0]).iterdir())))), 3))
    print("accuracy (sans valeur) :", round(m["accuracy"], 3))

    print("== Module 2 : LSTM ==")
    csv = fake_yield_csv()
    df, sc, train, test = ly.prepare(csv)
    print("séquences train/test :", train["seq"].shape, test["seq"].shape)
    lstm = ly.build_lstm(C.LSTM_WINDOW, train["seq"].shape[2], train["ctx"].shape[1])
    ly.train_lstm(lstm, train, epochs=3, save_path=TMP / "lstm.keras")
    res = ly.evaluate_all(lstm, train, test, sc, out_dir=out)
    print({k: round(v["MAPE_pct"], 1) for k, v in res.items() if isinstance(v, dict) and "MAPE_pct" in v})
    ly.save_scalers(sc, TMP / "sc.joblib"); sc2 = ly.load_scalers(TMP / "sc.joblib")
    fc = ly.forecast_next_year(lstm, df, sc2, "Algeria", "Potatoes", 90, 18.5, 1500)
    print("prévision 2014 :", round(fc["forecast_t_ha"], 2), "t/ha")

    print("== Module 3 : arbre + plan ==")
    tree, tm = sp.train_tree(sp.simulate_training_set(4000), out_dir=out,
                             save_path=TMP / "tree.joblib")
    by_patho = {}
    for c in CLASSES:
        by_patho.setdefault(cnn.pathogen_type(c), []).extend(
            np.array(Image.open(f)) for f in list((root / c).iterdir())[:3])

    def cnn_fn(im):
        p = cnn.predict_leaf(model, im, names, top_k=1)[0]
        return p["pathogen"], p["prob"], cnn.estimate_lesion_ratio(im)

    scan = sp.scan_field(sp.simulate_field(seed=0), cnn_fn, by_patho, seed=0)
    plan = sp.build_spray_plan(scan, tree, {"wind_kmh": 10, "rain_forecast_mm": 0,
                                            "humidity_pct": 80}, stage=1)
    print(plan["summary"])
    print(sp.yield_impact(plan["zones"], fc["forecast_t_ha"], 1))
    sp.plot_field_maps(plan, out_path=out / "field.png")
    print("\nOK — tous les modules s'exécutent. Fichiers :", sorted(p.name for p in out.iterdir()))
    shutil.rmtree(TMP)


if __name__ == "__main__":
    main()
