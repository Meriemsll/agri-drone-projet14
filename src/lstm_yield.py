"""
lstm_yield.py — Module 2 : prévision du rendement agricole (LSTM)
=================================================================

Données : « Crop Yield Prediction Dataset » (Kaggle, patelris), fichier
yield_df.csv — 101 pays × 10 cultures × 1990-2013 (FAO + Banque mondiale).
Colonnes : Area, Item, Year, hg/ha_yield, average_rain_fall_mm_per_year,
pesticides_tonnes, avg_temp.

Formulation du problème
-----------------------
Pour chaque couple (pays, culture) on dispose d'une série temporelle annuelle.
On prédit le rendement de l'année t à partir de :
  * une SÉQUENCE des W années précédentes (t-W … t-1) : météo, pesticides,
    rendement observé  -> branche LSTM (dynamique temporelle) ;
  * les conditions de l'année t (pluie, température, pesticides prévus) et la
    culture (one-hot)  -> branche dense (« selon météo »).

La cible est la variation logarithmique  Δ = log(y_t) − log(y_{t−1}).
Prédire une variation plutôt qu'un niveau rend le modèle comparable entre
pays dont les rendements diffèrent d'un facteur 100, et le force à battre la
référence naïve « même rendement que l'an dernier » (persistance).

Le découpage train/test est TEMPOREL (années ≥ 2010 en test) : on ne
« voit » jamais le futur pendant l'entraînement.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C


# ---------------------------------------------------------------------------
# 1. Chargement et nettoyage
# ---------------------------------------------------------------------------

def load_yield_data(csv_path: str | Path) -> pd.DataFrame:
    """Charge yield_df.csv et agrège les doublons.

    Le fichier contient plusieurs lignes par (pays, culture, année) lorsqu'un
    pays possède plusieurs stations de température : on en fait la moyenne.
    """
    df = pd.read_csv(csv_path)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    cols = [C.YIELD_TARGET] + C.YIELD_FEATURES
    df = (df.groupby(["Area", "Item", "Year"], as_index=False)[cols].mean()
            .sort_values(["Area", "Item", "Year"]).reset_index(drop=True))
    df = df[df[C.YIELD_TARGET] > 0]
    return df


def _transform_features(df: pd.DataFrame) -> pd.DataFrame:
    """Transformations : log des pesticides (distribution très asymétrique) et
    du rendement."""
    out = df.copy()
    out["pesticides_tonnes"] = np.log1p(out["pesticides_tonnes"])
    out["log_yield"] = np.log(out[C.YIELD_TARGET])
    return out


# ---------------------------------------------------------------------------
# 2. Construction des séquences
# ---------------------------------------------------------------------------

@dataclass
class Scalers:
    """Paramètres de standardisation, estimés sur le seul jeu d'entraînement."""
    mean: dict
    std: dict
    items: list
    delta_std: float

    def norm(self, col, values):
        return (np.asarray(values, dtype=np.float32) - self.mean[col]) / self.std[col]


SEQ_COLS = C.YIELD_FEATURES + ["log_yield"]


def fit_scalers(df_t: pd.DataFrame) -> Scalers:
    train = df_t[df_t["Year"] < C.LSTM_TEST_FROM_YEAR]
    mean = {c: float(train[c].mean()) for c in SEQ_COLS}
    std = {c: float(train[c].std() + 1e-8) for c in SEQ_COLS}
    d = train.groupby(["Area", "Item"])["log_yield"].diff().dropna()
    return Scalers(mean, std, sorted(df_t["Item"].unique()), float(d.std()))


def make_sequences(df_t: pd.DataFrame, sc: Scalers, window: int = C.LSTM_WINDOW):
    """Construit les tenseurs d'entrée.

    Renvoie un dict avec :
      seq  : (N, window, 4)  — séquence passée standardisée
      ctx  : (N, 3 + n_items) — météo de l'année cible + culture one-hot
      y    : (N,)            — Δ log-rendement standardisé
      meta : DataFrame (Area, Item, Year, yield_prev, yield_true)
    Seules les séries sans année manquante dans la fenêtre sont conservées.
    """
    seqs, ctxs, ys, meta = [], [], [], []
    item_idx = {it: i for i, it in enumerate(sc.items)}
    for (area, item), g in df_t.groupby(["Area", "Item"]):
        g = g.sort_values("Year")
        years = g["Year"].to_numpy()
        S = np.stack([sc.norm(c, g[c]) for c in SEQ_COLS], axis=1)
        X_now = np.stack([sc.norm(c, g[c]) for c in C.YIELD_FEATURES], axis=1)
        logy = g["log_yield"].to_numpy()
        for t in range(window, len(g)):
            if years[t] - years[t - window] != window:   # trou dans la série
                continue
            onehot = np.zeros(len(sc.items), dtype=np.float32)
            onehot[item_idx[item]] = 1
            seqs.append(S[t - window:t])
            ctxs.append(np.concatenate([X_now[t], onehot]))
            ys.append((logy[t] - logy[t - 1]) / sc.delta_std)
            meta.append((area, item, int(years[t]), float(np.exp(logy[t - 1])),
                         float(np.exp(logy[t]))))
    meta = pd.DataFrame(meta, columns=["Area", "Item", "Year", "yield_prev", "yield_true"])
    return {"seq": np.array(seqs, np.float32), "ctx": np.array(ctxs, np.float32),
            "y": np.array(ys, np.float32), "meta": meta}


def temporal_split(data: dict, test_from: int = C.LSTM_TEST_FROM_YEAR):
    """Sépare train (< test_from) et test (≥ test_from)."""
    m = (data["meta"]["Year"] >= test_from).to_numpy()
    pick = lambda mask: {k: (v[mask] if k != "meta" else v[mask].reset_index(drop=True))
                         for k, v in data.items()}
    return pick(~m), pick(m)


# ---------------------------------------------------------------------------
# 3. Modèle LSTM
# ---------------------------------------------------------------------------

def build_lstm(window: int, n_seq_feat: int, n_ctx: int):
    """Architecture à deux branches :

        séquence (W×4) ─► LSTM(64) ─► LSTM(32) ─┐
                                                 ├─► Dense(64) ─► Dense(32) ─► Δ
        contexte (3+k) ─► Dense(32) ─────────────┘
    """
    import tensorflow as tf
    L = tf.keras.layers
    seq_in = L.Input((window, n_seq_feat), name="sequence_passee")
    ctx_in = L.Input((n_ctx,), name="meteo_annee_cible_et_culture")
    x = L.LSTM(64, return_sequences=True)(seq_in)
    x = L.Dropout(0.2)(x)
    x = L.LSTM(32)(x)
    c = L.Dense(32, activation="relu")(ctx_in)
    h = L.Concatenate()([x, c])
    h = L.Dense(64, activation="relu")(h)
    h = L.Dropout(0.2)(h)
    h = L.Dense(32, activation="relu")(h)
    out = L.Dense(1, name="delta_log_rendement")(h)
    model = tf.keras.Model([seq_in, ctx_in], out, name="lstm_rendement")
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="huber", metrics=["mae"])
    return model


def train_lstm(model, train: dict, epochs: int = C.LSTM_EPOCHS,
               batch: int = C.LSTM_BATCH, save_path: Path = C.LSTM_MODEL_PATH):
    """Entraîne avec 15 % de validation (les derniers exemples) et early stopping."""
    import tensorflow as tf
    tf.keras.utils.set_random_seed(C.SEED)
    cbs = [tf.keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True),
           tf.keras.callbacks.ReduceLROnPlateau(patience=4, factor=0.5)]
    h = model.fit([train["seq"], train["ctx"]], train["y"], validation_split=0.15,
                  epochs=epochs, batch_size=batch, callbacks=cbs, verbose=2)
    model.save(save_path)
    return {k: list(map(float, v)) for k, v in h.history.items()}


def predict_yield(model, data: dict, sc: Scalers) -> np.ndarray:
    """Reconvertit Δ standardisé en rendement (hg/ha)."""
    d = model.predict([data["seq"], data["ctx"]], verbose=0).ravel() * sc.delta_std
    return data["meta"]["yield_prev"].to_numpy() * np.exp(d)


# ---------------------------------------------------------------------------
# 4. Évaluation et références
# ---------------------------------------------------------------------------

def regression_metrics(y_true, y_pred) -> dict:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {"MAE_hg_ha": float(mean_absolute_error(y_true, y_pred)),
            "RMSE_hg_ha": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "MAPE_pct": float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100),
            "R2": float(r2_score(y_true, y_pred))}


def baseline_random_forest(train: dict, test: dict, sc: Scalers) -> np.ndarray:
    """Référence non séquentielle : Random Forest sur la séquence aplatie."""
    from sklearn.ensemble import RandomForestRegressor
    flat = lambda d: np.hstack([d["seq"].reshape(len(d["seq"]), -1), d["ctx"]])
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=3,
                               n_jobs=-1, random_state=C.SEED)
    rf.fit(flat(train), train["y"])
    return test["meta"]["yield_prev"].to_numpy() * np.exp(rf.predict(flat(test)) * sc.delta_std)


def evaluate_all(model, train: dict, test: dict, sc: Scalers,
                 out_dir: Path = C.RESULTS_DIR) -> dict:
    """Compare LSTM, persistance et Random Forest sur le jeu de test.
    Sauvegarde results/lstm_metrics.json et une figure réel-vs-prédit."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    y = test["meta"]["yield_true"].to_numpy()
    preds = {"LSTM": predict_yield(model, test, sc),
             "Persistance (y[t-1])": test["meta"]["yield_prev"].to_numpy(),
             "Random Forest": baseline_random_forest(train, test, sc)}
    results = {name: regression_metrics(y, p) for name, p in preds.items()}
    # Détail par culture pour le LSTM
    m = test["meta"].assign(pred=preds["LSTM"])
    results["LSTM_par_culture"] = {
        it: regression_metrics(g["yield_true"], g["pred"]) for it, g in m.groupby("Item")}
    results["n_train"], results["n_test"] = len(train["y"]), len(y)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "lstm_metrics.json").write_text(json.dumps(results, indent=1, ensure_ascii=False))

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y, preds["LSTM"], s=8, alpha=.5)
    lim = [y.min() * .8, y.max() * 1.2]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Rendement réel (hg/ha)"); ax.set_ylabel("Rendement prédit (hg/ha)")
    ax.set_title(f"LSTM — test {C.LSTM_TEST_FROM_YEAR}+  (R² = {results['LSTM']['R2']:.3f})")
    fig.tight_layout(); fig.savefig(out_dir / "lstm_pred_vs_true.png", dpi=130); plt.close(fig)
    return results


# ---------------------------------------------------------------------------
# 5. Persistance et prévision pour la démonstration
# ---------------------------------------------------------------------------

def save_scalers(sc: Scalers, path: Path = C.LSTM_SCALER_PATH):
    import joblib
    joblib.dump(sc.__dict__, path)


def load_scalers(path: Path = C.LSTM_SCALER_PATH) -> Scalers:
    import joblib
    return Scalers(**joblib.load(path))


def forecast_next_year(model, df: pd.DataFrame, sc: Scalers, area: str, item: str,
                       rain_mm: float, temp_c: float, pesticides_t: float,
                       window: int = C.LSTM_WINDOW) -> dict:
    """Prévoit le rendement de l'année suivant la dernière année connue pour
    (area, item), sous un scénario météo choisi par l'utilisateur."""
    g = _transform_features(df[(df.Area == area) & (df.Item == item)]).sort_values("Year")
    if len(g) < window:
        raise ValueError(f"Historique insuffisant pour {area} / {item}")
    g = g.tail(window)
    seq = np.stack([sc.norm(c, g[c]) for c in SEQ_COLS], axis=1)[None]
    now = {"average_rain_fall_mm_per_year": rain_mm, "avg_temp": temp_c,
           "pesticides_tonnes": np.log1p(pesticides_t)}
    onehot = np.array([it == item for it in sc.items], np.float32)
    ctx = np.concatenate([[sc.norm(c, [now[c]])[0] for c in C.YIELD_FEATURES], onehot])[None]
    d = float(model.predict([seq, ctx.astype(np.float32)], verbose=0)[0, 0]) * sc.delta_std
    last = float(np.exp(g["log_yield"].iloc[-1]))
    return {"year": int(g["Year"].iloc[-1]) + 1, "last_yield": last,
            "forecast_hg_ha": last * np.exp(d), "forecast_t_ha": last * np.exp(d) / 10_000,
            "history": g[["Year", C.YIELD_TARGET]].to_dict("records")}


def prepare(csv_path):
    """Raccourci : charge, transforme, standardise, découpe. Renvoie
    (df_brut, scalers, train, test)."""
    df = load_yield_data(csv_path)
    df_t = _transform_features(df)
    sc = fit_scalers(df_t)
    train, test = temporal_split(make_sequences(df_t, sc))
    return df, sc, train, test
