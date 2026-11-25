"""
streamlit_app.py — Démonstration interactive du Projet 14
=========================================================
Lancer :   streamlit run app/streamlit_app.py

Trois onglets, qui suivent la chaîne de traitement :
  1. Diagnostic d'une feuille (CNN + Grad-CAM + sévérité)
  2. Prévision du rendement (LSTM, scénario météo réglable)
  3. Survol de parcelle par drone et plan d'épandage (arbre de décision)

L'application fonctionne même si certains modèles ne sont pas encore
entraînés : les onglets concernés affichent alors comment les obtenir, et
l'onglet 3 bascule sur un CNN simulé.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config as C                      # noqa: E402
from src import cnn_disease as cnn               # noqa: E402
from src import spraying as sp                   # noqa: E402

st.set_page_config(page_title="AgriDrone — Projet 14", page_icon="🌱", layout="wide")


# ---------------------------------------------------------------------------
# Chargement des modèles (mis en cache)
# ---------------------------------------------------------------------------
@st.cache_resource
def get_cnn():
    if C.CNN_MODEL_PATH.exists() and C.CNN_CLASSES_PATH.exists():
        return cnn.load_trained()
    return None, None


@st.cache_resource
def get_lstm():
    from src import lstm_yield as ly
    csv = C.DATA_DIR / C.YIELD_CSV_NAME
    if not (C.LSTM_MODEL_PATH.exists() and C.LSTM_SCALER_PATH.exists() and csv.exists()):
        return None, None, None
    import tensorflow as tf
    return (tf.keras.models.load_model(C.LSTM_MODEL_PATH), ly.load_scalers(),
            ly.load_yield_data(csv))


@st.cache_resource
def get_tree():
    import joblib
    if C.TREE_MODEL_PATH.exists():
        return joblib.load(C.TREE_MODEL_PATH)
    tree, _ = sp.train_tree(sp.simulate_training_set())   # ~10 s, pas de données externes
    return tree


@st.cache_resource
def get_sample_images():
    """Images réelles PlantVillage rangées par famille de pathogène
    (data/samples/<pathogène>/*.jpg, exportées par le notebook 04)."""
    root = C.DATA_DIR / "samples"
    out = {}
    if root.exists():
        for d in root.iterdir():
            if d.is_dir():
                out[d.name] = [np.array(Image.open(f).convert("RGB")) for f in sorted(d.glob("*.jpg"))]
    return out


st.title("🌱 AgriDrone — Agriculture de précision & traitement par drone")
st.caption("Projet 14 · CNN (pathologies foliaires) · LSTM (rendement) · "
           "Arbre de décision (plan d'épandage ciblé)")

tab1, tab2, tab3 = st.tabs(["1 · Diagnostic d'une feuille", "2 · Prévision du rendement",
                            "3 · Survol drone & plan d'épandage"])

# ---------------------------------------------------------------------------
# Onglet 1 — CNN
# ---------------------------------------------------------------------------
with tab1:
    model, class_names = get_cnn()
    if model is None:
        st.warning("Modèle CNN introuvable. Exécutez `notebooks/01_cnn_plantvillage.ipynb` "
                   f"pour créer `{C.CNN_MODEL_PATH.relative_to(C.ROOT_DIR)}`.")
    else:
        up = st.file_uploader("Photo d'une feuille (jpg/png)", type=["jpg", "jpeg", "png"])
        samples = get_sample_images()
        if up is None and samples:
            pick = st.selectbox("…ou choisir une image d'exemple",
                                [f"{k} #{i}" for k, v in samples.items() for i in range(len(v))])
            k, i = pick.rsplit(" #", 1)
            image = samples[k][int(i)]
        elif up is not None:
            image = np.array(Image.open(up).convert("RGB"))
        else:
            image = None
        if image is not None:
            preds = cnn.predict_leaf(model, image, class_names, top_k=3)
            cam = cnn.grad_cam(model, image)
            lesion = cnn.estimate_lesion_ratio(image)
            c1, c2, c3 = st.columns([1, 1, 1.2])
            c1.image(image, caption="Image analysée", width="stretch")
            import matplotlib.cm as cm
            overlay = (0.55 * image / 255 + 0.45 * cm.jet(cam)[..., :3]).clip(0, 1)
            c2.image(overlay, caption="Grad-CAM : zones déterminantes", width="stretch")
            best = preds[0]
            c3.metric("Diagnostic", f"{best['crop']} — {best['disease']}", f"{best['prob']:.1%} de confiance")
            c3.metric("Famille de pathogène", best["pathogen"])
            c3.metric("Surface foliaire lésée (estimée)", f"{lesion:.0%}")
            c3.dataframe(pd.DataFrame(preds)[["crop", "disease", "pathogen", "prob"]]
                         .style.format({"prob": "{:.1%}"}), hide_index=True)
            if best["pathogen"] != "sain":
                loss = sp.yield_loss_fraction(best["pathogen"], lesion, 1)
                c3.info(f"Perte de rendement locale estimée si non traité : **{loss:.0%}**")

# ---------------------------------------------------------------------------
# Onglet 2 — LSTM
# ---------------------------------------------------------------------------
with tab2:
    lstm, sc, ydf = get_lstm()
    if lstm is None:
        st.warning("Modèle LSTM ou `data/yield_df.csv` introuvable. Exécutez "
                   "`notebooks/02_lstm_rendement.ipynb`.")
    else:
        from src import lstm_yield as ly
        c1, c2 = st.columns([1, 2])
        areas = sorted(ydf["Area"].unique())
        area = c1.selectbox("Pays", areas, index=areas.index("Algeria") if "Algeria" in areas else 0)
        items = sorted(ydf.loc[ydf.Area == area, "Item"].unique())
        item = c1.selectbox("Culture", items, index=items.index("Potatoes") if "Potatoes" in items else 0)
        last = ydf[(ydf.Area == area) & (ydf.Item == item)].sort_values("Year").iloc[-1]
        rain = c1.slider("Pluviométrie annuelle (mm)", 0.0, 3500.0,
                         float(last["average_rain_fall_mm_per_year"]), 10.0)
        temp = c1.slider("Température moyenne (°C)", -5.0, 32.0, float(round(last["avg_temp"], 1)), 0.1)
        pest = c1.slider("Pesticides (tonnes, national)", 0.0, float(max(1e4, last["pesticides_tonnes"] * 3)),
                         float(last["pesticides_tonnes"]))
        try:
            fc = ly.forecast_next_year(lstm, ydf, sc, area, item, rain, temp, pest)
            hist = pd.DataFrame(fc["history"]).rename(columns={C.YIELD_TARGET: "rendement"})
            full = ydf[(ydf.Area == area) & (ydf.Item == item)][["Year", C.YIELD_TARGET]]
            chart = pd.concat([full.rename(columns={C.YIELD_TARGET: "Historique (t/ha)"}),
                               pd.DataFrame({"Year": [hist.Year.iloc[-1], fc["year"]],
                                             "Prévision LSTM (t/ha)": [hist.rendement.iloc[-1], fc["forecast_hg_ha"]]})])
            chart = chart.set_index("Year") / 10_000
            c2.line_chart(chart)
            delta = fc["forecast_hg_ha"] / fc["last_yield"] - 1
            c2.metric(f"Rendement prévu {fc['year']}", f"{fc['forecast_t_ha']:.2f} t/ha", f"{delta:+.1%} vs {fc['year'] - 1}")
            st.session_state["baseline_t_ha"] = fc["forecast_t_ha"]
            st.session_state["baseline_label"] = f"{item}, {area}, {fc['year']}"
        except ValueError as e:
            c2.error(str(e))

# ---------------------------------------------------------------------------
# Onglet 3 — Drone + arbre de décision
# ---------------------------------------------------------------------------
with tab3:
    tree = get_tree()
    c1, c2 = st.columns([1, 2.4])
    c1.subheader("Scénario")
    seed = c1.number_input("Graine de simulation de la parcelle", 0, 9999, 7)
    n_foci = c1.slider("Nombre de foyers d'infection", 1, 6, 3)
    field_ha = c1.number_input("Surface de la parcelle (ha)", 0.5, 50.0, 2.0, 0.5)
    stage = c1.radio("Stade de la culture", range(3), format_func=lambda i: sp.STAGES[i], index=1, horizontal=True)
    wind = c1.slider("Vent (km/h)", 0.0, 40.0, 10.0, 0.5)
    rain = c1.slider("Pluie prévue 24 h (mm)", 0.0, 30.0, 0.0, 0.5)
    hum = c1.slider("Humidité relative (%)", 20, 100, 75)
    baseline = c1.number_input("Rendement sain attendu (t/ha)",
                               value=float(round(st.session_state.get("baseline_t_ha", 30.0), 2)),
                               help="Pré-rempli par la prévision de l'onglet 2 si elle a été faite.")
    if "baseline_label" in st.session_state:
        c1.caption(f"Base : prévision LSTM — {st.session_state['baseline_label']}")

    model, class_names = get_cnn()
    samples = get_sample_images()
    use_real = model is not None and "sain" in samples
    if use_real:
        def cnn_fn(im):
            p = cnn.predict_leaf(model, im, class_names, top_k=1)[0]
            return p["pathogen"], p["prob"], cnn.estimate_lesion_ratio(im)
        c1.success("Survol avec le vrai CNN sur des images PlantVillage.")
    else:
        cnn_fn = None
        c1.info("CNN simulé (97 % de précision) — entraînez le CNN et exportez des "
                "échantillons (notebook 04) pour utiliser le vrai modèle.")

    field = sp.simulate_field(n_foci=n_foci, seed=int(seed))
    scan = sp.scan_field(field, cnn_fn, samples if use_real else None, seed=int(seed))
    plan = sp.build_spray_plan(scan, tree, {"wind_kmh": wind, "rain_forecast_mm": rain,
                                            "humidity_pct": hum}, stage=stage, field_ha=field_ha)
    impact = sp.yield_impact(plan["zones"], baseline, stage)
    s = plan["summary"]

    c2.pyplot(sp.plot_field_maps(plan))
    m = c2.columns(4)
    m[0].metric("Foyers détectés", s["nb_foyers"])
    m[1].metric("Surface traitée", f"{s['surface_traitee_pct']:.0f} %")
    m[2].metric("Produit épandu", f"{s['volume_bouillie_L']:.1f} L",
                f"−{s['economie_produit_pct']:.0f} % vs plein champ", delta_color="inverse")
    m[3].metric("Trajet drone", f"{s['trajet_drone_m']:.0f} m")
    m = c2.columns(3)
    m[0].metric("Rendement sans traitement", f"{impact['rendement_sans_traitement_t_ha']:.2f} t/ha",
                f"−{impact['perte_sans_traitement_pct']:.1f} %", delta_color="inverse")
    m[1].metric("Rendement avec le plan", f"{impact['rendement_avec_plan_t_ha']:.2f} t/ha")
    m[2].metric("Production sauvée", f"{impact['perte_evitee_t_ha'] * field_ha:.2f} t")
    with c2.expander("Détail par zone"):
        st.dataframe(plan["zones"][["row", "col", "true_pathogen", "pred_pathogen", "cnn_confidence",
                                    "severity", "infected_neighbors", "expected_loss_pct", "action"]]
                     .round(3), hide_index=True)
