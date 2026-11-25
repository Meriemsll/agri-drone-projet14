"""
cnn_disease.py — Module 1 : classification des pathologies foliaires (CNN)
=========================================================================

Approche : apprentissage par transfert (transfer learning) avec MobileNetV2
pré-entraîné sur ImageNet. MobileNetV2 est choisi car il est léger (~3,5 M
paramètres) et donc embarquable sur un drone ou un smartphone, tout en
atteignant une très bonne précision sur PlantVillage.

Entraînement en deux phases :
    1. Base gelée, seule la tête de classification est apprise (LR = 1e-3).
    2. Fine-tuning : on dégèle les dernières couches de la base (LR = 1e-5).

Fonctions principales
---------------------
- load_plantvillage()      : charge le dataset (TFDS ou dossier Kaggle) et le
                             découpe en train / val / test.
- build_model()            : construit le réseau.
- train_model()            : entraînement deux phases + callbacks.
- evaluate_model()         : accuracy, rapport par classe, matrice de confusion.
- predict_leaf()           : prédiction top-k pour une image.
- grad_cam()               : carte d'activation expliquant la prédiction.
- estimate_lesion_ratio()  : estimation de la surface foliaire lésée (sévérité).
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

from . import config as C

# ---------------------------------------------------------------------------
# 1. Noms de classes et typologie des pathogènes
# ---------------------------------------------------------------------------

def split_class_name(class_name: str) -> tuple[str, str]:
    """'Tomato___Late_blight' -> ('Tomato', 'Late blight').

    Fonctionne avec les noms TFDS ('Corn___Common_rust') comme avec les
    noms de dossiers Kaggle ('Corn_(maize)___Common_rust_').
    """
    crop, _, disease = class_name.partition("___")
    crop = crop.split("_(")[0].split(",")[0].strip("_ ")
    disease = disease.replace("_", " ").strip()
    return crop, disease


def pathogen_type(class_name: str) -> str:
    """Associe une classe PlantVillage à une famille de pathogène.

    Cette typologie conditionne le produit à épandre (fongicide, cuivre,
    insecticide/acaricide…) dans le module 3. Le classement se fait par
    mots-clés pour être robuste aux variantes de nommage.
    """
    name = class_name.lower()
    if "healthy" in name:
        return "sain"
    if "virus" in name or "mosaic" in name or "curl" in name:
        return "viral"            # TYLCV (aleurode), ToMV (contact)
    if "bacterial" in name or "haunglongbing" in name or "greening" in name:
        return "bactérien"        # Xanthomonas, HLB (psylle)
    if "mite" in name:
        return "ravageur"         # tétranyque (acarien)
    return "fongique"             # tavelures, rouilles, mildious, oïdiums…


# ---------------------------------------------------------------------------
# 2. Chargement des données
# ---------------------------------------------------------------------------

def preprocess_image(img, img_size: int = C.IMG_SIZE):
    """Redimensionne et normalise une image pour MobileNetV2 (valeurs dans [-1, 1]).

    Utilisée à l'entraînement ET à l'inférence : c'est l'unique point de
    prétraitement du projet, ce qui évite tout décalage train/inférence.
    """
    import tensorflow as tf
    img = tf.image.resize(tf.cast(img, tf.float32), (img_size, img_size))
    return img / 127.5 - 1.0


def _augmenter():
    """Augmentation de données : simule les variations de prise de vue d'un drone
    (rotation, retournement, zoom, luminosité)."""
    import tensorflow as tf
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal_and_vertical"),
        tf.keras.layers.RandomRotation(0.15),
        tf.keras.layers.RandomZoom(0.15),
        tf.keras.layers.RandomBrightness(0.15, value_range=(-1.0, 1.0)),
    ], name="augmentation")


def _finalize(ds, training: bool, batch_size: int):
    import tensorflow as tf
    AUTOTUNE = tf.data.AUTOTUNE
    if training:
        ds = ds.shuffle(2048, seed=C.SEED)
    ds = ds.batch(batch_size)
    if training:
        aug = _augmenter()
        ds = ds.map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=AUTOTUNE)
    return ds.prefetch(AUTOTUNE)


def load_plantvillage(source: str = "tfds", data_dir: str | Path | None = None,
                      img_size: int = C.IMG_SIZE, batch_size: int = C.BATCH_SIZE,
                      max_per_class: int | None = None):
    """Charge PlantVillage et renvoie (train_ds, val_ds, test_ds, class_names).

    Parameters
    ----------
    source : "tfds" (téléchargement automatique via tensorflow-datasets, aucune
             clé Kaggle nécessaire) ou "folder" (dossier Kaggle avec un
             sous-dossier par classe, ex. .../plantvillage dataset/color).
    data_dir : dossier racine des classes si source == "folder".
    max_per_class : limite le nombre d'images par classe (tests rapides / CPU).

    Le découpage est 70 % / 15 % / 15 %, stratifié par classe et reproductible.
    """
    import tensorflow as tf

    if source == "tfds":
        import tensorflow_datasets as tfds
        splits = ["train[:70%]", "train[70%:85%]", "train[85%:]"]
        (tr, va, te), info = tfds.load("plant_village", split=splits,
                                       as_supervised=True, with_info=True)
        class_names = info.features["label"].names
        prep = lambda x, y: (preprocess_image(x, img_size), y)
        AUTOTUNE = tf.data.AUTOTUNE
        if max_per_class:   # sous-échantillonnage approximatif pour les tests
            n = max_per_class * len(class_names)
            tr, va, te = tr.take(n), va.take(n // 4), te.take(n // 4)
        tr, va, te = (d.map(prep, num_parallel_calls=AUTOTUNE) for d in (tr, va, te))
        return (_finalize(tr, True, batch_size), _finalize(va, False, batch_size),
                _finalize(te, False, batch_size), class_names)

    # --- source == "folder" : split stratifié manuel ----------------------
    root = Path(data_dir)
    class_names = sorted(p.name for p in root.iterdir() if p.is_dir())
    rng = random.Random(C.SEED)
    parts = {"train": [], "val": [], "test": []}
    for idx, cname in enumerate(class_names):
        files = sorted(str(f) for f in (root / cname).iterdir()
                       if f.suffix.lower() in {".jpg", ".jpeg", ".png"})
        rng.shuffle(files)
        if max_per_class:
            files = files[:max_per_class]
        n_te = max(1, int(len(files) * C.TEST_SPLIT))
        n_va = max(1, int(len(files) * C.VAL_SPLIT))
        parts["test"] += [(f, idx) for f in files[:n_te]]
        parts["val"] += [(f, idx) for f in files[n_te:n_te + n_va]]
        parts["train"] += [(f, idx) for f in files[n_te + n_va:]]

    def make(pairs, training):
        paths = [p for p, _ in pairs]
        labels = [l for _, l in pairs]
        ds = tf.data.Dataset.from_tensor_slices((paths, labels))

        def load(path, label):
            img = tf.io.decode_image(tf.io.read_file(path), channels=3,
                                     expand_animations=False)
            return preprocess_image(img, img_size), label
        ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE)
        return _finalize(ds, training, batch_size)

    return (make(parts["train"], True), make(parts["val"], False),
            make(parts["test"], False), class_names)


def load_plantvillage_auto(max_per_class: int | None = None, **kw):
    """Choisit automatiquement la source de PlantVillage, dans cet ordre :

    1. dossier local data/plantvillage/color (un sous-dossier par classe) ;
    2. tensorflow-datasets ;
    3. copie Kaggle via kagglehub.

    Renvoie (train_ds, val_ds, test_ds, class_names, source). Le découpage
    est déterministe : le notebook 04 retrouve exactement le même jeu de test.
    """
    local = C.DATA_DIR / "plantvillage" / "color"
    if local.is_dir() and any(local.iterdir()):
        return (*load_plantvillage("folder", local, max_per_class=max_per_class, **kw), str(local))
    try:
        return (*load_plantvillage("tfds", max_per_class=max_per_class, **kw), "tfds")
    except Exception as e:  # pas d'accès à TFDS : repli sur Kaggle
        print("TFDS indisponible -> Kaggle :", e)
    import kagglehub
    root = Path(kagglehub.dataset_download("abdallahalidev/plantvillage-dataset"))
    color = next(p for p in root.rglob("color") if p.is_dir())
    return (*load_plantvillage("folder", color, max_per_class=max_per_class, **kw), str(color))


# ---------------------------------------------------------------------------
# 3. Modèle
# ---------------------------------------------------------------------------

def build_model(num_classes: int, img_size: int = C.IMG_SIZE,
                weights: str | None = "imagenet"):
    """MobileNetV2 (sans tête) + GlobalAveragePooling + Dropout + Dense softmax.

    Le modèle est construit « à plat » (pas de sous-modèle imbriqué) afin que
    Grad-CAM puisse accéder directement à la dernière couche convolutive
    ('out_relu').
    """
    import tensorflow as tf
    base = tf.keras.applications.MobileNetV2(
        input_shape=(img_size, img_size, 3), include_top=False, weights=weights)
    for layer in base.layers:
        layer.trainable = False
    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(base.output)
    x = tf.keras.layers.Dropout(0.3, name="dropout")(x)
    out = tf.keras.layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    model = tf.keras.Model(base.input, out, name="mobilenetv2_plantvillage")
    model.compile(optimizer=tf.keras.optimizers.Adam(C.CNN_LR_HEAD),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def _unfreeze(model, fine_tune_at: int):
    """Dégèle les couches convolutives d'indice >= fine_tune_at.
    Les BatchNormalization restent gelées (bonne pratique en fine-tuning)."""
    import tensorflow as tf
    for i, layer in enumerate(model.layers):
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
        elif i >= fine_tune_at:
            layer.trainable = True
    model.compile(optimizer=tf.keras.optimizers.Adam(C.CNN_LR_FINE),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])


def train_model(model, train_ds, val_ds, epochs_head: int = C.CNN_EPOCHS_HEAD,
                epochs_fine: int = C.CNN_EPOCHS_FINE,
                fine_tune_at: int = C.CNN_FINE_TUNE_AT,
                save_path: Path = C.CNN_MODEL_PATH):
    """Entraînement en deux phases. Renvoie l'historique fusionné (dict)."""
    import tensorflow as tf
    cbs = [
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3,
                                         restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(str(save_path), monitor="val_accuracy",
                                           save_best_only=True),
    ]
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=epochs_head, callbacks=cbs)
    history = {k: list(v) for k, v in h1.history.items()}
    if epochs_fine > 0:
        _unfreeze(model, fine_tune_at)
        h2 = model.fit(train_ds, validation_data=val_ds,
                       epochs=epochs_head + epochs_fine,
                       initial_epoch=len(history["loss"]), callbacks=cbs)
        for k, v in h2.history.items():
            history[k] += list(v)
    model.save(save_path)
    return history


def save_class_names(class_names, path: Path = C.CNN_CLASSES_PATH):
    Path(path).write_text(json.dumps(list(class_names), ensure_ascii=False, indent=1))


def load_trained(model_path: Path = C.CNN_MODEL_PATH,
                 classes_path: Path = C.CNN_CLASSES_PATH):
    import tensorflow as tf
    model = tf.keras.models.load_model(model_path)
    class_names = json.loads(Path(classes_path).read_text())
    return model, class_names


# ---------------------------------------------------------------------------
# 4. Évaluation
# ---------------------------------------------------------------------------

def evaluate_model(model, test_ds, class_names, out_dir: Path = C.RESULTS_DIR):
    """Calcule accuracy, F1 macro, rapport par classe et matrice de confusion.

    Sauvegarde : results/cnn_metrics.json et results/cnn_confusion_matrix.png.
    """
    import matplotlib
    import matplotlib.pyplot as plt
    from sklearn.metrics import (accuracy_score, classification_report,
                                 confusion_matrix, f1_score)
    y_true, y_pred = [], []
    for x, y in test_ds:
        y_true.extend(np.asarray(y).tolist())
        y_pred.extend(np.argmax(model.predict(x, verbose=0), axis=1).tolist())
    labels = list(range(len(class_names)))
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", labels=labels,
                                   zero_division=0)),
        "n_test": len(y_true),
        "per_class": classification_report(y_true, y_pred, labels=labels,
                                           target_names=class_names,
                                           output_dict=True, zero_division=0),
    }
    # Précision « binaire » malade / sain : c'est elle qui compte pour la
    # détection de foyers, même si le diagnostic exact se trompe d'espèce.
    sick = lambda i: pathogen_type(class_names[i]) != "sain"
    metrics["accuracy_sick_vs_healthy"] = float(np.mean(
        [sick(a) == sick(b) for a, b in zip(y_true, y_pred)]))

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cnn_metrics.json").write_text(json.dumps(metrics, indent=1, ensure_ascii=False))

    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")
    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(cm, cmap="Greens", vmin=0, vmax=1)
    short = [f"{c} – {d}"[:32] for c, d in map(split_class_name, class_names)]
    ax.set_xticks(labels, short, rotation=90, fontsize=7)
    ax.set_yticks(labels, short, fontsize=7)
    ax.set_xlabel("Classe prédite"); ax.set_ylabel("Classe réelle")
    ax.set_title("Matrice de confusion normalisée — CNN PlantVillage")
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout(); fig.savefig(out_dir / "cnn_confusion_matrix.png", dpi=130)
    plt.close(fig)
    return metrics


def plot_history(history: dict, out_path: Path = C.RESULTS_DIR / "cnn_training_curves.png"):
    """Courbes accuracy / loss train vs validation."""
    import matplotlib
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key in zip(axes, ["accuracy", "loss"]):
        ax.plot(history[key], label="train")
        ax.plot(history[f"val_{key}"], label="validation")
        ax.set_title(key); ax.set_xlabel("époque"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out_path, dpi=130); plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Inférence, explicabilité et sévérité
# ---------------------------------------------------------------------------

def predict_leaf(model, image: np.ndarray, class_names, top_k: int = 3):
    """Prédit la pathologie d'une image RGB (H, W, 3) uint8.

    Renvoie une liste de dicts triée par probabilité décroissante :
    {class, crop, disease, pathogen, prob}.
    """
    import tensorflow as tf
    x = preprocess_image(tf.convert_to_tensor(image[..., :3]), model.input_shape[1])[None]
    probs = model.predict(x, verbose=0)[0]
    order = np.argsort(probs)[::-1][:top_k]
    out = []
    for i in order:
        crop, disease = split_class_name(class_names[i])
        out.append({"class": class_names[i], "crop": crop, "disease": disease,
                    "pathogen": pathogen_type(class_names[i]), "prob": float(probs[i])})
    return out


def grad_cam(model, image: np.ndarray, class_index: int | None = None,
             layer_name: str = "out_relu") -> np.ndarray:
    """Grad-CAM (Selvaraju et al., 2017) : carte de chaleur [0, 1] indiquant
    les zones de la feuille qui ont motivé la décision du réseau.
    Utile dans le rapport pour vérifier que le modèle regarde bien les lésions
    et non le fond de l'image."""
    import tensorflow as tf
    x = preprocess_image(tf.convert_to_tensor(image[..., :3]), model.input_shape[1])[None]
    grad_model = tf.keras.Model(model.input,
                                [model.get_layer(layer_name).output, model.output])
    with tf.GradientTape() as tape:
        conv, preds = grad_model(x)
        if class_index is None:
            class_index = int(tf.argmax(preds[0]))
        score = preds[:, class_index]
    grads = tape.gradient(score, conv)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv[0] * weights, axis=-1)).numpy()
    cam = cam / (cam.max() + 1e-8)
    cam = tf.image.resize(cam[..., None], image.shape[:2]).numpy()[..., 0]
    return cam


def estimate_lesion_ratio(image: np.ndarray) -> float:
    """Estime la fraction de la feuille couverte de lésions (sévérité 0–1).

    Méthode classique de segmentation couleur dans l'espace HSV :
    - pixels « feuille » = assez saturés (on exclut le fond gris/blanc/noir) ;
    - parmi eux, « tissu sain » = teinte verte (≈ 65°–170°, du vert-jaune au vert-bleuté) ;
    - « lésion » = reste de la feuille (jaune, brun, noir, blanc-oïdium).

    C'est une heuristique (PlantVillage ne fournit pas d'annotation de
    sévérité) ; elle sert uniquement de variable d'entrée au module 3.
    """
    import matplotlib.colors as mcolors
    hsv = mcolors.rgb_to_hsv(np.asarray(image, dtype=np.float32)[..., :3] / 255.0)
    h, s, v = hsv[..., 0] * 360, hsv[..., 1], hsv[..., 2]
    leaf = (s > 0.18) & (v > 0.12)
    if leaf.sum() < 50:
        return 0.0
    green = leaf & (h >= 65) & (h <= 170)
    return float(1.0 - green.sum() / leaf.sum())
