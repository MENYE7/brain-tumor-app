"""IA Neurologie — classification de tumeurs cérébrales sur IRM (version Streamlit).

À héberger sur Hugging Face Spaces, Render, Railway ou Google Cloud Run
(Streamlit a besoin d'un serveur permanent : il ne tourne pas sur Vercel).
"""
import json
import os

import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageOps

from model_def import ModelWithCAM, load_checkpoint

MODEL_PATH = os.getenv("MODEL_PATH", "model/brain_tumor_model.pth")
META_PATH = os.getenv("META_PATH", "model/meta.json")
# Ordre des sorties du modèle. ⚠️ À vérifier : si le modèle a été entraîné avec
# torchvision ImageFolder, l'ordre est alphabétique (glioma, meningioma, notumor, pituitary).
DEFAULT_CLASSES = ["Glioma", "Meningioma", "Pituitary", "No Tumor"]
LABELS_FR = {"Glioma": "Gliome", "Meningioma": "Méningiome",
             "Pituitary": "Tumeur hypophysaire", "No Tumor": "Absence de tumeur"}
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
LOW_CONFIDENCE = 0.6
COLOR_THRESHOLD = 0.08

st.set_page_config(page_title="IA Neurologie", page_icon="🧠", layout="centered")
torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))


@st.cache_resource(show_spinner="Chargement du modèle…")
def load():
    model, arch, ck_classes, img_size = load_checkpoint(MODEL_PATH)
    classes = ck_classes
    if classes is None and os.path.exists(META_PATH):
        with open(META_PATH, encoding="utf-8") as f:
            classes = json.load(f).get("classes")
    return ModelWithCAM(model, arch).eval(), classes or DEFAULT_CLASSES, img_size, arch


def preprocess(rgb: np.ndarray, size: int) -> torch.Tensor:
    """Identique à la validation : Resize (OpenCV bilinéaire) + Normalize ImageNet."""
    x = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0)


def colorfulness(rgb: np.ndarray) -> float:
    return float((rgb.max(axis=2).astype(np.int16) - rgb.min(axis=2)).mean() / 255.0)


def overlay_cam(rgb: np.ndarray, cam: np.ndarray, alpha: float) -> np.ndarray:
    cam = cam / cam.max() if cam.max() > 0 else cam
    cam = cv2.resize(cam.astype(np.float32), (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_CUBIC).clip(0, 1)
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_TURBO)[:, :, ::-1]
    w = (alpha * cam ** 1.2)[..., None]
    return (rgb * (1 - w) + heat * w).astype(np.uint8)


def fr(name: str) -> str:
    return LABELS_FR.get(name, name)


# ---------------- Interface ----------------
st.title("🧠 Assistant IA — Tumeurs cérébrales")
st.caption("Classification d'IRM cérébrales · Projet IA Neurologie")

try:
    model, CLASSES, IMG_SIZE, ARCH = load()
except FileNotFoundError:
    st.error(f"Modèle introuvable : `{MODEL_PATH}`. Placez `brain_tumor_model.pth` dans le dossier `model/`.")
    st.stop()

uploaded = st.file_uploader("Choisir une IRM (PNG/JPG)", type=["png", "jpg", "jpeg"])

if uploaded is not None:
    try:
        image = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
    except Exception:
        st.error("Impossible de lire cette image.")
        st.stop()
    rgb = np.array(image)

    if st.button("🔍 Analyser l'image", type="primary", width="stretch"):
        with st.spinner("Analyse en cours…"):
            with torch.no_grad():
                logits, cams = model(preprocess(rgb, IMG_SIZE))
            st.session_state["result"] = {
                "name": uploaded.name,
                "probs": torch.softmax(logits, 1)[0].numpy(),
                "cams": cams[0].numpy(),
            }

    res = st.session_state.get("result")
    if res and res["name"] == uploaded.name:
        probs, cams = res["probs"], res["cams"]
        top = int(probs.argmax())
        c1, c2 = st.columns([3, 2])
        c1.metric("Classe la plus probable", fr(CLASSES[top]))
        c2.metric("Probabilité", f"{probs[top] * 100:.1f} %")

        if colorfulness(rgb) > COLOR_THRESHOLD:
            st.warning("Cette image est en couleur : elle ne ressemble pas à une IRM. "
                       "Le résultat n'a probablement aucun sens.")
        entropy = float(-(probs * np.log(probs + 1e-12)).sum() / np.log(len(probs)))
        if probs[top] < LOW_CONFIDENCE or entropy > 0.6:
            st.warning("Confiance faible : le modèle hésite entre plusieurs classes.")

        st.subheader("Probabilités détaillées")
        for i in np.argsort(-probs):
            st.progress(float(probs[i]), text=f"{fr(CLASSES[i])} — {probs[i] * 100:.1f} %")

        st.subheader("Carte d'attention (Grad-CAM)")
        cc1, cc2 = st.columns(2)
        k = cc1.selectbox("Classe", range(len(CLASSES)), index=top, format_func=lambda i: fr(CLASSES[i]))
        a = cc2.slider("Opacité", 0.1, 0.9, 0.5, 0.05)
        st.image(overlay_cam(rgb, cams[k], a), width="stretch",
                 caption="Zones ayant le plus influencé le modèle (pas une segmentation de la tumeur).")
    else:
        st.image(image, caption="Image transmise", width="stretch")

st.warning("⚠️ Outil à visée pédagogique et de recherche. Ce n'est pas un dispositif médical : "
           "il ne remplace en aucun cas le diagnostic d'un professionnel de santé.")

with st.sidebar:
    st.title("À propos")
    st.write("Développé par Georges MENYE BIBI.")
    st.write(f"Modèle : {ARCH} · entrée {IMG_SIZE}×{IMG_SIZE}")
    st.write("Explicabilité : Grad-CAM exact sur la dernière couche convolutionnelle.")
