import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from matplotlib import colormaps
from data import IMG_SIZE
from gradcam import gradcam, threshold

st.title("Pneumonia Detector")
st.warning("Learning project only. Not for medical diagnosis.")

file = st.file_uploader("Upload a chest X-ray", type=["jpg", "jpeg", "png"])
if file:
    img = np.array(Image.open(file).convert("RGB"))
    img = tf.image.resize(img, IMG_SIZE)
    cam, p = gradcam(img)

    if p >= threshold:
        st.error(f"Prediction: PNEUMONIA (score {p:.2f})")
    else:
        st.success(f"Prediction: NORMAL (score {p:.2f})")
    st.caption(f"Scores of {threshold:.2f} or higher count as pneumonia.")

    base = img.numpy() / 255
    heat = colormaps["jet"](cam)[..., :3]
    left, right = st.columns(2)
    left.image(base, caption="X-ray")
    right.image(0.65 * base + 0.35 * heat, caption="Grad-CAM")