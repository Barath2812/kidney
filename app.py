# ============================================================
# 🧬 Kidney Renal Cell Carcinoma (H&E) — Streamlit App
# ============================================================

import streamlit as st
import numpy as np
import tensorflow as tf
import cv2
from PIL import Image
import os

# ============================================================
# ⚙️ CONFIG
# ============================================================
st.set_page_config(
    page_title="Kidney RCC Classification",
    layout="centered"
)

MODEL_PATH = "Kidney_RCC_EfficientNet_FINAL.keras"  # or .h5
IMG_SIZE = (224, 224)

CLASS_NAMES = [
    "grade0",
    "grade1",
    "grade2",
    "grade3",
    "grade4"
]

# ============================================================
# 📦 LOAD MODEL (CACHED)
# ============================================================
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False,
        safe_mode=False
    )
    return model

model = load_model()

# EfficientNet preprocessing
preprocess = tf.keras.applications.efficientnet.preprocess_input

# ============================================================
# 🖼 IMAGE PREPROCESS
# ============================================================
def preprocess_image(image):
    image = np.array(image)
    image = cv2.resize(image, IMG_SIZE)
    image = preprocess(image.astype(np.float32))
    image = np.expand_dims(image, axis=0)
    return image

# ============================================================
# 🧠 UI
# ============================================================
st.title("🧬 Kidney Renal Cell Carcinoma (H&E)")
st.markdown(
    """
    **Deep Learning–based grading of kidney histopathology images**

    - Model: **EfficientNetB0**
    - Classes: **grade0 – grade4**
    - Dataset: **KMC Kidney Histopathology**
    """
)

uploaded_file = st.file_uploader(
    "Upload Kidney Histopathology Image",
    type=["jpg", "jpeg", "png"]
)

# ============================================================
# 🔍 PREDICTION
# ============================================================
if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    with st.spinner("Analyzing image..."):
        img_tensor = preprocess_image(image)
        preds = model.predict(img_tensor, verbose=0)[0]

        pred_idx = int(np.argmax(preds))
        pred_label = CLASS_NAMES[pred_idx]
        confidence = preds[pred_idx] * 100

    st.success(f"### 🧪 Predicted Grade: **{pred_label.upper()}**")
    st.info(f"**Confidence:** {confidence:.2f}%")

    # --------------------------------------------------------
    # 📊 CLASS PROBABILITIES
    # --------------------------------------------------------
    st.subheader("Prediction Probabilities")
    for i, cls in enumerate(CLASS_NAMES):
        st.write(f"{cls.upper()}: {preds[i]*100:.2f}%")

# ============================================================
# 📌 FOOTER
# ============================================================
st.markdown("---")
st.caption("⚕️ Educational & Research Use Only")
