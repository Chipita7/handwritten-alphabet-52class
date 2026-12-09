import numpy as np
import json
import streamlit as st
import tensorflow as 
from PIL import Image, ImageOps, ImageFilter
from huggingface_hub import hf_hub_download

st.set_page_config(page_title="52-Class Alphabet Recognition", layout="centered")

HF_REPO_ID = "Chipita/emnist-52class-alphabet-cnn"
MODEL_FILENAME = "baseline_cnn_52class.keras"
MAPPING_FILENAME = "class_mapping.json"

@st.cache_resource
def load_model_and_mapping():
    model_path = hf_hub_download(repo_id=HF_REPO_ID, filename=MODEL_FILENAME)
    mapping_path = hf_hub_download(repo_id=HF_REPO_ID, filename=MAPPING_FILENAME)
    model = tf.keras.models.load_model(model_path)
    with open(mapping_path, "r", encoding="utf-8") as f:
        idx_to_char = {int(k): v for k, v in json.load(f).items()}
    return model, idx_to_char

def preprocess_image(pil_img):
    gray = ImageOps.grayscale(pil_img)
    arr = np.array(gray, dtype=np.float32)

    # Auto-invert if the image has a light background (dark ink on white paper)
    border_mean = np.mean([arr[0, :].mean(), arr[-1, :].mean(), arr[:, 0].mean(), arr[:, -1].mean()])
    if border_mean > 127:
        gray = ImageOps.invert(gray)

    resized = gray.resize((28, 28), Image.Resampling.BILINEAR)
    tensor = np.array(resized, dtype=np.float32).reshape(1, 28, 28, 1)
    return resized, tensor

st.title("52-Class Handwritten English Alphabet Recognition")
st.write("Upload an image of a single handwritten English letter (**A–Z** or **a–z**) to classify it.")

with st.spinner("Loading model from Hugging Face Hub..."):
    model, idx_to_char = load_model_and_mapping()

uploaded_file = st.file_uploader("Upload a character image (PNG, JPG, JPEG)", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    processed_preview, input_tensor = preprocess_image(image)

    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption="Uploaded Image", use_container_width=True)
    with col2:
        st.image(processed_preview, caption="Preprocessed (28×28 EMNIST Format)", use_container_width=True)

    probs = model.predict(input_tensor, verbose=0)[0]
    top_indices = np.argsort(probs)[::-1][:5]

    best_idx = int(top_indices[0])
    best_char = idx_to_char[best_idx]
    best_case = "Uppercase Letter" if best_idx < 26 else "Lowercase Letter"
    best_conf = float(probs[best_idx]) * 100.0

    st.subheader(f"Prediction: `{best_char}` ({best_case})")
    st.metric("Confidence (Softmax Probability)", f"{best_conf:.2f}%")

    st.write("**Top-5 Predictions:**")
    top5_data = {
        f"{idx_to_char[int(i)]} ({'Upper' if int(i) < 26 else 'Lower'})": float(probs[int(i)]) * 100.0
        for i in top_indices
    }
    st.bar_chart(top5_data)
