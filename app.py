import numpy as np
import json
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps, ImageFilter
from huggingface_hub import hf_hub_download

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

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
    # 1. Convert to grayscale
    gray = ImageOps.grayscale(pil_img)
    arr = np.array(gray, dtype=np.float32)

    # 2. Auto-invert if the image has a light background (dark ink on white paper)
    border_mean = np.mean([arr[0, :].mean(), arr[-1, :].mean(), arr[:, 0].mean(), arr[:, -1].mean()])
    if border_mean > 127:
        gray = ImageOps.invert(gray)

    # 2.5 Trim 3% off outer edges to remove screenshot borders/frames
    w_orig, h_orig = gray.size
    margin_x, margin_y = int(w_orig * 0.03), int(h_orig * 0.03)
    if margin_x > 0 and margin_y > 0:
        gray = gray.crop((margin_x, margin_y, w_orig - margin_x, h_orig - margin_y))

    # 3. Stretch contrast and remove faint paper/shadow noise for accurate cropping
    arr = np.array(gray, dtype=np.float32)
    if arr.max() > arr.min():
        arr = (arr - arr.min()) / (arr.max() - arr.min()) * 255.0
    arr[arr < 45] = 0
    cleaned = Image.fromarray(arr.astype(np.uint8))

    # 4. Tight bounding-box crop around the letter
    bbox = cleaned.getbbox()
    if bbox:
        cleaned = cleaned.crop(bbox)

    # 5. Pad to a square so the letter keeps its natural aspect ratio
    w, h = cleaned.size
    max_side = max(w, h)
    square = Image.new("L", (max_side, max_side), color=0)
    square.paste(cleaned, ((max_side - w) // 2, (max_side - h) // 2))

    # 6. Gently thicken strokes so inner details (like the bar in 'B') survive downscaling
    img_64 = square.resize((64, 64), Image.Resampling.LANCZOS)
    img_64 = img_64.filter(ImageFilter.MaxFilter(3))

    # 7. Resize to 20x20 and center on a 28x28 black canvas (EMNIST standard)
    img_20 = img_64.resize((20, 20), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (28, 28), color=0)
    canvas.paste(img_20, (4, 4))

    # 8. Reshape to (1, 28, 28, 1) keeping the same 0-255 scale your model expects
    tensor = np.array(canvas, dtype=np.float32).reshape(1, 28, 28, 1)
    return canvas, tensor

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

    # Case-Ambiguity Detector: flags when Top-1 and Top-2 are the same letter in different cases
    second_idx = int(top_indices[1])
    second_char = idx_to_char[second_idx]
    second_conf = float(probs[second_idx]) * 100.0

    if best_char.lower() == second_char.lower() and second_conf >= 10.0:
        st.info(
            f"**Case Ambiguity Detected:** `{best_char}` ({best_conf:.1f}%) vs. "
            f"`{second_char}` ({second_conf:.1f}%). Isolated 28×28 scaling removes relative height cues."
        )

    st.write("**Top-5 Predictions:**")
    top5_data = {
        f"{idx_to_char[int(i)]} ({'Upper' if int(i) < 26 else 'Lower'})": float(probs[int(i)]) * 100.0
        for i in top_indices
    }
    st.bar_chart(top5_data)
