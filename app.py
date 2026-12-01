import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(page_title="Deepfake Face Detector", page_icon="🔍")
st.title("Deepfake Detection of Face Images")
st.write("Upload one face image. The trained CNN model predicts REAL or FAKE.")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("deepfake_model.keras")

uploaded = st.file_uploader("Choose a face image", type=["jpg", "jpeg", "png"])

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded image", use_container_width=True)

    if st.button("Detect Deepfake"):
        try:
            model = load_model()
            image = image.resize((128, 128))
            x = np.expand_dims(np.array(image).astype("float32"), axis=0)
            p_real = float(model.predict(x, verbose=0)[0][0])

            if p_real > 0.5:
                label = "REAL"
                confidence = p_real
            else:
                label = "FAKE"
                confidence = 1 - p_real

            st.subheader(f"Prediction: {label}")
            st.write(f"Confidence: {confidence:.1%}")
            st.progress(confidence)
            st.caption("This is an AI prediction, not proof. Results depend on the training dataset.")
        except Exception as e:
            st.error(f"Could not load the model: {e}")
            st.info("Run train.py first to create deepfake_model.keras.")
else:
    st.info("Upload a JPG or PNG face image to begin.")
