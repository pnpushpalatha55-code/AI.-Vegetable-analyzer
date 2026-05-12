import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os

# Load the trained model
MODEL_PATH = "fressness_model.h5"
model = load_model(MODEL_PATH)


# Define image size
IMG_SIZE = 128

# Get class labels from training generator (manually list them if needed)
class_labels = [
    "Fresh Apple", "Fresh Banana", "Fresh Orange",
    "Rotten Apple", "Rotten Banana", "Rotten Orange"
]

st.title("🥦 AI Vegetable & Fruit Freshness Detector")

uploaded_file = st.file_uploader("Upload an image of fruit/vegetable", type=["jpg","png","jpeg"])

if uploaded_file is not None:
    # Save uploaded file temporarily
    temp_path = "temp.jpg"
    with open(temp_path, "wb") as f:
        f.write(uploaded_file.read())

    # Preprocess image
    img = image.load_img(temp_path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    prediction = model.predict(img_array)
    pred_class = np.argmax(prediction)
    confidence = np.max(prediction) * 100
    result = class_labels[pred_class]

    # Show image and result
    st.image(temp_path, caption=f"Prediction: {result}", use_column_width=True)
    st.success(f"✅ This looks like: {result}")

