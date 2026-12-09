
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(
    page_title="AI Plant Doctor",
    page_icon="🌿",
    layout="centered"
)

class_names = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry___healthy",
    "Cherry___Powdery_mildew",
    "Corn___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn___Common_rust",
    "Corn___healthy",
    "Corn___Northern_Leaf_Blight",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___healthy",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___healthy",
    "Potato___Late_blight",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___healthy",
    "Strawberry___Leaf_scorch",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___healthy",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus"
]

@st.cache_resource
def load_plant_model():
    return tf.keras.models.load_model("plant_doctor_model.keras")

st.title("🌿 AI Plant Doctor")
st.subheader("AI-powered Plant Disease Detection")

st.write(
    "Upload a plant leaf image to check for possible diseases."
)

try:
    model = load_plant_model()
    st.success("AI Model loaded successfully!")
except Exception as e:
    st.error("Model could not be loaded. Check that plant_doctor_model.keras is in this folder.")
    st.stop()

uploaded_file = st.file_uploader(
    "Upload a leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Plant Image", use_container_width=True)

    if st.button("Detect Plant Disease"):
        with st.spinner("Analyzing plant image..."):
            resized_image = image.resize((128, 128))
            image_array = np.array(resized_image) / 255.0
            image_array = np.expand_dims(image_array, axis=0)

            predictions = model.predict(image_array, verbose=0)[0]

            top_indices = np.argsort(predictions)[-3:][::-1]

            predicted_index = top_indices[0]
            disease = class_names[predicted_index]
            confidence = float(predictions[predicted_index]) * 100

        st.divider()
        st.subheader("🔍 Detection Result")

        st.write("**Predicted Class:**", disease.replace("___", " - ").replace("_", " "))

        st.metric("Model Confidence", f"{confidence:.2f}%")

        if "healthy" in disease.lower():
            st.success("The model classified this leaf as healthy.")
            st.info("Continue regular plant monitoring.")
        else:
            st.warning("Possible plant disease detected.")
            st.info(
                "Consider isolating the affected plant if appropriate "
                "and consult an agricultural expert."
            )

        st.subheader("Top 3 Predictions")

        for index in top_indices:
            st.write(
                f"{class_names[index].replace('___', ' - ')}: "
                f"{predictions[index] * 100:.2f}%"
            )

        st.caption(
            "Note: This is an AI prediction, not a confirmed diagnosis. "
            "Results may be less reliable for images outside the training dataset."
        )
