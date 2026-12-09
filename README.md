# 🌿 AI Plant Doctor for Future Farming

## About the Project
AI Plant Doctor is a Python-based application that uses Deep Learning to identify possible plant diseases from leaf images.

Users can upload a leaf image and get an AI-generated disease prediction, confidence score, and suggested action.

## Features
- Upload plant leaf images.
- Detect possible plant diseases using a CNN model.
- Display top 3 predictions.
- Show prediction confidence.
- Provide suggested actions for plant care.

## Technologies Used
- Python
- TensorFlow
- CNN
- Streamlit
- NumPy
- Pillow
- PlantVillage Dataset

## Model Information
- Dataset: PlantVillage
- Number of classes: 38
- Image size: 128 × 128
- Validation Accuracy: 90.55%

## How to Run the Project
1. Clone this repository.
2. Install dependencies:
   `pip install streamlit tensorflow numpy pillow`
3. Run:
   `streamlit run app.py`

## Important Note
This project provides AI-based predictions for educational purposes. Predictions are not confirmed agricultural diagnoses. Consult an agricultural expert for proper assessment.

## Project Status
Developed as a college Python project.
