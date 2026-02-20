import streamlit as st
import pickle
from feature_extraction import extract_features

@st.cache_resource
def load_model():
    return pickle.load(open("models/emotion_model.pkl", "rb"))

model = load_model()

st.title("Speech Emotion Recognition")

st.write(
    "Upload a WAV audio file and the system will predict the speaker's emotion."
)

uploaded_file = st.file_uploader("Upload WAV File", type=["wav"])

if uploaded_file is not None:

    temp_path = "temp.wav"
    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    features = extract_features(temp_path)
    prediction = model.predict([features])[0]

    st.subheader("Prediction Result")
    st.write(f"Predicted Emotion: {prediction}")

else:
    st.write("Please upload a WAV file to get prediction.")