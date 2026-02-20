# Speech Emotion Recognition

This project builds an end-to-end speech emotion recognition system.

## Dataset

This project uses the **RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)** dataset.

- Contains emotional speech recordings from 24 actors
- Emotions include: neutral, calm, happy, sad, angry, fearful, disgust, surprised, boredom
- Audio files are in WAV format

Note: The dataset is not included in this repository due to size limitations. Please download it separately and place it inside the `data/` folder before training.

## Features
- MFCC feature extraction
- Random Forest classifier
- Model training and evaluation
- Streamlit web interface for emotion prediction

## How to Run

1. Install dependencies:
   pip install -r requirements.txt

2. Run the application:
   streamlit run app.py