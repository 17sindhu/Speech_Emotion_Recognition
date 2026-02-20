import os
import numpy as np
from feature_extraction import extract_features

DATA_PATH = "data"

emotion_map = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
    "09": "boredom"
}

features = []
labels = []

for root, dirs, files in os.walk(DATA_PATH):
    for file in files:
        if file.endswith(".wav"):
            file_path = os.path.join(root, file)
            emotion_code = file.split("-")[2]
            emotion = emotion_map.get(emotion_code)

            feature = extract_features(file_path)

            features.append(feature)
            labels.append(emotion)

X = np.array(features)
y = np.array(labels)

print("Total samples:", len(X))
