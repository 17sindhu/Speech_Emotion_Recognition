import sys
import pickle
from feature_extraction import extract_features

model = pickle.load(open("models/emotion_model.pkl", "rb"))

file_path = sys.argv[1]

features = extract_features(file_path)

prediction = model.predict([features])

print("Predicted Emotion:", prediction[0])
