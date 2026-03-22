import librosa
import numpy as np
import pickle
from tensorflow.keras.models import load_model

# Load model
model = load_model("models/model.h5")

with open("models/label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

def extract_features(file_path):
    audio, sr = librosa.load(file_path, duration=3, offset=0.5)
    mfcc = np.mean(librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40).T, axis=0)
    return mfcc.reshape(1, -1)

file_path = "tests/test1.wav"

print(f"Processing file: {file_path}")

features = extract_features(file_path)

prediction = model.predict(features)

predicted_label = np.argmax(prediction)
confidence = np.max(prediction)

emotion = le.inverse_transform([predicted_label])[0]

print(f"\n🎯 Emotion: {emotion}")
print(f"Confidence: {confidence*100:.2f}%")