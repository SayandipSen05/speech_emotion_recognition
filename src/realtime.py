import sounddevice as sd
import numpy as np
import librosa
import pickle
from tensorflow.keras.models import load_model

MODEL_PATH = "../models/model.h5"

model = load_model(MODEL_PATH)

with open("../models/label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

with open("../models/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

def extract_features(audio, sr=22050):
    if np.max(np.abs(audio)) != 0:
        audio = audio / np.max(np.abs(audio))

    mfcc = np.mean(librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40).T, axis=0)
    chroma = np.mean(librosa.feature.chroma_stft(y=audio, sr=sr).T, axis=0)
    mel = np.mean(librosa.feature.melspectrogram(y=audio, sr=sr).T, axis=0)

    features = np.hstack([mfcc, chroma, mel])
    features = scaler.transform([features])

    return features

print("🎤 Real-Time Detection Started...")

while True:
    print("Recording...")

    duration = 3
    sr = 22050

    audio = sd.rec(int(duration * sr), samplerate=sr, channels=1)
    sd.wait()

    audio = audio.flatten()

    features = extract_features(audio, sr)

    pred = model.predict(features, verbose=0)

    label = np.argmax(pred)
    confidence = np.max(pred)

    emotion = le.inverse_transform([label])[0]

    print(f"\n🎯 Emotion: {emotion}")
    print(f"Confidence: {confidence*100:.2f}%\n")