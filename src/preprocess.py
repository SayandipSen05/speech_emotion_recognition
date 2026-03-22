import os
import numpy as np
import librosa

emotion_map = {
    "01": "Neutral",
    "02": "Calm",
    "03": "Happy",
    "04": "Sad",
    "05": "Angry",
    "06": "Fearful",
    "07": "Disgust",
    "08": "Surprised"
}

def extract_features(file_path):
    audio, sr = librosa.load(file_path, duration=3, offset=0.5)

    # Normalize audio
    if np.max(np.abs(audio)) != 0:
        audio = audio / np.max(np.abs(audio))

    # MFCC
    mfcc = np.mean(librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40).T, axis=0)

    # Chroma
    chroma = np.mean(librosa.feature.chroma_stft(y=audio, sr=sr).T, axis=0)

    # Mel Spectrogram
    mel = np.mean(librosa.feature.melspectrogram(y=audio, sr=sr).T, axis=0)

    return np.hstack([mfcc, chroma, mel])


def load_data(data_path):
    X, y = [], []

    for root, _, files in os.walk(data_path):
        for file in files:
            if file.endswith(".wav"):
                file_path = os.path.join(root, file)

                emotion = file.split("-")[2]
                label = emotion_map[emotion]

                features = extract_features(file_path)

                X.append(features)
                y.append(label)

    return np.array(X), np.array(y)