import os
import pickle
import numpy as np
from preprocess import load_data
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tensorflow.keras.models import load_model

MODEL_PATH = "../models/model.h5"
ENCODER_PATH = "../models/label_encoder.pkl"
SCALER_PATH = "../models/scaler.pkl"
DATA_PATH = "../data/raw"

print("Loading model...")

model = load_model(MODEL_PATH)

with open(ENCODER_PATH, "rb") as f:
    le = pickle.load(f)

with open(SCALER_PATH, "rb") as f:
    scaler = pickle.load(f)

print("Loading dataset...")

X, y = load_data(DATA_PATH)

# 🔥 Apply scaling
X = scaler.transform(X)

y = le.transform(y)

y_pred = model.predict(X)
y_pred = np.argmax(y_pred, axis=1)

print("\n📊 Results\n")
print(f"Accuracy: {accuracy_score(y, y_pred)*100:.2f}%\n")

print(classification_report(y, y_pred, target_names=le.classes_))
print("Confusion Matrix:")
print(confusion_matrix(y, y_pred))