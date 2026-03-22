import os
import numpy as np
from preprocess import load_data
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import pickle

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

print("Loading dataset...")

DATA_PATH = "../data/raw"

X, y = load_data(DATA_PATH)

if len(X) == 0:
    print("❌ No data found!")
    exit()

print(f"✅ Samples: {len(X)}")

# Encode labels
le = LabelEncoder()
y = le.fit_transform(y)

# 🔥 Feature Scaling (VERY IMPORTANT)
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Save encoder + scaler
os.makedirs("../models", exist_ok=True)

with open("../models/label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)

with open("../models/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Training model...")

# 🔥 Improved Model
model = Sequential([
    Dense(512, activation='relu', input_shape=(X.shape[1],)),
    Dropout(0.4),

    Dense(256, activation='relu'),
    Dropout(0.3),

    Dense(128, activation='relu'),

    Dense(8, activation='softmax')
])

model.compile(
    loss='sparse_categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

# 🔥 Early stopping (prevents overfitting)
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)

model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=32,
    validation_data=(X_test, y_test),
    callbacks=[early_stop]
)

# Save model
model.save("../models/model.h5")

print("\n🎉 Training complete!")