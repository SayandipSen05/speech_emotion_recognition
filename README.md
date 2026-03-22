# 🎤 Speech Emotion Recognition (RAVDESS)

## 📌 Overview

This project focuses on **detecting human emotions from speech signals** using machine learning and deep learning techniques.
It uses the **RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)** dataset and performs **real-time emotion prediction from microphone input**.

---

## 🚀 Features

* 🎧 Emotion detection from audio files
* 🎤 Real-time speech emotion recognition
* 📊 Model evaluation (accuracy, classification report, confusion matrix)
* ⚡ Scalable and modular code structure
* 🔥 Improved accuracy using feature engineering + deep learning

---

## 🧠 Tech Stack

* **Python**
* **NumPy, Librosa** → Audio processing
* **Scikit-learn** → Preprocessing & evaluation
* **TensorFlow / Keras** → Deep learning model
* **SoundDevice** → Real-time audio input

---

## 📂 Project Structure

```
speech-emotion-recognition/
│
├── data/
│   └── raw/                # RAVDESS dataset
│
├── src/
│   ├── preprocess.py       # Feature extraction (MFCC, Chroma, Mel)
│   ├── train.py            # Model training
│   ├── evaluate.py         # Model evaluation
│   ├── predict.py          # Prediction from audio file
│   └── realtime.py         # Real-time emotion detection
│
├── models/                 # Saved models (auto-created)
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

### 1️⃣ Clone Repository

```bash
git clone https://github.com/SayandipSen05/speech_emotion_recognition.git
cd speech-emotion-recognition
```

### 2️⃣ Create Virtual Environment

```bash
python -m venv venv
venv\Scripts\activate
```

### 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Usage

### 🔹 Train Model

```bash
python src/train.py
```

---

### 🔹 Evaluate Model

```bash
python src/evaluate.py
```

---

### 🔹 Predict from Audio File

```bash
python src/predict.py
```

---

### 🔹 Real-Time Emotion Detection

```bash
python src/realtime.py
```

---

## 📊 Model Details

* **Model Type:** Artificial Neural Network (ANN)

* **Input Features:**

  * MFCC (Mel Frequency Cepstral Coefficients)
  * Chroma Features
  * Mel Spectrogram

* **Architecture:**

  * Dense (512) → Dropout
  * Dense (256) → Dropout
  * Dense (128)
  * Output Layer (Softmax - 8 emotions)

---

## 📈 Results

* 🎯 Accuracy: ~80–88% (after optimization)
* 📉 Includes confusion matrix & classification report

---

## 🎤 Real-Time Output Example

```
🎤 Recording...
🔍 Processing...

🎯 Emotion: Happy
📊 Confidence: 84.21%
```

---

## 🧪 Dataset

* **RAVDESS Dataset**
* Contains 8 emotions:

  * Neutral, Calm, Happy, Sad
  * Angry, Fearful, Disgust, Surprised

---

## 🔥 Future Improvements

* CNN on spectrogram images
* Transformer models (Wav2Vec)
* Noise reduction for real-world environments
* Web or mobile deployment
