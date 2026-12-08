from pathlib import Path
import joblib
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
model = joblib.load(BASE_DIR / "gesture_model.pkl")
label_encoder = joblib.load(BASE_DIR / "label_encoder.pkl")


def inference(data):
    probs = model.predict_proba(data)[0]
    pred_idx = int(np.argmax(probs))
    gesture_name = str(label_encoder.inverse_transform([pred_idx])[0])
    confidence = float(probs[pred_idx])
    return gesture_name, confidence, probs, list(label_encoder.classes_)