import numpy as np
from app.model import load_model


def preprocess(text: str):
    return text.strip().lower()


def predict(text: str):
    vectorizer, model = load_model()

    clean_text = preprocess(text)
    features = vectorizer.transform([clean_text])

    prediction = model.predict(features)[0]
    probability = model.predict_proba(features).max()

    return {
        "prediction": int(prediction),
        "confidence": round(float(probability), 3)
    }
