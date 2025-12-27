from fastapi import FastAPI, HTTPException
import time

from app.schemas import TextRequest, PredictionResponse
from app.inference import predict
from app.utils import log_latency

app = FastAPI(title="ML Inference Pipeline")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict_text(request: TextRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    start = time.time()
    result = predict(request.text)
    latency_ms = (time.time() - start) * 1000

    log_latency(latency_ms)

    return {
        "prediction": result["prediction"],
        "confidence": result["confidence"],
        "latency_ms": round(latency_ms, 2)
    }
