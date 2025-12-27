from pydantic import BaseModel


class TextRequest(BaseModel):
    text: str


class PredictionResponse(BaseModel):
    prediction: int
    confidence: float
    latency_ms: float
