import time
import gradio as gr
from app.inference import predict


def run_inference(text):
    if not text or not text.strip():
        return "Invalid input", 0.0, 0.0

    start = time.time()
    result = predict(text)
    latency_ms = (time.time() - start) * 1000

    label = "True / Mostly True" if result["prediction"] == 1 else "False / Misleading"

    return label, result["confidence"], round(latency_ms, 2)


demo = gr.Interface(
    fn=run_inference,
    inputs=gr.Textbox(lines=4, placeholder="Enter text for prediction"),
    outputs=[
        gr.Textbox(label="Prediction"),
        gr.Number(label="Confidence"),
        gr.Number(label="Latency (ms)")
    ],
    title="ML Inference & Evaluation Pipeline (NLP)",
    description="CPU-only NLP classification with TF-IDF + Logistic Regression. Includes confidence score and inference latency."
)

if __name__ == "__main__":
    demo.launch()
