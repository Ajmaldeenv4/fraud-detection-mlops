"""FastAPI application for fraud detection inference."""

from contextlib import asynccontextmanager

from fastapi import BackgroundTasks, FastAPI, HTTPException
from prometheus_fastapi_instrumentator import Instrumentator

from src.data import feedback
from src.monitoring.metrics import track_feedback, track_prediction, update_performance_metrics
from src.monitoring.performance import check_performance
from src.serving.predict import FraudPredictor
from src.serving.schemas import (
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup."""
    app.state.predictor = FraudPredictor()
    try:
        app.state.predictor.load_model()
        print(f"Model loaded: {app.state.predictor.model_version}")
    except Exception as e:
        print(f"Warning: Could not load model on startup: {e}")
        print("Start the server anyway — use /reload to load model later.")
    # Show live performance from labels received before this process started
    refresh_performance_metrics()
    yield


app = FastAPI(
    title="Fraud Detection API",
    description="Real-time credit card fraud detection with ML",
    version="1.0.0",
    lifespan=lifespan,
)

# Prometheus metrics instrumentation
Instrumentator().instrument(app).expose(app)


def _model_details(predictor: FraudPredictor) -> dict:
    """The loaded model and the threshold it blocks at; empty when no model is loaded."""
    if predictor.model is None:
        return {}
    return {
        "model_version": predictor.model_version,
        "decision_threshold": predictor.threshold,
        "threshold_source": predictor.threshold_source,
    }


@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint."""
    predictor = app.state.predictor
    return HealthResponse(
        status="healthy" if predictor.model is not None else "no_model",
        **_model_details(predictor),
    )


@app.get("/ready", response_model=HealthResponse)
async def ready():
    """Readiness check: 503 until a model is loaded, so no traffic is routed here."""
    predictor = app.state.predictor
    if predictor.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    return HealthResponse(status="ready", **_model_details(predictor))


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """Predict whether a transaction is fraudulent.

    Returns a prediction ID for /feedback, fraud probability, block/allow decision,
    and inference latency.
    """
    predictor = app.state.predictor
    if predictor.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Call /reload first.")

    features = request.model_dump()
    result = predictor.predict(features)

    # Track metrics for Prometheus
    track_prediction(result["decision"], result["latency_ms"], result["fraud_probability"])

    # Log for drift monitoring and for matching labels sent to /feedback
    predictor.log_prediction(features, result)

    return PredictionResponse(**result)


def refresh_performance_metrics():
    """Recompute live performance from the label files and update the gauges."""
    try:
        update_performance_metrics(check_performance())
    except Exception as e:
        print(f"Warning: Could not update performance metrics: {e}")


@app.post("/feedback", response_model=FeedbackResponse, status_code=201)
async def record_feedback(request: FeedbackRequest, background_tasks: BackgroundTasks):
    """Record whether a served prediction turned out to be fraud.

    Labels measure live accuracy and are added to the training data on the next retrain.
    Each prediction takes one label: 404 if the ID was never served, 409 if it already
    has a label.
    """
    prediction_id = str(request.prediction_id)
    if not feedback.prediction_exists(prediction_id):
        raise HTTPException(status_code=404, detail=f"Unknown prediction_id {prediction_id}")
    # No await between this check and the append, so within one process two requests
    # can't both pass it. Several workers sharing the file could.
    if feedback.label_exists(prediction_id):
        raise HTTPException(status_code=409, detail=f"{prediction_id} already has a label")

    feedback.append_label(prediction_id, request.is_fraud)
    track_feedback(request.is_fraud)
    background_tasks.add_task(refresh_performance_metrics)

    return FeedbackResponse(prediction_id=prediction_id, is_fraud=request.is_fraud)


@app.post("/reload")
async def reload_model():
    """Hot-reload the champion model without restarting the server."""
    predictor = app.state.predictor
    try:
        predictor.load_model()
        return {"status": "reloaded", "model_version": predictor.model_version}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to reload model: {e}")
