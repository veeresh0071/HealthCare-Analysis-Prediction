import joblib
import pandas as pd
from pathlib import Path
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(
    title="Healthcare ML Prediction API",
    version="1.0"
)

# Load the trained model
try:
    model = joblib.load(BASE_DIR / "models" / "healthcare_model.pkl")
except FileNotFoundError:
    print("Error: Model not found. Please run train_model.py first to train the model.")
    model = None


class PatientData(BaseModel):
    age: int = Field(ge=0, le=120)
    gender: str
    blood_type: str
    admission_type: str
    billing_amount: float
    insurance_provider: str


@app.get("/")
def home():
    return FileResponse(BASE_DIR / "index.html")


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict")
def predict(data: PatientData):
    if model is None:
        return {"error": "Model not loaded. Please train the model first."}
    
    input_data = pd.DataFrame([data.model_dump()])
    prediction = model.predict(input_data)

    return {
        "predicted_medical_condition": str(prediction[0]),
        "notice": "Educational prediction only, not a medical diagnosis."
    }

