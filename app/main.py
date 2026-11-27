from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from src.train import add_features

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "rfr_housing_pipeline.joblib"
FIGURES_DIR = BASE_DIR / "reports" / "figures"

app = FastAPI(title="California Housing ML Results")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")

model = joblib.load(MODEL_PATH)


class HousingFeatures(BaseModel):
    MedInc: float
    HouseAge: float
    AveRooms: float
    AveBedrms: float
    Population: float
    AveOccup: float
    Latitude: float
    Longitude: float


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Housing Price Model Results</title>
        <style>
            body { font-family: Arial, sans-serif; max-width: 900px; margin: 40px auto; padding: 0 16px; }
            table { border-collapse: collapse; width: 100%; margin-bottom: 24px; }
            th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }
            th { background: #f4f4f4; }
            img { max-width: 100%; height: auto; margin-bottom: 20px; border: 1px solid #eee; }
        </style>
    </head>
    <body>
        <h1>California Housing Prediction — Model Results</h1>
        <table>
            <tr><th>Model</th><th>MAE</th><th>RMSE</th><th>R²</th></tr>
            <tr><td>Linear Regression (raw)</td><td>0.5332</td><td>0.7456</td><td>0.5758</td></tr>
            <tr><td>Linear Regression (+ ratios)</td><td>0.4862</td><td>0.6753</td><td>0.6519</td></tr>
            <tr><td>Random Forest (raw)</td><td>0.3278</td><td>0.5059</td><td>0.8047</td></tr>
            <tr><td>Random Forest (+ ratios)</td><td>0.3281</td><td>0.5044</td><td>0.8059</td></tr>
        </table>
        <img src="/figures/model_metrics_comparison.png" alt="Model Metrics Comparison" />
        <img src="/figures/actual_vs_predicted.png" alt="Actual vs Predicted" />
    </body>
    </html>
    """


@app.post("/predict")
def predict_house(features: HousingFeatures) -> dict[str, float]:
    df = pd.DataFrame([features.model_dump()])
    df_featured = add_features(df)
    pred = float(model.predict(df_featured)[0])
    return {
        "predicted_med_house_val_100k": round(pred, 4),
        "estimated_price_usd": round(pred * 100_000, 2),
    }