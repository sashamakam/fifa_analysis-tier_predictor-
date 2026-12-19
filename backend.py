from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title="Football Team Tier Predictor")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

ROOT = Path(__file__).resolve().parent
model = joblib.load(ROOT / "fifa_analysis_model.pkl")
model_columns = joblib.load(ROOT / "model_columns.pkl")
label_encoder = joblib.load(ROOT / "label_encoder.pkl")


class TeamSeason(BaseModel):
    # Match the saved feature names and the Gradio request schema.
    squad_avg_rating: float = Field(ge=0, le=100)
    squad_min_rating: float = Field(ge=0, le=100)
    squad_rating_std: float = Field(ge=0, le=100)
    rating_range: float = Field(ge=0, le=100)
    buildUpPlayPassing: float = Field(ge=0, le=100)
    defencePressure: float = Field(ge=0, le=100)
    chanceCreationShooting: float = Field(ge=0, le=100)
    played: int = Field(gt=0)
    wins: int = Field(ge=0)
    losses: int = Field(ge=0)
    draws: int = Field(ge=0)


@app.get("/")
def root():
    return {"status": "ok", "message": "Team Tier Predictor API is running"}


@app.post("/predict")
def predict(team: TeamSeason):
    if team.wins + team.losses + team.draws != team.played:
        raise HTTPException(422, "Wins, losses and draws must add up to games played.")
    if team.squad_min_rating > team.squad_avg_rating:
        raise HTTPException(422, "The minimum rating cannot exceed the average rating.")
    row = pd.DataFrame([team.model_dump()], columns=model_columns)
    probabilities = model.predict_proba(row)[0]
    tiers = label_encoder.inverse_transform(model.classes_)
    return {
        "predicted_tier": str(tiers[probabilities.argmax()]),
        "probabilities": {
            str(label): round(float(score), 4)
            for label, score in zip(tiers, probabilities)
        },
    }
