
from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib
import pandas as pd

# Create FastAPI application
app = FastAPI(
    title="Bengaluru House Price Prediction API",
    description="Predict house prices using a trained Random Forest model",
    version="1.0"
)

# Load the saved ML pipeline
model = joblib.load("models/best_house_price_model.pkl")


# Define input data structure
class HouseData(BaseModel):
    area_type: str
    availability: str
    location: str
    total_sqft: float = Field(gt=0)
    bath: float = Field(gt=0)
    balcony: float = Field(ge=0)
    bedroom: int = Field(gt=0)
    hall: float = Field(ge=0)
    kitchen: float = Field(ge=0)


# Home route
@app.get("/")
def home():
    return {
        "message": "Bengaluru House Price Prediction API is running!"
    }


# Prediction route
@app.post("/predict")
def predict_price(data: HouseData):

    input_data = pd.DataFrame([{
        "area_type": data.area_type,
        "availability": data.availability,
        "location": data.location,
        "total_sqft": data.total_sqft,
        "bath": data.bath,
        "balcony": data.balcony,
        "bedroom": data.bedroom,
        "hall": data.hall,
        "kitchen": data.kitchen
    }])

    prediction = model.predict(input_data)[0]

    return {
        "predicted_price": round(float(prediction), 2),
        "unit": "Lakhs"
    }
