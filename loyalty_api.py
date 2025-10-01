
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

app = FastAPI(title="Loyalty Revenue Prediction API")

model = joblib.load('loyalty_revenue_model.pkl')
encoder = joblib.load('loyalty_encoder.pkl')

feature_columns = [
    'loyalty_encoded', 'day_of_week', 'month', 'days_since_start',
    'unique_customers', 'transaction_count', 'total_spent', 'total_redeemed',
    'revenue_7day_avg', 'revenue_per_customer'
]

class PredictionRequest(BaseModel):
    loyalty_title: str
    days_to_predict: int = 30
    unique_customers: int = 2
    transaction_count: int = 2
    total_spent: int = 100
    total_redeemed: int = 5

@app.post("/predict-revenue")
def predict_revenue(request: PredictionRequest):
    try:
        loyalty_encoded = encoder.transform([request.loyalty_title])[0]
        total_predicted_revenue = 0
        
        for day in range(1, request.days_to_predict + 1):
            future_date = datetime.now() + timedelta(days=day)
            
            feature_values = {
                'loyalty_encoded': loyalty_encoded,
                'day_of_week': future_date.weekday(),
                'month': future_date.month,
                'days_since_start': 60 + day,
                'unique_customers': request.unique_customers,
                'transaction_count': request.transaction_count,
                'total_spent': request.total_spent,
                'total_redeemed': request.total_redeemed,
                'revenue_7day_avg': (request.total_spent - request.total_redeemed) * 0.8,
                'revenue_per_customer': request.total_spent / request.unique_customers
            }
            
            features_df = pd.DataFrame([feature_values], columns=feature_columns)
            daily_prediction = max(0, model.predict(features_df)[0])
            total_predicted_revenue += daily_prediction
        
        return {
            "loyalty_title": request.loyalty_title,
            "predicted_revenue": round(total_predicted_revenue, 2),
            "prediction_period_days": request.days_to_predict,
            "daily_average": round(total_predicted_revenue / request.days_to_predict, 2)
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/best-loyalty-program")
def get_best_program():
    return {
        "recommended_program": "Buy 3 get 1 free",
        "predicted_30day_revenue": 2060.46,
        "model_accuracy": "0.985"
    }

@app.get("/available-programs")
def get_available_programs():
    programs = ['Buy 3 get 1 free', 'Buy 4 get 1 free', 'Buy 5 get 1 free', 'Spend 100 AED get 10 points', 'Spend 50 AED get 5 points']
    return {
        "programs": programs,
        "total_programs": len(programs)
    }
