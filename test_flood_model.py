import pandas as pd
import joblib

# Trained model load karo
model = joblib.load("flood_model.joblib")

# Example sensor readings
readings = pd.DataFrame([{
    "water_level": 70,
    "rainfall": 55,
    "soil_moisture": 65
}])

# Prediction
risk = model.predict(readings)[0]

print("Flood Risk:", risk)