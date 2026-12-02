
import pandas as pd
import joblib

# 1. Load all three trained models
flood_model = joblib.load("flood_model.joblib")
fire_model = joblib.load("fire_model.joblib")
pollution_model = joblib.load("pollution_model.joblib")

print("All three models loaded successfully!")

# 2. Example readings for each model
# NOTE: These are demo values, not actual sensor readings.

flood_input = pd.DataFrame([{
    "water_level": 70,
    "rainfall": 55,
    "soil_moisture": 65
}])

fire_input = pd.DataFrame([{
    "temperature": 42,
    "humidity": 25,
    "smoke": 80
}])

pollution_input = pd.DataFrame([{
    "pm25": 180,
    "pm10": 220,
    "gas_level": 60
}])

# 3. Get predictions
flood_risk = flood_model.predict(flood_input)[0]
fire_risk = fire_model.predict(fire_input)[0]
pollution_risk = pollution_model.predict(pollution_input)[0]

print("\n--- Individual Risk Predictions ---")
print("Flood Risk:", flood_risk)
print("Fire Risk:", fire_risk)
print("Pollution Risk:", pollution_risk)

# 4. Combine predictions using a simple rule
risks = [flood_risk, fire_risk, pollution_risk]

if "High Risk" in risks:
    overall_risk = "HIGH RISK"
elif "Warning" in risks:
    overall_risk = "WARNING"
else:
    overall_risk = "NORMAL"

# 5. Final result
print("\n--- ENVIRONMENTAL RISK SUMMARY ---")
print("Overall Risk:", overall_risk)

# 6. Save result
result = pd.DataFrame([{
    "flood_risk": flood_risk,
    "fire_risk": fire_risk,
    "pollution_risk": pollution_risk,
    "overall_risk": overall_risk
}])

result.to_csv("risk_report.csv", index=False)
print("Risk report saved: risk_report.csv")
