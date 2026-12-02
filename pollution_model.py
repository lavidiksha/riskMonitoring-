
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# 1. Demo pollution data
rng = np.random.default_rng(42)
n = 5000

pm25 = rng.uniform(0, 300, n)
pm10 = rng.uniform(0, 400, n)
gas_level = rng.uniform(0, 100, n)

# Illustrative demo labels only, official AQI calculation nahi
score = 0.50 * pm25 + 0.30 * pm10 + 0.20 * gas_level

risk = np.where(
    score < 100, "Normal",
    np.where(score < 200, "Warning", "High Risk")
)

df = pd.DataFrame({
    "pm25": pm25,
    "pm10": pm10,
    "gas_level": gas_level,
    "risk": risk
})

df.to_csv("pollution_demo_dataset.csv", index=False)
print("Pollution dataset created!")

# 2. Features aur target
X = df[["pm25", "pm10", "gas_level"]]
y = df["risk"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 3. Train model
model = make_pipeline(
    StandardScaler(),
    RandomForestClassifier(
        n_estimators=150,
        random_state=42,
        class_weight="balanced"
    )
)

model.fit(X_train, y_train)
print("Pollution model training complete!")

# 4. Evaluate
predictions = model.predict(X_test)
print(classification_report(y_test, predictions))

# 5. Save model
joblib.dump(model, "pollution_model.joblib")
print("Pollution model saved!")

# 6. Sample prediction
sample = pd.DataFrame([{
    "pm25": 180,
    "pm10": 220,
    "gas_level": 60
}])

print("Pollution Risk:", model.predict(sample)[0])
print("NOTE: Demo data only; official AQI nahi hai.")
