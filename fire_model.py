
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# 1. Demo data generate karo
rng = np.random.default_rng(42)
n = 5000

temperature = rng.uniform(10, 55, n)
humidity = rng.uniform(10, 100, n)
smoke = rng.uniform(0, 100, n)

# Illustrative demo labels only; real fire thresholds nahi hain
score = (
    0.45 * temperature
    + 0.35 * smoke
    + 0.20 * (100 - humidity)
)

risk = np.where(
    score < 30, "Normal",
    np.where(score < 50, "Warning", "High Risk")
)

df = pd.DataFrame({
    "temperature": temperature,
    "humidity": humidity,
    "smoke": smoke,
    "risk": risk
})

df.to_csv("fire_demo_dataset.csv", index=False)
print("Fire dataset created!")

# 2. Features aur target
X = df[["temperature", "humidity", "smoke"]]
y = df["risk"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 3. Model train
model = make_pipeline(
    StandardScaler(),
    RandomForestClassifier(
        n_estimators=150,
        random_state=42,
        class_weight="balanced"
    )
)

model.fit(X_train, y_train)
print("Fire model training complete!")

# 4. Evaluation
predictions = model.predict(X_test)
print(classification_report(y_test, predictions))

# 5. Save model
joblib.dump(model, "fire_model.joblib")
print("Fire model saved!")

# 6. Example prediction
sample = pd.DataFrame([{
    "temperature": 42,
    "humidity": 25,
    "smoke": 80
}])

print("Fire Risk:", model.predict(sample)[0])
print("NOTE: Demo prediction only, real-world validation required.")
