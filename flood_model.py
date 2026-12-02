
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# 1. Demo dataset generate karna
rng = np.random.default_rng(42)
n = 5000

water_level = rng.uniform(0, 100, n)
rainfall = rng.uniform(0, 100, n)
soil_moisture = rng.uniform(0, 100, n)

# Sirf demo labels; real flood thresholds nahi hain
score = (
    0.50 * water_level
    + 0.30 * rainfall
    + 0.20 * soil_moisture
)

risk = np.where(
    score < 35, "Normal",
    np.where(score < 65, "Warning", "High Risk")
)

df = pd.DataFrame({
    "water_level": water_level,
    "rainfall": rainfall,
    "soil_moisture": soil_moisture,
    "risk": risk
})

df.to_csv("flood_demo_dataset.csv", index=False)
print("Dataset created!")

# 2. Features aur target
X = df[["water_level", "rainfall", "soil_moisture"]]
y = df["risk"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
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
print("Model training complete!")

# 4. Model evaluate
predictions = model.predict(X_test)
print(classification_report(y_test, predictions))

ConfusionMatrixDisplay.from_predictions(y_test, predictions)
plt.tight_layout()
plt.savefig("flood_confusion_matrix.png")
plt.show()

# 5. Model save
joblib.dump(model, "flood_model.joblib")
print("Model saved!")

# 6. Example prediction
sample = pd.DataFrame([{
    "water_level": 70,
    "rainfall": 55,
    "soil_moisture": 65
}])

print("Example risk:", model.predict(sample)[0])
print("Note: Demo data only, real-world accuracy validated nahi hai.")
