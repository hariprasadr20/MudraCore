import pandas as pd
import json
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

# -------------------------
# Load Dataset
# -------------------------

print("Loading pose dataset...")

df = pd.read_csv("pose_dataset.csv")

# Labels
y = df["label"]

# Features
X = df.drop(columns=["label"])

print("Samples :", len(df))
print("Features:", X.shape[1])

# -------------------------
# Train/Test Split
# -------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -------------------------
# Train Random Forest
# -------------------------

print("\nTraining Random Forest...")

model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# -------------------------
# Evaluate
# -------------------------

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n===================================")
print(f"Accuracy : {accuracy*100:.2f}%")
print("===================================\n")

print(classification_report(y_test, predictions))

# -------------------------
# Save Model
# -------------------------

joblib.dump(model, "pose_classifier.pkl")

labels = sorted(df["label"].unique())

with open("pose_labels.json", "w") as f:
    json.dump(labels, f)

print("\nModel Saved!")
print("pose_classifier.pkl")
print("pose_labels.json")