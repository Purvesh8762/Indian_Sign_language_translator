import os
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# =========================
# DATASET PATH
# =========================
DATASET_DIR = "../static/dataset/csv"

all_data = []

print("  Loading dataset...\n")

# =========================
# LOAD CSV FILES
# =========================
for file in os.listdir(DATASET_DIR):

    if file.endswith(".csv"):

        path = os.path.join(DATASET_DIR, file)
        label = os.path.splitext(file)[0]

        try:
            df = pd.read_csv(path)
            df["label"] = label

            print(f"  {file} → {len(df)} samples")
            all_data.append(df)

        except Exception as e:
            print(f"  Skipped {file}: {e}")

# =========================
# CHECK DATA
# =========================
if not all_data:
    print("  No data found!")
    exit()

# =========================
# COMBINE DATA
# =========================
df = pd.concat(all_data, ignore_index=True)

print("\n  Total BEFORE cleaning:", len(df))

# =========================
# CLEANING
# =========================
df = df.dropna()

feature_cols = df.columns.drop("label")
df = df[~(df[feature_cols] == 0).all(axis=1)]

df = df.reset_index(drop=True)

print("  Total AFTER cleaning:", len(df))

# =========================
# SPLIT FEATURES & LABEL
# =========================
X = df.drop(columns=["label"])
y = df["label"]

# =========================
# TRAIN-TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# =========================
# MODEL
# =========================
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=25,
    min_samples_split=3,
    random_state=42,
    n_jobs=-1
)

# =========================
# TRAIN MODEL
# =========================
print("\n  Training model...")
model.fit(X_train, y_train)

# =========================
# TEST MODEL
# =========================
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\n  Accuracy:", round(accuracy * 100, 2), "%")
print("\n  Classification Report:\n")
print(classification_report(y_test, y_pred))

# =========================
# 📊 BETTER GRAPH (Train vs Test)
# =========================
train_acc = model.score(X_train, y_train)
test_acc = model.score(X_test, y_test)

plt.figure(figsize=(6, 5))

bars = plt.bar(
    ["Train Accuracy", "Test Accuracy"],
    [train_acc, test_acc]
)

plt.ylim(0.95, 1.01)
plt.title("Random Forest Model Performance")
plt.ylabel("Accuracy")

# Show values on bars
for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width()/2,
        height,
        f"{height:.4f}",
        ha='center',
        va='bottom'
    )

plt.grid(axis='y', linestyle='--', alpha=0.7)

# Save graph
plt.savefig("accuracy_graph.png")

# Show graph
plt.show()

# =========================
# SAVE MODEL
# =========================
with open("rf_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("\n  Model saved as rf_model.pkl")
print("  Graph saved as accuracy_graph.png")
