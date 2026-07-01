import numpy as np

X = np.load("X_data.npy")
y = np.load("y_labels.npy")

print("Feature shape:", X.shape)
print("Labels shape:", y.shape)
print("Example feature:", X[0])