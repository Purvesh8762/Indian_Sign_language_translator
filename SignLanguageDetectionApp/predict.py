import tensorflow as tf
import numpy as np
import cv2
import os

# Dataset path
dataset_path = r"D:\django-setup\sign_language_env\Scripts\SignLanguageDetectionApp\static\dataset\processed"

# Load labels from dataset folders
labels = sorted(os.listdir(dataset_path))

print("Detected Labels:", labels)

# Load trained model
model = tf.keras.models.load_model("sign_language_model.h5")

# Image path to predict
image_path = "28.png"

# Read image
img = cv2.imread(image_path)

# Resize to model input size
img = cv2.resize(img, (224,224))

# Normalize (important)
img = img / 255.0

# Reshape for model
img = np.reshape(img, (1,224,224,3))

# Predict
prediction = model.predict(img)

# Get predicted class
predicted_class = labels[np.argmax(prediction)]

print("Predicted Gesture:", predicted_class)