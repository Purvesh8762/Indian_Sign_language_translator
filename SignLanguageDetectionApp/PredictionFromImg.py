import cv2
import numpy as np
import tensorflow as tf

# Load EfficientNet model
path = "C:/django-setup/sign_language_env/Scripts/SignLanguageDetectionApp/static/models/sign_language_efficientnet_cpu.h5"

model = tf.keras.models.load_model(path)

# Class labels (same order as training)
class_names = [
'afraid','agree','assistance','bad','become',
'college','doctor','from','pain','pray',
'secondary','skin','small','specific','stand',
'today','warn','which','work','you'
]

IMG_SIZE = 200


def predict_sign(image_path):

    # Read image
    img = cv2.imread(image_path)

    # Convert BGR → RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Resize
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

    # Convert to float
    img = img.astype("float32")

    # EfficientNet preprocessing
    img = tf.keras.applications.efficientnet.preprocess_input(img)

    # Add batch dimension
    img = np.expand_dims(img, axis=0)

    # Prediction
    preds = model.predict(img, verbose=0)

    class_index = np.argmax(preds)
    confidence = np.max(preds)

    print("Confidence:", confidence)

    # Optional threshold
    if confidence < 0.6:
        return "Unknown"

    return class_names[class_index]