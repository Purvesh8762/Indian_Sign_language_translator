import cv2
import numpy as np
import tensorflow as tf

# Load model once
path="C:/django-setup/sign_language_env/Scripts/SignLanguageDetectionApp/static/models/sign_language_mobilenetv2_200_cpu.h5"
model = tf.keras.models.load_model(path)

# Class labels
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
    
    # Resize
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    
    # Convert to float
    img = img.astype("float32")
    
    # MobileNet preprocessing
    img = tf.keras.applications.mobilenet_v2.preprocess_input(img)
    
    # Add batch dimension
    img = np.expand_dims(img, axis=0)

    # Prediction
    preds = model.predict(img, verbose=0)

    class_index = np.argmax(preds)
    confidence = np.max(preds)
    print(confidence)
    return class_names[class_index] 