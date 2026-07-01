import cv2
import numpy as np
import tensorflow as tf

# Load trained model
model = tf.keras.models.load_model("sign_language_mobilenetv2_200_cpu.h5")

# Class names (from your training output)
class_names = [
'afraid','agree','assistance','bad','become',
'college','doctor','from','pain','pray',
'secondary','skin','small','specific','stand',
'today','warn','which','work','you'
]

img_size = 200

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    # ROI box
    h, w, _ = frame.shape
    x1 = w//2 - 100
    y1 = h//2 - 100
    x2 = w//2 + 100
    y2 = h//2 + 100

    roi = frame[y1:y2, x1:x2]

    # Preprocess
    img = cv2.resize(roi, (img_size, img_size))
    img = img.astype("float32")

    img = tf.keras.applications.mobilenet_v2.preprocess_input(img)
    img = np.expand_dims(img, axis=0)

    # Prediction
    preds = model.predict(img, verbose=0)

    class_id = np.argmax(preds)
    confidence = np.max(preds)

    label = f"{class_names[class_id]} : {confidence*100:.2f}%"

    # Draw box
    cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)

    # Show label
    cv2.putText(frame,label,(x1,y1-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,(0,255,0),2)

    cv2.imshow("Indian Sign Language Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()