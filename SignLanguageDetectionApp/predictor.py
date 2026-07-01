import cv2
import numpy as np
import tensorflow as tf

model = tf.keras.models.load_model("static/models/isl_landmark_model.h5")

labels = [
    "attendance",
    "congratulations",
    "email",
    "good",
    "good morning",
    "how are you",
    "ok",
    "telephone"
]

background = None
accumulated_weight = 0.5

ROI_top = 100
ROI_bottom = 300
ROI_right = 150
ROI_left = 350


def cal_accum_avg(frame):
    global background

    if background is None:
        background = frame.copy().astype("float")
        return

    cv2.accumulateWeighted(frame, background, accumulated_weight)


def segment_hand(frame, threshold=25):
    global background

    diff = cv2.absdiff(background.astype("uint8"), frame)

    _, thresholded = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(
        thresholded.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if len(contours) == 0:
        return None

    hand_segment = max(contours, key=cv2.contourArea)

    return thresholded, hand_segment


def predict_gesture(frame):

    global background

    frame = cv2.flip(frame, 1)

    roi = frame[ROI_top:ROI_bottom, ROI_right:ROI_left]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    gray = cv2.GaussianBlur(gray, (9, 9), 0)

    # learn background continuously
    cal_accum_avg(gray)

    if background is None:
        return "Learning background..."

    hand = segment_hand(gray)

    if hand is None:
        return "No hand detected"

    thresholded, _ = hand

    img = cv2.resize(thresholded, (64, 64))

    img = img / 255.0

    img = img.reshape(1, 64, 64, 1)

    prediction = model.predict(img)

    index = np.argmax(prediction)

    confidence = prediction[0][index]

    if confidence < 0.7:
        return "Unknown"

    return labels[index]