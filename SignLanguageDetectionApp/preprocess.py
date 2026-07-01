import os
import cv2
import mediapipe as mp
import numpy as np
import pickle
from sklearn.utils import shuffle

dataset_path = "../static/dataset/raw/"

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True)

data = []
labels = []

label_map = {}
label_id = 0

for label in os.listdir(dataset_path):

    label_folder = os.path.join(dataset_path, label)

    if label not in label_map:
        label_map[label] = label_id
        label_id += 1

    for img_name in os.listdir(label_folder):

        img_path = os.path.join(label_folder, img_name)

        image = cv2.imread(img_path)
        if image is None:
            continue

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        results = hands.process(rgb)

        if not results.multi_hand_landmarks:
            continue

        for hand_landmarks in results.multi_hand_landmarks:

            landmarks = []

            base_x = hand_landmarks.landmark[0].x
            base_y = hand_landmarks.landmark[0].y
            base_z = hand_landmarks.landmark[0].z

            for lm in hand_landmarks.landmark:
                landmarks.append(lm.x - base_x)
                landmarks.append(lm.y - base_y)
                landmarks.append(lm.z - base_z)

            data.append(landmarks)
            labels.append(label_map[label])

data = np.array(data)
labels = np.array(labels)

data, labels = shuffle(data, labels, random_state=42)

np.save("X_data.npy", data)
np.save("y_labels.npy", labels)

with open("label_map.pkl", "wb") as f:
    pickle.dump(label_map, f)

print("Feature extraction completed.")
print("Total samples:", len(data))