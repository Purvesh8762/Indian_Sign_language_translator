 
import cv2
import numpy as np
import os
input_folder = "../static/dataset/raw"
output_folder = "../static/dataset_processed/"

if not os.path.exists(output_folder):
    os.makedirs(output_folder)

for gesture in os.listdir(input_folder):

    gesture_path = os.path.join(input_folder, gesture)
    save_path = os.path.join(output_folder, gesture)

    os.makedirs(save_path, exist_ok=True)

    for img_name in os.listdir(gesture_path):

        img_path = os.path.join(gesture_path, img_name)

        img = cv2.imread(img_path)

        if img is None:
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        blur = cv2.GaussianBlur(gray, (9,9), 0)

        _, thresh = cv2.threshold(blur, 40, 255, cv2.THRESH_BINARY)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if len(contours) > 0:

            hand = max(contours, key=cv2.contourArea)

            mask = np.zeros_like(gray)   # ✅ fixed here

            cv2.drawContours(mask, [hand], -1, 255, -1)

            save_file = os.path.join(save_path, img_name)

            cv2.imwrite(save_file, mask)

print("Dataset conversion completed!")