import os
import cv2
import numpy as np
from tqdm import tqdm

# Paths
RAW_DATASET_DIR = "dataset/raw"
PROCESSED_DATASET_DIR = "dataset/processed"

# Image size (standard for CNN)
IMG_WIDTH = 224
IMG_HEIGHT = 224

def preprocess_image(img_path):
    """
    Preprocess a single image:
    - Read
    - Resize
    - Normalize
    - Noise reduction
    """
    img = cv2.imread(img_path)

    if img is None:
        return None

    # Resize image
    img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))

    # Convert to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Gaussian Blur (noise removal)
    img = cv2.GaussianBlur(img, (3, 3), 0)

    # Normalize pixel values (0–1)
    img = img / 255.0

    return img


def preprocess_dataset():
    if not os.path.exists(PROCESSED_DATASET_DIR):
        os.makedirs(PROCESSED_DATASET_DIR)

    phrases = os.listdir(RAW_DATASET_DIR)

    for phrase in phrases:
        phrase_raw_path = os.path.join(RAW_DATASET_DIR, phrase)
        phrase_processed_path = os.path.join(PROCESSED_DATASET_DIR, phrase)

        if not os.path.isdir(phrase_raw_path):
            continue

        os.makedirs(phrase_processed_path, exist_ok=True)

        images = os.listdir(phrase_raw_path)

        print(f"Processing phrase: {phrase}")

        for img_name in tqdm(images):
            img_path = os.path.join(phrase_raw_path, img_name)

            processed_img = preprocess_image(img_path)

            if processed_img is None:
                continue

            # Convert back to uint8 for saving
            processed_img = (processed_img * 255).astype(np.uint8)

            save_path = os.path.join(phrase_processed_path, img_name)
            cv2.imwrite(save_path, cv2.cvtColor(processed_img, cv2.COLOR_RGB2BGR))

    print("✅ Dataset preprocessing completed successfully.")


if __name__ == "__main__":
    preprocess_dataset()
