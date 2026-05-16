import os
import csv
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model

# --- Configuration ---
# MODEL_PATH = 'kaggle_captcha_cnn_model.h5'  # Path to your saved brain
# DATA_DIR = 'data/huggingface/validation'  # Folder with images and metadata.csv

MODEL_PATH = 'kaggle_captcha_cnn_model.h5'  # Path to your saved brain
DATA_DIR = 'data/kaggle/validation'  # Folder with images and metadata.csv

IMG_WIDTH = 200
IMG_HEIGHT = 50
MAX_CAPTCHA_LEN = 5

VOCAB = "abcdefghijklmnopqrstuvwxyz0123456789"
idx_to_char = {idx: char for idx, char in enumerate(VOCAB)}


def main():
    metadata_path = os.path.join(DATA_DIR, 'metadata.csv')
    if not os.path.exists(metadata_path):
        print(f"[ERROR] metadata.csv not found in {DATA_DIR}")
        return

    # 1. Load the trained model
    print(f"[INFO] Loading model from {MODEL_PATH}...")
    try:
        model = load_model(MODEL_PATH)
    except Exception as e:
        print(f"[ERROR] Failed to load model: {e}")
        return

    # Lists to hold our images and true labels
    X = []
    ground_truths = []

    # 2. Read the entire CSV file
    print(f"[INFO] Reading dataset from {metadata_path}...")
    with open(metadata_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            file_name = row['file_name']
            label = str(row['text']).strip().lower()

            # Skip captchas of incorrect length
            if len(label) != MAX_CAPTCHA_LEN:
                continue

            file_path = os.path.join(DATA_DIR, file_name)

            # Read and preprocess image
            img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue

            img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
            img = img.astype('float32') / 255.0
            img = np.expand_dims(img, axis=-1)

            X.append(img)
            ground_truths.append(label)

    if not X:
        print("[ERROR] No valid data found in directory.")
        return

    X = np.array(X)
    print(f"[INFO] Successfully loaded {len(X)} images into memory.")

    # 3. Predict on the whole dataset at once (Highly optimized)
    print("[INFO] Running massive predictions. This will take a few seconds...")
    # Using batch_size=32 feeds images in chunks, preventing memory overload
    predictions = model.predict(X, batch_size=32)

    correct_matches = 0

    # 4. Decode predictions and calculate accuracy
    print("[INFO] Calculating Exact Match Accuracy...")
    for i in range(len(X)):
        pred_label = ""
        # Reconstruct the 5-character string for the i-th image
        for char_pos in range(MAX_CAPTCHA_LEN):
            best_idx = np.argmax(predictions[char_pos][i])
            pred_label += idx_to_char[best_idx]

        # Check for strict equivalence
        if pred_label == ground_truths[i]:
            correct_matches += 1

    # Calculate percentage
    accuracy = (correct_matches / len(X)) * 100

    # 5. Print the final report
    print(f"\n=========================================")
    print(f" TARGET DATASET  : {DATA_DIR}")
    print(f" TOTAL CAPTCHAS  : {len(X)}")
    print(f" SOLVED CORRECTLY: {correct_matches}")
    print(f" ACCURACY RATE   : {accuracy:.2f}%")
    print(f"=========================================\n")


if __name__ == "__main__":
    main()