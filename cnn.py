import os
import csv
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

# --- Configuration ---
# Point this to the 'train' folder of the Hugging Face dataset
# DATA_DIR = 'data/kaggle/train'
DATA_DIR = 'data/kaggle/train'


IMG_WIDTH = 200
IMG_HEIGHT = 50
MAX_CAPTCHA_LEN = 5  # Network will only train on captchas of this exact length
EPOCHS = 30
BATCH_SIZE = 32

# Define vocabulary (lowercase letters and digits)
VOCAB = "abcdefghijklmnopqrstuvwxyz0123456789"
NUM_CLASSES = len(VOCAB)

char_to_idx = {char: idx for idx, char in enumerate(VOCAB)}
idx_to_char = {idx: char for idx, char in enumerate(VOCAB)}


def load_and_preprocess_data(data_dir):
    """
    Loads images and labels using metadata.csv.
    Filters out captchas that do not match MAX_CAPTCHA_LEN.
    """
    metadata_path = os.path.join(data_dir, 'metadata.csv')
    if not os.path.exists(metadata_path):
        print(f"[ERROR] metadata.csv not found in {data_dir}")
        return None, None

    print(f"[INFO] Reading metadata from {metadata_path}...")

    X = []
    y = [[] for _ in range(MAX_CAPTCHA_LEN)]

    skipped_length = 0
    skipped_missing = 0

    with open(metadata_path, 'r', encoding='utf-8') as csvfile:
        reader = csv.DictReader(csvfile)

        for row in reader:
            file_name = row['file_name']
            label = str(row['text']).strip().lower()

            # Skip if the label length does not match our CNN architecture
            if len(label) != MAX_CAPTCHA_LEN:
                skipped_length += 1
                continue

            file_path = os.path.join(data_dir, file_name)

            # Check if image actually exists
            if not os.path.exists(file_path):
                skipped_missing += 1
                continue

            # Read and preprocess the image
            img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                skipped_missing += 1
                continue

            img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
            img = img.astype('float32') / 255.0  # Normalize
            img = np.expand_dims(img, axis=-1)  # Add channel

            X.append(img)

            # One-hot encode character positions
            for i, char in enumerate(label):
                idx = char_to_idx.get(char, 0)  # Fallback to 0 if unknown char
                y[i].append(idx)

    X = np.array(X)
    y = [np.array(y_i) for y_i in y]

    print(f"[INFO] Successfully loaded {len(X)} valid samples.")
    if skipped_length > 0:
        print(f"[WARNING] Skipped {skipped_length} samples because length != {MAX_CAPTCHA_LEN}")
    if skipped_missing > 0:
        print(f"[WARNING] Skipped {skipped_missing} samples due to missing/corrupted images")

    return X, y


def build_model():
    """
    Builds a Multi-output CNN.
    """
    input_layer = layers.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 1), name="input_image")

    # Convolutional Feature Extractor
    x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(input_layer)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Flatten()(x)
    x = layers.Dense(1024, activation='relu')(x)
    x = layers.Dropout(0.5)(x)

    # Output Branches
    outputs = []
    for i in range(MAX_CAPTCHA_LEN):
        out = layers.Dense(NUM_CLASSES, activation='softmax', name=f'char_{i + 1}')(x)
        outputs.append(out)

    model = models.Model(inputs=input_layer, outputs=outputs)

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy'] * MAX_CAPTCHA_LEN
    )
    return model


def main():
    X, y = load_and_preprocess_data(DATA_DIR)
    if X is None or len(X) == 0:
        print("[ERROR] No data to train on. Exiting.")
        return

    # Split data (80% Train, 20% Validation)
    split_idx = int(len(X) * 0.8)
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train = [y_i[:split_idx] for y_i in y]
    y_val = [y_i[split_idx:] for y_i in y]

    print(f"[INFO] Training set: {len(X_train)} samples")
    print(f"[INFO] Validation set: {len(X_val)} samples")

    print("[INFO] Building CNN model...")
    model = build_model()

    print("[INFO] Starting training phase...")
    model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=1
    )

    print("\n[INFO] Running inference on validation set for Exact Match calculation...")
    predictions = model.predict(X_val)

    correct_matches = 0
    for i in range(len(X_val)):
        pred_label = ""
        true_label = ""

        for char_pos in range(MAX_CAPTCHA_LEN):
            pred_idx = np.argmax(predictions[char_pos][i])
            pred_label += idx_to_char[pred_idx]

            true_idx = y_val[char_pos][i]
            true_label += idx_to_char[true_idx]

        if pred_label == true_label:
            correct_matches += 1

        if i < 5:
            match_status = "MATCH" if pred_label == true_label else "FAIL"
            print(f"Sample {i + 1} | True: {true_label} | Pred: {pred_label} | {match_status}")

    exact_accuracy = (correct_matches / max(1, len(X_val))) * 100
    print(f"\n[RESULT] Exact Match Validation Accuracy: {exact_accuracy:.2f}%")

    model.save("captcha_cnn_model.h5")
    print("[INFO] Model saved as 'kaggle_captcha_cnn_model.h5'")


if __name__ == "__main__":
    main()