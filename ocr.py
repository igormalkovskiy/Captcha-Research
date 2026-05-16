import cv2
import pytesseract
import os
import csv

# Путь к папке со сплитом (например, train или validation)
# Убедись, что в этой папке лежат сами картинки (.png) и файл metadata.csv



# DATA_DIR = 'data/huggingface/validation'
DATA_DIR = 'data/kaggle/train'


def preprocess_image(image_path):
    """
    Function to clean the image before OCR.
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    # Check if image was loaded properly
    if img is None:
        return None

    _, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    processed_img = cv2.medianBlur(thresh, 3)

    return processed_img


def evaluate_ocr():
    metadata_path = os.path.join(DATA_DIR, 'metadata.csv')

    # Проверяем, существует ли файл с разметкой
    if not os.path.exists(metadata_path):
        print(f"[ERROR] metadata.csv not found in: {DATA_DIR}")
        return

    correct_predictions = 0
    total_images = 0

    custom_config = r'--oem 3 --psm 8 -c tessedit_char_whitelist=abcdefghijklmnopqrstuvwxyz0123456789'

    print(f"[INFO] Reading metadata from {metadata_path}...\n")

    # Открываем CSV файл с разметкой
    with open(metadata_path, 'r', encoding='utf-8') as csvfile:
        # Используем DictReader, чтобы обращаться к колонкам по именам ('file_name', 'text')
        reader = csv.DictReader(csvfile)

        for row in reader:
            file_name = row['file_name']
            # В CSV могут быть пробелы, убираем их и приводим к нижнему регистру
            ground_truth = row['text'].strip().lower()

            # Полный путь к картинке
            file_path = os.path.join(DATA_DIR, file_name)

            if not os.path.exists(file_path):
                print(f"[WARNING] Image missing: {file_path}")
                continue

            # Предобработка
            img = preprocess_image(file_path)
            if img is None:
                continue

            # Распознавание
            predicted_text = pytesseract.image_to_string(img, config=custom_config).strip().lower()

            # Сравнение (Exact Match)
            if predicted_text == ground_truth:
                correct_predictions += 1
                status = "Correct"
            else:
                status = "Incorrect"

            print(f"File: {file_name:15} | Expected: {ground_truth:6} | Predicted: {predicted_text:6} | {status}")
            total_images += 1


    if total_images == 0:
        print("[ERROR] No valid images were processed.")
        return

    accuracy = (correct_predictions / total_images) * 100
    print(f"\n--- Results (OCR Baseline) ---")
    print(f"Dataset split: {DATA_DIR}")
    print(f"Total images processed: {total_images}")
    print(f"Correctly predicted: {correct_predictions}")
    print(f"Accuracy Rate: {accuracy:.2f}%")


if __name__ == "__main__":
    evaluate_ocr()




