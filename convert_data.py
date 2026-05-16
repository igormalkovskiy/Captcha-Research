import os
import glob
import shutil
import random
import csv

# --- Configuration ---
# Папка, где лежат оригинальные картинки Kaggle
INPUT_DIR = 'data/kaggle'

# Папка, куда будет сохранен новый датасет в формате Hugging Face
OUTPUT_DIR = 'data/kaggle'

# Процент картинок, который пойдет в тренировочную выборку (80%)
TRAIN_RATIO = 0.8


def create_hf_split(split_name, data_list):
    """
    Creates a folder for the split, copies images, and generates metadata.csv
    """
    # Create directory for the split (e.g., 'train' or 'validation')
    split_dir = os.path.join(OUTPUT_DIR, split_name)
    os.makedirs(split_dir, exist_ok=True)

    metadata_path = os.path.join(split_dir, 'metadata.csv')

    print(f"[INFO] Processing '{split_name}' split... ({len(data_list)} images)")

    # Open CSV file for writing
    with open(metadata_path, 'w', newline='', encoding='utf-8') as csvfile:
        # Define header
        fieldnames = ['file_name', 'text']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for original_path, file_name, label in data_list:
            # 1. Copy the image to the new folder
            destination_path = os.path.join(split_dir, file_name)
            shutil.copy2(original_path, destination_path)

            # 2. Write the row to metadata.csv
            writer.writerow({
                'file_name': file_name,
                'text': label
            })


def main():
    # 1. Find all PNG images in the input directory
    search_pattern = os.path.join(INPUT_DIR, '*.png')
    image_paths = glob.glob(search_pattern)

    if not image_paths:
        print(f"[ERROR] No PNG images found in {INPUT_DIR}")
        return

    print(f"[INFO] Found {len(image_paths)} images in total.")

    # 2. Extract labels and prepare the dataset list
    dataset = []
    for path in image_paths:
        file_name = os.path.basename(path)
        # The label is the filename without the .png extension
        label = os.path.splitext(file_name)[0].lower()
        dataset.append((path, file_name, label))

    # 3. Shuffle the dataset randomly (Crucial step!)
    # To ensure both train and validation sets have a good mix of data
    random.seed(42)  # Set seed for reproducibility
    random.shuffle(dataset)

    # 4. Calculate split index
    split_idx = int(len(dataset) * TRAIN_RATIO)

    # Split the data
    train_data = dataset[:split_idx]
    validation_data = dataset[split_idx:]

    # 5. Create the output structure
    create_hf_split('train', train_data)
    create_hf_split('validation', validation_data)

    print(f"\n=========================================")
    print(f" SUCCESS! Dataset converted and split.")
    print(f" Target folder : {OUTPUT_DIR}")
    print(f" Train size    : {len(train_data)}")
    print(f" Validation    : {len(validation_data)}")
    print(f"=========================================\n")


if __name__ == "__main__":
    main()