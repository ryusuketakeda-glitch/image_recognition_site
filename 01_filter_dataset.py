import os
import shutil
import json

# --- Path Configuration ---
# 💡 Please update paths according to your environment! (Using your set values)
DATASET_ROOT = r"C:\Users\ryusu\image_recognition_site\fruits-360_100x100\fruits-360"
FILTERED_DATASET_ROOT = r"C:\Users\ryusu\image_recognition_site\filtered_fruits"

TRAIN_SOURCE_PATH = os.path.join(DATASET_ROOT, "Training")
TEST_SOURCE_PATH = os.path.join(DATASET_ROOT, "Test")

TRAIN_DESTINATION_PATH = os.path.join(FILTERED_DATASET_ROOT, "training")
TEST_DESTINATION_PATH = os.path.join(FILTERED_DATASET_ROOT, "test")

# 💡 Correction: Selecting only fruits based on your dataset's folder names (single words)
# (e.g., excluding beetroot, cabbage, carrot, potato, tomato, onion as they might be considered vegetables depending on context)
SELECTED_FRUITS = [
    "apple", "banana","beetroot","bell pepper","cabbage","copsicum","carrot",
    "chili pepper","corn","cucumber","cauliflower", "cherry","eggplant","garlic",
    "grape","jalepeno", "kiwi", "lemon", "monkey",
    "lettuce", "mango","onion", "orange","paprika", "pear", "pineapple", "pomegranate",
    "potato","radish","raspberry", "redcurrant","soy beans", "strawberry"
    "spinach","sweetcorn","tomato","turnip", "watermelon"
    # Add or remove folder names from the list above as needed.
]
# Convert to lowercase to handle potential case differences in folder names
SELECTED_FRUITS_LOWER = [f.lower() for f in SELECTED_FRUITS]

def create_folders(destination_path):
    """ Creates the necessary folder structure (deletes existing folders first, then recreates) """
    if os.path.exists(destination_path):
        try:
            shutil.rmtree(destination_path)
            print(f"Deleted existing folder: {destination_path}")
        except Exception as e:
            print(f"🚨 Folder deletion error: {e}")
            return False # Halt execution if an error occurs

    os.makedirs(destination_path, exist_ok=True)
    os.makedirs(TRAIN_DESTINATION_PATH, exist_ok=True)
    os.makedirs(TEST_DESTINATION_PATH, exist_ok=True)
    print(f"Created folder structure: {destination_path}")
    return True

def copy_selected_folders(source_path, destination_path, selected_fruits_lower):
    """ Copies subfolders of selected fruits to the new location """
    if not os.path.exists(source_path):
        print(f"Source path does not exist: {source_path}")
        return set()

    source_folders = os.listdir(source_path)
    copied_labels = set()

    for source_folder_name in source_folders:
        source_folder_lower = source_folder_name.lower()

        # Check if the folder is a directory AND either exactly matches or starts with one of the SELECTED_FRUITS keywords.
        # Although your dataset uses single words, startswith is kept for future flexibility.
        is_selected = any(source_folder_lower.startswith(fruit_pattern) for fruit_pattern in selected_fruits_lower)

        if os.path.isdir(os.path.join(source_path, source_folder_name)) and is_selected:
            source_folder = os.path.join(source_path, source_folder_name)
            destination_folder = os.path.join(destination_path, source_folder_name)

            try:
                # Copy the entire folder
                shutil.copytree(source_folder, destination_folder)
                copied_labels.add(source_folder_name)
                print(f"[SUCCESS] Copied '{source_folder_name}' to {destination_path}.")
            except Exception as e:
                print(f"[ERROR] An error occurred during copy ({source_folder_name}): {e}")

    return copied_labels

if __name__ == '__main__':
    print("--- Starting Dataset Filtering and Copy ---")

    # Delete and recreate existing folders
    if not create_folders(FILTERED_DATASET_ROOT):
        exit()

    print("\n--- Copying Training Dataset ---")
    training_labels = copy_selected_folders(
        source_path=TRAIN_SOURCE_PATH,
        destination_path=TRAIN_DESTINATION_PATH,
        selected_fruits_lower=SELECTED_FRUITS_LOWER
    )

    print("\n--- Copying Test Dataset ---")
    copy_selected_folders(
        source_path=TEST_SOURCE_PATH,
        destination_path=TEST_DESTINATION_PATH,
        selected_fruits_lower=SELECTED_FRUITS_LOWER
    )

    # Save the list of class names required for model training
    if training_labels:
        # Save the sorted list of class names as a JSON file
        sorted_labels = sorted(list(training_labels))
        class_names_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "class_names.json")
        with open(class_names_path, 'w', encoding='utf-8') as f:
            json.dump(sorted_labels, f, indent=4)
        print(f"\n✅ Class names list ({len(sorted_labels)} items) saved to '{class_names_path}'.")

    print("\n✅ Dataset filtering and copying complete. Please proceed to model training.")