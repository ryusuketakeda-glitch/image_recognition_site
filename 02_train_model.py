import os
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
import json
import warnings

warnings.filterwarnings('ignore') # Suppress TF warnings

# --- Configuration ---
FILTERED_DATASET_ROOT = r"C:\Users\ryusu\image_recognition_site\filtered_fruits"
TRAIN_DIR = os.path.join(FILTERED_DATASET_ROOT, "training")
TEST_DIR = os.path.join(FILTERED_DATASET_ROOT, "test")

# Model Hyperparameters (matching the original notebook)
BATCH_SIZE = 32
IMAGE_SIZE = 100
CHANNELS = 3
EPOCHS = 10

# --- 1. Get Class Names and Count ---
class_names_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "class_names.json")
try:
    with open(class_names_path, 'r', encoding='utf-8') as f:
        CLASS_NAMES = json.load(f)
    NUM_CLASSES = len(CLASS_NAMES)
except FileNotFoundError:
    print("🚨 class_names.json not found. Please run 01_filter_dataset.py first.")
    exit()

print(f"Number of classes to train: {NUM_CLASSES}")

# --- 2. Create Data Pipeline (Similar to original notebook In [11]) ---

# Training Dataset
train_dataset = tf.keras.preprocessing.image_dataset_from_directory(
    TRAIN_DIR,
    labels='inferred',
    label_mode='categorical',
    class_names=CLASS_NAMES,
    seed=42,
    shuffle=True,
    image_size=(IMAGE_SIZE, IMAGE_SIZE),
    batch_size=BATCH_SIZE
)

# Test Dataset (for validation)
test_dataset = tf.keras.preprocessing.image_dataset_from_directory(
    TEST_DIR,
    labels='inferred',
    label_mode='categorical',
    class_names=CLASS_NAMES,
    seed=42,
    shuffle=False,
    image_size=(IMAGE_SIZE, IMAGE_SIZE),
    batch_size=BATCH_SIZE
)

# --- 3. Data Preprocessing ---
# Layer to normalize by dividing by 255
normalization_layer = tf.keras.layers.Rescaling(1./255)

train_dataset = train_dataset.map(lambda x, y: (normalization_layer(x), y))
test_dataset = test_dataset.map(lambda x, y: (normalization_layer(x), y))

# Performance improvement
AUTOTUNE = tf.data.AUTOTUNE
train_dataset = train_dataset.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
test_dataset = test_dataset.cache().prefetch(buffer_size=AUTOTUNE)

# --- 4. Define the Model (Simple CNN Structure) ---
model = Sequential([
    # Input Layer: 100x100x3
    Conv2D(16, 3, padding='same', activation='relu', input_shape=(IMAGE_SIZE, IMAGE_SIZE, CHANNELS)),
    MaxPooling2D(),
    Conv2D(32, 3, padding='same', activation='relu'),
    MaxPooling2D(),
    Conv2D(64, 3, padding='same', activation='relu'),
    MaxPooling2D(),
    Flatten(),
    Dense(128, activation='relu'),
    # Final Layer: Number of nodes corresponds to the number of classes
    Dense(NUM_CLASSES, activation='softmax')
])

# --- 5. Compile the Model ---
model.compile(optimizer='adam',
              loss=tf.keras.losses.CategoricalCrossentropy(),
              metrics=['accuracy'])

model.summary()

# --- 6. Train the Model ---
print("\n--- Starting Keras Model Training ---")
model.fit(
    train_dataset,
    validation_data=test_dataset,
    epochs=EPOCHS
)

# --- 7. Save the Model ---
MODEL_SAVE_PATH = 'fruit_classifier_model.h5'
model.save(MODEL_SAVE_PATH)
print(f"\n✅ Trained model saved to '{MODEL_SAVE_PATH}'.")
print("You are now ready to run app.py and perform inference with the web application.")