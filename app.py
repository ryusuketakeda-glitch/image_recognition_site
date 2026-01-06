import os
import io
import json
import random 
import tensorflow as tf
from tensorflow import keras
from PIL import Image
import numpy as np
from PIL import Image, ImageFilter
import time
from flask import Flask, render_template, request, jsonify 
import csv


# --- 1. Configuration ---
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

MODEL_FILENAME = 'fruit_classifier_model.h5'
CLASS_NAMES_FILENAME = 'class_names.json'
IMAGE_SIZE = 100 
CHANNELS = 3

MODEL_PATH = MODEL_FILENAME
CLASS_NAMES_PATH = CLASS_NAMES_FILENAME
# Note: TEST_DATA_DIR is removed as the feature is no longer needed.

model = None
CLASS_NAMES = [] 

app = Flask(__name__)

# --- 2. Model/Class Name Loading ---
def load_model_and_classes():
    """ Load model and class name list on application startup """
    global model, CLASS_NAMES

    try:
        # Load class name list
        with open(CLASS_NAMES_PATH, 'r', encoding='utf-8') as f:
            CLASS_NAMES = json.load(f)
            print(f"Successfully loaded class names list ({len(CLASS_NAMES)} names).")
    except Exception as e:
        print(f"Error loading class names file '{CLASS_NAMES_PATH}': {e}")
        CLASS_NAMES = []

    try:
        # Load Keras model
        model = keras.models.load_model(MODEL_FILENAME)
        print(f"Successfully loaded Keras model '{MODEL_FILENAME}'.")
    except Exception as e:
        print(f"Error loading model: {e}")
        model = None

# --- 3. Helper Functions ---
def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(image_content):
    """ Pre-process image for model input """
    try:
        image = Image.open(io.BytesIO(image_content))
        image = image.resize((IMAGE_SIZE, IMAGE_SIZE))
        image_array = np.asarray(image)
            
        if image_array.shape[-1] == 4: # RGBA -> RGB
            image_array = image_array[..., :3]
            
        image_array = image_array.astype('float32') / 255.0
        
        return np.expand_dims(image_array, axis=0)
    except Exception as e:
        return None

def predict_with_keras_model(image_content):
    """ Perform image classification using Keras model and return top 3 predictions """
    
    if model is None or not CLASS_NAMES:
        return "Model or class names not loaded.", 0.0, []

    processed_image = preprocess_image(image_content)
    
    if processed_image is None:
        return "Could not process image file.", 0.0, []

    try:
        predictions = model.predict(processed_image)
        probabilities = predictions[0]
        
        top_n_indices = np.argsort(probabilities)[::-1][:3]
        
        top_predictions = []
        for i in top_n_indices:
            top_predictions.append({
                'label': CLASS_NAMES[i],
                'confidence': float(probabilities[i])
            })
        
        predicted_label = top_predictions[0]['label']
        confidence = top_predictions[0]['confidence']
        
        return predicted_label, confidence, top_predictions

    except Exception as e:
        return f"Error during Keras inference: {e}", 0.0, []
        
# --- 4. Flask Routes ---

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')


@app.route('/predict_with_filter', methods=['POST'])
def predict_with_filter():
    start_time = time.time()  
    
    if 'file' not in request.files:
        return jsonify({'error': 'No file'}), 400
    
    file = request.files['file']
    filter_type = request.form.get('filter', 'none')
    
    img = Image.open(file.stream)
    
   
    if filter_type == 'grayscale':
        img = img.convert('L').convert('RGB')
    elif filter_type == 'blur':
        img = img.filter(ImageFilter.GaussianBlur(radius=5))
    
    img_byte_arr = io.BytesIO()
    img.save(img_byte_arr, format='JPEG')
    image_content = img_byte_arr.getvalue()
    
   
    predicted_label, confidence, top_predictions = predict_with_keras_model(image_content)
    
   
    inference_time = (time.time() - start_time) * 1000 
    
    return jsonify({
        'success': True,
        'prediction': predicted_label,
        'confidence': f"{confidence * 100:.2f}%",
        'inference_time': f"{inference_time:.2f}ms", 
        'top_predictions': [
            {'label': p['label'], 'confidence_percent': f"{p['confidence'] * 100:.2f}%"}
            for p in top_predictions
        ]
    })

@app.route('/report_error', methods=['POST'])
def report_error():
    data = request.json
    wrong_prediction = data.get('wrong_prediction')
    correct_label = data.get('correct_label')
    filter_used = data.get('filter')
    
    # ログファイルに保存（将来の再学習用データセットになります）
    file_exists = os.path.isfile('error_log.csv')
    with open('error_log.csv', 'a', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(['Wrong', 'Correct', 'Filter', 'Timestamp'])
        writer.writerow([wrong_prediction, correct_label, filter_used, time.ctime()])
        
    return jsonify({'success': True, 'message': 'Feedback recorded!'})

# --- 5. Application Execution ---

if __name__ == '__main__':
    load_model_and_classes() 
    
    if model is not None and CLASS_NAMES:
         # Note: Change debug=False for production environment
         app.run(debug=True)
    else:
         print("\n🚨 Model failed to load, application will not run.")