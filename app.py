from flask import Flask, request, jsonify
import tensorflow as tf
import numpy as np
from PIL import Image
import io

app = Flask(__name__)

# Load the trained model
print("Loading model...")
try:
    model = tf.keras.models.load_model('mnist_cnn_model.keras')
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model (it might not be generated yet): {e}")

def preprocess_image(image):
    # Convert image to grayscale, resize to 28x28, and normalize
    image = image.convert('L')
    image = image.resize((28, 28))
    
    # In MNIST, digits are typically white on black background.
    # If the image comes as black on white (like a normal canvas), we may need to invert it.
    img_array = np.array(image)
    
    # Simple heuristic to invert if background is light
    if np.mean(img_array) > 127:
        img_array = 255 - img_array
        
    img_array = img_array / 255.0
    img_array = img_array.reshape(1, 28, 28, 1)
    return img_array

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided. Please send a file with key "image".'}), 400
        
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No selected file.'}), 400

    try:
        # Read the image file
        image = Image.open(io.BytesIO(file.read()))
        
        # Preprocess the image
        processed_img = preprocess_image(image)
        
        # Predict the digit
        predictions = model.predict(processed_img)
        predicted_digit = np.argmax(predictions[0])
        confidence = float(np.max(predictions[0]))
        
        return jsonify({
            'predicted_digit': int(predicted_digit),
            'confidence': confidence
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'running', 'model_loaded': 'model' in globals()})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
