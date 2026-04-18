import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# 1. Data Loading & Preprocessing
# ==========================================
print("Loading and preprocessing data...")
# Load the MNIST dataset
mnist = tf.keras.datasets.mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Normalize pixel values to be between 0 and 1
# This helps the neural network converge faster during training
x_train, x_test = x_train / 255.0, x_test / 255.0

# Reshape the data for the CNN
# CNNs expect input data in the format of (batch_size, height, width, channels)
# MNIST images are grayscale, so the number of channels is 1
x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)


# ==========================================
# 2. Model Architecture
# ==========================================
print("Building the model...")
model = models.Sequential()

# Convolutional Layer (Conv2D)
# Why: Learns to detect local spatial patterns (like edges, curves) by applying filters over the input image.
# We use 32 filters of size 3x3. Activation 'relu' introduces non-linearity.
model.add(layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)))

# Max Pooling Layer (MaxPooling2D)
# Why: Reduces the spatial dimensions (downsampling) of the image representation, 
# decreasing computation, reducing overfitting, and making feature detection scale invariant.
model.add(layers.MaxPooling2D((2, 2)))

# Second Convolutional & Max Pooling block to capture more complex features
model.add(layers.Conv2D(64, (3, 3), activation='relu'))
model.add(layers.MaxPooling2D((2, 2)))

# Flatten Layer
# Why: Converts the 2D feature maps extracted by the convolutional layers into a 1D vector. 
# This is necessary because Dense layers expect 1D input.
model.add(layers.Flatten())

# Dense Layer (Fully Connected Layer)
# Why: Combines the high-level features extracted by the previous layers to make final classifications.
# 64 units are used here for intermediate learning.
model.add(layers.Dense(64, activation='relu'))

# Output Classification Layer
# Why: 10 units correspond to the 10 possible digit classes (0-9). 
# We use 'softmax' activation (though it's handled internally if from_logits=True in loss, 
# here we output raw probabilities for simplicity, or we can just specify softmax).
model.add(layers.Dense(10, activation='softmax'))


# ==========================================
# 3. Compilation
# ==========================================
print("Compiling the model...")
# Optimizer: 'adam' is an efficient optimization algorithm that adapts learning rates well.
# Loss: 'sparse_categorical_crossentropy' is used because our labels are integers (0 to 9), not one-hot encoded vectors.
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])


# ==========================================
# 4. Training
# ==========================================
print("Training the model...")
# Training for 5 epochs. 
# validation_split=0.2 means 20% of the training data will be held back for validation.
history = model.fit(x_train, y_train, epochs=5, validation_split=0.2)


# ==========================================
# 5. Evaluation
# ==========================================
print("Evaluating the model...")
# Evaluate on the test dataset to get final performance metrics on unseen data
test_loss, test_acc = model.evaluate(x_test,  y_test, verbose=2)
print(f"\nFinal Test Accuracy: {test_acc:.4f}\n")

# Save the model
print("Saving the model...")
model.save('mnist_cnn_model.keras')

# Plotting Training and Validation Accuracy/Loss
plt.figure(figsize=(12, 4))

# Plot Accuracy
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Training and Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend(loc='lower right')

# Plot Loss
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Training and Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend(loc='upper right')

# Show the plots
plt.tight_layout()
plt.savefig('training_plot.png')
print("Plot saved as training_plot.png")
