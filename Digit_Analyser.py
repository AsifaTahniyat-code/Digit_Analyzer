# ---------------- Import Required Libraries ----------------
import tensorflow as tf                   # For building and training neural networks
from tensorflow.keras import layers, models  # For creating Sequential models and layers
import matplotlib.pyplot as plt           # For plotting images

# ---------------- Load the MNIST Dataset ----------------
# MNIST is a dataset of handwritten digits (0–9)
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# ---------------- Normalize the Data ----------------
# Convert pixel values from 0–255 to 0–1 for faster training
x_train, x_test = x_train / 255.0, x_test / 255.0

# ---------------- Build the Neural Network Model ----------------
model = models.Sequential([
    # Flatten layer: Converts 28x28 images into 1D (784 values)
    layers.Flatten(input_shape=(28, 28)),

    # Hidden layer: 128 neurons with ReLU activation
    layers.Dense(128, activation='relu'),

    # Output layer: 10 neurons (for digits 0–9) with Softmax for probabilities
    layers.Dense(10, activation='softmax')
])

# ---------------- Compile the Model ----------------
# Adam optimizer + Sparse Categorical Crossentropy (since labels are integers)
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# ---------------- Train the Model ----------------
# Epochs = 5 means the entire dataset is seen 5 times during training
model.fit(x_train, y_train, epochs=5)

# ---------------- Evaluate the Model ----------------
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f"Test accuracy: {test_acc}")

# ---------------- Make Predictions ----------------
# Predict probabilities for all test images
predictions = model.predict(x_test)

# ---------------- Display the First Test Image with Prediction ----------------
plt.imshow(x_test[0], cmap=plt.cm.binary)               # Show the first test image
plt.title(f"Predicted: {predictions[0].argmax()}")      # Display predicted label
plt.show()
