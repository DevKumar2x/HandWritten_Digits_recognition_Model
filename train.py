import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt

# STEP 1: Load MNIST dataset
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

# STEP 2: Normalize images
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# STEP 3: Create neural network
model = keras.Sequential([
    keras.Input(shape=(28, 28)),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dense(10, activation="softmax")
])

# STEP 4: Compile model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# STEP 5: Train model
history = model.fit(
    x_train,
    y_train,
    epochs=5,
    batch_size=32,
    validation_split=0.1
)

# STEP 6: Evaluate model
test_loss, test_accuracy = model.evaluate(x_test, y_test)

print("\n--- Model Evaluation ---")
print("Testing Loss:", test_loss)
print("Testing Accuracy:", test_accuracy * 100, "%")

# STEP 7: Save the trained model
model.save("digit_recognition.keras")
print("Model saved successfully!")
