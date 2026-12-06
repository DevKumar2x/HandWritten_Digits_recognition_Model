import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import numpy as np

# STEP 1: Load saved model
model = keras.models.load_model("digit_recognition.keras")

print("Trained model loaded successfully!")

# STEP 2: Load MNIST dataset
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

# STEP 3: Normalize testing images
x_test = x_test.astype("float32") / 255.0

# STEP 4: Predict testing images
predictions = model.predict(x_test)

# STEP 5: Predict first image
index = 0

predicted_digit = predictions[index].argmax()
actual_digit = y_test[index]

print("\n--- Single Image Prediction ---")
print("Actual Digit:", actual_digit)
print("Predicted Digit:", predicted_digit)

# STEP 6: Display first image
plt.imshow(x_test[index], cmap="gray")
plt.title(
    f"Actual: {actual_digit}, Predicted: {predicted_digit}"
)
plt.axis("off")
plt.show()

# STEP 7: Find incorrect predictions
predicted_labels = predictions.argmax(axis=1)

incorrect_indices = np.where(
    predicted_labels != y_test
)[0]

print("\n--- Prediction Analysis ---")
print("Total testing images:", len(y_test))
print("Correct predictions:", len(y_test) - len(incorrect_indices))
print("Incorrect predictions:", len(incorrect_indices))
