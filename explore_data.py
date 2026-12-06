import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt

# STEP 1: Load MNIST dataset
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

# STEP 2: Display original dataset information
print("Training images:", x_train.shape)
print("Testing images:", x_test.shape)

print("\nOriginal minimum:", x_train.min())
print("Original maximum:", x_train.max())
print("Original data type:", x_train.dtype)

# STEP 3: Convert data type to float32
x_train = x_train.astype("float32")
x_test = x_test.astype("float32")

# STEP 4: Normalize pixel values
x_train = x_train / 255.0
x_test = x_test / 255.0

# STEP 5: Verify normalization
print("\nAfter normalization:")

print("Minimum:", x_train.min())
print("Maximum:", x_train.max())
print("Data type:", x_train.dtype)

# STEP 6: Display normalized image
plt.imshow(x_train[0], cmap="gray")
plt.title(f"Normalized Image - Label: {y_train[0]}")
plt.axis("off")
plt.show()
