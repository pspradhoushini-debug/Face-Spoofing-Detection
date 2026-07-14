import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import Flatten, Dense, Dropout


REAL_PATH = "dataset/training_real"
FAKE_PATH = "dataset/training_fake"

IMG_SIZE = 224

images = []
labels = []


def load_images(folder, label):
    for file in os.listdir(folder):

        img_path = os.path.join(folder, file)

        img = cv2.imread(img_path)

        if img is None:
            continue

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

        images.append(img)
        labels.append(label)

print("Loading Real Images...")
load_images(REAL_PATH, 0)

print("Loading Fake Images...")
load_images(FAKE_PATH, 1)


images = np.array(images, dtype="float32") / 255.0
labels = np.array(labels)

print("\nDataset Loaded Successfully!")
print("Total Images:", len(images))


X_train, X_test, y_train, y_test = train_test_split(
    images,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

print("\nDataset Split Successfully!")
print("Training Images:", X_train.shape)
print("Testing Images:", X_test.shape)


model = Sequential([

    Conv2D(32, (3,3), activation="relu", input_shape=(224,224,3)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation="relu"),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), activation="relu"),
    MaxPooling2D(2,2),

    Flatten(),

    Dense(128, activation="relu"),

    Dropout(0.5),

    Dense(1, activation="sigmoid")

])


model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print("\nCNN Model Created Successfully!\n")

model.summary()


print("\nTraining Started...\n")

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=5,
    batch_size=32
)


loss, accuracy = model.evaluate(X_test, y_test)

print("\n==============================")
print("Test Accuracy :", accuracy * 100)
print("Test Loss :", loss)
print("==============================")


os.makedirs("models", exist_ok=True)

model.save("models/face_spoof_model.keras")

print("\nModel Saved Successfully!")
print("Location : models/face_spoof_model.keras")

print("\nProject Training Completed Successfully!")