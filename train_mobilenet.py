import os
import cv2
import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping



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

        img = img.astype("float32") / 255.0

        images.append(img)
        labels.append(label)


print("Loading Real Images...")
load_images(REAL_PATH, 0)

print("Loading Fake Images...")
load_images(FAKE_PATH, 1)

images = np.array(images)
labels = np.array(labels)

print("\nDataset Loaded Successfully!")
print("Total Images :", len(images))



X_train, X_test, y_train, y_test = train_test_split(
    images,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

print("\nDataset Split Successfully!")
print("Training Images :", X_train.shape)
print("Testing Images :", X_test.shape)



print("\nBuilding MobileNetV2 Model...\n")

base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation="relu")(x)
x = Dropout(0.5)(x)

output = Dense(1, activation="sigmoid")(x)

model = Model(inputs=base_model.input, outputs=output)

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print("MobileNetV2 Model Created Successfully!\n")
model.summary()



early_stop = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)



print("\nTraining Started...\n")

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=10,
    batch_size=32,
    callbacks=[early_stop]
)



loss, accuracy = model.evaluate(X_test, y_test)

print("\n==============================")
print("Accuracy :", accuracy * 100)
print("Loss :", loss)
print("==============================")



os.makedirs("models", exist_ok=True)

model.save("models/mobilenet_face_spoof.keras")

print("\nModel Saved Successfully!")
print("Location : models/mobilenet_face_spoof.keras")

print("\nProject Completed Successfully!")