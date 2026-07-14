import cv2
import numpy as np
import tensorflow as tf


model = tf.keras.models.load_model("models/face_spoof_model.keras")

face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")


if face_cascade.empty():
    print("Error loading Haar Cascade!")
    exit()


cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot open webcam")
    exit()

print("Webcam Started...")
print("Press 'Q' to Exit")

while True:

    ret, frame = cap.read()

    if not ret:
        print("Failed to capture frame")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5,
        minSize=(60, 60)
    )

    for (x, y, w, h) in faces:

        face = frame[y:y+h, x:x+w]

        face = cv2.resize(face, (224, 224))

        face = face.astype("float32") / 255.0

        face = np.expand_dims(face, axis=0)

        prediction = model.predict(face, verbose=0)[0][0]

        if prediction < 0.5:
            label = "REAL"
            color = (0, 255, 0)
            confidence = (1 - prediction) * 100
        else:
            label = "FAKE"
            color = (0, 0, 255)
            confidence = prediction * 100

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

        cv2.putText(
            frame,
            f"{label} {confidence:.1f}%",
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

    cv2.imshow("Face Spoof Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()