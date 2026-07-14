import cv2
import numpy as np
import tensorflow as tf



print("Loading MobileNet Model...")

model = tf.keras.models.load_model("models/mobilenet_face_spoof.keras")

print("Model Loaded Successfully!")



face_cascade = cv2.CascadeClassifier(
    "haarcascade_frontalface_default.xml"
)

if face_cascade.empty():
    print("Error: Haar Cascade file not found!")
    exit()



cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot Open Webcam")
    exit()

print("--------------------------------")
print("Webcam Started")
print("Press Q to Exit")
print("--------------------------------")



while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=4,
        minSize=(50, 50)
    )

    for (x, y, w, h) in faces:

        face = frame[y:y+h, x:x+w]

        if face.size == 0:
            continue

        face = cv2.resize(face, (224, 224))
        face = face.astype(np.float32) / 255.0
        face = np.expand_dims(face, axis=0)

        prediction = model.predict(face, verbose=0)[0][0]

       
        if prediction < 0.5:
            label = "REAL"
            confidence = (1 - prediction) * 100
            color = (0, 255, 0)
        else:
            label = "FAKE"
            confidence = prediction * 100
            color = (0, 0, 255)

        
        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            color,
            2
        )

        
        cv2.putText(
            frame,
            f"{label} {confidence:.1f}%",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

    cv2.imshow("Face Spoof Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()