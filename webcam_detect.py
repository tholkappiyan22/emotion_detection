"""
Real-time facial emotion detection using your trained model + webcam.

OpenCV's Haar Cascade locates faces in each frame (this part is NOT
trained by you - it's a classical face detector shipped with OpenCV).
Your own trained CNN then classifies the emotion of each detected face.

Run:
    python webcam_detect.py
Press 'q' to quit.
"""

import cv2
import numpy as np
from tensorflow.keras.models import load_model

from model import EMOTIONS, IMG_SIZE

MODEL_PATH = "saved_model/emotion_model.h5"

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

model = load_model(MODEL_PATH)


def preprocess_face(gray_frame, x, y, w, h):
    face = gray_frame[y:y + h, x:x + w]
    face = cv2.resize(face, (IMG_SIZE, IMG_SIZE))
    face = face.astype("float32") / 255.0
    face = np.expand_dims(face, axis=(0, -1))  # shape (1, 48, 48, 1)
    return face


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

        for (x, y, w, h) in faces:
            face_input = preprocess_face(gray, x, y, w, h)
            preds = model.predict(face_input, verbose=0)[0]
            emotion = EMOTIONS[np.argmax(preds)]
            confidence = np.max(preds)

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            label = f"{emotion} ({confidence*100:.0f}%)"
            cv2.putText(frame, label, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow("Emotion Detector", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
