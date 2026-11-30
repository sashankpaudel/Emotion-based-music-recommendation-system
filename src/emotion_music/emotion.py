"""Detect a face in an image and classify its emotion with a CNN trained on FER-2013."""

from __future__ import annotations

import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from emotion_music import config

# Same order as the LabelEncoder used in notebooks/Trainmodel.ipynb (alphabetical).
EMOTIONS = ("Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise")
FACE_SIZE = 48


@dataclass
class Detection:
    emotion: str
    confidence: float
    box: tuple[int, int, int, int]  # x, y, width, height


@lru_cache(maxsize=1)
def _face_cascade() -> cv2.CascadeClassifier:
    return cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


@lru_cache(maxsize=1)
def load_model(json_path: Path = config.MODEL_JSON, weights_path: Path = config.MODEL_WEIGHTS):
    """Load the Keras 2 model saved as JSON architecture + HDF5 weights.

    TensorFlow is imported lazily so the recommender can be used without it.
    ``tf_keras`` is Keras 2, which can read the legacy model format.
    """
    from tf_keras.models import model_from_json

    model = model_from_json(Path(json_path).read_text())
    model.load_weights(str(weights_path))
    return model


def preprocess_face(gray_face: np.ndarray) -> np.ndarray:
    """Resize a grayscale face crop to the model input shape (1, 48, 48, 1) in [0, 1]."""
    face = cv2.resize(gray_face, (FACE_SIZE, FACE_SIZE))
    return face.reshape(1, FACE_SIZE, FACE_SIZE, 1).astype("float32") / 255.0


def detect_faces(gray: np.ndarray) -> list[tuple[int, int, int, int]]:
    faces = _face_cascade().detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
    # Largest face first, so the person closest to the camera wins.
    return sorted(
        (tuple(int(v) for v in f) for f in faces), key=lambda f: f[2] * f[3], reverse=True
    )


def detect_emotion(image_bgr: np.ndarray, model=None) -> Detection | None:
    """Return the emotion of the largest face in a BGR image, or None if no face is found."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    faces = detect_faces(gray)
    if not faces:
        return None
    x, y, w, h = faces[0]
    model = model or load_model()
    probabilities = model.predict(preprocess_face(gray[y : y + h, x : x + w]), verbose=0)[0]
    index = int(np.argmax(probabilities))
    return Detection(EMOTIONS[index], float(probabilities[index]), (x, y, w, h))


def detect_emotion_from_file(path: str | Path, model=None) -> Detection | None:
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return detect_emotion(image, model)


def detect_emotion_from_webcam(
    camera_index: int = 0, stable_seconds: float = 2.0, timeout: float = 30.0, show: bool = True
) -> Detection | None:
    """Watch the webcam until the same emotion is seen for ``stable_seconds``.

    Returns None if no stable emotion is found before ``timeout`` or the user presses ``q``.
    """
    model = load_model()
    capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open camera {camera_index}")

    current: Detection | None = None
    since = 0.0
    deadline = time.monotonic() + timeout
    try:
        while time.monotonic() < deadline:
            ok, frame = capture.read()
            if not ok:
                break
            detection = detect_emotion(frame, model)
            now = time.monotonic()
            if detection is None or current is None or detection.emotion != current.emotion:
                current, since = detection, now
            elif now - since >= stable_seconds:
                return current

            if show:
                if detection:
                    x, y, w, h = detection.box
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
                    cv2.putText(
                        frame,
                        detection.emotion,
                        (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        (0, 0, 255),
                        2,
                    )
                cv2.imshow("Emotion detection (press q to quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        capture.release()
        if show:
            cv2.destroyAllWindows()
    return None
