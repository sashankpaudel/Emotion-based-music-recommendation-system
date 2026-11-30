import numpy as np
import pytest

from emotion_music import config, emotion


def test_preprocess_face_shape_and_range():
    face = np.full((120, 90), 255, dtype=np.uint8)
    batch = emotion.preprocess_face(face)
    assert batch.shape == (1, 48, 48, 1)
    assert batch.dtype == np.float32
    assert batch.max() == pytest.approx(1.0)


def test_no_face_returns_none_without_loading_model():
    blank = np.zeros((200, 200, 3), dtype=np.uint8)
    assert emotion.detect_emotion(blank, model=object()) is None


def test_missing_image_raises():
    with pytest.raises(FileNotFoundError):
        emotion.detect_emotion_from_file("does-not-exist.jpg")


def test_model_files_are_present():
    assert config.MODEL_JSON.exists()
    assert config.MODEL_WEIGHTS.exists()


def test_model_loads_and_predicts_seven_emotions():
    pytest.importorskip("tf_keras", reason="install the [model] extra to run this test")
    model = emotion.load_model()
    probabilities = model.predict(np.zeros((1, 48, 48, 1), dtype="float32"), verbose=0)
    assert probabilities.shape == (1, len(emotion.EMOTIONS))
    assert probabilities.sum() == pytest.approx(1.0, rel=1e-3)
