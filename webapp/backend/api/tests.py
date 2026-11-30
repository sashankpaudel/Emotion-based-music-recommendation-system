import base64
from unittest import mock

import cv2
import numpy as np
import pandas as pd
from django.test import SimpleTestCase

from api import views
from emotion_music import recommender
from emotion_music.emotion import Detection


def _songs():
    moods = ["Happy", "Sad", "Energetic", "Calm"]
    rows = []
    for i in range(20):
        rows.append(
            {
                "id": f"id{i:02d}",
                "name": f"Song {i}",
                "artists": f"['Artist {i}']",
                "year": 2000 + i % 3,
                "popularity": 50,
                "Mood": moods[i % 4],
                "genres": ["pop"] if i % 2 else ["rock"],
                "popularity_bucket": 10,
                **{f: (i % 5) / 5 for f in recommender.AUDIO_FEATURES},
            }
        )
    songs = pd.DataFrame(rows)
    return songs, recommender.build_feature_set(songs)


def _jpeg_base64():
    ok, buffer = cv2.imencode(".jpg", np.zeros((64, 64, 3), dtype=np.uint8))
    return base64.b64encode(buffer.tobytes()).decode()


class HealthTests(SimpleTestCase):
    def test_health(self):
        self.assertEqual(self.client.get("/api/health/").json(), {"status": "ok"})


class DetectEmotionTests(SimpleTestCase):
    def test_rejects_invalid_base64(self):
        response = self.client.post("/api/emotion/", {"image": "not base64!"}, "application/json")
        self.assertEqual(response.status_code, 400)

    @mock.patch("emotion_music.emotion.detect_emotion", return_value=None)
    def test_no_face_returns_422(self, _detect):
        response = self.client.post("/api/emotion/", {"image": _jpeg_base64()}, "application/json")
        self.assertEqual(response.status_code, 422)

    @mock.patch(
        "emotion_music.emotion.detect_emotion",
        return_value=Detection("Happy", 0.91234, (1, 2, 30, 30)),
    )
    def test_detected_emotion(self, _detect):
        image = "data:image/jpeg;base64," + _jpeg_base64()
        response = self.client.post("/api/emotion/", {"image": image}, "application/json")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["emotion"], "Happy")
        self.assertEqual(response.json()["confidence"], 0.912)


@mock.patch.object(views, "_catalogue", side_effect=_songs)
@mock.patch.object(views, "_album_art", return_value={})
class RecommendationTests(SimpleTestCase):
    def post(self, body):
        return self.client.post("/api/recommendations/", body, "application/json")

    def test_unknown_emotion(self, *_):
        self.assertEqual(self.post({"emotion": "Bored"}).status_code, 400)

    def test_with_track_ids(self, *_):
        response = self.post({"emotion": "Sad", "track_ids": ["id01", "id05"], "limit": 3})
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["source"], "your playlist")
        self.assertEqual(len(data["results"]), 3)
        self.assertTrue({r["mood"] for r in data["results"]} <= {"Sad", "Calm"})
        self.assertNotIn("id01", [r["id"] for r in data["results"]])

    def test_playlist_outside_dataset(self, *_):
        response = self.post({"emotion": "Happy", "track_ids": ["unknown"]})
        self.assertEqual(response.status_code, 422)
