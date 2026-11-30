"""REST endpoints: detect an emotion from a photo, then recommend songs for it."""

from __future__ import annotations

import base64
import binascii
import logging
import os
from functools import lru_cache

import cv2
import numpy as np
import pandas as pd
from rest_framework import status
from rest_framework.decorators import api_view
from rest_framework.response import Response

from emotion_music import config, recommender

logger = logging.getLogger(__name__)

EXAMPLE_PLAYLIST = config.PROJECT_ROOT / "examples" / "playlist.csv"
MAX_RESULTS = 50


@lru_cache(maxsize=1)
def _catalogue():
    """Load the song dataset and its feature matrix once per process (takes a few seconds)."""
    songs = recommender.load_songs()
    return songs, recommender.build_feature_set(songs)


@lru_cache(maxsize=1)
def _spotify_client():
    """Client-credentials Spotify client used only to look up album art, or None."""
    if not (os.environ.get("SPOTIPY_CLIENT_ID") and os.environ.get("SPOTIPY_CLIENT_SECRET")):
        return None
    import spotipy
    from spotipy.oauth2 import SpotifyClientCredentials

    return spotipy.Spotify(auth_manager=SpotifyClientCredentials())


def _album_art(track_ids: list[str]) -> dict[str, str]:
    sp = _spotify_client()
    if sp is None:
        return {}
    art = {}
    try:
        for start in range(0, len(track_ids), 50):
            for track in sp.tracks(track_ids[start : start + 50])["tracks"]:
                if track and track["album"]["images"]:
                    art[track["id"]] = track["album"]["images"][0]["url"]
    except Exception:  # album art is optional; never fail the request for it
        logger.exception("Could not fetch album art from Spotify")
    return art


def _decode_image(data: str) -> np.ndarray | None:
    if "," in data:  # strip a "data:image/jpeg;base64," prefix
        data = data.split(",", 1)[1]
    try:
        buffer = np.frombuffer(base64.b64decode(data, validate=True), np.uint8)
    except (binascii.Error, ValueError):
        return None
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR) if buffer.size else None


@api_view(["GET"])
def health(request):
    return Response({"status": "ok"})


@api_view(["POST"])
def detect_emotion(request):
    """Body: ``{"image": "<base64 JPEG/PNG>"}``. Returns the emotion of the largest face."""
    image = _decode_image(str(request.data.get("image", "")))
    if image is None:
        return Response(
            {"error": "Send a base64-encoded image."}, status=status.HTTP_400_BAD_REQUEST
        )

    from emotion_music.emotion import detect_emotion as detect  # imports TensorFlow lazily

    detection = detect(image)
    if detection is None:
        return Response(
            {"error": "No face detected. Face the camera in good light and try again."},
            status=status.HTTP_422_UNPROCESSABLE_ENTITY,
        )
    return Response(
        {
            "emotion": detection.emotion,
            "confidence": round(detection.confidence, 3),
            "box": detection.box,
        }
    )


@api_view(["POST"])
def recommendations(request):
    """Body: ``{"emotion": "Happy", "track_ids": [...], "limit": 20}``.

    ``track_ids`` are Spotify track IDs from the listener's playlist. Without
    them, a built-in example playlist is used, so no Spotify login is needed.
    """
    emotion = request.data.get("emotion")
    if emotion not in recommender.EMOTION_TO_MOODS:
        return Response(
            {"error": f"emotion must be one of {list(recommender.EMOTION_TO_MOODS)}"},
            status=status.HTTP_400_BAD_REQUEST,
        )
    try:
        limit = max(1, min(int(request.data.get("limit", 20)), MAX_RESULTS))
    except (TypeError, ValueError):
        limit = 20

    track_ids = request.data.get("track_ids") or []
    if track_ids:
        playlist = pd.DataFrame({"id": [str(t) for t in track_ids]})
        source = "your playlist"
    else:
        playlist = pd.read_csv(EXAMPLE_PLAYLIST)
        source = "example playlist"

    songs, features = _catalogue()
    try:
        picks = recommender.recommend_for_emotion(emotion, songs, playlist, limit, features)
    except ValueError as exc:
        return Response({"error": str(exc)}, status=status.HTTP_422_UNPROCESSABLE_ENTITY)

    art = _album_art(picks["id"].tolist())
    results = [
        {
            "id": row.id,
            "name": row.name,
            "artists": recommender.parse_list(row.artists) or [row.artists],
            "year": int(row.year),
            "mood": row.Mood,
            "similarity": round(float(row.similarity), 4),
            "image": art.get(row.id),
            "url": f"https://open.spotify.com/track/{row.id}",
        }
        for row in picks.itertuples()
    ]
    return Response(
        {
            "emotion": emotion,
            "moods": list(recommender.EMOTION_TO_MOODS[emotion]),
            "source": source,
            "results": results,
        }
    )
