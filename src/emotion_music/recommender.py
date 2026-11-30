"""Content-based song recommendations filtered by the listener's emotion.

Each song is turned into a feature vector (TF-IDF of its genres, release year,
popularity bucket and scaled audio features). A playlist is summarised as a
recency-weighted sum of its songs' vectors, and the songs most similar to that
summary (cosine similarity) are recommended, limited to the moods that suit
the detected emotion.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

from emotion_music import config

# Which song moods to recommend for each detected facial emotion.
EMOTION_TO_MOODS: dict[str, tuple[str, ...]] = {
    "Angry": ("Energetic", "Calm"),
    "Disgust": ("Energetic", "Happy", "Calm"),
    "Fear": ("Happy", "Calm"),
    "Happy": ("Happy", "Calm"),
    "Neutral": ("Happy", "Sad", "Energetic", "Calm"),
    "Sad": ("Sad", "Happy", "Calm"),
    "Surprise": ("Energetic", "Happy", "Sad"),
}

AUDIO_FEATURES = [
    "valence",
    "acousticness",
    "danceability",
    "energy",
    "instrumentalness",
    "liveness",
    "loudness",
    "speechiness",
    "tempo",
]
SONG_COLUMNS = ["id", "name", "artists", "year", "popularity", "Mood", "consolidates_genre_lists"]

# Relative importance of each feature group.
YEAR_WEIGHT = 0.5
POPULARITY_WEIGHT = 0.15
AUDIO_WEIGHT = 0.2
# Playlist songs lose weight by this factor for every month older than the newest song.
RECENCY_WEIGHT_FACTOR = 1.09


@dataclass
class FeatureSet:
    ids: np.ndarray
    matrix: sparse.csr_matrix

    def rows_for(self, song_ids) -> np.ndarray:
        return np.isin(self.ids, list(song_ids))


def parse_list(value: str) -> list[str]:
    """Parse the dataset's stringified Python lists, e.g. "['pop', 'dance pop']"."""
    try:
        parsed = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return []
    return [str(item) for item in parsed] if isinstance(parsed, list) else []


def _parse_genres(value: str) -> list[str]:
    return [genre.replace(" ", "_") for genre in parse_list(value)]


def load_songs(path: str | Path = config.SONGS_CSV) -> pd.DataFrame:
    """Load the mood-labelled Spotify dataset."""
    songs = pd.read_csv(path, usecols=SONG_COLUMNS + AUDIO_FEATURES)
    songs = songs.drop_duplicates("id").reset_index(drop=True)
    songs["genres"] = songs["consolidates_genre_lists"].map(_parse_genres)
    songs["popularity_bucket"] = (songs["popularity"] // 5).astype(int)
    return songs


def _one_hot(values: pd.Series, weight: float) -> sparse.csr_matrix:
    return sparse.csr_matrix(pd.get_dummies(values).to_numpy(dtype=float) * weight)


def build_feature_set(songs: pd.DataFrame) -> FeatureSet:
    """Build one sparse feature row per song."""
    genre_text = songs["genres"].map(" ".join)
    tfidf = TfidfVectorizer(token_pattern=r"[^ ]+")
    genre_matrix = (
        tfidf.fit_transform(genre_text)
        if genre_text.str.len().any()
        else sparse.csr_matrix((len(songs), 0))
    )
    audio = MinMaxScaler().fit_transform(songs[AUDIO_FEATURES]) * AUDIO_WEIGHT
    matrix = sparse.hstack(
        [
            genre_matrix,
            sparse.csr_matrix(audio),
            _one_hot(songs["popularity_bucket"], POPULARITY_WEIGHT),
            _one_hot(songs["year"], YEAR_WEIGHT),
        ]
    ).tocsr()
    return FeatureSet(ids=songs["id"].to_numpy(), matrix=matrix)


def playlist_vector(
    features: FeatureSet, playlist: pd.DataFrame, weight_factor: float = RECENCY_WEIGHT_FACTOR
) -> sparse.csr_matrix:
    """Summarise a playlist (columns ``id``, optional ``date_added``) as one vector.

    Recently added songs count more: a song added ``m`` months before the newest
    one is weighted by ``weight_factor ** -m``.
    """
    mask = features.rows_for(playlist["id"])
    if not mask.any():
        raise ValueError(
            "None of the playlist's songs are in the dataset, so there is nothing to compare. "
            "Try a playlist with more well-known songs released before 2021."
        )

    weights = np.ones(mask.sum())
    if "date_added" in playlist:
        added = pd.to_datetime(playlist.set_index("id")["date_added"], utc=True)
        added = added[~added.index.duplicated()]
        dates = added.reindex(features.ids[mask])
        months_old = ((dates.max() - dates).dt.days // 30).fillna(0).to_numpy()
        weights = weight_factor ** (-months_old)

    return sparse.csr_matrix(features.matrix[mask].T @ weights)


def recommend(
    songs: pd.DataFrame,
    features: FeatureSet,
    playlist: pd.DataFrame,
    moods: tuple[str, ...] | None = None,
    n: int = 40,
) -> pd.DataFrame:
    """Return the ``n`` songs most similar to ``playlist``, excluding its own songs."""
    vector = playlist_vector(features, playlist)
    candidates = ~features.rows_for(playlist["id"])
    if moods is not None:
        candidates &= songs["Mood"].isin(moods).to_numpy()

    similarity = cosine_similarity(features.matrix[candidates], vector).ravel()
    result = songs.loc[candidates, ["id", "name", "artists", "year", "Mood"]].copy()
    result["similarity"] = similarity
    return result.nlargest(n, "similarity").reset_index(drop=True)


def recommend_for_emotion(
    emotion: str,
    songs: pd.DataFrame,
    playlist: pd.DataFrame,
    n: int = 40,
    features: FeatureSet | None = None,
) -> pd.DataFrame:
    """Recommend songs for a detected emotion, personalised to ``playlist``."""
    if emotion not in EMOTION_TO_MOODS:
        raise ValueError(f"Unknown emotion {emotion!r}. Expected one of {list(EMOTION_TO_MOODS)}")
    features = features or build_feature_set(songs)
    return recommend(songs, features, playlist, EMOTION_TO_MOODS[emotion], n)
