import pandas as pd
import pytest

from emotion_music import recommender
from emotion_music.emotion import EMOTIONS

GENRES = {
    "Happy": "['dance pop', 'pop']",
    "Sad": "['acoustic', 'sad indie']",
    "Energetic": "['edm', 'electro house']",
    "Calm": "['ambient', 'lo-fi']",
}


def make_song(i, mood, **overrides):
    song = {
        "id": f"id{i:02d}",
        "name": f"Song {i}",
        "artists": f"['Artist {i}']",
        "year": 2000 + i % 5,
        "popularity": 10 * (i % 10),
        "Mood": mood,
        "consolidates_genre_lists": GENRES[mood],
        **{feature: (i % 7) / 7 for feature in recommender.AUDIO_FEATURES},
    }
    song.update(overrides)
    return song


@pytest.fixture
def songs_csv(tmp_path):
    moods = ["Happy", "Sad", "Energetic", "Calm"]
    rows = [make_song(i, moods[i % 4]) for i in range(40)]
    rows.append(make_song(0, "Happy"))  # duplicate id should be dropped
    path = tmp_path / "songs.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


@pytest.fixture
def songs(songs_csv):
    return recommender.load_songs(songs_csv)


def test_every_detectable_emotion_has_moods():
    assert set(EMOTIONS) == set(recommender.EMOTION_TO_MOODS)


def test_load_songs_parses_genres_and_drops_duplicates(songs):
    assert len(songs) == 40
    assert songs.loc[0, "genres"] == ["dance_pop", "pop"]
    assert songs["popularity_bucket"].between(0, 20).all()


def test_parse_list_handles_bad_values():
    assert recommender.parse_list("['a', 'b']") == ["a", "b"]
    assert recommender.parse_list("not a list") == []
    assert recommender.parse_list("42") == []


def test_feature_set_has_one_row_per_song(songs):
    features = recommender.build_feature_set(songs)
    assert features.matrix.shape[0] == len(songs)
    assert list(features.ids) == list(songs["id"])


def test_recommendations_exclude_playlist_and_respect_moods(songs):
    playlist = pd.DataFrame({"id": ["id00", "id04", "id08"]})  # Happy songs
    picks = recommender.recommend_for_emotion("Fear", songs, playlist, n=5)

    assert len(picks) == 5
    assert not picks["id"].isin(playlist["id"]).any()
    assert set(picks["Mood"]) <= {"Happy", "Calm"}
    assert picks["similarity"].is_monotonic_decreasing


def test_similar_songs_rank_first(songs):
    playlist = pd.DataFrame({"id": ["id00", "id04"]})  # Happy, dance pop
    picks = recommender.recommend_for_emotion("Neutral", songs, playlist, n=3)
    assert (picks["Mood"] == "Happy").all()


def test_recent_songs_weigh_more(songs):
    features = recommender.build_feature_set(songs)
    playlist = pd.DataFrame(
        {"id": ["id00", "id01"], "date_added": ["2024-01-01T00:00:00Z", "2020-01-01T00:00:00Z"]}
    )
    picks = recommender.recommend(songs, features, playlist, n=3)
    # id00 (Happy) was added 4 years after id01 (Sad), so Happy songs should dominate.
    assert picks.loc[0, "Mood"] == "Happy"


def test_playlist_outside_dataset_raises(songs):
    playlist = pd.DataFrame({"id": ["unknown-track"]})
    with pytest.raises(ValueError, match="None of the playlist's songs"):
        recommender.recommend_for_emotion("Happy", songs, playlist)


def test_unknown_emotion_raises(songs):
    with pytest.raises(ValueError, match="Unknown emotion"):
        recommender.recommend_for_emotion("Bored", songs, pd.DataFrame({"id": ["id00"]}))
