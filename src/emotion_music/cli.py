"""Command-line entry point: detect an emotion, then recommend songs.

Examples:
    emotion-music --image face.jpg --playlist "My Favourites"
    emotion-music --webcam --playlist https://open.spotify.com/playlist/<id>
    emotion-music --emotion Happy --playlist-csv my_playlist.csv
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from emotion_music import config, recommender
from emotion_music.emotion import EMOTIONS


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="emotion-music", description="Recommend songs based on your facial emotion."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", help="path to a photo with a face")
    source.add_argument("--webcam", action="store_true", help="detect emotion from the webcam")
    source.add_argument("--emotion", choices=EMOTIONS, help="skip detection and use this emotion")

    playlist = parser.add_mutually_exclusive_group(required=True)
    playlist.add_argument("--playlist", help="Spotify playlist URL, ID or name (needs .env)")
    playlist.add_argument(
        "--playlist-csv", help="offline mode: CSV with an 'id' column of Spotify track IDs"
    )

    parser.add_argument("--top", type=int, default=20, help="number of songs (default 20)")
    parser.add_argument("--songs-csv", default=str(config.SONGS_CSV), help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def detect(args: argparse.Namespace) -> str | None:
    if args.emotion:
        return args.emotion
    from emotion_music import emotion  # imports TensorFlow, so only when needed

    if args.webcam:
        detection = emotion.detect_emotion_from_webcam()
    else:
        detection = emotion.detect_emotion_from_file(args.image)
    if detection is None:
        return None
    print(f"Detected emotion: {detection.emotion} ({detection.confidence:.0%} confidence)")
    return detection.emotion


def load_playlist(args: argparse.Namespace) -> pd.DataFrame:
    if args.playlist_csv:
        return pd.read_csv(args.playlist_csv)
    from emotion_music import spotify

    return spotify.playlist_tracks(spotify.get_client(), args.playlist)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    detected = detect(args)
    if detected is None:
        print("No face detected. Try a clearer, front-facing photo.", file=sys.stderr)
        return 1

    playlist = load_playlist(args)
    songs = recommender.load_songs(args.songs_csv)
    try:
        picks = recommender.recommend_for_emotion(detected, songs, playlist, n=args.top)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1

    moods = ", ".join(recommender.EMOTION_TO_MOODS[detected])
    print(f"\nTop {len(picks)} songs for a {detected.lower()} mood ({moods}):\n")
    for rank, song in enumerate(picks.itertuples(), start=1):
        artists = ", ".join(recommender.parse_list(song.artists)) or song.artists
        print(f"{rank:>3}. {song.name} by {artists} [{song.Mood}]")
        print(f"     https://open.spotify.com/track/{song.id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
