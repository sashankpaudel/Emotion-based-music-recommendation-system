"""Read a user's Spotify playlists with spotipy.

Credentials come from the SPOTIPY_CLIENT_ID, SPOTIPY_CLIENT_SECRET and
SPOTIPY_REDIRECT_URI environment variables (or a .env file). The OAuth token
is cached in ``.cache``, which is git-ignored and must never be committed.
"""

from __future__ import annotations

import os
import re

import pandas as pd
import spotipy
from dotenv import load_dotenv
from spotipy.oauth2 import SpotifyOAuth

from emotion_music import config

PLAYLIST_ID_RE = re.compile(r"(?:playlist[/:])?([A-Za-z0-9]{22})(?:\?.*)?$")


def get_client() -> spotipy.Spotify:
    load_dotenv()
    missing = [v for v in ("SPOTIPY_CLIENT_ID", "SPOTIPY_CLIENT_SECRET") if not os.environ.get(v)]
    if missing:
        raise RuntimeError(
            f"Missing {', '.join(missing)}. Copy .env.example to .env and fill it in."
        )
    auth = SpotifyOAuth(
        scope=config.SPOTIFY_SCOPE,
        redirect_uri=os.environ.get("SPOTIPY_REDIRECT_URI", config.DEFAULT_REDIRECT_URI),
    )
    return spotipy.Spotify(auth_manager=auth)


def _all_items(sp: spotipy.Spotify, page: dict) -> list[dict]:
    items = list(page["items"])
    while page.get("next"):
        page = sp.next(page)
        items.extend(page["items"])
    return items


def find_playlist_id(sp: spotipy.Spotify, playlist: str) -> str:
    """Accept a playlist URL, URI, ID or the name of one of the user's playlists."""
    match = PLAYLIST_ID_RE.search(playlist.strip())
    if match:
        return match.group(1)
    playlists = _all_items(sp, sp.current_user_playlists())
    for item in playlists:
        if item["name"].lower() == playlist.lower():
            return item["id"]
    names = ", ".join(sorted(item["name"] for item in playlists)) or "(none)"
    raise ValueError(f"No playlist named {playlist!r}. Your playlists: {names}")


def playlist_tracks(sp: spotipy.Spotify, playlist: str) -> pd.DataFrame:
    """Return the playlist's tracks with columns ``id``, ``name``, ``artist``, ``date_added``."""
    playlist_id = find_playlist_id(sp, playlist)
    rows = []
    for item in _all_items(sp, sp.playlist_items(playlist_id, additional_types=("track",))):
        track = item.get("track")
        if not track or not track.get("id"):  # local files and removed tracks have no id
            continue
        rows.append(
            {
                "id": track["id"],
                "name": track["name"],
                "artist": track["artists"][0]["name"] if track["artists"] else "",
                "date_added": item.get("added_at"),
            }
        )
    return pd.DataFrame(rows, columns=["id", "name", "artist", "date_added"])
