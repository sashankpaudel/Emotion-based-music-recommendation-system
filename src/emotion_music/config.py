"""Project paths and settings."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"

SONGS_CSV = DATA_DIR / "kaggleMusicMoodFinal.csv"
MODEL_JSON = MODELS_DIR / "facialemotionmodel.json"
MODEL_WEIGHTS = MODELS_DIR / "facialemotionmodel.h5"

# Spotify credentials are read by spotipy from these environment variables
# (or a .env file): SPOTIPY_CLIENT_ID, SPOTIPY_CLIENT_SECRET, SPOTIPY_REDIRECT_URI.
DEFAULT_REDIRECT_URI = "http://127.0.0.1:3001"
SPOTIFY_SCOPE = "user-library-read playlist-read-private"
