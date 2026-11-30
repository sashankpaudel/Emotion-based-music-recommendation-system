# Web app

A React frontend and a Django REST API around the `emotion_music` package.

- **Mood page**: take a webcam snapshot or upload a photo, see the detected emotion, then get song recommendations. Works without a Spotify account.
- **Library and player**: optional. Sign in with Spotify to browse your playlists, and use one of them to personalise the recommendations.

```
React (webapp/frontend) ──POST /api/emotion/─────────► Django (webapp/backend) ──► emotion_music.emotion
                        ──POST /api/recommendations/──►                       ──► emotion_music.recommender
                        ──Spotify Web API (PKCE login, your playlists)
```

## Run it locally

Two terminals, both started from the repository root.

**Backend** (Python 3.10+):

```bash
pip install -e ".[model]" -r webapp/backend/requirements.txt
cd webapp/backend
DJANGO_DEBUG=True python manage.py runserver 127.0.0.1:8000
```

On Windows PowerShell, set the variable with `$env:DJANGO_DEBUG="True"` before running `runserver`.

**Frontend** (Node 18+):

```bash
cd webapp/frontend
cp .env.example .env
npm ci
npm start
```

Open **http://127.0.0.1:3000**. Use `127.0.0.1`, not `localhost`, because Spotify only accepts loopback IP redirect URIs.

## API

| Endpoint | Body | Response |
| --- | --- | --- |
| `GET /api/health/` | none | `{"status": "ok"}` |
| `POST /api/emotion/` | `{"image": "<base64 or data URL>"}` | `{"emotion", "confidence", "box"}`; 422 if no face is found |
| `POST /api/recommendations/` | `{"emotion": "Sad", "track_ids": [...], "limit": 20}` | `{"moods", "source", "results": [{id, name, artists, mood, similarity, image, url}]}` |

`track_ids` is optional. Without it, `examples/playlist.csv` is used.

If `SPOTIPY_CLIENT_ID` and `SPOTIPY_CLIENT_SECRET` are set in the root `.env`, album art is added to the results.

## Spotify setup (optional)

1. In the [Spotify Developer Dashboard](https://developer.spotify.com/dashboard), create an app and add `http://127.0.0.1:3000/` as a redirect URI.
2. Put the **client ID** (never the secret) in `webapp/frontend/.env` as `REACT_APP_SPOTIFY_CLIENT_ID`.

The frontend uses the Authorization Code + PKCE flow, so no secret is needed in the browser.

Spotify removed 30-second previews, related artists and featured playlists for new apps in late 2024. The player therefore links to Spotify instead of playing previews.

## Tests

```bash
cd webapp/backend && python manage.py test api
cd webapp/frontend && CI=true npm run build
```
