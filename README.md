# Emotion-Based Music Recommendation System

[![CI](https://github.com/sashankpaudel/Emotion-based-music-recommendation-system/actions/workflows/ci.yml/badge.svg)](https://github.com/sashankpaudel/Emotion-based-music-recommendation-system/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

Detects your emotion from a photo or webcam and recommends songs that suit it, personalised to one of your Spotify playlists.

```
photo / webcam ──► face detection (OpenCV) ──► CNN emotion classifier (Keras, FER-2013)
                                                        │  e.g. "Sad"
                                                        ▼
your Spotify playlist ──► playlist vector ──► cosine similarity over 156k songs,
                                              filtered to moods that suit the emotion
                                                        │
                                                        ▼
                                              top N song recommendations
```

## How it works

1. **Emotion detection.** A Haar cascade finds the largest face. A 4-block CNN trained on [FER-2013](https://www.kaggle.com/datasets/msambare/fer2013) classifies the 48×48 crop as one of: Angry, Disgust, Fear, Happy, Neutral, Sad or Surprise.
2. **Song moods.** Every song in a Kaggle Spotify dataset (156k tracks, 1921–2020) is labelled Happy, Sad, Energetic or Calm by a mood classifier trained on `data/data_moods.csv` (see `notebooks/Data_Preparation_with_Mood_Classifier.ipynb`).
3. **Emotion → moods.** Each emotion maps to a set of song moods. For example, *Fear* maps to Happy and Calm. The mapping is in `EMOTION_TO_MOODS` in [`recommender.py`](src/emotion_music/recommender.py).
4. **Content-based filtering.** Each song becomes a feature vector built from:
   - TF-IDF of its genres
   - scaled audio features (valence, energy, …)
   - popularity bucket
   - release year

   Your playlist is summarised as one vector, with recently added songs weighted more heavily. The most similar songs in the chosen moods are recommended.

## Getting started

```bash
git clone https://github.com/sashankpaudel/Emotion-based-music-recommendation-system.git
cd Emotion-based-music-recommendation-system
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -e ".[model]"              # drop [model] to skip TensorFlow
```

### Try it without Spotify or a camera

```bash
emotion-music --emotion Sad --playlist-csv examples/playlist.csv --top 10
```

### Use your face and your Spotify playlist

1. Create an app in the [Spotify Developer Dashboard](https://developer.spotify.com/dashboard) and add `http://127.0.0.1:3001` as a redirect URI.
2. `cp .env.example .env` and fill in the client ID and secret.
3. Run either of these:

```bash
emotion-music --image path/to/selfie.jpg --playlist "My Playlist Name"
emotion-music --webcam --playlist https://open.spotify.com/playlist/<id>
```

The first run opens a browser to log in to Spotify. The token is cached in `.cache`, which is git-ignored. Never commit it.

> The dataset ends in 2020, so playlists of recent songs may have little overlap with it. The tool tells you if none of your songs are in the dataset.

## Web app

There is also a React + Django web app with webcam capture and optional Spotify login. See [webapp/README.md](webapp/README.md).

## Project layout

```
src/emotion_music/
  emotion.py       face detection + emotion CNN
  recommender.py   feature engineering + recommendations
  spotify.py       playlist loading via spotipy
  cli.py           command-line interface
models/            trained model (architecture JSON + weights)
data/              mood-labelled song dataset
notebooks/         original research: training, mood classifier, experiments
examples/          sample playlist for offline mode
webapp/            React frontend + Django REST API
tests/
```

The notebooks are the original exploration and may need path tweaks to run. The `src/` package is the maintained code.

### Retraining the emotion model

Download [FER-2013](https://www.kaggle.com/datasets/msambare/fer2013) into `data/fer2013/` (git-ignored) and follow `notebooks/Trainmodel.ipynb`.

## Development

```bash
pip install -e ".[dev,model]"
ruff check .
pytest
```

## Roadmap

See [ROADMAP.md](ROADMAP.md).

## License

Code: [MIT](LICENSE). The datasets come from Kaggle and FER-2013 and keep their original licenses.
