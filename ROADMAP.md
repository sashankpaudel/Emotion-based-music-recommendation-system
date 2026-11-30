# Roadmap

Each item is sized for one focused session (30–90 min) and one commit or small PR.
Tick the box in the same commit that completes it.

## Week 1: foundations
- [ ] Move `facialemotionmodel.h5` and the song CSV to a GitHub Release (or Git LFS) and add a `download` command
- [ ] Re-save the model in the modern `.keras` format so it loads with Keras 3 (drop `tf-keras`)
- [ ] Replace the Haar cascade with OpenCV's YuNet face detector (`cv2.FaceDetectorYN`) so OpenCV 5 works
- [ ] Add type hints everywhere and run `mypy` in CI
- [ ] Add tests for `spotify.find_playlist_id` and `playlist_tracks` using a fake spotipy client
- [ ] Cache the built feature matrix to disk (`.npz`) so repeat runs start instantly

## Week 2: better model
- [ ] Add a notebook/script that evaluates the emotion model on the FER-2013 test set (accuracy + confusion matrix) and put the numbers in the README
- [ ] Add data augmentation (flip, rotation, zoom) to training and compare accuracy
- [ ] Try transfer learning (MobileNetV2 / EfficientNetB0 on 48×48 upscaled) and compare
- [ ] Export the model to TensorFlow Lite / ONNX for faster CPU inference
- [ ] Show the top-3 emotion probabilities instead of only the best one

## Week 3: better recommendations
- [ ] Make the emotion → mood mapping configurable (YAML file) and document the reasoning
- [ ] Offer two strategies: "match my mood" vs "lift my mood"
- [ ] Add diversity: limit recommendations to 2 songs per artist
- [ ] Refresh the song dataset with tracks after 2020
- [ ] Create the recommended playlist directly in the user's Spotify account (`playlist-modify-private` scope)
- [ ] Add an offline evaluation: hold out some playlist songs and measure hit rate @ 20

## Week 4: app and polish
- [ ] Web app: upgrade from Create React App (deprecated) to Vite, and React 17 → 18
- [ ] Web app: add frontend tests (React Testing Library) for the Mood page
- [ ] Web app: show the face box and top-3 emotion probabilities on the snapshot
- [ ] Web app: let users save recommendations as a new Spotify playlist
- [ ] Deploy the web app (backend on Render/Railway/Fly.io, frontend on Netlify/Vercel) and link it in the README
- [ ] Add a demo GIF and architecture diagram to the README
- [ ] Add a Dockerfile
- [ ] Enable Dependabot and pre-commit hooks (ruff, nbstripout for notebooks)

## Ongoing
- [ ] Clean up one notebook at a time: fix paths, add markdown explanations, re-run
- [ ] Write a short blog post about the project and share it on LinkedIn
