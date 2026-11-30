import React, { useEffect, useRef, useState } from "react";
import Webcam from "react-webcam";
import { detectEmotion, getRecommendations } from "../../api";
import apiClient, { getAccessToken, playlistTrackIds } from "../../spotify";
import "./feed.css";

const PLACEHOLDER_ART =
  "data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='160' height='160'><rect width='100%' height='100%' fill='%2327354d'/><text x='50%' y='55%' font-size='48' text-anchor='middle' fill='%23c4d0e3'>♪</text></svg>";

export default function Feed() {
  const webcamRef = useRef(null);
  const [snapshot, setSnapshot] = useState(null);
  const [emotion, setEmotion] = useState(null);
  const [playlists, setPlaylists] = useState([]);
  const [playlistId, setPlaylistId] = useState("");
  const [results, setResults] = useState(null);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");

  useEffect(() => {
    getAccessToken().then((token) => {
      if (!token) return;
      apiClient
        .get("me/playlists?limit=50")
        .then((res) => setPlaylists(res.data.items.filter(Boolean)))
        .catch(() => setPlaylists([]));
    });
  }, []);

  const analyse = async (image) => {
    setSnapshot(image);
    setEmotion(null);
    setResults(null);
    setError("");
    setBusy("Reading your expression…");
    try {
      setEmotion(await detectEmotion(image));
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy("");
    }
  };

  const capture = () => {
    const image = webcamRef.current?.getScreenshot();
    if (image) analyse(image);
    else setError("Camera not ready. Allow camera access or upload a photo.");
  };

  const upload = (event) => {
    const file = event.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => analyse(reader.result);
    reader.readAsDataURL(file);
  };

  const recommend = async () => {
    setError("");
    setBusy("Finding songs for your mood…");
    try {
      const trackIds = playlistId ? await playlistTrackIds(playlistId) : [];
      setResults(await getRecommendations(emotion.emotion, trackIds));
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy("");
    }
  };

  return (
    <div className="feed-container">
      <h1 className="texts">How are you feeling?</h1>

      <div className="capture-row">
        <Webcam
          className="webcam"
          ref={webcamRef}
          audio={false}
          screenshotFormat="image/jpeg"
        />
        {snapshot && <img className="snapshot" src={snapshot} alt="Your snapshot" />}
      </div>

      <div className="actions">
        <button className="button" onClick={capture} disabled={Boolean(busy)}>
          Capture 📷
        </button>
        <label className="button upload">
          Upload photo
          <input type="file" accept="image/*" onChange={upload} hidden />
        </label>
      </div>

      {busy && <p className="texts">{busy}</p>}
      {error && <p className="texts error">{error}</p>}

      {emotion && (
        <>
          <p className="texts">
            You look <strong>{emotion.emotion.toLowerCase()}</strong> (
            {Math.round(emotion.confidence * 100)}% sure)
          </p>
          <div className="actions">
            {playlists.length > 0 && (
              <select
                className="playlist-select"
                value={playlistId}
                onChange={(e) => setPlaylistId(e.target.value)}
              >
                <option value="">Example playlist</option>
                {playlists.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name}
                  </option>
                ))}
              </select>
            )}
            <button className="button" onClick={recommend} disabled={Boolean(busy)}>
              Recommend
            </button>
          </div>
        </>
      )}

      {results && (
        <div className="labels">
          <p className="texts">
            {results.moods.join(", ")} songs based on {results.source}
          </p>
          <ul className="list-song">
            {results.results.map((song) => (
              <li key={song.id}>
                <a href={song.url} target="_blank" rel="noreferrer">
                  <img className="albumImage" src={song.image || PLACEHOLDER_ART} alt="" />
                  <h5 className="labelName">{song.name}</h5>
                  <p className="artistName">{song.artists.join(", ")}</p>
                </a>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}
