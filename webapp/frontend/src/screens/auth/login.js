import React from "react";
import { isSpotifyConfigured, login } from "../../spotify";
import "./login.css";

export default function Login() {
  return (
    <div className="login-page">
      <h2>Connect Spotify to see your playlists</h2>
      {isSpotifyConfigured ? (
        <button className="login-btn" onClick={login}>
          LOG IN WITH SPOTIFY
        </button>
      ) : (
        <p>
          Set <code>REACT_APP_SPOTIFY_CLIENT_ID</code> in <code>webapp/frontend/.env</code> to
          enable Spotify login. Mood detection and recommendations work without it.
        </p>
      )}
    </div>
  );
}
