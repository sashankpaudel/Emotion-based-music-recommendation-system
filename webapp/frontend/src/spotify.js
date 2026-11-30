// Spotify login with the Authorization Code + PKCE flow, which is the flow
// Spotify recommends for browser apps. No client secret is needed.
import axios from "axios";

const CLIENT_ID = process.env.REACT_APP_SPOTIFY_CLIENT_ID || "";
const REDIRECT_URI =
  process.env.REACT_APP_SPOTIFY_REDIRECT_URI || `${window.location.origin}/`;
const SCOPES = ["user-library-read", "playlist-read-private", "user-read-private"];
const TOKEN_KEY = "spotify_token";
const VERIFIER_KEY = "spotify_code_verifier";

export const isSpotifyConfigured = Boolean(CLIENT_ID);

function randomString(length) {
  const chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
  const values = crypto.getRandomValues(new Uint8Array(length));
  return Array.from(values, (v) => chars[v % chars.length]).join("");
}

async function codeChallenge(verifier) {
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(verifier));
  return btoa(String.fromCharCode(...new Uint8Array(digest)))
    .replace(/\+/g, "-")
    .replace(/\//g, "_")
    .replace(/=+$/, "");
}

export async function login() {
  const verifier = randomString(64);
  window.localStorage.setItem(VERIFIER_KEY, verifier);
  const params = new URLSearchParams({
    client_id: CLIENT_ID,
    response_type: "code",
    redirect_uri: REDIRECT_URI,
    scope: SCOPES.join(" "),
    code_challenge_method: "S256",
    code_challenge: await codeChallenge(verifier),
  });
  window.location.assign(`https://accounts.spotify.com/authorize?${params}`);
}

function saveToken(data) {
  const token = {
    accessToken: data.access_token,
    refreshToken: data.refresh_token,
    expiresAt: Date.now() + data.expires_in * 1000,
  };
  window.localStorage.setItem(TOKEN_KEY, JSON.stringify(token));
  return token;
}

async function requestToken(body) {
  const response = await fetch("https://accounts.spotify.com/api/token", {
    method: "POST",
    headers: { "Content-Type": "application/x-www-form-urlencoded" },
    body: new URLSearchParams({ client_id: CLIENT_ID, ...body }),
  });
  if (!response.ok) throw new Error(`Spotify token request failed (${response.status})`);
  return saveToken(await response.json());
}

/** Finish the login if Spotify redirected back with ?code=..., then clean the URL. */
export async function handleRedirect() {
  const params = new URLSearchParams(window.location.search);
  const code = params.get("code");
  if (!code) return;
  window.history.replaceState({}, document.title, window.location.pathname);
  await requestToken({
    grant_type: "authorization_code",
    code,
    redirect_uri: REDIRECT_URI,
    code_verifier: window.localStorage.getItem(VERIFIER_KEY) || "",
  });
  window.localStorage.removeItem(VERIFIER_KEY);
}

/** Return a valid access token (refreshing it if needed) or null if logged out. */
export async function getAccessToken() {
  const stored = JSON.parse(window.localStorage.getItem(TOKEN_KEY) || "null");
  if (!stored) return null;
  if (Date.now() < stored.expiresAt - 60_000) return stored.accessToken;
  try {
    const token = await requestToken({
      grant_type: "refresh_token",
      refresh_token: stored.refreshToken,
    });
    return token.accessToken;
  } catch {
    logout();
    return null;
  }
}

export function logout() {
  window.localStorage.removeItem(TOKEN_KEY);
}

const apiClient = axios.create({ baseURL: "https://api.spotify.com/v1/" });

apiClient.interceptors.request.use(async (config) => {
  const token = await getAccessToken();
  if (token) config.headers.Authorization = `Bearer ${token}`;
  return config;
});

/** All track IDs in a playlist (follows pagination). */
export async function playlistTrackIds(playlistId) {
  const ids = [];
  let url = `playlists/${playlistId}/tracks?fields=items(track(id)),next&limit=100`;
  while (url) {
    const { data } = await apiClient.get(url);
    data.items.forEach((item) => item.track?.id && ids.push(item.track.id));
    url = data.next;
  }
  return ids;
}

export default apiClient;
