// Client for the Django API in webapp/backend.
import axios from "axios";

const api = axios.create({
  baseURL: process.env.REACT_APP_API_URL || "http://127.0.0.1:8000/api",
});

function errorMessage(error) {
  return error.response?.data?.error || "Could not reach the API. Is the backend running?";
}

/** Send a base64 image (data URL is fine) and get back { emotion, confidence }. */
export async function detectEmotion(image) {
  try {
    const { data } = await api.post("/emotion/", { image });
    return data;
  } catch (error) {
    throw new Error(errorMessage(error));
  }
}

/** Get song recommendations for an emotion, optionally personalised with track IDs. */
export async function getRecommendations(emotion, trackIds = [], limit = 20) {
  try {
    const { data } = await api.post("/recommendations/", {
      emotion,
      track_ids: trackIds,
      limit,
    });
    return data;
  } catch (error) {
    throw new Error(errorMessage(error));
  }
}
