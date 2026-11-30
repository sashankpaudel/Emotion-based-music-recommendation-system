import React, { useEffect, useState } from "react";
import { BrowserRouter as Router, Route, Routes } from "react-router-dom";
import Sidebar from "../../components/sidebar";
import { getAccessToken, handleRedirect } from "../../spotify";
import Login from "../auth/login";
import Feed from "../feed";
import Library from "../library";
import Player from "../player";
import "./home.css";

export default function Home() {
  const [loggedIn, setLoggedIn] = useState(false);
  const [ready, setReady] = useState(false);

  useEffect(() => {
    handleRedirect()
      .catch((error) => console.error(error))
      .then(getAccessToken)
      .then((token) => setLoggedIn(Boolean(token)))
      .finally(() => setReady(true));
  }, []);

  if (!ready) return null;

  return (
    <Router>
      <div className="main-body">
        <Sidebar loggedIn={loggedIn} />
        <Routes>
          <Route path="/" element={<Feed />} />
          <Route path="/library" element={loggedIn ? <Library /> : <Login />} />
          <Route path="/player" element={loggedIn ? <Player /> : <Login />} />
        </Routes>
      </div>
    </Router>
  );
}
