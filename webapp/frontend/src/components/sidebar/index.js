import React, { useEffect, useState } from "react";
import { IconContext } from "react-icons";
import { FaSignInAlt, FaSignOutAlt } from "react-icons/fa";
import { IoLibrary } from "react-icons/io5";
import { MdSpaceDashboard } from "react-icons/md";
import apiClient, { isSpotifyConfigured, login, logout } from "../../spotify";
import "./sidebar.css";
import SidebarButton from "./sidebarButton";

const DEFAULT_AVATAR =
  "data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='80' height='80'><circle cx='40' cy='40' r='40' fill='%2327354d'/><circle cx='40' cy='32' r='14' fill='%23c4d0e3'/><ellipse cx='40' cy='66' rx='24' ry='14' fill='%23c4d0e3'/></svg>";

export default function Sidebar({ loggedIn }) {
  const [image, setImage] = useState(DEFAULT_AVATAR);

  useEffect(() => {
    if (!loggedIn) return;
    apiClient
      .get("me")
      .then((response) => setImage(response.data.images?.[0]?.url || DEFAULT_AVATAR))
      .catch(() => {});
  }, [loggedIn]);

  const signOut = () => {
    logout();
    window.location.assign("/");
  };

  return (
    <div className="sidebar-container">
      <img src={image} className="profile-img" alt="profile" />
      <div className="feedandlibrary">
        <SidebarButton title="Mood" to="/" icon={<MdSpaceDashboard />} />
        <SidebarButton title="Library" to="/library" icon={<IoLibrary />} />
      </div>

      {isSpotifyConfigured && (
        <div className="btn-body" onClick={loggedIn ? signOut : login}>
          <IconContext.Provider value={{ size: "24px", className: "btn-icon" }}>
            {loggedIn ? <FaSignOutAlt /> : <FaSignInAlt />}
            <p className="btn-title">{loggedIn ? "Sign out" : "Sign in"}</p>
          </IconContext.Provider>
        </div>
      )}
    </div>
  );
}
