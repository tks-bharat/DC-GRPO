"use strict";

(() => {
  let savedTheme = null;
  try {
    savedTheme = localStorage.getItem("dc-grpo-theme");
  } catch (error) {
    if (!(error instanceof DOMException)) throw error;
    console.warn("Theme storage is unavailable; the theme will apply for this visit only.", error.name);
  }
  const theme = savedTheme === "light" || savedTheme === "dark"
    ? savedTheme
    : matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  document.documentElement.dataset.theme = theme;
  document.querySelector('meta[name="theme-color"]').content = theme === "dark" ? "#0a0c11" : "#fbfbfc";
})();
