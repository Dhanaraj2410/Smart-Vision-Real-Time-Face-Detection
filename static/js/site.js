(() => {
  const key = "smart-vision-theme";
  const button = document.getElementById("themeToggle");
  let theme = "light";

  try {
    theme = localStorage.getItem(key) === "dark" ? "dark" : "light";
  } catch {
    theme = "light";
  }

  function applyTheme(value) {
    document.documentElement.dataset.theme = value;
    document.documentElement.dataset.bsTheme = value;
    if (button) {
      const dark = value === "dark";
      button.textContent = dark ? "Light mode" : "Dark mode";
      button.setAttribute("aria-pressed", String(dark));
      button.setAttribute(
        "aria-label",
        dark ? "Switch to light mode" : "Switch to dark mode"
      );
    }
  }

  applyTheme(theme);
  button?.addEventListener("click", () => {
    theme = theme === "dark" ? "light" : "dark";
    applyTheme(theme);
    try {
      localStorage.setItem(key, theme);
    } catch {
      // The selected theme still applies for this page when storage is disabled.
    }
  });
})();
