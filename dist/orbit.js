{
  const video = document.querySelector("#orbit-video");
  const toggle = document.querySelector("#orbit-toggle");
  const audio = document.querySelector("#orbit-audio");
  const ambience = document.querySelector("#ambience-toggle");
  const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
  let preference = null;
  try { preference = localStorage.getItem("orbit-motion"); } catch { /* Optional preference. */ }
  let moving = preference ? preference === "on" : !reducedMotion.matches;
  let listening = false;
  audio.volume = 0.6;

  function emitMotionState() {
    document.dispatchEvent(new CustomEvent("orbit-motion-change", { detail: { moving } }));
  }

  function updateView() {
    toggle.dataset.playing = String(moving);
    toggle.title = moving ? "Pause hologram motion" : "Play hologram motion";
    toggle.setAttribute("aria-label", toggle.title);
    emitMotionState();
    if (!video) return;
    if (!moving || document.hidden) {
      video.pause();
    } else {
      video.play().catch(error => {
        if (error.name === "AbortError") return;
        // Video backdrop is optional when WebGL GN-0000 hologram is active.
      });
    }
  }

  function updateAudio() {
    const { state, monitoring } = document.querySelector("#veda-panel").dataset;
    ambience.dataset.playing = String(listening);
    ambience.title = listening ? "Mute ambience" : "Play ambience";
    ambience.setAttribute("aria-label", ambience.title);
    if (!listening || document.hidden || monitoring === "true" || state === "recording" || state === "permission") {
      audio.pause();
    } else {
      audio.play().catch(error => {
        if (error.name === "AbortError") return;
        listening = false;
        updateAudio();
      });
    }
  }

  toggle.addEventListener("click", () => {
    moving = !moving;
    preference = moving ? "on" : "off";
    try { localStorage.setItem("orbit-motion", preference); } catch { /* Optional preference. */ }
    updateView();
  });
  ambience.addEventListener("click", () => {
    listening = !listening;
    updateAudio();
  });
  document.addEventListener("veda-state", updateAudio);
  reducedMotion.addEventListener("change", () => {
    if (preference) return;
    moving = !reducedMotion.matches;
    updateView();
  });
  document.addEventListener("visibilitychange", updateView);
  document.addEventListener("visibilitychange", updateAudio);
  updateView();
  updateAudio();
}
