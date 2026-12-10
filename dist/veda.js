{
  const driveLink = document.querySelector("#gn-drive-link");
  const vedaLink = document.querySelector("#veda-link");
  const drivePanel = document.querySelector("#gn-drive-panel");
  const panel = document.querySelector("#veda-panel");
  const stateLabel = document.querySelector("#voice-state");
  const timer = document.querySelector("#voice-timer");
  const fraction = document.querySelector("#voice-fraction");
  const meter = document.querySelector("#voice-level");
  const scope = document.querySelector("#voice-scope");
  const scopeContext = scope.getContext("2d");
  const record = document.querySelector("#voice-record");
  const monitor = document.querySelector("#voice-monitor");
  const recordLabel = document.querySelector("#voice-record-label");
  const retry = document.querySelector("#voice-retry");
  const transcript = document.querySelector("#voice-transcript");
  const prompt = document.querySelector("#voice-prompt");
  const promptTab = document.querySelector("#show-prompt");
  const rawTab = document.querySelector("#show-transcript");
  const refine = document.querySelector("#voice-refine");
  const timings = document.querySelector("#voice-timings");
  const stages = panel.querySelectorAll(".voice-stages li");
  const copy = document.querySelector("#voice-copy");
  const copyStatus = document.querySelector("#voice-copy-status");
  const message = document.querySelector("#voice-feedback");

  let state = "checking";
  let maxSeconds = 300;
  let recorder;
  let stream;
  let audioContext;
  let animationFrame;
  let stopTimer;
  let recordingStarted;
  let monitoring = false;
  let monitorRequest;
  let pageActive = true;
  let pendingAudio;
  let pendingRecordingId;
  let recordingId;
  let selected = prompt;
  let elapsedASR;
  let elapsedRefinement;

  function updateDraftControls() {
    const generating = selected === prompt && state === "refining";
    copy.disabled = generating || !selected.value.trim();
    refine.disabled = state !== "ready" || !transcript.value.trim();
    copy.setAttribute("aria-label", selected === prompt ? "Copy prompt" : "Copy raw transcript");
  }

  function selectDraft(draft) {
    selected = draft;
    prompt.hidden = selected !== prompt;
    transcript.hidden = selected !== transcript;
    promptTab.setAttribute("aria-pressed", String(selected === prompt));
    rawTab.setAttribute("aria-pressed", String(selected === transcript));
    copyStatus.textContent = "";
    updateDraftControls();
  }

  function updateTimings() {
    timings.textContent = [
      elapsedASR !== undefined ? `ASR ${elapsedASR.toFixed(1)} s` : "",
      elapsedRefinement !== undefined ? `Refinement ${elapsedRefinement.toFixed(1)} s` : "",
    ].filter(Boolean).join("  /  ");
  }

  function setState(next, label, detail = "", error = false) {
    state = next;
    panel.dataset.state = next;
    const activeStage = next === "stopping" ? "transcribing"
      : next === "ready" && panel.dataset.complete === "true" && !error ? "complete"
      : next;
    for (const stage of stages) {
      if (stage.dataset.stage === activeStage) stage.setAttribute("aria-current", "step");
      else stage.removeAttribute("aria-current");
    }
    document.dispatchEvent(new Event("veda-state"));
    stateLabel.textContent = label;
    message.textContent = detail;
    message.dataset.error = String(error);
    updateCaptureControls();
    const processing = ["stopping", "transcribing", "refining"].includes(next);
    recordLabel.textContent = next === "recording" ? "Stop recording" : processing ? "Processing…" : "Record";
    vedaLink.dataset.recording = String(next === "recording");
    retry.hidden = !(next === "ready" && pendingAudio);
    transcript.readOnly = next === "transcribing" || next === "refining";
    prompt.readOnly = transcript.readOnly;
    transcript.setAttribute("aria-busy", String(next === "transcribing"));
    prompt.setAttribute("aria-busy", String(next === "refining"));
    updateDraftControls();
  }

  function selectWorkstation() {
    const showVoice = location.hash === "#veda";
    panel.hidden = !showVoice;
    drivePanel.hidden = showVoice;
    const active = showVoice ? vedaLink : driveLink;
    const inactive = showVoice ? driveLink : vedaLink;
    active.setAttribute("aria-pressed", "true");
    inactive.setAttribute("aria-pressed", "false");
    if (showVoice && state === "checking") checkVoice();
    if (!showVoice) stopMonitoring();
  }

  function updateCaptureControls() {
    monitor.disabled = state !== "ready" || Boolean(monitorRequest);
    record.disabled = !["ready", "recording"].includes(state) || Boolean(monitorRequest);
  }

  function setMonitoring(active) {
    if (monitoring === active) return;
    monitoring = active;
    monitor.setAttribute("aria-pressed", String(active));
    panel.dataset.monitoring = String(active);
    document.dispatchEvent(new Event("veda-state"));
  }

  function stopMonitoring() {
    monitorRequest = undefined;
    if (monitoring && recorder?.state !== "recording") releaseMicrophone();
    setMonitoring(false);
    updateCaptureControls();
  }

  async function toggleMonitor() {
    if (monitoring) {
      stopMonitoring();
      return;
    }

    const request = navigator.mediaDevices.getUserMedia({ audio: true });
    monitorRequest = request;
    updateCaptureControls();
    try {
      const capture = await request;
      if (monitorRequest !== request) {
        capture.getTracks().forEach(track => track.stop());
        return;
      }
      stream = capture;
      for (const track of capture.getAudioTracks()) {
        track.addEventListener("ended", () => {
          if (stream === capture && !capture.active) stopMonitoring();
        });
      }
      if (!monitorMicrophone()) throw new Error("Audio preview unavailable");
      setMonitoring(true);
    } catch (error) {
      if (monitorRequest !== request) return;
      releaseMicrophone();
      setState("ready", "Ready", error.name === "NotAllowedError"
        ? "Microphone access was denied. Allow it in your browser and try again."
        : "Could not preview microphone input.", true);
    } finally {
      if (monitorRequest === request) {
        monitorRequest = undefined;
        updateCaptureControls();
      }
    }
  }

  async function checkVoice() {
    setState("initializing", "Checking Veda");
    try {
      const response = await fetch("/api/voice/status");
      if (!response.ok) throw new Error();
      const info = await response.json();
      maxSeconds = info.maxSeconds;
      if (!info.ready) {
        setState("unavailable", "Veda unavailable", info.error, true);
      } else if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
        setState("unavailable", "Recording unavailable", "Open the local app in a browser with microphone recording support.", true);
      } else {
        setState("ready", "Ready");
      }
    } catch {
      setState("unavailable", "Veda unavailable", "Check that the local app is running and refresh the page.", true);
    }
  }

  function releaseMicrophone() {
    if (animationFrame !== undefined) cancelAnimationFrame(animationFrame);
    animationFrame = undefined;
    stream?.getTracks().forEach(track => track.stop());
    stream = undefined;
    if (audioContext) audioContext.close().catch(() => {});
    audioContext = undefined;
    meter.value = 0;
    drawScope();
  }

  function updateTimer(seconds) {
    const minutes = Math.floor(seconds / 60);
    const remainder = Math.floor(seconds % 60);
    const timecode = `${String(minutes).padStart(2, "0")}:${String(remainder).padStart(2, "0")}`;
    const decimal = `.${Math.floor(seconds * 10) % 10}`;
    if (timer.textContent !== timecode) timer.textContent = timecode;
    if (fraction.textContent !== decimal) fraction.textContent = decimal;
  }

  function monitorMicrophone() {
    if (animationFrame !== undefined) return true;
    let analyser;
    let samples;
    let frequency;
    try {
      audioContext = new AudioContext();
      analyser = audioContext.createAnalyser();
      analyser.fftSize = 512;
      samples = new Float32Array(analyser.fftSize);
      frequency = new Uint8Array(analyser.frequencyBinCount);
      const mutedOutput = audioContext.createGain();
      mutedOutput.gain.value = 0;
      audioContext.createMediaStreamSource(stream).connect(analyser).connect(mutedOutput).connect(audioContext.destination);
      audioContext.resume().catch(() => {});
    } catch {
      analyser = undefined;
      // Recording works without a level meter.
    }
    let lastFrame = performance.now();
    let level = 0;
    function updateFrame(now) {
      if (recordingStarted !== undefined) {
        updateTimer(Math.min(maxSeconds, Math.max(0, now - recordingStarted) / 1000));
      }
      if (!panel.hidden && analyser && samples) {
        analyser.getFloatTimeDomainData(samples);
        const meanSquare = samples.reduce((sum, sample) => sum + sample * sample, 0) / samples.length;
        const decibels = 10 * Math.log10(Math.max(meanSquare, 1e-10));
        const target = Math.max(0, Math.min(1, (decibels + 58) / 48));
        const responseTime = target > level ? 24 : 155;
        level += (target - level) * (1 - Math.exp(-Math.max(0, now - lastFrame) / responseTime));
        meter.value = level;
        analyser.getByteFrequencyData(frequency);
        drawScope(samples, frequency);
      }
      lastFrame = now;
      animationFrame = requestAnimationFrame(updateFrame);
    }
    animationFrame = requestAnimationFrame(updateFrame);
    return Boolean(analyser && samples);
  }

  function drawScope(samples, bins) {
    if (!scopeContext) return;
    const ctx = scopeContext;
    const width = scope.width;
    const height = scope.height;
    const center = height * 0.37;
    const spectrumBase = height - 5;
    ctx.clearRect(0, 0, width, height);
    ctx.strokeStyle = "#573149";
    ctx.lineWidth = Math.max(1, width / 400);
    ctx.beginPath();
    for (let column = 1; column < 10; column++) {
      const x = width * column / 10;
      ctx.moveTo(x, 0);
      ctx.lineTo(x, height);
    }
    for (const y of [height * .15, center, height * .60, spectrumBase]) {
      ctx.moveTo(0, y);
      ctx.lineTo(width, y);
    }
    ctx.stroke();
    ctx.strokeStyle = samples ? "#ff95c8" : "#b46990";
    ctx.lineWidth = Math.max(1, width / 240);
    ctx.beginPath();
    for (let point = 0; point <= 140; point++) {
      const x = width * point / 140;
      const sample = samples ? samples[Math.floor(point * (samples.length - 1) / 140)] : 0;
      const y = center + Math.max(-1, Math.min(1, sample * 2.4)) * height * .23;
      if (point === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    for (let band = 0; band < 34; band++) {
      const index = Math.floor(band * band * .115);
      const heightOfBar = bins ? Math.max(1, bins[index] / 255 * height * .27) : 1;
      ctx.fillStyle = band < 13 ? "#e765a4" : "#a267b5";
      ctx.fillRect(band * width / 34, spectrumBase - heightOfBar, Math.max(1, width / 34 - 2), heightOfBar);
    }
  }

  new ResizeObserver(() => {
    if (!scope.clientWidth) return;
    const ratio = Math.min(devicePixelRatio, 2);
    scope.width = Math.round(scope.clientWidth * ratio);
    scope.height = Math.round(scope.clientHeight * ratio);
    drawScope();
  }).observe(scope);

  function stopRecording() {
    recorder.stop();
    finishRecording();
    setState("stopping", "Finishing recording");
  }

  function finishRecording() {
    clearTimeout(stopTimer);
    recordingStarted = undefined;
    if (!monitoring && stream) releaseMicrophone();
  }

  async function startRecording() {
    setState("permission", "Waiting for microphone");
    try {
      if (!stream?.active) {
        const capture = await navigator.mediaDevices.getUserMedia({ audio: true });
        if (!pageActive) {
          capture.getTracks().forEach(track => track.stop());
          return;
        }
        stream = capture;
      }
      const recordingTypes = ["audio/webm;codecs=opus", "audio/mp4", "audio/ogg;codecs=opus"];
      const mimeType = recordingTypes.find(type => MediaRecorder.isTypeSupported(type));
      recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
      const activeRecorder = recorder;
      const activeRecordingId = crypto.randomUUID();
      const chunks = [];
      let failed = false;
      recorder.addEventListener("dataavailable", event => {
        if (event.data.size) chunks.push(event.data);
      });
      recorder.addEventListener("error", () => {
        failed = true;
        finishRecording();
        setState("ready", "Ready", "Recording stopped unexpectedly. Check the microphone and try again.", true);
      }, { once: true });
      recorder.addEventListener("stop", () => {
        if (recorder !== activeRecorder) return;
        finishRecording();
        if (failed || !pageActive) return;
        const type = activeRecorder.mimeType || chunks[0]?.type || mimeType;
        const audio = new Blob(chunks, { type });
        if (!audio.size) {
          setState("ready", "Ready", "The recording was empty. Try again.", true);
          return;
        }
        pendingAudio = audio;
        pendingRecordingId = activeRecordingId;
        transcribe();
      }, { once: true });
      recorder.start();
      delete panel.dataset.complete;
      fetch("/api/voice/prepare", {
        method: "POST",
        headers: { "X-Recording-ID": activeRecordingId },
      }).catch(() => {
        // Transcription will load ASR on demand if preparation fails.
      });
      pendingAudio = undefined;
      updateTimer(0);
      recordingStarted = performance.now();
      setState("recording", "Recording");
      monitorMicrophone();
      stopTimer = setTimeout(() => {
        if (recorder?.state === "recording") stopRecording();
      }, (maxSeconds - 0.5) * 1000);
    } catch (error) {
      finishRecording();
      const denied = error.name === "NotAllowedError";
      setState("ready", "Ready", denied
        ? "Microphone access was denied. Allow it in your browser and try again."
        : "Could not start recording. Check that a microphone is available.", true);
    }
  }

  async function transcribe() {
    delete panel.dataset.complete;
    setState("transcribing", "Transcribing", "Transcribing on this device…");
    const started = performance.now();
    try {
      const response = await fetch("/api/voice/transcribe", {
        method: "POST",
        headers: { "Content-Type": pendingAudio.type, "X-Recording-ID": pendingRecordingId },
        body: pendingAudio,
      });
      const data = await response.json();
      if (!response.ok) {
        if (response.status === 413 || response.status === 422) pendingAudio = undefined;
        throw new Error(data.error || "Transcription failed.");
      }
      transcript.value = data.text;
      recordingId = data.recordingId;
      prompt.value = "";
      pendingAudio = undefined;
      elapsedASR = (performance.now() - started) / 1000;
      elapsedRefinement = undefined;
      updateTimings();
      selectDraft(prompt);
      await refineTranscript();
    } catch (error) {
      setState("ready", "Ready", error instanceof TypeError
        ? "The local server did not respond. Retry transcription when it is running."
        : error.message, true);
    }
  }

  async function refineTranscript() {
    setState("refining", "Refining", "Qwen3 8B is refining the prompt. The raw transcript is available.");
    const started = performance.now();
    const previous = prompt.value;
    try {
      const response = await fetch("/api/voice/refine", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/x-ndjson" },
        body: JSON.stringify({ text: transcript.value, recordingId }),
      });
      if (!response.ok) {
        const data = await response.json();
        throw new Error(data.error || "Refinement failed.");
      }
      await readRefinement(response);
      elapsedRefinement = (performance.now() - started) / 1000;
      updateTimings();
      panel.dataset.complete = "true";
      setState("ready", "Ready", "Prompt ready.");
    } catch (error) {
      prompt.value = previous;
      if (!prompt.value) selectDraft(transcript);
      setState("ready", "Ready", error instanceof TypeError
        ? "The local server did not respond. Your raw transcript is available."
        : `${error.message} Your raw transcript is available.`, true);
    }
  }

  async function readRefinement(response) {
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let pending = "";
    let output = "";
    let completed = false;
    try {
      while (!completed) {
        const chunk = await reader.read();
        if (chunk.done) break;
        pending += decoder.decode(chunk.value, { stream: true });
        const lines = pending.split("\n");
        pending = lines.pop();
        for (const line of lines) {
          if (!line) continue;
          const event = JSON.parse(line);
          if (event.error) throw new Error(event.error);
          if (event.delta) {
            output += event.delta;
            prompt.value = output.trimStart();
          }
          if (event.done) completed = true;
        }
      }
      if (!completed || !output.trim()) throw new Error("The editor stopped before finishing the prompt.");
      prompt.value = output.trim();
    } finally {
      await reader.cancel().catch(() => {});
    }
  }

  record.addEventListener("click", () => {
    if (state === "recording") stopRecording();
    else if (state === "ready") startRecording();
  });
  monitor.addEventListener("click", toggleMonitor);
  retry.addEventListener("click", transcribe);
  refine.addEventListener("click", () => {
    selectDraft(prompt);
    refineTranscript();
  });
  promptTab.addEventListener("click", () => selectDraft(prompt));
  rawTab.addEventListener("click", () => selectDraft(transcript));
  for (const draft of [prompt, transcript]) {
    draft.addEventListener("input", () => {
      updateDraftControls();
      copyStatus.textContent = "";
    });
  }
  copy.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(selected.value);
      copyStatus.textContent = "Copied";
    } catch {
      selected.focus();
      selected.select();
      copyStatus.textContent = "Text selected. Use your copy shortcut.";
    }
  });
  driveLink.addEventListener("click", () => { location.hash = "gn-drive"; });
  vedaLink.addEventListener("click", () => { location.hash = "veda"; });
  addEventListener("hashchange", selectWorkstation);
  addEventListener("pagehide", () => {
    pageActive = false;
    recorder = undefined;
    stopMonitoring();
    finishRecording();
  });
  addEventListener("pageshow", () => {
    pageActive = true;
    if (["permission", "recording", "stopping"].includes(state) && !stream) setState("ready", "Ready");
  });
  selectWorkstation();
}
