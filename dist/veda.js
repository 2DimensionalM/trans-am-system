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
  const promptBadge = document.querySelector("#prompt-badge");
  const transcriptBadge = document.querySelector("#transcript-badge");
  const usePrompt = document.querySelector("#voice-use-prompt");
  const refine = document.querySelector("#voice-refine");
  const timings = document.querySelector("#voice-timings");
  const stages = panel.querySelectorAll(".voice-stages li");
  const copy = document.querySelector("#voice-copy");
  const copyLabel = document.querySelector("#voice-copy-label");
  const copyStatus = document.querySelector("#voice-copy-status");
  const message = document.querySelector("#voice-feedback");

  let state = "checking";
  let maxSeconds = 300;
  let serverSupportsStreaming = true;
  let recorder;
  let stream;
  let audioContext;
  let mediaSource;
  let workletNode;
  let workletLoaded = false;
  let workletFlushResolver;
  let streamSocket;
  let streamSessionId = 0;
  let streamingActive = false;
  let pcmChunks = [];
  let animationFrame;
  let stopTimer;
  let recordingStarted;
  let asrStopStarted;
  let firstPartialSeconds;
  let monitoring = false;
  let monitorRequest;
  let pageActive = true;
  let pendingAudio;
  let pendingRecordingId;
  let recordingId;
  let selected = prompt;
  let refining = false;
  let promptReady = false;
  let userTouchedTranscript = false;
  let refineAbortController;
  let elapsedASR;
  let elapsedRefinement;

  function canStreamCapture() {
    try {
      const AudioCtx = window.AudioContext;
      return Boolean(
        serverSupportsStreaming
        && window.WebSocket
        && AudioCtx
        && window.AudioWorkletNode
        && AudioCtx.prototype
        && "audioWorklet" in AudioCtx.prototype
      );
    } catch {
      return false;
    }
  }

  function captureUnavailableMessage() {
    if (window.isSecureContext === false) {
      return "Microphone recording requires a secure context (http://127.0.0.1 or localhost). Open the local URL directly.";
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      return "This browser does not expose microphone capture (mediaDevices.getUserMedia). Open the local app in Chrome or Safari.";
    }
    return "This browser lacks AudioWorklet and MediaRecorder support. Open the local app in Chrome or Safari.";
  }

  function microphoneErrorMessage(error, fallback) {
    const name = error?.name || "";
    if (name === "NotAllowedError" || name === "PermissionDeniedError") {
      return "Microphone access was denied. Allow it in your browser (and in macOS Privacy & Security → Microphone if using Orca), or open this page in Chrome or Safari.";
    }
    if (name === "NotFoundError" || name === "DevicesNotFoundError") {
      return "No microphone was found. Connect or enable an input device and try again.";
    }
    if (name === "NotReadableError" || name === "TrackStartError") {
      return "Could not access the microphone. Check that another app or system setting is not blocking it.";
    }
    if (name === "SecurityError" || name === "AbortError") {
      return "Microphone access was interrupted or blocked by browser security settings. Try again or open this page in Chrome or Safari.";
    }
    return fallback;
  }

  function updateBadges() {
    const isLive = streamingActive && (state === "recording" || state === "stopping");
    if (transcriptBadge) {
      transcriptBadge.hidden = !isLive;
      transcriptBadge.textContent = isLive ? "Live" : "";
      transcriptBadge.dataset.live = String(isLive);
    }
    if (promptBadge) {
      if (refining) {
        promptBadge.hidden = false;
        promptBadge.textContent = "Refining…";
        promptBadge.dataset.live = "true";
      } else if (promptReady && selected === transcript && prompt.value.trim()) {
        promptBadge.hidden = false;
        promptBadge.textContent = "Ready";
        promptBadge.dataset.live = "false";
      } else {
        promptBadge.hidden = true;
        promptBadge.textContent = "";
        promptBadge.dataset.live = "false";
      }
    }
  }

  function updateStages(error = false) {
    const activeStage = state === "stopping" ? "transcribing"
      : refining ? "refining"
      : state === "ready" && panel.dataset.complete === "true" && !error ? "complete"
      : state;
    for (const stage of stages) {
      if (stage.dataset.stage === activeStage) stage.setAttribute("aria-current", "step");
      else stage.removeAttribute("aria-current");
    }
  }

  function updateDraftControls() {
    const generatingPrompt = selected === prompt && refining;
    copy.disabled = generatingPrompt || !selected.value.trim();
    refine.disabled = state !== "ready" || !transcript.value.trim();
    if (usePrompt) {
      usePrompt.hidden = !(promptReady && !refining && selected === transcript && prompt.value.trim());
    }
    transcript.readOnly = ["recording", "stopping", "transcribing"].includes(state);
    prompt.readOnly = refining;
    transcript.setAttribute("aria-busy", String(state === "transcribing" || (streamingActive && state === "stopping")));
    prompt.setAttribute("aria-busy", String(refining));
    panel.dataset.refining = String(refining);
    copy.setAttribute("aria-label", selected === prompt ? "Copy prompt" : "Copy raw transcript");
    if (copyLabel) copyLabel.textContent = selected === prompt ? "Copy prompt" : "Copy raw";
    updateBadges();
    updateStages(message.dataset.error === "true");
  }

  function selectDraft(draft) {
    selected = draft;
    prompt.hidden = selected !== prompt;
    transcript.hidden = selected !== transcript;
    promptTab.setAttribute("aria-pressed", String(selected === prompt));
    rawTab.setAttribute("aria-pressed", String(selected === transcript));
    if (selected === prompt && !refining) promptReady = false;
    copyStatus.textContent = "";
    updateDraftControls();
  }

  function updateTimings() {
    timings.textContent = [
      firstPartialSeconds !== undefined ? `Live ${firstPartialSeconds.toFixed(1)} s` : "",
      elapsedASR !== undefined ? `ASR ${elapsedASR.toFixed(1)} s` : "",
      elapsedRefinement !== undefined ? `Refinement ${elapsedRefinement.toFixed(1)} s` : "",
    ].filter(Boolean).join("  /  ");
  }

  function setState(next, label, detail = "", error = false) {
    state = next;
    panel.dataset.state = next;
    document.dispatchEvent(new Event("veda-state"));
    stateLabel.textContent = label;
    message.textContent = detail;
    message.dataset.error = String(error);
    updateCaptureControls();
    const processing = ["stopping", "transcribing"].includes(next);
    recordLabel.textContent = next === "recording" ? "Stop recording" : processing ? "Finalizing…" : "Record";
    vedaLink.dataset.recording = String(next === "recording");
    retry.hidden = !(next === "ready" && pendingAudio);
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
    if (showVoice && (state === "checking" || state === "unavailable")) checkVoice();
    else if (showVoice && state === "ready") warmupVoice();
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
    if (monitoring && state !== "recording") releaseMicrophone();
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
    setState("ready", "Waiting for microphone", "Approve the microphone permission prompt in your browser to preview input.");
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
      if (state === "ready") setState("ready", "Ready");
    } catch (error) {
      if (monitorRequest !== request) return;
      releaseMicrophone();
      setState("ready", "Ready", microphoneErrorMessage(error, "Could not preview microphone input."), true);
    } finally {
      if (monitorRequest === request) {
        monitorRequest = undefined;
        updateCaptureControls();
      }
    }
  }

  function warmupVoice() {
    fetch("/api/voice/warmup", { method: "POST" }).catch(() => {
      // Warmup is best-effort; recording loads on demand if needed.
    });
  }

  async function checkVoice() {
    setState("initializing", "Checking Veda");
    let info;
    try {
      const response = await fetch("/api/voice/status");
      if (!response.ok) throw new Error();
      info = await response.json();
    } catch {
      setState("unavailable", "Veda unavailable", "Check that the local app is running and refresh the page.", true);
      return;
    }
    maxSeconds = info.maxSeconds;
    serverSupportsStreaming = info.streaming !== false;
    const hasCapture = Boolean(
      navigator.mediaDevices?.getUserMedia && (canStreamCapture() || window.MediaRecorder)
    );
    if (!info.ready) {
      setState("unavailable", "Veda unavailable", info.error, true);
    } else if (!hasCapture) {
      setState("unavailable", "Recording unavailable", captureUnavailableMessage(), true);
    } else {
      setState("ready", "Ready");
      warmupVoice();
    }
  }

  function disconnectWorklet() {
    if (workletFlushResolver) {
      const resolve = workletFlushResolver;
      workletFlushResolver = undefined;
      resolve();
    }
    if (workletNode) {
      try {
        workletNode.port.onmessage = null;
        workletNode.disconnect();
      } catch {
        // Already disconnected.
      }
      workletNode = undefined;
    }
  }

  function releaseMicrophone() {
    disconnectWorklet();
    if (animationFrame !== undefined) cancelAnimationFrame(animationFrame);
    animationFrame = undefined;
    stream?.getTracks().forEach(track => track.stop());
    stream = undefined;
    mediaSource = undefined;
    workletLoaded = false;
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
    if (animationFrame !== undefined) return Boolean(audioContext && mediaSource);
    let analyser;
    let samples;
    let frequency;
    try {
      audioContext = new AudioContext();
      mediaSource = audioContext.createMediaStreamSource(stream);
      workletLoaded = false;
      analyser = audioContext.createAnalyser();
      analyser.fftSize = 512;
      samples = new Float32Array(analyser.fftSize);
      frequency = new Uint8Array(analyser.frequencyBinCount);
      const mutedOutput = audioContext.createGain();
      mutedOutput.gain.value = 0;
      mediaSource.connect(analyser).connect(mutedOutput).connect(audioContext.destination);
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
    const center = height * 0.48;
    const spectrumBase = height - 4;
    ctx.clearRect(0, 0, width, height);

    // Subtle Trans-AM rose hairline center axis & delicate micro-ticks
    ctx.strokeStyle = "rgba(255, 168, 214, 0.14)";
    ctx.lineWidth = Math.max(1, width / 600);
    ctx.beginPath();
    ctx.moveTo(0, center);
    ctx.lineTo(width, center);
    for (let column = 1; column < 12; column++) {
      const x = width * column / 12;
      ctx.moveTo(x, center - height * 0.08);
      ctx.lineTo(x, center + height * 0.08);
    }
    ctx.stroke();

    // Delicate rose-sakura spectrum bars along lower baseline
    const barCount = 48;
    const barSlot = width / barCount;
    for (let band = 0; band < barCount; band++) {
      const index = Math.floor(band * band * 0.068);
      const energy = bins ? (bins[index] || 0) / 255 : 0;
      const barHeight = Math.max(1.5, energy * height * 0.36);
      const alpha = bins ? 0.22 + energy * 0.56 : 0.14;
      ctx.fillStyle = band < 20
        ? `rgba(255, 92, 168, ${alpha.toFixed(3)})`
        : `rgba(255, 178, 220, ${(alpha * 0.85).toFixed(3)})`;
      ctx.fillRect(
        band * barSlot + 1,
        spectrumBase - barHeight,
        Math.max(1.5, barSlot - 3),
        barHeight,
      );
    }

    // Silky luminous Trans-AM sakura waveform trace
    ctx.save();
    ctx.strokeStyle = samples ? "#ffbadf" : "rgba(255, 148, 204, 0.52)";
    ctx.lineWidth = Math.max(1.4, width / 320);
    if (samples) {
      ctx.shadowColor = "rgba(255, 56, 154, 0.72)";
      ctx.shadowBlur = Math.max(4, width / 90);
    }
    ctx.beginPath();
    for (let point = 0; point <= 160; point++) {
      const x = width * point / 160;
      const sample = samples ? samples[Math.floor(point * (samples.length - 1) / 160)] : 0;
      const y = center + Math.max(-1, Math.min(1, sample * 2.5)) * height * 0.36;
      if (point === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.restore();
  }

  new ResizeObserver(() => {
    if (!scope.clientWidth) return;
    const ratio = Math.min(devicePixelRatio, 2);
    scope.width = Math.round(scope.clientWidth * ratio);
    scope.height = Math.round(scope.clientHeight * ratio);
    drawScope();
  }).observe(scope);

  function encodePcm16Wav(buffers, sampleRate = 16000) {
    let totalBytes = 0;
    for (const buf of buffers) totalBytes += buf.byteLength;
    const wav = new ArrayBuffer(44 + totalBytes);
    const view = new DataView(wav);
    const writeString = (offset, str) => {
      for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i));
    };
    writeString(0, "RIFF");
    view.setUint32(4, 36 + totalBytes, true);
    writeString(8, "WAVE");
    writeString(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeString(36, "data");
    view.setUint32(40, totalBytes, true);
    const out = new Uint8Array(wav, 44);
    let offset = 0;
    for (const buf of buffers) {
      out.set(new Uint8Array(buf), offset);
      offset += buf.byteLength;
    }
    return new Blob([wav], { type: "audio/wav" });
  }

  function abortRefinement() {
    if (refineAbortController) {
      refineAbortController.abort();
      refineAbortController = undefined;
    }
    refining = false;
    promptReady = false;
  }

  function closeStreamSocket(sendCancel = false) {
    const ws = streamSocket;
    streamSocket = undefined;
    if (!ws) return;
    if (sendCancel && ws.readyState === WebSocket.OPEN) {
      try {
        ws.send(JSON.stringify({ type: "cancel" }));
      } catch {
        // Socket closing anyway.
      }
    }
    try {
      ws.close();
    } catch {
      // Ignore close errors.
    }
  }

  function finishRecording() {
    clearTimeout(stopTimer);
    recordingStarted = undefined;
    disconnectWorklet();
    if (!monitoring && stream) releaseMicrophone();
  }

  function flushWorklet() {
    if (!workletNode) return Promise.resolve();
    return new Promise(resolve => {
      let settled = false;
      const done = () => {
        if (settled) return;
        settled = true;
        workletFlushResolver = undefined;
        resolve();
      };
      workletFlushResolver = done;
      setTimeout(done, 80);
      try {
        workletNode.port.postMessage({ type: "flush" });
      } catch {
        done();
      }
    });
  }

  async function stopRecording() {
    if (streamingActive) {
      clearTimeout(stopTimer);
      recordingStarted = undefined;
      setState("stopping", "Finalizing", "Finalizing live transcript…");
      await flushWorklet();
      disconnectWorklet();
      if (!monitoring && stream) releaseMicrophone();
      asrStopStarted = performance.now();
      if (streamSocket && streamSocket.readyState === WebSocket.OPEN) {
        streamSocket.send(JSON.stringify({ type: "stop" }));
      } else {
        handleStreamDrop();
      }
      return;
    }
    if (recorder) {
      asrStopStarted = performance.now();
      recorder.stop();
      finishRecording();
      setState("stopping", "Finishing recording");
    }
  }

  function handleStreamDrop(errorMessage) {
    const hadAudio = pcmChunks.length > 0;
    streamingActive = false;
    closeStreamSocket(false);
    finishRecording();
    if (hadAudio) {
      pendingAudio = encodePcm16Wav(pcmChunks);
      pcmChunks = [];
    }
    setState(
      "ready",
      "Ready",
      errorMessage || (hadAudio
        ? "Live stream disconnected. Click Retry transcription to finish from captured audio."
        : "Live stream disconnected. Try recording again."),
      true,
    );
  }

  function updateLiveTranscript(text) {
    const nearBottom = transcript.scrollHeight - transcript.scrollTop - transcript.clientHeight < 48;
    transcript.value = text;
    if (nearBottom) transcript.scrollTop = transcript.scrollHeight;
  }

  async function startStreamingRecording(activeRecordingId) {
    monitorMicrophone();
    if (!audioContext || !mediaSource) throw new Error("AudioContext unavailable");
    if (audioContext.state === "suspended") await audioContext.resume();
    if (!workletLoaded) {
      await audioContext.audioWorklet.addModule("/voice-worklet.js");
      workletLoaded = true;
    }

    const sessionId = ++streamSessionId;
    const wsProtocol = location.protocol === "https:" ? "wss" : "ws";
    const wsUrl = `${wsProtocol}://${location.host}/api/voice/stream?recordingId=${encodeURIComponent(activeRecordingId)}`;
    const ws = new WebSocket(wsUrl);
    ws.binaryType = "arraybuffer";
    streamSocket = ws;
    pcmChunks = [];
    const queuedFrames = [];
    let settled = false;

    const opened = await new Promise(resolve => {
      const timeout = setTimeout(() => resolve(false), 4000);
      ws.addEventListener("open", () => {
        clearTimeout(timeout);
        resolve(true);
      }, { once: true });
      ws.addEventListener("error", () => {
        clearTimeout(timeout);
        resolve(false);
      }, { once: true });
    });

    if (!opened || streamSessionId !== sessionId || !pageActive) {
      closeStreamSocket(false);
      throw new Error("Streaming socket unavailable");
    }

    const node = new AudioWorkletNode(audioContext, "veda-pcm-processor", {
      numberOfInputs: 1,
      numberOfOutputs: 0,
      channelCount: 1,
      processorOptions: { targetSampleRate: 16000, chunkSamples: 3200 },
    });
    workletNode = node;
    mediaSource.connect(node);

    node.port.onmessage = (event) => {
      const msg = event.data;
      if (!msg) return;
      if (msg.type === "pcm" && msg.buffer) {
        const copyBuf = msg.buffer.slice(0);
        pcmChunks.push(copyBuf);
        if (ws.readyState === WebSocket.OPEN) {
          ws.send(msg.buffer);
        } else if (ws.readyState === WebSocket.CONNECTING) {
          queuedFrames.push(msg.buffer);
        }
      } else if (msg.type === "flushed" && workletFlushResolver) {
        const resolve = workletFlushResolver;
        workletFlushResolver = undefined;
        resolve();
      }
    };

    while (queuedFrames.length && ws.readyState === WebSocket.OPEN) {
      ws.send(queuedFrames.shift());
    }

    ws.addEventListener("message", (event) => {
      if (streamSessionId !== sessionId) return;
      let data;
      try {
        data = JSON.parse(event.data);
      } catch {
        return;
      }
      if (data.type === "status") {
        if (data.status === "connecting" && state === "recording") {
          message.textContent = "Listening — warming up local Qwen3-ASR…";
        } else if (data.status === "ready" && state === "recording") {
          message.textContent = "Listening — live transcription active.";
        }
      } else if (data.type === "partial" || data.type === "committed") {
        if (data.text) {
          if (firstPartialSeconds === undefined && recordingStarted !== undefined) {
            firstPartialSeconds = (performance.now() - recordingStarted) / 1000;
            updateTimings();
          }
          updateLiveTranscript(data.text);
        }
      } else if (data.type === "final") {
        settled = true;
        streamingActive = false;
        closeStreamSocket(false);
        transcript.value = data.text;
        recordingId = data.recordingId;
        pendingAudio = undefined;
        pcmChunks = [];
        if (asrStopStarted !== undefined) {
          elapsedASR = (performance.now() - asrStopStarted) / 1000;
          asrStopStarted = undefined;
        }
        elapsedRefinement = undefined;
        userTouchedTranscript = false;
        updateTimings();
        setState("ready", "Ready", "Transcript finalized. Refining prompt with Qwen3 8B…");
        refineTranscript({ background: true, autoReveal: true });
      } else if (data.type === "error") {
        settled = true;
        streamingActive = false;
        closeStreamSocket(false);
        finishRecording();
        const noSpeech = /No speech/i.test(data.error || "");
        if (!noSpeech && pcmChunks.length > 0) {
          pendingAudio = encodePcm16Wav(pcmChunks);
        }
        pcmChunks = [];
        setState("ready", "Ready", data.error || "Live transcription failed.", true);
      }
    });

    ws.addEventListener("close", () => {
      if (streamSessionId !== sessionId || settled || !streamingActive) return;
      handleStreamDrop();
    });

    ws.addEventListener("error", () => {
      if (streamSessionId !== sessionId || settled || !streamingActive) return;
      handleStreamDrop();
    });

    streamingActive = true;
    pendingRecordingId = activeRecordingId;
    pendingAudio = undefined;
    transcript.value = "";
    prompt.value = "";
    firstPartialSeconds = undefined;
    elapsedASR = undefined;
    elapsedRefinement = undefined;
    updateTimings();
    selectDraft(transcript);
    delete panel.dataset.complete;
    updateTimer(0);
    recordingStarted = performance.now();
    setState("recording", "Recording", "Listening — live transcription active.");
    stopTimer = setTimeout(() => {
      if (state === "recording") stopRecording();
    }, (maxSeconds - 0.5) * 1000);
  }

  function startFallbackRecorder(activeRecordingId) {
    const recordingTypes = ["audio/webm;codecs=opus", "audio/mp4", "audio/ogg;codecs=opus"];
    const mimeType = recordingTypes.find(type => MediaRecorder.isTypeSupported(type));
    recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
    const activeRecorder = recorder;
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
    firstPartialSeconds = undefined;
    elapsedASR = undefined;
    elapsedRefinement = undefined;
    updateTimings();
    updateTimer(0);
    recordingStarted = performance.now();
    setState("recording", "Recording");
    monitorMicrophone();
    stopTimer = setTimeout(() => {
      if (recorder?.state === "recording") stopRecording();
    }, (maxSeconds - 0.5) * 1000);
  }

  async function startRecording() {
    abortRefinement();
    setState(
      "permission",
      "Waiting for microphone",
      "Approve the microphone permission prompt in your browser (or macOS Privacy & Security) to start recording.",
    );
    try {
      if (!stream?.active) {
        const capture = await navigator.mediaDevices.getUserMedia({ audio: true });
        if (!pageActive) {
          capture.getTracks().forEach(track => track.stop());
          return;
        }
        stream = capture;
      }
      const activeRecordingId = crypto.randomUUID();
      if (canStreamCapture()) {
        try {
          await startStreamingRecording(activeRecordingId);
          return;
        } catch {
          streamingActive = false;
          disconnectWorklet();
          closeStreamSocket(false);
          if (!window.MediaRecorder) throw new Error("Streaming setup failed");
        }
      }
      startFallbackRecorder(activeRecordingId);
    } catch (error) {
      finishRecording();
      setState(
        "ready",
        "Ready",
        microphoneErrorMessage(error, "Could not start recording. Check that a microphone is available."),
        true,
      );
    }
  }

  async function transcribe() {
    abortRefinement();
    delete panel.dataset.complete;
    setState("transcribing", "Transcribing", "Transcribing on this device…");
    const started = asrStopStarted ?? performance.now();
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
      asrStopStarted = undefined;
      elapsedRefinement = undefined;
      userTouchedTranscript = false;
      updateTimings();
      selectDraft(transcript);
      setState("ready", "Ready", "Transcript finalized. Refining prompt with Qwen3 8B…");
      refineTranscript({ background: true, autoReveal: true });
    } catch (error) {
      asrStopStarted = undefined;
      setState("ready", "Ready", error instanceof TypeError
        ? "The local server did not respond. Retry transcription when it is running."
        : error.message, true);
    }
  }

  function updateLivePrompt(text) {
    const nearBottom = prompt.scrollHeight - prompt.scrollTop - prompt.clientHeight < 48;
    prompt.value = text;
    if (nearBottom) prompt.scrollTop = prompt.scrollHeight;
  }

  async function refineTranscript({ background = false, autoReveal = false } = {}) {
    const sourceText = transcript.value;
    if (!sourceText.trim()) return;
    abortRefinement();
    const controller = new AbortController();
    refineAbortController = controller;
    refining = true;
    promptReady = false;
    delete panel.dataset.complete;
    if (!background) {
      selectDraft(prompt);
    }
    const previous = prompt.value;
    message.dataset.error = "false";
    message.textContent = background
      ? "Transcript finalized. Qwen3 8B is refining your prompt…"
      : "Qwen3 8B is refining the prompt. Your raw transcript stays editable.";
    updateDraftControls();

    const started = performance.now();
    let revealed = selected === prompt;
    try {
      const response = await fetch("/api/voice/refine", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/x-ndjson" },
        body: JSON.stringify({ text: sourceText, recordingId }),
        signal: controller.signal,
      });
      if (!response.ok) {
        const data = await response.json();
        throw new Error(data.error || "Refinement failed.");
      }
      await readRefinement(response, controller.signal, () => {
        if (!revealed && autoReveal && !userTouchedTranscript && document.activeElement !== transcript) {
          revealed = true;
          selectDraft(prompt);
          message.textContent = "Qwen3 8B is streaming your refined prompt…";
        }
      });
      if (refineAbortController !== controller) return;
      elapsedRefinement = (performance.now() - started) / 1000;
      updateTimings();
      refining = false;
      refineAbortController = undefined;
      promptReady = selected !== prompt;
      panel.dataset.complete = "true";
      message.dataset.error = "false";
      message.textContent = selected === prompt
        ? ""
        : "Refined prompt ready — click View prompt or switch to the Prompt tab when ready.";
      updateDraftControls();
    } catch (error) {
      if (controller.signal.aborted || refineAbortController !== controller) return;
      refining = false;
      refineAbortController = undefined;
      prompt.value = previous;
      message.dataset.error = "true";
      message.textContent = error instanceof TypeError
        ? "The local server did not respond. Your raw transcript is available."
        : `${error.message} Your raw transcript is available.`;
      updateDraftControls();
    }
  }

  async function readRefinement(response, signal, onFirstDelta) {
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let pending = "";
    let output = "";
    let completed = false;
    let sawDelta = false;
    try {
      while (!completed) {
        if (signal?.aborted) throw new DOMException("Aborted", "AbortError");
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
            if (!sawDelta) {
              sawDelta = true;
              onFirstDelta?.();
            }
            output += event.delta;
            updateLivePrompt(output.trimStart());
          }
          if (event.done) {
            output = event.prompt ?? output;
            completed = true;
          }
        }
      }
      if (!completed || !output.trim()) throw new Error("The editor stopped before finishing the prompt.");
      updateLivePrompt(output.trim());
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
    refineTranscript({ background: false });
  });
  if (usePrompt) {
    usePrompt.addEventListener("click", () => {
      selectDraft(prompt);
      prompt.focus();
    });
  }
  promptTab.addEventListener("click", () => selectDraft(prompt));
  rawTab.addEventListener("click", () => {
    if (refining) userTouchedTranscript = true;
    selectDraft(transcript);
  });
  transcript.addEventListener("input", () => {
    userTouchedTranscript = true;
  });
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
    abortRefinement();
    streamingActive = false;
    closeStreamSocket(true);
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
