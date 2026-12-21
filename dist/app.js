const form = document.querySelector("#translator");
const drivePanel = document.querySelector("#gn-drive-panel");
const vedaPanel = document.querySelector("#veda-panel");
const source = document.querySelector("#source");
const result = document.querySelector("#result");
const sourceLabel = document.querySelector("#source-language");
const targetLabel = document.querySelector("#target-language");
const connection = document.querySelector("#connection");
const connectionText = document.querySelector("#connection-text");
const retryConnection = document.querySelector("#retry-connection");
const clearButton = document.querySelector("#clear");
const copyButton = document.querySelector("#copy");
const copyStatus = document.querySelector("#copy-status");
const swapButton = document.querySelector("#swap");
const editors = document.querySelector(".editors");
const resultPane = document.querySelector(".pane-result");
const translateButton = document.querySelector("#translate");
const translateLabel = document.querySelector("#translate-label");
const translateTimings = document.querySelector("#translate-timings");
const shortcut = document.querySelector("#translate kbd");
const count = document.querySelector("#count");
const feedback = document.querySelector("#feedback");

const languages = {
  "zh-Hans": { name: "Simplified Chinese", placeholder: "Enter or paste text…" },
  en: { name: "English", placeholder: "Enter or paste text…" },
};
const encoder = new TextEncoder();
const LARGE_CTX_BYTE_THRESHOLD = 1800;
const INPUT_WARMUP_DELAY_MS = 280;
const WARMUP_COOLDOWN_MS = 25000;
const POST_TRANSLATE_WARM_MS = 60000;
const submitShortcut = /Mac|iPhone|iPad/.test(navigator.platform) ? "⌘ ↵" : "Ctrl ↵";

let sourceLanguage = "zh-Hans";
let targetLanguage = "en";
let maxBytes = 8000;
let translating = false;
let checking = false;
let connectionError = "";
let translationMessage = "";
let translationFailed = false;
let activeController = null;
let requestSeq = 0;
let inputWarmupTimer = null;
let lastWarmupKey = "";
let lastWarmupAt = 0;
let lastCompletedBucket = "";
let lastCompletedAt = 0;

shortcut.textContent = submitShortcut;

function isVedaBusy() {
  if (!vedaPanel) return false;
  const state = vedaPanel.dataset.state || "";
  return (
    ["recording", "stopping", "transcribing", "refining"].includes(state)
    || vedaPanel.dataset.refining === "true"
  );
}

function formatSeconds(seconds) {
  if (typeof seconds !== "number" || !Number.isFinite(seconds)) return "";
  const clamped = Math.max(0, seconds);
  return clamped < 1 ? `${clamped.toFixed(2)} s` : `${clamped.toFixed(1)} s`;
}

function formatLiveTiming(ttftSeconds) {
  const ttft = formatSeconds(ttftSeconds);
  return ttft ? `First token ${ttft}  /  Streaming…` : "Streaming…";
}

function formatFinalTiming(doneEvent, fallbackTtft, fallbackTotal) {
  const parts = [];
  const load = doneEvent?.loadSeconds;
  if (typeof load === "number" && load >= 0.5) {
    parts.push(`Load ${formatSeconds(load)}`);
  }
  const ttft = typeof doneEvent?.ttftSeconds === "number" ? doneEvent.ttftSeconds : fallbackTtft;
  if (typeof ttft === "number" && Number.isFinite(ttft)) {
    parts.push(`First token ${formatSeconds(ttft)}`);
  }
  const total = typeof doneEvent?.seconds === "number" ? doneEvent.seconds : fallbackTotal;
  if (typeof total === "number" && Number.isFinite(total)) {
    parts.push(`Total ${formatSeconds(total)}`);
  }
  const tps = doneEvent?.tokensPerSecond;
  if (typeof tps === "number" && tps > 0) {
    parts.push(`${tps.toFixed(1)} tok/s`);
  }
  return parts.join("  /  ");
}

function render() {
  const overLimit = encoder.encode(source.value).length > maxBytes;
  sourceLabel.textContent = languages[sourceLanguage].name;
  targetLabel.textContent = languages[targetLanguage].name;
  source.lang = sourceLanguage;
  result.lang = targetLanguage;
  source.placeholder = languages[sourceLanguage].placeholder;
  result.placeholder = translating ? "Waiting for first token…" : "Translation will appear here";
  result.setAttribute("aria-busy", String(translating));
  form.dataset.translating = String(translating);
  source.readOnly = false;
  swapButton.disabled = false;
  clearButton.disabled = !source.value;
  copyButton.disabled = !result.value.trim();
  translateButton.disabled = translating ? false : (!source.value.trim() || overLimit);
  translateLabel.textContent = translating ? "Stop" : "Translate";
  shortcut.textContent = translating ? "Esc" : submitShortcut;
  translateButton.setAttribute("aria-label", translating ? "Stop translation" : "Translate");
  count.textContent = `${Array.from(source.value).length} characters`;
  count.dataset.over = String(overLimit);
  feedback.textContent = overLimit
    ? "The text is too long. Split it into shorter sections."
    : translationMessage || connectionError;
  feedback.dataset.error = String(overLimit || translationFailed || (!translationMessage && Boolean(connectionError)));
}

async function request(path, options) {
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.error || "The request failed. Try again.");
  }
  return data;
}

function clearWarmupTimer() {
  if (inputWarmupTimer !== null) {
    clearTimeout(inputWarmupTimer);
    inputWarmupTimer = null;
  }
}

function contextBucket(textBytes) {
  return textBytes > LARGE_CTX_BYTE_THRESHOLD ? "large" : "default";
}

function requestWarmup(intent) {
  if (drivePanel?.hidden || translating || isVedaBusy()) return;
  if (connection.dataset.state !== "ready") return;
  const textBytes = intent === "input" ? encoder.encode(source.value).length : 0;
  if (intent === "input" && (source.value.trim().length < 2 || textBytes > maxBytes)) return;

  const now = performance.now();
  const bucket = contextBucket(textBytes);
  if (bucket === lastCompletedBucket && (now - lastCompletedAt) < POST_TRANSLATE_WARM_MS) return;
  const key = `${intent}:${bucket}`;
  if (key === lastWarmupKey && (now - lastWarmupAt) < WARMUP_COOLDOWN_MS) return;
  lastWarmupKey = key;
  lastWarmupAt = now;

  fetch("/api/translate/warmup", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ intent, textBytes }),
  }).catch(() => {});
}

function scheduleInputWarmup() {
  clearWarmupTimer();
  const trimmed = source.value.trim();
  const textBytes = encoder.encode(source.value).length;
  if (trimmed.length < 2 || textBytes > maxBytes || drivePanel?.hidden) return;
  inputWarmupTimer = setTimeout(() => {
    inputWarmupTimer = null;
    requestWarmup("input");
  }, INPUT_WARMUP_DELAY_MS);
}

async function checkConnection() {
  if (checking) return;
  checking = true;
  retryConnection.hidden = true;
  connection.dataset.state = "checking";
  connectionText.textContent = "Checking Ollama";
  try {
    const data = await request("/api/status");
    maxBytes = data.maxTextBytes;
    connectionError = data.error || "";
    connection.dataset.state = data.ready ? "ready" : "unavailable";
    connectionText.textContent = data.ready ? "Ollama online" : "Ollama unavailable";
  } catch {
    connectionError = "The local server did not respond. Check the terminal.";
    connection.dataset.state = "unavailable";
    connectionText.textContent = "Server unavailable";
  } finally {
    checking = false;
    retryConnection.hidden = connection.dataset.state === "ready";
    render();
    if (connection.dataset.state === "ready") {
      requestWarmup("idle");
    }
  }
}

function resetResult() {
  resultPane.classList.remove("is-receiving");
  result.value = "";
  copyStatus.textContent = "";
  translationMessage = "";
  translationFailed = false;
  if (translateTimings) translateTimings.textContent = "";
  render();
}

function abortActiveTranslation(message = "") {
  requestSeq += 1;
  if (activeController) {
    activeController.abort();
    activeController = null;
  }
  translating = false;
  if (message) {
    translationMessage = message;
    translationFailed = false;
  }
  render();
}

function stopTranslation() {
  if (!translating) return;
  if (translateTimings) {
    translateTimings.textContent = result.value.trim() ? "Stopped" : "";
  }
  abortActiveTranslation("Translation stopped.");
}

function replayAnimation(element, className) {
  element.classList.remove(className);
  void element.offsetWidth;
  element.classList.add(className);
}

async function readTranslationStream(response, seq, started, onFirstToken) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let pending = "";
  let output = "";
  let completed = false;
  let doneEvent = null;
  let firstTokenSeconds = null;

  const handleLine = (line) => {
    if (!line || seq !== requestSeq) return;
    const event = JSON.parse(line);
    if (event.error) throw new Error(event.error);
    if (event.delta) {
      output += event.delta;
      const visible = output.trimStart();
      result.value = visible;
      if (typeof result.scrollHeight === "number") {
        result.scrollTop = result.scrollHeight;
      }
      if (firstTokenSeconds === null && visible) {
        firstTokenSeconds = typeof event.ttftSeconds === "number"
          ? event.ttftSeconds
          : (performance.now() - started) / 1000;
        onFirstToken(firstTokenSeconds);
      }
    }
    if (event.done) {
      completed = true;
      doneEvent = event;
    }
  };

  try {
    while (!completed) {
      const chunk = await reader.read();
      if (chunk.done) break;
      if (seq !== requestSeq) break;
      pending += decoder.decode(chunk.value, { stream: true });
      const lines = pending.split("\n");
      pending = lines.pop();
      for (const line of lines) {
        handleLine(line);
      }
    }
    pending += decoder.decode();
    if (pending.trim() && seq === requestSeq) {
      handleLine(pending.trim());
    }
    if (seq !== requestSeq) return null;
    if (!completed || !output.trim()) {
      throw new Error("The model stopped before finishing the translation. Try again.");
    }
    result.value = output.trim();
    return { doneEvent, firstTokenSeconds };
  } finally {
    await reader.cancel().catch(() => {});
  }
}

async function startTranslation() {
  const text = source.value;
  const textBytes = encoder.encode(text).length;
  if (!text.trim() || textBytes > maxBytes) return;

  clearWarmupTimer();
  if (activeController) {
    activeController.abort();
    activeController = null;
  }

  const seq = ++requestSeq;
  const controller = new AbortController();
  activeController = controller;
  const started = performance.now();

  translating = true;
  resetResult();
  replayAnimation(form, "is-firing");
  translationMessage = "Waiting for first token…";
  render();

  try {
    const response = await fetch("/api/translate/stream", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "application/x-ndjson",
      },
      body: JSON.stringify({ text, source: sourceLanguage, target: targetLanguage }),
      signal: controller.signal,
    });
    if (seq !== requestSeq) return;

    if (!response.ok) {
      let message = "The request failed. Try again.";
      try {
        const data = await response.json();
        if (data?.error) message = data.error;
      } catch {
        // Keep fallback error message.
      }
      throw new Error(message);
    }

    const contentType = response.headers?.get?.("Content-Type") || "";
    if (!response.body || contentType.includes("application/json")) {
      const data = await response.json();
      if (seq !== requestSeq) return;
      result.value = data.translation || "";
      resultPane.classList.add("is-receiving");
      if (translateTimings) {
        translateTimings.textContent = formatFinalTiming(data, null, (performance.now() - started) / 1000);
      }
    } else {
      const streamed = await readTranslationStream(response, seq, started, (ttftSeconds) => {
        if (seq !== requestSeq) return;
        resultPane.classList.add("is-receiving");
        translationMessage = "Streaming translation…";
        if (translateTimings) {
          translateTimings.textContent = formatLiveTiming(ttftSeconds);
        }
        render();
      });
      if (!streamed || seq !== requestSeq) return;
      if (translateTimings) {
        translateTimings.textContent = formatFinalTiming(
          streamed.doneEvent,
          streamed.firstTokenSeconds,
          (performance.now() - started) / 1000,
        );
      }
    }

    lastCompletedBucket = contextBucket(textBytes);
    lastCompletedAt = performance.now();
    translationMessage = "Translation complete";
    if (connection.dataset.state !== "ready") checkConnection();
  } catch (error) {
    if (seq !== requestSeq || error?.name === "AbortError") return;
    translationFailed = true;
    translationMessage = error instanceof TypeError
      ? "The local server did not respond. Check the terminal."
      : error.message;
    checkConnection();
  } finally {
    if (seq === requestSeq) {
      activeController = null;
      translating = false;
      render();
    }
  }
}

source.addEventListener("input", () => {
  if (translating) {
    abortActiveTranslation();
  }
  resetResult();
  scheduleInputWarmup();
});

clearButton.addEventListener("click", () => {
  clearWarmupTimer();
  if (translating) {
    abortActiveTranslation();
  }
  source.value = "";
  resetResult();
  source.focus();
});

swapButton.addEventListener("click", () => {
  clearWarmupTimer();
  const currentTranslation = result.value.trim();
  if (translating) {
    abortActiveTranslation();
  }
  [sourceLanguage, targetLanguage] = [targetLanguage, sourceLanguage];
  if (currentTranslation) source.value = currentTranslation;
  resetResult();
  source.focus();
  replayAnimation(editors, "is-swapping");
  if (source.value.trim().length >= 2) {
    scheduleInputWarmup();
  }
});

copyButton.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(result.value);
    copyStatus.textContent = "Copied";
  } catch {
    result.focus();
    result.select();
    copyStatus.textContent = "Text selected. Use your copy shortcut.";
  }
});

retryConnection.addEventListener("click", () => {
  if (translationFailed) {
    translationMessage = "";
    translationFailed = false;
  }
  checkConnection();
});

form.addEventListener("submit", (event) => {
  event.preventDefault();
  if (translating) {
    stopTranslation();
    return;
  }
  if (!translateButton.disabled) {
    startTranslation();
  }
});

document.addEventListener("keydown", (event) => {
  if (drivePanel?.hidden) return;
  if (event.key === "Escape" && translating) {
    event.preventDefault();
    stopTranslation();
    return;
  }
  if (!event.isComposing && (event.metaKey || event.ctrlKey) && event.key === "Enter") {
    event.preventDefault();
    startTranslation();
  }
});

addEventListener("hashchange", () => {
  if (location.hash !== "#veda") {
    requestWarmup("idle");
  } else {
    clearWarmupTimer();
  }
});

addEventListener("pagehide", () => {
  clearWarmupTimer();
  if (translating) {
    abortActiveTranslation();
  }
});

render();
checkConnection();
