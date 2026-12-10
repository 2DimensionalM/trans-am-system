const form = document.querySelector("#translator");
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
const shortcut = document.querySelector("#translate kbd");
const count = document.querySelector("#count");
const feedback = document.querySelector("#feedback");

const languages = {
  "zh-Hans": { name: "Simplified Chinese", placeholder: "Enter or paste text…" },
  en: { name: "English", placeholder: "Enter or paste text…" },
};
const encoder = new TextEncoder();
let sourceLanguage = "zh-Hans";
let targetLanguage = "en";
let maxBytes = 8000;
let translating = false;
let checking = false;
let connectionError = "";
let translationMessage = "";
let translationFailed = false;

shortcut.textContent = /Mac|iPhone|iPad/.test(navigator.platform) ? "⌘ ↵" : "Ctrl ↵";

function render() {
  const overLimit = encoder.encode(source.value).length > maxBytes;
  sourceLabel.textContent = languages[sourceLanguage].name;
  targetLabel.textContent = languages[targetLanguage].name;
  source.lang = sourceLanguage;
  result.lang = targetLanguage;
  source.placeholder = languages[sourceLanguage].placeholder;
  result.placeholder = translating ? "Translating…" : "Translation will appear here";
  result.setAttribute("aria-busy", String(translating));
  form.dataset.translating = String(translating);
  source.readOnly = translating;
  swapButton.disabled = translating;
  clearButton.disabled = translating || !source.value;
  copyButton.disabled = translating || !result.value;
  translateButton.disabled = translating || !source.value.trim() || overLimit;
  translateLabel.textContent = translating ? "Translating…" : "Translate";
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
  }
}

function resetResult() {
  resultPane.classList.remove("is-receiving");
  result.value = "";
  copyStatus.textContent = "";
  translationMessage = "";
  translationFailed = false;
  render();
}

function replayAnimation(element, className) {
  element.classList.remove(className);
  void element.offsetWidth;
  element.classList.add(className);
}

source.addEventListener("input", resetResult);
clearButton.addEventListener("click", () => {
  source.value = "";
  resetResult();
  source.focus();
});

swapButton.addEventListener("click", () => {
  [sourceLanguage, targetLanguage] = [targetLanguage, sourceLanguage];
  if (result.value) source.value = result.value;
  resetResult();
  source.focus();
  replayAnimation(editors, "is-swapping");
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

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (translateButton.disabled) return;
  translating = true;
  resetResult();
  replayAnimation(form, "is-firing");
  translationMessage = "Translating…";
  render();
  try {
    const data = await request("/api/translate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: source.value, source: sourceLanguage, target: targetLanguage }),
    });
    result.value = data.translation;
    resultPane.classList.add("is-receiving");
    translationMessage = "Translation complete";
    if (connection.dataset.state !== "ready") checkConnection();
  } catch (error) {
    translationFailed = true;
    translationMessage = error instanceof TypeError
      ? "The local server did not respond. Check the terminal."
      : error.message;
    checkConnection();
  } finally {
    translating = false;
    render();
  }
});

document.addEventListener("keydown", (event) => {
  if (document.querySelector("#gn-drive-panel").hidden) return;
  if (!event.isComposing && (event.metaKey || event.ctrlKey) && event.key === "Enter") {
    event.preventDefault();
    if (!translateButton.disabled) form.requestSubmit();
  }
});

render();
checkConnection();
