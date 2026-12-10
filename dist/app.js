const form = document.querySelector("#translator");
const source = document.querySelector("#source");
const result = document.querySelector("#result");
const sourceLabel = document.querySelector("#source-language");
const targetLabel = document.querySelector("#target-language");
const connection = document.querySelector("#connection");
const connectionText = document.querySelector("#connection-text");
const clearButton = document.querySelector("#clear");
const copyButton = document.querySelector("#copy");
const copyStatus = document.querySelector("#copy-status");
const swapButton = document.querySelector("#swap");
const translateButton = document.querySelector("#translate");
const translateLabel = document.querySelector("#translate-label");
const count = document.querySelector("#count");
const feedback = document.querySelector("#feedback");

const languages = {
  "zh-Hans": { name: "简体中文", placeholder: "输入或粘贴中文…" },
  en: { name: "英语", placeholder: "输入或粘贴英文…" },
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

function render() {
  const overLimit = encoder.encode(source.value).length > maxBytes;
  sourceLabel.textContent = languages[sourceLanguage].name;
  targetLabel.textContent = languages[targetLanguage].name;
  source.lang = sourceLanguage;
  result.lang = targetLanguage;
  source.placeholder = languages[sourceLanguage].placeholder;
  result.placeholder = translating ? "正在生成译文…" : "译文会显示在这里";
  result.setAttribute("aria-busy", String(translating));
  source.readOnly = translating;
  swapButton.disabled = translating;
  clearButton.disabled = translating || !source.value;
  copyButton.disabled = translating || !result.value;
  translateButton.disabled = translating || !source.value.trim() || overLimit;
  translateLabel.textContent = translating ? "翻译中…" : "翻译";
  count.textContent = `${Array.from(source.value).length} 字符`;
  count.dataset.over = String(overLimit);
  feedback.textContent = overLimit
    ? "原文太长，请分段翻译。"
    : translationMessage || connectionError;
  feedback.dataset.error = String(overLimit || translationFailed || (!translationMessage && Boolean(connectionError)));
}

async function request(path, options) {
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.error || "请求失败，请重试。");
  }
  return data;
}

async function checkConnection() {
  if (checking) return;
  checking = true;
  connection.disabled = true;
  connection.dataset.state = "checking";
  connectionText.textContent = "正在检查 Ollama";
  try {
    const data = await request("/api/status");
    maxBytes = data.maxTextBytes;
    connectionError = data.error || "";
    connection.dataset.state = data.ready ? "ready" : "unavailable";
    connectionText.textContent = data.ready ? "Ollama 已连接" : "重试连接";
    connection.title = data.ready ? "检查 Ollama 连接" : "重试 Ollama 连接";
  } catch {
    connectionError = "本地网页服务未响应。请确认终端里的服务正在运行。";
    connection.dataset.state = "unavailable";
    connectionText.textContent = "重试连接";
  } finally {
    checking = false;
    connection.disabled = false;
    render();
  }
}

function resetResult() {
  result.value = "";
  copyStatus.textContent = "";
  translationMessage = "";
  translationFailed = false;
  render();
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
});

copyButton.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(result.value);
    copyStatus.textContent = "已复制";
  } catch {
    result.focus();
    result.select();
    copyStatus.textContent = "按 ⌘C 复制";
  }
});

connection.addEventListener("click", () => {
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
  translationMessage = "正在翻译。首次运行时需要加载模型。";
  render();
  try {
    const data = await request("/api/translate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: source.value, source: sourceLanguage, target: targetLanguage }),
    });
    result.value = data.translation;
    translationMessage = "翻译完成";
    if (connection.dataset.state !== "ready") checkConnection();
  } catch (error) {
    translationFailed = true;
    translationMessage = error instanceof TypeError
      ? "本地网页服务未响应。请确认终端里的服务正在运行。"
      : error.message;
    checkConnection();
  } finally {
    translating = false;
    render();
  }
});

document.addEventListener("keydown", (event) => {
  if (!event.isComposing && (event.metaKey || event.ctrlKey) && event.key === "Enter") {
    event.preventDefault();
    if (!translateButton.disabled) form.requestSubmit();
  }
});

render();
checkConnection();
