import http.client
import json
import socket


MODEL = "translategemma:4b"
LANGUAGES = {"zh-Hans": "Chinese", "en": "English"}
MAX_TEXT_BYTES = 8000


class TranslationError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def ollama_request(path, payload=None, timeout=4):
    connection = http.client.HTTPConnection("127.0.0.1", 11434, timeout=timeout)
    try:
        if payload is None:
            connection.request("GET", path)
        else:
            connection.request(
                "POST",
                path,
                body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
        response = connection.getresponse()
        if response.status == 404:
            raise TranslationError(503, f"找不到本地模型 {MODEL}。请用 ollama list 检查。")
        if response.status != 200:
            raise TranslationError(502, f"Ollama 返回错误（HTTP {response.status}）。请稍后重试。")
        result = json.loads(response.read())
        if not isinstance(result, dict):
            raise TranslationError(502, "Ollama 返回了无法读取的结果。")
        return result
    except socket.timeout as error:
        raise TranslationError(504, "Ollama 响应超时。请稍后重试，或分段翻译。") from error
    except (OSError, http.client.HTTPException) as error:
        raise TranslationError(503, "无法连接 Ollama。请打开 Ollama，或在另一个终端运行 ollama serve。") from error
    except (ValueError, UnicodeError) as error:
        raise TranslationError(502, "Ollama 返回了无法读取的结果。") from error
    finally:
        connection.close()


def check_model():
    models = ollama_request("/api/tags").get("models", [])
    for model in models:
        if model.get("name") == MODEL and not (model.get("remote_host") or model.get("remote_model")):
            return
    raise TranslationError(503, f"找不到本地模型 {MODEL}。请用 ollama list 检查。")


def translate(text, source, target):
    if not isinstance(text, str) or not text.strip():
        raise TranslationError(400, "请输入要翻译的文字。")
    try:
        text_size = len(text.encode("utf-8"))
    except UnicodeEncodeError as error:
        raise TranslationError(400, "原文包含无法读取的字符。") from error
    if text_size > MAX_TEXT_BYTES:
        raise TranslationError(413, "原文太长，请分段翻译。")
    if (
        not isinstance(source, str)
        or not isinstance(target, str)
        or source not in LANGUAGES
        or target not in LANGUAGES
        or source == target
    ):
        raise TranslationError(400, "请选择中文和英语之间的翻译方向。")

    check_model()
    source_name = LANGUAGES[source]
    target_name = LANGUAGES[target]
    # TranslateGemma expects two blank lines before the source text.
    prompt = (
        f"You are a professional {source_name} ({source}) to {target_name} ({target}) translator. "
        f"Your goal is to accurately convey the meaning and nuances of the original {source_name} text "
        f"while adhering to {target_name} grammar, vocabulary, and cultural sensitivities.\n"
        f"Produce only the {target_name} translation, without any additional explanations or commentary. "
        f"Please translate the following {source_name} text into {target_name}:\n\n\n{text}"
    )
    result = ollama_request(
        "/api/chat",
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": 0, "num_ctx": 16384, "num_predict": 4096},
        },
        timeout=180,
    )
    if result.get("done_reason") == "length":
        raise TranslationError(422, "译文超出模型的输出长度，请分段翻译。")
    message = result.get("message", {})
    output = message.get("content") if isinstance(message, dict) else None
    if not isinstance(output, str) or not output.strip():
        raise TranslationError(502, "模型没有返回译文。请重试。")
    return output.strip()
