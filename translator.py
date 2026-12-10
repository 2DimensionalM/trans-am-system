import http.client
import json
import socket
from contextlib import contextmanager


MODEL = "translategemma:4b"
LANGUAGES = {"zh-Hans": "Chinese", "en": "English"}
MAX_TEXT_BYTES = 8000


class TranslationError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


@contextmanager
def ollama_response(path, payload=None, timeout=4):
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
            model_name = payload.get("model", MODEL) if payload else MODEL
            raise TranslationError(503, f"Local model {model_name} is missing. Run ollama list to check.")
        if response.status != 200:
            raise TranslationError(502, f"Ollama returned HTTP {response.status}. Try again in a moment.")
        yield response
    except socket.timeout as error:
        raise TranslationError(504, "Ollama timed out. Try again or split the text into shorter sections.") from error
    except (OSError, http.client.HTTPException) as error:
        raise TranslationError(503, "Could not connect to Ollama. Open Ollama or run ollama serve in another terminal.") from error
    except (ValueError, UnicodeError) as error:
        raise TranslationError(502, "Ollama returned an unreadable response.") from error
    finally:
        connection.close()


def ollama_request(path, payload=None, timeout=4):
    with ollama_response(path, payload, timeout) as response:
        result = json.loads(response.read())
        if not isinstance(result, dict):
            raise TranslationError(502, "Ollama returned an unreadable response.")
        return result


def check_model(model_name=MODEL):
    models = ollama_request("/api/tags").get("models", [])
    for model in models:
        if model.get("name") == model_name and not (model.get("remote_host") or model.get("remote_model")):
            return
    raise TranslationError(503, f"Local model {model_name} is missing. Run ollama list to check.")


def translate(text, source, target):
    if not isinstance(text, str) or not text.strip():
        raise TranslationError(400, "Enter some text to translate.")
    try:
        text_size = len(text.encode("utf-8"))
    except UnicodeEncodeError as error:
        raise TranslationError(400, "The source text contains invalid characters.") from error
    if text_size > MAX_TEXT_BYTES:
        raise TranslationError(413, "The text is too long. Split it into shorter sections.")
    if (
        not isinstance(source, str)
        or not isinstance(target, str)
        or source not in LANGUAGES
        or target not in LANGUAGES
        or source == target
    ):
        raise TranslationError(400, "Choose a direction between Simplified Chinese and English.")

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
        raise TranslationError(422, "The translation exceeded the model output limit. Split the source into shorter sections.")
    message = result.get("message", {})
    output = message.get("content") if isinstance(message, dict) else None
    if not isinstance(output, str) or not output.strip():
        raise TranslationError(502, "The model returned no translation. Try again.")
    return output.strip()
