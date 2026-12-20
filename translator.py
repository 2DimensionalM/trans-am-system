import http.client
import json
from queue import Empty, Full, LifoQueue
import socket
from contextlib import contextmanager
from threading import Lock
import time


MODEL = "translategemma:4b"
LANGUAGES = {"zh-Hans": "Chinese", "en": "English"}
MAX_TEXT_BYTES = 8000
MODEL_CHECK_TTL_SECONDS = 60.0
_OLLAMA_HOST = "127.0.0.1"
_OLLAMA_PORT = 11434
_POOL_SIZE = 4
_CONNECTION_POOL = LifoQueue(maxsize=_POOL_SIZE)
_MODEL_CACHE_LOCK = Lock()
_MODEL_CACHE = {}


class TranslationError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def clear_model_cache(model_name=None):
    with _MODEL_CACHE_LOCK:
        if model_name is None:
            _MODEL_CACHE.clear()
        else:
            _MODEL_CACHE.pop(model_name, None)


def _acquire_connection(timeout):
    while True:
        try:
            connection = _CONNECTION_POOL.get_nowait()
        except Empty:
            return http.client.HTTPConnection(_OLLAMA_HOST, _OLLAMA_PORT, timeout=timeout)
        if connection.sock is None:
            continue
        connection.timeout = timeout
        try:
            connection.sock.settimeout(timeout)
        except OSError:
            connection.close()
            continue
        return connection


def _release_connection(connection, reusable):
    if not reusable:
        connection.close()
        return
    try:
        _CONNECTION_POOL.put_nowait(connection)
    except Full:
        connection.close()


def _send_ollama_request(connection, path, body, headers):
    if body is None:
        connection.request("GET", path, headers=headers)
    else:
        connection.request("POST", path, body=body, headers=headers)
    return connection.getresponse()


@contextmanager
def ollama_response(path, payload=None, timeout=4):
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"Connection": "keep-alive"}
    if body is not None:
        headers["Content-Type"] = "application/json"

    connection = _acquire_connection(timeout)
    reusable = False
    try:
        try:
            response = _send_ollama_request(connection, path, body, headers)
        except (http.client.RemoteDisconnected, http.client.BadStatusLine, BrokenPipeError, ConnectionResetError):
            connection.close()
            connection = http.client.HTTPConnection(_OLLAMA_HOST, _OLLAMA_PORT, timeout=timeout)
            response = _send_ollama_request(connection, path, body, headers)

        if response.status == 404:
            response.read()
            model_name = payload.get("model", MODEL) if payload else MODEL
            clear_model_cache(model_name)
            reusable = not response.will_close
            raise TranslationError(503, f"Local model {model_name} is missing. Run ollama list to check.")
        if response.status != 200:
            response.read()
            reusable = not response.will_close
            raise TranslationError(502, f"Ollama returned HTTP {response.status}. Try again in a moment.")
        yield response
        # Only reuse keep-alive sockets when the response body was completely drained.
        reusable = not response.will_close and response.isclosed()
    except socket.timeout as error:
        reusable = False
        raise TranslationError(504, "Ollama timed out. Try again or split the text into shorter sections.") from error
    except (OSError, http.client.HTTPException) as error:
        reusable = False
        if payload and payload.get("model"):
            clear_model_cache(payload["model"])
        raise TranslationError(503, "Could not connect to Ollama. Open Ollama or run ollama serve in another terminal.") from error
    except (ValueError, UnicodeError) as error:
        reusable = False
        raise TranslationError(502, "Ollama returned an unreadable response.") from error
    finally:
        _release_connection(connection, reusable)


def ollama_request(path, payload=None, timeout=4):
    with ollama_response(path, payload, timeout) as response:
        result = json.loads(response.read())
        if not isinstance(result, dict):
            raise TranslationError(502, "Ollama returned an unreadable response.")
        return result


def check_model(model_name=MODEL, force=False):
    now = time.monotonic()
    if not force:
        with _MODEL_CACHE_LOCK:
            if _MODEL_CACHE.get(model_name, 0.0) > now:
                return
    models = ollama_request("/api/tags").get("models", [])
    for model in models:
        if model.get("name") == model_name and not (model.get("remote_host") or model.get("remote_model")):
            with _MODEL_CACHE_LOCK:
                _MODEL_CACHE[model_name] = now + MODEL_CHECK_TTL_SECONDS
            return
    clear_model_cache(model_name)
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
