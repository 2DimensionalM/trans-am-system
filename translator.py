import http.client
import json
from queue import Empty, Full, LifoQueue
import socket
from contextlib import contextmanager
from threading import Lock, Thread
import time


MODEL = "translategemma:4b"
LANGUAGES = {"zh-Hans": "Chinese", "en": "English"}
MAX_TEXT_BYTES = 8000
DEFAULT_NUM_CTX = 4096
LARGE_NUM_CTX = 8192
LARGE_CTX_BYTE_THRESHOLD = 1800
DEFAULT_NUM_PREDICT = 2048
LARGE_NUM_PREDICT = 4096
KEEP_ALIVE = "10m"
PREWARM_TTL_SECONDS = 180.0
MODEL_CHECK_TTL_SECONDS = 60.0
_OLLAMA_HOST = "127.0.0.1"
_OLLAMA_PORT = 11434
_POOL_SIZE = 4
_CONNECTION_POOL = LifoQueue(maxsize=_POOL_SIZE)
_MODEL_CACHE_LOCK = Lock()
_MODEL_CACHE = {}
_TRANSLATOR_WARM_LOCK = Lock()
_TRANSLATOR_WARMING_CTX = None
_TRANSLATOR_WARMED_UNTIL = 0.0
_TRANSLATOR_WARMED_CTX = None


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


def translation_context_options(text_bytes):
    # Match Ollama's default 4096-token context for normal translations to cut predicted
    # VRAM from ~5.7 GiB to ~3.7 GiB, keep mmap enabled, and improve decode throughput.
    if text_bytes > LARGE_CTX_BYTE_THRESHOLD:
        return {"temperature": 0, "num_ctx": LARGE_NUM_CTX, "num_predict": LARGE_NUM_PREDICT}
    return {"temperature": 0, "num_ctx": DEFAULT_NUM_CTX, "num_predict": DEFAULT_NUM_PREDICT}


def validate_translation_request(text, source, target):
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
    return text, text_size


def build_translation_prompt(text, source, target):
    source_name = LANGUAGES[source]
    target_name = LANGUAGES[target]
    # TranslateGemma's fine-tuned prompt expects two blank lines before the source text.
    return (
        f"You are a professional {source_name} ({source}) to {target_name} ({target}) translator. "
        f"Your goal is to accurately convey the meaning and nuances of the original {source_name} text "
        f"while adhering to {target_name} grammar, vocabulary, and cultural sensitivities.\n"
        f"Produce only the {target_name} translation, without any additional explanations or commentary. "
        f"Please translate the following {source_name} text into {target_name}:\n\n\n{text}"
    )


def translation_payload(text, source, target, stream=False):
    text, text_size = validate_translation_request(text, source, target)
    check_model()
    return {
        "model": MODEL,
        "messages": [{"role": "user", "content": build_translation_prompt(text, source, target)}],
        "stream": stream,
        "keep_alive": KEEP_ALIVE,
        "options": translation_context_options(text_size),
    }


def translation_content(result):
    if result.get("done_reason") == "length":
        raise TranslationError(422, "The translation exceeded the model output limit. Split the source into shorter sections.")
    message = result.get("message", {})
    output = message.get("content") if isinstance(message, dict) else None
    return output if isinstance(output, str) else ""


def _mark_translator_warm(num_ctx):
    global _TRANSLATOR_WARMED_UNTIL, _TRANSLATOR_WARMED_CTX
    with _TRANSLATOR_WARM_LOCK:
        _TRANSLATOR_WARMED_UNTIL = time.monotonic() + PREWARM_TTL_SECONDS
        _TRANSLATOR_WARMED_CTX = num_ctx


def _running_models():
    try:
        models = ollama_request("/api/ps", timeout=2).get("models", [])
    except TranslationError:
        return None
    return models if isinstance(models, list) else []


def translator_warm_status(target_ctx=DEFAULT_NUM_CTX):
    models = _running_models()
    if models is None:
        return False, False, False
    loaded_at_ctx = False
    other_loaded = False
    for model in models:
        name = model.get("name")
        if name == MODEL:
            if model.get("context_length") == target_ctx:
                loaded_at_ctx = True
        elif name:
            other_loaded = True
    return loaded_at_ctx, other_loaded, True


def warm_translator_async(text_bytes=0, allow_evict=False, can_run=None):
    """Preload TranslateGemma in the background without needlessly evicting other loaded models."""
    global _TRANSLATOR_WARMING_CTX
    if can_run is not None and not can_run():
        return {"ready": False, "warming": False, "skipped": True, "reason": "voice_busy"}

    target_ctx = translation_context_options(max(0, int(text_bytes or 0)))["num_ctx"]
    loaded_at_ctx, other_loaded, ps_ok = translator_warm_status(target_ctx)
    if loaded_at_ctx:
        _mark_translator_warm(target_ctx)
        return {"ready": True, "warming": False, "skipped": False}
    if not ps_ok:
        return {"ready": False, "warming": False, "skipped": True, "reason": "ollama_unavailable"}
    if other_loaded and not allow_evict:
        return {"ready": False, "warming": False, "skipped": True, "reason": "other_model_loaded"}

    with _TRANSLATOR_WARM_LOCK:
        if _TRANSLATOR_WARMING_CTX == target_ctx:
            return {"ready": False, "warming": True, "skipped": False}
        if _TRANSLATOR_WARMING_CTX is not None:
            return {"ready": False, "warming": True, "skipped": False}
        _TRANSLATOR_WARMING_CTX = target_ctx

    def run():
        global _TRANSLATOR_WARMING_CTX
        try:
            if can_run is not None and not can_run():
                return
            check_model(MODEL)
            if can_run is not None and not can_run():
                return
            if not allow_evict:
                still_ready, still_other, still_ok = translator_warm_status(target_ctx)
                if not still_ok or still_ready or still_other:
                    return
            # Empty messages with keep_alive triggers a zero-compute preload at exact num_ctx.
            ollama_request(
                "/api/chat",
                {
                    "model": MODEL,
                    "messages": [],
                    "keep_alive": KEEP_ALIVE,
                    "options": {"num_ctx": target_ctx},
                },
                timeout=45,
            )
            _mark_translator_warm(target_ctx)
        except TranslationError:
            pass
        finally:
            with _TRANSLATOR_WARM_LOCK:
                if _TRANSLATOR_WARMING_CTX == target_ctx:
                    _TRANSLATOR_WARMING_CTX = None

    Thread(target=run, daemon=True).start()
    return {"ready": False, "warming": True, "skipped": False}


def _translation_metrics(result, wall_seconds=None, ttft_seconds=None):
    eval_count = result.get("eval_count", 0)
    eval_seconds = result.get("eval_duration", 0) / 1e9
    total_seconds = wall_seconds if wall_seconds is not None else result.get("total_duration", 0) / 1e9
    if ttft_seconds is None:
        ttft_seconds = (result.get("load_duration", 0) + result.get("prompt_eval_duration", 0)) / 1e9
    return {
        "seconds": round(total_seconds, 2),
        "ttftSeconds": round(ttft_seconds, 2),
        "loadSeconds": round(result.get("load_duration", 0) / 1e9, 2),
        "promptEvalCount": result.get("prompt_eval_count", 0),
        "promptEvalSeconds": round(result.get("prompt_eval_duration", 0) / 1e9, 2),
        "evalCount": eval_count,
        "evalSeconds": round(eval_seconds, 2),
        "tokensPerSecond": round(eval_count / eval_seconds, 1) if eval_seconds > 0 else 0.0,
    }


def translate_with_metrics(text, source, target):
    payload = translation_payload(text, source, target, stream=False)
    started = time.monotonic()
    result = ollama_request("/api/chat", payload, timeout=180)
    output = translation_content(result).strip()
    if not output:
        raise TranslationError(502, "The model returned no translation. Try again.")
    _mark_translator_warm(payload["options"]["num_ctx"])
    return {
        "translation": output,
        **_translation_metrics(result, wall_seconds=time.monotonic() - started),
    }


def translate(text, source, target):
    return translate_with_metrics(text, source, target)["translation"]


def stream_translation(payload):
    started = time.monotonic()
    ttft_seconds = None
    num_ctx = payload.get("options", {}).get("num_ctx", DEFAULT_NUM_CTX)
    with ollama_response("/api/chat", payload, timeout=180) as response:
        has_content = False
        for line in response:
            if not line.strip():
                continue
            result = json.loads(line)
            if not isinstance(result, dict) or result.get("error"):
                raise TranslationError(502, "The model could not complete the translation.")
            content = translation_content(result)
            if content:
                event = {"delta": content}
                if ttft_seconds is None and content.strip():
                    ttft_seconds = time.monotonic() - started
                    event["ttftSeconds"] = round(ttft_seconds, 2)
                has_content = has_content or bool(content.strip())
                yield event
            if result.get("done"):
                if not has_content:
                    raise TranslationError(502, "The model returned no translation. Try again.")
                _mark_translator_warm(num_ctx)
                yield {
                    "done": True,
                    **_translation_metrics(
                        result,
                        wall_seconds=time.monotonic() - started,
                        ttft_seconds=ttft_seconds,
                    ),
                }
                return
        raise TranslationError(502, "The model stopped before finishing the translation. Try again.")
