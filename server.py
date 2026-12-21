import argparse
import errno
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from queue import Empty
import re
import socket
from threading import Event, Lock, Thread
from urllib.parse import parse_qs, urlsplit
from prompt_library import LibraryError, get_recording, recording_id, save_refinement, save_transcript
from translator import (
    MAX_TEXT_BYTES, MODEL, TranslationError, check_model, stream_translation,
    translate, translate_with_metrics, translation_payload, warm_translator_async,
)
from voice import MODEL as ASR_MODEL_PATH
from voice import (
    EDITOR_MODEL, INPUT_FORMATS, MAX_AUDIO_BYTES, MAX_AUDIO_SECONDS, MAX_PCM_BYTES,
    VoiceEngine, VoiceError, refine_prompt, refinement_payload, stream_refinement, voice_status,
)
from websocket import OPCODE_BINARY, OPCODE_TEXT, WebSocketError, accept_websocket


HOST = "127.0.0.1"
PORT = 18741
DIST = Path(__file__).resolve().parent / "dist"
MAX_REQUEST_BYTES = 64 * 1024
STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/veda.js": ("veda.js", "text/javascript; charset=utf-8"),
    "/voice-worklet.js": ("voice-worklet.js", "text/javascript; charset=utf-8"),
    "/orbit.js": ("orbit.js", "text/javascript; charset=utf-8"),
    "/holo00.js": ("holo00.js", "text/javascript; charset=utf-8"),
    "/favicon.ico": ("favicon.ico", "image/x-icon"),
    "/assets/gn0000-holo.png": ("assets/gn0000-holo.png", "image/png"),
    "/assets/cb-crest.png": ("assets/cb-crest.png", "image/png"),
    "/assets/favicon-32.png": ("assets/favicon-32.png", "image/png"),
    "/assets/favicon-192.png": ("assets/favicon-192.png", "image/png"),
    "/assets/apple-touch-icon.png": ("assets/apple-touch-icon.png", "image/png"),
    "/assets/transam-logo.png": ("assets/transam-logo.png", "image/png"),
    "/assets/cosmos-milkyway.webp": ("assets/cosmos-milkyway.webp", "image/webp"),
    "/assets/fonts/michroma-400.woff2": ("assets/fonts/michroma-400.woff2", "font/woff2"),
    "/assets/fonts/orbitron-500.woff2": ("assets/fonts/orbitron-500.woff2", "font/woff2"),
    "/assets/fonts/orbitron-700.woff2": ("assets/fonts/orbitron-700.woff2", "font/woff2"),
    "/assets/fonts/rajdhani-500.woff2": ("assets/fonts/rajdhani-500.woff2", "font/woff2"),
    "/assets/fonts/rajdhani-600.woff2": ("assets/fonts/rajdhani-600.woff2", "font/woff2"),
    "/assets/fonts/rajdhani-700.woff2": ("assets/fonts/rajdhani-700.woff2", "font/woff2"),
    "/assets/fonts/space-grotesk-400.woff2": ("assets/fonts/space-grotesk-400.woff2", "font/woff2"),
    "/assets/fonts/space-grotesk-500.woff2": ("assets/fonts/space-grotesk-500.woff2", "font/woff2"),
    "/assets/fonts/space-grotesk-600.woff2": ("assets/fonts/space-grotesk-600.woff2", "font/woff2"),
    "/assets/fonts/jetbrains-mono-400.woff2": ("assets/fonts/jetbrains-mono-400.woff2", "font/woff2"),
    "/assets/fonts/jetbrains-mono-500.woff2": ("assets/fonts/jetbrains-mono-500.woff2", "font/woff2"),
    "/mark.png": ("mark.png", "image/png"),
    "/wordmark.png": ("wordmark.png", "image/png"),
    "/orbit.webp": ("orbit.webp", "image/webp"),
    "/orbit.mp4": ("orbit.mp4", "video/mp4"),
    "/orbit.m4a": ("orbit.m4a", "audio/mp4"),
}


class LocalServer(ThreadingHTTPServer):
    # On a development restart, let requests already accepted finish.
    daemon_threads = False

    def __init__(self, address, handler):
        self.voice = VoiceEngine()
        self._refinement_lock = Lock()
        self._active_refinements = 0
        super().__init__(address, handler)

    def begin_refinement(self):
        with self._refinement_lock:
            self._active_refinements += 1

    def end_refinement(self):
        with self._refinement_lock:
            self._active_refinements = max(0, self._active_refinements - 1)

    def can_prewarm_translator(self):
        with self._refinement_lock:
            refining = self._active_refinements > 0
        return not refining and not self.voice.transcription_lock.locked()

    def server_close(self):
        super().server_close()
        self.voice.close()


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(8)
        super().setup()

    def log_message(self, format, *args):
        # Keep translation inputs and ordinary browser requests out of terminal logs.
        pass

    @property
    def authority(self):
        return f"{HOST}:{self.server.server_port}"

    def reply(self, status, body, content_type, extra_headers=(), cache_control="no-store"):
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache_control)
            self.send_header("X-Content-Type-Options", "nosniff")
            for name, value in extra_headers:
                self.send_header(name, value)
            self.send_header(
                "Content-Security-Policy",
                f"default-src 'self'; font-src 'self'; img-src 'self' data:; connect-src 'self' ws://{self.authority}; base-uri 'none'; frame-ancestors 'none'; form-action 'none'",
            )
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, socket.timeout):
            pass

    def reply_json(self, status, body):
        self.reply(status, json.dumps(body, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self):
        if self.headers.get("Host") != self.authority:
            self.reply_json(403, {"error": "Open the local address shown in the terminal."})
            return
        parsed = urlsplit(self.path)
        route = parsed.path
        if route == "/api/voice/stream":
            self.stream_audio(parsed.query)
            return
        if route == "/api/status":
            status = {"model": MODEL, "maxTextBytes": MAX_TEXT_BYTES, "ready": True}
            try:
                check_model(force=True)
            except TranslationError as error:
                status.update(ready=False, error=str(error))
            self.reply_json(200, status)
            return
        if route == "/api/voice/status":
            error = voice_status(require_ffmpeg=False)
            self.reply_json(200, {
                "ready": error is None,
                "error": error,
                "maxSeconds": MAX_AUDIO_SECONDS,
                "streaming": True,
                "warm": self.server.voice.is_warm(),
            })
            return
        if route in STATIC_FILES:
            filename, content_type = STATIC_FILES[route]
            try:
                body = (DIST / filename).read_bytes()
            except OSError:
                self.reply_json(500, {"error": "The page file could not be read. Check the project directory."})
            else:
                if content_type in ("video/mp4", "audio/mp4"):
                    self.reply_media(body, content_type)
                elif route == "/favicon.ico" and not parsed.query:
                    self.reply(200, body, content_type, cache_control="no-cache")
                elif route == "/favicon.ico" or route.startswith("/assets/"):
                    self.reply(200, body, content_type, cache_control="public, max-age=3600")
                else:
                    self.reply(200, body, content_type)
            return
        self.reply_json(404, {"error": "Page not found."})

    def reply_media(self, body, content_type):
        size = len(body)
        headers = [("Accept-Ranges", "bytes")]
        requested = self.headers.get("Range")
        match = re.fullmatch(r"bytes=(\d{0,12})-(\d{0,12})", requested or "")
        if not match or not any(match.groups()):
            self.reply(200, body, content_type, headers)
            return
        first, last = match.groups()
        start = int(first) if first else max(0, size - int(last))
        end = min(size - 1, int(last)) if first and last else size - 1
        if start > end:
            self.reply(416, b"", content_type, [*headers, ("Content-Range", f"bytes */{size}")])
        else:
            self.reply(206, body[start:end + 1], content_type,
                       [*headers, ("Content-Range", f"bytes {start}-{end}/{size}")])

    def do_POST(self):
        if self.headers.get("Host") != self.authority or self.headers.get("Origin") != f"http://{self.authority}":
            self.reply_json(403, {"error": "Submit requests from the local app."})
            return
        if self.path == "/api/translate/warmup":
            self.warmup_translation()
            return
        if self.path == "/api/voice/warmup":
            if self.headers.get("Content-Length", "0") != "0":
                self.reply_json(400, {"error": "Invalid warmup request."})
                return
            ready = self.server.voice.is_warm()
            warming = self.server.voice.warmup_async()
            self.reply_json(202, {"ready": ready, "warming": warming})
            return
        if self.path == "/api/voice/prepare":
            raw_id = self.headers.get("X-Recording-ID")
            if not raw_id or self.headers.get("Content-Length", "0") != "0":
                self.reply_json(400, {"error": "Invalid recording preparation request."})
                return
            try:
                self.server.voice.prepare(recording_id(raw_id))
            except (VoiceError, LibraryError) as error:
                self.reply_json(error.status, {"error": str(error)})
            else:
                self.reply_json(200, {"ready": True})
            return
        if self.path == "/api/voice/transcribe":
            self.transcribe_audio()
            return
        if self.path not in ("/api/translate", "/api/translate/stream", "/api/voice/refine"):
            self.reply_json(404, {"error": "Endpoint not found."})
            return
        if self.headers.get_content_type() != "application/json":
            self.reply_json(415, {"error": "Invalid request. Refresh the page and try again."})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_REQUEST_BYTES:
                raise TranslationError(413, "The text is empty or too long.")
            body = self.rfile.read(size)
            if len(body) != size:
                raise TranslationError(400, "The request was incomplete. Try again.")
            payload = json.loads(body.decode("utf-8"))
            if not isinstance(payload, dict):
                raise TranslationError(400, "Invalid request. Refresh the page and try again.")
            if self.path == "/api/voice/refine":
                record_id = payload.get("recordingId")
                if record_id is not None:
                    record_id = recording_id(record_id)
                    if get_recording(record_id) is None:
                        raise LibraryError(404, "The recorded transcript was not found.")
                if self.headers.get("Accept") == "application/x-ndjson":
                    self.reply_refinement(refinement_payload(payload.get("text"), stream=True), record_id)
                    return
                self.server.begin_refinement()
                try:
                    output = refine_prompt(payload.get("text"))
                finally:
                    self.server.end_refinement()
                if record_id:
                    save_refinement(record_id, output["prompt"])
            else:
                wants_stream = (
                    self.path == "/api/translate/stream"
                    or "application/x-ndjson" in (self.headers.get("Accept") or "")
                    or payload.get("stream") is True
                )
                if wants_stream:
                    req_payload = translation_payload(
                        payload.get("text"), payload.get("source"), payload.get("target"), stream=True,
                    )
                    self.reply_translation(req_payload)
                    return
                output = translate_with_metrics(payload.get("text"), payload.get("source"), payload.get("target"))
        except (TranslationError, LibraryError) as error:
            self.reply_json(error.status, {"error": str(error)})
        except (ValueError, RecursionError):
            self.reply_json(400, {"error": "Invalid request. Refresh the page and try again."})
        except socket.timeout:
            self.reply_json(408, {"error": "The request timed out. Try again."})
        else:
            self.reply_json(200, output)

    def warmup_translation(self):
        text_bytes = 0
        intent = "idle"
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size < 0 or size > 4096:
                self.reply_json(400, {"error": "Invalid warmup request."})
                return
            if size > 0:
                if self.headers.get_content_type() != "application/json":
                    self.reply_json(415, {"error": "Invalid warmup request."})
                    return
                body = self.rfile.read(size)
                if len(body) != size:
                    self.reply_json(400, {"error": "Invalid warmup request."})
                    return
                data = json.loads(body.decode("utf-8"))
                if not isinstance(data, dict):
                    self.reply_json(400, {"error": "Invalid warmup request."})
                    return
                raw_bytes = data.get("textBytes", 0)
                if isinstance(raw_bytes, bool) or not isinstance(raw_bytes, int) or raw_bytes < 0:
                    self.reply_json(400, {"error": "Invalid warmup request."})
                    return
                raw_intent = data.get("intent", "idle")
                if raw_intent not in ("idle", "input"):
                    self.reply_json(400, {"error": "Invalid warmup request."})
                    return
                text_bytes = raw_bytes
                intent = raw_intent
        except (ValueError, UnicodeError):
            self.reply_json(400, {"error": "Invalid warmup request."})
            return
        except socket.timeout:
            self.reply_json(408, {"error": "The request timed out. Try again."})
            return

        status = warm_translator_async(
            text_bytes=text_bytes,
            allow_evict=(intent == "input"),
            can_run=self.server.can_prewarm_translator,
        )
        self.reply_json(202, status)

    def reply_translation(self, payload):
        connected = True

        def send_event(event):
            nonlocal connected
            if connected:
                try:
                    self.wfile.write(json.dumps(event, ensure_ascii=False).encode("utf-8") + b"\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, socket.timeout):
                    connected = False

        events = stream_translation(payload)
        self.close_connection = True
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            try:
                for event in events:
                    send_event(event)
                    if not connected:
                        break
            except TranslationError as error:
                send_event({"error": str(error)})
        except (BrokenPipeError, ConnectionResetError, socket.timeout):
            pass
        finally:
            events.close()

    def reply_refinement(self, payload, record_id):
        connected = True

        def send_event(event):
            nonlocal connected
            if connected:
                try:
                    self.wfile.write(json.dumps(event, ensure_ascii=False).encode("utf-8") + b"\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, socket.timeout):
                    connected = False

        events = stream_refinement(payload)
        parts = []
        self.close_connection = True
        self.server.begin_refinement()
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            try:
                for event in events:
                    if record_id:
                        if event.get("delta"):
                            parts.append(event["delta"])
                        if event.get("done"):
                            save_refinement(record_id, event.get("prompt", "".join(parts).strip()))
                    send_event(event)
                    if not connected and not record_id:
                        break
            except (TranslationError, LibraryError) as error:
                send_event({"error": str(error)})
        except (BrokenPipeError, ConnectionResetError, socket.timeout):
            pass
        finally:
            events.close()
            self.server.end_refinement()

    def transcribe_audio(self):
        mime_type = self.headers.get_content_type()
        if mime_type not in INPUT_FORMATS:
            self.reply_json(415, {"error": "Use WebM, MP4, Ogg, or WAV audio."})
            return
        try:
            record_id = recording_id(self.headers.get("X-Recording-ID"))
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_AUDIO_BYTES:
                raise VoiceError(413, "The recording is empty or exceeds the upload limit.")
            audio = self.rfile.read(size)
            if len(audio) != size:
                raise VoiceError(400, "The audio upload was incomplete. Retry transcription.")
            response = get_recording(record_id)
            if response is None:
                response = self.server.voice.transcribe(audio, mime_type, record_id)
                save_transcript(record_id, response["text"], response["duration"])
                response["recordingId"] = record_id
        except (VoiceError, LibraryError) as error:
            self.reply_json(error.status, {"error": str(error)})
        except ValueError:
            self.reply_json(400, {"error": "Invalid audio request."})
        except socket.timeout:
            self.reply_json(408, {"error": "The audio upload timed out. Retry transcription."})
        else:
            self.reply_json(200, response)

    def stream_audio(self, query):
        if self.headers.get("Origin") != f"http://{self.authority}":
            self.reply_json(403, {"error": "Submit requests from the local app."})
            return
        params = parse_qs(query, keep_blank_values=False)
        raw_id = (params.get("recordingId") or [None])[0]
        try:
            record_id = recording_id(raw_id)
        except LibraryError as error:
            self.reply_json(error.status, {"error": str(error)})
            return

        ws = accept_websocket(self)
        if ws is None:
            self.reply_json(400, {"error": "Expected a WebSocket upgrade request."})
            return

        def send_json(payload):
            ws.send_text(json.dumps(payload, ensure_ascii=False))

        # Allow long-lived recording sessions (up to MAX_AUDIO_SECONDS + finalization headroom).
        self.request.settimeout(60)
        send_json({"type": "status", "status": "connecting", "recordingId": record_id})

        session_holder = {"session": None, "error": None}
        session_ready = Event()
        state_lock = Lock()
        buffered_pcm = []
        total_pcm_bytes = 0
        stop_requested = False
        forward_done = Event()

        def forward_events(session):
            try:
                while True:
                    try:
                        event = session.events.get(timeout=0.5)
                    except Empty:
                        if ws.closed:
                            return
                        continue
                    etype = event.get("type")
                    if etype == "ready":
                        send_json({"type": "status", "status": "ready", "loadSeconds": event.get("loadSeconds", 0.0)})
                    elif etype in ("partial", "committed"):
                        send_json({
                            "type": etype,
                            "committed": event.get("committed", ""),
                            "partial": event.get("partial", ""),
                            "text": event.get("text", ""),
                        })
                    elif etype == "final":
                        text = (event.get("text") or "").strip()
                        duration = event.get("duration", 0.0)
                        if not text:
                            send_json({"type": "error", "error": "No speech was recognized."})
                        else:
                            try:
                                save_transcript(record_id, text, duration)
                            except LibraryError as error:
                                send_json({"type": "error", "error": str(error)})
                            else:
                                send_json({
                                    "type": "final",
                                    "recordingId": record_id,
                                    "text": text,
                                    "duration": duration,
                                    "inferenceSeconds": event.get("inferenceSeconds", 0.0),
                                    "loadSeconds": event.get("loadSeconds", 0.0),
                                })
                        return
                    elif etype == "cancelled":
                        return
                    elif etype == "error" or event.get("error"):
                        msg = event.get("error")
                        if not isinstance(msg, str) or not msg:
                            msg = "The local speech engine could not complete its request. Try again."
                        send_json({"type": "error", "error": msg})
                        return
            finally:
                forward_done.set()

        def open_worker_session():
            try:
                session = self.server.voice.open_stream(record_id)
            except VoiceError as error:
                with state_lock:
                    session_holder["error"] = str(error)
                send_json({"type": "error", "error": str(error)})
                forward_done.set()
                session_ready.set()
                return
            with state_lock:
                session_holder["session"] = session
                pending = list(buffered_pcm)
                buffered_pcm.clear()
                already_closed = ws.closed
            if already_closed:
                session.cancel()
                forward_done.set()
                session_ready.set()
                return
            for chunk in pending:
                session.push_pcm(chunk)
            Thread(target=forward_events, args=(session,), daemon=True).start()
            session_ready.set()

        Thread(target=open_worker_session, daemon=True).start()

        try:
            while True:
                if session_ready.is_set() and session_holder["error"]:
                    break

                opcode, payload = ws.read_message()
                if opcode is None:
                    break

                if opcode == OPCODE_BINARY:
                    if stop_requested:
                        continue
                    total_pcm_bytes += len(payload)
                    if total_pcm_bytes > MAX_PCM_BYTES:
                        send_json({"type": "error", "error": "Recordings are limited to five minutes."})
                        break
                    with state_lock:
                        session = session_holder["session"]
                        if session is None and session_holder["error"] is None:
                            buffered_pcm.append(payload)
                    if session is not None:
                        session.push_pcm(payload)
                elif opcode == OPCODE_TEXT:
                    try:
                        control = json.loads(payload.decode("utf-8"))
                    except (ValueError, UnicodeError):
                        continue
                    action = control.get("type") if isinstance(control, dict) else None
                    if action == "stop":
                        stop_requested = True
                        if not session_ready.wait(timeout=120):
                            send_json({"type": "error", "error": "The local speech engine timed out. Try again."})
                            break
                        session = session_holder["session"]
                        if session is not None:
                            session.finish()
                            forward_done.wait(timeout=180)
                        break
                    if action == "cancel":
                        if session_ready.is_set() and session_holder["session"] is not None:
                            session_holder["session"].cancel()
                        break
        except (EOFError, OSError, socket.timeout, WebSocketError):
            pass
        finally:
            ws.close()
            if session_ready.wait(timeout=10):
                session = session_holder["session"]
                if session is not None:
                    if not stop_requested and not forward_done.is_set():
                        session.cancel()
                    session.close()


def main():
    parser = argparse.ArgumentParser(description="Run the local Chinese–English translation app")
    parser.add_argument("--port", type=int, default=PORT, help=f"Local port (default: {PORT})")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Port must be between 1 and 65535.")

    try:
        server = LocalServer((HOST, args.port), Handler)
    except OSError as error:
        if error.errno == errno.EADDRINUSE:
            parser.exit(1, f"Port {args.port} is in use. Try another port, for example --port 18742.\n")
        parser.exit(1, f"Could not start the local server: {error}\n")

    with server:
        print(f"trans-am-system · http://{HOST}:{server.server_port}", flush=True)
        print(f"GN-Drive translation: {MODEL}", flush=True)
        print(f"Veda transcription: {ASR_MODEL_PATH.name}  |  prompt refinement: {EDITOR_MODEL}", flush=True)
        print("Models load on demand. Press Ctrl+C to stop.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    print("\nWeb server stopped.", flush=True)


if __name__ == "__main__":
    main()
