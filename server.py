import argparse
import errno
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import socket
from prompt_library import LibraryError, get_recording, recording_id, save_refinement, save_transcript
from translator import MAX_TEXT_BYTES, MODEL, TranslationError, check_model, translate
from voice import MODEL as ASR_MODEL_PATH
from voice import (
    EDITOR_MODEL, INPUT_FORMATS, MAX_AUDIO_BYTES, MAX_AUDIO_SECONDS, VoiceEngine, VoiceError,
    refine_prompt, refinement_payload, stream_refinement, voice_status,
)


HOST = "127.0.0.1"
PORT = 18741
DIST = Path(__file__).resolve().parent / "dist"
MAX_REQUEST_BYTES = 64 * 1024
STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/veda.js": ("veda.js", "text/javascript; charset=utf-8"),
    "/orbit.js": ("orbit.js", "text/javascript; charset=utf-8"),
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
        super().__init__(address, handler)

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

    def reply(self, status, body, content_type, extra_headers=()):
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            for name, value in extra_headers:
                self.send_header(name, value)
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'",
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
        if self.path == "/api/status":
            status = {"model": MODEL, "maxTextBytes": MAX_TEXT_BYTES, "ready": True}
            try:
                check_model()
            except TranslationError as error:
                status.update(ready=False, error=str(error))
            self.reply_json(200, status)
            return
        if self.path == "/api/voice/status":
            error = voice_status()
            self.reply_json(200, {"ready": error is None, "error": error, "maxSeconds": MAX_AUDIO_SECONDS})
            return
        if self.path in STATIC_FILES:
            filename, content_type = STATIC_FILES[self.path]
            try:
                body = (DIST / filename).read_bytes()
            except OSError:
                self.reply_json(500, {"error": "The page file could not be read. Check the project directory."})
            else:
                if content_type in ("video/mp4", "audio/mp4"):
                    self.reply_media(body, content_type)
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
        if self.path not in ("/api/translate", "/api/voice/refine"):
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
                output = refine_prompt(payload.get("text"))
                if record_id:
                    save_refinement(record_id, output["prompt"])
            else:
                output = {"translation": translate(payload.get("text"), payload.get("source"), payload.get("target"))}
        except (TranslationError, LibraryError) as error:
            self.reply_json(error.status, {"error": str(error)})
        except (ValueError, RecursionError):
            self.reply_json(400, {"error": "Invalid request. Refresh the page and try again."})
        except socket.timeout:
            self.reply_json(408, {"error": "The request timed out. Try again."})
        else:
            self.reply_json(200, output)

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
                            save_refinement(record_id, "".join(parts).strip())
                    send_event(event)
                    if not connected and not record_id:
                        break
            except (TranslationError, LibraryError) as error:
                send_event({"error": str(error)})
        except (BrokenPipeError, ConnectionResetError, socket.timeout):
            pass
        finally:
            events.close()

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
