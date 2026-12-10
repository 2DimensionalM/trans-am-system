import argparse
import errno
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket

from translator import MAX_TEXT_BYTES, MODEL, TranslationError, check_model, translate


HOST = "127.0.0.1"
PORT = 18741
DIST = Path(__file__).resolve().parent / "dist"
MAX_REQUEST_BYTES = 64 * 1024
STATIC_FILES = {
    "/": ("index.html", "text/html"),
    "/styles.css": ("styles.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
}


class LocalServer(ThreadingHTTPServer):
    # On a development restart, let requests already accepted finish.
    daemon_threads = False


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

    def reply(self, status, body, content_type):
        try:
            self.send_response(status)
            self.send_header("Content-Type", f"{content_type}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'",
            )
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, socket.timeout):
            pass

    def reply_json(self, status, body):
        self.reply(status, json.dumps(body, ensure_ascii=False).encode("utf-8"), "application/json")

    def do_GET(self):
        if self.headers.get("Host") != self.authority:
            self.reply_json(403, {"error": "请使用终端显示的本地地址。"})
            return
        if self.path == "/api/status":
            status = {"model": MODEL, "maxTextBytes": MAX_TEXT_BYTES, "ready": True}
            try:
                check_model()
            except TranslationError as error:
                status.update(ready=False, error=str(error))
            self.reply_json(200, status)
            return
        if self.path in STATIC_FILES:
            filename, content_type = STATIC_FILES[self.path]
            try:
                body = (DIST / filename).read_bytes()
            except OSError:
                self.reply_json(500, {"error": "网页文件无法读取。请检查移动硬盘。"})
            else:
                self.reply(200, body, content_type)
            return
        self.reply_json(404, {"error": "页面不存在。"})

    def do_POST(self):
        if self.headers.get("Host") != self.authority or self.headers.get("Origin") != f"http://{self.authority}":
            self.reply_json(403, {"error": "请从本地翻译页面提交原文。"})
            return
        if self.path != "/api/translate":
            self.reply_json(404, {"error": "接口不存在。"})
            return
        if self.headers.get_content_type() != "application/json":
            self.reply_json(415, {"error": "请求格式有误，请刷新页面。"})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_REQUEST_BYTES:
                raise TranslationError(413, "原文太长或内容为空。")
            payload = json.loads(self.rfile.read(size).decode("utf-8"))
            if not isinstance(payload, dict):
                raise TranslationError(400, "请求格式有误，请刷新页面。")
            output = translate(payload.get("text"), payload.get("source"), payload.get("target"))
        except TranslationError as error:
            self.reply_json(error.status, {"error": str(error)})
        except (ValueError, RecursionError):
            self.reply_json(400, {"error": "请求格式有误，请刷新页面。"})
        except socket.timeout:
            self.reply_json(408, {"error": "提交原文超时，请重试。"})
        else:
            self.reply_json(200, {"translation": output})


def main():
    parser = argparse.ArgumentParser(description="在本机运行中英翻译网页")
    parser.add_argument("--port", type=int, default=PORT, help=f"本机端口，默认 {PORT}")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("端口必须在 1 至 65535 之间。")

    try:
        server = LocalServer((HOST, args.port), Handler)
    except OSError as error:
        if error.errno == errno.EADDRINUSE:
            parser.exit(1, f"端口 {args.port} 已被占用。可以用 --port 18742 另选端口。\n")
        parser.exit(1, f"无法启动本地服务：{error}\n")

    with server:
        print(f"trans-am-system · http://{HOST}:{server.server_port}", flush=True)
        print(f"模型：{MODEL}  |  按 Ctrl+C 停止", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    print("\n网页服务已停止。", flush=True)


if __name__ == "__main__":
    main()
