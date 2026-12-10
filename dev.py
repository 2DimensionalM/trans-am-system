import signal
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
BACKEND_FILES = (ROOT / "server.py", ROOT / "translator.py")


def read_backend():
    return tuple(path.read_bytes() for path in BACKEND_FILES)


def start_server():
    return subprocess.Popen(
        [sys.executable, "-B", str(ROOT / "server.py"), *sys.argv[1:]],
        cwd=ROOT,
        start_new_session=True,
    )


def stop_server(server):
    if server.poll() is None:
        server.send_signal(signal.SIGINT)
    server.wait()


def main():
    if "-h" in sys.argv[1:] or "--help" in sys.argv[1:]:
        subprocess.run([sys.executable, "-B", str(ROOT / "server.py"), "--help"], check=True)
        return

    last_seen = read_backend()
    server = start_server()
    reported_exit = False
    print("开发模式 · 网页改动后刷新浏览器，Python 改动后自动重载。", flush=True)
    try:
        while True:
            time.sleep(0.6)
            if server.poll() is not None and not reported_exit:
                print("网页服务已退出。修改 Python 文件后自动重试，或按 Ctrl+C 退出。", flush=True)
                reported_exit = True
            try:
                current = read_backend()
            except FileNotFoundError:
                # Some editors replace the file when saving.
                continue
            if current == last_seen:
                continue
            last_seen = current
            try:
                for path, source in zip(BACKEND_FILES, current):
                    compile(source, str(path), "exec")
            except SyntaxError as error:
                print(f"{Path(error.filename).name}:{error.lineno} · {error.msg}。修正保存后重试。", flush=True)
                continue

            print("检测到 Python 改动，正在重载网页服务。", flush=True)
            stop_server(server)
            server = start_server()
            reported_exit = False
    except KeyboardInterrupt:
        pass
    finally:
        stop_server(server)


if __name__ == "__main__":
    main()
