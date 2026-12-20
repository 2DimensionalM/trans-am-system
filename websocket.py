"""Minimal stdlib RFC 6455 WebSocket helper for local loopback streaming."""

import base64
import hashlib
import socket
import struct
from threading import Lock


WEBSOCKET_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
OPCODE_CONTINUATION = 0x0
OPCODE_TEXT = 0x1
OPCODE_BINARY = 0x2
OPCODE_CLOSE = 0x8
OPCODE_PING = 0x9
OPCODE_PONG = 0xA
MAX_FRAME_BYTES = 1024 * 1024  # 1 MiB per frame (PCM chunks are ~6.4 KiB)


class WebSocketError(Exception):
    pass


class WebSocketConnection:
    def __init__(self, sock, rfile=None):
        self.sock = sock
        self.rfile = rfile
        self.write_lock = Lock()
        self.closed = False

    def _recv_exact(self, length):
        if length == 0:
            return b""
        if self.rfile is not None:
            data = self.rfile.read(length)
            if len(data) != length:
                raise EOFError("WebSocket closed")
            return data
        chunks = []
        remaining = length
        while remaining > 0:
            chunk = self.sock.recv(remaining)
            if not chunk:
                raise EOFError("WebSocket closed")
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def read_message(self):
        """Read next complete text/binary message. Returns (opcode, payload) or (None, None) on close."""
        fragments = []
        message_opcode = None
        total_size = 0
        while True:
            header = self._recv_exact(2)
            first, second = header[0], header[1]
            fin = bool(first & 0x80)
            opcode = first & 0x0F
            masked = bool(second & 0x80)
            length = second & 0x7F

            if not masked:
                raise WebSocketError("Client WebSocket frames must be masked.")
            if length == 126:
                length = struct.unpack("!H", self._recv_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._recv_exact(8))[0]
            if length > MAX_FRAME_BYTES:
                raise WebSocketError("WebSocket frame too large.")

            mask_key = self._recv_exact(4)
            payload = bytearray(self._recv_exact(length))
            if length:
                for idx in range(length):
                    payload[idx] ^= mask_key[idx & 3]
            data = bytes(payload)

            if opcode == OPCODE_CLOSE:
                self.close()
                return None, None
            if opcode == OPCODE_PING:
                self._send_frame(OPCODE_PONG, data)
                continue
            if opcode == OPCODE_PONG:
                continue

            if opcode in (OPCODE_TEXT, OPCODE_BINARY):
                if message_opcode is not None:
                    raise WebSocketError("Unexpected non-continuation frame.")
                message_opcode = opcode
            elif opcode == OPCODE_CONTINUATION:
                if message_opcode is None:
                    raise WebSocketError("Unexpected continuation frame.")
            else:
                raise WebSocketError(f"Unsupported WebSocket opcode {opcode}.")

            total_size += len(data)
            if total_size > MAX_FRAME_BYTES:
                raise WebSocketError("WebSocket message too large.")
            fragments.append(data)
            if fin:
                return message_opcode, b"".join(fragments)

    def _send_frame(self, opcode, payload=b""):
        if self.closed:
            return False
        length = len(payload)
        header = bytearray([0x80 | opcode])
        if length < 126:
            header.append(length)
        elif length < 65536:
            header.append(126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(127)
            header.extend(struct.pack("!Q", length))
        frame = bytes(header) + payload
        with self.write_lock:
            if self.closed:
                return False
            try:
                self.sock.sendall(frame)
                return True
            except (OSError, socket.timeout):
                self.closed = True
                return False

    def send_text(self, text):
        return self._send_frame(OPCODE_TEXT, text.encode("utf-8"))

    def send_binary(self, data):
        return self._send_frame(OPCODE_BINARY, data)

    def close(self, code=1000):
        if self.closed:
            return
        try:
            self._send_frame(OPCODE_CLOSE, struct.pack("!H", code))
        finally:
            self.closed = True


def accept_websocket(handler):
    """Validate and complete a server-side RFC 6455 WebSocket upgrade on a BaseHTTPRequestHandler."""
    upgrade = (handler.headers.get("Upgrade") or "").lower()
    connection = (handler.headers.get("Connection") or "").lower()
    key = (handler.headers.get("Sec-WebSocket-Key") or "").strip()
    version = (handler.headers.get("Sec-WebSocket-Version") or "").strip()
    if upgrade != "websocket" or "upgrade" not in connection or not key or version != "13":
        return None
    accept = base64.b64encode(hashlib.sha1((key + WEBSOCKET_GUID).encode("ascii")).digest()).decode("ascii")
    response = (
        "HTTP/1.1 101 Switching Protocols\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Accept: {accept}\r\n"
        "Cache-Control: no-store\r\n"
        "\r\n"
    ).encode("ascii")
    handler.wfile.write(response)
    handler.wfile.flush()
    handler.close_connection = True
    return WebSocketConnection(handler.connection, handler.rfile)
