import array
import base64
import hashlib
import http.client
import json
import math
from pathlib import Path
from queue import Queue
import shutil
import socket
import sqlite3
import struct
import subprocess
import tempfile
from threading import Event, Thread
import unittest
from contextlib import closing
from unittest.mock import patch
import uuid

import prompt_library
from server import Handler, LocalServer
import translator
import voice
from websocket import OPCODE_BINARY, OPCODE_TEXT, WEBSOCKET_GUID


def make_sine_pcm16(seconds, amplitude=0.25, freq=440.0, sample_rate=16000):
    n = int(seconds * sample_rate)
    samples = array.array(
        "h",
        (int(max(-1.0, min(1.0, amplitude * math.sin(2.0 * math.pi * freq * i / sample_rate))) * 32767) for i in range(n)),
    )
    return samples.tobytes()


def make_silence_pcm16(seconds, sample_rate=16000):
    return b"\x00\x00" * int(seconds * sample_rate)


def build_masked_ws_frame(opcode, payload):
    mask = b"\x12\x34\x56\x78"
    length = len(payload)
    header = bytearray([0x80 | opcode])
    if length < 126:
        header.append(0x80 | length)
    elif length < 65536:
        header.append(0x80 | 126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(0x80 | 127)
        header.extend(struct.pack("!Q", length))
    masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
    return bytes(header) + mask + masked


def read_server_ws_frame(sock, pending=None):
    if pending is None:
        pending = bytearray()

    def recv_exact(n):
        while len(pending) < n:
            chunk = sock.recv(max(4096, n - len(pending)))
            if not chunk:
                raise EOFError("closed")
            pending.extend(chunk)
        out = bytes(pending[:n])
        del pending[:n]
        return out

    hdr = recv_exact(2)
    opcode = hdr[0] & 0x0F
    length = hdr[1] & 0x7F
    if length == 126:
        length = struct.unpack("!H", recv_exact(2))[0]
    elif length == 127:
        length = struct.unpack("!Q", recv_exact(8))[0]
    payload = recv_exact(length)
    return opcode, payload


class FakeStreamSession:
    def __init__(self, recording_id):
        self.recording_id = recording_id
        self.events = Queue()
        self.received_bytes = 0
        self.finished = False
        self.cancelled = False
        self.closed = False
        self.closed_event = Event()
        self.events.put({"type": "ready", "loadSeconds": 0.0})

    def push_pcm(self, pcm_bytes):
        self.received_bytes += len(pcm_bytes)
        if self.received_bytes >= 6400:
            self.events.put({
                "type": "partial",
                "committed": "",
                "partial": "请把端口改成 8101",
                "text": "请把端口改成 8101",
            })

    def finish(self):
        self.finished = True
        self.events.put({
            "type": "final",
            "text": "请把端口改成 8101。Keep the API timeout unchanged.",
            "duration": round(self.received_bytes / (16000 * 2), 2),
            "inferenceSeconds": 0.35,
            "loadSeconds": 0.0,
        })

    def cancel(self):
        self.cancelled = True
        self.events.put({"type": "cancelled"})

    def close(self):
        self.closed = True
        self.closed_event.set()


class StreamingSegmentationTest(unittest.TestCase):
    def test_bilingual_segment_joining_and_overlap_dedup(self):
        self.assertEqual(
            voice.join_transcript_segments("请把端口改成 8101。", "不要改数据库。"),
            "请把端口改成 8101。不要改数据库。",
        )
        self.assertEqual(
            voice.join_transcript_segments("Replace MediaRecorder", "with AudioWorklet."),
            "Replace MediaRecorder with AudioWorklet.",
        )
        self.assertEqual(
            voice.join_transcript_segments("Keep timeout unchanged.", "Do not touch DB."),
            "Keep timeout unchanged. Do not touch DB.",
        )
        self.assertEqual(
            voice.join_transcript_segments("把采集到的 16kHz 单声道 PCM。", "CM数据流式送入", check_overlap=True),
            "把采集到的 16kHz 单声道 PCM数据流式送入",
        )
        self.assertEqual(
            voice.join_transcript_segments("优化语音输入延迟。", "延迟，避免重载", check_overlap=True),
            "优化语音输入延迟，避免重载",
        )

    def test_find_silence_cut_detects_interior_pause_and_ignores_quiet_speech(self):
        # 2.4s speech + 0.4s silence + 1.0s speech -> should cut inside the interior pause!
        pcm = (
            make_sine_pcm16(2.4, amplitude=0.25)
            + make_silence_pcm16(0.4)
            + make_sine_pcm16(1.0, amplitude=0.25)
        )
        samples = voice._pcm16_to_float(pcm)
        cut = voice.find_silence_cut(samples, min_seg_sec=2.0, min_pause_sec=0.32)
        self.assertIsNotNone(cut)
        self.assertGreaterEqual(cut, int(2.48 * 16000))
        self.assertLessEqual(cut, int(2.82 * 16000))

        # Quiet speech (RMS ~ 0.015) between louder speech must NOT be misclassified as silence.
        continuous = (
            make_sine_pcm16(2.4, amplitude=0.25)
            + make_sine_pcm16(0.5, amplitude=0.022)
            + make_sine_pcm16(1.0, amplitude=0.25)
        )
        quiet_samples = voice._pcm16_to_float(continuous)
        self.assertIsNone(voice.find_silence_cut(quiet_samples, min_seg_sec=2.0, min_pause_sec=0.32))

    def test_streaming_transcriber_commits_on_pause_and_reuses_ready_partial_on_stop(self):
        st = voice.StreamingTranscriber()
        calls = []

        def fake_transcribe(clip, cancel_check):
            calls.append((round(len(clip) / 16000, 2), cancel_check is not None))
            if cancel_check is not None:
                return "Keep the API timeout"
            if len(calls) == 1:
                return "请把端口改成 8101。"
            return "Keep the API timeout unchanged."

        # Push 2.4s speech + 0.4s pause -> triggers pause commit
        st.append_pcm(make_sine_pcm16(2.4) + make_silence_pcm16(0.4))
        ev = st.step(fake_transcribe, cancel_check=lambda: False)
        self.assertEqual(ev["type"], "committed")
        self.assertEqual(ev["committed"], "请把端口改成 8101。")

        # Push 1.4s speech -> triggers partial
        st.append_pcm(make_sine_pcm16(1.4))
        ev2 = st.step(fake_transcribe, cancel_check=lambda: False)
        self.assertEqual(ev2["type"], "partial")
        self.assertEqual(ev2["text"], "请把端口改成 8101。Keep the API timeout")

        # Push 0.1s silence and finish -> reuses ready partial with zero extra inference!
        call_count_before_finish = len(calls)
        st.append_pcm(make_silence_pcm16(0.1))
        final = st.finish(fake_transcribe)
        self.assertEqual(final["type"], "final")
        self.assertEqual(final["text"], "请把端口改成 8101。Keep the API timeout")
        self.assertEqual(len(calls), call_count_before_finish)


class OllamaContextAndCacheTest(unittest.TestCase):
    def setUp(self):
        translator.clear_model_cache()

    def tearDown(self):
        translator.clear_model_cache()

    def test_refinement_payload_aligns_num_ctx_to_4096_and_escalates_only_for_large_input(self):
        with patch("voice.check_model") as mock_check:
            short_payload = voice.refinement_payload("请把端口改成 8101。", stream=True)
            self.assertEqual(short_payload["options"]["num_ctx"], 4096)
            self.assertEqual(short_payload["options"]["num_predict"], voice.EDITOR_DEFAULT_NUM_PREDICT)
            self.assertEqual(short_payload["options"]["temperature"], 0)
            self.assertEqual(short_payload["keep_alive"], "10m")
            self.assertFalse(short_payload["think"])
            self.assertEqual(short_payload["messages"][:-1], list(voice.EDITOR_PREFIX_MESSAGES))
            self.assertEqual(short_payload["messages"][-1]["role"], "user")
            self.assertIn("<transcript>\n请把端口改成 8101。\n</transcript>", short_payload["messages"][-1]["content"])

            two_min_text = "这是一段两分钟口述。" * 160  # 1600 chars <= 2400 threshold -> stays 4096!
            two_min_payload = voice.refinement_payload(two_min_text, stream=True)
            self.assertEqual(two_min_payload["options"]["num_ctx"], 4096)

            long_text = "这是一段很长的口述内容。" * 250  # 3000 chars > 2400 threshold
            long_payload = voice.refinement_payload(long_text, stream=True)
            self.assertEqual(long_payload["options"]["num_ctx"], 8192)
            self.assertEqual(long_payload["options"]["num_predict"], voice.EDITOR_LARGE_NUM_PREDICT)
            self.assertEqual(mock_check.call_count, 3)

    def test_normalize_asr_homophones_and_context_gating(self):
        dev_sample = "检查 Read Me 到 MD，让 A 镇帮忙看下，然后卡面的 push，顺便测试千问三八B。"
        self.assertEqual(
            voice.normalize_asr_homophones(dev_sample),
            "检查 README.md，让 agent帮忙看下，然后commit push，顺便测试Qwen3 8B。",
        )
        # Negative control: non-dev context must leave "A 镇" intact.
        travel_sample = "我周末打算开车去 A 镇逛逛，顺便拍点风景照。"
        self.assertEqual(voice.normalize_asr_homophones(travel_sample), travel_sample)

    def test_sanitize_asr_output_strips_hotword_echo_and_keeps_real_speech(self):
        self.assertIn("Orca", voice.ASR_HOTWORDS)
        echo = ", ".join(voice.ASR_HOTWORDS)
        self.assertEqual(voice.sanitize_asr_output(echo), "")
        self.assertEqual(voice.sanitize_asr_output(echo + "。"), "")
        through_orca = voice.ASR_HOTWORDS.index("Orca") + 1
        self.assertEqual(voice.sanitize_asr_output(", ".join(voice.ASR_HOTWORDS[:through_orca])), "")
        real = "现在测试 Orca 和 Ollama 的识别。"
        self.assertEqual(voice.sanitize_asr_output(real), real)

    def test_warm_editor_async_prewarms_prefix_and_respects_asr_lock(self):
        voice._EDITOR_WARMED_UNTIL = 0.0
        voice._EDITOR_WARMING = False
        calls = []
        done = Event()

        def fake_ollama(path, payload=None, timeout=4):
            calls.append((path, payload))
            if path == "/api/chat":
                done.set()
            return {"models": []}

        with patch("voice.check_model"), patch("voice.ollama_request", side_effect=fake_ollama):
            # When can_run returns False (active ASR), should NOT hit /api/chat.
            voice.warm_editor_async(can_run=lambda: False)
            done.wait(timeout=0.15)
            self.assertEqual(calls, [])

            # When idle, should preload at num_ctx=4096 with static EDITOR_PREFIX_MESSAGES.
            voice.warm_editor_async(can_run=lambda: True)
            self.assertTrue(done.wait(timeout=2.0))
            chat_calls = [payload for path, payload in calls if path == "/api/chat"]
            self.assertEqual(len(chat_calls), 1)
            self.assertEqual(chat_calls[0]["options"]["num_ctx"], 4096)
            self.assertEqual(chat_calls[0]["options"]["num_predict"], 1)
            self.assertEqual(chat_calls[0]["messages"], list(voice.EDITOR_PREFIX_MESSAGES))

    def test_check_model_caches_tags_until_forced_or_cleared(self):
        tags = {"models": [{"name": "qwen3:8b"}]}
        with patch("translator.ollama_request", return_value=tags) as req:
            translator.check_model("qwen3:8b")
            translator.check_model("qwen3:8b")
            self.assertEqual(req.call_count, 1)

            translator.check_model("qwen3:8b", force=True)
            self.assertEqual(req.call_count, 2)

            translator.clear_model_cache("qwen3:8b")
            translator.check_model("qwen3:8b")
            self.assertEqual(req.call_count, 3)


class StreamingServerIntegrationTest(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.database = Path(directory) / ".data" / "prompts.sqlite3"
        self.enterContext(patch.object(prompt_library, "DATABASE", self.database))

        self.server = LocalServer(("127.0.0.1", 0), Handler)
        self.worker = Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02})
        self.worker.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.worker.join)
        self.addCleanup(self.server.shutdown)
        self.port = self.server.server_port

    def test_static_worklet_csp_and_warmup_endpoint(self):
        with closing(http.client.HTTPConnection("127.0.0.1", self.port, timeout=4)) as conn:
            conn.request("GET", "/voice-worklet.js")
            resp = conn.getresponse()
            body = resp.read()
            self.assertEqual(resp.status, 200)
            self.assertIn("veda-pcm-processor", body.decode("utf-8"))
            csp = resp.getheader("Content-Security-Policy", "")
            self.assertIn(f"ws://127.0.0.1:{self.port}", csp)

            with patch.object(self.server.voice, "warmup_async", return_value=True) as warmup:
                conn.request("POST", "/api/voice/warmup", b"", {"Origin": f"http://127.0.0.1:{self.port}"})
                resp2 = conn.getresponse()
                data = json.loads(resp2.read())
                self.assertEqual(resp2.status, 202)
                self.assertTrue(data["warming"])
                warmup.assert_called_once()

    def test_websocket_stream_end_to_end_and_archive(self):
        key = str(uuid.uuid4())
        fake_session = FakeStreamSession(key)

        with patch.object(self.server.voice, "open_stream", return_value=fake_session) as open_stream:
            ws_key = base64.b64encode(b"0123456789abcdef").decode("ascii")
            expected_accept = base64.b64encode(
                hashlib.sha1((ws_key + WEBSOCKET_GUID).encode("ascii")).digest()
            ).decode("ascii")

            with closing(socket.create_connection(("127.0.0.1", self.port), timeout=4)) as sock:
                req = (
                    f"GET /api/voice/stream?recordingId={key} HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{self.port}\r\n"
                    f"Origin: http://127.0.0.1:{self.port}\r\n"
                    "Upgrade: websocket\r\n"
                    "Connection: Upgrade\r\n"
                    f"Sec-WebSocket-Key: {ws_key}\r\n"
                    "Sec-WebSocket-Version: 13\r\n\r\n"
                ).encode("ascii")
                sock.sendall(req)

                header_buf = b""
                while b"\r\n\r\n" not in header_buf:
                    header_buf += sock.recv(1024)
                raw_header, leftover = header_buf.split(b"\r\n\r\n", 1)
                header_text = raw_header.decode("ascii")
                self.assertIn("101 Switching Protocols", header_text)
                self.assertIn(f"Sec-WebSocket-Accept: {expected_accept}", header_text)

                # Send binary PCM chunk + stop control message
                pcm = make_sine_pcm16(0.25)
                sock.sendall(build_masked_ws_frame(OPCODE_BINARY, pcm))
                sock.sendall(build_masked_ws_frame(OPCODE_TEXT, json.dumps({"type": "stop"}).encode("utf-8")))

                pending = bytearray(leftover)
                events = []
                while True:
                    opcode, payload = read_server_ws_frame(sock, pending)
                    if opcode == OPCODE_TEXT:
                        msg = json.loads(payload.decode("utf-8"))
                        events.append(msg)
                        if msg.get("type") == "final":
                            break

            open_stream.assert_called_once_with(key)
            self.assertTrue(fake_session.finished)
            self.assertTrue(fake_session.closed_event.wait(timeout=2))
            self.assertTrue(fake_session.closed)
            types = [e["type"] for e in events]
            self.assertIn("partial", types)
            self.assertEqual(events[-1]["type"], "final")
            self.assertEqual(events[-1]["recordingId"], key)
            self.assertEqual(events[-1]["text"], "请把端口改成 8101。Keep the API timeout unchanged.")

        with closing(sqlite3.connect(self.database)) as db:
            rows = db.execute("SELECT id, raw_transcript, body, refined_at FROM prompts").fetchall()
        self.assertEqual(
            rows,
            [(key, "请把端口改成 8101。Keep the API timeout unchanged.", "请把端口改成 8101。Keep the API timeout unchanged.", None)],
        )

    def test_websocket_rejects_bad_origin(self):
        key = str(uuid.uuid4())
        with closing(http.client.HTTPConnection("127.0.0.1", self.port, timeout=4)) as conn:
            conn.request(
                "GET",
                f"/api/voice/stream?recordingId={key}",
                headers={
                    "Origin": "http://evil.example",
                    "Upgrade": "websocket",
                    "Connection": "Upgrade",
                    "Sec-WebSocket-Key": base64.b64encode(b"0123456789abcdef").decode("ascii"),
                    "Sec-WebSocket-Version": "13",
                },
            )
            resp = conn.getresponse()
            self.assertEqual(resp.status, 403)


class VedaFrontendRegressionTest(unittest.TestCase):
    VEDA_JS = Path(__file__).resolve().parent.parent / "dist" / "veda.js"

    def test_no_direct_audiocontext_prototype_getter_invocation(self):
        source = self.VEDA_JS.read_text(encoding="utf-8")
        self.assertNotIn("AudioContext.prototype.audioWorklet", source)

    def _run_veda_harness(self, scenario):
        node = shutil.which("node")
        if not node:
            self.skipTest("node is required to execute dist/veda.js harness")
        harness = r"""
const fs = require("fs");
const vm = require("vm");

const scenario = JSON.parse(process.argv[1]);
const vedaSource = fs.readFileSync(process.argv[2], "utf8");

function makeElement(id) {
  const listeners = new Map();
  const attrs = new Map();
  const el = {
    id,
    hidden: false,
    disabled: false,
    readOnly: false,
    value: "",
    textContent: "",
    dataset: {},
    clientWidth: 0,
    clientHeight: 0,
    width: 0,
    height: 0,
    scrollHeight: 0,
    scrollTop: 0,
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    setAttribute(k, v) { attrs.set(k, String(v)); },
    removeAttribute(k) { attrs.delete(k); },
    getAttribute(k) { return attrs.get(k) ?? null; },
    focus() {},
    select() {},
    click() {
      if (this.disabled) return;
      for (const fn of listeners.get("click") || []) fn({ target: this });
    },
    querySelectorAll() { return []; },
    getContext() { return null; },
  };
  return el;
}

const elements = new Map();
const getEl = (sel) => {
  const id = sel.startsWith("#") ? sel.slice(1) : sel;
  if (!elements.has(id)) elements.set(id, makeElement(id));
  return elements.get(id);
};

class BaseAudioContext {}
Object.defineProperty(BaseAudioContext.prototype, "audioWorklet", {
  configurable: true,
  enumerable: true,
  get() {
    if (!(this instanceof BaseAudioContext)) {
      throw new TypeError("Illegal invocation");
    }
    return { addModule: async () => {} };
  },
});
class AudioContext extends BaseAudioContext {}

const fetchCalls = [];
const copied = [];
const sandbox = {
  console,
  setTimeout,
  clearTimeout,
  AbortController,
  TextDecoder,
  Event: class Event { constructor(type) { this.type = type; } },
  DOMException: class DOMException extends Error {
    constructor(msg, name) { super(msg); this.name = name; }
  },
  ResizeObserver: class ResizeObserver { observe() {} },
  WebSocket: class WebSocket {},
  AudioContext,
  BaseAudioContext,
  AudioWorkletNode: class AudioWorkletNode {},
  MediaRecorder: scenario.hasMediaRecorder === false ? undefined : class MediaRecorder {},
  isSecureContext: scenario.isSecureContext !== false,
  location: { hash: "#veda", protocol: "http:", host: "127.0.0.1:18741" },
  navigator: {
    mediaDevices: scenario.hasMediaDevices === false ? undefined : {
      getUserMedia: async () => {
        if (scenario.gumError) {
          const e = new Error(scenario.gumError);
          e.name = scenario.gumError;
          throw e;
        }
        throw new Error("unexpected getUserMedia");
      },
    },
    clipboard: { writeText: async (text) => { copied.push(text); } },
  },
  document: {
    querySelector: (sel) => getEl(sel),
    dispatchEvent() {},
  },
  addEventListener() {},
  fetch: async (url, opts) => {
    fetchCalls.push({ url, method: opts?.method || "GET" });
    if (url === "/api/voice/refine") {
      return new Response(scenario.refinementEvents.map(event => JSON.stringify(event) + "\n").join(""));
    }
    if (url === "/api/voice/status") {
      return {
        ok: true,
        json: async () => ({
          ready: true,
          error: null,
          maxSeconds: 300,
          streaming: true,
          warm: false,
        }),
      };
    }
    return { ok: true, json: async () => ({}) };
  },
  devicePixelRatio: 1,
  performance: { now: () => 0 },
  crypto: { randomUUID: () => "11111111-1111-4111-8111-111111111111" },
};
sandbox.window = sandbox;

vm.runInNewContext(vedaSource, sandbox, { filename: "veda.js" });

(async () => {
  await new Promise(r => setTimeout(r, 30));
  const initial = {
    state: getEl("#veda-panel").dataset.state,
    stateText: getEl("#voice-state").textContent,
    message: getEl("#voice-feedback").textContent,
    messageError: getEl("#voice-feedback").dataset.error,
    recordDisabled: getEl("#voice-record").disabled,
    monitorDisabled: getEl("#voice-monitor").disabled,
    fetchCalls: [...fetchCalls],
  };

  let afterClick = null;
  if (scenario.clickRecord) {
    getEl("#voice-record").click();
    await new Promise(r => setTimeout(r, 30));
    afterClick = {
      state: getEl("#veda-panel").dataset.state,
      stateText: getEl("#voice-state").textContent,
      message: getEl("#voice-feedback").textContent,
      messageError: getEl("#voice-feedback").dataset.error,
      recordDisabled: getEl("#voice-record").disabled,
      monitorDisabled: getEl("#voice-monitor").disabled,
    };
  }
  let refined = null;
  if (scenario.refinementEvents) {
    getEl("#voice-transcript").value = scenario.raw;
    getEl("#show-transcript").click();
    getEl("#voice-refine").click();
    await new Promise(r => setTimeout(r, 30));
    getEl("#voice-copy").click();
    getEl("#show-transcript").click();
    getEl("#voice-copy").click();
    refined = {
      prompt: getEl("#voice-prompt").value,
      completed: getEl("#veda-panel").dataset.complete,
      copied,
    };
  }
  process.stdout.write(JSON.stringify({ initial, afterClick, refined }));
})();
"""
        proc = subprocess.run(
            [node, "-e", harness, json.dumps(scenario), str(self.VEDA_JS)],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        return json.loads(proc.stdout)

    def test_veda_initializes_ready_with_strict_webidl_audioworklet_getter(self):
        result = self._run_veda_harness({"clickRecord": True, "gumError": "NotAllowedError"})
        initial = result["initial"]
        self.assertEqual(initial["state"], "ready")
        self.assertEqual(initial["stateText"], "Ready")
        self.assertFalse(initial["recordDisabled"])
        self.assertFalse(initial["monitorDisabled"])
        self.assertIn("/api/voice/warmup", [call["url"] for call in initial["fetchCalls"]])

        after_click = result["afterClick"]
        self.assertEqual(after_click["state"], "ready")
        self.assertFalse(after_click["recordDisabled"])
        self.assertEqual(after_click["messageError"], "true")
        self.assertIn("Microphone access was denied", after_click["message"])
        self.assertIn("Chrome or Safari", after_click["message"])

    def test_veda_reports_specific_capture_unavailable_reasons(self):
        missing_devices = self._run_veda_harness({"hasMediaDevices": False})["initial"]
        self.assertEqual(missing_devices["state"], "unavailable")
        self.assertEqual(missing_devices["stateText"], "Recording unavailable")
        self.assertIn("mediaDevices.getUserMedia", missing_devices["message"])

        insecure = self._run_veda_harness({"hasMediaDevices": False, "isSecureContext": False})["initial"]
        self.assertEqual(insecure["state"], "unavailable")
        self.assertIn("secure context", insecure["message"])

    def test_veda_copy_button_distinguishes_prompt_and_raw_transcript(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node is required to execute dist/veda.js harness")
        source = self.VEDA_JS.read_text(encoding="utf-8")
        self.assertIn('copyLabel.textContent = selected === prompt ? "Copy prompt" : "Copy raw"', source)
        self.assertIn("autoReveal: true", source)

    def test_veda_displays_and_copies_protected_final_prompt(self):
        raw = "在奥尔卡里测试听写。"
        protected = "在Orca里测试听写。"
        result = self._run_veda_harness({
            "raw": raw,
            "refinementEvents": [
                {"delta": "在 Ollama 里测试听写。"},
                {"done": True, "prompt": protected},
            ],
        })
        self.assertEqual(result["refined"], {
            "prompt": protected, "completed": "true", "copied": [protected, raw],
        })


if __name__ == "__main__":
    unittest.main()
