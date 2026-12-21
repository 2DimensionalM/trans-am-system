from contextlib import closing, contextmanager
import http.client
import json
from pathlib import Path
import shutil
import subprocess
from threading import Event, Thread
import unittest
from unittest.mock import patch

from server import Handler, LocalServer
import translator


class TranslatorPayloadAndStreamTest(unittest.TestCase):
    def setUp(self):
        translator.clear_model_cache()
        with translator._TRANSLATOR_WARM_LOCK:
            translator._TRANSLATOR_WARMING_CTX = None
            translator._TRANSLATOR_WARMED_UNTIL = 0.0
            translator._TRANSLATOR_WARMED_CTX = None

    def test_translation_payload_uses_4096_by_default_and_8192_only_for_large_inputs(self):
        with patch.object(translator, "check_model") as check_mock:
            short_payload = translator.translation_payload("你好世界", "zh-Hans", "en", stream=True)
            long_text = "中" * 700  # 2100 UTF-8 bytes > 1800 threshold
            long_payload = translator.translation_payload(long_text, "zh-Hans", "en", stream=True)

        self.assertEqual(check_mock.call_count, 2)
        self.assertEqual(short_payload["model"], translator.MODEL)
        self.assertTrue(short_payload["stream"])
        self.assertEqual(short_payload["keep_alive"], translator.KEEP_ALIVE)
        self.assertEqual(
            short_payload["options"],
            {"temperature": 0, "num_ctx": translator.DEFAULT_NUM_CTX, "num_predict": translator.DEFAULT_NUM_PREDICT},
        )
        self.assertIn("\n\n\n你好世界", short_payload["messages"][0]["content"])

        self.assertEqual(
            long_payload["options"],
            {"temperature": 0, "num_ctx": translator.LARGE_NUM_CTX, "num_predict": translator.LARGE_NUM_PREDICT},
        )
        self.assertLessEqual(long_payload["options"]["num_ctx"], 8192)

    def test_translation_validation_errors(self):
        with self.assertRaises(translator.TranslationError) as empty_err:
            translator.validate_translation_request("   ", "zh-Hans", "en")
        self.assertEqual(empty_err.exception.status, 400)

        with self.assertRaises(translator.TranslationError) as big_err:
            translator.validate_translation_request("a" * (translator.MAX_TEXT_BYTES + 1), "en", "zh-Hans")
        self.assertEqual(big_err.exception.status, 413)

        with self.assertRaises(translator.TranslationError) as lang_err:
            translator.validate_translation_request("hello", "en", "en")
        self.assertEqual(lang_err.exception.status, 400)

    def test_stream_translation_emits_ttft_deltas_and_final_metrics(self):
        ndjson_lines = [
            json.dumps({"message": {"content": "Hello"}, "done": False}).encode("utf-8") + b"\n",
            json.dumps({"message": {"content": " world"}, "done": False}).encode("utf-8") + b"\n",
            json.dumps({
                "message": {"content": "!"},
                "done": True,
                "load_duration": 120_000_000,
                "prompt_eval_count": 90,
                "prompt_eval_duration": 220_000_000,
                "eval_count": 30,
                "eval_duration": 750_000_000,
                "total_duration": 1_090_000_000,
            }).encode("utf-8") + b"\n",
        ]

        @contextmanager
        def fake_ollama_response(path, payload=None, timeout=4):
            self.assertEqual(path, "/api/chat")
            yield iter(ndjson_lines)

        payload = {"model": translator.MODEL, "stream": True, "options": {"num_ctx": 4096}}
        with patch.object(translator, "ollama_response", side_effect=fake_ollama_response):
            events = list(translator.stream_translation(payload))

        self.assertEqual(len(events), 4)
        self.assertEqual(events[0]["delta"], "Hello")
        self.assertIn("ttftSeconds", events[0])
        self.assertEqual(events[1], {"delta": " world"})
        self.assertEqual(events[2], {"delta": "!"})
        done = events[3]
        self.assertTrue(done["done"])
        self.assertEqual(done["loadSeconds"], 0.12)
        self.assertEqual(done["promptEvalCount"], 90)
        self.assertEqual(done["evalCount"], 30)
        self.assertEqual(done["tokensPerSecond"], 40.0)
        self.assertIn("ttftSeconds", done)

    def test_stream_translation_raises_on_length_truncation_or_empty_output(self):
        @contextmanager
        def fake_length(path, payload=None, timeout=4):
            yield iter([json.dumps({"done": True, "done_reason": "length", "message": {"content": "cut"}}).encode()])

        with patch.object(translator, "ollama_response", side_effect=fake_length):
            with self.assertRaises(translator.TranslationError) as err:
                list(translator.stream_translation({"options": {"num_ctx": 4096}}))
        self.assertEqual(err.exception.status, 422)

        @contextmanager
        def fake_empty(path, payload=None, timeout=4):
            yield iter([json.dumps({"done": True, "message": {"content": ""}}).encode()])

        with patch.object(translator, "ollama_response", side_effect=fake_empty):
            with self.assertRaises(translator.TranslationError) as err:
                list(translator.stream_translation({"options": {"num_ctx": 4096}}))
        self.assertEqual(err.exception.status, 502)

    def test_warm_translator_async_never_evicts_other_model_on_idle_but_warms_on_input(self):
        ps_with_qwen = {"models": [{"name": "qwen3:8b", "context_length": 4096}]}
        calls = []
        done_event = Event()

        def fake_ollama_request(path, payload=None, timeout=4):
            calls.append((path, payload))
            if path == "/api/ps":
                return ps_with_qwen
            if path == "/api/chat":
                done_event.set()
                return {"done": True, "done_reason": "load"}
            return {}

        with (
            patch.object(translator, "ollama_request", side_effect=fake_ollama_request),
            patch.object(translator, "check_model"),
        ):
            # Passive idle warmup must NOT evict qwen3:8b
            idle = translator.warm_translator_async(text_bytes=0, allow_evict=False)
            self.assertEqual(idle, {"ready": False, "warming": False, "skipped": True, "reason": "other_model_loaded"})
            self.assertFalse(any(path == "/api/chat" for path, _ in calls))

            # Active input intent warmup SHOULD preload at matching num_ctx (8192 for large text)
            active = translator.warm_translator_async(text_bytes=2400, allow_evict=True)
            self.assertEqual(active, {"ready": False, "warming": True, "skipped": False})
            self.assertTrue(done_event.wait(timeout=2.0))

        chat_calls = [payload for path, payload in calls if path == "/api/chat"]
        self.assertEqual(len(chat_calls), 1)
        self.assertEqual(chat_calls[0]["model"], translator.MODEL)
        self.assertEqual(chat_calls[0]["messages"], [])
        self.assertEqual(chat_calls[0]["keep_alive"], translator.KEEP_ALIVE)
        self.assertEqual(chat_calls[0]["options"], {"num_ctx": translator.LARGE_NUM_CTX})

    def test_warm_translator_async_skips_when_voice_busy_and_short_circuits_when_ready(self):
        busy = translator.warm_translator_async(text_bytes=100, allow_evict=True, can_run=lambda: False)
        self.assertEqual(busy, {"ready": False, "warming": False, "skipped": True, "reason": "voice_busy"})

        ps_ready = {"models": [{"name": translator.MODEL, "context_length": translator.DEFAULT_NUM_CTX}]}
        with patch.object(translator, "ollama_request", return_value=ps_ready) as req_mock:
            ready = translator.warm_translator_async(text_bytes=200, allow_evict=False)
        self.assertEqual(ready, {"ready": True, "warming": False, "skipped": False})
        req_mock.assert_called_once_with("/api/ps", timeout=2)


class TranslationServerIntegrationTest(unittest.TestCase):
    def start_server(self):
        server = LocalServer(("127.0.0.1", 0), Handler)
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        worker.start()
        self.addCleanup(server.server_close)
        self.addCleanup(worker.join)
        self.addCleanup(server.shutdown)
        self.port = server.server_port
        return server

    def post(self, path, body, content_type="application/json", **headers):
        with closing(http.client.HTTPConnection("127.0.0.1", self.port, timeout=4)) as conn:
            conn.request(
                "POST",
                path,
                body,
                {
                    "Origin": f"http://127.0.0.1:{self.port}",
                    "Content-Type": content_type,
                    **headers,
                },
            )
            response = conn.getresponse()
            return response.status, dict(response.getheaders()), response.read()

    def test_translate_json_compatibility_and_ndjson_streaming_endpoints(self):
        self.start_server()
        req_body = json.dumps({"text": "你好", "source": "zh-Hans", "target": "en"}).encode("utf-8")

        with patch(
            "server.translate_with_metrics",
            return_value={"translation": "Hello", "seconds": 0.5, "loadSeconds": 0.0, "tokensPerSecond": 36.0},
        ):
            status, headers, raw = self.post("/api/translate", req_body)
        self.assertEqual(status, 200)
        self.assertIn("application/json", headers.get("Content-Type", ""))
        data = json.loads(raw)
        self.assertEqual(data["translation"], "Hello")
        self.assertEqual(data["tokensPerSecond"], 36.0)

        stream_events = [
            {"delta": "Hel", "ttftSeconds": 0.21},
            {"delta": "lo"},
            {"done": True, "seconds": 0.52, "ttftSeconds": 0.21, "loadSeconds": 0.0, "tokensPerSecond": 37.2},
        ]
        for path, extra in [
            ("/api/translate/stream", {}),
            ("/api/translate", {"Accept": "application/x-ndjson"}),
        ]:
            with (
                patch("server.translation_payload", return_value={"stream": True}),
                patch("server.stream_translation", return_value=(ev for ev in stream_events)),
            ):
                status, headers, raw = self.post(path, req_body, **extra)
            self.assertEqual(status, 200)
            self.assertIn("application/x-ndjson", headers.get("Content-Type", ""))
            lines = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
            self.assertEqual(lines, stream_events)

    def test_client_abort_closes_stream_generator(self):
        self.start_server()
        closed = Event()
        first_sent = Event()

        def slow_stream(_payload):
            try:
                yield {"delta": "Part 1 ", "ttftSeconds": 0.1}
                first_sent.set()
                for idx in range(50):
                    yield {"delta": f"chunk-{idx} " * 256}
                yield {"done": True}
            finally:
                closed.set()

        req_body = json.dumps({"text": "测试中断", "source": "zh-Hans", "target": "en"}).encode("utf-8")
        with (
            patch("server.translation_payload", return_value={"stream": True}),
            patch("server.stream_translation", side_effect=slow_stream),
        ):
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=4)
            conn.request(
                "POST",
                "/api/translate/stream",
                req_body,
                {
                    "Origin": f"http://127.0.0.1:{self.port}",
                    "Content-Type": "application/json",
                    "Accept": "application/x-ndjson",
                },
            )
            resp = conn.getresponse()
            self.assertEqual(resp.status, 200)
            self.assertTrue(first_sent.wait(timeout=2.0))
            first_line = resp.readline()
            self.assertEqual(json.loads(first_line)["delta"], "Part 1 ")
            # Simulate AbortController closing client connection mid-stream.
            conn.close()
            self.assertTrue(closed.wait(timeout=3.0))

    def test_translate_warmup_endpoint_passes_intent_and_respects_refinement_lock(self):
        server = self.start_server()
        captured = []

        def fake_warm(text_bytes=0, allow_evict=False, can_run=None):
            captured.append((text_bytes, allow_evict, can_run() if can_run else None))
            return {"ready": False, "warming": allow_evict, "skipped": not allow_evict}

        with patch("server.warm_translator_async", side_effect=fake_warm):
            status, _, raw = self.post(
                "/api/translate/warmup",
                json.dumps({"intent": "idle", "textBytes": 0}).encode("utf-8"),
            )
            self.assertEqual(status, 202)
            self.assertTrue(json.loads(raw)["skipped"])

            server.begin_refinement()
            try:
                status, _, _ = self.post(
                    "/api/translate/warmup",
                    json.dumps({"intent": "input", "textBytes": 2400}).encode("utf-8"),
                )
                self.assertEqual(status, 202)
            finally:
                server.end_refinement()

        self.assertEqual(captured, [(0, False, True), (2400, True, False)])


class TranslatorFrontendRegressionTest(unittest.TestCase):
    APP_JS = Path(__file__).resolve().parent.parent / "dist" / "app.js"

    def test_app_streams_progressively_and_supports_abort_without_locking_ui(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node is required to execute dist/app.js harness")

        harness = r"""
const fs = require("fs");
const vm = require("vm");
const appSource = fs.readFileSync(process.argv[1], "utf8");

function makeElement(id) {
  const listeners = new Map();
  const classes = new Set();
  const attrs = new Map();
  return {
    id,
    value: "",
    textContent: "",
    placeholder: "",
    lang: "",
    hidden: false,
    disabled: false,
    readOnly: false,
    scrollTop: 0,
    scrollHeight: 100,
    offsetWidth: 10,
    dataset: {},
    classList: {
      add: (c) => classes.add(c),
      remove: (c) => classes.delete(c),
      contains: (c) => classes.has(c),
    },
    setAttribute: (k, v) => attrs.set(k, String(v)),
    getAttribute: (k) => attrs.get(k),
    addEventListener: (type, fn) => {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    dispatch: (type, extra = {}) => {
      const ev = { type, preventDefault() {}, ...extra };
      for (const fn of listeners.get(type) || []) fn(ev);
    },
    focus() {},
    select() {},
  };
}

const elements = new Map();
const getEl = (sel) => {
  if (!elements.has(sel)) elements.set(sel, makeElement(sel));
  return elements.get(sel);
};

let streamGateResolve;
const fetchCalls = [];
let abortedSignals = 0;

class FakeAbortController {
  constructor() {
    this.signal = { aborted: false, listeners: [] };
  }
  abort() {
    if (this.signal.aborted) return;
    this.signal.aborted = true;
    abortedSignals += 1;
    for (const fn of this.signal.listeners) fn();
  }
}

const sandbox = {
  console,
  TextEncoder,
  TextDecoder,
  AbortController: FakeAbortController,
  setTimeout,
  clearTimeout,
  performance: { now: () => 1000 },
  location: { hash: "#gn-drive" },
  navigator: { platform: "MacIntel", clipboard: { writeText: async () => {} } },
  document: {
    querySelector: (sel) => getEl(sel),
    addEventListener() {},
  },
  addEventListener() {},
  fetch: async (url, opts = {}) => {
    fetchCalls.push({ url, method: opts.method || "GET", body: opts.body || null });
    if (url === "/api/status") {
      return { ok: true, json: async () => ({ ready: true, maxTextBytes: 8000 }) };
    }
    if (url === "/api/translate/warmup") {
      return { ok: true, json: async () => ({ ready: false, warming: false, skipped: true }) };
    }
    if (url === "/api/translate/stream") {
      const enc = new TextEncoder();
      const chunks = [
        enc.encode(JSON.stringify({ delta: "Hello ", ttftSeconds: 0.24 }) + "\n"),
        enc.encode(JSON.stringify({ delta: "world!" }) + "\n"),
        enc.encode(JSON.stringify({ done: true, seconds: 0.8, ttftSeconds: 0.24, loadSeconds: 0.0, tokensPerSecond: 36.5 }) + "\n"),
      ];
      let idx = 0;
      const signal = opts.signal;
      return {
        ok: true,
        headers: { get: () => "application/x-ndjson; charset=utf-8" },
        body: {
          getReader() {
            return {
              async read() {
                if (signal?.aborted) {
                  const err = new Error("Aborted");
                  err.name = "AbortError";
                  throw err;
                }
                if (idx === 1 && streamGateResolve) {
                  await new Promise((resolve) => {
                    const done = () => resolve();
                    streamGateResolve(done);
                    signal?.listeners.push(done);
                  });
                  if (signal?.aborted) {
                    const err = new Error("Aborted");
                    err.name = "AbortError";
                    throw err;
                  }
                }
                if (idx >= chunks.length) return { done: true, value: undefined };
                return { done: false, value: chunks[idx++] };
              },
              async cancel() {},
            };
          },
        },
      };
    }
    return { ok: true, json: async () => ({}) };
  },
};

vm.runInNewContext(appSource, sandbox, { filename: "app.js" });

(async () => {
  await new Promise((r) => setTimeout(r, 20));
  const source = getEl("#source");
  const result = getEl("#result");
  const form = getEl("#translator");
  const translateBtn = getEl("#translate");
  const translateLabel = getEl("#translate-label");
  const timings = getEl("#translate-timings");
  const swapBtn = getEl("#swap");

  // 1. Streaming run: pause mid-stream to assert incremental rendering and unlocked UI
  let releaseStream;
  streamGateResolve = (fn) => { releaseStream = fn; };
  source.value = "你好世界";
  source.dispatch("input");
  form.dispatch("submit");
  await new Promise((r) => setTimeout(r, 25));

  const midStream = {
    result: result.value,
    sourceReadOnly: source.readOnly,
    swapDisabled: swapBtn.disabled,
    buttonDisabled: translateBtn.disabled,
    buttonLabel: translateLabel.textContent,
    timings: timings.textContent,
  };

  releaseStream();
  await new Promise((r) => setTimeout(r, 25));

  const completed = {
    result: result.value,
    buttonLabel: translateLabel.textContent,
    timings: timings.textContent,
    feedback: getEl("#feedback").textContent,
  };

  // 2. Abort run: click Stop mid-stream and verify AbortController fires immediately
  streamGateResolve = () => {};
  form.dispatch("submit");
  await new Promise((r) => setTimeout(r, 25));
  form.dispatch("submit"); // clicks Stop
  await new Promise((r) => setTimeout(r, 20));

  const afterStop = {
    abortedSignals,
    translating: form.dataset.translating,
    partialKept: result.value,
    feedback: getEl("#feedback").textContent,
  };

  process.stdout.write(JSON.stringify({
    idleWarmupSent: fetchCalls.some((c) => c.url === "/api/translate/warmup" && JSON.parse(c.body).intent === "idle"),
    midStream,
    completed,
    afterStop,
  }));
})();
"""
        proc = subprocess.run(
            [node, "-e", harness, str(self.APP_JS)],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        out = json.loads(proc.stdout)
        self.assertTrue(out["idleWarmupSent"])
        self.assertEqual(out["midStream"]["result"], "Hello ")
        self.assertFalse(out["midStream"]["sourceReadOnly"])
        self.assertFalse(out["midStream"]["swapDisabled"])
        self.assertFalse(out["midStream"]["buttonDisabled"])
        self.assertEqual(out["midStream"]["buttonLabel"], "Stop")
        self.assertIn("First token 0.24 s", out["midStream"]["timings"])

        self.assertEqual(out["completed"]["result"], "Hello world!")
        self.assertEqual(out["completed"]["buttonLabel"], "Translate")
        self.assertIn("36.5 tok/s", out["completed"]["timings"])
        self.assertEqual(out["completed"]["feedback"], "Translation complete")

        self.assertEqual(out["afterStop"]["abortedSignals"], 1)
        self.assertEqual(out["afterStop"]["translating"], "false")
        self.assertEqual(out["afterStop"]["partialKept"], "Hello ")
        self.assertEqual(out["afterStop"]["feedback"], "Translation stopped.")


if __name__ == "__main__":
    unittest.main()
