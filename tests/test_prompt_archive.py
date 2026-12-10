import http.client
import json
from pathlib import Path
import sqlite3
import tempfile
from threading import Thread
import unittest
from contextlib import closing
from unittest.mock import patch
import uuid

import prompt_library
from server import Handler, LocalServer
from translator import TranslationError


class PromptArchiveTest(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.database = Path(directory) / ".data" / "prompts.sqlite3"
        self.enterContext(patch.object(prompt_library, "DATABASE", self.database))

    def start_server(self):
        server = LocalServer(("127.0.0.1", 0), Handler)
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        worker.start()
        self.addCleanup(server.server_close)
        self.addCleanup(worker.join)
        self.addCleanup(server.shutdown)
        self.port = server.server_port
        return server

    def post(self, path, body, content_type, **headers):
        with closing(http.client.HTTPConnection("127.0.0.1", self.port, timeout=4)) as conn:
            conn.request("POST", path, body, {
                "Origin": f"http://127.0.0.1:{self.port}", "Content-Type": content_type, **headers,
            })
            response = conn.getresponse()
            return response.status, response.read()

    def row(self):
        with closing(sqlite3.connect(self.database)) as db:
            return db.execute("SELECT id, raw_transcript, body, duration_seconds, refined_at FROM prompts").fetchall()

    def test_prepare_validates_the_recording_id_without_archiving(self):
        server = self.start_server()
        key = str(uuid.uuid4())
        with patch.object(server.voice, "prepare") as prepare:
            path = "/api/voice/prepare"
            self.assertEqual(self.post(path, b"", "application/octet-stream")[0], 400)
            self.assertEqual(self.post(path, b"", "application/octet-stream", **{"X-Recording-ID": "invalid"})[0], 400)
            status, body = self.post(path, b"", "application/octet-stream", **{"X-Recording-ID": key})
            self.assertEqual(status, 200)
            self.assertTrue(json.loads(body)["ready"])
            prepare.assert_called_once_with(key)
        self.assertFalse(self.database.exists())

    def test_recording_is_saved_before_refinement_and_retries_reuse_it(self):
        server = self.start_server()
        key = str(uuid.uuid4())
        with patch.object(server.voice, "transcribe", return_value={"text": "原稿 FFmpeg", "duration": 2.5}) as asr:
            def transcribe():
                return self.post("/api/voice/transcribe", b"audio", "audio/webm", **{"X-Recording-ID": key})

            code, result = transcribe()
            self.assertEqual(code, 200)
            self.assertEqual(json.loads(result)["recordingId"], key)
            self.assertEqual(self.row(), [(key, "原稿 FFmpeg", "原稿 FFmpeg", 2.5, None)])
            self.assertEqual(transcribe()[0], 200)
            asr.assert_called_once_with(b"audio", "audio/webm", key)

        payload = json.dumps({"text": "原稿 FFmpeg", "recordingId": key})
        with patch("server.refinement_payload", return_value={}), patch(
            "server.stream_refinement", return_value=(event for event in [{"delta": "整理 "}, {"delta": "FFmpeg"}, {"done": True}]),
        ):
            code, result = self.post("/api/voice/refine", payload, "application/json", Accept="application/x-ndjson")
        self.assertEqual(code, 200)
        self.assertTrue(json.loads(result.splitlines()[-1])["done"])
        self.assertEqual(len(self.row()), 1)
        self.assertEqual(self.row()[0][1:3], ("原稿 FFmpeg", "整理 FFmpeg"))
        self.assertIsNotNone(self.row()[0][-1])

    def test_failed_refinement_keeps_original(self):
        self.start_server()
        key = str(uuid.uuid4())
        prompt_library.save_transcript(key, "Original", 4.0)
        payload = json.dumps({"text": "Original", "recordingId": key})
        with patch("server.refine_prompt", side_effect=TranslationError(503, "Editor offline")):
            code, _ = self.post("/api/voice/refine", payload, "application/json")
        self.assertEqual(code, 503)
        self.assertEqual(self.row(), [(key, "Original", "Original", 4.0, None)])

    def test_legacy_manually_saved_prompt_is_preserved(self):
        self.database.parent.mkdir()
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute("""
                CREATE TABLE prompts (id TEXT PRIMARY KEY, title TEXT NOT NULL, body TEXT NOT NULL,
                    tags TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP, version INTEGER DEFAULT 1)
            """)
            db.execute("INSERT INTO prompts(id,title,body,tags) VALUES (?,?,?,?)",
                       ("legacy", "Saved earlier", "Keep this", '["tag"]'))
        self.assertIsNone(prompt_library.get_recording("legacy"))
        with closing(sqlite3.connect(self.database)) as db:
            saved = db.execute("SELECT title, body, tags, raw_transcript FROM prompts WHERE id = 'legacy'").fetchone()
        self.assertEqual(saved, ("Saved earlier", "Keep this", '["tag"]', None))
