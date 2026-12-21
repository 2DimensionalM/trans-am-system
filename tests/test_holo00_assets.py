import http.client
from pathlib import Path
import struct
from threading import Thread
import unittest

import server


ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"


class Holo00AssetAndRouteTest(unittest.TestCase):
    def test_gn0000_binary_asset_format_and_density(self):
        asset = DIST / "assets" / "gn0000-holo.bin"
        self.assertTrue(asset.is_file(), "dist/assets/gn0000-holo.bin must exist")
        raw = asset.read_bytes()
        self.assertGreaterEqual(len(raw), 32)
        magic, version, line_verts, points, sx, sy, sz, reserved = struct.unpack("<4sIIIfffI", raw[:32])
        self.assertEqual(magic, b"GN00")
        self.assertEqual(version, 1)
        self.assertEqual(reserved, 0)
        self.assertEqual(line_verts % 2, 0)
        self.assertGreaterEqual(line_verts, 4000)
        self.assertGreaterEqual(points, 12000)
        self.assertLessEqual(points, 25000)
        self.assertGreater(sx, 0.2)
        self.assertGreater(sy, 0.5)
        self.assertGreater(sz, 0.1)
        expected_bytes = 32 + line_verts * 8 + points * 12
        self.assertEqual(len(raw), expected_bytes)
        self.assertLess(len(raw), 1_500_000)

    def test_index_html_preserves_required_ids_and_brand_vectors(self):
        html = (DIST / "index.html").read_text(encoding="utf-8")
        for required_id in (
            'id="holo-canvas"',
            'id="holo-view-toggle"',
            'id="orbit-toggle"',
            'id="ambience-toggle"',
            'id="gn-drive-link"',
            'id="veda-link"',
            'id="translator"',
            'id="source"',
            'id="result"',
            'id="veda-panel"',
            'id="voice-record"',
            'id="voice-prompt"',
            'id="voice-transcript"',
            'id="voice-copy-label"',
        ):
            self.assertIn(required_id, html)
        self.assertIn('class="cb-emblem"', html)
        self.assertIn('class="brand-wordmark"', html)
        self.assertIn('src="/holo00.js"', html)

    def test_server_serves_holo00_js_and_binary_asset_with_strict_csp(self):
        httpd = server.LocalServer(("127.0.0.1", 0), server.Handler)
        thread = Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            port = httpd.server_port
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                conn.request("GET", "/holo00.js", headers={"Host": f"127.0.0.1:{port}"})
                resp = conn.getresponse()
                body = resp.read()
                self.assertEqual(resp.status, 200)
                self.assertIn("text/javascript", resp.getheader("Content-Type", ""))
                self.assertIn("default-src 'self'", resp.getheader("Content-Security-Policy", ""))
                self.assertIn(b"/assets/gn0000-holo.bin", body)

                conn.request("GET", "/assets/gn0000-holo.bin", headers={"Host": f"127.0.0.1:{port}"})
                resp2 = conn.getresponse()
                bin_body = resp2.read()
                self.assertEqual(resp2.status, 200)
                self.assertEqual(resp2.getheader("Content-Type"), "application/octet-stream")
                self.assertTrue(bin_body.startswith(b"GN00"))
            finally:
                conn.close()
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
