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
        self.assertGreaterEqual(line_verts, 6000)
        self.assertGreaterEqual(points, 30000)
        self.assertLessEqual(points, 55000)
        self.assertGreater(sx, 0.2)
        self.assertGreater(sy, 0.5)
        self.assertGreater(sz, 0.1)
        expected_bytes = 32 + line_verts * 8 + points * 12
        self.assertEqual(len(raw), expected_bytes)
        self.assertLess(len(raw), 1_500_000)

    def test_master_visual_and_offline_font_assets_exist(self):
        for rel in (
            "assets/transam-logo.png",
            "assets/cosmos-milkyway.webp",
            "assets/gn0000-holo.png",
            "assets/gn0000-holo.bin",
            "assets/fonts/michroma-400.woff2",
            "assets/fonts/orbitron-500.woff2",
            "assets/fonts/orbitron-700.woff2",
            "assets/fonts/rajdhani-600.woff2",
            "assets/fonts/space-grotesk-400.woff2",
            "assets/fonts/jetbrains-mono-400.woff2",
        ):
            path = DIST / rel
            self.assertTrue(path.is_file(), f"Missing offline asset: {rel}")
            self.assertGreater(path.stat().st_size, 1024, f"Asset unexpectedly small: {rel}")

    def test_index_html_preserves_functional_ids_and_removes_redundant_clutter(self):
        html = (DIST / "index.html").read_text(encoding="utf-8")
        for required_id in (
            'id="holo-canvas"',
            'id="orbit-toggle"',
            'id="ambience-toggle"',
            'id="gn-drive-link"',
            'id="veda-link"',
            'id="translator"',
            'id="source"',
            'id="result"',
            'id="veda-panel"',
            'id="voice-record"',
            'id="voice-monitor"',
            'id="voice-scope"',
            'id="voice-timer"',
            'id="voice-prompt"',
            'id="voice-transcript"',
            'id="voice-copy-label"',
        ):
            self.assertIn(required_id, html)

        # Redundant copy, green horizon arc, and BUST button must be completely gone
        for forbidden in (
            "CELESTIAL BEING · VEDA TERMINAL",
            "TWIN GN · SYNC",
            "holo-view-toggle",
            "orbital-horizon",
            "orbital-elevator",
        ):
            self.assertNotIn(forbidden, html)

        self.assertIn('class="cb-emblem"', html)
        self.assertIn('src="/assets/transam-logo.png"', html)
        self.assertIn('src="/holo00.js"', html)

    def test_styles_use_offline_fonts_and_pure_transam_pink_without_green(self):
        css = (DIST / "styles.css").read_text(encoding="utf-8")
        self.assertIn('url("/assets/fonts/michroma-400.woff2")', css)
        self.assertIn('url("/assets/fonts/orbitron-500.woff2")', css)
        self.assertIn('url("/assets/fonts/rajdhani-600.woff2")', css)
        self.assertIn('url("/assets/fonts/space-grotesk-400.woff2")', css)
        self.assertNotIn("fonts.googleapis.com", css)
        self.assertNotIn("#18e0a0", css)
        self.assertNotIn("#72f7ce", css)
        self.assertNotIn("#00b2be", css)

    def test_server_serves_visual_assets_and_fonts_with_strict_csp(self):
        httpd = server.LocalServer(("127.0.0.1", 0), server.Handler)
        thread = Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            port = httpd.server_port
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                checks = [
                    ("/holo00.js", "text/javascript", b"/assets/gn0000-holo.bin"),
                    ("/assets/gn0000-holo.bin", "application/octet-stream", b"GN00"),
                    ("/assets/transam-logo.png", "image/png", b"\x89PNG"),
                    ("/assets/gn0000-holo.png", "image/png", b"\x89PNG"),
                    ("/assets/cosmos-milkyway.webp", "image/webp", b"RIFF"),
                    ("/assets/fonts/orbitron-500.woff2", "font/woff2", b"wOF2"),
                ]
                for route, expected_ct, magic_prefix in checks:
                    conn.request("GET", route, headers={"Host": f"127.0.0.1:{port}"})
                    resp = conn.getresponse()
                    body = resp.read()
                    self.assertEqual(resp.status, 200, f"GET {route} failed")
                    self.assertIn(expected_ct, resp.getheader("Content-Type", ""))
                    csp = resp.getheader("Content-Security-Policy", "")
                    self.assertIn("default-src 'self'", csp)
                    self.assertIn("font-src 'self'", csp)
                    if magic_prefix.startswith(b"/"):
                        self.assertIn(magic_prefix, body)
                    else:
                        self.assertTrue(body.startswith(magic_prefix), f"Unexpected header for {route}")
            finally:
                conn.close()
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
