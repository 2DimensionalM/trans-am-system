import hashlib
import http.client
from pathlib import Path
import struct
from threading import Thread
import unittest

import server


ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"


class Holo00AssetAndRouteTest(unittest.TestCase):
    def test_original_gn0000_artwork_is_unchanged(self):
        artwork = (DIST / "assets" / "gn0000-holo.png").read_bytes()
        self.assertEqual(
            hashlib.sha256(artwork).hexdigest(),
            "4981bd349580cd0b6f9989897ee6c374fe33ecc5ef24df296d5b4c84241dba74",
        )
        self.assertEqual(struct.unpack_from(">II", artwork, 16), (768, 1024))

    def test_master_visual_crest_favicon_and_offline_font_assets_exist(self):
        for rel in (
            "favicon.ico",
            "assets/cb-crest.png",
            "assets/favicon-32.png",
            "assets/favicon-192.png",
            "assets/apple-touch-icon.png",
            "assets/transam-logo.png",
            "assets/cosmos-milkyway.webp",
            "assets/gn0000-holo.png",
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

        for name, size in (
            ("cb-crest.png", 256),
            ("favicon-32.png", 32),
            ("favicon-192.png", 192),
            ("apple-touch-icon.png", 180),
        ):
            png = (DIST / "assets" / name).read_bytes()
            self.assertEqual(struct.unpack_from(">II", png, 16), (size, size))

        ico = (DIST / "favicon.ico").read_bytes()
        reserved, img_type, count = struct.unpack_from("<HHH", ico)
        self.assertEqual((reserved, img_type, count), (0, 1, 3))
        self.assertEqual({tuple(ico[i:i + 2]) for i in range(6, 6 + 16 * count, 16)},
                         {(16, 16), (32, 32), (48, 48)})

    def test_index_html_preserves_functional_ids_and_unifies_crest_and_favicons(self):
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

        # Redundant copy, green horizon arc, BUST button, and legacy mark.png favicon must be gone
        for forbidden in (
            "CELESTIAL BEING · VEDA TERMINAL",
            "TWIN GN · SYNC",
            "holo-view-toggle",
            "orbital-horizon",
            "orbital-elevator",
            'href="/mark.png"',
        ):
            self.assertNotIn(forbidden, html)

        self.assertIn('href="/favicon.ico?v=angel-2"', html)
        self.assertIn('href="/assets/favicon-32.png?v=angel-2"', html)
        self.assertIn('href="/assets/favicon-192.png?v=angel-2"', html)
        self.assertIn('href="/assets/apple-touch-icon.png?v=angel-2"', html)
        self.assertIn('src="/assets/cb-crest.png?v=angel-2"', html)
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

    def test_server_serves_visual_assets_favicons_and_fonts_with_strict_csp(self):
        httpd = server.LocalServer(("127.0.0.1", 0), server.Handler)
        thread = Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            port = httpd.server_port
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                checks = [
                    ("/holo00.js", "text/javascript", b"/assets/gn0000-holo.png", "no-store"),
                    ("/favicon.ico", "image/x-icon", b"\x00\x00\x01\x00", "no-cache"),
                    ("/favicon.ico?v=angel-2", "image/x-icon", b"\x00\x00\x01\x00", "max-age="),
                    ("/assets/cb-crest.png?v=angel-2", "image/png", b"\x89PNG", "max-age="),
                    ("/assets/favicon-32.png?v=angel-2", "image/png", b"\x89PNG", "max-age="),
                    ("/assets/favicon-192.png?v=angel-2", "image/png", b"\x89PNG", "max-age="),
                    ("/assets/apple-touch-icon.png?v=angel-2", "image/png", b"\x89PNG", "max-age="),
                    ("/assets/gn0000-holo.png", "image/png", b"\x89PNG", "max-age="),
                    ("/assets/transam-logo.png", "image/png", b"\x89PNG", "max-age="),
                    ("/assets/cosmos-milkyway.webp", "image/webp", b"RIFF", "max-age="),
                    ("/assets/fonts/orbitron-500.woff2", "font/woff2", b"wOF2", "max-age="),
                ]
                for route, expected_ct, magic_prefix, expected_cc in checks:
                    conn.request("GET", route, headers={"Host": f"127.0.0.1:{port}"})
                    resp = conn.getresponse()
                    body = resp.read()
                    self.assertEqual(resp.status, 200, f"GET {route} failed")
                    self.assertIn(expected_ct, resp.getheader("Content-Type", ""))
                    self.assertIn(expected_cc, resp.getheader("Cache-Control", ""))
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
