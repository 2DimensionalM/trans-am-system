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
        self.assertGreaterEqual(len(raw), 40)
        magic, version, mesh_verts, mesh_indices, line_verts, points, sx, sy, sz, reserved = struct.unpack(
            "<4sIIIIIfffI", raw[:40]
        )
        self.assertEqual(magic, b"GN00")
        self.assertEqual(version, 2)
        self.assertEqual(reserved, 0)
        # True rigid-body 3D mesh + creases + high-density 3D surface points
        self.assertGreaterEqual(mesh_verts, 15000)
        self.assertLess(mesh_verts, 65535)
        self.assertEqual(mesh_indices % 3, 0)
        self.assertGreaterEqual(mesh_indices // 3, 30000)
        self.assertEqual(line_verts % 2, 0)
        self.assertGreaterEqual(line_verts, 20000)
        self.assertGreaterEqual(points, 45000)
        self.assertLessEqual(points, 65000)
        self.assertGreater(sx, 0.4)
        self.assertGreater(sy, 0.8)
        self.assertGreater(sz, 0.15)
        expected_bytes = 40 + mesh_verts * 12 + mesh_indices * 2 + line_verts * 8 + points * 12
        self.assertEqual(len(raw), expected_bytes)
        self.assertLess(len(raw), 2_000_000)

    def test_holo00_js_removes_2d_texture_stretching_completely(self):
        js = (DIST / "holo00.js").read_text(encoding="utf-8")
        self.assertNotIn("gn0000-holo.png", js)
        self.assertNotIn("buildReliefMeshFromImage", js)
        self.assertNotIn("RELIEF_FS", js)
        self.assertIn("DEPTH_TEST", js)
        self.assertIn("MESH_HOLO_FS", js)
        self.assertIn("mat4Perspective", js)
        self.assertFalse((DIST / "assets" / "gn0000-holo.png").exists())

    def test_master_visual_crest_favicon_and_offline_font_assets_exist(self):
        for rel in (
            "favicon.ico",
            "assets/cb-crest.png",
            "assets/favicon-32.png",
            "assets/favicon-192.png",
            "assets/apple-touch-icon.png",
            "assets/transam-logo.png",
            "assets/cosmos-milkyway.webp",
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

        # Verify favicon.ico contains multi-size 16/32/48 icons (ICO header count >= 3)
        ico_raw = (DIST / "favicon.ico").read_bytes()
        reserved, img_type, count = struct.unpack("<HHH", ico_raw[:6])
        self.assertEqual((reserved, img_type), (0, 1))
        self.assertGreaterEqual(count, 3)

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

        # Redundant copy, green horizon arc, BUST button, and old SVG angel/mark.png favicon must be gone
        for forbidden in (
            "CELESTIAL BEING · VEDA TERMINAL",
            "TWIN GN · SYNC",
            "holo-view-toggle",
            "orbital-horizon",
            "orbital-elevator",
            'href="/mark.png"',
            "<svg class=\"cb-emblem\"",
        ):
            self.assertNotIn(forbidden, html)

        self.assertIn('href="/favicon.ico"', html)
        self.assertIn('href="/assets/favicon-32.png"', html)
        self.assertIn('href="/assets/favicon-192.png"', html)
        self.assertIn('href="/assets/apple-touch-icon.png"', html)
        self.assertIn('src="/assets/cb-crest.png"', html)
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
                    ("/holo00.js", "text/javascript", b"/assets/gn0000-holo.bin", "no-store"),
                    ("/favicon.ico", "image/x-icon", b"\x00\x00\x01\x00", "max-age="),
                    ("/assets/cb-crest.png", "image/png", b"\x89PNG", "max-age="),
                    ("/assets/favicon-32.png", "image/png", b"\x89PNG", "max-age="),
                    ("/assets/favicon-192.png", "image/png", b"\x89PNG", "max-age="),
                    ("/assets/apple-touch-icon.png", "image/png", b"\x89PNG", "max-age="),
                    ("/assets/gn0000-holo.bin", "application/octet-stream", b"GN00", "max-age="),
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
