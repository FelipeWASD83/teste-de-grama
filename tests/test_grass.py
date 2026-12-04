"""Tests. The GL ones use a hidden window and a tiny framebuffer; nothing is shown on screen.

Run: .venv\\Scripts\\python.exe -m unittest discover -s tests -t .
"""
from __future__ import annotations

import dataclasses
import math
import unittest

import numpy as np
import pyglet
from pyglet import gl

from game import camera, world
from game.renderer import Renderer, Settings


class MathTests(unittest.TestCase):
    def test_terrain_is_gentle(self):
        hs = [world.terrain_height(x, z) for x in range(-500, 500, 50) for z in range(-500, 500, 50)]
        self.assertLess(max(hs), 6.0)
        self.assertGreater(min(hs), -6.0)
        # slope bound used by the tile culling margins (0.45 m over a 2 m tile)
        for x in range(-400, 400, 37):
            for z in range(-400, 400, 41):
                slope = abs(world.terrain_height(x + 1.0, z) - world.terrain_height(x, z))
                self.assertLess(slope, 0.2)

    def test_lod_keep_is_monotone_and_bounded(self):
        prev = 2.0
        for d in (1, 8, 9, 20, 60, 150, 400, 2000):
            k = world.lod_keep(d, 8.0, 1.6)
            self.assertLessEqual(k, prev)
            self.assertGreaterEqual(k, 1 / 512)
            prev = k
        self.assertEqual(world.lod_keep(500, 8.0, 1.6, enabled=False), 1.0)

    def test_frustum_planes_classify_points(self):
        cam = camera.Camera()
        cam.pos[:] = (0.0, 2.0, 0.0)
        cam.yaw, cam.pitch = 0.0, 0.0
        vp, _ = cam.matrices(16 / 9)
        planes = camera.frustum_planes(vp)
        inside = lambda p: all(np.dot(pl[:3], p) + pl[3] >= 0 for pl in planes[:5])  # noqa: E731
        self.assertTrue(inside(np.array([20.0, 2.0, 0.0])))
        self.assertFalse(inside(np.array([-20.0, 2.0, 0.0])))        # behind
        self.assertFalse(inside(np.array([5.0, 2.0, 60.0])))         # far to the side
        self.assertFalse(inside(np.array([5.0, 80.0, 0.0])))         # far above

    def test_view_matrix_looks_along_forward(self):
        cam = camera.Camera()
        cam.yaw, cam.pitch = math.radians(33), math.radians(-10)
        p = cam.pos + cam.forward() * 10.0
        v = cam.view_matrix() @ np.append(p, 1.0)
        self.assertAlmostEqual(v[0], 0.0, places=6)
        self.assertAlmostEqual(v[1], 0.0, places=6)
        self.assertAlmostEqual(v[2], -10.0, places=6)


class GpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = pyglet.gl.Config(major_version=4, minor_version=6, double_buffer=True, depth_size=0, forward_compatible=True)
        cls.window = pyglet.window.Window(width=64, height=64, visible=False, config=cfg)
        cls.renderer = Renderer(320, 180)
        cls.cam = camera.Camera()
        cls.cam.yaw = math.radians(75)
        cls.cam.pitch = math.radians(-4)

    @classmethod
    def tearDownClass(cls):
        cls.window.close()

    def frame(self, **over):
        st = dataclasses.replace(Settings(), **over)
        self.renderer.render(self.cam, st, 3.0)
        self.renderer.resolve(to_window=False)
        stats = self.renderer.read_stats()
        self.assertEqual(gl.glGetError(), gl.GL_NO_ERROR)
        return stats

    def test_all_three_lods_get_blades(self):
        s = self.frame()
        self.assertGreater(s["tiles"], 1000)
        self.assertTrue(all(n > 1000 for n in s["blades"]), s)
        self.assertFalse(s["clamped"])

    def test_same_frame_same_counts(self):
        a, b = self.frame(), self.frame()
        self.assertEqual((a["tiles"], a["blades"]), (b["tiles"], b["blades"]))

    def test_frustum_culling_removes_work(self):
        on, off = self.frame(), self.frame(frustum=False)
        self.assertLess(on["tiles"], off["tiles"] * 0.6)
        self.assertLess(on["total"], off["total"] * 0.6)

    def test_lod_off_puts_everything_in_the_near_mesh(self):
        s = self.frame(lod=False, max_dist=40.0, density=0.25)
        self.assertEqual(s["blades"][1:], [0, 0])
        self.assertGreater(s["blades"][0], 100_000)
        on = self.frame(max_dist=40.0, density=0.25)
        self.assertLess(on["total"], s["total"])
        self.assertLess(on["triangles"], s["triangles"] * 0.5)

    def test_density_scales_blade_count(self):
        full, half = self.frame(density=1.0), self.frame(density=0.5)
        ratio = half["total"] / full["total"]
        self.assertGreater(ratio, 0.4)
        self.assertLess(ratio, 0.62)

    def test_max_distance_limits_tiles(self):
        near, far = self.frame(max_dist=50.0), self.frame(max_dist=250.0)
        self.assertLess(near["tiles"], far["tiles"])

    def test_image_is_sky_over_green_field(self):
        self.frame()
        img = self.renderer.read_pixels().astype(float)
        top, bottom = img[:40], img[-40:]
        self.assertGreater(top[..., 2].mean(), top[..., 0].mean())          # bluish sky
        self.assertGreater(bottom[..., 1].mean(), bottom[..., 2].mean() * 1.4)   # green field
        self.assertGreater(img.std(), 10.0)                                   # not a flat colour

    def test_resolve_to_window_has_no_gl_error(self):
        st = Settings()
        self.renderer.render(self.cam, st, 1.0)
        self.renderer.resolve(to_window=True)
        self.assertEqual(gl.glGetError(), gl.GL_NO_ERROR)

    def test_buffer_limit_is_reported_not_overrun(self):
        s = self.frame(lod=False, frustum=False, density=1.0, max_dist=250.0)
        self.assertTrue(s["clamped"])
        self.assertLessEqual(s["blades"][0], world.CAP)
        self.assertGreater(s["raw"][0], world.CAP)


if __name__ == "__main__":
    unittest.main()
