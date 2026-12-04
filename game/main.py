"""Grass test: an open field full of grass drawn GPU-driven (compute culling, LOD thinning, indirect draw).

Play:   play.bat   (or .venv\\Scripts\\pythonw.exe -m game.main)
Tests (never open a visible window):
  python -m game.main --offscreen 3440x1440 --shot out.png [--hud] [--pos X,Z] [--yaw DEG] [--pitch DEG]
  python -m game.main --offscreen 3440x1440 --measure 5
  python -m game.main --offscreen 3440x1440 --bench
"""
from __future__ import annotations

import argparse
import dataclasses
import math
import statistics
import sys
import time

import numpy as np
import pyglet
from pyglet import gl
from pyglet.math import Mat4

from game import camera as cam_mod
from game import config, gpu, world
from game.renderer import Renderer, Settings

SENSITIVITY = 0.0022
WALK, SPRINT, FLY, FLY_SPRINT = 2.4, 7.5, 14.0, 60.0


def fmt_int(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def parse_overrides(text: str | None) -> dict:
    """'density=1.0,frustum=0' -> typed values for Settings fields."""
    out = {}
    if not text:
        return out
    fields = {f.name: f for f in dataclasses.fields(Settings)}
    for part in text.split(","):
        key, _, val = part.partition("=")
        key = key.strip()
        if key not in fields:
            raise SystemExit(f"--set: unknown setting '{key}' (options: {', '.join(fields)})")
        kind = fields[key].type
        out[key] = (val.strip().lower() in ("1", "true", "yes", "on")) if kind in (bool, "bool") else \
            (int(val) if kind in (int, "int") else float(val))
    return out


class Game:
    def __init__(self, args):
        self.args = args
        self.offscreen = None
        config_gl = pyglet.gl.Config(major_version=4, minor_version=6, double_buffer=True, depth_size=0,
                                     forward_compatible=True)
        if args.offscreen:
            w, h = (int(v) for v in args.offscreen.lower().split("x"))
            self.offscreen = (w, h)
            self.window = pyglet.window.Window(width=64, height=64, visible=False, config=config_gl)
        else:
            self.window = pyglet.window.Window(fullscreen=True, vsync=False, caption="Teste de Grama", config=config_gl)
            self.window.set_exclusive_mouse(True)
        self.vsync = False
        self.window_size = (w, h) if self.offscreen else self.window.get_framebuffer_size()
        self.renderer = Renderer(*self.window_size)

        self.st = Settings(**parse_overrides(args.set))
        self.cam = cam_mod.Camera()
        self.cam.yaw = math.radians(self.st.sun_az + 50.0)
        self.cam.pitch = math.radians(-4.0)
        self.time = args.time if args.time is not None else 6.0
        self.keys = pyglet.window.key.KeyStateHandler()
        self.window.push_handlers(self.keys)
        self.window.push_handlers(self)

        self.paused = False
        self.show_hud = True
        self.stats = None
        self.fps = 0.0
        self.frame = 0
        self.exit_code = 0
        self._build_hud()

    # ---------- HUD ----------
    def _build_hud(self):
        self.batch = pyglet.graphics.Batch()
        back, front = pyglet.graphics.Group(order=0), pyglet.graphics.Group(order=1)
        self.panel = pyglet.shapes.Rectangle(0, 0, 1, 1, color=(10, 12, 10), batch=self.batch, group=back)
        self.panel.opacity = 175
        self.label = pyglet.text.Label("", font_name="Consolas", font_size=13, color=(228, 235, 222, 255),
                                       x=0, y=0, anchor_y="top", multiline=True, width=900,
                                       batch=self.batch, group=front)
        self.menu_shade = pyglet.shapes.Rectangle(0, 0, 1, 1, color=(8, 10, 8))
        self.menu_shade.opacity = 200
        self.menu_batch = pyglet.graphics.Batch()
        self.menu = pyglet.text.Label("", font_name="Segoe UI", font_size=18, color=(235, 240, 230, 255),
                                      anchor_x="center", anchor_y="center", multiline=True, width=1200,
                                      batch=self.menu_batch)
        self.menu.set_style("align", "center")
        self._hud_text = None

    def hud_text(self) -> str:
        st, s = self.st, self.stats
        on = lambda b: "ligado" if b else "desligado"          # noqa: E731
        lines = [f"TESTE DE GRAMA {config.VERSION}   {self.fps:6.0f} fps  ({1000 / max(self.fps, 1e-6):5.2f} ms)"]
        if s:
            g = s["gpu_ms"]
            lines += [
                f"GPU  culling {g['cull']:.2f} ms · chão {g['ground']:.2f} · grama {g['grass']:.2f} · céu {g['sky']:.2f}",
                f"Tiles de 2 m na tela: {fmt_int(s['tiles'])} de {fmt_int(world.GRID * world.GRID)}",
                f"Lâminas: perto {fmt_int(s['blades'][0])} · meio {fmt_int(s['blades'][1])} · longe {fmt_int(s['blades'][2])}"
                f"  =  {fmt_int(s['total'])}",
                f"Triângulos de grama: {fmt_int(s['triangles'])}" + ("   (CORTADO: faltou espaço no buffer)" if s["clamped"] else ""),
            ]
        lines += [
            f"Densidade {st.density:.2f}x ({fmt_int(int(512 * st.density))} lâminas/m² perto) · distância {st.max_dist:.0f} m",
            f"[1] frustum culling {on(st.frustum)}   [2] LOD {on(st.lod)}   [3] vento {on(st.wind_on)}",
            f"[4] cores de LOD {on(st.debug)}   [5] wireframe {on(st.wire)}   [6] vsync {on(self.vsync)}",
            "- = densidade   [ ] distância   , . sol   F voar   Shift correr   C agachar   H esconde isto   Esc menu",
        ]
        return "\n".join(lines)

    def layout_hud(self, w: int, h: int):
        s = max(0.7, h / 1440)
        pad = int(24 * s)
        text = self.hud_text()
        if text != self._hud_text:
            self._hud_text = text
            self.label.text = text
        self.label.font_size = 13 * s
        self.label.width = int(1000 * s)
        self.label.x, self.label.y = pad + 12 * s, h - pad - 10 * s
        self.panel.x, self.panel.y = pad, h - pad - self.label.content_height - 20 * s
        self.panel.width, self.panel.height = self.label.content_width + 24 * s, self.label.content_height + 20 * s
        self.menu.font_size = 18 * s
        self.menu.x, self.menu.y = w // 2, h // 2
        self.menu.width = int(1200 * s)
        self.menu_shade.width, self.menu_shade.height = w, h

    def draw_overlay(self, w: int, h: int):
        gl.glViewport(0, 0, w, h)
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
        hw, hh = (w, h) if self.offscreen else (self.window.width, self.window.height)
        self.window.projection = Mat4.orthogonal_projection(0, hw, 0, hh, -255, 255)
        self.layout_hud(hw, hh)
        if self.show_hud or self.args.hud:
            self.batch.draw()
        if self.paused:
            self.menu.text = ("PAUSADO\n\nWASD anda · mouse olha · Shift corre · C agacha · F voa (Espaço sobe, C desce)\n"
                              "1 frustum culling · 2 LOD · 3 vento · 4 cores de LOD · 5 wireframe · 6 vsync\n"
                              "- e = densidade · [ e ] distância da grama · , e . sol · H esconde o painel\n\n"
                              "Esc continua · Q sai")
            self.menu_shade.draw()
            self.menu_batch.draw()
        gl.glDisable(gl.GL_BLEND)

    # ---------- frame ----------
    def draw_frame(self, refresh_stats: bool):
        r = self.renderer
        r.render(self.cam, self.st, self.time)
        r.resolve(to_window=not self.offscreen)
        if refresh_stats:
            self.stats = r.read_stats()

    def on_draw(self):
        self.frame += 1
        refresh = self.show_hud and self.frame % 12 == 0
        self.draw_frame(refresh)
        w, h = self.renderer.size
        self.draw_overlay(w, h)

    def tick(self, dt: float):
        self.fps += (1.0 / max(dt, 1e-4) - self.fps) * min(1.0, dt * 4.0)
        if self.paused:
            return
        self.time += dt
        c, k = self.cam, pyglet.window.key
        kk = self.keys
        speed = (FLY_SPRINT if kk[k.LSHIFT] else FLY) if c.fly else (SPRINT if kk[k.LSHIFT] else WALK)
        fwd = np.array([math.cos(c.yaw), 0.0, math.sin(c.yaw)])
        right = np.array([-fwd[2], 0.0, fwd[0]])
        if c.fly:
            fwd = c.forward()
        move = fwd * (kk[k.W] - kk[k.S]) + right * (kk[k.D] - kk[k.A])
        n = np.linalg.norm(move)
        if n > 0:
            c.pos += move / n * speed * dt
        lim = world.WALK_LIMIT
        c.pos[0] = min(max(c.pos[0], -lim), lim)
        c.pos[2] = min(max(c.pos[2], -lim), lim)
        ground = world.terrain_height(c.pos[0], c.pos[2])
        if c.fly:
            c.pos[1] += (kk[k.SPACE] - kk[k.C]) * speed * dt
            c.pos[1] = max(c.pos[1], ground + 0.3)
        else:
            eye = cam_mod.EYE_CROUCH if kk[k.C] else cam_mod.EYE_STAND
            c.pos[1] += (ground + eye - c.pos[1]) * min(1.0, dt * 12.0)

    # ---------- input ----------
    def on_mouse_motion(self, x, y, dx, dy):
        if self.paused:
            return
        c = self.cam
        c.yaw += dx * SENSITIVITY
        c.pitch = min(max(c.pitch + dy * SENSITIVITY, -1.5), 1.5)

    def on_key_press(self, symbol, modifiers):
        k, st = pyglet.window.key, self.st
        if symbol == k.ESCAPE:
            self.paused = not self.paused
            self.window.set_exclusive_mouse(not self.paused)
            return pyglet.event.EVENT_HANDLED
        if self.paused:
            if symbol == k.Q:
                self.window.close()
            return pyglet.event.EVENT_HANDLED
        if symbol == k._1:
            st.frustum = not st.frustum
        elif symbol == k._2:
            st.lod = not st.lod
        elif symbol == k._3:
            st.wind_on = not st.wind_on
        elif symbol == k._4:
            st.debug = not st.debug
        elif symbol == k._5:
            st.wire = not st.wire
        elif symbol == k._6:
            self.vsync = not self.vsync
            self.window.set_vsync(self.vsync)
        elif symbol == k.H:
            self.show_hud = not self.show_hud
        elif symbol == k.F:
            self.cam.fly = not self.cam.fly
        elif symbol in (k.MINUS, k.NUM_SUBTRACT):
            st.density = max(0.05, st.density / 1.25)
        elif symbol in (k.EQUAL, k.PLUS, k.NUM_ADD):
            st.density = min(1.0, st.density * 1.25)
        elif symbol == k.BRACKETLEFT:
            st.max_dist = max(40.0, st.max_dist / 1.2)
        elif symbol == k.BRACKETRIGHT:
            st.max_dist = min(440.0, st.max_dist * 1.2)
        elif symbol == k.COMMA:
            st.sun_elev = max(4.0, st.sun_elev - 4.0)
        elif symbol == k.PERIOD:
            st.sun_elev = min(85.0, st.sun_elev + 4.0)
        return pyglet.event.EVENT_HANDLED

    def run(self):
        pyglet.clock.schedule(self.tick)
        pyglet.app.run(interval=0)
        return self.exit_code

    # ---------- hidden tests ----------
    def apply_view(self):
        a, c = self.args, self.cam
        if a.pos:
            x, z = (float(v) for v in a.pos.split(","))
            c.place_on_ground(x, z)
        if a.eye is not None:
            c.pos[1] = world.terrain_height(c.pos[0], c.pos[2]) + a.eye
        if a.yaw is not None:
            c.yaw = math.radians(a.yaw)
        if a.pitch is not None:
            c.pitch = math.radians(a.pitch)

    def walk_path(self, t: float):
        """Deterministic camera path for measuring: walk, turn the head, always standing."""
        c = self.cam
        x, z = -30.0 + 2.2 * t, 12.0 * math.sin(t * 0.35)
        c.place_on_ground(x, z)
        c.yaw = math.radians(self.st.sun_az + 50.0 + 45.0 * math.sin(t * 0.3))
        c.pitch = math.radians(-4.0 + 6.0 * math.sin(t * 0.21))

    def measure(self, seconds: float, label: str = "") -> dict:
        r = self.renderer
        w, h = self.renderer.size
        t = 0.0
        cpu, gpu_t = [], {n: [] for n in r.TIMER_NAMES}
        end = time.perf_counter() + seconds
        warm = 8
        while time.perf_counter() < end:
            self.walk_path(t)
            self.time = t
            t += 1 / 60
            t0 = time.perf_counter()
            self.draw_frame(False)
            gl.glFinish()
            dt = time.perf_counter() - t0
            if warm:
                warm -= 1
                continue
            cpu.append(dt)
            for n in r.TIMER_NAMES:
                gpu_t[n].append(r.gpu_ms[n])
        stats = r.read_stats()
        med = statistics.median(cpu)
        p95 = sorted(cpu)[int(len(cpu) * 0.95)]
        return {"label": label, "w": w, "h": h, "frames": len(cpu), "median_ms": med * 1000, "p95_ms": p95 * 1000,
                "fps": 1 / med, "fps_p95": 1 / p95, "gpu": {n: statistics.median(v) for n, v in gpu_t.items()},
                "stats": stats}

    @staticmethod
    def print_measure(m: dict):
        s, g = m["stats"], m["gpu"]
        print(f"{m['label'] or 'medição':26s} {m['w']}x{m['h']}  {m['frames']:4d} quadros  mediana {m['median_ms']:6.2f} ms "
              f"({m['fps']:5.0f} fps)  p95 {m['p95_ms']:6.2f} ms ({m['fps_p95']:5.0f} fps)")
        print(f"{'':26s} GPU ms: culling {g['cull']:.2f} · chão {g['ground']:.2f} · grama {g['grass']:.2f} · céu {g['sky']:.2f}"
              f"   tiles {fmt_int(s['tiles'])}  lâminas {fmt_int(s['total'])}"
              f" ({fmt_int(s['blades'][0])}/{fmt_int(s['blades'][1])}/{fmt_int(s['blades'][2])})"
              f"  triângulos {fmt_int(s['triangles'])}" + ("  [CORTADO pelo limite do buffer]" if s["clamped"] else ""))

    def run_bench(self) -> int:
        base = dataclasses.replace(self.st)
        # 1) the full field with everything on, and the cost of asking for more
        # 2) the same smaller field (60 m, density 0.3) with each technique off, so nothing hits the buffer limit
        small = {"max_dist": 60.0, "density": 0.3}
        configs = [
            ("campo todo, tudo ligado", {}),
            ("densidade maxima 1.0", {"density": 1.0}),
            ("distancia 400 m", {"max_dist": 400.0}),
            ("60 m, tudo ligado", dict(small)),
            ("60 m, sem frustum culling", dict(small, frustum=False)),
            ("60 m, sem LOD", dict(small, lod=False)),
            ("60 m, forca bruta", dict(small, frustum=False, lod=False)),
        ]
        results = []
        for name, over in configs:
            self.st = dataclasses.replace(base, **over)
            m = self.measure(self.args.measure or 3.0, name)
            self.print_measure(m)
            results.append(m)
        self.st = base
        ok = results[0]["median_ms"] <= 1000 / 60
        print(f"\nPadrão a 60 fps (16,7 ms): {'OK' if ok else 'ABAIXO'}")
        return 0 if ok else 1

    def run_offscreen(self) -> int:
        self.apply_view()
        result = 0
        if self.args.bench:
            result = self.run_bench()
        elif self.args.measure:
            m = self.measure(self.args.measure)
            self.print_measure(m)
            result = 0 if m["median_ms"] <= 1000 / 60 else 1
        if self.args.shot:
            self.apply_view()
            for _ in range(5):                      # let the GPU timers settle
                self.draw_frame(False)
                gl.glFinish()
            self.draw_frame(True)
            self.fps = 1000.0 / max(self.stats["gpu_ms"]["cull"] + self.stats["gpu_ms"]["ground"]
                                    + self.stats["gpu_ms"]["grass"] + self.stats["gpu_ms"]["sky"], 1e-3)
            w, h = self.renderer.size
            self.draw_overlay(w, h)
            gpu.write_png(self.args.shot, self.renderer.read_pixels())
            print(f"saved {self.args.shot}")
        self.window.close()
        return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Teste de Grama")
    ap.add_argument("--offscreen", "--fora-da-tela", dest="offscreen", help="render to a WxH image, no window")
    ap.add_argument("--shot", help="save a PNG (with --offscreen)")
    ap.add_argument("--measure", type=float, help="seconds of frame timing (with --offscreen)")
    ap.add_argument("--bench", action="store_true", help="compare the techniques on/off (with --offscreen)")
    ap.add_argument("--hud", action="store_true", help="draw the HUD in the shot")
    ap.add_argument("--pos", help="x,z of the camera")
    ap.add_argument("--eye", type=float, help="camera height above the ground in meters")
    ap.add_argument("--yaw", type=float, help="degrees, 0 looks towards +X")
    ap.add_argument("--pitch", type=float, help="degrees")
    ap.add_argument("--time", type=float, help="animation time in seconds (wind and clouds)")
    ap.add_argument("--set", help="settings override, e.g. density=1.0,frustum=0")
    args = ap.parse_args(argv)
    game = Game(args)
    if args.offscreen:
        return game.run_offscreen()
    return game.run()


if __name__ == "__main__":
    sys.exit(main())
