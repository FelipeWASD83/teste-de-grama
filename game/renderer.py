"""GPU-driven grass renderer: compute culling + indirect draw, MSAA, reversed-Z, GPU timers."""
from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass

import numpy as np
from pyglet import gl

from game import camera as cam_mod
from game import gpu, shaders, world


@dataclass
class Settings:
    density: float = 1.0          # 1.0 = all 512 blades per m2 up close
    max_dist: float = 250.0       # blades beyond this are not drawn; the ground paints the field from there
    lod_near: float = 8.0         # full density up to here, thinning from here on
    lod_falloff: float = 1.6      # how fast the density drops with distance
    lod1: float = 14.0            # mesh LOD1 (2 segments) from here
    lod2: float = 45.0            # mesh LOD2 (a single triangle) from here
    wind: float = 1.0
    height_scale: float = 1.0
    frustum: bool = True          # tile and blade frustum culling
    lod: bool = True              # distance thinning + mesh LODs
    debug: bool = False           # tint each mesh LOD (red, green, blue)
    wire: bool = False
    wind_on: bool = True
    sun_elev: float = 36.0        # degrees
    sun_az: float = 25.0
    exposure: float = 1.0
    fog: float = 0.0009
    seed: int = 1

    def sun_dir(self) -> np.ndarray:
        e, a = math.radians(self.sun_elev), math.radians(self.sun_az)
        return np.array([math.cos(e) * math.cos(a), math.sin(e), math.cos(e) * math.sin(a)])


class Renderer:
    SAMPLES = 4
    TIMER_NAMES = ("cull", "ground", "grass", "sky")

    def __init__(self, width: int, height: int):
        self.size = (width, height)
        stages = {
            "cull_tiles": {gl.GL_COMPUTE_SHADER: shaders.CULL_TILES},
            "cull_blades": {gl.GL_COMPUTE_SHADER: shaders.CULL_BLADES},
            "finalize": {gl.GL_COMPUTE_SHADER: shaders.FINALIZE},
            "grass": {gl.GL_VERTEX_SHADER: shaders.GRASS_VS, gl.GL_FRAGMENT_SHADER: shaders.GRASS_FS},
            "ground": {gl.GL_VERTEX_SHADER: shaders.GROUND_VS, gl.GL_FRAGMENT_SHADER: shaders.GROUND_FS},
            "sky": {gl.GL_VERTEX_SHADER: shaders.SKY_VS, gl.GL_FRAGMENT_SHADER: shaders.SKY_FS},
        }
        self.prog = {name: gpu.compile_program(s, name) for name, s in stages.items()}

        vao = gl.GLuint(0)
        gl.glGenVertexArrays(1, ctypes.byref(vao))
        self.vao = vao.value
        gl.glBindVertexArray(self.vao)

        ssbo, ubo = gl.GL_SHADER_STORAGE_BUFFER, gl.GL_UNIFORM_BUFFER
        self.frame_ubo = gpu.create_buffer(96 * 4, ubo)
        self.ctrl = gpu.create_buffer(20 * 4, ssbo)
        self.instances = gpu.create_buffer(3 * world.CAP * 16, ssbo)
        self.tiles = gpu.create_buffer(world.GRID * world.GRID * 4, ssbo)
        tpl = np.zeros(20, np.uint32)
        tpl[0:4] = (0, 1, 1, 0)
        for k in range(3):
            tpl[4 + 4 * k:8 + 4 * k] = (world.VERTS[k], 0, 0, k * world.CAP)
        self.ctrl_template = tpl

        self.queries = [gpu.create_queries(len(self.TIMER_NAMES)) for _ in range(3)]
        self.query_ready = [False] * 3
        self.query_set = 0
        self.gpu_ms = {n: 0.0 for n in self.TIMER_NAMES}

        self.msaa_fbo = self.resolve_fbo = 0
        self._rbs: list[int] = []
        self.resolve_tex = 0
        self.resize(width, height)

    # ---------- framebuffers ----------
    def resize(self, width: int, height: int):
        self.size = (width, height)
        for rb in self._rbs:
            gl.glDeleteRenderbuffers(1, ctypes.byref(gl.GLuint(rb)))
        if self.msaa_fbo:
            gl.glDeleteFramebuffers(1, ctypes.byref(gl.GLuint(self.msaa_fbo)))
            gl.glDeleteFramebuffers(1, ctypes.byref(gl.GLuint(self.resolve_fbo)))
            gl.glDeleteTextures(1, ctypes.byref(gl.GLuint(self.resolve_tex)))
        rbs = (gl.GLuint * 2)()
        gl.glGenRenderbuffers(2, rbs)
        self._rbs = list(rbs)
        gl.glBindRenderbuffer(gl.GL_RENDERBUFFER, rbs[0])
        gl.glRenderbufferStorageMultisample(gl.GL_RENDERBUFFER, self.SAMPLES, gl.GL_RGBA8, width, height)
        gl.glBindRenderbuffer(gl.GL_RENDERBUFFER, rbs[1])
        gl.glRenderbufferStorageMultisample(gl.GL_RENDERBUFFER, self.SAMPLES, gl.GL_DEPTH_COMPONENT32F, width, height)
        fbo = gl.GLuint(0)
        gl.glGenFramebuffers(1, ctypes.byref(fbo))
        self.msaa_fbo = fbo.value
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.msaa_fbo)
        gl.glFramebufferRenderbuffer(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0, gl.GL_RENDERBUFFER, rbs[0])
        gl.glFramebufferRenderbuffer(gl.GL_FRAMEBUFFER, gl.GL_DEPTH_ATTACHMENT, gl.GL_RENDERBUFFER, rbs[1])
        if gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER) != gl.GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError("MSAA framebuffer is incomplete")

        tex = gl.GLuint(0)
        gl.glGenTextures(1, ctypes.byref(tex))
        self.resolve_tex = tex.value
        gl.glBindTexture(gl.GL_TEXTURE_2D, self.resolve_tex)
        gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGBA8, width, height, 0, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, None)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR)
        fbo2 = gl.GLuint(0)
        gl.glGenFramebuffers(1, ctypes.byref(fbo2))
        self.resolve_fbo = fbo2.value
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.resolve_fbo)
        gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0, gl.GL_TEXTURE_2D, self.resolve_tex, 0)
        if gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER) != gl.GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError("resolve framebuffer is incomplete")
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, 0)

    # ---------- per-frame data ----------
    def _frame_data(self, cam: cam_mod.Camera, st: Settings, t: float) -> np.ndarray:
        w, h = self.size
        vp, inv = cam.matrices(w / h)
        fr = np.zeros(96, np.float32)
        fr[0:16] = vp.T.flatten()
        fr[16:32] = inv.T.flatten()
        fr[32:35] = cam.pos
        fr[35] = t
        fr[36:60] = cam_mod.frustum_planes(vp).flatten()
        fr[60:63] = st.sun_dir()
        fr[63] = st.exposure
        fr[64:68] = (st.max_dist, st.lod_near, st.lod_falloff, st.density)
        fr[68:72] = (st.wind, st.lod1, st.lod2, st.height_scale)
        fr[72:76] = (1.0 if st.frustum else 0.0, 1.0 if st.lod else 0.0, 1.0 if st.debug else 0.0,
                     1.0 if st.wind_on else 0.0)
        fr[76:80] = (w, h, st.seed, st.fog)
        return fr

    def _collect_timers(self):
        old = (self.query_set + 1) % 3          # the set issued two frames ago
        if self.query_ready[old]:
            vals = [gpu.query_result_ms(q) for q in self.queries[old]]
            if all(v is not None for v in vals):
                self.gpu_ms = dict(zip(self.TIMER_NAMES, vals))
                self.query_ready[old] = False

    # ---------- the frame ----------
    def render(self, cam: cam_mod.Camera, st: Settings, t: float):
        """Draw the world into the MSAA framebuffer."""
        w, h = self.size
        self._collect_timers()
        qs = self.queries[self.query_set]
        ssbo, ubo = gl.GL_SHADER_STORAGE_BUFFER, gl.GL_UNIFORM_BUFFER

        gpu.write_buffer(self.frame_ubo, ubo, self._frame_data(cam, st, t))
        gpu.write_buffer(self.ctrl, ssbo, self.ctrl_template)
        gl.glBindBufferBase(ubo, 0, self.frame_ubo)
        gl.glBindBufferBase(ssbo, 1, self.ctrl)
        gl.glBindBufferBase(ssbo, 2, self.instances)
        gl.glBindBufferBase(ssbo, 3, self.tiles)
        gl.glBindVertexArray(self.vao)

        # 1-3: culling on the GPU
        gl.glBeginQuery(gl.GL_TIME_ELAPSED, qs[0])
        gl.glUseProgram(self.prog["cull_tiles"])
        gl.glDispatchCompute((world.GRID * world.GRID + 63) // 64, 1, 1)
        gl.glMemoryBarrier(gl.GL_SHADER_STORAGE_BARRIER_BIT | gl.GL_COMMAND_BARRIER_BIT)
        gl.glUseProgram(self.prog["cull_blades"])
        gl.glBindBuffer(gl.GL_DISPATCH_INDIRECT_BUFFER, self.ctrl)
        gl.glDispatchComputeIndirect(0)
        gl.glMemoryBarrier(gl.GL_SHADER_STORAGE_BARRIER_BIT)
        gl.glUseProgram(self.prog["finalize"])
        gl.glDispatchCompute(1, 1, 1)
        gl.glMemoryBarrier(gl.GL_SHADER_STORAGE_BARRIER_BIT | gl.GL_COMMAND_BARRIER_BIT)
        gl.glEndQuery(gl.GL_TIME_ELAPSED)

        # drawing
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.msaa_fbo)
        gl.glViewport(0, 0, w, h)
        gl.glClipControl(gl.GL_LOWER_LEFT, gl.GL_ZERO_TO_ONE)
        gl.glEnable(gl.GL_DEPTH_TEST)
        gl.glDepthFunc(gl.GL_GEQUAL)
        gl.glDepthMask(gl.GL_TRUE)
        gl.glClearDepth(0.0)
        gl.glClear(gl.GL_DEPTH_BUFFER_BIT)
        gl.glDisable(gl.GL_CULL_FACE)
        gl.glDisable(gl.GL_BLEND)

        gl.glBeginQuery(gl.GL_TIME_ELAPSED, qs[1])
        gl.glUseProgram(self.prog["ground"])
        gl.glDrawArrays(gl.GL_TRIANGLES, 0, 160 * 256 * 6)
        gl.glEndQuery(gl.GL_TIME_ELAPSED)

        gl.glBeginQuery(gl.GL_TIME_ELAPSED, qs[2])
        gl.glUseProgram(self.prog["grass"])
        if st.wire:
            gl.glPolygonMode(gl.GL_FRONT_AND_BACK, gl.GL_LINE)
        gl.glBindBuffer(gl.GL_DRAW_INDIRECT_BUFFER, self.ctrl)
        gl.glMultiDrawArraysIndirect(gl.GL_TRIANGLE_STRIP, ctypes.c_void_p(16), 3, 16)
        gl.glPolygonMode(gl.GL_FRONT_AND_BACK, gl.GL_FILL)
        gl.glEndQuery(gl.GL_TIME_ELAPSED)

        gl.glBeginQuery(gl.GL_TIME_ELAPSED, qs[3])
        gl.glUseProgram(self.prog["sky"])
        gl.glDrawArrays(gl.GL_TRIANGLES, 0, 3)
        gl.glEndQuery(gl.GL_TIME_ELAPSED)

        self.query_ready[self.query_set] = True
        self.query_set = (self.query_set + 1) % 3

        # leave the state the way pyglet expects it
        gl.glUseProgram(0)
        gl.glDisable(gl.GL_DEPTH_TEST)
        gl.glClipControl(gl.GL_LOWER_LEFT, gl.GL_NEGATIVE_ONE_TO_ONE)

    def resolve(self, to_window: bool):
        """Resolve MSAA. to_window: blit to the window's framebuffer; otherwise to the resolve texture."""
        w, h = self.size
        gl.glBindFramebuffer(gl.GL_READ_FRAMEBUFFER, self.msaa_fbo)
        gl.glBindFramebuffer(gl.GL_DRAW_FRAMEBUFFER, 0 if to_window else self.resolve_fbo)
        gl.glBlitFramebuffer(0, 0, w, h, 0, 0, w, h, gl.GL_COLOR_BUFFER_BIT, gl.GL_NEAREST)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, 0 if to_window else self.resolve_fbo)

    def read_pixels(self) -> np.ndarray:
        """RGB of the resolve texture, first row on top."""
        w, h = self.size
        gl.glBindFramebuffer(gl.GL_READ_FRAMEBUFFER, self.resolve_fbo)
        gl.glPixelStorei(gl.GL_PACK_ALIGNMENT, 1)
        buf = np.zeros(w * h * 3, np.uint8)
        gl.glReadPixels(0, 0, w, h, gl.GL_RGB, gl.GL_UNSIGNED_BYTE, buf.ctypes.data_as(ctypes.c_void_p))
        return buf.reshape(h, w, 3)[::-1]

    # ---------- statistics ----------
    def read_stats(self) -> dict:
        """Blocks until the GPU is done with the frame, so call it rarely (HUD) or after timing."""
        c = gpu.read_buffer(self.ctrl, gl.GL_SHADER_STORAGE_BUFFER, 20)
        counts = [int(c[5]), int(c[9]), int(c[13])]
        raw = [int(c[17]), int(c[18]), int(c[19])]
        tris = sum(counts[k] * (world.VERTS[k] - 2) for k in range(3))
        return {"tiles": int(c[0]), "blades": counts, "raw": raw, "clamped": int(c[16]) != 0,
                "total": sum(counts), "triangles": tris, "gpu_ms": dict(self.gpu_ms)}
