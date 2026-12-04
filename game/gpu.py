"""Small raw-OpenGL helpers (programs, buffers, queries, PNG output). pyglet only gives us the context."""
from __future__ import annotations

import ctypes
import struct
import zlib

import numpy as np
from pyglet import gl


class ShaderError(RuntimeError):
    pass


def _info_log(obj, get_iv, get_log) -> str:
    n = gl.GLint(0)
    get_iv(obj, gl.GL_INFO_LOG_LENGTH, ctypes.byref(n))
    buf = ctypes.create_string_buffer(max(n.value, 1))
    get_log(obj, n.value, None, buf)
    return buf.value.decode(errors="replace")


def compile_program(stages: dict[int, str], name: str) -> int:
    prog = gl.glCreateProgram()
    shaders = []
    for kind, src in stages.items():
        sh = gl.glCreateShader(kind)
        data = src.encode()
        buf = ctypes.create_string_buffer(data)
        ptr = ctypes.cast(ctypes.pointer(ctypes.pointer(buf)), ctypes.POINTER(ctypes.POINTER(gl.GLchar)))
        length = gl.GLint(len(data))
        gl.glShaderSource(sh, 1, ptr, ctypes.byref(length))
        gl.glCompileShader(sh)
        ok = gl.GLint(0)
        gl.glGetShaderiv(sh, gl.GL_COMPILE_STATUS, ctypes.byref(ok))
        if not ok.value:
            raise ShaderError(f"{name}: shader failed to compile:\n{_info_log(sh, gl.glGetShaderiv, gl.glGetShaderInfoLog)}")
        gl.glAttachShader(prog, sh)
        shaders.append(sh)
    gl.glLinkProgram(prog)
    ok = gl.GLint(0)
    gl.glGetProgramiv(prog, gl.GL_LINK_STATUS, ctypes.byref(ok))
    if not ok.value:
        raise ShaderError(f"{name}: link failed:\n{_info_log(prog, gl.glGetProgramiv, gl.glGetProgramInfoLog)}")
    for sh in shaders:
        gl.glDetachShader(prog, sh)
        gl.glDeleteShader(sh)
    return prog


def create_buffer(size: int, target: int = gl.GL_SHADER_STORAGE_BUFFER, usage: int = gl.GL_DYNAMIC_DRAW) -> int:
    b = gl.GLuint(0)
    gl.glGenBuffers(1, ctypes.byref(b))
    gl.glBindBuffer(target, b.value)
    gl.glBufferData(target, size, None, usage)
    return b.value


def write_buffer(buf: int, target: int, array: np.ndarray, offset: int = 0):
    gl.glBindBuffer(target, buf)
    gl.glBufferSubData(target, offset, array.nbytes, array.ctypes.data_as(ctypes.c_void_p))


def read_buffer(buf: int, target: int, count: int, dtype=np.uint32) -> np.ndarray:
    out = np.zeros(count, dtype=dtype)
    gl.glBindBuffer(target, buf)
    gl.glGetBufferSubData(target, 0, out.nbytes, out.ctypes.data_as(ctypes.c_void_p))
    return out


def create_queries(n: int) -> list[int]:
    arr = (gl.GLuint * n)()
    gl.glGenQueries(n, arr)
    return list(arr)


def query_result_ms(q: int):
    """GPU time of a finished GL_TIME_ELAPSED query in milliseconds, or None if it is not ready yet."""
    ready = gl.GLint(0)
    gl.glGetQueryObjectiv(q, gl.GL_QUERY_RESULT_AVAILABLE, ctypes.byref(ready))
    if not ready.value:
        return None
    ns = gl.GLuint64(0)
    gl.glGetQueryObjectui64v(q, gl.GL_QUERY_RESULT, ctypes.byref(ns))
    return ns.value / 1e6


def write_png(path: str, rgb: np.ndarray):
    """rgb: HxWx3 uint8, first row on top. Plain PNG writer, no dependency."""
    h, w, _ = rgb.shape
    rows = np.concatenate([np.zeros((h, 1), np.uint8), np.ascontiguousarray(rgb).reshape(h, w * 3)], axis=1)

    def chunk(tag: bytes, data: bytes) -> bytes:
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(rows.tobytes(), 3)) + chunk(b"IEND", b""))
    with open(path, "wb") as f:
        f.write(png)
