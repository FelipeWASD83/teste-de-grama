"""First-person camera: matrices (reversed-Z, infinite far plane) and frustum planes."""
from __future__ import annotations

import math

import numpy as np

from game import world

NEAR = 0.12
EYE_STAND = 1.70
EYE_CROUCH = 0.55


class Camera:
    def __init__(self):
        self.pos = np.array([0.0, 0.0, 0.0])
        self.yaw = 0.0           # 0 looks towards +X
        self.pitch = 0.0
        self.fov = math.radians(60.0)    # vertical
        self.fly = False
        self.crouch = False
        self.place_on_ground(0.0, 0.0)

    def place_on_ground(self, x: float, z: float):
        self.pos[:] = (x, world.terrain_height(x, z) + EYE_STAND, z)

    def forward(self) -> np.ndarray:
        cp = math.cos(self.pitch)
        return np.array([cp * math.cos(self.yaw), math.sin(self.pitch), cp * math.sin(self.yaw)])

    def view_matrix(self) -> np.ndarray:
        f = self.forward()
        r = np.cross(f, [0.0, 1.0, 0.0])
        r /= np.linalg.norm(r)
        u = np.cross(r, f)
        m = np.eye(4)
        m[0, :3], m[1, :3], m[2, :3] = r, u, -f
        m[:3, 3] = -m[:3, :3] @ self.pos
        return m

    def proj_matrix(self, aspect: float) -> np.ndarray:
        f = 1.0 / math.tan(self.fov / 2.0)
        m = np.zeros((4, 4))
        m[0, 0] = f / aspect
        m[1, 1] = f
        m[2, 3] = NEAR           # reversed Z with infinite far: ndc.z = near / distance
        m[3, 2] = -1.0
        return m

    def matrices(self, aspect: float):
        vp = self.proj_matrix(aspect) @ self.view_matrix()
        return vp, np.linalg.inv(vp)


def frustum_planes(vp: np.ndarray) -> np.ndarray:
    """Left, right, bottom, top, near (normalised, normal pointing inside) + one empty plane."""
    r0, r1, r2, r3 = vp
    planes = [r3 + r0, r3 - r0, r3 + r1, r3 - r1, r3 - r2]
    out = np.zeros((6, 4))
    for i, p in enumerate(planes):
        out[i] = p / np.linalg.norm(p[:3])
    return out
