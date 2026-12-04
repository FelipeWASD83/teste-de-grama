"""All GLSL of the grass test (OpenGL 4.6 core).

Pipeline per frame, everything decided on the GPU:
  1. CULL_TILES   one thread per 2 m tile: frustum + distance cull, picks how many blades the tile keeps
                  (LOD thinning) and appends the tile to a list. The list length is the indirect dispatch size.
  2. CULL_BLADES  one workgroup per surviving tile: rebuilds each blade from its hash, culls it (distance,
                  thinning rank, frustum sphere), chooses the mesh LOD and appends it to that LOD's instance
                  list (one global atomic per workgroup and LOD, not per blade).
  3. FINALIZE     clamps the counts to the buffer capacity.
  4. one glMultiDrawArraysIndirect draws the three LOD meshes; the vertex shader builds the blade from
     gl_VertexID (no vertex buffer at all) and the instance buffer (16 bytes per blade).
"""
from __future__ import annotations

from game import world

HEADER = """#version 460 core
#define TILE @TILE@
#define GRID @GRID@
#define NMAX @NMAX@
#define CAP @CAP@u
#define SEG0 @SEG0@
"""
for _k, _v in (("@TILE@", repr(world.TILE)), ("@GRID@", str(world.GRID)), ("@NMAX@", str(world.NMAX)),
               ("@CAP@", str(world.CAP)), ("@SEG0@", str(world.SEG0))):
    HEADER = HEADER.replace(_k, _v)

# ----------------------------------------------------------------------------------------------------------
COMMON = """
const float PI = 3.14159265359;

layout(std140, binding = 0) uniform Frame {
    mat4 uViewProj;
    mat4 uInvViewProj;
    vec4 uCam;        // xyz camera, w time
    vec4 uPlanes[6];  // frustum planes (left, right, bottom, top, near, unused)
    vec4 uSun;        // xyz direction to the sun, w exposure
    vec4 uP0;         // maxDist, lodNear, lodFalloff, density
    vec4 uP1;         // wind, lodMesh1 distance, lodMesh2 distance, blade height scale
    vec4 uP2;         // flag frustum culling, flag LOD, flag debug colours, flag wind
    vec4 uP3;         // res x, res y, seed, fog density
};

uint pcg(uint v) {
    uint s = v * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}
float rnd(uint seed, uint k) { return float(pcg(seed + k * 0x9E3779B9u)) * (1.0 / 4294967296.0); }
float hash2(ivec2 p) {
    return float(pcg(uint(p.x) * 1597334677u ^ (uint(p.y) * 3812015801u + 0x68E31DA4u))) * (1.0 / 4294967296.0);
}
float vnoise(vec2 p) {
    ivec2 i = ivec2(floor(p));
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash2(i), hash2(i + ivec2(1, 0)), f.x),
               mix(hash2(i + ivec2(0, 1)), hash2(i + ivec2(1, 1)), f.x), f.y);
}

// Must match world.terrain_height in Python.
float terrainH(vec2 p) {
    return 2.4 * sin(p.x * 0.0113 + 1.3) * sin(p.y * 0.0137 + 0.7)
         + 1.3 * sin(p.x * 0.0271 + p.y * 0.0213 + 2.0)
         + 0.45 * sin(p.x * 0.0613 - p.y * 0.0527 + 0.4);
}
vec3 terrainN(vec2 p) {
    const float e = 0.6;
    float hx = terrainH(p + vec2(e, 0.0)) - terrainH(p - vec2(e, 0.0));
    float hz = terrainH(p + vec2(0.0, e)) - terrainH(p - vec2(0.0, e));
    return normalize(vec3(-hx, 2.0 * e, -hz));
}

// Slow patches shared by blades and ground so the far ground matches the blades.
float fieldNoise(vec2 p) { return 0.65 * vnoise(p) + 0.35 * vnoise(p * 2.7 + 11.3); }

float bladeHeight(uint seed, vec2 p) {
    float nf = fieldNoise(p * 0.035);
    return (0.28 + 0.42 * nf + 0.22 * rnd(seed, 5u)) * uP1.w;
}

// Fraction of blades that survive at distance d (mirror of world.lod_keep).
float lodKeep(float d) {
    if (uP2.y < 0.5) return 1.0;
    return max(pow(uP0.y / max(d, uP0.y), uP0.z), 1.0 / 512.0);
}
"""

# ----------------------------------------------------------------------------------------------------------
CULL_TILES = HEADER + COMMON + """
layout(local_size_x = 64) in;
layout(std430, binding = 1) buffer Ctrl { uint ctrl[]; };
layout(std430, binding = 3) buffer Tiles { uint tiles[]; };

void main() {
    uint id = gl_GlobalInvocationID.x;
    if (id >= uint(GRID * GRID)) return;
    uint tx = id % uint(GRID);
    uint tz = id / uint(GRID);
    vec2 c = (vec2(float(tx), float(tz)) + 0.5 - 0.5 * float(GRID)) * TILE;
    float H = 1.0 * uP1.w;
    vec3 center = vec3(c.x, terrainH(c) + 0.5 * H, c.y);
    vec3 ext = vec3(0.5 * TILE + 0.5, 0.5 * H + 0.45, 0.5 * TILE + 0.5);   // margins: slope and wind sway

    float dmin = length(max(abs(uCam.xyz - center) - ext, 0.0));
    if (dmin > uP0.x) return;
    if (uP2.x > 0.5) {
        for (int k = 0; k < 5; k++) {
            vec3 n = uPlanes[k].xyz;
            if (dot(n, center) + dot(abs(n), ext) + uPlanes[k].w < 0.0) return;
        }
    }
    float keep = lodKeep(dmin);
    uint count = min(uint(ceil(float(NMAX) * keep * uP0.w)), uint(NMAX));
    if (count == 0u) return;
    uint slot = atomicAdd(ctrl[0], 1u);       // ctrl[0] is also the x size of the indirect dispatch
    tiles[slot] = id | (count << 18);
}
"""

# ----------------------------------------------------------------------------------------------------------
CULL_BLADES = HEADER + COMMON + """
layout(local_size_x = 64) in;
layout(std430, binding = 1) buffer Ctrl { uint ctrl[]; };
layout(std430, binding = 2) buffer Inst { uvec4 inst[]; };
layout(std430, binding = 3) buffer Tiles { uint tiles[]; };

shared uint sCount[3];
shared uint sBase[3];

void main() {
    uint packedTile = tiles[gl_WorkGroupID.x];
    uint tile = packedTile & 0x3FFFFu;
    uint count = packedTile >> 18;
    uint lid = gl_LocalInvocationID.x;
    vec2 origin = (vec2(float(tile % uint(GRID)), float(tile / uint(GRID))) - 0.5 * float(GRID)) * TILE;
    uint gseed = uint(uP3.z) * 0x27D4EB2Fu;

    for (uint base = 0u; base < count; base += 64u) {
        if (lid < 3u) sCount[lid] = 0u;
        barrier();

        uint i = base + lid;
        int lod = -1;
        uint slot = 0u;
        uvec4 outv = uvec4(0u);
        if (i < count) {
            uint seed = pcg(tile * 2048u + i + gseed);
            vec2 p = origin + vec2(rnd(seed, 0u), rnd(seed, 1u)) * TILE;
            vec3 pos = vec3(p.x, terrainH(p), p.y);
            float hgt = bladeHeight(seed, p);
            float dist = length(pos + vec3(0.0, 0.3, 0.0) - uCam.xyz);
            float keep = lodKeep(dist);
            float rank = (float(i) + 0.5) / float(NMAX);
            bool vis = dist < uP0.x && rank < keep * uP0.w;
            if (vis && uP2.x > 0.5) {
                float ws = min(pow(1.0 / keep, 0.6), 20.0);
                vec3 c = pos + vec3(0.0, 0.5 * hgt, 0.0);
                float rad = 0.9 * hgt + 0.015 * ws + 0.1;      // sway and width margin
                for (int k = 0; k < 5; k++) {
                    if (dot(uPlanes[k].xyz, c) + uPlanes[k].w < -rad) { vis = false; break; }
                }
            }
            if (vis) {
                lod = 0;
                if (uP2.y > 0.5) lod = dist < uP1.y ? 0 : (dist < uP1.z ? 1 : 2);
                slot = atomicAdd(sCount[lod], 1u);
                outv = uvec4(floatBitsToUint(pos.x), floatBitsToUint(pos.y), floatBitsToUint(pos.z), seed);
            }
        }
        barrier();
        if (lid < 3u && sCount[lid] > 0u) sBase[lid] = atomicAdd(ctrl[5u + 4u * lid], sCount[lid]);
        barrier();
        if (lod >= 0) {
            uint idx = sBase[lod] + slot;
            if (idx < CAP) inst[uint(lod) * CAP + idx] = outv;
        }
        barrier();
    }
}
"""

FINALIZE = HEADER + """
layout(local_size_x = 1) in;
layout(std430, binding = 1) buffer Ctrl { uint ctrl[]; };
void main() {
    uint flags = 0u;
    uint n0 = ctrl[5];
    uint n1 = ctrl[9];
    uint n2 = ctrl[13];
    ctrl[17] = n0;                               // real counts, before clamping
    ctrl[18] = n1;
    ctrl[19] = n2;
    if (n0 > CAP) { ctrl[5] = CAP; flags |= 1u; }
    if (n1 > CAP) { ctrl[9] = CAP; flags |= 2u; }
    if (n2 > CAP) { ctrl[13] = CAP; flags |= 4u; }
    ctrl[16] = flags;
}
"""

# ----------------------------------------------------------------------------------------------------------
# Shading shared by grass, ground and sky.
LIGHT = """
const vec3 SUN_COL = vec3(1.0, 0.90, 0.74) * 3.0;
const vec3 SKY_AMB = vec3(0.17, 0.26, 0.42);
const vec3 GROUND_BOUNCE = vec3(0.10, 0.085, 0.045);

vec3 skyBase(vec3 d) {
    float e = clamp(d.y, 0.0, 1.0);
    vec3 horizon = vec3(0.62, 0.74, 0.90);
    vec3 zenith = vec3(0.10, 0.26, 0.62);
    vec3 c = mix(horizon, zenith, pow(e, 0.45));
    float s = max(dot(d, uSun.xyz), 0.0);
    c += vec3(1.0, 0.70, 0.42) * (0.30 * pow(s, 5.0) + 0.9 * pow(s, 90.0));
    return c;
}

float cloudDensity(vec2 P) {
    vec2 q = P * 0.00042 + vec2(uCam.w * 0.0035, uCam.w * 0.0012);
    float n = 0.55 * vnoise(q) + 0.28 * vnoise(q * 2.1 + 3.7) + 0.13 * vnoise(q * 4.3 + 9.1) + 0.06 * vnoise(q * 8.7);
    return smoothstep(0.50, 0.80, n / 1.02);
}
// Clouds are a plane at 1800 m; the shadow on the field uses the same plane along the sun direction.
float cloudShadow(vec3 wp) {
    vec2 P = wp.xz + uSun.xz / max(uSun.y, 0.2) * 1800.0;
    return 1.0 - 0.55 * cloudDensity(P);
}

vec3 grassAlbedo(vec2 p, float t, float r, float detail) {
    float dry = clamp(fieldNoise(p * 0.012 + 7.0) * 1.35 - 0.30 + (r - 0.5) * 0.35, 0.0, 1.0);
    dry = dry * dry;
    vec3 green = mix(vec3(0.035, 0.115, 0.016), vec3(0.20, 0.36, 0.05), t);
    vec3 straw = mix(vec3(0.13, 0.10, 0.03), vec3(0.52, 0.41, 0.12), t);
    float clump = vnoise(p * 0.9) * 0.6 + vnoise(p * 3.1 + 4.0) * 0.4;       // tufts about a meter wide
    float v = mix(1.0, 0.70 + 0.65 * clump + (r - 0.5) * 0.25, detail);
    return mix(green, straw, dry) * v;
}

vec3 applyFog(vec3 col, vec3 V, float dist) {
    // V points from the surface to the camera
    float f = 1.0 - exp(-dist * uP3.w);
    vec3 d = normalize(vec3(-V.x, max(-V.y, 0.04), -V.z));
    return mix(col, skyBase(d), f);
}

vec3 finish(vec3 c) {
    c *= uSun.w;
    c = (c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14);   // ACES fit (Narkowicz)
    return pow(clamp(c, 0.0, 1.0), vec3(1.0 / 2.2));
}
"""

# ----------------------------------------------------------------------------------------------------------
GRASS_VS = HEADER + COMMON + """
layout(std430, binding = 2) readonly buffer Inst { uvec4 inst[]; };
layout(location = 0) out vec3 vWorld;
layout(location = 1) out vec3 vNormal;
layout(location = 2) out vec3 vRight;
layout(location = 3) out vec4 vMisc;       // t along the blade, side (-1..1), tint random, distance
layout(location = 4) flat out int vLod;

void main() {
    int lod = gl_DrawID;
    int segs = lod == 0 ? SEG0 : (lod == 1 ? 2 : 1);
    uvec4 d = inst[uint(gl_BaseInstance + gl_InstanceID)];
    vec3 pos = vec3(uintBitsToFloat(d.x), uintBitsToFloat(d.y), uintBitsToFloat(d.z));
    uint seed = d.w;

    // triangle strip: rows of (left, right), then the tip as the last vertex
    bool tip = gl_VertexID == 2 * segs;
    int row = tip ? segs : (gl_VertexID >> 1);
    float side = tip ? 0.0 : float(gl_VertexID & 1) * 2.0 - 1.0;
    float t = float(row) / float(segs);

    float hgt = bladeHeight(seed, pos.xz);
    float yaw = rnd(seed, 1u) * 2.0 * PI;
    vec2 dir = vec2(cos(yaw), sin(yaw));
    float lean = 0.12 + 0.5 * rnd(seed, 2u);
    float dist = length(pos - uCam.xyz);
    float keep = lodKeep(dist);
    float ws = min(pow(1.0 / keep, 0.6), 20.0);          // thinned blades get wider so the field keeps its mass
    float width = (0.015 + 0.012 * rnd(seed, 3u)) * ws;
    float taper = 1.0 - pow(t, 1.6);

    // wind: a travelling gust, value noise drifting with it and a per-blade flutter
    vec2 wdir = vec2(0.8, 0.6);
    float tm = uCam.w;
    float gust = 0.5 + 0.5 * sin(dot(pos.xz, wdir) * 0.05 - tm * 1.0 + 2.5 * vnoise(pos.xz * 0.02));
    float nz = 0.6 * vnoise(pos.xz * 0.035 - wdir * tm * 1.5) + 0.4 * vnoise(pos.xz * 0.11 - wdir * tm * 2.3 + 5.0);
    float wind = uP2.w * uP1.x * (0.15 * gust + 0.85 * nz);
    float flutter = sin(tm * 3.7 + rnd(seed, 4u) * 6.2832 + dot(pos.xz, vec2(0.9, 1.3)));
    float tt = t * t;
    vec2 off = wdir * (wind * 0.45 * hgt + flutter * 0.03 * hgt * uP2.w) * tt;

    // the player pushes the grass away
    vec2 away = pos.xz - uCam.xz;
    float ad = length(away);
    float push = (1.0 - smoothstep(0.2, 1.6, ad)) * (1.0 - smoothstep(1.5, 3.0, uCam.y - pos.y));
    off += (ad > 0.001 ? away / ad : vec2(0.0)) * push * 0.6 * hgt * tt;

    vec2 lat = dir * (lean * hgt * tt) + off;
    float h0 = hgt * t;
    float lmax = 0.85 * h0;
    float ll = length(lat);
    if (ll > lmax && ll > 0.0) lat *= lmax / ll;          // never longer than the blade
    float y = sqrt(max(h0 * h0 - dot(lat, lat), 0.0001));
    vec3 c = vec3(pos.x + lat.x, pos.y + y, pos.z + lat.y);

    // widen the blade towards the camera when it is seen edge-on (reads as a fuller field)
    vec3 right = vec3(-dir.y, 0.0, dir.x);
    vec3 V = normalize(uCam.xyz - c);
    vec2 vh = normalize(V.xz + vec2(1e-5));
    vec3 vr = vec3(-vh.y, 0.0, vh.x);
    float sgn = dot(vr, right) >= 0.0 ? 1.0 : -1.0;
    float edge = 1.0 - abs(dot(dir, vh));
    right = normalize(mix(right, vr * sgn, edge * 0.55));

    vec3 wpos = c + right * (side * 0.5 * width * taper);

    float dl = 2.0 * lean * hgt * t;
    vec3 T = normalize(vec3(dir.x * dl, hgt, dir.y * dl));

    vWorld = wpos;
    vNormal = normalize(cross(right, T));
    vRight = right;
    vMisc = vec4(t, side, rnd(seed, 6u), dist);
    vLod = lod;
    gl_Position = uViewProj * vec4(wpos, 1.0);
}
"""

GRASS_FS = HEADER + COMMON + LIGHT + """
layout(location = 0) in vec3 vWorld;
layout(location = 1) in vec3 vNormal;
layout(location = 2) in vec3 vRight;
layout(location = 3) in vec4 vMisc;
layout(location = 4) flat in int vLod;
layout(location = 0) out vec4 oColor;

void main() {
    float t = vMisc.x, side = vMisc.y, tintR = vMisc.z, dist = vMisc.w;
    vec3 V = normalize(uCam.xyz - vWorld);
    vec3 N = normalize(vNormal + vRight * side * 0.45);        // round the flat strip
    if (dot(N, V) < 0.0) N = -N;
    vec3 Nl = normalize(mix(N, vec3(0.0, 1.0, 0.0), 0.4));
    vec3 L = uSun.xyz;
    float cs = cloudShadow(vWorld);

    vec3 albedo = grassAlbedo(vWorld.xz, t, tintR, 1.0 - smoothstep(25.0, 140.0, dist));
    float ao = mix(0.16, 1.0, pow(t, 0.7));
    float wrap = clamp(dot(Nl, L) * 0.5 + 0.5, 0.0, 1.0);
    float diff = wrap * wrap;
    float trans = pow(clamp(dot(-V, L), 0.0, 1.0), 3.0) * (0.35 + 0.65 * t);   // sun shining through the blade
    vec3 sun = SUN_COL * cs;
    vec3 amb = mix(GROUND_BOUNCE, SKY_AMB, Nl.y * 0.5 + 0.5);
    vec3 col = albedo * (sun * (diff * 0.9 + trans * 0.9) + amb * ao);
    vec3 H = normalize(L + V);
    col += sun * (pow(max(dot(N, H), 0.0), 40.0) * 0.16 * t);

    if (uP2.z > 0.5) {
        vec3 dbg = vLod == 0 ? vec3(1.0, 0.1, 0.1) : (vLod == 1 ? vec3(0.1, 1.0, 0.1) : vec3(0.2, 0.3, 1.0));
        col = mix(col, dbg * (0.25 + 0.75 * t), 0.7);
    }
    col = applyFog(col, V, dist);
    oColor = vec4(finish(col), 1.0);
}
"""

# ----------------------------------------------------------------------------------------------------------
GROUND_VS = HEADER + COMMON + """
#define RINGS 160
#define SECT 256
#define GROUND_R 6000.0
layout(location = 0) out vec3 vWorld;

void main() {
    int q = gl_VertexID / 6;
    int c = gl_VertexID % 6;
    int ring = q / SECT;
    int sec = q % SECT;
    int cr = (c == 1 || c == 4 || c == 5) ? 1 : 0;
    int cs = (c == 2 || c == 3 || c == 5) ? 1 : 0;
    float rr = float(ring + cr) / float(RINGS);
    float radius = GROUND_R * rr * rr * rr;               // dense near the camera, sparse at the horizon
    float ang = float(sec + cs) / float(SECT) * 2.0 * PI;
    vec2 xz = uCam.xz + radius * vec2(cos(ang), sin(ang));
    vWorld = vec3(xz.x, terrainH(xz), xz.y);
    gl_Position = uViewProj * vec4(vWorld, 1.0);
}
"""

GROUND_FS = HEADER + COMMON + LIGHT + """
layout(location = 0) in vec3 vWorld;
layout(location = 0) out vec4 oColor;

void main() {
    vec3 toCam = uCam.xyz - vWorld;
    float dist = length(toCam);
    vec3 V = toCam / dist;
    vec3 N = normalize(mix(terrainN(vWorld.xz), vec3(0.0, 1.0, 0.0), 0.45));
    vec3 L = uSun.xyz;

    // Near: dark soil under the blades. Far: the average colour of the blades (the real blades fade out).
    vec3 soil = vec3(0.09, 0.062, 0.035);
    vec3 avg = grassAlbedo(vWorld.xz, 0.50, 0.5, 0.0);
    float cover = smoothstep(2.0, 40.0, dist);
    float streak = vnoise(vWorld.xz * vec2(2.2, 0.9)) * 0.5 + vnoise(vWorld.xz * 0.35) * 0.5;
    streak = mix(streak, 0.5, smoothstep(40.0, 600.0, dist));
    vec3 albedo = mix(soil, avg * (0.78 + 0.5 * streak), cover);
    float ao = mix(0.22, 0.9, cover);

    float wrap = clamp(dot(N, L) * 0.5 + 0.5, 0.0, 1.0);
    vec3 sun = SUN_COL * cloudShadow(vWorld);
    vec3 amb = mix(GROUND_BOUNCE, SKY_AMB, N.y * 0.5 + 0.5);
    vec3 col = albedo * (sun * wrap * wrap * 0.9 + amb * ao);
    col = applyFog(col, V, dist);
    oColor = vec4(finish(col), 1.0);
}
"""

# ----------------------------------------------------------------------------------------------------------
SKY_VS = HEADER + COMMON + """
layout(location = 0) out vec2 vNdc;
void main() {
    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    vNdc = p * 2.0 - 1.0;
    gl_Position = vec4(vNdc, 0.0, 1.0);       // reversed Z: 0 is the far plane
}
"""

SKY_FS = HEADER + COMMON + LIGHT + """
layout(location = 0) in vec2 vNdc;
layout(location = 0) out vec4 oColor;

void main() {
    vec4 w = uInvViewProj * vec4(vNdc, 1.0, 1.0);
    vec3 dir = normalize(w.xyz / w.w - uCam.xyz);
    vec3 col = skyBase(dir);
    if (dir.y > 0.01) {
        vec2 P = uCam.xz + dir.xz / dir.y * 1800.0;
        float dens = cloudDensity(P) * smoothstep(0.01, 0.16, dir.y);
        float lit = cloudDensity(P + uSun.xz / max(uSun.y, 0.2) * 260.0);
        vec3 cloud = mix(vec3(1.0, 0.96, 0.90) * 1.15, vec3(0.50, 0.55, 0.64), clamp(lit * 1.3, 0.0, 1.0));
        col = mix(col, cloud, dens * 0.92);
    }
    col += (hash2(ivec2(gl_FragCoord.xy)) - 0.5) * (1.0 / 255.0);     // dither the gradient
    oColor = vec4(finish(col), 1.0);
}
"""
