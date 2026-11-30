// GPU ray-marcher for the 3D water view.
//
// Same camera model, sampling convention, shading and background as the CPU
// path in smoke_renderer.cpp (updateWaterFromVolume), executed as a fragment
// shader over the view texture.  The water density and solid mask are
// uploaded as 3D textures; the result is rendered straight into m_waterTex
// through a framebuffer, so the rest of the UI is unchanged.

#include "smoke_renderer.h"
#include "gl_volume_functions.h"

#ifdef __APPLE__
  #define GL_SILENCE_DEPRECATION
  #include <OpenGL/gl3.h>
#elif defined(_WIN32)
  #define WIN32_LEAN_AND_MEAN
  #define NOMINMAX
  #include <windows.h>
  #include <GL/gl.h>
#else
  #include <GL/gl.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

namespace gl3 = smoke_gl3;

const char* kWaterVolumeVert = R"GLSL(
#version 150 core
void main() {
    // Fullscreen triangle from the vertex id; no vertex buffer needed.
    vec2 p = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
    gl_Position = vec4(p, 0.0, 1.0);
}
)GLSL";

const char* kWaterVolumeFrag = R"GLSL(
#version 150 core
out vec4 fragColor;

uniform vec2  uResolution;
uniform vec3  uBoxHalf;      // half extents of the view box (hx, hy, hz)
uniform vec3  uCam;          // (camDist, fovScale, zoom)
uniform vec2  uYawPitch;     // radians
uniform vec3  uActiveMin;    // active data bounds in box-local units
uniform vec3  uActiveMax;
uniform float uStep;
uniform float uIso;
uniform float uSigmaScale;
uniform float uAlpha;
uniform ivec3 uMode;         // (surfaceMode, darkTheme, hasData)
uniform vec3  uBgA;
uniform vec3  uBgB;
uniform sampler3D uVolume;
uniform sampler3D uSolid;
uniform sampler3D uSdf;      // SDF solids: signed distance in cells at the grid nodes
uniform int uHasSdf;
uniform vec3 uSolidClipMin;  // SDF solids are drawn inside this box only (the tank's interior, in q)
uniform vec3 uSolidClipMax;
uniform float uSolidAlpha;   // 1: the solids' glass layers are drawn; 0: left out (another pass draws the solids)

vec3 rotateInv(vec3 v) {
    float cy = cos(uYawPitch.x), sy = sin(uYawPitch.x);
    float cp = cos(uYawPitch.y), sp = sin(uYawPitch.y);
    return vec3(cy * v.x + sy * sp * v.y - sy * cp * v.z,
                cp * v.y + sp * v.z,
                sy * v.x - cy * sp * v.y + cy * cp * v.z);
}

vec3 localToUnit(vec3 p) {
    return (p + uBoxHalf) / max(vec3(1e-6), 2.0 * uBoxHalf);
}

// Mirrors the CPU sampler: q in [0,1] maps onto cell indices 0..n-1.
vec3 unitToTexel(vec3 q, vec3 size) {
    q = clamp(q, vec3(0.0), vec3(1.0));
    return (q * (size - 1.0) + 0.5) / size;
}

float sampleVolume(vec3 q) {
    vec3 size = vec3(textureSize(uVolume, 0));
    return max(0.0, texture(uVolume, unitToTexel(q, size)).r);
}

bool sampleSolid(vec3 q) {
    vec3 size = vec3(textureSize(uSolid, 0));
    return texture(uSolid, unitToTexel(q, size)).r > 0.001;
}

// Solid at q for the march, given the SDF value s there (cells).  Within a
// cell of an SDF solid the SDF alone decides: the mask marks the cells a
// solid covers whole, read at the nearest cell, and the drawn surface (a
// B-spline of the node SDF) lies up to 0.02 cells inside the true one, so a
// point on it could read "solid" from the mask wherever the wall runs along
// cell faces.  The water seen through a glass wall then took its normal from
// the wall in one pixel and from the density in the next: a hatched band
// along the wall's outline (user frame of 2026-11-19).
bool solidAt(vec3 q, float s) {
    if (uHasSdf != 0 && s < 1.0) return s < 0.0;
    return sampleSolid(q);
}

// Cells per unit of q along each axis (q = 0..1 spans the cell centres).
vec3 cellsPerQ() {
    return max(vec3(1.0), vec3(textureSize(uVolume, 0)) - 1.0);
}

// SDF solids (plan row 5).  The water texel convention puts cell c's centre at
// q (n - 1); node m lies half a cell before cell m's centre, so node
// coordinate = q (n - 1) + 0.5 (the solid lines up with the water drawn).
float sampleSdf(vec3 q) {
    if (uHasSdf == 0) return 1.0e3;
    vec3 size = vec3(textureSize(uSdf, 0));            // nodes = cells + 1
    vec3 tc = (clamp(q, vec3(0.0), vec3(1.0)) * (size - 2.0) + 1.0) / size;
    return texture(uSdf, tc).r;
}

// The solids' surface drawn smooth (2026-11-19): a cubic B-spline of the node
// SDF from 8 trilinear taps [Sigg, Hadwiger 2005].  The trilinear SDF's zero
// set has a facet in every cell where the distance is not linear (the sharp
// rim of a pipe's end face showed cell-sized steps); the B-spline is smooth,
// exact for a linear field, and thins a 2-cell wall by about 0.02 cells.
float sampleSdfSmooth(vec3 q) {
    if (uHasSdf == 0) return 1.0e3;
    vec3 size = vec3(textureSize(uSdf, 0));
    vec3 c = clamp(q, vec3(0.0), vec3(1.0)) * (size - 2.0) + 0.5;   // node index
    vec3 i = floor(c);
    vec3 f = c - i;
    vec3 f2 = f * f, f3 = f2 * f;
    vec3 w0 = (1.0 - 3.0 * f + 3.0 * f2 - f3) / 6.0;
    vec3 w1 = (4.0 - 6.0 * f2 + 3.0 * f3) / 6.0;
    vec3 w2 = (1.0 + 3.0 * f + 3.0 * f2 - 3.0 * f3) / 6.0;
    vec3 w3 = f3 / 6.0;
    vec3 g0 = w0 + w1, g1 = w2 + w3;
    vec3 h0 = (i - 1.0 + w1 / g0 + 0.5) / size;
    vec3 h1 = (i + 1.0 + w3 / g1 + 0.5) / size;
    float t000 = texture(uSdf, vec3(h0.x, h0.y, h0.z)).r, t100 = texture(uSdf, vec3(h1.x, h0.y, h0.z)).r;
    float t010 = texture(uSdf, vec3(h0.x, h1.y, h0.z)).r, t110 = texture(uSdf, vec3(h1.x, h1.y, h0.z)).r;
    float t001 = texture(uSdf, vec3(h0.x, h0.y, h1.z)).r, t101 = texture(uSdf, vec3(h1.x, h0.y, h1.z)).r;
    float t011 = texture(uSdf, vec3(h0.x, h1.y, h1.z)).r, t111 = texture(uSdf, vec3(h1.x, h1.y, h1.z)).r;
    return g0.z * (g0.y * (g0.x * t000 + g1.x * t100) + g1.y * (g0.x * t010 + g1.x * t110))
         + g1.z * (g0.y * (g0.x * t001 + g1.x * t101) + g1.y * (g0.x * t011 + g1.x * t111));
}

// The SDF the march decides inside / outside by: the smooth one within 0.75
// cells of the surface (where the two differ), the trilinear one beyond.
bool outsideSolidClip(vec3 q) {
    return any(lessThan(q, uSolidClipMin)) || any(greaterThan(q, uSolidClipMax));
}

float sdfAt(vec3 q) {
    // Outside the tank's interior nothing is solid for the march (a glass whose base was thickened to 2 cells
    // reaches below the tank floor and showed as a slab under it).  The SDF itself is not cut there: its
    // gradient gives the walls' normals down to the floor.
    if (outsideSolidClip(q)) return 1.0e3;
    float s = sampleSdf(q);
    return (abs(s) < 0.75) ? sampleSdfSmooth(q) : s;
}

// The smooth surface's normal (shading of the solid's layers).
vec3 sdfGradientSmooth(vec3 q) {
    vec3 size = vec3(textureSize(uSdf, 0));
    vec3 eps = 0.5 / max(vec3(2.0), size - 2.0);   // half a cell
    return vec3(sampleSdfSmooth(q + vec3(eps.x, 0.0, 0.0)) - sampleSdfSmooth(q - vec3(eps.x, 0.0, 0.0)),
                sampleSdfSmooth(q + vec3(0.0, eps.y, 0.0)) - sampleSdfSmooth(q - vec3(0.0, eps.y, 0.0)),
                sampleSdfSmooth(q + vec3(0.0, 0.0, eps.z)) - sampleSdfSmooth(q - vec3(0.0, 0.0, eps.z)));
}

vec3 sdfGradient(vec3 q) {
    vec3 size = vec3(textureSize(uSdf, 0));
    vec3 eps = 1.0 / max(vec3(2.0), size - 2.0);   // one cell: smooth across the trilinear cells
    return vec3(sampleSdf(q + vec3(eps.x, 0.0, 0.0)) - sampleSdf(q - vec3(eps.x, 0.0, 0.0)),
                sampleSdf(q + vec3(0.0, eps.y, 0.0)) - sampleSdf(q - vec3(0.0, eps.y, 0.0)),
                sampleSdf(q + vec3(0.0, 0.0, eps.z)) - sampleSdf(q - vec3(0.0, 0.0, eps.z)));
}

// One pixel's width at ray distance t, in cells (the shell's edge is
// antialiased over it).
float footprintCells(float t) {
    vec3 c = cellsPerQ();
    float cells = max(c.x, max(c.y, c.z));
    return max(0.02, t * 2.0 * uCam.y / (max(1e-3, uCam.x) * max(1.0, uResolution.y)) * cells);
}

// A surface of the solid where the ray crosses it: a light, translucent
// glass-like layer (more opaque at grazing angles), so the water inside a
// glass or behind an obstacle stays visible.  Exits are fainter than entries.
vec4 solidShade(vec3 q, vec3 d, vec3 lightDir, bool dark, float strength) {
    vec3 n = sdfGradientSmooth(q);
    n = (dot(n, n) > 1e-12) ? normalize(n) : -d;
    if (dot(n, d) > 0.0) n = -n;
    float ndl = clamp(dot(n, lightDir), 0.0, 1.0);
    float rim = pow(clamp(1.0 - abs(dot(n, d)), 0.0, 1.0), 2.0);
    float spec = pow(clamp(dot(reflect(-lightDir, n), -d), 0.0, 1.0), 24.0);
    vec3 base = dark ? vec3(0.66, 0.70, 0.76) : vec3(0.58, 0.62, 0.68);
    vec3 c = base * (0.50 + 0.50 * ndl) + vec3(0.35 * spec) + vec3(0.20 * rim);
    float a = clamp(0.18 + 0.55 * rim + 0.25 * spec, 0.0, 0.92) * strength;
    return vec4(clamp(c, 0.0, 1.0), a);
}

void addLayer(inout vec3 c, inout float a, vec4 layer) {
    c += (1.0 - a) * layer.a * layer.rgb;
    a += (1.0 - a) * layer.a;
}

// Water beside a solid (2026-11-19): within kWallBand cells of a wall the
// density is also read kWallBand cells out along the wall's normal, on the
// same side, and the larger value counts.  Cut cells hold few particles and
// covered cells none, so the raw density fades into a wall; read from the
// open liquid, the water's surface reaches the wall and meets it at a right
// angle, and liquid on the far side of a wall is never read.  qOff returns
// where the value came from (the surface normal is taken there).
const float kWallBand = 1.5;
float waterAt(vec3 q, float s, out vec3 qOff) {
    float raw = sampleVolume(q);
    qOff = q;
    if (uHasSdf == 0 || s >= kWallBand) return raw;
    vec3 g = sdfGradient(q);
    float gl = length(g);
    if (gl < 1e-6) return raw;
    vec3 qo = q + (g / gl) * (kWallBand - s) / cellsPerQ();
    float off = sampleVolume(qo);
    if (off <= raw) return raw;
    qOff = qo;
    return off;
}

// The lit water surface colour (surface view) for a normal facing the viewer.
vec3 waterShade(vec3 normal, vec3 d, vec3 lightDir, vec3 viewLight, bool dark) {
    float ndl = clamp(dot(normal, lightDir), 0.0, 1.0);
    float rim = pow(clamp(1.0 - abs(dot(normal, d)), 0.0, 1.0), 2.0);
    float spec = pow(clamp(dot(normal, viewLight), 0.0, 1.0), 18.0);
    if (dark) {
        return vec3(0.08 + 0.16 * ndl + 0.12 * rim + 0.22 * spec,
                    0.26 + 0.32 * ndl + 0.12 * rim + 0.18 * spec,
                    0.52 + 0.36 * ndl + 0.14 * rim + 0.20 * spec);
    }
    return vec3(0.36 + 0.16 * ndl + 0.08 * rim + 0.18 * spec,
                0.52 + 0.20 * ndl + 0.08 * rim + 0.16 * spec,
                0.72 + 0.18 * ndl + 0.10 * rim + 0.18 * spec);
}

// Water too thin for the surface threshold lying on a solid (a film under a
// cell: the stream running over a sphere at 2 L/s is about 2 mm, 0.13 cells,
// thick at the default grid): drawn as a wet layer on the solid's surface at
// qs, from the water within 1.5 cells along the outward normal n (the raster
// is the water's share of the open space, about half the film's thickness in
// cells there, less where the lookup reaches covered cells, which hold no
// water).  A stray particle or two (about 0.007 there) stays under it.
vec4 filmLayer(vec3 qs, vec3 n, vec3 d, vec3 lightDir, vec3 viewLight, bool dark) {
    vec3 cq = 1.0 / cellsPerQ();
    float film = 0.5 * (sampleVolume(qs + n * 0.5 * cq) + sampleVolume(qs + n * cq) + sampleVolume(qs + n * 1.5 * cq));
    float wet = smoothstep(0.01, 0.05, film);
    if (wet <= 0.0) return vec4(0.0);
    vec3 m = (dot(n, d) > 0.0) ? -n : n;
    return vec4(waterShade(m, d, lightDir, viewLight, dark), 0.85 * wet);
}

vec3 sampleGradient(vec3 q) {
    vec3 size = vec3(textureSize(uVolume, 0));
    vec3 eps = 1.0 / max(vec3(2.0), size - 1.0);
    float gx = sampleVolume(q + vec3(eps.x, 0.0, 0.0)) - sampleVolume(q - vec3(eps.x, 0.0, 0.0));
    float gy = sampleVolume(q + vec3(0.0, eps.y, 0.0)) - sampleVolume(q - vec3(0.0, eps.y, 0.0));
    float gz = sampleVolume(q + vec3(0.0, 0.0, eps.z)) - sampleVolume(q - vec3(0.0, 0.0, eps.z));
    return vec3(gx, gy, gz) / max(vec3(1e-6), 2.0 * uBoxHalf);
}

bool intersectAabb(vec3 o, vec3 d, vec3 bmin, vec3 bmax, out float tmin, out float tmax) {
    tmin = 0.0;
    tmax = 1e30;
    for (int axis = 0; axis < 3; ++axis) {
        float oa = o[axis], da = d[axis], lo = bmin[axis], hi = bmax[axis];
        if (abs(da) < 1e-8) {
            if (oa < lo || oa > hi) return false;
            continue;
        }
        float t0 = (lo - oa) / da;
        float t1 = (hi - oa) / da;
        if (t0 > t1) { float tmp = t0; t0 = t1; t1 = tmp; }
        tmin = max(tmin, t0);
        tmax = min(tmax, t1);
        if (tmax < tmin) return false;
    }
    return tmax > tmin;
}

void main() {
    // Row 0 of the texture is the top of the view (ImGui draws uv (0,0) at the top-left).
    float px = (2.0 * gl_FragCoord.x / uResolution.x - 1.0) * (uResolution.x / max(1.0, uResolution.y));
    float py = 1.0 - 2.0 * gl_FragCoord.y / uResolution.y;
    float tBg = 1.0 - gl_FragCoord.y / uResolution.y;
    vec3 color = mix(uBgA, uBgB, clamp(tBg, 0.0, 1.0));

    if (uMode.z == 0) {
        fragColor = vec4(color, 1.0);
        return;
    }

    float camDist = uCam.x, fovScale = uCam.y, zoom = uCam.z;
    vec3 o = rotateInv(vec3(0.0, 0.0, -camDist / zoom));
    vec3 d = normalize(rotateInv(normalize(vec3(px * fovScale, py * fovScale, camDist))));
    vec3 lightDir = normalize(vec3(-0.45, 0.72, 0.53));
    vec3 viewLight = vec3(0.0, 0.0, 1.0);
    bool dark = (uMode.y != 0);
    bool surfaceMode = (uMode.x != 0);

    float tmin, tmax;
    if (intersectAabb(o, d, uActiveMin, uActiveMax, tmin, tmax)) {
        float t = max(0.0, tmin);
        float stepCells = uStep * max(1.0, max(cellsPerQ().x, max(cellsPerQ().y, cellsPerQ().z)));
        // SDF solids: translucent layers met in front of the water, front to
        // back.  A pass through the solid is drawn when the ray leaves it: its
        // entry surface, the absorption along its exact length inside (thick
        // parts and grazing views read darker, so a wall's inner and outer
        // surfaces both show; at most 35 %) and its exit surface, all weighed
        // by the pass's depth against the pixel's width (an antialiased edge);
        // a ray that passes the surface within half a pixel draws the part of
        // a layer it covers.
        vec3 shellC = vec3(0.0);
        float shellA = 0.0;
        float s0 = sdfAt(localToUnit(o + d * t));
        bool inSeg = s0 < 0.0;
        vec4 segEntry = vec4(0.0);
        vec4 segFilm = vec4(0.0);     // water too thin for a surface on the entry surface (surface view)
        float segMin = min(0.0, s0);
        float tEntry = t;
        float cellsPerUnit = stepCells / max(1e-6, uStep);
        float t1 = t, s1 = 1.0e3, t2 = t, s2 = 1.0e3;   // the last two samples outside (closest approach)
        bool out1 = false, out2 = false;
        // volume mode
        vec3 accum = vec3(0.0);
        float accumA = 0.0;
        float firstSurfaceT = -1.0;
        // surface mode
        bool hit = false;
        bool hitWall = false;     // the water's surface there is the solid's (the ray left the solid into water)
        vec3 hitQ = vec3(0.0);
        vec3 hitOff = vec3(0.0);
        float prevT = t;
        bool prevValid = false;
        // the solid's body: a pale tint that grows with the path inside it (up to 60 %), so a thick wall seen
        // along its height reads as glass, not as a dark gap between the water and the wall's far surface
        vec3 absorbTint = dark ? vec3(0.50, 0.54, 0.60) : vec3(0.62, 0.66, 0.72);
        bool prevOutClip = outsideSolidClip(localToUnit(o + d * t));
        for (int i = 0; i < 2048; ++i) {
            if (t >= tmax) break;
            if (!surfaceMode && accumA >= 0.995) break;
            vec3 q = localToUnit(o + d * t);
            float s = sdfAt(q);
            bool inSdf = s < 0.0;
            bool exitWater = false;
            // The ray leaves the tank's interior (the box the solids are drawn in) between the last sample and
            // this one while it is inside a solid: the pass through the solid ends on the box's face, fully
            // covered.  This also catches a part of a solid thinner than a step that lies against that face
            // (the top 0.2 cell of a glass's base on the tank floor: sampled by one ray in three, it showed as
            // stripes on the glass's floor).
            bool outClip = outsideSolidClip(q);
            if (uHasSdf != 0 && outClip && !prevOutClip && i > 0) {
                float ca = prevT, cb = t;
                for (int r = 0; r < 7; ++r) {
                    float mid = 0.5 * (ca + cb);
                    if (outsideSolidClip(localToUnit(o + d * mid))) cb = mid; else ca = mid;
                }
                if (sampleSdfSmooth(localToUnit(o + d * ca)) < 0.0) {
                    if (!inSeg) {
                        float lo = prevT, hi = ca;
                        for (int r = 0; r < 6; ++r) {
                            float mid = 0.5 * (lo + hi);
                            if (sampleSdfSmooth(localToUnit(o + d * mid)) < 0.0) hi = mid; else lo = mid;
                        }
                        vec3 qin = localToUnit(o + d * hi);
                        segEntry = solidShade(qin, d, lightDir, dark, 1.0);
                        segFilm = vec4(0.0);
                        if (surfaceMode) {
                            vec3 gin = sdfGradient(qin);
                            if (dot(gin, gin) > 1e-12) segFilm = filmLayer(qin, normalize(gin), d, lightDir, viewLight, dark);
                        }
                        tEntry = hi;
                    }
                    float absorbClip = min(0.60, 1.0 - exp(-0.03 * (ca - tEntry) * cellsPerUnit));
                    addLayer(shellC, shellA, segFilm);
                    addLayer(shellC, shellA, segEntry);
                    addLayer(shellC, shellA, vec4(absorbTint, absorbClip));
                    inSeg = false;
                    out1 = false; out2 = false;
                }
            }
            prevOutClip = outClip;
            if (uHasSdf != 0) {
                if (inSdf && !inSeg) {
                    // entry between prevT and t
                    float a = prevT, b = t;
                    for (int r = 0; r < 6; ++r) {
                        float mid = 0.5 * (a + b);
                        if (sampleSdfSmooth(localToUnit(o + d * mid)) < 0.0) b = mid; else a = mid;
                    }
                    vec3 qin = localToUnit(o + d * b);
                    segEntry = solidShade(qin, d, lightDir, dark, 1.0);
                    segFilm = vec4(0.0);
                    if (surfaceMode) {
                        vec3 gin = sdfGradient(qin);
                        if (dot(gin, gin) > 1e-12) segFilm = filmLayer(qin, normalize(gin), d, lightDir, viewLight, dark);
                    }
                    segMin = s;
                    tEntry = b;
                    inSeg = true;
                } else if (inSdf) {
                    segMin = min(segMin, s);
                } else if (inSeg) {
                    // exit between prevT and t
                    float a = prevT, b = t;
                    for (int r = 0; r < 6; ++r) {
                        float mid = 0.5 * (a + b);
                        if (sampleSdfSmooth(localToUnit(o + d * mid)) < 0.0) a = mid; else b = mid;
                    }
                    vec3 qe = localToUnit(o + d * b);
                    if (b - tEntry < 2.5 * uStep) {
                        // a short pass (a grazing ray): its deepest point decides how much of the pixel it covers
                        float lo = tEntry, hi = b;
                        for (int r = 0; r < 8; ++r) {
                            float m1 = lo + (hi - lo) / 3.0, m2 = hi - (hi - lo) / 3.0;
                            if (sampleSdfSmooth(localToUnit(o + d * m1)) < sampleSdfSmooth(localToUnit(o + d * m2))) hi = m2; else lo = m1;
                        }
                        segMin = min(segMin, sampleSdfSmooth(localToUnit(o + d * (0.5 * (lo + hi)))));
                    }
                    float cov = clamp(0.5 - segMin / footprintCells(b), 0.0, 1.0);
                    float absorb = min(0.60, 1.0 - exp(-0.03 * (b - tEntry) * cellsPerUnit));   // path length inside, in cells
                    addLayer(shellC, shellA, vec4(segFilm.rgb, segFilm.a * cov));
                    addLayer(shellC, shellA, vec4(segEntry.rgb, segEntry.a * cov));
                    addLayer(shellC, shellA, vec4(absorbTint, absorb * cov));
                    vec3 qo;
                    exitWater = surfaceMode && waterAt(qe, 0.0, qo) >= uIso;
                    if (exitWater) {
                        // leaving the solid straight into water: the water's surface is the wall
                        // there (a glass-water surface is faint: no exit layer)
                        hitQ = qe;
                        hitOff = qo;
                        hit = true;
                        hitWall = true;
                    } else {
                        vec4 ex = solidShade(qe, d, lightDir, dark, 0.55);
                        addLayer(shellC, shellA, vec4(ex.rgb, ex.a * cov));
                        if (surfaceMode) {
                            // a film on the far side of the surface it leaves
                            vec3 gex = sdfGradient(qe);
                            if (dot(gex, gex) > 1e-12) {
                                vec4 f = filmLayer(qe, normalize(gex), d, lightDir, viewLight, dark);
                                addLayer(shellC, shellA, vec4(f.rgb, f.a * cov));
                            }
                        }
                    }
                    inSeg = false;
                }
                if (!inSdf) {
                    // closest approach of a ray that passes the solid: a local minimum of the distance
                    if (out1 && out2 && s1 < s2 && s1 <= s && s1 < 0.5 * footprintCells(t1) + 0.35) {
                        float a = t2, b = t;
                        for (int r = 0; r < 8; ++r) {
                            float m1 = a + (b - a) / 3.0, m2 = b - (b - a) / 3.0;
                            if (sampleSdfSmooth(localToUnit(o + d * m1)) < sampleSdfSmooth(localToUnit(o + d * m2))) b = m2; else a = m1;
                        }
                        float tm = 0.5 * (a + b);
                        vec3 qm = localToUnit(o + d * tm);
                        float cov = clamp(0.5 - sampleSdfSmooth(qm) / footprintCells(tm), 0.0, 1.0);
                        if (cov > 0.0) {
                            vec4 l = solidShade(qm, d, lightDir, dark, 1.0);
                            addLayer(shellC, shellA, vec4(l.rgb, l.a * cov));
                        }
                    }
                    t2 = t1; s2 = s1; out2 = out1;
                    t1 = t; s1 = s; out1 = true;
                } else {
                    out1 = false; out2 = false;
                }
            }
            if (exitWater) break;
            bool solidCell = solidAt(q, s);
            if (surfaceMode) {
                if (!solidCell) {
                    vec3 qo;
                    float w = waterAt(q, s, qo);
                    if (w >= uIso && prevValid) {
                        // isosurface: first crossing of uIso, refined by bisection
                        float a = prevT, b = t;
                        for (int r = 0; r < 5; ++r) {
                            float mid = 0.5 * (a + b);
                            vec3 qm = localToUnit(o + d * mid);
                            float sm = sdfAt(qm);
                            vec3 qmo;
                            if (sm >= 0.0 && waterAt(qm, sm, qmo) >= uIso) b = mid; else a = mid;
                        }
                        hitQ = localToUnit(o + d * b);
                        waterAt(hitQ, sdfAt(hitQ), hitOff);
                        hit = true;
                        break;
                    }
                }
            } else if (!solidCell) {
                // volume: front-to-back accumulation with the CPU transfer function
                vec3 qo;
                float raw = waterAt(q, s, qo);
                if (raw > 1e-4) {
                    if (firstSurfaceT < 0.0 && raw >= uIso) firstSurfaceT = t;
                    float sigma = raw * uSigmaScale * 3.2;
                    float aStep = (1.0 - exp(-sigma * uStep * 3.0)) * uAlpha;
                    vec3 normal = normalize(sampleGradient(qo));
                    if (dot(normal, d) > 0.0) normal = -normal;
                    float ndl = clamp(dot(normal, lightDir), 0.0, 1.0);
                    float rim = pow(clamp(1.0 - abs(dot(normal, d)), 0.0, 1.0), 2.0);
                    float depthFade = (firstSurfaceT < 0.0)
                        ? 1.0
                        : (0.92 - 0.20 * clamp((t - firstSurfaceT) / max(1e-6, tmax - firstSurfaceT), 0.0, 1.0));
                    vec3 c;
                    if (dark) {
                        c = vec3((0.07 + 0.10 * ndl + 0.08 * rim) * depthFade,
                                 (0.22 + 0.24 * ndl + 0.10 * rim) * depthFade,
                                 (0.44 + 0.30 * ndl + 0.12 * rim) * depthFade);
                    } else {
                        c = vec3((0.34 + 0.10 * ndl + 0.06 * rim) * depthFade,
                                 (0.50 + 0.12 * ndl + 0.06 * rim) * depthFade,
                                 (0.70 + 0.12 * ndl + 0.08 * rim) * depthFade);
                    }
                    // the solid's layers in front come first
                    if (shellA > 0.0) {
                        shellC *= uSolidAlpha; shellA *= uSolidAlpha;
                        accum += (1.0 - accumA) * shellC;
                        accumA += (1.0 - accumA) * shellA;
                        shellC = vec3(0.0);
                        shellA = 0.0;
                    }
                    float oneMinusA = 1.0 - accumA;
                    accum += oneMinusA * aStep * c;
                    accumA += oneMinusA * aStep;
                }
            }
            prevT = t;
            prevValid = !solidCell;
            t += uStep;
        }
        if (inSeg && uHasSdf != 0 && !hit) {
            // the ray ends inside the solid (it leaves the drawn box there)
            float cov = clamp(0.5 - segMin / footprintCells(t), 0.0, 1.0);
            float absorb = min(0.60, 1.0 - exp(-0.03 * (min(t, tmax) - tEntry) * cellsPerUnit));
            addLayer(shellC, shellA, vec4(segFilm.rgb, segFilm.a * cov));
            addLayer(shellC, shellA, vec4(segEntry.rgb, segEntry.a * cov));
            addLayer(shellC, shellA, vec4(absorbTint, absorb * cov));
        }
        shellC *= uSolidAlpha; shellA *= uSolidAlpha;
        if (surfaceMode) {
            if (hit) {
                vec3 normal = hitWall ? -sdfGradientSmooth(hitQ) : sampleGradient(hitOff);
                normal = (dot(normal, normal) > 1e-20) ? normalize(normal) : -d;
                if (dot(normal, d) > 0.0) normal = -normal;
                color = waterShade(normal, d, lightDir, viewLight, dark);
            }
            color = shellC + (1.0 - shellA) * color;
        } else {
            if (shellA > 0.0) {
                accum += (1.0 - accumA) * shellC;
                accumA += (1.0 - accumA) * shellA;
            }
            if (accumA > 0.0) {
                color = color * (1.0 - accumA) + accum;
            }
        }
    }
    fragColor = vec4(clamp(color, 0.0, 1.0), 1.0);
}
)GLSL";

unsigned int compileShader(unsigned int type, const char* src) {
    gl3::Functions& f = gl3::table();
    const unsigned int shader = f.CreateShader(type);
    f.ShaderSource(shader, 1, &src, nullptr);
    f.CompileShader(shader);
    int status = 0;
    f.GetShaderiv(shader, gl3::COMPILE_STATUS, &status);
    if (!status) {
        char log[2048];
        int len = 0;
        f.GetShaderInfoLog(shader, (int)sizeof(log), &len, log);
        std::fprintf(stderr, "[renderer] water volume shader failed to compile:\n%.*s\n", len, log);
        f.DeleteShader(shader);
        return 0;
    }
    return shader;
}

struct ActiveBounds {
    bool hasData = false;
    int i0 = 0, j0 = 0, k0 = 0, i1 = 0, j1 = 0, k1 = 0;
};

ActiveBounds findBounds(const std::vector<float>& values, const std::vector<uint8_t>& solid,
                        int nx, int ny, int nz, float threshold) {
    ActiveBounds b;
    int minI = nx, minJ = ny, minK = nz, maxI = -1, maxJ = -1, maxK = -1;
    const std::size_t plane = (std::size_t)nx * (std::size_t)ny;
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            const std::size_t row = (std::size_t)k * plane + (std::size_t)j * (std::size_t)nx;
            for (int i = 0; i < nx; ++i) {
                const std::size_t idx = row + (std::size_t)i;
                if (solid[idx] || values[idx] <= threshold) continue;
                minI = std::min(minI, i); minJ = std::min(minJ, j); minK = std::min(minK, k);
                maxI = std::max(maxI, i); maxJ = std::max(maxJ, j); maxK = std::max(maxK, k);
            }
        }
    }
    if (maxI < minI) return b;
    b.hasData = true;
    b.i0 = std::max(0, minI - 1); b.j0 = std::max(0, minJ - 1); b.k0 = std::max(0, minK - 1);
    b.i1 = std::min(nx - 1, maxI + 1); b.j1 = std::min(ny - 1, maxJ + 1); b.k1 = std::min(nz - 1, maxK + 1);
    return b;
}

}  // namespace

bool SmokeRenderer::initGpuWaterRenderer() {
    m_gpuWater.tried = true;
    m_gpuWater.ok = false;
    if (!gl3::ensureLoaded()) {
        std::fprintf(stderr, "[renderer] GPU water view unavailable: missing %s; using the CPU ray-marcher.\n",
                     gl3::table().missing ? gl3::table().missing : "OpenGL 3.2 entry point");
        return false;
    }
    gl3::Functions& f = gl3::table();

    const unsigned int vs = compileShader(gl3::VERTEX_SHADER, kWaterVolumeVert);
    const unsigned int fs = compileShader(gl3::FRAGMENT_SHADER, kWaterVolumeFrag);
    if (!vs || !fs) {
        if (vs) f.DeleteShader(vs);
        if (fs) f.DeleteShader(fs);
        return false;
    }
    const unsigned int program = f.CreateProgram();
    f.AttachShader(program, vs);
    f.AttachShader(program, fs);
    f.LinkProgram(program);
    f.DeleteShader(vs);
    f.DeleteShader(fs);
    int linked = 0;
    f.GetProgramiv(program, gl3::LINK_STATUS, &linked);
    if (!linked) {
        char log[2048];
        int len = 0;
        f.GetProgramInfoLog(program, (int)sizeof(log), &len, log);
        std::fprintf(stderr, "[renderer] water volume program failed to link:\n%.*s\n", len, log);
        f.DeleteProgram(program);
        return false;
    }

    m_gpuWater.program = program;
    m_gpuWater.locResolution = f.GetUniformLocation(program, "uResolution");
    m_gpuWater.locBoxHalf = f.GetUniformLocation(program, "uBoxHalf");
    m_gpuWater.locCam = f.GetUniformLocation(program, "uCam");
    m_gpuWater.locYawPitch = f.GetUniformLocation(program, "uYawPitch");
    m_gpuWater.locActiveMin = f.GetUniformLocation(program, "uActiveMin");
    m_gpuWater.locActiveMax = f.GetUniformLocation(program, "uActiveMax");
    m_gpuWater.locStep = f.GetUniformLocation(program, "uStep");
    m_gpuWater.locIso = f.GetUniformLocation(program, "uIso");
    m_gpuWater.locSigmaScale = f.GetUniformLocation(program, "uSigmaScale");
    m_gpuWater.locAlpha = f.GetUniformLocation(program, "uAlpha");
    m_gpuWater.locMode = f.GetUniformLocation(program, "uMode");
    m_gpuWater.locBgA = f.GetUniformLocation(program, "uBgA");
    m_gpuWater.locBgB = f.GetUniformLocation(program, "uBgB");
    m_gpuWater.locVolume = f.GetUniformLocation(program, "uVolume");
    m_gpuWater.locSolid = f.GetUniformLocation(program, "uSolid");
    m_gpuWater.locSdf = f.GetUniformLocation(program, "uSdf");
    m_gpuWater.locHasSdf = f.GetUniformLocation(program, "uHasSdf");
    m_gpuWater.locSolidClipMin = f.GetUniformLocation(program, "uSolidClipMin");
    m_gpuWater.locSolidClipMax = f.GetUniformLocation(program, "uSolidClipMax");
    m_gpuWater.locSolidAlpha = f.GetUniformLocation(program, "uSolidAlpha");

    f.GenVertexArrays(1, &m_gpuWater.vao);
    f.GenFramebuffers(1, &m_gpuWater.fbo);
    glGenTextures(1, &m_gpuWater.volumeTex);
    glGenTextures(1, &m_gpuWater.solidTex);
    glGenTextures(1, &m_gpuWater.sdfTex);
    m_gpuWater.nx = m_gpuWater.ny = m_gpuWater.nz = 0;
    m_gpuWater.ok = true;
    return true;
}

void SmokeRenderer::destroyGpuWaterRenderer() {
    if (!m_gpuWater.tried) return;
    gl3::Functions& f = gl3::table();
    if (m_gpuWater.program && f.DeleteProgram) f.DeleteProgram(m_gpuWater.program);
    if (m_gpuWater.vao && f.DeleteVertexArrays) f.DeleteVertexArrays(1, &m_gpuWater.vao);
    if (m_gpuWater.fbo && f.DeleteFramebuffers) f.DeleteFramebuffers(1, &m_gpuWater.fbo);
    if (m_gpuWater.volumeTex) glDeleteTextures(1, &m_gpuWater.volumeTex);
    if (m_gpuWater.solidTex) glDeleteTextures(1, &m_gpuWater.solidTex);
    if (m_gpuWater.sdfTex) glDeleteTextures(1, &m_gpuWater.sdfTex);
    m_gpuWater = GpuWaterState{};
}

// (Re)allocates the two 3D textures for the grid; storage only, no data.
bool SmokeRenderer::ensureWaterVolumeTextures(int nx, int ny, int nz) {
    if (!m_gpuWater.tried) initGpuWaterRenderer();
    if (!m_gpuWater.ok) return false;
    if (nx == m_gpuWater.nx && ny == m_gpuWater.ny && nz == m_gpuWater.nz) return true;
    gl3::Functions& f = gl3::table();
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    f.ActiveTexture(gl3::TEXTURE0);
    glBindTexture(gl3::TEXTURE_3D, m_gpuWater.volumeTex);
    glTexParameteri(gl3::TEXTURE_3D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(gl3::TEXTURE_3D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(gl3::TEXTURE_3D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(gl3::TEXTURE_3D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(gl3::TEXTURE_3D, gl3::TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE);
    f.TexImage3D(gl3::TEXTURE_3D, 0, (int)gl3::R16F, nx, ny, nz, 0, gl3::RED, gl3::FLOAT_, nullptr);
    f.ActiveTexture(gl3::TEXTURE0 + 1);
    glBindTexture(gl3::TEXTURE_3D, m_gpuWater.solidTex);
    glTexParameteri(gl3::TEXTURE_3D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(gl3::TEXTURE_3D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(gl3::TEXTURE_3D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(gl3::TEXTURE_3D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(gl3::TEXTURE_3D, gl3::TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE);
    f.TexImage3D(gl3::TEXTURE_3D, 0, (int)gl3::R8, nx, ny, nz, 0, gl3::RED, gl3::UNSIGNED_BYTE_, nullptr);
    glBindTexture(gl3::TEXTURE_3D, 0);
    f.ActiveTexture(gl3::TEXTURE0);
    glBindTexture(gl3::TEXTURE_3D, 0);
    m_gpuWater.nx = nx; m_gpuWater.ny = ny; m_gpuWater.nz = nz;
    return true;
}

void SmokeRenderer::setWaterSolidSdf(const std::vector<float>& nodePhi, int nx, int ny, int nz, float dx, unsigned version,
                                     int border, bool openTop) {
    const std::size_t nodes = (std::size_t)(nx + 1) * (std::size_t)(ny + 1) * (std::size_t)(nz + 1);
    if (nodePhi.empty() || nodePhi.size() != nodes || !(dx > 0.0f) || nx <= 1 || ny <= 1 || nz <= 1) {
        m_gpuWater.hasSdf = false;
        return;
    }
    // only the part inside the tank is drawn (uSolidClipMin / Max, set with the other uniforms)
    m_gpuWater.sdfBorder = std::max(0, border);
    m_gpuWater.sdfOpenTop = openTop;
    if (m_gpuWater.hasSdf && version == m_gpuWater.sdfVersion && nx == m_gpuWater.sdfNx && ny == m_gpuWater.sdfNy && nz == m_gpuWater.sdfNz) return;
    if (!m_gpuWater.tried) initGpuWaterRenderer();
    if (!m_gpuWater.ok) return;
    gl3::Functions& f = gl3::table();
    // distances in cells (R16F keeps 1e-3 cell near the surface), and the cells the solids touch
    std::vector<float> cells(nodes);
    const float inv = 1.0f / dx;
    int i0 = nx, j0 = ny, k0 = nz, i1 = -1, j1 = -1, k1 = -1;
    for (int k = 0; k <= nz; ++k)
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i <= nx; ++i) {
                const std::size_t id = (std::size_t)i + (std::size_t)(nx + 1) * ((std::size_t)j + (std::size_t)(ny + 1) * (std::size_t)k);
                const float v = std::max(-1000.0f, std::min(1000.0f, nodePhi[id] * inv));
                cells[id] = v;
                if (v < 0.5f) {
                    i0 = std::min(i0, i - 1); j0 = std::min(j0, j - 1); k0 = std::min(k0, k - 1);
                    i1 = std::max(i1, i); j1 = std::max(j1, j); k1 = std::max(k1, k);
                }
            }
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    f.ActiveTexture(gl3::TEXTURE0 + 2);
    glBindTexture(gl3::TEXTURE_3D, m_gpuWater.sdfTex);
    glTexParameteri(gl3::TEXTURE_3D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(gl3::TEXTURE_3D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(gl3::TEXTURE_3D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(gl3::TEXTURE_3D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(gl3::TEXTURE_3D, gl3::TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE);
    f.TexImage3D(gl3::TEXTURE_3D, 0, (int)gl3::R16F, nx + 1, ny + 1, nz + 1, 0, gl3::RED, gl3::FLOAT_, cells.data());
    glBindTexture(gl3::TEXTURE_3D, 0);
    f.ActiveTexture(gl3::TEXTURE0);
    m_gpuWater.hasSdf = (i1 >= 0);
    m_gpuWater.sdfVersion = version;
    m_gpuWater.sdfNx = nx; m_gpuWater.sdfNy = ny; m_gpuWater.sdfNz = nz;
    m_gpuWater.sdfI0 = std::max(0, i0); m_gpuWater.sdfJ0 = std::max(0, j0); m_gpuWater.sdfK0 = std::max(0, k0);
    m_gpuWater.sdfI1 = std::min(nx - 1, i1); m_gpuWater.sdfJ1 = std::min(ny - 1, j1); m_gpuWater.sdfK1 = std::min(nz - 1, k1);
}

bool SmokeRenderer::prepareWaterVolumeTextures(int nx, int ny, int nz, unsigned int& volumeTex, unsigned int& solidTex) {
    static const bool forceCpu = (std::getenv("VIZIOR_WATER3D_CPU_RENDER") != nullptr);
    if (forceCpu || nx <= 1 || ny <= 1 || nz <= 1) return false;
    if (!ensureWaterVolumeTextures(nx, ny, nz)) return false;
    volumeTex = m_gpuWater.volumeTex;
    solidTex = m_gpuWater.solidTex;
    return true;
}

bool SmokeRenderer::updateWaterFromDeviceVolume(int nx, int ny, int nz, int viewMode,
                                                float yawDeg, float pitchDeg, float zoom,
                                                float densityScale, float surfaceThreshold,
                                                const WaterRenderSettings& water,
                                                const WaterVolumeExternal& external) {
    if (nx <= 1 || ny <= 1 || nz <= 1 || m_w <= 0 || m_h <= 0) return false;
    static const std::vector<float> noValues;
    static const std::vector<uint8_t> noSolid;
    return renderWaterVolumeGpu(noValues, noSolid, nx, ny, nz, viewMode, yawDeg, pitchDeg, zoom,
                                densityScale, surfaceThreshold, water, &external);
}

bool SmokeRenderer::renderWaterVolumeGpu(const std::vector<float>& values,
                                         const std::vector<uint8_t>& solid,
                                         int nx, int ny, int nz,
                                         int viewMode,
                                         float yawDeg, float pitchDeg, float zoom,
                                         float densityScale, float surfaceThreshold,
                                         const WaterRenderSettings& water,
                                         const WaterVolumeExternal* external) {
    // VIZIOR_WATER3D_CPU_RENDER=1 forces the CPU reference ray-marcher.
    static const bool forceCpu = (std::getenv("VIZIOR_WATER3D_CPU_RENDER") != nullptr);
    if (forceCpu) return false;
    if (!ensureWaterVolumeTextures(nx, ny, nz)) return false;
    gl3::Functions& f = gl3::table();

    // Bind the volume and solid mask; upload them unless the simulation
    // already wrote the textures (CUDA-OpenGL interop).
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    f.ActiveTexture(gl3::TEXTURE0);
    glBindTexture(gl3::TEXTURE_3D, m_gpuWater.volumeTex);
    if (external == nullptr) {
        f.TexSubImage3D(gl3::TEXTURE_3D, 0, 0, 0, 0, nx, ny, nz, gl3::RED, gl3::FLOAT_, values.data());
    }
    f.ActiveTexture(gl3::TEXTURE0 + 1);
    glBindTexture(gl3::TEXTURE_3D, m_gpuWater.solidTex);
    if (external == nullptr) {
        f.TexSubImage3D(gl3::TEXTURE_3D, 0, 0, 0, 0, nx, ny, nz, gl3::RED, gl3::UNSIGNED_BYTE_, solid.data());
    }

    // View box and active data bounds (same as the CPU path).
    const int maxDim = std::max({nx, ny, nz, 1});
    const float hx = 0.5f * (float)nx / (float)maxDim;
    const float hy = 0.5f * (float)ny / (float)maxDim;
    const float hz = 0.5f * (float)nz / (float)maxDim;
    ActiveBounds bounds;
    if (external != nullptr) {
        bounds.hasData = external->hasData;
        if (bounds.hasData) {
            bounds.i0 = std::max(0, external->i0 - 1); bounds.j0 = std::max(0, external->j0 - 1); bounds.k0 = std::max(0, external->k0 - 1);
            bounds.i1 = std::min(nx - 1, external->i1 + 1); bounds.j1 = std::min(ny - 1, external->j1 + 1); bounds.k1 = std::min(nz - 1, external->k1 + 1);
        }
    } else {
        bounds = findBounds(values, solid, nx, ny, nz, 1.0e-4f);
    }
    // SDF solids are drawn too: the march covers their cells as well as the water's.
    // (when the dye's pass draws them, setWaterSolidsHidden, their glass layers are left out: uSolidAlpha 0; the
    // march still knows them, so the water behind a solid is drawn with the solid's smooth surface, not as a
    // stair-stepped hole in the water)
    const bool sdf = m_gpuWater.hasSdf && m_gpuWater.sdfNx == nx && m_gpuWater.sdfNy == ny && m_gpuWater.sdfNz == nz;
    if (sdf) {
        const GpuWaterState& g = m_gpuWater;
        if (!bounds.hasData) {
            bounds.hasData = true;
            bounds.i0 = g.sdfI0; bounds.j0 = g.sdfJ0; bounds.k0 = g.sdfK0;
            bounds.i1 = g.sdfI1; bounds.j1 = g.sdfJ1; bounds.k1 = g.sdfK1;
        } else {
            bounds.i0 = std::min(bounds.i0, g.sdfI0); bounds.j0 = std::min(bounds.j0, g.sdfJ0); bounds.k0 = std::min(bounds.k0, g.sdfK0);
            bounds.i1 = std::max(bounds.i1, g.sdfI1); bounds.j1 = std::max(bounds.j1, g.sdfJ1); bounds.k1 = std::max(bounds.k1, g.sdfK1);
        }
    }
    const float aMinX = -hx + 2.0f * hx * ((float)bounds.i0 / (float)std::max(1, nx));
    const float aMinY = -hy + 2.0f * hy * ((float)bounds.j0 / (float)std::max(1, ny));
    const float aMinZ = -hz + 2.0f * hz * ((float)bounds.k0 / (float)std::max(1, nz));
    const float aMaxX = -hx + 2.0f * hx * ((float)(bounds.i1 + 1) / (float)std::max(1, nx));
    const float aMaxY = -hy + 2.0f * hy * ((float)(bounds.j1 + 1) / (float)std::max(1, ny));
    const float aMaxZ = -hz + 2.0f * hz * ((float)(bounds.k1 + 1) / (float)std::max(1, nz));

    const bool dark = (water.themeMode == 0);
    const float bgA[3] = { dark ? 0.045f : 0.986f, dark ? 0.055f : 0.984f, dark ? 0.070f : 0.978f };
    const float bgB[3] = { dark ? 0.080f : 0.910f, dark ? 0.095f : 0.922f, dark ? 0.120f : 0.940f };

    // Render into the water texture.
    int prevFbo = 0;
    glGetIntegerv((GLenum)gl3::FRAMEBUFFER_BINDING, &prevFbo);
    int prevViewport[4] = {0, 0, 0, 0};
    glGetIntegerv(GL_VIEWPORT, prevViewport);

    f.BindFramebuffer(gl3::FRAMEBUFFER, m_gpuWater.fbo);
    f.FramebufferTexture2D(gl3::FRAMEBUFFER, gl3::COLOR_ATTACHMENT0, GL_TEXTURE_2D, m_waterTex, 0);
    if (f.CheckFramebufferStatus(gl3::FRAMEBUFFER) != gl3::FRAMEBUFFER_COMPLETE) {
        f.BindFramebuffer(gl3::FRAMEBUFFER, (unsigned int)prevFbo);
        std::fprintf(stderr, "[renderer] water view framebuffer incomplete; using the CPU ray-marcher.\n");
        m_gpuWater.ok = false;
        return false;
    }

    glViewport(0, 0, m_w, m_h);
    glDisable(GL_BLEND);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_SCISSOR_TEST);
    f.UseProgram(m_gpuWater.program);
    f.Uniform2f(m_gpuWater.locResolution, (float)m_w, (float)m_h);
    f.Uniform3f(m_gpuWater.locBoxHalf, hx, hy, hz);
    f.Uniform3f(m_gpuWater.locCam, 2.10f, 0.82f, std::clamp(zoom, 0.35f, 3.5f));
    f.Uniform2f(m_gpuWater.locYawPitch, yawDeg * 3.14159265358979323846f / 180.0f, pitchDeg * 3.14159265358979323846f / 180.0f);
    f.Uniform3f(m_gpuWater.locActiveMin, aMinX, aMinY, aMinZ);
    f.Uniform3f(m_gpuWater.locActiveMax, aMaxX, aMaxY, aMaxZ);
    f.Uniform1f(m_gpuWater.locStep, 0.55f / (float)std::max(24, maxDim));
    f.Uniform1f(m_gpuWater.locIso, std::max(0.01f, surfaceThreshold));
    f.Uniform1f(m_gpuWater.locSigmaScale, std::max(0.05f, densityScale));
    f.Uniform1f(m_gpuWater.locAlpha, water.alpha);
    f.Uniform3f(m_gpuWater.locBgA, bgA[0], bgA[1], bgA[2]);
    f.Uniform3f(m_gpuWater.locBgB, bgB[0], bgB[1], bgB[2]);
    f.Uniform1i(m_gpuWater.locVolume, 0);
    f.Uniform1i(m_gpuWater.locSolid, 1);
    f.ActiveTexture(gl3::TEXTURE0 + 2);
    glBindTexture(gl3::TEXTURE_3D, sdf ? m_gpuWater.sdfTex : 0);
    f.Uniform1i(m_gpuWater.locSdf, 2);
    f.Uniform1i(m_gpuWater.locHasSdf, sdf ? 1 : 0);
    f.Uniform1f(m_gpuWater.locSolidAlpha, m_waterSolidsHidden ? 0.0f : 1.0f);
    {
        // the tank's interior in q (q = cell-centre index / (n - 1)): from the lower face of cell `border` to the
        // upper face of cell n - 1 - border (no limit above an open top, none at all without a border)
        const float bt = (float)m_gpuWater.sdfBorder;
        const bool clip = sdf && m_gpuWater.sdfBorder > 0;
        const float lo[3] = {clip ? (bt - 0.5f) / (float)std::max(1, nx - 1) : -1.0e9f, clip ? (bt - 0.5f) / (float)std::max(1, ny - 1) : -1.0e9f,
                             clip ? (bt - 0.5f) / (float)std::max(1, nz - 1) : -1.0e9f};
        const float hi[3] = {clip ? ((float)nx - bt - 0.5f) / (float)std::max(1, nx - 1) : 1.0e9f,
                             (clip && !m_gpuWater.sdfOpenTop) ? ((float)ny - bt - 0.5f) / (float)std::max(1, ny - 1) : 1.0e9f,
                             clip ? ((float)nz - bt - 0.5f) / (float)std::max(1, nz - 1) : 1.0e9f};
        f.Uniform3f(m_gpuWater.locSolidClipMin, lo[0], lo[1], lo[2]);
        f.Uniform3f(m_gpuWater.locSolidClipMax, hi[0], hi[1], hi[2]);
    }
    f.Uniform3i(m_gpuWater.locMode, (std::clamp(viewMode, 0, 2) == 2) ? 1 : 0, dark ? 1 : 0, bounds.hasData ? 1 : 0);

    f.BindVertexArray(m_gpuWater.vao);
    static const bool gpuTiming = (std::getenv("VIZIOR_GPU_TIMING") != nullptr);
    std::chrono::steady_clock::time_point gpuStart;
    if (gpuTiming) { glFinish(); gpuStart = std::chrono::steady_clock::now(); }
    glDrawArrays(GL_TRIANGLES, 0, 3);
    if (gpuTiming) { glFinish(); m_lastWaterGpuMs = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - gpuStart).count(); }
    f.BindVertexArray(0);
    f.UseProgram(0);

    f.ActiveTexture(gl3::TEXTURE0 + 2);
    glBindTexture(gl3::TEXTURE_3D, 0);
    f.ActiveTexture(gl3::TEXTURE0 + 1);
    glBindTexture(gl3::TEXTURE_3D, 0);
    f.ActiveTexture(gl3::TEXTURE0);
    glBindTexture(gl3::TEXTURE_3D, 0);
    f.BindFramebuffer(gl3::FRAMEBUFFER, (unsigned int)prevFbo);
    glViewport(prevViewport[0], prevViewport[1], prevViewport[2], prevViewport[3]);
    return true;
}
