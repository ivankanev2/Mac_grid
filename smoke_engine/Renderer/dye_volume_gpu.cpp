// GPU ray-marcher for the Water 3D channel's dye and solids (2026-11-28).
//
// The dye is a field in three dimensions (the solver's count of dye tracers per 1 mm dye cell), so it is drawn as
// one: every pixel's ray is marched through the tank from the camera, the dye it meets adds its colour and hides
// what lies behind it (emission and absorption along the line of sight), and the march ends where the ray enters a
// solid (the plates: the solver's own distance field), which is drawn opaque.  So the dye looks right from the
// side, from above and at any angle, a plate hides what is behind it and is hidden by the dye in front of it.
// Display only: nothing here feeds back into the simulation, and nothing is drawn where the solver's dye field is
// empty.
//
// Same camera as the water's ray-marcher (water_volume_gpu.cpp), rendered into a texture of the view's size with
// an alpha channel; the viewer draws it over the water image.  Positions are fractions of the grid from one outer
// face to the other (the convention of the viewer's overlays: metres / grid size), so the picture lines up with
// the box edges and the ink points.
//
// The dye texture (RGBA8, one texel per dye cell; MACWater3D::dyeBlitToGL / dyeDisplayVolume): the three colours
// x 0.5 and 1 where the cell is water, all 0 where it is not.  Linear filtering then gives the sum over the water
// cells only when the colours are divided by the fourth channel: the dye is not dimmed next to a wall or a plate.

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

#ifndef GL_RGBA8
#define GL_RGBA8 0x8058
#endif

namespace {

namespace gl3 = smoke_gl3;

const char* kDyeVolumeVert = R"GLSL(
#version 150 core
void main() {
    vec2 p = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
    gl_Position = vec4(p, 0.0, 1.0);
}
)GLSL";

const char* kDyeVolumeFrag = R"GLSL(
#version 150 core
out vec4 fragColor;

uniform vec2  uResolution;
uniform vec3  uBoxHalf;      // half extents of the view box (the grid, longest side 1)
uniform vec3  uCam;          // (camDist, fovScale, zoom)
uniform vec2  uYawPitch;     // radians
uniform vec3  uClipMin;      // the part of the grid that is drawn (fractions of the grid, 0..1): the tank's
uniform vec3  uClipMax;      // interior, or the slab
uniform vec3  uGridCells;    // water cells along x, y, z (the distance field has one node more)
uniform float uStep;         // march step, view units
uniform float uSigma;        // extinction per view unit of full dye
uniform vec3  uColour0;
uniform vec3  uColour1;
uniform vec3  uColour2;
uniform vec3  uMode;         // x: the dye texture holds a field; y: the dye is lit; z: slab (unused in the shader)
uniform int   uHasSdf;
uniform int   uDark;
uniform sampler3D uDye;
uniform sampler3D uSdf;      // the solids' signed distance in cells at the grid's nodes
uniform sampler3D uOcc;      // one byte per block of the dye grid: does the block (or a cell within two of it) hold dye
uniform float uOccBlock;     // dye cells per block along each axis (0: no such texture)

vec3 rotateInv(vec3 v) {
    float cy = cos(uYawPitch.x), sy = sin(uYawPitch.x);
    float cp = cos(uYawPitch.y), sp = sin(uYawPitch.y);
    return vec3(cy * v.x + sy * sp * v.y - sy * cp * v.z,
                cp * v.y + sp * v.z,
                sy * v.x - cy * sp * v.y + cy * cp * v.z);
}

vec3 toGrid(vec3 p) { return (p + uBoxHalf) / max(vec3(1e-6), 2.0 * uBoxHalf); }

// node m of the distance field sits at the grid fraction m / cells
float sdfAt(vec3 g) {
    return texture(uSdf, (clamp(g, vec3(0.0), vec3(1.0)) * uGridCells + 0.5) / (uGridCells + 1.0)).r;
}

vec3 sdfNormal(vec3 g) {
    vec3 e = 0.5 / uGridCells;   // half a cell along each axis (the cells are cubes: the differences are the gradient)
    return vec3(sdfAt(g + vec3(e.x, 0.0, 0.0)) - sdfAt(g - vec3(e.x, 0.0, 0.0)),
                sdfAt(g + vec3(0.0, e.y, 0.0)) - sdfAt(g - vec3(0.0, e.y, 0.0)),
                sdfAt(g + vec3(0.0, 0.0, e.z)) - sdfAt(g - vec3(0.0, 0.0, e.z)));
}

// the three concentrations at a point: the mean over the water cells around it
vec3 dyeAt(vec3 g) {
    vec4 q = texture(uDye, g);
    return (q.a > 0.05) ? q.rgb * (2.0 / q.a) : vec3(0.0);
}

// one pixel's width at ray distance t, in cells
float footprintCells(float t) {
    float cells = max(uGridCells.x, max(uGridCells.y, uGridCells.z));
    return max(0.02, t * 2.0 * uCam.y / (max(1e-3, uCam.x) * max(1.0, uResolution.y)) * cells);
}

vec3 solidBase() { return (uDark != 0) ? vec3(0.094, 0.102, 0.125) : vec3(0.30, 0.32, 0.36); }
vec3 solidEdge() { return (uDark != 0) ? vec3(0.80, 0.82, 0.87) : vec3(0.92, 0.93, 0.95); }

// a solid's surface where the ray enters it: dark, lit a little from above, pale where it turns away from the view
vec3 solidShade(vec3 g, vec3 d, vec3 lightDir) {
    vec3 n = sdfNormal(g);
    n = (dot(n, n) > 1e-12) ? normalize(n) : -d;
    if (dot(n, d) > 0.0) n = -n;
    float ndl = clamp(dot(n, lightDir), 0.0, 1.0);
    float rim = pow(clamp(1.0 - abs(dot(n, d)), 0.0, 1.0), 3.0);
    return clamp(solidBase() * (0.85 + 1.25 * ndl) + solidEdge() * (0.50 * rim), 0.0, 1.0);
}

// a solid cut by a face of the drawn box (the tank's wall, or the slab's face): flat and dark with a pale outline
vec3 solidCut(vec3 g, float t) {
    float fp = footprintCells(t);
    float edge = 1.0 - smoothstep(0.7 * fp, 1.7 * fp, -sdfAt(g));
    return mix(solidBase(), solidEdge(), edge);
}

bool intersectBox(vec3 o, vec3 d, vec3 bmin, vec3 bmax, out float tmin, out float tmax, out int axisIn) {
    tmin = 0.0;
    tmax = 1e30;
    axisIn = -1;
    for (int axis = 0; axis < 3; ++axis) {
        float oa = o[axis], da = d[axis], lo = bmin[axis], hi = bmax[axis];
        if (abs(da) < 1e-8) {
            if (oa < lo || oa > hi) return false;
            continue;
        }
        float t0 = (lo - oa) / da;
        float t1 = (hi - oa) / da;
        if (t0 > t1) { float tmp = t0; t0 = t1; t1 = tmp; }
        if (t0 > tmin) { tmin = t0; axisIn = axis; }
        tmax = min(tmax, t1);
        if (tmax < tmin) return false;
    }
    return tmax > tmin;
}

void main() {
    // Row 0 of the texture is the top of the view (as the water image).
    float px = (2.0 * gl_FragCoord.x / uResolution.x - 1.0) * (uResolution.x / max(1.0, uResolution.y));
    float py = 1.0 - 2.0 * gl_FragCoord.y / uResolution.y;
    float camDist = uCam.x, fovScale = uCam.y, zoom = uCam.z;
    vec3 o = rotateInv(vec3(0.0, 0.0, -camDist / zoom));
    vec3 d = normalize(rotateInv(normalize(vec3(px * fovScale, py * fovScale, camDist))));
    vec3 lightDir = normalize(vec3(-0.45, 0.72, 0.53));

    vec3 bmin = (uClipMin * 2.0 - 1.0) * uBoxHalf;
    vec3 bmax = (uClipMax * 2.0 - 1.0) * uBoxHalf;
    float tmin, tmax;
    int axisIn;
    if (!intersectBox(o, d, bmin, bmax, tmin, tmax, axisIn)) { fragColor = vec4(0.0); return; }

    bool hasDye = uMode.x > 0.5;
    bool lit = uMode.y > 0.5;
    bool sdfOn = (uHasSdf != 0);
    float t = max(tmin, 0.0);
    vec3 g0 = toGrid(o + d * t);
    if (sdfOn && sdfAt(g0) < 0.0) {   // the ray enters the drawn box inside a solid: the box's face cuts it
        fragColor = vec4(solidCut(g0, t), 1.0);
        return;
    }
    vec3 acc = vec3(0.0);
    float alpha = 0.0;
    float tPrev = t;
    // the first step a different fraction of a step in every pixel (no bands where the march's planes cut the dye)
    t += uStep * fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);
    vec3 dyeSize = vec3(textureSize(uDye, 0));
    vec3 texel = 1.0 / dyeSize;
    // Clear water is passed over in whole steps (uOcc): the samples left out are the ones that would have found no
    // dye, and the stride never reaches the nearest solid, so the picture is the one the plain march gives.
    bool occOn = hasDye && uOccBlock > 0.5;
    ivec3 occSize = textureSize(uOcc, 0);
    vec3 dDye = d / max(vec3(1e-6), 2.0 * uBoxHalf) * dyeSize;                 // dye cells per unit of t
    float cellT = 1.0 / max(uGridCells.x, max(uGridCells.y, uGridCells.z));     // one water cell in units of t
    for (int i = 0; i < 1536; ++i) {
        float tEnd = min(t, tmax);
        vec3 g = toGrid(o + d * tEnd);
        float sd = sdfOn ? sdfAt(g) : 1e30;
        float skip = 0.0;
        if (sd < 0.0) {
            // the solid's surface between the last sample and this one
            float a = tPrev, b = tEnd;
            for (int r = 0; r < 6; ++r) {
                float m = 0.5 * (a + b);
                if (sdfAt(toGrid(o + d * m)) < 0.0) b = m; else a = m;
            }
            acc += (1.0 - alpha) * solidShade(toGrid(o + d * b), d, lightDir);
            alpha = 1.0;
            break;
        }
        bool clear = false;
        if (occOn) {
            vec3 dc = g * dyeSize;
            ivec3 bc = clamp(ivec3(floor(dc / uOccBlock)), ivec3(0), occSize - ivec3(1));
            if (texelFetch(uOcc, bc, 0).r < 0.5) {
                clear = true;
                vec3 lo = vec3(bc) * uOccBlock;
                vec3 far = lo + uOccBlock * step(vec3(0.0), dDye);   // the block's faces the ray is heading for
                vec3 tAx = vec3(1e30);
                if (abs(dDye.x) > 1e-7) tAx.x = (far.x - dc.x) / dDye.x;
                if (abs(dDye.y) > 1e-7) tAx.y = (far.y - dc.y) / dDye.y;
                if (abs(dDye.z) > 1e-7) tAx.z = (far.z - dc.z) / dDye.z;
                float reach = min(tAx.x, min(tAx.y, tAx.z));
                if (sdfOn) reach = min(reach, (sd - 1.0) * cellT);   // a cell short of the nearest solid
                skip = max(0.0, floor(reach / uStep));
            }
        }
        if (!hasDye && sdfOn) skip = max(0.0, floor((sd - 1.0) * cellT / uStep));   // only solids to find
        if (hasDye && !clear) {
            vec3 c = dyeAt(g);
            float tot = c.r + c.g + c.b;
            if (tot > 0.004) {
                vec3 col = (c.r * uColour0 + c.g * uColour1 + c.b * uColour2) / tot;
                if (lit) {
                    // the dye's own surface: towards thinner dye; lit from above, a little darker facing away
                    vec3 cx = dyeAt(g + vec3(texel.x, 0.0, 0.0)), cy = dyeAt(g + vec3(0.0, texel.y, 0.0)), cz = dyeAt(g + vec3(0.0, 0.0, texel.z));
                    vec3 grad = vec3(cx.r + cx.g + cx.b, cy.r + cy.g + cy.b, cz.r + cz.g + cz.b) - vec3(tot);
                    float gl = length(grad);
                    if (gl > 1e-4) {
                        float hl = 0.5 - 0.5 * dot(grad / gl, lightDir);
                        col *= mix(1.0, 0.66 + 0.46 * hl, clamp(gl * 3.0, 0.0, 1.0));
                    }
                }
                float aStep = 1.0 - exp(-uSigma * min(tot, 2.0) * (tEnd - tPrev));
                acc += (1.0 - alpha) * aStep * clamp(col, 0.0, 1.0);
                alpha += (1.0 - alpha) * aStep;
                if (alpha > 0.995) break;
            }
        }
        if (t >= tmax) break;
        tPrev = tEnd + skip * uStep;
        t += (1.0 + skip) * uStep;
    }
    fragColor = (alpha > 0.0) ? vec4(acc / alpha, alpha) : vec4(0.0);
}
)GLSL";

// Ink points: one vertex per inked particle, projected with the march's camera (the inverse of its ray set-up), left
// out when a drawn solid lies between the point and the camera (a short march through the distance field).
const char* kInkPointVert = R"GLSL(
#version 330 core
layout(location = 0) in vec4 aPoint;   // x, y, z in grid metres, colour
uniform vec3  uInvGrid;      // 1 / the grid's extent in metres
uniform vec3  uBoxHalf;
uniform vec3  uCam;          // (camDist, fovScale, zoom)
uniform vec2  uYawPitch;
uniform vec2  uResolution;
uniform vec3  uClipMin;      // the drawn box (grid fractions): only solids inside it hide a point
uniform vec3  uClipMax;
uniform vec3  uGridCells;
uniform int   uHasSdf;
uniform float uPointSize;    // pixels across
uniform sampler3D uSdf;
flat out float vColour;

vec3 rotateInv(vec3 v) {
    float cy = cos(uYawPitch.x), sy = sin(uYawPitch.x);
    float cp = cos(uYawPitch.y), sp = sin(uYawPitch.y);
    return vec3(cy * v.x + sy * sp * v.y - sy * cp * v.z,
                cp * v.y + sp * v.z,
                sy * v.x - cy * sp * v.y + cy * cp * v.z);
}
vec3 rotateFwd(vec3 v) {   // the transpose
    float cy = cos(uYawPitch.x), sy = sin(uYawPitch.x);
    float cp = cos(uYawPitch.y), sp = sin(uYawPitch.y);
    return vec3(cy * v.x + sy * v.z,
                sy * sp * v.x + cp * v.y - cy * sp * v.z,
                -sy * cp * v.x + sp * v.y + cy * cp * v.z);
}
float sdfAt(vec3 g) {
    return texture(uSdf, (clamp(g, vec3(0.0), vec3(1.0)) * uGridCells + 0.5) / (uGridCells + 1.0)).r;
}

void main() {
    vec3 g = aPoint.xyz * uInvGrid;
    vColour = aPoint.w;
    vec3 p = (g * 2.0 - 1.0) * uBoxHalf;
    float camDist = uCam.x, fovScale = uCam.y, zoom = uCam.z;
    vec3 eyeC = vec3(0.0, 0.0, -camDist / zoom);
    vec3 q = rotateFwd(p) - eyeC;                 // camera axes, z towards the scene
    bool vis = q.z > 1e-4 && all(greaterThanEqual(g, vec3(0.0))) && all(lessThanEqual(g, vec3(1.0)));
    if (vis && uHasSdf != 0) {
        vec3 eyeW = rotateInv(eyeC);
        vec3 dir = eyeW - p;
        float dist = length(dir);
        dir /= max(dist, 1e-6);
        float cellT = 1.0 / max(uGridCells.x, max(uGridCells.y, uGridCells.z));
        float t = 0.5 * cellT;
        for (int i = 0; i < 64 && t < dist; ++i) {
            vec3 gp = (p + dir * t + uBoxHalf) / (2.0 * uBoxHalf);
            if (any(lessThan(gp, uClipMin)) || any(greaterThan(gp, uClipMax))) break;   // out of the drawn box: nothing more in the way
            float sd = sdfAt(gp);
            if (sd < -0.25) { vis = false; break; }
            t += max(sd, 0.5) * cellT;
        }
    }
    float aspect = uResolution.x / max(1.0, uResolution.y);
    float px = q.x / max(q.z, 1e-4) * camDist / fovScale;
    float py = q.y / max(q.z, 1e-4) * camDist / fovScale;
    gl_Position = vis ? vec4(px / aspect, -py, 0.0, 1.0) : vec4(2.0, 2.0, 2.0, 1.0);   // row 0 of the picture is the top
    gl_PointSize = uPointSize;
}
)GLSL";

const char* kInkPointFrag = R"GLSL(
#version 330 core
flat in float vColour;
uniform float uPointSize;
uniform float uRimPx;
out vec4 fragColor;
void main() {
    float r = length(gl_PointCoord * 2.0 - 1.0) * 0.5 * uPointSize;   // pixels from the centre
    float R = 0.5 * uPointSize;
    if (r > R) discard;
    vec3 col = (vColour > 0.5) ? vec3(0.251, 0.847, 0.345) : vec3(0.922, 0.188, 0.165);   // green, red: the dye's palette
    if (uRimPx > 0.0 && r > R - uRimPx) col = vec3(0.031, 0.039, 0.063);
    fragColor = vec4(col, 1.0);
}
)GLSL";

unsigned int compileDyeShader(unsigned int type, const char* src) {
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
        std::fprintf(stderr, "[renderer] dye volume shader failed to compile:\n%.*s\n", len, log);
        f.DeleteShader(shader);
        return 0;
    }
    return shader;
}

}  // namespace

bool SmokeRenderer::initGpuDyeRenderer() {
    m_gpuDye.tried = true;
    m_gpuDye.ok = false;
    static const bool forceOff = (std::getenv("VIZIOR_WATER3D_DYE_FLAT") != nullptr);   // the flat picture of 2026-11-27 instead
    if (forceOff || !gl3::ensureLoaded()) return false;
    gl3::Functions& f = gl3::table();
    const unsigned int vs = compileDyeShader(gl3::VERTEX_SHADER, kDyeVolumeVert);
    const unsigned int fs = compileDyeShader(gl3::FRAGMENT_SHADER, kDyeVolumeFrag);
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
        std::fprintf(stderr, "[renderer] dye volume program failed to link:\n%.*s\n", len, log);
        f.DeleteProgram(program);
        return false;
    }
    GpuDyeState& s = m_gpuDye;
    s.program = program;
    s.locResolution = f.GetUniformLocation(program, "uResolution");
    s.locBoxHalf = f.GetUniformLocation(program, "uBoxHalf");
    s.locCam = f.GetUniformLocation(program, "uCam");
    s.locYawPitch = f.GetUniformLocation(program, "uYawPitch");
    s.locClipMin = f.GetUniformLocation(program, "uClipMin");
    s.locClipMax = f.GetUniformLocation(program, "uClipMax");
    s.locGridCells = f.GetUniformLocation(program, "uGridCells");
    s.locStep = f.GetUniformLocation(program, "uStep");
    s.locSigma = f.GetUniformLocation(program, "uSigma");
    s.locColour[0] = f.GetUniformLocation(program, "uColour0");
    s.locColour[1] = f.GetUniformLocation(program, "uColour1");
    s.locColour[2] = f.GetUniformLocation(program, "uColour2");
    s.locMode = f.GetUniformLocation(program, "uMode");
    s.locHasSdf = f.GetUniformLocation(program, "uHasSdf");
    s.locDark = f.GetUniformLocation(program, "uDark");
    s.locDye = f.GetUniformLocation(program, "uDye");
    s.locSdf = f.GetUniformLocation(program, "uSdf");
    s.locOcc = f.GetUniformLocation(program, "uOcc");
    s.locOccBlock = f.GetUniformLocation(program, "uOccBlock");
    f.GenVertexArrays(1, &s.vao);
    f.GenFramebuffers(1, &s.fbo);
    glGenTextures(1, &s.dyeTex);
    glGenTextures(1, &s.occTex);
    s.fx = s.fy = s.fz = 0;
    s.ok = true;
    return true;
}

void SmokeRenderer::destroyGpuDyeRenderer() {
    if (!m_gpuDye.tried) return;
    gl3::Functions& f = gl3::table();
    if (m_gpuDye.program && f.DeleteProgram) f.DeleteProgram(m_gpuDye.program);
    if (m_gpuDye.vao && f.DeleteVertexArrays) f.DeleteVertexArrays(1, &m_gpuDye.vao);
    if (m_gpuDye.fbo && f.DeleteFramebuffers) f.DeleteFramebuffers(1, &m_gpuDye.fbo);
    if (m_gpuDye.dyeTex) glDeleteTextures(1, &m_gpuDye.dyeTex);
    if (m_gpuDye.occTex) glDeleteTextures(1, &m_gpuDye.occTex);
    if (m_gpuDye.inkProgram && f.DeleteProgram) f.DeleteProgram(m_gpuDye.inkProgram);
    if (m_gpuDye.inkVao && f.DeleteVertexArrays) f.DeleteVertexArrays(1, &m_gpuDye.inkVao);
    if (m_gpuDye.inkVbo && f.DeleteBuffers) f.DeleteBuffers(1, &m_gpuDye.inkVbo);
    if (m_gpuDye.viewTex) glDeleteTextures(1, &m_gpuDye.viewTex);
    m_gpuDye = GpuDyeState{};
}

unsigned int SmokeRenderer::prepareDyeVolumeTexture(int fx, int fy, int fz) {
    if (fx <= 1 || fy <= 1 || fz <= 1) return 0;
    if (!m_gpuDye.tried) initGpuDyeRenderer();
    if (!m_gpuDye.ok) return 0;
    GpuDyeState& s = m_gpuDye;
    if (fx == s.fx && fy == s.fy && fz == s.fz) return s.dyeTex;
    gl3::Functions& f = gl3::table();
    // a new texture object for a new size (the simulation registers the object with CUDA: its storage must not change)
    if (s.fx != 0) { glDeleteTextures(1, &s.dyeTex); glGenTextures(1, &s.dyeTex); }
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    f.ActiveTexture(gl3::TEXTURE0);
    glBindTexture(gl3::TEXTURE_3D, s.dyeTex);
    glTexParameteri(gl3::TEXTURE_3D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(gl3::TEXTURE_3D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(gl3::TEXTURE_3D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(gl3::TEXTURE_3D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(gl3::TEXTURE_3D, gl3::TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE);
    const std::vector<unsigned char> zeros((std::size_t)fx * fy * fz * 4u, 0);
    f.TexImage3D(gl3::TEXTURE_3D, 0, (int)GL_RGBA8, fx, fy, fz, 0, GL_RGBA, gl3::UNSIGNED_BYTE_, zeros.data());
    glBindTexture(gl3::TEXTURE_3D, 0);
    s.fx = fx; s.fy = fy; s.fz = fz;
    return s.dyeTex;
}

bool SmokeRenderer::uploadDyeVolume(const std::vector<unsigned char>& rgba, int fx, int fy, int fz) {
    if (rgba.size() != (std::size_t)fx * fy * fz * 4u) return false;
    if (prepareDyeVolumeTexture(fx, fy, fz) == 0) return false;
    gl3::Functions& f = gl3::table();
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    f.ActiveTexture(gl3::TEXTURE0);
    glBindTexture(gl3::TEXTURE_3D, m_gpuDye.dyeTex);
    f.TexSubImage3D(gl3::TEXTURE_3D, 0, 0, 0, 0, fx, fy, fz, GL_RGBA, gl3::UNSIGNED_BYTE_, rgba.data());
    glBindTexture(gl3::TEXTURE_3D, 0);
    m_gpuDye.occBlock = 0;   // nothing is known about where this volume's dye is
    return true;
}

void SmokeRenderer::uploadDyeOccupancy(const std::vector<unsigned char>& occ, int ox, int oy, int oz, int blockCells) {
    GpuDyeState& s = m_gpuDye;
    if (!s.ok || s.occTex == 0) return;
    if (blockCells <= 0 || ox <= 0 || oy <= 0 || oz <= 0 || occ.size() != (std::size_t)ox * oy * oz) { s.occBlock = 0; return; }
    gl3::Functions& f = gl3::table();
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    f.ActiveTexture(gl3::TEXTURE0);
    glBindTexture(gl3::TEXTURE_3D, s.occTex);
    if (ox != s.ox || oy != s.oy || oz != s.oz) {
        glTexParameteri(gl3::TEXTURE_3D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(gl3::TEXTURE_3D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(gl3::TEXTURE_3D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(gl3::TEXTURE_3D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glTexParameteri(gl3::TEXTURE_3D, gl3::TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE);
        f.TexImage3D(gl3::TEXTURE_3D, 0, (int)gl3::R8, ox, oy, oz, 0, gl3::RED, gl3::UNSIGNED_BYTE_, occ.data());
        s.ox = ox; s.oy = oy; s.oz = oz;
    } else {
        f.TexSubImage3D(gl3::TEXTURE_3D, 0, 0, 0, 0, ox, oy, oz, gl3::RED, gl3::UNSIGNED_BYTE_, occ.data());
    }
    glBindTexture(gl3::TEXTURE_3D, 0);
    s.occBlock = blockCells;
}

bool SmokeRenderer::setDyeViewInk(const float* xyzc, int count, const float gridSize[3], float radiusPx) {
    if (!m_gpuDye.tried) initGpuDyeRenderer();
    GpuDyeState& s = m_gpuDye;
    if (!s.ok) return false;
    gl3::Functions& f = gl3::table();
    if (!s.inkTried) {
        s.inkTried = true;
        const unsigned int vs = compileDyeShader(gl3::VERTEX_SHADER, kInkPointVert);
        const unsigned int fs = compileDyeShader(gl3::FRAGMENT_SHADER, kInkPointFrag);
        if (vs && fs) {
            const unsigned int program = f.CreateProgram();
            f.AttachShader(program, vs);
            f.AttachShader(program, fs);
            f.LinkProgram(program);
            int linked = 0;
            f.GetProgramiv(program, gl3::LINK_STATUS, &linked);
            if (linked) {
                s.inkProgram = program;
                s.locInkInv = f.GetUniformLocation(program, "uInvGrid");
                s.locInkBoxHalf = f.GetUniformLocation(program, "uBoxHalf");
                s.locInkCam = f.GetUniformLocation(program, "uCam");
                s.locInkYawPitch = f.GetUniformLocation(program, "uYawPitch");
                s.locInkRes = f.GetUniformLocation(program, "uResolution");
                s.locInkClipMin = f.GetUniformLocation(program, "uClipMin");
                s.locInkClipMax = f.GetUniformLocation(program, "uClipMax");
                s.locInkCells = f.GetUniformLocation(program, "uGridCells");
                s.locInkHasSdf = f.GetUniformLocation(program, "uHasSdf");
                s.locInkSdf = f.GetUniformLocation(program, "uSdf");
                s.locInkSize = f.GetUniformLocation(program, "uPointSize");
                s.locInkRim = f.GetUniformLocation(program, "uRimPx");
                f.GenVertexArrays(1, &s.inkVao);
                f.GenBuffers(1, &s.inkVbo);
                f.BindVertexArray(s.inkVao);
                f.BindBuffer(gl3::ARRAY_BUFFER, s.inkVbo);
                f.EnableVertexAttribArray(0);
                f.VertexAttribPointer(0, 4, gl3::FLOAT_, 0, 4 * (int)sizeof(float), nullptr);
                f.BindVertexArray(0);
                f.BindBuffer(gl3::ARRAY_BUFFER, 0);
                s.inkOk = true;
            } else {
                f.DeleteProgram(program);
            }
        }
        if (vs) f.DeleteShader(vs);
        if (fs) f.DeleteShader(fs);
        if (!s.inkOk) std::fprintf(stderr, "[renderer] ink point pass not available; the panel draws the points.\n");
    }
    if (!s.inkOk) return false;
    count = (xyzc != nullptr) ? std::max(0, count) : 0;
    if (count > 0) {
        f.BindBuffer(gl3::ARRAY_BUFFER, s.inkVbo);
        f.BufferData(gl3::ARRAY_BUFFER, (std::ptrdiff_t)((std::size_t)count * 4u * sizeof(float)), xyzc, gl3::STATIC_DRAW);
        f.BindBuffer(gl3::ARRAY_BUFFER, 0);
        for (int a = 0; a < 3; ++a) s.inkInv[a] = 1.0f / std::max(1.0e-9f, gridSize[a]);
        s.inkPx = radiusPx;
    }
    if (count > 0 || s.inkCount > 0) ++s.inkVersion;
    s.inkCount = count;
    return true;
}

bool SmokeRenderer::renderDyeVolume(const DyeVolumeView& v) {
    if (v.nx <= 1 || v.ny <= 1 || v.nz <= 1 || m_w <= 0 || m_h <= 0) return false;
    if (!m_gpuDye.tried) initGpuDyeRenderer();
    if (!m_gpuDye.ok) return false;
    GpuDyeState& s = m_gpuDye;
    gl3::Functions& f = gl3::table();
    if (s.viewTex == 0 || s.viewW != m_w || s.viewH != m_h) {
        if (s.viewTex) glDeleteTextures(1, &s.viewTex);
        s.viewTex = makeTexture(m_w, m_h);
        s.viewW = m_w; s.viewH = m_h;
    }
    const bool dye = v.hasDye && s.dyeTex != 0 && s.fx > 1;
    const bool sdf = m_gpuWater.hasSdf && m_gpuWater.sdfNx == v.nx && m_gpuWater.sdfNy == v.ny && m_gpuWater.sdfNz == v.nz;
    const int maxDim = std::max({v.nx, v.ny, v.nz, 1});
    const float hx = 0.5f * (float)v.nx / (float)maxDim, hy = 0.5f * (float)v.ny / (float)maxDim, hz = 0.5f * (float)v.nz / (float)maxDim;
    // the tank's interior as fractions of the grid, and the slab inside it
    const float bt = (float)std::max(0, v.border);
    float lo[3] = {bt / (float)v.nx, bt / (float)v.ny, bt / (float)v.nz};
    float hi[3] = {1.0f - bt / (float)v.nx, v.openTop ? 1.0f : 1.0f - bt / (float)v.ny, 1.0f - bt / (float)v.nz};
    if (v.slab) { lo[2] = std::max(lo[2], std::min(v.slabLo, v.slabHi)); hi[2] = std::min(hi[2], std::max(v.slabLo, v.slabHi)); }
    if (!(hi[2] > lo[2])) hi[2] = lo[2] + 1.0e-4f;
    // extinction per view unit (the grid's longest side is 1 view unit = boxLength metres)
    const float opacity = std::clamp(v.opacity, 0.01f, 0.995f);
    const float lengthM = v.slab ? std::max(1.0e-4f, (hi[2] - lo[2]) * (float)v.nz / (float)maxDim * v.boxLength) : std::max(1.0e-4f, v.opacityLength);
    const float sigmaView = -std::log(1.0f - opacity) / lengthM * v.boxLength;
    const int maxDye = std::max({s.fx, s.fy, s.fz, 2 * maxDim});
    const float stepCells = v.slab ? 0.5f : 1.0f;   // dye cells per march step

    int prevFbo = 0;
    glGetIntegerv((GLenum)gl3::FRAMEBUFFER_BINDING, &prevFbo);
    int prevViewport[4] = {0, 0, 0, 0};
    glGetIntegerv(GL_VIEWPORT, prevViewport);
    f.BindFramebuffer(gl3::FRAMEBUFFER, s.fbo);
    f.FramebufferTexture2D(gl3::FRAMEBUFFER, gl3::COLOR_ATTACHMENT0, GL_TEXTURE_2D, s.viewTex, 0);
    if (f.CheckFramebufferStatus(gl3::FRAMEBUFFER) != gl3::FRAMEBUFFER_COMPLETE) {
        f.BindFramebuffer(gl3::FRAMEBUFFER, (unsigned int)prevFbo);
        std::fprintf(stderr, "[renderer] dye view framebuffer incomplete; the dye is drawn as the flat picture.\n");
        s.ok = false;
        return false;
    }
    glViewport(0, 0, m_w, m_h);
    glDisable(GL_BLEND);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_SCISSOR_TEST);
    f.UseProgram(s.program);
    f.Uniform2f(s.locResolution, (float)m_w, (float)m_h);
    f.Uniform3f(s.locBoxHalf, hx, hy, hz);
    f.Uniform3f(s.locCam, 2.10f, 0.82f, std::clamp(v.zoom, 0.35f, 3.5f));
    f.Uniform2f(s.locYawPitch, v.yawDeg * 3.14159265358979323846f / 180.0f, v.pitchDeg * 3.14159265358979323846f / 180.0f);
    f.Uniform3f(s.locClipMin, lo[0], lo[1], lo[2]);
    f.Uniform3f(s.locClipMax, hi[0], hi[1], hi[2]);
    f.Uniform3f(s.locGridCells, (float)v.nx, (float)v.ny, (float)v.nz);
    f.Uniform1f(s.locStep, stepCells / (float)maxDye);
    f.Uniform1f(s.locSigma, sigmaView);
    for (int c = 0; c < 3; ++c) f.Uniform3f(s.locColour[c], v.colour[c][0], v.colour[c][1], v.colour[c][2]);
    f.Uniform3f(s.locMode, dye ? 1.0f : 0.0f, (v.shade && !v.slab) ? 1.0f : 0.0f, v.slab ? 1.0f : 0.0f);
    f.Uniform1i(s.locHasSdf, sdf ? 1 : 0);
    f.Uniform1i(s.locDark, v.dark ? 1 : 0);
    f.ActiveTexture(gl3::TEXTURE0);
    glBindTexture(gl3::TEXTURE_3D, s.dyeTex);
    f.Uniform1i(s.locDye, 0);
    f.ActiveTexture(gl3::TEXTURE0 + 2);
    glBindTexture(gl3::TEXTURE_3D, sdf ? m_gpuWater.sdfTex : 0);
    f.Uniform1i(s.locSdf, 2);
    const bool occ = dye && s.occBlock > 0 && s.ox > 0;
    f.ActiveTexture(gl3::TEXTURE0 + 1);
    glBindTexture(gl3::TEXTURE_3D, s.occTex);
    f.Uniform1i(s.locOcc, 1);
    f.Uniform1f(s.locOccBlock, occ ? (float)s.occBlock : 0.0f);

    f.BindVertexArray(s.vao);
    static const bool gpuTiming = (std::getenv("VIZIOR_GPU_TIMING") != nullptr);
    std::chrono::steady_clock::time_point gpuStart;
    if (gpuTiming) { glFinish(); gpuStart = std::chrono::steady_clock::now(); }
    glDrawArrays(GL_TRIANGLES, 0, 3);
    if (gpuTiming) { glFinish(); m_lastDyeGpuMs = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - gpuStart).count(); }
    f.BindVertexArray(0);
    if (s.inkOk && s.inkCount > 0) {
        // the ink points over the picture (opaque discs, in the order given: a later one covers an earlier one)
        const float radius = std::clamp(s.inkPx, 1.0f, 6.0f);
        const float rim = (radius >= 2.2f) ? 1.0f : 0.0f;
        f.UseProgram(s.inkProgram);
        f.Uniform3f(s.locInkInv, s.inkInv[0], s.inkInv[1], s.inkInv[2]);
        f.Uniform3f(s.locInkBoxHalf, hx, hy, hz);
        f.Uniform3f(s.locInkCam, 2.10f, 0.82f, std::clamp(v.zoom, 0.35f, 3.5f));
        f.Uniform2f(s.locInkYawPitch, v.yawDeg * 3.14159265358979323846f / 180.0f, v.pitchDeg * 3.14159265358979323846f / 180.0f);
        f.Uniform2f(s.locInkRes, (float)m_w, (float)m_h);
        f.Uniform3f(s.locInkClipMin, lo[0], lo[1], lo[2]);
        f.Uniform3f(s.locInkClipMax, hi[0], hi[1], hi[2]);
        f.Uniform3f(s.locInkCells, (float)v.nx, (float)v.ny, (float)v.nz);
        f.Uniform1i(s.locInkHasSdf, sdf ? 1 : 0);
        f.Uniform1i(s.locInkSdf, 2);   // still bound to unit 2
        f.Uniform1f(s.locInkSize, 2.0f * (radius + rim));
        f.Uniform1f(s.locInkRim, rim);
        glEnable(0x8642);   // GL_PROGRAM_POINT_SIZE
        f.BindVertexArray(s.inkVao);
        glDrawArrays(GL_POINTS, 0, s.inkCount);
        f.BindVertexArray(0);
        glDisable(0x8642);
    }
    f.UseProgram(0);
    f.ActiveTexture(gl3::TEXTURE0 + 1);
    glBindTexture(gl3::TEXTURE_3D, 0);
    f.ActiveTexture(gl3::TEXTURE0 + 2);
    glBindTexture(gl3::TEXTURE_3D, 0);
    f.ActiveTexture(gl3::TEXTURE0);
    glBindTexture(gl3::TEXTURE_3D, 0);
    f.BindFramebuffer(gl3::FRAMEBUFFER, (unsigned int)prevFbo);
    glViewport(prevViewport[0], prevViewport[1], prevViewport[2], prevViewport[3]);
    return true;
}
