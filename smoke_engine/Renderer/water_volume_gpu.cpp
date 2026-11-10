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

    float tmin, tmax;
    if (intersectAabb(o, d, uActiveMin, uActiveMax, tmin, tmax)) {
        float t = max(0.0, tmin);
        if (uMode.x != 0) {
            // Isosurface: first crossing of uIso, refined by bisection.
            float prevT = t;
            bool prevValid = false;
            bool hit = false;
            vec3 hitQ = vec3(0.0);
            for (int i = 0; i < 2048; ++i) {
                if (t >= tmax) break;
                vec3 q = localToUnit(o + d * t);
                float raw = sampleVolume(q);
                bool solidCell = sampleSolid(q);
                if (!solidCell && raw >= uIso && prevValid) {
                    float a = prevT, b = t;
                    for (int r = 0; r < 5; ++r) {
                        float mid = 0.5 * (a + b);
                        if (sampleVolume(localToUnit(o + d * mid)) >= uIso) b = mid; else a = mid;
                    }
                    hitQ = localToUnit(o + d * b);
                    hit = true;
                    break;
                }
                prevT = t;
                prevValid = !solidCell;
                t += uStep;
            }
            if (hit) {
                vec3 normal = normalize(sampleGradient(hitQ));
                if (dot(normal, d) > 0.0) normal = -normal;
                float ndl = clamp(dot(normal, lightDir), 0.0, 1.0);
                float rim = pow(clamp(1.0 - abs(dot(normal, d)), 0.0, 1.0), 2.0);
                float spec = pow(clamp(dot(normal, viewLight), 0.0, 1.0), 18.0);
                if (dark) {
                    color = vec3(0.08 + 0.16 * ndl + 0.12 * rim + 0.22 * spec,
                                 0.26 + 0.32 * ndl + 0.12 * rim + 0.18 * spec,
                                 0.52 + 0.36 * ndl + 0.14 * rim + 0.20 * spec);
                } else {
                    color = vec3(0.36 + 0.16 * ndl + 0.08 * rim + 0.18 * spec,
                                 0.52 + 0.20 * ndl + 0.08 * rim + 0.16 * spec,
                                 0.72 + 0.18 * ndl + 0.10 * rim + 0.18 * spec);
                }
            }
        } else {
            // Volume: front-to-back accumulation with the CPU transfer function.
            vec3 accum = vec3(0.0);
            float accumA = 0.0;
            float firstSurfaceT = -1.0;
            for (int i = 0; i < 2048; ++i) {
                if (t >= tmax || accumA >= 0.995) break;
                vec3 q = localToUnit(o + d * t);
                float raw = sampleVolume(q);
                bool solidCell = sampleSolid(q);
                if (!solidCell && raw > 1e-4) {
                    if (firstSurfaceT < 0.0 && raw >= uIso) firstSurfaceT = t;
                    float sigma = raw * uSigmaScale * 3.2;
                    float aStep = (1.0 - exp(-sigma * uStep * 3.0)) * uAlpha;
                    vec3 normal = normalize(sampleGradient(q));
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
                    float oneMinusA = 1.0 - accumA;
                    accum += oneMinusA * aStep * c;
                    accumA += oneMinusA * aStep;
                }
                t += uStep;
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

    f.GenVertexArrays(1, &m_gpuWater.vao);
    f.GenFramebuffers(1, &m_gpuWater.fbo);
    glGenTextures(1, &m_gpuWater.volumeTex);
    glGenTextures(1, &m_gpuWater.solidTex);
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
    f.Uniform3i(m_gpuWater.locMode, (std::clamp(viewMode, 0, 2) == 2) ? 1 : 0, dark ? 1 : 0, bounds.hasData ? 1 : 0);

    f.BindVertexArray(m_gpuWater.vao);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    f.BindVertexArray(0);
    f.UseProgram(0);

    f.ActiveTexture(gl3::TEXTURE0 + 1);
    glBindTexture(gl3::TEXTURE_3D, 0);
    f.ActiveTexture(gl3::TEXTURE0);
    glBindTexture(gl3::TEXTURE_3D, 0);
    f.BindFramebuffer(gl3::FRAMEBUFFER, (unsigned int)prevFbo);
    glViewport(prevViewport[0], prevViewport[1], prevViewport[2], prevViewport[3]);
    return true;
}
