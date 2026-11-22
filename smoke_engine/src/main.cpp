#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <algorithm>
#include <array>
#include <vector>
#include <filesystem>
#include <string>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <ctime>
#include <cstring>
#include <functional>
#include <chrono>
#include <thread>

#include "UI/panels.h"

#ifdef __APPLE__
  #define GL_SILENCE_DEPRECATION
  #define GLFW_INCLUDE_NONE
  #include <GLFW/glfw3.h>
  #include <OpenGL/gl3.h>
#elif defined(_WIN32)
  #define WIN32_LEAN_AND_MEAN
  #define NOMINMAX
  #include <windows.h>
  #define GLFW_INCLUDE_NONE
  #include <GLFW/glfw3.h>
  #include <GL/gl.h>
#else
  #define GLFW_INCLUDE_NONE
  #include <GLFW/glfw3.h>
  #include <GL/gl.h>
#endif

#if defined(_WIN32)
extern "C" {
__declspec(dllexport) DWORD NvOptimusEnablement = 0x00000001;
__declspec(dllexport) int AmdPowerXpressRequestHighPerformance = 1;
}
#endif

#include "Sim/mac_smoke_sim.h"
#include "Sim/mac_water_sim.h"
#include "Sim/mac_water3d.h"
#include "Sim/Water3D/water3d_test_scenes.h"
#include "src/water3d_setup.h"
#include "Sim/mac_smoke3d.h"
#include "Sim/pressure_solver.h"
#include "Renderer/smoke_renderer.h"

#include "imgui.h"
#include "backends/imgui_impl_glfw.h"
#include "backends/imgui_impl_opengl3.h"

#include "Sim/mac_coupled_sim.h"
#include "Sim/text_mask.h"



// window size and sim resolution
static int NX = 160;
static int NY = 160;
static const int NZ = 64;

// Persistent text mask (reused across resets).
// Always rasterized at at least 512x512 so the letters stay crisp at any grid resolution.
static std::vector<uint8_t> g_textMask;
static int g_textMaskW = 0;
static int g_textMaskH = 0;

// time variables
double lastTime = 0.0;
double accumulator = 0.0;
float simSpeed = 1.0f;          // 1.0 = real-time, 2.0 = 2x faster, etc.
int maxStepsPerFrame = 8;       // cap to avoid death-spiral

namespace {

struct IconVec2 {
    float x = 0.0f;
    float y = 0.0f;
};

struct IconColor {
    unsigned char r = 0;
    unsigned char g = 0;
    unsigned char b = 0;
    unsigned char a = 0;
};

static constexpr int kThemeDark = 0;
static constexpr int kThemeLight = 1;
static constexpr IconColor kLogoRed{232, 29, 47, 255};
static constexpr IconColor kLogoLightBg{250, 250, 249, 255};
static constexpr IconColor kLogoDarkBg{23, 27, 31, 255};

static float clamp01(float x) {
    return std::max(0.0f, std::min(1.0f, x));
}

static float distSqToSegment(float px, float py, IconVec2 a, IconVec2 b) {
    const float vx = b.x - a.x;
    const float vy = b.y - a.y;
    const float wx = px - a.x;
    const float wy = py - a.y;
    const float vv = vx * vx + vy * vy;
    const float t = (vv > 1.0e-12f) ? clamp01((wx * vx + wy * vy) / vv) : 0.0f;
    const float dx = px - (a.x + t * vx);
    const float dy = py - (a.y + t * vy);
    return dx * dx + dy * dy;
}

static float distToPolyline(float px, float py, const IconVec2* pts, int count) {
    float best = 1.0e9f;
    for (int i = 0; i + 1 < count; ++i) {
        best = std::min(best, distSqToSegment(px, py, pts[i], pts[i + 1]));
    }
    return std::sqrt(best);
}

static float coverageForDisk(float dist, float radius, float aa) {
    if (dist <= radius - aa) return 1.0f;
    if (dist >= radius + aa) return 0.0f;
    return clamp01((radius + aa - dist) / std::max(1.0e-6f, 2.0f * aa));
}

static float coverageForStroke(float dist, float halfWidth, float aa) {
    if (dist <= halfWidth - aa) return 1.0f;
    if (dist >= halfWidth + aa) return 0.0f;
    return clamp01((halfWidth + aa - dist) / std::max(1.0e-6f, 2.0f * aa));
}

// Steps allowed per frame.  The simulation gets a fixed wall-clock budget per
// frame; when a step costs more than that, one step per frame runs and the
// simulated clock simply falls behind real time instead of the frame rate
// collapsing (the 3D workspaces previously ran up to 8 steps per frame).
static int computeWorkspaceStepCap(int workspace, float recentStepMs, int fallbackCap) {
    (void)workspace;
    fallbackCap = std::max(1, fallbackCap);
    if (!(recentStepMs > 0.0f)) return std::min(fallbackCap, 2);
    constexpr float kSimBudgetMs = 14.0f;
    const int byBudget = (int)(kSimBudgetMs / std::max(0.1f, recentStepMs));
    return std::clamp(byBudget, 1, fallbackCap);
}

static void blendOver(unsigned char& dstR,
                      unsigned char& dstG,
                      unsigned char& dstB,
                      unsigned char& dstA,
                      IconColor src,
                      float coverage)
{
    const float sa = clamp01((src.a / 255.0f) * coverage);
    const float da = dstA / 255.0f;
    const float outA = sa + da * (1.0f - sa);
    if (outA <= 1.0e-6f) {
        dstR = dstG = dstB = dstA = 0;
        return;
    }

    const float sr = src.r / 255.0f;
    const float sg = src.g / 255.0f;
    const float sb = src.b / 255.0f;
    const float dr = dstR / 255.0f;
    const float dg = dstG / 255.0f;
    const float db = dstB / 255.0f;

    const float outR = (sr * sa + dr * da * (1.0f - sa)) / outA;
    const float outG = (sg * sa + dg * da * (1.0f - sa)) / outA;
    const float outB = (sb * sa + db * da * (1.0f - sa)) / outA;

    dstR = (unsigned char)std::lround(clamp01(outR) * 255.0f);
    dstG = (unsigned char)std::lround(clamp01(outG) * 255.0f);
    dstB = (unsigned char)std::lround(clamp01(outB) * 255.0f);
    dstA = (unsigned char)std::lround(clamp01(outA) * 255.0f);
}

static std::string findExistingPath(std::initializer_list<const char*> candidates) {
    for (const char* rel : candidates) {
        if (rel && rel[0] && std::filesystem::exists(rel)) {
            return std::string(rel);
        }
    }
    return {};
}

static bool loadViziorFonts(ImGuiIO& io, float dpiScale = 1.0f) {
    io.Fonts->Clear();

    ImFontConfig cfg{};
    cfg.OversampleH = 4;
    cfg.OversampleV = 4;
    cfg.PixelSnapH = false;
    cfg.RasterizerMultiply = 1.08f;

    const float fontSize = 17.0f * std::max(1.0f, dpiScale);
    const std::string roboto = findExistingPath({
        "external/imgui/misc/fonts/Roboto-Medium.ttf",
        "../external/imgui/misc/fonts/Roboto-Medium.ttf",
        "../../external/imgui/misc/fonts/Roboto-Medium.ttf"
    });

    if (!roboto.empty()) {
        if (ImFont* font = io.Fonts->AddFontFromFileTTF(roboto.c_str(), fontSize, &cfg)) {
            io.FontDefault = font;
            return true;
        }
    }

    io.FontDefault = io.Fonts->AddFontDefault();
    return false;
}

static void rasterViziorIcon(int w, int h, int themeMode, std::vector<unsigned char>& out) {
    out.assign((size_t)w * (size_t)h * 4u, 0u);

    const IconColor circleFill = (themeMode == kThemeLight) ? kLogoLightBg : kLogoDarkBg;
    const float aa = 0.90f / (float)std::max(1, std::max(w, h));
    const float circleR = 0.43f;
    const float borderHalf = 0.014f;

    const IconVec2 serifL[3] = {{0.24f, 0.29f}, {0.36f, 0.29f}, {0.40f, 0.33f}};
    const IconVec2 serifR[3] = {{0.76f, 0.29f}, {0.64f, 0.29f}, {0.60f, 0.33f}};
    const IconVec2 outerV[3] = {{0.33f, 0.31f}, {0.50f, 0.72f}, {0.67f, 0.31f}};
    const IconVec2 innerCutV[3] = {{0.40f, 0.35f}, {0.50f, 0.61f}, {0.60f, 0.35f}};
    const IconVec2 innerCoreV[3] = {{0.45f, 0.40f}, {0.50f, 0.53f}, {0.55f, 0.40f}};

    for (int j = 0; j < h; ++j) {
        for (int i = 0; i < w; ++i) {
            const float x = (i + 0.5f) / (float)w;
            const float y = (j + 0.5f) / (float)h;
            const float dx = x - 0.5f;
            const float dy = y - 0.5f;
            const float dCircle = std::sqrt(dx * dx + dy * dy);
            unsigned char r = 0, g = 0, b = 0, a = 0;

            const float circleCov = coverageForDisk(dCircle, circleR, aa);
            blendOver(r, g, b, a, circleFill, circleCov);

            if (themeMode == kThemeLight) {
                const float ringCov = circleCov * coverageForStroke(std::fabs(dCircle - circleR), borderHalf, aa * 1.6f);
                blendOver(r, g, b, a, kLogoRed, ringCov);
            }

            const float serifDist = std::min(distToPolyline(x, y, serifL, 3), distToPolyline(x, y, serifR, 3));
            const float outerDist = std::min(distToPolyline(x, y, outerV, 3), serifDist);
            const float cutDist = distToPolyline(x, y, innerCutV, 3);
            const float coreDist = distToPolyline(x, y, innerCoreV, 3);

            blendOver(r, g, b, a, kLogoRed, circleCov * coverageForStroke(outerDist, 0.072f, aa * 1.8f));
            blendOver(r, g, b, a, circleFill, circleCov * coverageForStroke(cutDist, 0.046f, aa * 1.6f));
            blendOver(r, g, b, a, kLogoRed, circleCov * coverageForStroke(coreDist, 0.022f, aa * 1.4f));

            const size_t idx = ((size_t)j * (size_t)w + (size_t)i) * 4u;
            out[idx + 0] = r;
            out[idx + 1] = g;
            out[idx + 2] = b;
            out[idx + 3] = a;
        }
    }
}

static void setViziorWindowIcon(GLFWwindow* win, int themeMode) {
    std::vector<unsigned char> icon32;
    std::vector<unsigned char> icon64;
    rasterViziorIcon(32, 32, themeMode, icon32);
    rasterViziorIcon(64, 64, themeMode, icon64);
    GLFWimage images[2];
    images[0].width = 32;
    images[0].height = 32;
    images[0].pixels = icon32.data();
    images[1].width = 64;
    images[1].height = 64;
    images[1].pixels = icon64.data();
    glfwSetWindowIcon(win, 2, images);
}

struct StartupWindowConfig {
    int width = 1480;
    int height = 920;
    int posX = 0;
    int posY = 0;
    float uiScale = 0.80f;
    bool hasPosition = false;
};

static StartupWindowConfig computeStartupWindowConfig() {
    StartupWindowConfig cfg;
    GLFWmonitor* monitor = glfwGetPrimaryMonitor();
    if (!monitor) return cfg;

    int workX = 0, workY = 0, workW = 0, workH = 0;
    glfwGetMonitorWorkarea(monitor, &workX, &workY, &workW, &workH);
    if (workW <= 0 || workH <= 0) return cfg;

    const float fit = std::clamp(std::min((float)workW / 1480.0f, (float)workH / 920.0f), 0.72f, 1.18f);
    cfg.width = std::clamp((int)std::lround(1480.0f * fit), 960, std::max(960, workW));
    cfg.height = std::clamp((int)std::lround(920.0f * fit), 640, std::max(640, workH));
    cfg.posX = workX + std::max(0, (workW - cfg.width) / 2);
    cfg.posY = workY + std::max(0, (workH - cfg.height) / 2);
    cfg.uiScale = std::clamp(0.80f * std::sqrt(std::max(0.55f, fit)), 0.65f, 0.95f);
    cfg.hasPosition = true;
    return cfg;
}

struct VolumeRenderTargetSize {
    int width = 0;
    int height = 0;
};

static bool nearlyEqual(float a, float b, float eps = 1.0e-4f) {
    return std::fabs(a - b) <= eps;
}

struct VolumeRenderCacheState {
    bool valid = false;
    double lastRenderTime = 0.0;
    unsigned long long lastSimVersion = 0;
    int lastWidth = 0;
    int lastHeight = 0;
    int lastViewMode = -1;
    int lastSliceAxis = -1;
    int lastSliceIndex = -1;
    int lastDebugField = -1;
    float lastYaw = 0.0f;
    float lastPitch = 0.0f;
    float lastZoom = 0.0f;
    float lastDensity = 0.0f;
    float lastSurfaceThreshold = 0.0f;
    float dynamicScale = 1.0f;
    float smoothedRenderMs = 0.0f;
};

static VolumeRenderTargetSize computeVolumeRenderTargetSize(GLFWwindow* win,
                                                            float logicalWidth,
                                                            float logicalHeight,
                                                            float renderScale,
                                                            int minDim = 192,
                                                            int maxDim = 768)
{
    int fbW = 0;
    int fbH = 0;
    glfwGetFramebufferSize(win, &fbW, &fbH);

    float dpiX = 1.0f;
    float dpiY = 1.0f;
    glfwGetWindowContentScale(win, &dpiX, &dpiY);
    dpiX = std::max(1.0f, dpiX);
    dpiY = std::max(1.0f, dpiY);

    const float fallbackLogicalW = std::max(320.0f, 0.46f * (float)std::max(1, fbW) / dpiX);
    const float fallbackLogicalH = std::max(220.0f, 0.46f * (float)std::max(1, fbH) / dpiY);
    const float safeLogicalW = (logicalWidth > 1.0f) ? logicalWidth : fallbackLogicalW;
    const float safeLogicalH = (logicalHeight > 1.0f) ? logicalHeight : fallbackLogicalH;
    const float safeScale = std::clamp(renderScale, 0.25f, 2.0f);

    int targetW = (int)std::lround(safeLogicalW * dpiX * safeScale);
    int targetH = (int)std::lround(safeLogicalH * dpiY * safeScale);

    targetW = std::clamp(targetW, minDim, maxDim);
    targetH = std::clamp(targetH, minDim, maxDim);
    return VolumeRenderTargetSize{targetW, targetH};
}

static float effectiveAdaptiveRenderScale(const VolumeRenderCacheState& cache, float userScale) {
    const float dynamicScale = std::clamp(cache.dynamicScale, 0.45f, 1.0f);
    return std::clamp(userScale * dynamicScale, 0.25f, 2.0f);
}

static float renderBudgetMs(bool throttled, float renderFps) {
    if (throttled) {
        return 1000.0f / std::max(4.0f, renderFps);
    }
    return 33.0f;
}

static void updateAdaptiveRenderScale(VolumeRenderCacheState& cache, float renderMs, float budgetMs) {
    if (!(renderMs > 0.0f) || !(budgetMs > 0.0f)) return;

    if (cache.smoothedRenderMs <= 0.0f) {
        cache.smoothedRenderMs = renderMs;
    } else {
        cache.smoothedRenderMs = 0.82f * cache.smoothedRenderMs + 0.18f * renderMs;
    }

    float nextScale = (cache.dynamicScale > 0.0f) ? cache.dynamicScale : 1.0f;
    if (cache.smoothedRenderMs > budgetMs * 1.20f) {
        nextScale *= 0.88f;
    } else if (cache.smoothedRenderMs < budgetMs * 0.55f) {
        nextScale *= 1.04f;
    }

    cache.dynamicScale = std::clamp(nextScale, 0.45f, 1.0f);
}


struct OfflineFitRect {
    int x = 0;
    int y = 0;
    int width = 0;
    int height = 0;
};

struct OfflineFrameImage {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgba;
};

static std::array<uint8_t, 4> themeCanvasColor(int themeMode) {
    if (themeMode == kThemeLight) {
        return {242u, 241u, 239u, 255u};
    }
    return {14u, 17u, 20u, 255u};
}

static std::vector<uint8_t> makeSolidCanvasRGBA(int width,
                                                int height,
                                                uint8_t r,
                                                uint8_t g,
                                                uint8_t b,
                                                uint8_t a = 255)
{
    std::vector<uint8_t> out((std::size_t)std::max(0, width) * (std::size_t)std::max(0, height) * 4u, 0u);
    for (std::size_t i = 0; i + 3 < out.size(); i += 4u) {
        out[i + 0] = r;
        out[i + 1] = g;
        out[i + 2] = b;
        out[i + 3] = a;
    }
    return out;
}

static void alphaCompositeOverOpaque(std::vector<uint8_t>& dst,
                                     const std::vector<uint8_t>& src,
                                     float globalAlpha = 1.0f)
{
    if (dst.size() != src.size()) return;
    const float alphaScale = std::clamp(globalAlpha, 0.0f, 1.0f);
    const std::size_t count = dst.size() / 4u;
    for (std::size_t px = 0; px < count; ++px) {
        const std::size_t idx = px * 4u;
        const float sa = (src[idx + 3] / 255.0f) * alphaScale;
        if (sa <= 1.0e-6f) continue;
        const float inv = 1.0f - sa;
        dst[idx + 0] = (uint8_t)std::lround(std::clamp(src[idx + 0] * sa + dst[idx + 0] * inv, 0.0f, 255.0f));
        dst[idx + 1] = (uint8_t)std::lround(std::clamp(src[idx + 1] * sa + dst[idx + 1] * inv, 0.0f, 255.0f));
        dst[idx + 2] = (uint8_t)std::lround(std::clamp(src[idx + 2] * sa + dst[idx + 2] * inv, 0.0f, 255.0f));
        dst[idx + 3] = 255;
    }
}

static bool readTextureRGBA(unsigned int texture,
                            int width,
                            int height,
                            std::vector<uint8_t>& out)
{
    if (texture == 0u || width <= 0 || height <= 0) return false;
    out.resize((std::size_t)width * (std::size_t)height * 4u);
    glBindTexture(GL_TEXTURE_2D, texture);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, out.data());
    return glGetError() == GL_NO_ERROR;
}

static OfflineFitRect computeAspectFitRect(int srcWidth,
                                           int srcHeight,
                                           int dstWidth,
                                           int dstHeight)
{
    OfflineFitRect rect;
    if (srcWidth <= 0 || srcHeight <= 0 || dstWidth <= 0 || dstHeight <= 0) return rect;
    const float scale = std::min((float)dstWidth / (float)srcWidth,
                                 (float)dstHeight / (float)srcHeight);
    rect.width = std::max(1, (int)std::lround((float)srcWidth * scale));
    rect.height = std::max(1, (int)std::lround((float)srcHeight * scale));
    rect.x = std::max(0, (dstWidth - rect.width) / 2);
    rect.y = std::max(0, (dstHeight - rect.height) / 2);
    return rect;
}

static std::vector<uint8_t> scaleOpaqueRGBAWithLetterbox(const std::vector<uint8_t>& src,
                                                         int srcWidth,
                                                         int srcHeight,
                                                         int dstWidth,
                                                         int dstHeight,
                                                         uint8_t bgR,
                                                         uint8_t bgG,
                                                         uint8_t bgB,
                                                         OfflineFitRect* outRect = nullptr)
{
    std::vector<uint8_t> dst = makeSolidCanvasRGBA(dstWidth, dstHeight, bgR, bgG, bgB, 255);
    if (srcWidth <= 0 || srcHeight <= 0 || src.size() != (std::size_t)srcWidth * (std::size_t)srcHeight * 4u) {
        if (outRect) *outRect = {};
        return dst;
    }

    const OfflineFitRect rect = computeAspectFitRect(srcWidth, srcHeight, dstWidth, dstHeight);
    if (outRect) *outRect = rect;
    if (rect.width <= 0 || rect.height <= 0) return dst;

    auto sample = [&](float x, float y, int channel) -> float {
        x = std::clamp(x, 0.0f, (float)std::max(0, srcWidth - 1));
        y = std::clamp(y, 0.0f, (float)std::max(0, srcHeight - 1));
        const int x0 = (int)std::floor(x);
        const int y0 = (int)std::floor(y);
        const int x1 = std::min(x0 + 1, srcWidth - 1);
        const int y1 = std::min(y0 + 1, srcHeight - 1);
        const float tx = x - (float)x0;
        const float ty = y - (float)y0;
        auto at = [&](int sx, int sy) -> float {
            return (float)src[((std::size_t)sy * (std::size_t)srcWidth + (std::size_t)sx) * 4u + (std::size_t)channel];
        };
        const float c00 = at(x0, y0);
        const float c10 = at(x1, y0);
        const float c01 = at(x0, y1);
        const float c11 = at(x1, y1);
        const float c0 = c00 * (1.0f - tx) + c10 * tx;
        const float c1 = c01 * (1.0f - tx) + c11 * tx;
        return c0 * (1.0f - ty) + c1 * ty;
    };

    for (int y = 0; y < rect.height; ++y) {
        const float srcY = ((y + 0.5f) / (float)rect.height) * (float)srcHeight - 0.5f;
        for (int x = 0; x < rect.width; ++x) {
            const float srcX = ((x + 0.5f) / (float)rect.width) * (float)srcWidth - 0.5f;
            const std::size_t dstIdx = ((std::size_t)(rect.y + y) * (std::size_t)dstWidth + (std::size_t)(rect.x + x)) * 4u;
            dst[dstIdx + 0] = (uint8_t)std::lround(sample(srcX, srcY, 0));
            dst[dstIdx + 1] = (uint8_t)std::lround(sample(srcX, srcY, 1));
            dst[dstIdx + 2] = (uint8_t)std::lround(sample(srcX, srcY, 2));
            dst[dstIdx + 3] = 255;
        }
    }
    return dst;
}

static void drawFilledCircleOnCanvas(std::vector<uint8_t>& canvas,
                                     int canvasWidth,
                                     int canvasHeight,
                                     float cx,
                                     float cy,
                                     float radius,
                                     uint8_t r,
                                     uint8_t g,
                                     uint8_t b,
                                     uint8_t a)
{
    if (canvasWidth <= 0 || canvasHeight <= 0 || radius <= 0.0f) return;
    const int x0 = std::max(0, (int)std::floor(cx - radius - 1.0f));
    const int x1 = std::min(canvasWidth - 1, (int)std::ceil(cx + radius + 1.0f));
    const int y0 = std::max(0, (int)std::floor(cy - radius - 1.0f));
    const int y1 = std::min(canvasHeight - 1, (int)std::ceil(cy + radius + 1.0f));
    const float alpha = a / 255.0f;
    for (int y = y0; y <= y1; ++y) {
        for (int x = x0; x <= x1; ++x) {
            const float dx = (x + 0.5f) - cx;
            const float dy = (y + 0.5f) - cy;
            const float dist2 = dx * dx + dy * dy;
            if (dist2 > radius * radius) continue;
            const std::size_t idx = ((std::size_t)y * (std::size_t)canvasWidth + (std::size_t)x) * 4u;
            const float inv = 1.0f - alpha;
            canvas[idx + 0] = (uint8_t)std::lround(std::clamp(r * alpha + canvas[idx + 0] * inv, 0.0f, 255.0f));
            canvas[idx + 1] = (uint8_t)std::lround(std::clamp(g * alpha + canvas[idx + 1] * inv, 0.0f, 255.0f));
            canvas[idx + 2] = (uint8_t)std::lround(std::clamp(b * alpha + canvas[idx + 2] * inv, 0.0f, 255.0f));
            canvas[idx + 3] = 255;
        }
    }
}

template <typename ParticleContainer>
static void drawParticlesOnCanvas(std::vector<uint8_t>& canvas,
                                  int canvasWidth,
                                  int canvasHeight,
                                  const OfflineFitRect& rect,
                                  const ParticleContainer& particles,
                                  float domainWidth,
                                  float domainHeight)
{
    if (particles.empty() || rect.width <= 0 || rect.height <= 0) return;
    const float safeDomainX = std::max(1.0e-6f, domainWidth);
    const float safeDomainY = std::max(1.0e-6f, domainHeight);
    const float radius = std::max(2.0f, 0.0035f * (float)std::max(rect.width, rect.height));
    for (const auto& p : particles) {
        const float px = p.x / safeDomainX;
        const float py = p.y / safeDomainY;
        if (px < 0.0f || px > 1.0f || py < 0.0f || py > 1.0f) continue;
        const float sx = rect.x + px * (float)rect.width;
        const float sy = rect.y + (1.0f - py) * (float)rect.height;
        drawFilledCircleOnCanvas(canvas, canvasWidth, canvasHeight, sx, sy, radius, 255, 245, 120, 230);
    }
}

static bool writeTgaImage(const std::filesystem::path& path,
                          int width,
                          int height,
                          const std::vector<uint8_t>& rgba)
{
    if (width <= 0 || height <= 0) return false;
    if (rgba.size() != (std::size_t)width * (std::size_t)height * 4u) return false;

    std::ofstream out(path, std::ios::binary);
    if (!out) return false;

    uint8_t header[18] = {};
    header[2] = 2; // uncompressed true-color
    header[12] = (uint8_t)(width & 0xFF);
    header[13] = (uint8_t)((width >> 8) & 0xFF);
    header[14] = (uint8_t)(height & 0xFF);
    header[15] = (uint8_t)((height >> 8) & 0xFF);
    header[16] = 32;
    header[17] = 0x28; // 8-bit alpha + top-left origin
    out.write(reinterpret_cast<const char*>(header), sizeof(header));

    std::vector<uint8_t> bgra(rgba.size(), 0u);
    for (std::size_t i = 0; i + 3 < rgba.size(); i += 4u) {
        bgra[i + 0] = rgba[i + 2];
        bgra[i + 1] = rgba[i + 1];
        bgra[i + 2] = rgba[i + 0];
        bgra[i + 3] = rgba[i + 3];
    }
    out.write(reinterpret_cast<const char*>(bgra.data()), (std::streamsize)bgra.size());
    return (bool)out;
}

static std::string shellQuote(const std::filesystem::path& path) {
    std::string s = path.generic_string();
    std::string out;
    out.reserve(s.size() + 8u);
    out.push_back('"');
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else out.push_back(c);
    }
    out.push_back('"');
    return out;
}

// The slice colour map (1 - exp(-value)) was tuned on the SI values of the
// 1 m box.  Pressure (p / rho), divergence, speed and level-set distance
// change with the size of the box (dynamic similarity with gravity fixed:
// p / rho and distance x L, speed x sqrt(L), divergence / sqrt(L), L = box
// size / 1 m), so they are shown in the units of the box and the same scene
// looks the same at any box size.  The water raster is a fill fraction.
static void scaleWater3DSliceForDisplay(MACWater3D::SliceData& slice, int field, const MACWater3D& water3D) {
    const float L = water3D.boxSize();
    if (!(L > 0.0f) || std::fabs(L - 1.0f) < 1.0e-5f) return;
    float factor = 1.0f;
    switch (static_cast<MACWater3D::DebugField>(field)) {
        case MACWater3D::DebugField::Pressure:   factor = 1.0f / L; break;
        case MACWater3D::DebugField::Divergence: factor = std::sqrt(L); break;
        case MACWater3D::DebugField::Speed:      factor = 1.0f / std::sqrt(L); break;
        case MACWater3D::DebugField::LevelSet:   factor = 1.0f / L; break;
        default: return;
    }
    for (float& value : slice.values) value *= factor;
}

static bool captureWorkspaceFrame(int workspace,
                                  const UI::Settings& renderUi,
                                  MAC2D& sim,
                                  MACWater& waterSim,
                                  MACSmoke3D& smoke3D,
                                  MACWater3D& water3D,
                                  MACCoupledSim& coupled,
                                  SmokeRenderer& bakeRenderer,
                                  int outputWidth,
                                  int outputHeight,
                                  OfflineFrameImage& outImage,
                                  std::string& outError)
{
    outError.clear();
    outImage = {};
    const auto bg = themeCanvasColor(renderUi.themeMode);

    SmokeRenderSettings smokeRender;
    OverlaySettings overlay;
    UI::BuildRenderSettings(renderUi, smokeRender, overlay);
    WaterRenderSettings waterRender;
    UI::BuildWaterRenderSettings(renderUi, waterRender);

    auto finalize2DLike = [&](const std::vector<uint8_t>& rgba,
                              int srcWidth,
                              int srcHeight,
                              const std::function<void(std::vector<uint8_t>&, int, int, const OfflineFitRect&)>& decorate) {
        if (rgba.size() != (std::size_t)srcWidth * (std::size_t)srcHeight * 4u) {
            outError = "Texture readback size mismatch.";
            return false;
        }
        OfflineFitRect fit;
        outImage.width = outputWidth;
        outImage.height = outputHeight;
        outImage.rgba = scaleOpaqueRGBAWithLetterbox(rgba, srcWidth, srcHeight, outputWidth, outputHeight,
                                                     bg[0], bg[1], bg[2], &fit);
        decorate(outImage.rgba, outputWidth, outputHeight, fit);
        return true;
    };

    switch (workspace) {
        case UI::kWorkspaceSmoke2D: {
            bakeRenderer.resize(sim.nx, sim.ny);
            bakeRenderer.updateFromSim(sim, smokeRender, overlay);
            std::vector<uint8_t> smokeRGBA;
            if (!readTextureRGBA(bakeRenderer.smokeTex(), bakeRenderer.width(), bakeRenderer.height(), smokeRGBA)) {
                outError = "Failed to read Smoke 2D texture.";
                return false;
            }
            std::vector<uint8_t> opaque = makeSolidCanvasRGBA(sim.nx, sim.ny, bg[0], bg[1], bg[2], 255);
            alphaCompositeOverOpaque(opaque, smokeRGBA, 1.0f);
            if (overlay.showDiv) {
                std::vector<uint8_t> divRGBA;
                if (readTextureRGBA(bakeRenderer.divTex(), bakeRenderer.width(), bakeRenderer.height(), divRGBA)) {
                    alphaCompositeOverOpaque(opaque, divRGBA, 1.0f);
                }
            }
            if (overlay.showVort) {
                std::vector<uint8_t> vortRGBA;
                if (readTextureRGBA(bakeRenderer.vortTex(), bakeRenderer.width(), bakeRenderer.height(), vortRGBA)) {
                    alphaCompositeOverOpaque(opaque, vortRGBA, 1.0f);
                }
            }
            return finalize2DLike(opaque, sim.nx, sim.ny,
                                  [](std::vector<uint8_t>&, int, int, const OfflineFitRect&) {});
        }
        case UI::kWorkspaceWater2D: {
            bakeRenderer.resize(waterSim.nx, waterSim.ny);
            bakeRenderer.updateWaterFromSim(waterSim, waterRender);
            std::vector<uint8_t> waterRGBA;
            if (!readTextureRGBA(bakeRenderer.waterTex(), bakeRenderer.width(), bakeRenderer.height(), waterRGBA)) {
                outError = "Failed to read Water 2D texture.";
                return false;
            }
            std::vector<uint8_t> opaque = makeSolidCanvasRGBA(waterSim.nx, waterSim.ny, bg[0], bg[1], bg[2], 255);
            alphaCompositeOverOpaque(opaque, waterRGBA, 1.0f);
            return finalize2DLike(opaque, waterSim.nx, waterSim.ny,
                                  [&](std::vector<uint8_t>& canvas, int canvasW, int canvasH, const OfflineFitRect& fit) {
                                      if (renderUi.offlineBakeIncludeParticles && renderUi.showWaterParticles) {
                                          drawParticlesOnCanvas(canvas, canvasW, canvasH, fit,
                                                                waterSim.particles,
                                                                waterSim.nx * waterSim.dx,
                                                                waterSim.ny * waterSim.dx);
                                      }
                                  });
        }
        case UI::kWorkspaceSmoke3D: {
            const int viewMode = std::clamp(renderUi.smoke3DViewMode, 0, 1);
            if (viewMode == 1) {
                const int axis = std::clamp(renderUi.smoke3DSliceAxis, 0, 2);
                const int maxSlice = (axis == 0)
                    ? std::max(0, smoke3D.nz - 1)
                    : (axis == 1)
                        ? std::max(0, smoke3D.ny - 1)
                        : std::max(0, smoke3D.nx - 1);
                const int sliceIndex = std::clamp(renderUi.smoke3DSliceIndex, 0, maxSlice);
                const int field = std::clamp(renderUi.smoke3DDebugField, 0, 4);
                auto slice = smoke3D.copyDebugSlice(
                    static_cast<MACSmoke3D::SliceAxis>(axis),
                    sliceIndex,
                    static_cast<MACSmoke3D::DebugField>(field));
                bakeRenderer.updateSmokeFromSlice(slice.values, slice.solid, slice.width, slice.height, field, smokeRender);
                std::vector<uint8_t> smokeRGBA;
                if (!readTextureRGBA(bakeRenderer.smokeTex(), bakeRenderer.width(), bakeRenderer.height(), smokeRGBA)) {
                    outError = "Failed to read Smoke 3D slice texture.";
                    return false;
                }
                std::vector<uint8_t> opaque = makeSolidCanvasRGBA(slice.width, slice.height, bg[0], bg[1], bg[2], 255);
                alphaCompositeOverOpaque(opaque, smokeRGBA, 1.0f);
                return finalize2DLike(opaque, slice.width, slice.height,
                                      [](std::vector<uint8_t>&, int, int, const OfflineFitRect&) {});
            }
            bakeRenderer.resize(outputWidth, outputHeight);
            bakeRenderer.updateSmokeFromVolume(smoke3D.smoke, smoke3D.temp, smoke3D.solid,
                                               smoke3D.nx, smoke3D.ny, smoke3D.nz,
                                               renderUi.smoke3DViewYawDeg,
                                               renderUi.smoke3DViewPitchDeg,
                                               renderUi.smoke3DViewZoom,
                                               renderUi.smoke3DVolumeDensity,
                                               smokeRender);
            outImage.width = bakeRenderer.width();
            outImage.height = bakeRenderer.height();
            if (!readTextureRGBA(bakeRenderer.smokeTex(), outImage.width, outImage.height, outImage.rgba)) {
                outError = "Failed to read Smoke 3D volume texture.";
                return false;
            }
            return true;
        }
        case UI::kWorkspaceWater3D: {
            const int viewMode = std::clamp(renderUi.water3DViewMode, 0, 2);
            if (viewMode == 1) {
                const int axis = std::clamp(renderUi.water3DSliceAxis, 0, 2);
                const int maxSlice = (axis == 0)
                    ? std::max(0, water3D.nz - 1)
                    : (axis == 1)
                        ? std::max(0, water3D.ny - 1)
                        : std::max(0, water3D.nx - 1);
                const int sliceIndex = std::clamp(renderUi.water3DSliceIndex, 0, maxSlice);
                const int field = std::clamp(renderUi.water3DDebugField, 0, 4);
                auto slice = water3D.copyDebugSlice(
                    static_cast<MACWater3D::SliceAxis>(axis),
                    sliceIndex,
                    static_cast<MACWater3D::DebugField>(field));
                scaleWater3DSliceForDisplay(slice, field, water3D);
                bakeRenderer.updateWaterFromSlice(slice.values, slice.solid, slice.width, slice.height, waterRender);
                std::vector<uint8_t> waterRGBA;
                if (!readTextureRGBA(bakeRenderer.waterTex(), bakeRenderer.width(), bakeRenderer.height(), waterRGBA)) {
                    outError = "Failed to read Water 3D slice texture.";
                    return false;
                }
                std::vector<uint8_t> opaque = makeSolidCanvasRGBA(slice.width, slice.height, bg[0], bg[1], bg[2], 255);
                alphaCompositeOverOpaque(opaque, waterRGBA, 1.0f);
                return finalize2DLike(opaque, slice.width, slice.height,
                                      [](std::vector<uint8_t>&, int, int, const OfflineFitRect&) {});
            }
            bakeRenderer.resize(outputWidth, outputHeight);
            water3D.syncHostVolume();
            bakeRenderer.setWaterSolidSdf(water3D.solidNodePhi(), water3D.nx, water3D.ny, water3D.nz, water3D.dx,
                                          water3D.solidSdfVersion(), water3D.effectiveBorderThickness(), water3D.params.openTop);
            bakeRenderer.updateWaterFromVolume(water3D.water, water3D.solid,
                                               water3D.nx, water3D.ny, water3D.nz,
                                               viewMode,
                                               renderUi.water3DViewYawDeg,
                                               renderUi.water3DViewPitchDeg,
                                               renderUi.water3DViewZoom,
                                               renderUi.water3DVolumeDensity,
                                               renderUi.water3DSurfaceThreshold,
                                               waterRender);
            outImage.width = bakeRenderer.width();
            outImage.height = bakeRenderer.height();
            if (!readTextureRGBA(bakeRenderer.waterTex(), outImage.width, outImage.height, outImage.rgba)) {
                outError = "Failed to read Water 3D texture.";
                return false;
            }
            return true;
        }
        case UI::kWorkspaceCoupled: {
            bakeRenderer.resize(coupled.nx, coupled.ny);
            bakeRenderer.updateFromSim(coupled, smokeRender, overlay);
            bakeRenderer.updateWaterFromSim(coupled, waterRender);
            std::vector<uint8_t> smokeRGBA;
            std::vector<uint8_t> waterRGBA;
            if (!readTextureRGBA(bakeRenderer.smokeTex(), bakeRenderer.width(), bakeRenderer.height(), smokeRGBA)) {
                outError = "Failed to read coupled smoke texture.";
                return false;
            }
            if (!readTextureRGBA(bakeRenderer.waterTex(), bakeRenderer.width(), bakeRenderer.height(), waterRGBA)) {
                outError = "Failed to read coupled water texture.";
                return false;
            }
            std::vector<uint8_t> opaque = makeSolidCanvasRGBA(coupled.nx, coupled.ny, bg[0], bg[1], bg[2], 255);
            alphaCompositeOverOpaque(opaque, smokeRGBA, 1.0f);
            alphaCompositeOverOpaque(opaque, waterRGBA, std::clamp(renderUi.combinedWaterAlpha, 0.0f, 1.0f));
            return finalize2DLike(opaque, coupled.nx, coupled.ny,
                                  [&](std::vector<uint8_t>& canvas, int canvasW, int canvasH, const OfflineFitRect& fit) {
                                      if (renderUi.offlineBakeIncludeParticles && renderUi.combinedShowParticles) {
                                          drawParticlesOnCanvas(canvas, canvasW, canvasH, fit,
                                                                coupled.particles,
                                                                coupled.nx * coupled.dx,
                                                                coupled.ny * coupled.dx);
                                      }
                                  });
        }
        default:
            break;
    }

    outError = "Unsupported workspace.";
    return false;
}

} // namespace

int main()
{
    if (!glfwInit()) return 1;
    lastTime = glfwGetTime();

    // OpenGL / GLFW hints
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 2);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE);

    StartupWindowConfig startupWindow = computeStartupWindowConfig();
    // VIZIOR_WINDOW_SIZE=W,H gives the window a fixed size instead of one fitted to the monitor (frame
    // grabs that do not depend on the display); the UI scale follows the same rule as the fitted size.
    if (const char* ws = std::getenv("VIZIOR_WINDOW_SIZE")) {
        int w = 0, h = 0;
        if (std::sscanf(ws, "%d,%d", &w, &h) == 2 && w >= 640 && h >= 480) {
            const float fit = std::clamp(std::min((float)w / 1480.0f, (float)h / 920.0f), 0.72f, 1.18f);
            startupWindow.width = w;
            startupWindow.height = h;
            startupWindow.uiScale = std::clamp(0.80f * std::sqrt(std::max(0.55f, fit)), 0.65f, 0.95f);
        }
    }
    // VIZIOR_UI_NO_INPUT=1: the window does not take the focus and the panels ignore mouse and keyboard
    // (unattended UI test runs on a desktop somebody may be using).
    const bool uiNoInput = [] { const char* v = std::getenv("VIZIOR_UI_NO_INPUT"); return v != nullptr && v[0] != '0'; }();
    if (uiNoInput) {
        glfwWindowHint(GLFW_FOCUSED, GLFW_FALSE);
        glfwWindowHint(GLFW_FOCUS_ON_SHOW, GLFW_FALSE);
    }
    GLFWwindow* win = glfwCreateWindow(startupWindow.width, startupWindow.height, "Vizior | Fluid Research Engine", nullptr, nullptr);
    if (!win) return 1;
    if (startupWindow.hasPosition) {
        glfwSetWindowPos(win, startupWindow.posX, startupWindow.posY);
    }

    UI::Settings ui;
    ui.windowWidth = startupWindow.width;
    ui.windowHeight = startupWindow.height;
    ui.uiScale = startupWindow.uiScale;
    UI::Probe probe;
    glfwGetWindowSize(win, &ui.windowWidth, &ui.windowHeight);

    glfwMakeContextCurrent(win);
    // VIZIOR_VSYNC=0 turns vsync off: a hidden or locked window is otherwise
    // throttled to about one frame per second, which starves headless runs.
    {
        const char* vs = std::getenv("VIZIOR_VSYNC");
        glfwSwapInterval((vs != nullptr && vs[0] == '0') ? 0 : 1);
    }

    // ImGui init
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    // The layout file.  "_v2": the panels were reorganised on 2026-11-12 (UI/ui_internal.h) and a layout
    // saved before that would put the new panels in the old places; the old vizior_layout.ini is left
    // alone.  VIZIOR_LAYOUT_INI=path uses another file (test runs that must not touch the user's layout).
    static std::string layoutIni = "vizior_layout_v2.ini";
    if (const char* iniPath = std::getenv("VIZIOR_LAYOUT_INI")) {
        if (iniPath[0] != '\0') layoutIni = iniPath;
    }
    io.IniFilename = layoutIni.c_str();

    io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    io.ConfigFlags &= ~ImGuiConfigFlags_ViewportsEnable;   // disable OS-windows

    float dpiX = 1.0f;
    float dpiY = 1.0f;
    glfwGetWindowContentScale(win, &dpiX, &dpiY);
    loadViziorFonts(io, std::max(dpiX, dpiY));

    UI::ApplyViziorTheme(ui.themeMode);
    ImGui::GetStyle().ScaleAllSizes(ui.uiScale);
    io.FontGlobalScale = ui.uiScale;
    setViziorWindowIcon(win, ui.themeMode);
    int   appliedTheme   = ui.themeMode;
    float appliedUiScale = ui.uiScale;

    // tweak style when viewports enabled
    if (io.ConfigFlags & ImGuiConfigFlags_ViewportsEnable) {
        ImGuiStyle& style = ImGui::GetStyle();
        style.WindowRounding = 0.0f;
        style.Colors[ImGuiCol_WindowBg].w = 1.0f;
    }

    ImGui_ImplGlfw_InitForOpenGL(win, true);
    ImGui_ImplOpenGL3_Init("#version 150");

    // Renderer
    SmokeRenderer renderer(NX, NY);
    SmokeRenderer water3DRenderer(NX, NY);
    SmokeRenderer smoke3DRenderer(NX, NY);
    SmokeRenderer coupledRenderer(NX, NY);

    VolumeRenderCacheState smoke3DRenderCache;
    VolumeRenderCacheState water3DRenderCache;
    unsigned long long smoke3DSimVersion = 1;
    unsigned long long water3DSimVersion = 1;
    float lastSmoke2DStepMs = 0.0f;
    float lastWater2DStepMs = 0.0f;
    float lastCoupledStepMs = 0.0f;
    float lastSmoke3DStepMs = 0.0f;
    float lastWater3DStepMs = 0.0f;
    // Which limit of MACWater3D::timeStepLimits set the last Water 3D step.
    MACWater3D::StepLimit lastWater3DStepLimit = MACWater3D::StepLimit::Cap;
    // Simulated and wall seconds since the last update of UI::Settings::simRealTimeRatio.
    double realTimeWall = 0.0, realTimeSim = 0.0;
    auto invalidate3DRenderCaches = [&]() {
        smoke3DRenderCache = {};
        water3DRenderCache = {};
    };

    // Simulator
    float dx = 1.0f / NX;
    float dt_initial = 0.02f;


    // One shared pressure solver instance used by BOTH smoke and water.
    // The solver is reconfigured per-solve (nx/ny/BCs/masks), but it can reuse
    // internal allocations across both sims.
    PressureSolver sharedPressureSolver;

    // Cell size of a 3D grid whose longest side is `boxSize` metres long,
    // solid borders included (Smoke 3D: 1 m; Water 3D: "Box size (m)").
    auto dxForGrid = [](int gx, int gy, int gz, float boxSize = 1.0f) {
        return boxSize / (float)std::max({gx, gy, gz, 1});
    };
    // Box size, "Tank in metres" and the cell size of the Water 3D settings: src/water3d_setup.h (shared with
    // build/Water3DRun).
    auto applyWater3DTankToGrid = [](UI::Settings& s) { Water3DSetup::applyTankToGrid(s); };
    auto water3DCellSizeOf = [](const UI::Settings& s, int gx, int gy, int gz) { return Water3DSetup::cellSizeOf(s, gx, gy, gz); };

    MAC2D sim(NX, NY, dx, dt_initial);
    MACWater waterSim(NX, NY, dx, dt_initial);
    MACWater3D water3D(1, 1, 1, 1.0f, dt_initial);
    MACSmoke3D smoke3D(1, 1, 1, 1.0f, dt_initial);
    MACCoupledSim coupled(NX, NY, dx, dt_initial);

    // Make both sims use the same solver instance.
    sim.setSharedPressureSolver(&sharedPressureSolver);
    waterSim.setSharedPressureSolver(&sharedPressureSolver);
    coupled.setSharedPressureSolver(&sharedPressureSolver);

    // Rasterize MBZUAI text mask and apply to both simulations
    const std::string robotoPath = findExistingPath({
        "external/imgui/misc/fonts/Roboto-Medium.ttf",
        "../external/imgui/misc/fonts/Roboto-Medium.ttf",
        "../../external/imgui/misc/fonts/Roboto-Medium.ttf"
    });
    // Rasterize at the larger of (grid size, 512) so text stays sharp at any resolution.
    g_textMaskW = std::max(NX, 512);
    g_textMaskH = std::max(NY, 512);
    g_textMask = rasterizeTextMask(
        "MBZUAI",
        robotoPath.empty() ? "external/imgui/misc/fonts/Roboto-Medium.ttf" : robotoPath.c_str(),
        g_textMaskW, g_textMaskH,
        0.5f,   // center vertically
        0.15f   // text height = 15% of mask height
    );

    auto applyIntroText = [&]() {
        if (g_textMask.empty()) return;
        sim.addSolidText(g_textMask, g_textMaskW, g_textMaskH);
        waterSim.waterHeld = true;
        waterSim.addWaterTextParticles(g_textMask, g_textMaskW, g_textMaskH, 2);
        waterSim.syncSolidsFrom(sim);
    };

    // The Water 3D start scene, nozzle and step: src/water3d_setup.h, shared by the live workspace, the bake
    // of the workspace as set up and build/Water3DRun (the command-line run, plan step 7).
    auto seedWater3DScene = [](MACWater3D& w3, UI::Settings& s) { Water3DSetup::seedScene(w3, s); };
    auto syncWater3DEmitter = [](MACWater3D& w3, UI::Settings& s, bool honourEditing) -> bool {
        return Water3DSetup::syncEmitter(w3, s, honourEditing);
    };
    auto stepWater3D = [](MACWater3D& w3, UI::Settings& s, float dt) { Water3DSetup::step(w3, s, dt); };

    auto activateWorkspace = [&](int workspace) {
        workspace = std::clamp(workspace, (int)UI::kWorkspaceSmoke2D, (int)UI::kWorkspaceCoupled);
        ui.simTime = 0.0;   // status bar: simulated time since this restart

        sim.reset();
        waterSim.reset();
        coupled.reset();
        applyIntroText();

        smoke3D.reset(1, 1, 1, 1.0f, smoke3D.dt);
        water3D.reset(1, 1, 1, 1.0f, water3D.dt);

        if (workspace == UI::kWorkspaceSmoke3D) {
            const int nx3 = std::max(1, ui.smoke3DNX);
            const int ny3 = std::max(1, ui.smoke3DNY);
            const int nz3 = std::max(1, ui.smoke3DNZ);
            smoke3D.reset(nx3, ny3, nz3, dxForGrid(nx3, ny3, nz3), smoke3D.dt);
        } else if (workspace == UI::kWorkspaceWater3D) {
            applyWater3DTankToGrid(ui);
            const int nx3 = std::max(1, ui.water3DNX);
            const int ny3 = std::max(1, ui.water3DNY);
            const int nz3 = std::max(1, ui.water3DNZ);
            water3D.reset(nx3, ny3, nz3, water3DCellSizeOf(ui, nx3, ny3, nz3), water3D.dt);
            seedWater3DScene(water3D, ui);
        }

        ++smoke3DSimVersion;
        ++water3DSimVersion;
        invalidate3DRenderCaches();
        accumulator = 0.0;
    };

    // Start-up overrides for remote/headless checks:
    //   VIZIOR_START_WORKSPACE=water3d|smoke3d|smoke2d|water2d|coupled
    //   VIZIOR_WATER3D_GRID=NX,NY,NZ
    if (const char* ws = std::getenv("VIZIOR_START_WORKSPACE")) {
        const std::string w(ws);
        if (w == "water3d") ui.activeWorkspace = UI::kWorkspaceWater3D;
        else if (w == "smoke3d") ui.activeWorkspace = UI::kWorkspaceSmoke3D;
        else if (w == "water2d") ui.activeWorkspace = UI::kWorkspaceWater2D;
        else if (w == "coupled") ui.activeWorkspace = UI::kWorkspaceCoupled;
        else if (w == "smoke2d") ui.activeWorkspace = UI::kWorkspaceSmoke2D;
    }
    //   VIZIOR_WATER3D_CAMERA=YAW,PITCH,ZOOM sets the 3D view's camera (degrees, degrees, zoom; default 35,20,1.15),
    //   for frame grabs from a given side.
    if (const char* cam = std::getenv("VIZIOR_WATER3D_CAMERA")) {
        float yaw = 0.0f, pitch = 0.0f, zoom = 0.0f;
        if (std::sscanf(cam, "%f,%f,%f", &yaw, &pitch, &zoom) == 3 && zoom > 0.0f) {
            ui.water3DViewYawDeg = yaw;
            ui.water3DViewPitchDeg = pitch;
            ui.water3DViewZoom = zoom;
        }
    }
    if (const char* view = std::getenv("VIZIOR_WATER3D_VIEW")) {
        const std::string v(view);
        if (v == "volume") ui.water3DViewMode = 0;
        else if (v == "slice") ui.water3DViewMode = 1;
        else if (v == "surface") ui.water3DViewMode = 2;
    }
    //   VIZIOR_WATER3D_SPARSE=0|1: sparse water drawn as drops in the surface view (default 1).
    if (const char* sp = std::getenv("VIZIOR_WATER3D_SPARSE")) ui.water3DSparseDrops = std::atoi(sp) != 0;
    //   VIZIOR_WATER3D_DISPLAY=overlay|particles|both|bubbles sets "Water 3D
    //   display" (particles: yellow water and, in two-phase, white air;
    //   bubbles: the surface plus only the air that is under water).
    if (const char* disp = std::getenv("VIZIOR_WATER3D_DISPLAY")) {
        const std::string v(disp);
        if (v == "overlay") ui.water3DDisplayMode = 0;
        else if (v == "particles") ui.water3DDisplayMode = 1;
        else if (v == "both") ui.water3DDisplayMode = 2;
        else if (v == "bubbles") {
            ui.water3DDisplayMode = 2;
            ui.water3DShowLiquidParticles = false;
            ui.water3DShowAirParticles = true;
            ui.water3DAirSubmergedOnly = true;
        }
    }
    //   VIZIOR_WATER3D_SLICE_INDEX=N picks the slice of the slice view.
    if (const char* si = std::getenv("VIZIOR_WATER3D_SLICE_INDEX")) ui.water3DSliceIndex = std::max(0, std::atoi(si));
    //   VIZIOR_WATER3D_FIELD=water|pressure|divergence|speed|levelset picks
    //   the field of the slice view ("Water 3D debug field").
    if (const char* field = std::getenv("VIZIOR_WATER3D_FIELD")) {
        const std::string v(field);
        if (v == "water") ui.water3DDebugField = 0;
        else if (v == "pressure") ui.water3DDebugField = 1;
        else if (v == "divergence") ui.water3DDebugField = 2;
        else if (v == "speed") ui.water3DDebugField = 3;
        else if (v == "levelset") ui.water3DDebugField = 4;
    }
    //   VIZIOR_PLAY=1 starts the simulation running (headless timing runs),
    //   VIZIOR_PLAY=0 paused (frame grabs of a scene as it was seeded).
    if (const char* play = std::getenv("VIZIOR_PLAY")) ui.playing = (std::strcmp(play, "0") != 0);
    //   VIZIOR_FPS_CAP=N sets the frame rate cap of the viewer ("Frame rate cap (fps)" in Settings, default
    //   144); 0 = no cap.
    if (const char* cap = std::getenv("VIZIOR_FPS_CAP")) ui.fpsCap = std::max(0, std::atoi(cap));
    //   The Water 3D start options VIZIOR_WATER3D_SCENE, _SOLID, _GRID, _BOX_SIZE, _TANK with _CELL_MM, _TWO_PHASE,
    //   _GEYSER, _BACKEND and the nozzle _EMITTER, _EMITTER_* (see Water3DSetup::applyStartOptions, which
    //   build/Water3DRun reads its scenes with): one parser for the viewer and the command-line run.
    Water3DSetup::applyStartOptions(ui, [](const char* name) {
        return std::getenv((std::string("VIZIOR_WATER3D_") + name).c_str());
    });

    int activeWorkspace = std::clamp(ui.activeWorkspace, (int)UI::kWorkspaceSmoke2D, (int)UI::kWorkspaceCoupled);
    activateWorkspace(activeWorkspace);

    // Reinitialise all 2D sims at a new grid resolution.
    auto reinit2DGrid = [&]() {
        NX = std::max(32, ui.sim2DNX);
        NY = std::max(32, ui.sim2DNY);
        const float newDX = 1.0f / NX;

        sim      = MAC2D(NX, NY, newDX, dt_initial);
        waterSim = MACWater(NX, NY, newDX, dt_initial);
        coupled  = MACCoupledSim(NX, NY, newDX, dt_initial);
        sim.setSharedPressureSolver(&sharedPressureSolver);
        waterSim.setSharedPressureSolver(&sharedPressureSolver);
        coupled.setSharedPressureSolver(&sharedPressureSolver);

        renderer.resize(NX, NY);
        water3DRenderer.resize(NX, NY);
        smoke3DRenderer.resize(NX, NY);
        coupledRenderer.resize(NX, NY);
        invalidate3DRenderCaches();

        g_textMaskW = std::max(NX, 512);
        g_textMaskH = std::max(NY, 512);
        g_textMask = rasterizeTextMask(
            "MBZUAI",
            robotoPath.empty() ? "external/imgui/misc/fonts/Roboto-Medium.ttf" : robotoPath.c_str(),
            g_textMaskW, g_textMaskH, 0.5f, 0.15f);

        // Preserve the current zoom. Lower-resolution 2D grids now draw smaller
        // instead of being auto-stretched to the old on-screen footprint.
        ui.viewScale = std::clamp(ui.viewScale, 0.5f, 4.0f);

        activateWorkspace(activeWorkspace);
    };

    const int initialOfflineNX = std::max(32, ui.sim2DNX);
    const int initialOfflineNY = std::max(32, ui.sim2DNY);
    const float initialOfflineDX = 1.0f / std::max(1, initialOfflineNX);

    PressureSolver offlineSharedPressureSolver;
    MAC2D offlineSmoke2D(initialOfflineNX, initialOfflineNY, initialOfflineDX, dt_initial);
    MACWater offlineWater2D(initialOfflineNX, initialOfflineNY, initialOfflineDX, dt_initial);
    MACSmoke3D offlineSmoke3D(1, 1, 1, 1.0f, dt_initial);
    MACWater3D offlineWater3D(1, 1, 1, 1.0f, dt_initial);
    MACCoupledSim offlineCoupled(initialOfflineNX, initialOfflineNY, initialOfflineDX, dt_initial);
    offlineSmoke2D.setSharedPressureSolver(&offlineSharedPressureSolver);
    offlineWater2D.setSharedPressureSolver(&offlineSharedPressureSolver);
    offlineCoupled.setSharedPressureSolver(&offlineSharedPressureSolver);

    SmokeRenderer offlineBakeRenderer(1, 1);
    // The frame clock of a bake of the workspace as set up (nextFrame, totalFrames, frameInterval, the step
    // counts) is Water3DSetup::FrameClock, shared with build/Water3DRun.
    struct OfflineBakeRuntime : Water3DSetup::FrameClock {
        bool running = false;
        bool cancelRequested = false;
        bool useLiveState = false;
        int workspace = UI::kWorkspaceSmoke2D;
        int outputWidth = 0;
        int outputHeight = 0;
        int videoFPS = 30;
        int simStepsPerFrame = 1;
        float fixedDt = 1.0f / 120.0f;
        bool encodeVideo = true;
        bool keepImageSequence = true;
        std::filesystem::path jobDir;
        std::filesystem::path framesDir;
        std::filesystem::path videoPath;
        std::string framePrefix;
        UI::Settings snapshot{};
        double startTime = 0.0;
        // "The workspace as set up" (Water 3D, ui.offlineBakeAsSetUp): the bake's own solver is started from
        // the Inspector's settings like the live one (scene, tank, fluid, two-phase, top, nozzle, geyser) and
        // advanced with the solver's time step rule; frame k is taken at exactly k x frameInterval.
        bool asSetUp = false;
    };
    OfflineBakeRuntime offlineBake;

    auto setOfflineStatus = [&](const std::string& message) {
        std::snprintf(ui.offlineBakeStatus, sizeof(ui.offlineBakeStatus), "%s", message.c_str());
    };
    setOfflineStatus("Idle");

    auto configureOffline2DScene = [&](const UI::Settings& cfg,
                                       MAC2D& smoke2DRef,
                                       MACWater& water2DRef,
                                       MACCoupledSim& coupledRef) {
        smoke2DRef.setDt(cfg.offlineBakeFixedDt);
        smoke2DRef.useMacCormack = sim.useMacCormack;
        smoke2DRef.setOpenTop(sim.getOpenTop());
        smoke2DRef.setValveOpen(false);
        smoke2DRef.inletSpeed = sim.inletSpeed;
        smoke2DRef.inletSmoke = sim.inletSmoke;
        smoke2DRef.inletTemp = sim.inletTemp;
        smoke2DRef.smokeDissipation = cfg.smokeDissipation;
        smoke2DRef.tempDissipation = cfg.tempDissipation;
        smoke2DRef.velDamping = sim.velDamping;
        smoke2DRef.tempCoolRate = sim.tempCoolRate;
        smoke2DRef.tempDiffusivity = sim.tempDiffusivity;
        smoke2DRef.viscosity = sim.viscosity;
        smoke2DRef.smokeDiffusivity = sim.smokeDiffusivity;
        smoke2DRef.diffuseIters = sim.diffuseIters;
        smoke2DRef.diffuseOmega = sim.diffuseOmega;
        smoke2DRef.gravity_g = sim.gravity_g;
        smoke2DRef.ambientTempK = sim.ambientTempK;
        smoke2DRef.buoyancyScale = sim.buoyancyScale;
        smoke2DRef.pressureMGVCycles = cfg.smoke2DPressureMGVCycles;
        smoke2DRef.pressureMGCoarseIters = cfg.smoke2DPressureMGCoarseIters;
        smoke2DRef.pressureMGRelativeTol = sim.pressureMGRelativeTol;

        water2DRef.setDt(cfg.offlineBakeFixedDt);
        water2DRef.waterDissipation = cfg.waterDissipation;
        water2DRef.waterGravity = cfg.waterGravity;
        water2DRef.velDamping = cfg.waterVelDamping;
        water2DRef.openTop = cfg.waterOpenTop;
        water2DRef.waterHeld = false;
        water2DRef.viscosity = waterSim.viscosity;
        water2DRef.diffuseIters = waterSim.diffuseIters;
        water2DRef.diffuseOmega = waterSim.diffuseOmega;
        water2DRef.particlesPerCell = waterSim.particlesPerCell;
        water2DRef.flipBlend = waterSim.flipBlend;
        water2DRef.useAPIC = waterSim.useAPIC;
        water2DRef.borderThickness = waterSim.borderThickness;
        water2DRef.maxParticles = waterSim.maxParticles;
        water2DRef.maskDilations = waterSim.maskDilations;
        water2DRef.extrapolationIters = waterSim.extrapolationIters;
        water2DRef.pressureMaxIters = waterSim.pressureMaxIters;
        water2DRef.pressureTol = waterSim.pressureTol;
        water2DRef.volumePreserveRhsMean = waterSim.volumePreserveRhsMean;
        water2DRef.volumePreserveStrength = waterSim.volumePreserveStrength;
        water2DRef.syncSolidsFrom(smoke2DRef);

        coupledRef.setDt(cfg.offlineBakeFixedDt);
        coupledRef.waterDissipation = cfg.waterDissipation;
        coupledRef.waterGravity = cfg.waterGravity;
        coupledRef.velDamping = cfg.waterVelDamping;
        coupledRef.setOpenTop(false);
        coupledRef.setValveOpen(false);
        coupledRef.pressureMGVCycles = cfg.smoke2DPressureMGVCycles;
        coupledRef.pressureMGCoarseIters = cfg.smoke2DPressureMGCoarseIters;
        coupledRef.smokeDissipation = cfg.smokeDissipation;
        coupledRef.tempDissipation = cfg.tempDissipation;
        coupledRef.useMacCormack = sim.useMacCormack;
        coupledRef.inletSpeed = coupled.inletSpeed;
        coupledRef.inletSmoke = coupled.inletSmoke;
        coupledRef.inletTemp = coupled.inletTemp;
        coupledRef.rhoAir = coupled.rhoAir;
        coupledRef.rhoWater = coupled.rhoWater;
        coupledRef.pipe.radius = coupled.pipe.radius;
        coupledRef.pipe.wall = coupled.pipe.wall;
        coupledRef.enforceBoundaries();
    };

    auto configureOfflineSmoke3DScene = [&](const UI::Settings& cfg, MACSmoke3D& smoke3DRef) {
        smoke3DRef.setDt(cfg.offlineBakeFixedDt);
        MACSmoke3D::Params s3 = smoke3DRef.params;
        s3.smokeDissipation = cfg.smokeDissipation;
        s3.tempDissipation = cfg.tempDissipation;
        s3.gravity = cfg.smoke3DGravity;
        s3.buoyancyScale = cfg.smoke3DBuoyancyScale;
        s3.velDamping = cfg.smoke3DVelDamping;
        s3.viscosity = cfg.smoke3DViscosity;
        s3.smokeDiffusivity = cfg.smoke3DSmokeDiffusivity;
        s3.tempDiffusivity = cfg.smoke3DTempDiffusivity;
        s3.openTop = false;
        s3.pressureIters = cfg.smoke3DPressureIters;
        s3.pressureSolverMode = cfg.smoke3DPressureSolverMode;
        s3.pressureOmega = cfg.smoke3DPressureOmega;
        s3.pressureMGOmega = cfg.smoke3DPressureMGOmega;
        s3.pressureMGVCycles = cfg.smoke3DPressureMGVCycles;
        s3.pressureMGCoarseIters = cfg.smoke3DPressureMGCoarseIters;
        smoke3DRef.setParams(s3);
    };

    // The settings' fluid, pressure, transfer, two-phase and backend choices into a solver (src/water3d_setup.h).
    auto configureOfflineWater3DScene = [&](const UI::Settings& cfg, MACWater3D& water3DRef, bool asSetUp = false) {
        Water3DSetup::configure(cfg, water3DRef, asSetUp);
    };

    // A Water 3D bake takes fixed steps (sub-stepping is not built), so it
    // is checked against the solver's time step rule and says where the step
    // is outside it: in the log (stdout and job.txt) and in the panel
    // (ui.offlineBakeDtWarning), instead of running unstably without notice.
    struct OfflineBakeStepCheck {
        bool active = false;
        float cfl = 0.9f;
        float fixedDt = 0.0f;
        float cellSize = 0.0f;
        float gravityLimit = 0.0f;       // s, MACWater3D::gravityTimeStep
        float gravityStepLimit = 1.0f;   // Params::gravityStepLimit
        int steps = 0;
        int stepsOverCellCrossing = 0;   // steps in which something crossed more than cfl cells
        float worstCellsPerStep = 0.0f;
        float worstSpeed = 0.0f;
    };
    OfflineBakeStepCheck offlineBakeCheck;
    auto noteOfflineBakeStep = [&](const MACWater3D& simRef) {
        if (!offlineBakeCheck.active || !(simRef.dx > 0.0f)) return;
        const float speed = simRef.stats().maxSpeed;
        const float cells = speed * simRef.dt / simRef.dx;
        ++offlineBakeCheck.steps;
        if (cells > offlineBakeCheck.cfl) ++offlineBakeCheck.stepsOverCellCrossing;
        if (cells > offlineBakeCheck.worstCellsPerStep) {
            offlineBakeCheck.worstCellsPerStep = cells;
            offlineBakeCheck.worstSpeed = speed;
        }
    };
    // Empty when every step so far was inside the rule.
    auto offlineBakeStepReport = [&]() -> std::string {
        const OfflineBakeStepCheck& c = offlineBakeCheck;
        if (!c.active) return std::string();
        const bool overGravity = c.fixedDt > c.gravityLimit;
        const bool overCrossing = c.stepsOverCellCrossing > 0;
        if (!overGravity && !overCrossing) return std::string();
        char buf[512];
        std::string out;
        std::snprintf(buf, sizeof(buf), "Water 3D fixed step %.3g ms, cells of %.4g mm.", 1000.0f * c.fixedDt, 1000.0f * c.cellSize);
        out += buf;
        if (overGravity) {
            const float ratio = c.fixedDt / c.gravityLimit;
            std::snprintf(buf, sizeof(buf),
                          " The step is %.1f times the gravity limit of %.3g ms: water released from rest falls %.1f cells in one step.",
                          ratio, 1000.0f * c.gravityLimit, 0.5f * c.gravityStepLimit * ratio * ratio);
            out += buf;
        }
        if (overCrossing) {
            std::snprintf(buf, sizeof(buf),
                          " In %d of %d steps the flow crossed more than %.2g cells (worst %.1f cells at %.3g m/s).",
                          c.stepsOverCellCrossing, c.steps, c.cfl, c.worstCellsPerStep, c.worstSpeed);
            out += buf;
        }
        out += " Outside the solver's time step rule: expect an unstable result, lower the fixed dt (sub-stepping is not built yet).";
        return out;
    };
    auto showOfflineBakeStepReport = [&]() {
        const std::string report = offlineBakeStepReport();
        std::snprintf(ui.offlineBakeDtWarning, sizeof(ui.offlineBakeDtWarning), "%s", report.c_str());
    };

    auto stepOfflineWorkspace = [&](int workspace,
                                    const UI::Settings& cfg,
                                    float dt,
                                    MAC2D& smoke2DRef,
                                    MACWater& water2DRef,
                                    MACSmoke3D& smoke3DRef,
                                    MACWater3D& water3DRef,
                                    MACCoupledSim& coupledRef) {
        switch (workspace) {
            case UI::kWorkspaceWater2D:
                water2DRef.setDt(dt);
                water2DRef.step();
                break;
            case UI::kWorkspaceSmoke3D:
                smoke3DRef.setDt(dt);
                smoke3DRef.step();
                break;
            case UI::kWorkspaceWater3D:
                water3DRef.setDt(dt);
                water3DRef.step();
                noteOfflineBakeStep(water3DRef);
                break;
            case UI::kWorkspaceCoupled:
                coupledRef.setDt(dt);
                coupledRef.stepCoupled(cfg.vortEps);
                break;
            case UI::kWorkspaceSmoke2D:
            default:
                smoke2DRef.setDt(dt);
                smoke2DRef.step(cfg.vortEps);
                break;
        }
    };

    auto applyOfflineSource = [&](int workspace,
                                  const UI::Settings& cfg,
                                  MAC2D& smoke2DRef,
                                  MACWater& water2DRef,
                                  MACSmoke3D& smoke3DRef,
                                  MACWater3D& water3DRef,
                                  MACCoupledSim& coupledRef) {
        if (!cfg.offlineBakeInjectSource) return;

        const float px = std::clamp(cfg.offlineBakeSourcePosX, 0.0f, 1.0f);
        const float py = std::clamp(cfg.offlineBakeSourcePosY, 0.0f, 1.0f);
        const float pz = std::clamp(cfg.offlineBakeSourcePosZ, 0.0f, 1.0f);
        const float radiusNorm = std::max(0.001f, cfg.offlineBakeSourceRadius);

        switch (workspace) {
            case UI::kWorkspaceSmoke2D: {
                const float domainX = smoke2DRef.nx * smoke2DRef.dx;
                const float domainY = smoke2DRef.ny * smoke2DRef.dx;
                const float radius = std::max(smoke2DRef.dx, radiusNorm * std::min(domainX, domainY));
                const float cx = px * domainX;
                const float cy = py * domainY;
                smoke2DRef.addSmokeSource(cx, cy, radius, cfg.offlineBakeSmokeAmount);
                smoke2DRef.addHeatSource(cx, cy, radius, cfg.offlineBakeHeatAmount);
                break;
            }
            case UI::kWorkspaceWater2D: {
                const float domainX = water2DRef.nx * water2DRef.dx;
                const float domainY = water2DRef.ny * water2DRef.dx;
                const float radius = std::max(water2DRef.dx, radiusNorm * std::min(domainX, domainY));
                const float cx = px * domainX;
                const float cy = py * domainY;
                water2DRef.addWaterSource(cx, cy, radius, cfg.offlineBakeWaterAmount);
                break;
            }
            case UI::kWorkspaceSmoke3D: {
                const float domainX = smoke3DRef.nx * smoke3DRef.dx;
                const float domainY = smoke3DRef.ny * smoke3DRef.dx;
                const float domainZ = smoke3DRef.nz * smoke3DRef.dx;
                const float radius = std::max(smoke3DRef.dx, radiusNorm * std::min({domainX, domainY, domainZ}));
                const MACSmoke3D::Vec3 center{px * domainX, py * domainY, pz * domainZ};
                const MACSmoke3D::Vec3 velocity{cfg.offlineBakeSourceVelX, cfg.offlineBakeSourceVelY, cfg.offlineBakeSourceVelZ};
                smoke3DRef.addSmokeSourceSphere(center, radius, cfg.offlineBakeSmokeAmount, velocity);
                smoke3DRef.addHeatSourceSphere(center, radius, cfg.offlineBakeHeatAmount);
                break;
            }
            case UI::kWorkspaceWater3D: {
                const float domainX = water3DRef.nx * water3DRef.dx;
                const float domainY = water3DRef.ny * water3DRef.dx;
                const float domainZ = water3DRef.nz * water3DRef.dx;
                const float radius = std::max(water3DRef.dx, radiusNorm * std::min({domainX, domainY, domainZ}));
                const MACWater3D::Vec3 center{px * domainX, py * domainY, pz * domainZ};
                const MACWater3D::Vec3 velocity{cfg.offlineBakeSourceVelX, cfg.offlineBakeSourceVelY, cfg.offlineBakeSourceVelZ};
                water3DRef.addWaterSourceSphere(center, radius, velocity);
                break;
            }
            case UI::kWorkspaceCoupled: {
                const float domainX = coupledRef.nx * coupledRef.dx;
                const float domainY = coupledRef.ny * coupledRef.dx;
                const float radius = std::max(coupledRef.dx, radiusNorm * std::min(domainX, domainY));
                const float cx = px * domainX;
                const float cy = py * domainY;
                coupledRef.addWaterSource(cx, cy, radius, cfg.offlineBakeWaterAmount);

                const float r2 = radius * radius;
                for (int j = 0; j < coupledRef.ny; ++j) {
                    for (int i = 0; i < coupledRef.nx; ++i) {
                        const int id = coupledRef.idxP(i, j);
                        if (coupledRef.solidMask()[(std::size_t)id]) continue;
                        const float x = (i + 0.5f) * coupledRef.dx;
                        const float y = (j + 0.5f) * coupledRef.dx;
                        const float dx0 = x - cx;
                        const float dy0 = y - cy;
                        if (dx0 * dx0 + dy0 * dy0 > r2) continue;
                        coupledRef.smoke[(std::size_t)id] = std::min(1.0f, coupledRef.smoke[(std::size_t)id] + cfg.offlineBakeSmokeAmount);
                        coupledRef.temp[(std::size_t)id] += cfg.offlineBakeHeatAmount;
                        coupledRef.age[(std::size_t)id] = 0.0f;
                    }
                }
                coupledRef.enforceBoundaries();
                break;
            }
        }
    };

    auto initializeOfflineScene = [&](const OfflineBakeRuntime& job, std::string& outError) {
        outError.clear();

        const int nx2 = std::max(32, job.snapshot.sim2DNX);
        const int ny2 = std::max(32, job.snapshot.sim2DNY);
        const float dx2 = 1.0f / std::max(1, nx2);

        offlineSmoke2D = MAC2D(nx2, ny2, dx2, job.fixedDt);
        offlineWater2D = MACWater(nx2, ny2, dx2, job.fixedDt);
        offlineCoupled = MACCoupledSim(nx2, ny2, dx2, job.fixedDt);
        offlineSmoke2D.setSharedPressureSolver(&offlineSharedPressureSolver);
        offlineWater2D.setSharedPressureSolver(&offlineSharedPressureSolver);
        offlineCoupled.setSharedPressureSolver(&offlineSharedPressureSolver);

        offlineSmoke3D.reset(1, 1, 1, 1.0f, job.fixedDt);
        offlineWater3D.reset(1, 1, 1, 1.0f, job.fixedDt);

        if (job.workspace == UI::kWorkspaceSmoke3D) {
            const int nx3 = std::max(1, job.snapshot.smoke3DNX);
            const int ny3 = std::max(1, job.snapshot.smoke3DNY);
            const int nz3 = std::max(1, job.snapshot.smoke3DNZ);
            offlineSmoke3D.reset(nx3, ny3, nz3, dxForGrid(nx3, ny3, nz3), job.fixedDt);
        } else if (job.workspace == UI::kWorkspaceWater3D) {
            const int nx3 = std::max(1, job.snapshot.water3DNX);
            const int ny3 = std::max(1, job.snapshot.water3DNY);
            const int nz3 = std::max(1, job.snapshot.water3DNZ);
            offlineWater3D.reset(nx3, ny3, nz3, water3DCellSizeOf(job.snapshot, nx3, ny3, nz3), job.fixedDt);
        }

        configureOffline2DScene(job.snapshot, offlineSmoke2D, offlineWater2D, offlineCoupled);
        configureOfflineSmoke3DScene(job.snapshot, offlineSmoke3D);
        configureOfflineWater3DScene(job.snapshot, offlineWater3D);

        const int warmupSteps = std::max(0, job.snapshot.offlineBakeWarmupSteps);
        for (int step = 0; step < warmupSteps; ++step) {
            if (job.snapshot.offlineBakeInjectSource && job.snapshot.offlineBakeSourceDurationFrames > 0) {
                applyOfflineSource(job.workspace, job.snapshot,
                                   offlineSmoke2D, offlineWater2D,
                                   offlineSmoke3D, offlineWater3D,
                                   offlineCoupled);
            }
            stepOfflineWorkspace(job.workspace, job.snapshot, job.fixedDt,
                                 offlineSmoke2D, offlineWater2D,
                                 offlineSmoke3D, offlineWater3D,
                                 offlineCoupled);
        }

        if (job.snapshot.offlineBakeInjectSource && job.snapshot.offlineBakeSourceDurationFrames > 0) {
            applyOfflineSource(job.workspace, job.snapshot,
                               offlineSmoke2D, offlineWater2D,
                               offlineSmoke3D, offlineWater3D,
                               offlineCoupled);
        }
    };

    // Bake of the Water 3D workspace as set up: the bake's own solver goes through what a start of the live
    // workspace goes through (grid or tank, start scene, every setting, backend, nozzle through the guards).
    // The live solver is not touched.  Water3DSetup::startAsSetUp, shared with build/Water3DRun.
    auto initializeWater3DSetupScene = [&](OfflineBakeRuntime& job) {
        Water3DSetup::startAsSetUp(offlineWater3D, job.snapshot);
        job.startLitres = Water3DSetup::liquidLitres(offlineWater3D);
    };
    // One line per baked frame in frames.txt: when it was taken and the state of the solver then.
    auto appendSetupFrameRecord = [&](const OfflineBakeRuntime& job, int frame) {
        try {
            const bool first = (frame == 0);
            std::ofstream out(job.jobDir / "frames.txt", first ? (std::ios::out | std::ios::trunc) : (std::ios::out | std::ios::app));
            if (!out) return;
            if (first) out << Water3DSetup::frameRecordHeader();
            out << Water3DSetup::frameRecordLine(offlineWater3D, job, frame);
        } catch (...) {
        }
    };
    // units.txt of a bake of the workspace as set up: the solver's units record (it lists the emitter with
    // what it delivered) plus how the bake advanced.  Written at the start and again at the end.
    auto writeSetupUnitsRecord = [&](const OfflineBakeRuntime& job) {
        try {
            std::ofstream units(job.jobDir / "units.txt", std::ios::out | std::ios::trunc);
            if (!units) return;
            units << Water3DSetup::unitsRecordText(offlineWater3D, job.snapshot, job,
                "SmokeEngine bake of the workspace as set up (steps from the time step rule, frames at multiples of the frame interval)");
        } catch (...) {
        }
    };

    auto writeOfflineBakeManifest = [&](const OfflineBakeRuntime& job) {
        try {
            std::ofstream manifest(job.jobDir / "job.txt", std::ios::out | std::ios::trunc);
            if (!manifest) return;
            const std::time_t nowTs = std::time(nullptr);
            manifest << "Vizior Offline Bake\n";
            manifest << "Mode: " << (job.useLiveState ? "current live state" : (job.asSetUp ? "the workspace as set up" : "self-contained hidden scene")) << "\n";
            manifest << "Workspace: " << UI::ActiveWorkspaceLabel(job.workspace) << "\n";
            manifest << "Frames: " << job.totalFrames << "\n";
            manifest << "Output resolution: " << job.outputWidth << " x " << job.outputHeight << "\n";
            manifest << "Video FPS: " << job.videoFPS << "\n";
            if (job.asSetUp) {
                manifest << Water3DSetup::manifestSetUpLines(offlineWater3D, job.snapshot, job);
            } else {
            manifest << "Sim steps per frame: " << job.simStepsPerFrame << "\n";
            manifest << "Fixed sim dt: " << job.fixedDt << "\n";
            }
            if (job.workspace == UI::kWorkspaceWater3D && offlineBakeCheck.active) {
                const MACWater3D& w3 = job.useLiveState ? water3D : offlineWater3D;
                manifest << "Water 3D grid: " << w3.nx << " x " << w3.ny << " x " << w3.nz << "\n";
                manifest << "Water 3D box size (m): " << w3.boxSize() << "\n";
                manifest << "Water 3D cell size (mm): " << 1000.0f * w3.dx << "\n";
                manifest << "Water 3D gravity limit of the step (s): " << offlineBakeCheck.gravityLimit << "\n";
                const std::string report = offlineBakeStepReport();
                manifest << "Time step check at start: " << (report.empty() ? "inside the rule" : report) << "\n";
                // Every physical parameter of the run with its unit (plan row 3):
                // units.txt next to the frames, so a frame can be traced to them.
                MACWater3D::UnitsContext ctx;
                ctx.fixedDt = job.fixedDt;
                ctx.caller = "SmokeEngine offline bake (fixed dt; every frame = sim steps per frame x fixed dt)";
                std::ofstream units(job.jobDir / "units.txt", std::ios::out | std::ios::trunc);
                if (units) {
                    units << w3.unitsRecord(ctx);
                    units << "bake_frames = " << job.totalFrames << "\n"
                          << "bake_steps_per_frame = " << job.simStepsPerFrame << "\n"
                          << "bake_frame_interval = " << job.fixedDt * (float)job.simStepsPerFrame << " s  # simulated time per frame\n";
                    manifest << "Units record: units.txt\n";
                }
                if (!job.useLiveState && job.snapshot.offlineBakeInjectSource) {
                    // The source as placed (fractions of the grid, see applyOfflineSource), in metres.
                    const float gx = w3.nx * w3.dx, gy = w3.ny * w3.dx, gz = w3.nz * w3.dx;
                    const MACWater3D::Vec3 o = w3.tankOrigin();
                    const float radius = std::max(w3.dx, job.snapshot.offlineBakeSourceRadius * std::min({gx, gy, gz}));
                    manifest << "Water 3D source centre (m, tank coordinates): ("
                             << job.snapshot.offlineBakeSourcePosX * gx - o.x << ", "
                             << job.snapshot.offlineBakeSourcePosY * gy - o.y << ", "
                             << job.snapshot.offlineBakeSourcePosZ * gz - o.z << "), radius (m): " << radius
                             << ", velocity (m/s) as below\n";
                }
            }
            manifest << "Frame prefix: " << job.framePrefix << "\n";
            manifest << "Encode video: " << (job.encodeVideo ? "yes" : "no") << "\n";
            manifest << "Keep image sequence: " << (job.keepImageSequence ? "yes" : "no") << "\n";
            if (!job.useLiveState && !job.asSetUp) {
                manifest << "Warmup steps: " << job.snapshot.offlineBakeWarmupSteps << "\n";
                manifest << "Procedural source: " << (job.snapshot.offlineBakeInjectSource ? "yes" : "no") << "\n";
                if (job.snapshot.offlineBakeInjectSource) {
                    manifest << "Source duration (frames): " << job.snapshot.offlineBakeSourceDurationFrames << "\n";
                    manifest << "Source pos: ("
                             << job.snapshot.offlineBakeSourcePosX << ", "
                             << job.snapshot.offlineBakeSourcePosY << ", "
                             << job.snapshot.offlineBakeSourcePosZ << ")\n";
                    manifest << "Source radius: " << job.snapshot.offlineBakeSourceRadius << "\n";
                    manifest << "Smoke amount: " << job.snapshot.offlineBakeSmokeAmount << "\n";
                    manifest << "Heat amount: " << job.snapshot.offlineBakeHeatAmount << "\n";
                    manifest << "Water amount: " << job.snapshot.offlineBakeWaterAmount << "\n";
                    manifest << "Source velocity: ("
                             << job.snapshot.offlineBakeSourceVelX << ", "
                             << job.snapshot.offlineBakeSourceVelY << ", "
                             << job.snapshot.offlineBakeSourceVelZ << ")\n";
                }
            }
            manifest << "Created: " << std::asctime(std::localtime(&nowTs));
        } catch (...) {
        }
    };

    auto finishOfflineBake = [&](const std::string& status) {
        if (offlineBake.asSetUp) {
            // What was actually run: the final units record (the emitter's delivered volume, the liquid now)
            // and the steps the rule took, in units.txt and at the end of job.txt.
            writeSetupUnitsRecord(offlineBake);
            try {
                std::ofstream manifest(offlineBake.jobDir / "job.txt", std::ios::out | std::ios::app);
                if (manifest) {
                    manifest << Water3DSetup::manifestEndLines(offlineWater3D, offlineBake);
                }
            } catch (...) {
            }
            std::fprintf(stdout, "[bake] workspace as set up: %d frames, %.6f s simulated, %lld steps (per frame min %d, max %d), liquid %.6f -> %.6f L\n",
                         offlineBake.nextFrame, offlineWater3D.simulatedTime(), offlineBake.stepsTotal, offlineBake.stepsMin, offlineBake.stepsMax,
                         offlineBake.startLitres, 1000.0 * (double)offlineWater3D.liquidParticleCountNow() * offlineWater3D.particleVolume());
            std::fflush(stdout);
            // The bake's solver is not needed any more: give its memory back.
            offlineWater3D.clearEmitters();
            offlineWater3D.reset(1, 1, 1, 1.0f, dt_initial);
            offlineBake.asSetUp = false;
        }
        offlineBake.running = false;
        offlineBake.cancelRequested = false;
        ui.offlineBakeRunning = false;
        ui.offlineBakeCurrentFrame = std::min(ui.offlineBakeFrameCount, offlineBake.nextFrame);
        ++smoke3DSimVersion;
        ++water3DSimVersion;
        invalidate3DRenderCaches();
        setOfflineStatus(status);
        if (offlineBakeCheck.active) {
            // Result of the time step check: panel, stdout and the job's log.
            const std::string report = offlineBakeStepReport();
            showOfflineBakeStepReport();
            std::fprintf(stdout, "[bake] time step check: %s\n",
                         report.empty() ? "every step inside the solver's time step rule" : ("WARNING: " + report).c_str());
            std::fflush(stdout);
            try {
                std::ofstream manifest(offlineBake.jobDir / "job.txt", std::ios::out | std::ios::app);
                if (manifest) {
                    manifest << "Time step check at end (" << offlineBakeCheck.steps << " steps): "
                             << (report.empty() ? "inside the rule" : report) << "\n";
                }
            } catch (...) {
            }
            offlineBakeCheck.active = false;
        }
    };

    auto startOfflineBake = [&]() {
        if (offlineBake.running) return;

        const std::string outputDir = std::strlen(ui.offlineBakeOutputDir) > 0
            ? std::string(ui.offlineBakeOutputDir)
            : std::string("offline_bakes/latest");
        const std::string framePrefix = std::strlen(ui.offlineBakeFramePrefix) > 0
            ? std::string(ui.offlineBakeFramePrefix)
            : std::string("frame");
        std::string videoFile = std::strlen(ui.offlineBakeVideoFile) > 0
            ? std::string(ui.offlineBakeVideoFile)
            : std::string("preview.mp4");
        if (std::filesystem::path(videoFile).extension().empty()) {
            videoFile += ".mp4";
        }

        OfflineBakeRuntime job;
        job.useLiveState = ui.offlineBakeUseCurrentState;
        job.workspace = job.useLiveState
            ? activeWorkspace
            : std::clamp(ui.offlineBakeWorkspace, (int)UI::kWorkspaceSmoke2D, (int)UI::kWorkspaceCoupled);
        job.totalFrames = std::max(1, ui.offlineBakeFrameCount);
        job.outputWidth = std::max(64, ui.offlineBakeWidth);
        job.outputHeight = std::max(64, ui.offlineBakeHeight);
        if (ui.offlineBakeAutoEncodeVideo) {
            if ((job.outputWidth & 1) != 0) ++job.outputWidth;
            if ((job.outputHeight & 1) != 0) ++job.outputHeight;
        }
        job.videoFPS = std::max(1, ui.offlineBakeVideoFPS);
        job.simStepsPerFrame = std::max(1, ui.offlineBakeSimStepsPerFrame);
        job.fixedDt = std::clamp(ui.offlineBakeFixedDt, 1.0e-4f, 0.1f);
        job.encodeVideo = ui.offlineBakeAutoEncodeVideo;
        job.keepImageSequence = ui.offlineBakeKeepImageSequence;
        job.framePrefix = framePrefix;
        job.asSetUp = !job.useLiveState && job.workspace == UI::kWorkspaceWater3D && ui.offlineBakeAsSetUp;
        job.frameInterval = 0.001 * (double)std::clamp(ui.offlineBakeFrameMs, 0.01f, 60000.0f);
        job.snapshot = ui;
        job.snapshot.activeWorkspace = job.workspace;
        job.snapshot.offlineBakeSourceDurationFrames = std::max(0, job.snapshot.offlineBakeSourceDurationFrames);
        job.snapshot.offlineBakeWarmupSteps = std::max(0, job.snapshot.offlineBakeWarmupSteps);
        job.jobDir = std::filesystem::path(outputDir);
        job.framesDir = job.jobDir / "frames";
        job.videoPath = job.jobDir / videoFile;
        job.startTime = glfwGetTime();

        try {
            std::filesystem::create_directories(job.jobDir);
            if (std::filesystem::exists(job.framesDir)) {
                std::filesystem::remove_all(job.framesDir);
            }
            std::filesystem::create_directories(job.framesDir);
            std::error_code ec;
            std::filesystem::remove(job.videoPath, ec);
        } catch (const std::exception& e) {
            setOfflineStatus(std::string("Bake setup failed: ") + e.what());
            return;
        }

        // Time step check of a Water 3D bake (set up before the warm-up
        // steps of the hidden scene, which are checked too).
        offlineBakeCheck = OfflineBakeStepCheck{};
        ui.offlineBakeDtWarning[0] = '\0';
        if (job.workspace == UI::kWorkspaceWater3D && !job.asSetUp) {
            OfflineBakeStepCheck& c = offlineBakeCheck;
            c.active = true;
            c.cfl = std::max(0.05f, job.snapshot.cfl);
            c.fixedDt = job.fixedDt;
            if (job.useLiveState) {
                c.cellSize = water3D.dx;
                c.gravityStepLimit = water3D.params.gravityStepLimit;
                c.gravityLimit = MACWater3D::gravityTimeStep(water3D.dx, water3D.params.gravity, c.gravityStepLimit);
            } else {
                const int nx3 = std::max(1, job.snapshot.water3DNX);
                const int ny3 = std::max(1, job.snapshot.water3DNY);
                const int nz3 = std::max(1, job.snapshot.water3DNZ);
                c.cellSize = water3DCellSizeOf(job.snapshot, nx3, ny3, nz3);
                c.gravityStepLimit = offlineWater3D.params.gravityStepLimit;
                c.gravityLimit = MACWater3D::gravityTimeStep(c.cellSize, job.snapshot.waterGravity, c.gravityStepLimit);
            }
        }

        if (job.asSetUp) {
            initializeWater3DSetupScene(job);
        } else if (!job.useLiveState) {
            std::string initError;
            initializeOfflineScene(job, initError);
            if (!initError.empty()) {
                setOfflineStatus(std::string("Bake setup failed: ") + initError);
                offlineBakeCheck.active = false;
                return;
            }
        }

        offlineBake = std::move(job);
        offlineBake.running = true;
        ui.playing = false;
        ui.offlineBakeRunning = true;
        ui.offlineBakeCurrentFrame = 0;
        writeOfflineBakeManifest(offlineBake);
        if (offlineBake.asSetUp) writeSetupUnitsRecord(offlineBake);
        if (offlineBakeCheck.active) {
            const std::string report = offlineBakeStepReport();
            showOfflineBakeStepReport();
            if (!report.empty()) {
                std::fprintf(stdout, "[bake] WARNING: %s\n", report.c_str());
                std::fflush(stdout);
            }
        }

        std::ostringstream oss;
        oss << (offlineBake.useLiveState ? "Bake ready from live state: " : (offlineBake.asSetUp ? "Bake ready, workspace as set up: " : "Bake ready from hidden scene: "))
            << UI::ActiveWorkspaceLabel(offlineBake.workspace)
            << " -> " << offlineBake.jobDir.generic_string();
        setOfflineStatus(oss.str());
    };

    auto processOfflineBakeChunk = [&]() {
        if (!offlineBake.running) return;
        constexpr int kMaxFramesPerTick = 4;
        const double chunkStart = glfwGetTime();
        int framesDone = 0;

        MAC2D& bakeSmoke2D = offlineBake.useLiveState ? sim : offlineSmoke2D;
        MACWater& bakeWater2D = offlineBake.useLiveState ? waterSim : offlineWater2D;
        MACSmoke3D& bakeSmoke3D = offlineBake.useLiveState ? smoke3D : offlineSmoke3D;
        MACWater3D& bakeWater3D = offlineBake.useLiveState ? water3D : offlineWater3D;
        MACCoupledSim& bakeCoupled = offlineBake.useLiveState ? coupled : offlineCoupled;

        while (offlineBake.asSetUp && offlineBake.running && !offlineBake.cancelRequested && offlineBake.nextFrame < offlineBake.totalFrames) {
            // Frame k belongs to the simulated time k x frameInterval (Water3DSetup::FrameClock, shared with
            // build/Water3DRun): until that time is reached the solver takes the steps its own rule gives, the
            // remainder before a frame split so the frame time is hit exactly.
            if (!offlineBake.stepTowardsFrame(offlineWater3D, offlineBake.snapshot)) {
                OfflineFrameImage frame;
                std::string frameError;
                if (!captureWorkspaceFrame(offlineBake.workspace, offlineBake.snapshot, bakeSmoke2D, bakeWater2D, bakeSmoke3D, offlineWater3D,
                                           bakeCoupled, offlineBakeRenderer, offlineBake.outputWidth, offlineBake.outputHeight, frame, frameError)) {
                    finishOfflineBake(std::string("Bake failed: ") + frameError);
                    return;
                }
                char frameName[256];
                std::snprintf(frameName, sizeof(frameName), "%s_%06d.tga", offlineBake.framePrefix.c_str(), offlineBake.nextFrame);
                const std::filesystem::path framePath = offlineBake.framesDir / frameName;
                if (!writeTgaImage(framePath, frame.width, frame.height, frame.rgba)) {
                    finishOfflineBake(std::string("Bake failed: could not write ") + framePath.generic_string());
                    return;
                }
                appendSetupFrameRecord(offlineBake, offlineBake.nextFrame);
                offlineBake.frameTaken();
                ui.offlineBakeCurrentFrame = std::min(ui.offlineBakeFrameCount, offlineBake.nextFrame);
            }
            if ((glfwGetTime() - chunkStart) > 0.20) break;
        }

        while (!offlineBake.asSetUp && offlineBake.running && !offlineBake.cancelRequested && offlineBake.nextFrame < offlineBake.totalFrames) {
            OfflineFrameImage frame;
            std::string frameError;
            if (!captureWorkspaceFrame(offlineBake.workspace,
                                       offlineBake.snapshot,
                                       bakeSmoke2D,
                                       bakeWater2D,
                                       bakeSmoke3D,
                                       bakeWater3D,
                                       bakeCoupled,
                                       offlineBakeRenderer,
                                       offlineBake.outputWidth,
                                       offlineBake.outputHeight,
                                       frame,
                                       frameError)) {
                finishOfflineBake(std::string("Bake failed: ") + frameError);
                return;
            }

            char frameName[256];
            std::snprintf(frameName, sizeof(frameName), "%s_%06d.tga", offlineBake.framePrefix.c_str(), offlineBake.nextFrame);
            const std::filesystem::path framePath = offlineBake.framesDir / frameName;
            if (!writeTgaImage(framePath, frame.width, frame.height, frame.rgba)) {
                finishOfflineBake(std::string("Bake failed: could not write ") + framePath.generic_string());
                return;
            }

            ++offlineBake.nextFrame;
            ui.offlineBakeCurrentFrame = std::min(ui.offlineBakeFrameCount, offlineBake.nextFrame);

            if (offlineBake.nextFrame < offlineBake.totalFrames) {
                for (int step = 0; step < offlineBake.simStepsPerFrame; ++step) {
                    if (!offlineBake.useLiveState &&
                        offlineBake.snapshot.offlineBakeInjectSource &&
                        offlineBake.nextFrame < offlineBake.snapshot.offlineBakeSourceDurationFrames) {
                        applyOfflineSource(offlineBake.workspace,
                                           offlineBake.snapshot,
                                           bakeSmoke2D,
                                           bakeWater2D,
                                           bakeSmoke3D,
                                           bakeWater3D,
                                           bakeCoupled);
                    }
                    stepOfflineWorkspace(offlineBake.workspace,
                                         offlineBake.snapshot,
                                         offlineBake.fixedDt,
                                         bakeSmoke2D,
                                         bakeWater2D,
                                         bakeSmoke3D,
                                         bakeWater3D,
                                         bakeCoupled);
                }
            }

            ++framesDone;
            if (framesDone >= kMaxFramesPerTick || (glfwGetTime() - chunkStart) > 0.20) {
                break;
            }
        }

        if (!offlineBake.running) return;

        if (offlineBake.cancelRequested) {
            std::ostringstream oss;
            oss << "Bake cancelled after " << offlineBake.nextFrame << " frame(s). Images kept in "
                << offlineBake.framesDir.generic_string();
            finishOfflineBake(oss.str());
            return;
        }

        if (offlineBake.nextFrame >= offlineBake.totalFrames) {
            std::ostringstream status;
            status << "Bake finished: " << offlineBake.framesDir.generic_string();
            if (offlineBake.encodeVideo) {
                const std::filesystem::path inputPattern = offlineBake.framesDir /
                    (offlineBake.framePrefix + std::string("_%06d.tga"));
                const std::string cmd =
                    std::string("ffmpeg -y -framerate ") + std::to_string(offlineBake.videoFPS) +
                    std::string(" -i ") + shellQuote(inputPattern) +
                    std::string(" -c:v libx264 -pix_fmt yuv420p ") + shellQuote(offlineBake.videoPath);
                setOfflineStatus(std::string("Encoding video: ") + offlineBake.videoPath.generic_string());
                const int rc = std::system(cmd.c_str());
                if (rc == 0) {
                    if (!offlineBake.keepImageSequence) {
                        std::error_code ec;
                        std::filesystem::remove_all(offlineBake.framesDir, ec);
                    }
                    status.str(std::string());
                    status.clear();
                    status << "Bake finished: " << offlineBake.videoPath.generic_string();
                    if (offlineBake.keepImageSequence) {
                        status << " (frames in " << offlineBake.framesDir.generic_string() << ")";
                    }
                } else {
                    status.str(std::string());
                    status.clear();
                    status << "Video encode failed. Frames kept in " << offlineBake.framesDir.generic_string();
                }
            }
            finishOfflineBake(status.str());
            return;
        }

        std::ostringstream progress;
        progress << "Baking frame " << offlineBake.nextFrame << " / " << offlineBake.totalFrames
                 << " -> " << offlineBake.framesDir.generic_string();
        setOfflineStatus(progress.str());
        showOfflineBakeStepReport();
    };

    // Writes the finished frame (back buffer: viewport and panels) as a binary PPM.
    auto saveFramePPM = [&](const std::string& name) {
        int sw = 0, sh = 0;
        glfwGetFramebufferSize(win, &sw, &sh);
        if (sw <= 0 || sh <= 0) return;
        std::vector<unsigned char> px((size_t)sw * (size_t)sh * 3);
        glPixelStorei(GL_PACK_ALIGNMENT, 1);
        glReadBuffer(GL_BACK);
        glReadPixels(0, 0, sw, sh, GL_RGB, GL_UNSIGNED_BYTE, px.data());
        if (FILE* f = std::fopen(name.c_str(), "wb")) {
            std::fprintf(f, "P6\n%d %d\n255\n", sw, sh);
            for (int y = sh - 1; y >= 0; --y) std::fwrite(px.data() + (size_t)y * (size_t)sw * 3, 1, (size_t)sw * 3, f);
            std::fclose(f);
        }
    };

    while (!glfwWindowShouldClose(win))
    {
        glfwPollEvents();

        if (appliedTheme != ui.themeMode || appliedUiScale != ui.uiScale) {
            UI::ApplyViziorTheme(ui.themeMode);
            ImGui::GetStyle().ScaleAllSizes(ui.uiScale);
            io.FontGlobalScale = ui.uiScale;
            setViziorWindowIcon(win, ui.themeMode);
            appliedTheme   = ui.themeMode;
            appliedUiScale = ui.uiScale;
        }

        if (!offlineBake.running) {
            const int requestedWorkspace = std::clamp(ui.activeWorkspace, (int)UI::kWorkspaceSmoke2D, (int)UI::kWorkspaceCoupled);
            if (requestedWorkspace != activeWorkspace) {
                activeWorkspace = requestedWorkspace;
                activateWorkspace(activeWorkspace);
            }

            // step sim (if playing)
        sim.smokeDissipation = ui.smokeDissipation;
        sim.tempDissipation  = ui.tempDissipation;

        waterSim.waterDissipation = ui.waterDissipation;
        waterSim.waterGravity     = ui.waterGravity;
        waterSim.velDamping       = ui.waterVelDamping;
        waterSim.openTop          = ui.waterOpenTop;

        MACWater3D::Params p3 = water3D.params;
        bool p3Changed = false;
        auto assignFloatW = [&](float& dst, float value) {
            if (dst != value) { dst = value; p3Changed = true; }
        };
        auto assignIntW = [&](int& dst, int value) {
            if (dst != value) { dst = value; p3Changed = true; }
        };
        auto assignBoolW = [&](bool& dst, bool value) {
            if (dst != value) { dst = value; p3Changed = true; }
        };

        assignFloatW(p3.waterDissipation, ui.waterDissipation);
        assignFloatW(p3.gravity, ui.waterGravity);
        assignFloatW(p3.velDamping, ui.waterVelDamping);
        assignBoolW(p3.openTop, ui.water3DOpenTop);
        assignIntW(p3.pressureIters, ui.water3DPressureIters);
        assignIntW(p3.pressureSolverMode, ui.water3DPressureSolverMode);
        assignBoolW(p3.useAPIC, ui.water3DUseAPIC);
        assignFloatW(p3.flipBlend, ui.water3DFlipBlend);
        assignFloatW(p3.pressureOmega, ui.water3DPressureOmega);
        assignFloatW(p3.pressureMGOmega, ui.water3DPressureMGOmega);
        assignIntW(p3.pressureMGVCycles, ui.water3DPressureMGVCycles);
        assignIntW(p3.pressureMGCoarseIters, ui.water3DPressureMGCoarseIters);
        assignBoolW(p3.densityProjection, ui.water3DDensityProjection);
        assignFloatW(p3.densityRelaxTime, ui.water3DDensityRelaxTime);
        assignIntW(p3.reseedRelaxIters, ui.water3DRelaxIters);
        assignIntW(p3.particlesPerCell, ui.water3DParticlesPerCell);
        if (ui.water3DTwoPhase) {
            // Two-phase air fills every non-solid cell at particlesPerCell;
            // keep the cap large enough or the fill at the toggle is truncated.
            const long long need = (long long)water3D.nx * water3D.ny * water3D.nz
                                 * (long long)std::max(1, ui.water3DParticlesPerCell) * 5 / 4 + 65536;
            if ((long long)ui.water3DMaxParticles < need) ui.water3DMaxParticles = (int)std::min<long long>(need, 50000000LL);
        }
        assignIntW(p3.maxParticles, ui.water3DMaxParticles);
        assignFloatW(p3.viscosity, ui.water3DViscosity);
        assignFloatW(p3.reseedRelaxStrength, ui.water3DRelaxStrength);
        assignBoolW(p3.twoPhase, ui.water3DTwoPhase);
        assignFloatW(p3.airDensity, ui.water3DAirDensity);
        assignFloatW(p3.surfaceTension, ui.water3DSurfaceTension);
        assignBoolW(p3.twoPhaseVolumeControl, ui.water3DVolumeControl);
        assignBoolW(p3.twoPhaseLiquidInterface, ui.water3DLiquidInterface);
        assignBoolW(p3.twoPhaseLiquidFaces, ui.water3DLiquidInterface);
        assignBoolW(p3.twoPhasePhaseCoefficients, ui.water3DPhaseCoefficients);
        assignBoolW(p3.twoPhaseRefillLiquid, ui.water3DRefillLiquid);
        assignBoolW(p3.twoPhasePocketVolume, ui.water3DPocketVolume);
        assignFloatW(p3.twoPhasePocketRelaxTime, ui.water3DPocketRelaxTime);
        assignFloatW(p3.twoPhasePocketMinCells, ui.water3DPocketMinCells);
        assignFloatW(p3.twoPhaseAirMaxSpeed, ui.water3DAirMaxSpeed);
        assignFloatW(p3.flipBlendRefTime, ui.water3DFlipBlendRefTime);
        assignBoolW(p3.pressureMGKeepSurface, ui.water3DMGKeepSurface);
        assignBoolW(p3.pressureFlexibleCG, ui.water3DFlexibleCG);
        assignBoolW(p3.viscosityWallOnFace, ui.water3DViscWallOnFace);
        assignBoolW(p3.viscosityConverge, ui.water3DViscConverge);

        MACWater3D::BackendPreference requestedWaterBackend = MACWater3D::BackendPreference::Auto;
        switch (ui.water3DBackendMode) {
            case 1: requestedWaterBackend = MACWater3D::BackendPreference::CPU; break;
            case 2: requestedWaterBackend = MACWater3D::BackendPreference::CUDA; break;
            default: break;
        }
        if (water3D.backendPreferenceMode() != requestedWaterBackend) {
            water3D.setBackendPreference(requestedWaterBackend);
            ++water3DSimVersion;
            water3DRenderCache = {};
        }

        if (p3Changed) {
            water3D.setParams(p3);
            ++water3DSimVersion;
            water3DRenderCache = {};
        }

        // Nozzle emitter: syncWater3DEmitter (above) turns the Inspector's settings into the solver's emitter.
        if (activeWorkspace == UI::kWorkspaceWater3D) {
            if (syncWater3DEmitter(water3D, ui, true)) {
                ++water3DSimVersion;
                water3DRenderCache = {};
            }
        }

        MACSmoke3D::Params s3 = smoke3D.params;
        bool s3Changed = false;
        auto assignFloatS = [&](float& dst, float value) {
            if (dst != value) { dst = value; s3Changed = true; }
        };
        auto assignIntS = [&](int& dst, int value) {
            if (dst != value) { dst = value; s3Changed = true; }
        };
        auto assignBoolS = [&](bool& dst, bool value) {
            if (dst != value) { dst = value; s3Changed = true; }
        };

        assignFloatS(s3.smokeDissipation, ui.smokeDissipation);
        assignFloatS(s3.tempDissipation, ui.tempDissipation);
        assignFloatS(s3.gravity, ui.smoke3DGravity);
        assignFloatS(s3.buoyancyScale, ui.smoke3DBuoyancyScale);
        assignFloatS(s3.velDamping, ui.smoke3DVelDamping);
        assignFloatS(s3.viscosity, ui.smoke3DViscosity);
        assignFloatS(s3.smokeDiffusivity, ui.smoke3DSmokeDiffusivity);
        assignFloatS(s3.tempDiffusivity, ui.smoke3DTempDiffusivity);
        assignBoolS(s3.openTop, ui.smoke3DOpenTop);
        assignIntS(s3.pressureIters, ui.smoke3DPressureIters);
        assignIntS(s3.pressureSolverMode, ui.smoke3DPressureSolverMode);
        assignFloatS(s3.pressureOmega, ui.smoke3DPressureOmega);
        assignFloatS(s3.pressureMGOmega, ui.smoke3DPressureMGOmega);
        assignIntS(s3.pressureMGVCycles, ui.smoke3DPressureMGVCycles);
        assignIntS(s3.pressureMGCoarseIters, ui.smoke3DPressureMGCoarseIters);

        if (s3Changed) {
            smoke3D.setParams(s3);
            ++smoke3DSimVersion;
            smoke3DRenderCache = {};
        }

        coupled.waterDissipation = ui.waterDissipation;
        coupled.waterGravity     = ui.waterGravity;
        coupled.velDamping       = ui.waterVelDamping;
        coupled.setOpenTop(false);  // Combined view: closed top for now

        sim.pressureMGVCycles = ui.smoke2DPressureMGVCycles;
        sim.pressureMGCoarseIters = ui.smoke2DPressureMGCoarseIters;
        coupled.pressureMGVCycles = ui.smoke2DPressureMGVCycles;
        coupled.pressureMGCoarseIters = ui.smoke2DPressureMGCoarseIters;

        coupled.smokeDissipation = ui.smokeDissipation;
        coupled.tempDissipation  = ui.tempDissipation;
        coupled.useMacCormack    = sim.useMacCormack; // or ui toggle if you expose one

        double now = glfwGetTime();
        double frameDt = now - lastTime;
        lastTime = now;
        const double frameWall = frameDt;   // before the clamp below: the real-time read-out

        // VIZIOR_LOG_STATS=1: one line per second with frame rate and the
        // active 3D water solver statistics (for headless/remote checks).
        {
            static const bool logStats = (std::getenv("VIZIOR_LOG_STATS") != nullptr);
            static double lastLogTime = 0.0;
            if (logStats && activeWorkspace == UI::kWorkspaceWater3D && (now - lastLogTime) >= 1.0) {
                lastLogTime = now;
                const MACWater3D::Stats& st = water3D.stats();
                std::fprintf(stdout,
                             "[stats] fps=%.1f grid=%dx%dx%d backend=\"%s\" particles=%d liquid=%d step_ms=%.2f "
                             "pressure_ms=%.2f iters=%d residual=%.3g post_div=%.3g dens_err=%.3f dens_mean=%.3f left=%d max_speed=%.3f rms_speed=%.4f rms_grid=%.4f dt=%.4f playing=%d "
                             "p2g=%.2f visc=%.2f extrap=%.2f advect=%.2f reseed=%.2f raster=%.2f gpu_mem=%.0f%% "
                             "reseeded=%d thinned=%d render_ms=%.2f render_scale=%.2f drops=%d/%d drops_ms=%.2f "
                             "box_m=%.4g dx_mm=%.4g dt_set_by=\"%s\" liquid_l=%.5g liquid_kg=%.5g emitter_l=%.6g/%.6g t=%.4f realtime=%.3f\n",
                             (double)ImGui::GetIO().Framerate, water3D.nx, water3D.ny, water3D.nz, st.backendName,
                             st.particleCount, st.liquidCells, st.lastStepMs, st.pressureMs, st.pressureIters,
                             st.pressureResidual, st.postProjectionMaxDivergence, st.maxDensityError, st.meanDensityError, st.particlesLeftDomain, st.maxSpeed, st.rmsParticleSpeed, st.rmsGridSpeed, water3D.dt, ui.playing ? 1 : 0,
                             st.timings.particleToGridMs, st.timings.diffuseVelocityMs, st.timings.extrapolateMs,
                             st.timings.advectParticlesMs, st.timings.reseedMs, st.timings.rasterizeMs,
                             100.0 * st.deviceMemoryFraction,
                             st.particlesReseeded, st.particlesThinned,
                             water3DRenderCache.smoothedRenderMs, effectiveAdaptiveRenderScale(water3DRenderCache, ui.volumeRenderScale),
                             ui.water3DSparseDropsShown, ui.water3DSparseDropsFound, ui.water3DSparseDropsMs,
                             water3D.boxSize(), 1000.0f * water3D.dx, MACWater3D::stepLimitName(lastWater3DStepLimit),
                             1000.0 * water3D.liquidParticleCountNow() * water3D.particleVolume(),
                             water3D.liquidParticleCountNow() * water3D.particleMass(),
                             water3D.emitterCount() > 0 ? 1000.0 * water3D.emitterReport(0).delivered : 0.0,
                             water3D.emitterCount() > 0 ? 1000.0 * water3D.emitterReport(0).requested : 0.0,
                             water3D.simulatedTime(), (double)ui.simRealTimeRatio);
                std::fflush(stdout);
            }
        }

        // avoid huge jumps (dragging window, breakpoint, etc.)
        if (frameDt > 0.1) frameDt = 0.1;

        if (ui.playing) {
            accumulator += frameDt * simSpeed;

            float recentStepMs = 0.0f;
            switch (activeWorkspace) {
                case UI::kWorkspaceWater2D: recentStepMs = lastWater2DStepMs; break;
                case UI::kWorkspaceCoupled: recentStepMs = lastCoupledStepMs; break;
                case UI::kWorkspaceSmoke3D: recentStepMs = lastSmoke3DStepMs; break;
                case UI::kWorkspaceWater3D: recentStepMs = lastWater3DStepMs; break;
                case UI::kWorkspaceSmoke2D:
                default: recentStepMs = lastSmoke2DStepMs; break;
            }
            const int workspaceStepCap = computeWorkspaceStepCap(activeWorkspace, recentStepMs, maxStepsPerFrame);

            int steps = 0;
            while (accumulator > 0.0 && steps < workspaceStepCap) {
                float maxSpeed = sim.maxFaceSpeed();
                float cflDx = sim.dx;

                switch (activeWorkspace) {
                    case UI::kWorkspaceWater2D:
                        maxSpeed = std::max(waterSim.maxFaceSpeed(), waterSim.maxParticleSpeed());
                        cflDx = waterSim.dx;
                        break;
                    case UI::kWorkspaceSmoke3D:
                        maxSpeed = smoke3D.stats().maxSpeed;
                        cflDx = smoke3D.dx;
                        break;
                    case UI::kWorkspaceWater3D:
                        maxSpeed = water3D.stats().maxSpeed;
                        cflDx = water3D.dx;
                        break;
                    case UI::kWorkspaceCoupled:
                        maxSpeed = std::max(coupled.maxFaceSpeed(), coupled.maxParticleSpeed());
                        cflDx = coupled.dx;
                        break;
                    case UI::kWorkspaceSmoke2D:
                    default:
                        maxSpeed = sim.maxFaceSpeed();
                        cflDx = sim.dx;
                        break;
                }

                float dtCFL = ui.cfl * cflDx / (maxSpeed + 1e-6f);
                // Water 3D takes every limit below the cap from the solver's
                // own time step rule (cell crossing and gravity,
                // MACWater3D::timeStepLimits), the one the tools use.
                if (activeWorkspace == UI::kWorkspaceWater3D) {
                    const MACWater3D::TimeStepLimits limits = water3D.timeStepLimits(ui.dtMax, ui.cfl, maxSpeed);
                    dtCFL = std::min(limits.cellCrossing, limits.gravity);
                    lastWater3DStepLimit = limits.binding;
                }

                // CFL is a hard cap
                float dt = std::min(ui.dtMax, dtCFL);
                if (ui.dtMin <= dtCFL) {
                    dt = std::max(dt, ui.dtMin);
                }

                const double stepStartTime = glfwGetTime();
                switch (activeWorkspace) {
                    case UI::kWorkspaceWater2D:
                        waterSim.setDt(dt);
                        waterSim.step();
                        break;
                    case UI::kWorkspaceSmoke3D:
                        smoke3D.setDt(dt);
                        smoke3D.step();
                        ++smoke3DSimVersion;
                        break;
                    case UI::kWorkspaceWater3D:
                        stepWater3D(water3D, ui, dt);
                        ++water3DSimVersion;
                        break;
                    case UI::kWorkspaceCoupled:
                        coupled.setDt(dt);
                        coupled.stepCoupled(ui.vortEps);
                        break;
                    case UI::kWorkspaceSmoke2D:
                    default:
                        sim.setDt(dt);
                        sim.step(ui.vortEps);
                        break;
                }
                const float stepMs = (float)((glfwGetTime() - stepStartTime) * 1000.0);
                switch (activeWorkspace) {
                    case UI::kWorkspaceWater2D: lastWater2DStepMs = stepMs; break;
                    case UI::kWorkspaceCoupled: lastCoupledStepMs = stepMs; break;
                    case UI::kWorkspaceSmoke3D: lastSmoke3DStepMs = stepMs; break;
                    case UI::kWorkspaceWater3D: lastWater3DStepMs = stepMs; break;
                    case UI::kWorkspaceSmoke2D:
                    default: lastSmoke2DStepMs = stepMs; break;
                }

                accumulator -= dt;
                ui.simTime += (double)dt;   // status bar only
                realTimeSim += (double)dt;
                steps++;
            }

            // If we hit the cap, drop the time still owed so it doesn't lag forever.  Only time
            // owed: a negative balance is a step that ran past the frame's end (a 20 ms step in a
            // 16.7 ms frame) and must be kept, or one step per frame runs 1.2 x faster than real
            // time (seen in the read-out below, 2026-11-19).
            if (steps == workspaceStepCap && accumulator > 0.0) accumulator = 0.0;

            // Simulated seconds per wall second (status bar, [stats] realtime=): the
            // dropped remainder above is the slow motion this number states.
            realTimeWall += frameWall;
            if (realTimeWall >= 0.5) {
                ui.simRealTimeRatio = (float)(realTimeSim / realTimeWall);
                realTimeWall = 0.0;
                realTimeSim = 0.0;
            }
        } else {
            ui.simRealTimeRatio = -1.0f;
            realTimeWall = 0.0;
            realTimeSim = 0.0;
        }

        } else {
            processOfflineBakeChunk();
        }

        // start imgui frame
        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        if (uiNoInput) io.ClearEventsQueue();   // VIZIOR_UI_NO_INPUT: drop mouse and keyboard events
        ImGui::NewFrame();

        // draw UI
        int currentWindowW = 0;
        int currentWindowH = 0;
        glfwGetWindowSize(win, &currentWindowW, &currentWindowH);
        UI::Actions actions = UI::DrawAll(sim, waterSim, water3D, smoke3D, coupled,
                                          renderer, water3DRenderer, smoke3DRenderer, coupledRenderer,
                                          ui, probe, NX, NY, currentWindowW, currentWindowH);
        if (UI::ConsumeResetLayoutRequest()) {
        // nothing needed here if panels.cpp already deleted ini and rebuilt docks
        // but it's fine to keep for future, you better not delete this >:)
    }

        // VIZIOR_BAKE_FRAMES=N starts one offline bake of N frames of the
        // start workspace's hidden scene once the window is up (headless
        // checks of the bake): VIZIOR_BAKE_DIR is its output directory,
        // VIZIOR_BAKE_DT its fixed step.  No video is encoded.
        {
            static int envBakeFrames = [] {
                const char* s = std::getenv("VIZIOR_BAKE_FRAMES");
                return s ? std::max(0, std::atoi(s)) : 0;
            }();
            if (envBakeFrames > 0 && !offlineBake.running && glfwGetTime() > 1.0) {
                // VIZIOR_BAKE_MODE=setup|hidden|live: what is baked.  Default "setup": Water 3D bakes the
                // workspace as set up (scene, tank, nozzle, time step rule; VIZIOR_BAKE_FRAME_MS = simulated ms
                // per frame); the other workspaces, and "hidden", bake the procedural hidden scene with the
                // fixed step VIZIOR_BAKE_DT as before; "live" continues the live simulation.
                {
                    const char* mode = std::getenv("VIZIOR_BAKE_MODE");
                    const std::string m(mode ? mode : "setup");
                    ui.offlineBakeUseCurrentState = (m == "live");
                    ui.offlineBakeAsSetUp = (m != "hidden" && m != "live");
                }
                if (const char* ms = std::getenv("VIZIOR_BAKE_FRAME_MS")) {
                    const float v = (float)std::atof(ms);
                    if (v > 0.0f) ui.offlineBakeFrameMs = v;
                }
                ui.offlineBakeWorkspace = activeWorkspace;
                ui.offlineBakeFrameCount = envBakeFrames;
                ui.offlineBakeAutoEncodeVideo = false;
                if (const char* dir = std::getenv("VIZIOR_BAKE_DIR")) {
                    std::snprintf(ui.offlineBakeOutputDir, sizeof(ui.offlineBakeOutputDir), "%s", dir);
                }
                if (const char* fixed = std::getenv("VIZIOR_BAKE_DT")) {
                    ui.offlineBakeFixedDt = std::clamp((float)std::atof(fixed), 1.0e-4f, 0.1f);
                }
                actions.startOfflineBakeRequested = true;
                envBakeFrames = 0;
            }
        }

        // handle actions
        if (actions.startOfflineBakeRequested && !offlineBake.running) {
            startOfflineBake();
        }
        if (actions.cancelOfflineBakeRequested && offlineBake.running) {
            offlineBake.cancelRequested = true;
            setOfflineStatus("Cancelling bake after the current frame batch...");
        }
        if (!offlineBake.running) {
            if (actions.dropWaterTextRequested) {
                waterSim.waterHeld = false;
            }
            if (actions.resetRequested) {
                activateWorkspace(activeWorkspace);
            }
            if ((actions.applySmoke3DGridRequested || actions.resetSmoke3DRequested) && activeWorkspace == UI::kWorkspaceSmoke3D) {
                activateWorkspace(activeWorkspace);
            }
            if ((actions.applyWater3DGridRequested || actions.resetWater3DRequested) && activeWorkspace == UI::kWorkspaceWater3D) {
                activateWorkspace(activeWorkspace);
            }
            if (actions.applyWindowResolutionRequested) {
                ui.windowWidth = std::clamp(ui.windowWidth, 960, 7680);
                ui.windowHeight = std::clamp(ui.windowHeight, 540, 4320);
                glfwSetWindowSize(win, ui.windowWidth, ui.windowHeight);
            }
            if (actions.applyGrid2DRequested) {
                reinit2DGrid();
            }
        }

        auto refreshLiveViewportTextures = [&](double renderNow) {
            SmokeRenderSettings rs;
            OverlaySettings ov;
            UI::BuildRenderSettings(ui, rs, ov);
            WaterRenderSettings wr;
            UI::BuildWaterRenderSettings(ui, wr);

            if (activeWorkspace == UI::kWorkspaceSmoke2D) {
                renderer.updateFromSim(sim, rs, ov);
            } else if (activeWorkspace == UI::kWorkspaceWater2D) {
                renderer.updateWaterFromSim(waterSim, wr);
            } else if (activeWorkspace == UI::kWorkspaceCoupled) {
                coupledRenderer.updateFromSim(coupled, rs, ov);
                coupledRenderer.updateWaterFromSim(coupled, wr);
            }

            if (activeWorkspace == UI::kWorkspaceWater3D) {
                const int viewMode = std::clamp(ui.water3DViewMode, 0, 2);
                const int displayMode = std::clamp(ui.water3DDisplayMode, 0, 2);
                const bool showWaterOverlay = (displayMode != 1);
                if (showWaterOverlay) {
                    const bool simChanged =
                        !water3DRenderCache.valid || water3DRenderCache.lastSimVersion != water3DSimVersion;
                    if (viewMode == 1) {
                        const int axis = std::clamp(ui.water3DSliceAxis, 0, 2);
                        const int field = std::clamp(ui.water3DDebugField, 0, 4);
                        const int maxSlice = (axis == 0)
                            ? std::max(0, water3D.nz - 1)
                            : (axis == 1)
                                ? std::max(0, water3D.ny - 1)
                                : std::max(0, water3D.nx - 1);
                        ui.water3DSliceIndex = std::clamp(ui.water3DSliceIndex, 0, maxSlice);

                        const bool sliceChanged =
                            !water3DRenderCache.valid ||
                            water3DRenderCache.lastViewMode != viewMode ||
                            water3DRenderCache.lastSliceAxis != axis ||
                            water3DRenderCache.lastSliceIndex != ui.water3DSliceIndex ||
                            water3DRenderCache.lastDebugField != field;

                        bool needUpdate = sliceChanged;
                        if (!needUpdate && simChanged) {
                            if (!ui.playing || !ui.water3DThrottleRendering) {
                                needUpdate = true;
                            } else {
                                const double interval = 1.0 / std::max(1.0f, ui.water3DRenderFPS);
                                needUpdate = (renderNow - water3DRenderCache.lastRenderTime) >= interval;
                            }
                        }

                        if (needUpdate) {
                            auto slice = water3D.copyDebugSlice(
                                static_cast<MACWater3D::SliceAxis>(axis),
                                ui.water3DSliceIndex,
                                static_cast<MACWater3D::DebugField>(field));
                            scaleWater3DSliceForDisplay(slice, field, water3D);
                            water3DRenderer.updateWaterFromSlice(slice.values, slice.solid, slice.width, slice.height, wr);
                            water3DRenderCache.valid = true;
                            water3DRenderCache.lastRenderTime = renderNow;
                            water3DRenderCache.lastSimVersion = water3DSimVersion;
                            water3DRenderCache.lastViewMode = viewMode;
                            water3DRenderCache.lastSliceAxis = axis;
                            water3DRenderCache.lastSliceIndex = ui.water3DSliceIndex;
                            water3DRenderCache.lastDebugField = field;
                        }
                    } else {
                        const auto target = computeVolumeRenderTargetSize(
                            win,
                            ui.water3DViewportWidth,
                            ui.water3DViewportHeight,
                            effectiveAdaptiveRenderScale(water3DRenderCache, ui.volumeRenderScale));
                        const bool sizeChanged =
                            water3DRenderer.width() != target.width || water3DRenderer.height() != target.height;
                        if (sizeChanged) {
                            water3DRenderer.resize(target.width, target.height);
                        }

                        const bool viewChanged =
                            !water3DRenderCache.valid ||
                            water3DRenderCache.lastWidth != target.width ||
                            water3DRenderCache.lastHeight != target.height ||
                            water3DRenderCache.lastViewMode != viewMode ||
                            !nearlyEqual(water3DRenderCache.lastYaw, ui.water3DViewYawDeg) ||
                            !nearlyEqual(water3DRenderCache.lastPitch, ui.water3DViewPitchDeg) ||
                            !nearlyEqual(water3DRenderCache.lastZoom, ui.water3DViewZoom) ||
                            !nearlyEqual(water3DRenderCache.lastDensity, ui.water3DVolumeDensity) ||
                            !nearlyEqual(water3DRenderCache.lastSurfaceThreshold, ui.water3DSurfaceThreshold);

                        bool needUpdate = !water3DRenderCache.valid || sizeChanged || viewChanged;
                        if (!needUpdate && simChanged) {
                            if (!ui.playing || !ui.water3DThrottleRendering) {
                                needUpdate = true;
                            } else {
                                const double interval = 1.0 / std::max(1.0f, ui.water3DRenderFPS);
                                needUpdate = (renderNow - water3DRenderCache.lastRenderTime) >= interval;
                            }
                        }

                        if (needUpdate) {
                            const double renderStart = glfwGetTime();
                            // SDF solids (plan row 5) are drawn by the ray-marcher; uploaded on change.
                            water3DRenderer.setWaterSolidSdf(water3D.solidNodePhi(), water3D.nx, water3D.ny, water3D.nz, water3D.dx,
                                                             water3D.solidSdfVersion(), water3D.effectiveBorderThickness(), water3D.params.openTop);
                            // Fast path: the CUDA backend writes the volume into the
                            // renderer's 3D textures (no host copy); otherwise the
                            // host copy is synced and uploaded.
                            bool rendered = false;
                            if (water3D.isCudaEnabled()) {
                                unsigned int volumeTex = 0, solidTex = 0;
                                if (water3DRenderer.prepareWaterVolumeTextures(water3D.nx, water3D.ny, water3D.nz, volumeTex, solidTex)) {
                                    int bounds[6] = {0, 0, 0, 0, 0, 0};
                                    if (water3D.blitVolumeToGL(volumeTex, solidTex, bounds)) {
                                        WaterVolumeExternal ext;
                                        ext.hasData = bounds[3] >= bounds[0];
                                        ext.i0 = bounds[0]; ext.j0 = bounds[1]; ext.k0 = bounds[2];
                                        ext.i1 = bounds[3]; ext.j1 = bounds[4]; ext.k1 = bounds[5];
                                        rendered = water3DRenderer.updateWaterFromDeviceVolume(
                                            water3D.nx, water3D.ny, water3D.nz, viewMode,
                                            ui.water3DViewYawDeg, ui.water3DViewPitchDeg, ui.water3DViewZoom,
                                            ui.water3DVolumeDensity, ui.water3DSurfaceThreshold, wr, ext);
                                    }
                                }
                            }
                            if (!rendered) {
                                water3D.syncHostVolume();
                                water3DRenderer.updateWaterFromVolume(
                                    water3D.water,
                                    water3D.solid,
                                    water3D.nx,
                                    water3D.ny,
                                    water3D.nz,
                                    viewMode,
                                    ui.water3DViewYawDeg,
                                    ui.water3DViewPitchDeg,
                                    ui.water3DViewZoom,
                                    ui.water3DVolumeDensity,
                                    ui.water3DSurfaceThreshold,
                                    wr);
                            }
                            const float renderMs = (float)((glfwGetTime() - renderStart) * 1000.0);
                            updateAdaptiveRenderScale(water3DRenderCache,
                                                      renderMs,
                                                      renderBudgetMs(ui.water3DThrottleRendering, ui.water3DRenderFPS));
                            water3DRenderCache.valid = true;
                            water3DRenderCache.lastRenderTime = renderNow;
                            water3DRenderCache.lastSimVersion = water3DSimVersion;
                            water3DRenderCache.lastWidth = target.width;
                            water3DRenderCache.lastHeight = target.height;
                            water3DRenderCache.lastViewMode = viewMode;
                            water3DRenderCache.lastSliceAxis = -1;
                            water3DRenderCache.lastSliceIndex = -1;
                            water3DRenderCache.lastDebugField = -1;
                            water3DRenderCache.lastYaw = ui.water3DViewYawDeg;
                            water3DRenderCache.lastPitch = ui.water3DViewPitchDeg;
                            water3DRenderCache.lastZoom = ui.water3DViewZoom;
                            water3DRenderCache.lastDensity = ui.water3DVolumeDensity;
                            water3DRenderCache.lastSurfaceThreshold = ui.water3DSurfaceThreshold;
                        }
                    }
                }
            }

            if (activeWorkspace == UI::kWorkspaceSmoke3D) {
                const int viewMode = std::clamp(ui.smoke3DViewMode, 0, 1);
                const bool simChanged =
                    !smoke3DRenderCache.valid || smoke3DRenderCache.lastSimVersion != smoke3DSimVersion;
                if (viewMode == 1) {
                    const int axis = std::clamp(ui.smoke3DSliceAxis, 0, 2);
                    const int field = std::clamp(ui.smoke3DDebugField, 0, 4);
                    const int maxSlice = (axis == 0)
                        ? std::max(0, smoke3D.nz - 1)
                        : (axis == 1)
                            ? std::max(0, smoke3D.ny - 1)
                            : std::max(0, smoke3D.nx - 1);
                    ui.smoke3DSliceIndex = std::clamp(ui.smoke3DSliceIndex, 0, maxSlice);

                    const bool sliceChanged =
                        !smoke3DRenderCache.valid ||
                        smoke3DRenderCache.lastViewMode != viewMode ||
                        smoke3DRenderCache.lastSliceAxis != axis ||
                        smoke3DRenderCache.lastSliceIndex != ui.smoke3DSliceIndex ||
                        smoke3DRenderCache.lastDebugField != field;

                    bool needUpdate = sliceChanged;
                    if (!needUpdate && simChanged) {
                        if (!ui.playing || !ui.smoke3DThrottleRendering) {
                            needUpdate = true;
                        } else {
                            const double interval = 1.0 / std::max(1.0f, ui.smoke3DRenderFPS);
                            needUpdate = (renderNow - smoke3DRenderCache.lastRenderTime) >= interval;
                        }
                    }

                    if (needUpdate) {
                        auto slice = smoke3D.copyDebugSlice(
                            static_cast<MACSmoke3D::SliceAxis>(axis),
                            ui.smoke3DSliceIndex,
                            static_cast<MACSmoke3D::DebugField>(field));
                        smoke3DRenderer.updateSmokeFromSlice(slice.values, slice.solid, slice.width, slice.height, field, rs);
                        smoke3DRenderCache.valid = true;
                        smoke3DRenderCache.lastRenderTime = renderNow;
                        smoke3DRenderCache.lastSimVersion = smoke3DSimVersion;
                        smoke3DRenderCache.lastViewMode = viewMode;
                        smoke3DRenderCache.lastSliceAxis = axis;
                        smoke3DRenderCache.lastSliceIndex = ui.smoke3DSliceIndex;
                        smoke3DRenderCache.lastDebugField = field;
                    }
                } else {
                    const auto target = computeVolumeRenderTargetSize(
                        win,
                        ui.smoke3DViewportWidth,
                        ui.smoke3DViewportHeight,
                        effectiveAdaptiveRenderScale(smoke3DRenderCache, ui.volumeRenderScale));
                    const bool sizeChanged =
                        smoke3DRenderer.width() != target.width || smoke3DRenderer.height() != target.height;
                    if (sizeChanged) {
                        smoke3DRenderer.resize(target.width, target.height);
                    }

                    const bool viewChanged =
                        !smoke3DRenderCache.valid ||
                        smoke3DRenderCache.lastWidth != target.width ||
                        smoke3DRenderCache.lastHeight != target.height ||
                        smoke3DRenderCache.lastViewMode != viewMode ||
                        !nearlyEqual(smoke3DRenderCache.lastYaw, ui.smoke3DViewYawDeg) ||
                        !nearlyEqual(smoke3DRenderCache.lastPitch, ui.smoke3DViewPitchDeg) ||
                        !nearlyEqual(smoke3DRenderCache.lastZoom, ui.smoke3DViewZoom) ||
                        !nearlyEqual(smoke3DRenderCache.lastDensity, ui.smoke3DVolumeDensity);

                    bool needUpdate = !smoke3DRenderCache.valid || sizeChanged || viewChanged;
                    if (!needUpdate && simChanged) {
                        if (!ui.playing || !ui.smoke3DThrottleRendering) {
                            needUpdate = true;
                        } else {
                            const double interval = 1.0 / std::max(1.0f, ui.smoke3DRenderFPS);
                            needUpdate = (renderNow - smoke3DRenderCache.lastRenderTime) >= interval;
                        }
                    }

                    if (needUpdate) {
                        const double renderStart = glfwGetTime();
                        smoke3DRenderer.updateSmokeFromVolume(
                            smoke3D.smoke,
                            smoke3D.temp,
                            smoke3D.solid,
                            smoke3D.nx,
                            smoke3D.ny,
                            smoke3D.nz,
                            ui.smoke3DViewYawDeg,
                            ui.smoke3DViewPitchDeg,
                            ui.smoke3DViewZoom,
                            ui.smoke3DVolumeDensity,
                            rs);
                        const float renderMs = (float)((glfwGetTime() - renderStart) * 1000.0);
                        updateAdaptiveRenderScale(smoke3DRenderCache,
                                                  renderMs,
                                                  renderBudgetMs(ui.smoke3DThrottleRendering, ui.smoke3DRenderFPS));
                        smoke3DRenderCache.valid = true;
                        smoke3DRenderCache.lastRenderTime = renderNow;
                        smoke3DRenderCache.lastSimVersion = smoke3DSimVersion;
                        smoke3DRenderCache.lastWidth = target.width;
                        smoke3DRenderCache.lastHeight = target.height;
                        smoke3DRenderCache.lastViewMode = viewMode;
                        smoke3DRenderCache.lastSliceAxis = -1;
                        smoke3DRenderCache.lastSliceIndex = -1;
                        smoke3DRenderCache.lastDebugField = -1;
                        smoke3DRenderCache.lastYaw = ui.smoke3DViewYawDeg;
                        smoke3DRenderCache.lastPitch = ui.smoke3DViewPitchDeg;
                        smoke3DRenderCache.lastZoom = ui.smoke3DViewZoom;
                        smoke3DRenderCache.lastDensity = ui.smoke3DVolumeDensity;
                    }
                }
            }
        };

        if (!offlineBake.running) {
            refreshLiveViewportTextures(glfwGetTime());
        }

        // render GL
        int w, h;
        glfwGetFramebufferSize(win, &w, &h);
        glViewport(0, 0, w, h);
        if (ui.themeMode == kThemeLight) {
            glClearColor(0.948f, 0.944f, 0.937f, 1.0f);
        } else {
            glClearColor(0.055f, 0.066f, 0.078f, 1.0f);
        }
        glClear(GL_COLOR_BUFFER_BIT);

        // render imgui
        ImGui::Render();
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
        if (UI::ConsumeSaveLayoutRequest())
            ImGui::SaveIniSettingsToDisk(ImGui::GetIO().IniFilename);

       

        // VIZIOR_SCREENSHOT=path.ppm writes the finished frame (viewport and
        // panels) VIZIOR_SCREENSHOT_AFTER seconds after start (default 5);
        // VIZIOR_SCREENSHOT_COUNT frames VIZIOR_SCREENSHOT_EVERY seconds apart
        // get ".N" before the extension (VIZIOR_SCREENSHOT_SIM=1: simulated
        // seconds).  For checks without a screen.
        {
            static const char* shotPath = std::getenv("VIZIOR_SCREENSHOT");
            if (shotPath != nullptr) {
                static const double shotAfter = [] { const char* s = std::getenv("VIZIOR_SCREENSHOT_AFTER"); return s ? std::atof(s) : 5.0; }();
                static const double shotEvery = [] { const char* s = std::getenv("VIZIOR_SCREENSHOT_EVERY"); return s ? std::max(0.1, std::atof(s)) : 2.0; }();
                static const int shotCount = [] { const char* s = std::getenv("VIZIOR_SCREENSHOT_COUNT"); return s ? std::max(1, std::atoi(s)) : 1; }();
                // VIZIOR_SCREENSHOT_SIM=1: the times are simulated seconds (the status bar's), so runs that
                // share the graphics card and fall behind the wall clock are grabbed at the same moment
                static const bool shotSim = [] { const char* s = std::getenv("VIZIOR_SCREENSHOT_SIM"); return s != nullptr && std::strcmp(s, "0") != 0; }();
                static int shotsTaken = 0;
                const double shotClock = shotSim ? ui.simTime : glfwGetTime();
                if (shotsTaken < shotCount && shotClock >= shotAfter + shotEvery * shotsTaken) {
                    std::string name(shotPath);
                    if (shotCount > 1) {
                        const std::size_t dot = name.find_last_of('.');
                        const std::string idx = "." + std::to_string(shotsTaken);
                        if (dot == std::string::npos) name += idx; else name.insert(dot, idx);
                    }
                    saveFramePPM(name);
                    ++shotsTaken;
                }
            }
        }
        // UI test hooks (VIZIOR_UI_TOUR, VIZIOR_UI_SELFTEST, UI/ui_selftest.cpp): a frame the tour wants
        // saved, and its request to close the window when it is done.
        if (const char* tourShot = UI::ConsumeScreenshotRequest()) saveFramePPM(tourShot);
        if (UI::ConsumeQuitRequest()) glfwSetWindowShouldClose(win, GLFW_TRUE);

        glfwSwapBuffers(win);

        // Frame rate cap (ui.fpsCap, default 144): wait out the rest of the frame's time slot.  Drawing only;
        // the simulation is paced by the wall clock (accumulator above), so the cap does not slow it.
        if (ui.fpsCap > 0) {
            static double frameSlotEnd = 0.0;
            const double period = 1.0 / (double)std::clamp(ui.fpsCap, 10, 1000);
            double t = glfwGetTime();
            if (frameSlotEnd < t - period || frameSlotEnd > t + period) frameSlotEnd = t;   // first frame, or a long frame: start over
            frameSlotEnd += period;
            while ((t = glfwGetTime()) < frameSlotEnd) {
                const double left = frameSlotEnd - t;
                if (left > 0.0015) std::this_thread::sleep_for(std::chrono::microseconds((long long)((left - 0.001) * 1.0e6)));
                else std::this_thread::yield();
            }
        }
    }

    // shutdown
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();

    glfwDestroyWindow(win);
    glfwTerminate();
    return 0;
}
