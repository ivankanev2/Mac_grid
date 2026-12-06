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
#include <limits>
#include <chrono>
#include <thread>
#include <mutex>
#include <condition_variable>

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
#include "Sim/Water3D/water3d_params_list.h"   // water3d_params::sameValues (the settings sync, 2026-12-04)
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

// The Water 3D channel's dye volume (2026-11-28, Renderer/dye_volume_gpu.cpp): what the last picture was made from,
// so it is made again only when the dye, the camera or a display setting changed.
struct DyeVolumeCacheState {
    bool passOk = true;          // the GPU pass works (false once it failed: the flat picture is drawn instead)
    bool texValid = false;       // the dye texture holds the solver's dye
    bool viewValid = false;      // the picture is up to date
    int texStep = std::numeric_limits<int>::min();
    double texTime = -1.0;
    double emitted = -1.0;
    int fx = 0, fy = 0, fz = 0;
    int width = 0, height = 0;
    float yaw = 0.0f, pitch = 0.0f, zoom = 0.0f;
    bool slab = false, shade = false, hasDye = false;
    float slabLo = 0.0f, slabHi = 0.0f, opacity = 0.0f;
    int theme = -1;
    unsigned sdfVersion = 0xFFFFFFFFu;
    unsigned inkVersion = 0xFFFFFFFFu;   // SmokeRenderer::dyeViewInkVersion the picture was made with
};

// The Water 3D step in time slices (2026-11-28).  A step on the graphics card takes longer than a frame at 60 a
// second (about 35 ms at the channel's 2 mm cells), so the frame loop does not wait for it.  The step runs on a
// thread of its own and the two take turns: the step hands its turn back when its slice of the frame is over (at one
// of its waits for the card, MACWater3D::setWaitHook) and goes on when the frame is drawn.  Strictly one of the two
// runs at a time, so nothing is ever used by both at once; while a step is suspended the frame code only reads the
// solver's plain values and draws from what the last finished step left in the view's textures.  The states shown
// are states the solver produced, none in between, and the step itself is the same kernels in the same order.
struct StepCoroutine {
    std::thread worker;
    std::mutex m;
    std::condition_variable cv;
    bool workerTurn = false;
    bool quit = false;
    bool jobDone = true;
    std::function<void()> job;
    double sliceEnd = 0.0;       // glfwGetTime at which the step hands its turn back
    double parked = 0.0;         // seconds the step in flight has spent suspended (not its own cost)
    bool inFlight = false;       // frame thread: a step was started and is not finished

    static void hook(void* user) {   // on the step's thread, from the solver's waits
        StepCoroutine* co = static_cast<StepCoroutine*>(user);
        const double now = glfwGetTime();
        if (now < co->sliceEnd) return;
        std::unique_lock<std::mutex> lk(co->m);
        co->workerTurn = false;
        co->cv.notify_all();
        co->cv.wait(lk, [co] { return co->workerTurn; });
        co->parked += glfwGetTime() - now;
    }
    void threadMain() {
        std::unique_lock<std::mutex> lk(m);
        for (;;) {
            cv.wait(lk, [this] { return workerTurn; });
            if (quit) return;
            lk.unlock();
            job();
            lk.lock();
            jobDone = true;
            workerTurn = false;
            cv.notify_all();
        }
    }
    void begin(std::function<void()> j) {   // the step starts at the next resume
        std::lock_guard<std::mutex> lk(m);
        job = std::move(j);
        jobDone = false;
        inFlight = true;
        parked = 0.0;
        if (!worker.joinable()) worker = std::thread([this] { threadMain(); });
    }
    bool resume(double end) {   // runs the step until it is finished (true) or its slice is over (false)
        std::unique_lock<std::mutex> lk(m);
        sliceEnd = end;
        workerTurn = true;
        cv.notify_all();
        cv.wait(lk, [this] { return !workerTurn; });
        if (jobDone) inFlight = false;
        return jobDone;
    }
    void finish() { while (inFlight) resume(1.0e300); }
    void shutdown() {
        finish();
        if (!worker.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(m);
            quit = true;
            workerTurn = true;
        }
        cv.notify_all();
        worker.join();
    }
};

struct VolumeRenderCacheState {
    bool valid = false;
    bool pulled = false;         // the view's textures hold a state of the solver
    bool deviceVolume = false;   // ... written there by the card (no host copy)
    int ext[6] = {0, 0, 0, -1, -1, -1};   // the cells that hold water in that state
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
    bool vsyncOn = true;
    {
        const char* vs = std::getenv("VIZIOR_VSYNC");
        vsyncOn = !(vs != nullptr && vs[0] == '0');
        glfwSwapInterval(vsyncOn ? 1 : 0);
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
    DyeVolumeCacheState water3DDyeCache;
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
    // The Water 3D step in time slices (StepCoroutine above; ui.water3DSmoothDisplay, VIZIOR_SIM_SLICES=0 turns it
    // off): the step in flight, its length, and whether a finished step's state is still to be drawn.
    StepCoroutine stepCo;
    float stepCoDt = 0.0f;
    bool water3DDisplayStale = false;
    double frameRestEma = 0.002;     // what a frame needs after the simulation's part (UI, textures, drawing), seconds
    double displayPullEma = 0.001;   // what bringing a finished step's state into the view costs, seconds
    double displayPullTime = -1.0e9; // when a finished step's state last went into the view during slices (wall clock), seconds
    bool displayPullOwed = false;    // a state found no room at the end of a slice: it is drawn first thing in the next one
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
    auto syncWater3DEmitter = [](MACWater3D& w3, UI::Settings& s, bool honourEditing) -> bool {
        return Water3DSetup::syncEmitter(w3, s, honourEditing);
    };
    auto stepWater3D = [](MACWater3D& w3, UI::Settings& s, float dt) {
        Water3DSetup::step(w3, s, dt);
        if (s.water3DFaultText[0] != '\0' && s.playing) {   // the simulation stopped on a fault: the live view pauses and says why
            s.playing = false;
            std::fprintf(stderr, "[viewer] the simulation stopped: %s\n", s.water3DFaultText);
        }
    };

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
            // Real-time preview (ui.water3DPreview): this live tank, and only it, is built with cells twice the set
            // size.  The setting itself is untouched (the Inspector, a bake as set up and the tools use it).
            const float cellSet = ui.water3DCellSizeMM;
            const bool preview = ui.water3DPreview && ui.water3DTankMode && cellSet > 0.0f;
            if (preview) ui.water3DCellSizeMM = 2.0f * cellSet;
            // The preview keeps its speed (2026-12-04): surface tension's explicit step limit at the solver's own factor
            // would double the preview's steps (measured at 4 mm: 0.84 -> 0.43 x real time while filling); at factor 0.94 it
            // costs none and ran sound.  Only when the factor is not set by hand; the preview is not for data.
            const float stepFactorSet = ui.water3DSurfaceTensionStep;
            if (preview && !(stepFactorSet > 0.0f)) ui.water3DSurfaceTensionStep = 0.94f;
            // 2026-12-03 (bug scan P2-V1, review C2): the live view starts through THE start of the shared set-up, as its
            // bake and Water3DRun do: default solver settings first (before, the previous scene's settings were kept), the
            // grid, the scene (the rig's straightener before its water), every setting, the solver's recipe (the fixes, the
            // film, the air above the rim, settings by name).  What the view shows is what a clip run with the same options
            // computes.  A refused recipe (a card-only model on the CPU solver) is said on stderr and in the Inspector.
            std::string recipeRefused;
            if (!Water3DSetup::startAsSetUp(water3D, ui, &recipeRefused))
                std::fprintf(stderr, "[viewer] the scene started WITHOUT its solver recipe: %s\n", recipeRefused.c_str());
            ui.water3DCellSizeMM = cellSet;
            ui.water3DSurfaceTensionStep = stepFactorSet;
            if (preview) applyWater3DTankToGrid(ui);   // the grid counts shown are the set cell size's again
            ui.water3DPreviewRunning = preview;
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
    //   VIZIOR_WATER3D_INK=0|1 (the Ink switch, default 1), VIZIOR_WATER3D_INK_PORTS=1111 (the four ports, 20 / 40 /
    //   60 / 80 mm high), VIZIOR_WATER3D_INK_SHOW=0|1 (inked particles drawn); the channel scene only (2026-11-27).
    if (const char* v = std::getenv("VIZIOR_WATER3D_INK")) ui.water3DInkOn = std::atoi(v) != 0;
    if (const char* v = std::getenv("VIZIOR_WATER3D_INK_PORTS")) {
        for (int q = 0; q < 4 && v[q] != '\0'; ++q) ui.water3DInkPortOn[q] = (v[q] != '0');
    }
    if (const char* v = std::getenv("VIZIOR_WATER3D_INK_SHOW")) ui.water3DInkShow = std::atoi(v) != 0;
    //   VIZIOR_WATER3D_INK_KIND=streaks|sheets (the ports; default sheets), VIZIOR_WATER3D_INK_SLAB=0|1 (only a slab of the
    //   depth drawn; default 1), VIZIOR_WATER3D_INK_SLAB_MM=MM (its thickness, default 10).
    if (const char* v = std::getenv("VIZIOR_WATER3D_INK_KIND")) ui.water3DInkPortKind = (std::strcmp(v, "streaks") == 0) ? 0 : (std::strcmp(v, "stripes") == 0) ? 2 : 1;
    if (const char* v = std::getenv("VIZIOR_WATER3D_INK_STRIPE_MM")) ui.water3DInkStripeMM = std::max(2.0f, (float)std::atof(v));
    if (const char* v = std::getenv("VIZIOR_WATER3D_INK_SLAB")) ui.water3DInkSlab = std::atoi(v) != 0;
    if (const char* v = std::getenv("VIZIOR_WATER3D_INK_SLAB_MM")) ui.water3DInkSlabMM = std::max(0.5f, (float)std::atof(v));
    //   Dye (2026-11-27, the channel scene): VIZIOR_WATER3D_DYE=0|1 (default 0), VIZIOR_WATER3D_DYE_KIND=streaks|sheets|stripes
    //   (stripes), VIZIOR_WATER3D_DYE_STRIPE_MM=MM, VIZIOR_WATER3D_DYE_FACTOR=1|2 (2), VIZIOR_WATER3D_DYE_SHOW=0|1,
    //   VIZIOR_WATER3D_DYE_SLAB=0|1 (1: a slab; 0: the whole depth), VIZIOR_WATER3D_DYE_SLAB_MM=MM (10).
    if (const char* v = std::getenv("VIZIOR_WATER3D_DYE")) ui.water3DDyeOn = std::atoi(v) != 0;
    if (const char* v = std::getenv("VIZIOR_WATER3D_DYE_KIND")) ui.water3DDyePortKind = (std::strcmp(v, "stripes") == 0) ? 2 : (std::strcmp(v, "jets") == 0 ? 3 : 1);   // lines (or sheets = 4 lines)
    //   2026-11-28: VIZIOR_WATER3D_DYE_JETS=ROWS,ACROSS (the jets layout: round ports, ROWS rows of ACROSS across the depth),
    //   VIZIOR_WATER3D_DYE_JET_MM=D (their diameter), VIZIOR_WATER3D_DYE_DENSITY=0..1 (the volume's opacity per 10 mm of
    //   full dye), VIZIOR_WATER3D_DYE_SHADE=0|1 (the dye lit), VIZIOR_WATER3D_DYE_SLAB_CENTRE=0..1,
    //   VIZIOR_WATER3D_DYE_FLAT=1 (the flat picture of 2026-11-27 instead of the 3D pass; read by the renderer)
    if (const char* v = std::getenv("VIZIOR_WATER3D_DYE_JETS")) {
        int rows = 0, across = 0;
        if (std::sscanf(v, "%d,%d", &rows, &across) == 2) { ui.water3DDyeLines = std::clamp(rows, 1, 4); ui.water3DDyeJetsAcross = std::clamp(across, 1, 4); ui.water3DDyePortKind = 3; }
    }
    if (const char* v = std::getenv("VIZIOR_WATER3D_DYE_JET_MM")) ui.water3DDyeJetMM = std::clamp((float)std::atof(v), 2.0f, 40.0f);
    if (const char* v = std::getenv("VIZIOR_WATER3D_DYE_DENSITY")) ui.water3DDyeVolumeOpacity = std::clamp((float)std::atof(v), 0.05f, 0.99f);
    if (const char* v = std::getenv("VIZIOR_WATER3D_DYE_SHADE")) ui.water3DDyeShade = std::atoi(v) != 0;
    if (const char* v = std::getenv("VIZIOR_WATER3D_DYE_SLAB_CENTRE")) ui.water3DDyeSlabCentre = std::clamp((float)std::atof(v), 0.0f, 1.0f);
    //   VIZIOR_WATER3D_PREVIEW=1: the real-time preview (cells twice the set size; ui.water3DPreview).
    if (const char* v = std::getenv("VIZIOR_WATER3D_PREVIEW")) ui.water3DPreview = (std::atoi(v) != 0);
    //   VIZIOR_WATER3D_PREVIEW_STEPS=1|2: the preview's steps, up to one cell (as before 2026-12-04) or two (the default)
    if (const char* v = std::getenv("VIZIOR_WATER3D_PREVIEW_STEPS")) ui.water3DPreviewTwoCellSteps = (std::atoi(v) >= 2);
    if (const char* v = std::getenv("VIZIOR_WATER3D_DYE_LINES")) { ui.water3DDyeLines = std::clamp(std::atoi(v), 1, 4); if (ui.water3DDyePortKind != 3) ui.water3DDyePortKind = 1; }
    if (const char* v = std::getenv("VIZIOR_WATER3D_DYE_STRIPE_MM")) ui.water3DDyeStripeMM = std::max(2.0f, (float)std::atof(v));
    if (const char* v = std::getenv("VIZIOR_WATER3D_DYE_FACTOR")) ui.water3DDyeFactor = std::atoi(v) >= 2 ? 2 : 1;
    //   Realistic dye (2026-11-28): VIZIOR_WATER3D_DYE_SCHEME=tracers|grid (tracers), VIZIOR_WATER3D_DYE_TRACERS=1|2|3 (2, per dye
    //   cell and axis), VIZIOR_WATER3D_DYE_PULSE=ON,OFF (seconds; pulsed injection, default steady).
    if (const char* v = std::getenv("VIZIOR_WATER3D_DYE_SCHEME")) ui.water3DDyeScheme = (std::strcmp(v, "grid") == 0) ? 0 : 1;
    if (const char* v = std::getenv("VIZIOR_WATER3D_DYE_TRACERS")) ui.water3DDyeTracers = std::clamp(std::atoi(v), 1, 3);
    if (const char* v = std::getenv("VIZIOR_WATER3D_DYE_COLOURS")) ui.water3DDyeColours = std::atoi(v) >= 3 ? 3 : 2;   // 3 (default): white, green, red; 2: green, red
    if (const char* v = std::getenv("VIZIOR_WATER3D_DYE_PULSE")) {
        float on = 0.0f, off = 0.0f;
        if (std::sscanf(v, "%f,%f", &on, &off) == 2 && on > 0.0f && off > 0.0f) { ui.water3DDyePulsed = true; ui.water3DDyePulseOn = on; ui.water3DDyePulseOff = off; }
    }
    if (const char* v = std::getenv("VIZIOR_WATER3D_DYE_SHOW")) ui.water3DDyeShow = std::atoi(v) != 0;
    if (const char* v = std::getenv("VIZIOR_WATER3D_DYE_SLAB")) ui.water3DDyeSlab = std::atoi(v) != 0;
    if (const char* v = std::getenv("VIZIOR_WATER3D_DYE_SLAB_MM")) ui.water3DDyeSlabMM = std::max(0.5f, (float)std::atof(v));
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
    {
        // 2026-12-03 (bug scan P2-O2 / P2-O3): a start option that cannot be read or built stops the viewer with a message
        // instead of being replaced without a word (VIZIOR_WATER3D_TWO_PHASE=0 had switched two-phase on).
        std::vector<std::string> optionErrors;
        Water3DSetup::applyStartOptions(ui, [](const char* name) {
            return std::getenv((std::string("VIZIOR_WATER3D_") + name).c_str());
        }, &optionErrors);
        if (!optionErrors.empty()) {
            for (const std::string& e : optionErrors) std::fprintf(stderr, "start option VIZIOR_WATER3D_%s\n", e.c_str());
            return 2;
        }
    }
    //   VIZIOR_WATER3D_INLET_LPS=Q (2026-11-28) sets the channel's inlet (L/s; Inspector > Sources > Inlet changes it
    //   while the channel runs, 2026-11-29); the rig's: VIZIOR_WATER3D_RIG_LPS (a start option, above).
    if (const char* v = std::getenv("VIZIOR_WATER3D_INLET_LPS")) { const float q = (float)std::atof(v); if (q > 0.0f && q <= 2.0f) ui.water3DChannelLps = q; }
    //   VIZIOR_WATER3D_RIG_STRAIGHTENER=1 (2026-12-03) turns on the rig's flow straightener (Inspector > Scene > Rig; the sizes of
    //   Water3DRun's --straight-* defaults).  Since 2026-12-03 it is the start option RIG_STRAIGHTENER, read strictly with
    //   the others (Water3DSetup::applyStartOptions); nothing is read here any more.
    //   The rig (2026-11-29) is filmed from above: its plates stand vertically, so their eddies turn about vertical axes.
    //   Started with VIZIOR_WATER3D_SCENE=rig and no VIZIOR_WATER3D_CAMERA, the view looks down on it (View > Camera has
    //   the side view and the 3/4 view as buttons).
    if (ui.water3DScene == UI::kWater3DSceneRig && std::getenv("VIZIOR_WATER3D_CAMERA") == nullptr) UI::SetWater3DRigCamera(ui, 0);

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
    auto initializeWater3DSetupScene = [&](OfflineBakeRuntime& job, std::string& refused) {
        // a refused recipe stops the bake: it must not run to the end with a solver that is not the one set up (2026-12-04,
        // patch review F8; before, one line on stderr and the plain solver)
        if (!Water3DSetup::startAsSetUp(offlineWater3D, job.snapshot, &refused)) {
            std::fprintf(stderr, "[bake] refused: %s\n", refused.c_str());
            return;
        }
        refused.clear();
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
                if (job.snapshot.water3DRigStraightenerRunning) {   // 2026-12-03 (here, not in the shared lines: Water3DRun's job.txt stays as it was)
                    const UI::Settings& c = job.snapshot;
                    manifest << "Rig flow straightener: baffle at " << c.water3DRigStraightBaffleXMM << " mm (" << c.water3DRigStraightBaffleLoMM << "-"
                             << c.water3DRigStraightBaffleHiMM << " mm over the floor), plate with holes at " << c.water3DRigStraightPlateXMM << " mm (holes "
                             << c.water3DRigStraightHoleMM << " mm, bars " << c.water3DRigStraightBarMM << " mm, shift " << c.water3DRigStraightOffsetMM
                             << " mm), " << c.water3DRigStraightThickMM << " mm thick (as Water3DRun --rig-straightener 1)\n";
                }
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
        if (ui.offlineBakeUseCurrentState && activeWorkspace == UI::kWorkspaceWater3D && ui.water3DPreviewRunning) {
            setOfflineStatus("Not baked: the live simulation is the real-time preview (coarse cells, not for data). Bake the workspace as set up, or switch the preview off and restart.");
            return;
        }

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
        job.frameInterval = Water3DSetup::frameIntervalFromMs(std::clamp(ui.offlineBakeFrameMs, 0.01f, 60000.0f));   // 1000/30 ms -> exactly 1/30 s
        job.snapshot = ui;
        job.snapshot.activeWorkspace = job.workspace;
        job.snapshot.water3DPreview = false;          // never in a bake: the set cell size
        job.snapshot.water3DPreviewRunning = false;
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
            std::string refused;
            initializeWater3DSetupScene(job, refused);
            if (!refused.empty()) {
                setOfflineStatus(std::string("Bake setup failed: the solver recipe was refused: ") + refused);
                offlineBakeCheck.active = false;
                return;
            }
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
            const bool steppedOn = offlineBake.stepTowardsFrame(offlineWater3D, offlineBake.snapshot);
            if (offlineWater3D.fault() != MACWater3D::Fault::None) {
                // a faulted solver does not advance its clock: without this the bake never reached its next frame (2026-12-04)
                finishOfflineBake(std::string("Bake failed: the simulation stopped (") + MACWater3D::faultName(offlineWater3D.fault()) + "): " + offlineWater3D.faultMessage());
                return;
            }
            if (!steppedOn) {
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

    // Frame pacing read-out (2026-11-28): how long each frame's work took (from the event poll to the end of the
    // buffer swap; the frame cap's wait is left out) and where it went.  Collected for a second and reported in
    // the [stats] line: frame_ms (mean), frame_p99, frame_max, frames over 16.7 / 33.3 ms, and the mean of each
    // part (stepping the simulation, building the UI, refreshing the view textures, drawing, the swap).
    struct FramePacing {
        std::vector<float> ms;                    // this second's frames
        double sum[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
        double windowStart = -1.0;
        int frames = 0, over17 = 0, over33 = 0;   // the last full second
        float mean = 0.0f, p99 = 0.0f, worst = 0.0f, part[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        double lastStart = -1.0;
        void add(const double t[6]) {
            if (windowStart < 0.0) windowStart = t[0];
            // a frame's length: from its start to the next one's (the wait of the frame rate cap included)
            if (lastStart >= 0.0) ms.push_back((float)((t[0] - lastStart) * 1000.0));
            lastStart = t[0];
            if (ms.empty()) return;
            for (int a = 0; a < 5; ++a) sum[a] += (t[a + 1] - t[a]) * 1000.0;
            if (t[5] - windowStart < 1.0) return;
            frames = (int)ms.size();
            double total = 0.0;
            over17 = over33 = 0;
            for (float v : ms) { total += v; if (v > 18.0f) ++over17; if (v > 33.4f) ++over33; }   // late (over 18 ms), stalled (over two frames)
            std::sort(ms.begin(), ms.end());
            mean = (float)(total / (double)frames);
            worst = ms.back();
            p99 = ms[(std::size_t)std::min(frames - 1, (int)(0.99 * (double)frames))];
            for (int a = 0; a < 5; ++a) { part[a] = (float)(sum[a] / (double)frames); sum[a] = 0.0; }
            ms.clear();
            windowStart = t[5];
        }
    } framePacing;

    // The view textures of the active workspace.  simIdle: no Water 3D step is suspended (StepCoroutine), so the
    // solver may be asked for fields; without it only what is already in the textures is drawn again (a new camera
    // angle, a new size), and the fields are fetched when the step is finished.
    auto refreshLiveViewportTextures = [&](double renderNow, bool simIdle) {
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

                    if (needUpdate && simIdle) {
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
                    // The channel's plates are drawn by the dye's own pass (below) when it works: the water's
                    // pass then leaves them out (its pale glass would show beside the dark plates).
                    {
                        static bool solidsHidden = false;
                        const bool hide = UI::Water3DSceneHasDye(ui.water3DSceneRunning) && water3DDyeCache.passOk;   // the channel, the rig (2026-11-29)
                        if (hide != solidsHidden) { water3DRenderer.setWaterSolidsHidden(hide); solidsHidden = hide; water3DRenderCache = {}; }
                    }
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

                    // Two parts (2026-11-28): the solver's state into the view's 3D textures (only while no step is
                    // suspended), and the picture marched from those textures (any frame: a new camera angle needs
                    // no new state).
                    bool simDue = false;   // the simulation moved on and the render rate limit allows a new picture
                    if (simChanged) {
                        if (!ui.playing || !ui.water3DThrottleRendering) {
                            simDue = true;
                        } else {
                            const double interval = 1.0 / std::max(1.0f, ui.water3DRenderFPS);
                            simDue = (renderNow - water3DRenderCache.lastRenderTime) >= interval;
                        }
                    }
                    const bool pull = simIdle && (!water3DRenderCache.pulled || simDue);
                    const bool render = pull || ((!water3DRenderCache.valid || sizeChanged || viewChanged) && water3DRenderCache.pulled &&
                                                 (water3DRenderCache.deviceVolume || simIdle));

                    if (pull || render) {
                        const double renderStart = glfwGetTime();
                        bool rendered = false;
                        if (pull) {
                            // SDF solids (plan row 5) are drawn by the ray-marcher; uploaded on change.
                            water3DRenderer.setWaterSolidSdf(water3D.solidNodePhi(), water3D.nx, water3D.ny, water3D.nz, water3D.dx,
                                                             water3D.solidSdfVersion(), water3D.effectiveBorderThickness(), water3D.params.openTop);
                            // Fast path: the CUDA backend writes the volume into the
                            // renderer's 3D textures (no host copy); otherwise the
                            // host copy is synced and uploaded.
                            water3DRenderCache.deviceVolume = false;
                            if (water3D.isCudaEnabled()) {
                                unsigned int volumeTex = 0, solidTex = 0;
                                if (water3DRenderer.prepareWaterVolumeTextures(water3D.nx, water3D.ny, water3D.nz, volumeTex, solidTex)) {
                                    int bounds[6] = {0, 0, 0, 0, 0, 0};
                                    if (water3D.blitVolumeToGL(volumeTex, solidTex, bounds)) {
                                        for (int q = 0; q < 6; ++q) water3DRenderCache.ext[q] = bounds[q];
                                        water3DRenderCache.deviceVolume = true;
                                    }
                                }
                            }
                            water3DRenderCache.pulled = true;
                            water3DRenderCache.lastSimVersion = water3DSimVersion;
                            water3DRenderCache.lastRenderTime = renderNow;
                        }
                        if (water3DRenderCache.deviceVolume) {
                            WaterVolumeExternal ext;
                            const int* bounds = water3DRenderCache.ext;
                            ext.hasData = bounds[3] >= bounds[0];
                            ext.i0 = bounds[0]; ext.j0 = bounds[1]; ext.k0 = bounds[2];
                            ext.i1 = bounds[3]; ext.j1 = bounds[4]; ext.k1 = bounds[5];
                            rendered = water3DRenderer.updateWaterFromDeviceVolume(
                                water3D.nx, water3D.ny, water3D.nz, viewMode,
                                ui.water3DViewYawDeg, ui.water3DViewPitchDeg, ui.water3DViewZoom,
                                ui.water3DVolumeDensity, ui.water3DSurfaceThreshold, wr, ext);
                            if (!rendered) water3DRenderCache.deviceVolume = false;
                        }
                        if (!rendered && simIdle) {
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
                            rendered = true;
                        }
                        if (rendered) {
                            const float renderMs = (float)((glfwGetTime() - renderStart) * 1000.0);
                            updateAdaptiveRenderScale(water3DRenderCache,
                                                      renderMs,
                                                      renderBudgetMs(ui.water3DThrottleRendering, ui.water3DRenderFPS));
                            water3DRenderCache.valid = true;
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

                    // The channel's dye and plates as a volume (2026-11-28): the solver's dye field goes into a 3D
                    // texture (on the card straight from CUDA, once per simulation step at most), and a ray-march
                    // through it and the plates' distance field makes a picture with an alpha channel that the
                    // view draws over the water image.  Display only.  When the pass is not available the view
                    // draws the flat picture of 2026-11-27 (ui.water3DDyeVolumeDrawn false).
                    ui.water3DDyeVolumeDrawn = false;
                    if (UI::Water3DSceneHasDye(ui.water3DSceneRunning) && water3DDyeCache.passOk) {   // the channel, the rig (2026-11-29)
                        DyeVolumeCacheState& dc = water3DDyeCache;
                        const bool dyeShown = ui.water3DDyeShow && water3D.dyeEnabled && !water3D.dyeCellTypes().empty();
                        const int fx = water3D.dyeNx(), fy = water3D.dyeNy(), fz = water3D.dyeNz();
                        bool texNew = false;
                        if (dyeShown) {
                            const double in = water3D.dyeEmitted[0] + water3D.dyeEmitted[1] + water3D.dyeEmitted[2];
                            const bool cleared = in < dc.emitted;   // "Clear dye": again even while paused
                            const double minInterval = water3D.isCudaEnabled() ? 1.0 / 65.0 : 0.25;
                            if (simIdle && (!dc.texValid || cleared || fx != dc.fx || fy != dc.fy || fz != dc.fz ||
                                            (dc.texStep != water3D.stepCounter && (renderNow - dc.texTime) >= minInterval))) {
                                const double fetchStart = glfwGetTime();
                                const unsigned int tex = water3DRenderer.prepareDyeVolumeTexture(fx, fy, fz);
                                bool ok = false;
                                if (tex != 0) {
                                    // with the volume, which blocks of 8^3 dye cells hold dye: the march passes over the rest
                                    static std::vector<unsigned char> occupancy;
                                    constexpr int kOccBlock = 8;
                                    int occDims[3] = {0, 0, 0};
                                    ok = water3D.dyeBlitToGL(tex, &occupancy, kOccBlock, occDims);
                                    if (ok) water3DRenderer.uploadDyeOccupancy(occupancy, occDims[0], occDims[1], occDims[2], kOccBlock);
                                    if (!ok) {   // the CPU backend, or the dye is on the host (just cleared)
                                        static std::vector<uint8_t> hostVolume;
                                        water3D.dyeDisplayVolume(hostVolume);
                                        ok = !hostVolume.empty() && water3DRenderer.uploadDyeVolume(hostVolume, fx, fy, fz);
                                    }
                                }
                                ui.water3DDyeFetchMs = (float)((glfwGetTime() - fetchStart) * 1000.0);
                                dc.texValid = ok;
                                dc.texStep = water3D.stepCounter;
                                dc.texTime = renderNow;
                                dc.fx = fx; dc.fy = fy; dc.fz = fz;
                                texNew = ok;
                            }
                            if (simIdle) dc.emitted = in;
                        } else {
                            dc.texValid = false;
                            dc.emitted = -1.0;
                        }
                        DyeVolumeView view;
                        view.nx = water3D.nx; view.ny = water3D.ny; view.nz = water3D.nz;
                        view.border = water3D.effectiveBorderThickness();
                        view.openTop = water3D.params.openTop;
                        view.hasDye = dyeShown && dc.texValid;
                        view.yawDeg = ui.water3DViewYawDeg; view.pitchDeg = ui.water3DViewPitchDeg; view.zoom = ui.water3DViewZoom;
                        view.slab = ui.water3DDyeSlab;
                        {
                            const float depth = std::max(1.0e-6f, (float)water3D.nz * water3D.dx);
                            const float centre = water3D.tankOrigin().z + std::clamp(ui.water3DDyeSlabCentre, 0.0f, 1.0f) * water3D.tankInterior().z;
                            const float half = 0.0005f * std::max(0.5f, ui.water3DDyeSlabMM);
                            view.slabLo = (centre - half) / depth;
                            view.slabHi = (centre + half) / depth;
                        }
                        view.opacity = view.slab ? ui.water3DDyeOpacity : ui.water3DDyeVolumeOpacity;
                        view.opacityLength = 0.01f;
                        view.boxLength = water3D.boxSize();
                        view.shade = ui.water3DDyeShade;
                        view.dark = (ui.themeMode != kThemeLight);
                        for (int ch = 0; ch < 3; ++ch) {
                            const Water3DSetup::DyeColour& col = Water3DSetup::dyeColour(ch);
                            view.colour[ch][0] = (float)col.r / 255.0f; view.colour[ch][1] = (float)col.g / 255.0f; view.colour[ch][2] = (float)col.b / 255.0f;
                        }
                        const bool viewChanged = !dc.viewValid || dc.width != target.width || dc.height != target.height ||
                            !nearlyEqual(dc.yaw, view.yawDeg) || !nearlyEqual(dc.pitch, view.pitchDeg) || !nearlyEqual(dc.zoom, view.zoom) ||
                            dc.slab != view.slab || dc.shade != view.shade || dc.hasDye != view.hasDye || dc.theme != ui.themeMode ||
                            (view.slab && (!nearlyEqual(dc.slabLo, view.slabLo) || !nearlyEqual(dc.slabHi, view.slabHi))) ||
                            !nearlyEqual(dc.opacity, view.opacity) || dc.sdfVersion != water3D.solidSdfVersion() ||
                            dc.inkVersion != water3DRenderer.dyeViewInkVersion();
                        if (texNew || viewChanged) {
                            const double drawStart = glfwGetTime();
                            const bool ok = water3DRenderer.renderDyeVolume(view);
                            ui.water3DDyeRenderMs = (float)((glfwGetTime() - drawStart) * 1000.0);
                            if (!ok) dc.passOk = false;   // from now on the flat picture
                            dc.viewValid = ok;
                            dc.width = target.width; dc.height = target.height;
                            dc.yaw = view.yawDeg; dc.pitch = view.pitchDeg; dc.zoom = view.zoom;
                            dc.slab = view.slab; dc.shade = view.shade; dc.hasDye = view.hasDye; dc.theme = ui.themeMode;
                            dc.slabLo = view.slabLo; dc.slabHi = view.slabHi; dc.opacity = view.opacity;
                            dc.sdfVersion = water3D.solidSdfVersion();
                            dc.inkVersion = water3DRenderer.dyeViewInkVersion();
                        }
                        ui.water3DDyeVolumeDrawn = dc.viewValid;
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

    // Water 3D step in time slices: when it applies, and the hand-over points.
    static const bool slicesAllowed = [] { const char* v = std::getenv("VIZIOR_SIM_SLICES"); return v == nullptr || v[0] != '0'; }();
    auto water3DSliced = [&]() {
        // the volume view on the graphics card, playing; not during a bake or a UI test, and not with the views
        // that read the solver's host copies every frame (the slice view, the particle overlays)
        return slicesAllowed && ui.water3DSmoothDisplay && ui.playing && activeWorkspace == UI::kWorkspaceWater3D &&
               water3D.isCudaEnabled() && !offlineBake.running && !UI::UiTestActive() &&
               std::clamp(ui.water3DViewMode, 0, 2) != 1 && std::clamp(ui.water3DDisplayMode, 0, 2) == 0;
    };
    auto completeWater3DStep = [&]() {   // the bookkeeping of a step the coroutine finished
        // what the step cost: its wall time without the time it spent suspended while frames were drawn (the read-outs
        // "ms/step"; the per-stage times of [stats] still include those gaps: VIZIOR_SIM_SLICES=0 for stage timings)
        water3D.lastStats.lastStepMs = std::max(0.0f, water3D.lastStats.lastStepMs - (float)(1000.0 * stepCo.parked));
        lastWater3DStepMs = water3D.stats().lastStepMs;
        ui.simTime += (double)stepCoDt;   // status bar only
        realTimeSim += (double)stepCoDt;
        ++water3DSimVersion;
        water3DDisplayStale = true;
    };
    auto finishWater3DStep = [&]() {   // before anything changes the solver or asks it for fields
        if (!stepCo.inFlight) return;
        stepCo.finish();
        completeWater3DStep();
        ui.water3DStepInFlight = false;
    };
    UI::SetSimIdleHook([&]() { finishWater3DStep(); });
    // Frame period the slices aim at: 60 frames a second, or the display's own rate when vertical sync makes that
    // the choice (every second refresh at 120 / 144 Hz).
    const double slicePeriodVsync = [&]() {
        int hz = 60;
        if (GLFWmonitor* mon = glfwGetPrimaryMonitor()) {
            if (const GLFWvidmode* mode = glfwGetVideoMode(mon)) { if (mode->refreshRate > 0) hz = mode->refreshRate; }
        }
        const int every = std::max(1, (int)std::floor((double)hz / 60.0 + 0.05));
        return (double)every / (double)hz;
    }();
    bool slicedLastFrame = false;
    double lastSwapWait = 0.0;   // how long the last buffer swap waited, seconds

    while (!glfwWindowShouldClose(win))
    {
        glfwPollEvents();
        double frameT[6] = {glfwGetTime(), 0.0, 0.0, 0.0, 0.0, 0.0};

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
                finishWater3DStep();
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

        // The Inspector's settings into the solver: parameters, backend, nozzle / ink / dye.  Only between steps
        // (a suspended step keeps the settings it started with; they are applied before the next one).
        auto syncWater3DSettings = [&]() {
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
            assignFloatW(p3.gravity, Water3DSetup::sceneGravity(ui));   // 0 in the channel (folded into the pressure)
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

            // Solver settings by name (Settings::water3DParamOverrides) have the last word in the live view too (2026-12-04,
            // patch review F4: this sync replaced an override of a setting the Inspector owns, such as the viscosity or the
            // surface tension, on the first frame, while a bake and Water3DRun kept it).
            if (ui.water3DParamOverrides[0] != '\0') {
                MACWater3D::Params withOverrides = p3;
                if (Water3DSetup::applyParamOverrides(withOverrides, ui.water3DParamOverrides, nullptr)) {
                    p3 = withOverrides;
                    p3Changed = !water3d_params::sameValues(p3, water3D.params);
                }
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
        };
        if (!stepCo.inFlight) syncWater3DSettings();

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
            static int statsLastStep = 0;
            static double statsLastTime = 0.0;
            if (logStats && activeWorkspace == UI::kWorkspaceWater3D && (now - lastLogTime) >= 1.0) {
                lastLogTime = now;
                const MACWater3D::Stats& st = water3D.stats();
                std::fprintf(stdout,
                             "[stats] fps=%.1f grid=%dx%dx%d backend=\"%s\" particles=%d liquid=%d step_ms=%.2f "
                             "pressure_ms=%.2f iters=%d residual=%.3g post_div=%.3g dens_err=%.3f dens_mean=%.3f left=%d max_speed=%.3f rms_speed=%.4f rms_grid=%.4f dt=%.4f playing=%d "
                             "p2g=%.2f visc=%.2f extrap=%.2f advect=%.2f reseed=%.2f raster=%.2f gpu_mem=%.0f%% "
                             "reseeded=%d thinned=%d render_ms=%.2f render_scale=%.2f drops=%d/%d drops_ms=%.2f "
                             "box_m=%.4g dx_mm=%.4g dt_set_by=\"%s\" liquid_l=%.5g liquid_kg=%.5g emitter_l=%.6g/%.6g t=%.4f realtime=%.3f "
                             "ink_on=%d ink_ports=%d ink_shown=%d ink_found=%d ink_sync_ms=%.2f ink_draw_ms=%.2f ink_in=%.0f/%.0f ink_out=%.0f/%.0f "
                             "dye_on=%d dye_factor=%d dye_ports=%d dye_ms=%.3f dye_fetch_ms=%.2f dye_in_ml=%.3f/%.3f/%.3f dye_out_ml=%.3f/%.3f/%.3f "
                             "dye_scheme=%s dye_tracers=%lld dye_mb=%.0f dye_pulsed=%d dye_colours=%d",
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
                             water3D.simulatedTime(), (double)ui.simRealTimeRatio,
                             ui.water3DInkOn ? 1 : 0, (int)water3D.inkPorts.size(), ui.water3DInkShown, ui.water3DInkFound,
                             (double)ui.water3DInkSyncMs, (double)ui.water3DInkDrawMs, water3D.inkEmitted[0], water3D.inkEmitted[1], water3D.inkLeft[0], water3D.inkLeft[1],
                             water3D.dyeEnabled ? 1 : 0, water3D.dyeFactorClamped(), (int)water3D.dyePorts.size(), (double)water3D.dyeLastStepMs, (double)ui.water3DDyeFetchMs,
                             1.0e6 * water3D.dyeEmitted[0], 1.0e6 * water3D.dyeEmitted[1], 1.0e6 * water3D.dyeEmitted[2],
                             1.0e6 * water3D.dyeLeft[0], 1.0e6 * water3D.dyeLeft[1], 1.0e6 * water3D.dyeLeft[2],
                             water3D.dyeTracersOn() ? "tracers" : "grid", water3D.dyeTracersOn() ? water3D.dyeTracersAlive() : 0LL,
                             water3D.dyeEnabled ? water3D.dyeMegabytes() : 0.0, ui.water3DDyePulsed ? 1 : 0, ui.water3DDyeColours >= 3 ? 3 : 2);
                // frame pacing of the last full second (FramePacing above)
                std::fprintf(stdout, " frames=%d frame_ms=%.2f frame_p99=%.2f frame_max=%.2f over18=%d over33=%d sim_ms=%.2f ui_ms=%.2f tex_ms=%.2f draw_ms=%.2f swap_ms=%.2f"
                                     " sliced=%d steps_s=%.1f pull_ms=%.2f water_gpu_ms=%.2f dye_gpu_ms=%.2f view_px=%dx%d\n",
                             framePacing.frames, (double)framePacing.mean, (double)framePacing.p99, (double)framePacing.worst, framePacing.over17, framePacing.over33,
                             (double)framePacing.part[0], (double)framePacing.part[1], (double)framePacing.part[2], (double)framePacing.part[3], (double)framePacing.part[4],
                             slicedLastFrame ? 1 : 0, (double)(water3D.stepCounter - statsLastStep) / std::max(1.0e-3, now - statsLastTime), 1000.0 * displayPullEma,
                             (double)water3DRenderer.lastWaterGpuMs(), (double)water3DRenderer.lastDyeGpuMs(), water3DRenderer.width(), water3DRenderer.height());
                statsLastStep = water3D.stepCounter;
                statsLastTime = now;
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

            const bool sliced = water3DSliced();
            slicedLastFrame = sliced;
            if (!sliced) finishWater3DStep();
            if (sliced) {
                // The step in slices (StepCoroutine): it runs until this frame's slice is over, the frame is drawn,
                // and it goes on in the next frame.  A finished step's state goes into the view's textures at once
                // (the solver is idle then), and the next step starts in the same slice.
                const double period = vsyncOn ? slicePeriodVsync : 1.0 / (double)std::clamp(ui.fpsCap <= 0 ? 60 : std::min(ui.fpsCap, 60), 10, 60);
                // With vertical sync a frame that is ready after the display's refresh waits for the next one (a doubled
                // frame), so the slice ends 2.5 ms early: a slice ran 1.3 to 2.2 ms long in 0.5 % of the frames measured
                // without sync (2026-11-28; the step hands its turn back at its next wait for the card, not at once).
                double sliceEnd = frameT[0] + std::max(0.001, period - frameRestEma - (vsyncOn ? 0.0025 : 0.0003));
                // a window the desktop does not show (hidden, locked screen) gets a frame a second or so with vertical
                // sync: the simulation then takes long slices (most of the wait, at most 0.8 s) instead of one frame's worth
                if (vsyncOn && lastSwapWait > 0.05) sliceEnd = frameT[0] + std::min(0.8, 0.8 * lastSwapWait);
                int steps = 0;
                for (;;) {
                    if (stepCo.inFlight) {
                        if (!stepCo.resume(sliceEnd)) break;   // its slice is over
                        completeWater3DStep();
                        ++steps;
                    }
                    const bool more = accumulator > 0.0 && steps < maxStepsPerFrame;
                    if (water3DDisplayStale) {
                        // this state is drawn unless another whole step fits the slice (then that one's is)
                        const MACWater3D::Stats& st = water3D.stats();
                        const double stepEst = 0.001 * (double)(st.timings.particleToGridMs + st.timings.diffuseVelocityMs + st.timings.projectMs +
                                                                st.timings.extrapolateMs + st.timings.advectParticlesMs + st.timings.reseedMs +
                                                                st.timings.rasterizeMs + water3D.dyeLastStepMs);
                        const double tNow = glfwGetTime();
                        // A state that found no room is drawn first thing in the next slice, and one owed for more than
                        // three frame periods is drawn at once (2026-11-30).  Before, the next slice started another step
                        // whenever one fitted: with short steps (the rig filling from empty, 3 ms a step) the view kept its
                        // first picture for 14 simulated seconds, because the first pull (21 ms, the textures' allocation)
                        // had set the cost estimate above a whole slice.
                        const bool overdue = tNow - displayPullTime > 3.0 * period;
                        if (displayPullOwed || overdue || !more || tNow + stepEst > sliceEnd) {
                            if (!displayPullOwed && !overdue && tNow + displayPullEma > sliceEnd && tNow > frameT[0] + 0.0005) {
                                displayPullOwed = true;
                                break;   // no room left: first thing next frame
                            }
                            ui.water3DStepInFlight = false;
                            UI::PullWater3DOverlays(water3D, water3DRenderer, ui);   // the ink points
                            refreshLiveViewportTextures(tNow, true);
                            water3DDisplayStale = false;
                            displayPullOwed = false;
                            displayPullTime = tNow;
                            // what it cost: taken at once when it rises (a long one must not run past the slice again), let down slowly
                            const double pullCost = glfwGetTime() - tNow;
                            displayPullEma = (pullCost > displayPullEma) ? pullCost : displayPullEma + 0.05 * (pullCost - displayPullEma);
                        }
                    }
                    if (!more || glfwGetTime() >= sliceEnd) break;
                    syncWater3DSettings();
                    // the step rule of the bake and of Water3DRun (2026-12-03, bug scan P2-V1: the live loop kept its own copy,
                    // which ignored Params::stepSpeedWaterFaces and the capillary limit)
                    MACWater3D::StepLimit binding = MACWater3D::StepLimit::Cap;
                    const float dt = Water3DSetup::ruleStep(water3D, ui, binding);
                    lastWater3DStepLimit = binding;
                    accumulator -= dt;
                    stepCoDt = dt;
                    stepCo.begin([&water3D, &ui, &stepCo, &stepWater3D, dt]() {
                        water3D.setWaitHook(&StepCoroutine::hook, &stepCo);
                        stepWater3D(water3D, ui, dt);
                        water3D.setWaitHook(nullptr, nullptr);
                    });
                }
                // Slower than real time: the time still owed is dropped (the slow motion the read-out states).  A
                // negative balance (a step that reaches past this frame) is kept, as below.
                if (stepCo.inFlight && accumulator > 0.0) accumulator = 0.0;
            } else {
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
                    // CFL is a hard cap
                    float dt = std::min(ui.dtMax, dtCFL);
                    if (ui.dtMin <= dtCFL) {
                        dt = std::max(dt, ui.dtMin);
                    }
                    if (activeWorkspace == UI::kWorkspaceWater3D) {   // the shared step rule (2026-12-03, as the sliced loop above)
                        MACWater3D::StepLimit binding = MACWater3D::StepLimit::Cap;
                        dt = Water3DSetup::ruleStep(water3D, ui, binding);
                        lastWater3DStepLimit = binding;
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
            }

            // Simulated seconds per wall second (status bar, [stats] realtime=): the
            // dropped remainder above is the slow motion this number states.
            realTimeWall += frameWall;
            if (realTimeWall >= 0.5) {
                ui.simRealTimeRatio = (float)(realTimeSim / realTimeWall);
                realTimeWall = 0.0;
                realTimeSim = 0.0;
            }
        } else {
            finishWater3DStep();   // paused: the step in flight is finished, then the solver rests
            slicedLastFrame = false;
            ui.simRealTimeRatio = -1.0f;
            realTimeWall = 0.0;
            realTimeSim = 0.0;
        }

        } else {
            processOfflineBakeChunk();
        }

        frameT[1] = glfwGetTime();   // the simulation's part of the frame ends here
        ui.water3DStepInFlight = stepCo.inFlight;   // the panels draw from what they have while a step is suspended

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
        // Ink switches for headless checks (2026-11-27): VIZIOR_WATER3D_INK_OFF_AT=S turns the Ink switch off, and
        // VIZIOR_WATER3D_INK_CLEAR_AT=S presses "Clear ink", once each when the solver's clock reaches S seconds.
        if (activeWorkspace == UI::kWorkspaceWater3D) {
            static const double inkOffAt = [] { const char* v = std::getenv("VIZIOR_WATER3D_INK_OFF_AT"); return v ? std::atof(v) : -1.0; }();
            static const double inkClearAt = [] { const char* v = std::getenv("VIZIOR_WATER3D_INK_CLEAR_AT"); return v ? std::atof(v) : -1.0; }();
            static bool inkOffDone = false, inkClearDone = false;
            if (!inkOffDone && inkOffAt >= 0.0 && water3D.simulatedTime() >= inkOffAt) {
                inkOffDone = true;
                ui.water3DInkOn = false;
                std::fprintf(stdout, "[ink] switched off at t=%.4f\n", water3D.simulatedTime());
                std::fflush(stdout);
            }
            if (!inkClearDone && inkClearAt >= 0.0 && water3D.simulatedTime() >= inkClearAt) {
                inkClearDone = true;
                actions.clearWater3DInkRequested = true;
                std::fprintf(stdout, "[ink] clear requested at t=%.4f\n", water3D.simulatedTime());
                std::fflush(stdout);
            }
            // The rig's live controls for headless checks (2026-11-29): VIZIOR_WATER3D_RIG_LPS_AT=T:Q[,T:Q...] sets the inflow
            // (L/s), VIZIOR_WATER3D_RIG_DYE_AT=T:MASK[,T:MASK...] the holes' dye buttons and VIZIOR_WATER3D_DYE_AT=T:on|off[,...]
            // the Dye switch, each once when the solver's clock reaches T, as a click on the Sources tab would.
            if (ui.water3DSceneRunning == UI::kWater3DSceneRig) {
                struct RigAt { double t; float q; std::string mask; bool done; };
                static std::vector<RigAt> rigAt = [] {
                    std::vector<RigAt> v;
                    auto parse = [&](const char* env, bool lps) {
                        const char* e = std::getenv(env);
                        if (e == nullptr) return;
                        std::string all(e);
                        std::size_t a = 0;
                        while (a < all.size()) {
                            std::size_t b = all.find(',', a);
                            if (b == std::string::npos) b = all.size();
                            const std::string item = all.substr(a, b - a);
                            const std::size_t c = item.find(':');
                            if (c != std::string::npos) {
                                RigAt r{std::atof(item.substr(0, c).c_str()), lps ? (float)std::atof(item.substr(c + 1).c_str()) : -1.0f,
                                        lps ? std::string() : item.substr(c + 1), false};
                                v.push_back(r);
                            }
                            a = b + 1;
                        }
                    };
                    parse("VIZIOR_WATER3D_RIG_LPS_AT", true);
                    parse("VIZIOR_WATER3D_RIG_DYE_AT", false);
                    parse("VIZIOR_WATER3D_DYE_AT", false);   // T:1 / T:0 = the Dye switch on / off (mask "1" / "0", told apart below)
                    return v;
                }();
                for (RigAt& r : rigAt) {
                    if (r.done || water3D.simulatedTime() < r.t) continue;
                    r.done = true;
                    if (r.q >= 0.0f) ui.water3DRigLps = r.q;
                    else if (r.mask == "on" || r.mask == "off") ui.water3DDyeOn = (r.mask == "on");
                    else for (int q = 0; q < 8; ++q) ui.water3DRigDyeHole[q] = q < (int)r.mask.size() && r.mask[(std::size_t)q] == '1';
                    std::fprintf(stdout, "[rig] t=%.4f %s %s\n", water3D.simulatedTime(), r.q >= 0.0f ? "inflow (L/s)" : "dye holes", r.q >= 0.0f ? std::to_string(r.q).c_str() : r.mask.c_str());
                    std::fflush(stdout);
                }
            }
            // Inspector > Sources > Ink > "Clear ink": every particle's ink to 0, the flow untouched.
            if (actions.clearWater3DInkRequested) {
                finishWater3DStep();
                actions.clearWater3DInkRequested = false;
                Water3DSetup::clearInk(water3D);
                ++water3DSimVersion;
            }
            // Inspector > Sources > Dye > "Clear dye": the dye field to 0, the flow untouched.
            if (actions.clearWater3DDyeRequested) {
                finishWater3DStep();
                actions.clearWater3DDyeRequested = false;
                water3D.clearDye();
                ++water3DSimVersion;
            }
        }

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

        // handle actions (a suspended Water 3D step is finished first: they change the solver)
        if (actions.resetRequested || actions.resetWater3DRequested || actions.applyWater3DGridRequested || actions.resetSmoke3DRequested ||
            actions.applySmoke3DGridRequested || actions.applyGrid2DRequested || actions.startOfflineBakeRequested || actions.dropWaterTextRequested) {
            finishWater3DStep();
        }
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

        frameT[2] = glfwGetTime();   // the UI is built
        if (!offlineBake.running) {
            // a finished step whose state found no room in its slice is drawn first thing in the next frame's slice
            const bool simIdle = !stepCo.inFlight && !(slicedLastFrame && water3DDisplayStale);
            refreshLiveViewportTextures(glfwGetTime(), simIdle);
            if (simIdle) { water3DDisplayStale = false; displayPullOwed = false; }
        }
        frameT[3] = glfwGetTime();   // the view textures are refreshed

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

        frameT[4] = glfwGetTime();   // drawn
        glfwSwapBuffers(win);
        frameT[5] = glfwGetTime();
        lastSwapWait = frameT[5] - frameT[4];
        framePacing.add(frameT);
        // what the frame needed after the simulation's part (with vertical sync the swap's wait is not part of it)
        {
            const double rest = (vsyncOn ? frameT[4] : frameT[5]) - frameT[1];
            frameRestEma += ((rest > frameRestEma) ? 0.5 : 0.1) * (rest - frameRestEma);
            frameRestEma = std::clamp(frameRestEma, 0.0003, 0.012);
        }

        // Frame rate cap (ui.fpsCap, default 144): wait out the rest of the frame's time slot.  Drawing only;
        // the simulation is paced by the wall clock (accumulator above), so the cap does not slow it.
        // While the Water 3D step runs in slices without vertical sync the slot is the slices' period (60 a second).
        const bool slicePaced = slicedLastFrame && !vsyncOn;
        if (ui.fpsCap > 0 || slicePaced) {
            static double frameSlotEnd = 0.0;
            double period = (ui.fpsCap > 0) ? 1.0 / (double)std::clamp(ui.fpsCap, 10, 1000) : 0.0;
            if (slicePaced) period = std::max(period, 1.0 / 60.0);
            double t = glfwGetTime();
            // The next slot ends one period after the last; a frame that ran past it starts a new slot here and does
            // not wait (until 2026-11-28 it waited a whole period more: 7 ms of every long frame at the default cap).
            frameSlotEnd += period;
            if (frameSlotEnd < t || frameSlotEnd > t + period) frameSlotEnd = t;
            while ((t = glfwGetTime()) < frameSlotEnd) {
                const double left = frameSlotEnd - t;
                if (left > 0.0015) std::this_thread::sleep_for(std::chrono::microseconds((long long)((left - 0.001) * 1.0e6)));
                else std::this_thread::yield();
            }
        }
    }

    // shutdown
    finishWater3DStep();
    stepCo.shutdown();
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();

    glfwDestroyWindow(win);
    glfwTerminate();
    return 0;
}
