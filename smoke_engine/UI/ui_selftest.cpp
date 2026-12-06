// UI test code, off by default.  No interactive clicking is possible on a machine without a screen, so the
// viewer can walk through its own panels and drive its own settings:
//
//   VIZIOR_UI_TOUR=DIR      opens every workspace, every Inspector tab (page by page), the Bake, Settings, Help
//                           and Telemetry panels and the menus, saves one frame of each as DIR/NN_name.ppm,
//                           writes DIR/controls.txt (every control that was drawn: where, label, type, the
//                           setting it is bound to as an offset into UI::Settings, whether it has a tooltip)
//                           and closes the viewer.
//   VIZIOR_UI_SELFTEST=1    sets each setting the way its control would (two values across its range), lets the
//                           normal apply path of the main loop run, checks that the solver received the value,
//                           prints one "[ui-selftest] PASS|FAIL" line per check and a summary, closes the viewer.
//
//   VIZIOR_UI_READOUT_TEST=DIR   read-outs must not reflow.  Part 1: every panel and tab of the tour is drawn
//                           with each live number replaced by its smallest and then by its largest plausible
//                           value (LiveNum / LiveInt in the panels); the content height of every area must be
//                           the same.  Part 2: a tap pours for 30 simulated seconds while the Sources, Scene,
//                           Fluid and Advanced tabs are shown in turn; the content height must not change.
//                           Prints "[ui-readout] PASS|FAIL" lines, saves frames in DIR, closes the viewer.
//                           Run it at two window sizes (VIZIOR_WINDOW_SIZE) for a wide and a narrow panel;
//                           VIZIOR_UI_READOUT_BREAK=1 makes the read-outs wrap again (must give FAIL lines).
// All of them leave the solvers untouched: they only write UI::Settings and UI::Actions, like the controls do.

#include "ui_internal.h"
#include "src/water3d_setup.h"   // plan step 62: the plates' dye ports (rigPlateDyePorts)

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

namespace UI {

namespace {

enum Mode { kOff, kTour, kSelfTest, kReadout };

// ---------------------------------------------------------------- tour
struct TourStep {
    std::string name;
    std::function<void(Frame&)> setup;   // settings for this picture (run once)
    int inspectorTab = -1;
    int telemetryTab = -1;
    const char* scrollArea = nullptr;    // paged capture of this scrolling area
    const char* menu = nullptr;
    const char* focus = nullptr;         // window to bring to the front
    int settle = 12;                     // frames before the picture is taken
};

// ---------------------------------------------------------------- self-test
struct Check {
    std::string name;
    std::function<void(Frame&, int)> set;                       // value index 0 or 1
    std::function<bool(Frame&, int, std::string&)> verify;      // fills a "got / expected" text
    int wait = 3;
    int values = 2;
    bool restore = false;                                       // put the settings back afterwards
};

struct State {
    Mode mode = kOff;
    bool started = false;
    std::string dir;
    const Settings* uiBase = nullptr;

    std::vector<TourStep> steps;
    std::size_t step = 0;
    int frame = 0;
    int page = 0;
    int shot = 0;
    const char* menu = nullptr;

    std::vector<Check> checks;
    std::size_t check = 0;
    int value = 0;
    int passed = 0;
    int failed = 0;
    Settings saved;
    bool done = false;

    // read-out test
    float extentSmall[5] = {-1.0f, -1.0f, -1.0f, -1.0f, -1.0f};
    int runTab = -1;            // part 2: index into the tab list, -1 = part 1
    double runStartTime = 0.0;
    float runMin[3] = {0.0f, 0.0f, 0.0f};
    float runMax[3] = {0.0f, 0.0f, 0.0f};
    int runFrames = 0;
    bool holdNozzleEdit = false;

    // nozzle drive (part 3 of the read-out test)
    int nozzlePhase = 0;
    double nozzleStart = 0.0;
    double nozzlePrevLitres = -1.0;
    double nozzleStartLitres = 0.0;
    double nozzleWorstDrop = 0.0;
    float nozzleMaxSpeed = 0.0f;
    int nozzleStepIndex = -1;
};
State g;

std::string Num(double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.9g", v);
    return buf;
}

// ---- tour set-ups ------------------------------------------------------------------------------------------
void Restart(Frame& f) { f.actions.resetRequested = true; }

void SetupWater3DPour(Frame& f) {
    Settings& ui = f.ui;
    ui.activeWorkspace = kWorkspaceWater3D;
    ui.water3DTwoPhase = false;
    ui.water3DTankMode = false;
    ui.water3DNX = 64; ui.water3DNY = 64; ui.water3DNZ = 48;
    ui.water3DBoxSize = 1.0f;
    ui.water3DScene = 2;
    ui.water3DEmitterOn = true;
    ui.water3DEmitterAuto = false;   // explicit size and flow
    ui.water3DEmitterAir = false;
    ui.water3DEmitterShape = 0;
    ui.water3DEmitterDiameterMM = 80.0f;
    ui.water3DEmitterUseFlowRate = true;
    ui.water3DEmitterFlowLps = 5.0f;
    ui.water3DEmitterDirection = 0;
    ui.water3DEmitterPos[0] = ui.water3DEmitterPos[1] = ui.water3DEmitterPos[2] = -1.0f;   // top centre of this tank
    ui.water3DViewMode = 2;
    ui.water3DDisplayMode = 0;
    ui.water3DUseAPIC = true;
    Restart(f);
}

void SetupWater3DTwoPhase(Frame& f) {
    Settings& ui = f.ui;
    ui.activeWorkspace = kWorkspaceWater3D;
    ui.water3DTwoPhase = true;
    ui.water3DTankMode = true;
    ui.water3DTankWidth = 0.10f; ui.water3DTankHeight = 0.10f; ui.water3DTankDepth = 0.10f;
    ui.water3DCellSizeMM = 2.5f;
    ui.water3DScene = 3;
    ui.water3DEmitterOn = true;
    ui.water3DEmitterAuto = false;   // explicit size and flow
    ui.water3DEmitterAir = true;
    ui.water3DEmitterShape = 1;
    ui.water3DEmitterWidthMM = 20.0f;
    ui.water3DEmitterHeightMM = 10.0f;
    ui.water3DEmitterUseFlowRate = false;
    ui.water3DEmitterSpeed = 0.2f;
    ui.water3DEmitterDirection = 6;
    ui.water3DEmitterDir[0] = 0.2f; ui.water3DEmitterDir[1] = 1.0f; ui.water3DEmitterDir[2] = 0.0f;
    ui.water3DEmitterPos[0] = ui.water3DEmitterPos[1] = ui.water3DEmitterPos[2] = -1.0f;
    ui.water3DBrushAir = true;
    ui.water3DUseAPIC = false;
    ui.water3DViewMode = 1;
    ui.water3DDebugField = 1;
    ui.water3DSliceIndex = 22;
    ui.water3DDisplayMode = 2;
    ui.water3DPocketVolume = true;
    Restart(f);
}

void SetupWater3DDefault(Frame& f) {
    const Settings d;
    Settings& ui = f.ui;
    ui.water3DTwoPhase = false;
    ui.water3DTankMode = false;
    ui.water3DNX = d.water3DNX; ui.water3DNY = d.water3DNY; ui.water3DNZ = d.water3DNZ;
    ui.water3DBoxSize = 1.0f;
    ui.water3DScene = 2;
    ui.water3DEmitterOn = false;
    ui.water3DEmitterAuto = true;
    ui.water3DEmitterAir = false;
    ui.water3DBrushAir = false;
    ui.water3DUseAPIC = true;
    ui.water3DViewMode = 2;
    ui.water3DDisplayMode = 0;
    ui.activeWorkspace = kWorkspaceWater3D;
    Restart(f);
}

void AddTabs(const char* prefix, std::function<void(Frame&)> setup, int tabCount = kTabCount) {
    static const char* const names[kTabCount] = { "scene", "fluid", "sources", "view", "advanced" };
    for (int t = 0; t < tabCount; ++t) {
        TourStep s;
        s.name = std::string(prefix) + "_" + names[t];
        if (t == 0) s.setup = setup;
        s.inspectorTab = t;
        s.scrollArea = "inspector";
        s.focus = kWinInspector;
        s.settle = (t == 0) ? 40 : 12;
        g.steps.push_back(s);
    }
}

void AddStep(const char* name, std::function<void(Frame&)> setup, const char* focus, const char* scrollArea,
             int telemetryTab = -1, const char* menu = nullptr, int settle = 14) {
    TourStep s;
    s.name = name;
    s.setup = setup;
    s.focus = focus;
    s.scrollArea = scrollArea;
    s.telemetryTab = telemetryTab;
    s.menu = menu;
    s.settle = settle;
    g.steps.push_back(s);
}

void BuildTour() {
    auto workspace = [](int w) { return [w](Frame& f) { f.ui.activeWorkspace = w; }; };

    AddTabs("water3d_pour", SetupWater3DPour);
    AddStep("water3d_nozzle_default", [](Frame& f) { f.ui.water3DEmitterAuto = true; }, kWinInspector, "inspector");
    g.steps.back().inspectorTab = kTabSources;
    AddStep("water3d_nozzle_limits", [](Frame& f) { f.ui.water3DEmitterAuto = false; f.ui.water3DEmitterDiameterMM = 5.0f; f.ui.water3DEmitterFlowLps = 30.0f; },
            kWinInspector, "inspector");
    g.steps.back().inspectorTab = kTabSources;
    AddStep("water3d_nozzle_restore", [](Frame& f) { f.ui.water3DEmitterDiameterMM = 80.0f; f.ui.water3DEmitterFlowLps = 5.0f; }, nullptr, nullptr, -1, nullptr, 2);
    AddStep("water3d_hub", nullptr, kWinHub, nullptr);
    AddStep("water3d_telemetry_stats", nullptr, kWinTelemetry, "telemetry", 0);
    AddTabs("water3d_twophase", SetupWater3DTwoPhase);
    AddStep("water3d_twophase_hub", nullptr, kWinHub, nullptr);

    AddTabs("smoke3d", [](Frame& f) { f.ui.activeWorkspace = kWorkspaceSmoke3D; f.ui.smoke3DViewMode = 0; f.ui.smoke3DPressureSolverMode = 0; });
    AddStep("smoke3d_telemetry_stats", nullptr, kWinTelemetry, "telemetry", 0);
    AddStep("smoke3d_slice_view", [](Frame& f) { f.ui.smoke3DViewMode = 1; f.ui.smoke3DSliceIndex = 24; f.ui.useColorSmoke = true; }, kWinInspector, "inspector");
    g.steps.back().inspectorTab = kTabView;
    AddStep("smoke3d_rbgs_advanced", [](Frame& f) { f.ui.smoke3DPressureSolverMode = 1; }, kWinInspector, "inspector");
    g.steps.back().inspectorTab = kTabAdvanced;
    AddStep("smoke3d_restore", [](Frame& f) { f.ui.smoke3DViewMode = 0; f.ui.smoke3DPressureSolverMode = 0; f.ui.useColorSmoke = false; }, nullptr, nullptr, -1, nullptr, 2);

    AddTabs("smoke2d", [](Frame& f) { f.ui.activeWorkspace = kWorkspaceSmoke2D; f.ui.showVelOverlay = true; f.ui.showDivOverlay = true; });
    AddStep("smoke2d_telemetry_stats", nullptr, kWinTelemetry, "telemetry", 0);
    AddStep("smoke2d_telemetry_timeline", nullptr, kWinTelemetry, nullptr, 1);
    AddStep("smoke2d_telemetry_probe", nullptr, kWinTelemetry, nullptr, 2);
    AddStep("smoke2d_telemetry_notes", [](Frame& f) { f.ui.showVelOverlay = false; f.ui.showDivOverlay = false; }, kWinTelemetry, nullptr, 3);

    AddTabs("water2d", [](Frame& f) { f.ui.activeWorkspace = kWorkspaceWater2D; f.ui.showWaterParticles = true; f.actions.dropWaterTextRequested = true; }, 4);
    AddStep("water2d_telemetry_stats", [](Frame& f) { f.ui.showWaterParticles = false; }, kWinTelemetry, "telemetry", 0);

    AddTabs("coupled", workspace(kWorkspaceCoupled));
    AddStep("coupled_telemetry_stats", nullptr, kWinTelemetry, "telemetry", 0);

    // Bake, Settings, Help, menus: with the default Water 3D scene behind them.
    AddStep("bake_setup_water3d", [](Frame& f) {
                SetupWater3DDefault(f);
                f.ui.water3DEmitterOn = true;   // the tank's default nozzle
                g_showBakeWindow = true;
                f.ui.offlineBakeUseCurrentState = false;
                f.ui.offlineBakeAsSetUp = true;
                f.ui.offlineBakeWorkspaceAuto = true;   // the default: the bake follows the active workspace (Water 3D here)
            }, kWinBake, "bake", -1, nullptr, 40);
    AddStep("bake_hidden_water3d", [](Frame& f) { f.ui.offlineBakeAsSetUp = false; f.ui.water3DEmitterOn = false; }, kWinBake, "bake");
    AddStep("bake_live_water3d", [](Frame& f) { f.ui.offlineBakeUseCurrentState = true; }, kWinBake, "bake");
    AddStep("bake_hidden_smoke3d", [](Frame& f) { f.ui.offlineBakeUseCurrentState = false; f.ui.offlineBakeWorkspaceAuto = false; f.ui.offlineBakeWorkspace = kWorkspaceSmoke3D; }, kWinBake, "bake");
    AddStep("bake_hidden_coupled", [](Frame& f) { f.ui.offlineBakeWorkspace = kWorkspaceCoupled; }, kWinBake, "bake");
    AddStep("bake_hidden_smoke2d", [](Frame& f) { f.ui.offlineBakeWorkspace = kWorkspaceSmoke2D; }, kWinBake, "bake");
    AddStep("bake_hidden_water2d", [](Frame& f) { f.ui.offlineBakeWorkspace = kWorkspaceWater2D; }, kWinBake, "bake");
    AddStep("settings", [](Frame& f) { f.ui.offlineBakeWorkspaceAuto = true; f.ui.offlineBakeAsSetUp = true; g_showSettingsWindow = true; }, kWinSettings, "settings");
    AddStep("help", [](Frame&) { g_showHelpWindow = true; }, kWinHelp, "help");
    AddStep("menu_workspace", nullptr, nullptr, nullptr, -1, "workspace");
    AddStep("menu_view", nullptr, nullptr, nullptr, -1, "view");
    AddStep("menu_help", nullptr, nullptr, nullptr, -1, "help");
    AddStep("light_theme", [](Frame& f) { f.ui.themeMode = kThemeLight; }, kWinInspector, nullptr);
    g.steps.back().inspectorTab = kTabFluid;
    AddStep("dark_theme_again", [](Frame& f) { f.ui.themeMode = kThemeDark; }, kWinInspector, nullptr);
    g.steps.back().inspectorTab = kTabScene;
}

void WriteControls() {
    const std::string path = g.dir + "/controls.txt";
    FILE* fp = std::fopen(path.c_str(), "w");
    if (fp == nullptr) return;
    const char* base = reinterpret_cast<const char*>(g.uiBase);
    int withoutHelp = 0;
    for (const ControlRecord& r : ControlRecords()) {
        char binding[64] = "-";
        if (r.target != nullptr) {
            const char* p = reinterpret_cast<const char*>(r.target);
            if (base != nullptr && p >= base && p < base + sizeof(Settings)) std::snprintf(binding, sizeof(binding), "ui+%ld", (long)(p - base));
            else std::snprintf(binding, sizeof(binding), "ext");
        }
        if (!r.hasHelp) ++withoutHelp;
        std::fprintf(fp, "%s | %s | %s | %c | %s | %s\n", r.where.c_str(), r.group.c_str(), r.label.c_str(), r.type, binding,
                     r.hasHelp ? r.helpField.c_str() : "NO TOOLTIP");
    }
    std::fclose(fp);
    std::fprintf(stdout, "[ui-tour] %zu controls drawn, %d without a tooltip, %d frames saved in %s\n",
                 ControlRecords().size(), withoutHelp, g.shot, g.dir.c_str());
    std::fflush(stdout);
}

void TourFrame(Frame& f) {
    if (g.done) return;
    if (g.step >= g.steps.size()) {
        WriteControls();
        g.done = true;
        g.menu = nullptr;
        RequestQuit();
        return;
    }
    const TourStep& s = g.steps[g.step];
    if (g.frame == 0 && g.page == 0 && s.setup) s.setup(f);
    g.menu = s.menu;

    g_reveal.inspectorTab = s.inspectorTab;
    g_reveal.telemetryTab = s.telemetryTab;
    g_reveal.anchor = nullptr;
    g_reveal.openAll = true;
    g_reveal.scrollArea = s.scrollArea;
    g_reveal.scrollPage = (s.scrollArea != nullptr) ? g.page : -1;
    g_reveal.frames = 3;
    if (s.focus != nullptr && g.frame < 4) {
        if (std::strcmp(s.focus, kWinBake) == 0) g_focusBakeWindow = true;
        else if (std::strcmp(s.focus, kWinSettings) == 0) g_focusSettingsWindow = true;
        else g_focusWindowRequest = s.focus;
    }

    if (g.frame == s.settle) {
        char name[512];
        if (s.scrollArea != nullptr && g.page > 0) std::snprintf(name, sizeof(name), "%s/%02d_%s_p%d.ppm", g.dir.c_str(), g.shot, s.name.c_str(), g.page + 1);
        else std::snprintf(name, sizeof(name), "%s/%02d_%s.ppm", g.dir.c_str(), g.shot, s.name.c_str());
        if (s.settle > 2) {
            RequestScreenshot(name);
            ++g.shot;
        }
    }
    if (g.frame >= s.settle + 2) {
        // Another page of this scrolling area?  (What page p shows ends at p x page height + window height.)
        const bool more = s.scrollArea != nullptr && g.page < 7 && g_lastScrollPageH > 1.0f &&
                          g_lastScrollMaxY - (float)g.page * g_lastScrollPageH > 8.0f;
        if (more) {
            ++g.page;
            g.frame = 1;
            return;
        }
        ++g.step;
        g.page = 0;
        g.frame = 0;
        return;
    }
    ++g.frame;
}

// ---- self-test checks --------------------------------------------------------------------------------------
template <class T>
void Range(const char* name, T Settings::*field, T a, T b, std::function<double(Frame&)> get,
           std::function<double(double)> expect = nullptr) {
    Check c;
    c.name = name;
    c.set = [field, a, b](Frame& f, int i) { f.ui.*field = (i == 0) ? a : b; };
    c.verify = [a, b, get, expect](Frame& f, int i, std::string& text) {
        const double want0 = (double)((i == 0) ? a : b);
        const double want = expect ? expect(want0) : want0;
        const double got = get(f);
        text = "got " + Num(got) + ", expected " + Num(want);
        return std::fabs(got - want) <= 1.0e-6 * std::max(1.0, std::fabs(want));
    };
    c.restore = true;
    g.checks.push_back(c);
}

void Custom(const char* name, std::function<void(Frame&, int)> set, std::function<bool(Frame&, int, std::string&)> verify,
            int wait = 3, int values = 1) {
    Check c;
    c.name = name;
    c.set = set;
    c.verify = verify;
    c.wait = wait;
    c.values = values;
    g.checks.push_back(c);
}

#define W3(uiField, paramField, a, b) \
    Range<decltype(Settings::uiField)>("Water 3D ui." #uiField " -> Params::" #paramField, &Settings::uiField, a, b, \
                                        [](Frame& f) { return (double)f.water3D.params.paramField; })
#define S3(uiField, paramField, a, b) \
    Range<decltype(Settings::uiField)>("Smoke 3D ui." #uiField " -> Params::" #paramField, &Settings::uiField, a, b, \
                                        [](Frame& f) { return (double)f.smoke3D.params.paramField; })
#define GET(name, uiField, a, b, expr) \
    Range<decltype(Settings::uiField)>(name, &Settings::uiField, a, b, [](Frame& f) { return (double)(expr); })

void BuildChecks() {
    // Start state: Water 3D, pool, paused (the apply path of the main loop runs while paused).
    Custom("start: Water 3D workspace with the pool scene",
           [](Frame& f, int) { f.ui.playing = false; f.ui.activeWorkspace = kWorkspaceWater3D; f.ui.water3DScene = 2; f.actions.resetRequested = true; },
           [](Frame& f, int, std::string& t) {
               t = "grid " + Num(f.water3D.nx) + " x " + Num(f.water3D.ny) + " x " + Num(f.water3D.nz) + ", liquid particles " + Num(f.water3D.liquidParticleCountNow());
               return f.water3D.nx == f.ui.water3DNX && f.water3D.liquidParticleCountNow() > 0 && f.ui.water3DSceneRunning == 2;
           }, 6);
    g.saved = Settings();   // replaced by the live settings when the checks start

    // Negative control: VIZIOR_UI_SELFTEST=break adds one check that must FAIL (a setting compared with the
    // wrong solver field), to show that a broken binding is detected.
    if (const char* v = std::getenv("VIZIOR_UI_SELFTEST")) {
        if (std::strcmp(v, "break") == 0) W3(water3DViscosity, airDensity, 5.0e-4f, 2.0e-4f);
    }

    // Fluid
    W3(waterGravity, gravity, -20.0f, 20.0f);
    W3(water3DViscosity, viscosity, 0.0f, 1.0e-3f);
    W3(water3DAirDensity, airDensity, 0.1f, 200.0f);
    W3(water3DSurfaceTension, surfaceTension, 0.2f, 0.0f);
    W3(water3DPocketVolume, twoPhasePocketVolume, false, true);
    // Scene (live parts)
    W3(water3DOpenTop, openTop, true, false);
    W3(water3DParticlesPerCell, particlesPerCell, 1, 16);
    W3(water3DMaxParticles, maxParticles, 3000000, 5000000);
    // Advanced
    W3(water3DPressureMGVCycles, pressureMGVCycles, 2, 200);
    W3(water3DPressureMGCoarseIters, pressureMGCoarseIters, 8, 320);
    W3(water3DPressureMGOmega, pressureMGOmega, 0.1f, 1.95f);
    W3(water3DMGKeepSurface, pressureMGKeepSurface, false, true);
    W3(water3DFlexibleCG, pressureFlexibleCG, false, true);
    W3(water3DUseAPIC, useAPIC, false, true);
    W3(water3DFlipBlend, flipBlend, 0.0f, 1.0f);
    W3(water3DFlipBlendRefTime, flipBlendRefTime, 0.1f, 0.0f);
    W3(water3DDensityProjection, densityProjection, false, true);
    W3(water3DDensityRelaxTime, densityRelaxTime, 0.02f, 0.50f);
    W3(water3DViscWallOnFace, viscosityWallOnFace, false, true);
    W3(water3DViscConverge, viscosityConverge, false, true);
    W3(water3DRelaxIters, reseedRelaxIters, 0, 8);
    W3(water3DRelaxStrength, reseedRelaxStrength, 0.0f, 1.0f);
    W3(waterVelDamping, velDamping, 5.0f, 0.0f);
    W3(waterDissipation, waterDissipation, 0.980f, 1.000f);
    W3(water3DVolumeControl, twoPhaseVolumeControl, true, false);
    W3(water3DLiquidInterface, twoPhaseLiquidInterface, false, true);
    W3(water3DLiquidInterface, twoPhaseLiquidFaces, false, true);
    W3(water3DPhaseCoefficients, twoPhasePhaseCoefficients, false, true);
    W3(water3DRefillLiquid, twoPhaseRefillLiquid, true, false);
    W3(water3DAirMaxSpeed, twoPhaseAirMaxSpeed, 100.0f, 0.0f);
    W3(water3DPocketRelaxTime, twoPhasePocketRelaxTime, 0.002f, 0.2f);
    W3(water3DPocketMinCells, twoPhasePocketMinCells, 1.0f, 512.0f);
    // Hub
    Custom("Water 3D ui.water3DBackendMode CPU / CUDA -> setBackendPreference, and that backend runs",
           [](Frame& f, int i) { f.ui.water3DBackendMode = (i == 0) ? 1 : 2; },
           [](Frame& f, int i, std::string& t) {
               t = std::string("running on ") + (f.water3D.isCudaEnabled() ? "cuda" : "cpu");
               const MACWater3D::BackendPreference want = (i == 0) ? MACWater3D::BackendPreference::CPU : MACWater3D::BackendPreference::CUDA;
               if (f.water3D.backendPreferenceMode() != want) return false;
               return (i == 0) ? !f.water3D.isCudaEnabled() : (f.water3D.isCudaEnabled() || !f.water3D.isCudaAvailable());
           }, 4, 2);
    Custom("Water 3D backend back to Auto", [](Frame& f, int) { f.ui.water3DBackendMode = 0; },
           [](Frame& f, int, std::string& t) { t = Num((int)f.water3D.backendPreferenceMode()); return (int)f.water3D.backendPreferenceMode() == (int)MACWater3D::BackendPreference::Auto; });

    // Nozzle emitter -> MACWater3D::EmitterSpec of emitter 0
    Custom("Water 3D nozzle emitter on -> one emitter in the solver",
           [](Frame& f, int) {
               Settings& ui = f.ui;
               ui.water3DEmitterOn = true; ui.water3DEmitterAuto = false; ui.water3DEmitterFlowing = true; ui.water3DEmitterAir = false;
               ui.water3DEmitterShape = 0; ui.water3DEmitterProfile = 1; ui.water3DEmitterDiameterMM = 60.0f;
               ui.water3DEmitterUseFlowRate = true; ui.water3DEmitterFlowLps = 2.5f;
               ui.water3DEmitterPos[0] = 0.40f; ui.water3DEmitterPos[1] = 0.70f; ui.water3DEmitterPos[2] = 0.30f;
               ui.water3DEmitterDirection = 0; ui.water3DEmitterBC = true; ui.water3DEmitterPipeMM = 30.0f;
           },
           [](Frame& f, int, std::string& t) {
               if (f.water3D.emitterCount() != 1) { t = "emitters " + Num(f.water3D.emitterCount()); return false; }
               const MACWater3D::EmitterSpec& e = f.water3D.emitterSpec(0);
               t = "diameter " + Num(e.diameter) + " m, flow " + Num(e.flowRate) + " m^3/s, centre " + Num(e.center.x) + " " + Num(e.center.y) + " " + Num(e.center.z) +
                   ", dir y " + Num(e.direction.y) + ", pipe " + Num(e.pipeLength) + " m";
               return e.enabled && !e.air && (int)e.shape == 0 && (int)e.profile == 1 && std::fabs(e.diameter - 0.060f) < 1e-7f &&
                      std::fabs(e.flowRate - 0.0025f) < 1e-9f && e.meanSpeed == 0.0f && e.center.x == 0.40f && e.center.y == 0.70f &&
                      e.center.z == 0.30f && e.direction.y == -1.0f && e.inflowBoundary && std::fabs(e.pipeLength - 0.030f) < 1e-7f;
           }, 4);
    Custom("Water 3D nozzle: rectangle, mean speed, custom direction, tap closed, no inflow boundary",
           [](Frame& f, int) {
               Settings& ui = f.ui;
               ui.water3DEmitterShape = 1; ui.water3DEmitterProfile = 2; ui.water3DEmitterWidthMM = 60.0f; ui.water3DEmitterHeightMM = 40.0f;
               ui.water3DEmitterUseFlowRate = false; ui.water3DEmitterSpeed = 1.5f; ui.water3DEmitterFlowing = false;
               ui.water3DEmitterDirection = 6; ui.water3DEmitterDir[0] = 0.5f; ui.water3DEmitterDir[1] = -0.5f; ui.water3DEmitterDir[2] = 0.25f;
               ui.water3DEmitterBC = false; ui.water3DEmitterPipeMM = 0.0f;
           },
           [](Frame& f, int, std::string& t) {
               if (f.water3D.emitterCount() != 1) { t = "emitters " + Num(f.water3D.emitterCount()); return false; }
               const MACWater3D::EmitterSpec& e = f.water3D.emitterSpec(0);
               t = "width " + Num(e.width) + " x height " + Num(e.height) + " m, mean speed " + Num(e.meanSpeed) + " m/s, dir " + Num(e.direction.x) + " " +
                   Num(e.direction.y) + " " + Num(e.direction.z);
               return !e.enabled && (int)e.shape == 1 && (int)e.profile == 2 && std::fabs(e.width - 0.060f) < 1e-7f &&
                      std::fabs(e.height - 0.040f) < 1e-7f && e.flowRate == 0.0f && e.meanSpeed == 1.5f && e.direction.x == 0.5f &&
                      e.direction.y == -0.5f && e.direction.z == 0.25f && !e.inflowBoundary && e.pipeLength == 0.0f;
           }, 4);
    Custom("Water 3D nozzle directions Up, +x, -x, +z, -z",
           [](Frame& f, int i) { f.ui.water3DEmitterDirection = 1 + i; },
           [](Frame& f, int i, std::string& t) {
               static const float want[5][3] = {{0, 1, 0}, {1, 0, 0}, {-1, 0, 0}, {0, 0, 1}, {0, 0, -1}};
               if (f.water3D.emitterCount() != 1) return false;
               const MACWater3D::EmitterSpec& e = f.water3D.emitterSpec(0);
               t = "dir " + Num(e.direction.x) + " " + Num(e.direction.y) + " " + Num(e.direction.z);
               return e.direction.x == want[i][0] && e.direction.y == want[i][1] && e.direction.z == want[i][2];
           }, 3, 5);
    // Nozzle guards (GuardEmitter, panels.h) and release-to-apply
    Custom("Nozzle guard: diameter 5 mm at 2 L/s is applied as 2 cells, the flow is kept",
           [](Frame& f, int) {
               Settings& ui = f.ui;
               ui.water3DEmitterShape = 0; ui.water3DEmitterProfile = 0; ui.water3DEmitterFlowing = true; ui.water3DEmitterDirection = 0;
               ui.water3DEmitterBC = true; ui.water3DEmitterUseFlowRate = true; ui.water3DEmitterDiameterMM = 5.0f; ui.water3DEmitterFlowLps = 2.0f;
           },
           [](Frame& f, int, std::string& t) {
               if (f.water3D.emitterCount() != 1) return false;
               const MACWater3D::EmitterSpec& e = f.water3D.emitterSpec(0);
               const EmitterGuard gd = GuardEmitter(f.ui, f.water3D.dx);
               const float want = kEmitterMinCellsAcross * f.water3D.dx;
               t = "applied diameter " + Num(1000.0f * e.diameter) + " mm = " + Num(e.diameter / f.water3D.dx) + " cells (set: 5 mm = " +
                   Num(gd.wantedCellsAcross) + " cells), flow " + Num(1000.0f * e.flowRate) + " L/s, mean speed " + Num(gd.meanSpeed) +
                   " m/s instead of " + Num(gd.wantedMeanSpeed) + " m/s, notice " + (gd.sizeLimited ? "shown" : "MISSING");
               return std::fabs(e.diameter - want) < 1e-6f * want && std::fabs(e.flowRate - 0.002f) < 1e-9f && gd.sizeLimited && !gd.flowLimited &&
                      gd.meanSpeed < kEmitterMaxMeanSpeed && gd.wantedMeanSpeed > 100.0f;
           }, 4);
    Custom("Nozzle guard: 50 L/s through 40 mm is limited to 20 m/s x area",
           [](Frame& f, int) { f.ui.water3DEmitterDiameterMM = 40.0f; f.ui.water3DEmitterFlowLps = 50.0f; },
           [](Frame& f, int, std::string& t) {
               if (f.water3D.emitterCount() != 1) return false;
               const MACWater3D::EmitterSpec& e = f.water3D.emitterSpec(0);
               const EmitterGuard gd = GuardEmitter(f.ui, f.water3D.dx);
               const float want = kEmitterMaxMeanSpeed * 3.14159265f * 0.25f * 0.040f * 0.040f;
               t = "applied flow " + Num(1000.0f * e.flowRate) + " L/s (set: 50), mean speed " + Num(gd.meanSpeed) + " m/s instead of " +
                   Num(gd.wantedMeanSpeed) + " m/s, diameter " + Num(1000.0f * e.diameter) + " mm, notice " + (gd.flowLimited ? "shown" : "MISSING");
               return std::fabs(e.flowRate - want) < 1e-4f * want && std::fabs(e.diameter - 0.040f) < 1e-7f && gd.flowLimited && !gd.sizeLimited;
           }, 4);
    Custom("Nozzle guard: mean speed 35 m/s is applied as 20 m/s",
           [](Frame& f, int) { f.ui.water3DEmitterUseFlowRate = false; f.ui.water3DEmitterSpeed = 35.0f; },
           [](Frame& f, int, std::string& t) {
               if (f.water3D.emitterCount() != 1) return false;
               const MACWater3D::EmitterSpec& e = f.water3D.emitterSpec(0);
               t = "applied mean speed " + Num(e.meanSpeed) + " m/s";
               return e.meanSpeed == kEmitterMaxMeanSpeed && e.flowRate == 0.0f;
           }, 4);
    Custom("Nozzle guard: values inside the limits are passed on unchanged (60 mm, 2.5 L/s)",
           [](Frame& f, int) { f.ui.water3DEmitterUseFlowRate = true; f.ui.water3DEmitterSpeed = 1.0f; f.ui.water3DEmitterDiameterMM = 60.0f; f.ui.water3DEmitterFlowLps = 2.5f; },
           [](Frame& f, int, std::string& t) {
               if (f.water3D.emitterCount() != 1) return false;
               const MACWater3D::EmitterSpec& e = f.water3D.emitterSpec(0);
               const EmitterGuard gd = GuardEmitter(f.ui, f.water3D.dx);
               t = "diameter " + Num(1000.0f * e.diameter) + " mm, flow " + Num(1000.0f * e.flowRate) + " L/s";
               return e.diameter == 0.001f * 60.0f && e.flowRate == 0.001f * 2.5f && !gd.sizeLimited && !gd.flowLimited;
           }, 4);
    Custom("Nozzle geometry is applied on release: held slider -> solver keeps the old nozzle; released -> new one",
           [](Frame& f, int i) { g.holdNozzleEdit = (i == 0); f.ui.water3DEmitterDiameterMM = 100.0f; f.ui.water3DEmitterPos[0] = 0.55f; },
           [](Frame& f, int i, std::string& t) {
               if (f.water3D.emitterCount() != 1) return false;
               const MACWater3D::EmitterSpec& e = f.water3D.emitterSpec(0);
               t = std::string(i == 0 ? "held: " : "released: ") + "solver diameter " + Num(1000.0f * e.diameter) + " mm, x " + Num(e.center.x) + " m";
               if (i == 0) return e.diameter == 0.001f * 60.0f && e.center.x == 0.40f;
               return e.diameter == 0.001f * 100.0f && e.center.x == 0.55f;
           }, 5, 2);
    Custom("Water 3D nozzle emitter off -> no emitter in the solver",
           [](Frame& f, int) { f.ui.water3DEmitterOn = false; },
           [](Frame& f, int, std::string& t) { t = "emitters " + Num(f.water3D.emitterCount()); return f.water3D.emitterCount() == 0; }, 4);

    // Two-phase on and off (last of the live Water 3D settings: it fills the tank with air particles).
    Custom("Water 3D ui.water3DTwoPhase -> Params::twoPhase, air particles appear and go",
           [](Frame& f, int i) { f.ui.water3DTwoPhase = (i == 0); },
           [](Frame& f, int i, std::string& t) {
               t = std::string("twoPhase ") + (f.water3D.params.twoPhase ? "on" : "off") + ", max particles " + Num(f.water3D.params.maxParticles);
               return f.water3D.params.twoPhase == (i == 0);
           }, 6, 2);

    // Scene tab: applied on restart
    Custom("Water 3D grid 40 x 48 x 32 and box 0.5 m, Apply and restart",
           [](Frame& f, int) {
               f.ui.water3DTankMode = false; f.ui.water3DNX = 40; f.ui.water3DNY = 48; f.ui.water3DNZ = 32; f.ui.water3DBoxSize = 0.5f;
               f.ui.water3DScene = 1; f.actions.applyWater3DGridRequested = true;
           },
           [](Frame& f, int, std::string& t) {
               const MACWater3D& w = f.water3D;
               t = "grid " + Num(w.nx) + " x " + Num(w.ny) + " x " + Num(w.nz) + ", box " + Num(w.boxSize()) + " m, cell " + Num(1000.0f * w.dx) +
                   " mm, liquid particles " + Num(w.liquidParticleCountNow());
               return w.nx == 40 && w.ny == 48 && w.nz == 32 && std::fabs(w.boxSize() - 0.5f) < 1e-6f &&
                      std::fabs(w.dx - 0.5f / 48.0f) < 1e-8f && w.liquidParticleCountNow() > 0 && f.ui.water3DSceneRunning == 1;
           }, 6);
    Custom("Water 3D tank 0.12 x 0.08 x 0.06 m at 2 mm cells, Apply and restart",
           [](Frame& f, int) {
               f.ui.water3DTankMode = true; f.ui.water3DTankWidth = 0.12f; f.ui.water3DTankHeight = 0.08f; f.ui.water3DTankDepth = 0.06f;
               f.ui.water3DCellSizeMM = 2.0f; f.ui.water3DScene = 0; f.actions.applyWater3DGridRequested = true;
           },
           [](Frame& f, int, std::string& t) {
               const MACWater3D& w = f.water3D;
               const MACWater3D::Vec3 in = w.tankInterior();
               t = "grid " + Num(w.nx) + " x " + Num(w.ny) + " x " + Num(w.nz) + ", cell " + Num(1000.0f * w.dx) + " mm, tank " + Num(in.x) + " x " +
                   Num(in.y) + " x " + Num(in.z) + " m, liquid particles " + Num(w.liquidParticleCountNow());
               return std::fabs(w.dx - 0.002f) < 1e-9f && std::fabs(in.x - 0.12f) < 1e-5f && std::fabs(in.y - 0.08f) < 1e-5f &&
                      std::fabs(in.z - 0.06f) < 1e-5f && w.liquidParticleCountNow() == 0 && f.ui.water3DSceneRunning == 0;
           }, 6);
    Custom("Water 3D glass in the 0.12 x 0.08 x 0.06 m tank with the pool scene, Apply and restart (plan row 5)",
           [](Frame& f, int) { f.ui.water3DSolid = 1; f.ui.water3DScene = 2; f.actions.applyWater3DGridRequested = true; },
           [](Frame& f, int, std::string& t) {
               const MACWater3D& w = f.water3D;
               const MACWater3D::SolidReport r = w.solidCount() > 0 ? w.solidReport(0) : MACWater3D::SolidReport{};
               t = "solids " + Num(w.solidCount()) + ", status " + MACWater3D::solidStatusName(r.status) + ", wall " + Num(1000.0 * r.simWall) +
                   " mm as simulated, liquid particles " + Num(w.liquidParticleCountNow());
               return w.hasSdfSolids() && w.solidCount() == 1 && r.status == MACWater3D::SolidStatus::Thickened &&
                      std::fabs(r.simWall - 0.004) < 1e-6 && w.liquidParticleCountNow() > 0 && f.ui.water3DSolidRunning == 1;
           }, 6);
    // The channel scene and its ink (2026-11-27): paused, so the checks read the set-up, not the flow.
    Custom("Water 3D channel scene: tank, plates, inlet, outlet, gravity 0, four ink ports, Apply and restart",
           [](Frame& f, int) { f.ui.water3DScene = kWater3DSceneChannel; ApplyChannelTank(f.ui); f.ui.water3DInkOn = true;
                               for (int q = 0; q < 4; ++q) f.ui.water3DInkPortOn[q] = true; f.actions.applyWater3DGridRequested = true; },
           [](Frame& f, int, std::string& t) {
               const MACWater3D& w = f.water3D;
               const MACWater3D::Vec3 in = w.tankInterior();
               t = "tank " + Num(in.x) + " x " + Num(in.y) + " x " + Num(in.z) + " m, solids " + Num(w.solidCount()) + ", emitters " + Num(w.emitterCount()) +
                   ", outlet " + Num((int)w.params.outletPlusX) + ", full " + Num((int)w.params.liquidFillsBox) + ", gravity " + Num(w.params.gravity) +
                   ", ink ports " + Num((int)w.inkPorts.size()) + ", liquid particles " + Num(w.liquidParticleCountNow());
               return std::fabs(in.x - 0.5f) < 1e-5f && std::fabs(in.y - 0.1f) < 1e-5f && std::fabs(in.z - 0.1f) < 1e-5f && w.solidCount() == 3 &&
                      w.emitterCount() == 1 && w.params.outletPlusX && w.params.liquidFillsBox && w.params.gravity == 0.0f && w.inkEnabled &&
                      w.inkPorts.size() == 4 && w.liquidParticleCountNow() > 2500000 && f.ui.water3DSceneRunning == kWater3DSceneChannel;
           }, 6);
    Custom("Water 3D ink switch off: no port emits, the ink work stays on; on with the 40 mm port off: three ports",
           [](Frame& f, int i) { f.ui.water3DInkOn = (i == 1); f.ui.water3DInkPortOn[1] = (i == 0); },
           [](Frame& f, int i, std::string& t) {
               const MACWater3D& w = f.water3D;
               t = "ink " + std::string(f.ui.water3DInkOn ? "on" : "off") + ", ports " + Num((int)w.inkPorts.size()) + ", ink work " + Num((int)w.inkEnabled) +
                   ", emitters " + Num(w.emitterCount());
               return w.inkEnabled && w.emitterCount() == 1 && w.inkPorts.size() == (i == 0 ? 0u : 3u);
           }, 3, 2);
    Custom("Water 3D ink ports: streaks 4 mm wide at mid depth, sheets the whole depth and 8 mm tall, stripes 10 layers over the whole face",
           [](Frame& f, int i) { f.ui.water3DInkPortKind = i; f.ui.water3DInkPortOn[1] = true; f.ui.water3DInkStripeMM = 10.0f; },
           [](Frame& f, int i, std::string& t) {
               const MACWater3D& w = f.water3D;
               const MACWater3D::Vec3 in = w.tankInterior();
               const float zw = w.inkPorts.empty() ? 0.0f : w.inkPorts[0].hi[2] - w.inkPorts[0].lo[2];
               const float yh = w.inkPorts.empty() ? 0.0f : w.inkPorts[0].hi[1] - w.inkPorts[0].lo[1];
               t = "ports " + Num((int)w.inkPorts.size()) + ", first port " + Num(1000.0f * zw) + " mm deep x " + Num(1000.0f * yh) + " mm tall";
               if (i == 2) {   // stripes: 10 layers, full depth, from below the floor to above the top, colours alternating
                   const MACWater3D::Vec3 o = w.tankOrigin();
                   bool alt = true;
                   for (std::size_t q = 0; q < w.inkPorts.size(); ++q) alt = alt && w.inkPorts[q].colour == (int)(q % 2);
                   t += ", from " + Num(1000.0f * (w.inkPorts.empty() ? 0.0f : w.inkPorts.front().lo[1] - o.y)) + " to " +
                        Num(1000.0f * (w.inkPorts.empty() ? 0.0f : w.inkPorts.back().hi[1] - o.y)) + " mm";
                   return w.inkPorts.size() == 10 && std::fabs(zw - in.z) < 1e-5f && alt && w.inkPorts.front().lo[1] < o.y &&
                          w.inkPorts.back().hi[1] > o.y + in.y;
               }
               const float wantZ = (i == 0) ? 0.004f : in.z, wantY = (i == 0) ? 0.004f : 0.008f;
               return w.inkPorts.size() == 4 && std::fabs(zw - wantZ) < 1e-5f && std::fabs(yh - wantY) < 1e-5f;
           }, 3, 3);
    // The dye (2026-11-27): the Dye group's settings reach the solver (paused: the set-up, not the flow).
    Custom("Water 3D dye: on with stripes at factor 2 (10 ports, dye grid 2 x the water grid), off (not carried), on at factor 1, sheets (4 ports)",
           [](Frame& f, int i) {
               f.ui.water3DDyeOn = (i != 1); f.ui.water3DDyeFactor = (i == 2) ? 1 : 2; f.ui.water3DDyePortKind = (i == 3) ? 1 : 2; f.ui.water3DDyeStripeMM = 10.0f;
           },
           [](Frame& f, int i, std::string& t) {
               const MACWater3D& w = f.water3D;
               t = "dye " + std::string(w.dyeEnabled ? "on" : "off") + ", ports " + Num((int)w.dyePorts.size()) + ", dye grid " + Num(w.dyeNx()) + " x " +
                   Num(w.dyeNy()) + " x " + Num(w.dyeNz()) + ", water grid " + Num(w.nx) + " x " + Num(w.ny) + " x " + Num(w.nz);
               if (i == 1) return !w.dyeEnabled;
               const int fct = (i == 2) ? 1 : 2;
               const std::size_t ports = (i == 3) ? 4u : 10u;
               return w.dyeEnabled && w.dyePorts.size() == ports && w.dyeNx() == fct * w.nx && w.dyeNy() == fct * w.ny && w.dyeNz() == fct * w.nz;
           }, 3, 4);
    Custom("Water 3D dye scheme and pulses (2026-11-28): tracer particles, the grid field, tracers with pulses 0.4 s on / 0.6 s off on every port, steady again",
           [](Frame& f, int i) {
               f.ui.water3DDyeOn = true; f.ui.water3DDyePortKind = 2; f.ui.water3DDyeFactor = 2; f.ui.water3DDyeTracers = 2;
               f.ui.water3DDyeScheme = (i == 1) ? 0 : 1;
               f.ui.water3DDyePulsed = (i == 2); f.ui.water3DDyePulseOn = 0.4f; f.ui.water3DDyePulseOff = 0.6f;
           },
           [](Frame& f, int i, std::string& t) {
               const MACWater3D& w = f.water3D;
               bool pulsed = !w.dyePorts.empty(), steady = !w.dyePorts.empty();
               for (const MACWater3D::InkPort& p : w.dyePorts) {
                   if (!(std::fabs(p.on - 0.4f) < 1e-6f && std::fabs(p.off - 0.6f) < 1e-6f)) pulsed = false;
                   if (p.off > 0.0f) steady = false;
               }
               t = "scheme " + std::string(w.dyeTracersOn() ? "tracers" : "grid") + ", tracers per axis " + Num(w.dyeTracersPerAxis) + ", ports " +
                   Num((int)w.dyePorts.size()) + (pulsed ? ", pulsed 0.4 / 0.6 s" : steady ? ", steady" : ", mixed");
               if (i == 1) return w.dyeEnabled && !w.dyeTracersOn() && steady;
               if (i == 2) return w.dyeEnabled && w.dyeTracersOn() && pulsed;
               return w.dyeEnabled && w.dyeTracersOn() && w.dyeTracersPerAxis == 2 && steady;
           }, 3, 4);
    Custom("Water 3D dye colours (2026-11-28): 3 lines in 3 colours are red, green, white from the floor up (white on top); in 2 colours green, red, green; 4 lines in 3 colours end with white on top",
           [](Frame& f, int i) {
               f.ui.water3DDyeOn = true; f.ui.water3DDyePortKind = 1; f.ui.water3DDyeLines = (i == 2) ? 4 : 3; f.ui.water3DDyeColours = (i == 1) ? 2 : 3;
               f.ui.water3DDyePulsed = false; f.ui.water3DDyeScheme = 1;
           },
           [](Frame& f, int i, std::string& t) {
               const MACWater3D& w = f.water3D;
               static const int want[3][4] = { {0, 1, 2, -1}, {1, 0, 1, -1}, {0, 2, 1, 0} };   // channels from the floor up; index 2: 4 lines, from the top white, green, red, white
               static const int wantTop4[4] = {2, 0, 1, 2};
               const int n = (i == 2) ? 4 : 3;
               bool ok = (int)w.dyePorts.size() == n;
               t = "lines " + Num(n) + ", colours setting " + Num(f.ui.water3DDyeColours) + ", channels from the floor up";
               for (int q = 0; q < (int)w.dyePorts.size(); ++q) {
                   const int c = w.dyePorts[(std::size_t)q].colour;
                   t += " " + Num(c);
                   const int expect = (i == 2) ? wantTop4[q < 4 ? q : 3] : want[i][q < 4 ? q : 3];
                   ok = ok && q < n && c == expect && (q == 0 || w.dyePorts[(std::size_t)q].lo[1] > w.dyePorts[(std::size_t)q - 1].lo[1]);
               }
               return ok && w.dyeEnabled;
           }, 3, 3);
    Custom("Water 3D dye lines: 1, 2, 3 lines evenly spaced over the height (8 mm tall, full depth, 2 colours: green on top, then red in turn), then 4",
           [](Frame& f, int i) { f.ui.water3DDyeOn = true; f.ui.water3DDyePortKind = 1; f.ui.water3DDyeLines = i + 1; f.ui.water3DDyeColours = 2; },
           [](Frame& f, int i, std::string& t) {
               const MACWater3D& w = f.water3D;
               const MACWater3D::Vec3 o = w.tankOrigin(), in = w.tankInterior();
               const int n = i + 1;
               bool ok = (int)w.dyePorts.size() == n;
               t = "lines " + Num(n) + ", ports " + Num((int)w.dyePorts.size()) + ", centres";
               for (int q = 0; ok && q < n; ++q) {
                   const MACWater3D::InkPort& p = w.dyePorts[(std::size_t)q];
                   const float yc = 0.5f * (p.lo[1] + p.hi[1]) - o.y;
                   t += " " + Num(1000.0f * yc);
                   ok = ok && std::fabs(yc - in.y * (float)(q + 1) / (float)(n + 1)) < 1e-5f && std::fabs(p.hi[1] - p.lo[1] - 0.008f) < 1e-5f &&
                        std::fabs(p.hi[2] - p.lo[2] - in.z) < 1e-5f && p.colour == (((n - 1 - q) % 2 == 0) ? 1 : 0);
               }
               return ok;
           }, 3, 4);
    Custom("Water 3D real-time preview (2026-11-28): a restart with ui.water3DPreview builds the tank with cells twice the set size, a restart without it with the set size",
           [](Frame& f, int i) { f.ui.water3DPreview = (i == 0); Restart(f); },
           [](Frame& f, int i, std::string& t) {
               const float setMM = f.ui.water3DCellSizeMM, runMM = 1000.0f * f.water3D.dx;
               const float wantMM = (f.ui.water3DTankMode && setMM > 0.0f) ? setMM * ((i == 0) ? 2.0f : 1.0f) : runMM;
               t = "cell " + Num(runMM) + " mm (set " + Num(setMM) + ", want " + Num(wantMM) + "), preview running " + Num(f.ui.water3DPreviewRunning ? 1 : 0);
               const bool tank = f.ui.water3DTankMode && setMM > 0.0f;
               return std::fabs(runMM - wantMM) < 1.0e-3f * wantMM && f.ui.water3DPreviewRunning == (tank && i == 0);
           }, 6, 2);
    Custom("Water 3D preview steps (2026-12-04): the step rule's cells per step are the CFL setting, twice that (at most 2) only while the preview runs with its two-cell switch on",
           [](Frame&, int) {},
           [](Frame& f, int, std::string& t) {
               Settings a = f.ui;
               a.cfl = 0.9f;
               a.water3DPreviewRunning = false; a.water3DPreviewTwoCellSteps = true;
               const float plain = a.water3DStepCells();
               a.water3DPreviewRunning = true;
               const float two = a.water3DStepCells();
               a.water3DPreviewTwoCellSteps = false;
               const float off = a.water3DStepCells();
               a.water3DPreviewTwoCellSteps = true; a.cfl = 1.5f;
               const float capped = a.water3DStepCells();
               t = "no preview " + Num(plain) + ", preview " + Num(two) + ", preview with the switch off " + Num(off) + ", CFL 1.5 in the preview " + Num(capped);
               return std::fabs(plain - 0.9f) < 1.0e-6f && std::fabs(two - 1.8f) < 1.0e-6f && std::fabs(off - 0.9f) < 1.0e-6f && std::fabs(capped - 2.0f) < 1.0e-6f;
           }, 1, 1);
    Custom("Water 3D dye jets (2026-11-28): 3 rows x 3 round ports of 8 mm, not the same through the depth; a row has one colour (red, green, white from the floor up); 2 x 4 of 12 mm",
           [](Frame& f, int i) {
               f.ui.water3DDyeOn = true; f.ui.water3DDyePortKind = 3; f.ui.water3DDyeColours = 3; f.ui.water3DDyePulsed = false;
               f.ui.water3DDyeLines = (i == 0) ? 3 : 2; f.ui.water3DDyeJetsAcross = (i == 0) ? 3 : 4; f.ui.water3DDyeJetMM = (i == 0) ? 8.0f : 12.0f;
           },
           [](Frame& f, int i, std::string& t) {
               const MACWater3D& w = f.water3D;
               const MACWater3D::Vec3 o = w.tankOrigin(), in = w.tankInterior();
               const int rows = (i == 0) ? 3 : 2, across = (i == 0) ? 3 : 4;
               const float d = (i == 0) ? 0.008f : 0.012f;
               bool ok = (int)w.dyePorts.size() == rows * across;
               t = "ports " + Num((int)w.dyePorts.size()) + " (want " + Num(rows * across) + "), round, diameter " + Num(1000.0f * d) + " mm, row colours";
               for (int q = 0; ok && q < rows * across; ++q) {
                   const MACWater3D::InkPort& p = w.dyePorts[(std::size_t)q];
                   const int r = q / across, c = q % across;
                   const float yc = 0.5f * (p.lo[1] + p.hi[1]) - o.y, zc = 0.5f * (p.lo[2] + p.hi[2]) - o.z;
                   const int wantColour = (i == 0) ? r : ((rows - 1 - r) % 3 == 0 ? 2 : 1);   // 3 rows: red, green, white; 2 rows in 3 colours: green, white
                   if (c == 0) t += " " + Num(p.colour);
                   ok = p.round && std::fabs(yc - in.y * (float)(r + 1) / (float)(rows + 1)) < 1e-5f && std::fabs(zc - in.z * (float)(c + 1) / (float)(across + 1)) < 1e-5f &&
                        std::fabs(p.hi[1] - p.lo[1] - d) < 1e-5f && std::fabs(p.hi[2] - p.lo[2] - d) < 1e-5f && p.colour == wantColour &&
                        p.covers(1, 2, o.y + yc, o.z + zc) && !p.covers(1, 2, p.lo[1] + 0.02f * d, p.lo[2] + 0.02f * d);   // the centre is in, the square's corner is not
               }
               return ok && w.dyeEnabled;
           }, 3, 2);
    Custom("Water 3D dye drawn as a volume (2026-11-28): whole depth by default; the slab on request; back",
           [](Frame& f, int i) {
               f.ui.water3DDyeOn = true; f.ui.water3DDyePortKind = 1; f.ui.water3DDyeLines = 3; f.ui.water3DDyeShow = true;
               f.ui.water3DDyeSlab = (i == 1);
               f.ui.water3DViewMode = 2;
           },
           [](Frame& f, int i, std::string& t) {
               const Settings d;
               t = "dye drawn with the 3D pass " + Num((int)f.ui.water3DDyeVolumeDrawn) + ", slab " + Num((int)f.ui.water3DDyeSlab) + ", default slab " + Num((int)d.water3DDyeSlab) +
                   ", picture " + Num(f.water3DRenderer.dyeViewTex() != 0 ? 1 : 0);
               return !d.water3DDyeSlab && f.ui.water3DDyeSlab == (i == 1) && f.ui.water3DDyeVolumeDrawn && f.water3DRenderer.dyeViewTex() != 0;
           }, 4, 3);
    // The live inflow of the channel (2026-11-29): a new rate is ramped in while it runs (the emitter's rate factor follows), and
    // back; paused again afterwards.
    Custom("Water 3D channel inflow live (2026-11-29): 0.3 L/s while running ramps the inlet up (factor between 1 and 1.5), then back to 0.2 L/s (ramping down)",
           [](Frame& f, int i) { f.ui.water3DChannelLps = (i == 0) ? 0.3f : 0.2f; f.ui.playing = true; },   // the next check pauses again
           [](Frame& f, int i, std::string& t) {
               const MACWater3D& w = f.water3D;
               const double k = w.emitterCount() > 0 ? w.emitterRateFactor(0) : -1.0;
               t = "set " + Num(f.ui.water3DChannelLps) + " L/s, ramp to " + Num(f.ui.water3DInflowToLps) + " from " + Num(f.ui.water3DInflowFromLps) +
                   ", built " + Num(f.ui.water3DInflowBuiltLps) + ", factor " + Num(k);
               if (i == 0) return f.ui.water3DInflowToLps == 0.3f && k > 1.0 && k <= 1.5 + 1e-9 && f.ui.water3DSceneRunning == kWater3DSceneChannel;
               return f.ui.water3DInflowToLps == 0.2f && k >= 1.0 && k <= 1.5 + 1e-9;
           }, 8, 2);
    // The rig (2026-11-29): its two start modes, the four inlet plates, the dye buttons, the live inflow.
    Custom("Water 3D rig, start empty (2026-11-29): tank 526 x 100 x 100 mm, 3 plates + 3 pins + the notched outlet wall (3 boxes), 4 holes, outlet, gravity on, no water, dye per hole, Apply and restart",
           [](Frame& f, int) {
               f.ui.playing = false; f.ui.water3DScene = kWater3DSceneRig; ApplyRigTank(f.ui); f.ui.water3DRigMode = 0; f.ui.water3DRigInlet = 1;
               f.ui.water3DRigLps = 0.2f; f.ui.water3DDyeOn = true; for (int q = 0; q < 8; ++q) f.ui.water3DRigDyeHole[q] = true;
               f.actions.applyWater3DGridRequested = true;
           },
           [](Frame& f, int, std::string& t) {
               const MACWater3D& w = f.water3D;
               const MACWater3D::Vec3 in = w.tankInterior();
               t = "tank " + Num(in.x) + " x " + Num(in.y) + " x " + Num(in.z) + " m, solids " + Num(w.solidCount()) + ", emitters " + Num(w.emitterCount()) +
                   ", outlet " + Num((int)w.params.outletPlusX) + ", full " + Num((int)w.params.liquidFillsBox) + ", gravity " + Num(w.params.gravity) +
                   ", liquid particles " + Num(w.liquidParticleCountNow()) + ", dye ports " + Num((int)w.dyePorts.size()) + ", dye free surface " + Num((int)w.dyeFreeSurface);
               return std::fabs(in.x - 0.526f) < 1e-5f && std::fabs(in.y - 0.1f) < 1e-5f && std::fabs(in.z - 0.1f) < 1e-5f && w.solidCount() == 9 &&
                      w.emitterCount() == 4 && w.params.outletPlusX && !w.params.liquidFillsBox && std::fabs(w.params.gravity) > 9.0f &&
                      w.liquidParticleCountNow() == 0 && w.dyeEnabled && w.dyePorts.size() == 4 && w.dyeFreeSurface &&
                      f.ui.water3DSceneRunning == kWater3DSceneRig && f.ui.water3DRigModeRunning == 0;
           }, 6);
    Custom("Water 3D rig dye buttons (2026-11-29): holes 1 and 3 on (2 ports, colours of the holes), all off (none), all on (4), one colour (all green), the Dye switch off (none; no tracers yet: the dye's work off)",
           [](Frame& f, int i) {
               for (int q = 0; q < 8; ++q) f.ui.water3DRigDyeHole[q] = (i == 0) ? (q == 0 || q == 2) : (i >= 2);
               f.ui.water3DRigDyeColour[0] = 2; f.ui.water3DRigDyeColour[2] = 1;
               f.ui.water3DRigDyeOneColour = (i == 3); f.ui.water3DRigDyeColourAll = 1;
               f.ui.water3DDyeOn = (i != 4);
           },
           [](Frame& f, int i, std::string& t) {
               const MACWater3D& w = f.water3D;
               t = "ports " + Num((int)w.dyePorts.size()) + ", dye work " + Num((int)w.dyeEnabled);
               if (i == 0) {
                   const bool ok = w.dyePorts.size() == 2 && w.dyePorts[0].emitter == 0 && w.dyePorts[1].emitter == 2 && w.dyePorts[0].colour == 2 &&
                                   w.dyePorts[1].colour == 1 && w.dyePorts[0].round;
                   t += ok ? ", holes 1 and 3, white and green" : ", wrong ports";
                   return ok;
               }
               if (i == 3) {
                   bool green = w.dyePorts.size() == 4;
                   for (const MACWater3D::InkPort& p : w.dyePorts) green = green && p.colour == 1;
                   return green;
               }
               if (i == 4) return w.dyePorts.empty() && !w.dyeEnabled;
               return w.dyePorts.size() == (i == 1 ? 0u : 4u);
           }, 3, 5);
    Custom("Water 3D rig plate dye (plan step 62): Plate dye on with the holes' Dye off (3 ports open at the free edges, colours red / green / white, dye work on, no hole ports), plate B off (its port closed), place upstream face (3 new ports), Plate dye off (all closed)",
           [](Frame& f, int i) {
               f.ui.water3DDyeOn = false;
               for (int q = 0; q < 3; ++q) { f.ui.water3DRigPlateDyePlate[q] = !(i == 1 && q == 1); f.ui.water3DRigPlateDyeColour[q] = q; }
               f.ui.water3DRigPlateDyeWhere = (i >= 2) ? 2 : 1;
               f.ui.water3DRigPlateDyeOn = (i != 3);
           },
           [](Frame& f, int i, std::string& t) {
               const MACWater3D& w = f.water3D;
               int open = 0;
               for (const MACWater3D::DyeSource& d : w.dyeSources) open += d.enabled ? 1 : 0;
               t = "plate ports " + Num((int)w.dyeSources.size()) + ", open " + Num(open) + ", hole ports " + Num((int)w.dyePorts.size()) + ", dye work " + Num((int)w.dyeEnabled);
               if (w.dyeSources.size() != 3 || !w.dyePorts.empty()) return false;
               if (i == 0) {
                   const std::vector<Water3DSetup::RigPlateDyePort> p = Water3DSetup::rigPlateDyePorts(f.ui, w);
                   bool ok = w.dyeEnabled && open == 3 && p.size() == 3;
                   for (int q = 0; ok && q < 3; ++q) ok = w.dyeSources[(std::size_t)q].colour == q && p[(std::size_t)q].where == 0 && w.dyeSources[(std::size_t)q].lo[0] == p[(std::size_t)q].source.lo[0];
                   return ok;
               }
               if (i == 1) return w.dyeEnabled && open == 2 && !w.dyeSources[1].enabled;
               if (i == 2) return w.dyeEnabled && open == 3 && Water3DSetup::rigPlateDyePorts(f.ui, w)[0].where == 1;
               return open == 0;
           }, 3, 4);
    Custom("Water 3D rig inflow live (2026-11-29): 0.4 L/s while running ramps every hole up (factor over 1, at most 2)",
           [](Frame& f, int) { f.ui.water3DRigLps = 0.4f; f.ui.water3DDyeOn = true; f.ui.water3DRigDyeOneColour = false; f.ui.playing = true; },
           [](Frame& f, int, std::string& t) {
               const MACWater3D& w = f.water3D;
               double lo = 1.0e9, hi = -1.0;
               for (int q = 0; q < w.emitterCount(); ++q) { lo = std::min(lo, w.emitterRateFactor(q)); hi = std::max(hi, w.emitterRateFactor(q)); }
               t = "factors " + Num(lo) + " .. " + Num(hi) + ", ramp to " + Num(f.ui.water3DInflowToLps) + " L/s, t " + Num(w.simulatedTime()) + " s";
               return w.emitterCount() == 4 && lo == hi && hi > 1.0 && hi <= 2.0 + 1e-9 && f.ui.water3DInflowToLps == 0.4f;
           }, 8);
    Custom("Water 3D rig inlet plates (2026-11-29): 1, 5 and 8 holes, then 4 again (Apply and restart each)",
           [](Frame& f, int i) {
               static const int inlet[4] = {0, 2, 3, 1};
               f.ui.playing = false; f.ui.water3DRigLps = 0.2f; f.ui.water3DRigInlet = inlet[i]; f.actions.applyWater3DGridRequested = true;
           },
           [](Frame& f, int i, std::string& t) {
               static const int holes[4] = {1, 5, 8, 4};
               const MACWater3D& w = f.water3D;
               t = "emitters " + Num(w.emitterCount()) + " (want " + Num(holes[i]) + "), first diameter " + Num(w.emitterCount() > 0 ? 1000.0f * w.emitterSpec(0).diameter : 0.0f) + " mm";
               return w.emitterCount() == holes[i];
           }, 6, 4);
    Custom("Water 3D rig, start full (2026-11-29): full of water, gravity 0 (folded into the pressure), the full-box settings, no free-surface dye rule",
           [](Frame& f, int) { f.ui.playing = false; f.ui.water3DRigMode = 1; f.actions.applyWater3DGridRequested = true; },
           [](Frame& f, int, std::string& t) {
               const MACWater3D& w = f.water3D;
               t = "full " + Num((int)w.params.liquidFillsBox) + ", gravity " + Num(w.params.gravity) + ", outlet " + Num((int)w.params.outletPlusX) +
                   ", free slip " + Num((int)w.params.freeSlipWalls) + ", liquid particles " + Num(w.liquidParticleCountNow()) + ", dye free surface " + Num((int)w.dyeFreeSurface);
               return w.params.liquidFillsBox && w.params.gravity == 0.0f && w.params.outletPlusX && !w.params.freeSlipWalls &&
                      w.liquidParticleCountNow() > 4500000 && !w.dyeFreeSurface && w.emitterCount() == 4 && f.ui.water3DRigModeRunning == 1;
           }, 8);
    Custom("Water 3D rig back to start empty (2026-11-29)",
           [](Frame& f, int) { f.ui.playing = false; f.ui.water3DRigMode = 0; f.actions.applyWater3DGridRequested = true; },
           [](Frame& f, int, std::string& t) {
               t = "running mode " + Num(f.ui.water3DRigModeRunning) + ", liquid particles " + Num(f.water3D.liquidParticleCountNow());
               return f.ui.water3DRigModeRunning == 0 && f.water3D.liquidParticleCountNow() == 0;
           }, 6);
    // The flow straightener (2026-12-03): Water3DSetup::addRigStraightener, the builder Water3DRun --rig-straightener 1 uses.
    Custom("Water 3D rig flow straightener (2026-12-03): on, Apply and restart (9 solids + the straightener's boxes, exactly the shared builder's, after the plates; overlay boxes added), then off (9 solids again)",
           [](Frame& f, int i) { f.ui.playing = false; f.ui.water3DRigMode = 0; f.ui.water3DRigStraightener = (i == 0); f.actions.applyWater3DGridRequested = true; },
           [](Frame& f, int i, std::string& t) {
               const MACWater3D& w = f.water3D;
               const std::vector<MACWater3D::SolidSpec> want = Water3DSetup::rigStraightenerSpecs(f.ui, w.tankInterior(),
                   f.ui.water3DRigFriction < 0 ? f.ui.water3DRigModeRunning == 1 : f.ui.water3DRigFriction != 0);
               t = "solids " + Num(w.solidCount()) + ", straightener boxes wanted " + Num((int)want.size()) + ", running " + Num((int)f.ui.water3DRigStraightenerRunning) +
                   ", overlay boxes " + Num((int)Water3DSetup::rigOverlayBoxes(f.ui, w).size());
               if (i == 1) return w.solidCount() == 9 && !f.ui.water3DRigStraightenerRunning && Water3DSetup::rigOverlayBoxes(f.ui, w).size() == 6u;
               bool same = want.size() == 15u && w.solidCount() == 9 + (int)want.size() && f.ui.water3DRigStraightenerRunning &&
                           Water3DSetup::rigOverlayBoxes(f.ui, w).size() == 6u + want.size();
               for (std::size_t q = 0; same && q < want.size(); ++q) {
                   const MACWater3D::SolidSpec& a = w.solidSpec(9 + (int)q);
                   const MACWater3D::SolidSpec& b = want[q];
                   same = a.name == b.name && a.center.x == b.center.x && a.center.y == b.center.y && a.center.z == b.center.z &&
                          a.halfExtents.x == b.halfExtents.x && a.halfExtents.y == b.halfExtents.y && a.halfExtents.z == b.halfExtents.z &&
                          a.wallFriction == b.wallFriction;
               }
               return same;
           }, 6, 2);
    Custom("Water 3D back to the default grid, Reset workspace",
           [](Frame& f, int) {
               const Settings d;
               f.ui.water3DTankMode = false; f.ui.water3DNX = d.water3DNX; f.ui.water3DNY = d.water3DNY; f.ui.water3DNZ = d.water3DNZ;
               f.ui.water3DBoxSize = 1.0f; f.ui.water3DScene = 2; f.ui.water3DSolid = 0; f.actions.resetRequested = true;
           },
           [](Frame& f, int, std::string& t) {
               const Settings d;
               t = "grid " + Num(f.water3D.nx) + " x " + Num(f.water3D.ny) + " x " + Num(f.water3D.nz) + ", solids " + Num(f.water3D.solidCount());
               return f.water3D.nx == d.water3DNX && f.water3D.ny == d.water3DNY && f.water3D.nz == d.water3DNZ && f.water3D.liquidParticleCountNow() > 0 &&
                      !f.water3D.hasSdfSolids() && f.water3D.solidCount() == 0;
           }, 6);
    Custom("Water 3D after the channel: no inlet, outlet, ink, dye or channel settings left, gravity back",
           [](Frame& f, int) { f.ui.water3DInkOn = true; f.ui.water3DInkPortOn[1] = true; f.ui.water3DDyeOn = true; },
           [](Frame& f, int, std::string& t) {
               const MACWater3D& w = f.water3D;
               const MACWater3D::Params d;
               t = "emitters " + Num(w.emitterCount()) + ", outlet " + Num((int)w.params.outletPlusX) + ", full " + Num((int)w.params.liquidFillsBox) +
                   ", ink ports " + Num((int)w.inkPorts.size()) + ", ink work " + Num((int)w.inkEnabled) + ", gravity " + Num(w.params.gravity) +
                   ", reflection " + Num(w.params.pressureReflection) + ", dye " + Num((int)w.dyeEnabled) + " (ports " + Num((int)w.dyePorts.size()) + ")";
               return w.emitterCount() == (f.ui.water3DEmitterOn ? 1 : 0) && !w.params.outletPlusX && !w.params.liquidFillsBox && w.inkPorts.empty() &&
                      !w.dyeEnabled && w.dyePorts.empty() &&
                      !w.inkEnabled && w.params.gravity == f.ui.waterGravity && w.params.pressureReflection == d.pressureReflection &&
                      w.params.particlesToWalls == d.particlesToWalls && w.params.freeSlipWalls == d.freeSlipWalls;
           }, 3);
    // Default nozzle for the active tank (AutoEmitterDefaults) and the bake of the workspace as set up
    Custom("Default nozzle in the 1 m box (64 x 64 x 48): about 5 cells, 1 m/s",
           [](Frame& f, int) { f.ui.water3DEmitterOn = true; f.ui.water3DEmitterAuto = true; f.ui.water3DEmitterShape = 0; f.ui.water3DEmitterUseFlowRate = true;
                               f.ui.water3DEmitterFlowing = true; f.ui.water3DEmitterAir = false; f.ui.water3DEmitterDirection = 0;
                               f.ui.water3DEmitterPos[0] = f.ui.water3DEmitterPos[1] = f.ui.water3DEmitterPos[2] = -1.0f; },
           [](Frame& f, int, std::string& t) {
               if (f.water3D.emitterCount() != 1) return false;
               const MACWater3D::EmitterSpec& e = f.water3D.emitterSpec(0);
               const EmitterGuard gd = GuardEmitter(f.ui, f.water3D.dx);
               t = "diameter " + Num(1000.0f * e.diameter) + " mm = " + Num(e.diameter / f.water3D.dx) + " cells, flow " + Num(1000.0f * e.flowRate) +
                   " L/s, mean speed " + Num(gd.meanSpeed) + " m/s";
               return std::fabs(e.diameter - 0.080f) < 1e-7f && std::fabs(e.flowRate - 0.0050f) < 1e-8f && !gd.sizeLimited && !gd.flowLimited;
           }, 4);
    Custom("Bake summary, nozzle row: a default nozzle follows the PENDING tank (0.1 m at 2 mm, not applied)",
           [](Frame& f, int) {
               f.ui.water3DTankMode = true; f.ui.water3DTankWidth = 0.1f; f.ui.water3DTankHeight = 0.1f; f.ui.water3DTankDepth = 0.1f;
               f.ui.water3DCellSizeMM = 2.0f;   // no Apply: the live tank stays the 1 m box
           },
           [](Frame& f, int, std::string& t) {
               if (f.water3D.emitterCount() != 1) return false;
               const MACWater3D::EmitterSpec& live = f.water3D.emitterSpec(0);
               const EmitterGuard pend = Water3DPendingEmitterGuard(f.ui);
               const double pendLps = 1000.0 * (double)pend.meanSpeed * (double)pend.areaM2;
               t = "live tank cell " + Num(1000.0f * f.water3D.dx) + " mm: nozzle " + Num(1000.0f * live.diameter) + " mm, " + Num(1000.0f * live.flowRate) +
                   " L/s; pending tank cell " + Num(1000.0f * Water3DPendingCellSize(f.ui)) + " mm: the row shows " + Num(pend.diameterMM) + " mm, " +
                   Num(pendLps) + " L/s at " + Num(pend.meanSpeed) + " m/s";
               return std::fabs(live.diameter - 0.080f) < 1e-7f && std::fabs(pend.diameterMM - 10.0f) < 1e-4f && std::fabs(pendLps - 0.026) < 1e-6 &&
                      !pend.sizeLimited && !pend.flowLimited;
           }, 4);
    Custom("Default nozzle in a 0.1 m tank at 1 mm, then 2 mm cells",
           [](Frame& f, int i) {
               f.ui.water3DTankMode = true; f.ui.water3DTankWidth = 0.1f; f.ui.water3DTankHeight = 0.1f; f.ui.water3DTankDepth = 0.1f;
               f.ui.water3DCellSizeMM = (i == 0) ? 1.0f : 2.0f; f.ui.water3DScene = 0;
               f.ui.water3DEmitterPos[0] = f.ui.water3DEmitterPos[1] = f.ui.water3DEmitterPos[2] = -1.0f;
               f.actions.applyWater3DGridRequested = true;
           },
           [](Frame& f, int i, std::string& t) {
               if (f.water3D.emitterCount() != 1) return false;
               const MACWater3D::EmitterSpec& e = f.water3D.emitterSpec(0);
               const EmitterGuard gd = GuardEmitter(f.ui, f.water3D.dx);
               t = "cell " + Num(1000.0f * f.water3D.dx) + " mm, box " + Num(f.water3D.boxSize()) + " m: diameter " + Num(1000.0f * e.diameter) + " mm = " +
                   Num(e.diameter / f.water3D.dx) + " cells, flow " + Num(1000.0f * e.flowRate) + " L/s, mean speed " + Num(gd.meanSpeed) + " m/s";
               const float wantD = (i == 0) ? 0.005f : 0.010f;
               const float wantQ = (i == 0) ? 6.3e-6f : 2.6e-5f;
               return std::fabs(e.diameter - wantD) < 1e-7f && std::fabs(e.flowRate - wantQ) < 1e-9f && !gd.sizeLimited && !gd.flowLimited;
           }, 8, 2);
    Custom("An explicit nozzle is kept: 8 mm at 0.05 L/s in the 0.1 m tank at 2 mm cells",
           [](Frame& f, int) { f.ui.water3DEmitterAuto = false; f.ui.water3DEmitterDiameterMM = 8.0f; f.ui.water3DEmitterFlowLps = 0.05f; },
           [](Frame& f, int, std::string& t) {
               if (f.water3D.emitterCount() != 1) return false;
               const MACWater3D::EmitterSpec& e = f.water3D.emitterSpec(0);
               t = "diameter " + Num(1000.0f * e.diameter) + " mm, flow " + Num(1000.0f * e.flowRate) + " L/s";
               return e.diameter == 0.001f * 8.0f && e.flowRate == 0.001f * 0.05f;
           }, 4);
    Custom("Bake of the workspace as set up: the 8 mm tap at 0.05 L/s, 4 frames of 33.333 ms",
           [](Frame& f, int) {
               Settings& ui = f.ui;
               const std::filesystem::path dir = std::filesystem::temp_directory_path() / "vizior_ui_selftest_bake";
               std::error_code ec;
               std::filesystem::remove_all(dir, ec);
               std::snprintf(ui.offlineBakeOutputDir, sizeof(ui.offlineBakeOutputDir), "%s", dir.string().c_str());
               ui.offlineBakeUseCurrentState = false; ui.offlineBakeAsSetUp = true; ui.offlineBakeWorkspace = kWorkspaceWater3D;
               ui.offlineBakeFrameCount = 4; ui.offlineBakeFrameMs = 1000.0f / 30.0f; ui.offlineBakeAutoEncodeVideo = false;
               ui.offlineBakeWidth = 320; ui.offlineBakeHeight = 240;
               f.actions.startOfflineBakeRequested = true;
           },
           [](Frame& f, int, std::string& t) {
               const std::filesystem::path dir = std::filesystem::temp_directory_path() / "vizior_ui_selftest_bake";
               int frames = 0;
               std::error_code ec;
               if (std::filesystem::exists(dir / "frames", ec)) {
                   for (auto it = std::filesystem::directory_iterator(dir / "frames", ec); !ec && it != std::filesystem::directory_iterator(); ++it) ++frames;
               }
               double delivered = -1.0, requested = -1.0, simulated = -1.0, litresStart = -1.0, litresEnd = -1.0;
               bool setUpMode = false, warned = false;
               std::ifstream job(dir / "job.txt");
               std::string line;
               while (std::getline(job, line)) {
                   if (line.find("Mode: the workspace as set up") == 0) setUpMode = true;
                   if (line.find("Time step check") == 0) warned = true;
                   std::sscanf(line.c_str(), "Nozzle delivered (L): %lf of %lf requested", &delivered, &requested);
                   int written = 0;
                   std::sscanf(line.c_str(), "Frames written: %d, simulated time (s): %lf", &written, &simulated);
                   std::sscanf(line.c_str(), "Liquid (L): %lf at the start, %lf at the end", &litresStart, &litresEnd);
               }
               const bool unitsThere = std::filesystem::exists(dir / "units.txt", ec) && std::filesystem::exists(dir / "frames.txt", ec);
               // 0.05 L/s for 3 x 33.333 ms = 0.005 L; one particle at 2 mm cells and 8 per cell is 1e-6 L.
               const double want = 0.05 * 0.1;
               t = std::string(f.ui.offlineBakeRunning ? "STILL RUNNING, " : "") + "status \"" + f.ui.offlineBakeStatus + "\", frames " + Num(frames) + ", simulated " +
                   Num(simulated) + " s, delivered " + Num(delivered) + " L of " + Num(requested) + " (Q t = " + Num(want) + "), liquid " + Num(litresStart) +
                   " -> " + Num(litresEnd) + " L";
               // The liquid in the tank may exceed what the nozzle delivered by a few particles the solver seeds at the
               // opening in the first step (28 at this size): reported, allowed up to 64 particles.
               t += ", liquid minus delivered " + Num(1.0e6 * ((litresEnd - litresStart) - delivered)) + " particles";
               const bool ok = !f.ui.offlineBakeRunning && std::strncmp(f.ui.offlineBakeStatus, "Bake finished", 13) == 0 && setUpMode && !warned &&
                               unitsThere && frames == 4 && std::fabs(simulated - 0.1) < 1.0e-5 && std::fabs(delivered - want) <= 1.5e-6 &&
                               (litresEnd - litresStart) - delivered >= -1.0e-6 && (litresEnd - litresStart) - delivered <= 64.0e-6;
               std::filesystem::remove_all(dir, ec);
               return ok;
           }, 1500);
    Custom("The bake's workspace follows the active workspace: Smoke 3D, Water 2D, then Water 3D (workspace as set up)",
           [](Frame& f, int i) {
               const Settings d;
               f.ui.offlineBakeWorkspaceAuto = true; f.ui.offlineBakeUseCurrentState = false; f.ui.offlineBakeAsSetUp = d.offlineBakeAsSetUp;
               f.ui.activeWorkspace = (i == 0) ? kWorkspaceSmoke3D : (i == 1) ? kWorkspaceWater2D : kWorkspaceWater3D;
           },
           [](Frame& f, int i, std::string& t) {
               const int want = (i == 0) ? kWorkspaceSmoke3D : (i == 1) ? kWorkspaceWater2D : kWorkspaceWater3D;
               const bool asSetUp = !f.ui.offlineBakeUseCurrentState && f.ui.offlineBakeAsSetUp && f.ui.offlineBakeWorkspace == kWorkspaceWater3D;
               t = "active workspace " + Num(f.ui.activeWorkspace) + ", bake workspace " + Num(f.ui.offlineBakeWorkspace) + ", workspace as set up " + Num(asSetUp ? 1 : 0);
               return f.ui.activeWorkspace == want && f.ui.offlineBakeWorkspace == want && asSetUp == (want == kWorkspaceWater3D);
           }, 6, 3);
    Custom("A workspace picked in the Bake window is kept: Smoke 2D picked, Water 3D then Smoke 3D in front",
           [](Frame& f, int i) {
               f.ui.offlineBakeWorkspace = kWorkspaceSmoke2D; f.ui.offlineBakeWorkspaceAuto = false;   // what picking in the list writes
               f.ui.activeWorkspace = (i == 0) ? kWorkspaceWater3D : kWorkspaceSmoke3D;
           },
           [](Frame& f, int i, std::string& t) {
               t = "active workspace " + Num(f.ui.activeWorkspace) + ", bake workspace " + Num(f.ui.offlineBakeWorkspace);
               const bool ok = f.ui.offlineBakeWorkspace == kWorkspaceSmoke2D && f.ui.activeWorkspace == ((i == 0) ? kWorkspaceWater3D : kWorkspaceSmoke3D);
               if (i == 1) { f.ui.offlineBakeWorkspaceAuto = true; f.ui.activeWorkspace = kWorkspaceWater3D; }   // back to the default
               return ok;
           }, 6, 2);
    Custom("Back to the default grid and nozzle off",
           [](Frame& f, int) {
               const Settings d;
               f.ui.water3DTankMode = false; f.ui.water3DNX = d.water3DNX; f.ui.water3DNY = d.water3DNY; f.ui.water3DNZ = d.water3DNZ;
               f.ui.water3DBoxSize = 1.0f; f.ui.water3DScene = 2; f.ui.water3DEmitterOn = false; f.ui.water3DEmitterAuto = true;
               f.ui.water3DEmitterPos[0] = f.ui.water3DEmitterPos[1] = f.ui.water3DEmitterPos[2] = -1.0f;
               std::snprintf(f.ui.offlineBakeOutputDir, sizeof(f.ui.offlineBakeOutputDir), "%s", d.offlineBakeOutputDir);
               f.ui.offlineBakeFrameCount = d.offlineBakeFrameCount; f.ui.offlineBakeAutoEncodeVideo = d.offlineBakeAutoEncodeVideo;
               f.ui.offlineBakeWidth = d.offlineBakeWidth; f.ui.offlineBakeHeight = d.offlineBakeHeight;
               f.actions.resetRequested = true;
           },
           [](Frame& f, int, std::string& t) {
               const Settings d;
               t = "grid " + Num(f.water3D.nx) + " x " + Num(f.water3D.ny) + " x " + Num(f.water3D.nz) + ", emitters " + Num(f.water3D.emitterCount());
               return f.water3D.nx == d.water3DNX && f.water3D.emitterCount() == 0 && f.water3D.liquidParticleCountNow() > 0;
           }, 8);
    Custom("Water 3D largest step 1 ms holds while playing",
           [](Frame& f, int) { f.ui.dtMax = 0.001f; f.ui.playing = true; },
           [](Frame& f, int, std::string& t) { t = "dt " + Num(f.water3D.dt) + " s after " + Num(f.water3D.stepCounter) + " steps"; f.ui.playing = false;
                                               return f.water3D.stepCounter > 0 && f.water3D.dt <= 0.001f * 1.0001f; }, 12);

    // Smoke 3D
    Custom("Smoke 3D workspace starts at its grid",
           [](Frame& f, int) { f.ui.activeWorkspace = kWorkspaceSmoke3D; },
           [](Frame& f, int, std::string& t) { t = "grid " + Num(f.smoke3D.nx) + " x " + Num(f.smoke3D.ny) + " x " + Num(f.smoke3D.nz);
                                               return f.smoke3D.nx == f.ui.smoke3DNX && f.smoke3D.ny == f.ui.smoke3DNY && f.smoke3D.nz == f.ui.smoke3DNZ; }, 6);
    S3(smoke3DBuoyancyScale, buoyancyScale, 0.0f, 5.0f);
    S3(smoke3DGravity, gravity, 0.0f, 20.0f);
    S3(smoke3DVelDamping, velDamping, 5.0f, 0.0f);
    S3(smoke3DViscosity, viscosity, 0.01f, 0.0f);
    S3(smoke3DSmokeDiffusivity, smokeDiffusivity, 0.01f, 0.0f);
    S3(smoke3DTempDiffusivity, tempDiffusivity, 0.01f, 0.0f);
    S3(smokeDissipation, smokeDissipation, 0.980f, 1.000f);
    S3(tempDissipation, tempDissipation, 0.900f, 1.000f);
    S3(smoke3DOpenTop, openTop, false, true);
    S3(smoke3DPressureSolverMode, pressureSolverMode, 2, 0);
    S3(smoke3DPressureMGVCycles, pressureMGVCycles, 2, 128);
    S3(smoke3DPressureMGCoarseIters, pressureMGCoarseIters, 8, 256);
    S3(smoke3DPressureMGOmega, pressureMGOmega, 0.1f, 1.95f);
    S3(smoke3DPressureIters, pressureIters, 20, 1200);
    S3(smoke3DPressureOmega, pressureOmega, 0.1f, 1.95f);
    Custom("Smoke 3D grid 32 x 40 x 24, Apply and restart",
           [](Frame& f, int i) {
               const Settings d;
               if (i == 0) { f.ui.smoke3DNX = 32; f.ui.smoke3DNY = 40; f.ui.smoke3DNZ = 24; }
               else { f.ui.smoke3DNX = d.smoke3DNX; f.ui.smoke3DNY = d.smoke3DNY; f.ui.smoke3DNZ = d.smoke3DNZ; }
               f.actions.applySmoke3DGridRequested = true;
           },
           [](Frame& f, int, std::string& t) { t = "grid " + Num(f.smoke3D.nx) + " x " + Num(f.smoke3D.ny) + " x " + Num(f.smoke3D.nz);
                                               return f.smoke3D.nx == f.ui.smoke3DNX && f.smoke3D.ny == f.ui.smoke3DNY && f.smoke3D.nz == f.ui.smoke3DNZ; }, 6, 2);

    // 2D workspaces (the main loop applies these every frame whatever the workspace)
    Custom("Smoke 2D workspace", [](Frame& f, int) { f.ui.activeWorkspace = kWorkspaceSmoke2D; },
           [](Frame& f, int, std::string& t) { t = "grid " + Num(f.sim.nx) + " x " + Num(f.sim.ny); return f.sim.nx == f.NX; }, 6);
    GET("Smoke 2D ui.smokeDissipation -> MAC2D::smokeDissipation", smokeDissipation, 0.980f, 1.000f, f.sim.smokeDissipation);
    GET("Smoke 2D ui.tempDissipation -> MAC2D::tempDissipation", tempDissipation, 0.900f, 1.000f, f.sim.tempDissipation);
    GET("Smoke 2D ui.smoke2DPressureMGVCycles -> MAC2D::pressureMGVCycles", smoke2DPressureMGVCycles, 2, 64, f.sim.pressureMGVCycles);
    GET("Smoke 2D ui.smoke2DPressureMGCoarseIters -> MAC2D::pressureMGCoarseIters", smoke2DPressureMGCoarseIters, 8, 256, f.sim.pressureMGCoarseIters);
    GET("Water 2D ui.waterGravity -> MACWater::waterGravity", waterGravity, -20.0f, 20.0f, f.water.waterGravity);
    GET("Water 2D ui.waterDissipation -> MACWater::waterDissipation", waterDissipation, 0.980f, 1.000f, f.water.waterDissipation);
    GET("Water 2D ui.waterVelDamping -> MACWater::velDamping", waterVelDamping, 5.0f, 0.0f, f.water.velDamping);
    GET("Water 2D ui.waterOpenTop -> MACWater::openTop", waterOpenTop, false, true, f.water.openTop);
    GET("Coupled ui.waterGravity -> MACCoupledSim::waterGravity", waterGravity, -20.0f, 20.0f, f.coupled.waterGravity);
    GET("Coupled ui.waterDissipation -> MACCoupledSim::waterDissipation", waterDissipation, 0.980f, 1.000f, f.coupled.waterDissipation);
    GET("Coupled ui.waterVelDamping -> MACCoupledSim::velDamping", waterVelDamping, 5.0f, 0.0f, f.coupled.velDamping);
    GET("Coupled ui.smokeDissipation -> MACCoupledSim::smokeDissipation", smokeDissipation, 0.980f, 1.000f, f.coupled.smokeDissipation);
    GET("Coupled ui.tempDissipation -> MACCoupledSim::tempDissipation", tempDissipation, 0.900f, 1.000f, f.coupled.tempDissipation);
    GET("Coupled ui.smoke2DPressureMGVCycles -> MACCoupledSim::pressureMGVCycles", smoke2DPressureMGVCycles, 2, 64, f.coupled.pressureMGVCycles);
    GET("Coupled ui.smoke2DPressureMGCoarseIters -> MACCoupledSim::pressureMGCoarseIters", smoke2DPressureMGCoarseIters, 8, 256, f.coupled.pressureMGCoarseIters);
    Custom("Coupled follows the MacCormack switch of Smoke 2D",
           [](Frame& f, int i) { f.sim.useMacCormack = (i == 0); },
           [](Frame& f, int i, std::string& t) { t = std::string("coupled.useMacCormack ") + (f.coupled.useMacCormack ? "on" : "off");
                                                 return f.coupled.useMacCormack == (i == 0); }, 3, 2);
    Custom("2D grid 96 x 128, Apply and restart",
           [](Frame& f, int i) {
               const Settings d;
               f.ui.sim2DNX = (i == 0) ? 96 : d.sim2DNX; f.ui.sim2DNY = (i == 0) ? 128 : d.sim2DNY;
               f.actions.applyGrid2DRequested = true;
           },
           [](Frame& f, int, std::string& t) { t = "grid " + Num(f.NX) + " x " + Num(f.NY) + " (smoke " + Num(f.sim.nx) + " x " + Num(f.sim.ny) + ")";
                                               return f.NX == f.ui.sim2DNX && f.NY == f.ui.sim2DNY && f.sim.nx == f.ui.sim2DNX && f.sim.ny == f.ui.sim2DNY; }, 6, 2);
    Custom("Water 2D: Release the text", [](Frame& f, int) { f.ui.activeWorkspace = kWorkspaceWater2D; },
           [](Frame& f, int, std::string& t) { t = std::string("held ") + (f.water.waterHeld ? "yes" : "no"); return f.water.waterHeld; }, 6);
    Custom("Water 2D: Release the text (action)", [](Frame& f, int) { f.actions.dropWaterTextRequested = true; },
           [](Frame& f, int, std::string& t) { t = std::string("held ") + (f.water.waterHeld ? "yes" : "no"); return !f.water.waterHeld; }, 3);
    Custom("Run reaches the run loop (Water 2D steps while playing)",
           [](Frame& f, int) { f.ui.playing = true; f.ui.simTime = 0.0; },
           [](Frame& f, int, std::string& t) { t = "simulated time " + Num(f.ui.simTime) + " s"; return f.ui.simTime > 0.0; }, 8);
    Custom("Pause reaches the run loop (no step while paused)",
           [](Frame& f, int) { f.ui.playing = false; f.ui.simTime = 0.0; },
           [](Frame& f, int, std::string& t) { t = "simulated time " + Num(f.ui.simTime) + " s"; return f.ui.simTime == 0.0; }, 8);
    Custom("Frame rate cap: ui.fpsCap 60, then 144",
           [](Frame& f, int i) { f.ui.fpsCap = (i == 0) ? 60 : 144; },
           [](Frame& f, int, std::string& t) {
               const float fps = ImGui::GetIO().Framerate;
               t = "frame rate " + Num(fps) + " fps with the cap at " + Num(f.ui.fpsCap);
               return fps <= 1.05f * (float)f.ui.fpsCap;
           }, 200, 2);
    Custom("Coupled workspace runs", [](Frame& f, int) { f.ui.activeWorkspace = kWorkspaceCoupled; f.ui.playing = true; f.ui.simTime = 0.0; },
           [](Frame& f, int, std::string& t) { t = "simulated time " + Num(f.ui.simTime) + " s"; f.ui.playing = false; return f.ui.simTime > 0.0; }, 10);
}

void SelfTestFrame(Frame& f) {
    if (g.done) return;
    if (g.check >= g.checks.size()) {
        std::fprintf(stdout, "[ui-selftest] summary: %d passed, %d failed, %zu checks\n", g.passed, g.failed, g.checks.size());
        std::fflush(stdout);
        g.done = true;
        RequestQuit();
        return;
    }
    const Check& c = g.checks[g.check];
    if (g.frame == 0) {
        if (g.value == 0) g.saved = f.ui;
        c.set(f, g.value);
    }
    if (g.frame >= c.wait) {
        std::string text;
        const bool ok = c.verify(f, g.value, text);
        std::fprintf(stdout, "[ui-selftest] %s %s [%d/%d]: %s\n", ok ? "PASS" : "FAIL", c.name.c_str(), g.value + 1, c.values, text.c_str());
        std::fflush(stdout);
        if (ok) ++g.passed; else ++g.failed;
        g.frame = 0;
        if (++g.value >= c.values) {
            g.value = 0;
            ++g.check;
            // Range checks put the setting back; the custom ones leave the state they describe.
            if (c.restore) {
                const Settings now = f.ui;
                f.ui = g.saved;
                f.ui.simTime = now.simTime;
                f.ui.water3DSceneRunning = now.water3DSceneRunning;
                f.ui.activeWorkspace = now.activeWorkspace;
                f.ui.playing = now.playing;
            }
        }
        return;
    }
    ++g.frame;
}

// ---- read-out test -----------------------------------------------------------------------------------------
const char* const kAreas[5] = { "hub", "inspector", "bake", "settings", "telemetry" };

void ReadoutRevealFor(const TourStep& s, int frame) {
    g_reveal.inspectorTab = s.inspectorTab;
    g_reveal.telemetryTab = s.telemetryTab;
    g_reveal.anchor = nullptr;
    g_reveal.openAll = true;
    g_reveal.scrollArea = nullptr;
    g_reveal.scrollPage = -1;
    g_reveal.frames = 3;
    if (s.focus != nullptr && frame < 4) {
        if (std::strcmp(s.focus, kWinBake) == 0) g_focusBakeWindow = true;
        else if (std::strcmp(s.focus, kWinSettings) == 0) g_focusSettingsWindow = true;
        else g_focusWindowRequest = s.focus;
    }
}

// Part 3: the user's "explosion" case.  A 2 L/s tap above the pool, its diameter driven from 200 mm down to
// 0.5 mm in 20 steps over 10 simulated seconds (then 2 s more).  With the nozzle guards the largest speed in
// the tank must stay under the speed limit plus the free-fall speed over the tank height, and the liquid must
// never decrease (only flow and diameter change, above the pool).  Returns true when it is over.
bool NozzleDriveFrame(Frame& f) {
    Settings& ui = f.ui;
    const MACWater3D& w = f.water3D;
    if (g.nozzlePhase == 0) {
        SetupWater3DPour(f);
        ui.water3DEmitterFlowLps = 2.0f;
        ui.water3DEmitterDiameterMM = 200.0f;
        ui.playing = true;
        g.nozzlePhase = 1;
        g.runFrames = -40;
        return false;
    }
    TourStep s;
    s.inspectorTab = kTabSources;
    s.telemetryTab = 0;
    s.focus = kWinInspector;
    ReadoutRevealFor(s, g.runFrames < 0 ? 0 : g.runFrames);
    ui.playing = true;
    const double now = w.simulatedTime();
    const double litres = 1000.0 * (double)w.liquidParticleCountNow() * w.particleVolume();
    if (g.runFrames < 0) {
        if (++g.runFrames == 0) { g.nozzleStart = now; g.nozzlePrevLitres = litres; g.nozzleStartLitres = litres; }
        return false;
    }
    const double t = now - g.nozzleStart;
    const int stepIndex = std::min(20, (int)(t / 0.5));
    if (stepIndex != g.nozzleStepIndex) {
        g.nozzleStepIndex = stepIndex;
        ui.water3DEmitterDiameterMM = 200.0f * std::pow(0.5f / 200.0f, (float)stepIndex / 20.0f);
    }
    if (g.runFrames == 5) RequestScreenshot(g.dir + "/nozzle_drive_start.ppm");
    g.nozzleWorstDrop = std::max(g.nozzleWorstDrop, g.nozzlePrevLitres - litres);
    g.nozzlePrevLitres = litres;
    if (t > 0.5) g.nozzleMaxSpeed = std::max(g.nozzleMaxSpeed, w.stats().maxSpeed);
    ++g.runFrames;
    if (t < 12.0 && g.runFrames < 400000) return false;

    const MACWater3D::Vec3 tank = w.tankInterior();
    const float bound = kEmitterMaxMeanSpeed + std::sqrt(2.0f * std::fabs(w.params.gravity) * tank.y);
    const double tolerance = 4.0 * 1000.0 * w.particleVolume();
    const bool speedOk = g.nozzleMaxSpeed < bound;
    const bool liquidOk = g.nozzleWorstDrop <= tolerance;
    const EmitterGuard gd = GuardEmitter(ui, w.dx);
    std::fprintf(stdout, "[ui-nozzle] %s diameter set 200 -> %.2f mm at 2 L/s over %.1f s: largest speed in the tank %.3f m/s (bound %.2f m/s = "
                         "%.0f m/s limit + free fall over the tank height); applied at the end %.2f mm = %.2f cells, %.3f m/s (as set: %.1f m/s)\n",
                 speedOk ? "PASS" : "FAIL", ui.water3DEmitterDiameterMM, t, g.nozzleMaxSpeed, bound, kEmitterMaxMeanSpeed, gd.diameterMM,
                 gd.cellsAcross, gd.meanSpeed, gd.wantedMeanSpeed);
    std::fprintf(stdout, "[ui-nozzle] %s liquid never decreases: %.5f -> %.5f L, largest drop between two frames %.6f L (tolerance %.6f L = 4 particles)\n",
                 liquidOk ? "PASS" : "FAIL", g.nozzleStartLitres, litres, g.nozzleWorstDrop, tolerance);
    std::fflush(stdout);
    if (speedOk) ++g.passed; else ++g.failed;
    if (liquidOk) ++g.passed; else ++g.failed;
    RequestScreenshot(g.dir + "/nozzle_drive_end.ppm");
    return true;
}

// Part 2: the tap pours; one Inspector tab at a time is watched for 7.5 simulated seconds.
void ReadoutRunFrame(Frame& f) {
    static const int tabs[4] = { kTabSources, kTabScene, kTabFluid, kTabAdvanced };
    static const char* const watched[3] = { "inspector", "hub", "telemetry" };
    const double now = f.water3D.simulatedTime();
    if (g.runTab < 0) {
        // set-up: the pour scene of the tour, live values, playing, only the Inspector in front
        SetupWater3DPour(f);
        g_showBakeWindow = false;
        g_showSettingsWindow = false;
        g_showHelpWindow = false;
        g_readoutStress = 0;
        f.ui.playing = true;
        g.runTab = 0;
        g.runFrames = -40;   // frames for the restart to settle
        return;
    }
    if (g.runTab >= 4) {
        if (!NozzleDriveFrame(f)) return;
        std::fprintf(stdout, "[ui-readout] summary: %d passed, %d failed (window %d x %d)\n", g.passed, g.failed, f.windowWidth, f.windowHeight);
        std::fflush(stdout);
        g.done = true;
        RequestQuit();
        return;
    }
    TourStep s;
    s.inspectorTab = tabs[g.runTab];
    s.telemetryTab = 0;
    s.focus = kWinInspector;
    ReadoutRevealFor(s, g.runFrames < 0 ? 0 : g.runFrames);
    f.ui.playing = true;
    if (g.runFrames < 0) { ++g.runFrames; if (g.runFrames == 0) g.runStartTime = now; return; }
    if (g.runFrames == 10) {
        for (int a = 0; a < 3; ++a) g.runMin[a] = g.runMax[a] = AreaExtent(watched[a]);
        char name[512];
        std::snprintf(name, sizeof(name), "%s/run_%d_%s_start.ppm", g.dir.c_str(), g.runTab, InspectorTabLabel(tabs[g.runTab]));
        RequestScreenshot(name);
    } else if (g.runFrames > 10) {
        for (int a = 0; a < 3; ++a) {
            const float e = AreaExtent(watched[a]);
            g.runMin[a] = std::min(g.runMin[a], e);
            g.runMax[a] = std::max(g.runMax[a], e);
        }
    }
    ++g.runFrames;
    if (g.runFrames > 12 && (now - g.runStartTime >= 7.5 || g.runFrames > 400000)) {
        bool ok = true;
        std::string text;
        for (int a = 0; a < 3; ++a) {
            if (g.runMax[a] - g.runMin[a] > 0.5f) ok = false;
            text += std::string(" ") + watched[a] + " " + Num(g.runMin[a]) + ".." + Num(g.runMax[a]) + " px";
        }
        std::fprintf(stdout, "[ui-readout] %s run tab=%s t=%.2f..%.2f s, %d frames, %d particles:%s\n", ok ? "PASS" : "FAIL",
                     InspectorTabLabel(tabs[g.runTab]), g.runStartTime, now, g.runFrames, f.water3D.stats().particleCount, text.c_str());
        std::fflush(stdout);
        if (ok) ++g.passed; else ++g.failed;
        char name[512];
        std::snprintf(name, sizeof(name), "%s/run_%d_%s_end.ppm", g.dir.c_str(), g.runTab, InspectorTabLabel(tabs[g.runTab]));
        RequestScreenshot(name);
        ++g.runTab;
        g.runFrames = 0;
        g.runStartTime = now;
    }
}

// Part 1: every step of the tour with the smallest, then the largest value in every live read-out.
void ReadoutFrame(Frame& f) {
    if (g.done) return;
    if (g.step >= g.steps.size()) {
        ReadoutRunFrame(f);
        return;
    }
    const TourStep& s = g.steps[g.step];
    if (g.frame == 0) {
        if (s.setup) s.setup(f);
        g_readoutStress = 1;
    }
    g.menu = s.menu;
    ReadoutRevealFor(s, g.frame);
    if (s.settle <= 2) {   // a step that only puts settings back
        if (g.frame >= 2) { ++g.step; g.frame = 0; return; }
        ++g.frame;
        return;
    }
    if (g.frame == s.settle - 3 || g.frame == s.settle + 3) ClearAreaExtents();
    if (g.frame == s.settle) {
        for (int a = 0; a < 5; ++a) g.extentSmall[a] = AreaExtent(kAreas[a]);
        g_readoutStress = 2;
    }
    if (g.frame == s.settle + 7) {
        bool ok = true;
        std::string text;
        for (int a = 0; a < 5; ++a) {
            const float large = AreaExtent(kAreas[a]);
            if (g.extentSmall[a] < 0.0f && large < 0.0f) continue;
            const bool same = std::fabs(large - g.extentSmall[a]) <= 0.5f;
            if (!same) ok = false;
            text += std::string(" ") + kAreas[a] + " " + Num(g.extentSmall[a]) + (same ? " = " : " != ") + Num(large);
        }
        std::fprintf(stdout, "[ui-readout] %s %s: content height in px, smallest vs largest values:%s\n", ok ? "PASS" : "FAIL", s.name.c_str(), text.c_str());
        std::fflush(stdout);
        if (ok) ++g.passed; else ++g.failed;
        char name[512];
        std::snprintf(name, sizeof(name), "%s/%02d_%s_largest.ppm", g.dir.c_str(), g.shot++, s.name.c_str());
        RequestScreenshot(name);
    }
    if (g.frame >= s.settle + 9) {
        g_readoutStress = 0;
        ++g.step;
        g.frame = 0;
        return;
    }
    ++g.frame;
}

void Start(Frame& f) {
    g.started = true;
    g.uiBase = &f.ui;
    if (const char* dir = std::getenv("VIZIOR_UI_TOUR")) {
        g.mode = kTour;
        g.dir = dir;
        g_collectControls = true;
        BuildTour();
    } else if (std::getenv("VIZIOR_UI_SELFTEST") != nullptr) {
        g.mode = kSelfTest;
        BuildChecks();
    } else if (const char* dir = std::getenv("VIZIOR_UI_READOUT_TEST")) {
        g.mode = kReadout;
        g.dir = dir;
        g_measureAreas = true;
        if (const char* v = std::getenv("VIZIOR_UI_READOUT_BREAK")) g_readoutWrapForTest = (v[0] != '0');
        BuildTour();
        std::fprintf(stdout, "[ui-readout] window %d x %d%s\n", f.windowWidth, f.windowHeight,
                     g_readoutWrapForTest ? ", NEGATIVE CONTROL: read-outs wrap" : "");
        std::fflush(stdout);
    }
}

} // namespace

bool UiTestActive() { return g.mode != kOff && !g.done; }

bool UiTestNozzleEditHeld() { return g.mode == kSelfTest && !g.done && g.holdNozzleEdit; }

const char* UiTestMenuToOpen() { return ((g.mode == kTour || g.mode == kReadout) && !g.done) ? g.menu : nullptr; }

void UiTestBeginFrame(Frame& f) {
    if (!g.started) Start(f);
    if (g.mode == kOff) return;
    // A few frames for the window and the dock layout to exist.
    static int warmup = 0;
    if (warmup < 8) { ++warmup; return; }
    if (g.mode == kTour) TourFrame(f);
    else if (g.mode == kReadout) ReadoutFrame(f);
    else SelfTestFrame(f);
}

void UiTestEndFrame(Frame&) {
}

} // namespace UI
