#pragma once
#include <cstdint>

struct MAC2D;
struct MACWater;
struct MACWater3D;
struct MACSmoke3D;
class SmokeRenderer;
struct MACCoupledSim;

struct SmokeRenderSettings;
struct WaterRenderSettings;
struct OverlaySettings;

namespace UI {

enum ActiveWorkspace {
    kWorkspaceSmoke2D = 0,
    kWorkspaceWater2D = 1,
    kWorkspaceSmoke3D = 2,
    kWorkspaceWater3D = 3,
    kWorkspaceCoupled = 4,
};

const char* ActiveWorkspaceLabel(int workspace);

struct Settings {
    // Playback
    bool  playing = true;
    int   activeWorkspace = kWorkspaceSmoke2D;

    // Painting solids
    bool  paintSolid = true;
    bool  eraseSolid = false;
    bool  circleMode = true;
    float brushRadius = 0.06f;
    float rectHalfSize = 0.06f;

    // Debug overlays
    bool  showDivOverlay  = false;
    bool  showVelOverlay  = false;
    bool  showVortOverlay = false;

    float divScale = 8.0f;
    float divAlpha = 0.75f;

    int   velStride = 6;
    float velScale  = 0.35f;

    float vortScale = 8.0f;
    float vortAlpha = 0.75f;

    // Adaptive dt (CFL)
    float dtMax = 0.02f;
    float dtMin = 0.001f;
    float cfl   = 0.9f;

    // Vorticity confinement strength
    float vortEps = 2.0f;

    // Advector debug
    float lastAdvectL2 = 0.0f;

    // 2D grid resolution (Smoke 2D / Water 2D / Coupled)
    int   sim2DNX = 160;
    int   sim2DNY = 160;
    int   windowWidth = 1480;
    int   windowHeight = 920;

    // Appearance
    int   themeMode = 0;            // 0=dark, 1=light
    float uiScale   = 0.80f;        // global UI scale applied via ScaleAllSizes + FontGlobalScale
    bool  showViewportHeaders = true;
    bool  showViewportHints   = true;

    // Rendering look (smoke)
    bool  useColorSmoke = false;
    float smokeAlphaGamma   = 0.70f;
    float smokeAlphaScale   = 1.00f;
    float tempColorStrength = 0.75f;
    float ageGrayStrength   = 0.65f;
    float ageDarkenStrength = 0.55f;
    float coreDarkStrength  = 0.75f;

    // Dissipation
    float smokeDissipation = 1.000f;
    float tempDissipation  = 0.990f;
    int   smoke2DPressureMGVCycles = 20;
    int   smoke2DPressureMGCoarseIters = 200;

    // Water
    bool  paintWater      = false;
    float waterAmount     = 0.20f;
    float waterDissipation= 1.000f;
    float waterGravity    = -9.8f;
    float waterAlpha      = 0.85f;
    float waterVelDamping = 0.0f;
    bool  waterOpenTop    = true;
    bool  showWaterView   = true;
    bool  showWaterParticles = false;

    // View display and volume-render resolution (display only; simulation resolution stays unchanged)
    float viewScale = 1.0f;
    float volumeRenderScale = 1.0f;   // native resolution: the 3D views render in well under a frame now
    float smoke3DViewportWidth = 0.0f;
    float smoke3DViewportHeight = 0.0f;
    float water3DViewportWidth = 0.0f;
    float water3DViewportHeight = 0.0f;
    bool  smoke3DThrottleRendering = true;
    float smoke3DRenderFPS = 10.0f;
    bool  water3DThrottleRendering = false;   // a rendered frame costs ~0.5 ms with the device volume path
    float water3DRenderFPS = 30.0f;

    bool  showCombinedView = true;
    float combinedWaterAlpha = 0.5f;   // water overlay strength
    bool  combinedShowParticles = true;

    // 3D smoke runtime mode and view.
    bool  useSmoke3D = false;
    bool  showSmoke3DView = true;
    bool  paintSmoke3D = true;
    int   smoke3DNX = 64;
    int   smoke3DNY = 64;
    int   smoke3DNZ = 48;
    int   smoke3DViewMode = 0;     // 0=volume, 1=slice
    float smoke3DViewYawDeg = 35.0f;
    float smoke3DViewPitchDeg = 18.0f;
    float smoke3DViewZoom = 1.15f;
    float smoke3DVolumeDensity = 1.0f;
    float smoke3DSourceDepth = 0.25f;
    int   smoke3DSliceAxis = 0;    // 0=XY, 1=XZ, 2=YZ
    int   smoke3DSliceIndex = 0;
    int   smoke3DDebugField = 0;   // 0=smoke,1=temp,2=pressure,3=divergence,4=speed
    int   smoke3DPressureIters = 120;
    int   smoke3DPressureMGVCycles = 16;
    int   smoke3DPressureMGCoarseIters = 80;
    int   smoke3DPressureSolverMode = 0; // 0=Multigrid, 1=RBGS, 2=Jacobi
    float smoke3DPressureOmega = 1.70f;
    float smoke3DPressureMGOmega = 1.40f;
    float smoke3DBuoyancyScale = 1.0f;
    float smoke3DGravity = 9.81f;
    float smoke3DVelDamping = 0.5f;
    float smoke3DViscosity = 1e-4f;
    float smoke3DSmokeDiffusivity = 0.0f;
    float smoke3DTempDiffusivity = 0.0f;
    bool  smoke3DOpenTop = true;
    float smoke3DSourceAmount = 0.20f;
    float smoke3DHeatAmount = 0.50f;
    float smoke3DSourceVelX = 0.0f;
    float smoke3DSourceVelY = 2.0f;
    float smoke3DSourceVelZ = 0.0f;

    // 3D water runtime mode and slice debug view.
    bool  useWater3D = false;
    bool  showWater3DView = true;
    int   water3DNX = 64;
    int   water3DNY = 64;
    int   water3DNZ = 48;
    int   water3DViewMode = 2;     // 0=volume, 1=slice, 2=surface (lit isosurface: the water look)
    int   water3DDisplayMode = 0;  // 0=overlay only, 1=particles only, 2=both
    bool  water3DShowLiquidParticles = true;  // particle display: liquid (yellow)
    bool  water3DShowAirParticles = true;     // particle display: air (white), two-phase
    bool  water3DAirSubmergedOnly = true;     // draw only air that has water above it (bubbles, plumes)
    int   water3DParticleDrawCount = 30000;   // particles drawn per frame in the overlay
    float water3DViewYawDeg = 35.0f;
    float water3DViewPitchDeg = 20.0f;
    float water3DViewZoom = 1.15f;
    float water3DVolumeDensity = 1.0f;
    float water3DSurfaceThreshold = 0.12f;
    float water3DSourceDepth = 0.5f; // used in volume/surface mode [0..1]
    int   water3DSliceAxis = 0;    // 0=XY, 1=XZ, 2=YZ
    int   water3DSliceIndex = 0;
    int   water3DDebugField = 0;   // 0=water,1=pressure,2=divergence,3=speed,4=level set (two-phase)
    int   water3DPressureIters = 200;
    int   water3DPressureMGVCycles = 200;
    int   water3DPressureMGCoarseIters = 80;
    int   water3DPressureSolverMode = 0; // 0=Multigrid, 1=RBGS, 2=Jacobi
    int   water3DBackendMode = 0;        // 0=Auto, 1=CPU, 2=CUDA
    bool  water3DUseAPIC = true;
    float water3DFlipBlend = 0.95f;
    float water3DPressureOmega = 1.70f;
    float water3DPressureMGOmega = 1.00f;
    bool  water3DDensityProjection = true;
    float water3DDensityRelaxTime = 0.08f;
    // Open top = outflow (particles that cross the top leave); closed = ceiling.
    bool  water3DOpenTop = false;
    int   water3DParticlesPerCell = 8;
    int   water3DMaxParticles = 4000000;
    float water3DViscosity = 1.0e-6f;
    int   water3DRelaxIters = 1;
    float water3DRelaxStrength = 0.45f;
    // MultiFLIP two-phase air (both backends).
    bool  water3DTwoPhase = false;
    float water3DAirDensity = 1.2f;
    float water3DSurfaceTension = 0.0f;
    bool  water3DVolumeControl = false;  // paper 3.5; off by default, see Params::twoPhaseVolumeControl
    // The 2026-11-05 energy fixes (Params::twoPhaseLiquidInterface + twoPhaseLiquidFaces,
    // twoPhasePhaseCoefficients, twoPhaseRefillLiquid): off / off / on restores the paper's rules.
    bool  water3DLiquidInterface = true;
    bool  water3DPhaseCoefficients = true;
    bool  water3DRefillLiquid = false;
    float water3DAirMaxSpeed = 0.0f;     // m/s, 0 = off (experimental, see Params::twoPhaseAirMaxSpeed)
    bool  water3DBrushAir = false;       // two-phase: the viewport brush injects air instead of water
    // Geyser: a strong upward air source at the bottom centre of the tank,
    // topped up every step while the timer runs (two-phase only).
    float water3DGeyserSpeed = 0.5f;     // m/s, upward (air flow ~ pi r^2 v: 0.5 m/s through a 4 cm sphere ~ 2.5 L/s)
    float water3DGeyserRadius = 0.04f;   // fraction of the smallest box side
    float water3DGeyserDuration = 1.0f;  // seconds of simulated time per press
    float water3DGeyserTimeLeft = 0.0f;  // runtime state, not a setting
    // Separate bubbles, not a continuous column: a column connected to the
    // source is a chimney in an incompressible model (air rushes through it
    // at Bernoulli speed, hundreds of m/s) and erupts; bubbles spaced more
    // than two diameters apart rise and burst one at a time.  0 = continuous.
    float water3DGeyserRate = 2.0f;      // bubbles per second
    float water3DGeyserEmitTimer = 0.0f; // runtime state
    float water3DAirBrushRate = 3.0f;    // bubbles per second while the air brush is held (0 = every frame)
    float water3DAirBrushTimer = 0.0f;   // runtime state
    float water3DSourceVelX = 0.0f;
    float water3DSourceVelY = 0.0f;
    float water3DSourceVelZ = 0.0f;

    // Offline bake / export.
    bool  offlineBakeAutoEncodeVideo = true;
    bool  offlineBakeKeepImageSequence = true;
    bool  offlineBakeIncludeParticles = true;
    bool  offlineBakeUseCurrentState = false;
    bool  offlineBakeInjectSource = true;
    int   offlineBakeWidth = 1920;
    int   offlineBakeHeight = 1080;
    int   offlineBakeFrameCount = 240;
    int   offlineBakeVideoFPS = 30;
    int   offlineBakeSimStepsPerFrame = 4;
    int   offlineBakeWorkspace = kWorkspaceSmoke3D;
    int   offlineBakeWarmupSteps = 24;
    int   offlineBakeSourceDurationFrames = 240;
    float offlineBakeFixedDt = 1.0f / 120.0f;
    float offlineBakeSourcePosX = 0.50f;
    float offlineBakeSourcePosY = 0.12f;
    float offlineBakeSourcePosZ = 0.50f;
    float offlineBakeSourceRadius = 0.14f;
    float offlineBakeSmokeAmount = 0.60f;
    float offlineBakeHeatAmount = 1.20f;
    float offlineBakeWaterAmount = 0.20f;
    float offlineBakeSourceVelX = 0.0f;
    float offlineBakeSourceVelY = 3.0f;
    float offlineBakeSourceVelZ = 0.0f;
    char  offlineBakeOutputDir[512] = "offline_bakes/latest";
    char  offlineBakeFramePrefix[64] = "frame";
    char  offlineBakeVideoFile[128] = "preview.mp4";
    bool  offlineBakeRunning = false;
    int   offlineBakeCurrentFrame = 0;
    char  offlineBakeStatus[512] = "Idle";
};

struct Probe {
    bool  has = false;
    int   i = 0, j = 0;
    float smoke = 0.0f;
    float div   = 0.0f;
    float u     = 0.0f;
    float v     = 0.0f;
    float speed = 0.0f;
};

struct Actions {
    bool resetRequested = false;
    bool resetSmoke3DRequested = false;
    bool applySmoke3DGridRequested = false;
    bool resetWater3DRequested = false;
    bool applyWater3DGridRequested = false;
    bool dropWaterTextRequested = false;
    bool applyGrid2DRequested = false;
    bool applyWindowResolutionRequested = false;
    bool startOfflineBakeRequested = false;
    bool cancelOfflineBakeRequested = false;
};

void BuildRenderSettings(const Settings& ui,
                         SmokeRenderSettings& outSmoke,
                         OverlaySettings& outOverlay);

void BuildWaterRenderSettings(const Settings& ui,
                              WaterRenderSettings& outWater);

Actions DrawAll(MAC2D& sim,
                MACWater& water,
                MACWater3D& water3D,
                MACSmoke3D& smoke3D,
                MACCoupledSim& coupled,
                SmokeRenderer& renderer,
                SmokeRenderer& water3DRenderer,
                SmokeRenderer& smoke3DRenderer,
                SmokeRenderer& coupledRenderer,
                Settings& ui,
                Probe& probe,
                int NX, int NY,
                int windowWidth, int windowHeight);

bool ConsumeSaveLayoutRequest();
bool ConsumeResetLayoutRequest();

void ApplyViziorTheme(int themeMode = 0);

}
