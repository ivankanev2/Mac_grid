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

// Range of the Water 3D "Box size (m)" setting (Settings::water3DBoxSize).
constexpr float kWater3DBoxSizeMin = 0.01f;
constexpr float kWater3DBoxSizeMax = 100.0f;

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
    // Frame rate cap of the viewer in frames per second (Settings > Window; VIZIOR_FPS_CAP sets it at
    // start-up); 0 = no cap.  It only paces the drawing: the simulation follows the wall clock either way.
    int   fpsCap = 144;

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
    // "Box size (m)": length in metres of the longest side of the Water 3D
    // grid, solid borders included, so cell size = box size / longest grid
    // side.  Applied with the grid (Apply / Reset).  1 m is the box the
    // solver's numerical constants were tuned in (they follow the box, see
    // MACWater3D::Params::referenceBoxSize).
    float water3DBoxSize = 1.0f;
    // "Tank in metres" (plan row 3, 2026-11-11): instead of grid counts and a
    // box size, the inner size of the tank (inside the solid walls) in metres
    // and a cell size; the grid counts follow with the walls added outside
    // (MACWater3D::gridForTank), so the same tank can be run at two cell
    // sizes and keeps its interior.  Off by default (the grid-count path).
    // Sizes of 0 are filled from the current grid when the mode is turned on.
    bool  water3DTankMode = false;
    float water3DTankWidth = 0.0f;    // m, x
    float water3DTankHeight = 0.0f;   // m, y
    float water3DTankDepth = 0.0f;    // m, z
    float water3DCellSizeMM = 0.0f;   // mm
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
    bool  water3DSparseDrops = true;     // surface / volume view: water too sparse for the surface is drawn as drops (display only)
    int   water3DSparseDropsShown = 0;   // read-out: drops drawn in the last frame
    int   water3DSparseDropsFound = 0;   // ... and sparse particles found (drawn up to kWater3DSparseDropCap)
    float water3DSparseDropsMs = 0.0f;   // ... and the time the query and the drawing took (ms)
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
    float water3DFlipBlend = 0.95f;          // kept per water3DFlipBlendRefTime (Params::flipBlend)
    float water3DFlipBlendRefTime = 0.01f;   // s, Params::flipBlendRefTime (0 = per step)
    // Row 1 switches of 2026-11-11 (Params::pressureMGKeepSurface,
    // pressureFlexibleCG, viscosityWallOnFace) and the viscosity convergence
    // of row 3 (Params::viscosityConverge); all on by default.
    bool  water3DMGKeepSurface = true;
    bool  water3DFlexibleCG = true;
    bool  water3DViscWallOnFace = true;
    bool  water3DViscConverge = true;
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
    // Closed air pockets keep their volume (Params::twoPhasePocketVolume,
    // twoPhasePocketRelaxTime in seconds in the 1 m reference box, twoPhasePocketMinCells).
    bool  water3DPocketVolume = true;
    float water3DPocketRelaxTime = 0.02f;
    float water3DPocketMinCells = 32.0f;
    float water3DAirMaxSpeed = 0.0f;     // m/s, 0 = off (experimental, see Params::twoPhaseAirMaxSpeed)
    bool  water3DBrushAir = false;       // two-phase: the viewport brush injects air instead of water
    // Geyser: a strong upward air source at the bottom centre of the tank,
    // topped up every step while the timer runs (two-phase only).
    float water3DGeyserSpeed = 0.5f;     // m/s, upward (air flow ~ pi r^2 v: 0.5 m/s through a 4 cm sphere, the default radius in a 1 m box, ~ 2.5 L/s)
    // Sphere radius in metres (until 2026-11-11 a fraction 0.04 of the
    // smallest box side, which is 0.03 m for the default 64 x 64 x 48 grid
    // in a 1 m box: the same sphere there).
    float water3DGeyserRadiusM = 0.03f;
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
    float water3DSourceVelX = 0.0f;   // m/s
    float water3DSourceVelY = 0.0f;   // m/s
    float water3DSourceVelZ = 0.0f;   // m/s
    // Nozzle emitter (plan row 4, 2026-11-12; MACWater3D::EmitterSpec): a tap,
    // bottle mouth or pipe end with an exact flow rate, in tank metres.  The
    // brush and the geyser stay as interactive tools (they top cells up and
    // do not hold a flow rate); the emitter is the measured source.
    bool  water3DEmitterOn = false;        // the emitter exists (its nozzle body is in the tank)
    bool  water3DEmitterFlowing = true;    // tap open; off: no flow, the body stays
    bool  water3DEmitterAir = false;       // air nozzle (two-phase only)
    int   water3DEmitterShape = 0;         // 0 circle, 1 rectangle, 2 slot
    int   water3DEmitterProfile = 0;       // 0 plug, 1 parabolic (laminar), 2 power law 1/7 (turbulent)
    float water3DEmitterDiameterMM = 8.0f;
    float water3DEmitterWidthMM = 20.0f;   // rectangle / slot, along the width axis (x unless the stream is along x: z)
    float water3DEmitterHeightMM = 4.0f;   // rectangle; slot: the gap
    bool  water3DEmitterUseFlowRate = true;   // the flow rate is given (else the mean speed)
    float water3DEmitterFlowLps = 0.05f;   // L/s
    float water3DEmitterSpeed = 1.0f;      // m/s, mean speed
    float water3DEmitterPos[3] = {-1.0f, -1.0f, -1.0f};   // m, tank coordinates; < 0: top centre (water) / floor centre (air)
    int   water3DEmitterDirection = 0;     // 0 down, 1 up, 2 +x, 3 -x, 4 +z, 5 -z, 6 custom
    float water3DEmitterDir[3] = {0.0f, -1.0f, 0.0f};    // custom direction
    bool  water3DEmitterBC = true;         // inflow boundary (nozzle body, prescribed faces, divergence source)
    float water3DEmitterPipeMM = 0.0f;     // pipe wall ahead of the opening, mm (0 = none)
    // Runtime state: a geometry control of the nozzle (size, position, direction, pipe) is being dragged.
    // The main loop sends the nozzle to the solver when the control is released, not on every frame of the
    // drag: each change rebuilds the nozzle body and the solver removes the liquid inside it.
    bool  water3DEmitterEditing = false;
    // The nozzle's size and flow have not been set by the user (no slider moved, no VIZIOR_WATER3D_EMITTER_MM /
    // _LPS / _SPEED): they follow the active tank (UI::AutoEmitterDefaults: about 5 cells across, a mean speed
    // of 1 m/s x sqrt(box size / 1 m)).  Any explicit value turns this off and is kept as given.
    bool  water3DEmitterAuto = true;
    // Start scene of the Water 3D tank (Inspector > Scene; VIZIOR_WATER3D_SCENE sets it): 0 empty tank,
    // 1 dam break, 2 pool, 3 bubble, 4 bottle (the last two are two-phase test scenes).  Seeded whenever
    // the workspace (re)starts, like the environment variable was before 2026-11-12.
    int   water3DScene = 0;
    int   water3DSceneRunning = 0;         // runtime state: the scene the running tank was started with
    // Solid in the Water 3D tank (plan row 5; Inspector > Scene; VIZIOR_WATER3D_SOLID=glass|pipe|sphere|box):
    // 0 none, 1 glass on the floor, 2 pipe, 3 sphere, 4 tilted box (MACWater3D::solidPreset, sized by the tank,
    // SDF solids with cut cells), set up at every (re)start like the start scene.
    int   water3DSolid = 0;
    int   water3DSolidRunning = 0;         // runtime state: the solid the running tank was started with
    // Runtime state for the status bar: simulated time of the active workspace since its last restart, s
    // (Water 3D shows the solver's own clock, MACWater3D::simulatedTime).
    double simTime = 0.0;
    // Runtime state for the status bar: simulated seconds per second of wall time over the last half second
    // of playing (1 = real time at simulation speed 1; under 1 the picture is slow motion); < 0: not known.
    float simRealTimeRatio = -1.0f;

    // Offline bake / export.
    bool  offlineBakeAutoEncodeVideo = true;
    bool  offlineBakeKeepImageSequence = true;
    bool  offlineBakeIncludeParticles = true;
    bool  offlineBakeUseCurrentState = false;
    // Water 3D, not from the live state: bake the workspace as set up in the Inspector (start scene, tank,
    // fluid, two-phase, top, nozzle, geyser) with the solver's time step rule, a frame every
    // offlineBakeFrameMs of simulated time.  Off: the older procedural hidden scene (sphere source, closed
    // top, fixed step).  The other workspaces always use the procedural scene.
    bool  offlineBakeAsSetUp = true;
    float offlineBakeFrameMs = 1000.0f / 30.0f;   // ms of simulated time per frame (workspace as set up)
    bool  offlineBakeInjectSource = true;
    int   offlineBakeWidth = 1920;
    int   offlineBakeHeight = 1080;
    int   offlineBakeFrameCount = 240;
    int   offlineBakeVideoFPS = 30;
    int   offlineBakeSimStepsPerFrame = 4;
    int   offlineBakeWorkspace = kWorkspaceSmoke3D;
    // The bake's workspace follows the active workspace until one is picked in the Bake window (the Workspace
    // list there, or the tick "Follow the active workspace" taken off).  An explicit choice is kept.
    bool  offlineBakeWorkspaceAuto = true;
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
    // Water 3D bake: where the fixed step is outside the solver's time step
    // rule (written by the bake, shown under the status; empty = inside).
    char  offlineBakeDtWarning[640] = "";
};

// Nozzle guards (2026-11-12, UI side: the solver takes what it is given).  A user dragged the diameter of a
// 2 L/s nozzle down to 5 mm: 102 m/s through a third of a cell, and the pool "exploded".  The viewer therefore
// never sends the solver an opening under kEmitterMinCellsAcross cells across its narrowest side, nor a mean
// speed above kEmitterMaxMeanSpeed (in flow-rate mode the flow rate is limited to that speed x the opening).
// Values inside the limits are passed on unchanged (the VIZIOR_WATER3D_EMITTER_* switches give the same
// emitter as before); outside them the limited value is applied and the panel says so.
constexpr float kEmitterMinCellsAcross  = 2.0f;    // smallest opening that is applied, in cells
constexpr float kEmitterWarnCellsAcross = 4.0f;    // under this the opening is shown as a warning (coarse stream)
constexpr float kEmitterMaxMeanSpeed    = 20.0f;   // m/s, largest mean speed that is applied (top of the speed slider)

struct EmitterGuard {
    float diameterMM = 0.0f;        // applied sizes, mm
    float widthMM = 0.0f;
    float heightMM = 0.0f;
    float flowLps = 0.0f;           // applied flow rate, L/s (flow-rate mode)
    float speed = 0.0f;             // applied mean speed, m/s (mean-speed mode)
    float areaM2 = 0.0f;            // area of the applied opening
    float cellsAcross = 0.0f;       // narrowest side of the applied opening / cell size
    float meanSpeed = 0.0f;         // mean speed of what is applied, m/s
    float wantedCellsAcross = 0.0f; // of the opening as set
    float wantedMeanSpeed = 0.0f;   // of the flow and opening as set, before the limits
    bool  sizeLimited = false;
    bool  flowLimited = false;
};
// What the main loop sends to the solver's emitter for the nozzle settings in `ui` at this cell size (m).
EmitterGuard GuardEmitter(const Settings& ui, float cellSize);

// Default nozzle for the active tank, while Settings::water3DEmitterAuto is on: an opening of about
// kEmitterAutoCellsAcross cells (rounded to a tidy number of mm) and the flow rate that gives a mean speed of
// kEmitterAutoSpeed x sqrt(box size / 1 m) (Froude scaling: 1 m/s in the 1 m box).  Writes the size, flow rate
// and speed settings; does nothing once the user has set one of them.
constexpr float kEmitterAutoCellsAcross = 5.0f;
constexpr float kEmitterAutoSpeed = 1.0f;          // m/s in a 1 m box
void AutoEmitterDefaults(Settings& ui, float cellSize, float boxSize);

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

// Start scenes of the Water 3D tank: Settings::water3DScene <-> the names of VIZIOR_WATER3D_SCENE
// ("" for the empty tank; an unknown name is the empty tank).
const char* Water3DSceneName(int scene);
int Water3DSceneFromName(const char* name);
const char* Water3DSolidName(int solid);        // MACWater3D::solidPreset names ("" for none)
int Water3DSolidFromName(const char* name);

// UI test hooks (VIZIOR_UI_TOUR, VIZIOR_UI_SELFTEST; UI/ui_selftest.cpp): a frame to save as PPM after
// it has been rendered (nullptr: none), and a request to close the window.
const char* ConsumeScreenshotRequest();
bool ConsumeQuitRequest();

void ApplyViziorTheme(int themeMode = 0);

}
