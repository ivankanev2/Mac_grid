#pragma once
#include <functional>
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
    // Smooth display (2026-11-28): on the graphics card the simulation step runs in time slices between the frames
    // (src/main.cpp, StepCoroutine), so the window draws 60 frames a second whatever a step costs.  Display only:
    // the step is the same.  water3DStepInFlight: set by the frame loop while a step is suspended (the panels then
    // draw from what they fetched last and do not ask the solver for fields).
    bool  water3DSmoothDisplay = true;
    bool  water3DStepInFlight = false;
    // Real-time preview (2026-11-28, off by default; VIZIOR_WATER3D_PREVIEW=1): on restart the Water 3D tank is
    // built with cells twice the set size (an eighth of the cells and particles), so the simulation keeps up with
    // the clock.  Viewer only and not for data: a bake of the workspace as set up ignores it, a bake of the live
    // simulation is refused while it runs.  water3DPreviewRunning: the running tank was built that way (read-out).
    bool  water3DPreview = false;
    bool  water3DPreviewRunning = false;
    // The preview's steps (2026-12-04, the user's decision after the measurement; VIZIOR_WATER3D_PREVIEW_STEPS=1 = off):
    // while the preview runs, the step rule lets the fastest water cross twice the set cells per step (CFL x 2, at most
    // 2 cells).  Measured in the rig at 4 mm, 0.2 L/s (reports/sim-overhaul-2026-12/preview-two-cell-steps-2026-12-04.md):
    // 1.7 times fewer steps (fill 0.64 -> 1.05 x real time, filled 0.45 -> 0.73 x, solver alone); level, volume, front,
    // wakes, pool roughness and speed kicks within the scatter of the one-cell preview; jets land 1.2 mm shorter, the
    // front's tip about 0.1 s early.  A NUMERICAL SETTING (time integration).  Never in a bake or in Water3DRun.
    bool  water3DPreviewTwoCellSteps = true;
    // cells the fastest water may cross per step in the step rule (MACWater3D::timeStepLimits' cfl): the CFL setting, or
    // the preview's doubled one
    float water3DStepCells() const {
        if (!(water3DPreviewRunning && water3DPreviewTwoCellSteps)) return cfl;
        return (2.0f * cfl < 2.0f) ? 2.0f * cfl : 2.0f;
    }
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
    // 5 channel (plan steps 6-9: the 500 x 100 x 100 mm channel with three plates, full of water, inlet 0.2 L/s on
    // the left face, outlet on the right, ink ports on the inlet; picking it sets the tank, UI::ApplyChannelTank).
    // 6 rig (2026-11-29, the user's CAD: the channel turned 90 degrees, holes in the left wall, plates on vertical pins,
    // a low right wall; picking it sets the tank, UI::ApplyRigTank; Water3DSetup::seedRig).
    int   water3DScene = 0;
    int   water3DSceneRunning = 0;         // runtime state: the scene the running tank was started with
    // Live inflow (2026-11-29, Inspector > Sources > Inlet; Water3DSetup::applyInflowControl): the channel's and the rig's
    // flow rate, changed while the scene runs along a 1 s half cosine.  The channel's default is its tested 0.2 L/s
    // (Water3DSetup::kChannelInletLps); VIZIOR_WATER3D_INLET_LPS sets it at start-up.
    float water3DChannelLps = 0.2f;        // L/s
    float water3DRigLps = 0.2f;            // L/s, the sum over the holes (VIZIOR_WATER3D_RIG_LPS)
    // The rig's set-up (applied on restart; Inspector > Scene > Rig; VIZIOR_WATER3D_RIG_* / Water3DRun --set RIG_*).
    int   water3DRigMode = 0;              // 0 start empty (open trough, gravity, fills through the holes), 1 start full (lid, full, out through the notch),
                                           // 2 start filled (open trough at rest up to the notch's sill: start empty without the 20 s of filling)
    int   water3DRigInlet = 1;             // inlet plate: 0 one large hole, 1 four in a row, 2 five (3 over 2), 3 eight (4 over 4)
    float water3DRigHoleMM = 0.0f;         // hole diameter, mm (0 = the plate's own)
    float water3DRigContraction = 1.0f;    // jet area / hole area (1: the jet fills the hole; a sharp-edged hole in a thin plate contracts to about 0.62)
    // The outlet (the user's drawing of 2026-11-29): the right wall stands to the full height with a rectangular notch cut
    // into its top edge, centred; the water leaves only through the notch.
    float water3DRigNotchWMM = 80.0f;      // the notch's width, mm (the user's number)
    float water3DRigNotchDMM = 25.0f;      // the notch's depth from the wall's top edge, mm (the user's number)
    float water3DRigSillMM = 75.0f;        // the notch's lower edge (sill) above the inner floor, mm (estimate: the floor's thickness is not given)
    float water3DRigPlateXMM[3] = {135.0f, 215.0f, 235.0f};   // pins of plates A, B, C along the trough, mm from the inlet wall
    float water3DRigPlateDeg[3] = {120.0f, 120.0f, 60.0f};    // angle of each plate from the downstream direction, degrees (90 = straight across)
    bool  water3DRigPins = true;           // the round pins at the plates' feet are solids (10 mm)
    int   water3DRigFriction = -1;         // walls and solids hold the water (no-slip): -1 the mode's default, 0 free slip, 1 no-slip
    // The solver's recipe for the scene (2026-12-03, bug scan P2-V1; applied on restart by Water3DSetup::applyRecipe).  The live
    // view, its bake and Water3DRun start through the same function, so they run the same solver; before, these were options of
    // Water3DRun only and the viewer's rig ran the plain solver whatever a clip had used.
    int   water3DSolverFixes = -1;         // the solver fixes (after plan step 14) and, at a free surface, their free-surface set:
                                           // -1 the scene's default (on where the box is full of water), 0 off, 1 on (FIXES; --solver-fixes)
    bool  water3DFilm = false;             // the floor's film model, card only (FILM; --film 1)
    float water3DFilmAngleDeg = 30.0f;     // its dry-edge contact angle, degrees; 0 = no edge force (FILM_ANGLE; --film-angle)
    bool  water3DFilmEdgeBrake = false;    // the dry edge also brakes an advancing edge (FILM_BRAKE; --param filmEdgeBrake=1)
    float water3DFilmUntilS = -1.0f;       // > 0: the film model off and the box walls no-slip from this simulated time on (FILM_UNTIL; --film-until)
    float water3DRigAirMM = 0.0f;          // open air above the rim instead of the lid, mm; card only (RIG_AIR_MM; --rig-air-mm)
    float water3DRigFillMM = 0.0f;         // > 0: the trough starts at rest filled to this height, mm (RIG_FILL_MM; --rig-fill-mm)
    bool  water3DRigStraightenerLate = false;   // test device: the straightener added after the water, as before 2026-12-03 (RIG_STRAIGHTENER_LATE)
    int   water3DSurfaceSet = -1;          // the pool's surface (SURFACE; --surface-set).  -1 (not given): the recipe's own, which is 2 with
                                           // the solver fixes at a free surface and 0 otherwise (the user's decision of 2026-12-04).
                                           // 0 none (the set before), 1 no transfer compensation in the top 8.5 mm at all air, 2 that +
                                           // surface tension as a pressure jump (card only), 3 surface tension alone.  Bug scan IZ1
    float water3DSurfaceTensionStep = 0.0f;   // with 2 or 3: the surface tension's step factor (SURFACE_STEP; 0 = not given: 0.94 at
                                              // cells of 2 mm and coarser, the solver's 0.235 at finer ones; Water3DSetup::kSurfaceStepCoarse)
    char  water3DParamOverrides[768] = ""; // solver settings by name, "name=value;name=value", applied last (PARAM; --param)
    bool  water3DFilmUntilDone = false;    // runtime: FILM_UNTIL has acted in this run
    char  water3DRecipeRefused[256] = "";  // runtime: why the last start's recipe was refused (empty = it was applied)
    char  water3DFaultText[320] = "";      // runtime: why the simulation stopped (MACWater3D::fault; empty = it runs); cleared by a restart
    // Dye per hole (live; with the Dye switch, off by default: the rig fills with clear water, the dye is switched on when
    // wanted): on / off and the colour (0 red, 1 green, 2 white) of each hole, or one colour for every hole.
    bool  water3DRigDyeHole[8] = {true, true, true, true, true, true, true, true};
    int   water3DRigDyeColour[8] = {0, 1, 0, 1, 0, 1, 0, 1};
    bool  water3DRigDyeOneColour = false;  // every dyed hole the colour below (VIZIOR_WATER3D_RIG_DYE_COLOUR=C)
    int   water3DRigDyeColourAll = 0;
    // Dye ports on the plates (plan step 62, 2026-12-01; live, off by default, a switch of its own next to the holes' Dye):
    // tracer dye born in a small box beside each plate's free edge at a set rate, marking the plate's vortices; passive (no
    // water is added).  Water3DSetup::rigPlateDyePorts builds the ports from these; Water3DRun --plate-dye fills them too.
    bool  water3DRigPlateDyeOn = false;            // VIZIOR_WATER3D_RIG_PLATE_DYE=MASK (e.g. 111: on, plates A B C)
    bool  water3DRigPlateDyePlate[3] = {true, true, true};   // per plate A, B, C
    int   water3DRigPlateDyeWhere = 1;             // bits: 1 tip (just beyond the free edge), 2 up (upstream face), 4 down (lee face)
    float water3DRigPlateDyeYLoMM = 6.0f;          // the port's height range over the floor, mm (a line of holes)
    float water3DRigPlateDyeYHiMM = 80.0f;
    float water3DRigPlateDyeSizeMM = 2.0f;         // the port's size across, mm
    float water3DRigPlateDyeRate = 0.5f;           // mL/min of water dyed at full strength per mm of port height
    int   water3DRigPlateDyeColour[3] = {0, 1, 2}; // per plate: 0 red, 1 green, 2 white
    float water3DRigPlateDyeStartS = 0.0f;         // open from (s; Water3DRun --plate-dye-start)
    float water3DRigPlateDyePulseOnS = 0.0f;       // pulsed bleed, on / off (s; both > 0; Water3DRun --plate-dye-pulse)
    float water3DRigPlateDyePulseOffS = 0.0f;
    // Flow straightener (plan step 61, 2026-12-01; viewer switch 2026-12-03; off by default, applied on restart): a solid baffle
    // across the trough that the jets hit, then a perforated plate from the floor to the rim, between the inlet wall and plate A
    // (SDF boxes with the plates' wall friction; not part of the user's CAD).  Water3DSetup::rigStraightenerSpecs builds it from
    // these; Water3DRun --rig-straightener 1 and --straight-* fill them (the same defaults).
    bool  water3DRigStraightener = false;          // VIZIOR_WATER3D_RIG_STRAIGHTENER=1
    float water3DRigStraightBaffleXMM = 21.0f;     // the baffle's upstream face, mm from the inlet wall (0: no baffle)
    float water3DRigStraightBaffleLoMM = 21.0f;    // its bottom and top edge over the floor, mm
    float water3DRigStraightBaffleHiMM = 67.0f;
    float water3DRigStraightPlateXMM = 57.0f;      // the perforated plate's upstream face, mm (0: no plate)
    float water3DRigStraightHoleMM = 12.0f;        // its square holes, mm
    float water3DRigStraightBarMM = 4.0f;          // the bars between the holes, mm
    float water3DRigStraightThickMM = 4.0f;        // baffle and plate thickness along the flow, mm
    float water3DRigStraightOffsetMM = 1.0f;       // the hole pattern's shift from the front wall and the floor, mm
    // Runtime state (not settings): the rig as started (Water3DSetup::rigSignature, for "not applied yet"), its mode,
    // and the inflow ramp (Water3DSetup::applyInflowControl): the rate the scene's emitters were built at, and the ramp
    // from one rate to the next.
    float water3DRigRunningSig[36] = {};      // kWater3DRigSigLen (16 before the straightener, 25 before the recipe, 34 before the surface set)
    int   water3DRigModeRunning = -1;
    bool  water3DRigStraightenerRunning = false;   // the running rig was started with the straightener (Water3DSetup::addRigStraightener)
    float water3DInflowBuiltLps = 0.0f;
    float water3DInflowFromLps = 0.0f;
    float water3DInflowToLps = 0.0f;
    double water3DInflowRampStart = 0.0;
    // Ink in the viewer (2026-11-27; the solver's ink of plan step 9, MACWater3D::inkPorts): only in the channel
    // scene (the only one with an inlet), single phase.  A pure colour carried by the particles; the solver never
    // reads it.  Off = the ports stop emitting, the ink already in the water stays and leaves through the outlet.
    bool  water3DInkOn = true;             // the ports emit (Inspector > Sources > Ink; VIZIOR_WATER3D_INK=0|1)
    bool  water3DInkPortOn[4] = {true, true, true, true};   // the four ports of Water3DRun, 20 / 40 / 60 / 80 mm high
    bool  water3DInkShow = true;           // inked particles drawn as coloured points (Inspector > View; VIZIOR_WATER3D_INK_SHOW)
    int   water3DInkPortKind = 1;          // the ports: 0 streaks (4 x 4 mm), 1 sheets (full depth, 8 mm tall), 2 stripes (the whole
                                           // inlet face in full-depth layers of alternating colour); VIZIOR_WATER3D_INK_KIND
    float water3DInkStripeMM = 10.0f;      // stripes: height of one layer, mm (VIZIOR_WATER3D_INK_STRIPE_MM)
    bool  water3DInkSlab = true;           // draw only the ink in a slab of the depth (VIZIOR_WATER3D_INK_SLAB=0|1)
    float water3DInkSlabMM = 10.0f;        // slab thickness, mm (VIZIOR_WATER3D_INK_SLAB_MM)
    float water3DInkSlabCentre = 0.5f;     // slab centre as a fraction of the depth (0 = the wall at z = 0)
    float water3DInkPointPx = 1.5f;        // radius of an ink point, px (a dark rim from 2.2 px)
    float water3DInkDrawMs = 0.0f;         // read-out: time to draw the plates and the ink points, ms
    int   water3DInkShown = 0;             // read-out: inked particles drawn in the last frame
    int   water3DInkFound = 0;             // read-out: inked particles at the last particle download
    float water3DInkSyncMs = 0.0f;         // read-out: time of the last particle download + ink scan, ms
    // Dye in the viewer (2026-11-27; MACWater3D::dyeEnabled, Sim/Water3D/water3d_dye_core.h): a smooth colour field on a
    // grid finer than the water's, carried by the water's projected velocity; the channel scene only, single phase.
    // The flow never reads it.  Inspector > Sources > Dye (all of its controls in that one group).
    bool  water3DDyeOn = false;            // the dye is carried and the inlet paints it (VIZIOR_WATER3D_DYE=0|1)
    int   water3DDyePortKind = 2;          // layout: 2 stripes, anything else lines (Water3DSetup::channelDyeLines; VIZIOR_WATER3D_DYE_KIND=lines|stripes)
    int   water3DDyeLines = 4;             // lines: how many (1-4), full-depth sheets 8 mm tall, evenly spaced (VIZIOR_WATER3D_DYE_LINES)
    float water3DDyeStripeMM = 10.0f;      // stripes: height of one layer, mm (VIZIOR_WATER3D_DYE_STRIPE_MM)
    // jets (2026-11-28, water3DDyePortKind 3): round ports in `water3DDyeLines` rows, `water3DDyeJetsAcross` per row across the depth
    int   water3DDyeJetsAcross = 3;        // ports of a row across the depth, 1-4 (VIZIOR_WATER3D_DYE_JETS=ROWS,ACROSS)
    float water3DDyeJetMM = 8.0f;          // diameter of a jet's round port, mm (VIZIOR_WATER3D_DYE_JET_MM)
    int   water3DDyeFactor = 2;            // dye cells per water cell along each axis, 1 or 2; a change clears the dye (VIZIOR_WATER3D_DYE_FACTOR)
    // Realistic dye (2026-11-28): the scheme, the tracers per dye cell and axis, and pulsed injection.
    int   water3DDyeScheme = 1;            // 1 tracer particles (no numerical blur; default), 0 the grid field of 2026-11-27; a change clears the dye (VIZIOR_WATER3D_DYE_SCHEME=tracers|grid)
    int   water3DDyeTracers = 2;           // tracers per dye cell along each axis (1-3: 1, 8 or 27 per cell); a change clears the dye (VIZIOR_WATER3D_DYE_TRACERS)
    bool  water3DDyePulsed = false;        // the inlet's dye in pulses instead of steadily (VIZIOR_WATER3D_DYE_PULSE=ON,OFF switches it on)
    float water3DDyePulseOn = 0.5f;        // s of dye
    float water3DDyePulseOff = 0.5f;       // s without, repeating
    int   water3DDyeColours = 3;           // colours of the layout: 3 = white, green, red from the top down; 2 = green, red (VIZIOR_WATER3D_DYE_COLOURS; Water3DRun's default is 2)
    bool  water3DDyeShow = true;           // the dye drawn over the image as a coloured picture (VIZIOR_WATER3D_DYE_SHOW)
    bool  water3DDyeSlab = false;          // false (default since 2026-11-28): the dye as a volume through the whole depth; true: only a slab of the depth (VIZIOR_WATER3D_DYE_SLAB)
    float water3DDyeSlabMM = 10.0f;        // slab thickness, mm (VIZIOR_WATER3D_DYE_SLAB_MM)
    float water3DDyeSlabCentre = 0.5f;     // slab centre as a fraction of the depth (0 = the wall at z = 0)
    float water3DDyeOpacity = 0.9f;        // slab: opacity where the slab is full of dye
    float water3DDyeVolumeOpacity = 0.7f;  // volume: opacity of 10 mm of full dye along the line of sight (VIZIOR_WATER3D_DYE_DENSITY)
    bool  water3DDyeShade = true;          // volume: the dye lit from above (darker where its surface faces away), for depth
    float water3DDyeRenderMs = 0.0f;       // read-out: time to draw the dye and the plates into their image, ms
    bool  water3DDyeVolumeDrawn = false;   // read-out: the last frame drew the dye with the 3D pass (else the flat picture)
    float water3DDyeFetchMs = 0.0f;        // read-out: time to make and fetch the dye picture, ms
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
    bool clearWater3DInkRequested = false;   // Inspector > Sources > Ink > "Clear ink" (Water3DSetup::clearInk)
    bool clearWater3DDyeRequested = false;   // Inspector > Sources > Dye > "Clear dye" (MACWater3D::clearDye)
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
// The channel scene (Settings::water3DScene 5, "channel"): the start scene that has an inlet (and so ink).
constexpr int kWater3DSceneChannel = 5;
// The rig (Settings::water3DScene 6, "rig", 2026-11-29): holes in the left wall, vertical plates, a notched outlet wall; dye per hole.
constexpr int kWater3DSceneRig = 6;
constexpr int kWater3DSceneCount = 7;
constexpr int kWater3DRigSigLen = 36;   // Settings::water3DRigRunningSig (16 + the straightener's 9 + the recipe's 9 + the surface set's 2)
// A scene whose inlet paints dye (the channel and the rig): the dye's panels and pictures are on there.
inline bool Water3DSceneHasDye(int scene) { return scene == kWater3DSceneChannel || scene == kWater3DSceneRig; }
// The rig's tank (Water3DSetup::kRigTroughMM + kRigWeirThickMM + kRigChamberMM long, 100 x 100 mm, 2 mm cells, closed top).
constexpr const char* kRigTankText = "0.526,0.1,0.1";
constexpr const char* kRigCellMMText = "2";
void ApplyRigTank(Settings& ui);
// The 3D view's camera for the rig (2026-11-29): 0 from above (the default for the rig: the plates stand vertically, their
// eddies turn about vertical axes, the way the rig will be filmed), 1 from the side through the front wall, 2 the 3/4 view.
void SetWater3DRigCamera(Settings& ui, int view);
// The channel's tank, the one tools/water3d_run.cpp --scene channel uses (TANK / CELL_MM start options): inner
// 500 x 100 x 100 mm (300 mm until 2026-11-24), 2 mm cells, closed top.
constexpr const char* kChannelTankText = "0.5,0.1,0.1";
constexpr const char* kChannelCellMMText = "2";
// Sets the tank settings to the channel's (tank in metres, the size and cell above, closed top, no solid preset).
void ApplyChannelTank(Settings& ui);
const char* Water3DSolidName(int solid);        // MACWater3D::solidPreset names ("" for none)
int Water3DSolidFromName(const char* name);

// UI test hooks (VIZIOR_UI_TOUR, VIZIOR_UI_SELFTEST; UI/ui_selftest.cpp): a frame to save as PPM after
// it has been rendered (nullptr: none), and a request to close the window.
const char* ConsumeScreenshotRequest();
bool ConsumeQuitRequest();
// The UI test tour or self-test is running (UI/ui_selftest.cpp).
bool UiTestActive();
// The frame loop's "finish the suspended Water 3D step" (src/main.cpp): the panels call RequestSimIdle before they
// change the solver themselves (the brush).  A no-op while no step is suspended.
void SetSimIdleHook(std::function<void()> hook);
void RequestSimIdle();
// What the Water 3D view fetches from the solver for its overlays (the ink points), brought up to date and handed
// to the renderer.  For the frame loop when a step that runs in time slices is finished: the solver is idle then.
void PullWater3DOverlays(MACWater3D& water3D, SmokeRenderer& renderer, Settings& ui);

void ApplyViziorTheme(int themeMode = 0);

}
