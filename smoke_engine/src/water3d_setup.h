#pragma once
// Water 3D set-up shared by the viewer (src/main.cpp: the live workspace and the bake of the workspace as set
// up) and the command-line run (tools/water3d_run.cpp -> build/Water3DRun, plan step 7, 2026-11-22).
//
// Everything that turns the viewer's settings (UI::Settings) into a running MACWater3D solver, steps it the way
// the viewer does, and takes frames at exact simulated times lives here ONCE, so a run from the command line and
// a bake in the viewer cannot drift apart.  Moved out of main.cpp unchanged (the lambdas seedWater3DScene,
// syncWater3DEmitter, stepWater3D, water3DRuleStep, configureOfflineWater3DScene, initializeWater3DSetupScene,
// appendSetupFrameRecord, writeSetupUnitsRecord and the bake's frame stepping).  No window, no OpenGL, no ImGui:
// the command-line run links this file without the viewer.
//
// Anything new the live loop does to the Water 3D solver must go into these helpers, or the bake and the
// command-line run silently diverge from what the viewer shows.

#include "Sim/mac_water3d.h"
#include "UI/panels.h"

#include <functional>
#include <string>
#include <vector>

namespace Water3DSetup {

// The first step of a fresh solver (main.cpp's dt_initial), s.
constexpr float kDtInitial = 0.02f;

// "Box size (m)" of the settings (1 when unset).
float boxSizeOf(const UI::Settings& s);
// "Tank in metres" (Settings::water3DTankMode, plan row 3): the grid counts follow from the tank's inner size and
// the cell size, with the solid walls outside the interior; the box size is what that gives.
void applyTankToGrid(UI::Settings& s);
// Cell size of the Water 3D grid as set: the tank's cell size in tank mode (exactly, not box / cells), else box
// size / longest grid side.
float cellSizeOf(const UI::Settings& s, int gx, int gy, int gz);

// Start options of the Water 3D workspace by name (the viewer's VIZIOR_WATER3D_* environment switches without
// the prefix: SCENE, SOLID, GRID, BOX_SIZE, TANK + CELL_MM, TWO_PHASE, GEYSER, BACKEND, EMITTER and EMITTER_*).
// `get(name)` returns the value or nullptr; the viewer passes the environment ("VIZIOR_WATER3D_" + name), the
// command-line run its scene and --set options.  One parser, so both read a switch the same way.
using OptionLookup = std::function<const char*(const char*)>;
void applyStartOptions(UI::Settings& s, const OptionLookup& get);
// The names applyStartOptions reads (for --help and for refusing a misspelt --set).
const std::vector<std::string>& startOptionNames();

// Particles on the solver's start lattice (particlesPerCell per cell, ceil(cbrt(ppc))^3 points) in every cell
// whose centre lies within the fractions (fx, fy, fz) of the grid (grid metres, solid borders included), not at
// a point inside an SDF solid, at rest.  The dambreak / pool start scenes, and the full channel of Water3DRun.
void latticeBlock(const MACWater3D& w3, float fx, float fy, float fz,
                  std::vector<MACWater3D::Vec3>& pos, std::vector<MACWater3D::Vec3>& vel);
// Raises the particle cap (settings and solver) when `needed` particles must fit.
void raiseParticleCap(MACWater3D& w3, UI::Settings& s, int needed);

// Seeds the start scene into a freshly reset Water 3D solver (the live one at every (re)start, and the bake's
// own solver when it bakes the workspace as set up): the Inspector's solid, then the start scene.
void seedScene(MACWater3D& w3, UI::Settings& s);
// Nozzle emitter (plan row 4): the Inspector's settings become the solver's emitter 0 (MACWater3D::EmitterSpec,
// tank metres); its body is built at once so a paused tank shows it.  Used for the live solver every frame and
// for the bake's own solver.  Returns true when the solver's emitter changed.
bool syncEmitter(MACWater3D& w3, UI::Settings& s, bool honourEditing);
// One step of a Water 3D solver the way the live loop takes it: the air-brush timer, the geyser (bubbles from
// the floor while its timer runs) and the step itself.
void step(MACWater3D& w3, UI::Settings& s, float dt);
// The time step the live loop would take now: the solver's own rule (MACWater3D::timeStepLimits: cap, cell
// crossing, gravity) with the viewer's cap, CFL and floor.
float ruleStep(const MACWater3D& w3, const UI::Settings& s, MACWater3D::StepLimit& binding);
// The settings' fluid, pressure, transfer, two-phase and backend choices into the solver.  asSetUp = false is the
// procedural hidden scene of the old bake (fixed step, closed top).
void configure(const UI::Settings& cfg, MACWater3D& w3, bool asSetUp);
// A run of the workspace as set up (the viewer's bake and Water3DRun): the solver goes through what a start of
// the live workspace goes through (grid or tank, start scene, every setting, backend, nozzle through the guards).
void startAsSetUp(MACWater3D& w3, UI::Settings& cfg);

// Liquid now (L): liquid particles of the last step x particle volume.
double liquidLitres(const MACWater3D& w3);

// The channel of plan step 6 (reports/scene-specification-pipe-2026-11-22.md, approved "for now" 2026-11-22):
// three flat plates fixed to a wall, full depth, 8 mm thick, 52 mm long from the wall to the tip, tilted 60
// degrees from their wall (so they reach 45 mm into the 100 mm channel).  A: bottom wall, foot at x = 135 mm,
// tip upstream (towards x = 0); B: top wall, foot at x = 215 mm, tip upstream; C: bottom wall, foot at x = 235
// mm, tip downstream.  Tank metres (x along the channel, y up, z the depth).  The foot is where the plate's
// centre line meets its wall; each box runs kChannelPlateWallOverlap past the foot into the wall so no wedge of
// water is left under the plate.
struct ChannelPlate {
    const char* name = "";
    MACWater3D::Vec3 foot;    // m, on the wall
    MACWater3D::Vec3 dir;     // unit, along the plate from the foot to the tip
    MACWater3D::Vec3 normal;  // unit, across the plate (in the x-y plane)
    float length = 0.052f;    // m, foot to tip
    float halfThickness = 0.004f;   // m
    float wallOverlap = 0.008f;     // m, = kChannelPlateWallOverlap at scale 1 (2026-11-29: scaled with channelScale)
};
constexpr float kChannelPlateWallOverlap = 0.008f;   // m
// The channel's geometry scale (2026-11-29): 1 = the scene above (the default; nothing changes).  s multiplies the
// plates' foot positions, length, thickness and wall overlap (and Water3DRun's wake probes and gap fraction), so with
// TANK scaled by s as well the scene is a scaled copy: start option CHANNEL_SCALE (Water3DRun --set CHANNEL_SCALE=0.5
// --set TANK=0.25,0.05,0.05 --set CELL_MM=1 is the half-size tank).  Process-wide; set before the scene is built.
void setChannelScale(float s);
float channelScale();
std::vector<ChannelPlate> channelPlates(const MACWater3D::Vec3& tankInterior);
MACWater3D::SolidSpec channelPlateSolid(const ChannelPlate& plate, const MACWater3D::Vec3& tankInterior);

// The channel's flow (plan step 8) and ink (plan step 9), shared by the viewer's channel scene (seedScene with
// UI::kWater3DSceneChannel) and tools/water3d_run.cpp --scene channel --inlet 1 [--ink 1] (which adds its test
// options around the same pieces).  Moved out of water3d_run.cpp on 2026-11-27 without a change in behaviour.
//
// The inlet: a nozzle the size of the whole left face (the step-4 emitter: exact flow-rate bookkeeping, the
// laminar duct profile of White eq. 3-48 or flat, faces scaled to exactly Q, particles seeded in the slab each
// step sweeps), ramped from 0 over rampS (half cosine).  rateFactor multiplies the flow rate (the gate's
// deliberate error inlet_rate: 1.1).
constexpr float kChannelInletLps = 0.2f;   // L/s, 2 cm/s mean (plan step 10's choice, 2026-11-24; 0.3 before)
constexpr float kChannelRampS = 1.0f;      // s
MACWater3D::EmitterSpec channelInletSpec(const MACWater3D& w3, float inletLps, bool flatProfile, float rampS, float rateFactor);
// No particle in the outlet cells (it would leave at the first step and count as outflow).
void dropOutletParticles(const MACWater3D& w3, std::vector<MACWater3D::Vec3>& pos, std::vector<MACWater3D::Vec3>& vel);
// The outlet the whole right face at p = 0 (Params::outletPlusX, unilateral), gravity folded into the pressure
// (in a closed conduit full of uniform water it only adds the hydrostatic part rho g (H - y), which moves
// nothing, and a p = 0 outlet cannot hold it), no ghost-fluid surface (the only surface is the outlet).
void channelFlowParams(MACWater3D::Params& p, bool outlet);
// The fixes after plan step 14 (2026-11-25, the solver's own damping): on where the box is full of water.
void applySolverFixes(MACWater3D::Params& p);
// The gravity the Water 3D solver runs with for these settings: the settings' gravity, 0 in the running channel
// scene (folded into the pressure, see channelFlowParams).  Used by configure() and the viewer's live loop.
float sceneGravity(const UI::Settings& s);

// Ink ports on the inlet face, in tank millimetres: Y, Z the centre, W along z, H along y, colour 0|1, schedule
// (start, then open `on` s and shut `off` s; off 0 = continuous).  Default: four 4 x 4 mm ports at 20 / 40 / 60 /
// 80 mm height, mid depth (50 mm), colours 0 1 0 1, continuous.
struct InkPortMM { float y, z, w, h; int colour; float start, on, off; bool round = false; };   // round: the ellipse inside w x h (2026-11-28)
std::vector<InkPortMM> defaultChannelInkPorts();
// The channel's port layouts (2026-11-27): kind 0 = the four streaks above (defaultChannelInkPorts, z 50 mm);
// kind 1 = four sheets: full depth (depthMM wide along z, centred), 8 mm tall, at the same heights and colours;
// kind 2 = stripes: the whole inlet face (heightMM tall) in full-depth layers stripeMM tall, colours 0 1 0 1 ... from
// the floor up (the last layer as tall as what is left); the bottom and top layers reach 1 mm past the face, so no
// particle the inlet creates is left without ink.
constexpr int kInkStreaks = 0, kInkSheets = 1, kInkStripes = 2;
std::vector<InkPortMM> channelInkPorts(int kind, float depthMM, float heightMM = 100.0f, float stripeMM = 10.0f);
// The dye's "lines" layout (2026-11-27): `count` (1..4) full-depth sheets 8 mm tall, evenly spaced over the height
// (centres at heightMM (q + 1) / (count + 1)), colours 0 1 0 1 from the floor up; 4 lines = the sheets above.
std::vector<InkPortMM> channelDyeLines(int count, float depthMM, float heightMM = 100.0f);
// The dye's "jets" layout (2026-11-28): rows x across round ports of diameter sizeMM, the rows at the lines' heights
// (heightMM (r + 1) / (rows + 1)), the ports of a row evenly spaced over the depth (depthMM (c + 1) / (across + 1)).
// Not uniform through the depth: each jet is a thread of dye that the flow can move in all three directions.
// Row by row from the floor up (port index = row x across + column); every port of a row has the row's colour.
constexpr int kDyeJets = 3;   // Settings::water3DDyePortKind: 2 stripes, 3 jets, anything else lines
std::vector<InkPortMM> channelDyeJets(int rows, int across, float sizeMM, float depthMM, float heightMM = 100.0f);
// The dye's colours (2026-11-28).  The dye has three channels; how they are shown: 0 red, 1 green, 2 white (a warm
// white, apart from the plates' cool grey edges).  Display only: the solver treats the channels alike.
struct DyeColour { const char* name; unsigned char r, g, b; };
const DyeColour& dyeColour(int channel);
// The channel of port `q` (counted from the floor) of a layout of `ports` lines or stripes with `colours` colours:
// from the top down white, green, red in turn (3 colours) or green, red in turn (2 colours).
int dyePortChannel(int q, int ports, int colours);
// The solver's port (emitter 0, grid metres) for a port given in tank millimetres; `origin` = the tank's origin in
// grid metres (MACWater3D::tankOrigin).
MACWater3D::InkPort inkPortFromMM(const InkPortMM& pm, const MACWater3D::Vec3& origin);

// The viewer's channel scene: plates, full of water at rest, inlet, outlet, solver fixes, the four ink ports
// (seedScene calls it for UI::kWater3DSceneChannel; the same pieces and order as Water3DRun --scene channel
// --inlet 1 --ink 1 with its defaults).
void seedChannel(MACWater3D& w3, UI::Settings& s);
// Ink of the running channel scene from the settings (called with the nozzle sync every frame and by the bake):
// the ports switched on (Settings::water3DInkOn, water3DInkPortOn) emit; the rest stop.  The solver's ink work
// (inkEnabled: the reseeding passes ink, the counters run) stays on so the ink already in the water is kept.
// Returns true when the solver's ports changed.
bool syncInk(MACWater3D& w3, const UI::Settings& s);
// Sets every particle's ink to 0 (CUDA: through the host copy, MACWater3D::hostParticlesEdited) and the ink
// counters to 0.  The flow is not touched.
void clearInk(MACWater3D& w3);
// Dye of the running channel scene from the settings (2026-11-27; called with syncInk every frame and by the bake):
// Settings::water3DDyeOn -> MACWater3D::dyeEnabled (single phase, the channel only), the layout -> dyePorts (every
// port of channelInkPorts: the dye has no per-port switches), the grid factor -> dyeFactor (a change clears the dye
// at the next step).  Returns true when the solver's dye settings changed.
bool syncDye(MACWater3D& w3, const UI::Settings& s);

// ---- Live inflow control (2026-11-29): the flow rate of the channel's inlet (Settings::water3DChannelLps) and of the
// rig's holes (Settings::water3DRigLps) can be changed while the scene runs.  The scene's emitters are built at the rate
// set when it started (Settings::water3DInflowBuiltLps); a new rate is reached along a half cosine over kInflowRampS
// (so the solver is not kicked) through MACWater3D::setEmitterRateFactor, whose exact bookkeeping owes the ramp's mean
// over each step.  Called by step() before every step (viewer, bake and Water3DRun alike).  While the setting equals the
// built rate the factor stays exactly 1: the run is the run of before, bit for bit.
constexpr double kInflowRampS = 1.0;
// The rate (L/s) the ramp gives at simulated time t, and its mean over [t0, t1].
double inflowLpsAt(const UI::Settings& s, double t);
double inflowLpsMean(const UI::Settings& s, double t0, double t1);
void applyInflowControl(MACWater3D& w3, UI::Settings& s, double t0, double t1);
// The flow rate the running scene's inlet carries now (L/s; 0 when the scene has none): the sum over its emitters of
// what the last step applied.
double inflowAppliedLps(const MACWater3D& w3, const UI::Settings& s);

// ---- The rig (2026-11-29, reports/rig-scene-2026-11-29.md; the user's CAD in reports/rig-scene-2026-11-29/):
// the channel turned 90 degrees about its length.  A trough 500 x 100 x 100 mm (x along it, y up, z across from the
// front wall z = 0, the wall nearest the viewer's starting camera); water comes in only through round holes in the
// left wall (one of four inlet plates); three flat plates stand vertically over the full height, each on a round pin
// at a side wall (A and C on the front wall, B on the back wall; the step-6 channel's plates turned with it: 52 mm from
// the pin to the tip, 8 mm thick, at 135 / 215 / 235 mm, 60 degrees from the wall); the right end is the
// outlet wall (the user's drawing of 2026-11-29, a full-height wall with a rectangular notch cut into its top edge, centred,
// 80 mm wide and 25 mm deep; the water leaves only through the notch).  Behind that wall the grid goes on for
// kRigChamberMM (a catch chamber, a numerical part: the real water falls outside the trough) and leaves through the box's
// +x face (Params::outletPlusX).
// Two start modes: empty (open trough with gravity: the jets fill it until the water runs out through the notch; free surface,
// air = empty space at p = 0, the solver path of the tank scenes; the tank's top is closed at the rim height but no
// water reaches it while the level stays under the rim) and full (a lid, completely full of water, the channel's
// full-box machinery: the flow goes out through the notch, the opening between its sill, its sides and the lid).
// Every dimension that the CAD does not give is an estimate from its pictures (assumptions list in the report).
constexpr float kRigTroughMM = 500.0f;      // inner length from the inlet wall to the outlet wall's upstream face
constexpr float kRigWidthMM = 100.0f;       // across (z)
constexpr float kRigHeightMM = 100.0f;      // the side walls' height = the grid's height
constexpr float kRigWeirThickMM = 6.0f;     // the outlet wall's thickness (estimate: not given)
constexpr float kRigChamberMM = 20.0f;      // catch chamber behind the outlet wall (numerical; the grid's outlet is its far face)
constexpr float kRigNotchWMM = 80.0f;       // the outlet notch's width (the user, 2026-11-29: "8 length and 2.5 high" in cm)
constexpr float kRigNotchDMM = 25.0f;       // its depth from the wall's top edge (the user)
constexpr float kRigSillMM = 75.0f;         // its sill above the inner floor (estimate: the drawing's 25 mm of a ~105 mm outer wall, a ~5 mm floor)
constexpr int kRigMaxHoles = 8;
constexpr int kRigInletOne = 0, kRigInletRow4 = 1, kRigInletFive = 2, kRigInletEight = 3, kRigInletCount = 4;
// A hole in the inlet wall, tank millimetres: centre height above the floor, centre distance from the front wall, diameter.
struct RigHoleMM { float y, z, d; };
// The holes of an inlet plate (estimates from the CAD; holeMM > 0 replaces every diameter): one large hole (25 mm, its
// centre 44 mm up, mid width); four in a row (12 mm, 44 mm up, 22 mm apart: z 17 / 39 / 61 / 83); five, 3 over 2 (12 mm;
// 60 mm up at z 20 / 50 / 80, 26 mm up at z 35 / 65); eight, 4 over 4 (10 mm; 60 and 26 mm up, z 17 / 39 / 61 / 83).
std::vector<RigHoleMM> rigHoles(int inlet, float holeMM);
const char* rigInletName(int inlet);           // "1" "4" "5" "8" (the start option RIG_INLET; the hole count)
int rigInletFromName(const char* name);        // -1 when unknown
// A plate of the rig: its pin on a side wall (foot, tank metres), the unit direction from the pin to the tip in the
// x-z plane (angle from the downstream direction +x, into the trough), the normal, its size.
struct RigPlate {
    const char* name = "";
    bool backWall = false;              // false: the front wall z = 0
    MACWater3D::Vec3 foot, dir, normal;
    float length = 0.052f, halfThickness = 0.004f, wallOverlap = kChannelPlateWallOverlap;
    float pinRadius = 0.005f;           // m (0: no pin)
};
std::vector<RigPlate> rigPlates(const UI::Settings& s, const MACWater3D::Vec3& tankInterior);
// The rig's SDF solids: the three plates, their pins and the notched outlet wall (three boxes); `friction`: SolidSpec::wallFriction.
std::vector<MACWater3D::SolidSpec> rigSolids(const UI::Settings& s, const MACWater3D::Vec3& tankInterior, bool friction);
// Hole q as the solver's emitter (tank metres): a round opening in the left wall, plug flow along +x, the jet's area
// the hole's x Settings::water3DRigContraction, its share (by area) of the total flow `lps`, ramped over kChannelRampS.
MACWater3D::EmitterSpec rigHoleSpec(const MACWater3D& w3, const RigHoleMM& h, float contraction, float lps, float totalArea);
// The rig's start (seedScene for UI::kWater3DSceneRig): solids, holes, outlet, and the water of the start mode.
void seedRig(MACWater3D& w3, UI::Settings& s);
// Dye of the running rig (with syncDye): one round port per hole (Settings::water3DRigDyeHole / water3DRigDyeColour),
// the dye's free-surface rule in the empty mode (MACWater3D::dyeFreeSurface).  Returns true when it changed.
bool syncRigDye(MACWater3D& w3, const UI::Settings& s);
// What the rig's set-up settings were when the running rig started, packed (Settings::water3DRigRunningSig): the
// panels compare it with the settings to say "not applied yet".
void rigSignature(const UI::Settings& s, float out[UI::kWater3DRigSigLen]);
// Read-outs of the running rig (cheap scalars): water in the tank (L), its mean level (mm, the water volume over the
// trough's floor area left by the plates and pins), the notch's sill (mm).
double rigFloorAreaM2(const UI::Settings& s);
// A box of the scene's solids for the viewer's overlay (centre, axes, half sizes; grid metres): the channel's plates, or
// the rig's plates and its outlet wall.  Display only.
struct OverlayBox { float c[3]; float ax[3][3]; float h[3]; };
std::vector<OverlayBox> rigOverlayBoxes(const UI::Settings& s, const MACWater3D& w3);

// The frame clock of a run of the workspace as set up.  Frame k belongs to the simulated time k x frameInterval
// (double).  Until that time is reached the solver takes the steps its own rule gives; the remainder before a
// frame is split into equal pieces no longer than the rule's step, so the frame time is hit exactly and the
// step before a frame is never shorter than about half the rule's step (no pathologically tiny last step).
// The frame is due when less than 1e-6 frame intervals remain (the float rounding of the last step).
struct FrameClock {
    int nextFrame = 0;
    int totalFrames = 0;
    double frameInterval = 1.0 / 30.0;   // s of simulated time between two frames
    double startLitres = 0.0;            // liquid at the start, L
    long long stepsTotal = 0;
    int stepsThisFrame = 0;
    int stepsMin = 0;
    int stepsMax = 0;
    float dtMinSeen = 0.0f;
    float dtMaxSeen = 0.0f;
    int setBy[5] = {0, 0, 0, 0, 0};          // steps set by: cap, cell crossing, gravity, floor, the frame time
    int setByThisFrame[5] = {0, 0, 0, 0, 0}; // the same since the last frame
    double frameTime(int frame) const { return (double)frame * frameInterval; }
    // One step towards the next frame's time; false (no step taken) when the solver stands at it: take the frame,
    // then call frameTaken().
    bool stepTowardsFrame(MACWater3D& w3, UI::Settings& s);
    void frameTaken();
};

// The frame interval (s) of a bake from its setting in float milliseconds (UI::Settings::offlineBakeFrameMs):
// when the setting is the float nearest to 1000 / N ms for a whole frame rate N (1000 / 30 is stored as
// 33.333332 ms), the interval is exactly 1 / N s; any other setting is taken as it is (0.001 x ms).  Before
// 2026-11-23 the bake used 0.001 x 33.333332 s: frame k sat 1.2 ns x k early (1.1 us after 30 s at 30 fps).
double frameIntervalFromMs(float ms);

// frames.txt of a run of the workspace as set up: the header and one line per frame (the state of the solver
// when frame `frame` was taken).
std::string frameRecordHeader();
std::string frameRecordLine(const MACWater3D& w3, const FrameClock& c, int frame);
// units.txt of a run of the workspace as set up: the solver's units record (it lists the emitter with what it
// delivered) plus how the run advanced.  Written at the start and again at the end.
std::string unitsRecordText(const MACWater3D& w3, const UI::Settings& cfg, const FrameClock& c, const char* caller);
// job.txt lines of a run of the workspace as set up: what was set up (written at the start) and what was run
// (appended at the end).
std::string manifestSetUpLines(const MACWater3D& w3, const UI::Settings& cfg, const FrameClock& c);
std::string manifestEndLines(const MACWater3D& w3, const FrameClock& c);

}  // namespace Water3DSetup
