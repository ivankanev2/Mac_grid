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
};
constexpr float kChannelPlateWallOverlap = 0.008f;   // m
std::vector<ChannelPlate> channelPlates(const MACWater3D::Vec3& tankInterior);
MACWater3D::SolidSpec channelPlateSolid(const ChannelPlate& plate, const MACWater3D::Vec3& tankInterior);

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
