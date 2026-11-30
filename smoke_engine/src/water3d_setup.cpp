// Water 3D set-up shared by the viewer and the command-line run: see water3d_setup.h.
// The bodies below were moved out of src/main.cpp on 2026-11-22 (plan step 7) without a change in behaviour.

#include "src/water3d_setup.h"

#include "Sim/Water3D/water3d_test_scenes.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>

namespace Water3DSetup {

static void clearChannelParams(MACWater3D& w3);   // below seedChannel

float boxSizeOf(const UI::Settings& s) {
    return (s.water3DBoxSize > 0.0f)
        ? std::clamp(s.water3DBoxSize, UI::kWater3DBoxSizeMin, UI::kWater3DBoxSizeMax)
        : 1.0f;
}

void applyTankToGrid(UI::Settings& s) {
    if (!s.water3DTankMode) return;
    const float cell = 0.001f * std::max(0.01f, s.water3DCellSizeMM);
    const MACWater3D::TankGrid tg = MACWater3D::gridForTank(
        std::max(cell, s.water3DTankWidth), std::max(cell, s.water3DTankHeight), std::max(cell, s.water3DTankDepth),
        cell, MACWater3D::Params().borderThickness, s.water3DOpenTop);
    s.water3DNX = tg.nx;
    s.water3DNY = tg.ny;
    s.water3DNZ = tg.nz;
    s.water3DBoxSize = std::clamp(cell * (float)std::max({tg.nx, tg.ny, tg.nz}), UI::kWater3DBoxSizeMin, UI::kWater3DBoxSizeMax);
}

float cellSizeOf(const UI::Settings& s, int gx, int gy, int gz) {
    if (s.water3DTankMode && s.water3DCellSizeMM > 0.0f) return 0.001f * s.water3DCellSizeMM;
    return boxSizeOf(s) / (float)std::max({gx, gy, gz, 1});
}

const std::vector<std::string>& startOptionNames() {
    static const std::vector<std::string> names = {
        "SCENE", "SOLID", "GRID", "BOX_SIZE", "TANK", "CELL_MM", "TWO_PHASE", "GEYSER", "BACKEND",
        "EMITTER", "EMITTER_SHAPE", "EMITTER_PROFILE", "EMITTER_MM", "EMITTER_LPS", "EMITTER_SPEED",
        "EMITTER_POS", "EMITTER_DIR", "EMITTER_BC", "EMITTER_PIPE_MM", "CHANNEL_SCALE",
        // the rig (2026-11-29)
        "RIG_MODE", "RIG_INLET", "RIG_HOLE_MM", "RIG_CC", "RIG_NOTCH_W_MM", "RIG_NOTCH_D_MM", "RIG_SILL_MM", "RIG_PLATE_X", "RIG_PLATE_DEG", "RIG_PINS",
        "RIG_FRICTION", "RIG_LPS", "RIG_DYE", "RIG_DYE_COLOURS", "RIG_DYE_COLOUR"};
    return names;
}

void applyStartOptions(UI::Settings& ui, const OptionLookup& get) {
    //   SCENE=dambreak|pool|bubble|bottle|channel sets the "Start scene" of the Water 3D tank.
    //   SCENE=channel also sets the channel's tank (UI::ApplyChannelTank) unless TANK is given.
    if (const char* scene = get("SCENE")) {
        ui.water3DScene = UI::Water3DSceneFromName(scene);
        if (ui.water3DScene == UI::kWater3DSceneChannel && get("TANK") == nullptr) UI::ApplyChannelTank(ui);
        if (ui.water3DScene == UI::kWater3DSceneRig && get("TANK") == nullptr) UI::ApplyRigTank(ui);   // SCENE=rig (2026-11-29)
    }
    //   The rig (2026-11-29; SCENE=rig): RIG_MODE=empty|full|filled, RIG_INLET=1|4|5|8 (the inlet plate by its hole count),
    //   RIG_HOLE_MM=D (every hole's diameter; 0 = the plate's own), RIG_CC=C (jet area / hole area), RIG_NOTCH_W_MM=W,
    //   RIG_NOTCH_D_MM=D (the outlet notch's width and depth), RIG_SILL_MM=H (its sill above the inner floor),
    //   RIG_PLATE_X=XA,XB,XC (mm), RIG_PLATE_DEG=A,B,C (degrees from the downstream direction), RIG_PINS=0|1,
    //   RIG_FRICTION=0|1 (walls and solids no-slip), RIG_LPS=Q (L/s, the sum over the holes), RIG_DYE=MASK (one 0|1 per
    //   hole: its dye on or off), RIG_DYE_COLOURS=C,C,... (per hole: 0 red, 1 green, 2 white), RIG_DYE_COLOUR=C (one
    //   colour for every dyed hole instead).
    if (const char* v = get("RIG_MODE"))
        ui.water3DRigMode = (std::strcmp(v, "full") == 0 || std::strcmp(v, "1") == 0) ? 1 : (std::strcmp(v, "filled") == 0 || std::strcmp(v, "2") == 0) ? 2 : 0;
    if (const char* v = get("RIG_INLET")) { const int k = rigInletFromName(v); if (k >= 0) ui.water3DRigInlet = k; }
    if (const char* v = get("RIG_HOLE_MM")) ui.water3DRigHoleMM = std::max(0.0f, (float)std::atof(v));
    if (const char* v = get("RIG_CC")) ui.water3DRigContraction = std::clamp((float)std::atof(v), 0.3f, 1.0f);
    if (const char* v = get("RIG_NOTCH_W_MM")) ui.water3DRigNotchWMM = std::clamp((float)std::atof(v), 4.0f, kRigWidthMM);
    if (const char* v = get("RIG_NOTCH_D_MM")) ui.water3DRigNotchDMM = std::clamp((float)std::atof(v), 2.0f, kRigHeightMM);
    if (const char* v = get("RIG_SILL_MM")) ui.water3DRigSillMM = std::clamp((float)std::atof(v), 4.0f, kRigHeightMM - 2.0f);
    if (const char* v = get("RIG_PLATE_X")) std::sscanf(v, "%f,%f,%f", &ui.water3DRigPlateXMM[0], &ui.water3DRigPlateXMM[1], &ui.water3DRigPlateXMM[2]);
    if (const char* v = get("RIG_PLATE_DEG")) std::sscanf(v, "%f,%f,%f", &ui.water3DRigPlateDeg[0], &ui.water3DRigPlateDeg[1], &ui.water3DRigPlateDeg[2]);
    if (const char* v = get("RIG_PINS")) ui.water3DRigPins = std::atoi(v) != 0;
    if (const char* v = get("RIG_FRICTION")) ui.water3DRigFriction = std::atoi(v) != 0 ? 1 : 0;
    if (const char* v = get("RIG_LPS")) { const float q = (float)std::atof(v); if (q > 0.0f && q <= 2.0f) ui.water3DRigLps = q; }
    if (const char* v = get("RIG_DYE")) {
        for (int q = 0; q < kRigMaxHoles; ++q) ui.water3DRigDyeHole[q] = false;
        for (int q = 0; q < kRigMaxHoles && v[q] != '\0'; ++q) ui.water3DRigDyeHole[q] = (v[q] == '1');
    }
    if (const char* v = get("RIG_DYE_COLOUR")) { ui.water3DRigDyeOneColour = true; ui.water3DRigDyeColourAll = std::clamp(std::atoi(v), 0, 2); }
    if (const char* v = get("RIG_DYE_COLOURS")) {
        const char* c = v;
        for (int q = 0; q < kRigMaxHoles && *c != '\0'; ++q) {
            ui.water3DRigDyeColour[q] = std::clamp(std::atoi(c), 0, 2);
            while (*c != '\0' && *c != ',') ++c;
            if (*c == ',') ++c;
        }
    }
    //   SOLID=glass|pipe|sphere|box sets the "Solid" of the Water 3D tank (plan row 5).
    if (const char* solid = get("SOLID")) ui.water3DSolid = UI::Water3DSolidFromName(solid);
    //   CHANNEL_SCALE=S (2026-11-29): the channel's plates scaled by S (setChannelScale; 1 = the scene as tested)
    if (const char* cs = get("CHANNEL_SCALE")) setChannelScale((float)std::atof(cs));
    //   GRID=NX,NY,NZ
    if (const char* grid = get("GRID")) {
        int gx = 0, gy = 0, gz = 0;
        if (std::sscanf(grid, "%d,%d,%d", &gx, &gy, &gz) == 3 && gx >= 16 && gy >= 16 && gz >= 16) {
            ui.water3DNX = gx;
            ui.water3DNY = gy;
            ui.water3DNZ = gz;
        }
    }
    //   BOX_SIZE=METRES sets "Box size (m)": the length of the longest side of the Water 3D grid, solid borders
    //   included (default 1).
    if (const char* box = get("BOX_SIZE")) {
        const float metres = (float)std::atof(box);
        if (metres > 0.0f) ui.water3DBoxSize = std::clamp(metres, UI::kWater3DBoxSizeMin, UI::kWater3DBoxSizeMax);
    }
    //   TANK=W,H,D with CELL_MM=MM turns on "Tank in metres": the inner tank size in metres and the cell size in
    //   mm, from which the grid counts follow (plan row 3).
    if (const char* tank = get("TANK")) {
        float w = 0.0f, h = 0.0f, d = 0.0f;
        const char* cellText = get("CELL_MM");
        const float cellMM = cellText ? (float)std::atof(cellText) : 0.0f;
        if (std::sscanf(tank, "%f,%f,%f", &w, &h, &d) == 3 && w > 0.0f && h > 0.0f && d > 0.0f && cellMM > 0.0f) {
            ui.water3DTankMode = true;
            ui.water3DTankWidth = w;
            ui.water3DTankHeight = h;
            ui.water3DTankDepth = d;
            ui.water3DCellSizeMM = cellMM;
        }
    }
    //   TWO_PHASE=1 starts the 3D water in MultiFLIP two-phase mode (air as a second fluid, both backends), e.g.
    //   with the bubble or bottle scene.
    if (get("TWO_PHASE") != nullptr) ui.water3DTwoPhase = true;
    //   GEYSER=SECONDS starts the two-phase geyser (the panel's button) for that many simulated seconds.
    if (const char* g = get("GEYSER")) {
        ui.water3DGeyserTimeLeft = std::max(0.0f, (float)std::atof(g));
    }
    //   BACKEND=auto|cpu|cuda sets the "Backend" of the Water 3D solver (Vizior Hub).
    if (const char* be = get("BACKEND")) {
        ui.water3DBackendMode = (std::strcmp(be, "cpu") == 0) ? 1 : ((std::strcmp(be, "cuda") == 0) ? 2 : 0);
    }
    //   Nozzle emitter (plan row 4): EMITTER=liquid|air turns it on; _SHAPE=circle|rect|slot,
    //   _PROFILE=plug|parabolic|power7, _MM=D (circle) or W,H, _LPS=L/s or _SPEED=m/s, _POS=X,Y,Z (tank metres),
    //   _DIR=down|up|+x|-x|+z|-z or X,Y,Z, _BC=0|1 (inflow boundary), _PIPE_MM=MM.
    if (const char* em = get("EMITTER")) {
        ui.water3DEmitterOn = true;
        // A size, flow rate or speed given here is kept as given; without any of them the nozzle takes its
        // size and flow from the tank (ui.water3DEmitterAuto, UI::AutoEmitterDefaults).
        if (get("EMITTER_MM") != nullptr || get("EMITTER_LPS") != nullptr || get("EMITTER_SPEED") != nullptr) {
            ui.water3DEmitterAuto = false;
        }
        ui.water3DEmitterAir = (std::strcmp(em, "air") == 0);
        if (const char* v = get("EMITTER_SHAPE")) {
            ui.water3DEmitterShape = (std::strcmp(v, "rect") == 0) ? 1 : (std::strcmp(v, "slot") == 0 ? 2 : 0);
        }
        if (const char* v = get("EMITTER_PROFILE")) {
            ui.water3DEmitterProfile = (std::strcmp(v, "parabolic") == 0) ? 1 : (std::strcmp(v, "power7") == 0 ? 2 : 0);
        }
        if (const char* v = get("EMITTER_MM")) {
            float a = 0.0f, b = 0.0f;
            const int n = std::sscanf(v, "%f,%f", &a, &b);
            if (n == 2) { ui.water3DEmitterWidthMM = a; ui.water3DEmitterHeightMM = b; }
            else if (n == 1) ui.water3DEmitterDiameterMM = a;
        }
        if (const char* v = get("EMITTER_LPS")) { ui.water3DEmitterUseFlowRate = true; ui.water3DEmitterFlowLps = (float)std::atof(v); }
        if (const char* v = get("EMITTER_SPEED")) { ui.water3DEmitterUseFlowRate = false; ui.water3DEmitterSpeed = (float)std::atof(v); }
        if (const char* v = get("EMITTER_POS")) {
            std::sscanf(v, "%f,%f,%f", &ui.water3DEmitterPos[0], &ui.water3DEmitterPos[1], &ui.water3DEmitterPos[2]);
        }
        if (const char* v = get("EMITTER_DIR")) {
            const char* names[6] = {"down", "up", "+x", "-x", "+z", "-z"};
            int mode = 6;
            for (int i = 0; i < 6; ++i) if (std::strcmp(v, names[i]) == 0) mode = i;
            if (mode == 6) std::sscanf(v, "%f,%f,%f", &ui.water3DEmitterDir[0], &ui.water3DEmitterDir[1], &ui.water3DEmitterDir[2]);
            ui.water3DEmitterDirection = mode;
        }
        if (const char* v = get("EMITTER_BC")) ui.water3DEmitterBC = (std::strcmp(v, "0") != 0);
        if (const char* v = get("EMITTER_PIPE_MM")) ui.water3DEmitterPipeMM = (float)std::atof(v);
    }
}

void latticeBlock(const MACWater3D& w3, float fx, float fy, float fz,
                  std::vector<MACWater3D::Vec3>& pos, std::vector<MACWater3D::Vec3>& vel) {
    const float domX = w3.nx * w3.dx;
    const float domY = w3.ny * w3.dx;
    const float domZ = w3.nz * w3.dx;
    const int ppc = std::max(1, w3.params.particlesPerCell);
    const int n1 = (int)std::ceil(std::cbrt((float)ppc));
    for (int k = 0; k < w3.nz; ++k)
        for (int j = 0; j < w3.ny; ++j)
            for (int i = 0; i < w3.nx; ++i) {
                const float cx = (i + 0.5f) * w3.dx;
                const float cy = (j + 0.5f) * w3.dx;
                const float cz = (k + 0.5f) * w3.dx;
                if (cx > fx * domX || cy > fy * domY || cz > fz * domZ) continue;
                for (int c = 0; c < n1; ++c)
                    for (int b = 0; b < n1; ++b)
                        for (int a = 0; a < n1; ++a) {
                            const MACWater3D::Vec3 q{(i + (a + 0.5f) / n1) * w3.dx,
                                                     (j + (b + 0.5f) / n1) * w3.dx,
                                                     (k + (c + 0.5f) / n1) * w3.dx};
                            if (w3.hasSdfSolids()) {   // not inside the solid
                                const MACWater3D::Vec3 o = w3.tankOrigin();
                                if (w3.solidDistance({q.x - o.x, q.y - o.y, q.z - o.z}) <= 0.0f) continue;
                            }
                            pos.push_back(q);
                            vel.push_back({0.0f, 0.0f, 0.0f});
                        }
            }
}

void raiseParticleCap(MACWater3D& w3, UI::Settings& s, int needed) {
    if (w3.params.maxParticles < needed) {
        s.water3DMaxParticles = needed;
        MACWater3D::Params p3s = w3.params;
        p3s.maxParticles = needed;
        w3.setParams(p3s);
    }
}

void seedScene(MACWater3D& w3, UI::Settings& s) {
    // The start scene chosen in the Inspector (Scene tab, s.water3DScene), seeded at every (re)start;
    // VIZIOR_WATER3D_SCENE=dambreak|pool|bubble|bottle sets that choice at start-up (same blocks as
    // tools/water3d_backend_compare.cpp).
    const bool wasChannel = (s.water3DSceneRunning == UI::kWater3DSceneChannel);
    const bool wasRig = (s.water3DSceneRunning == UI::kWater3DSceneRig);
    s.water3DSceneRunning = s.water3DScene;
    const bool channel = (s.water3DScene == UI::kWater3DSceneChannel);
    const bool rig = (s.water3DScene == UI::kWater3DSceneRig);   // 2026-11-29: the rig brings its own emitters and solids too
    // Ink and the channel's inlet, outlet and flow settings belong to the channel scene (seedChannel); any
    // start clears them first (the viewer keeps one solver across restarts).
    w3.inkPorts.clear();
    w3.inkEnabled = false;
    w3.resetInkCounters();
    w3.dyePorts.clear();      // the dye too (2026-11-27): the channel's own; syncDye switches it on there
    w3.dyeEnabled = false;
    w3.dyeFreeSurface = false;   // the rig's empty mode switches it on (syncRigDye)
    w3.clearDye();
    if (wasChannel || channel || wasRig || rig) w3.clearEmitters();
    for (int q = 0; q < w3.emitterCount(); ++q) w3.setEmitterRateFactor(q, 1.0);
    if (!channel) clearChannelParams(w3);
    // The solid of the Inspector (Scene tab, s.water3DSolid; plan row 5), before the liquid so the scene is
    // seeded around it.  The channel brings its own solids (the three plates) and ignores it.
    s.water3DSolidRunning = s.water3DSolid;
    w3.clearSolids();
    if (s.water3DSolid != 0 && !channel && !rig) {
        for (const MACWater3D::SolidSpec& spec : MACWater3D::solidPreset(UI::Water3DSolidName(s.water3DSolid), w3.tankInterior(), w3.dx))
            w3.addSolid(spec);
    }
    w3.refreshSolids();
    if (channel) { seedChannel(w3, s); return; }
    if (rig) { seedRig(w3, s); return; }
    if (const char* scene = (s.water3DScene != 0) ? UI::Water3DSceneName(s.water3DScene) : nullptr) {
        const std::string sc(scene);
        float fx = 0.45f, fy = 0.70f, fz = 0.45f;
        if (sc == "pool") { fx = 1.0f; fy = 0.40f; fz = 1.0f; }
        if (sc == "dambreak" || sc == "pool") {
            std::vector<MACWater3D::Vec3> pos;
            std::vector<MACWater3D::Vec3> vel;
            latticeBlock(w3, fx, fy, fz, pos, vel);
            // The scene must fit: raise the particle cap when needed.
            raiseParticleCap(w3, s, (int)std::min<std::size_t>(pos.size() + pos.size() / 8, (std::size_t)50000000));
            w3.addParticlesDirect(pos, vel);
        }
        // Two-phase test scenes (Sim/Water3D/water3d_test_scenes.h): a pool with an air pocket, and an inverted
        // bottle above a pool.  Both want "Water 3D two-phase air" on to behave.
        if (sc == "bubble" || sc == "bottle") {
            std::vector<MACWater3D::Vec3> pos;
            std::vector<MACWater3D::Vec3> vel;
            if (sc == "bubble") {
                water3d_scenes::seedBubble(w3, pos, vel, water3d_scenes::bubbleGeometry(w3));
            } else {
                const water3d_scenes::BottleGeometry g = water3d_scenes::bottleGeometry(w3);
                w3.setVoxelSolids(water3d_scenes::bottleSolidMask(w3, g));
                water3d_scenes::seedBottle(w3, pos, vel, g);
            }
            const long long cells = (long long)w3.nx * w3.ny * w3.nz;
            const long long air = cells * (long long)std::max(1, w3.params.particlesPerCell);
            raiseParticleCap(w3, s, (int)std::min<long long>((long long)pos.size() + air + air / 4, 50000000LL));
            w3.addParticlesDirect(pos, vel);
        }
    }
}

bool syncEmitter(MACWater3D& w3, UI::Settings& s, bool honourEditing) {
    if (s.water3DSceneRunning == UI::kWater3DSceneChannel) {
        // The channel's inlet is the scene's own emitter 0 (seedChannel): the Inspector's nozzle is not used in this
        // scene.  The ink ports on the inlet follow the Ink switches, the dye the Dye group.
        syncInk(w3, s);
        syncDye(w3, s);
        return false;
    }
    if (s.water3DSceneRunning == UI::kWater3DSceneRig) {   // the rig's holes are its own emitters (seedRig); dye per hole
        syncRigDye(w3, s);
        return false;
    }
    bool changed = false;
    if (s.water3DEmitterOn) {
        // An untouched nozzle (s.water3DEmitterAuto) takes its size and flow from this tank.
        UI::AutoEmitterDefaults(s, w3.dx, w3.boxSize());
        const MACWater3D::Vec3 tank = w3.tankInterior();
        const bool air = s.water3DEmitterAir && s.water3DTwoPhase;
        MACWater3D::EmitterSpec e;
        e.enabled = s.water3DEmitterFlowing;
        e.air = s.water3DEmitterAir;
        e.shape = (MACWater3D::EmitterShape)std::clamp(s.water3DEmitterShape, 0, 2);
        e.profile = (MACWater3D::EmitterProfile)std::clamp(s.water3DEmitterProfile, 0, 2);
        // Nozzle guards (UI::GuardEmitter, UI/panels.h): an opening under 2 cells across or a mean speed above
        // 20 m/s is not sent to the solver; inside those limits the values are the settings, unchanged.
        const UI::EmitterGuard guard = UI::GuardEmitter(s, w3.dx);
        e.diameter = 0.001f * std::max(0.01f, guard.diameterMM);
        e.width = 0.001f * std::max(0.01f, guard.widthMM);
        e.height = 0.001f * std::max(0.01f, guard.heightMM);
        if (s.water3DEmitterUseFlowRate) { e.flowRate = 0.001f * std::max(0.0f, guard.flowLps); e.meanSpeed = 0.0f; }
        else { e.flowRate = 0.0f; e.meanSpeed = std::max(0.0f, guard.speed); }
        for (int a = 0; a < 3; ++a) {
            if (s.water3DEmitterPos[a] < 0.0f) {
                const float full = a == 0 ? tank.x : (a == 1 ? tank.y : tank.z);
                s.water3DEmitterPos[a] = (a == 1) ? (air ? 0.0f : 0.85f * full) : 0.5f * full;
            }
        }
        e.center = MACWater3D::Vec3{s.water3DEmitterPos[0], s.water3DEmitterPos[1], s.water3DEmitterPos[2]};
        static const MACWater3D::Vec3 kDirs[6] = {{0.0f, -1.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {1.0f, 0.0f, 0.0f},
                                                  {-1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, -1.0f}};
        const int dirMode = std::clamp(s.water3DEmitterDirection, 0, 6);
        e.direction = (dirMode < 6) ? kDirs[dirMode]
                                    : MACWater3D::Vec3{s.water3DEmitterDir[0], s.water3DEmitterDir[1], s.water3DEmitterDir[2]};
        e.widthAxis = (dirMode == 2 || dirMode == 3) ? MACWater3D::Vec3{0.0f, 0.0f, 1.0f} : MACWater3D::Vec3{1.0f, 0.0f, 0.0f};
        e.inflowBoundary = s.water3DEmitterBC;
        e.pipeLength = 0.001f * std::max(0.0f, s.water3DEmitterPipeMM);
        // VIZIOR_WATER3D_EMITTER_STOP=S closes the tap at S s of simulated time (headless checks of a poured
        // amount, 2026-11-19); no control in the Inspector.
        static const float stopEnv = [] {
            const char* v = std::getenv("VIZIOR_WATER3D_EMITTER_STOP");
            return v ? (float)std::atof(v) : -1.0f;
        }();
        if (stopEnv > 0.0f) e.stopTime = stopEnv;
        auto same = [](const MACWater3D::EmitterSpec& a, const MACWater3D::EmitterSpec& b) {
            auto v = [](const MACWater3D::Vec3& p, const MACWater3D::Vec3& q) { return p.x == q.x && p.y == q.y && p.z == q.z; };
            return a.enabled == b.enabled && a.air == b.air && a.shape == b.shape && a.profile == b.profile &&
                   v(a.center, b.center) && v(a.direction, b.direction) && v(a.widthAxis, b.widthAxis) &&
                   a.diameter == b.diameter && a.width == b.width && a.height == b.height && a.flowRate == b.flowRate &&
                   a.meanSpeed == b.meanSpeed && a.startTime == b.startTime && a.stopTime == b.stopTime &&
                   a.inflowBoundary == b.inflowBoundary && a.pipeLength == b.pipeLength && a.bodyCells == b.bodyCells;
        };
        if (w3.emitterCount() == 0) { w3.addEmitter(e); changed = true; }
        // While a geometry control of the nozzle is being dragged (s.water3DEmitterEditing) the solver keeps the
        // last nozzle: it gets the new one when the control is released.
        else if (!(honourEditing && s.water3DEmitterEditing) && !same(e, w3.emitterSpec(0))) { w3.setEmitter(0, e); changed = true; }
    } else if (w3.emitterCount() > 0) {
        w3.clearEmitters();
        changed = true;
    }
    w3.refreshEmitters();
    return changed;
}

void step(MACWater3D& w3, UI::Settings& s, float dt) {
    w3.setDt(dt);
    // 2026-11-29: the live inflow of the channel and the rig (a changed rate is ramped in), the rig's dye per hole
    if (s.water3DSceneRunning == UI::kWater3DSceneChannel || s.water3DSceneRunning == UI::kWater3DSceneRig) {
        if (s.water3DSceneRunning == UI::kWater3DSceneRig) syncRigDye(w3, s);
        applyInflowControl(w3, s, w3.simulatedTime(), w3.simulatedTime() + (double)dt);
    }
    // The air brush emits a bubble at most every 1/rate seconds while held.
    s.water3DAirBrushTimer = std::max(0.0f, s.water3DAirBrushTimer - dt);
    if (s.water3DTwoPhase && s.water3DGeyserTimeLeft > 0.0f) {
        // Geyser (panel button): bubbles released at the bottom centre of the tank at the set rate (0 = a
        // continuous column topped up every step, which erupts).
        if (s.water3DGeyserRate <= 0.0f || s.water3DGeyserEmitTimer <= 0.0f) {
            const float gX = w3.nx * w3.dx;
            const float gZ = w3.nz * w3.dx;
            const float radius = std::max(w3.dx, s.water3DGeyserRadiusM);   // m
            const float floorY = ((float)std::max(1, w3.params.borderThickness) + 0.5f) * w3.dx;
            const MACWater3D::Vec3 center{0.5f * gX, floorY + radius, 0.5f * gZ};
            w3.addAirSourceSphere(center, radius, {0.0f, s.water3DGeyserSpeed, 0.0f});
            s.water3DGeyserEmitTimer = (s.water3DGeyserRate > 0.0f) ? 1.0f / s.water3DGeyserRate : 0.0f;
        }
        s.water3DGeyserEmitTimer = std::max(0.0f, s.water3DGeyserEmitTimer - dt);
        s.water3DGeyserTimeLeft = std::max(0.0f, s.water3DGeyserTimeLeft - dt);
    } else {
        s.water3DGeyserEmitTimer = 0.0f;
    }
    w3.step();
}

float ruleStep(const MACWater3D& w3, const UI::Settings& s, MACWater3D::StepLimit& binding) {
    const MACWater3D::TimeStepLimits limits = w3.timeStepLimits(s.dtMax, s.cfl, w3.stats().maxSpeed);
    const float dtCFL = std::min(limits.cellCrossing, limits.gravity);
    binding = limits.binding;
    float dt = std::min(s.dtMax, dtCFL);
    if (s.dtMin <= dtCFL) dt = std::max(dt, s.dtMin);
    return dt;
}

void configure(const UI::Settings& cfg, MACWater3D& water3DRef, bool asSetUp) {
    if (!asSetUp) water3DRef.setDt(cfg.offlineBakeFixedDt);
    MACWater3D::Params p3 = water3DRef.params;
    p3.waterDissipation = cfg.waterDissipation;
    p3.gravity = asSetUp ? sceneGravity(cfg) : cfg.waterGravity;   // the channel folds gravity into the pressure
    p3.velDamping = cfg.waterVelDamping;
    p3.openTop = asSetUp ? cfg.water3DOpenTop : false;   // the procedural hidden scene has always closed the top
    p3.pressureIters = cfg.water3DPressureIters;
    p3.pressureSolverMode = cfg.water3DPressureSolverMode;
    p3.useAPIC = cfg.water3DUseAPIC;
    p3.flipBlend = cfg.water3DFlipBlend;
    p3.pressureOmega = cfg.water3DPressureOmega;
    p3.pressureMGOmega = cfg.water3DPressureMGOmega;
    p3.pressureMGVCycles = cfg.water3DPressureMGVCycles;
    p3.pressureMGCoarseIters = cfg.water3DPressureMGCoarseIters;
    p3.densityProjection = cfg.water3DDensityProjection;
    p3.densityRelaxTime = cfg.water3DDensityRelaxTime;
    p3.reseedRelaxIters = cfg.water3DRelaxIters;
    p3.particlesPerCell = cfg.water3DParticlesPerCell;
    p3.maxParticles = cfg.water3DMaxParticles;
    p3.viscosity = cfg.water3DViscosity;
    p3.reseedRelaxStrength = cfg.water3DRelaxStrength;
    p3.twoPhase = cfg.water3DTwoPhase;
    p3.airDensity = cfg.water3DAirDensity;
    p3.surfaceTension = cfg.water3DSurfaceTension;
    p3.twoPhaseVolumeControl = cfg.water3DVolumeControl;
    p3.twoPhaseLiquidInterface = cfg.water3DLiquidInterface;
    p3.twoPhaseLiquidFaces = cfg.water3DLiquidInterface;
    p3.twoPhasePhaseCoefficients = cfg.water3DPhaseCoefficients;
    p3.twoPhaseRefillLiquid = cfg.water3DRefillLiquid;
    p3.twoPhasePocketVolume = cfg.water3DPocketVolume;
    p3.twoPhasePocketRelaxTime = cfg.water3DPocketRelaxTime;
    p3.twoPhasePocketMinCells = cfg.water3DPocketMinCells;
    p3.twoPhaseAirMaxSpeed = cfg.water3DAirMaxSpeed;
    p3.flipBlendRefTime = cfg.water3DFlipBlendRefTime;
    p3.pressureMGKeepSurface = cfg.water3DMGKeepSurface;
    p3.pressureFlexibleCG = cfg.water3DFlexibleCG;
    p3.viscosityWallOnFace = cfg.water3DViscWallOnFace;
    p3.viscosityConverge = cfg.water3DViscConverge;
    if (p3.twoPhase) {
        // The air fills every non-solid cell at particlesPerCell when the mode turns on; a smaller cap truncates
        // that fill silently.
        const long long need = (long long)water3DRef.nx * water3DRef.ny * water3DRef.nz
                             * (long long)std::max(1, p3.particlesPerCell) * 5 / 4 + 65536;
        if ((long long)p3.maxParticles < need) p3.maxParticles = (int)std::min<long long>(need, 50000000LL);
    }
    water3DRef.setParams(p3);

    MACWater3D::BackendPreference requestedWaterBackend = MACWater3D::BackendPreference::Auto;
    switch (cfg.water3DBackendMode) {
        case 1: requestedWaterBackend = MACWater3D::BackendPreference::CPU; break;
        case 2: requestedWaterBackend = MACWater3D::BackendPreference::CUDA; break;
        default: break;
    }
    water3DRef.setBackendPreference(requestedWaterBackend);
}

void startAsSetUp(MACWater3D& w3, UI::Settings& cfg) {
    w3.clearEmitters();
    w3.reset(1, 1, 1, 1.0f, kDtInitial);
    w3.setParams(MACWater3D::Params());
    applyTankToGrid(cfg);
    const int nx3 = std::max(1, cfg.water3DNX);
    const int ny3 = std::max(1, cfg.water3DNY);
    const int nz3 = std::max(1, cfg.water3DNZ);
    w3.reset(nx3, ny3, nz3, cellSizeOf(cfg, nx3, ny3, nz3), kDtInitial);
    seedScene(w3, cfg);
    configure(cfg, w3, true);
    syncEmitter(w3, cfg, false);
}

double liquidLitres(const MACWater3D& w3) {
    return 1000.0 * (double)w3.liquidParticleCountNow() * w3.particleVolume();
}

namespace { float gChannelScale = 1.0f; }   // 2026-11-29: CHANNEL_SCALE (1 = the scene as tested)
void setChannelScale(float s) { gChannelScale = (s > 0.0f && s <= 4.0f) ? s : 1.0f; }
float channelScale() { return gChannelScale; }

std::vector<ChannelPlate> channelPlates(const MACWater3D::Vec3& t) {
    const float c60 = 0.5f, s60 = 0.86602540f;
    const float k = gChannelScale;
    auto plate = [&](const char* name, float footX, bool top, bool tipDownstream) {
        ChannelPlate p;
        p.name = name;
        if (k != 1.0f) { footX *= k; p.length *= k; p.halfThickness *= k; p.wallOverlap *= k; }   // scale 1: untouched
        p.foot = {footX, top ? t.y : 0.0f, 0.5f * t.z};
        p.dir = {tipDownstream ? c60 : -c60, top ? -s60 : s60, 0.0f};
        p.normal = {-p.dir.y, p.dir.x, 0.0f};
        return p;
    };
    return {plate("A", 0.135f, false, false), plate("B", 0.215f, true, false), plate("C", 0.235f, false, true)};
}

MACWater3D::SolidSpec channelPlateSolid(const ChannelPlate& p, const MACWater3D::Vec3& t) {
    MACWater3D::SolidSpec s;
    s.name = std::string("plate ") + p.name;
    s.shape = MACWater3D::SolidShape::Box;
    const float mid = 0.5f * (p.length - p.wallOverlap);   // centre of the box along the centre line
    s.center = {p.foot.x + mid * p.dir.x, p.foot.y + mid * p.dir.y, 0.5f * t.z};
    s.widthAxis = p.dir;     // box x: along the plate
    s.axis = p.normal;       // box y: across the plate
    s.halfExtents = {0.5f * (p.length + p.wallOverlap), p.halfThickness, 0.5f * t.z + p.wallOverlap};
    s.thicken = false;       // 4 cells thick at 2 mm cells: nothing to thicken
    return s;
}

MACWater3D::EmitterSpec channelInletSpec(const MACWater3D& w3, float inletLps, bool flatProfile, float rampS, float rateFactor) {
    const MACWater3D::Vec3 tank = w3.tankInterior();
    MACWater3D::EmitterSpec e;
    e.shape = MACWater3D::EmitterShape::Rectangle;
    e.profile = flatProfile ? MACWater3D::EmitterProfile::Plug : MACWater3D::EmitterProfile::Parabolic;
    e.center = MACWater3D::Vec3{1.0e-4f * w3.dx, 0.5f * tank.y, 0.5f * tank.z};   // just inside the wall face
    e.direction = MACWater3D::Vec3{1.0f, 0.0f, 0.0f};
    e.widthAxis = MACWater3D::Vec3{0.0f, 0.0f, 1.0f};
    e.width = tank.z;
    e.height = tank.y;
    e.flowRate = 0.001f * inletLps * rateFactor;
    e.meanSpeed = 0.0f;
    e.startTime = 0.0f;
    e.rampTime = rampS;
    e.inflowBoundary = true;
    e.pipeLength = 0.0f;
    e.bodyCells = w3.effectiveBorderThickness();
    return e;
}

void dropOutletParticles(const MACWater3D& w3, std::vector<MACWater3D::Vec3>& pos, std::vector<MACWater3D::Vec3>& vel) {
    const float outX = (float)(w3.nx - w3.effectiveBorderThickness()) * w3.dx;
    std::size_t keep = 0;
    for (std::size_t n = 0; n < pos.size(); ++n)
        if (pos[n].x < outX) { pos[keep] = pos[n]; vel[keep] = vel[n]; ++keep; }
    pos.resize(keep); vel.resize(keep);
}

void channelFlowParams(MACWater3D::Params& p, bool outlet) {
    p.outletPlusX = outlet;
    p.gravity = 0.0f;
    p.ghostFluidSurface = false;   // the only surface is the outlet: p = 0 at the outlet cells' centres
}

void applySolverFixes(MACWater3D::Params& p) {
    p.pressureReflection = 0.9f;          // 0.9 / 1.9 of the pressure push before the move, the rest after it
    p.transferCompensation = 0.8f;        // the transfer's own loss measured and added back ...
    p.transferCompensationIters = 2;      // ... twice (XPIC(3) with a margin: 4 % of the loss stays)
    p.transferCompensationCutCells = 0.0f;   // ... but not on faces that touch a cut cell of an SDF solid
    p.particlesToWalls = true;            // particles up to the box walls, not half a cell off them
    p.viscosityPressurePredictor = true;  // the viscosity solve sees the last step's pressure push (wall slip of the splitting)
    p.densityCorrectsPositions = true;    // the density correction moves the particles, the velocity field stays divergence-free
    p.reseedAffine = true;                // a particle the reseeding moves reads its velocity and affine matrix like the others
}

float sceneGravity(const UI::Settings& s) {
    if (s.water3DSceneRunning == UI::kWater3DSceneRig) return s.water3DRigModeRunning == 1 ? 0.0f : s.waterGravity;   // the rig full: as the channel
    return (s.water3DSceneRunning == UI::kWater3DSceneChannel) ? 0.0f : s.waterGravity;
}

std::vector<InkPortMM> defaultChannelInkPorts() {
    std::vector<InkPortMM> ports;
    for (int q = 0; q < 4; ++q) ports.push_back(InkPortMM{20.0f + 20.0f * q, 50.0f, 4.0f, 4.0f, q % 2, 0.0f, 0.0f, 0.0f});
    return ports;
}

std::vector<InkPortMM> channelInkPorts(int kind, float depthMM, float heightMM, float stripeMM) {
    if (kind == kInkStripes) {
        std::vector<InkPortMM> ports;
        const float h = std::max(1.0f, stripeMM);
        const int n = std::max(1, (int)std::ceil(heightMM / h - 1.0e-4f));
        for (int k = 0; k < n; ++k) {
            const float lo = (k == 0) ? -1.0f : (float)k * h;
            const float hi = (k == n - 1) ? heightMM + 1.0f : (float)(k + 1) * h;
            ports.push_back(InkPortMM{0.5f * (lo + hi), 0.5f * depthMM, depthMM, hi - lo, k % 2, 0.0f, 0.0f, 0.0f});
        }
        return ports;
    }
    if (kind != kInkSheets) return defaultChannelInkPorts();
    std::vector<InkPortMM> ports;
    for (int q = 0; q < 4; ++q) ports.push_back(InkPortMM{20.0f + 20.0f * q, 0.5f * depthMM, depthMM, 8.0f, q % 2, 0.0f, 0.0f, 0.0f});
    return ports;
}

std::vector<InkPortMM> channelDyeLines(int count, float depthMM, float heightMM) {
    const int n = std::clamp(count, 1, 4);
    std::vector<InkPortMM> ports;
    for (int q = 0; q < n; ++q)
        ports.push_back(InkPortMM{heightMM * (float)(q + 1) / (float)(n + 1), 0.5f * depthMM, depthMM, 8.0f, q % 2, 0.0f, 0.0f, 0.0f});
    return ports;
}

std::vector<InkPortMM> channelDyeJets(int rows, int across, float sizeMM, float depthMM, float heightMM) {
    const int nr = std::clamp(rows, 1, 4), nc = std::clamp(across, 1, 4);
    const float d = std::clamp(sizeMM, 2.0f, 40.0f);
    std::vector<InkPortMM> ports;
    for (int r = 0; r < nr; ++r)
        for (int c = 0; c < nc; ++c) {
            InkPortMM p{heightMM * (float)(r + 1) / (float)(nr + 1), depthMM * (float)(c + 1) / (float)(nc + 1), d, d, r % 2, 0.0f, 0.0f, 0.0f};
            p.round = true;
            ports.push_back(p);
        }
    return ports;
}

MACWater3D::InkPort inkPortFromMM(const InkPortMM& pm, const MACWater3D::Vec3& po) {
    MACWater3D::InkPort ip;
    ip.emitter = 0;
    ip.lo[0] = -1.0f; ip.hi[0] = 1.0e3f;
    ip.lo[1] = po.y + 0.001f * (pm.y - 0.5f * pm.h); ip.hi[1] = po.y + 0.001f * (pm.y + 0.5f * pm.h);
    ip.lo[2] = po.z + 0.001f * (pm.z - 0.5f * pm.w); ip.hi[2] = po.z + 0.001f * (pm.z + 0.5f * pm.w);
    ip.colour = pm.colour; ip.start = pm.start; ip.on = pm.on; ip.off = pm.off;
    ip.round = pm.round;
    return ip;
}

// The channel's own settings, back to the solver's defaults when another scene starts in the same solver (the
// viewer keeps its solver and its Params across restarts).
static void clearChannelParams(MACWater3D& w3) {
    const MACWater3D::Params d;
    MACWater3D::Params p = w3.params;
    bool changed = false;
    auto put = [&](auto& dst, const auto& v) { if (!(dst == v)) { dst = v; changed = true; } };
    put(p.liquidFillsBox, d.liquidFillsBox);
    put(p.outletPlusX, d.outletPlusX);
    put(p.ghostFluidSurface, d.ghostFluidSurface);
    put(p.freeSlipWalls, d.freeSlipWalls);
    put(p.viscositySlipWalls, d.viscositySlipWalls);
    put(p.pressureReflection, d.pressureReflection);
    put(p.transferCompensation, d.transferCompensation);
    put(p.transferCompensationIters, d.transferCompensationIters);
    put(p.transferCompensationCutCells, d.transferCompensationCutCells);
    put(p.particlesToWalls, d.particlesToWalls);
    put(p.viscosityPressurePredictor, d.viscosityPressurePredictor);
    put(p.densityCorrectsPositions, d.densityCorrectsPositions);
    put(p.reseedAffine, d.reseedAffine);
    if (changed) w3.setParams(p);
}

void seedChannel(MACWater3D& w3, UI::Settings& s) {
    // The order and the values of Water3DRun --scene channel --inlet 1 --ink 1 with its defaults (developed
    // profile, 0.2 L/s, ramp 1 s, wall friction at the box walls and the plates, solver fixes, nearest ink).
    const MACWater3D::Vec3 tank = w3.tankInterior();
    const MACWater3D::Vec3 origin = w3.tankOrigin();
    for (const ChannelPlate& p : channelPlates(tank)) {
        MACWater3D::SolidSpec ps = channelPlateSolid(p, tank);
        ps.wallFriction = true;
        w3.addSolid(ps);
    }
    w3.refreshSolids();
    std::vector<MACWater3D::Vec3> pos, vel;
    latticeBlock(w3, 1.0f, 1.0f, 1.0f, pos, vel);
    // The inlet's rate (2026-11-29): Settings::water3DChannelLps, the scene default 0.2 L/s (kChannelInletLps); the viewer's
    // VIZIOR_WATER3D_INLET_LPS=Q (2026-11-28) sets it at start-up, the Sources tab while the scene runs (applyInflowControl).
    float inletLps = (s.water3DChannelLps > 0.0f && s.water3DChannelLps <= 2.0f) ? s.water3DChannelLps : kChannelInletLps;
    s.water3DInflowBuiltLps = s.water3DInflowFromLps = s.water3DInflowToLps = inletLps;
    s.water3DInflowRampStart = 0.0;
    const MACWater3D::EmitterSpec inlet = channelInletSpec(w3, inletLps, false, kChannelRampS, 1.0f);
    dropOutletParticles(w3, pos, vel);
    raiseParticleCap(w3, s, (int)std::min<std::size_t>(pos.size() + pos.size() / 4, (std::size_t)50000000));
    w3.addParticlesDirect(pos, vel);
    MACWater3D::Params p = w3.params;
    p.liquidFillsBox = true;      // no air in the box: a cell without particles is a gap in the sampling
    channelFlowParams(p, true);
    p.freeSlipWalls = false;      // the box walls hold the water (wall friction with an inlet)
    w3.setParams(p);
    w3.addEmitter(inlet);
    w3.refreshEmitters();
    p = w3.params;
    p.viscositySlipWalls = false;
    applySolverFixes(p);
    // Viewer try-out switch (2026-11-29): VIZIOR_WATER3D_SUBGRID=sigma|wale switches on the subgrid model (Params::subgridModel,
    // off by default; graphics card only).
    if (const char* v = std::getenv("VIZIOR_WATER3D_SUBGRID")) { const std::string s(v); p.subgridModel = (s == "wale") ? 1 : (s == "sigma") ? 2 : 0; }
    w3.setParams(p);
    for (const InkPortMM& pm : defaultChannelInkPorts()) w3.inkPorts.push_back(inkPortFromMM(pm, origin));
    w3.inkMoved = MACWater3D::InkMoved::Nearest;
    w3.inkEnabled = true;
    w3.resetInkCounters();
    syncInk(w3, s);   // the ports the settings have switched on
    syncDye(w3, s);   // the dye (2026-11-27), off unless the Dye group has it on
}

// ---- Live inflow control (2026-11-29) ----

namespace {
constexpr double kPiSetup = 3.14159265358979323846;
// The integral over [0, x] of the half cosine that rises from 0 to 1 over T (0 for x <= 0).
double rampShapeIntegral(double x, double T) {
    if (x <= 0.0) return 0.0;
    if (x >= T) return 0.5 * T + (x - T);
    return 0.5 * x - T / (2.0 * kPiSetup) * std::sin(kPiSetup * x / T);
}
}  // namespace

double inflowLpsAt(const UI::Settings& s, double t) {
    const double a = s.water3DInflowFromLps, b = s.water3DInflowToLps;
    const double x = (t - s.water3DInflowRampStart) / kInflowRampS;
    if (a == b || x >= 1.0) return b;
    if (x <= 0.0) return a;
    return a + (b - a) * 0.5 * (1.0 - std::cos(kPiSetup * x));
}

double inflowLpsMean(const UI::Settings& s, double t0, double t1) {
    const double a = s.water3DInflowFromLps, b = s.water3DInflowToLps;
    if (a == b) return b;
    if (!(t1 > t0)) return inflowLpsAt(s, t0);
    const double T = kInflowRampS, st = s.water3DInflowRampStart;
    const double share = (rampShapeIntegral(t1 - st, T) - rampShapeIntegral(t0 - st, T)) / (t1 - t0);
    return a + (b - a) * share;
}

void applyInflowControl(MACWater3D& w3, UI::Settings& s, double t0, double t1) {
    const int scene = s.water3DSceneRunning;
    if (!(s.water3DInflowBuiltLps > 0.0f) || w3.emitterCount() == 0) return;
    float target = 0.0f;
    int count = 0;
    if (scene == UI::kWater3DSceneChannel) { target = s.water3DChannelLps; count = 1; }   // emitter 0: the inlet
    else if (scene == UI::kWater3DSceneRig) { target = s.water3DRigLps; count = w3.emitterCount(); }   // every hole
    else return;
    target = std::clamp(target, 0.0f, 2.0f);
    if (target != s.water3DInflowToLps) {   // a new setting: the ramp starts from where the rate is now
        s.water3DInflowFromLps = (float)inflowLpsAt(s, t0);
        s.water3DInflowToLps = target;
        s.water3DInflowRampStart = t0;
    }
    if (s.water3DInflowFromLps != s.water3DInflowToLps && t0 - s.water3DInflowRampStart >= kInflowRampS)
        s.water3DInflowFromLps = s.water3DInflowToLps;   // the ramp is over
    // exactly 1 while nothing was changed: the run of before, bit for bit
    const double factor = (s.water3DInflowFromLps == s.water3DInflowToLps)
        ? ((s.water3DInflowToLps == s.water3DInflowBuiltLps) ? 1.0 : (double)s.water3DInflowToLps / (double)s.water3DInflowBuiltLps)
        : inflowLpsMean(s, t0, t1) / (double)s.water3DInflowBuiltLps;
    for (int q = 0; q < count && q < w3.emitterCount(); ++q)
        if (w3.emitterRateFactor(q) != factor) w3.setEmitterRateFactor(q, factor);
}

double inflowAppliedLps(const MACWater3D& w3, const UI::Settings& s) {
    int count = 0;
    if (s.water3DSceneRunning == UI::kWater3DSceneChannel) count = std::min(1, w3.emitterCount());
    else if (s.water3DSceneRunning == UI::kWater3DSceneRig) count = w3.emitterCount();
    double q = 0.0;
    for (int e = 0; e < count; ++e) q += w3.emitterReport(e).appliedFlowRate;
    return 1000.0 * q;
}

// ---- The rig (2026-11-29) ----

std::vector<RigHoleMM> rigHoles(int inlet, float holeMM) {
    std::vector<RigHoleMM> h;
    switch (inlet) {
        case kRigInletOne: h = {{44.0f, 50.0f, 25.0f}}; break;
        case kRigInletFive: h = {{60.0f, 20.0f, 12.0f}, {60.0f, 50.0f, 12.0f}, {60.0f, 80.0f, 12.0f}, {26.0f, 35.0f, 12.0f}, {26.0f, 65.0f, 12.0f}}; break;
        case kRigInletEight: h = {{60.0f, 17.0f, 10.0f}, {60.0f, 39.0f, 10.0f}, {60.0f, 61.0f, 10.0f}, {60.0f, 83.0f, 10.0f},
                                  {26.0f, 17.0f, 10.0f}, {26.0f, 39.0f, 10.0f}, {26.0f, 61.0f, 10.0f}, {26.0f, 83.0f, 10.0f}}; break;
        default: h = {{44.0f, 17.0f, 12.0f}, {44.0f, 39.0f, 12.0f}, {44.0f, 61.0f, 12.0f}, {44.0f, 83.0f, 12.0f}}; break;   // four in a row
    }
    if (holeMM > 0.0f) for (RigHoleMM& x : h) x.d = holeMM;
    return h;
}

const char* rigInletName(int inlet) {
    switch (inlet) { case kRigInletOne: return "1"; case kRigInletFive: return "5"; case kRigInletEight: return "8"; default: return "4"; }
}

int rigInletFromName(const char* name) {
    if (name == nullptr) return -1;
    for (int k = 0; k < kRigInletCount; ++k) if (std::strcmp(name, rigInletName(k)) == 0) return k;
    return -1;
}

std::vector<RigPlate> rigPlates(const UI::Settings& s, const MACWater3D::Vec3& t) {
    static const char* const names[3] = {"A", "B", "C"};
    static const bool back[3] = {false, true, false};   // A and C on the front wall, B on the back wall (the CAD)
    std::vector<RigPlate> plates;
    for (int q = 0; q < 3; ++q) {
        RigPlate p;
        p.name = names[q];
        p.backWall = back[q];
        const double th = (double)std::clamp(s.water3DRigPlateDeg[q], 0.0f, 180.0f) * kPiSetup / 180.0;
        const float x = 0.001f * std::clamp(s.water3DRigPlateXMM[q], 0.0f, kRigTroughMM);
        p.foot = {x, 0.0f, back[q] ? t.z : 0.0f};
        p.dir = {(float)std::cos(th), 0.0f, (float)(back[q] ? -std::sin(th) : std::sin(th))};
        p.normal = {-p.dir.z, 0.0f, p.dir.x};
        p.pinRadius = s.water3DRigPins ? 0.005f : 0.0f;
        plates.push_back(p);
    }
    return plates;
}

// The outlet wall (the user's drawing, 2026-11-29): a wall across the trough's end, to the full height, with a rectangular
// notch cut into its top edge, centred: three axis-aligned boxes (tank metres; `ov` reaches into the floor, the side walls
// and the lid so no water is left in a seam): under the notch, from the floor to the sill, across the whole width; and the
// two posts beside the notch, from the floor to the wall's top.  The wall's top is the sill + the notch's depth (the full
// height with the defaults: 75 + 25 = 100 mm); above a lower top the water would also pass beside the notch.
struct RigWallBox { const char* name; float c[3]; float h[3]; };
static std::vector<RigWallBox> rigOutletWallBoxes(const UI::Settings& s, const MACWater3D::Vec3& t, float ov) {
    const float H = t.y, D = t.z;
    const float sill = 0.001f * std::clamp(s.water3DRigSillMM, 4.0f, kRigHeightMM - 2.0f);
    const float width = std::min(D, 0.001f * std::clamp(s.water3DRigNotchWMM, 4.0f, kRigWidthMM));
    const float top = std::min(H, sill + 0.001f * std::clamp(s.water3DRigNotchDMM, 2.0f, kRigHeightMM));
    const float topOv = (top >= H - 1.0e-6f) ? ov : 0.0f;   // into the lid only when the wall reaches it
    const float x0 = 0.001f * kRigTroughMM, hx = 0.0005f * kRigWeirThickMM;
    const float zl = 0.5f * (D - width), zr = 0.5f * (D + width);
    std::vector<RigWallBox> b;
    b.push_back(RigWallBox{"outlet wall under the notch", {x0 + hx, 0.5f * (sill - ov), 0.5f * D}, {hx, 0.5f * (sill + ov), 0.5f * D + ov}});
    if (zl > 1.0e-6f) b.push_back(RigWallBox{"outlet wall front of the notch", {x0 + hx, 0.5f * (top + topOv - ov), 0.5f * (zl - ov)}, {hx, 0.5f * (top + topOv + ov), 0.5f * (zl + ov)}});
    if (zr < D - 1.0e-6f) b.push_back(RigWallBox{"outlet wall back of the notch", {x0 + hx, 0.5f * (top + topOv - ov), 0.5f * (zr + D + ov)}, {hx, 0.5f * (top + topOv + ov), 0.5f * (D - zr + ov)}});
    return b;
}

std::vector<MACWater3D::SolidSpec> rigSolids(const UI::Settings& s, const MACWater3D::Vec3& t, bool friction) {
    std::vector<MACWater3D::SolidSpec> out;
    // open air above the rim (Water3DRun --rig-air-mm, 2026-11-30): the grid is taller than the trough; the plates and pins
    // end at the rim (through the floor only).  The usual grid (no air above) is built exactly as before.
    const float rim = 0.001f * kRigHeightMM;
    const bool airAbove = t.y > rim + 1.0e-4f;
    for (const RigPlate& p : rigPlates(s, t)) {
        MACWater3D::SolidSpec b;   // the plate: from its pin to its tip, through the floor and the lid
        b.name = std::string("plate ") + p.name;
        b.shape = MACWater3D::SolidShape::Box;
        const float mid = 0.5f * (p.length - p.wallOverlap);
        b.center = {p.foot.x + mid * p.dir.x, airAbove ? 0.5f * (rim - p.wallOverlap) : 0.5f * t.y, p.foot.z + mid * p.dir.z};
        b.widthAxis = p.dir;      // box x: along the plate
        b.axis = p.normal;        // box y: across the plate (box z is then vertical)
        b.halfExtents = {0.5f * (p.length + p.wallOverlap), p.halfThickness, airAbove ? 0.5f * (rim + p.wallOverlap) : 0.5f * t.y + p.wallOverlap};
        b.thicken = false;        // 4 cells thick at 2 mm
        b.wallFriction = friction;
        out.push_back(b);
        if (p.pinRadius > 0.0f) {   // the pin: a round post on the wall, its axis in the wall's surface
            MACWater3D::SolidSpec c;
            c.name = std::string("pin ") + p.name;
            c.shape = MACWater3D::SolidShape::Cylinder;
            c.center = {p.foot.x, airAbove ? 0.5f * (rim - p.wallOverlap) : 0.5f * t.y, p.foot.z};
            c.axis = {0.0f, 1.0f, 0.0f};
            c.widthAxis = {1.0f, 0.0f, 0.0f};
            c.radius = p.pinRadius;
            c.length = airAbove ? rim + p.wallOverlap : t.y + 2.0f * p.wallOverlap;
            c.thicken = false;
            c.wallFriction = friction;
            out.push_back(c);
        }
    }
    for (const RigWallBox& b : rigOutletWallBoxes(s, t, kChannelPlateWallOverlap)) {   // the outlet wall with its notch
        MACWater3D::SolidSpec w;
        w.name = b.name;
        w.shape = MACWater3D::SolidShape::Box;
        w.center = {b.c[0], b.c[1], b.c[2]};
        w.axis = {0.0f, 1.0f, 0.0f};
        w.widthAxis = {1.0f, 0.0f, 0.0f};
        w.halfExtents = {b.h[0], b.h[1], b.h[2]};
        w.thicken = false;
        w.wallFriction = friction;
        out.push_back(w);
    }
    return out;
}

MACWater3D::EmitterSpec rigHoleSpec(const MACWater3D& w3, const RigHoleMM& h, float contraction, float lps, float totalArea) {
    MACWater3D::EmitterSpec e;
    e.shape = MACWater3D::EmitterShape::Circle;
    e.profile = MACWater3D::EmitterProfile::Plug;
    e.center = MACWater3D::Vec3{1.0e-4f * w3.dx, 0.001f * h.y, 0.001f * h.z};   // just inside the wall face
    e.direction = MACWater3D::Vec3{1.0f, 0.0f, 0.0f};
    e.widthAxis = MACWater3D::Vec3{0.0f, 0.0f, 1.0f};
    e.diameter = 0.001f * h.d * std::sqrt(std::clamp(contraction, 0.3f, 1.0f));   // the jet's diameter
    const float area = 0.25f * 3.14159265f * e.diameter * e.diameter;
    e.flowRate = (totalArea > 0.0f) ? 0.001f * lps * area / totalArea : 0.0f;    // the hole's share by area
    e.meanSpeed = 0.0f;
    e.startTime = 0.0f;
    e.rampTime = kChannelRampS;
    e.inflowBoundary = true;
    e.pipeLength = 0.0f;
    e.bodyCells = w3.effectiveBorderThickness();
    return e;
}

void rigSignature(const UI::Settings& s, float out[UI::kWater3DRigSigLen]) {
    const float v[UI::kWater3DRigSigLen] = {(float)s.water3DRigMode, (float)s.water3DRigInlet, s.water3DRigHoleMM, s.water3DRigContraction,
                                            s.water3DRigSillMM, s.water3DRigPlateXMM[0], s.water3DRigPlateXMM[1], s.water3DRigPlateXMM[2],
                                            s.water3DRigPlateDeg[0], s.water3DRigPlateDeg[1], s.water3DRigPlateDeg[2],
                                            s.water3DRigPins ? 1.0f : 0.0f, (float)s.water3DRigFriction, s.water3DRigNotchWMM, s.water3DRigNotchDMM, 0.0f};
    for (int k = 0; k < UI::kWater3DRigSigLen; ++k) out[k] = v[k];
}

double rigFloorAreaM2(const UI::Settings& s) {
    double a = 0.001 * kRigTroughMM * 0.001 * kRigWidthMM;
    for (int q = 0; q < 3; ++q) {
        a -= 0.052 * 0.008;                                                     // a plate's footprint
        if (s.water3DRigPins) a -= 0.5 * 3.14159265358979 * 0.005 * 0.005;     // half a pin (the other half is in the wall)
    }
    return a;
}

void seedRig(MACWater3D& w3, UI::Settings& s) {
    const MACWater3D::Vec3 tank = w3.tankInterior();
    const bool full = (s.water3DRigMode == 1);
    const bool filled = (s.water3DRigMode == 2);   // start empty's scene with the water already up to the notch's sill, at rest
    s.water3DRigModeRunning = full ? 1 : (filled ? 2 : 0);
    rigSignature(s, s.water3DRigRunningSig);
    // no-slip walls and solids: the full mode as the channel; the empty mode by default as the tank scenes (free slip)
    const bool friction = (s.water3DRigFriction < 0) ? full : (s.water3DRigFriction != 0);
    for (const MACWater3D::SolidSpec& spec : rigSolids(s, tank, friction)) w3.addSolid(spec);
    w3.refreshSolids();
    const std::vector<RigHoleMM> holes = rigHoles(s.water3DRigInlet, s.water3DRigHoleMM);
    const float cc = std::clamp(s.water3DRigContraction, 0.3f, 1.0f);
    float totalArea = 0.0f;
    for (const RigHoleMM& h : holes) { const float d = 0.001f * h.d * std::sqrt(cc); totalArea += 0.25f * 3.14159265f * d * d; }
    const float lps = std::clamp(s.water3DRigLps, 0.001f, 2.0f);
    s.water3DRigLps = lps;
    s.water3DInflowBuiltLps = s.water3DInflowFromLps = s.water3DInflowToLps = lps;
    s.water3DInflowRampStart = 0.0;
    const long long cells = (long long)w3.nx * w3.ny * w3.nz * std::max(1, w3.params.particlesPerCell);
    if (full) {   // completely full at rest, none in the outlet cells (they would leave at the first step)
        std::vector<MACWater3D::Vec3> pos, vel;
        latticeBlock(w3, 1.0f, 1.0f, 1.0f, pos, vel);
        dropOutletParticles(w3, pos, vel);
        raiseParticleCap(w3, s, (int)std::min<std::size_t>(pos.size() + pos.size() / 4, (std::size_t)50000000));
        w3.addParticlesDirect(pos, vel);
    } else {      // empty: room for the trough full to its top and the jets on top of it
        raiseParticleCap(w3, s, (int)std::min<long long>(cells + cells / 4, 50000000LL));
        if (filled) {   // the trough (not the chamber) at rest up to the notch's sill (whole cells: the cells whose centre is under it)
            const MACWater3D::Vec3 o = w3.tankOrigin();
            const float sill = 0.001f * std::clamp(s.water3DRigSillMM, 4.0f, kRigHeightMM - 2.0f);
            std::vector<MACWater3D::Vec3> pos, vel;
            latticeBlock(w3, 1.0f, (o.y + sill) / ((float)w3.ny * w3.dx), 1.0f, pos, vel);
            const float xWall = o.x + 0.001f * kRigTroughMM;
            std::size_t keep = 0;
            for (std::size_t n = 0; n < pos.size(); ++n)
                if (pos[n].x < xWall) { pos[keep] = pos[n]; vel[keep] = vel[n]; ++keep; }
            pos.resize(keep); vel.resize(keep);
            w3.addParticlesDirect(pos, vel);
        }
    }
    MACWater3D::Params p = w3.params;
    p.outletPlusX = true;          // the far face of the chamber behind the outlet wall: the water that went through the notch leaves there
    if (full) {
        p.liquidFillsBox = true;   // no air in the box (as the channel)
        channelFlowParams(p, true);   // gravity folded into the pressure, no ghost-fluid surface (the only surface is the outlet)
    }
    p.freeSlipWalls = !friction;
    w3.setParams(p);
    for (const RigHoleMM& h : holes) w3.addEmitter(rigHoleSpec(w3, h, cc, lps, totalArea));
    w3.refreshEmitters();
    p = w3.params;
    p.viscositySlipWalls = !friction;
    if (full) applySolverFixes(p);   // where the box is full of water (as the channel); not at a free surface (plan row 45)
    w3.setParams(p);
    syncRigDye(w3, s);
}

bool syncRigDye(MACWater3D& w3, const UI::Settings& s) {
    if (s.water3DSceneRunning != UI::kWater3DSceneRig) return false;
    bool changed = syncDye(w3, s);   // factor, scheme, tracers per cell (on / off and the ports: below)
    // The Dye switch starts and stops the holes' dye (off by default: the rig fills with clear water first).  The dye
    // already in the water keeps moving after it is switched off: the dye's work stays on while tracers are in the water
    // (Clear dye empties it).  Switched on, only the water that comes in from then on is dyed (tracers are born at the holes).
    const bool keep = w3.dyeTracersOn() && w3.dyeTracersAlive() > 0;
    const bool on = !s.water3DTwoPhase && (s.water3DDyeOn || keep);
    if (w3.dyeEnabled != on) { w3.dyeEnabled = on; changed = true; }
    const bool freeSurface = (s.water3DRigModeRunning != 1);
    if (w3.dyeFreeSurface != freeSurface) { w3.dyeFreeSurface = freeSurface; changed = true; }
    std::vector<MACWater3D::InkPort> want;
    const MACWater3D::Vec3 o = w3.tankOrigin();
    for (int q = 0; q < w3.emitterCount() && q < kRigMaxHoles; ++q) {
        if (!s.water3DDyeOn || !s.water3DRigDyeHole[q]) continue;
        const MACWater3D::EmitterSpec& e = w3.emitterSpec(q);
        MACWater3D::InkPort ip;   // the round port that is the hole's jet
        ip.emitter = q;
        ip.lo[0] = -1.0f; ip.hi[0] = 1.0e3f;
        const float r = 0.5f * e.diameter;
        ip.lo[1] = o.y + e.center.y - r; ip.hi[1] = o.y + e.center.y + r;
        ip.lo[2] = o.z + e.center.z - r; ip.hi[2] = o.z + e.center.z + r;
        ip.colour = std::clamp(s.water3DRigDyeOneColour ? s.water3DRigDyeColourAll : s.water3DRigDyeColour[q], 0, 2);
        ip.round = true;
        if (s.water3DDyePulsed) { ip.on = std::max(0.02f, s.water3DDyePulseOn); ip.off = std::max(0.02f, s.water3DDyePulseOff); }
        want.push_back(ip);
    }
    auto same = [](const MACWater3D::InkPort& a, const MACWater3D::InkPort& b) {
        for (int c = 0; c < 3; ++c) if (a.lo[c] != b.lo[c] || a.hi[c] != b.hi[c]) return false;
        return a.emitter == b.emitter && a.colour == b.colour && a.start == b.start && a.on == b.on && a.off == b.off && a.round == b.round;
    };
    bool portsChanged = want.size() != w3.dyePorts.size();
    for (std::size_t q = 0; !portsChanged && q < want.size(); ++q) portsChanged = !same(want[q], w3.dyePorts[q]);
    if (portsChanged) { w3.dyePorts = want; changed = true; }
    return changed;
}

std::vector<OverlayBox> rigOverlayBoxes(const UI::Settings& s, const MACWater3D& w3) {
    std::vector<OverlayBox> out;
    const MACWater3D::Vec3 t = w3.tankInterior(), o = w3.tankOrigin();
    for (const RigPlate& p : rigPlates(s, t)) {
        const float half = 0.5f * p.length;
        OverlayBox b{};
        b.c[0] = o.x + p.foot.x + half * p.dir.x; b.c[1] = o.y + 0.5f * t.y; b.c[2] = o.z + p.foot.z + half * p.dir.z;
        b.ax[0][0] = p.dir.x;    b.ax[0][1] = 0.0f; b.ax[0][2] = p.dir.z;
        b.ax[1][0] = p.normal.x; b.ax[1][1] = 0.0f; b.ax[1][2] = p.normal.z;
        b.ax[2][0] = 0.0f;       b.ax[2][1] = 1.0f; b.ax[2][2] = 0.0f;
        b.h[0] = half; b.h[1] = p.halfThickness; b.h[2] = 0.5f * t.y;
        out.push_back(b);
    }
    for (const RigWallBox& b : rigOutletWallBoxes(s, t, 0.0f)) {   // the outlet wall's three boxes
        OverlayBox w{};
        for (int a = 0; a < 3; ++a) w.h[a] = b.h[a];
        w.c[0] = o.x + b.c[0]; w.c[1] = o.y + b.c[1]; w.c[2] = o.z + b.c[2];
        w.ax[0][0] = 1.0f; w.ax[1][1] = 1.0f; w.ax[2][2] = 1.0f;
        out.push_back(w);
    }
    return out;
}

const DyeColour& dyeColour(int channel) {
    static const DyeColour table[3] = { {"red", 235, 48, 42}, {"green", 64, 216, 88}, {"white", 255, 244, 206} };
    return table[channel < 0 ? 0 : (channel > 2 ? 2 : channel)];
}

int dyePortChannel(int q, int ports, int colours) {
    const int fromTop = std::max(0, ports - 1 - q);
    if (colours >= 3) return 2 - fromTop % 3;   // white, green, red from the top down
    return 1 - fromTop % 2;                     // green, red from the top down
}

bool syncDye(MACWater3D& w3, const UI::Settings& s) {
    const bool on = UI::Water3DSceneHasDye(s.water3DSceneRunning) && s.water3DDyeOn && !s.water3DTwoPhase;   // the channel, the rig (2026-11-29)
    bool changed = false;
    if (w3.dyeEnabled != on) { w3.dyeEnabled = on; changed = true; }
    const int factor = s.water3DDyeFactor >= 2 ? 2 : 1;
    if (w3.dyeFactor != factor) { w3.dyeFactor = factor; changed = true; }
    // 2026-11-28: the scheme (tracer particles / the grid field) and the tracers per dye cell and axis
    const int scheme = s.water3DDyeScheme != 0 ? 1 : 0;
    if (w3.dyeScheme != scheme) { w3.dyeScheme = scheme; changed = true; }
    const int tracers = std::clamp(s.water3DDyeTracers, 1, 3);
    if (w3.dyeTracersPerAxis != tracers) { w3.dyeTracersPerAxis = tracers; changed = true; }
    if (s.water3DSceneRunning != UI::kWater3DSceneChannel) return changed;
    const MACWater3D::Vec3 tank = w3.tankInterior();
    // three layouts: stripes, jets (2026-11-28: round ports in rows, not uniform through the depth), or 1-4 lines
    // (any other kind is taken as lines)
    const bool jets = s.water3DDyePortKind == kDyeJets;
    const int jetsAcross = std::clamp(s.water3DDyeJetsAcross, 1, 4);
    const std::vector<InkPortMM> ports = (s.water3DDyePortKind == kInkStripes)
        ? channelInkPorts(kInkStripes, 1000.0f * tank.z, 1000.0f * tank.y, std::max(2.0f, s.water3DDyeStripeMM))
        : jets ? channelDyeJets(s.water3DDyeLines, jetsAcross, s.water3DDyeJetMM, 1000.0f * tank.z, 1000.0f * tank.y)
               : channelDyeLines(s.water3DDyeLines, 1000.0f * tank.z, 1000.0f * tank.y);
    std::vector<MACWater3D::InkPort> want;
    for (const InkPortMM& pm : ports) want.push_back(inkPortFromMM(pm, w3.tankOrigin()));
    for (std::size_t q = 0; q < want.size(); ++q) {   // colours (2026-11-28): white on top, then green, then red (or green, red); jets: by row
        const int rows = jets ? (int)want.size() / jetsAcross : (int)want.size();
        want[q].colour = dyePortChannel(jets ? (int)q / jetsAcross : (int)q, rows, s.water3DDyeColours >= 3 ? 3 : 2);
    }
    if (s.water3DDyePulsed)   // pulsed injection (2026-11-28): every port on for "on" s, off for "off" s, repeating
        for (MACWater3D::InkPort& p : want) { p.on = std::max(0.02f, s.water3DDyePulseOn); p.off = std::max(0.02f, s.water3DDyePulseOff); }
    auto same = [](const MACWater3D::InkPort& a, const MACWater3D::InkPort& b) {
        for (int c = 0; c < 3; ++c) if (a.lo[c] != b.lo[c] || a.hi[c] != b.hi[c]) return false;
        return a.emitter == b.emitter && a.colour == b.colour && a.start == b.start && a.on == b.on && a.off == b.off && a.round == b.round;
    };
    bool portsChanged = want.size() != w3.dyePorts.size();
    for (std::size_t q = 0; !portsChanged && q < want.size(); ++q) portsChanged = !same(want[q], w3.dyePorts[q]);
    if (portsChanged) { w3.dyePorts = want; changed = true; }
    return changed;
}

bool syncInk(MACWater3D& w3, const UI::Settings& s) {
    if (s.water3DSceneRunning != UI::kWater3DSceneChannel) return false;
    std::vector<MACWater3D::InkPort> want;
    if (s.water3DInkOn && !s.water3DTwoPhase) {   // two-phase spawns carry no ink (plan step 9): the ports shut
        const MACWater3D::Vec3 tank = w3.tankInterior();
        const std::vector<InkPortMM> ports = channelInkPorts(s.water3DInkPortKind, 1000.0f * tank.z, 1000.0f * tank.y, s.water3DInkStripeMM);
        for (std::size_t q = 0; q < ports.size(); ++q)   // stripes: every layer; streaks and sheets: the four switches
            if (s.water3DInkPortKind == kInkStripes || (q < 4 && s.water3DInkPortOn[q])) want.push_back(inkPortFromMM(ports[q], w3.tankOrigin()));
    }
    auto same = [](const MACWater3D::InkPort& a, const MACWater3D::InkPort& b) {
        for (int c = 0; c < 3; ++c) if (a.lo[c] != b.lo[c] || a.hi[c] != b.hi[c]) return false;
        return a.emitter == b.emitter && a.colour == b.colour && a.start == b.start && a.on == b.on && a.off == b.off;
    };
    bool changed = want.size() != w3.inkPorts.size();
    for (std::size_t q = 0; !changed && q < want.size(); ++q) changed = !same(want[q], w3.inkPorts[q]);
    if (changed) w3.inkPorts = want;
    w3.inkEnabled = true;   // keep passing the ink already in the water (reseeding) and counting it
    return changed;
}

void clearInk(MACWater3D& w3) {
    if (w3.isCudaEnabled()) w3.syncHostParticles();
    for (MACWater3D::Particle& p : w3.particles) { p.ink0 = 0.0f; p.ink1 = 0.0f; }
    w3.hostParticlesEdited();   // CUDA: the host set replaces the device's; CPU: nothing (the host set is the state)
    w3.resetInkCounters();
}

double frameIntervalFromMs(float ms) {
    const double v = (double)ms;
    if (!(v > 0.0)) return 0.0;
    const long long n = std::llround(1000.0 / v);
    if (n >= 1 && n <= 1000000 && (float)(1000.0 / (double)n) == ms) return 1.0 / (double)n;   // a whole frame rate
    return 0.001 * v;
}

bool FrameClock::stepTowardsFrame(MACWater3D& w3, UI::Settings& s) {
    // Frame k belongs to the simulated time k x frameInterval.  Until that time is reached the solver takes the
    // steps its own rule gives, the last one shortened so the frame time is hit exactly.
    const double target = frameTime(nextFrame);
    const double remaining = target - w3.simulatedTime();
    if (!(remaining > 1.0e-6 * frameInterval)) return false;
    MACWater3D::StepLimit binding = MACWater3D::StepLimit::Cap;
    const float ruleDt = ruleStep(w3, s, binding);
    const int pieces = std::max(1, (int)std::ceil(remaining / (double)std::max(1.0e-9f, ruleDt) - 1.0e-6));
    const float dt = (float)(remaining / (double)pieces);
    step(w3, s, dt);
    const bool shortened = (pieces == 1) && dt < ruleDt * (1.0f - 1.0e-4f);   // the frame time, not the rule, set this one
    const int setByIndex = shortened ? 4
                         : (binding == MACWater3D::StepLimit::CellCrossing) ? 1
                         : (binding == MACWater3D::StepLimit::Gravity) ? 2
                         : (binding == MACWater3D::StepLimit::Floor) ? 3 : 0;
    ++setBy[setByIndex];
    ++setByThisFrame[setByIndex];
    ++stepsTotal;
    ++stepsThisFrame;
    dtMinSeen = (stepsThisFrame == 1) ? dt : std::min(dtMinSeen, dt);
    dtMaxSeen = (stepsThisFrame == 1) ? dt : std::max(dtMaxSeen, dt);
    return true;
}

void FrameClock::frameTaken() {
    if (nextFrame > 0) {
        stepsMin = (nextFrame == 1) ? stepsThisFrame : std::min(stepsMin, stepsThisFrame);
        stepsMax = std::max(stepsMax, stepsThisFrame);
    }
    stepsThisFrame = 0;
    for (int& n : setByThisFrame) n = 0;
    ++nextFrame;
}

std::string frameRecordHeader() {
    return "# frame t_s steps dt_min_ms dt_max_ms particles liquid_cells max_speed_m_s rms_speed_m_s liquid_L emitter_delivered_L emitter_requested_L\n";
}

std::string frameRecordLine(const MACWater3D& w3, const FrameClock& c, int frame) {
    const MACWater3D::Stats& st = w3.stats();
    char line[512];
    std::snprintf(line, sizeof(line), "%d %.6f %d %.4f %.4f %d %d %.4f %.5f %.6f %.6f %.6f\n", frame, w3.simulatedTime(),
                  c.stepsThisFrame, 1000.0f * c.dtMinSeen, 1000.0f * c.dtMaxSeen, st.particleCount, st.liquidCells, st.maxSpeed,
                  st.rmsParticleSpeed, liquidLitres(w3),
                  w3.emitterCount() > 0 ? 1000.0 * w3.emitterReport(0).delivered : 0.0,
                  w3.emitterCount() > 0 ? 1000.0 * w3.emitterReport(0).requested : 0.0);
    return line;
}

std::string unitsRecordText(const MACWater3D& w3, const UI::Settings& cfg, const FrameClock& c, const char* caller) {
    std::ostringstream units;
    MACWater3D::UnitsContext ctx;
    ctx.dtCap = cfg.dtMax;
    ctx.cfl = cfg.cfl;
    ctx.dtFloor = cfg.dtMin;
    ctx.caller = caller;
    units << w3.unitsRecord(ctx);
    const int framesDone = c.nextFrame;
    const int intervals = std::max(0, framesDone - 1);
    units << "bake_frames = " << c.totalFrames << "\n"
          << "bake_frames_written = " << framesDone << "\n"
          << "bake_frame_interval = " << c.frameInterval << " s  # simulated time between two frames\n"
          << "bake_simulated_time = " << w3.simulatedTime() << " s\n"
          << "bake_steps_total = " << c.stepsTotal << "\n"
          << "bake_steps_per_frame_min = " << (intervals > 0 ? c.stepsMin : 0) << "\n"
          << "bake_steps_per_frame_mean = " << (intervals > 0 ? (double)c.stepsTotal / (double)intervals : 0.0) << "\n"
          << "bake_steps_per_frame_max = " << (intervals > 0 ? c.stepsMax : 0) << "\n"
          << "bake_steps_set_by = cap " << c.setBy[0] << ", cell crossing " << c.setBy[1] << ", gravity " << c.setBy[2]
          << ", floor " << c.setBy[3] << ", frame time " << c.setBy[4] << "\n"
          << "bake_liquid_at_start = " << c.startLitres << " L\n"
          << "bake_liquid_now = " << liquidLitres(w3) << " L\n";
    return units.str();
}

std::string manifestSetUpLines(const MACWater3D& w3, const UI::Settings& cfg, const FrameClock& c) {
    std::ostringstream manifest;
    manifest << "Simulated time per frame (s): " << c.frameInterval << "\n";
    manifest << "Time step: the solver's rule (cap " << cfg.dtMax << " s, CFL " << cfg.cfl << ", floor "
             << cfg.dtMin << " s), a frame is taken at exactly frame x time per frame\n";
    manifest << "Water 3D grid: " << w3.nx << " x " << w3.ny << " x " << w3.nz << "\n";
    manifest << "Water 3D box size (m): " << w3.boxSize() << "\n";
    manifest << "Water 3D cell size (mm): " << 1000.0f * w3.dx << "\n";
    manifest << "Start scene: " << (cfg.water3DScene != 0 ? UI::Water3DSceneName(cfg.water3DScene) : "empty tank") << "\n";
    manifest << "Solid: " << (cfg.water3DSolid != 0 ? UI::Water3DSolidName(cfg.water3DSolid) : "none") << "\n";
    manifest << "Two-phase air: " << (w3.params.twoPhase ? "yes" : "no") << "\n";
    manifest << "Top: " << (w3.params.openTop ? "open" : "closed") << "\n";
    if (w3.emitterCount() > 0) {
        const MACWater3D::EmitterReport er = w3.emitterReport(0);
        manifest << "Nozzle: " << (w3.emitterSpec(0).air ? "air" : "liquid") << ", opening " << 1.0e6 * er.area << " mm^2, "
                 << 1000.0 * er.flowRate << " L/s, mean speed " << er.meanSpeed << " m/s, "
                 << (w3.emitterSpec(0).enabled ? "tap open" : "tap closed") << "\n";
    } else {
        manifest << "Nozzle: none\n";
    }
    if (cfg.water3DSceneRunning == UI::kWater3DSceneChannel) {   // the channel's inlet is the nozzle line above
        manifest << "Ink: " << w3.inkPorts.size() << " " << (cfg.water3DInkPortKind == kInkStripes ? "stripe" : cfg.water3DInkPortKind == kInkSheets ? "sheet" : "streak")
                 << " ports emitting" << (cfg.water3DInkOn ? "" : " (Ink switched off)")
                 << ", a moved particle takes the nearest one's ink\n";
        if (w3.dyeEnabled)
            manifest << "Dye: on, " << (cfg.water3DDyePortKind == kInkStripes ? std::string("stripes")
                         : cfg.water3DDyePortKind == kDyeJets ? std::to_string(std::clamp(cfg.water3DDyeLines, 1, 4)) + " x " + std::to_string(std::clamp(cfg.water3DDyeJetsAcross, 1, 4)) + " round jets"
                         : std::to_string(std::clamp(cfg.water3DDyeLines, 1, 4)) + " lines")
                     << ", grid factor " << w3.dyeFactorClamped() << " (" << w3.dyeNx() << " x " << w3.dyeNy() << " x " << w3.dyeNz() << " dye cells, "
                     << 1000.0f * w3.dyeCellSize() << " mm), "
                     << (w3.dyeTracersOn() ? "tracer particles (" + std::to_string((int)std::pow(w3.dyeTracersPerAxisClamped(), 3)) + " per dye cell, no numerical blur)" : std::string("grid field (semi-Lagrangian, blurs)"))
                     << (cfg.water3DDyePulsed ? ", pulsed " + std::to_string(cfg.water3DDyePulseOn) + " s on / " + std::to_string(cfg.water3DDyePulseOff) + " s off" : std::string(", steady"))
                     << ", " << (cfg.water3DDyeColours >= 3 ? "3 colours (white on top, green, red)" : "2 colours (green on top, red)")
                     << ", no physical diffusion\n";
        else
            manifest << "Dye: off\n";
    }
    if (cfg.water3DSceneRunning == UI::kWater3DSceneRig) {   // 2026-11-29
        manifest << "Rig: " << (cfg.water3DRigModeRunning == 1 ? "started full (lid, full of water, out through the notch in the outlet wall)"
                                : cfg.water3DRigModeRunning == 2 ? "started filled to the notch's sill at rest (open trough, gravity, free surface)"
                                                               : "started empty (open trough, gravity, free surface, out through the notch in the outlet wall)")
                 << ", inlet plate of " << w3.emitterCount() << " hole(s), jet diameter "
                 << (w3.emitterCount() > 0 ? 1000.0f * w3.emitterSpec(0).diameter : 0.0f) << " mm, " << cfg.water3DRigLps << " L/s in all, outlet notch " << cfg.water3DRigNotchWMM << " x "
                 << cfg.water3DRigNotchDMM << " mm, sill " << cfg.water3DRigSillMM << " mm, plates A/B/C at " << cfg.water3DRigPlateXMM[0] << "/" << cfg.water3DRigPlateXMM[1] << "/"
                 << cfg.water3DRigPlateXMM[2] << " mm, " << cfg.water3DRigPlateDeg[0] << "/" << cfg.water3DRigPlateDeg[1] << "/" << cfg.water3DRigPlateDeg[2]
                 << " deg from downstream, walls " << (w3.params.freeSlipWalls ? "free slip" : "no-slip") << "\n";
        manifest << "Dye: " << (w3.dyeEnabled ? std::to_string(w3.dyePorts.size()) + " hole(s) dyed" + (w3.dyeFreeSurface ? ", tracers that leave the water removed and counted" : "")
                                              : std::string("off")) << "\n";
    }
    manifest << "Liquid at the start (L): " << c.startLitres << "\n";
    manifest << "Units record: units.txt (rewritten when the bake ends); per-frame record: frames.txt\n";
    return manifest.str();
}

std::string manifestEndLines(const MACWater3D& w3, const FrameClock& c) {
    std::ostringstream manifest;
    const int intervals = std::max(0, c.nextFrame - 1);
    manifest << "Frames written: " << c.nextFrame << ", simulated time (s): " << w3.simulatedTime() << "\n";
    manifest << "Steps: " << c.stepsTotal << " in all; per frame min " << (intervals > 0 ? c.stepsMin : 0)
             << ", mean " << (intervals > 0 ? (double)c.stepsTotal / (double)intervals : 0.0) << ", max "
             << (intervals > 0 ? c.stepsMax : 0) << "\n";
    manifest << "Steps set by: cap " << c.setBy[0] << ", cell crossing " << c.setBy[1] << ", gravity "
             << c.setBy[2] << ", floor " << c.setBy[3] << ", frame time " << c.setBy[4] << "\n";
    manifest << "Liquid (L): " << c.startLitres << " at the start, " << liquidLitres(w3) << " at the end\n";
    if (w3.emitterCount() > 0) {
        const MACWater3D::EmitterReport er = w3.emitterReport(0);
        manifest << "Nozzle delivered (L): " << 1000.0 * er.delivered << " of " << 1000.0 * er.requested << " requested, blocked "
                 << 1000.0 * er.blocked << "\n";
    }
    return manifest.str();
}

}  // namespace Water3DSetup
