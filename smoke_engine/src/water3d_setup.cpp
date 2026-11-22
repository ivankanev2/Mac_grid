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
        "EMITTER_POS", "EMITTER_DIR", "EMITTER_BC", "EMITTER_PIPE_MM"};
    return names;
}

void applyStartOptions(UI::Settings& ui, const OptionLookup& get) {
    //   SCENE=dambreak|pool|bubble|bottle sets the "Start scene" of the Water 3D tank.
    if (const char* scene = get("SCENE")) ui.water3DScene = UI::Water3DSceneFromName(scene);
    //   SOLID=glass|pipe|sphere|box sets the "Solid" of the Water 3D tank (plan row 5).
    if (const char* solid = get("SOLID")) ui.water3DSolid = UI::Water3DSolidFromName(solid);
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
    s.water3DSceneRunning = s.water3DScene;
    // The solid of the Inspector (Scene tab, s.water3DSolid; plan row 5), before the liquid so the scene is
    // seeded around it.
    s.water3DSolidRunning = s.water3DSolid;
    w3.clearSolids();
    if (s.water3DSolid != 0) {
        for (const MACWater3D::SolidSpec& spec : MACWater3D::solidPreset(UI::Water3DSolidName(s.water3DSolid), w3.tankInterior(), w3.dx))
            w3.addSolid(spec);
    }
    w3.refreshSolids();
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
    p3.gravity = cfg.waterGravity;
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

std::vector<ChannelPlate> channelPlates(const MACWater3D::Vec3& t) {
    const float c60 = 0.5f, s60 = 0.86602540f;
    auto plate = [&](const char* name, float footX, bool top, bool tipDownstream) {
        ChannelPlate p;
        p.name = name;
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
    const float mid = 0.5f * (p.length - kChannelPlateWallOverlap);   // centre of the box along the centre line
    s.center = {p.foot.x + mid * p.dir.x, p.foot.y + mid * p.dir.y, 0.5f * t.z};
    s.widthAxis = p.dir;     // box x: along the plate
    s.axis = p.normal;       // box y: across the plate
    s.halfExtents = {0.5f * (p.length + kChannelPlateWallOverlap), p.halfThickness, 0.5f * t.z + kChannelPlateWallOverlap};
    s.thicken = false;       // 4 cells thick at 2 mm cells: nothing to thicken
    return s;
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
