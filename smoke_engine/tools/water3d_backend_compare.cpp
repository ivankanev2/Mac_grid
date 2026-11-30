// Headless driver for the 3D water solver.
//
//   Water3DBackendCompare [--nx N] [--ny N] [--nz N] [--steps N] [--dt DT]
//                         [--backend cpu|gpu|both] [--scene dambreak|pool|jet|pour|tap|airnozzle|glass|pipe|obstacle]
//                         [--ppc N] [--max-particles N] [--relax 0|1]
//                         [--print-every N]
//
// "both" (default) runs the CPU reference and the CUDA backend on the same
// scene and compares their fields after syncing the device state to the host.
// Every run prints per-step timing, particle count drift (volume), the
// post-projection divergence and the pressure solver iterations, which is the
// evidence used to judge accuracy and performance changes.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "Sim/mac_water3d.h"
#include "Sim/Water3D/water3d_test_scenes.h"

namespace {

bool g_disableReseed = false;
float g_poolHeight = 0.40f;
bool g_poolHeightGiven = false;
float g_nozzlePeriod = 0.4f;   // nozzle scene: seconds between bubbles (0 = top the sphere up every step: a
                               // continuous column, which is a chimney in an incompressible model and erupts)
float g_tilt = 0.05f;          // slosh scene: surface height at the x walls is pool height -+ this fraction of the box height
float g_columnRatio = 2.0f;    // column scene: height of the column over its width (Martin & Moyce's n^2)
bool g_audit = false;          // --audit 1: per-stage energy audit of the CPU step (MACWater3D::EnergyAudit)
float g_boxSize = 1.0f;        // --box-size: length in metres of the longest grid side (cell size = this / cells)

// Nozzle emitter (plan row 4, MACWater3D::EmitterSpec): the scenes tap and
// airnozzle add one, --emitter 1 adds it to any scene.  Sizes and positions
// that are not given follow the tank (MACWater3D::tankInterior): see
// configureEmitter.
struct EmitterArgs {
    int add = 0;
    std::string shape = "circle", profile = "plug";
    float diameterMM = -1.0f, widthMM = -1.0f, heightMM = -1.0f;
    float flowLps = -1.0f, speed = -1.0f;
    bool havePos = false, haveDir = false, haveAxis = false;
    MACWater3D::Vec3 pos, dir, axis;
    float start = 0.0f, stop = -1.0f;
    int bc = 1, air = -1, bodyCells = 2;
    float pipeMM = 0.0f;
};
EmitterArgs g_emitterArgs;

bool parseVec3(const std::string& text, MACWater3D::Vec3& out) {
    return std::sscanf(text.c_str(), "%f,%f,%f", &out.x, &out.y, &out.z) == 3;
}

// The emitter of a scene in tank coordinates (metres from the inner wall
// corner): defaults for the tap (top centre, down, a twelfth of the tank
// width across, 1 m/s x sqrt(box)) and the air nozzle (floor centre, up).
// SDF solids (plan row 5, MACWater3D::SolidSpec): the scenes glass (a tap
// pouring into a glass standing on the floor), pipe (a nozzle inside a
// horizontal pipe closed behind it, under water) and obstacle (a stream onto
// a sphere, --obstacle box: a box tilted 30 degrees) add them, sized by the
// tank; --solid-mesh PATH adds a closed OBJ mesh (metres x --solid-scale) at
// --solid-pos X,Y,Z (tank metres); --staircase 1 sets the same solids as
// voxel cells (the path before row 5) for comparisons; --solid-export DIR
// writes each solid as simulated as DIR/solid_N.obj (metres, tank
// coordinates) for Houdini.  --solid-friction 1 makes the scene's solids hold
// the water at their surface (plan step 11, SolidSpec::wallFriction).
std::string g_obstacle = "sphere";
int g_solidFriction = 0;
std::string g_solidMesh;
float g_solidScale = 1.0f;
MACWater3D::Vec3 g_solidPos{0.0f, 0.0f, 0.0f};
bool g_haveSolidPos = false;
int g_staircase = 0;
std::string g_solidExport;

struct SceneSolids {
    bool glass = false, pipe = false, obstacle = false;
    float glassCx = 0.0f, glassCz = 0.0f, glassRi = 0.0f, glassRo = 0.0f, glassFloor = 0.0f, glassRim = 0.0f;
    float pipeX0 = 0.0f, pipeX1 = 0.0f, pipeY = 0.0f, pipeZ = 0.0f, pipeRi = 0.0f, pipeWall = 0.0f;
    MACWater3D::Vec3 sphereC{};
    float sphereR = 0.0f;
};
SceneSolids g_sceneSolids;
double g_pipeFluxSum = 0.0;
long long g_pipeFluxSamples = 0;

bool isSolidScene(const std::string& scene) { return scene == "glass" || scene == "pipe" || scene == "obstacle"; }

void addSceneSolids(MACWater3D& sim, const std::string& scene) {
    SceneSolids& g = g_sceneSolids;
    g = SceneSolids{};
    const MACWater3D::Vec3 t = sim.tankInterior();
    // the viewer's presets (MACWater3D::solidPreset)
    const std::string preset = scene == "glass" ? "glass" : scene == "pipe" ? "pipe" : scene == "obstacle" ? g_obstacle : "";
    const std::vector<MACWater3D::SolidSpec> specs = MACWater3D::solidPreset(preset, t, sim.dx);
    for (MACWater3D::SolidSpec s : specs) { s.wallFriction = g_solidFriction != 0; sim.addSolid(s); }
    if (scene == "glass" && !specs.empty()) {
        const MACWater3D::SolidSpec& s = specs[0];
        g.glass = true;
        g.glassCx = s.center.x; g.glassCz = s.center.z; g.glassRi = s.radius; g.glassFloor = s.base; g.glassRim = s.length;
    } else if (scene == "pipe" && !specs.empty()) {
        const MACWater3D::SolidSpec& s = specs[0];
        g.pipe = true;
        g.pipeX0 = s.center.x - 0.5f * s.length; g.pipeX1 = s.center.x + 0.5f * s.length; g.pipeY = s.center.y; g.pipeZ = s.center.z;
        g.pipeRi = s.radius;
        g.pipeWall = std::max(s.wall, 2.0f * sim.dx);
    } else if (scene == "obstacle" && !specs.empty()) {
        g.obstacle = true;
        if (specs[0].shape == MACWater3D::SolidShape::Sphere) { g.sphereC = specs[0].center; g.sphereR = specs[0].radius; }
    }
    if (!g_solidMesh.empty()) {
        MACWater3D::SolidSpec m;
        m.name = "mesh";
        m.shape = MACWater3D::SolidShape::Mesh;
        m.meshPath = g_solidMesh;
        m.meshScale = g_solidScale;
        m.center = g_haveSolidPos ? g_solidPos : MACWater3D::Vec3{0.5f * t.x, 0.5f * t.y, 0.5f * t.z};
        sim.addSolid(m);
    }
    sim.refreshSolids();
    for (int q = 0; q < sim.solidCount(); ++q) {
        const MACWater3D::SolidReport r = sim.solidReport(q);
        std::cout << "solid" << q << " shape=" << MACWater3D::solidShapeName(sim.solidSpec(q).shape)
                  << " status=" << MACWater3D::solidStatusName(r.status) << " volume_m3=" << r.volume
                  << " volume_on_grid_m3=" << r.volumeOnGrid << " sim_wall_mm=" << 1000.0 * r.simWall
                  << " cells_covered=" << r.cellsCovered << " cells_cut=" << r.cellsCut
                  << (r.message.empty() ? "" : " note=\"" + r.message + "\"") << "\n";
        if (g.glass && q == 0) g.glassRo = g.glassRi + (float)r.simWall;
    }
    const MACWater3D::SolidGridReport gr = sim.solidGridReport();
    std::cout << "solid_grid faces_cut=" << gr.facesCut << " faces_closed=" << gr.facesClosed << " cells_covered=" << gr.cellsCovered
              << " cells_cut=" << gr.cellsCut << " build_ms=" << gr.buildMs << "\n";
    if (!g_solidExport.empty()) {
        for (int q = 0; q < sim.solidCount(); ++q) {
            const std::string path = g_solidExport + "/solid_" + std::to_string(q) + ".obj";
            std::cout << "solid_export " << path << " ok=" << (sim.exportSolidObj(q, path) ? 1 : 0) << "\n";
        }
    }
    if (g_staircase) {
        // the same solids as voxel cells (cell centre inside), before row 5
        std::vector<uint8_t> mask((std::size_t)sim.nx * sim.ny * sim.nz, 0);
        const MACWater3D::Vec3 o = sim.tankOrigin();
        for (int k = 0; k < sim.nz; ++k)
            for (int j = 0; j < sim.ny; ++j)
                for (int i = 0; i < sim.nx; ++i) {
                    const MACWater3D::Vec3 c{(i + 0.5f) * sim.dx - o.x, (j + 0.5f) * sim.dx - o.y, (k + 0.5f) * sim.dx - o.z};
                    if (sim.solidDistance(c) < 0.0f) mask[(std::size_t)(i + sim.nx * (j + sim.ny * k))] = 1;
                }
        sim.clearSolids();
        sim.refreshSolids();
        sim.setVoxelSolids(mask);
        MACWater3D::Params p = sim.params;
        p.emitterCoveredInflow = false;
        sim.setParams(p);
        std::cout << "staircase=1 (voxel solids, whole nozzle faces)\n";
    }
}

void ensureParticleCapacity(MACWater3D& sim, std::size_t needed);

// Liquid on the seeding lattice below `height` (fraction of the tank) and
// outside every solid (cut cells hold their open part's share).
void seedAroundSolids(MACWater3D& sim, float height) {
    const MACWater3D::Vec3 o = sim.tankOrigin();
    const MACWater3D::Vec3 t = sim.tankInterior();
    const int ppc = std::max(1, sim.params.particlesPerCell);
    const int n1 = (int)std::ceil(std::cbrt((float)ppc));
    std::vector<MACWater3D::Vec3> pos, vel;
    for (int k = 0; k < sim.nz; ++k)
        for (int j = 0; j < sim.ny; ++j)
            for (int i = 0; i < sim.nx; ++i) {
                if (sim.solid[(std::size_t)(i + sim.nx * (j + sim.ny * k))]) continue;
                for (int c = 0; c < n1; ++c)
                    for (int b = 0; b < n1; ++b)
                        for (int a = 0; a < n1; ++a) {
                            const MACWater3D::Vec3 g{(i + (a + 0.5f) / n1) * sim.dx, (j + (b + 0.5f) / n1) * sim.dx, (k + (c + 0.5f) / n1) * sim.dx};
                            const MACWater3D::Vec3 tp{g.x - o.x, g.y - o.y, g.z - o.z};
                            if (tp.y > height * t.y || tp.y < 0.0f) continue;
                            if (sim.hasSdfSolids() && sim.solidDistance(tp) <= 0.0f) continue;
                            pos.push_back(g);
                            vel.push_back({0.0f, 0.0f, 0.0f});
                        }
            }
    if (pos.empty()) return;
    ensureParticleCapacity(sim, pos.size());
    sim.addParticlesDirect(pos, vel);
}

MACWater3D::EmitterSpec configureEmitter(const MACWater3D& sim, const std::string& scene) {
    const EmitterArgs& a = g_emitterArgs;
    const MACWater3D::Vec3 tank = sim.tankInterior();
    const bool airScene = (scene == "airnozzle");
    MACWater3D::EmitterSpec e;
    e.air = (a.air >= 0) ? (a.air != 0) : airScene;
    e.shape = a.shape == "rect" ? MACWater3D::EmitterShape::Rectangle
            : a.shape == "slot" ? MACWater3D::EmitterShape::Slot : MACWater3D::EmitterShape::Circle;
    e.profile = a.profile == "parabolic" ? MACWater3D::EmitterProfile::Parabolic
              : a.profile == "power7" ? MACWater3D::EmitterProfile::PowerLaw7 : MACWater3D::EmitterProfile::Plug;
    const float across = (airScene ? 1.0f / 16.0f : 1.0f / 12.0f) * tank.x;
    e.diameter = a.diameterMM > 0.0f ? 0.001f * a.diameterMM : across;
    e.width = a.widthMM > 0.0f ? 0.001f * a.widthMM : 2.0f * across;
    e.height = a.heightMM > 0.0f ? 0.001f * a.heightMM : 0.5f * across;
    e.center = a.havePos ? a.pos : MACWater3D::Vec3{0.5f * tank.x, airScene ? 0.0f : 0.85f * tank.y, 0.5f * tank.z};
    e.direction = a.haveDir ? a.dir : MACWater3D::Vec3{0.0f, airScene ? 1.0f : -1.0f, 0.0f};
    if (scene == "pipe") {
        // inside the pipe, 4 cells ahead of its cap, along +x; 0.6 of its bore
        const SceneSolids& g = g_sceneSolids;
        if (!a.havePos) e.center = {g.pipeX0 + 10.0f * sim.dx, g.pipeY, g.pipeZ};
        if (!a.haveDir) e.direction = {1.0f, 0.0f, 0.0f};
        if (a.diameterMM <= 0.0f) e.diameter = 1.2f * g.pipeRi;
    }
    if (a.haveAxis) e.widthAxis = a.axis;
    if (a.flowLps > 0.0f) { e.flowRate = 0.001f * a.flowLps; e.meanSpeed = 0.0f; }
    else { e.flowRate = 0.0f; e.meanSpeed = a.speed > 0.0f ? a.speed : std::sqrt(sim.boxSize()); }
    e.startTime = a.start;
    e.stopTime = a.stop;
    e.inflowBoundary = a.bc != 0;
    e.pipeLength = 0.001f * std::max(0.0f, a.pipeMM);
    e.bodyCells = std::max(1, a.bodyCells);
    return e;
}

struct CompareStats {
    double rms = 0.0;
    double linf = 0.0;
    double meanAbs = 0.0;
};

CompareStats compareField(const std::vector<float>& a, const std::vector<float>& b) {
    CompareStats out;
    if (a.size() != b.size() || a.empty()) return out;
    long double sumSq = 0.0;
    long double sumAbs = 0.0;
    double linf = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        const double ad = std::fabs(d);
        sumSq += static_cast<long double>(d) * static_cast<long double>(d);
        sumAbs += ad;
        linf = std::max(linf, ad);
    }
    out.rms = std::sqrt(static_cast<double>(sumSq / static_cast<long double>(a.size())));
    out.meanAbs = static_cast<double>(sumAbs / static_cast<long double>(a.size()));
    out.linf = linf;
    return out;
}

bool parseIntArg(char** begin, char** end, const char* name, int& out) {
    for (char** it = begin; it != end; ++it) {
        if (std::strcmp(*it, name) == 0 && (it + 1) != end) {
            out = std::atoi(*(it + 1));
            return true;
        }
    }
    return false;
}

bool parseFloatArg(char** begin, char** end, const char* name, float& out) {
    for (char** it = begin; it != end; ++it) {
        if (std::strcmp(*it, name) == 0 && (it + 1) != end) {
            out = std::strtof(*(it + 1), nullptr);
            return true;
        }
    }
    return false;
}

bool parseStringArg(char** begin, char** end, const char* name, std::string& out) {
    for (char** it = begin; it != end; ++it) {
        if (std::strcmp(*it, name) == 0 && (it + 1) != end) {
            out = *(it + 1);
            return true;
        }
    }
    return false;
}

void printUsage(const char* argv0) {
    std::cout
        << "Usage: " << argv0
        << " [--nx N] [--ny N] [--nz N] [--steps N] [--dt DT] [--backend cpu|gpu|both]\n"
        << "       [--scene dambreak|pool|jet|pour|bubble|bottle|nozzle|slosh|column|bubbletank|tap|airnozzle|glass|pipe|obstacle]\n"
        << "       [--ppc N] [--max-particles N] [--relax 0|1]\n"
        << "       [--print-every N] [--density 0|1] [--tau SECONDS] [--open-top 0|1] [--free-slip 0|1] [--ptol X] [--source-time T] [--pool-height F] [--ghost 0|1]\n"
        << "       [--coarse-iters N] [--reseed-interval N] [--viscosity NU] [--diffuse-iters N] [--extrap-iters N] [--apic 0|1] [--reseed 0|1] [--cfl C]\n"
        << "       [--two-phase 0|1] [--air-density RHO] [--sigma N_PER_M] [--volume-control 0|1] [--bump 0|1] [--two-phase-mg 0|1] [--air-cap M_PER_S] [--vol-refdt S] [--nozzle-period S]\n"
        << "       [--tilt F] [--audit 0|1] [--phase-coef 0|1] [--refill-liquid 0|1] [--refill-clearance CELLS] [--liquid-interface 0|1] [--liquid-faces 0|1] [--carve-radius CELLS]\n"
        << "       [--column-ratio N2] [--mg-keep-surface 0|1] [--flexible-cg 0|1] [--visc-wall-on-face 0|1]\n"
        << "       [--box-size METRES] [--reference-box METRES] [--gravity-limit C] [--dissipation F]\n"
        << "       [--tank W,H,D --cell-mm MM] [--units-record 1] [--flip-ref-time S] [--visc-converge 0|1]\n"
        << "       [--pocket-volume 0|1] [--pocket-tau S] [--pocket-min-cells N]\n"
        << "       [--emitter 0|1] [--emitter-shape circle|rect|slot] [--emitter-profile plug|parabolic|power7]\n"
        << "       [--emitter-diameter-mm MM] [--emitter-size-mm W,H] [--emitter-flow-lps L] [--emitter-speed M_PER_S]\n"
        << "       [--emitter-pos X,Y,Z] [--emitter-dir X,Y,Z] [--emitter-width-axis X,Y,Z] [--emitter-start S] [--emitter-stop S]\n"
        << "       [--emitter-bc 0|1] [--emitter-pipe-mm MM] [--emitter-air 0|1] [--emitter-body-cells N]\n"
        << "       [--obstacle sphere|box] [--solid-mesh PATH.obj] [--solid-scale S] [--solid-pos X,Y,Z] [--staircase 0|1] [--solid-friction 0|1]\n"
        << "       [--solid-export DIR]\n"
        << "  glass / pipe / obstacle (plan row 5, SDF solids with cut cells): a tap pouring into a glass on the floor,\n"
        << "          a nozzle inside a horizontal pipe closed behind it under water (grid flux through its middle\n"
        << "          section against Q), a stream onto a sphere (--obstacle box: a box tilted 30 degrees); sized by the\n"
        << "          tank.  --solid-mesh adds a closed OBJ mesh to any scene; --staircase 1 sets the same solids as voxel\n"
        << "          cells with whole nozzle faces (before row 5); --solid-export writes DIR/solid_N.obj as simulated.\n"
        << "  tap / airnozzle: a nozzle emitter (MACWater3D::EmitterSpec, plan row 4) pouring liquid from the top centre\n"
        << "          (down, a twelfth of the tank width across) or blowing air from the floor centre (up, a sixteenth),\n"
        << "          onto / into a pool of --pool-height (0 = an empty tank); --emitter 1 adds it to any other scene.\n"
        << "          --emitter-flow-lps L gives the flow rate in litres per second, else --emitter-speed the mean speed\n"
        << "          (default 1 m/s x sqrt(box)); positions in metres of the tank (inside the walls); --emitter-bc 0 drops\n"
        << "          the inflow boundary (particles only).  Lines print emitter_l=delivered/requested litres, refused_l and the\n"
        << "          emitter's status (ok, off, inactive, too_small: under 2 cells across, no_faces, speed_limited).\n"
        << "  --pocket-volume 0|1: Params::twoPhasePocketVolume, closed air pockets keep their volume (default 1);\n"
        << "          --pocket-tau S its relaxation time in the reference box (default 0.02), --pocket-min-cells N the\n"
        << "          smallest pocket held in cells of volume (default 32).  Per-step lines print pockets=held,\n"
        << "          pocket_vol=volume/target (m^3), pocket_err=largest |volume - target| / target, pocket_ms.\n"
        << "  --tank W,H,D --cell-mm MM: the tank's inner size in metres (inside the solid borders) and the cell size; the\n"
        << "          grid counts follow (MACWater3D::gridForTank) and --nx/--ny/--nz/--box-size are ignored.  The scenes\n"
        << "          stay fractions of the grid.\n"
        << "  --units-record 1: print the solver's units record (every physical parameter with its unit, grid, cell and\n"
        << "          tank size, the time step rule, the scaled constants).  Pressures are printed in Pa.\n"
        << "  --flip-ref-time S: Params::flipBlendRefTime (the blend is kept per S seconds; 0 = per step).\n"
        << "  --visc-converge 0|1: Params::viscosityConverge (0 = at most --diffuse-iters sweeps / iterations).\n"
        << "  --box-size METRES: length of the longest grid side, solid borders included (default 1); it changes the cell\n"
        << "          size and nothing else (--dt, --viscosity and the source speeds stay as given, in SI units).\n"
        << "  --reference-box METRES: Params::referenceBoxSize, the box in which the solver's constants that carry units\n"
        << "          (--tau, --ptol, --vol-refdt) are as written (default 1; 0 = never scaled with the box).\n"
        << "  --gravity-limit C: Params::gravityStepLimit, dt <= sqrt(C dx / g) (default 1, 0 = off).  The step is\n"
        << "          min(--dt, --cfl dx / max speed, that limit), not below 2 % of --dt; --cfl 0 keeps --dt fixed.\n"
        << "  --dissipation F: Params::waterDissipation, the fraction of the liquid particles kept per 20 ms in the\n"
        << "          reference box (default 1 = off).\n"
        << "  The paper's rules (the behaviour before 2026-11-05): --liquid-interface 0 --liquid-faces 0 --phase-coef 0\n"
        << "  --refill-liquid 1 --refill-clearance 0 --carve-radius 0 --volume-control 1.\n"
        << "  bubble: pool with a spherical air pocket; bottle: inverted bottle full of liquid above a pool (gulping).\n"
        << "  nozzle: pool with an air bubble released at the bottom centre every --nozzle-period seconds (default 0.4) while\n"
        << "          the source is on; 0 tops the sphere up every step (a continuous column, which erupts).\n"
        << "  slosh:  pool whose free surface is tilted along x by --tilt F (fraction of the box height at the walls,\n"
        << "          default 0.05) and released: the decay test, no sources.\n"
        << "  column: Martin & Moyce (1952) dam break: a column of width a and height --column-ratio N2 (default 2) times a\n"
        << "          against the back wall of a tank 6 a long (a = inner cells in x / 6), e.g. --nx 100 --ny 44 --nz 12.\n"
        << "  bubbletank: one bubble of radius R near the bottom of a tall tank (16 x 22 x 16 R inside the borders),\n"
        << "          e.g. --nx 84 --ny 114 --nz 84 --two-phase 1.  tools/water3d_benchmark.cpp scores both and slosh.\n"
        << "  --two-phase 1 runs MultiFLIP (air as a second fluid) on the chosen backend(s).\n"
        << "  Every progress line carries the particles' mechanical energy in joules (ke, pe: liquid; ke_air, pe_air;\n"
        << "  e_liq = ke + pe; e_mech = all four; y_max: highest liquid particle; pe_phi: level-set potential energy).\n"
        << "  --audit 1 adds the per-stage energy changes of the CPU step since the previous line (audit_J ...).\n";
}

struct RunSummary {
    const char* label = "";
    const char* backendName = "";
    bool cudaActive = false;
    double totalMs = 0.0;
    double meanStepMs = 0.0;
    double meanPressureMs = 0.0;
    double meanPressureIters = 0.0;
    double maxPostDiv = 0.0;
    double maxPreDiv = 0.0;
    int particlesStart = 0;
    int particlesEnd = 0;
    int liquidCells = 0;
    float maxSpeed = 0.0f;
    float hydrostaticError = -1.0f;  // relative error of p at the pool floor (pool scene)
    float maxDensityError = 0.0f;    // largest relative particle-density excess seen
    int particlesLeft = 0;           // outflow through the open top
    double levelMeasured = 0.0;      // mean free-surface height above the floor
    int stepsDone = 0;
    double simulatedTime = 0.0;
    int limitSteps[5] = {0, 0, 0, 0, 0};   // steps whose dt was set by the cap, cell crossing, gravity, the floor, a nozzle stream
    double dtSmallest = 0.0;
    double dtLargest = 0.0;
    double bytesAllocatedMB = 0.0;   // backend buffers (estimate) at the end of the run
    float deviceMemoryFraction = 0.0f;
    float rmsParticleSpeed = 0.0f;   // at the end of the run (rest-state measure)
    double liquidVolumeLitres = 0.0;  // at the end of the run
    double liquidMassKg = 0.0;
    SimStageTimings timings;
    // Energy record of the run (liquid mechanical energy = kinetic + potential of the liquid particles).
    double liquidEnergyFirst = 0.0;  // after the first step
    double liquidEnergyEnd = 0.0;
    double liquidEnergyMaxRise = 0.0;   // largest increase above an earlier minimum
    double liquidEnergyRiseTime = 0.0;  // when that maximum was reached
    double liquidKineticPeak = 0.0;
    double liquidKineticEnd = 0.0;
    double airKineticPeak = 0.0;
    double liquidRestPotential = 0.0;   // flat pool of the same particle count at particlesPerCell per cell
    float liquidHeightPeak = 0.0f;      // highest liquid particle seen
    double liquidHeightPeakTime = 0.0;
    int liquidNearLidPeak = 0;          // most liquid particles within two cells of the lid (bubble / nozzle probes)
    // Envelope of the liquid's kinetic energy: its local maxima in time (the
    // mechanical energy of a sloshing mode when the surface passes through
    // level) and the largest increase from one maximum to a later one.  The
    // potential energy of the particles carries the particle-density noise
    // (+-0.2 % of 600 J in a 3 J wave), the kinetic energy does not.
    std::vector<std::pair<double, double>> kineticPeaks;   // (time, J)
    double kineticPeakMaxIncrease = 0.0;
    double liquidEnergyMeanFirst = 0.0;  // mean liquid mechanical energy over the first / last quarter of the run
    double liquidEnergyMeanLast = 0.0;
    MACWater3D::EnergyAudit auditTotal;
};

// The particle cap must hold the seeded block plus room for reseeding, or a
// pool above ~96^3 is silently truncated into a partial block (the app
// raises the cap the same way when it seeds a scene).
void ensureParticleCapacity(MACWater3D& sim, std::size_t needed) {
    long long want = (long long)needed + std::max<long long>(65536, (long long)needed / 8);
    if (sim.params.twoPhase) {
        // The air already fills the whole box at particlesPerCell when the
        // scene is seeded, and the air of the receiving cells is dropped only
        // after the liquid is uploaded, so the cap must hold both at once.
        const long long cells = (long long)sim.nx * sim.ny * sim.nz;
        const long long airFill = cells * (long long)std::max(1, sim.params.particlesPerCell);
        want = std::max(want, airFill * 5 / 4 + 65536);
        want = std::max(want, airFill + (long long)needed + 65536);
    }
    if ((long long)sim.params.maxParticles >= want) return;
    MACWater3D::Params p = sim.params;
    p.maxParticles = (int)std::min<long long>(want, 2000000000LL);
    sim.setParams(p);
    std::cout << "max_particles_raised_to=" << p.maxParticles << "\n";
}

void seedScene(MACWater3D& sim, const std::string& scene) {
    const float domainX = sim.nx * sim.dx;
    const float domainY = sim.ny * sim.dx;
    const float domainZ = sim.nz * sim.dx;
    const MACWater3D::Vec3 still{0.0f, 0.0f, 0.0f};

    if (isSolidScene(scene)) {
        // glass: empty unless --pool-height is given; pipe: under water
        // (0.85 of the tank); obstacle: a thin pool (0.1)
        const float h = scene == "pipe" ? 0.85f : scene == "obstacle" ? 0.10f : (g_poolHeightGiven ? g_poolHeight : 0.0f);
        if (h > 0.0f) seedAroundSolids(sim, h);
        return;
    }

    if (scene == "pool" || scene == "pour" || scene == "nozzle" || scene == "slosh" || scene == "tap" || scene == "airnozzle") {
        // Still pool filling the lower g_poolHeight of the box (default 40 %):
        // hydrostatic test.  Particles are kept by their own height, so a
        // fractional height leaves the top row partially filled.  The slosh
        // scene tilts the surface along x (same volume) and lets it go.
        // (Seeding shared with tools/water3d_benchmark.cpp: water3d_test_scenes.h.)
        std::vector<MACWater3D::Vec3> pos;
        std::vector<MACWater3D::Vec3> vel;
        if (g_poolHeight > 0.0f) {
            water3d_scenes::seedTiltedPool(sim, pos, vel, g_poolHeight, (scene == "slosh") ? g_tilt : 0.0f);
            ensureParticleCapacity(sim, pos.size());
            sim.addParticlesDirect(pos, vel);
        }
        return;
    }

    if (scene == "column") {
        // Martin & Moyce (1952) column against the back wall of a tank six
        // column widths long (Sim/Water3D/water3d_test_scenes.h).
        const water3d_scenes::ColumnGeometry g = water3d_scenes::columnGeometry(sim, g_columnRatio);
        std::vector<MACWater3D::Vec3> pos;
        std::vector<MACWater3D::Vec3> vel;
        water3d_scenes::seedColumn(sim, pos, vel, g);
        ensureParticleCapacity(sim, pos.size());
        sim.addParticlesDirect(pos, vel);
        return;
    }

    if (scene == "bubbletank") {
        // One bubble near the bottom of a tall tank (rise speed, two-phase).
        const water3d_scenes::BubbleGeometry g = water3d_scenes::bubbleTankGeometry(sim);
        std::vector<MACWater3D::Vec3> pos;
        std::vector<MACWater3D::Vec3> vel;
        water3d_scenes::seedBubble(sim, pos, vel, g);
        ensureParticleCapacity(sim, pos.size());
        sim.addParticlesDirect(pos, vel);
        return;
    }

    if (scene == "jet") {
        sim.addWaterSourceSphere({0.5f * domainX, 0.32f * domainY, 0.5f * domainZ}, 0.14f * domainX, still);
        return;
    }

    if (scene == "bubble") {
        // Pool with a spherical air pocket (Sim/Water3D/water3d_test_scenes.h).
        const water3d_scenes::BubbleGeometry g = water3d_scenes::bubbleGeometry(sim);
        std::vector<MACWater3D::Vec3> pos;
        std::vector<MACWater3D::Vec3> vel;
        water3d_scenes::seedBubble(sim, pos, vel, g);
        ensureParticleCapacity(sim, pos.size());
        sim.addParticlesDirect(pos, vel);
        return;
    }

    if (scene == "bottle") {
        // Inverted bottle full of liquid above a pool, mouth in the air.
        const water3d_scenes::BottleGeometry g = water3d_scenes::bottleGeometry(sim);
        sim.setVoxelSolids(water3d_scenes::bottleSolidMask(sim, g));
        std::vector<MACWater3D::Vec3> pos;
        std::vector<MACWater3D::Vec3> vel;
        water3d_scenes::seedBottle(sim, pos, vel, g);
        ensureParticleCapacity(sim, pos.size());
        sim.addParticlesDirect(pos, vel);
        return;
    }

    // Dam break: a block in one corner, 45% x 70% y 45% z of the box.
    std::vector<MACWater3D::Vec3> pos;
    std::vector<MACWater3D::Vec3> vel;
    const int ppc = std::max(1, sim.params.particlesPerCell);
    const int n1 = (int)std::ceil(std::cbrt((float)ppc));
    for (int k = 0; k < sim.nz; ++k) {
        for (int j = 0; j < sim.ny; ++j) {
            for (int i = 0; i < sim.nx; ++i) {
                const float cx = (i + 0.5f) * sim.dx;
                const float cy = (j + 0.5f) * sim.dx;
                const float cz = (k + 0.5f) * sim.dx;
                if (cx > 0.45f * domainX || cy > 0.70f * domainY || cz > 0.45f * domainZ) continue;
                const std::size_t cid = (std::size_t)(i + sim.nx * (j + sim.ny * k));
                if (cid < sim.solid.size() && sim.solid[cid]) continue;   // no particles in solid cells
                for (int c = 0; c < n1; ++c) {
                    for (int b = 0; b < n1; ++b) {
                        for (int a = 0; a < n1; ++a) {
                            pos.push_back({(i + (a + 0.5f) / n1) * sim.dx,
                                           (j + (b + 0.5f) / n1) * sim.dx,
                                           (k + (c + 0.5f) / n1) * sim.dx});
                            vel.push_back(still);
                        }
                    }
                }
            }
        }
    }
    ensureParticleCapacity(sim, pos.size());
    sim.addParticlesDirect(pos, vel);
}

RunSummary runScene(MACWater3D& sim, const char* label, const std::string& scene, int steps, int printEvery,
                    float cfl, float simTime, float dtMax, float sourceTime) {
    RunSummary s;
    s.label = label;
    if (isSolidScene(scene) || !g_solidMesh.empty()) addSceneSolids(sim, scene);
    seedScene(sim, scene);
    const bool withEmitter = (scene == "tap" || scene == "airnozzle" || isSolidScene(scene) || g_emitterArgs.add != 0);
    if (withEmitter) {
        const MACWater3D::EmitterSpec e = configureEmitter(sim, scene);
        if (sim.params.twoPhase && e.air) ensureParticleCapacity(sim, 0);
        sim.addEmitter(e);
        sim.refreshEmitters();
        const MACWater3D::EmitterReport r = sim.emitterReport(0);
        std::cout << "  [" << label << "] emitter " << (e.air ? "air" : "liquid") << " flow_lps=" << 1000.0 * r.flowRate
                  << " area_m2=" << r.area << " mean_speed=" << r.meanSpeed << " centre_to_mean=" << r.centreToMean
                  << " faces=" << r.faces << " body_cells=" << r.bodyCellCount << " offset_mm=" << 1000.0 * r.openingOffset
                  << " grid_inflow_ratio=" << (r.faceFluxTotal > 0.0 ? r.gridInflow / r.faceFluxTotal : 0.0)
                  << " reynolds=" << r.meanSpeed * r.hydraulicDiameter / std::max(1.0e-12, (double)sim.params.viscosity)
                  << " cells_across=" << r.hydraulicDiameter / sim.dx << " narrowest_cells=" << r.cellsAcross
                  << " peak_speed=" << r.peakSpeed << " status=" << MACWater3D::emitterStatusName(r.status) << "\n";
        if (r.status == MACWater3D::EmitterStatus::TooSmall) {
            std::cout << "  [" << label << "] emitter refused: the opening is " << r.cellsAcross << " cells across, the solver needs "
                      << MACWater3D::kEmitterMinCellsAcross << " (nothing is emitted; requested counts as refused)\n";
        }
    }
    if (g_disableReseed) {
        MACWater3D::Params p = sim.params;
        p.particlesPerCell = 0;   // disables reseeding/thinning only (seeding already done)
        sim.setParams(p);
    }
    sim.syncHostAll();
    s.particlesStart = (int)sim.particles.size();
    if (s.particlesStart == 0) s.particlesStart = sim.stats().particleCount;
    sim.energyAuditEnabled = g_audit;
    sim.energyAudit = MACWater3D::EnergyAudit{};
    double liquidEnergyMin = 0.0;
    bool energyStarted = false;
    std::vector<double> seriesTime, seriesKinetic, seriesLiquidEnergy;

    const float domainX = sim.nx * sim.dx;
    const float domainY = sim.ny * sim.dx;
    const float domainZ = sim.nz * sim.dx;

    double sumStep = 0.0;
    double sumPressure = 0.0;
    double sumIters = 0.0;
    SimStageTimings accum;

    // Scene probes printed with every progress line: where the air pocket of
    // the bubble scene sits (mean height of the submerged air particles and
    // the liquid particles that entered the original pocket), and how much
    // liquid is still inside the bottle.
    // Liquid above the pool: particles more than 0.10 / 0.25 of the box height
    // above the rest surface, particles within two cells of the lid, and the
    // potential energy (J) of everything above the rest surface.
    int liquidNearLidPeak = 0;
    auto splashProbe = [&](std::ostringstream& os, float restTop) {
        const int btNow = std::max(1, sim.params.borderThickness);
        const float lidY = (float)(sim.ny - btNow - 2) * sim.dx;
        const float boxY = sim.ny * sim.dx;
        const double mass = (double)sim.params.liquidDensity * sim.dx * sim.dx * sim.dx / (double)std::max(1, sim.params.particlesPerCell);
        const double g = std::fabs((double)sim.params.gravity);
        int above10 = 0, above25 = 0, nearLid = 0;
        double peAbove = 0.0;
        for (const MACWater3D::Particle& p : sim.particles) {
            if (p.phase == MACWater3D::kPhaseAir) continue;
            if (p.y <= restTop) continue;
            peAbove += mass * g * (double)(p.y - restTop);
            if (p.y > restTop + 0.10f * boxY) ++above10;
            if (p.y > restTop + 0.25f * boxY) ++above25;
            if (p.y > lidY) ++nearLid;
        }
        liquidNearLidPeak = std::max(liquidNearLidPeak, nearLid);
        os << " liq_above_0.10=" << above10 << " liq_above_0.25=" << above25 << " liq_near_lid=" << nearLid
           << " pe_above_rest=" << peAbove;
    };
    // Slosh scene, two-phase: where the level-set interface sits between the
    // highest liquid particle and the lowest air particle above it, per
    // column, apart for columns whose surface rises and falls (in cells).
    // The interface is defined midway between the two particle sets; a gap
    // that opens on one side only would make it trail the liquid.
    auto interfaceGapProbe = [&](std::ostringstream& os) {
        if (!sim.params.twoPhase) return;
        sim.syncHostAll();
        if (sim.phi.size() != (std::size_t)sim.nx * sim.ny * sim.nz) return;
        const int bt = std::max(1, sim.params.borderThickness);
        const std::size_t cols = (std::size_t)sim.nx * sim.nz;
        // The level set on the host was built at the start of the last step,
        // the particles are at its end: positions are taken back by one step
        // of their own velocity (first order) before they are compared.
        std::vector<float> topL(cols, -1.0f), botA(cols, 1.0e9f), velL(cols, 0.0f);
        const float back = sim.dt;
        for (const MACWater3D::Particle& p : sim.particles) {
            const float x0 = p.x - back * p.u, y0 = p.y - back * p.v, z0 = p.z - back * p.w;
            const int i = std::clamp((int)std::floor(x0 / sim.dx), 0, sim.nx - 1);
            const int k = std::clamp((int)std::floor(z0 / sim.dx), 0, sim.nz - 1);
            const std::size_t c = (std::size_t)i + (std::size_t)sim.nx * k;
            if (p.phase != MACWater3D::kPhaseAir && y0 > topL[c]) { topL[c] = y0; velL[c] = p.v; }
        }
        for (const MACWater3D::Particle& p : sim.particles) {
            if (p.phase != MACWater3D::kPhaseAir) continue;
            const float x0 = p.x - back * p.u, y0 = p.y - back * p.v, z0 = p.z - back * p.w;
            const int i = std::clamp((int)std::floor(x0 / sim.dx), 0, sim.nx - 1);
            const int k = std::clamp((int)std::floor(z0 / sim.dx), 0, sim.nz - 1);
            const std::size_t c = (std::size_t)i + (std::size_t)sim.nx * k;
            if (y0 > topL[c] && y0 < botA[c]) botA[c] = y0;
        }
        double sumL[2] = {0.0, 0.0}, sumA[2] = {0.0, 0.0};
        int n[2] = {0, 0};
        for (int k = bt + 1; k < sim.nz - bt - 1; ++k) {
            for (int i = bt + 1; i < sim.nx - bt - 1; ++i) {
                const std::size_t c = (std::size_t)i + (std::size_t)sim.nx * k;
                if (topL[c] < 0.0f || botA[c] > 1.0e8f) continue;
                // Zero crossing of phi along the column, from the bottom.
                float yI = -1.0f;
                for (int j = bt; j + 1 < sim.ny - bt; ++j) {
                    const float a = sim.phi[(std::size_t)(i + sim.nx * (j + sim.ny * k))];
                    const float b = sim.phi[(std::size_t)(i + sim.nx * ((j + 1) + sim.ny * k))];
                    if (a < 0.0f && b >= 0.0f) { yI = ((float)j + 0.5f + a / (a - b)) * sim.dx; break; }
                }
                if (yI < 0.0f) continue;
                const float v = velL[c];
                if (std::fabs(v) < 0.02f) continue;
                const int s = (v > 0.0f) ? 0 : 1;
                sumL[s] += (double)(yI - topL[c]) / sim.dx;
                sumA[s] += (double)(botA[c] - yI) / sim.dx;
                ++n[s];
            }
        }
        os << " gap_rising(n=" << n[0] << ") liq=" << (n[0] ? sumL[0] / n[0] : 0.0) << " air=" << (n[0] ? sumA[0] / n[0] : 0.0)
           << " gap_falling(n=" << n[1] << ") liq=" << (n[1] ? sumL[1] / n[1] : 0.0) << " air=" << (n[1] ? sumA[1] / n[1] : 0.0);
        // Liquid particle density (count / ppc) by the depth of the cell centre
        // under the level-set surface, in cells: 0-1, 1-2, 2-3, 3-5, deeper.
        {
            const std::size_t cells = (std::size_t)sim.nx * sim.ny * sim.nz;
            std::vector<int> count(cells, 0);
            for (const MACWater3D::Particle& p : sim.particles) {
                if (p.phase == MACWater3D::kPhaseAir) continue;
                const int i = std::clamp((int)std::floor(p.x / sim.dx), 0, sim.nx - 1);
                const int j = std::clamp((int)std::floor(p.y / sim.dx), 0, sim.ny - 1);
                const int k = std::clamp((int)std::floor(p.z / sim.dx), 0, sim.nz - 1);
                count[(std::size_t)(i + sim.nx * (j + sim.ny * k))]++;
            }
            double sum[5] = {0, 0, 0, 0, 0};
            long long num[5] = {0, 0, 0, 0, 0};
            for (std::size_t id = 0; id < cells; ++id) {
                if (id < sim.solid.size() && sim.solid[id]) continue;
                const float depth = -sim.phi[id] / sim.dx;
                if (depth <= 0.0f) continue;
                const int bin = depth < 1.0f ? 0 : depth < 2.0f ? 1 : depth < 3.0f ? 2 : depth < 5.0f ? 3 : 4;
                sum[bin] += (double)count[id];
                ++num[bin];
            }
            const double ppc = (double)std::max(1, sim.params.particlesPerCell);
            os << " dens_by_depth";
            for (int b = 0; b < 5; ++b) os << " " << (num[b] ? sum[b] / (double)num[b] / ppc : 0.0);
        }
    };
    auto sceneProbe = [&]() -> std::string {
        if (scene == "slosh") {
            std::ostringstream os;
            os << std::fixed << std::setprecision(4);
            interfaceGapProbe(os);
            return os.str();
        }
        if (scene != "bubble" && scene != "bubbletank" && scene != "bottle" && scene != "nozzle") return std::string();
        sim.syncHostParticles();
        std::ostringstream os;
        os << std::fixed << std::setprecision(4);
        if (scene == "bubble" || scene == "bubbletank") {
            const water3d_scenes::BubbleGeometry g = (scene == "bubble") ? water3d_scenes::bubbleGeometry(sim)
                                                                         : water3d_scenes::bubbleTankGeometry(sim);
            int airBelow = 0, liquidInSphere = 0;
            double ySum = 0.0;
            for (const MACWater3D::Particle& p : sim.particles) {
                if (p.phase == MACWater3D::kPhaseAir) {
                    if (p.y < g.poolTop - 1.5f * sim.dx) { ++airBelow; ySum += p.y; }
                } else if (water3d_scenes::insideBubble(g, p.x, p.y, p.z)) {
                    ++liquidInSphere;
                }
            }
            os << " bubble_air_below=" << airBelow << " bubble_y=" << (airBelow > 0 ? ySum / airBelow : 0.0)
               << " sphere_liquid=" << liquidInSphere;
            splashProbe(os, g.poolTop);
        } else if (scene == "nozzle") {
            // Air under the pool surface: count and mean height (the plume rises).
            const float top = g_poolHeight * sim.ny * sim.dx;
            int airBelow = 0;
            double ySum = 0.0;
            for (const MACWater3D::Particle& p : sim.particles) {
                if (p.phase == MACWater3D::kPhaseAir && p.y < top - 1.5f * sim.dx) { ++airBelow; ySum += p.y; }
            }
            os << " nozzle_air_below=" << airBelow << " nozzle_air_y=" << (airBelow > 0 ? ySum / airBelow : 0.0);
            splashProbe(os, top);
        } else {
            const water3d_scenes::BottleGeometry g = water3d_scenes::bottleGeometry(sim);
            int inside = 0, airInside = 0;
            for (const MACWater3D::Particle& p : sim.particles) {
                if (!water3d_scenes::insideBottle(g, p.x, p.y, p.z)) continue;
                if (p.phase == MACWater3D::kPhaseAir) ++airInside; else ++inside;
            }
            os << " bottle_liquid=" << inside << " bottle_air=" << airInside;
        }
        return os.str();
    };

    const auto t0 = std::chrono::high_resolution_clock::now();
    double simulated = 0.0;
    double nozzleNextEmit = 0.0;
    int stepsDone = 0;
    for (int step = 0; step < steps; ++step) {
        if (simTime > 0.0f && simulated >= (double)simTime) break;
        const bool jetOn = (simTime > 0.0f) ? (simulated < (sourceTime >= 0.0f ? sourceTime : 0.5f * simTime))
                                            : (step < steps / 2);
        if (scene == "jet" && jetOn) {
            const float jetY = (0.16f + 0.03f * (float)(step % 3)) * domainY;
            sim.addWaterSourceSphere({0.5f * domainX, jetY, 0.5f * domainZ}, 0.05f * domainX, {0.0f, 0.4f, 0.0f});
        }
        if (scene == "pour" && jetOn) {
            // The viewer's brush: a sphere above the pool, falling onto it.
            sim.addWaterSourceSphere({0.5f * domainX, 0.75f * domainY, 0.5f * domainZ}, 0.06f * domainX, {0.0f, -1.0f, 0.0f});
        }
        if (scene == "nozzle" && jetOn && (g_nozzlePeriod <= 0.0f || simulated >= nozzleNextEmit)) {
            // The viewer's geyser: an air bubble released at the bottom of the
            // pool every g_nozzlePeriod seconds; it rises and bursts.
            sim.addAirSourceSphere({0.5f * domainX, 0.10f * domainY, 0.5f * domainZ}, 0.05f * domainX, {0.0f, 0.5f, 0.0f});
            nozzleNextEmit = simulated + (double)g_nozzlePeriod;
        }
        // The solver's time step rule (cap, cell crossing, gravity) with a
        // floor of 2 % of the cap, as in tools/water3d_benchmark.cpp.
        if (cfl > 0.0f) {
            const MACWater3D::TimeStepLimits limits = sim.timeStepLimits(dtMax, cfl, sim.stats().maxSpeed, dtMax * 0.02f);
            sim.setDt(limits.dt);
            ++s.limitSteps[std::clamp((int)limits.binding, 0, 4)];
        }
        sim.step();
        simulated += sim.dt;
        if (g_sceneSolids.pipe && (simTime <= 0.0f || simulated >= 0.5 * simTime)) {
            // grid flux through the pipe's middle cross-section (second half of the run)
            sim.syncHostAll();
            const SceneSolids& g = g_sceneSolids;
            const MACWater3D::Vec3 o = sim.tankOrigin();
            const int fi = (int)std::lround((0.5f * (g.pipeX0 + g.pipeX1) + o.x) / sim.dx);
            const auto& fo = sim.faceOpenU();
            double f = 0.0;
            for (int k = 0; k < sim.nz; ++k)
                for (int j = 0; j < sim.ny; ++j) {
                    const double y = (j + 0.5) * sim.dx - o.y - g.pipeY, z = (k + 0.5) * sim.dx - o.z - g.pipeZ;
                    if (std::sqrt(y * y + z * z) > g.pipeRi + 0.5 * g.pipeWall) continue;
                    const std::size_t id = (std::size_t)(fi + (sim.nx + 1) * (j + sim.ny * k));
                    const float w = fo[id] <= 1.0e-3f ? 0.0f : fo[id];
                    f += (double)w * sim.u[id] * (double)sim.dx * sim.dx;
                }
            g_pipeFluxSum += f;
            ++g_pipeFluxSamples;
        }
        s.dtSmallest = (stepsDone == 0) ? (double)sim.dt : std::min(s.dtSmallest, (double)sim.dt);
        s.dtLargest = std::max(s.dtLargest, (double)sim.dt);
        ++stepsDone;
        const MACWater3D::Stats& st = sim.stats();
        sumStep += st.lastStepMs;
        sumPressure += st.pressureMs;
        sumIters += st.pressureIters;
        s.maxPostDiv = std::max(s.maxPostDiv, (double)st.postProjectionMaxDivergence);
        s.maxPreDiv = std::max(s.maxPreDiv, (double)st.preProjectionMaxDivergence);
        s.maxDensityError = std::max(s.maxDensityError, st.maxDensityError);
        {
            // Energy record: the liquid's mechanical energy must not rise
            // above an earlier value in a run without sources.
            const double eLiquid = st.kineticEnergyLiquid + st.potentialEnergyLiquid;
            if (!energyStarted) {
                energyStarted = true;
                s.liquidEnergyFirst = eLiquid;
                liquidEnergyMin = eLiquid;
            }
            if (eLiquid - liquidEnergyMin > s.liquidEnergyMaxRise) {
                s.liquidEnergyMaxRise = eLiquid - liquidEnergyMin;
                s.liquidEnergyRiseTime = simulated;
            }
            liquidEnergyMin = std::min(liquidEnergyMin, eLiquid);
            seriesTime.push_back(simulated);
            seriesKinetic.push_back(st.kineticEnergyLiquid);
            seriesLiquidEnergy.push_back(eLiquid);
            s.liquidEnergyEnd = eLiquid;
            s.liquidKineticPeak = std::max(s.liquidKineticPeak, st.kineticEnergyLiquid);
            s.liquidKineticEnd = st.kineticEnergyLiquid;
            s.airKineticPeak = std::max(s.airKineticPeak, st.kineticEnergyAir);
            if (st.maxLiquidHeight > s.liquidHeightPeak) {
                s.liquidHeightPeak = st.maxLiquidHeight;
                s.liquidHeightPeakTime = simulated;
            }
        }
        const SimStageTimings& t = st.timings;
        accum.particleToGridMs += t.particleToGridMs;
        accum.diffuseVelocityMs += t.diffuseVelocityMs + t.forcesMs;
        accum.projectMs += t.projectMs;
        accum.extrapolateMs += t.extrapolateMs;
        accum.advectParticlesMs += t.advectParticlesMs + t.gridToParticlesMs;
        accum.reseedMs += t.reseedMs;
        accum.rasterizeMs += t.rasterizeMs;
        if (printEvery > 0 && ((step + 1) % printEvery == 0 || step + 1 == steps)) {
            std::cout << "  [" << label << "] step " << std::setw(4) << (step + 1)
                      << " ms=" << std::setw(8) << st.lastStepMs
                      << " pressure_ms=" << std::setw(8) << st.pressureMs
                      << " iters=" << std::setw(3) << st.pressureIters
                      << " residual=" << st.pressureResidual
                      << " post_div=" << st.postProjectionMaxDivergence
                      << " dens_err=" << st.maxDensityError
                      << " dens_mean=" << st.meanDensityError
                      << " left=" << st.particlesLeftDomain
                      << " reseeded=" << st.particlesReseeded << " thinned=" << st.particlesThinned
                      << " particles=" << st.particleCount
                      << " liquid=" << st.liquidCells
                      << " max_speed=" << st.maxSpeed << " rms_speed=" << st.rmsParticleSpeed << " rms_grid=" << st.rmsGridSpeed
                      << " dt=" << sim.dt << " t=" << simulated;
            if (st.twoPhaseActive) {
                std::cout << " liq=" << st.liquidParticleCount << " air=" << st.airParticleCount
                          << " rms_air=" << st.rmsAirSpeed
                          << " vol=" << st.liquidVolume << "/" << st.liquidVolumeTarget
                          << " bumped=" << st.particlesBumped << " escaped=" << st.particlesEscaped
                          << " air_seeded=" << st.airParticlesSeeded << " liq_from_phi=" << st.liquidSpawnedFromPhi
                          << " pockets=" << st.airPocketCount << " pocket_vol=" << std::setprecision(8) << st.airPocketVolume
                          << "/" << st.airPocketTarget << std::setprecision(6) << " pocket_err=" << st.airPocketMaxError
                          << " pocket_ms=" << st.airPocketMs;
            }
            std::cout << " ke=" << st.kineticEnergyLiquid << " pe=" << st.potentialEnergyLiquid
                      << " e_liq=" << (st.kineticEnergyLiquid + st.potentialEnergyLiquid)
                      << " ke_air=" << st.kineticEnergyAir << " pe_air=" << st.potentialEnergyAir
                      << " e_mech=" << st.mechanicalEnergy() << " y_max=" << st.maxLiquidHeight;
            if (st.twoPhaseActive) std::cout << " pe_phi=" << st.potentialEnergyLevelSet;
            if (sim.emitterCount() > 0) {
                const MACWater3D::EmitterReport r = sim.emitterReport(0);
                std::cout << std::setprecision(9) << " emitter_l=" << 1000.0 * r.delivered << "/" << 1000.0 * r.requested
                          << " blocked_l=" << 1000.0 * r.blocked << " refused_l=" << 1000.0 * r.refused << std::setprecision(6)
                          << " emitted=" << r.particlesLastStep << " emitter_status=" << MACWater3D::emitterStatusName(r.status);
            }
            if (g_audit && !sim.isCudaEnabled()) {
                // Energy changes per stage since the previous line (J), then cleared.
                MACWater3D::EnergyAudit& a = sim.energyAudit;
                std::cout << " audit_J steps=" << a.steps << " relax=" << a.relax << " bump=" << a.bump
                          << " dyn=" << a.dynamics << " src_vol=" << a.sourceVolume << " src_dens=" << a.sourceDensity
                          << " src_pocket=" << a.sourcePocket
                          << " dyn_rest=" << (a.dynamics - a.sourceVolume - a.sourceDensity - a.sourcePocket)
                          << " reseed_liq=" << a.reseedLiquid << " reseed_air=" << a.reseedAir
                          << " liq_from_phi=" << a.liquidFromPhi << " dissip=" << a.dissipation;
                s.auditTotal.relax += a.relax; s.auditTotal.bump += a.bump; s.auditTotal.dynamics += a.dynamics;
                s.auditTotal.sourceVolume += a.sourceVolume; s.auditTotal.sourceDensity += a.sourceDensity;
                s.auditTotal.sourcePocket += a.sourcePocket;
                s.auditTotal.reseedLiquid += a.reseedLiquid; s.auditTotal.reseedAir += a.reseedAir;
                s.auditTotal.liquidFromPhi += a.liquidFromPhi; s.auditTotal.dissipation += a.dissipation;
                s.auditTotal.steps += a.steps;
                a = MACWater3D::EnergyAudit{};
            }
            std::cout << sceneProbe() << "\n";
        }
    }
    if (g_audit && !sim.isCudaEnabled()) {
        const MACWater3D::EnergyAudit& a = sim.energyAudit;
        s.auditTotal.relax += a.relax; s.auditTotal.bump += a.bump; s.auditTotal.dynamics += a.dynamics;
        s.auditTotal.sourceVolume += a.sourceVolume; s.auditTotal.sourceDensity += a.sourceDensity;
        s.auditTotal.sourcePocket += a.sourcePocket;
        s.auditTotal.reseedLiquid += a.reseedLiquid; s.auditTotal.reseedAir += a.reseedAir;
        s.auditTotal.liquidFromPhi += a.liquidFromPhi; s.auditTotal.dissipation += a.dissipation;
        s.auditTotal.steps += a.steps;
    }
    {
        // Potential energy of the same liquid as a flat pool at particlesPerCell
        // per cell: what the liquid's mechanical energy can at most fall to.
        const int ppcNow = std::max(1, sim.params.particlesPerCell);
        const int btNow = std::max(1, sim.params.borderThickness);
        const double area = (double)(sim.nx - 2 * btNow) * (double)(sim.nz - 2 * btNow) * sim.dx * sim.dx;
        const int liquidNow = sim.stats().twoPhaseActive ? sim.stats().liquidParticleCount : sim.stats().particleCount;
        const double volume = (double)liquidNow / (double)ppcNow * sim.dx * sim.dx * sim.dx;
        const double depth = (area > 0.0) ? volume / area : 0.0;
        s.liquidRestPotential = (double)sim.params.liquidDensity * volume * std::fabs((double)sim.params.gravity) *
                                ((double)btNow * sim.dx + 0.5 * depth);
    }
    s.liquidNearLidPeak = liquidNearLidPeak;
    {
        // Local maxima of the kinetic energy: the largest value within
        // +-0.15 s in the 1 m box (the time scales with the square root of
        // the box size), at least 2 % of the run's peak (ripples are not maxima).
        const std::size_t n = seriesTime.size();
        const double window = 0.15 * std::sqrt((double)g_boxSize);
        std::size_t lo = 0, hi = 0;
        for (std::size_t i = 0; i < n; ++i) {
            while (seriesTime[i] - seriesTime[lo] > window) ++lo;
            while (hi + 1 < n && seriesTime[hi + 1] - seriesTime[i] <= window) ++hi;
            if (seriesTime[i] - seriesTime.front() < window || seriesTime.back() - seriesTime[i] < window) continue;
            bool isMax = seriesKinetic[i] >= 0.02 * s.liquidKineticPeak;
            for (std::size_t j = lo; j <= hi && isMax; ++j) {
                if (seriesKinetic[j] > seriesKinetic[i] || (seriesKinetic[j] == seriesKinetic[i] && j < i)) isMax = false;
            }
            if (isMax) s.kineticPeaks.emplace_back(seriesTime[i], seriesKinetic[i]);
        }
        double lowest = 0.0;
        for (std::size_t p = 0; p < s.kineticPeaks.size(); ++p) {
            const double v = s.kineticPeaks[p].second;
            if (p == 0) { lowest = v; continue; }
            s.kineticPeakMaxIncrease = std::max(s.kineticPeakMaxIncrease, v - lowest);
            lowest = std::min(lowest, v);
        }
        // Mean liquid mechanical energy over the first and the last quarter of the run.
        if (n >= 8) {
            const double t0 = seriesTime.front(), t1 = seriesTime.back();
            const double q = 0.25 * (t1 - t0);
            double sumA = 0.0, sumB = 0.0;
            int cntA = 0, cntB = 0;
            for (std::size_t i = 0; i < n; ++i) {
                if (seriesTime[i] <= t0 + q) { sumA += seriesLiquidEnergy[i]; ++cntA; }
                if (seriesTime[i] >= t1 - q) { sumB += seriesLiquidEnergy[i]; ++cntB; }
            }
            if (cntA > 0) s.liquidEnergyMeanFirst = sumA / cntA;
            if (cntB > 0) s.liquidEnergyMeanLast = sumB / cntB;
        }
    }
    steps = std::max(1, stepsDone);
    s.stepsDone = stepsDone;
    s.simulatedTime = simulated;
    const auto t1 = std::chrono::high_resolution_clock::now();
    s.totalMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    s.meanStepMs = steps > 0 ? sumStep / steps : 0.0;
    s.meanPressureMs = steps > 0 ? sumPressure / steps : 0.0;
    s.meanPressureIters = steps > 0 ? sumIters / steps : 0.0;
    const float inv = steps > 0 ? 1.0f / (float)steps : 0.0f;
    accum.particleToGridMs *= inv;
    accum.diffuseVelocityMs *= inv;
    accum.projectMs *= inv;
    accum.extrapolateMs *= inv;
    accum.advectParticlesMs *= inv;
    accum.reseedMs *= inv;
    accum.rasterizeMs *= inv;
    s.timings = accum;

    if (sim.emitterCount() > 0) {
        const MACWater3D::EmitterReport r = sim.emitterReport(0);
        std::cout << std::setprecision(9) << label << "_emitter delivered_l=" << 1000.0 * r.delivered << " requested_l=" << 1000.0 * r.requested
                  << " blocked_l=" << 1000.0 * r.blocked << " refused_l=" << 1000.0 * r.refused << " carry_l=" << 1000.0 * r.carry
                  << " delivered_over_requested=" << (r.requested > 0.0 ? r.delivered / r.requested : 0.0)
                  << " particles=" << r.particlesTotal << " status=" << MACWater3D::emitterStatusName(r.status)
                  << " speed_limit=" << r.speedLimit << " applied_mean_speed=" << r.appliedMeanSpeed << std::setprecision(6) << "\n";
        const MACWater3D::SolidChangeReport& sc = sim.solidChangeReport();
        std::cout << label << "_solid_changes changes=" << sc.changes << " displaced_l=" << 1000.0 * sc.displacedTotal
                  << " filled_l=" << 1000.0 * sc.filledTotal << " removed_l=" << 1000.0 * sc.removedTotal << "\n";
        // plan row 5 scenes
        const SceneSolids& g = g_sceneSolids;
        sim.syncHostParticles();
        const MACWater3D::Vec3 o = sim.tankOrigin();
        const double pv = sim.particleVolume();
        if (g.glass) {
            long long inside = 0, outside = 0;
            double outYMin = 1e9, outYMax = -1e9, outRMin = 1e9;
            for (const MACWater3D::Particle& p : sim.particles) {
                if (p.phase == MACWater3D::kPhaseAir) continue;
                const double r = std::hypot(p.x - o.x - g.glassCx, p.z - o.z - g.glassCz);
                const double y = p.y - o.y;
                if (r < g.glassRi + 0.25 * sim.dx && y > g.glassFloor - 0.25 * sim.dx && y < g.glassRim) ++inside;
                else if (r > g.glassRo - 0.25 * sim.dx && y < g.glassRim) {
                    ++outside;
                    outYMin = std::min(outYMin, y); outYMax = std::max(outYMax, y); outRMin = std::min(outRMin, r);
                }
            }
            if (outside > 0)
                std::cout << label << "_glass_outside y_mm=" << 1000.0 * outYMin << ".." << 1000.0 * outYMax << " r_min_mm=" << 1000.0 * outRMin
                          << " outer_wall_mm=" << 1000.0 * g.glassRo << " rim_mm=" << 1000.0 * g.glassRim << "\n";
            std::cout << label << "_glass inside_l=" << 1000.0 * inside * pv << " outside_below_rim_l=" << 1000.0 * outside * pv
                      << " delivered_l=" << 1000.0 * r.delivered << " inside_over_delivered=" << (r.delivered > 0.0 ? inside * pv / r.delivered : 0.0) << "\n";
        }
        if (g.pipe) {
            const double q = r.flowRate;
            const double flux = g_pipeFluxSamples > 0 ? g_pipeFluxSum / (double)g_pipeFluxSamples : 0.0;
            std::cout << label << "_pipe grid_flux_lps=" << 1000.0 * flux << " flow_lps=" << 1000.0 * q
                      << " flux_over_q=" << (q > 0.0 ? flux / q : 0.0) << " samples=" << g_pipeFluxSamples << "\n";
            g_pipeFluxSum = 0.0;
            g_pipeFluxSamples = 0;
        }
        if (g.obstacle && g.sphereR > 0.0f) {
            long long inside = 0;
            for (const MACWater3D::Particle& p : sim.particles) {
                const double dx0 = p.x - o.x - g.sphereC.x, dy0 = p.y - o.y - g.sphereC.y, dz0 = p.z - o.z - g.sphereC.z;
                if (std::sqrt(dx0 * dx0 + dy0 * dy0 + dz0 * dz0) < g.sphereR - 0.5 * sim.dx) ++inside;
            }
            std::cout << label << "_obstacle particles_inside_sphere=" << inside << "\n";
        }
    }
    sim.syncHostAll();
    // The CPU path computes divergence/speed lazily; force them for the comparison.
    (void)sim.copyDebugSlice(MACWater3D::SliceAxis::XY, 0, MACWater3D::DebugField::Divergence);
    s.backendName = sim.stats().backendName;
    s.cudaActive = sim.isCudaEnabled();
    s.particlesEnd = (int)sim.particles.size();
    s.liquidCells = sim.stats().liquidCells;
    s.maxSpeed = sim.stats().maxSpeed;
    s.particlesLeft = sim.stats().particlesLeftDomain;
    s.bytesAllocatedMB = (double)sim.stats().bytesAllocated / (1024.0 * 1024.0);
    s.deviceMemoryFraction = sim.stats().deviceMemoryFraction;
    s.rmsParticleSpeed = sim.stats().rmsParticleSpeed;
    {
        // Density raster sanity: the rendered field should reach ~1 inside the liquid.
        double sum = 0.0; float mx = 0.0f; std::size_t above = 0;
        for (float v : sim.water) { sum += v; mx = std::max(mx, v); if (v >= 0.12f) ++above; }
        std::cout << label << "_water_field max=" << mx << " mean=" << (sim.water.empty() ? 0.0 : sum / (double)sim.water.size())
                  << " cells_above_0.12=" << above << "\n";
    }

    {
        // Liquid level check: the free-surface height averaged over the
        // interior columns (top occupied cell plus its fill) against the
        // height the particle count implies for a flat pool.  Equal within a
        // few percent means the volume neither collapsed nor inflated.
        const int ppc = std::max(1, sim.params.particlesPerCell);
        const int bt = std::max(1, sim.params.borderThickness);
        std::vector<int> colTop((std::size_t)sim.nx * sim.nz, -1);
        std::vector<int> colTopCount((std::size_t)sim.nx * sim.nz, 0);
        std::vector<int> cellCount((std::size_t)sim.nx * sim.ny * sim.nz, 0);
        std::size_t liquidParticles = 0;
        for (const MACWater3D::Particle& p : sim.particles) {
            if (p.phase == MACWater3D::kPhaseAir) continue;   // the level is the liquid's
            ++liquidParticles;
            const int i = std::clamp((int)std::floor(p.x / sim.dx), 0, sim.nx - 1);
            const int j = std::clamp((int)std::floor(p.y / sim.dx), 0, sim.ny - 1);
            const int k = std::clamp((int)std::floor(p.z / sim.dx), 0, sim.nz - 1);
            cellCount[(std::size_t)(i + sim.nx * (j + sim.ny * k))]++;
        }
        double levelSum = 0.0;
        int columns = 0;
        for (int k = bt; k < sim.nz - bt; ++k) {
            for (int i = bt; i < sim.nx - bt; ++i) {
                int top = -1;
                for (int j = sim.ny - 1; j >= 0; --j) {
                    if (cellCount[(std::size_t)(i + sim.nx * (j + sim.ny * k))] > 0) { top = j; break; }
                }
                if (top < 0) continue;
                const int cnt = cellCount[(std::size_t)(i + sim.nx * (top + sim.ny * k))];
                const float fill = std::min(1.0f, (float)cnt / (float)ppc);
                levelSum += ((double)(top - bt) + fill) * sim.dx;
                ++columns;
            }
        }
        const double area = (double)(sim.nx - 2 * bt) * (double)(sim.nz - 2 * bt);
        const double expected = (double)liquidParticles / (double)ppc / area * sim.dx;
        const double measured = (columns > 0) ? levelSum / (double)columns : 0.0;
        s.levelMeasured = measured;
        std::cout << label << "_level measured=" << measured << " expected_flat=" << expected
                  << " ratio=" << (expected > 0.0 ? measured / expected : 0.0) << "\n";
    }

    {
        int liquidParticles = 0;
        for (const MACWater3D::Particle& q : sim.particles) if (q.phase != MACWater3D::kPhaseAir) ++liquidParticles;
        s.liquidVolumeLitres = 1000.0 * (double)liquidParticles * sim.particleVolume();
        s.liquidMassKg = (double)liquidParticles * sim.particleMass();
    }
    if (scene == "pool") {
        // Compare the pressure one cell above the floor with rho*g*h.
        // Pressure at the lowest liquid cell of the centre column versus
        // rho*g*h, with h the distance from that cell centre to the free
        // surface (top liquid cell + half a cell).
        const float g = std::fabs(sim.params.gravity);
        const int i = sim.nx / 2;
        const int k = sim.nz / 2;
        int jFloor = -1;
        int jTop = -1;
        for (int j = 0; j < sim.ny; ++j) {
            const std::size_t id = (std::size_t)(i + sim.nx * (j + sim.ny * k));
            if (sim.liquid[id] && !sim.solid[id]) {
                if (jFloor < 0) jFloor = j;
                jTop = j;
            }
        }
        if (jFloor >= 0 && jTop > jFloor) {
            // Height of liquid above the floor cell centre, from the measured
            // free-surface level (the top row may be partially filled).
            float h = (float)s.levelMeasured - 0.5f * sim.dx;
            float p = sim.pressure[(std::size_t)(i + sim.nx * (jFloor + sim.ny * k))];
            if (sim.params.twoPhase && !sim.phi.empty()) {
                // Two-phase: the pressure is defined up to the gauge of the
                // sealed box and the surface is the zero of the level set
                // (which sits a fraction of a cell outside the particles):
                // measure p at the floor against the air cell just above the
                // surface, over the height of the level-set surface.
                int jAir = -1;
                for (int j = jFloor + 1; j < sim.ny; ++j) {
                    const std::size_t id = (std::size_t)(i + sim.nx * (j + sim.ny * k));
                    if (sim.solid[id]) break;
                    if (sim.phi[id] >= 0.0f) { jAir = j; break; }
                }
                if (jAir > jFloor) {
                    const float pa = sim.phi[(std::size_t)(i + sim.nx * ((jAir - 1) + sim.ny * k))];
                    const float pb = sim.phi[(std::size_t)(i + sim.nx * (jAir + sim.ny * k))];
                    const float theta = std::clamp(pa / std::min(-1.0e-12f, pa - pb), 0.0f, 1.0f);
                    const float ySurface = ((float)(jAir - 1) + 0.5f + theta) * sim.dx;
                    h = ySurface - ((float)jFloor + 0.5f) * sim.dx;
                    p -= sim.pressure[(std::size_t)(i + sim.nx * (jAir + sim.ny * k))];
                }
            }
            const float expected = g * h;
            // Pressure in pascals (the field holds p / rho, MACWater3D::pressureToPascal).
            const float toPa = sim.pressureToPascal();
            std::cout << label << "_hydrostatic p_floor_pa=" << toPa * p << " expected_pa=" << toPa * expected
                      << " (rho g h) h_m=" << h << " p_over_rho_m2_per_s2=" << p << "\n";
            if (expected > 0.0f) s.hydrostaticError = std::fabs(p - expected) / expected;
        }
        // Floor pressure in pascals averaged over the floor (plan row 3, the
        // measure of Water3DBenchmark --units-test): the lowest liquid cell's
        // pressure extrapolated half a cell down to the floor, over the
        // columns away from the side walls, against rho g h with h the depth
        // the liquid volume gives over the tank floor.
        {
            sim.syncHostDebugField(MACWater3D::DebugField::Pressure);
            const int bt = sim.effectiveBorderThickness();
            double sum = 0.0;
            int count = 0;
            for (int k = bt + 1; k < sim.nz - bt - 1; ++k) {
                for (int i = bt + 1; i < sim.nx - bt - 1; ++i) {
                    const float p0 = sim.pressure[(std::size_t)(i + sim.nx * (bt + sim.ny * k))];
                    const float p1 = sim.pressure[(std::size_t)(i + sim.nx * ((bt + 1) + sim.ny * k))];
                    sum += (double)p0 + 0.5 * ((double)p0 - (double)p1);
                    ++count;
                }
            }
            int liquidParticles = 0;
            for (const MACWater3D::Particle& q : sim.particles) if (q.phase != MACWater3D::kPhaseAir) ++liquidParticles;
            const MACWater3D::Vec3 tank = sim.tankInterior();
            const double depth = (double)liquidParticles * sim.particleVolume() / ((double)tank.x * (double)tank.z);
            const double expectedPa = (double)sim.params.liquidDensity * (double)g * depth;
            const double measuredPa = count > 0 ? sum / count * (double)sim.pressureToPascal() : 0.0;
            std::cout << label << "_floor_pressure_pa measured=" << measuredPa << " expected_rho_g_h=" << expectedPa
                      << " depth_m=" << depth << " rel_error=" << (expectedPa > 0.0 ? measuredPa / expectedPa - 1.0 : 0.0)
                      << (sim.params.twoPhase ? " (two-phase: includes the gauge of the sealed box)" : "") << "\n";
        }
    }
    return s;
}

void printSummary(const RunSummary& s, int steps) {
    std::cout << s.label << "_backend=\"" << s.backendName << "\"\n";
    std::cout << s.label << "_cuda_active=" << (s.cudaActive ? "true" : "false") << "\n";
    std::cout << s.label << "_total_ms=" << s.totalMs << " (" << s.stepsDone << " steps, " << s.simulatedTime << " s simulated)\n";
    std::cout << s.label << "_mean_step_ms=" << s.meanStepMs << "\n";
    std::cout << s.label << "_time_step steps_per_simulated_s=" << (s.simulatedTime > 0.0 ? (double)s.stepsDone / s.simulatedTime : 0.0)
              << " dt_mean_ms=" << (s.stepsDone > 0 ? 1000.0 * s.simulatedTime / (double)s.stepsDone : 0.0)
              << " dt_min_ms=" << 1000.0 * s.dtSmallest << " dt_max_ms=" << 1000.0 * s.dtLargest
              << " set_by_cap=" << s.limitSteps[0] << " set_by_cell_crossing=" << s.limitSteps[1]
              << " set_by_gravity=" << s.limitSteps[2] << " set_by_floor=" << s.limitSteps[3]
              << (s.limitSteps[4] > 0 ? " set_by_nozzle_stream=" + std::to_string(s.limitSteps[4]) : std::string()) << "\n";
    std::cout << s.label << "_mean_pressure_ms=" << s.meanPressureMs
              << " mean_iters=" << s.meanPressureIters << "\n";
    std::cout << s.label << "_stage_ms p2g=" << s.timings.particleToGridMs
              << " forces_visc=" << s.timings.diffuseVelocityMs
              << " pressure=" << s.timings.projectMs
              << " extrap=" << s.timings.extrapolateMs
              << " g2p_advect=" << s.timings.advectParticlesMs
              << " reseed_relax=" << s.timings.reseedMs
              << " raster=" << s.timings.rasterizeMs << "\n";
    std::cout << s.label << "_max_pre_div=" << s.maxPreDiv << " max_post_div=" << s.maxPostDiv << "\n";
    std::cout << s.label << "_particles start=" << s.particlesStart << " end=" << s.particlesEnd
              << " drift=" << (s.particlesStart > 0 ? 100.0 * (double)(s.particlesEnd - s.particlesStart) / s.particlesStart : 0.0)
              << "%\n";
    std::cout << s.label << "_liquid_cells=" << s.liquidCells << " max_speed=" << s.maxSpeed
              << " rms_speed_end=" << s.rmsParticleSpeed
              << " max_density_excess=" << s.maxDensityError
              << " particles_left=" << s.particlesLeft << "\n";
    std::cout << s.label << "_liquid volume_l=" << s.liquidVolumeLitres << " mass_kg=" << s.liquidMassKg
              << " (liquid particles x dx^3 / ppc, x liquid density)\n";
    std::cout << s.label << "_memory_mb=" << s.bytesAllocatedMB << " device_used=" << (100.0f * s.deviceMemoryFraction) << "%\n";
    {
        // Liquid mechanical energy (J).  `available` is measured against the
        // flat pool of the same particle count; `max_rise` is the largest
        // increase above an earlier value (zero in an ideal run without sources).
        const double availFirst = s.liquidEnergyFirst - s.liquidRestPotential;
        std::cout << s.label << "_energy_J first=" << s.liquidEnergyFirst << " end=" << s.liquidEnergyEnd
                  << " rest_flat=" << s.liquidRestPotential
                  << " available_first=" << availFirst << " available_end=" << (s.liquidEnergyEnd - s.liquidRestPotential)
                  << " max_rise=" << s.liquidEnergyMaxRise << " at_t=" << s.liquidEnergyRiseTime
                  << " max_rise_pct_of_available=" << (availFirst > 0.0 ? 100.0 * s.liquidEnergyMaxRise / availFirst : 0.0)
                  << " ke_peak=" << s.liquidKineticPeak << " ke_end=" << s.liquidKineticEnd
                  << " ke_air_peak=" << s.airKineticPeak
                  << " y_max_peak=" << s.liquidHeightPeak << " at_t=" << s.liquidHeightPeakTime
                  << " near_lid_peak=" << s.liquidNearLidPeak << "\n";
        std::cout << s.label << "_energy_quarters_J mean_first=" << s.liquidEnergyMeanFirst << " mean_last=" << s.liquidEnergyMeanLast
                  << " change=" << (s.liquidEnergyMeanLast - s.liquidEnergyMeanFirst) << "\n";
        std::cout << s.label << "_ke_peaks_J";
        for (const auto& p : s.kineticPeaks) std::cout << " " << std::setprecision(3) << p.first << ":" << std::setprecision(4) << p.second;
        std::cout << std::setprecision(6);
        const double firstPeak = s.kineticPeaks.empty() ? 0.0 : s.kineticPeaks.front().second;
        std::cout << "\n" << s.label << "_ke_peak_max_increase_J=" << s.kineticPeakMaxIncrease
                  << " pct_of_first_peak=" << (firstPeak > 0.0 ? 100.0 * s.kineticPeakMaxIncrease / firstPeak : 0.0)
                  << " last_over_first=" << (firstPeak > 0.0 ? s.kineticPeaks.back().second / firstPeak : 0.0) << "\n";
        if (g_audit && s.auditTotal.steps > 0) {
            const MACWater3D::EnergyAudit& a = s.auditTotal;
            const double t = std::max(1.0e-9, s.simulatedTime);
            std::cout << s.label << "_audit_total_J steps=" << a.steps << " relax=" << a.relax << " bump=" << a.bump
                      << " dyn=" << a.dynamics << " src_vol=" << a.sourceVolume << " src_dens=" << a.sourceDensity
                      << " src_pocket=" << a.sourcePocket
                      << " dyn_rest=" << (a.dynamics - a.sourceVolume - a.sourceDensity - a.sourcePocket)
                      << " reseed_liq=" << a.reseedLiquid << " reseed_air=" << a.reseedAir
                      << " liq_from_phi=" << a.liquidFromPhi << " dissip=" << a.dissipation << "\n";
            std::cout << s.label << "_audit_W relax=" << a.relax / t << " bump=" << a.bump / t
                      << " dyn=" << a.dynamics / t << " src_vol=" << a.sourceVolume / t << " src_dens=" << a.sourceDensity / t
                      << " src_pocket=" << a.sourcePocket / t
                      << " dyn_rest=" << (a.dynamics - a.sourceVolume - a.sourceDensity - a.sourcePocket) / t
                      << " reseed_liq=" << a.reseedLiquid / t << " reseed_air=" << a.reseedAir / t
                      << " liq_from_phi=" << a.liquidFromPhi / t << " dissip=" << a.dissipation / t << "\n";
        }
    }
    if (s.hydrostaticError >= 0.0f) {
        std::cout << s.label << "_hydrostatic_rel_error=" << s.hydrostaticError << "\n";
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && (std::strcmp(argv[1], "--help") == 0 || std::strcmp(argv[1], "-h") == 0)) {
        printUsage(argv[0]);
        return 0;
    }

    int nx = 48;
    int ny = 48;
    int nz = 36;
    int steps = 20;
    float dt = 0.01f;
    int ppc = 8;
    int maxParticles = 4000000;
    int relax = 1;
    int printEvery = 0;
    int apic = 1;
    int diffuseIters = -1;
    int extrapIters = -1;
    int reseed = 1;
    float viscosity = -1.0f;
    float mgOmega = -1.0f;
    float cfl = 0.9f;
    float simTime = -1.0f;
    int density = 1;
    int openTop = 0;
    int freeSlip = 1;
    int ghost = 1;
    float sourceTime = -1.0f;   // jet scene: source active until this time (default half the run)
    float ptol = -1.0f;
    float tau = -1.0f;
    int coarseIters = -1;
    int reseedInterval = -1;
    int twoPhase = 0;
    int volumeControl = -1;   // Params::twoPhaseVolumeControl (-1 = the solver default)
    int bump = 1;
    int twoPhaseMG = 1;
    float airDensity = -1.0f;
    float sigma = -1.0f;
    float airCap = -1.0f;
    float volRefDt = -1.0f;
    int mgKeepSurface = -1;   // Params::pressureMGKeepSurface (-1 = default)
    int flexibleCG = -1;      // Params::pressureFlexibleCG
    int viscWallOnFace = -1;  // Params::viscosityWallOnFace
    float referenceBox = -1.0f;      // Params::referenceBoxSize (-1 = default, 0 = no scaling of the constants with units)
    float gravityLimit = -1.0f;      // Params::gravityStepLimit (-1 = default, 0 = off)
    float dissipation = -1.0f;       // Params::waterDissipation (-1 = default, 1 = off)
    int phaseCoef = -1;       // Params::twoPhasePhaseCoefficients (-1 = default)
    int refillLiquid = -1;    // Params::twoPhaseRefillLiquid
    float refillClearance = -1.0f;   // Params::twoPhaseRefillClearance (cells)
    int liquidInterface = -1;        // Params::twoPhaseLiquidInterface
    int liquidFaces = -1;            // Params::twoPhaseLiquidFaces
    float carveRadius = -1.0f;       // Params::twoPhaseCarveRadius (cells, 0 = the escape radius)
    int pocketVolume = -1;           // Params::twoPhasePocketVolume
    float pocketTau = -1.0f;         // Params::twoPhasePocketRelaxTime (s, reference box)
    float pocketMinCells = -1.0f;    // Params::twoPhasePocketMinCells (cells)
    std::string backend = "both";
    std::string scene = "dambreak";

    parseIntArg(argv + 1, argv + argc, "--nx", nx);
    parseIntArg(argv + 1, argv + argc, "--ny", ny);
    parseIntArg(argv + 1, argv + argc, "--nz", nz);
    parseIntArg(argv + 1, argv + argc, "--steps", steps);
    parseFloatArg(argv + 1, argv + argc, "--dt", dt);
    parseIntArg(argv + 1, argv + argc, "--ppc", ppc);
    parseIntArg(argv + 1, argv + argc, "--max-particles", maxParticles);
    parseIntArg(argv + 1, argv + argc, "--relax", relax);
    parseIntArg(argv + 1, argv + argc, "--print-every", printEvery);
    parseIntArg(argv + 1, argv + argc, "--apic", apic);
    parseIntArg(argv + 1, argv + argc, "--diffuse-iters", diffuseIters);
    parseIntArg(argv + 1, argv + argc, "--extrap-iters", extrapIters);
    parseIntArg(argv + 1, argv + argc, "--reseed", reseed);
    g_disableReseed = (reseed == 0);
    parseFloatArg(argv + 1, argv + argc, "--viscosity", viscosity);
    parseFloatArg(argv + 1, argv + argc, "--mg-omega", mgOmega);
    parseFloatArg(argv + 1, argv + argc, "--cfl", cfl);
    parseFloatArg(argv + 1, argv + argc, "--sim-time", simTime);
    parseIntArg(argv + 1, argv + argc, "--density", density);
    int densityMovesParticles = 0;   // Params::densityCorrectsPositions (fixes after plan step 14)
    parseIntArg(argv + 1, argv + argc, "--density-moves-particles", densityMovesParticles);
    parseIntArg(argv + 1, argv + argc, "--open-top", openTop);
    parseIntArg(argv + 1, argv + argc, "--free-slip", freeSlip);
    parseIntArg(argv + 1, argv + argc, "--ghost", ghost);
    parseFloatArg(argv + 1, argv + argc, "--ptol", ptol);
    parseFloatArg(argv + 1, argv + argc, "--source-time", sourceTime);
    g_poolHeightGiven = parseFloatArg(argv + 1, argv + argc, "--pool-height", g_poolHeight);
    parseStringArg(argv + 1, argv + argc, "--obstacle", g_obstacle);
    parseStringArg(argv + 1, argv + argc, "--solid-mesh", g_solidMesh);
    parseFloatArg(argv + 1, argv + argc, "--solid-scale", g_solidScale);
    {
        std::string text;
        if (parseStringArg(argv + 1, argv + argc, "--solid-pos", text)) g_haveSolidPos = parseVec3(text, g_solidPos);
    }
    parseIntArg(argv + 1, argv + argc, "--staircase", g_staircase);
    parseIntArg(argv + 1, argv + argc, "--solid-friction", g_solidFriction);
    parseStringArg(argv + 1, argv + argc, "--solid-export", g_solidExport);
    parseFloatArg(argv + 1, argv + argc, "--tau", tau);
    parseIntArg(argv + 1, argv + argc, "--coarse-iters", coarseIters);
    parseIntArg(argv + 1, argv + argc, "--reseed-interval", reseedInterval);
    parseIntArg(argv + 1, argv + argc, "--two-phase", twoPhase);
    parseIntArg(argv + 1, argv + argc, "--volume-control", volumeControl);
    parseIntArg(argv + 1, argv + argc, "--bump", bump);
    parseIntArg(argv + 1, argv + argc, "--two-phase-mg", twoPhaseMG);
    parseFloatArg(argv + 1, argv + argc, "--air-density", airDensity);
    parseFloatArg(argv + 1, argv + argc, "--sigma", sigma);
    parseFloatArg(argv + 1, argv + argc, "--air-cap", airCap);
    parseFloatArg(argv + 1, argv + argc, "--vol-refdt", volRefDt);
    parseIntArg(argv + 1, argv + argc, "--mg-keep-surface", mgKeepSurface);
    parseIntArg(argv + 1, argv + argc, "--flexible-cg", flexibleCG);
    parseIntArg(argv + 1, argv + argc, "--visc-wall-on-face", viscWallOnFace);
    parseIntArg(argv + 1, argv + argc, "--phase-coef", phaseCoef);
    parseIntArg(argv + 1, argv + argc, "--refill-liquid", refillLiquid);
    parseFloatArg(argv + 1, argv + argc, "--refill-clearance", refillClearance);
    parseIntArg(argv + 1, argv + argc, "--liquid-interface", liquidInterface);
    parseIntArg(argv + 1, argv + argc, "--liquid-faces", liquidFaces);
    parseFloatArg(argv + 1, argv + argc, "--carve-radius", carveRadius);
    parseIntArg(argv + 1, argv + argc, "--pocket-volume", pocketVolume);
    parseFloatArg(argv + 1, argv + argc, "--pocket-tau", pocketTau);
    parseFloatArg(argv + 1, argv + argc, "--pocket-min-cells", pocketMinCells);
    parseFloatArg(argv + 1, argv + argc, "--nozzle-period", g_nozzlePeriod);
    parseFloatArg(argv + 1, argv + argc, "--tilt", g_tilt);
    parseFloatArg(argv + 1, argv + argc, "--column-ratio", g_columnRatio);
    parseFloatArg(argv + 1, argv + argc, "--box-size", g_boxSize);
    parseFloatArg(argv + 1, argv + argc, "--reference-box", referenceBox);
    parseFloatArg(argv + 1, argv + argc, "--gravity-limit", gravityLimit);
    parseFloatArg(argv + 1, argv + argc, "--dissipation", dissipation);
    {
        EmitterArgs& a = g_emitterArgs;
        std::string text;
        parseIntArg(argv + 1, argv + argc, "--emitter", a.add);
        parseStringArg(argv + 1, argv + argc, "--emitter-shape", a.shape);
        parseStringArg(argv + 1, argv + argc, "--emitter-profile", a.profile);
        parseFloatArg(argv + 1, argv + argc, "--emitter-diameter-mm", a.diameterMM);
        if (parseStringArg(argv + 1, argv + argc, "--emitter-size-mm", text)) std::sscanf(text.c_str(), "%f,%f", &a.widthMM, &a.heightMM);
        parseFloatArg(argv + 1, argv + argc, "--emitter-flow-lps", a.flowLps);
        parseFloatArg(argv + 1, argv + argc, "--emitter-speed", a.speed);
        if (parseStringArg(argv + 1, argv + argc, "--emitter-pos", text)) a.havePos = parseVec3(text, a.pos);
        if (parseStringArg(argv + 1, argv + argc, "--emitter-dir", text)) a.haveDir = parseVec3(text, a.dir);
        if (parseStringArg(argv + 1, argv + argc, "--emitter-width-axis", text)) a.haveAxis = parseVec3(text, a.axis);
        parseFloatArg(argv + 1, argv + argc, "--emitter-start", a.start);
        parseFloatArg(argv + 1, argv + argc, "--emitter-stop", a.stop);
        parseIntArg(argv + 1, argv + argc, "--emitter-bc", a.bc);
        parseIntArg(argv + 1, argv + argc, "--emitter-air", a.air);
        parseIntArg(argv + 1, argv + argc, "--emitter-body-cells", a.bodyCells);
        parseFloatArg(argv + 1, argv + argc, "--emitter-pipe-mm", a.pipeMM);
    }
    // Plan row 3 (2026-11-11): the tank in metres and the units record.
    //   --tank W,H,D  inner size of the tank in metres (inside the solid
    //                 borders); with --cell-mm MM the grid counts follow
    //                 (MACWater3D::gridForTank) and --nx/--ny/--nz/--box-size
    //                 are ignored.
    //   --units-record 1  print the solver's units record of every run.
    float cellMM = 0.0f;
    std::string tankText;
    int unitsRecordArg = 0;
    float flipRefTime = -1.0f;
    int viscConverge = -1;
    parseFloatArg(argv + 1, argv + argc, "--cell-mm", cellMM);
    parseStringArg(argv + 1, argv + argc, "--tank", tankText);
    parseIntArg(argv + 1, argv + argc, "--units-record", unitsRecordArg);
    parseFloatArg(argv + 1, argv + argc, "--flip-ref-time", flipRefTime);
    parseIntArg(argv + 1, argv + argc, "--visc-converge", viscConverge);
    float tankW = 0.0f, tankH = 0.0f, tankD = 0.0f;
    const bool tankMode = !tankText.empty();
    if (tankMode && (std::sscanf(tankText.c_str(), "%f,%f,%f", &tankW, &tankH, &tankD) != 3 ||
                     !(tankW > 0.0f && tankH > 0.0f && tankD > 0.0f && cellMM > 0.0f))) {
        std::cout << "--tank W,H,D (metres) needs three positive sizes and --cell-mm MM\n";
        return 2;
    }
    if (!(g_boxSize > 0.0f)) {
        printUsage(argv[0]);
        return 2;
    }
    {
        int auditArg = 0;
        parseIntArg(argv + 1, argv + argc, "--audit", auditArg);
        g_audit = (auditArg != 0);
    }
    parseStringArg(argv + 1, argv + argc, "--backend", backend);
    parseStringArg(argv + 1, argv + argc, "--scene", scene);

    float tankDx = 0.0f;
    if (tankMode) {
        const MACWater3D::TankGrid tg = MACWater3D::gridForTank(tankW, tankH, tankD, 0.001f * cellMM,
                                                                MACWater3D::Params().borderThickness, openTop != 0);
        nx = tg.nx;
        ny = tg.ny;
        nz = tg.nz;
        tankDx = tg.dx;
    }
    nx = std::max(8, nx);
    ny = std::max(8, ny);
    nz = std::max(8, nz);
    steps = std::max(1, steps);
    dt = std::max(1.0e-5f, dt);
    if (simTime > 0.0f) steps = std::max(steps, 1000000);

    const int maxDim = std::max({nx, ny, nz, 1});
    const float dx = (tankDx > 0.0f) ? tankDx : g_boxSize / static_cast<float>(maxDim);

    auto configure = [&](MACWater3D& sim) {
        MACWater3D::Params p = sim.params;
        p.particlesPerCell = std::max(1, ppc);
        p.maxParticles = maxParticles;
        p.reseedRelaxIters = relax ? 1 : 0;
        p.reseedRelaxStrength = 0.45f;
        p.openTop = (openTop != 0);
        p.freeSlipWalls = (freeSlip != 0);
        p.ghostFluidSurface = (ghost != 0);
        if (ptol >= 0.0f) p.pressureTol = ptol;
        p.useAPIC = (apic != 0);
        if (diffuseIters >= 0) p.diffuseIters = diffuseIters;
        if (extrapIters >= 0) p.extrapolationIters = extrapIters;
        if (viscosity >= 0.0f) p.viscosity = viscosity;
        if (mgOmega > 0.0f) p.pressureMGOmega = mgOmega;
        p.densityProjection = (density != 0);
        p.densityCorrectsPositions = (densityMovesParticles != 0);
        if (tau > 0.0f) p.densityRelaxTime = tau;
        if (coarseIters > 0) p.pressureMGCoarseIters = coarseIters;
        if (reseedInterval > 0) p.reseedInterval = reseedInterval;
        if (twoPhase != 0) {
            // The air fills the box when the mode turns on (this setParams):
            // the cap must already hold a full box or that fill is truncated
            // (ensureParticleCapacity runs only when the scene is seeded).
            const long long cells = (long long)sim.nx * sim.ny * sim.nz;
            const long long want = cells * (long long)std::max(1, ppc) * 5 / 4 + 65536;
            if ((long long)p.maxParticles < want) p.maxParticles = (int)std::min<long long>(want, 2000000000LL);
        }
        p.twoPhase = (twoPhase != 0);
        if (volumeControl >= 0) p.twoPhaseVolumeControl = (volumeControl != 0);
        p.twoPhaseBumping = (bump != 0);
        p.twoPhaseUseMultigrid = (twoPhaseMG != 0);
        if (airDensity > 0.0f) p.airDensity = airDensity;
        if (sigma >= 0.0f) p.surfaceTension = sigma;
        if (airCap >= 0.0f) p.twoPhaseAirMaxSpeed = airCap;
        if (volRefDt >= 0.0f) p.twoPhaseVolumeRefDt = volRefDt;   // 0 = the paper's per-step gain
        if (mgKeepSurface >= 0) p.pressureMGKeepSurface = (mgKeepSurface != 0);
        if (flexibleCG >= 0) p.pressureFlexibleCG = (flexibleCG != 0);
        if (viscWallOnFace >= 0) p.viscosityWallOnFace = (viscWallOnFace != 0);
        if (referenceBox >= 0.0f) p.referenceBoxSize = referenceBox;
        if (gravityLimit >= 0.0f) p.gravityStepLimit = gravityLimit;
        if (dissipation >= 0.0f) p.waterDissipation = dissipation;
        if (phaseCoef >= 0) p.twoPhasePhaseCoefficients = (phaseCoef != 0);
        if (refillLiquid >= 0) p.twoPhaseRefillLiquid = (refillLiquid != 0);
        if (refillClearance >= 0.0f) p.twoPhaseRefillClearance = refillClearance;
        if (liquidInterface >= 0) p.twoPhaseLiquidInterface = (liquidInterface != 0);
        if (liquidFaces >= 0) p.twoPhaseLiquidFaces = (liquidFaces != 0);
        if (carveRadius >= 0.0f) p.twoPhaseCarveRadius = carveRadius;
        if (pocketVolume >= 0) p.twoPhasePocketVolume = (pocketVolume != 0);
        if (pocketTau >= 0.0f) p.twoPhasePocketRelaxTime = pocketTau;
        if (pocketMinCells >= 0.0f) p.twoPhasePocketMinCells = pocketMinCells;
        if (flipRefTime >= 0.0f) p.flipBlendRefTime = flipRefTime;
        if (viscConverge >= 0) p.viscosityConverge = (viscConverge != 0);
        sim.setParams(p);
    };

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "grid=" << nx << "x" << ny << "x" << nz << " steps=" << steps << " dt=" << dt
              << " scene=" << scene << " ppc=" << ppc << " backend=" << backend
              << " two_phase=" << twoPhase << "\n";
    // Physical size, and what follows from it for the time step and for the
    // solver constants that carry units (Params::referenceBoxSize).
    auto printBox = [&](const MACWater3D& sim) {
        const MACWater3D::TimeStepLimits rest = sim.timeStepLimits(dt, cfl, 0.0f, dt * 0.02f);
        std::cout << "box_size_m=" << sim.boxSize() << " dx_mm=" << 1000.0f * sim.dx
                  << " box_m=" << sim.nx * sim.dx << "x" << sim.ny * sim.dx << "x" << sim.nz * sim.dx
                  << " dt_cap_ms=" << 1000.0f * dt << " dt_gravity_limit_ms=" << 1000.0f * rest.gravity
                  << " dt_at_rest_ms=" << 1000.0f * rest.dt << " (" << MACWater3D::stepLimitName(rest.binding) << ")"
                  << " length_scale=" << sim.boxLengthScale()
                  << " density_relax_s=" << sim.effectiveDensityRelaxTime()
                  << " pressure_tol_per_s=" << sim.effectivePressureTol()
                  << " volume_ref_dt_s=" << sim.effectiveVolumeRefDt() << "\n";
        const MACWater3D::Vec3 tank = sim.tankInterior();
        std::cout << "tank_interior_m=" << tank.x << "x" << tank.y << "x" << tank.z << " cell_mm=" << 1000.0f * sim.dx
                  << (tankMode ? " (from --tank and --cell-mm)" : "") << "\n";
        if (unitsRecordArg != 0) {
            MACWater3D::UnitsContext ctx;
            ctx.dtCap = dt;
            ctx.cfl = cfl;
            ctx.dtFloor = cfl > 0.0f ? 0.02f * dt : 0.0f;
            ctx.caller = "Water3DBackendCompare";
            std::cout << "units_record_begin\n" << sim.unitsRecord(ctx) << "units_record_end\n";
        }
    };

    const bool runCpu = (backend == "cpu" || backend == "both");
    const bool runGpu = (backend == "gpu" || backend == "both");

    MACWater3D* cpuSim = nullptr;
    MACWater3D* gpuSim = nullptr;
    RunSummary cpuSummary;
    RunSummary gpuSummary;

    if (runCpu) {
        cpuSim = new MACWater3D(nx, ny, nz, dx, dt);
        cpuSim->setBackendPreference(MACWater3D::BackendPreference::CPU);
        configure(*cpuSim);
        printBox(*cpuSim);
        cpuSummary = runScene(*cpuSim, "cpu", scene, steps, printEvery, cfl, simTime, dt, sourceTime);
        printSummary(cpuSummary, steps);
    }
    if (runGpu) {
        gpuSim = new MACWater3D(nx, ny, nz, dx, dt);
        gpuSim->setBackendPreference(MACWater3D::BackendPreference::CUDA);
        configure(*gpuSim);
        if (!runCpu) printBox(*gpuSim);
        if (!gpuSim->isCudaEnabled()) {
            std::cout << "note=\"CUDA backend unavailable (build without SMOKE_ENABLE_CUDA, no device, or grid too large); gpu run uses the CPU path.\"\n";
        }
        gpuSummary = runScene(*gpuSim, "gpu", scene, steps, printEvery, cfl, simTime, dt, sourceTime);
        printSummary(gpuSummary, steps);
    }

    if (cpuSim != nullptr && gpuSim != nullptr) {
        if (cpuSummary.meanStepMs > 0.0 && gpuSummary.meanStepMs > 0.0) {
            std::cout << "speedup_gpu_vs_cpu=" << (cpuSummary.meanStepMs / gpuSummary.meanStepMs) << "x\n";
        }
        const CompareStats waterCmp = compareField(cpuSim->water, gpuSim->water);
        // The pressure fields hold p / rho; compared in pascals.
        std::vector<float> cpuPa = cpuSim->pressure, gpuPa = gpuSim->pressure;
        for (float& v : cpuPa) v *= cpuSim->pressureToPascal();
        for (float& v : gpuPa) v *= gpuSim->pressureToPascal();
        const CompareStats pressureCmp = compareField(cpuPa, gpuPa);
        const CompareStats divergenceCmp = compareField(cpuSim->divergence, gpuSim->divergence);
        const CompareStats speedCmp = compareField(cpuSim->speed, gpuSim->speed);
        std::cout << "water_rms=" << waterCmp.rms << " water_linf=" << waterCmp.linf << " water_mean_abs=" << waterCmp.meanAbs << "\n";
        std::cout << "pressure_rms_pa=" << pressureCmp.rms << " pressure_linf_pa=" << pressureCmp.linf << " pressure_mean_abs_pa=" << pressureCmp.meanAbs << "\n";
        std::cout << "divergence_rms=" << divergenceCmp.rms << " divergence_linf=" << divergenceCmp.linf << " divergence_mean_abs=" << divergenceCmp.meanAbs << "\n";
        std::cout << "speed_rms=" << speedCmp.rms << " speed_linf=" << speedCmp.linf << " speed_mean_abs=" << speedCmp.meanAbs << "\n";
    }

    delete cpuSim;
    delete gpuSim;
    return 0;
}
