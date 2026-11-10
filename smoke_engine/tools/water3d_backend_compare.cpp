// Headless driver for the 3D water solver.
//
//   Water3DBackendCompare [--nx N] [--ny N] [--nz N] [--steps N] [--dt DT]
//                         [--backend cpu|gpu|both] [--scene dambreak|pool|jet|pour]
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
float g_nozzlePeriod = 0.4f;   // nozzle scene: seconds between bubbles (0 = top the sphere up every step: a
                               // continuous column, which is a chimney in an incompressible model and erupts)
float g_tilt = 0.05f;          // slosh scene: surface height at the x walls is pool height -+ this fraction of the box height
bool g_audit = false;          // --audit 1: per-stage energy audit of the CPU step (MACWater3D::EnergyAudit)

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
        << "       [--scene dambreak|pool|jet|pour|bubble|bottle|nozzle|slosh] [--ppc N] [--max-particles N] [--relax 0|1]\n"
        << "       [--print-every N] [--density 0|1] [--tau SECONDS] [--open-top 0|1] [--free-slip 0|1] [--ptol X] [--source-time T] [--pool-height F] [--ghost 0|1]\n"
        << "       [--coarse-iters N] [--reseed-interval N] [--viscosity NU] [--diffuse-iters N] [--extrap-iters N] [--apic 0|1] [--reseed 0|1] [--cfl C]\n"
        << "       [--two-phase 0|1] [--air-density RHO] [--sigma N_PER_M] [--volume-control 0|1] [--bump 0|1] [--two-phase-mg 0|1] [--air-cap M_PER_S] [--vol-refdt S] [--nozzle-period S]\n"
        << "       [--tilt F] [--audit 0|1] [--phase-coef 0|1] [--refill-liquid 0|1] [--refill-clearance CELLS] [--liquid-interface 0|1] [--liquid-faces 0|1] [--carve-radius CELLS]\n"
        << "  The paper's rules (the behaviour before 2026-11-05): --liquid-interface 0 --liquid-faces 0 --phase-coef 0\n"
        << "  --refill-liquid 1 --refill-clearance 0 --carve-radius 0 --volume-control 1.\n"
        << "  bubble: pool with a spherical air pocket; bottle: inverted bottle full of liquid above a pool (gulping).\n"
        << "  nozzle: pool with an air bubble released at the bottom centre every --nozzle-period seconds (default 0.4) while\n"
        << "          the source is on; 0 tops the sphere up every step (a continuous column, which erupts).\n"
        << "  slosh:  pool whose free surface is tilted along x by --tilt F (fraction of the box height at the walls,\n"
        << "          default 0.05) and released: the decay test, no sources.\n"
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
    double bytesAllocatedMB = 0.0;   // backend buffers (estimate) at the end of the run
    float deviceMemoryFraction = 0.0f;
    float rmsParticleSpeed = 0.0f;   // at the end of the run (rest-state measure)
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

    if (scene == "pool" || scene == "pour" || scene == "nozzle" || scene == "slosh") {
        // Still pool filling the lower g_poolHeight of the box (default 40 %):
        // hydrostatic test.  Particles are kept by their own height, so a
        // fractional height leaves the top row partially filled.  The slosh
        // scene tilts the surface along x (same volume) and lets it go.
        std::vector<MACWater3D::Vec3> pos;
        std::vector<MACWater3D::Vec3> vel;
        const int ppc = std::max(1, sim.params.particlesPerCell);
        const int n1 = (int)std::ceil(std::cbrt((float)ppc));
        const float top = g_poolHeight * domainY;
        const float tilt = (scene == "slosh") ? g_tilt * domainY : 0.0f;
        for (int k = 0; k < sim.nz; ++k) {
            for (int j = 0; j < sim.ny; ++j) {
                for (int i = 0; i < sim.nx; ++i) {
                    // Solid (border) cells get no particles: the backends drop
                    // them anyway, but the device applies the particle cap to the
                    // raw request first, so a padded request can truncate the
                    // real liquid when the cap is tight.
                    const std::size_t cid = (std::size_t)(i + sim.nx * (j + sim.ny * k));
                    if (cid < sim.solid.size() && sim.solid[cid]) continue;
                    for (int c = 0; c < n1; ++c) {
                        for (int b = 0; b < n1; ++b) {
                            for (int a = 0; a < n1; ++a) {
                                const float py = (j + (b + 0.5f) / n1) * sim.dx;
                                const float px = (i + (a + 0.5f) / n1) * sim.dx;
                                if (py > top + tilt * (2.0f * px / domainX - 1.0f)) continue;
                                pos.push_back({px, py, (k + (c + 0.5f) / n1) * sim.dx});
                                vel.push_back(still);
                            }
                        }
                    }
                }
            }
        }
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
    seedScene(sim, scene);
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
        if (scene != "bubble" && scene != "bottle" && scene != "nozzle") return std::string();
        sim.syncHostParticles();
        std::ostringstream os;
        os << std::fixed << std::setprecision(4);
        if (scene == "bubble") {
            const water3d_scenes::BubbleGeometry g = water3d_scenes::bubbleGeometry(sim);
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
        // Same rule as the app: CFL cap on top of the user's dt.
        if (cfl > 0.0f) {
            const float maxSpeed = std::max(sim.stats().maxSpeed, 1.0e-6f);
            const float dtCfl = cfl * sim.dx / maxSpeed;
            sim.setDt(std::max(dtMax * 0.02f, std::min(dtMax, dtCfl)));
        }
        sim.step();
        simulated += sim.dt;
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
                          << " air_seeded=" << st.airParticlesSeeded << " liq_from_phi=" << st.liquidSpawnedFromPhi;
            }
            std::cout << " ke=" << st.kineticEnergyLiquid << " pe=" << st.potentialEnergyLiquid
                      << " e_liq=" << (st.kineticEnergyLiquid + st.potentialEnergyLiquid)
                      << " ke_air=" << st.kineticEnergyAir << " pe_air=" << st.potentialEnergyAir
                      << " e_mech=" << st.mechanicalEnergy() << " y_max=" << st.maxLiquidHeight;
            if (st.twoPhaseActive) std::cout << " pe_phi=" << st.potentialEnergyLevelSet;
            if (g_audit && !sim.isCudaEnabled()) {
                // Energy changes per stage since the previous line (J), then cleared.
                MACWater3D::EnergyAudit& a = sim.energyAudit;
                std::cout << " audit_J steps=" << a.steps << " relax=" << a.relax << " bump=" << a.bump
                          << " dyn=" << a.dynamics << " src_vol=" << a.sourceVolume << " src_dens=" << a.sourceDensity
                          << " dyn_rest=" << (a.dynamics - a.sourceVolume - a.sourceDensity)
                          << " reseed_liq=" << a.reseedLiquid << " reseed_air=" << a.reseedAir
                          << " liq_from_phi=" << a.liquidFromPhi << " dissip=" << a.dissipation;
                s.auditTotal.relax += a.relax; s.auditTotal.bump += a.bump; s.auditTotal.dynamics += a.dynamics;
                s.auditTotal.sourceVolume += a.sourceVolume; s.auditTotal.sourceDensity += a.sourceDensity;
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
        // +-0.15 s, at least 2 % of the run's peak (ripples are not maxima).
        const std::size_t n = seriesTime.size();
        const double window = 0.15;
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
            std::cout << label << "_hydrostatic p_floor=" << p << " expected=" << expected << " h=" << h << "\n";
            if (expected > 0.0f) s.hydrostaticError = std::fabs(p - expected) / expected;
        }
    }
    return s;
}

void printSummary(const RunSummary& s, int steps) {
    std::cout << s.label << "_backend=\"" << s.backendName << "\"\n";
    std::cout << s.label << "_cuda_active=" << (s.cudaActive ? "true" : "false") << "\n";
    std::cout << s.label << "_total_ms=" << s.totalMs << " (" << s.stepsDone << " steps, " << s.simulatedTime << " s simulated)\n";
    std::cout << s.label << "_mean_step_ms=" << s.meanStepMs << "\n";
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
                      << " dyn_rest=" << (a.dynamics - a.sourceVolume - a.sourceDensity)
                      << " reseed_liq=" << a.reseedLiquid << " reseed_air=" << a.reseedAir
                      << " liq_from_phi=" << a.liquidFromPhi << " dissip=" << a.dissipation << "\n";
            std::cout << s.label << "_audit_W relax=" << a.relax / t << " bump=" << a.bump / t
                      << " dyn=" << a.dynamics / t << " src_vol=" << a.sourceVolume / t << " src_dens=" << a.sourceDensity / t
                      << " dyn_rest=" << (a.dynamics - a.sourceVolume - a.sourceDensity) / t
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
    int phaseCoef = -1;       // Params::twoPhasePhaseCoefficients (-1 = default)
    int refillLiquid = -1;    // Params::twoPhaseRefillLiquid
    float refillClearance = -1.0f;   // Params::twoPhaseRefillClearance (cells)
    int liquidInterface = -1;        // Params::twoPhaseLiquidInterface
    int liquidFaces = -1;            // Params::twoPhaseLiquidFaces
    float carveRadius = -1.0f;       // Params::twoPhaseCarveRadius (cells, 0 = the escape radius)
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
    parseIntArg(argv + 1, argv + argc, "--open-top", openTop);
    parseIntArg(argv + 1, argv + argc, "--free-slip", freeSlip);
    parseIntArg(argv + 1, argv + argc, "--ghost", ghost);
    parseFloatArg(argv + 1, argv + argc, "--ptol", ptol);
    parseFloatArg(argv + 1, argv + argc, "--source-time", sourceTime);
    parseFloatArg(argv + 1, argv + argc, "--pool-height", g_poolHeight);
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
    parseIntArg(argv + 1, argv + argc, "--phase-coef", phaseCoef);
    parseIntArg(argv + 1, argv + argc, "--refill-liquid", refillLiquid);
    parseFloatArg(argv + 1, argv + argc, "--refill-clearance", refillClearance);
    parseIntArg(argv + 1, argv + argc, "--liquid-interface", liquidInterface);
    parseIntArg(argv + 1, argv + argc, "--liquid-faces", liquidFaces);
    parseFloatArg(argv + 1, argv + argc, "--carve-radius", carveRadius);
    parseFloatArg(argv + 1, argv + argc, "--nozzle-period", g_nozzlePeriod);
    parseFloatArg(argv + 1, argv + argc, "--tilt", g_tilt);
    {
        int auditArg = 0;
        parseIntArg(argv + 1, argv + argc, "--audit", auditArg);
        g_audit = (auditArg != 0);
    }
    parseStringArg(argv + 1, argv + argc, "--backend", backend);
    parseStringArg(argv + 1, argv + argc, "--scene", scene);

    nx = std::max(8, nx);
    ny = std::max(8, ny);
    nz = std::max(8, nz);
    steps = std::max(1, steps);
    dt = std::max(1.0e-5f, dt);
    if (simTime > 0.0f) steps = std::max(steps, 1000000);

    const int maxDim = std::max({nx, ny, nz, 1});
    const float dx = 1.0f / static_cast<float>(maxDim);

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
        if (phaseCoef >= 0) p.twoPhasePhaseCoefficients = (phaseCoef != 0);
        if (refillLiquid >= 0) p.twoPhaseRefillLiquid = (refillLiquid != 0);
        if (refillClearance >= 0.0f) p.twoPhaseRefillClearance = refillClearance;
        if (liquidInterface >= 0) p.twoPhaseLiquidInterface = (liquidInterface != 0);
        if (liquidFaces >= 0) p.twoPhaseLiquidFaces = (liquidFaces != 0);
        if (carveRadius >= 0.0f) p.twoPhaseCarveRadius = carveRadius;
        sim.setParams(p);
    };

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "grid=" << nx << "x" << ny << "x" << nz << " steps=" << steps << " dt=" << dt
              << " scene=" << scene << " ppc=" << ppc << " backend=" << backend
              << " two_phase=" << twoPhase << "\n";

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
        cpuSummary = runScene(*cpuSim, "cpu", scene, steps, printEvery, cfl, simTime, dt, sourceTime);
        printSummary(cpuSummary, steps);
    }
    if (runGpu) {
        gpuSim = new MACWater3D(nx, ny, nz, dx, dt);
        gpuSim->setBackendPreference(MACWater3D::BackendPreference::CUDA);
        configure(*gpuSim);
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
        const CompareStats pressureCmp = compareField(cpuSim->pressure, gpuSim->pressure);
        const CompareStats divergenceCmp = compareField(cpuSim->divergence, gpuSim->divergence);
        const CompareStats speedCmp = compareField(cpuSim->speed, gpuSim->speed);
        std::cout << "water_rms=" << waterCmp.rms << " water_linf=" << waterCmp.linf << " water_mean_abs=" << waterCmp.meanAbs << "\n";
        std::cout << "pressure_rms=" << pressureCmp.rms << " pressure_linf=" << pressureCmp.linf << " pressure_mean_abs=" << pressureCmp.meanAbs << "\n";
        std::cout << "divergence_rms=" << divergenceCmp.rms << " divergence_linf=" << divergenceCmp.linf << " divergence_mean_abs=" << divergenceCmp.meanAbs << "\n";
        std::cout << "speed_rms=" << speedCmp.rms << " speed_linf=" << speedCmp.linf << " speed_mean_abs=" << speedCmp.meanAbs << "\n";
    }

    delete cpuSim;
    delete gpuSim;
    return 0;
}
