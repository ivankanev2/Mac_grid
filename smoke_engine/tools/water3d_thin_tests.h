// Thin layers on the tank floor (--thin-test, --thin-explore; 2026-11-19).
// Included by water3d_benchmark.cpp after the solid tests.  Written after a
// user saw small poured amounts keep moving and drawn in ragged patches in the
// viewer's default tank; the findings are in IMPLEMENTATION_STATUS.md, "Thin
// layers on the floor (2026-11-19)".
//
// --thin-explore runs one case and prints a time series (THIN lines):
//   --thin-case default|2mm|1mm   the viewer's 1 m tank (64x64x48, 15.6 mm
//                                 cells) or a 10 cm x 5 cm x 10 cm tank with
//                                 2 or 1 mm cells
//   --thin-depth CELLS            mean depth of the layer in cells
//   --thin-seed rest|pour|disc|tilt|wave
//                                 flat layer at rest; poured by a nozzle at
//                                 the tank centre that stops when the layer's
//                                 volume is delivered; a disc of radius
//                                 amp x tank width at rest; a layer tilted by
//                                 +-amp; a flat layer with the first standing
//                                 wave's velocity u = amp sqrt(g h) sin(pi x/L)
//   --thin-amp A                  see --thin-seed (default 0.2)
//   --thin-time S --thin-every S  simulated time and sampling interval
//   --thin-dtcap S                time step cap (default 0.01 s; the viewer
//                                 uses 0.02 s in the 1 m box)
//   --thin-set k=v,k=v            parameter switches (reseed, reseed_interval,
//                                 relax, relax_iters, density, tau, ghost,
//                                 apic, flip, flip_ref, visc, freeslip, ppc,
//                                 dilate, extrap, gravity)
//   --thin-at T --thin-set2 k=v   switches applied at simulated time T
//   --thin-solid glass|pipe|sphere|box   the viewer's solid preset in the tank
//                                 (MACWater3D::solidPreset); the layer is
//                                 seeded outside it and the floor columns
//                                 under it are left out of cover / drawn
//   --thin-pour-x F               nozzle at F x tank width (default 0.5; with
//                                 the glass 0.12 pours beside it)
// Columns: rms / maxp particle speed, rms_grid / grid_max face speed, ke_J,
// cover (floor columns holding particles), drawn (columns where the display
// raster reaches the viewer's threshold 0.12), drawn_empty, wet_undrawn,
// holes (dry floor cells with liquid on 3-4 sides), ppc_floor (particles per
// wet floor-row cell), div_view (the stored field over every open cell),
// div_solved (the same over the cells liquid when the step began), div_post
// (the solver's residual), xmom_mm (particle centroid along x), r99_m.
// ===========================================================================

#include <map>
#include <sstream>

struct ThinCase {
    std::string name = "default";
    float depthCells = 1.0f;
    bool pour = false;
    std::string seed = "rest";   // rest | pour | disc | tilt | wave
    float amplitude = 0.2f;      // tilt: relative depth change at the end walls; disc: radius / tank width
    bool gpu = true;
    double simTime = 10.0;
    double every = 0.5;
    std::map<std::string, float> set;   // --thin-set switches
    double setAt = -1.0;                // --thin-at T: apply set2 at time T
    float dtCap = 0.01f;                // --thin-dtcap S (the viewer caps at 0.02 s in the 1 m box)
    std::map<std::string, float> set2;  // --thin-set2 switches
    std::string solid;                  // --thin-solid NAME (MACWater3D::solidPreset)
    float pourX = 0.5f;                 // --thin-pour-x F: nozzle at F x tank width
};

struct ThinSample {
    double t = 0.0;
    double rms = 0.0, maxP = 0.0, ke = 0.0, gridMax = 0.0;
    double cover = 0.0;        // floor columns holding liquid particles / all floor columns
    double drawn = 0.0;        // floor columns where the display raster reaches the surface threshold
    double drawnEmpty = 0.0;   // ... of them without particles
    double wetUndrawn = 0.0;   // columns with particles where nothing is drawn
    double meanCount = 0.0;    // particles per occupied floor-row cell
    double frac1 = 0.0, frac2 = 0.0, frac3 = 0.0;   // occupied floor-row cells with 1, 2, 3 particles
    double volume = 0.0;       // liquid particles x particle volume (m^3)
    double divAll = 0.0, divLiquid = 0.0, divAir = 0.0, divPost = 0.0, divPre = 0.0;
    int divAllI = -1, divAllJ = -1, divAllK = -1;
    double meanH = 0.0, maxH = 0.0;   // particle height above the floor (cells)
    int liquidCells = 0, pressureIters = 0, holes = 0;
    double maxDensityErr = 0.0;
    double rmsGrid = 0.0;
    double xMoment = 0.0;      // mean particle x - tank centre (m)
    double r99 = 0.0;          // radius from the tank centre holding 99 % of the particles (m)
    double divSolved = -1.0;   // stored field's divergence on the cells that were liquid when the step started
};

// The display threshold of the viewer (UI::Settings::water3DSurfaceThreshold).
constexpr float kThinViewerIso = 0.12f;

void thinApply(MACWater3D::Params& p, const std::map<std::string, float>& set) {
    for (const auto& kv : set) {
        const std::string& k = kv.first;
        const float v = kv.second;
        if (k == "reseed") p.reseedInterval = v != 0.0f ? p.reseedInterval : 1000000000;
        else if (k == "reseed_interval") p.reseedInterval = (int)v;
        else if (k == "relax") p.reseedRelaxStrength = v;
        else if (k == "relax_iters") p.reseedRelaxIters = (int)v;
        else if (k == "density") p.densityProjection = v != 0.0f;
        else if (k == "tau") p.densityRelaxTime = v;
        else if (k == "ghost") p.ghostFluidSurface = v != 0.0f;
        else if (k == "apic") p.useAPIC = v != 0.0f;
        else if (k == "flip") p.flipBlend = v;
        else if (k == "flip_ref") p.flipBlendRefTime = v;
        else if (k == "visc") p.viscosity = v;
        else if (k == "freeslip") p.freeSlipWalls = v != 0.0f;
        else if (k == "ppc") p.particlesPerCell = (int)v;
        else if (k == "dilate") p.maskDilations = (int)v;
        else if (k == "extrap") p.extrapolationIters = (int)v;
        else if (k == "gravity") p.gravity = v;
        else std::cout << "thin: unknown switch " << k << "\n";
    }
}

std::unique_ptr<MACWater3D> thinSim(const ThinCase& c) {
    int nx = 64, ny = 64, nz = 48;
    float dx = 1.0f / 64.0f;
    if (c.name == "2mm" || c.name == "1mm") {
        const float cell = c.name == "2mm" ? 0.002f : 0.001f;
        const MACWater3D::TankGrid g = MACWater3D::gridForTank(0.1f, 0.05f, 0.1f, cell, 2, false);
        nx = g.nx; ny = g.ny; nz = g.nz; dx = g.dx;
    }
    auto sim = unitsSim(nx, ny, nz, dx, c.gpu, 0.01f, [&](MACWater3D::Params& p) { thinApply(p, c.set); });
    if (!c.solid.empty()) {
        for (const MACWater3D::SolidSpec& spec : MACWater3D::solidPreset(c.solid, sim->tankInterior(), sim->dx)) sim->addSolid(spec);
        sim->refreshSolids();   // built before seeding, so the layer goes around the solid
    }
    return sim;
}

// A flat layer of mean depth depthCells (in cells) on the floor, at rest:
// whole rows on the seeding lattice (2 x 2 x 2 at 8 per cell), the last
// partial row with round(ppc x fraction) particles per cell, lower lattice
// points first (the solver keeps particles half a cell above the floor).
template <typename DepthAt>   // DepthAt(x, z) -> depth in cells, tank metres
void thinSeedColumns(MACWater3D& sim, DepthAt depthAt, float waveU0 = 0.0f, float uniformU = 0.0f) {
    const int ppc = std::max(1, sim.params.particlesPerCell);
    const int n1 = std::max(1, (int)std::lround(std::cbrt((double)ppc)));
    const int bt = sim.params.borderThickness;
    const MACWater3D::Vec3 o = sim.tankOrigin();
    // partial-row lattice points: by height, then a diagonal-first order in the plane
    std::vector<std::array<float, 3>> order;
    for (int b = 0; b < n1; ++b) {
        std::vector<std::array<float, 3>> plane;
        for (int c = 0; c < n1; ++c)
            for (int a = 0; a < n1; ++a) plane.push_back({(a + 0.5f) / n1, (b + 0.5f) / n1, (c + 0.5f) / n1});
        // diagonal first: sort by (a + c) parity so that half a row spreads evenly
        std::stable_sort(plane.begin(), plane.end(), [&](const std::array<float, 3>& p, const std::array<float, 3>& q) {
            const int pa = (int)(p[0] * n1) + (int)(p[2] * n1), qa = (int)(q[0] * n1) + (int)(q[2] * n1);
            return (pa & 1) < (qa & 1);
        });
        order.insert(order.end(), plane.begin(), plane.end());
    }
    std::vector<MACWater3D::Vec3> pos, vel;
    for (int k = bt; k < sim.nz - bt; ++k)
        for (int i = bt; i < sim.nx - bt; ++i) {
            const float depthCells = std::max(0.0f, (float)depthAt((i + 0.5f) * sim.dx - o.x, (k + 0.5f) * sim.dx - o.z));
            const int full = (int)std::floor(depthCells + 1e-6f);
            const int partial = (int)std::lround((depthCells - (float)full) * (float)(n1 * n1 * n1));
            auto put = [&](const MACWater3D::Vec3& g) {
                if (sim.hasSdfSolids() && sim.solidDistance({g.x - o.x, g.y - o.y, g.z - o.z}) <= 0.0f) return;   // not inside a solid
                pos.push_back(g);
            };
            for (int r = 0; r < full; ++r) {
                const int j = bt + r;
                for (int c = 0; c < n1; ++c)
                    for (int b = 0; b < n1; ++b)
                        for (int a = 0; a < n1; ++a)
                            put({(i + (a + 0.5f) / n1) * sim.dx, (j + (b + 0.5f) / n1) * sim.dx, (k + (c + 0.5f) / n1) * sim.dx});
            }
            const int j = bt + full;
            for (int q = 0; q < partial && q < (int)order.size(); ++q)
                put({(i + order[q][0]) * sim.dx, (j + order[q][1]) * sim.dx, (k + order[q][2]) * sim.dx});
        }
    vel.assign(pos.size(), MACWater3D::Vec3{uniformU, 0.0f, 0.0f});
    if (waveU0 != 0.0f) {
        // first standing mode along x with a flat surface: u = U0 sin(pi x / L)
        const float L = sim.tankInterior().x;
        for (std::size_t q = 0; q < pos.size(); ++q) vel[q].x = uniformU + waveU0 * std::sin(3.14159265f * (pos[q].x - o.x) / L);
    }
    unitsSeed(sim, pos, vel);
}

void thinSeedLayer(MACWater3D& sim, float depthCells) {
    thinSeedColumns(sim, [&](float, float) { return depthCells; });
}

// The layer's volume poured by a round nozzle at the tank centre (0.85 of
// the tank height, straight down) that stops once that volume is requested.
// Default tank: the viewer's automatic nozzle (5 cells across, 1 m/s);
// 10 cm tank: the 8 mm tap at 0.05 L/s of the emitter tests.
double thinAddPour(MACWater3D& sim, const ThinCase& c) {
    const MACWater3D::Vec3 tank = sim.tankInterior();
    const double volume = (double)c.depthCells * sim.dx * (double)tank.x * (double)tank.z;
    MACWater3D::EmitterSpec e;
    e.center = {c.pourX * tank.x, 0.85f * tank.y, 0.5f * tank.z};
    e.direction = {0.0f, -1.0f, 0.0f};
    if (c.name == "default") {
        e.diameter = 0.08f;
        e.flowRate = 5.0e-3f;
    } else {
        e.diameter = 0.008f;
        e.flowRate = 0.05e-3f;
    }
    e.stopTime = (float)(volume / e.flowRate);
    sim.addEmitter(e);
    return volume;
}

ThinSample thinMeasure(MACWater3D& sim, double t) {
    ThinSample s;
    s.t = t;
    sim.syncHostAll();
    const MACWater3D::Stats& st = sim.stats();
    s.gridMax = st.maxSpeed;
    s.divAll = st.maxDivergence;
    s.divPost = st.postProjectionMaxDivergence;
    s.divPre = st.preProjectionMaxDivergence;
    s.pressureIters = st.pressureIters;
    s.liquidCells = st.liquidCells;
    s.maxDensityErr = st.maxDensityError;
    s.rmsGrid = st.rmsGridSpeed;
    const int nx = sim.nx, ny = sim.ny, nz = sim.nz, bt = sim.params.borderThickness;
    const float dx = sim.dx;
    const double floorY = bt * (double)dx;
    std::vector<int> count((std::size_t)nx * ny * nz, 0);
    double sumSq = 0.0, sumH = 0.0;
    int n = 0;
    for (const MACWater3D::Particle& p : sim.particles) {
        if (p.phase == MACWater3D::kPhaseAir) continue;
        const double s2 = (double)p.u * p.u + (double)p.v * p.v + (double)p.w * p.w;
        sumSq += s2;
        s.maxP = std::max(s.maxP, std::sqrt(s2));
        const double h = (p.y - floorY) / dx;
        sumH += h;
        s.maxH = std::max(s.maxH, h);
        ++n;
        const int i = std::clamp((int)std::floor(p.x / dx), 0, nx - 1);
        const int j = std::clamp((int)std::floor(p.y / dx), 0, ny - 1);
        const int k = std::clamp((int)std::floor(p.z / dx), 0, nz - 1);
        ++count[(std::size_t)(i + nx * (j + ny * k))];
    }
    const double massPer = (double)sim.params.liquidDensity * sim.particleVolume();
    s.rms = n ? std::sqrt(sumSq / n) : 0.0;
    s.ke = 0.5 * massPer * sumSq;
    s.meanH = n ? sumH / n : 0.0;
    {
        const MACWater3D::Vec3 o = sim.tankOrigin(), tank = sim.tankInterior();
        const double cx = o.x + 0.5 * tank.x, cz = o.z + 0.5 * tank.z;
        std::vector<float> radii;
        radii.reserve((std::size_t)n);
        double sx = 0.0;
        for (const MACWater3D::Particle& p : sim.particles) {
            if (p.phase == MACWater3D::kPhaseAir) continue;
            sx += p.x - cx;
            radii.push_back((float)std::sqrt((p.x - cx) * (p.x - cx) + (p.z - cz) * (p.z - cz)));
        }
        s.xMoment = n ? sx / n : 0.0;
        if (!radii.empty()) {
            const std::size_t q = std::min(radii.size() - 1, (std::size_t)(0.99 * radii.size()));
            std::nth_element(radii.begin(), radii.begin() + (long)q, radii.end());
            s.r99 = radii[q];
        }
    }
    s.volume = n * sim.particleVolume();
    int columns = 0, wet = 0, drawn = 0, drawnEmpty = 0, wetUndrawn = 0, occ = 0, c1 = 0, c2 = 0, c3 = 0;
    double sumCount = 0.0;
    for (int k = bt; k < nz - bt; ++k)
        for (int i = bt; i < nx - bt; ++i) {
            if (sim.solid[(std::size_t)(i + nx * (bt + ny * k))]) continue;   // under a solid (SDF base)
            ++columns;
            bool any = false, show = false;
            for (int j = bt; j < ny - bt; ++j) {
                const std::size_t id = (std::size_t)(i + nx * (j + ny * k));
                if (count[id] > 0) any = true;
                if (!sim.water.empty() && sim.water[id] >= kThinViewerIso) show = true;
            }
            wet += any;
            drawn += show;
            if (show && !any) ++drawnEmpty;
            if (any && !show) ++wetUndrawn;
            const std::size_t f = (std::size_t)(i + nx * (bt + ny * k));
            const int cnt = count[f];
            if (cnt > 0) {
                ++occ;
                sumCount += cnt;
                c1 += cnt == 1;
                c2 += cnt == 2;
                c3 += cnt == 3;
            } else {
                // a dry floor cell with liquid on at least two sides
                int nb = 0;
                if (i > bt && count[f - 1] > 0) ++nb;
                if (i + 1 < nx - bt && count[f + 1] > 0) ++nb;
                if (k > bt && count[f - (std::size_t)nx * ny] > 0) ++nb;
                if (k + 1 < nz - bt && count[f + (std::size_t)nx * ny] > 0) ++nb;
                if (nb >= 3) ++s.holes;
            }
        }
    s.cover = columns ? (double)wet / columns : 0.0;
    s.drawn = columns ? (double)drawn / columns : 0.0;
    s.drawnEmpty = columns ? (double)drawnEmpty / columns : 0.0;
    s.wetUndrawn = columns ? (double)wetUndrawn / columns : 0.0;
    s.meanCount = occ ? sumCount / occ : 0.0;
    s.frac1 = occ ? (double)c1 / occ : 0.0;
    s.frac2 = occ ? (double)c2 / occ : 0.0;
    s.frac3 = occ ? (double)c3 / occ : 0.0;
    // divergence of the stored field, split by the liquid mask
    if (sim.u.size() == (std::size_t)(nx + 1) * ny * nz && sim.liquid.size() == (std::size_t)nx * ny * nz) {
        auto U = [&](int i, int j, int k) { return sim.u[(std::size_t)(i + (nx + 1) * (j + ny * k))]; };
        auto V = [&](int i, int j, int k) { return sim.v[(std::size_t)(i + nx * (j + (ny + 1) * k))]; };
        auto W = [&](int i, int j, int k) { return sim.w[(std::size_t)(i + nx * (j + ny * k))]; };
        auto solidAt = [&](int i, int j, int k) {
            if (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz) return true;
            return sim.solid[(std::size_t)(i + nx * (j + ny * k))] != 0;
        };
        double best = -1.0;
        for (int k = 0; k < nz; ++k)
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i) {
                    if (solidAt(i, j, k)) continue;
                    float uL = U(i, j, k), uR = U(i + 1, j, k), vB = V(i, j, k), vT = V(i, j + 1, k), wB = W(i, j, k), wF = W(i, j, k + 1);
                    if (solidAt(i - 1, j, k)) uL = 0.0f;
                    if (solidAt(i + 1, j, k)) uR = 0.0f;
                    if (solidAt(i, j - 1, k)) vB = 0.0f;
                    if (solidAt(i, j + 1, k)) vT = 0.0f;
                    if (solidAt(i, j, k - 1)) wB = 0.0f;
                    if (solidAt(i, j, k + 1)) wF = 0.0f;
                    const double d = std::fabs((double)(uR - uL + vT - vB + wF - wB) / dx);
                    const bool liq = sim.liquid[(std::size_t)(i + nx * (j + ny * k))] != 0;
                    if (liq) s.divLiquid = std::max(s.divLiquid, d);
                    else s.divAir = std::max(s.divAir, d);
                    if (d > best) { best = d; s.divAllI = i; s.divAllJ = j; s.divAllK = k; }
                }
    }
    return s;
}

// Largest |div| of the stored velocity over the cells of `mask` (liquid when
// the step began, i.e. the cells the projection solved), minus nothing: the
// density projection's targets are small next to what the viewer shows.
double thinDivOnMask(MACWater3D& sim, const std::vector<uint8_t>& mask) {
    const int nx = sim.nx, ny = sim.ny, nz = sim.nz;
    if (mask.size() != (std::size_t)nx * ny * nz || sim.u.size() != (std::size_t)(nx + 1) * ny * nz) return -1.0;
    auto solidAt = [&](int i, int j, int k) {
        if (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz) return true;
        return sim.solid[(std::size_t)(i + nx * (j + ny * k))] != 0;
    };
    double best = 0.0;
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                const std::size_t id = (std::size_t)(i + nx * (j + ny * k));
                if (!mask[id] || sim.solid[id]) continue;
                float uL = sim.u[(std::size_t)(i + (nx + 1) * (j + ny * k))], uR = sim.u[(std::size_t)(i + 1 + (nx + 1) * (j + ny * k))];
                float vB = sim.v[(std::size_t)(i + nx * (j + (ny + 1) * k))], vT = sim.v[(std::size_t)(i + nx * (j + 1 + (ny + 1) * k))];
                float wB = sim.w[id], wF = sim.w[(std::size_t)(i + nx * (j + ny * (k + 1)))];
                if (solidAt(i - 1, j, k)) uL = 0.0f;
                if (solidAt(i + 1, j, k)) uR = 0.0f;
                if (solidAt(i, j - 1, k)) vB = 0.0f;
                if (solidAt(i, j + 1, k)) vT = 0.0f;
                if (solidAt(i, j, k - 1)) wB = 0.0f;
                if (solidAt(i, j, k + 1)) wF = 0.0f;
                best = std::max(best, std::fabs((double)(uR - uL + vT - vB + wF - wB) / sim.dx));
            }
    return best;
}

void thinPrint(const ThinSample& s, const MACWater3D& sim) {
    std::cout << "THIN t=" << fmt(s.t, 3) << " rms=" << fmt(s.rms, 5) << " rms_grid=" << fmt(s.rmsGrid, 5) << " maxp=" << fmt(s.maxP, 4) << " grid_max=" << fmt(s.gridMax, 4)
              << " ke_J=" << fmt(s.ke, 5) << " cover=" << fmt(s.cover, 4) << " drawn=" << fmt(s.drawn, 4)
              << " drawn_empty=" << fmt(s.drawnEmpty, 4) << " wet_undrawn=" << fmt(s.wetUndrawn, 4) << " holes=" << s.holes
              << " ppc_floor=" << fmt(s.meanCount, 3) << " f1=" << fmt(s.frac1, 3) << " f2=" << fmt(s.frac2, 3) << " f3=" << fmt(s.frac3, 3)
              << " vol_L=" << fmt(1000.0 * s.volume, 6) << " h_mean=" << fmt(s.meanH, 3) << " h_max=" << fmt(s.maxH, 3)
              << " div_view=" << fmt(s.divAll, 4) << " div_liq=" << fmt(s.divLiquid, 4) << " div_air=" << fmt(s.divAir, 4)
              << " div_at=" << s.divAllI << "," << s.divAllJ << "," << s.divAllK
              << " div_post=" << fmt(s.divPost, 4) << " div_pre=" << fmt(s.divPre, 4) << " piters=" << s.pressureIters
              << " div_solved=" << fmt(s.divSolved, 4) << " xmom_mm=" << fmt(1000.0 * s.xMoment, 4) << " r99_m=" << fmt(s.r99, 4)
              << " liq_cells=" << s.liquidCells << " dens_err=" << fmt(s.maxDensityErr, 3) << " dt=" << fmt(sim.dt * 1000.0, 4) << "ms"
              << std::endl;
}

int runThinExplore(const Options& opt, ThinCase c) {
    c.gpu = opt.backend != "cpu";
    auto sim = thinSim(c);
    double volume0 = 0.0;
    if (c.pour) volume0 = thinAddPour(*sim, c);
    else {
        const MACWater3D::Vec3 tk = sim->tankInterior();
        if (c.seed == "disc") {
            const float R = c.amplitude * tk.x;
            thinSeedColumns(*sim, [&](float x, float z) {
                const float dxc = x - 0.5f * tk.x, dzc = z - 0.5f * tk.z;
                return (dxc * dxc + dzc * dzc <= R * R) ? c.depthCells : 0.0f;
            });
        } else if (c.seed == "tilt") {
            thinSeedColumns(*sim, [&](float x, float) {
                return c.depthCells * (1.0f + c.amplitude * std::cos(3.14159265f * x / tk.x));
            });
        } else if (c.seed == "wave") {
            const float cs = std::sqrt(std::fabs(sim->params.gravity) * c.depthCells * sim->dx);
            thinSeedColumns(*sim, [&](float, float) { return c.depthCells; }, c.amplitude * cs);
        } else {
            thinSeedLayer(*sim, c.depthCells);
        }
        volume0 = countLiquid(*sim) * sim->particleVolume();
    }
    const MACWater3D::Vec3 tank = sim->tankInterior();
    const double g = std::fabs((double)sim->params.gravity), h = (double)c.depthCells * sim->dx;
    std::cout << "thin_explore case=" << c.name << " grid=" << sim->nx << "x" << sim->ny << "x" << sim->nz << " cell_mm=" << fmt(1000.0 * sim->dx, 4)
              << " tank_m=" << fmt(tank.x, 4) << "x" << fmt(tank.y, 4) << "x" << fmt(tank.z, 4) << " depth_cells=" << c.depthCells
              << " depth_mm=" << fmt(1000.0 * h, 4) << " seed=" << c.seed << " amplitude=" << c.amplitude << " backend=" << (c.gpu ? "gpu" : "cpu")
              << " cuda=" << (sim->isCudaEnabled() ? 1 : 0) << " volume_L=" << fmt(1000.0 * volume0, 6)
              << " c_shallow=" << fmt(std::sqrt(g * h), 4) << " T1_s=" << fmt(2.0 * std::max(tank.x, tank.z) / std::sqrt(g * h), 4);
    for (const auto& kv : c.set) std::cout << " set_" << kv.first << "=" << kv.second;
    if (!c.solid.empty()) std::cout << " solid=" << c.solid << " pour_x=" << c.pourX;
    std::cout << std::endl;
    double t = 0.0, next = 0.0;
    int steps = 0;
    const auto started = std::chrono::high_resolution_clock::now();
    std::vector<uint8_t> maskBefore;
    bool measureNext = true;
    while (t < c.simTime + 1e-9) {
        if (c.setAt >= 0.0 && t >= c.setAt && !c.set2.empty()) {
            MACWater3D::Params p = sim->params;
            thinApply(p, c.set2);
            sim->setParams(p);
            std::cout << "thin_set2_applied t=" << fmt(t, 4) << std::endl;
            c.setAt = -1.0;
        }
        if (measureNext) { sim->syncHostAll(); maskBefore = sim->liquid; }
        t += unitsStep(*sim, c.dtCap, 0.9f);
        ++steps;
        if (measureNext) {
            ThinSample s = thinMeasure(*sim, t);
            s.divSolved = thinDivOnMask(*sim, maskBefore);
            thinPrint(s, *sim);
            next += c.every;
        }
        measureNext = (t + 1e-9 >= next);
    }
    const double wall = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - started).count();
    if (c.pour) {
        const MACWater3D::EmitterReport rep = sim->emitterReport(0);
        std::cout << "thin_pour requested_L=" << fmt(1000.0 * rep.requested, 6) << " delivered_L=" << fmt(1000.0 * rep.delivered, 6) << "\n";
    }
    std::cout << "thin_explore_done steps=" << steps << " wall_s=" << fmt(wall, 2) << std::endl;
    return 0;
}

int runThinExploreFromArgs(int argc, char** argv, const Options& opt) {
    ThinCase c;
    std::string text;
    if (stringArg(argc, argv, "--thin-case", text)) c.name = text;
    if (stringArg(argc, argv, "--thin-depth", text)) c.depthCells = std::strtof(text.c_str(), nullptr);
    if (stringArg(argc, argv, "--thin-seed", text)) { c.seed = text; c.pour = (text == "pour"); }
    if (stringArg(argc, argv, "--thin-amp", text)) c.amplitude = std::strtof(text.c_str(), nullptr);
    if (stringArg(argc, argv, "--thin-time", text)) c.simTime = std::strtod(text.c_str(), nullptr);
    if (stringArg(argc, argv, "--thin-every", text)) c.every = std::strtod(text.c_str(), nullptr);
    auto parseSet = [](const std::string& t, std::map<std::string, float>& out) {
        std::stringstream ss(t);
        std::string item;
        while (std::getline(ss, item, ',')) {
            const std::size_t eq = item.find('=');
            if (eq == std::string::npos) continue;
            out[item.substr(0, eq)] = std::strtof(item.substr(eq + 1).c_str(), nullptr);
        }
    };
    if (stringArg(argc, argv, "--thin-set", text)) parseSet(text, c.set);
    if (stringArg(argc, argv, "--thin-set2", text)) parseSet(text, c.set2);
    if (stringArg(argc, argv, "--thin-at", text)) c.setAt = std::strtod(text.c_str(), nullptr);
    if (stringArg(argc, argv, "--thin-dtcap", text)) c.dtCap = std::strtof(text.c_str(), nullptr);
    if (stringArg(argc, argv, "--thin-solid", text)) c.solid = text;
    if (stringArg(argc, argv, "--thin-pour-x", text)) c.pourX = std::strtof(text.c_str(), nullptr);
    std::cout << std::setprecision(6);
    return runThinExplore(opt, c);
}

// ===========================================================================
// --thin-test: rows against physics (2026-11-19).  A user saw small poured
// amounts keep moving and drawn in ragged patches; these rows measure that
// and guard what is right.  Expected values come from physics:
//   TH1 rest      flat layers of 0.25-4 cells seeded at rest stay at rest
//                 (rms speed / sqrt(g h) under 1e-3) and keep every particle
//   TH2 drawn     the display draws the floor area that holds liquid at rest
//                 (fraction of wet floor columns that reach the viewer's
//                 surface threshold 0.12); nothing is drawn where no particle
//                 is.  KNOWN_FAIL under 1/3 cell (row 28)
//   TH3 residual  during a pour (default tank, the viewer's 20 ms cap) the
//                 pressure solve's own residual max |div u - target| over the
//                 cells it solved stays under 4e-2 1/s (2e-2 until 2026-11-19, see the row) (the solve stops at
//                 1e-3 1/s in its own norm); INFO: the divergence
//                 of the stored field over every open cell (what the viewer
//                 showed as "max |div|" before 2026-11-19); the same for a
//                 pour beside the viewer's glass preset
//   TH3g glass    INFO: a flat 1-cell layer seeded at rest around the glass
//                 (rms speed, floor columns drawn without any particle): the
//                 solid's cut cells, not the thin layer (plan row 5's area;
//                 0.0016 and 0.0155 after row 5's fix of 2026-11-19 01:05,
//                 0.031 and 0.028 before)
//   TH4 wave      first standing wave of a flat layer (u = U0 sin(pi x / L),
//                 U0 = 0.05 sqrt(g h)): period against 2 pi / omega with
//                 omega^2 = g k tanh(k h) (KNOWN_FAIL, row 28) and, at 2 mm
//                 cells, the energy decay against the laminar boundary layer
//                 on floor and side walls, sqrt(nu omega / 2) (1/h + 2/b)
//   TH5 film      a 2 mm deep disc at 2 mm cells (and a half-cell disc in
//                 the viewer's tank) spreads into a film of 1-2 particles per
//                 cell that must come to rest (rms under 1 mm/s from 3 s);
//                 KNOWN_FAIL row 17; INFO rows: the same with gravity or
//                 1000 x viscosity from 2 s (the motion is driven by the
//                 pressure of the sub-cell film, not damped by viscosity)
//   TH6 spread    INFO: floor area of that disc against a real puddle
//                 (contact angle 90 deg: thickness 2 l_c sin 45 = 3.86 mm)
//   TH7 settle    a 4 mm layer poured at 2 mm cells is not moving longer than
//                 water: rms speed 7 s after the tap closed / rms 0.2 s after
//                 it closed, at most twice the bottom-friction decay
// --thin-break NAME injects one error the rows must catch:
//   iso_high          the drawn area uses threshold 0.5 (TH2 rows fail)
//   residual_all      TH3 reads the stored field over every open cell
//   rest_kick         the rest layers start with 1 cm/s along x (TH1 fails)
// ===========================================================================

std::string g_thinBreak;
bool thinBreak(const char* name) { return g_thinBreak == name; }

struct ThinTrace {
    std::vector<ThinSample> samples;
    std::unique_ptr<MACWater3D> sim;
    double volume0 = 0.0;
    int count0 = 0;
};

// Runs a case (seeded as --thin-explore seeds it), sampling every `every`
// seconds; switches c.set2 on at c.setAt.  Light samples (no field loops)
// when `light`.
ThinTrace thinTrace(ThinCase c, double every, bool light = false) {
    ThinTrace tr;
    tr.sim = thinSim(c);
    MACWater3D& sim = *tr.sim;
    const MACWater3D::Vec3 tk = sim.tankInterior();
    if (c.seed == "pour") {
        tr.volume0 = thinAddPour(sim, c);
    } else if (c.seed == "disc") {
        const float R = c.amplitude * tk.x;
        thinSeedColumns(sim, [&](float x, float z) {
            const float dxc = x - 0.5f * tk.x, dzc = z - 0.5f * tk.z;
            return (dxc * dxc + dzc * dzc <= R * R) ? c.depthCells : 0.0f;
        });
    } else if (c.seed == "wave") {
        const float cs = std::sqrt(std::fabs(sim.params.gravity) * c.depthCells * sim.dx);
        thinSeedColumns(sim, [&](float, float) { return c.depthCells; }, c.amplitude * cs);
    } else {
        thinSeedColumns(sim, [&](float, float) { return c.depthCells; }, 0.0f, thinBreak("rest_kick") ? 0.01f : 0.0f);
    }
    MACWater3D& s = *tr.sim;
    s.syncHostParticles();
    tr.count0 = countLiquid(s);
    if (c.seed != "pour") tr.volume0 = tr.count0 * s.particleVolume();
    double t = 0.0, next = 0.0;
    while (t < c.simTime - 1e-9) {
        if (c.setAt >= 0.0 && t >= c.setAt && !c.set2.empty()) {
            MACWater3D::Params p = s.params;
            thinApply(p, c.set2);
            s.setParams(p);
            c.setAt = -1.0;
        }
        t += unitsStep(s, c.dtCap, 0.9f);
        if (t + 1e-9 >= next) {
            if (light) {
                s.syncHostParticles();
                ThinSample q;
                q.t = t;
                const MACWater3D::Vec3 o = s.tankOrigin();
                const double cx = o.x + 0.5 * tk.x;
                double sx = 0.0, ss = 0.0;
                int n = 0;
                for (const MACWater3D::Particle& p : s.particles) {
                    if (p.phase == MACWater3D::kPhaseAir) continue;
                    sx += p.x - cx;
                    ss += (double)p.u * p.u + (double)p.v * p.v + (double)p.w * p.w;
                    ++n;
                }
                q.xMoment = n ? sx / n : 0.0;
                q.rms = n ? std::sqrt(ss / n) : 0.0;
                q.divPost = s.stats().postProjectionMaxDivergence;
                q.divAll = s.stats().maxDivergence;
                q.gridMax = s.stats().maxSpeed;
                tr.samples.push_back(q);
            } else {
                tr.samples.push_back(thinMeasure(s, t));
            }
            next += every;
        }
    }
    return tr;
}

double thinG(const MACWater3D& sim) { return std::fabs((double)sim.params.gravity); }

// TH1 / TH2: a flat layer at rest.
void thinRest(const Options& opt, const std::string& grid, float d) {
    ThinCase c;
    c.name = grid; c.depthCells = d; c.seed = "rest"; c.gpu = opt.backend != "cpu"; c.simTime = 2.0;
    ThinTrace tr = thinTrace(c, 1.0);
    MACWater3D& sim = *tr.sim;
    const double h = d * sim.dx, scale = std::sqrt(thinG(sim) * h);
    const ThinSample& last = tr.samples.back();
    const std::string tag = grid + "_" + fmt(d, 2) + "_" + backendTag(opt);
    const std::string where = " (" + grid + " tank, " + fmt(1000.0 * sim.dx, 3) + " mm cells, layer " + fmt(d, 2) + " cells = " + fmt(1000.0 * h, 3) + " mm)";
    addUnitRow("thin_rest_rms_" + tag, "rms particle speed after 2 s / sqrt(g h) of a flat layer seeded at rest" + where,
               last.rms / scale, 0.0, 1e-3, false, "1", "sqrt(g h) = " + fmt(scale, 4) + " m/s");
    sim.syncHostParticles();
    addUnitRow("thin_rest_count_" + tag, "liquid particles after 2 s - seeded" + where, (double)(countLiquid(sim) - tr.count0), 0.0, 0.0, false, "particles");
    // drawn area against wet area; nothing drawn where no particle is
    double wet = last.cover, drawn = last.drawn;
    if (thinBreak("iso_high")) {
        sim.syncHostVolume();
        int cols = 0, show = 0;
        const int bt = sim.params.borderThickness;
        for (int k = bt; k < sim.nz - bt; ++k)
            for (int i = bt; i < sim.nx - bt; ++i) {
                ++cols;
                bool any = false;
                for (int j = bt; j < sim.ny - bt; ++j) any = any || sim.water[(std::size_t)(i + sim.nx * (j + sim.ny * k))] >= 0.5f;
                show += any;
            }
        drawn = cols ? (double)show / cols : 0.0;
    }
    const bool subThird = d < 0.34f;
    addUnitRow("thin_rest_drawn_" + tag, "floor columns drawn (raster >= 0.12, the viewer's surface threshold) / columns holding liquid" + where,
               wet > 0.0 ? drawn / wet : 0.0, 1.0, 0.02, false, "1",
               "the raster is the particle splat with two {1,2,3,2,1} blurs: a uniform layer of fill a reads 0.35 a at the floor row",
               subThird ? "row 28: the display surface of the blurred particle splat cannot show a layer under ~1/3 cell (a level set from the particles can)" : "");
    addUnitRow("thin_rest_drawn_empty_" + tag, "floor columns drawn without any particle" + where, last.drawnEmpty, 0.0, 0.0, false, "1");
}

// TH3: the solver's residual during a pour (the viewer's case).
void thinResidual(const Options& opt, bool glass) {
    ThinCase c;
    c.name = "default"; c.depthCells = 1.0f; c.seed = "pour"; c.gpu = opt.backend != "cpu"; c.simTime = 4.0; c.dtCap = 0.02f;
    if (glass) { c.solid = "glass"; c.pourX = 0.12f; }
    ThinTrace tr = thinTrace(c, 0.25, true);
    double post = 0.0, stored = 0.0, ratio = 0.0;
    for (const ThinSample& q : tr.samples) {
        post = std::max(post, thinBreak("residual_all") ? q.divAll : q.divPost);
        stored = std::max(stored, q.divAll);
        if (q.gridMax > 0.0) ratio = std::max(ratio, q.divAll * tr.sim->dx / q.gridMax);
    }
    const std::string tag = (glass ? "glass_" : "") + backendTag(opt);
    addUnitRow("thin_pour_solver_residual_" + tag, std::string("largest max |div u - target| over the solved cells, sampled every 0.25 s of a 10 L pour (viewer's tank, 20 ms cap") +
               (glass ? ", beside the glass preset)" : ")"),
               post, 0.0, 4e-2, false, "1/s", "what the viewer now shows as \"max |div| after solve\"; the solve stops at 1e-3 1/s in its own norm; "
               "bound 2e-2 until the solids audit of 2026-11-19: the reseeding by one-cell transfers moves more particles per step, and this "
               "largest value over 16 samples went from 0.005-0.012 to 0.007-0.022 in 12 runs each (CPU, one run each: 0.0053 -> 0.0112)");
    addInfoRow("thin_pour_stored_divergence_" + tag, "largest |div| of the stored field over every open cell (the viewer's old \"max |div|\")",
               stored, 0.0, "1/s", "cells wetted during the step and air cells with extrapolated velocity; " + fmt(ratio, 3) + " x max face speed / dx at most");
}

// TH3g: a flat layer at rest around the viewer's glass preset (INFO).
void thinRestGlass(const Options& opt) {
    ThinCase c;
    c.name = "default"; c.depthCells = 1.0f; c.seed = "rest"; c.solid = "glass"; c.gpu = opt.backend != "cpu"; c.simTime = 5.0; c.dtCap = 0.02f;
    ThinTrace tr = thinTrace(c, 1.0);
    const ThinSample& last = tr.samples.back();
    const double scale = std::sqrt(thinG(*tr.sim) * tr.sim->dx);
    addInfoRow("thin_glass_rest_rms_" + backendTag(opt), "rms particle speed after 5 s / sqrt(g h) of a 1-cell layer seeded at rest around the glass preset (viewer's tank)",
               last.rms / scale, 0.0, "1", "without the glass 0 (thin_rest_rms_default_1.00); comes from the solid's cut cells (plan row 5): 0.031 before its "
               "2026-11-19 fix (cut cells above a free surface counted liquid), 0.0016 after");
    addInfoRow("thin_glass_drawn_empty_" + backendTag(opt), "floor columns drawn without any particle, same layer around the glass",
               last.drawnEmpty, 0.0, "1", "the ring at the glass base (plan row 5): 0.028 before its 2026-11-19 display fix, 0.0155 after; the rest "
               "is not separated from the wall's own cut columns, which the view clips at the solid");
}

// TH4: first standing wave.
void thinWave(const Options& opt, const std::string& grid, float d, double simTime, bool scoreDecay) {
    ThinCase c;
    c.name = grid; c.depthCells = d; c.seed = "wave"; c.amplitude = 0.05f; c.gpu = opt.backend != "cpu"; c.simTime = simTime;
    auto probe = thinSim(c);
    const double L = probe->tankInterior().x, b = probe->tankInterior().z, g = thinG(*probe);
    const double h = d * probe->dx, nu = probe->params.viscosity;
    probe.reset();
    const double k = kPi / L, omega = std::sqrt(g * k * std::tanh(k * h)), T = 2.0 * kPi / omega;
    ThinTrace tr = thinTrace(c, T / 80.0, true);
    // zero crossings of the centroid and the extremum between them
    std::vector<double> cross, amp, ampT;
    double best = 0.0, bestT = 0.0;
    for (std::size_t i = 1; i < tr.samples.size(); ++i) {
        const ThinSample &a = tr.samples[i - 1], &q = tr.samples[i];
        if (std::fabs(q.xMoment) > best) { best = std::fabs(q.xMoment); bestT = q.t; }
        if ((a.xMoment < 0.0) != (q.xMoment < 0.0) && a.xMoment != q.xMoment) {
            cross.push_back(a.t + (q.t - a.t) * a.xMoment / (a.xMoment - q.xMoment));
            if (best > 0.0) { amp.push_back(best); ampT.push_back(bestT); }
            best = 0.0;
        }
    }
    const std::string tag = grid + "_" + fmt(d, 2) + "_" + backendTag(opt);
    const std::string where = " (" + grid + " tank, layer " + fmt(d, 2) + " cells = " + fmt(1000.0 * d * tr.sim->dx, 3) + " mm, " + fmt(simTime, 3) + " s)";
    if (cross.size() < 3) {
        addUnitRow("thin_wave_period_" + tag, "first-mode period / theory: the centroid crossed the centre " + std::to_string(cross.size()) + " times" + where,
                   0.0, 1.0, 0.05, false, "1", "theory T = " + fmt(T, 4) + " s",
                   "row 17: a layer under half a cell has no pressure gradient (ghost-fluid fraction clamped), so no restoring force");
        return;
    }
    double sum = 0.0;
    for (std::size_t i = 1; i < cross.size(); ++i) sum += cross[i] - cross[i - 1];
    const double Tsim = 2.0 * sum / (double)(cross.size() - 1);
    addUnitRow("thin_wave_period_" + tag, "first-mode period / 2 pi / omega, omega^2 = g k tanh(k h)" + where, Tsim / T, 1.0, 0.05, false, "1",
               "theory " + fmt(T, 4) + " s; " + std::to_string(cross.size()) + " crossings",
               "row 28: the ghost-fluid surface from the particle splat moves 2/3 as far as the surface when it sits on a cell face (c^2 x 2/3)");
    if (amp.size() >= 3) {
        // energy decay rate from the log of the half-period amplitudes (least squares)
        double st = 0.0, sy = 0.0, stt = 0.0, sty = 0.0;
        const std::size_t n = amp.size() - 1;   // skip the first (seeded) quarter period
        for (std::size_t i = 1; i < amp.size(); ++i) { const double y = std::log(amp[i]); st += ampT[i]; sy += y; stt += ampT[i] * ampT[i]; sty += ampT[i] * y; }
        const double slope = (n * sty - st * sy) / std::max(1e-12, n * stt - st * st);
        const double rateSim = -2.0 * slope;
        const double omegaSim = 2.0 * kPi / Tsim;
        const double rateTheory = std::sqrt(nu * omegaSim / 2.0) * (1.0 / h + 2.0 / b);
        const double delta = std::sqrt(2.0 * nu / omegaSim);
        if (scoreDecay)
            addUnitRow("thin_wave_decay_" + tag, "energy decay rate / laminar boundary layer on floor and side walls, sqrt(nu omega/2)(1/h + 2/b)" + where,
                       rateSim / rateTheory, 1.0, 0.5, false, "1",
                       "theory " + fmt(rateTheory, 4) + " 1/s at the simulated omega, Stokes layer " + fmt(1000.0 * delta, 3) + " mm = " + fmt(delta / h, 3) + " h");
        else
            addInfoRow("thin_wave_decay_" + tag, "energy decay rate / laminar boundary layer on floor and side walls" + where,
                       rateSim / rateTheory, 1.0, "1",
                       "theory " + fmt(rateTheory, 4) + " 1/s; Stokes layer " + fmt(1000.0 * delta, 3) + " mm, under one cell: this decay is numerical (row 22 wall model)");
    }
}

// TH5 / TH6: a disc that spreads into a film.
void thinFilm(const Options& opt, const std::string& grid, float d, const std::string& variant) {
    ThinCase c;
    c.name = grid; c.depthCells = d; c.seed = "disc"; c.amplitude = 0.2f; c.gpu = opt.backend != "cpu"; c.simTime = 6.0;
    if (grid == "default") c.dtCap = 0.02f;
    if (variant == "gravity_off") { c.setAt = 2.0; c.set2["gravity"] = 0.0f; }
    if (variant == "viscous") { c.setAt = 2.0; c.set2["visc"] = 1e-3f; }
    ThinTrace tr = thinTrace(c, 0.5);
    double sum = 0.0;
    int n = 0;
    for (const ThinSample& q : tr.samples) if (q.t >= 3.0) { sum += q.rms * q.rms; ++n; }
    const double rms = n ? std::sqrt(sum / n) : 0.0;
    const ThinSample& last = tr.samples.back();
    MACWater3D& sim = *tr.sim;
    const MACWater3D::Vec3 tk = sim.tankInterior();
    const double h0 = d * sim.dx, R = c.amplitude * tk.x;
    const std::string tag = grid + "_" + fmt(d, 2) + "_" + backendTag(opt);
    const std::string where = " (disc " + fmt(1000.0 * R, 3) + " mm radius, " + fmt(1000.0 * h0, 3) + " mm deep, " + grid + " tank, " +
                              fmt(1000.0 * sim.dx, 3) + " mm cells)";
    if (variant == "base") {
        addUnitRow("thin_film_rms_" + tag, "rms particle speed from 3 to 6 s of a disc spread into a film" + where, rms, 0.0, 1e-3, false, "m/s",
                   "film of " + fmt(last.meanCount, 3) + " particles per wet floor cell on " + fmt(100.0 * last.cover, 3) + " % of the floor, " +
                   std::to_string(last.holes) + " dry holes; real water: a puddle at rest within ~1 s",
                   "row 17: the pressure of a film under one cell is set by particle counts (noise) and pushes every rim and hole at ~g; viscosity cannot stop it");
        const double lc = std::sqrt(0.0728 / (998.0 * thinG(sim)));
        const double hp = 2.0 * lc * std::sin(kPi / 4.0);
        const double puddle = kPi * R * R * h0 / hp / (tk.x * tk.z);
        addInfoRow("thin_film_area_" + tag, "wet floor fraction at 6 s / a real puddle's (contact angle 90 deg, thickness 2 l_c sin 45 = " + fmt(1000.0 * hp, 3) + " mm)" + where,
                   last.cover / puddle, 1.0, "1", "rows 8 + 14: without surface tension and contact angle the water spreads until 1-2 particles per cell");
    } else {
        addInfoRow("thin_film_rms_" + variant + "_" + tag, std::string("rms particle speed from 3 to 6 s, ") +
                   (variant == "gravity_off" ? "gravity switched off at 2 s" : "viscosity 1e-3 m^2/s (1000 x water) from 2 s") + where,
                   rms, 0.0, "m/s", variant == "gravity_off" ? "the film's motion is driven by its own gravity pressure" : "viscosity does not stop it");
    }
}

// TH7: a physical layer (4 mm at 2 mm cells) poured and left.
void thinSettle(const Options& opt) {
    ThinCase c;
    c.name = "2mm"; c.depthCells = 2.0f; c.seed = "pour"; c.gpu = opt.backend != "cpu"; c.simTime = 9.0;
    ThinTrace tr = thinTrace(c, 0.1, true);
    MACWater3D& sim = *tr.sim;
    const double stop = sim.emitterSpec(0).stopTime;
    double v0 = 0.0, v1 = 0.0;
    for (const ThinSample& q : tr.samples) {
        if (v0 == 0.0 && q.t >= stop + 0.2) v0 = q.rms;
        if (q.t >= stop + 7.0 && v1 == 0.0) v1 = q.rms;
    }
    const double h = 2.0 * sim.dx, g = thinG(sim), nu = sim.params.viscosity, L = sim.tankInterior().x, b = sim.tankInterior().z;
    const double omega = std::sqrt(g * (kPi / L) * std::tanh(kPi / L * h));
    const double rateE = std::sqrt(nu * omega / 2.0) * (1.0 / h + 2.0 / b);   // energy; speed decays at half of it
    const double physical = std::exp(-0.5 * rateE * 6.8);
    addUnitRow("thin_settle_" + backendTag(opt), "rms speed 7 s after the tap closed / 0.2 s after (4 mm layer, 10 cm tank, 2 mm cells), at most twice water's",
               v0 > 0.0 ? v1 / v0 : kNaN, physical, physical, false, "1",
               "water: speed decays at half the boundary-layer energy rate " + fmt(rateE, 4) + " 1/s; measured " + fmt(v0, 4) + " -> " + fmt(v1, 4) + " m/s");
}

int runThinTest(const Options& opt) {
    std::cout << "Water3DBenchmark thin-layer test (2026-11-19): water on the tank floor in small amounts against physics.\n"
              << "backend=" << backendTag(opt) << (g_thinBreak.empty() ? "" : " BREAK=" + g_thinBreak)
              << " only=" << (opt.only.empty() ? "all" : opt.only) << "\n";
    auto want = [&](const char* name) { return opt.only.empty() || std::string(name).find(opt.only) != std::string::npos; };
    const bool cpu = opt.backend == "cpu";
    const auto started = std::chrono::high_resolution_clock::now();
    if (want("rest")) {
        for (float d : cpu ? std::vector<float>{0.25f, 1.0f, 4.0f} : std::vector<float>{0.25f, 0.5f, 1.0f, 2.0f, 4.0f}) thinRest(opt, "default", d);
        for (float d : {0.25f, 1.0f, 4.0f}) thinRest(opt, "2mm", d);
    }
    if (want("residual")) { thinResidual(opt, false); thinResidual(opt, true); }
    if (want("glass")) thinRestGlass(opt);
    if (want("wave")) {
        thinWave(opt, "default", 0.5f, 12.0, false);
        thinWave(opt, "default", 1.0f, 12.0, false);
        if (!cpu) thinWave(opt, "default", 2.0f, 12.0, false);
        thinWave(opt, "2mm", 2.0f, 6.0, true);
    }
    if (want("film")) {
        thinFilm(opt, "2mm", 1.0f, "base");
        thinFilm(opt, "2mm", 1.0f, "gravity_off");
        if (!cpu) {
            thinFilm(opt, "2mm", 1.0f, "viscous");
            thinFilm(opt, "default", 0.5f, "base");
        }
    }
    if (want("settle")) thinSettle(opt);
    int failed = 0, info = 0, known = 0;
    std::cout << "\nthin test table: id | measured | expected | unit | error | tolerance | result\n";
    for (const UnitRow& r : g_unitRows) {
        if (r.info) ++info;
        else if (!r.pass()) ++(r.knownFail.empty() ? failed : known);
        std::cout << "  " << std::left << std::setw(46) << r.id << std::right << " " << std::setw(13) << fmt(r.measured, 6)
                  << " " << std::setw(13) << fmt(r.expected, 6) << " " << std::setw(9) << r.unit << " "
                  << std::setw(10) << (fmt(r.error(), 3) + (r.relative ? "%" : "")) << " "
                  << std::setw(10) << (r.info ? std::string("-") : (fmt(r.tolerance, 3) + (r.relative ? "%" : ""))) << "  "
                  << (r.info ? "INFO" : (r.pass() ? "PASS" : (r.knownFail.empty() ? "FAIL" : "KNOWN_FAIL"))) << "\n";
    }
    const double wall = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - started).count();
    std::cout << "thin_test rows=" << g_unitRows.size() << " scored=" << (g_unitRows.size() - (std::size_t)info)
              << " failed=" << failed << " known_failures=" << known << " info=" << info << " wall_s=" << fmt(wall, 1) << "\n";
    return failed == 0 ? 0 : 1;
}
