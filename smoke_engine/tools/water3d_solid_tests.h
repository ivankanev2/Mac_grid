// Solid tests (--solid-test, plan row 5 "solids from meshes or SDFs: glass,
// pipe, obstacles", 2026-11-18).  Included by water3d_benchmark.cpp after the
// emitter tests (it uses their rows, solvers and helpers).  Every expected
// value comes from geometry or physics, not from the code:
//   S1 sdf      the node SDF the particles see against the exact distance of
//               a sphere and a tilted cylinder (trilinear bound h^2 / (4 R) on
//               the curved surface, convergence order 2), and a meshed sphere
//               and cylinder (OBJ written by the exporter, read back) against
//               the formula within one cell of the surface (facet sag +
//               interpolation bound)
//   S2 frac     solid volume from the cell fractions against the shape's
//               volume (sphere, tilted box, glass), the open area of a pipe's
//               cross-section against W H - pi (Ro^2 - Ri^2), the fluid
//               volume inside a glass against pi Ri^2 h
//   S3 rest     water at rest in a cylindrical glass (and two-phase): speeds
//               at noise level (1 % of sqrt(g H)), nothing outside the glass,
//               the column height constant
//   S4 fill     a glass filled by a nozzle inside it: every delivered
//               particle ends inside, none outside the 2-cell wall
//   S5 pipe     a nozzle in a pipe closed behind it: the grid flux through
//               the pipe's cross-section downstream equals Q (walls tight)
//   S6 tilt     water at rest around a submerged tilted box: no currents
//   S7 film     a film released on a frictionless 30 degree incline: its
//               centroid accelerates at g sin(30) (free slip, inviscid);
//               at three box sizes (Froude similarity)
//   S8 export   the OBJ of a glass as simulated: enclosed volume = the
//               simulated shape's volume
//   S9 nozzle   the nozzle's grid inflow (face velocity x open face area)
//               against Q (row 4 open defect: 1.19 / 1.55 with whole faces)
//   S10 sealed  a closed glass, half full, shaken: no liquid particle gets
//               through a 2-cell wall, at 0.9 and at 2 cells per step
// --solid-break NAME injects one deliberate error:
//   unit_fractions  cut faces weigh 1 (a staircase of whole faces)
//   no_push         particles are not pushed out of the solid
//   no_constraint   closed faces held at zero (sticky wall)
//   whole_cells     density estimates treat cut cells as whole cells
//   thin_wall       the glass and pipe walls are not thickened (1 cell)
//   no_path         particles pushed out along the gradient only, not back
//                   along their path (the push before 2026-11-19)
//   wrong_volume    the sphere's expected volume uses the diameter (read-out)
// S11-S16 (2026-11-19, tools/water3d_solid_audit.h) run the viewer's own tank,
// presets, nozzle and brush with every particle followed by an id: wall
// crossings at 0.5-4 cells per step, the brush behind a wall, the particle
// count of an overflowing glass, two bodies of water that do not touch, rest
// in the glass after a pour, the pipe / box / sphere under the nozzle; their
// breaks: no_path, brush_through, lose_particle, no_extend.
// ===========================================================================

#include "Sim/Water3D/water3d_common.h"
#include "Sim/Water3D/water3d_sdf.h"

std::string g_solidBreak;
bool solidBreak(const char* name) { return g_solidBreak == name; }

std::unique_ptr<MACWater3D> solidSim(const Options& opt, float W, float H, float D, float cell, bool gpu, bool openTop,
                                     const std::function<void(MACWater3D::Params&)>& tweak = nullptr) {
    const MACWater3D::TankGrid g = MACWater3D::gridForTank(W, H, D, cell, 2, openTop);
    auto sim = unitsSim(g.nx, g.ny, g.nz, g.dx, gpu, 0.002f, [&](MACWater3D::Params& p) {
        p.openTop = openTop;
        if (opt.pocketVolume >= 0) p.twoPhasePocketVolume = (opt.pocketVolume != 0);
        if (tweak) tweak(p);
    });
    sim->solidTest.unitFractions = solidBreak("unit_fractions");
    sim->solidTest.noPush = solidBreak("no_push");
    sim->solidTest.noConstraint = solidBreak("no_constraint");
    sim->solidTest.wholeCells = solidBreak("whole_cells");
    return sim;
}

// Particles on the seeding lattice whose own position (tank metres) satisfies
// inside() and lies outside every solid.
template <typename Inside>
void solidSeed(MACWater3D& sim, Inside inside, const MACWater3D::Vec3& vel = MACWater3D::Vec3{}) {
    sim.refreshSolids();
    const int ppc = std::max(1, sim.params.particlesPerCell);
    const int n1 = (int)std::ceil(std::cbrt((float)ppc));
    const MACWater3D::Vec3 o = sim.tankOrigin();
    std::vector<MACWater3D::Vec3> pos, v;
    for (int k = 0; k < sim.nz; ++k)
        for (int j = 0; j < sim.ny; ++j)
            for (int i = 0; i < sim.nx; ++i) {
                const std::size_t id = (std::size_t)(i + sim.nx * (j + sim.ny * k));
                if (sim.solid[id]) continue;
                for (int c = 0; c < n1; ++c)
                    for (int b = 0; b < n1; ++b)
                        for (int a = 0; a < n1; ++a) {
                            const MACWater3D::Vec3 g{(i + (a + 0.5f) / n1) * sim.dx, (j + (b + 0.5f) / n1) * sim.dx, (k + (c + 0.5f) / n1) * sim.dx};
                            const MACWater3D::Vec3 t{g.x - o.x, g.y - o.y, g.z - o.z};
                            if (!inside(t.x, t.y, t.z)) continue;
                            if (sim.solidDistance(t) <= 0.0f) continue;
                            pos.push_back(g);
                            v.push_back(vel);
                        }
            }
    unitsSeed(sim, pos, v);
}

// Liquid particles in tank metres.
std::vector<MACWater3D::Particle> tankLiquid(MACWater3D& sim) {
    sim.syncHostParticles();
    const MACWater3D::Vec3 o = sim.tankOrigin();
    std::vector<MACWater3D::Particle> out;
    for (const MACWater3D::Particle& p : sim.particles) {
        if (p.phase == MACWater3D::kPhaseAir) continue;
        MACWater3D::Particle q = p;
        q.x -= o.x; q.y -= o.y; q.z -= o.z;
        out.push_back(q);
    }
    return out;
}

double rmsSpeed(const std::vector<MACWater3D::Particle>& ps) {
    double s = 0.0;
    for (const auto& p : ps) s += (double)p.u * p.u + (double)p.v * p.v + (double)p.w * p.w;
    return ps.empty() ? 0.0 : std::sqrt(s / ps.size());
}

std::string backendTag(const Options& opt) { return opt.backend == "cpu" ? "cpu" : "gpu"; }

// --- S1. SDF accuracy -----------------------------------------------------------
void solidSdfAccuracy(const Options& opt) {
    const float L = 0.1f;
    // exact distances
    const double R = 0.025, cx = 0.05, cy = 0.05, cz = 0.05;
    auto sphere = [&](double x, double y, double z) { return std::sqrt((x - cx) * (x - cx) + (y - cy) * (y - cy) + (z - cz) * (z - cz)) - R; };
    // cylinder along a tilted axis through the centre, radius Rc, half length Hc
    const double ax = 0.3, ay = 1.0, az = 0.2, an = std::sqrt(ax * ax + ay * ay + az * az);
    const double Rc = 0.018, Hc = 0.03;
    auto cylinder = [&](double x, double y, double z) {
        const double dx0 = x - cx, dy0 = y - cy, dz0 = z - cz;
        const double h = (dx0 * ax + dy0 * ay + dz0 * az) / an;
        const double r = std::sqrt(std::max(0.0, dx0 * dx0 + dy0 * dy0 + dz0 * dz0 - h * h));
        const double qr = r - Rc, qh = std::fabs(h) - Hc;
        return std::sqrt(std::max(qr, 0.0) * std::max(qr, 0.0) + std::max(qh, 0.0) * std::max(qh, 0.0)) + std::min(std::max(qr, qh), 0.0);
    };
    double errPrev = 0.0;
    for (int n : {32, 64, 128}) {
        const float cell = L / n;
        for (int shape = 0; shape < 2; ++shape) {
            auto sim = solidSim(opt, L, L, L, cell, false, false);
            MACWater3D::SolidSpec s;
            s.center = {(float)cx, (float)cy, (float)cz};
            if (shape == 0) { s.shape = MACWater3D::SolidShape::Sphere; s.radius = (float)R; }
            else { s.shape = MACWater3D::SolidShape::Cylinder; s.radius = (float)Rc; s.length = (float)(2 * Hc); s.axis = {(float)ax, (float)ay, (float)az}; }
            sim->addSolid(s);
            sim->refreshSolids();
            // points within 2 cells of the curved surface (cylinder: the side, away from the rims)
            uint32_t seed = 12345u + n;
            double maxErr = 0.0;
            int count = 0;
            for (int q = 0; q < 400000 && count < 20000; ++q) {
                const double x = 0.01 + 0.08 * water3d_internal::rand01(seed);
                const double y = 0.01 + 0.08 * water3d_internal::rand01(seed);
                const double z = 0.01 + 0.08 * water3d_internal::rand01(seed);
                const double ex = shape == 0 ? sphere(x, y, z) : cylinder(x, y, z);
                if (std::fabs(ex) > 2.0 * cell) continue;
                if (shape == 1) {
                    const double h = ((x - cx) * ax + (y - cy) * ay + (z - cz) * az) / an;
                    if (std::fabs(h) > Hc - 3.0 * cell) continue;
                }
                ++count;
                const double got = sim->solidNodeDistance({(float)x, (float)y, (float)z});
                maxErr = std::max(maxErr, std::fabs(got - ex));
            }
            // trilinear interpolation of a function with Hessian eigenvalues
            // <= 1 / r: error <= h^2 / 8 x (sum of |f_ii|) <= h^2 / (4 r) at r
            // >= R - 2 h (the sphere's inner points have the largest curvature)
            const double rMin = (shape == 0 ? R : Rc) - 2.0 * cell;
            const double bound = (double)cell * cell / (4.0 * rMin) + 2e-7;   // + float rounding of metres
            addUnitRow("S1_sdf_" + std::string(shape == 0 ? "sphere" : "tilted_cylinder") + "_n" + std::to_string(n),
                       "max |node SDF - exact distance| within 2 cells of the surface", maxErr, 0.0, bound, false, "m",
                       "bound h^2/(4 r), " + std::to_string(count) + " points");
            if (shape == 0) {
                if (n > 32) addInfoRow("S1_sdf_sphere_order_n" + std::to_string(n), "error ratio to the coarser grid (4 = second order)", errPrev / std::max(1e-15, maxErr), 4.0, "-");
                errPrev = maxErr;
            }
        }
    }
    // meshed sphere and cylinder: tessellated, written as OBJ, read back as meshes
    for (int shape = 0; shape < 2; ++shape) {
        const int n = 64;
        const float cell = L / n;
        auto ref = solidSim(opt, L, L, L, cell, false, false);
        MACWater3D::SolidSpec s;
        s.center = {0.0f, 0.0f, 0.0f};
        if (shape == 0) { s.shape = MACWater3D::SolidShape::Sphere; s.radius = (float)R; }
        else { s.shape = MACWater3D::SolidShape::Cylinder; s.radius = (float)Rc; s.length = (float)(2 * Hc); }
        ref->addSolid(s);
        ref->refreshSolids();
        const int segments = 256;
        const std::string path = "/tmp/water3d_solid_test_mesh_" + std::to_string(shape) + ".obj";
        ref->exportSolidObj(0, path, segments);
        auto sim = solidSim(opt, L, L, L, cell, false, false);
        MACWater3D::SolidSpec m;
        m.shape = MACWater3D::SolidShape::Mesh;
        m.meshPath = path;
        m.center = {(float)cx, (float)cy, (float)cz};
        if (shape == 1) m.axis = {(float)ax, (float)ay, (float)az};
        sim->addSolid(m);
        sim->refreshSolids();
        const MACWater3D::SolidReport rep = sim->solidReport(0);
        std::remove(path.c_str());
        uint32_t seed = 777u + shape;
        double maxErr = 0.0;
        int count = 0;
        for (int q = 0; q < 400000 && count < 20000; ++q) {
            const double x = 0.01 + 0.08 * water3d_internal::rand01(seed);
            const double y = 0.01 + 0.08 * water3d_internal::rand01(seed);
            const double z = 0.01 + 0.08 * water3d_internal::rand01(seed);
            const double ex = shape == 0 ? sphere(x, y, z) : cylinder(x, y, z);
            if (std::fabs(ex) > cell) continue;
            if (shape == 1) {
                const double h = ((x - cx) * ax + (y - cy) * ay + (z - cz) * az) / an;
                if (std::fabs(h) > Hc - 3.0 * cell) continue;
            }
            ++count;
            maxErr = std::max(maxErr, std::fabs((double)sim->solidDistance({(float)x, (float)y, (float)z}) - ex));
        }
        // facets: chord sag R (1 - cos(pi / (segments / 2))) at most; the mesh
        // grid (dx / 2) adds its trilinear bound; the SDF there is exact (band)
        const double r0 = (shape == 0 ? R : Rc) - cell;
        const double sag = (shape == 0 ? R : Rc) * (1.0 - std::cos(2.0 * kPi / segments));
        const double hm = 0.5 * cell;
        const double bound = sag + hm * hm / (4.0 * r0) + 2e-7;
        addUnitRow(std::string("S1_mesh_") + (shape == 0 ? "sphere" : "tilted_cylinder"),
                   "max |mesh SDF - exact distance| within 1 cell of the surface (OBJ " + std::to_string(segments) + " segments)",
                   maxErr, 0.0, bound, false, "m", "bound sag + (dx/2)^2/(4 r); triangles " + std::to_string(rep.meshTriangles) +
                   ", open rows " + std::to_string(rep.meshOddRows) + ", status " + MACWater3D::solidStatusName(rep.status));
    }
}

// --- S2. fractions ---------------------------------------------------------------
void solidFractions(const Options& opt) {
    const float L = 0.1f, cell = 0.002f;
    {   // sphere
        auto sim = solidSim(opt, L, L, L, cell, false, false);
        MACWater3D::SolidSpec s;
        s.shape = MACWater3D::SolidShape::Sphere;
        s.center = {0.051f, 0.047f, 0.0503f};
        s.radius = 0.02f;
        sim->addSolid(s);
        sim->refreshSolids();
        const double R = s.radius;
        const double expected = 4.0 / 3.0 * kPi * (solidBreak("wrong_volume") ? 2 * R : R) * (solidBreak("wrong_volume") ? 2 * R : R) * (solidBreak("wrong_volume") ? 2 * R : R);
        addUnitRow("S2_volume_sphere", "solid volume from the cell fractions, sphere R = 10 cells", sim->solidGridReport().solidVolume, expected, 0.3, true, "m^3");
    }
    {   // tilted box, 30 degrees about z
        auto sim = solidSim(opt, L, L, L, cell, false, false);
        MACWater3D::SolidSpec s;
        s.shape = MACWater3D::SolidShape::Box;
        s.center = {0.05f, 0.05f, 0.05f};
        s.axis = {-0.5f, 0.8660254f, 0.0f};
        s.widthAxis = {0.8660254f, 0.5f, 0.0f};
        s.halfExtents = {0.03f, 0.005f, 0.025f};
        sim->addSolid(s);
        sim->refreshSolids();
        addUnitRow("S2_volume_tilted_box", "solid volume from the cell fractions, box tilted 30 degrees", sim->solidGridReport().solidVolume,
                   8.0 * 0.03 * 0.005 * 0.025, 0.3, true, "m^3");
    }
    {   // glass (thin wall thickened to 2 cells) and the water space inside it
        auto sim = solidSim(opt, L, L, L, cell, false, false);
        MACWater3D::SolidSpec s;
        s.shape = MACWater3D::SolidShape::Glass;
        s.center = {0.05f, 0.0f, 0.05f};
        s.radius = 0.0303f;
        s.wall = 0.0015f;
        s.base = 0.0031f;
        s.length = 0.07f;
        s.thicken = !solidBreak("thin_wall");
        sim->addSolid(s);
        sim->refreshSolids();
        const MACWater3D::SolidReport r = sim->solidReport(0);
        addUnitRow("S2_volume_glass", "solid volume from the cell fractions, glass (wall " + fmt(r.simWall * 1000, 3) + " mm as simulated)",
                   sim->solidGridReport().solidVolume, r.volume, 0.5, true, "m^3");
        // fluid volume inside: cells with centre within Ri + 0.5 dx, between the
        // cell layer holding the inner floor and a cell boundary below the rim
        const MACWater3D::Vec3 o = sim->tankOrigin();
        const double floorY = r.simBase - (r.simBase - s.base);   // the inner floor is kept where it was: s.base above the requested bottom
        const double yFloor = s.base;   // inner floor (tank metres)
        (void)floorY;
        const int jLo = (int)std::floor((yFloor + o.y) / cell);
        const int jHi = (int)std::floor((0.06 + o.y) / cell);   // cell boundary at jHi * cell, below the rim
        const double yTop = jHi * cell - o.y;
        double open = 0.0;
        const auto& frac = sim->cellOpenFractions();
        for (int k = 0; k < sim->nz; ++k)
            for (int j = jLo; j < jHi; ++j)
                for (int i = 0; i < sim->nx; ++i) {
                    const double x = (i + 0.5) * cell - o.x - s.center.x, z = (k + 0.5) * cell - o.z - s.center.z;
                    if (std::sqrt(x * x + z * z) > s.radius + 0.5 * cell) continue;
                    open += frac[(std::size_t)(i + sim->nx * (j + sim->ny * k))] * (double)cell * cell * cell;
                }
        addUnitRow("S2_volume_inside_glass", "open volume inside the glass between the inner floor and y = " + fmt(yTop, 4) + " m",
                   open, kPi * s.radius * s.radius * (yTop - yFloor), 0.3, true, "m^3");
    }
    {   // pipe along x: open area of the u faces in a cross-section
        auto sim = solidSim(opt, 0.12f, 0.08f, 0.08f, cell, false, false);
        MACWater3D::SolidSpec s;
        s.shape = MACWater3D::SolidShape::Pipe;
        s.center = {0.06f, 0.0403f, 0.0398f};
        s.axis = {1.0f, 0.0f, 0.0f};
        s.radius = 0.0101f;
        s.wall = 0.0043f;
        s.length = 0.1f;
        sim->addSolid(s);
        sim->refreshSolids();
        const int bt = sim->effectiveBorderThickness();
        const int i = sim->nx / 2;
        double area = 0.0;
        const auto& fu = sim->faceOpenU();
        for (int k = bt; k < sim->nz - bt; ++k)
            for (int j = bt; j < sim->ny - bt; ++j)
                area += water3d_internal::faceOpenCoeff(fu[(std::size_t)(i + (sim->nx + 1) * (j + sim->ny * k))]) * (double)cell * cell;
        const MACWater3D::Vec3 in = sim->tankInterior();
        const double ro = s.radius + s.wall;
        addUnitRow("S2_open_area_pipe_section", "open area of the faces in a cross-section of the tank with a pipe (Ri 5 cells)",
                   area, (double)in.y * in.z - kPi * (ro * ro - (double)s.radius * s.radius), 0.2, true, "m^2");
    }
}

// --- S3. water at rest in a glass -------------------------------------------------
// The glass: inner radius 20 mm, wall 1 mm (thickened to 2 cells), base 2 mm,
// height 60 mm, standing on the tank floor; water 40 mm deep inside.
struct GlassSetup {
    MACWater3D::SolidSpec spec;
    double ri = 0.0, ro = 0.0, floorY = 0.0, rimY = 0.0;
};

// staircase: the same glass as voxel solids (cells whose centre lies in it),
// the way solids were set before row 5, for comparison rows.
GlassSetup addGlass(MACWater3D& sim, float cx, float cz, float wallM, bool staircase = false) {
    GlassSetup g;
    g.spec.shape = MACWater3D::SolidShape::Glass;
    g.spec.center = {cx, 0.0f, cz};
    g.spec.radius = 0.02f;
    g.spec.wall = wallM;
    g.spec.base = 0.002f;
    g.spec.length = 0.06f;
    g.spec.thicken = !solidBreak("thin_wall");
    sim.addSolid(g.spec);
    sim.refreshSolids();
    const MACWater3D::SolidReport r = sim.solidReport(0);
    if (staircase) {
        std::vector<uint8_t> mask((std::size_t)sim.nx * sim.ny * sim.nz, 0);
        const MACWater3D::Vec3 o = sim.tankOrigin();
        for (int k = 0; k < sim.nz; ++k)
            for (int j = 0; j < sim.ny; ++j)
                for (int i = 0; i < sim.nx; ++i) {
                    const MACWater3D::Vec3 t{(i + 0.5f) * sim.dx - o.x, (j + 0.5f) * sim.dx - o.y, (k + 0.5f) * sim.dx - o.z};
                    if (sim.solidDistance(t) < 0.0f) mask[(std::size_t)(i + sim.nx * (j + sim.ny * k))] = 1;
                }
        sim.clearSolids();
        sim.refreshSolids();
        sim.setVoxelSolids(mask);
    }
    g.ri = g.spec.radius;
    g.ro = g.spec.radius + r.simWall;
    g.floorY = g.spec.base;     // the inner floor is kept
    g.rimY = g.spec.length;     // so is the rim
    return g;
}

void solidRestGlass(const Options& opt, bool twoPhase, bool staircase = false) {
    const bool gpu = opt.backend != "cpu";
    const float cell = 0.002f;
    auto sim = solidSim(opt, 0.07f, 0.08f, 0.07f, cell, gpu, false);
    if (twoPhase) { MACWater3D::Params p = sim->params; p.twoPhase = true; sim->setParams(p); }
    const GlassSetup g = addGlass(*sim, 0.035f, 0.035f, solidBreak("thin_wall") ? 0.002f : 0.001f, staircase);
    const double H0 = 0.04;
    solidSeed(*sim, [&](float x, float y, float z) {
        const double r = std::hypot(x - 0.035, z - 0.035);
        return r < g.ri && y > g.floorY && y < g.floorY + H0;
    });
    auto columnHeight = [&](const std::vector<MACWater3D::Particle>& ps) {
        double my = 0.0;
        for (const auto& p : ps) my += p.y;
        return ps.empty() ? 0.0 : 2.0 * (my / ps.size() - g.floorY);
    };
    auto outside = [&](const std::vector<MACWater3D::Particle>& ps) {
        int n = 0;
        for (const auto& p : ps) {
            const double r = std::hypot(p.x - 0.035, p.z - 0.035);
            if (r > g.ri + (staircase ? 1.0 : 0.25) * cell || p.y < g.floorY - (staircase ? 1.0 : 0.25) * cell) ++n;
        }
        return n;
    };
    const auto start = tankLiquid(*sim);
    const double h0 = columnHeight(start);
    const int n0 = (int)start.size();
    double t = 0.0, rmsLate = 0.0;
    int lateSamples = 0;
    double stepMs = 0.0;
    int steps = 0;
    const double T = 1.0;
    while (t < T) {
        t += unitsStep(*sim, 0.01f, 0.9f);
        stepMs += sim->stats().lastStepMs;
        ++steps;
        if (t > 0.75 * T) { rmsLate += rmsSpeed(tankLiquid(*sim)); ++lateSamples; }
    }
    const auto end = tankLiquid(*sim);
    const std::string tag = std::string(twoPhase ? "two_phase_" : "") + backendTag(opt);
    const double scale = 0.01 * std::sqrt(9.8 * H0);
    if (staircase) {
        addInfoRow("S3_rest_glass_rms_speed_staircase_" + tag, "the same with the glass as voxel solids (before row 5)", lateSamples ? rmsLate / lateSamples : kNaN, 0.0, "m/s");
        addInfoRow("S3_rest_glass_height_staircase_" + tag, "column height end against start, voxel glass", columnHeight(end), h0, "m");
        addInfoRow("S3_rest_glass_step_ms_staircase_" + tag, "mean step time, voxel glass", steps ? stepMs / steps : kNaN, kNaN, "ms");
        return;
    }
    addUnitRow("S3_rest_glass_rms_speed_" + tag, "rms particle speed over the last quarter of 1 s at rest in a glass",
               lateSamples ? rmsLate / lateSamples : kNaN, 0.0, scale, false, "m/s", "tolerance 1 % of sqrt(g H)");
    addUnitRow("S3_rest_glass_outside_" + tag, "liquid particles outside the glass interior after 1 s", (double)outside(end), 0.0, 0.0, false, "particles",
               std::to_string(n0) + " particles");
    // The column's height follows from its mass: particles x particle volume over pi Ri^2.  (Until 2026-11-19 the
    // expected value was the height at the start.  The lattice seeding puts 0.59 % more particles into the glass than
    // 8 per cell of its volume; since the density control also acts next to SDF solids the liquid takes the volume
    // of its mass within 0.3 s, and the old solver drifted there in about 3 s: 17.50 -> 17.65 cells in 6 s at 2 mm.)
    const double hMass = (double)n0 * sim->particleVolume() / (kPi * g.ri * g.ri);
    addUnitRow("S3_rest_glass_height_" + tag, "column height from the particles' mean height after 1 s against particles x particle volume / (pi Ri^2)",
               columnHeight(end), hMass, 0.5, true, "m", "at the start " + fmt(h0, 6) + " m (the seeding lattice)");
    addInfoRow("S3_rest_glass_step_ms_" + tag, "mean step time", steps ? stepMs / steps : kNaN, kNaN, "ms", std::to_string(steps) + " steps");
}

// --- S4. a glass filled by a nozzle inside it ---------------------------------------
void solidFillGlass(const Options& opt) {
    const bool gpu = opt.backend != "cpu";
    const float cell = 0.002f;
    auto sim = solidSim(opt, 0.07f, 0.08f, 0.07f, cell, gpu, true);
    const GlassSetup g = addGlass(*sim, 0.035f, 0.035f, solidBreak("thin_wall") ? 0.002f : 0.001f);
    MACWater3D::EmitterSpec e;
    e.center = {0.035f, 0.032f, 0.035f};
    e.direction = {0.0f, -1.0f, 0.0f};
    e.diameter = 0.008f;
    e.flowRate = 1.0e-5f;   // 0.01 L/s, 0.2 m/s
    e.stopTime = 0.6f;
    sim->addEmitter(e);
    double t = 0.0;
    while (t < 1.0) t += unitsStep(*sim, 0.01f, 0.9f);
    const auto ps = tankLiquid(*sim);
    int outside = 0, inside = 0;
    for (const auto& p : ps) {
        const double r = std::hypot(p.x - 0.035, p.z - 0.035);
        if (r > g.ro - 0.25 * cell) ++outside;
        else if (r < g.ri + 0.25 * cell && p.y > g.floorY - 0.25 * cell) ++inside;
    }
    const MACWater3D::EmitterReport rep = sim->emitterReport(0);
    const double pv = sim->particleVolume();
    const std::string tag = backendTag(opt);
    addUnitRow("S4_fill_glass_outside_" + tag, "liquid particles outside the glass's outer wall after filling (nozzle inside, 0.6 s)", (double)outside, 0.0, 0.0, false, "particles");
    addUnitRow("S4_fill_glass_held_" + tag, "liquid inside the glass against the delivered volume", inside * pv, rep.delivered, 0.05, true, "m^3",
               "delivered " + fmt(rep.delivered * 1e3, 6) + " L");
}

// --- S10. a sealed glass shaken: nothing goes through a wall -------------------------
// The glass of S3 closed by a lid (a box over the rim), half full, the water
// thrown at 1.2 m/s against the wall (obliquely, so it also runs into the
// floor, the lid and the corners).  With no way over a rim, every liquid
// particle must stay in the interior: a particle outside went through a
// 2-cell wall.  At the step rule's 0.9 cells per step and at 2 cells per step
// (larger steps are planned, row 24).  Found 2026-11-19: pushed along the
// gradient only, a particle that went past the middle of a wall in one step
// came out on the far side.
void solidSealedGlass(const Options& opt, float cfl) {
    const bool gpu = opt.backend != "cpu";
    const float cell = 0.002f;
    auto sim = solidSim(opt, 0.07f, 0.08f, 0.07f, cell, gpu, false);
    sim->solidTest.noPath = solidBreak("no_path");
    const float cx = 0.035f, cz = 0.035f;
    const GlassSetup g = addGlass(*sim, cx, cz, 0.001f);
    MACWater3D::SolidSpec lid;
    lid.name = "lid";
    lid.shape = MACWater3D::SolidShape::Box;
    const float lidBottom = (float)g.rimY - 2.0f * cell;   // overlaps the rim by 2 cells
    lid.center = {cx, lidBottom + 1.5f * cell, cz};
    lid.halfExtents = {(float)g.ro + 2.0f * cell, 1.5f * cell, (float)g.ro + 2.0f * cell};
    sim->addSolid(lid);
    sim->refreshSolids();
    solidSeed(*sim, [&](float x, float y, float z) {
        const double r = std::hypot(x - cx, z - cz);
        return r < g.ri && y > g.floorY && y < g.floorY + 0.5 * (lidBottom - g.floorY);
    }, MACWater3D::Vec3{1.0f, 0.3f, 0.6f});
    auto leaked = [&](const std::vector<MACWater3D::Particle>& ps) {
        int n = 0;
        for (const auto& p : ps) {
            const double r = std::hypot(p.x - cx, p.z - cz);
            if (r > g.ri + 0.25 * cell || p.y < g.floorY - 0.25 * cell || p.y > lidBottom + 0.25 * cell) ++n;
        }
        return n;
    };
    const int n0 = (int)tankLiquid(*sim).size();
    double t = 0.0, maxCells = 0.0;
    int steps = 0, worst = 0;
    while (t < 0.5) {
        // the step rule with the last step's top speed; the first step takes
        // the seeded speed (the solver has no speed before its first step)
        const float hint = std::max(sim->stats().maxSpeed, steps == 0 ? std::sqrt(1.0f + 0.09f + 0.36f) : 0.0f);
        const MACWater3D::TimeStepLimits lim = sim->timeStepLimits(0.01f, cfl, hint, 0.0002f);
        sim->setDt(lim.dt);
        sim->step();
        t += lim.dt;
        ++steps;
        maxCells = std::max(maxCells, (double)sim->stats().maxSpeed * lim.dt / cell);
        if ((steps % 10) == 0) worst = std::max(worst, leaked(tankLiquid(*sim)));
    }
    const auto end = tankLiquid(*sim);
    worst = std::max(worst, leaked(end));
    const std::string tag = fmt(cfl, 2) + "_cells_" + backendTag(opt);
    addUnitRow("S10_sealed_glass_leaked_" + tag, "liquid particles outside a closed glass (2-cell walls) shaken at 1.2 m/s, most at any time in 0.5 s",
               (double)worst, 0.0, 0.0, false, "particles",
               std::to_string(n0) + " particles, " + std::to_string(steps) + " steps, up to " + fmt(maxCells, 3) + " cells per step");
}

// --- S5. the flux through a pipe ---------------------------------------------------
// staircase: the pipe and cap as voxel solids and the nozzle's whole faces
// (the state before row 5), an INFO row.
void solidPipeFlux(const Options& opt, bool staircase = false) {
    const bool gpu = opt.backend != "cpu";
    const float cell = 0.002f;
    auto sim = solidSim(opt, 0.16f, 0.08f, 0.08f, cell, gpu, true, [&](MACWater3D::Params& p) {
        if (staircase) p.emitterCoveredInflow = false;
    });
    const float yc = 0.0401f, zc = 0.0399f;
    MACWater3D::SolidSpec pipe;
    pipe.shape = MACWater3D::SolidShape::Pipe;
    pipe.center = {0.08f, yc, zc};
    pipe.axis = {1.0f, 0.0f, 0.0f};
    pipe.radius = 0.0101f;
    pipe.wall = solidBreak("thin_wall") ? 0.0015f : 0.004f;
    pipe.thicken = !solidBreak("thin_wall");
    pipe.length = 0.1f;
    sim->addSolid(pipe);
    MACWater3D::SolidSpec cap;   // closes the pipe behind the nozzle
    cap.shape = MACWater3D::SolidShape::Cylinder;
    cap.center = {0.033f, yc, zc};
    cap.axis = {1.0f, 0.0f, 0.0f};
    cap.radius = 0.0101f + pipe.wall;
    cap.length = 0.006f;
    sim->addSolid(cap);
    if (staircase) {
        sim->refreshSolids();
        std::vector<uint8_t> mask((std::size_t)sim->nx * sim->ny * sim->nz, 0);
        const MACWater3D::Vec3 o0 = sim->tankOrigin();
        for (int k = 0; k < sim->nz; ++k)
            for (int j = 0; j < sim->ny; ++j)
                for (int i = 0; i < sim->nx; ++i) {
                    const MACWater3D::Vec3 t{(i + 0.5f) * cell - o0.x, (j + 0.5f) * cell - o0.y, (k + 0.5f) * cell - o0.z};
                    if (sim->solidDistance(t) < 0.0f) mask[(std::size_t)(i + sim->nx * (j + sim->ny * k))] = 1;
                }
        sim->clearSolids();
        sim->refreshSolids();
        sim->setVoxelSolids(mask);
    }
    solidSeed(*sim, [&](float, float y, float) { return y < 0.07f; });
    MACWater3D::EmitterSpec e;
    e.center = {0.045f, yc, zc};
    e.direction = {1.0f, 0.0f, 0.0f};
    e.diameter = 0.012f;
    e.meanSpeed = 0.3f;
    e.flowRate = 0.0f;
    sim->addEmitter(e);
    const double Q = MACWater3D::emitterFlowRate(e);
    const MACWater3D::Vec3 o = sim->tankOrigin();
    const int i = (int)std::lround((0.1 + o.x) / cell);   // a face plane 20 mm downstream of the pipe's middle
    double t = 0.0, flux = 0.0;
    int samples = 0;
    // Single steps scatter +-5 % about Q (the density projection's sources
    // and the jet's particle noise): the mean over a second is compared.
    while (t < 1.2) {
        t += unitsStep(*sim, 0.01f, 0.9f);
        if (t < 0.2) continue;
        sim->syncHostAll();
        const auto& fu = sim->faceOpenU();
        double f = 0.0;
        for (int k = 0; k < sim->nz; ++k)
            for (int j = 0; j < sim->ny; ++j) {
                const double y = (j + 0.5) * cell - o.y - yc, z = (k + 0.5) * cell - o.z - zc;
                if (std::sqrt(y * y + z * z) > pipe.radius + 0.5 * pipe.wall) continue;
                const std::size_t id = (std::size_t)(i + (sim->nx + 1) * (j + sim->ny * k));
                f += water3d_internal::faceOpenCoeff(fu[id]) * sim->u[id] * (double)cell * cell;
            }
        flux += f;
        ++samples;
    }
    if (staircase) {
        addInfoRow("S5_pipe_flux_staircase_" + backendTag(opt), "the same with voxel pipe and whole nozzle faces (before row 5)",
                   samples ? flux / samples : kNaN, Q, "m^3/s");
        return;
    }
    // CPU (2026-11-18): the jet's core compresses in the pipe (particle density 1.20-1.23 of the target in
    // the pipe's core, GPU 1.00; with the voxel pipe and whole nozzle faces CPU 1.11, GPU 0.99): the
    // row-4 defect of the inflow jet's core (+15 % density at the exit, worse on the CPU, cause not
    // located), made worse by the covered inflow; the density projection expands it (+7 % flux).
    const std::string knownCpu = opt.backend == "cpu"
        ? "CPU jet core compresses in the pipe (density 1.2, GPU 1.0; row-4 inflow-core defect, row 22)" : "";
    addUnitRow("S5_pipe_flux_" + backendTag(opt), "grid flux through the pipe's cross-section (nozzle inside, pipe closed behind it) against Q",
               samples ? flux / samples : kNaN, Q, 2.0, true, "m^3/s", "mean over 0.2-1.2 s", knownCpu);
}

// --- S6. water at rest around a tilted box -------------------------------------------
void solidRestTilted(const Options& opt) {
    const bool gpu = opt.backend != "cpu";
    const float cell = 0.002f;
    auto sim = solidSim(opt, 0.08f, 0.08f, 0.06f, cell, gpu, false);
    MACWater3D::SolidSpec s;
    s.shape = MACWater3D::SolidShape::Box;
    s.center = {0.04f, 0.025f, 0.03f};
    s.axis = {-0.5f, 0.8660254f, 0.0f};
    s.widthAxis = {0.8660254f, 0.5f, 0.0f};
    s.halfExtents = {0.025f, 0.004f, 0.02f};
    sim->addSolid(s);
    const double H = 0.05;
    solidSeed(*sim, [&](float, float y, float) { return y < H; });
    double t = 0.0, rmsLate = 0.0;
    int late = 0;
    while (t < 1.0) {
        t += unitsStep(*sim, 0.01f, 0.9f);
        if (t > 0.75) { rmsLate += rmsSpeed(tankLiquid(*sim)); ++late; }
    }
    addUnitRow("S6_rest_tilted_box_rms_speed_" + backendTag(opt), "rms particle speed over the last quarter of 1 s, water around a box tilted 30 degrees",
               late ? rmsLate / late : kNaN, 0.0, 0.01 * std::sqrt(9.8 * H), false, "m/s", "tolerance 1 % of sqrt(g H)");
}

// --- S7. a film on a frictionless incline --------------------------------------------
void solidFilm(const Options& opt, float S) {
    const bool gpu = opt.backend != "cpu";
    const float cell = 0.002f * S;
    const double theta = kPi / 6.0;
    auto sim = solidSim(opt, 0.2f * S, 0.12f * S, 0.016f * S, cell, gpu, false, [&](MACWater3D::Params& p) { p.viscosity = 0.0f; });
    // the incline: a thick box whose top face is the plane through (0.03, 0.09) S descending at 30 degrees
    const double nxs = std::sin(theta), nys = std::cos(theta);   // plane normal (up and to +x)
    const double px = 0.03 * S, py = 0.09 * S;                   // a point of the plane (top of the slope)
    const double thick = 0.02 * S;
    MACWater3D::SolidSpec s;
    s.shape = MACWater3D::SolidShape::Box;
    s.axis = {(float)nxs, (float)nys, 0.0f};
    s.widthAxis = {(float)nys, (float)-nxs, 0.0f};   // down the slope
    s.halfExtents = {(float)(0.16 * S), (float)(0.5 * thick), (float)(0.05 * S)};
    s.center = {(float)(px + 0.13 * S * nys - 0.5 * thick * nxs), (float)(py - 0.13 * S * nxs - 0.5 * thick * nys), 0.008f * S};
    sim->addSolid(s);
    // the film: 40 mm along the slope, 6 mm thick, starting 10 mm down from the top point
    const double ex = nys, ey = -nxs;   // down-slope unit vector
    solidSeed(*sim, [&](float x, float y, float) {
        const double a = (x - px) * ex + (y - py) * ey;          // along the slope
        const double b = (x - px) * nxs + (y - py) * nys;        // above the plane
        return a > 0.01 * S && a < 0.05 * S && b > 0.0 && b < 0.006 * S;
    });
    auto centroid = [&]() {
        const auto ps = tankLiquid(*sim);
        double a = 0.0;
        for (const auto& p : ps) a += (p.x - px) * ex + (p.y - py) * ey;
        return ps.empty() ? kNaN : a / ps.size();
    };
    const double a0 = centroid();
    double t = 0.0;
    const double T = 0.08 * std::sqrt(S);
    while (t < T - 1e-9) {
        const float dtCap = (float)std::min(0.002 * std::sqrt(S), T - t);
        t += unitsStep(*sim, dtCap, 0.9f);
    }
    // The mean velocity along the slope is a t for any number of steps (each
    // step adds a dt); the centroid's travel after n explicit steps is
    // a dt^2 n (n + 1) / 2, so 2 s / t^2 reads (1 + 1/n) too high: INFO only.
    double vAlong = 0.0;
    {
        const auto ps = tankLiquid(*sim);
        for (const auto& p : ps) vAlong += p.u * ex + p.v * ey;
        vAlong = ps.empty() ? kNaN : vAlong / ps.size();
    }
    const std::string tag = "_S" + fmt(S, 3) + "_" + backendTag(opt);
    addUnitRow("S7_film_incline_accel" + tag, "film's mean velocity along a frictionless 30 degree incline over t (inviscid), box x " + fmt(S, 3),
               vAlong / t, 9.8 * std::sin(theta), 3.0, true, "m/s^2", "theory g sin(theta)");
    addInfoRow("S7_film_incline_travel_accel" + tag, "2 x centroid travel / t^2 (reads (1 + 1/n) high after n steps)", 2.0 * (centroid() - a0) / (t * t),
               9.8 * std::sin(theta), "m/s^2");
}

// --- S8. export --------------------------------------------------------------------
void solidExport(const Options& opt) {
    auto sim = solidSim(opt, 0.07f, 0.08f, 0.07f, 0.002f, false, false);
    const GlassSetup g = addGlass(*sim, 0.035f, 0.035f, 0.001f);
    const std::string path = "/tmp/water3d_solid_test_glass.obj";
    const bool ok = sim->exportSolidObj(0, path, 256);
    water3d_sdf::TriMesh m;
    std::string err;
    const bool read = ok && water3d_sdf::loadObj(path, m, err);
    std::remove(path.c_str());
    const MACWater3D::SolidReport r = sim->solidReport(0);
    addUnitRow("S8_export_glass_volume", "enclosed volume of the exported OBJ (as simulated) against the simulated glass's volume",
               read ? water3d_sdf::meshVolume(m) : kNaN, r.volume, 0.1, true, "m^3", "256 segments; wall " + fmt(r.simWall * 1e3, 3) + " mm");
    (void)g;
}

// --- S9. the nozzle's grid inflow ------------------------------------------------------
void solidNozzleInflow(const Options& opt) {
    for (double cells : {8.0, 5.0}) {
        const float cell = (float)(0.008 / cells);
        auto sim = solidSim(opt, 0.06f, 0.06f, 0.06f, cell, opt.backend != "cpu", true);
        MACWater3D::EmitterSpec e;
        e.center = {0.03f, 0.05f, 0.03f};
        e.direction = {0.0f, -1.0f, 0.0f};
        e.diameter = 0.008f;
        e.flowRate = 5.0e-5f;
        sim->addEmitter(e);
        sim->refreshEmitters();
        unitsStep(*sim, 0.002f, 0.9f);
        const MACWater3D::EmitterReport r = sim->emitterReport(0);
        // the grid's inflow measured on the solver's own boundary data: the
        // sources it adds to the front cells (1/s) x the cell volume
        double sources = 0.0;
        for (float v : sim->emitterBoundary().sourceValue) sources += (double)v;
        sources *= (double)cell * cell * cell;
        addUnitRow("S9_nozzle_grid_inflow_" + fmt(cells, 2) + "_cells", "grid inflow (sum of the front cells' sources x dx^3) over Q, 8 mm tap",
                   sources / r.flowRate, 1.0, 0.1, true, "-");
        addUnitRow("S9_nozzle_covered_quadrature_" + fmt(cells, 2) + "_cells", "velocity x covered face area before its scaling, over Q (16 x 16 sub-samples per face)",
                   1.0 / r.gridScale, 1.0, 1.0, true, "-");
        addInfoRow("S9_nozzle_whole_faces_" + fmt(cells, 2) + "_cells", "the same with whole faces (row 4)", r.gridInflowWholeFaces / r.flowRate, 1.0, "-");
    }
}

void solidAuditRows(const Options& opt);   // tools/water3d_solid_audit.h: S11-S16, the viewer's tank and presets

int runSolidTest(const Options& opt) {
    std::cout << "Water3DBenchmark solid test (plan row 5, 2026-11-18): SDF solids against geometry and physics.\n"
              << "backend=" << backendTag(opt) << (g_solidBreak.empty() ? "" : " BREAK=" + g_solidBreak)
              << " only=" << (opt.only.empty() ? "all" : opt.only) << "\n";
    auto want = [&](const char* name) { return opt.only.empty() || std::string(name).find(opt.only) != std::string::npos; };
    const auto started = std::chrono::high_resolution_clock::now();
    if (want("sdf")) solidSdfAccuracy(opt);
    if (want("frac")) solidFractions(opt);
    if (want("rest")) { solidRestGlass(opt, false); solidRestGlass(opt, true); }
    if (want("staircase")) { solidRestGlass(opt, false, true); solidRestGlass(opt, true, true); solidPipeFlux(opt, true); }
    if (want("fill")) solidFillGlass(opt);
    if (want("sealed")) { solidSealedGlass(opt, 0.9f); solidSealedGlass(opt, 2.0f); }
    if (want("pipe")) solidPipeFlux(opt);
    if (want("tilt")) solidRestTilted(opt);
    if (want("film")) for (float S : {0.25f, 1.0f, 4.0f}) solidFilm(opt, S);
    if (want("export")) solidExport(opt);
    if (want("nozzle")) solidNozzleInflow(opt);
    solidAuditRows(opt);
    int failed = 0, info = 0, known = 0;
    std::cout << "\nsolid test table: id | measured | expected | unit | error | tolerance | result\n";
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
    std::cout << "solid_test rows=" << g_unitRows.size() << " scored=" << (g_unitRows.size() - (std::size_t)info)
              << " failed=" << failed << " known_failures=" << known << " info=" << info << " wall_s=" << fmt(wall, 1) << "\n";
    return failed == 0 ? 0 : 1;
}
