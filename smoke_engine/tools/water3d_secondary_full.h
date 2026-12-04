// Look-only bubbles, surface bubbles and drops of the rig, the full form (2026-12-01; plan steps 51, 35 and 36; report
// reports/rig-bubbles-drops-2026-12-01.md).  The small form (tools/water3d_secondary.h, --secondary 1) is kept as it was.
//
//   build/Water3DRun --scene rig ... --secondary-full 1 [--sec NAME=VALUE ...] [--truth surface,...]
//   Off by default.  Lines RIG_SECONDARY_FULL*; per-frame table OUT/secondary_full.csv; per-particle tables
//   OUT/secondary_full_bubbles.csv and OUT/secondary_full_drops.csv; with --truth ...surface every written frame also gets
//   frames/NNNNNN/secondary_full.npy (described in run.json).
//
// ONE-WAY and LOOK-ONLY.  After every solver step (or every N-th, --sec every=N, the elapsed time booked exactly) the module
// reads the step's state after MACWater3D::syncHostAll (device-to-host copies on the card; nothing on the CPU backend): the
// liquid particles (position, velocity), the face velocities and the solid mask.  Everything it computes takes the solver
// as const: it never writes into it.  The single-phase solver has no air: these particles stand in, for the picture only,
// for the air the plunging jets carry under (bubbles), the bubbles floating at the surface until they burst (surface
// bubbles, kind "foam"), and the simulator's own water that has left the body (drops).
//
// BUBBLES (plan step 51)
//  Where: a liquid particle at the free surface (one of its cell's six neighbours open and without particles) gets the
//    closing speed of the water around it: A_i = | sum_j W_ij v_ij | / sum_j W_ij over the liquid neighbours j within h = dx
//    that approach it faster than 0.1 m/s (-v_ij . x_ij / |x_ij| > 0.1), v_ij = v_i - v_j, x_ij = x_i - x_j, W = 1 - r / h.
//    It reads the relative speed of converging water in m/s (checked on jittered and random particle sets: a head-on and a
//    55-degree impact read 1.00 +- 0.03 of the true speed; uniform flow with 2 cm/s of noise reads 0): the trapped-air
//    potential of Ihmsen et al. (2012) in physical units.  The simulator spreads a jet's slowing at the pool over 2-3
//    cells, so A between neighbours 2 mm apart reads far under the jet's speed (about 0.2-0.4 m/s at a 0.9-1.05 m/s
//    impact): A only PLACES the bubbles (sites: surface particles of the jet's band closing faster than 0.15 m/s with at
//    least `pool` (2) cells of water under them: a pool, not the dry floor).
//  How much: per jet q its impact speed V1 = the median over the falling jet's particles two jet radii above the local pool
//    level (out of the impact's slowing) of their speed carried down to the pool by free fall, sqrt(|v|^2 + 2 g dh): the
//    free jet's speed at the pool surface, Chanson et al.'s V1.  The local pool level: the median top of the water standing
//    on the floor (fill >= 0.5) in the jet's band over 60 mm starting 2 jet radii + 4 mm past its ballistic landing point.  With sites and a V1, the air volume over the interval is
//    beta(V1) dQ_q, dQ_q = the water hole q delivered in the interval (exact), beta = c (V1 - Ve)^2 for V1 > Ve, else 0.
//    Ve = 1.03 m/s: the onset Chanson, Aoki & Hoque (2004, Chem. Eng. Sci. 59: 747-758, Table 1, Model 2) measured for a
//    12 mm sharp-edged nozzle (12.5 mm jet, 50 mm fall, tap water), the rig's hole size.  c = 0.05 s^2/m^2: beta fitted to
//    the same model's air flux in their Table 2 (V1 = 2.42-3.46 m/s); extrapolated down to Ve (no rate is given below 2.4).
//  Sizes: diameters log-normal, median 0.6 mm, sigma_ln 0.5, kept within 0.2-2.5 mm (a model choice: just above onset
//    Chanson et al. saw "visually small" bubbles under 0.5-1 mm; their chord lengths fit a log-normal).  Bubbles are drawn
//    until the air volume is spent; the rest is carried to the next interval (exact volume bookkeeping per jet).
//  Placement: at a random site of the jet (weight A), one radius further along the water's motion, born at a random time
//    within the interval and moved by its law for the rest of it.
//  Motion: dv/dt = (u(x) + U_t(d) y^ - v) / tau_b, integrated exactly over each interval.  U_t from Tomiyama, Kataoka, Zun
//    & Sakaguchi (1998, JSME Int. J. B 41: 472-479, contaminated system, their Eqs. 5, 11, 27; "tap water may correspond to
//    the contaminated system"): C_D = max(24/Re (1 + 0.15 Re^0.687), 8/3 Eo / (Eo + 4)), U_t^2 = 4 g d / (3 C_D);
//    tau_b = C_A U_t / g with the added mass C_A = 0.5 (the time to reach U_t).  Left out: the force of the water's own
//    acceleration (pressure gradient), lift, turbulent dispersion, bubble-bubble interaction.
//  Limits: never inside an SDF solid or a box wall (pushed out to one radius, the inward velocity removed).  Where the
//    particle fill at the bubble's top falls under 0.5 (the 0.5-fill level is the solver's own free surface), or its cell
//    holds no liquid particle (air for the solver too), it pops.
//
// SURFACE BUBBLES (kind 1, "foam")  A popped bubble floats on the 0.5-fill surface with the water just under it until it
//    bursts: lifetime Rayleigh-distributed, mean 2.2 s (Zheng, Klemas & Hsu 1983, J. Geophys. Res. 88: 701-706, tap water,
//    mixed sizes: 2.24 s; a model choice, the life varies widely with the water).  Tap water: no lasting froth.  When the
//    water closes over it (no 0.5-fill crossing near it and water above) it is a bubble again (same id); when there is no
//    water near it any more it is lost (counted).
//
// DROPS (plan step 35)  A drop IS the simulator's own water that has left the body: a group of liquid particles (linked
//    within 1.5 particle spacings) in sparse cells, with no particle of the body within one cell (2 spacings) of it, at most
//    64 particles, not resting on a solid, a box wall or the floor (every member farther than 0.75 dx from them), detached
//    for at least 3 calls in a row (a confirmed drop; shorter detachments are counted, not drawn).  Volume n V_p, r = (3 n V_p / 4 pi)^(1/3) (one particle: 1.24 mm
//    across).  While a confirmed drop flies its particles are left out of the surface field (Writer::frame) and drawn once,
//    as the drop: no water drawn twice or lost.  Its path is the simulator's (the group's centroid) plus the effect of the
//    air drag the single-phase solver lacks, integrated from the moment it left: a = -(3/8) C_D (rho_air / rho_w) |v| v / r,
//    C_D = 24/Re (1 + 0.15 Re^0.687) (Schiller & Naumann), still air at 20 C.  It ends when the simulator has the water back
//    in the body or on a solid (the group is gone); the surface field draws it again from then on.  Groups are followed
//    from call to call by their predicted centroid (a persistent id).
//
// EXPORT (plan step 36)  frames/NNNNNN/secondary_full.npy, a structured array, one row per particle:
//    id <u4, kind u1 (0 bubble, 1 surface bubble, 2 drop), nsim u1 (a drop's simulator particles, capped at 255), pad <u2,
//    x y z <f4 (grid metres), u v w <f4 (m/s), radius <f4 (m), age <f4 (s since the particle was made).  A bubble keeps its
//    id when it pops and floats as a surface bubble (and back).

#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "tools/water3d_secondary.h"   // secondary::System::velocityAt (the MAC faces, trilinear)

namespace secfull {

struct Settings {
    double onset = 1.03;          // m/s: Ve, entrainment onset (Chanson et al. 2004, 12 mm sharp-edged nozzle)
    double betaC = 0.05;          // s^2/m^2: beta = c (V1 - Ve)^2
    int every = 1;                // run after every N-th solver step (and at every frame)
    double d50 = 0.6e-3;          // m: median bubble diameter
    double sigmaLn = 0.5;         // log-normal sigma of the diameter
    double dMin = 0.2e-3, dMax = 2.5e-3;
    double foamLife = 2.2;        // s: mean life of a surface bubble (Rayleigh)
    int drops = 1;                // drops from the simulator's detached water
    int pool = 2;                 // cells of water (fill >= 0.5) under an entrainment site
    double closeMin = 0.1;        // m/s: a neighbour counts as closing in faster than this
    double siteMin = 0.15;        // m/s: a surface particle where the jet enters is a placement site above this closing speed
    double linkSpacings = 1.5;    // drop groups: particles closer than this many particle spacings belong to one group
    double attachSpacings = 2.0;  // a group with a body particle within this many spacings (at most one cell) is body, not a drop
    int dropMax = 64;             // particles in a drop at most
    double dropClear = 0.75;      // cells: every member of a drop farther than this from a solid / wall / the floor
    int dropConfirm = 3;          // calls in a row a group must stay detached before it is drawn as a drop
    // plan step 55 (2026-12-02): dropMax and pool were written for 2 mm cells; unless set, System::setup scales them to the
    // cell (the same 64 mm^3 largest drop, 4 mm pool), and the sparse test's block (3 x 3 x 3 cells at 2 mm) to ~6 mm
    bool dropMaxSet = false, poolSet = false;
    int blockHalf = 1;            // the sparse test's block: 2 blockHalf + 1 cells along each axis (set by System::setup)
    double jetMaxX = 0.25;        // m from the inlet wall: the jets' search band along the trough
    unsigned seed = 20261201u;
    // rig leftovers item 6 (2026-12-02): the copy from the card.  sync 1 (default) = MACWater3D::lookOnlyState (u, v, w, the solid
    // mask, the particles' positions and velocities: what this module reads); 0 = syncHostAll (everything, as before).  verify 1:
    // a second copy of the module runs on syncHostAll at every call and the run compares the two (a test of sync 1).
    int sync = 1;
    int verify = 0;

    bool set(const std::string& kv, std::string& err) {
        const std::size_t eq = kv.find('=');
        if (eq == std::string::npos) { err = "--sec wants NAME=VALUE"; return false; }
        const std::string n = kv.substr(0, eq);
        const double v = std::atof(kv.substr(eq + 1).c_str());
        if (n == "onset") onset = v;
        else if (n == "beta_c") betaC = v;
        else if (n == "every") every = std::max(1, (int)v);
        else if (n == "d50_mm") d50 = 1e-3 * v;
        else if (n == "sigma") sigmaLn = v;
        else if (n == "dmin_mm") dMin = 1e-3 * v;
        else if (n == "dmax_mm") dMax = 1e-3 * v;
        else if (n == "foam_life") foamLife = v;
        else if (n == "drops") drops = (int)v;
        else if (n == "pool") { pool = std::max(0, (int)v); poolSet = true; }
        else if (n == "close_min") closeMin = v;
        else if (n == "site_min") siteMin = v;
        else if (n == "link") linkSpacings = v;
        else if (n == "attach") attachSpacings = v;
        else if (n == "drop_max") { dropMax = std::max(1, (int)v); dropMaxSet = true; }
        else if (n == "drop_clear") dropClear = v;
        else if (n == "drop_confirm") dropConfirm = std::max(1, (int)v);
        else if (n == "jet_max_x") jetMaxX = v;
        else if (n == "seed") seed = (unsigned)v;
        else if (n == "sync") sync = (int)v != 0 ? 1 : 0;
        else if (n == "verify") verify = (int)v != 0 ? 1 : 0;
        else {
            err = "--sec: unknown name '" + n + "' (onset beta_c every d50_mm sigma dmin_mm dmax_mm foam_life drops pool close_min site_min link attach drop_max "
                  "drop_clear drop_confirm jet_max_x seed sync verify)";
            return false;
        }
        if (!(dMin > 0.0 && dMax > dMin && d50 > 0.0 && sigmaLn >= 0.0 && foamLife > 0.0 && onset >= 0.0 && betaC >= 0.0)) { err = "--sec: bad value for " + n; return false; }
        return true;
    }
};

struct Bubble { uint32_t id; float x, y, z, u, v, w, r, ut, tau; double born; float maxDepth; int dunks; float minGap = 1e9f; };   // minGap: lowest gap to the floor (m)
struct Surf { uint32_t id; float x, y, z, u, v, w, r; double born, surfaced; float ttl; float maxDepth; int dunks; float minGap = 1e9f; };
struct Drop {
    uint32_t id;
    float sx, sy, sz, su, sv, sw;   // the simulator group: centroid (grid metres) and mean velocity (m/s)
    float ox, oy, oz, ou, ov, ow;   // the air drag's offset of position and velocity
    float r, rMax; int n, nMax; double born; float topY; float bx, by, bz;   // birth position (tank metres)
    int calls; bool confirmed, matched;
};
struct BubbleRecord { uint32_t id; float d; double born, popped, burst; float maxDepth; int end, dunks; float minGap = 1e9f; };   // end 0 burst, 1 left, 2 run over, 3 lost
struct DropRecord { uint32_t id; double born, ended; int nMax; float rMax, topY, endX, endY, bx, by, bz; int left; };
struct JetFrameStats { double vSum = 0.0; int vN = 0; double ballSum = 0.0, levelSum = 0.0, fallSum = 0.0, closeSum = 0.0; int ballN = 0, fallN = 0, closeN = 0; double air = 0.0, water = 0.0; long long ring = 0; };
struct CloseEvent { double t; float x, y, z, a; };

struct System {
    bool on = false;
    Settings s;
    // geometry (grid metres)
    double dx = 0.0, Vp = 0.0, spacing = 0.0, g = 9.81;
    int nx = 0, ny = 0, nz = 0, ppc = 8;
    MACWater3D::Vec3 origin{}, tank{};
    double xTroughEnd = 0.0;      // grid x of the outlet wall's upstream face
    std::vector<float> cellSd;    // the SDF solids' distance at the cell centres (static)
    struct Jet { double y, z, r, area; double deliveredLast = 0.0, carry = 0.0, nextD = 0.0, uPrev = 0.0, levelPrev = 0.0; };
    std::vector<Jet> jets;
    // the look particles
    std::vector<Bubble> bubbles;
    std::vector<Surf> surfs;
    std::vector<Drop> drops;
    uint32_t nextId = 1;
    std::mt19937_64 rng;
    double tLast = 0.0;
    int stepsSince = 0;
    // per-call index of the particles (indices = w3.particles; cellOf = kNone for air / dead ones)
    static constexpr uint32_t kNone = 0xffffffffu;
    std::vector<uint32_t> cellOf, cellStart, order;
    std::vector<float> px, py, pz, pu, pv, pw;
    std::vector<uint32_t> cnt;
    std::vector<float> fill;
    std::vector<uint8_t> inDrop;   // aligned with w3.particles: 1 = drawn as a drop (left out of the surface field)
    // the particles of this call when they came from MACWater3D::lookOnlyState (8 floats each: x y z phase u v w age, the order
    // of w3.particles after a syncHostParticles); null: w3.particles (2026-12-02)
    const std::vector<float>* lean = nullptr;
    long long liquidN = 0;
    // bookkeeping
    long long spawned = 0, popped = 0, burst = 0, bubblesLeft = 0, surfsLost = 0, dunked = 0, intoPockets = 0;
    long long dropsMade = 0, dropsEnded = 0, dropsLeftTrough = 0, detachShort = 0;
    double airTotal = 0.0, airEmitted = 0.0, waterTotal = 0.0, airWhileEntraining = 0.0, waterWhileEntraining = 0.0;
    double tFirstAir = -1.0, tLastAir = -1.0;
    long long calls = 0;
    double msTotal = 0.0, msSync = 0.0, msIndex = 0.0, msJets = 0.0, msBubbles = 0.0, msDrops = 0.0;
    long long nonJetFast = 0, nonJetFastCalls = 0;   // surface particles over a pool closing faster than siteMin outside every jet band
    double nonJetMaxA = 0.0;                          // the fastest closing speed seen there
    std::vector<CloseEvent> nonJetTop;                // the 6 fastest (time, place in tank mm, closing speed)
    float depthMaxAll = 0.0f, gapMinAll = 1e9f;
    std::vector<BubbleRecord> bubbleRecs;
    std::vector<DropRecord> dropRecs;
    std::vector<float> emittedD;
    // since the last frame
    std::vector<JetFrameStats> jf;
    long long fSpawned = 0, fPopped = 0, fBurst = 0, fDropsNew = 0, fDropsEnded = 0, fCalls = 0;
    double fAir = 0.0, fWater = 0.0, fMs = 0.0;
    FILE* csv = nullptr;
    unsigned threads = 1;

    static constexpr double kRhoW = 1000.0, kRhoA = 1.204, kMuA = 1.81e-5, kNuW = 1.0e-6, kSigma = 0.072, kCA = 0.5;

    std::size_t cellIndex(int i, int j, int k) const { return (std::size_t)i + (std::size_t)nx * ((std::size_t)j + (std::size_t)ny * k); }
    static double msSince(std::chrono::steady_clock::time_point a) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count(); }

    bool setup(const MACWater3D& w3, const std::vector<std::string>& sets, const std::filesystem::path& out, std::string& err) {
        for (const std::string& kv : sets) if (!s.set(kv, err)) return false;
        dx = w3.dx; nx = w3.nx; ny = w3.ny; nz = w3.nz;
        ppc = std::max(1, w3.params.particlesPerCell);
        Vp = w3.particleVolume();
        spacing = dx / std::cbrt((double)ppc);
        // plan step 55 (2026-12-02): the rules keep their physical sizes on a finer grid (unless set): a drop at most 64 mm^3
        // (64 particles at 2 mm: 5 mm across), the pool under an entrainment site 4 mm (2 cells at 2 mm), the sparse test
        // over about 6 mm (3 x 3 x 3 cells at 2 mm) at the same water fraction; at 2 mm all three are as before
        const double r2 = 0.002 / dx;
        if (!s.dropMaxSet) s.dropMax = std::max(1, (int)std::lround(64.0 * r2 * r2 * r2));
        if (!s.poolSet) s.pool = std::max(2, (int)std::lround(2.0 * r2));
        s.blockHalf = std::max(1, (int)std::lround(0.5 * (3.0 * r2 - 1.0)));
        g = std::fabs((double)w3.params.gravity) > 0.0 ? std::fabs((double)w3.params.gravity) : 9.81;
        origin = w3.tankOrigin(); tank = w3.tankInterior();
        xTroughEnd = origin.x + 0.001 * Water3DSetup::kRigTroughMM;
        rng.seed(s.seed);
        threads = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
        jets.clear();
        for (int q = 0; q < w3.emitterCount(); ++q) {
            const MACWater3D::EmitterSpec& es = w3.emitterSpec(q);
            Jet j;
            j.y = origin.y + es.center.y; j.z = origin.z + es.center.z; j.r = 0.5 * es.diameter;
            j.area = 3.14159265358979 * j.r * j.r;
            j.deliveredLast = w3.emitterReport(q).delivered;
            j.nextD = drawDiameter();
            jets.push_back(j);
        }
        jf.assign(jets.size(), JetFrameStats{});
        cellSd.assign((std::size_t)nx * ny * nz, 1.0e9f);
        if (w3.hasSdfSolids())
            for (int k = 0; k < nz; ++k)
                for (int j = 0; j < ny; ++j)
                    for (int i = 0; i < nx; ++i)
                        cellSd[cellIndex(i, j, k)] = w3.solidDistance(MACWater3D::Vec3{(float)((i + 0.5) * dx - origin.x), (float)((j + 0.5) * dx - origin.y), (float)((k + 0.5) * dx - origin.z)});
        csv = std::fopen((out / "secondary_full.csv").string().c_str(), "wb");
        if (!csv) { err = "cannot write secondary_full.csv"; return false; }
        std::fprintf(csv, "frame,t_s,calls,bubbles,surface_bubbles,drops,drop_particles,drop_volume_ml,spawned,popped,burst,drops_new,drops_ended,"
                          "air_ml,water_ml,air_over_water,bubble_depth_max_mm,bubble_depth_p90_mm,bubble_d_mean_mm,ms,liquid_particles,bubbles_in_solid,bubbles_in_dry_cells,"
                          "bubble_floor_gap_min_mm");
        for (std::size_t q = 0; q < jets.size(); ++q)
            std::fprintf(csv, ",v1_jet%zu,vball_jet%zu,vfall_jet%zu,close_jet%zu,level_jet%zu_mm,ring_jet%zu,beta_jet%zu", q, q, q, q, q, q, q);
        std::fprintf(csv, "\n");
        on = true;
        std::printf("RIG_SECONDARY_FULL_SETUP onset_m_s=%.3f beta_c=%.4f every=%d d50_mm=%.3f sigma_ln=%.2f d_range_mm=%.2f-%.2f foam_life_s=%.2f drops=%d drop_confirm=%d pool_cells=%d drop_max=%d sparse_block_cells=%d jets=%zu",
                    s.onset, s.betaC, s.every, 1e3 * s.d50, s.sigmaLn, 1e3 * s.dMin, 1e3 * s.dMax, s.foamLife, s.drops, s.dropConfirm, s.pool,
                    s.dropMax, 2 * s.blockHalf + 1, jets.size());
        for (const Jet& j : jets) std::printf(" jet(y_mm=%.1f,z_mm=%.1f,d_mm=%.2f)", 1e3 * (j.y - origin.y), 1e3 * (j.z - origin.z), 2e3 * j.r);
        std::printf("\n");
        return true;
    }

    double drawDiameter() {
        std::normal_distribution<double> N(0.0, 1.0);
        for (int t = 0; t < 1000; ++t) {
            const double d = s.d50 * std::exp(s.sigmaLn * N(rng));
            if (d >= s.dMin && d <= s.dMax) return d;
        }
        return s.d50;
    }

    // Terminal rise speed of an air bubble of diameter d in tap water (Tomiyama et al. 1998, contaminated system)
    double riseSpeed(double d) const {
        const double Eo = kRhoW * g * d * d / kSigma;
        const double cdShape = 8.0 / 3.0 * Eo / (Eo + 4.0);
        double U = 0.1;
        for (int it = 0; it < 200; ++it) {
            const double Re = std::max(1e-6, U * d / kNuW);
            const double cd = std::max(24.0 / Re * (1.0 + 0.15 * std::pow(Re, 0.687)), cdShape);
            const double Un = std::sqrt(4.0 * g * d / (3.0 * cd));
            if (std::fabs(Un - U) < 1e-7) { U = Un; break; }
            U = 0.5 * (U + Un);
        }
        return U;
    }

    // cell-centred particle fill (count / (ppc x open)), trilinear; solid cells count as full (walls are not a surface)
    float fillAt(const MACWater3D& w3, double x, double y, double z) const {
        const double X = x / dx - 0.5, Y = y / dx - 0.5, Z = z / dx - 0.5;
        const int i0 = std::clamp((int)std::floor(X), 0, nx - 2), j0 = std::clamp((int)std::floor(Y), 0, ny - 2), k0 = std::clamp((int)std::floor(Z), 0, nz - 2);
        const double tx = std::clamp(X - i0, 0.0, 1.0), ty = std::clamp(Y - j0, 0.0, 1.0), tz = std::clamp(Z - k0, 0.0, 1.0);
        auto at = [&](int i, int j, int k) {
            const std::size_t c = cellIndex(i, j, k);
            return (c < w3.solid.size() && w3.solid[c]) ? 1.0 : (double)fill[c];
        };
        double r = 0.0;
        for (int c = 0; c < 8; ++c) {
            const int a = c & 1, b = (c >> 1) & 1, e = (c >> 2) & 1;
            r += at(i0 + a, j0 + b, k0 + e) * (a ? tx : 1 - tx) * (b ? ty : 1 - ty) * (e ? tz : 1 - tz);
        }
        return (float)r;
    }

    // the 0.5-fill surface above (x, y, z): where the fill first drops under 0.5 going up (within `cells`); -1: none
    double surfaceAbove(const MACWater3D& w3, double x, double y, double z, double cells) const {
        const double st = 0.25e-3, top = std::min((double)ny * dx, y + cells * dx);
        double prev = fillAt(w3, x, y, z);
        if (prev < 0.5) return -1.0;
        for (double yy = y + st; yy <= top; yy += st) {
            const double f = fillAt(w3, x, yy, z);
            if (f < 0.5) return yy - st * (0.5 - f) / std::max(1e-6, prev - f);
            prev = f;
        }
        return -1.0;
    }
    // the 0.5-fill crossing (water under, air over) nearest to y within +- cells; -1: none
    double surfaceNear(const MACWater3D& w3, double x, double y, double z, double cells) const {
        const double st = 0.25e-3;
        const double lo = std::max(0.0, y - cells * dx), hi = std::min((double)ny * dx, y + cells * dx);
        double prev = fillAt(w3, x, lo, z);
        double best = -1.0, bestD = 1e9;
        for (double yy = lo + st; yy <= hi; yy += st) {
            const double f = fillAt(w3, x, yy, z);
            if (prev >= 0.5 && f < 0.5) {
                const double ys = yy - st * (0.5 - f) / std::max(1e-6, prev - f);
                if (std::fabs(ys - y) < bestD) { bestD = std::fabs(ys - y); best = ys; }
            }
            prev = f;
        }
        return best;
    }

    // distance to the box walls (grid metres; the outlet side and an open top are not walls)
    double boxDistance(const MACWater3D& w3, double x, double y, double z) const {
        double d = std::min({x - origin.x, y - origin.y, z - origin.z, origin.z + tank.z - z});
        if (!w3.params.openTop) d = std::min(d, origin.y + tank.y - y);
        if (!w3.params.outletPlusX) d = std::min(d, origin.x + tank.x - x);
        return d;
    }
    double solidDist(const MACWater3D& w3, double x, double y, double z) const {
        double d = boxDistance(w3, x, y, z);
        if (w3.hasSdfSolids()) {
            const int i = std::clamp((int)(x / dx), 0, nx - 1), j = std::clamp((int)(y / dx), 0, ny - 1), k = std::clamp((int)(z / dx), 0, nz - 1);
            const float cs = cellSd[cellIndex(i, j, k)];
            if (cs < 2.5 * dx) d = std::min(d, (double)w3.solidDistance(MACWater3D::Vec3{(float)(x - origin.x), (float)(y - origin.y), (float)(z - origin.z)}));
            else d = std::min(d, (double)cs - 0.9 * dx);
        }
        return d;
    }
    // push a sphere of radius r at (x, y, z) out of the SDF solids and the box walls; the velocity's inward part removed
    void keepOut(const MACWater3D& w3, float& x, float& y, float& z, float& u, float& v, float& w, float r) const {
        auto clampAxis = [&](float& p, float& vel, double lo, double hi) {
            if (p < lo + r) { p = (float)(lo + r); if (vel < 0.0f) vel = 0.0f; }
            if (p > hi - r) { p = (float)(hi - r); if (vel > 0.0f) vel = 0.0f; }
        };
        clampAxis(y, v, origin.y, w3.params.openTop ? 1e9 : origin.y + tank.y);
        clampAxis(z, w, origin.z, origin.z + tank.z);
        if (x < origin.x + r) { x = (float)(origin.x + r); if (u < 0.0f) u = 0.0f; }
        if (!w3.hasSdfSolids()) return;
        const int i = std::clamp((int)(x / dx), 0, nx - 1), j = std::clamp((int)(y / dx), 0, ny - 1), k = std::clamp((int)(z / dx), 0, nz - 1);
        if (cellSd[cellIndex(i, j, k)] > 2.5 * dx) return;
        for (int pass = 0; pass < 3; ++pass) {
            const MACWater3D::Vec3 t{(float)(x - origin.x), (float)(y - origin.y), (float)(z - origin.z)};
            const double d = w3.solidDistance(t);
            if (d >= r) return;
            const float e = 2.5e-4f;
            double gx = w3.solidDistance({t.x + e, t.y, t.z}) - w3.solidDistance({t.x - e, t.y, t.z});
            double gy = w3.solidDistance({t.x, t.y + e, t.z}) - w3.solidDistance({t.x, t.y - e, t.z});
            double gz = w3.solidDistance({t.x, t.y, t.z + e}) - w3.solidDistance({t.x, t.y, t.z - e});
            const double gl = std::sqrt(gx * gx + gy * gy + gz * gz);
            if (gl < 1e-12) return;
            gx /= gl; gy /= gl; gz /= gl;
            const double push = r - d + 1e-5;
            x += (float)(gx * push); y += (float)(gy * push); z += (float)(gz * push);
            const double vn = u * gx + v * gy + w * gz;
            if (vn < 0.0) { u -= (float)(vn * gx); v -= (float)(vn * gy); w -= (float)(vn * gz); }
        }
    }

    template <class F> void parallelFor(std::size_t n, F&& body) const {
        if (n < 20000 || threads <= 1) { body((std::size_t)0, n); return; }
        std::vector<std::thread> pool;
        for (unsigned t = 0; t < threads; ++t) {
            const std::size_t a = n * t / threads, b = n * (t + 1) / threads;
            pool.emplace_back([&body, a, b]() { body(a, b); });
        }
        for (std::thread& th : pool) th.join();
    }

    // the particles' cells (parallel), the liquid ones sorted into cells (counting sort) and the cell fill
    void buildIndex(const MACWater3D& w3) {
        const std::size_t nc = (std::size_t)nx * ny * nz, N = lean ? lean->size() / 8 : w3.particles.size();
        cellOf.resize(N); px.resize(N); py.resize(N); pz.resize(N); pu.resize(N); pv.resize(N); pw.resize(N);
        if (lean) {   // MACWater3D::lookOnlyState: x y z phase u v w age per particle (the same values as w3.particles)
            const float* L = lean->data();
            parallelFor(N, [&](std::size_t a, std::size_t b) {
                for (std::size_t q = a; q < b; ++q) {
                    const float* p = L + 8 * q;
                    if (p[3] > 0.5f || p[7] < 0.0f) { cellOf[q] = kNone; continue; }
                    const int i = std::clamp((int)(p[0] / dx), 0, nx - 1), j = std::clamp((int)(p[1] / dx), 0, ny - 1), k = std::clamp((int)(p[2] / dx), 0, nz - 1);
                    cellOf[q] = (uint32_t)cellIndex(i, j, k);
                    px[q] = p[0]; py[q] = p[1]; pz[q] = p[2]; pu[q] = p[4]; pv[q] = p[5]; pw[q] = p[6];
                }
            });
        } else
        parallelFor(N, [&](std::size_t a, std::size_t b) {
            for (std::size_t q = a; q < b; ++q) {
                const MACWater3D::Particle& p = w3.particles[q];
                if (p.phase == MACWater3D::kPhaseAir || p.age < 0.0f) { cellOf[q] = kNone; continue; }
                const int i = std::clamp((int)(p.x / dx), 0, nx - 1), j = std::clamp((int)(p.y / dx), 0, ny - 1), k = std::clamp((int)(p.z / dx), 0, nz - 1);
                cellOf[q] = (uint32_t)cellIndex(i, j, k);
                px[q] = p.x; py[q] = p.y; pz[q] = p.z; pu[q] = p.u; pv[q] = p.v; pw[q] = p.w;
            }
        });
        cnt.assign(nc, 0);
        liquidN = 0;
        for (std::size_t q = 0; q < N; ++q) if (cellOf[q] != kNone) { ++cnt[cellOf[q]]; ++liquidN; }
        cellStart.resize(nc + 1);
        cellStart[0] = 0;
        for (std::size_t c = 0; c < nc; ++c) cellStart[c + 1] = cellStart[c] + cnt[c];
        order.resize((std::size_t)liquidN);
        {
            std::vector<uint32_t> fillPos(cellStart.begin(), cellStart.end() - 1);
            for (std::size_t q = 0; q < N; ++q) if (cellOf[q] != kNone) order[fillPos[cellOf[q]]++] = (uint32_t)q;
        }
        const std::vector<float>& open = w3.cellOpenFractions();
        const bool haveOpen = open.size() == nc;
        fill.assign(nc, 0.0f);
        for (std::size_t c = 0; c < nc; ++c) {
            if (cnt[c] == 0) continue;
            const double o = haveOpen ? std::max(0.25, (double)open[c]) : 1.0;
            fill[c] = (float)(cnt[c] / (ppc * o));
        }
    }

    bool isAirCell(const MACWater3D& w3, int i, int j, int k) const {
        if (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz) return false;
        const std::size_t c = cellIndex(i, j, k);
        if (c < w3.solid.size() && w3.solid[c]) return false;
        return cnt[c] == 0;
    }
    bool atSurface(const MACWater3D& w3, int i, int j, int k) const {
        return isAirCell(w3, i - 1, j, k) || isAirCell(w3, i + 1, j, k) || isAirCell(w3, i, j - 1, k) || isAirCell(w3, i, j + 1, k) ||
               isAirCell(w3, i, j, k - 1) || isAirCell(w3, i, j, k + 1);
    }
    int waterCellsBelow(const MACWater3D& w3, int i, int j, int k) const {
        int n = 0;
        for (int jj = j - 1; jj >= 0; --jj) {
            const std::size_t c = cellIndex(i, jj, k);
            if (c < w3.solid.size() && w3.solid[c]) break;
            if (fill[c] < 0.5f) break;
            ++n;
        }
        return n;
    }

    // the closing speed of particle q (see the header)
    double closingSpeed(std::size_t q) const {
        const int ci = (int)(px[q] / dx), cj = (int)(py[q] / dx), ck = (int)(pz[q] / dx);
        const double h = dx, h2 = h * h;
        double sw = 0.0, sx = 0.0, sy = 0.0, sz = 0.0;
        for (int k = std::max(0, ck - 1); k <= std::min(nz - 1, ck + 1); ++k)
            for (int j = std::max(0, cj - 1); j <= std::min(ny - 1, cj + 1); ++j)
                for (int i = std::max(0, ci - 1); i <= std::min(nx - 1, ci + 1); ++i) {
                    const std::size_t c = cellIndex(i, j, k);
                    for (uint32_t t = cellStart[c]; t < cellStart[c + 1]; ++t) {
                        const uint32_t m = order[t];
                        if ((std::size_t)m == q) continue;
                        const double ex = px[q] - px[m], ey = py[q] - py[m], ez = pz[q] - pz[m];
                        const double r2 = ex * ex + ey * ey + ez * ez;
                        if (r2 >= h2 || r2 < 1e-18) continue;
                        const double r = std::sqrt(r2);
                        const double vx = pu[q] - pu[m], vy = pv[q] - pv[m], vz = pw[q] - pw[m];
                        const double ap = -(vx * ex + vy * ey + vz * ez) / r;
                        if (ap <= s.closeMin) continue;
                        const double W = 1.0 - r / h;
                        sw += W; sx += W * vx; sy += W * vy; sz += W * vz;
                    }
                }
        if (sw <= 0.0) return 0.0;
        return std::sqrt(sx * sx + sy * sy + sz * sz) / sw;
    }

    double beta(double v1) const { return v1 > s.onset ? s.betaC * (v1 - s.onset) * (v1 - s.onset) : 0.0; }

    void moveBubble(const MACWater3D& w3, Bubble& b, double dt) const {
        float fu, fv, fw;
        secondary::System::velocityAt(w3, b.x, b.y, b.z, fu, fv, fw);
        const double tau = std::max(1e-5, (double)b.tau);
        const double a = std::exp(-dt / tau);
        const double tu = fu, tv = fv + b.ut, tw = fw;
        // exact for a constant target over dt: v(t) = target + (v0 - target) e^(-t/tau); x moves by its integral
        const double k = tau * (1.0 - a);
        b.x += (float)(tu * dt + (b.u - tu) * k); b.y += (float)(tv * dt + (b.v - tv) * k); b.z += (float)(tw * dt + (b.w - tw) * k);
        b.u = (float)(tu + (b.u - tu) * a); b.v = (float)(tv + (b.v - tv) * a); b.w = (float)(tw + (b.w - tw) * a);
        keepOut(w3, b.x, b.y, b.z, b.u, b.v, b.w, b.r);
    }

    void surfaceAt(Surf& S, double t) {
        std::uniform_real_distribution<double> U01(1e-12, 1.0);
        const double sigma = s.foamLife / std::sqrt(3.14159265358979 / 2.0);
        S.surfaced = t;
        S.ttl = (float)(sigma * std::sqrt(-2.0 * std::log(U01(rng))));
    }

    // A bubble after its move: over the outlet wall it is no longer followed; at the 0.5-fill surface (its top), or in a cell
    // with no liquid particle (air for the solver too), it pops and floats as a surface bubble (same id); in a particle-free
    // pocket inside the water with no surface near, its air joins the pocket.  True: it is no longer a bubble.
    bool settleBubble(const MACWater3D& w3, Bubble& B, double t) {
        const int bi = std::clamp((int)(B.x / dx), 0, nx - 1), bj = std::clamp((int)(B.y / dx), 0, ny - 1), bk = std::clamp((int)(B.z / dx), 0, nz - 1);
        const bool dryCell = cnt[cellIndex(bi, bj, bk)] == 0;
        if (B.x > xTroughEnd) {
            bubbleRecs.push_back(BubbleRecord{B.id, 2.0f * B.r, B.born, -1.0, -1.0, B.maxDepth, 1, B.dunks, B.minGap}); ++bubblesLeft;
            return true;
        }
        if (dryCell || fillAt(w3, B.x, B.y + B.r, B.z) < 0.5f) {
            double ys = surfaceNear(w3, B.x, B.y, B.z, 3.0);
            if (ys < 0.0 && dryCell) {
                bubbleRecs.push_back(BubbleRecord{B.id, 2.0f * B.r, B.born, t, t, B.maxDepth, 4, B.dunks, B.minGap}); ++intoPockets;
                return true;
            }
            if (ys < 0.0) ys = B.y;
            Surf S{B.id, B.x, (float)ys, B.z, 0.0f, 0.0f, 0.0f, B.r, B.born, t, 0.0f, B.maxDepth, B.dunks, B.minGap};
            surfaceAt(S, t);
            surfs.push_back(S);
            ++popped; ++fPopped;
            return true;
        }
        const double ys = surfaceAbove(w3, B.x, B.y, B.z, 12.0);
        if (ys > 0.0) { B.maxDepth = std::max(B.maxDepth, (float)(ys - B.y)); depthMaxAll = std::max(depthMaxAll, B.maxDepth); }
        B.minGap = std::min(B.minGap, (float)(B.y - B.r - origin.y));   // the gap between the bubble's bottom and the floor
        gapMinAll = std::min(gapMinAll, B.minGap);
        return false;
    }

    // after a solver step: run every s.every steps (the caller syncs at the call: w3.syncHostAll())
    bool due() { return ++stepsSince >= s.every; }

    // One call: the state as the last step left it (w3 synced).  t = the solver's time now.
    void process(const MACWater3D& w3, double t, double msSyncNow) {
        const auto t0 = std::chrono::steady_clock::now();
        const double dt = t - tLast;
        stepsSince = 0;
        if (dt <= 0.0) return;
        buildIndex(w3);
        const std::size_t N = lean ? lean->size() / 8 : w3.particles.size();
        const auto t1 = std::chrono::steady_clock::now();
        msIndex += std::chrono::duration<double, std::milli>(t1 - t0).count();
        // ---- 1. the jets' entry into the pool: the local pool level, the falling jet above it, the closing sites
        struct Site { std::size_t q; float a; };
        std::vector<std::vector<Site>> ring(jets.size());
        std::vector<std::vector<std::size_t>> fallBand(jets.size());
        std::vector<double> level(jets.size(), -1.0);
        for (std::size_t jq = 0; jq < jets.size(); ++jq) {
            // the pool level just downstream of the jet's landing (out from under the falling jet): per column of the jet's band
            // over 60 mm from 2 jet radii + 4 mm past the ballistic landing point (from the last call's level and exit speed),
            // the top of the water standing on the floor (fill >= 0.5 from the floor up); the median
            Jet& J = jets[jq];
            std::vector<double> tops;
            const double land = J.uPrev * std::sqrt(2.0 * std::max(0.0, J.y - J.levelPrev) / g);
            const double xFrom = std::clamp(land + 2.0 * J.r + 0.004, 0.020, 0.140);
            const int k0 = std::max(0, (int)std::floor((J.z - J.r) / dx)), k1 = std::min(nz - 1, (int)std::floor((J.z + J.r) / dx));
            const int i0 = std::max(0, (int)std::floor((origin.x + xFrom) / dx)), i1 = std::min(nx - 1, (int)std::floor((origin.x + xFrom + 0.060) / dx));
            const int jFloor = std::clamp((int)std::floor(origin.y / dx), 0, ny - 1);
            for (int k = k0; k <= k1; ++k)
                for (int i = i0; i <= i1; ++i) {
                    int j = jFloor;
                    while (j < ny) { const std::size_t c = cellIndex(i, j, k); if (c < w3.solid.size() && w3.solid[c]) { ++j; continue; } break; }
                    int top = -1;
                    for (int jj = j; jj < ny; ++jj) {
                        const std::size_t c = cellIndex(i, jj, k);
                        if ((c < w3.solid.size() && w3.solid[c]) || fill[c] < 0.5f) break;
                        top = jj;
                    }
                    if (top < 0) continue;
                    tops.push_back((top + 1) * dx);
                }
            if (!tops.empty()) { std::nth_element(tops.begin(), tops.begin() + tops.size() / 2, tops.end()); level[jq] = tops[tops.size() / 2]; J.levelPrev = level[jq]; }
        }
        // the particles in parallel (read only): per thread the sites, the falling-jet band and the closing water outside the jets
        struct Part { std::vector<std::pair<int, Site>> ring; std::vector<std::pair<int, std::size_t>> fall; std::vector<CloseEvent> nonJet; long long nonJetN = 0; double maxA = 0.0; };
        const unsigned nt = (N < 20000 || threads <= 1) ? 1u : threads;
        std::vector<Part> parts(nt);
        auto scan = [&](unsigned ti, std::size_t qa, std::size_t qb) {
            Part& P = parts[ti];
            for (std::size_t q = qa; q < qb; ++q) {
                if (cellOf[q] == kNone) continue;
                const double sp2 = (double)pu[q] * pu[q] + (double)pv[q] * pv[q] + (double)pw[q] * pw[q];
                if (sp2 < 0.09) continue;   // 0.3 m/s: a closing pair always has one side this fast where a jet plunges
                const int i = (int)(px[q] / dx), j = (int)(py[q] / dx), k = (int)(pz[q] / dx);
                int jet = -1; double best = 1e9;
                if (px[q] - origin.x < s.jetMaxX)
                    for (std::size_t jq = 0; jq < jets.size(); ++jq) {
                        const double dzz = std::fabs(pz[q] - jets[jq].z);
                        if (dzz <= jets[jq].r + 2.0 * dx && dzz < best) { best = dzz; jet = (int)jq; }
                    }
                // the falling jet two jet radii above the pool (out of the impact's slowing)
                if (jet >= 0 && level[(std::size_t)jet] >= 0.0 && pv[q] < -0.2f && std::fabs(py[q] - (level[(std::size_t)jet] + 2.0 * jets[(std::size_t)jet].r)) <= dx)
                    P.fall.emplace_back(jet, q);
                if (!atSurface(w3, i, j, k)) continue;
                const double a = closingSpeed(q);
                if (jet < 0) {
                    if (waterCellsBelow(w3, i, j, k) >= s.pool) {
                        P.maxA = std::max(P.maxA, a);
                        if (a > s.siteMin) {
                            ++P.nonJetN;
                            P.nonJet.push_back(CloseEvent{t, (float)(1e3 * (px[q] - origin.x)), (float)(1e3 * (py[q] - origin.y)), (float)(1e3 * (pz[q] - origin.z)), (float)a});
                        }
                    }
                    continue;
                }
                if (a < s.siteMin) continue;
                if (waterCellsBelow(w3, i, j, k) < s.pool) continue;
                P.ring.emplace_back(jet, Site{q, (float)a});
            }
        };
        if (nt == 1) scan(0, 0, N);
        else {
            std::vector<std::thread> pool;
            for (unsigned ti = 0; ti < nt; ++ti) pool.emplace_back(scan, ti, N * ti / nt, N * (ti + 1) / nt);
            for (std::thread& th : pool) th.join();
        }
        long long nonJet = 0;
        for (Part& P : parts) {   // merged in thread order (the CPU run stays deterministic)
            for (auto& e : P.ring) ring[(std::size_t)e.first].push_back(e.second);
            for (auto& e : P.fall) fallBand[(std::size_t)e.first].push_back(e.second);
            nonJet += P.nonJetN;
            nonJetMaxA = std::max(nonJetMaxA, P.maxA);
            for (const CloseEvent& e : P.nonJet) nonJetTop.push_back(e);
        }
        std::sort(nonJetTop.begin(), nonJetTop.end(), [](const CloseEvent& A, const CloseEvent& B) { return A.a > B.a; });
        if (nonJetTop.size() > 6) nonJetTop.resize(6);
        nonJetFast += nonJet; if (nonJet > 0) ++nonJetFastCalls;
        const auto t2 = std::chrono::steady_clock::now();
        msJets += std::chrono::duration<double, std::milli>(t2 - t1).count();
        // ---- 2. the bubbles already in the water: move, pop
        for (std::size_t b = 0; b < bubbles.size();) {
            Bubble& B = bubbles[b];
            const int sub = std::max(1, (int)std::ceil(dt / 0.002));
            for (int st = 0; st < sub; ++st) moveBubble(w3, B, dt / sub);
            if (settleBubble(w3, B, t)) { bubbles[b] = bubbles.back(); bubbles.pop_back(); } else ++b;
        }
        // ---- 3. new bubbles: each jet's air volume over dt
        for (std::size_t jq = 0; jq < jets.size(); ++jq) {
            Jet& J = jets[jq];
            const double delivered = w3.emitterReport((int)jq).delivered;
            const double dQ = std::max(0.0, delivered - J.deliveredLast);
            J.deliveredLast = delivered;
            waterTotal += dQ; fWater += dQ; jf[jq].water += dQ;
            J.uPrev = (dQ / dt) / std::max(1e-12, J.area);   // the exit speed (for the next call's landing point)
            if (level[jq] >= 0.0) {   // the ballistic estimate (reported, not used): exit speed dQ / (dt x jet area), fall from the hole's centre
                const double U = J.uPrev;
                jf[jq].ballSum += std::sqrt(U * U + 2.0 * g * std::max(0.0, J.y - level[jq])); jf[jq].levelSum += level[jq] - origin.y; ++jf[jq].ballN;
            }
            double v1 = -1.0;   // V1: the falling jet's speed carried down to the pool, the median
            if (!fallBand[jq].empty()) {
                std::vector<double> raw, cor;
                for (std::size_t q : fallBand[jq]) {
                    const double s2 = (double)pu[q] * pu[q] + (double)pv[q] * pv[q] + (double)pw[q] * pw[q];
                    raw.push_back(std::sqrt(s2));
                    cor.push_back(std::sqrt(s2 + 2.0 * g * std::max(0.0, (double)py[q] - level[jq])));
                }
                std::nth_element(raw.begin(), raw.begin() + raw.size() / 2, raw.end());
                std::nth_element(cor.begin(), cor.begin() + cor.size() / 2, cor.end());
                v1 = cor[cor.size() / 2];
                jf[jq].fallSum += raw[raw.size() / 2]; ++jf[jq].fallN;
                jf[jq].vSum += v1; ++jf[jq].vN;
            }
            std::vector<Site>& R = ring[jq];
            jf[jq].ring += (long long)R.size();
            if (!R.empty()) {
                std::vector<float> as;
                for (const Site& st : R) as.push_back(st.a);
                std::nth_element(as.begin(), as.begin() + as.size() / 2, as.end());
                jf[jq].closeSum += as[as.size() / 2]; ++jf[jq].closeN;
            }
            if (R.empty() || v1 < 0.0) continue;   // no pool under the jet's entry, or no free jet above it: no air
            const double air = beta(v1) * dQ;
            if (air <= 0.0) continue;
            airTotal += air; fAir += air; jf[jq].air += air;
            airWhileEntraining += air; waterWhileEntraining += dQ;
            if (tFirstAir < 0.0) tFirstAir = t;
            tLastAir = t;
            J.carry += air;
            double wsum = 0.0;
            for (const Site& st : R) wsum += st.a;
            std::uniform_real_distribution<double> U01(0.0, 1.0);
            while (true) {
                const double vol = 3.14159265358979 / 6.0 * J.nextD * J.nextD * J.nextD;
                if (J.carry < vol) break;
                J.carry -= vol;
                airEmitted += vol;
                double pick = U01(rng) * wsum;
                std::size_t si = 0;
                for (; si + 1 < R.size(); ++si) { pick -= R[si].a; if (pick <= 0.0) break; }
                const std::size_t q = R[si].q;
                const double sp = std::sqrt((double)pu[q] * pu[q] + (double)pv[q] * pv[q] + (double)pw[q] * pw[q]);
                Bubble B{};
                B.id = nextId++;
                B.r = (float)(0.5 * J.nextD);
                B.ut = (float)riseSpeed(J.nextD);
                B.tau = (float)(kCA * B.ut / g);
                const double jx = (U01(rng) - 0.5) * spacing, jy = (U01(rng) - 0.5) * spacing, jz = (U01(rng) - 0.5) * spacing;
                const double off = sp > 1e-6 ? (double)B.r / sp : 0.0;
                B.x = (float)(px[q] + pu[q] * off + jx); B.y = (float)(py[q] + pv[q] * off + jy); B.z = (float)(pz[q] + pw[q] * off + jz);
                B.u = pu[q]; B.v = pv[q]; B.w = pw[q];
                const double tau = U01(rng) * dt;   // born tau before now
                B.born = t - tau;
                keepOut(w3, B.x, B.y, B.z, B.u, B.v, B.w, B.r);
                if (tau > 0.0) moveBubble(w3, B, tau);
                emittedD.push_back((float)J.nextD);
                ++spawned; ++fSpawned;
                if (!settleBubble(w3, B, t)) bubbles.push_back(B);   // the same rules as every bubble (it may surface at once)
                J.nextD = drawDiameter();
            }
        }
        // ---- 4. surface bubbles: float with the water under them, burst; dragged under again or lost
        for (std::size_t a = 0; a < surfs.size();) {
            Surf& S = surfs[a];
            float fu, fv, fw;
            secondary::System::velocityAt(w3, S.x, S.y - S.r, S.z, fu, fv, fw);
            S.u = fu; S.w = fw;
            const float oy = S.y;
            S.x += (float)(fu * dt); S.z += (float)(fw * dt);
            float du = 0.0f, dv = 0.0f, dw = 0.0f;
            keepOut(w3, S.x, S.y, S.z, du, dv, dw, S.r);
            S.ttl -= (float)dt;
            int endCode = -1;   // 0 burst, 1 over the outlet wall, 3 no water near it any more
            bool dunk = false;
            const double ys = surfaceNear(w3, S.x, S.y, S.z, 3.0);
            if (S.x > xTroughEnd) endCode = 1;
            else if (ys >= 0.0) { S.y = (float)ys; S.v = (float)((S.y - oy) / dt); }
            else if (fillAt(w3, S.x, S.y + S.r, S.z) >= 0.5f &&
                     cnt[cellIndex(std::clamp((int)(S.x / dx), 0, nx - 1), std::clamp((int)(S.y / dx), 0, ny - 1), std::clamp((int)(S.z / dx), 0, nz - 1))] > 0)
                dunk = true;   // the water closed over it (and its cell holds water)
            else endCode = 3;
            if (endCode < 0 && !dunk && S.ttl <= 0.0f) endCode = 0;
            if (dunk) {   // a bubble again, same id (the jets drag surface bubbles near them back under)
                Bubble B{};
                B.id = S.id; B.x = S.x; B.y = S.y; B.z = S.z; B.u = fu; B.v = fv; B.w = fw; B.r = S.r;
                B.ut = (float)riseSpeed(2.0 * S.r); B.tau = (float)(kCA * B.ut / g); B.born = S.born; B.maxDepth = S.maxDepth; B.dunks = S.dunks + 1; B.minGap = S.minGap;
                bubbles.push_back(B);
                ++dunked;
                surfs[a] = surfs.back(); surfs.pop_back();
                continue;
            }
            if (endCode == 0) { ++burst; ++fBurst; } else if (endCode > 0) ++surfsLost;
            if (endCode >= 0) {
                bubbleRecs.push_back(BubbleRecord{S.id, 2.0f * S.r, S.born, S.surfaced, t, S.maxDepth, endCode, S.dunks, S.minGap});
                surfs[a] = surfs.back(); surfs.pop_back();
            } else ++a;
        }
        const auto t3 = std::chrono::steady_clock::now();
        msBubbles += std::chrono::duration<double, std::milli>(t3 - t2).count();
        // ---- 5. drops: the simulator's own water that has left the body
        if (inDrop.size() != N) inDrop.assign(N, 0); else std::fill(inDrop.begin(), inDrop.end(), 0);
        if (s.drops) findDrops(w3, t, dt);
        msDrops += msSince(t3);
        ++calls; ++fCalls;
        const double ms = msSince(t0) + msSyncNow;
        msTotal += ms; msSync += msSyncNow; fMs += ms;
        tLast = t;
    }

    void findDrops(const MACWater3D& w3, double t, double dt) {
        const std::size_t nc = (std::size_t)nx * ny * nz, N = cellOf.size();
        // block sums of the counts over B x B x B cells (separable; B = 2 blockHalf + 1: 3 at 2 mm, plan step 55)
        std::vector<uint32_t> a(cnt), b(nc, 0);
        const int hb = std::max(1, s.blockHalf);
        auto pass = [&](const std::vector<uint32_t>& src, std::vector<uint32_t>& dst, int axis) {
            const std::size_t stride = axis == 0 ? 1 : (axis == 1 ? (std::size_t)nx : (std::size_t)nx * ny);
            const int n = axis == 0 ? nx : (axis == 1 ? ny : nz);
            auto slab = [&](int k0, int k1) {
                for (int k = k0; k < k1; ++k)
                    for (int j = 0; j < ny; ++j) {
                        const std::size_t row = cellIndex(0, j, k);
                        for (int i = 0; i < nx; ++i) {
                            const std::size_t c = row + (std::size_t)i;
                            const int p = axis == 0 ? i : (axis == 1 ? j : k);
                            uint32_t v = src[c];
                            for (int d = 1; d <= hb; ++d) {
                                if (p - d >= 0) v += src[c - (std::size_t)d * stride];
                                if (p + d < n) v += src[c + (std::size_t)d * stride];
                            }
                            dst[c] = v;
                        }
                    }
            };
            if (threads <= 1 || nz < 8) { slab(0, nz); return; }   // integer sums: the same in any order
            std::vector<std::thread> pool;
            for (unsigned t = 0; t < threads; ++t)
                pool.emplace_back(slab, (int)((long long)nz * t / threads), (int)((long long)nz * (t + 1) / threads));
            for (std::thread& th : pool) th.join();
        };
        pass(a, b, 0); pass(b, a, 1); pass(a, b, 2);
        const int bw = 2 * hb + 1;   // the limit: the 2 mm rule's 3 particles per cell of a 27-cell block, at the block's size
        const uint32_t limit = (uint32_t)std::lround(3.0 * ppc * (double)(bw * bw * bw) / 27.0);
        std::vector<std::size_t> cand;
        std::vector<int32_t> candOf(N, -1);
        for (std::size_t q = 0; q < N; ++q)
            if (cellOf[q] != kNone && b[cellOf[q]] < limit) { candOf[q] = (int32_t)cand.size(); cand.push_back(q); }
        // union-find over the candidates linked within L; a candidate with a non-candidate (the body) within the attach
        // distance (one cell) belongs to the body: a drop is at least one cell clear of the body
        const double L = s.linkSpacings * spacing, L2 = L * L;
        const double A2 = std::min(s.attachSpacings * spacing, dx) * std::min(s.attachSpacings * spacing, dx);
        std::vector<int> parent(cand.size());
        std::vector<uint8_t> attached(cand.size(), 0);
        for (std::size_t c = 0; c < cand.size(); ++c) parent[c] = (int)c;
        auto findRoot = [&](int x) { while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; } return x; };
        for (std::size_t c = 0; c < cand.size(); ++c) {
            const std::size_t q = cand[c];
            const int ci = (int)(px[q] / dx), cj = (int)(py[q] / dx), ck = (int)(pz[q] / dx);
            for (int k = std::max(0, ck - 1); k <= std::min(nz - 1, ck + 1); ++k)
                for (int j = std::max(0, cj - 1); j <= std::min(ny - 1, cj + 1); ++j)
                    for (int i = std::max(0, ci - 1); i <= std::min(nx - 1, ci + 1); ++i) {
                        const std::size_t cc = cellIndex(i, j, k);
                        for (uint32_t tt = cellStart[cc]; tt < cellStart[cc + 1]; ++tt) {
                            const uint32_t m = order[tt];
                            if ((std::size_t)m == q) continue;
                            const double ex = px[q] - px[m], ey = py[q] - py[m], ez = pz[q] - pz[m];
                            const double d2 = ex * ex + ey * ey + ez * ez;
                            if (candOf[m] < 0) { if (d2 < A2) attached[c] = 1; continue; }
                            if (d2 >= L2) continue;
                            const int ra = findRoot((int)c), rb = findRoot(candOf[m]);
                            if (ra != rb) parent[ra] = rb;
                        }
                    }
        }
        // the groups
        struct Group { int n = 0; double x = 0, y = 0, z = 0, u = 0, v = 0, w = 0; bool attached = false; std::vector<std::size_t> members; };
        std::vector<int> rootGroup(cand.size(), -1);
        std::vector<Group> groups;
        for (std::size_t c = 0; c < cand.size(); ++c) {
            const int r = findRoot((int)c);
            if (rootGroup[r] < 0) { rootGroup[r] = (int)groups.size(); groups.emplace_back(); }
            Group& G = groups[(std::size_t)rootGroup[r]];
            const std::size_t q = cand[c];
            ++G.n; G.x += px[q]; G.y += py[q]; G.z += pz[q]; G.u += pu[q]; G.v += pv[q]; G.w += pw[q];
            if (attached[c]) G.attached = true;
            G.members.push_back(q);
        }
        std::vector<int> keep;
        for (std::size_t gi = 0; gi < groups.size(); ++gi) {
            Group& G = groups[gi];
            if (G.attached || G.n > s.dropMax) continue;
            double clear = 1e9;
            for (std::size_t q : G.members) clear = std::min(clear, solidDist(w3, px[q], py[q], pz[q]));
            if (clear <= s.dropClear * dx) continue;
            G.x /= G.n; G.y /= G.n; G.z /= G.n; G.u /= G.n; G.v /= G.n; G.w /= G.n;
            keep.push_back((int)gi);
        }
        // follow: match the groups with the tracked groups by the predicted centroid (gravity included)
        for (Drop& D : drops) D.matched = false;
        struct Pair { double d; int g; int dr; };
        std::vector<Pair> pairs;
        for (std::size_t di = 0; di < drops.size(); ++di) {
            const Drop& D = drops[di];
            const double qx = D.sx + D.su * dt, qy = D.sy + D.sv * dt - 0.5 * g * dt * dt, qz = D.sz + D.sw * dt;
            const double sp = std::sqrt((double)D.su * D.su + (double)D.sv * D.sv + (double)D.sw * D.sw);
            const double R = std::max(1.5e-3, 0.5 * sp * dt + 0.5e-3);
            for (int gi : keep) {
                const Group& G = groups[(std::size_t)gi];
                const double d = std::sqrt((G.x - qx) * (G.x - qx) + (G.y - qy) * (G.y - qy) + (G.z - qz) * (G.z - qz));
                if (d < R) pairs.push_back(Pair{d, gi, (int)di});
            }
        }
        std::sort(pairs.begin(), pairs.end(), [](const Pair& A, const Pair& B) { return A.d < B.d; });
        std::vector<int> groupDrop(groups.size(), -1);
        for (const Pair& P : pairs) {
            if (groupDrop[(std::size_t)P.g] >= 0 || drops[(std::size_t)P.dr].matched) continue;
            groupDrop[(std::size_t)P.g] = P.dr; drops[(std::size_t)P.dr].matched = true;
        }
        // the tracked groups that ended (the simulator has the water back in the body or on a solid)
        std::vector<Drop> next;
        next.reserve(drops.size() + keep.size());
        std::vector<int> remap(drops.size(), -1);
        for (std::size_t di = 0; di < drops.size(); ++di) {
            Drop& D = drops[di];
            if (!D.matched) {
                if (D.confirmed) {
                    const int left = (D.sx > xTroughEnd || (w3.params.openTop && D.sy > origin.y + 0.001 * Water3DSetup::kRigHeightMM)) ? 1 : 0;
                    dropRecs.push_back(DropRecord{D.id, D.born, t, D.nMax, D.rMax, D.topY, (float)(D.sx + D.ox - origin.x), (float)(D.sy + D.oy - origin.y), D.bx, D.by, D.bz, left});
                    ++dropsEnded; ++fDropsEnded; dropsLeftTrough += left;
                } else ++detachShort;
                continue;
            }
            remap[di] = (int)next.size();
            next.push_back(D);
        }
        for (int gi : keep) {
            const Group& G = groups[(std::size_t)gi];
            Drop* D = nullptr;
            if (groupDrop[(std::size_t)gi] >= 0 && remap[(std::size_t)groupDrop[(std::size_t)gi]] >= 0) D = &next[(std::size_t)remap[(std::size_t)groupDrop[(std::size_t)gi]]];
            const float r = (float)std::cbrt(3.0 * G.n * Vp / (4.0 * 3.14159265358979));
            if (D == nullptr) {
                Drop Nw{};
                Nw.id = 0;
                Nw.sx = (float)G.x; Nw.sy = (float)G.y; Nw.sz = (float)G.z; Nw.su = (float)G.u; Nw.sv = (float)G.v; Nw.sw = (float)G.w;
                Nw.r = r; Nw.rMax = r; Nw.n = G.n; Nw.nMax = G.n; Nw.born = t; Nw.topY = (float)(G.y - origin.y);
                Nw.bx = (float)(G.x - origin.x); Nw.by = (float)(G.y - origin.y); Nw.bz = (float)(G.z - origin.z);
                Nw.calls = 1; Nw.confirmed = false; Nw.matched = true;
                next.push_back(Nw);
                D = &next.back();
            } else {
                D->sx = (float)G.x; D->sy = (float)G.y; D->sz = (float)G.z; D->su = (float)G.u; D->sv = (float)G.v; D->sw = (float)G.w;
                D->r = r; D->rMax = std::max(D->rMax, r); D->n = G.n; D->nMax = std::max(D->nMax, G.n);
                D->topY = std::max(D->topY, (float)(G.y - origin.y));
                ++D->calls;
                // the air drag the solver lacks, on the drop's true velocity (the simulator's plus the offset), from its first call
                const double vx = D->su + D->ou, vy = D->sv + D->ov, vz = D->sw + D->ow;
                const double sp = std::sqrt(vx * vx + vy * vy + vz * vz);
                if (sp > 1e-6) {
                    const double Re = kRhoA * sp * 2.0 * D->r / kMuA;
                    const double cd = 24.0 / Re * (1.0 + 0.15 * std::pow(Re, 0.687));
                    const double k = 0.375 * cd * (kRhoA / kRhoW) * sp / D->r;
                    D->ou -= (float)(k * vx * dt); D->ov -= (float)(k * vy * dt); D->ow -= (float)(k * vz * dt);
                }
                D->ox += (float)(D->ou * dt); D->oy += (float)(D->ov * dt); D->oz += (float)(D->ow * dt);
            }
            if (!D->confirmed && D->calls >= s.dropConfirm) { D->confirmed = true; D->id = nextId++; ++dropsMade; ++fDropsNew; }
            if (D->confirmed) for (std::size_t q : G.members) inDrop[q] = 1;
        }
        drops.swap(next);
    }

    // the frame's table row; resets the frame counters.  Checks: bubbles whose centre lies inside an SDF solid or a box wall,
    // and bubbles in a cell holding no liquid particle (a dry cell); both must stay 0
    long long inSolidMax = 0, dryMax = 0;
    void frameRow(const MACWater3D& w3, int frame, double t) {
        if (!csv) return;
        std::vector<float> depths;
        double dsum = 0.0;
        long long inSolid = 0, dry = 0;
        double gapNow = 1e9;
        for (const Bubble& B : bubbles) {
            depths.push_back(B.maxDepth); dsum += 2.0 * B.r;
            gapNow = std::min(gapNow, (double)(B.y - B.r - origin.y));
            if (solidDist(w3, B.x, B.y, B.z) < 0.0) ++inSolid;
            const int i = std::clamp((int)(B.x / dx), 0, nx - 1), j = std::clamp((int)(B.y / dx), 0, ny - 1), k = std::clamp((int)(B.z / dx), 0, nz - 1);
            if (!cnt.empty() && cnt[cellIndex(i, j, k)] == 0) ++dry;
        }
        inSolidMax = std::max(inSolidMax, inSolid); dryMax = std::max(dryMax, dry);
        float dmax = 0.0f, d90 = 0.0f;
        if (!depths.empty()) {
            std::sort(depths.begin(), depths.end());
            dmax = depths.back(); d90 = depths[(std::size_t)std::min(depths.size() - 1, (std::size_t)(0.9 * depths.size()))];
        }
        long long dp = 0, dn = 0;
        for (const Drop& D : drops) if (D.confirmed) { dp += D.n; ++dn; }
        std::fprintf(csv, "%d,%.6f,%lld,%zu,%zu,%lld,%lld,%.6f,%lld,%lld,%lld,%lld,%lld,%.6e,%.6e,%.6e,%.4f,%.4f,%.4f,%.2f,%lld,%lld,%lld,%.3f", frame, t, fCalls, bubbles.size(), surfs.size(),
                     dn, dp, 1e6 * dp * Vp, fSpawned, fPopped, fBurst, fDropsNew, fDropsEnded, 1e6 * fAir, 1e6 * fWater, fWater > 0 ? fAir / fWater : 0.0,
                     1e3 * dmax, 1e3 * d90, bubbles.empty() ? 0.0 : 1e3 * dsum / bubbles.size(), fMs, liquidN, inSolid, dry, gapNow < 1e8 ? 1e3 * gapNow : -1.0);
        for (std::size_t q = 0; q < jets.size(); ++q) {
            const JetFrameStats& J = jf[q];
            std::fprintf(csv, ",%.4f,%.4f,%.4f,%.4f,%.2f,%.1f,%.3e", J.vN ? J.vSum / J.vN : -1.0, J.ballN ? J.ballSum / J.ballN : -1.0, J.fallN ? J.fallSum / J.fallN : -1.0,
                         J.closeN ? J.closeSum / J.closeN : -1.0, J.ballN ? 1e3 * J.levelSum / J.ballN : -1.0, fCalls ? (double)J.ring / fCalls : 0.0,
                         J.water > 0 ? J.air / J.water : 0.0);
        }
        std::fprintf(csv, "\n");
        std::fflush(csv);
        jf.assign(jets.size(), JetFrameStats{});
        fSpawned = fPopped = fBurst = fDropsNew = fDropsEnded = fCalls = 0;
        fAir = fWater = fMs = 0.0;
    }

    // the export: one row per particle (see the header)
    struct Row { uint32_t id; uint8_t kind, nsim; uint16_t pad; float x, y, z, u, v, w, r, age; };
    static_assert(sizeof(Row) == 40, "Row layout");
    std::vector<Row> rows(double t) const {
        std::vector<Row> out;
        out.reserve(bubbles.size() + surfs.size() + drops.size());
        for (const Bubble& B : bubbles) out.push_back(Row{B.id, 0, 0, 0, B.x, B.y, B.z, B.u, B.v, B.w, B.r, (float)(t - B.born)});
        for (const Surf& S : surfs) out.push_back(Row{S.id, 1, 0, 0, S.x, S.y, S.z, S.u, S.v, S.w, S.r, (float)(t - S.born)});
        for (const Drop& D : drops)
            if (D.confirmed)
                out.push_back(Row{D.id, 2, (uint8_t)std::min(255, D.n), 0, D.sx + D.ox, D.sy + D.oy, D.sz + D.oz, D.su + D.ou, D.sv + D.ov, D.sw + D.ow, D.r, (float)(t - D.born)});
        return out;
    }
    static const char* descr() {
        return "[('id', '<u4'), ('kind', '|u1'), ('nsim', '|u1'), ('pad', '<u2'), ('x', '<f4'), ('y', '<f4'), ('z', '<f4'), "
               "('u', '<f4'), ('v', '<f4'), ('w', '<f4'), ('radius', '<f4'), ('age', '<f4')]";
    }
    // a structured .npy (version 1.0; the header padded to a multiple of 64 bytes)
    static long long writeRows(const std::filesystem::path& path, const std::vector<Row>& r) {
        std::string h = std::string("{'descr': ") + descr() + ", 'fortran_order': False, 'shape': (" + std::to_string(r.size()) + ",), }";
        const std::size_t total = 10 + h.size() + 1;
        const std::size_t padTo = (total + 63) / 64 * 64;
        h.append(padTo - total, ' ');
        h.push_back('\n');
        FILE* f = std::fopen(path.string().c_str(), "wb");
        if (!f) return 0;
        const unsigned char magic[10] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0, (unsigned char)(h.size() & 0xff), (unsigned char)((h.size() >> 8) & 0xff)};
        bool ok = std::fwrite(magic, 1, 10, f) == 10 && std::fwrite(h.data(), 1, h.size(), f) == h.size();
        if (!r.empty()) ok = ok && std::fwrite(r.data(), sizeof(Row), r.size(), f) == r.size();
        ok = (std::fclose(f) == 0) && ok;
        return ok ? (long long)(10 + h.size() + r.size() * sizeof(Row)) : 0;
    }

    static double pct(std::vector<double> v, double q) {
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        return v[(std::size_t)std::min(v.size() - 1, (std::size_t)(q * v.size()))];
    }

    // the summary lines and the per-particle tables
    void finish(const std::filesystem::path& out, double tEnd) {
        if (csv) { std::fclose(csv); csv = nullptr; }
        // whatever is still alive enters the tables as "run over"
        for (const Bubble& B : bubbles) bubbleRecs.push_back(BubbleRecord{B.id, 2.0f * B.r, B.born, -1.0, -1.0, B.maxDepth, 2, B.dunks, B.minGap});
        for (const Surf& S : surfs) bubbleRecs.push_back(BubbleRecord{S.id, 2.0f * S.r, S.born, S.surfaced, -1.0, S.maxDepth, 2, S.dunks, S.minGap});
        long long aliveDrops = 0;
        for (const Drop& D : drops)
            if (D.confirmed) { ++aliveDrops; dropRecs.push_back(DropRecord{D.id, D.born, -1.0, D.nMax, D.rMax, D.topY, (float)(D.sx + D.ox - origin.x), (float)(D.sy + D.oy - origin.y), D.bx, D.by, D.bz, 0}); }
        if (FILE* f = std::fopen((out / "secondary_full_bubbles.csv").string().c_str(), "wb")) {
            std::fprintf(f, "id,d_mm,born_s,popped_s,burst_s,max_depth_mm,min_floor_gap_mm,dunks,end\n");
            for (const BubbleRecord& r : bubbleRecs)
                std::fprintf(f, "%u,%.4f,%.5f,%.5f,%.5f,%.3f,%.3f,%d,%s\n", r.id, 1e3 * r.d, r.born, r.popped, r.burst, 1e3 * r.maxDepth,
                             r.minGap < 1e8f ? 1e3 * r.minGap : -1.0, r.dunks,
                             r.end == 0 ? "burst" : (r.end == 1 ? "left" : (r.end == 2 ? "run_over" : (r.end == 3 ? "lost" : "pocket"))));
            std::fclose(f);
        }
        if (FILE* f = std::fopen((out / "secondary_full_drops.csv").string().c_str(), "wb")) {
            std::fprintf(f, "id,born_s,ended_s,flight_s,n_max,r_max_mm,top_mm,born_x_mm,born_y_mm,born_z_mm,end_x_mm,end_y_mm,left_trough\n");
            for (const DropRecord& r : dropRecs)
                std::fprintf(f, "%u,%.5f,%.5f,%.5f,%d,%.4f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%d\n", r.id, r.born, r.ended, r.ended >= 0 ? r.ended - r.born : -1.0, r.nMax, 1e3 * r.rMax,
                             1e3 * r.topY, 1e3 * r.bx, 1e3 * r.by, 1e3 * r.bz, 1e3 * r.endX, 1e3 * r.endY, r.left);
            std::fclose(f);
        }
        std::vector<double> inWater, onSurf, flights, drSizes, dd, gaps;
        for (const BubbleRecord& r : bubbleRecs) {
            if (r.popped >= 0.0) inWater.push_back(r.popped - r.born);
            if (r.burst >= 0.0 && r.popped >= 0.0 && r.end == 0) onSurf.push_back(r.burst - r.popped);
            dd.push_back(r.maxDepth);
            if (r.minGap < 1e8f) gaps.push_back(r.minGap);
        }
        for (const DropRecord& r : dropRecs) { if (r.ended >= 0.0) flights.push_back(r.ended - r.born); drSizes.push_back(2.0 * r.rMax); }
        std::vector<double> ed(emittedD.begin(), emittedD.end());
        const double c = calls > 0 ? (double)calls : 1.0;
        std::printf("RIG_SECONDARY_FULL look_only=1 one_way=1 calls=%lld ms_per_call=%.2f (sync %.2f index %.2f jets %.2f bubbles %.2f drops %.2f) bubbles_made=%lld popped=%lld "
                    "burst=%lld dragged_under=%lld into_pockets=%lld bubbles_left=%lld surface_lost=%lld alive_end=%zu/%zu/%lld air_m3=%.4e air_emitted_m3=%.4e water_m3=%.4e air_over_water=%.3e "
                    "air_over_water_while_entraining=%.3e air_from_s=%.3f air_to_s=%.3f\n",
                    calls, msTotal / c, msSync / c, msIndex / c, msJets / c, msBubbles / c, msDrops / c, spawned, popped, burst, dunked, intoPockets, bubblesLeft, surfsLost,
                    bubbles.size(), surfs.size(), aliveDrops, airTotal, airEmitted, waterTotal, waterTotal > 0 ? airTotal / waterTotal : 0.0,
                    waterWhileEntraining > 0 ? airWhileEntraining / waterWhileEntraining : 0.0, tFirstAir, tLastAir);
        std::printf("RIG_SECONDARY_FULL_BUBBLES d_mm_p10/p50/p90/max=%.3f/%.3f/%.3f/%.3f life_in_water_s_p50/p90/max=%.3f/%.3f/%.3f surface_life_s_mean/p50/p90=%.3f/%.3f/%.3f "
                    "max_depth_mm_p50/p90/max=%.2f/%.2f/%.2f floor_gap_mm_p10/p50/min=%.2f/%.2f/%.2f within_1mm_of_floor=%lld\n",
                    1e3 * pct(ed, 0.1), 1e3 * pct(ed, 0.5), 1e3 * pct(ed, 0.9), ed.empty() ? 0.0 : 1e3 * *std::max_element(ed.begin(), ed.end()),
                    pct(inWater, 0.5), pct(inWater, 0.9), inWater.empty() ? 0.0 : *std::max_element(inWater.begin(), inWater.end()),
                    onSurf.empty() ? 0.0 : std::accumulate(onSurf.begin(), onSurf.end(), 0.0) / onSurf.size(), pct(onSurf, 0.5), pct(onSurf, 0.9),
                    1e3 * pct(dd, 0.5), 1e3 * pct(dd, 0.9), 1e3 * depthMaxAll, 1e3 * pct(gaps, 0.1), 1e3 * pct(gaps, 0.5), gaps.empty() ? 0.0 : 1e3 * *std::min_element(gaps.begin(), gaps.end()),
                    (long long)std::count_if(gaps.begin(), gaps.end(), [](double gp) { return gp < 1e-3; }));
        std::printf("RIG_SECONDARY_FULL_DROPS made=%lld ended=%lld left_trough=%lld alive_end=%lld short_detachments=%lld flight_s_p50/p90/max=%.4f/%.4f/%.4f d_mm_p50/p90/max=%.3f/%.3f/%.3f t_end=%.3f\n",
                    dropsMade, dropsEnded, dropsLeftTrough, aliveDrops, detachShort, pct(flights, 0.5), pct(flights, 0.9),
                    flights.empty() ? 0.0 : *std::max_element(flights.begin(), flights.end()), 1e3 * pct(drSizes, 0.5), 1e3 * pct(drSizes, 0.9),
                    drSizes.empty() ? 0.0 : 1e3 * *std::max_element(drSizes.begin(), drSizes.end()), tEnd);
        std::printf("RIG_SECONDARY_FULL_CHECKS bubbles_in_solid_max=%lld bubbles_in_dry_cells_max=%lld (per frame; must be 0)\n", inSolidMax, dryMax);
        std::printf("RIG_SECONDARY_FULL_NONJET closing_sites=%lld calls=%lld max_closing_m_s=%.3f", nonJetFast, nonJetFastCalls, nonJetMaxA);
        for (const CloseEvent& e : nonJetTop) std::printf(" [t=%.3f x=%.0f y=%.0f z=%.0f A=%.3f]", e.t, e.x, e.y, e.z, e.a);
        std::printf("\n");
    }
};

}  // namespace secfull
