// Solid audit (--solid-audit; 2026-11-19).  Included by water3d_benchmark.cpp
// after the thin-layer tests.  Written after a user, pouring by hand in the
// viewer, saw water "pushed away" from a glass, water in a glass that never
// calmed, water vanishing from a nearly full glass, water inside a pipe poured
// on from above, and water that disappeared at a tilted box and appeared
// elsewhere, while every solid test passed.  The audit runs the viewer's own
// setup (64 x 64 x 48 cells in a 1 m box, the viewer's time step rule with its
// 20 ms cap, the solids of MACWater3D::solidPreset, the default nozzle or the
// brush's sphere source) and follows EVERY particle:
//
//   identity   the particle's `age` carries an integer id (the solver only
//              counts age up; the audit rewrites it after every step and
//              sends the particles back to the device)
//   region     glass: inside (r under the middle of the wall, below the rim),
//              above the rim (the only way in or out), outside; pipe: bore,
//              beyond the ends, outside; sphere and box: one region
//   crossings  inside <-> outside between two steps without passing above the
//              rim / beyond an end = through the wall
//   tunnels    the straight line between two steps' positions goes deeper
//              than half a cell into the solid (any shape)
//   jumps      moved further in a step than 2 cells + 2 x its speed x dt (a
//              relocation, not a flow)
//   deleted    ids that are gone: thinned by the reseeding, left through an
//              open top, or other (dropped by a routine that keeps no count)
//   created    new ids: at the nozzle, by the brush, by the reseeding
//   volume     particles x particle volume against start + delivered
//
// Options (all optional):
//   --audit-solid glass|pipe|sphere|box|none      the viewer's preset
//   --audit-container sdf|staircase|square        glass only: as SDF (default),
//              the same glass as voxel solids, or a square voxel cup of the
//              same floor area and height aligned with the grid
//   --audit-source nozzle|brush|none
//   --audit-pos X,Y,Z        source position as fractions of the tank interior
//                            (default 0.5,0.85,0.5: the viewer's nozzle)
//   --audit-lps Q --audit-mm D   nozzle flow and diameter (default: the
//                            viewer's automatic nozzle, 5 cells across, 1 m/s)
//   --audit-brush-radius F   brush radius as a fraction of the shortest grid
//                            side (viewer: 0.06)   --audit-brush-vel U,V,W
//   --audit-pour S           the source runs for S seconds (default 4)
//   --audit-time S --audit-every S
//   --audit-dtcap S --audit-cfl C --audit-dtmin S   (viewer: 0.02, 0.9, 0.001)
//   --audit-pool CELLS       a layer of that depth on the tank floor at start
//   --audit-fill F           the glass (bore) filled to fraction F at start
//   --audit-kick U,V,W       velocity of the seeded liquid
//   --audit-grid NX,NY,NZ --audit-box M   (default 64,64,48 and 1)
//   --audit-open-top 0|1
//   --audit-set k=v,...      parameter switches (as --thin-set); twophase=1 runs the two-phase solver, with it
//                            bump=0 (no bumping), pocket=0 (no pocket volume constraint), aircap=V (m/s), sigma=S (N/m)
//   --audit-events N         print the first N events of each kind
//   --audit-profile 1        radial profile at the end (glass: depth and speed
//                            against the distance from the axis)
//   --audit-map 1            rms speed map of the liquid inside, last quarter
//   --audit-tp 1             two-phase diagnosis (2026-11-19; with --audit-set twophase=1): per step the fastest
//                            face of the liquid and of the air field and where it lies (AUDIT_TP, AUDIT_TP_CLASS),
//                            steps per simulated second as run and as the particles alone would need
//                            (AUDIT_TP_SUM), a slice through the glass every second (AUDIT_TP_SLICE) and the
//                            cells under its water that are air without holding air (AUDIT_TP_HOLES);
//                            --audit-tp-every N probes every Nth step (it downloads the whole state),
//                            --audit-tp-from S starts it at simulated time S
//   --audit-div 1            at the end: the largest divergence the viewer's "Divergence" field shows in liquid
//                            cut cells and in whole liquid cells away from the solid (AUDIT_DIV)
//   --audit-energy 1         every sample: the liquid's kinetic and potential energy and, on the CPU, the mean
//                            power of each stage of the step on the liquid (AUDIT_ENERGY; MACWater3D::EnergyAudit)
//   --audit-map 1 on a glass also prints AUDIT_FLOW: the share of the kinetic energy carried by the flow averaged
//                            over the last quarter and about the glass's axis (in the r-y plane / swirl).  With it
//                            the leftover motion after a pour was found to be a rotation (2026-11-19).
//   --audit-break sticky     experiment: faces closed by an SDF solid held at zero (wall friction of one cell)
//   --audit-display 1        every sample: the liquid in the air that the viewer's
//                            surface shows, and that it draws as drops (AUDIT_DISPLAY)
//   --audit-dump FILE        particles at the end (tank metres, id, region)
// ===========================================================================

#include <unordered_map>
#include <numeric>

struct AuditCase {
    std::string solid = "glass";
    std::string container = "sdf";
    std::string source = "nozzle";
    float pos[3] = {0.5f, 0.85f, 0.5f};
    float lps = -1.0f, mm = -1.0f;
    float brushRadius = 0.06f;
    float brushVel[3] = {0.0f, 0.0f, 0.0f};
    double pour = 4.0, simTime = 8.0, every = 0.5;
    float dtCap = 0.02f, cfl = 0.9f, dtMin = 0.001f;
    float pool = 0.0f, fill = 0.0f;
    float kick[3] = {0.0f, 0.0f, 0.0f};
    int nx = 64, ny = 64, nz = 48;
    float box = 1.0f;
    bool openTop = false;
    bool gpu = true;
    std::map<std::string, float> set;
    int events = 0;
    bool profile = false, map = false, quiet = false, holes = false;
    float spike = 12.0f;   // --audit-spike: with --audit-holes, report the fastest face of a step above this speed (m/s)
    std::string dump;
    // test switches of the solver (deliberate errors of the scored rows)
    bool noPath = false, noPush = false, brushThrough = false, noExtend = false;
    bool loseParticle = false;   // deliberate error: one particle is deleted half way (the count rows must see it)
    bool energy = false;         // --audit-energy: every sample, the liquid's energy and (CPU) the power of each stage of the step
    bool display = false;        // every sample: what the viewer shows of the liquid in the air (surface raster, drops)
    bool noDrops = false;        // deliberate error: the sparse water is not drawn (the viewer before 2026-11-19)
    bool tp = false;             // --audit-tp: which face sets the step (liquid / air field, where), air cells under the water of a glass
    int tpEvery = 1;             // --audit-tp-every N: that probe runs on every Nth step
    double tpFrom = 0.0;         // --audit-tp-from S: ... from this simulated time on (the rows: from the moment the tap closes)
    bool divProbe = false;       // at the end: the divergence debug field in cut and in whole liquid cells
    bool sticky = false;         // experiment: faces closed by an SDF solid are held at zero (a one-cell no-slip layer)
    bool bumpThrough = false;    // deliberate error: two-phase bumping ignores the solid's surface (before 2026-11-19)
    bool plainDivergence = false;   // deliberate error: the divergence debug field of before 2026-11-19
    bool firstStepHint = false;  // the first step takes the seeded speed for its step rule (else it runs at the cap)
    std::string breakName;
};

struct AuditSample {
    double t = 0.0;
    int n = 0, inside = 0, outside = 0, passage = 0, material = 0;
    double insideRms = 0.0, insideMax = 0.0, rms = 0.0, gridMax = 0.0, dt = 0.0;
    double insideHeight = 0.0;   // glass: 2 x (mean height - floor) of the liquid inside
    double insideX = 0.0, insideZ = 0.0, insideU = 0.0, insideW = 0.0;   // centre of the liquid inside from the axis (m) and its mean horizontal velocity (m/s): a slosh shows as an oscillation
    double fastSpeed = 0.0, fastX = 0.0, fastY = 0.0, fastZ = 0.0, fastPhi = 0.0;   // the fastest particle (cells)
    double coreDensity = 0.0;    // glass: particles per cell over particlesPerCell in the bulk (2 cells from wall, floor and surface)
    long long rimOut = 0, rimIn = 0;   // particles so far from inside to the passage (over the rim / out of an end) and back
    // display (AuditCase::display): liquid particles in the air (over 3 cells above the tank floor, not inside a
    // glass), those the surface raster shows (>= 0.12 at the particle), those drawn as drops, drops lying on
    // drawn water, all sparse particles found
    int air = 0, airSurface = 0, airDrops = 0, dropsOnSurface = 0, sparseFound = 0;
    double streamSurfaceR = 0.0, streamDropR = 0.0, streamParticleR = 0.0;   // source "nozzle" without a solid: radii in the band 0.3-0.6 of the tank height (m)
};

// Audit runs the solver's fault check stopped (2026-12-05): counted over the rows of one --solid-test, with the texts.
inline int g_auditStoppedRuns = 0;
inline std::string g_auditStoppedText;
// the same for runs at more than kAuditStepCellsTested cells per step: a known limit, see solidAuditRows' last rows
inline int g_auditStoppedBeyond = 0;
inline std::string g_auditStoppedBeyondText;
constexpr float kAuditStepCellsTested = 3.0f;

struct AuditResult {
    bool ok = false;
    // 2026-12-05: the solver raised a fault (MACWater3D::fault) or the step rule gave no step: the run ended at stoppedAt.
    // Before, the loop went on for ever (a stopped solver reports a speed that is not finite, the step rule then gives 0).
    bool stopped = false;
    double stoppedAt = -1.0;
    std::string stoppedText;
    bool cuda = false;
    int n0 = 0, nEnd = 0;
    long long crossIn = 0, crossOut = 0, tunnels = 0, jumps = 0;
    long long rimOut = 0, rimIn = 0;   // inside -> passage and back (over a glass's rim, out of a pipe's end)
    int materialMax = 0;
    long long deleted = 0, thinned = 0, left = 0;          // deleted: ids gone; thinned / left: the solver's counts
    long long created = 0, emitted = 0, brushed = 0, reseeded = 0, reseededStat = 0;
    double deliveredParticles = 0.0;                       // nozzle: delivered volume / particle volume
    double particleVolume = 0.0;
    int steps = 0;
    double maxCellsPerStep = 0.0;
    double maxGridSpeed = 0.0, firstNonFinite = -1.0;   // largest face speed of any step; time of the first non-finite speed
    int smallSteps = 0;                                  // steps under a quarter of the cap
    // net particles that changed region by a route that is not a flow
    // (created inside - deleted inside by the reseeding, per region)
    long long reseedInside = 0, reseedOutside = 0, thinInside = 0, thinOutside = 0;
    long long deletedNearSolid = 0;
    std::vector<AuditSample> samples;
    // --audit-tp: steps per simulated second as run and as the fastest particle alone would need; per probed
    // step the cells of a glass that are air by the level set, hold no air particle and lie 2 cells or more
    // under the liquid's level (cut cells / whole cells); the share of probed steps whose fastest face is an
    // air-field face within 1.5 cells of a solid
    double tpStepsRun = 0.0, tpStepsParticles = 0.0, tpAirCutCells = -1.0, tpAirWholeCells = -1.0, tpAirWallShare = 0.0;
    double tpAirCutShare = -1.0;   // those cut cells over all cut cells of the glass at that depth
    // --audit-div: largest |divergence debug field| in liquid cut cells and in whole liquid cells over 2 cells from a solid, 1/s
    double divCut = 0.0, divWhole = 0.0;
    double divCutDry = 0.0;   // the same field in cut cells that are not liquid (extrapolated velocity; single phase)
    double otherDeleted() const { return (double)deleted - (double)thinned - (double)left; }
};

struct AuditGeom {
    std::string solid;
    double dx = 0.0;
    double cx = 0.0, cz = 0.0, ri = 0.0, ro = 0.0, floorY = 0.0, rimY = 0.0;   // glass
    double py = 0.0, pz = 0.0, x0 = 0.0, x1 = 0.0;                            // pipe along x
    double half = 0.0;                                                        // square cup: inner half side
    bool square = false;
    bool cavity() const { return solid == "glass" || solid == "pipe"; }
    // 0 outside, 1 inside (cavity), 2 passage (above the rim / beyond an end)
    int region(double x, double y, double z) const {
        if (solid == "glass") {
            // a particle lying on the rim's top face sits within rounding of the rim plane: it is above the rim,
            // not inside or outside (one such particle sliding across the wall's middle read as a wall crossing
            // in 2 of 6 two-phase overflow runs, 2026-11-19)
            if (y >= rimY - 0.05 * dx) return 2;
            if (square) return (std::fabs(x - cx) < half + dx && std::fabs(z - cz) < half + dx) ? 1 : 0;
            return std::hypot(x - cx, z - cz) < 0.5 * (ri + ro) ? 1 : 0;
        }
        if (solid == "pipe") {
            if (x >= x1 || x <= x0) return 2;
            return std::hypot(y - py, z - pz) < 0.5 * (ri + ro) ? 1 : 0;
        }
        return 0;
    }
};

bool auditVec(const std::string& s, float* out, int n) {
    std::stringstream ss(s);
    std::string tok;
    for (int a = 0; a < n; ++a) {
        if (!std::getline(ss, tok, ',')) return false;
        out[a] = (float)std::atof(tok.c_str());
    }
    return true;
}

AuditResult runSolidAudit(const AuditCase& c) {
    AuditResult R;
    const float dx = c.box / (float)std::max({c.nx, c.ny, c.nz});
    // --audit-set twophase=1: the two-phase solver (air particles are not followed; the liquid's ids are)
    std::map<std::string, float> switches = c.set;
    const bool twoPhase = switches.count("twophase") != 0 && switches["twophase"] != 0.0f;
    switches.erase("twophase");
    // two-phase switches of --audit-set (with twophase=1): bump=0 no bumping, pocket=0 no pocket volume
    // constraint, aircap=V air speed cap in m/s, sigma=S surface tension in N/m
    std::map<std::string, float> tpSwitches;
    for (const char* key : {"bump", "pocket", "aircap", "sigma"})
        if (switches.count(key) != 0) { tpSwitches[key] = switches[key]; switches.erase(key); }
    auto sim = unitsSim(c.nx, c.ny, c.nz, dx, c.gpu, c.dtCap, [&](MACWater3D::Params& p) {
        p.openTop = c.openTop;
        thinApply(p, switches);
        if (twoPhase) {
            p.twoPhase = true;
            if (tpSwitches.count("bump") != 0) p.twoPhaseBumping = tpSwitches["bump"] != 0.0f;
            if (tpSwitches.count("pocket") != 0) p.twoPhasePocketVolume = tpSwitches["pocket"] != 0.0f;
            if (tpSwitches.count("aircap") != 0) p.twoPhaseAirMaxSpeed = tpSwitches["aircap"];
            if (tpSwitches.count("sigma") != 0) p.surfaceTension = tpSwitches["sigma"];
            const long long cells = (long long)c.nx * c.ny * c.nz;
            const long long want = cells * (long long)std::max(1, p.particlesPerCell) * 3 / 2 + 262144;
            if ((long long)p.maxParticles < want) p.maxParticles = (int)std::min<long long>(want, 2000000000LL);
        }
    });
    sim->solidTest.noPath = c.noPath;
    sim->solidTest.noPush = c.noPush;
    sim->solidTest.brushThroughWalls = c.brushThrough;
    sim->solidTest.noLiquidExtend = c.noExtend || g_noLiquidExtend;
    sim->solidTest.bumpThroughWalls = c.bumpThrough;
    sim->solidTest.noConstraint = c.sticky;
    sim->energyAuditEnabled = c.energy;
    sim->solidTest.plainDivergenceField = c.plainDivergence;
    const MACWater3D::Vec3 tank = sim->tankInterior();
    const MACWater3D::Vec3 o = sim->tankOrigin();
    AuditGeom g;
    g.solid = c.solid;
    g.dx = dx;
    std::vector<MACWater3D::SolidSpec> specs;
    if (c.solid != "none") specs = MACWater3D::solidPreset(c.solid, tank, dx);
    for (const MACWater3D::SolidSpec& s : specs) sim->addSolid(s);
    sim->refreshSolids();
    if (c.solid == "glass" && !specs.empty()) {
        const MACWater3D::SolidReport rep = sim->solidReport(0);
        g.cx = specs[0].center.x; g.cz = specs[0].center.z;
        g.ri = specs[0].radius; g.ro = specs[0].radius + rep.simWall;
        g.floorY = specs[0].base; g.rimY = specs[0].length;
        if (c.container != "sdf") {
            // the same glass as voxel solids (cell centres inside it), or a
            // square cup of the same floor area with its walls on cell faces
            std::vector<uint8_t> mask((std::size_t)sim->nx * sim->ny * sim->nz, 0);
            const bool square = c.container == "square";
            const int halfCells = std::max(2, (int)std::lround(0.5 * std::sqrt(kPi) * g.ri / dx));
            // centre on a cell corner so the walls lie on faces
            const double cxg = std::round((g.cx + o.x) / dx) * dx, czg = std::round((g.cz + o.z) / dx) * dx;
            if (square) { g.square = true; g.half = halfCells * dx; g.cx = cxg - o.x; g.cz = czg - o.z; }
            const int floorRow = (int)std::ceil((g.floorY + o.y) / dx - 1e-4);   // first open row inside
            for (int k = 0; k < sim->nz; ++k)
                for (int j = 0; j < sim->ny; ++j)
                    for (int i = 0; i < sim->nx; ++i) {
                        const MACWater3D::Vec3 t{(i + 0.5f) * dx - o.x, (j + 0.5f) * dx - o.y, (k + 0.5f) * dx - o.z};
                        bool in = false;
                        if (!square) in = sim->solidDistance(t) < 0.0f;
                        else if (t.y < g.rimY) {
                            const double ax = std::fabs(t.x - g.cx), az = std::fabs(t.z - g.cz);
                            const bool inOuter = ax < g.half + 2.0 * dx && az < g.half + 2.0 * dx;
                            const bool inInner = ax < g.half && az < g.half && j >= floorRow;
                            in = inOuter && !inInner;
                        }
                        if (in) mask[(std::size_t)(i + sim->nx * (j + sim->ny * k))] = 1;
                    }
            sim->clearSolids();
            sim->refreshSolids();
            sim->setVoxelSolids(mask);
            if (square) g.floorY = floorRow * dx - o.y;
        }
    } else if (c.solid == "pipe" && !specs.empty()) {
        const MACWater3D::SolidReport rep = sim->solidReport(0);
        g.py = specs[0].center.y; g.pz = specs[0].center.z;
        g.ri = specs[0].radius; g.ro = specs[0].radius + rep.simWall;
        g.x0 = specs[0].center.x - 0.5 * specs[0].length;
        g.x1 = specs[0].center.x + 0.5 * specs[0].length;
    }
    const bool sdf = sim->hasSdfSolids();
    auto phiAt = [&](double x, double y, double z) -> double {
        return sdf ? (double)sim->solidDistance(MACWater3D::Vec3{(float)x, (float)y, (float)z}) : 1e9;
    };

    // start liquid: a floor layer outside, and / or the cavity partly full
    if (c.pool > 0.0f || c.fill > 0.0f) {
        const double poolTop = c.pool * dx;
        solidSeed(*sim, [&](float x, float y, float z) {
            const int reg = g.region(x, y, z);
            if (reg == 1 && g.cavity()) {
                if (c.fill <= 0.0f) return false;
                if (c.solid == "glass") return y > g.floorY && y < g.floorY + c.fill * (g.rimY - g.floorY) &&
                                                (g.square ? true : std::hypot(x - g.cx, z - g.cz) < g.ri);
                return std::hypot(y - g.py, z - g.pz) < g.ri && y < g.py - g.ri + c.fill * 2.0 * g.ri;
            }
            return c.pool > 0.0f && y < poolTop && reg != 1;
        }, MACWater3D::Vec3{c.kick[0], c.kick[1], c.kick[2]});
    }

    // the source
    const bool nozzle = c.source == "nozzle", brush = c.source == "brush";
    MACWater3D::Vec3 srcTank{c.pos[0] * tank.x, c.pos[1] * tank.y, c.pos[2] * tank.z};
    double nozzleRadius = 0.0;
    if (nozzle) {
        MACWater3D::EmitterSpec e;
        // the viewer's automatic nozzle (UI::AutoEmitterDefaults): 5 cells across, 1 m/s x sqrt(box)
        auto tidy = [](float x) { const float q = 0.5f * std::pow(10.0f, std::floor(std::log10(x))); return std::max(q, std::round(x / q) * q); };
        auto twoDigits = [](float x) { const float q = std::pow(10.0f, std::floor(std::log10(x)) - 1.0f); return std::round(x / q) * q; };
        const float dmm = c.mm > 0.0f ? c.mm : tidy(1000.0f * 5.0f * dx);
        e.diameter = 0.001f * dmm;
        const float lps = c.lps > 0.0f ? c.lps : twoDigits(1000.0f * std::sqrt(c.box) * (float)MACWater3D::emitterArea(e));
        e.flowRate = 0.001f * lps;
        e.center = srcTank;
        e.direction = {0.0f, -1.0f, 0.0f};
        e.stopTime = (float)c.pour;
        sim->addEmitter(e);
        sim->refreshEmitters();
        nozzleRadius = 0.5 * e.diameter;
    }
    const float brushRadius = std::max(dx, c.brushRadius * dx * (float)std::min({c.nx, c.ny, c.nz}));

    const double pv = sim->particleVolume();
    R.particleVolume = pv;
    R.cuda = sim->stats().cudaEnabled;

    // ---- identity ----
    const float kIdBase = 16.0f;
    long long nextId = 16;
    std::vector<float> px, py, pz, pspeed;   // by id: last position (tank), speed
    std::vector<int8_t> preg;                // last region
    std::vector<int> lastSeen;               // step index
    std::vector<int> liveIds, liveNow;
    int stepIndex = 0;
    int eventsLeft[6] = {c.events, c.events, c.events, c.events, c.events, c.events};
    auto event = [&](int kind, const char* name, long long id, double t, const float* a, const float* b, double extra) {
        if (eventsLeft[kind] <= 0) return;
        --eventsLeft[kind];
        std::cout << "AUDIT_EVENT " << name << " id=" << id << " t=" << fmt(t, 4)
                  << " from_cells=" << fmt(a[0] / dx, 2) << "," << fmt(a[1] / dx, 2) << "," << fmt(a[2] / dx, 2)
                  << " to_cells=" << fmt(b[0] / dx, 2) << "," << fmt(b[1] / dx, 2) << "," << fmt(b[2] / dx, 2)
                  << " phi_from=" << fmt(phiAt(a[0], a[1], a[2]) / dx, 2) << " phi_to=" << fmt(phiAt(b[0], b[1], b[2]) / dx, 2)
                  << " x=" << fmt(extra, 3) << "\n";
    };
    // mode 0: after seeding; 1: after a brush stroke; 2: after a step
    double tNow = 0.0;
    float dtLast = 0.0f;
    std::vector<double> mapSum, mapCount;   // (r or x cell, y cell) of the liquid inside
    std::vector<double> mapUr, mapUy, mapUt;   // glass: sums of the radial, vertical and azimuthal velocity in the same bins
    const int mapW = 40, mapH = 64;
    auto observe = [&](int mode, AuditSample* sample) {
        sim->syncHostParticles();
        auto& ps = sim->particles;
        ++stepIndex;
        liveNow.clear();
        int material = 0;
        double inSq = 0.0, inMax = 0.0, allSq = 0.0, inY = 0.0, inX = 0.0, inZ = 0.0, inU = 0.0, inW = 0.0;
        double fastS = -1.0, fastP[4] = {0.0, 0.0, 0.0, 0.0};
        double coreBins[96] = {0.0};
        const double coreR = g.ri - 2.0 * dx;
        int nIn = 0, nOut = 0, nPass = 0, n = 0;
        for (MACWater3D::Particle& p : ps) {
            if (p.phase == MACWater3D::kPhaseAir) continue;
            ++n;
            const float t3[3] = {p.x - o.x, p.y - o.y, p.z - o.z};
            const int reg = g.region(t3[0], t3[1], t3[2]);
            const double sp = std::sqrt((double)p.u * p.u + (double)p.v * p.v + (double)p.w * p.w);
            const double phi = phiAt(t3[0], t3[1], t3[2]);
            if (phi < -0.1 * dx) ++material;
            allSq += sp * sp;
            if (sp > fastS) { fastS = sp; fastP[0] = t3[0]; fastP[1] = t3[1]; fastP[2] = t3[2]; fastP[3] = phi; }
            if (reg == 1) { ++nIn; inSq += sp * sp; inMax = std::max(inMax, sp); inY += t3[1]; inX += t3[0] - g.cx; inZ += t3[2] - g.cz; inU += p.u; inW += p.w; }
            else if (reg == 2) ++nPass; else ++nOut;
            if (reg == 1 && c.solid == "glass" && !g.square && std::hypot(t3[0] - g.cx, t3[2] - g.cz) < coreR) {
                const int bin = (int)((t3[1] - g.floorY) / dx);
                if (bin >= 0 && bin < 96) coreBins[bin] += 1.0;
            }
            long long id;
            if (p.age >= kIdBase - 0.5f) {
                id = std::llround((double)p.age);
                if (id < (long long)px.size() && lastSeen[(std::size_t)id] > 0) {
                    const float a[3] = {px[(std::size_t)id], py[(std::size_t)id], pz[(std::size_t)id]};
                    const int was = preg[(std::size_t)id];
                    const double disp = std::sqrt((double)(t3[0] - a[0]) * (t3[0] - a[0]) + (double)(t3[1] - a[1]) * (t3[1] - a[1]) +
                                                  (double)(t3[2] - a[2]) * (t3[2] - a[2]));
                    if (was == 1 && reg == 2) ++R.rimOut;
                    if (was == 2 && reg == 1) ++R.rimIn;
                    if (was == 1 && reg == 0) { ++R.crossOut; event(0, "cross_out", id, tNow, a, t3, sp); }
                    if (was == 0 && reg == 1) { ++R.crossIn; event(1, "cross_in", id, tNow, a, t3, sp); }
                    const double allowed = 2.0 * dx + 2.0 * std::max((double)pspeed[(std::size_t)id], sp) * dtLast;
                    if (disp > allowed) { ++R.jumps; event(2, "jump", id, tNow, a, t3, disp / dx); }
                    if (sdf && disp > 0.25 * dx) {
                        const double phiA = phiAt(a[0], a[1], a[2]);
                        if (phiA < disp + dx && phiA > 0.0 && phi > 0.0) {
                            double mn = 1e9;
                            const int m = std::max(8, (int)std::ceil(disp / (0.25 * dx)));
                            for (int q = 1; q < m; ++q) {
                                const double s = (double)q / m;
                                mn = std::min(mn, phiAt(a[0] + s * (t3[0] - a[0]), a[1] + s * (t3[1] - a[1]), a[2] + s * (t3[2] - a[2])));
                            }
                            if (mn < -0.5 * dx) { ++R.tunnels; event(3, "tunnel", id, tNow, a, t3, mn / dx); }
                        }
                    }
                }
            } else {
                id = nextId++;
                ++R.created;
                bool atNozzle = false;
                if (nozzle && mode == 2) {
                    const double rr = std::hypot(t3[0] - srcTank.x, t3[2] - srcTank.z);
                    atNozzle = rr < nozzleRadius + 2.0 * dx && t3[1] < srcTank.y + 2.0 * dx && t3[1] > srcTank.y - 3.0 * dx - 3.0 * sp * dtLast;
                }
                if (mode == 0) { /* seeded */ --R.created; }
                else if (mode == 1) ++R.brushed;
                else if (atNozzle) ++R.emitted;
                else {
                    ++R.reseeded;
                    if (reg == 1) ++R.reseedInside; else ++R.reseedOutside;
                    const float z3[3] = {0.0f, 0.0f, 0.0f};
                    event(4, "reseeded", id, tNow, z3, t3, sp);
                }
            }
            if ((std::size_t)id >= px.size()) {
                const std::size_t want = (std::size_t)id + 1 + ps.size() / 4 + 4096;
                px.resize(want, 0.0f); py.resize(want, 0.0f); pz.resize(want, 0.0f); pspeed.resize(want, 0.0f);
                preg.resize(want, 0); lastSeen.resize(want, 0);
            }
            px[(std::size_t)id] = t3[0]; py[(std::size_t)id] = t3[1]; pz[(std::size_t)id] = t3[2];
            pspeed[(std::size_t)id] = (float)sp;
            preg[(std::size_t)id] = (int8_t)reg;
            lastSeen[(std::size_t)id] = stepIndex;
            liveNow.push_back((int)id);
            p.age = (float)id;
            if (c.map && reg == 1 && tNow > 0.75 * c.simTime) {
                if (mapSum.empty()) { mapSum.assign((std::size_t)mapW * mapH, 0.0); mapCount.assign((std::size_t)mapW * mapH, 0.0); }
                const double rr = c.solid == "pipe" ? (t3[0] - g.x0) / dx * 0.5 : std::hypot(t3[0] - g.cx, t3[2] - g.cz) / dx;
                const int a = std::min(mapW - 1, std::max(0, (int)rr)), b = std::min(mapH - 1, std::max(0, (int)(t3[1] / dx)));
                mapSum[(std::size_t)a + (std::size_t)mapW * b] += sp * sp;
                if (c.solid == "glass") {
                    if (mapUr.empty()) { mapUr.assign((std::size_t)mapW * mapH, 0.0); mapUy.assign((std::size_t)mapW * mapH, 0.0); mapUt.assign((std::size_t)mapW * mapH, 0.0); }
                    const double ex = t3[0] - g.cx, ez = t3[2] - g.cz, er = std::max(1.0e-9, std::hypot(ex, ez));
                    mapUr[(std::size_t)a + (std::size_t)mapW * b] += ((double)p.u * ex + (double)p.w * ez) / er;
                    mapUy[(std::size_t)a + (std::size_t)mapW * b] += (double)p.v;
                    mapUt[(std::size_t)a + (std::size_t)mapW * b] += (-(double)p.u * ez + (double)p.w * ex) / er;
                }
                mapCount[(std::size_t)a + (std::size_t)mapW * b] += 1.0;
            }
        }
        // ids that are gone
        for (int id : liveIds) {
            if (lastSeen[(std::size_t)id] == stepIndex) continue;
            ++R.deleted;
            const float a[3] = {px[(std::size_t)id], py[(std::size_t)id], pz[(std::size_t)id]};
            if (preg[(std::size_t)id] == 1) ++R.thinInside; else ++R.thinOutside;
            if (phiAt(a[0], a[1], a[2]) < 1.5 * dx) ++R.deletedNearSolid;
            event(5, "deleted", id, tNow, a, a, pspeed[(std::size_t)id]);
            lastSeen[(std::size_t)id] = 0;
        }
        liveIds.swap(liveNow);
        sim->hostParticlesEdited();   // the ids go back to the device
        R.materialMax = std::max(R.materialMax, material);
        if (sample != nullptr) {
            sample->t = tNow;
            sample->n = n; sample->inside = nIn; sample->outside = nOut; sample->passage = nPass; sample->material = material;
            sample->insideRms = nIn ? std::sqrt(inSq / nIn) : 0.0;
            sample->insideMax = inMax;
            sample->rms = n ? std::sqrt(allSq / n) : 0.0;
            sample->insideHeight = nIn ? 2.0 * (inY / nIn - g.floorY) : 0.0;
            if (nIn) { sample->insideX = inX / nIn; sample->insideZ = inZ / nIn; sample->insideU = inU / nIn; sample->insideW = inW / nIn; }
            {
                // the bulk: rows from 2 cells above the floor to 3 below the highest row that is at least half full
                double most = 0.0;
                for (double b : coreBins) most = std::max(most, b);
                int top = -1;
                for (int b = 0; b < 96; ++b) if (coreBins[b] > 0.5 * most) top = b;
                double sum = 0.0; int rows = 0;
                for (int b = 2; b <= top - 3; ++b) { sum += coreBins[b]; ++rows; }
                const double perRow = kPi * coreR * coreR * dx / (dx * dx * dx) * (double)std::max(1, sim->params.particlesPerCell);
                sample->coreDensity = (rows > 0 && perRow > 0.0) ? sum / rows / perRow : 0.0;
            }
            sample->fastSpeed = std::max(0.0, fastS); sample->fastX = fastP[0] / dx; sample->fastY = fastP[1] / dx; sample->fastZ = fastP[2] / dx; sample->fastPhi = fastP[3] / dx;
        }
        return n;
    };

    R.n0 = observe(0, nullptr);
    if (!c.quiet) {
        std::cout << "AUDIT_CASE solid=" << c.solid << " container=" << c.container << " source=" << c.source << " backend=" << (R.cuda ? "gpu" : "cpu")
                  << " grid=" << c.nx << "x" << c.ny << "x" << c.nz << " dx_mm=" << fmt(1000.0 * dx, 3) << " dtcap=" << c.dtCap << " cfl=" << c.cfl
                  << " pour_s=" << c.pour << " pos=" << c.pos[0] << "," << c.pos[1] << "," << c.pos[2] << " pool=" << c.pool << " fill=" << c.fill
                  << " n0=" << R.n0;
        if (c.solid == "glass") std::cout << " ri_cells=" << fmt(g.ri / dx, 2) << " ro_cells=" << fmt(g.ro / dx, 2) << " floor_cells=" << fmt(g.floorY / dx, 2)
                                          << " rim_cells=" << fmt(g.rimY / dx, 2) << " centre_cells=" << fmt(g.cx / dx, 2) << "," << fmt(g.cz / dx, 2);
        if (c.solid == "pipe") std::cout << " ri_cells=" << fmt(g.ri / dx, 2) << " ro_cells=" << fmt(g.ro / dx, 2) << " x_cells=" << fmt(g.x0 / dx, 2) << ".." << fmt(g.x1 / dx, 2)
                                         << " axis_cells=" << fmt(g.py / dx, 2) << "," << fmt(g.pz / dx, 2);
        if (nozzle) std::cout << " nozzle_mm=" << fmt(2000.0 * nozzleRadius, 1) << " nozzle_lps=" << fmt(1000.0 * sim->emitterReport(0).flowRate, 3)
                              << " nozzle_status=" << MACWater3D::emitterStatusName(sim->emitterReport(0).status);
        if (brush) std::cout << " brush_radius_cells=" << fmt(brushRadius / dx, 2);
        std::cout << " tank_cells=" << fmt(tank.x / dx, 1) << "x" << fmt(tank.y / dx, 1) << "x" << fmt(tank.z / dx, 1) << "\n";
        std::cout << "AUDIT cols: t n inside outside passage in_solid | vol_L expected_L | cross_in cross_out tunnel jump | deleted(thinned,left,other) | "
                     "created(nozzle,brush,reseed) | inside_rms inside_max rms grid_max dt inside_height_cells | fastest particle | core_density | "
                     "centre of the liquid inside from the axis (mm, x z) and its mean horizontal velocity (mm/s, u w)\n";
    }

    double nextPrint = 0.0;
    double energyT = 0.0;
    long long holeBins[6] = {0, 0, 0, 0, 0, 0}, holeKind[4] = {0, 0, 0, 0};
    int holeSteps = 0, holePrint = 12;
    long long holeDist[4] = {0, 0, 0, 0};
    std::string holesNow, holesBefore;
    long long jumpsSeen = 0;
    int jumpHolePrints = 6;
    int spikePrints = 8;
    bool lostOne = false;
    std::map<std::string, std::pair<long long, double>> tpClass;   // binding face class -> steps, simulated time
    double tpTime = 0.0, tpStepsStat = 0.0, tpStepsUsed = 0.0, tpStepsPart = 0.0, tpStepsLiq = 0.0, tpStepsLiqUsed = 0.0;
    int tpPrints = c.quiet ? 0 : 40;
    double tpAirWallSteps = 0.0;
    double tpSliceNext = 0.0;
    // air cells (level set >= 0) below the liquid surface inside the glass: [open class 0..5][0 = no air particle, 1 = with]
    double tpHole[6][2] = {{0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}}, tpHoleSteps = 0.0, tpHoleFar = 0.0;
    double tpCutUnder = 0.0;   // all cut cells of the glass 2 cells or more under the level (the holes' share is of these)
    double tpNextPrint = 0.0;
    int leftStart = sim->stats().particlesLeftDomain;
    while (tNow < c.simTime - 1e-9) {
        if (brush && tNow < c.pour) {
            sim->addWaterSourceSphere(MACWater3D::Vec3{srcTank.x + o.x, srcTank.y + o.y, srcTank.z + o.z}, brushRadius,
                                      MACWater3D::Vec3{c.brushVel[0], c.brushVel[1], c.brushVel[2]});
            observe(1, nullptr);
        }
        const float kickSpeed = std::sqrt(c.kick[0] * c.kick[0] + c.kick[1] * c.kick[1] + c.kick[2] * c.kick[2]);
        const float speedHint = std::max(sim->stats().maxSpeed, (c.firstStepHint && R.steps == 0) ? kickSpeed : 0.0f);
        const MACWater3D::TimeStepLimits lim = sim->timeStepLimits(c.dtCap, c.cfl, speedHint);
        const float dtCFL = std::min(lim.cellCrossing, lim.gravity);
        float dt = std::min(c.dtCap, dtCFL);
        if (c.dtMin <= dtCFL) dt = std::max(dt, c.dtMin);
        if (!(dt > 0.0f) || !std::isfinite(dt)) {
            R.stopped = true; R.stoppedAt = tNow;
            R.stoppedText = "the step rule gave no step (dt = " + std::to_string(dt) + " s at a fastest speed of " + std::to_string(speedHint) + " m/s)";
            break;
        }
        sim->setDt(dt);
        sim->step();
        if (sim->fault() != MACWater3D::Fault::None) {
            R.stopped = true; R.stoppedAt = tNow;
            R.stoppedText = sim->faultMessage();
            break;
        }
        tNow += dt;
        dtLast = dt;
        ++R.steps;
        const MACWater3D::Stats& st = sim->stats();
        R.thinned += st.particlesThinned;
        R.reseededStat += st.particlesReseeded;
        R.left = st.particlesLeftDomain - leftStart;
        R.maxCellsPerStep = std::max(R.maxCellsPerStep, (double)st.maxSpeed * dt / dx);
        if (std::isfinite(st.maxSpeed)) R.maxGridSpeed = std::max(R.maxGridSpeed, (double)st.maxSpeed);
        if ((!std::isfinite(st.maxSpeed) || !std::isfinite(st.rmsParticleSpeed)) && R.firstNonFinite < 0.0) R.firstNonFinite = tNow;
        if (dt < 0.25f * c.dtCap) ++R.smallSteps;

        if (c.holes && st.maxSpeed > c.spike && spikePrints > 0) {
            // a face faster than anything physical here: where, and what its cells are
            --spikePrints;
            sim->syncHostAll();
            const std::vector<float>& openV = sim->cellOpenFractions();
            int best = -1, axisBest = 0;
            float vBest = 0.0f;
            const std::vector<float>* fields[3] = {&sim->u, &sim->v, &sim->w};
            for (int a = 0; a < 3; ++a)
                for (std::size_t q = 0; q < fields[a]->size(); ++q)
                    if (std::fabs((*fields[a])[q]) > vBest) { vBest = std::fabs((*fields[a])[q]); best = (int)q; axisBest = a; }
            if (best >= 0) {
                const int sx = axisBest == 0 ? sim->nx + 1 : sim->nx, sy = axisBest == 1 ? sim->ny + 1 : sim->ny;
                const int k = best / (sx * sy), j = (best - k * sx * sy) / sx, i = best - sx * (j + sy * k);
                const int lo[3] = {i - (axisBest == 0), j - (axisBest == 1), k - (axisBest == 2)};
                auto cellInfo = [&](int ci, int cj, int ck) {
                    std::ostringstream os;
                    if (ci < 0 || cj < 0 || ck < 0 || ci >= sim->nx || cj >= sim->ny || ck >= sim->nz) { os << "outside"; return os.str(); }
                    const std::size_t id = (std::size_t)(ci + sim->nx * (cj + sim->ny * ck));
                    os << (sim->solid[id] ? "solid" : (sim->liquid[id] ? "liquid" : "air")) << " open=" << fmt(openV.empty() ? 1.0 : openV[id], 3) << " p=" << fmt(sim->pressure[id], 3);
                    return os.str();
                };
                const std::vector<float>& fo = axisBest == 0 ? sim->faceOpenU() : (axisBest == 1 ? sim->faceOpenV() : sim->faceOpenW());
                std::cout << "AUDIT_SPIKE t=" << fmt(tNow, 4) << " dt=" << fmt(dt, 5) << " stat_max=" << fmt(st.maxSpeed, 2) << " face axis=" << axisBest << " value=" << fmt(vBest, 2)
                          << " tank_cells=" << fmt(i - o.x / dx + (axisBest == 0 ? 0.0 : 0.5), 1) << "," << fmt(j - o.y / dx + (axisBest == 1 ? 0.0 : 0.5), 1) << "," << fmt(k - o.z / dx + (axisBest == 2 ? 0.0 : 0.5), 1)
                          << " face_open=" << fmt(fo.empty() ? 1.0 : fo[(std::size_t)best], 4) << " lo[" << cellInfo(lo[0], lo[1], lo[2]) << "] hi[" << cellInfo(i, j, k) << "]\n";
            }
        }
        if (c.tp && tNow >= c.tpFrom && R.steps % std::max(1, c.tpEvery) == 0) {
            sim->syncHostAll();
            const int NX = sim->nx, NY = sim->ny, NZ = sim->nz;
            const bool two = sim->params.twoPhase && sim->uA.size() == sim->u.size();
            const std::vector<float>& openV = sim->cellOpenFractions();
            const std::vector<float>* F[6] = {&sim->u, &sim->v, &sim->w, &sim->uA, &sim->vA, &sim->wA};
            const std::vector<float>* FO[3] = {&sim->faceOpenU(), &sim->faceOpenV(), &sim->faceOpenW()};
            auto cid = [&](int i, int j, int k) { return (std::size_t)(i + NX * (j + NY * k)); };
            auto inb = [&](int i, int j, int k) { return i >= 0 && j >= 0 && k >= 0 && i < NX && j < NY && k < NZ; };
            // state of a cell: 0 outside / solid, 1 liquid, 2 air
            const bool byPhi = two && sim->phiProj.size() == sim->solid.size();
            auto cst = [&](int i, int j, int k) { if (!inb(i, j, k)) return 0; const std::size_t id = cid(i, j, k); if (sim->solid[id]) return 0; return (byPhi ? sim->phiProj[id] < 0.0f : sim->liquid[id] != 0) ? 1 : 2; };
            double vAll[2] = {0, 0}, vUsed[2] = {0, 0};
            int bestF = -1, bestI = 0, bestJ = 0, bestK = 0; double bestV = 0.0; bool bestUsed = false;
            int usedF = -1, usedI = 0, usedJ = 0, usedK = 0; double usedV = 0.0;
            for (int f = 0; f < (two ? 6 : 3); ++f) {
                const int a = f % 3, ph = f / 3;
                const int sx = a == 0 ? NX + 1 : NX, sy = a == 1 ? NY + 1 : NY, sz = a == 2 ? NZ + 1 : NZ;
                const std::vector<float>& A = *F[f];
                for (int k = 0; k < sz; ++k) for (int j = 0; j < sy; ++j) for (int i = 0; i < sx; ++i) {
                    const double val = std::fabs((double)A[(std::size_t)(i + sx * (j + sy * k))]);
                    if (val <= 0.0) continue;
                    const int s0 = cst(i - (a == 0), j - (a == 1), k - (a == 2)), s1 = cst(i, j, k);
                    // "used": the face touches a cell of its own phase (liquid field: a liquid cell; air field: an air cell)
                    const bool used = ph == 0 ? (s0 == 1 || s1 == 1) : (s0 == 2 || s1 == 2);
                    if (val > vAll[ph]) vAll[ph] = val;
                    if (used && val > vUsed[ph]) vUsed[ph] = val;
                    if (val > bestV) { bestV = val; bestF = f; bestI = i; bestJ = j; bestK = k; bestUsed = used; }
                    if (used && val > usedV) { usedV = val; usedF = f; usedI = i; usedJ = j; usedK = k; }
                }
            }
            double pMax[2] = {0, 0}; float pAt[2][3] = {{0, 0, 0}, {0, 0, 0}};
            for (const MACWater3D::Particle& pp : sim->particles) {
                const int ph = pp.phase == MACWater3D::kPhaseAir ? 1 : 0;
                const double sp = std::sqrt((double)pp.u * pp.u + (double)pp.v * pp.v + (double)pp.w * pp.w);
                if (sp > pMax[ph]) { pMax[ph] = sp; pAt[ph][0] = pp.x; pAt[ph][1] = pp.y; pAt[ph][2] = pp.z; }
            }
            auto describe = [&](int f, int i, int j, int k, double val, bool used) {
                std::ostringstream os;
                if (f < 0) { os << "none"; return std::make_pair(std::string("none"), os.str()); }
                const int a = f % 3, ph = f / 3;
                const int sx = a == 0 ? NX + 1 : NX, sy = a == 1 ? NY + 1 : NY;
                const std::size_t fid = (std::size_t)(i + sx * (j + sy * k));
                const float fo = FO[a]->empty() ? 1.0f : (*FO[a])[fid];
                const double fx = (i + (a == 0 ? 0.0 : 0.5)) * dx - o.x, fy = (j + (a == 1 ? 0.0 : 0.5)) * dx - o.y, fz = (k + (a == 2 ? 0.0 : 0.5)) * dx - o.z;
                const double sd = phiAt(fx, fy, fz) / dx;
                auto cell = [&](int ci, int cj, int ck) {
                    std::ostringstream cs;
                    if (!inb(ci, cj, ck)) { cs << "outside"; return cs.str(); }
                    const std::size_t id = cid(ci, cj, ck);
                    cs << (cst(ci, cj, ck) == 0 ? "solid" : (cst(ci, cj, ck) == 1 ? "liquid" : "air")) << " open=" << fmt(openV.empty() ? 1.0 : openV[id], 3);
                    if (two && sim->phiProj.size() == sim->solid.size()) cs << " phi=" << fmt(sim->phiProj[id] / dx, 2);
                    cs << " p=" << fmt(sim->pressure[id], 3);
                    return cs.str();
                };
                std::string where = "free";
                if (c.solid == "glass") {
                    const double r = std::hypot(fx - g.cx, fz - g.cz);
                    if (std::fabs(fy - g.rimY) < 2.0 * dx && r > g.ri - 2.0 * dx && r < g.ro + 2.0 * dx) where = "rim";
                    else if (sd < 1.5) where = (r < 0.5 * (g.ri + g.ro) && fy < g.rimY) ? "wall_inside" : "wall_outside";
                    else if (r < g.ri && fy < g.rimY) where = "in_glass";
                } else if (sd < 1.5) where = "wall";
                if (where == "free" || where == "in_glass") {
                    const double rs = std::hypot(fx - srcTank.x, fz - srcTank.z);
                    if (nozzle && rs < nozzleRadius + 2.0 * dx) where += "_stream";
                    else if (fy < 2.0 * dx) where += "_floor";
                    else if (fy > tank.y - 2.0 * dx) where += "_lid";
                    else if (std::min({fx, tank.x - fx, fz, tank.z - fz}) < 2.0 * dx) where += "_tankwall";
                }
                const std::string key = std::string(ph ? "air" : "liquid") + "_field " + (fo <= 1.0e-3f ? "closed" : (fo < 0.999f ? "cut" : "whole")) + " " + where + (used ? " used" : " unused");
                os << key << " axis=" << a << " v=" << fmt(val, 2) << " tank_cells=" << fmt(fx / dx, 1) << "," << fmt(fy / dx, 1) << "," << fmt(fz / dx, 1)
                   << " face_open=" << fmt(fo, 4) << " solid_dist=" << fmt(sd, 2) << " lo[" << cell(i - (a == 0), j - (a == 1), k - (a == 2)) << "] hi[" << cell(i, j, k) << "]";
                return std::make_pair(key, os.str());
            };
            if (byPhi && c.solid == "glass") {
                std::vector<uint8_t> nA((std::size_t)NX * NY * NZ, 0), nL((std::size_t)NX * NY * NZ, 0);
                for (const MACWater3D::Particle& pp : sim->particles) {
                    const int i = (int)(pp.x / dx), j = (int)(pp.y / dx), k = (int)(pp.z / dx);
                    if (!inb(i, j, k)) continue;
                    uint8_t& q = (pp.phase == MACWater3D::kPhaseAir ? nA : nL)[cid(i, j, k)];
                    if (q < 255) ++q;
                }
                // liquid level inside: from the particle count (as the samples do)
                double inN = 0.0;
                for (const MACWater3D::Particle& pp : sim->particles)
                    if (pp.phase != MACWater3D::kPhaseAir && g.region(pp.x - o.x, pp.y - o.y, pp.z - o.z) == 1) inN += 1.0;
                const double level = g.floorY + inN * pv / (kPi * g.ri * g.ri);
                if (tNow > 0.5 || c.tpFrom > 0.0) {
                    tpHoleSteps += 1.0;
                    for (int k = 1; k < NZ - 1; ++k) for (int j = 1; j < NY - 1; ++j) for (int i = 1; i < NX - 1; ++i) {
                        const std::size_t id = cid(i, j, k);
                        if (sim->solid[id]) continue;
                        const double x = (i + 0.5) * dx - o.x, y = (j + 0.5) * dx - o.y, z = (k + 0.5) * dx - o.z;
                        if (g.region(x, y, z) != 1 || y > level - 2.0 * dx) continue;
                        if (nozzle && tNow < c.pour && std::hypot(x - srcTank.x, z - srcTank.z) < nozzleRadius + 3.0 * dx) continue;   // the stream's own entrained air
                        const float op = openV.empty() ? 1.0f : openV[id];
                        if (op < 1.0f) tpCutUnder += 1.0;
                        if (sim->phiProj[id] < 0.0f) continue;
                        const int bin = op >= 1.0f ? 5 : (op >= 0.75f ? 4 : (op >= 0.5f ? 3 : (op >= 0.25f ? 2 : (op >= 0.1f ? 1 : 0))));
                        tpHole[bin][nA[id] ? 1 : 0] += 1.0;
                        if (bin == 5 && phiAt(x, y, z) > 2.0 * dx) tpHoleFar += 1.0;
                    }
                }
                if (!c.quiet && tNow >= tpSliceNext) {
                    tpSliceNext += 1.0;
                    const int kc = (int)((g.cz + o.z) / dx);
                    const int i0 = std::max(0, (int)((g.cx - g.ro + o.x) / dx) - 3), i1 = std::min(NX - 1, (int)((g.cx + g.ro + o.x) / dx) + 3);
                    const int jTop = std::min(NY - 1, (int)((g.rimY + o.y) / dx) + 2);
                    std::cout << "AUDIT_TP_SLICE t=" << fmt(tNow, 3) << " level_cells=" << fmt(level / dx, 2) << " plane z cell " << kc
                              << "  (# solid; L liquid, l liquid cut under half; A air with air particles, a same cut under half; O air WITHOUT air particles, o same cut under half; digit after = liquid particles in an air cell)\n";
                    for (int j = jTop; j >= 0; --j) {
                        std::cout << "AUDIT_TP_SLICE " << std::setw(2) << j << " ";
                        for (int i = i0; i <= i1; ++i) {
                            const std::size_t id = cid(i, j, kc);
                            const float op = openV.empty() ? 1.0f : openV[id];
                            char ch;
                            if (sim->solid[id]) ch = '#';
                            else if (sim->phiProj[id] < 0.0f) ch = op < 0.5f ? 'l' : 'L';
                            else if (nA[id]) ch = op < 0.5f ? 'a' : 'A';
                            else ch = op < 0.5f ? 'o' : 'O';
                            std::cout << ch;
                        }
                        std::cout << "\n";
                    }
                }
            }
            const auto best = describe(bestF, bestI, bestJ, bestK, bestV, bestUsed);
            auto& slot = tpClass[best.first];
            if (best.first.rfind("air_field", 0) == 0 && (best.first.find(" wall") != std::string::npos || best.first.find(" rim") != std::string::npos)) tpAirWallSteps += 1.0;
            slot.first += 1; slot.second += dt;
            auto stepsFor = [&](double v) { return (double)dt / std::min((double)c.dtCap, (double)c.cfl * dx / std::max(v, 1e-6)); };
            tpTime += dt;
            tpStepsStat += 1.0;
            tpStepsUsed += stepsFor(std::max(vUsed[0], vUsed[1]));
            tpStepsPart += stepsFor(std::max(pMax[0], pMax[1]));
            tpStepsLiq += stepsFor(vAll[0]);
            tpStepsLiqUsed += stepsFor(std::max(vUsed[0], pMax[0]));
            if (tpPrints > 0 && tNow >= tpNextPrint) {
                --tpPrints; tpNextPrint = tNow + c.simTime / 40.0;
                const auto usedD = describe(usedF, usedI, usedJ, usedK, usedV, true);
                std::cout << "AUDIT_TP t=" << fmt(tNow, 4) << " dt_ms=" << fmt(1000.0 * dt, 3) << " iters=" << st.pressureIters << " stat_max=" << fmt(st.maxSpeed, 2)
                          << " liq_field_all=" << fmt(vAll[0], 2) << " used=" << fmt(vUsed[0], 2) << " air_field_all=" << fmt(vAll[1], 2) << " used=" << fmt(vUsed[1], 2)
                          << " particle_max liq=" << fmt(pMax[0], 2) << " air=" << fmt(pMax[1], 2)
                          << " air_particle_at=" << fmt((pAt[1][0] - o.x) / dx, 1) << "," << fmt((pAt[1][1] - o.y) / dx, 1) << "," << fmt((pAt[1][2] - o.z) / dx, 1)
                          << "\n  fastest: " << best.second << "\n  fastest used: " << usedD.second << "\n";
            }
        }
        AuditSample s;
        const float gridMax = st.maxSpeed;
        observe(2, &s);
        if (c.loseParticle && !lostOne && tNow >= 0.5 * c.simTime && !sim->particles.empty()) {
            // deliberate error: one liquid particle (inside the cavity when there is one) disappears
            std::size_t pick = 0;
            for (std::size_t q = 0; q < sim->particles.size(); ++q) {
                const MACWater3D::Particle& pp = sim->particles[q];
                if (g.region(pp.x - o.x, pp.y - o.y, pp.z - o.z) == 1) { pick = q; break; }
            }
            sim->particles.erase(sim->particles.begin() + (std::ptrdiff_t)pick);
            sim->hostParticlesEdited();
            lostOne = true;
        }
        s.dt = dt;
        s.gridMax = gridMax;

        if (c.holes && g.cavity() && tNow > c.pour + 1.0) {
            // air cells under the liquid inside (zero-pressure holes): by kind
            sim->syncHostAll();
            const std::vector<float>& openV = sim->cellOpenFractions();
            const double level = g.floorY + s.insideHeight;
            auto cellAt = [&](int i, int j, int k) { return (std::size_t)(i + sim->nx * (j + sim->ny * k)); };
            for (int k = 1; k < sim->nz - 1; ++k)
                for (int j = 1; j < sim->ny - 1; ++j)
                    for (int i = 1; i < sim->nx - 1; ++i) {
                        const std::size_t id = cellAt(i, j, k);
                        if (sim->solid[id] || sim->liquid[id]) continue;
                        const double x = (i + 0.5) * dx - o.x, y = (j + 0.5) * dx - o.y, z = (k + 0.5) * dx - o.z;
                        if (g.region(x, y, z) != 1 || y > level - 1.5 * dx) continue;
                        const float op = openV.empty() ? 1.0f : openV[id];
                        const int bin = op >= 1.0f ? 5 : (op >= 0.75f ? 4 : (op >= 0.5f ? 3 : (op >= 0.25f ? 2 : (op >= 0.1f ? 1 : 0))));
                        ++holeBins[bin];
                        if (bin == 5) { const double ph = phiAt(x, y, z) / dx; ++holeDist[ph < 1.0 ? 0 : (ph < 2.0 ? 1 : (ph < 3.0 ? 2 : 3))]; }
                        int wet = 0, dryCut = 0, dryWhole = 0;
                        auto look = [&](int ni, int nj, int nk, float fo) {
                            if (fo <= 1.0e-3f) return;
                            const std::size_t nid = cellAt(ni, nj, nk);
                            if (sim->solid[nid]) return;
                            if (sim->liquid[nid]) ++wet;
                            else if (!openV.empty() && openV[nid] < 1.0f) ++dryCut; else ++dryWhole;
                        };
                        const bool sdfOn = !openV.empty();
                        look(i - 1, j, k, sdfOn ? sim->faceOpenU()[(std::size_t)(i + (sim->nx + 1) * (j + sim->ny * k))] : 1.0f); look(i + 1, j, k, sdfOn ? sim->faceOpenU()[(std::size_t)(i + 1 + (sim->nx + 1) * (j + sim->ny * k))] : 1.0f);
                        look(i, j - 1, k, sdfOn ? sim->faceOpenV()[(std::size_t)(i + sim->nx * (j + (sim->ny + 1) * k))] : 1.0f); look(i, j + 1, k, sdfOn ? sim->faceOpenV()[(std::size_t)(i + sim->nx * (j + 1 + (sim->ny + 1) * k))] : 1.0f);
                        look(i, j, k - 1, sdfOn ? sim->faceOpenW()[(std::size_t)(i + sim->nx * (j + sim->ny * k))] : 1.0f); look(i, j, k + 1, sdfOn ? sim->faceOpenW()[(std::size_t)(i + sim->nx * (j + sim->ny * (k + 1)))] : 1.0f);
                        if (wet == 0) ++holeKind[0]; else if (dryWhole > 0) ++holeKind[1]; else if (dryCut > 0) ++holeKind[2]; else ++holeKind[3];
                        { std::ostringstream hs; hs << "AUDIT_HOLE_BEFORE_JUMP t=" << fmt(tNow, 4) << " tank_cells=" << fmt(x / dx, 1) << "," << fmt(y / dx, 1) << "," << fmt(z / dx, 1) << " open=" << fmt(op, 3)
                             << " wet=" << wet << " dry_cut=" << dryCut << " dry_whole=" << dryWhole << " phi=" << fmt(phiAt(x, y, z) / dx, 2) << "\n"; holesNow += hs.str(); }
                        if (holePrint > 0) { --holePrint; std::cout << "AUDIT_HOLE t=" << fmt(tNow, 3) << " cell=" << i << "," << j << "," << k << " tank_cells=" << fmt(x / dx, 1) << "," << fmt(y / dx, 1) << "," << fmt(z / dx, 1)
                                                                    << " open=" << fmt(op, 3) << " wet=" << wet << " dry_cut=" << dryCut << " dry_whole=" << dryWhole << " level_cells=" << fmt(level / dx, 2) << "\n"; }
                    }
            ++holeSteps;
        }
        if (c.holes) {
            if (R.jumps > jumpsSeen && jumpHolePrints > 0) { --jumpHolePrints; std::cout << "AUDIT_JUMP_STEP t=" << fmt(tNow, 4) << " jumps=" << (R.jumps - jumpsSeen) << " holes of the step before:\n" << holesBefore; }
            jumpsSeen = R.jumps;
            holesBefore.swap(holesNow);
            holesNow.clear();
        }
        if (tNow >= nextPrint - 1e-9 || tNow >= c.simTime - 1e-9) {
            nextPrint += c.every;
            s.rimOut = R.rimOut; s.rimIn = R.rimIn;
            if (c.display) {
                // what the viewer's surface view shows of the liquid in the air
                sim->syncHostAll();
                const float iso = 0.12f;   // UI::Settings::water3DSurfaceThreshold
                const int gx = sim->nx, gy = sim->ny, gz = sim->nz;
                const std::vector<float>& wf = sim->water;
                auto raster = [&](float px, float py, float pz) {
                    const float x = std::clamp(px / (float)dx - 0.5f, 0.0f, (float)(gx - 1)), y = std::clamp(py / (float)dx - 0.5f, 0.0f, (float)(gy - 1)), z = std::clamp(pz / (float)dx - 0.5f, 0.0f, (float)(gz - 1));
                    const int i0 = std::min((int)x, gx - 2), j0 = std::min((int)y, gy - 2), k0 = std::min((int)z, gz - 2);
                    const float tx = x - (float)i0, ty = y - (float)j0, tz = z - (float)k0;
                    auto at = [&](int i, int j, int k) { return wf[(std::size_t)(i + gx * (j + gy * k))]; };
                    const float a = at(i0, j0, k0) * (1.0f - tx) + at(i0 + 1, j0, k0) * tx, b = at(i0, j0 + 1, k0) * (1.0f - tx) + at(i0 + 1, j0 + 1, k0) * tx;
                    const float e = at(i0, j0, k0 + 1) * (1.0f - tx) + at(i0 + 1, j0, k0 + 1) * tx, d = at(i0, j0 + 1, k0 + 1) * (1.0f - tx) + at(i0 + 1, j0 + 1, k0 + 1) * tx;
                    return (a * (1.0f - ty) + b * ty) * (1.0f - tz) + (e * (1.0f - ty) + d * ty) * tz;
                };
                auto inAir = [&](float px, float py, float pz) {
                    const double x = px - o.x, y = py - o.y, z = pz - o.z;
                    if (y < 3.0 * dx) return false;
                    return !(c.solid == "glass" && g.region(x, y, z) == 1);
                };
                const bool stream = c.solid == "none" && nozzle;
                const double sx0 = c.pos[0] * tank.x + o.x, sz0 = c.pos[2] * tank.z + o.z, bandLo = o.y + 0.3 * tank.y, bandHi = o.y + 0.6 * tank.y;
                const double rDrop = (double)sim->particleDropRadius();
                if ((long long)wf.size() == (long long)gx * gy * gz) {
                    for (const MACWater3D::Particle& p : sim->particles) {
                        if (p.phase == MACWater3D::kPhaseAir || p.age < 0.0f) continue;
                        if (stream && p.y > bandLo && p.y < bandHi) s.streamParticleR = std::max(s.streamParticleR, std::hypot((double)p.x - sx0, (double)p.z - sz0));
                        if (!inAir(p.x, p.y, p.z)) continue;
                        ++s.air;
                        if (raster(p.x, p.y, p.z) >= iso) ++s.airSurface;
                    }
                    std::vector<float> drops;
                    if (!c.noDrops) s.sparseFound = sim->sparseDisplayParticles(iso, nullptr, 4000000, drops);
                    for (std::size_t q = 0; q + 2 < drops.size(); q += 3) {
                        if (stream && drops[q + 1] > bandLo && drops[q + 1] < bandHi)
                            s.streamDropR = std::max(s.streamDropR, std::hypot((double)drops[q] - sx0, (double)drops[q + 2] - sz0) + rDrop);
                        if (!inAir(drops[q], drops[q + 1], drops[q + 2])) continue;
                        ++s.airDrops;
                        if (raster(drops[q], drops[q + 1], drops[q + 2]) >= iso * 1.001f) ++s.dropsOnSurface;
                    }
                    if (stream) {
                        // the surface's radius in the band: cells at or above the threshold per row, as a disc
                        double cells = 0.0; int rows = 0;
                        for (int j = (int)(bandLo / dx); j <= (int)(bandHi / dx) && j < gy; ++j) {
                            ++rows;
                            for (int k = 0; k < gz; ++k)
                                for (int i = 0; i < gx; ++i) if (wf[(std::size_t)(i + gx * (j + gy * k))] >= iso) cells += 1.0;
                        }
                        s.streamSurfaceR = rows ? std::sqrt(cells / rows / kPi) * dx : 0.0;
                    }
                }
                if (!c.quiet)
                    std::cout << "AUDIT_DISPLAY t=" << fmt(s.t, 3) << " in_air=" << s.air << " shown_by_surface=" << s.airSurface << " drops=" << s.airDrops
                              << " drops_on_surface=" << s.dropsOnSurface << " sparse_all=" << s.sparseFound
                              << " stream_radius_mm surface=" << fmt(1000.0 * s.streamSurfaceR, 2) << " drops=" << fmt(1000.0 * s.streamDropR, 2) << " particles=" << fmt(1000.0 * s.streamParticleR, 2) << "\n";
            }
            if (c.energy && !c.quiet) {
                // the liquid's energy and, since the last sample, the mean power of each stage (CPU steps only)
                const MACWater3D::ParticleEnergy e = sim->particleEnergy();
                MACWater3D::EnergyAudit& a = sim->energyAudit;
                const double span = std::max(1.0e-9, tNow - energyT);
                auto mw = [&](double joules) { return fmt(1000.0 * joules / span, 4); };
                std::cout << "AUDIT_ENERGY t=" << fmt(tNow, 3) << " ke_mJ=" << fmt(1000.0 * e.kineticLiquid, 4) << " pe_J=" << fmt(e.potentialLiquid, 6)
                          << " | liquid mW: relax " << mw(a.relaxLiquid) << " bump " << mw(a.bumpLiquid) << " g2p " << mw(a.g2pLiquid) << " advect " << mw(a.advectLiquid)
                          << " g2p+advect " << mw(a.g2pLiquid + a.advectLiquid) << " reseed " << mw(a.reseedLiquidLiquid) << " from_phi " << mw(a.liquidFromPhi)
                          << " | pressure work mW: density " << mw(a.sourceDensity) << " pocket " << mw(a.sourcePocket) << " volume " << mw(a.sourceVolume)
                          << " | steps " << a.steps << "\n";
                a = MACWater3D::EnergyAudit();
                energyT = tNow;
            }
            R.samples.push_back(s);
            const double delivered = nozzle ? sim->emitterReport(0).delivered : 0.0;
            if (!c.quiet)
                std::cout << "AUDIT " << fmt(s.t, 3) << " " << s.n << " " << s.inside << " " << s.outside << " " << s.passage << " " << s.material
                          << " | " << fmt(1000.0 * s.n * pv, 4) << " " << fmt(1000.0 * ((R.n0 + R.brushed) * pv + delivered), 4)
                          << " | " << R.crossIn << " " << R.crossOut << " " << R.tunnels << " " << R.jumps
                          << " | " << R.deleted << "(" << R.thinned << "," << R.left << "," << (long long)R.otherDeleted() << ")"
                          << " | " << R.created << "(" << R.emitted << "," << R.brushed << "," << R.reseeded << ")"
                          << " | " << fmt(s.insideRms, 4) << " " << fmt(s.insideMax, 3) << " " << fmt(s.rms, 4) << " " << fmt(s.gridMax, 3)
                          << " " << fmt(s.dt, 4) << " " << fmt(s.insideHeight / dx, 3)
                          << " | fastest " << fmt(s.fastSpeed, 2) << " at " << fmt(s.fastX, 1) << "," << fmt(s.fastY, 1) << "," << fmt(s.fastZ, 1) << " phi " << fmt(s.fastPhi, 2) << " | core_density " << fmt(s.coreDensity, 4)
                          << " | centre_mm " << fmt(1000.0 * s.insideX, 3) << " " << fmt(1000.0 * s.insideZ, 3) << " mean_uw_mm_s " << fmt(1000.0 * s.insideU, 2) << " " << fmt(1000.0 * s.insideW, 2) << "\n";
        }
    }
    R.nEnd = R.samples.empty() ? R.n0 : R.samples.back().n;
    R.deliveredParticles = nozzle ? sim->emitterReport(0).delivered / pv : 0.0;
    R.ok = !R.stopped;
    if (R.stopped) {
        const std::string what = "solid=" + c.solid + " source=" + c.source + " cells_per_step=" + std::to_string(c.cfl) + " stopped at t = " +
                                 std::to_string(R.stoppedAt) + " s after " + std::to_string(R.steps) + " steps: " + R.stoppedText;
        const bool beyond = c.cfl > kAuditStepCellsTested;
        ++(beyond ? g_auditStoppedBeyond : g_auditStoppedRuns);
        std::string& text = beyond ? g_auditStoppedBeyondText : g_auditStoppedText;
        text += (text.empty() ? "" : " | ") + what;
        std::cout << "AUDIT_STOPPED " << what << std::endl;
    }
    if (!c.quiet) {
        std::cout << "AUDIT_SUM solid=" << c.solid << " source=" << c.source << " backend=" << (R.cuda ? "gpu" : "cpu")
                  << " steps=" << R.steps << " small_steps=" << R.smallSteps << " max_cells_per_step=" << fmt(R.maxCellsPerStep, 3)
                  << " max_grid_speed=" << fmt(R.maxGridSpeed, 2) << " first_non_finite_s=" << fmt(R.firstNonFinite, 3)
                  << " n0=" << R.n0 << " n_end=" << R.nEnd << " nozzle_particles=" << fmt(R.deliveredParticles, 1) << " brushed=" << R.brushed
                  << " count_error=" << fmt((double)R.nEnd - (double)R.n0 - R.deliveredParticles - (double)R.brushed, 1)
                  << " cross_in=" << R.crossIn << " cross_out=" << R.crossOut << " tunnels=" << R.tunnels << " jumps=" << R.jumps
                  << " in_solid_max=" << R.materialMax
                  << " deleted=" << R.deleted << " thinned=" << R.thinned << " left=" << R.left << " deleted_other=" << (long long)R.otherDeleted()
                  << " deleted_inside=" << R.thinInside << " deleted_outside=" << R.thinOutside << " deleted_near_solid=" << R.deletedNearSolid
                  << " created=" << R.created << " at_nozzle=" << R.emitted << " reseeded=" << R.reseeded << " reseeded_stat=" << R.reseededStat
                  << " reseeded_inside=" << R.reseedInside << " reseeded_outside=" << R.reseedOutside << "\n";
    }
    if (c.tp && tpTime > 0.0) {
        R.tpStepsRun = tpStepsStat / tpTime;
        R.tpStepsParticles = tpStepsPart / tpTime;
        R.tpAirWallShare = tpAirWallSteps / tpStepsStat;
        if (tpHoleSteps > 0.0) {
            R.tpAirCutCells = (tpHole[0][0] + tpHole[1][0] + tpHole[2][0] + tpHole[3][0] + tpHole[4][0]) / tpHoleSteps;
            R.tpAirWholeCells = tpHole[5][0] / tpHoleSteps;
            R.tpAirCutShare = tpCutUnder > 0.0 ? R.tpAirCutCells * tpHoleSteps / tpCutUnder : 0.0;
        }
    }
    if (c.divProbe) {
        sim->syncHostAll();
        (void)sim->copyDebugSlice(MACWater3D::SliceAxis::XY, 0, MACWater3D::DebugField::Divergence);   // the host solver builds the field on request
        const std::vector<float>& openV = sim->cellOpenFractions();
        const std::size_t cells = (std::size_t)sim->nx * sim->ny * sim->nz;
        const bool byPhi = twoPhase && sim->phiProj.size() == cells;
        if (sim->divergence.size() == cells) {
            for (int k = 1; k < sim->nz - 1; ++k) for (int j = 1; j < sim->ny - 1; ++j) for (int i = 1; i < sim->nx - 1; ++i) {
                const std::size_t id = (std::size_t)(i + sim->nx * (j + sim->ny * k));
                if (sim->solid[id]) continue;
                const double a = std::fabs((double)sim->divergence[id]);
                const float op = openV.empty() ? 1.0f : openV[id];
                if (!(byPhi ? sim->phiProj[id] < 0.0f : sim->liquid[id] != 0)) { if (op < 1.0f) R.divCutDry = std::max(R.divCutDry, a); continue; }
                if (op < 1.0f) R.divCut = std::max(R.divCut, a);
                else if (phiAt((i + 0.5) * dx - o.x, (j + 0.5) * dx - o.y, (k + 0.5) * dx - o.z) > 2.0 * dx) R.divWhole = std::max(R.divWhole, a);
            }
        }
        if (!c.quiet) std::cout << "AUDIT_DIV largest |divergence field| in liquid cut cells " << fmt(R.divCut, 4) << " 1/s, in whole liquid cells over 2 cells from the solid " << fmt(R.divWhole, 4) << " 1/s, in cut cells that are not liquid " << fmt(R.divCutDry, 4) << " 1/s\n";
    }
    if (c.tp && !c.quiet && tpTime > 0.0) {
        std::cout << "AUDIT_TP_SUM steps per simulated second: as run " << fmt(tpStepsStat / tpTime, 1) << " | by faces of the field's own phase " << fmt(tpStepsUsed / tpTime, 1)
                  << " | by particle speeds " << fmt(tpStepsPart / tpTime, 1) << " | by the liquid field alone " << fmt(tpStepsLiq / tpTime, 1)
                  << " | by liquid faces in use and liquid particles " << fmt(tpStepsLiqUsed / tpTime, 1) << " | at the cap " << fmt(1.0 / c.dtCap, 1) << "\n";
        if (tpHoleSteps > 0.0) {
            static const char* kOpen[6] = {"open<0.1", "<0.25", "<0.5", "<0.75", "<1", "whole"};
            std::cout << "AUDIT_TP_HOLES air cells under the liquid inside the glass (2 cells below the level, outside the stream), per step, without / with air particles:";
            for (int b = 0; b < 6; ++b) std::cout << " " << kOpen[b] << " " << fmt(tpHole[b][0] / tpHoleSteps, 2) << "/" << fmt(tpHole[b][1] / tpHoleSteps, 2);
            std::cout << " | whole ones over 2 cells from the solid " << fmt(tpHoleFar / tpHoleSteps, 2) << " | cut cells at that depth " << fmt(tpCutUnder / tpHoleSteps, 1)
                      << ", air without air particles " << fmt(100.0 * R.tpAirCutShare, 2) << " % of them\n";
        }
        std::vector<std::pair<double, std::string>> rows;
        for (const auto& kv : tpClass) rows.push_back({(double)kv.second.first, kv.first});
        std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        for (const auto& r : rows)
            std::cout << "AUDIT_TP_CLASS " << fmt(100.0 * r.first / tpStepsStat, 1) << " % of steps, " << fmt(100.0 * tpClass[r.second].second / tpTime, 1) << " % of time: " << r.second << "\n";
    }
    if (c.holes && !c.quiet && holeSteps > 0)
        std::cout << "AUDIT_HOLES air cells under the liquid inside, per step: open<0.1 " << fmt((double)holeBins[0] / holeSteps, 3) << " <0.25 " << fmt((double)holeBins[1] / holeSteps, 3)
                  << " <0.5 " << fmt((double)holeBins[2] / holeSteps, 3) << " <0.75 " << fmt((double)holeBins[3] / holeSteps, 3) << " <1 " << fmt((double)holeBins[4] / holeSteps, 3)
                  << " whole " << fmt((double)holeBins[5] / holeSteps, 3) << " | no wet neighbour " << fmt((double)holeKind[0] / holeSteps, 3) << " a dry whole neighbour " << fmt((double)holeKind[1] / holeSteps, 3)
                  << " dry cut neighbours only " << fmt((double)holeKind[2] / holeSteps, 3) << " all wet " << fmt((double)holeKind[3] / holeSteps, 3) << " (" << holeSteps << " steps)"
                  << " | whole ones by distance of the centre from the solid: <1 cell " << fmt((double)holeDist[0] / holeSteps, 3) << " <2 " << fmt((double)holeDist[1] / holeSteps, 3)
                  << " <3 " << fmt((double)holeDist[2] / holeSteps, 3) << " further " << fmt((double)holeDist[3] / holeSteps, 3) << "\n";
    if (c.profile && !c.quiet) {
        // radial profile (glass: about its axis; else about the tank centre):
        // liquid depth = particles x volume / ring area, and rms speed
        sim->syncHostParticles();
        const double ax = c.solid == "glass" ? g.cx : 0.5 * tank.x, az = c.solid == "glass" ? g.cz : 0.5 * tank.z;
        const int bins = 60;
        const double bw = 0.5 * dx;
        std::vector<double> cnt((std::size_t)bins, 0.0), sq((std::size_t)bins, 0.0), low((std::size_t)bins, 0.0);
        for (const MACWater3D::Particle& p : sim->particles) {
            const double x = p.x - o.x, y = p.y - o.y, z = p.z - o.z;
            const int b = (int)(std::hypot(x - ax, z - az) / bw);
            if (b < 0 || b >= bins) continue;
            cnt[(std::size_t)b] += 1.0;
            sq[(std::size_t)b] += (double)p.u * p.u + (double)p.v * p.v + (double)p.w * p.w;
            if (y < g.rimY || c.solid != "glass") low[(std::size_t)b] += 1.0;
        }
        std::cout << "AUDIT_PROFILE cols: r_cells particles depth_cells rms_speed\n";
        for (int b = 0; b < bins; ++b) {
            const double r0 = b * bw, r1 = r0 + bw;
            const double area = kPi * (r1 * r1 - r0 * r0);
            std::cout << "AUDIT_PROFILE " << fmt(0.5 * (r0 + r1) / dx, 2) << " " << (long long)cnt[(std::size_t)b] << " "
                      << fmt(cnt[(std::size_t)b] * pv / area / dx, 3) << " " << fmt(cnt[(std::size_t)b] > 0 ? std::sqrt(sq[(std::size_t)b] / cnt[(std::size_t)b]) : 0.0, 4) << "\n";
        }
        // the cells along the outside of the glass, by open volume and height row
        sim->syncHostAll();
        const std::vector<float>& openW = sim->cellOpenFractions();
        if (!openW.empty() && c.solid == "glass") {
            std::vector<int> pc((std::size_t)(sim->nx * sim->ny * sim->nz), 0);
            for (const MACWater3D::Particle& p : sim->particles) {
                const int i = (int)(p.x / dx), j = (int)(p.y / dx), k = (int)(p.z / dx);
                if (i < 0 || j < 0 || k < 0 || i >= sim->nx || j >= sim->ny || k >= sim->nz) continue;
                ++pc[(std::size_t)(i + sim->nx * (j + sim->ny * k))];
            }
            const int j0 = (int)std::lround(o.y / dx);
            const double ppc = (double)sim->params.particlesPerCell;
            static const char* kinds[8] = {"covered", "open<0.1", "open<0.25", "open<0.5", "open<0.75", "open<1", "whole_near", "whole_far"};
            std::cout << "AUDIT_WALL cols: row kind cells liquid occupied particles_per_cell fill(particles/(ppc*open)) mean_open\n";
            for (int row = 0; row < 4; ++row) {
                double n[8] = {}, liq[8] = {}, occ[8] = {}, cp[8] = {}, opn[8] = {};
                const int j = j0 + row;
                for (int k = 1; k < sim->nz - 1; ++k)
                    for (int i = 1; i < sim->nx - 1; ++i) {
                        const std::size_t id = (std::size_t)(i + sim->nx * (j + sim->ny * k));
                        const double x = (i + 0.5) * dx - o.x, y = (j + 0.5) * dx - o.y, z = (k + 0.5) * dx - o.z;
                        if (std::hypot(x - g.cx, z - g.cz) < 12.0 * dx) continue;
                        const double ph = phiAt(x, y, z) / dx;
                        if (ph > 4.0) continue;
                        const float op = openW[id];
                        int kind;
                        if (sim->solid[id]) kind = 0;
                        else if (op >= 1.0f) kind = ph < 1.5 ? 6 : 7;
                        else kind = op < 0.1f ? 1 : (op < 0.25f ? 2 : (op < 0.5f ? 3 : (op < 0.75f ? 4 : 5)));
                        n[kind] += 1.0; liq[kind] += sim->liquid[id] ? 1.0 : 0.0; occ[kind] += pc[id] > 0 ? 1.0 : 0.0; cp[kind] += pc[id]; opn[kind] += op;
                    }
                for (int q = 0; q < 8; ++q)
                    if (n[q] > 0.0)
                        std::cout << "AUDIT_WALL " << row << " " << kinds[q] << " " << (long long)n[q] << " " << (long long)liq[q] << " " << (long long)occ[q] << " "
                                  << fmt(cp[q] / n[q], 2) << " " << fmt(opn[q] > 0.0 ? cp[q] / (ppc * opn[q]) : 0.0, 2) << " " << fmt(opn[q] / n[q], 3) << "\n";
            }
        }
    }
    if (c.map && !c.quiet && !mapSum.empty() && !mapUr.empty()) {
        // the part of the kinetic energy carried by the flow averaged over the last quarter and about the axis
        double all = 0.0, meridional = 0.0, swirl = 0.0, biggest = 0.0;
        for (std::size_t q = 0; q < mapSum.size(); ++q) {
            const double n = mapCount[q];
            if (n <= 0.0) continue;
            all += mapSum[q];
            const double ur = mapUr[q] / n, uy = mapUy[q] / n, ut = mapUt[q] / n;
            meridional += n * (ur * ur + uy * uy);
            swirl += n * ut * ut;
            biggest = std::max(biggest, std::sqrt(ur * ur + uy * uy + ut * ut));
        }
        std::cout << "AUDIT_FLOW last quarter, liquid inside: rms " << fmt(1000.0 * std::sqrt(all / std::max(1.0, std::accumulate(mapCount.begin(), mapCount.end(), 0.0))), 2)
                  << " mm/s; steady flow about the axis carries " << fmt(100.0 * (meridional + swirl) / std::max(1.0e-30, all), 1) << " % of the kinetic energy (in the r-y plane "
                  << fmt(100.0 * meridional / std::max(1.0e-30, all), 1) << " %, swirl " << fmt(100.0 * swirl / std::max(1.0e-30, all), 1) << " %), its fastest bin " << fmt(1000.0 * biggest, 2) << " mm/s\n";
    }
    if (c.map && !c.quiet && !mapSum.empty()) {
        std::cout << "AUDIT_MAP rms speed (mm/s) of the liquid inside over the last quarter; rows: height in cells (top first), columns: "
                  << (c.solid == "pipe" ? "x along the pipe, 2 cells each" : "distance from the axis in cells") << "\n";
        int top = 0;
        for (int b = 0; b < mapH; ++b) for (int a = 0; a < mapW; ++a) if (mapCount[(std::size_t)a + (std::size_t)mapW * b] > 0) top = std::max(top, b);
        int right = 0;
        for (int b = 0; b < mapH; ++b) for (int a = 0; a < mapW; ++a) if (mapCount[(std::size_t)a + (std::size_t)mapW * b] > 0) right = std::max(right, a);
        for (int b = top; b >= 0; --b) {
            std::cout << "AUDIT_MAP " << std::setw(3) << b << " |";
            for (int a = 0; a <= right; ++a) {
                const double n = mapCount[(std::size_t)a + (std::size_t)mapW * b];
                if (n <= 0) std::cout << "     .";
                else std::cout << std::setw(6) << (int)std::lround(1000.0 * std::sqrt(mapSum[(std::size_t)a + (std::size_t)mapW * b] / n));
            }
            std::cout << "\n";
        }
    }
    if (!c.dump.empty()) {
        sim->syncHostParticles();
        std::FILE* f = std::fopen(c.dump.c_str(), "w");
        if (f) {
            std::fprintf(f, "# x y z (tank metres) u v w id region phi_cells; dx=%g tank=%g,%g,%g\n", dx, tank.x, tank.y, tank.z);
            for (const MACWater3D::Particle& p : sim->particles) {
                const double x = p.x - o.x, y = p.y - o.y, z = p.z - o.z;
                std::fprintf(f, "%.5f %.5f %.5f %.4f %.4f %.4f %lld %d %.3f\n", x, y, z, p.u, p.v, p.w, std::llround((double)p.age), g.region(x, y, z), phiAt(x, y, z) / dx);
            }
            std::fclose(f);
        }
    }
    return R;
}

int runSolidAuditFromArgs(int argc, char** argv, const Options& opt) {
    AuditCase c;
    c.gpu = opt.backend != "cpu";
    std::string s;
    stringArg(argc, argv, "--audit-solid", c.solid);
    stringArg(argc, argv, "--audit-container", c.container);
    stringArg(argc, argv, "--audit-source", c.source);
    if (stringArg(argc, argv, "--audit-pos", s)) auditVec(s, c.pos, 3);
    if (stringArg(argc, argv, "--audit-lps", s)) c.lps = (float)std::atof(s.c_str());
    if (stringArg(argc, argv, "--audit-mm", s)) c.mm = (float)std::atof(s.c_str());
    if (stringArg(argc, argv, "--audit-brush-radius", s)) c.brushRadius = (float)std::atof(s.c_str());
    if (stringArg(argc, argv, "--audit-brush-vel", s)) auditVec(s, c.brushVel, 3);
    if (stringArg(argc, argv, "--audit-pour", s)) c.pour = std::atof(s.c_str());
    if (stringArg(argc, argv, "--audit-time", s)) c.simTime = std::atof(s.c_str());
    if (stringArg(argc, argv, "--audit-every", s)) c.every = std::atof(s.c_str());
    if (stringArg(argc, argv, "--audit-dtcap", s)) c.dtCap = (float)std::atof(s.c_str());
    if (stringArg(argc, argv, "--audit-cfl", s)) c.cfl = (float)std::atof(s.c_str());
    if (stringArg(argc, argv, "--audit-dtmin", s)) c.dtMin = (float)std::atof(s.c_str());
    if (stringArg(argc, argv, "--audit-pool", s)) c.pool = (float)std::atof(s.c_str());
    if (stringArg(argc, argv, "--audit-fill", s)) c.fill = (float)std::atof(s.c_str());
    if (stringArg(argc, argv, "--audit-kick", s)) auditVec(s, c.kick, 3);
    if (stringArg(argc, argv, "--audit-grid", s)) { float g3[3]; if (auditVec(s, g3, 3)) { c.nx = (int)g3[0]; c.ny = (int)g3[1]; c.nz = (int)g3[2]; } }
    if (stringArg(argc, argv, "--audit-box", s)) c.box = (float)std::atof(s.c_str());
    if (stringArg(argc, argv, "--audit-open-top", s)) c.openTop = std::atoi(s.c_str()) != 0;
    if (stringArg(argc, argv, "--audit-events", s)) c.events = std::atoi(s.c_str());
    if (stringArg(argc, argv, "--audit-profile", s)) c.profile = std::atoi(s.c_str()) != 0;
    if (stringArg(argc, argv, "--audit-map", s)) c.map = std::atoi(s.c_str()) != 0;
    if (stringArg(argc, argv, "--audit-holes", s)) c.holes = std::atoi(s.c_str()) != 0;
    if (stringArg(argc, argv, "--audit-display", s)) c.display = std::atoi(s.c_str()) != 0;
    if (stringArg(argc, argv, "--audit-energy", s)) c.energy = std::atoi(s.c_str()) != 0;
    if (stringArg(argc, argv, "--audit-spike", s)) c.spike = (float)std::atof(s.c_str());
    if (stringArg(argc, argv, "--audit-tp", s)) c.tp = std::atoi(s.c_str()) != 0;
    if (stringArg(argc, argv, "--audit-tp-every", s)) c.tpEvery = std::max(1, std::atoi(s.c_str()));
    if (stringArg(argc, argv, "--audit-tp-from", s)) c.tpFrom = std::atof(s.c_str());
    if (stringArg(argc, argv, "--audit-div", s)) c.divProbe = std::atoi(s.c_str()) != 0;
    stringArg(argc, argv, "--audit-dump", c.dump);
    if (stringArg(argc, argv, "--audit-set", s)) {
        std::stringstream ss(s);
        std::string kv;
        while (std::getline(ss, kv, ',')) {
            const std::size_t eq = kv.find('=');
            if (eq != std::string::npos) c.set[kv.substr(0, eq)] = (float)std::atof(kv.substr(eq + 1).c_str());
        }
    }
    if (stringArg(argc, argv, "--audit-break", s)) { c.noPath = s == "no_path"; c.noPush = s == "no_push"; c.brushThrough = s == "brush_through"; c.noExtend = s == "no_extend"; c.loseParticle = s == "lose_particle"; c.bumpThrough = s == "bump_through"; if (s == "sticky") c.sticky = true; c.plainDivergence = s == "plain_divergence"; }
    if (stringArg(argc, argv, "--audit-first-step-hint", s)) c.firstStepHint = std::atoi(s.c_str()) != 0;
    std::cout << std::setprecision(6);
    const AuditResult r = runSolidAudit(c);
    return r.ok ? 0 : 1;
}

// ---------------------------------------------------------------------------
// Scored rows of the audit (Water3DBenchmark --solid-test, --only audit or
// cross | brush | count | bodies | calm | objects).  The viewer's tank (64 x 64
// x 48 cells, 1 m box) and its presets.  Every expected value is exact (a
// particle count) or a physical bound; --solid-break NAME injects one error:
//   no_path        particles pushed out along the gradient only (S11)
//   brush_through  the sphere source fills cells behind a wall (S12)
//   lose_particle  one particle is deleted half way through the run (S13, S14)
//   no_extend      empty cells are never counted liquid: holes under water (S15)
//   no_drops       sparse water is not drawn, as before 2026-11-19 (S17)
//   no_extend      (two-phase) cut cells without particles under the water stay air (S18 holes)
//   bump_through   two-phase bumping ignores the solid's surface (S18 wall)
//   plain_divergence  the divergence field ignores the cut faces' open areas and the air (S19)
// ---------------------------------------------------------------------------
void solidAuditRows(const Options& opt) {
    auto want = [&](const char* name) {
        return opt.only.empty() || opt.only == "audit" || std::string(name).find(opt.only) != std::string::npos;
    };
    const bool gpu = opt.backend != "cpu";
    const std::string tag = backendTag(opt);
    auto base = [&]() {
        AuditCase c;
        c.gpu = gpu;
        c.quiet = true;
        c.noPath = solidBreak("no_path");
        c.noPush = solidBreak("no_push");
        c.brushThrough = solidBreak("brush_through");
        c.noExtend = solidBreak("no_extend");
        c.loseParticle = solidBreak("lose_particle");
        c.noDrops = solidBreak("no_drops");
        c.bumpThrough = solidBreak("bump_through");
        c.plainDivergence = solidBreak("plain_divergence");
        return c;
    };
    auto through = [](const AuditResult& r) { return (double)(r.crossIn + r.crossOut + r.tunnels); };
    auto noteOf = [](const AuditResult& r) {
        return std::to_string(r.n0) + " -> " + std::to_string(r.nEnd) + " particles, " + std::to_string(r.steps) + " steps, fastest face x dt up to " +
               fmt(r.maxCellsPerStep, 3) + " cells" + (r.stopped ? "; THE RUN WAS STOPPED at t = " + fmt(r.stoppedAt, 3) + " s (" + r.stoppedText + ")" : "");
    };
    g_auditStoppedRuns = 0;
    g_auditStoppedText.clear();
    g_auditStoppedBeyond = 0;
    g_auditStoppedBeyondText.clear();

    // S11. A glass half full thrown at its wall: no particle through the
    // 2-cell wall, with the step rule at 0.5, 1, 2 and 4 cells per step and
    // with a first step at the cap (the solver knows no speed before its
    // first step: 5.8 cells here).
    if (want("cross")) {
        for (float cfl : {0.5f, 1.0f, 2.0f, 4.0f, 0.0f}) {
            AuditCase c = base();
            c.solid = "glass"; c.source = "none"; c.fill = 0.5f;
            c.kick[0] = 1.5f; c.kick[1] = 0.4f; c.kick[2] = 0.9f;
            c.simTime = 1.5; c.every = 0.5; c.dtCap = 0.05f;
            c.cfl = cfl > 0.0f ? cfl : 0.9f;
            c.firstStepHint = cfl > 0.0f;
            const AuditResult r = runSolidAudit(c);
            const std::string id = cfl > 0.0f ? ("S11_wall_crossings_" + fmt(cfl, 2) + "_cells_" + tag) : ("S11_wall_crossings_first_step_at_cap_" + tag);
            addUnitRow(id, cfl > 0.0f ? "particles through the wall of the viewer's glass, half full, thrown at 1.8 m/s (step rule at this many cells per step)"
                                      : "the same with the first step at the 50 ms cap (5.8 cells)",
                       through(r), 0.0, 0.0, false, "particles", noteOf(r));
        }
    }

    // S12. The brush held just above a pipe: nothing appears in the bore
    // behind the wall.
    if (want("brush")) {
        AuditCase c = base();
        c.solid = "pipe"; c.source = "brush";
        c.pos[0] = 0.5f; c.pos[1] = 0.63f; c.pos[2] = 0.5f;
        c.pour = 0.5; c.simTime = 0.5; c.every = 0.25;
        const AuditResult r = runSolidAudit(c);
        addUnitRow("S12_brush_behind_wall_" + tag, "particles in the bore of the viewer's pipe after the brush was held just above it for 0.5 s",
                   r.samples.empty() ? kNaN : (double)r.samples.back().inside, 0.0, 0.0, false, "particles", std::to_string(r.brushed) + " particles painted");
        addUnitRow("S12_brush_through_wall_" + tag, "particles through the pipe's wall in that run", through(r), 0.0, 0.0, false, "particles");
    }

    // S13. A glass filled to the rim and poured into for 1.5 s (it overflows):
    // the particle count is start + delivered exactly, every deleted id is
    // accounted for, nothing goes through the wall, and no face runs faster
    // than twice the free fall from the nozzle to the floor.
    if (want("count")) {
        AuditCase c = base();
        c.solid = "glass"; c.source = "nozzle"; c.fill = 0.97f;
        c.pour = 1.5; c.simTime = 2.5; c.every = 0.5;
        const AuditResult r = runSolidAudit(c);
        addUnitRow("S13_overflow_count_" + tag, "particle count of an overflowing glass against start + delivered",
                   (double)r.nEnd - (double)r.n0 - r.deliveredParticles, 0.0, 0.0, false, "particles", noteOf(r));
        addUnitRow("S13_overflow_deleted_unaccounted_" + tag, "particle ids that disappeared and are not in the reseeding's or the open top's count",
                   r.otherDeleted(), 0.0, 0.0, false, "particles", std::to_string(r.deleted) + " deleted, " + std::to_string(r.thinned) + " by the reseeding");
        addUnitRow("S13_overflow_through_wall_" + tag, "particles through the glass's wall while it overflows", through(r), 0.0, 0.0, false, "particles");
        const double fall = std::sqrt(1.0 + 2.0 * 9.8 * 0.85 * 0.9375);   // nozzle exit 1 m/s, 0.80 m above the floor
        addUnitRow("S13_overflow_fastest_face_" + tag, "fastest grid face of any step over the free-fall speed from the nozzle to the floor",
                   r.maxGridSpeed / fall, 1.0, 100.0, true, "1", "bound: twice the free fall (" + fmt(fall, 3) + " m/s); 23 m/s before 2026-11-19",
                   "faces of the cut cells at the overflowing rim: a face a solid nearly closes takes the speed flux / open area, and the bound on the free-surface "
                   "gradient there is 4 (ghostFluidThetaFace); 1.3-3.6 from run to run and between the backends, 26-160 m/s on single steps of a 5 s overflow; "
                   "no particle is thrown by it (0 jumps, 0 through the wall); rows 17 / 28");
    }

    // S14. Water sloshing in the glass with water sloshing around it and no
    // way over the rim: the two bodies keep their particles.
    if (want("bodies")) {
        AuditCase c = base();
        c.solid = "glass"; c.source = "none"; c.fill = 0.6f; c.pool = 2.0f;
        c.kick[0] = 0.6f; c.kick[2] = 0.3f;
        c.simTime = 3.0; c.every = 0.5;
        const AuditResult r = runSolidAudit(c);
        int over = 0;
        for (const AuditSample& s : r.samples) over = std::max(over, s.passage);
        // inside(end) - inside(start) + out over the rim - back over the rim: zero unless a particle changed
        // body through the wall or by the reseeding
        const double change = r.samples.empty() ? kNaN : (double)r.samples.back().inside - (double)r.samples.front().inside +
                              (double)(r.samples.back().rimOut - r.samples.front().rimOut) - (double)(r.samples.back().rimIn - r.samples.front().rimIn);
        addUnitRow("S14_glass_keeps_its_particles_" + tag, "particles inside the glass, end minus start plus those that left over the rim, after 3 s of sloshing with water around it",
                   change, 0.0, 0.0, false, "particles",
                   std::to_string(r.samples.empty() ? 0 : r.samples.front().inside) + " inside; before 2026-11-19 the reseeding moved 1503 out");
        addInfoRow("S14_over_the_rim_" + tag, "most particles above the rim at a sample of that run", (double)over, 0.0, "particles",
                   "0-2: the run-up at the wall throws a particle (faces at the wall 2.5-3 m/s from a 0.67 m/s slosh; free-surface faces of cut cells, rows 17 / 28)");
        addUnitRow("S14_through_wall_" + tag, "particles through the glass's wall in that run", through(r), 0.0, 0.0, false, "particles");
        addUnitRow("S14_count_" + tag, "particle count, end minus start", (double)r.nEnd - (double)r.n0, 0.0, 0.0, false, "particles");
    }

    // S15. 10 L poured into the glass in 2 s, then left alone until 14 s.
    if (want("calm")) {
        AuditCase c = base();
        c.solid = "glass"; c.source = "nozzle";
        c.pour = 2.0; c.simTime = 14.0; c.every = 0.5;
        const AuditResult r = runSolidAudit(c);
        double early = 0.0, late = 0.0, height = 0.0, lateMax = 0.0, density = 0.0;
        int nEarly = 0, nLate = 0, nH = 0;
        for (const AuditSample& s : r.samples) {
            if (s.t > 7.9 && s.t <= 10.1) { early += s.insideRms; ++nEarly; }
            if (s.t > 11.9) { late += s.insideRms; ++nLate; lateMax = std::max(lateMax, s.gridMax); }
            if (s.t > 9.9) { height += s.insideHeight; density += s.coreDensity; ++nH; }
        }
        early = nEarly ? early / nEarly : kNaN; late = nLate ? late / nLate : kNaN; height = nH ? height / nH : kNaN; density = nH ? density / nH : kNaN;
        const double ri = 0.25 * std::min(0.9375, 0.6875);
        const double depth = r.deliveredParticles * r.particleVolume / (kPi * ri * ri);
        addUnitRow("S15_glass_jumps_" + tag, "particles that moved further in a step than 2 cells + 2 x their speed x dt, pour and 12 s after it",
                   (double)r.jumps, 0.0, 0.0, false, "particles", noteOf(r) + "; 4-66 per run before 2026-11-19 (zero-pressure holes at the wall)");
        (void)height;
        addUnitRow("S15_glass_density_" + tag, "particles per cell over particlesPerCell in the bulk of the water in the glass, 8-12 s after the pour",
                   density, 1.0, 3.0, true, "1", "the liquid keeps its volume; 6 % too dense (the level 6 % low) before 2026-11-19: zero-pressure holes at the wall took it in");
        addUnitRow("S15_glass_rest_rms_" + tag, "rms particle speed in the glass 10-12 s after the pour over sqrt(g depth)",
                   late / std::sqrt(9.8 * depth), 0.0, 0.03, false, "1", "bound 3 %: " + fmt(1000.0 * 0.03 * std::sqrt(9.8 * depth), 3) + " mm/s; measured " + fmt(1000.0 * late, 3) + " mm/s");
        addUnitRow("S15_glass_rest_decays_" + tag, "that rms over the rms 6-8 s after the pour (water left alone does not speed up)",
                   late / early, 0.5, 100.0, true, "1", "bound: at most 1");
        addInfoRow("S15_glass_rest_fastest_face_" + tag, "fastest grid face 10-12 s after the pour over sqrt(2 g depth)", lateMax / std::sqrt(2.0 * 9.8 * depth), 0.0, "1",
                   "free-surface faces at the wall (the surface's count noise, rows 17 / 28)");
    }

    // S18. Two-phase (MultiFLIP) with the glass (2026-11-19; the user: "slow
    // motion", "the water in the glass is not settling").  (a) holes: 5 L
    // poured in 1 s, then the probe of --audit-tp on every 2nd step of the 2 s
    // after the tap closes (while it runs the stream sets the step and stirs
    // air in: the old and the new code differ least there).
    // A cut cell that holds no liquid particle at that moment read "air" by
    // the level set (no air particle is ever seeded there): 79 such cells per
    // step under the water, chains of them along the wall, an "air" of 1/833
    // the density at the hydrostatic pressure: faces of 5-13 m/s (peaks over
    // 100) set half of all steps.  Rows: such cells per step; steps taken per
    // simulated second over the steps the fastest particle alone needs; the
    // share of steps set by an air face at the wall.  (b) wall: the glass
    // filled to the rim and poured into for 1 s: the film outside was
    // "bumped" along the level set's gradient through the wall (46 particles
    // in a 12 s pour).  The CPU runs 34 x 34 x 26 cells (two-phase on the
    // host costs about a second per step on the viewer's grid; the rim lies
    // on a grid plane there as in the viewer's tank, between planes the
    // crossing test counts particles sliding over the rounded rim).
    if (want("twophase_holes")) {
        AuditCase c = base();
        c.solid = "glass"; c.source = "nozzle"; c.set["twophase"] = 1.0f;
        c.pour = 1.0; c.simTime = 3.0; c.every = 0.5;
        c.tp = true; c.tpEvery = 2; c.tpFrom = c.pour;   // the 2 s after the tap closes
        if (!gpu) { c.nx = 34; c.ny = 34; c.nz = 26; }
        const AuditResult r = runSolidAudit(c);
        addUnitRow("S18_two_phase_air_cells_under_water_" + tag, "cut cells of the glass 2 cells or more under the water that are air by the level set and hold no air particle, as a share of the cut cells there (5 L poured in 1 s, the 2 s after it)",
                   r.tpAirCutShare, 0.0, gpu ? 0.07 : 0.015, false, "1", noteOf(r) + "; " + fmt(r.tpAirCutCells, 2) + " cells per step; measured 0.028 on the viewer's grid and 0.006 on the CPU's 34 x 34 x 26, "
                   "0.15 and 0.030 without the rule; the bound is a margin between the two, not physics");
        addInfoRow("S18_two_phase_air_whole_cells_" + tag, "whole cells of that kind per step (voids in the particle sampling and bubbles the refill has not reached)", r.tpAirWholeCells, 0.0, "cells");
        {
            const double ratio = r.tpStepsParticles > 0.0 ? r.tpStepsRun / r.tpStepsParticles : kNaN;
            const std::string what = "steps taken in those 2 s over the steps the fastest particle alone would need at the same step rule";
            const std::string note = fmt(r.tpStepsRun, 1) + " against " + fmt(r.tpStepsParticles, 1) + " per second; measured 1.21-1.33, 1.93 without the rule (the bound is a margin, not physics)";
            if (gpu) addUnitRow("S18_two_phase_steps_over_need_" + tag, what, ratio, 1.0, 60.0, true, "1", note);
            else addInfoRow("S18_two_phase_steps_over_need_" + tag, what, ratio, 1.0, "1", note + "; scored on the viewer's grid only: on 34 x 34 x 26 cells it reads 1.39 with and without the rule");
        }
        addUnitRow("S18_two_phase_steps_set_by_wall_air_" + tag, "share of those steps whose fastest face is an air-field face within 1.5 cells of the glass",
                   r.tpAirWallShare, 0.0, 0.50, false, "1", "measured 0.22-0.28 on the viewer's grid, 0.83 without the rule; 0.15 and 0.33 on the CPU's grid (the bound is a margin, not physics)");
        addUnitRow("S18_two_phase_through_wall_" + tag, "particles through the glass's wall in that run", through(r), 0.0, 0.0, false, "particles");
        addUnitRow("S18_two_phase_count_" + tag, "particle count against delivered", (double)r.nEnd - (double)r.n0 - r.deliveredParticles, 0.0, 0.5, false, "particles");
    }
    if (want("twophase_wall")) {
        AuditCase c = base();
        c.solid = "glass"; c.source = "nozzle"; c.set["twophase"] = 1.0f; c.fill = 0.97f;
        c.pour = 1.0; c.simTime = 2.0; c.every = 0.5;
        if (!gpu) { c.nx = 34; c.ny = 34; c.nz = 26; }
        const AuditResult r = runSolidAudit(c);
        addUnitRow("S18_two_phase_overflow_through_wall_" + tag, "particles through the wall of an overflowing glass, two-phase (filled to the rim, 1 s pour, 1 s more)",
                   through(r), 0.0, 0.0, false, "particles", noteOf(r));
        addUnitRow("S18_two_phase_overflow_jumps_" + tag, "particles relocated in that run (further in a step than 2 cells + 2 x speed x dt)", (double)r.jumps, 0.0, 0.0, false, "particles");
        addUnitRow("S18_two_phase_overflow_count_" + tag, "particle count against start + delivered", (double)r.nEnd - (double)r.n0 - r.deliveredParticles, 0.0, 0.5, false, "particles");
        const double fall = std::sqrt(1.0 + 2.0 * 9.8 * 0.85 * 0.9375);
        addInfoRow("S18_two_phase_overflow_fastest_face_" + tag, "fastest grid face of any step (liquid or air field) over the free-fall speed from the nozzle to the floor",
                   r.maxGridSpeed / fall, 1.0, "1", "the statistic includes the air field: air squeezed out under a film and faces of cut cells at the rim (rows 7 / 17)");
    }

    // S19. The viewer's "Divergence" field (2026-11-19; the user: "there is
    // still divergence inside the object").  It showed (uR - uL + ...) / dx of
    // the liquid field: a cut cell's closed faces keep the wall's tangential
    // velocity and carry no flux, so every cut cell under moving water showed
    // a divergence the solve does not have, drawn inside the solid's wall.
    // Row: the largest value shown in a liquid cut cell over the largest in
    // whole liquid cells away from the solid (both then show the density
    // projection's target and the solver's residual).
    if (want("divfield")) {
        for (const bool two : {false, true}) {
            AuditCase c = base();
            c.solid = "glass"; c.source = "none"; c.fill = 0.6f;
            c.kick[0] = 0.6f; c.kick[2] = 0.3f;
            c.simTime = 0.5; c.every = 0.25;
            c.divProbe = true;
            if (two) c.set["twophase"] = 1.0f;
            if (!gpu && two) { c.nx = 34; c.ny = 34; c.nz = 26; }
            const AuditResult r = runSolidAudit(c);
            const std::string id = std::string("S19_divergence_field_cut_cells_") + (two ? "two_phase_" : "") + tag;
            addUnitRow(id, "largest divergence the viewer's field shows in a liquid cut cell of a sloshing glass over the largest in whole liquid cells away from it",
                       r.divWhole > 0.0 ? r.divCut / r.divWhole : kNaN, 0.0, two ? 6.0 : 0.6, false, "1",
                       fmt(r.divCut, 4) + " against " + fmt(r.divWhole, 4) + " 1/s; before 2026-11-19 " + (two ? "14-1200 (the air field was left out)" : "1.6-1.8 (closed faces counted)") +
                       "; the bound is a margin over the measured " + (two ? "0.9-2.6" : "0.2") + ", not physics");
            if (!two) addUnitRow("S19_divergence_field_dry_cut_cells_" + tag, "the same field in cut cells that hold no liquid (single phase), over the whole liquid cells' largest",
                                 r.divWhole > 0.0 ? r.divCutDry / r.divWhole : kNaN, 0.0, 0.0, false, "1",
                                 "5.1-5.4 before 2026-11-19: the extrapolated velocity that gives the wall its free slip, constrained by no solve, drawn inside the solid");
        }
    }

    // S16. The nozzle pouring onto the pipe, the tilted box and the sphere.
    if (want("objects")) {
        for (const char* solid : {"pipe", "box", "sphere"}) {
            AuditCase c = base();
            c.solid = solid; c.source = "nozzle";
            c.pour = 2.0; c.simTime = 3.0; c.every = 0.5;
            const AuditResult r = runSolidAudit(c);
            addUnitRow(std::string("S16_") + solid + "_through_solid_" + tag, std::string("particles through the ") + solid + " under the viewer's nozzle (2 s pour, 1 s more)",
                       through(r), 0.0, 0.0, false, "particles", noteOf(r));
            addUnitRow(std::string("S16_") + solid + "_count_" + tag, "particle count against delivered", (double)r.nEnd - (double)r.n0 - r.deliveredParticles, 0.0, 0.0, false, "particles");
            addUnitRow(std::string("S16_") + solid + "_jumps_" + tag, "particles relocated (further in a step than 2 cells + 2 x speed x dt)", (double)r.jumps, 0.0, 0.0, false, "particles");
        }
    }

    // S17. Display (no solver quantity): the water that runs off an object
    // and falls to the tank.  The surface view draws the display raster at
    // 0.12; a falling sheet holds 0.3-1 particle per cell and stays under it.
    // Since 2026-11-19 every liquid particle the raster does not show is drawn
    // as a drop of its own volume (MACWater3D::sparseDisplayParticles).  Rows:
    // of the liquid in the air (over 3 cells above the floor, not inside the
    // glass), the part shown by the surface or as a drop is all of it; no
    // drop lies on water the surface already draws; a thin stream is not
    // drawn wider with the drops than the surface draws it.
    if (want("display")) {
        for (const char* solid : {"pipe", "box", "sphere", "glass"}) {
            AuditCase c = base();
            c.display = true;
            c.solid = solid; c.source = "nozzle";
            const bool glass = std::string(solid) == "glass";
            if (glass) { c.fill = 0.97f; c.pour = 2.5; c.simTime = 3.5; } else { c.pour = 3.0; c.simTime = 3.0; }
            c.every = 0.5;
            const AuditResult r = runSolidAudit(c);
            double air = 0.0, surf = 0.0, drops = 0.0, onSurf = 0.0;
            for (const AuditSample& s : r.samples) {
                if (s.t < 0.9) continue;
                air += s.air; surf += s.airSurface; drops += s.airDrops; onSurf += s.dropsOnSurface;
            }
            const std::string what = glass ? "the overflowing glass" : std::string("the ") + solid + " under the viewer's nozzle";
            addUnitRow(std::string("S17_") + solid + "_falling_water_shown_" + tag, "liquid particles in the air drawn (by the surface or as a drop) / all of them, " + what,
                       air > 0.0 ? (surf + drops) / air : kNaN, 1.0, 0.5, true, "1", std::to_string((long long)air) + " particle samples in the air");
            addInfoRow(std::string("S17_") + solid + "_shown_by_surface_alone_" + tag, "the part the surface raster shows (all the viewer drew before 2026-11-19)",
                       air > 0.0 ? surf / air : kNaN, 1.0, "1", "the rest falls at under 2.9 particles per cell of a one-cell sheet");
            addUnitRow(std::string("S17_") + solid + "_drops_on_drawn_water_" + tag, "drops at points where the surface already draws water / drops",
                       drops > 0.0 ? onSurf / drops : 0.0, 0.0, 0.001, false, "1");
        }
        for (const float boxSize : {0.256f, 0.128f}) {
            // an 8 mm stream at 1 m/s, no solid, 4 mm and 2 mm cells (a nozzle spans at least 2 cells): the
            // radius the viewer draws in mid fall
            AuditCase c = base();
            c.display = true;
            c.box = boxSize;
            c.solid = "none"; c.source = "nozzle"; c.mm = 8.0f; c.lps = 0.0503f;
            c.pour = 2.0; c.simTime = 2.0; c.every = 0.5;
            if (boxSize < 0.2f) c.dtCap = 0.01f;
            const AuditResult r = runSolidAudit(c);
            const AuditSample last = r.samples.empty() ? AuditSample() : r.samples.back();
            const double drawnBefore = last.streamSurfaceR;
            const double drawnNow = std::max(last.streamSurfaceR, last.streamDropR);
            const double truth = last.streamParticleR;   // the particles' own largest distance from the axis
            const double rDrop = (double)c.box / 64.0 * std::cbrt(3.0 / (4.0 * kPi * 8.0));   // one particle's volume as a sphere
            const double reference = drawnBefore > 0.0 ? drawnBefore : truth + rDrop;
            const std::string cells = boxSize > 0.2f ? "4mm" : "2mm";
            addUnitRow("S17_stream_" + cells + "_radius_with_drops_" + tag, "radius drawn for an 8 mm stream in mid fall with the drops / the radius the surface draws (where it draws none: the particles' own plus a drop)",
                       reference > 0.0 ? drawnNow / reference : kNaN, 1.0, 2.0, true, "1",
                       "surface " + fmt(1000.0 * last.streamSurfaceR, 2) + " mm, drops " + fmt(1000.0 * last.streamDropR, 2) + " mm, particles within " + fmt(1000.0 * truth, 2) +
                       " mm of the axis; a drop reaches its own radius (0.31 cells) beyond its particle");
            addInfoRow("S17_stream_" + cells + "_surface_radius_" + tag, "radius the surface raster draws for that stream / the particles' own", truth > 0.0 ? last.streamSurfaceR / truth : kNaN, 1.0, "1",
                       "0: the surface does not draw the stream there at all; above 1: the display blur spans 5 cells (row 28)");
        }
    }
    // 2026-12-05: a run the solver's fault check stopped proves nothing about the rows above (a stopped throw has "0
    // particles through the wall"); this row fails for every such run of this call and names them.
    addUnitRow("S_audit_runs_stopped_" + tag, "audit runs of this call, at 3 cells per step or fewer, that the solver's fault check or a zero step stopped before their end",
               (double)g_auditStoppedRuns, 0.0, 0.0, false, "runs", g_auditStoppedText.empty() ? std::string("none") : g_auditStoppedText);
    // KNOWN LIMIT (2026-12-05, measured): at 4 cells per step S11's throw blows up in about 1 run of 4 (speeds past 1e4 m/s,
    // then a particle that is not finite; the same before the speed work of 2026-12-04); at 2, 2.5 and 3 cells per step
    // none of 36 runs did.  The step rule of a run is 0.9 cells, the viewer's preview 1.8.  TIME INTEGRATION beyond its
    // range, not a wall leak: the row is kept so that every such run is on record.
    addUnitRow("S_audit_runs_stopped_over_3_cells_per_step_" + tag, "the same at more than 3 cells per step (S11's 4-cell throw)",
               (double)g_auditStoppedBeyond, 0.0, 0.0, false, "runs", g_auditStoppedBeyondText.empty() ? std::string("none") : g_auditStoppedBeyondText,
               "known limit: the run blows up at 4 cells per step in about 1 of 4; clean at 3 cells and fewer; production steps are 0.9 cells, the preview's 1.8");
}
