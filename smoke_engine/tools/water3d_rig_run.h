// Water3DRun --scene rig (2026-11-29, reports/rig-scene-2026-11-29.md): the rig of the user's CAD, set up by the
// viewer's own code (Water3DSetup::seedRig through startAsSetUp: start option SCENE=rig and the RIG_* options), stepped
// and timed like every run of the workspace as set up (Water3DSetup::FrameClock).  A path of its own: the channel's
// checks below in water3d_run.cpp are not touched.  Included once by tools/water3d_run.cpp, after its options.
//
//   build/Water3DRun --scene rig --rig-mode empty|full --rig-inlet 1|4|5|8 --rig-lps Q [--dye 1 --rig-dye 1111]
//                    --time S --fps F --out DIR [--rate-at T:Q ...] [--rig-dye-at T:MASK ...] [--pictures-every N]
//
// Output: job.txt, units.txt, frames.txt (the bake's columns + the rig's), pictures/frame_NNNNNN.png (side view
// through the depth over a top view through the height: water blue, dye red / green / white, solids grey).  No particle
// state files (--state is ignored here).  Summary lines RIG, RIG_FLOW, RIG_OUTFLOW, RIG_LEVEL, RIG_JET, RIG_FRONT, RIG_DYE,
// RIG_RATE, RIG_MIX, RIG_SOLIDS, RIG_STABLE (HASH with --hash 1).

#include "tools/water3d_rig_truth.h"   // --truth in the rig path (2026-11-30)

namespace {

int runRig(const Options& o) {
    // ---- start options: SCENE=rig (the rig's tank) and every --set / --rig-* option (start options, as the viewer's
    // VIZIOR_WATER3D_* switches)
    std::map<std::string, std::string> opts = {{"SCENE", "rig"}};
    // deliberate errors for the gate: rig_rate (the holes deliver 10 % more than the set rate), no_push (particles are not
    // pushed out of the solids), dye_surface (the dye's free-surface rule off: tracers may stay in the air)
    const auto& names = Water3DSetup::startOptionNames();
    for (const auto& kv : o.sets) {
        if (std::find(names.begin(), names.end(), kv.first) == names.end()) { std::fprintf(stderr, "--set %s: not a start option\n", kv.first.c_str()); return 2; }
        opts[kv.first] = kv.second;
    }
    UI::Settings cfg;
    Water3DSetup::applyStartOptions(cfg, [&](const char* n) -> const char* {
        auto it = opts.find(n);
        return it == opts.end() ? nullptr : it->second.c_str();
    });
    cfg.water3DBackendMode = (o.backend == "cpu") ? 1 : 2;
    // --rig-air-mm H (2026-11-30, plan step 60): the grid H mm taller with an open top (air at p = 0 above the rim, no lid)
    if (o.rigAirMM > 0.0f) {
        if (o.backend == "cpu") { std::fprintf(stderr, "--rig-air-mm runs on the card only (--backend cuda)\n"); return 2; }
        cfg.water3DTankHeight = 0.001f * (Water3DSetup::kRigHeightMM + o.rigAirMM);
        cfg.water3DOpenTop = true;
    }
    if (o.dtMax > 0.0f) cfg.dtMax = o.dtMax;
    if (o.cfl > 0.0f) cfg.cfl = o.cfl;
    if (o.dtMin >= 0.0f) cfg.dtMin = o.dtMin;
    cfg.water3DMaxParticles = std::clamp(cfg.water3DMaxParticles, 10000, 50000000);
    const double setLpsIntended = cfg.water3DRigLps;
    if (o.brk == "rig_rate") cfg.water3DRigLps *= 1.1f;
    // the dye: the viewer's Dye group settings (the ports are the holes: Settings::water3DRigDyeHole / Colour)
    cfg.water3DDyeOn = o.dye && !(o.dyeStartS > 0.0f);   // --dye-start S: off until S (the rig fills with clear water)
    cfg.water3DDyeTracers = std::clamp(o.dyeTracers, 1, 3);
    cfg.water3DDyeFactor = (o.dyeFactor >= 2) ? 2 : 1;
    cfg.water3DDyeScheme = (o.dyeScheme == "grid") ? 0 : 1;
    if (o.dyePulseOn > 0.0f && o.dyePulseOff > 0.0f) { cfg.water3DDyePulsed = true; cfg.water3DDyePulseOn = o.dyePulseOn; cfg.water3DDyePulseOff = o.dyePulseOff; }
    // schedules: --rate-at T:Q (the live flow control), --rig-dye-at T:MASK (the dye buttons), applied at the first frame
    // boundary at or after T (the inflow is then ramped over Water3DSetup::kInflowRampS)
    struct Change { double t; float lps; std::string mask; int dyeSwitch = -1; };
    std::vector<Change> changes;
    if (o.dyeStartS >= 0.0f) changes.push_back(Change{o.dyeStartS, -1.0f, "", 1});
    if (o.dyeStopS >= 0.0f) changes.push_back(Change{o.dyeStopS, -1.0f, "", 0});
    for (const std::string& s : o.rateAt) {
        double t = 0.0; float q = 0.0f;
        if (std::sscanf(s.c_str(), "%lf:%f", &t, &q) != 2 || !(q >= 0.0f && q <= 2.0f)) { std::fprintf(stderr, "--rate-at wants T:LPS\n"); return 2; }
        changes.push_back(Change{t, q, "", -1});
    }
    for (const std::string& s : o.rigDyeAt) {
        const std::size_t c = s.find(':');
        if (c == std::string::npos) { std::fprintf(stderr, "--rig-dye-at wants T:MASK\n"); return 2; }
        changes.push_back(Change{std::atof(s.substr(0, c).c_str()), -1.0f, s.substr(c + 1), -1});
    }
    std::vector<bool> changeDone(changes.size(), false);
    long long bornAtStart = -1, bornAtStop = -1;   // tracers born when the Dye switch went on / off (--dye-start / --dye-stop)

    MACWater3D w3(1, 1, 1, 1.0f, Water3DSetup::kDtInitial);
    if (o.brk == "no_push") w3.solidTest.noPush = true;
    Water3DSetup::startAsSetUp(w3, cfg);
    const bool full = cfg.water3DRigModeRunning == 1;
    // --rig-fill-mm H (2026-11-30, a test of step 60): start filled, then the trough (not the chamber) topped up at rest to H mm
    // (whole cells: those whose centre is under H), so that the water reaches the rim within a second or two
    if (o.rigFillMM > 0.0f) {
        if (cfg.water3DRigModeRunning != 2) { std::fprintf(stderr, "--rig-fill-mm needs --rig-mode filled\n"); return 2; }
        const Vec3 or0 = w3.tankOrigin();
        const float sillY = or0.y + 0.001f * std::clamp(cfg.water3DRigSillMM, 4.0f, Water3DSetup::kRigHeightMM - 2.0f);
        const float fillY = or0.y + 0.001f * o.rigFillMM;
        const float xWall = or0.x + 0.001f * Water3DSetup::kRigTroughMM;
        std::vector<Vec3> pos, vel, addPos, addVel;
        Water3DSetup::latticeBlock(w3, 1.0f, fillY / ((float)w3.ny * w3.dx), 1.0f, pos, vel);
        for (std::size_t n = 0; n < pos.size(); ++n) {
            const float cellCentreY = (std::floor(pos[n].y / w3.dx) + 0.5f) * w3.dx;
            if (pos[n].x < xWall && cellCentreY > sillY) { addPos.push_back(pos[n]); addVel.push_back(vel[n]); }
        }
        w3.addParticlesDirect(addPos, addVel);
        std::printf("RIG_FILL fill_mm=%.1f added_particles=%zu\n", o.rigFillMM, addPos.size());
    }
    if (o.brk == "dye_surface") cfg.water3DRigModeRunning = 1;   // syncRigDye then turns MACWater3D::dyeFreeSurface off
    if (o.viscosityX >= 0.0f) { MACWater3D::Params p = w3.params; p.viscosity = 1.0e-6f * o.viscosityX; w3.setParams(p); }
    // --solver-fixes 1 / --param NAME=VALUE (2026-11-30, plan step 45): the fixes after plan step 14 at the free surface of
    // start empty / filled (off by default there, as before; start full has them already, so 1 changes nothing there).
    if (o.solverFixes >= 0 || !o.solverParams.empty()) {
        if (o.solverFixes == 0 && full) { std::fprintf(stderr, "--solver-fixes 0: start full always runs with the fixes (as the channel)\n"); return 2; }
        MACWater3D::Params p = w3.params;
        if (o.solverFixes == 1) {
            Water3DSetup::applySolverFixes(p);
            if (!full) {
                // at the free surface the reflection needs the move with gravity's full response (Params::
                // pressureReflectionGravityMove; without it a surface wave gains energy, ~12 % per period at 2 mm / 5 ms),
                // and particles kept half a cell off the box walls: Params::particlesToWalls blew up where the jets hit the
                // dry floor (4,000 m/s at 0.23 s; cause found later: see wallGhostMirror below)
                p.pressureReflectionGravityMove = true;
                p.particlesToWalls = false;
                // and no transfer compensation where the water is thin (within 2 cells of air and of a solid: the sheet the
                // jets throw on the floor, the waterline at a wall), each correction at most 5 % of the local speed:
                // without these the compensation sharpened the jets' impact into a rebound (particles up to 2 m/s, bound
                // about 1.05) and pushed a loose film ahead on the dry floor (2026-11-30, report section 7, item 2b)
                p.transferCompensationSurfaceBand = 2;
                p.transferCompensationThinOnly = true;
                p.transferCompensationMaxShare = 0.05f;
                // plan step 45 (2026-11-30, later): the surface where the ghost-fluid pressure puts it (Params::
                // liquidSurfaceByFraction: a surface cell under half full is air; before, a single particle in the cell
                // above lifted the pressure's surface by half a cell: the slosh test's 2-cell wave lost 9.5 % per period,
                // 2.7 % with it) and one compensation round trip instead of two (the second one's scattered noise damped
                // small waves: 2-cell wave at 2 ms 84 -> 40 x water; swirls 4.4 -> 4.8 x water at 0.2 m/s).
                // --param liquidSurfaceByFraction=0 --param transferCompensationIters=2 gives the earlier fixes back.
                p.liquidSurfaceByFraction = true;
                p.transferCompensationIters = 1;
                // particles up to the box walls with mirrored ghost faces behind them (Params::wallGhostMirror; the blow-up
                // above was a particle at a dry floor-wall edge reading ghost faces held at 0): with no-slip walls
                // (RIG_FRICTION=1) only.  With free-slip walls one particle still reached 4.1 m/s where plate A meets the
                // side glass (2026-11-30), so free-slip runs keep the particles half a cell off the walls.
                p.particlesToWalls = !p.freeSlipWalls;
                p.wallGhostMirror = !p.freeSlipWalls;
            }
        }
        if (!applySolverParamOverrides(p, o)) return 2;
        if ((p.filmFloorPressure || p.filmFloorFriction) && o.backend == "cpu") {
            std::fprintf(stderr, "filmFloorPressure / filmFloorFriction run on the card only (--backend cuda)\n");
            return 2;
        }
        if (p.pressureReflectionGravityMove && o.backend == "cpu") {
            std::fprintf(stderr, "pressureReflectionGravityMove (--solver-fixes 1 at a free surface) runs on the card only (--backend cuda)\n");
            return 2;
        }
        w3.setParams(p);
    }
    // --film 1 (2026-11-30, plan step 46): the floor's film model (Params::filmFloorPressure / filmFloorFriction).  The
    // floor's friction then comes from the model, so the box walls are free slip (the plates keep the wall friction
    // RIG_FRICTION gives them).  Particles go up to the box walls with mirrored ghost faces (Params::particlesToWalls,
    // wallGhostMirror): half a cell off a free-slip floor the transfer compensation's round trip was one-sided there and
    // single floor particles under the plunging jets ran up to 0.9 m/s faster than the grid (2026-11-30, 8 s at 0.2 L/s:
    // 8 particle-frames over 1.3 m/s, fastest 1.57; with the mirror 2, fastest 1.49).
    if (o.rigAirMM > 0.0f) {   // the walls end at the rim: water over them leaves, counted (Params::rimSpillHeight)
        MACWater3D::Params p = w3.params;
        p.rimSpillHeight = 0.001f * Water3DSetup::kRigHeightMM;
        w3.setParams(p);
    }
    if (o.film == 1) {
        if (o.backend == "cpu") { std::fprintf(stderr, "--film 1 runs on the card only (--backend cuda)\n"); return 2; }
        MACWater3D::Params p = w3.params;
        p.filmFloorPressure = true;
        p.filmFloorFriction = true;
        p.filmContactAngleDeg = std::max(0.0f, o.filmAngle);
        p.freeSlipWalls = true;
        p.particlesToWalls = true;
        p.wallGhostMirror = true;
        if (!applySolverParamOverrides(p, o)) return 2;   // --param still has the last word
        w3.setParams(p);
    }
    const Vec3 tank = w3.tankInterior();
    const Vec3 origin = w3.tankOrigin();
    const int holes = w3.emitterCount();
    const double Vp = w3.particleVolume();
    const double crest = 0.001 * std::clamp(cfg.water3DRigSillMM, 4.0f, Water3DSetup::kRigHeightMM - 2.0f);   // the outlet notch's sill
    const double notchW = 0.001 * std::clamp(cfg.water3DRigNotchWMM, 4.0f, Water3DSetup::kRigWidthMM);
    const double xWeir = 0.001 * Water3DSetup::kRigTroughMM;
    const double g = std::fabs((double)w3.params.gravity) > 0.0 ? std::fabs((double)w3.params.gravity) : 9.81;
    double holeArea = 0.0, holeY = 0.0, jetD = 0.0;
    for (int q = 0; q < holes; ++q) {
        const MACWater3D::EmitterReport r = w3.emitterReport(q);
        holeArea += r.area; holeY += w3.emitterSpec(q).center.y / std::max(1, holes); jetD = w3.emitterSpec(q).diameter;
    }

    Water3DSetup::FrameClock clock;
    clock.frameInterval = (o.frameMs > 0.0f) ? Water3DSetup::frameIntervalFromMs(o.frameMs) : 1.0 / o.fps;
    clock.totalFrames = (int)std::llround(o.seconds / clock.frameInterval) + 1;
    fs::path out(o.out);
    std::error_code ec;
    fs::create_directories(out, ec);
    if (o.pictures) { fs::remove_all(out / "pictures", ec); fs::create_directories(out / "pictures", ec); }
    const char* caller = "Water3DRun --scene rig, command-line run of the workspace as set up (steps from the time step rule, frames at multiples of the frame interval)";
    clock.startLitres = Water3DSetup::liquidLitres(w3);
    {
        std::ofstream job(out / "job.txt", std::ios::trunc);
        job << "Water3DRun --scene rig\n" << Water3DSetup::manifestSetUpLines(w3, cfg, clock);
        std::ofstream units(out / "units.txt", std::ios::trunc);
        units << Water3DSetup::unitsRecordText(w3, cfg, clock, caller);
    }
    // value files (2026-11-30, tools/water3d_rig_truth.h): off unless --truth is given
    secondary::System sec;   // --secondary 1 (2026-11-30)
    // --rebound-diag V (2026-11-30, output only): where the liquid particles faster than V m/s are, frame by frame
    struct ReboundEvent { double t, x, y, z, s, vy, sg; int state; bool newly; };
    struct { long long fast = 0, up = 0, floorBin[4] = {0, 0, 0, 0}, air = 0, surf = 0, interior = 0, nearSolid = 0, newlyWet = 0, frames = 0;
             std::vector<float> excess; std::vector<uint8_t> prevLiquid; std::vector<ReboundEvent> top; } rb;
    rigtruth::Writer rtw;
    {
        bool ok = true;
        rtw.setup(o, w3, ok);
        if (o.secondary) { sec.setup(w3.dx); rtw.sec = &sec; }
        if (!ok) return 2;
        if (rtw.on) { rtw.writeStatic(w3); rtw.writeRunJson(o, w3, cfg, opts, clock, false); }
    }
    std::ofstream frames(out / "frames.txt", std::ios::trunc);
    {
        std::string hdr = Water3DSetup::frameRecordHeader();
        hdr.pop_back();
        frames << hdr << " set_lps applied_lps delivered_L requested_L inside_L out_L lost_L chamber_L in_solids level_top_mm level_count_mm"
                         " jet_x_mm jet_n front_x_mm rms_host_m_s max_host_m_s dye_in dye_out dye_lost dye_inside"
               << (o.rigAirMM > 0.0f ? " spilled_L top_mm top_trough_mm" : "") << "\n";   // --rig-air-mm (2026-11-30)
    }
    const int bt = w3.effectiveBorderThickness();
    const int ppc = std::max(1, w3.params.particlesPerCell);
    const int nx = w3.nx, ny = w3.ny, nz = w3.nz;
    // level window: 40-100 mm before the outlet wall (out of the notch's drawdown, which reaches 3-4 heads upstream), 10 mm off
    // the side walls (columns of cells)
    const int wi0 = (int)std::floor((origin.x + xWeir - 0.100) / w3.dx), wi1 = (int)std::floor((origin.x + xWeir - 0.040) / w3.dx);
    const int wk0 = (int)std::floor((origin.z + 0.010) / w3.dx), wk1 = (int)std::floor((origin.z + tank.z - 0.010) / w3.dx);
    const double windowArea = (double)(wi1 - wi0 + 1) * (wk1 - wk0 + 1) * w3.dx * w3.dx;
    std::vector<float> colTop((std::size_t)nx * nz, -1.0f);
    std::vector<int> sideCount((std::size_t)nx * ny), topCount((std::size_t)nx * nz);
    std::vector<unsigned char> img;
    // how jet-like the flow still is just before plate A (x 110-130 mm): the mean u per (y, z) cell column over the run's last 5 s
    std::vector<double> mixU((std::size_t)ny * nz, 0.0), mixN((std::size_t)ny * nz, 0.0);
    // which solid a particle inside the solids is in (the last frame), and how deep the deepest is (all frames)
    const std::vector<MACWater3D::SolidSpec> rigSpecs = Water3DSetup::rigSolids(cfg, tank, false);
    std::vector<long long> inSolidBy(rigSpecs.size(), 0);
    double deepest = 0.0;
    auto specDistance = [](const MACWater3D::SolidSpec& sp, double x, double y, double z) {   // analytic SDF (box, cylinder)
        const double px = x - sp.center.x, py = y - sp.center.y, pz = z - sp.center.z;
        if (sp.shape == MACWater3D::SolidShape::Cylinder) {
            const double a = px * sp.axis.x + py * sp.axis.y + pz * sp.axis.z;
            const double rx = px - a * sp.axis.x, ry = py - a * sp.axis.y, rz = pz - a * sp.axis.z;
            return std::max(std::sqrt(rx * rx + ry * ry + rz * rz) - (double)sp.radius, std::fabs(a) - 0.5 * sp.length);
        }
        const Vec3 ex = sp.widthAxis, ey = sp.axis;
        const Vec3 ez{ex.y * ey.z - ex.z * ey.y, ex.z * ey.x - ex.x * ey.z, ex.x * ey.y - ex.y * ey.x};
        const double lx = px * ex.x + py * ex.y + pz * ex.z, ly = px * ey.x + py * ey.y + pz * ey.z, lz = px * ez.x + py * ez.y + pz * ez.z;
        return std::max({std::fabs(lx) - sp.halfExtents.x, std::fabs(ly) - sp.halfExtents.y, std::fabs(lz) - sp.halfExtents.z});
    };
    // running summaries
    long long inSolidsMax = 0;
    double firstOutT = -1.0, chamberBeforeOut = 0.0, maxSpeedMax = 0.0, rmsMax = 0.0, lostMax = 0.0;
    double jetSum = 0.0; long long jetFrames = 0;
    std::vector<std::pair<double, double>> outSeries, levelSeries, levelCountSeries, frontSeries, appliedSeries, insideSeries;
    // the body of the front on the floor (2026-11-30, plan step 46): per x strip of one cell the water under 30 mm as a depth
    // over the trough's width; the body front is the farthest strip at least 2 mm deep, the water beyond it the loose film
    std::vector<std::pair<double, double>> bodySeries, looseSeries;
    std::vector<long long> floorCount((std::size_t)std::max(1, w3.nx), 0);
    double maxTimeError = 0.0;
    long long pictureFiles = 0;
    const auto wall0 = std::chrono::steady_clock::now();

    auto takeFrame = [&](int frame) {
        maxTimeError = std::max(maxTimeError, std::fabs(w3.simulatedTime() - clock.frameTime(frame)));
        std::string line = Water3DSetup::frameRecordLine(w3, clock, frame);
        line.pop_back();
        double delivered = 0.0, requested = 0.0;
        for (int q = 0; q < holes; ++q) { const MACWater3D::EmitterReport r = w3.emitterReport(q); delivered += r.delivered; requested += r.requested; }
        const double outL = 1000.0 * (double)w3.stats().particlesLeftDomain * Vp;
        const double spilledL = 1000.0 * (double)w3.particlesSpilledRim * Vp;   // --rig-air-mm: over the rim (0 otherwise)
        double topY = 0.0, topTroughY = 0.0;   // --rig-air-mm: the highest water, everywhere / inside the trough (x before the outlet wall)
        w3.syncHostParticles();
        long long n = 0, inSolids = 0, windowN = 0, jetN = 0;
        double chamber = 0.0, sumV2 = 0.0, maxV = 0.0, jetX = 0.0, frontX = 0.0;
        std::vector<long long> inSolidFrame(rigSpecs.size(), 0);
        std::fill(colTop.begin(), colTop.end(), -1.0f);
        std::fill(sideCount.begin(), sideCount.end(), 0);
        std::fill(topCount.begin(), topCount.end(), 0);
        const bool solids = w3.hasSdfSolids();
        for (const MACWater3D::Particle& p : w3.particles) {
            if (p.phase == MACWater3D::kPhaseAir) continue;
            ++n;
            const double x = p.x - origin.x, y = p.y - origin.y, z = p.z - origin.z;
            const double s2 = (double)p.u * p.u + (double)p.v * p.v + (double)p.w * p.w;
            sumV2 += s2; maxV = std::max(maxV, s2);
            if (x > xWeir + 0.001 * Water3DSetup::kRigWeirThickMM) chamber += Vp;   // past the outlet wall: in the catch chamber
            topY = std::max(topY, y);
            if (x < xWeir) topTroughY = std::max(topTroughY, y);
            if (solids) {
                const float sd = w3.solidDistance({(float)x, (float)y, (float)z});
                if (sd < -0.1f * w3.dx) {
                    ++inSolids;
                    deepest = std::min(deepest, (double)sd);
                    std::size_t best = 0; double bd = 1.0e9;
                    for (std::size_t q = 0; q < rigSpecs.size(); ++q) { const double d = specDistance(rigSpecs[q], x, y, z); if (d < bd) { bd = d; best = q; } }
                    if (!rigSpecs.empty()) ++inSolidFrame[best];
                }
            }
            const int i = std::clamp((int)(p.x / w3.dx), 0, nx - 1), j = std::clamp((int)(p.y / w3.dx), 0, ny - 1), k = std::clamp((int)(p.z / w3.dx), 0, nz - 1);
            ++sideCount[(std::size_t)i + (std::size_t)nx * j];
            ++topCount[(std::size_t)i + (std::size_t)nx * k];
            float& top = colTop[(std::size_t)i + (std::size_t)nx * k];
            top = std::max(top, (float)y);
            if (i >= wi0 && i <= wi1 && k >= wk0 && k <= wk1) ++windowN;
            if (p.v < -0.15f && y >= 0.004 && y <= 0.012 && x < 0.15) { jetX += x; ++jetN; }   // the falling jets near the floor
            if (x >= 0.110 && x < 0.130 && w3.simulatedTime() >= o.seconds - 5.0) { mixU[(std::size_t)j + (std::size_t)ny * k] += p.u; mixN[(std::size_t)j + (std::size_t)ny * k] += 1.0; }
            if (y < 0.006 && x < xWeir) frontX = std::max(frontX, x);                          // the front on the floor
            if (y < 0.030 && x < xWeir) ++floorCount[(std::size_t)std::clamp((int)(x / w3.dx), 0, w3.nx - 1)];
        }
        double bodyX = 0.0, looseL = 0.0;
        {
            const double strip = (double)w3.dx * 0.001 * Water3DSetup::kRigWidthMM;   // floor area of one strip
            // the CONNECTED body: from the first strip 2 mm deep, forward while the strips are (gaps of up to 10 mm bridged:
            // the plates' footprints); water piled against the outlet wall ahead of it is not the body
            int last = -1, gap = 0;
            const int maxGap = std::max(1, (int)std::lround(0.010 / w3.dx));
            for (int s = 0; s < w3.nx; ++s) {
                const bool deep = (double)floorCount[(std::size_t)s] * Vp / strip >= 0.002;
                if (last < 0) { if (deep) last = s; continue; }
                if (deep) { last = s; gap = 0; } else if (++gap > maxGap) break;
            }
            if (last >= 0) bodyX = (last + 1) * (double)w3.dx;
            for (int s = last + 1; s < w3.nx; ++s) looseL += 1000.0 * (double)floorCount[(std::size_t)s] * Vp;
            std::fill(floorCount.begin(), floorCount.end(), 0);
        }
        std::vector<float> tops;
        for (int k = wk0; k <= wk1; ++k)
            for (int i = wi0; i <= wi1; ++i) { const float t = colTop[(std::size_t)i + (std::size_t)nx * k]; if (t >= 0.0f) tops.push_back(t); }
        double levelTop = 0.0;
        if (tops.size() * 2 > (std::size_t)((wi1 - wi0 + 1) * (wk1 - wk0 + 1))) {   // more than half of the window's columns wet: the median top
            std::nth_element(tops.begin(), tops.begin() + tops.size() / 2, tops.end());
            levelTop = tops[tops.size() / 2] + 0.25 * w3.dx;   // a column's top particle sits on average a quarter cell under the surface (2 x 2 x 2 per cell)
        }
        const double levelCount = (double)windowN * Vp / windowArea;
        const double inside = (double)n * Vp * 1000.0;
        const double lost = 1000.0 * delivered - (inside - clock.startLitres) - outL - spilledL;   // start full: the water at the start counts
        const double t = w3.simulatedTime();
        if (firstOutT < 0.0 && outL > 0.0) firstOutT = t;
        if (firstOutT < 0.0) chamberBeforeOut = std::max(chamberBeforeOut, chamber);
        inSolidsMax = std::max(inSolidsMax, inSolids);
        inSolidBy = inSolidFrame;
        lostMax = std::max(lostMax, std::fabs(lost));
        const double rms = n > 0 ? std::sqrt(sumV2 / (double)n) : 0.0;
        rmsMax = std::max(rmsMax, rms); maxSpeedMax = std::max(maxSpeedMax, std::sqrt(maxV));
        const double jx = jetN > 0 ? jetX / (double)jetN : 0.0;
        if (t >= 1.5 && t <= 2.5 && jetN > 0) { jetSum += jx; ++jetFrames; }
        insideSeries.push_back({t, inside});
        outSeries.push_back({t, outL}); levelSeries.push_back({t, levelTop}); levelCountSeries.push_back({t, levelCount}); frontSeries.push_back({t, frontX});
        bodySeries.push_back({t, bodyX}); looseSeries.push_back({t, looseL});
        const double applied = Water3DSetup::inflowAppliedLps(w3, cfg);
        appliedSeries.push_back({t, applied});
        long long din = 0, dout = 0, dlost = 0;
        for (int c = 0; c < 3; ++c) { din += w3.dyeTracersIn[c]; dout += w3.dyeTracersOut[c]; dlost += w3.dyeTracersLost[c]; }
        char buf[640];
        std::snprintf(buf, sizeof(buf), " %.4f %.5f %.6f %.6f %.6f %.6f %.6f %.6f %lld %.3f %.3f %.2f %lld %.1f %.5f %.4f %lld %lld %lld %lld", cfg.water3DRigLps,
                      applied, 1000.0 * delivered, 1000.0 * requested, inside, outL, lost, 1000.0 * chamber, inSolids, 1000.0 * levelTop,
                      1000.0 * levelCount, 1000.0 * jx, jetN, 1000.0 * frontX, rms, std::sqrt(maxV), din, dout, dlost, w3.dyeTracersAlive());
        frames << line << buf;
        if (o.rigAirMM > 0.0f) { char air[96]; std::snprintf(air, sizeof(air), " %.6f %.2f %.2f", spilledL, 1000.0 * topY, 1000.0 * topTroughY); frames << air; }
        frames << "\n";
        frames.flush();
        if (o.reboundDiag > 0.0f && frame > 0) {   // --rebound-diag V: classify the particles faster than V (output only)
            w3.syncHostAll();
            const float V = o.reboundDiag;
            const float bt = (float)w3.effectiveBorderThickness() * w3.dx;
            bool any = false;
            for (const MACWater3D::Particle& p : w3.particles) {
                if (p.phase == MACWater3D::kPhaseAir || p.age < 0.0f) continue;
                const float s = std::sqrt(p.u * p.u + p.v * p.v + p.w * p.w);
                if (s <= V) continue;
                any = true;
                ++rb.fast;
                if (p.v > 0.0f) ++rb.up;
                const float yf = p.y - origin.y;
                ++rb.floorBin[yf < 0.002f ? 0 : (yf < 0.004f ? 1 : (yf < 0.008f ? 2 : 3))];
                const int i = std::clamp((int)(p.x / w3.dx), 0, w3.nx - 1), j = std::clamp((int)(p.y / w3.dx), 0, w3.ny - 1), k = std::clamp((int)(p.z / w3.dx), 0, w3.nz - 1);
                const std::size_t c = (std::size_t)i + (std::size_t)w3.nx * ((std::size_t)j + (std::size_t)w3.ny * k);
                const bool liq = c < w3.liquid.size() && w3.liquid[c];
                const std::size_t a = c + (std::size_t)w3.nx;
                const bool above = j + 1 < w3.ny && (w3.liquid[a] || w3.solid[a]);
                const int state = !liq ? 0 : (above ? 1 : 2);   // 0 air, 1 interior, 2 surface cell
                if (state == 0) ++rb.air; else if (state == 2) ++rb.surf; else ++rb.interior;
                const bool newly = liq && c < rb.prevLiquid.size() && !rb.prevLiquid[c];
                if (newly) ++rb.newlyWet;
                const float xt = p.x - origin.x, zt = p.z - origin.z;
                const bool nearS = (w3.hasSdfSolids() && w3.solidDistance({xt, yf, zt}) < 0.004f) || xt < 0.004f || zt < 0.004f || zt > (float)tank.z - 0.004f;
                if (nearS) ++rb.nearSolid;
                float gu, gv, gw;
                secondary::System::velocityAt(w3, p.x, p.y, p.z, gu, gv, gw);
                const float sg = std::sqrt(gu * gu + gv * gv + gw * gw);
                if (rb.excess.size() < 500000) rb.excess.push_back(s - sg);
                ReboundEvent ev{w3.simulatedTime(), 1000.0 * xt, 1000.0 * yf, 1000.0 * zt, s, p.v, sg, state, newly};
                rb.top.push_back(ev);
                std::sort(rb.top.begin(), rb.top.end(), [](const ReboundEvent& A, const ReboundEvent& B) { return A.s > B.s; });
                if (rb.top.size() > 6) rb.top.resize(6);
            }
            (void)bt;
            if (any) ++rb.frames;
            rb.prevLiquid = w3.liquid;
        }
        if (sec.on && frame > 0) {   // --secondary 1 (2026-11-30): look-only bubbles, foam and drops from this frame's state
            w3.syncHostAll();
            sec.frame(w3, clock.frameInterval, w3.params.particlesPerCell);
        }
        if (rtw.on) rtw.frame(w3, clock, frame, delivered, 0.001 * outL, inSolids);
        // ---- the picture: side view through the depth (x right, y up), under it the top view through the height (x right,
        // the front wall z = 0 at the bottom)
        if (o.pictures && frame % std::max(1, o.picturesEvery) == 0) {
            const int S = std::max(1, o.pictureScale > 0 ? o.pictureScale : 2);
            const int W = nx * S, H1 = ny * S, H2 = nz * S, gap = 4 * S, H = H1 + gap + H2;
            img.assign((std::size_t)W * H * 3, 0);
            const std::vector<float>& open = w3.cellOpenFractions();
            const bool haveOpen = open.size() == (std::size_t)nx * ny * nz;
            const bool dyeOn = w3.dyeActive() && !w3.dyeCellTypes().empty();   // none before the first dye step
            const int f = w3.dyeFactorClamped(), fx = w3.dyeNx(), fy = w3.dyeNy(), fz = w3.dyeNz();
            const std::vector<float>* dyeF = dyeOn ? &w3.dyeField() : nullptr;
            if (dyeF != nullptr && dyeF->size() != (std::size_t)3 * fx * fy * fz) dyeF = nullptr;
            const float hD = w3.dyeCellSize();
            static const float dyeRGB[3][3] = {{235, 48, 42}, {64, 216, 88}, {255, 244, 206}};
            auto put = [&](int px, int py, float r, float gg, float b) {
                unsigned char* q = &img[((std::size_t)py * W + px) * 3];
                q[0] = (unsigned char)std::clamp(r, 0.0f, 255.0f); q[1] = (unsigned char)std::clamp(gg, 0.0f, 255.0f); q[2] = (unsigned char)std::clamp(b, 0.0f, 255.0f);
            };
            for (int view = 0; view < 2; ++view) {
                const int rows = view == 0 ? ny : nz, depth = view == 0 ? nz : ny, y0 = view == 0 ? 0 : H1 + gap;
                for (int r = 0; r < rows; ++r)
                    for (int i = 0; i < nx; ++i) {
                        const bool wall = i < bt || i >= nx - bt || r < bt || (view == 0 ? (r >= ny - bt && !w3.params.openTop) : r >= nz - bt);
                        double solid = 0.0, water = 0.0;
                        for (int d = bt; d < depth - bt; ++d) {
                            const int j = view == 0 ? r : d, k = view == 0 ? d : r;
                            const std::size_t id = (std::size_t)i + (std::size_t)nx * ((std::size_t)j + (std::size_t)ny * k);
                            solid += haveOpen ? 1.0 - open[id] : 0.0;
                            if (w3.solid.size() == open.size() && w3.solid[id]) solid = std::max(solid, (double)(d - bt + 1));
                        }
                        const int inner = std::max(1, depth - 2 * bt);
                        solid /= inner;
                        water = (view == 0 ? sideCount[(std::size_t)i + (std::size_t)nx * r] : topCount[(std::size_t)i + (std::size_t)nx * r]) / (double)(ppc * inner);
                        water = std::clamp((water - 0.15) / 0.5, 0.0, 1.0);   // a column a third full or more reads as water (no moire from the particle count)
                        float cr = 20, cg = 22, cb = 28;
                        if (wall) { cr = 52; cg = 54; cb = 60; }
                        else {
                            cr += (float)water * (40 - 20); cg += (float)water * (110 - 22); cb += (float)water * (205 - 28);
                            if (dyeF != nullptr) {   // dye along the line of sight (Beer-Lambert: 10 mm of full dye covers 70 %)
                                double sum[3] = {0, 0, 0};
                                for (int b = 0; b < f; ++b)          // the dye cells of this pixel's water cell in the picture's plane
                                    for (int a = 0; a < f; ++a)
                                        for (int dd = bt * f; dd < (depth - bt) * f; ++dd) {   // and along the line of sight
                                            const int ii = i * f + a, rr = r * f + b;
                                            const int jj = view == 0 ? rr : dd, kk = view == 0 ? dd : rr;
                                            if (ii >= fx || jj >= fy || kk >= fz) continue;
                                            const std::size_t id = (std::size_t)ii + (std::size_t)fx * ((std::size_t)jj + (std::size_t)fy * kk);
                                            for (int c = 0; c < 3; ++c) sum[c] += (*dyeF)[3 * id + c];
                                        }
                                const double tot = (sum[0] + sum[1] + sum[2]) / (double)(f * f);   // dye cells of full dye along the line of sight
                                if (tot > 0.0) {
                                    const double alpha = 1.0 - std::exp(-120.4 * tot * hD);       // 10 mm of full dye covers 70 %
                                    float mr = 0, mg = 0, mb = 0;
                                    const double raw = sum[0] + sum[1] + sum[2];   // the colours' shares
                                    for (int c = 0; c < 3; ++c) { const float wgt = (float)(sum[c] / raw); mr += wgt * dyeRGB[c][0]; mg += wgt * dyeRGB[c][1]; mb += wgt * dyeRGB[c][2]; }
                                    cr = (float)((1 - alpha) * cr + alpha * mr); cg = (float)((1 - alpha) * cg + alpha * mg); cb = (float)((1 - alpha) * cb + alpha * mb);
                                }
                            }
                            if (solid > 0.02) { const float s = (float)std::min(1.0, solid * (view == 1 ? 1.0 : 3.0)); cr = (1 - s) * cr + s * 150; cg = (1 - s) * cg + s * 152; cb = (1 - s) * cb + s * 160; }
                        }
                        for (int b = 0; b < S; ++b)
                            for (int a = 0; a < S; ++a) {
                                const int px = i * S + a;
                                const int py = view == 0 ? (H1 - 1 - (r * S + b)) : (y0 + H2 - 1 - (r * S + b));
                                put(px, py, cr, cg, cb);
                            }
                    }
            }
            char name[64];
            std::snprintf(name, sizeof(name), "frame_%06d.png", frame);
            if (writePng(out / "pictures" / name, W, H, img)) ++pictureFiles;
        }
    };

    while (clock.nextFrame < clock.totalFrames) {
        for (std::size_t c = 0; c < changes.size(); ++c) {
            if (changeDone[c] || w3.simulatedTime() < changes[c].t - 1.0e-9) continue;
            std::string what;
            if (changes[c].dyeSwitch >= 0) {   // the Dye switch: the tracers born so far, kept for the check below
                cfg.water3DDyeOn = changes[c].dyeSwitch == 1;
                long long born = 0;
                for (int q = 0; q < 3; ++q) born += w3.dyeTracersIn[q];
                (changes[c].dyeSwitch == 1 ? bornAtStart : bornAtStop) = born;
                what = changes[c].dyeSwitch == 1 ? "dye=on" : "dye=off";
            } else if (changes[c].lps >= 0.0f) {
                cfg.water3DRigLps = changes[c].lps * (o.brk == "rig_rate" ? 1.1f : 1.0f);
                what = "lps=" + std::to_string(changes[c].lps);
            } else {
                for (int q = 0; q < Water3DSetup::kRigMaxHoles; ++q) cfg.water3DRigDyeHole[q] = q < (int)changes[c].mask.size() && changes[c].mask[(std::size_t)q] == '1';
                what = "dye_holes=" + changes[c].mask;
            }
            changeDone[c] = true;
            std::printf("RIG_CHANGE t=%.4f %s\n", w3.simulatedTime(), what.c_str());
        }
        if (clock.stepTowardsFrame(w3, cfg)) continue;
        takeFrame(clock.nextFrame);
        clock.frameTaken();
    }
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
    const double simT = w3.simulatedTime();
    if (o.reboundDiag > 0.0f) {
        std::vector<float> e = rb.excess;
        std::sort(e.begin(), e.end());
        auto q = [&](double f) { return e.empty() ? 0.0 : (double)e[(std::size_t)std::min(e.size() - 1, (std::size_t)(f * e.size()))]; };
        const double nf = std::max<long long>(1, rb.fast);
        std::printf("RIG_REBOUND over_m_s=%.3f particle_frames=%lld frames_with_any=%lld up_share=%.2f floor_mm_lt2/2-4/4-8/ge8=%.2f/%.2f/%.2f/%.2f "
                    "cell_air/surface/interior=%.2f/%.2f/%.2f newly_wetted=%.2f near_solid_or_wall=%.2f excess_over_grid_m_s_p50/p90/max=%.3f/%.3f/%.3f\n",
                    o.reboundDiag, rb.fast, rb.frames, rb.up / nf, rb.floorBin[0] / nf, rb.floorBin[1] / nf, rb.floorBin[2] / nf, rb.floorBin[3] / nf,
                    rb.air / nf, rb.surf / nf, rb.interior / nf, rb.newlyWet / nf, rb.nearSolid / nf, q(0.5), q(0.9), e.empty() ? 0.0 : (double)e.back());
        for (const ReboundEvent& ev : rb.top)
            std::printf("RIG_REBOUND_TOP t=%.3f x=%.1f y=%.1f z=%.1f mm speed=%.3f vy=%.3f grid=%.3f cell=%s%s\n", ev.t, ev.x, ev.y, ev.z, ev.s, ev.vy, ev.sg,
                        ev.state == 0 ? "air" : (ev.state == 2 ? "surface" : "interior"), ev.newly ? " newly-wetted" : "");
    }
    if (sec.on) {   // --secondary 1: the look-only particles' bookkeeping and the potentials' spread (for setting the thresholds)
        auto pct = [](std::vector<float> v, double q) { if (v.empty()) return 0.0; std::sort(v.begin(), v.end()); return (double)v[(std::size_t)std::min(v.size() - 1, (std::size_t)(q * v.size()))]; };
        long long alive[3] = {0, 0, 0};
        for (const secondary::Particle& p : sec.ps) ++alive[p.kind];
        std::printf("RIG_SECONDARY look_only=1 spawned_bubbles=%lld spawned_foam=%lld spawned_drops=%lld alive_end=%lld/%lld/%lld alive_max=%lld/%lld/%lld "
                    "popped=%lld merged=%lld dissolved=%lld left=%lld capped=%lld ms_per_frame=%.1f trapped_air_p50/p90/p99/max=%.2f/%.2f/%.2f/%.2f "
                    "wave_crest_p50/p90/p99/max=%.2f/%.2f/%.2f/%.2f\n",
                    sec.spawned[0], sec.spawned[1], sec.spawned[2], alive[0], alive[1], alive[2], sec.aliveMax[0], sec.aliveMax[1], sec.aliveMax[2],
                    sec.popped, sec.merged, sec.dissolved, sec.left, sec.capped, sec.frames ? sec.msTotal / sec.frames : 0.0,
                    pct(sec.taSample, 0.5), pct(sec.taSample, 0.9), pct(sec.taSample, 0.99), sec.taSeenMax,
                    pct(sec.wcSample, 0.5), pct(sec.wcSample, 0.9), pct(sec.wcSample, 0.99), sec.wcSeenMax);
    }
    if (rtw.on) {
        rtw.writeRunJson(o, w3, cfg, opts, clock, true);
        long long per = 0;
        for (const auto& f : rtw.frameFiles) per += f.second;
        std::printf("RIG_TRUTH frames=%lld grid_frames=%lld bytes_total=%lld bytes_per_frame=%lld surface_ms_per_frame=%.1f grid_ms_per_frame=%.1f "
                    "last_particles_m3=%.6e last_surface_m3=%.6e last_liquid_cells_open_m3=%.6e last_delivered_m3=%.6e "
                    "max_rel_err_particles=%.3e max_rel_err_surface=%.3e max_rel_err_cells=%.3e in_solids_max=%lld\n",
                    rtw.framesWritten, rtw.gridFrames, rtw.bytesTotal, per, rtw.framesWritten ? rtw.msSurface / rtw.framesWritten : 0.0,
                    rtw.gridFrames ? rtw.msGrid / rtw.gridFrames : 0.0, rtw.lastParticlesM3, rtw.lastSurfaceM3, rtw.lastCellsM3, rtw.lastDeliveredM3,
                    rtw.volErrParticlesMax, rtw.volErrSurfaceMax, rtw.volErrCellsMax, rtw.particlesInSolidsMax);
    }
    {
        std::ofstream units(out / "units.txt", std::ios::trunc);
        units << Water3DSetup::unitsRecordText(w3, cfg, clock, caller);
        std::ofstream job(out / "job.txt", std::ios::app);
        job << Water3DSetup::manifestEndLines(w3, clock);
        job << "Backend: " << w3.stats().backendName << "\nWall time (s): " << wall << ", simulated seconds per wall second: " << (wall > 0 ? simT / wall : 0.0) << "\n";
    }
    // ---- summaries
    double delivered = 0.0, requested = 0.0;
    for (int q = 0; q < holes; ++q) { const MACWater3D::EmitterReport r = w3.emitterReport(q); delivered += r.delivered; requested += r.requested; }
    const double insideL = Water3DSetup::liquidLitres(w3);
    const double outL = 1000.0 * (double)w3.stats().particlesLeftDomain * Vp + 1000.0 * (double)w3.particlesSpilledRim * Vp;   // + over the rim (--rig-air-mm)
    if (o.rigAirMM > 0.0f)
        std::printf("RIG_AIR air_mm=%.1f grid=%dx%dx%d cells=%lld spilled_L=%.6f out_notch_L=%.6f (out_L below = notch + spilled)\n", o.rigAirMM, w3.nx, w3.ny, w3.nz,
                    (long long)w3.nx * w3.ny * w3.nz, 1000.0 * (double)w3.particlesSpilledRim * Vp, 1000.0 * (double)w3.stats().particlesLeftDomain * Vp);
    double setLps = setLpsIntended;   // the set rate (with --break rig_rate the holes deliver 10 % more)
    for (const Change& c : changes) if (c.lps >= 0.0f && changeDone[&c - &changes[0]]) setLps = c.lps;
    const double U = holeArea > 0.0 ? 0.001 * setLps / holeArea : 0.0;
    const double nu = std::max(1.0e-12, (double)w3.params.viscosity);
    std::printf("RIG mode=%s inlet=%s holes=%d jet_mm=%.2f cells_across=%.2f set_lps=%.4f hole_speed_m_s=%.4f jet_re=%.0f sill_mm=%.1f notch_w_mm=%.1f friction=%d backend=\"%s\" "
                "frames=%d sim_s=%.4f steps=%lld wall_s=%.1f sim_per_wall=%.4f max_time_error_s=%.3e pictures=%lld\n",
                full ? "full" : (cfg.water3DRigModeRunning == 2 ? "filled" : "empty"), Water3DSetup::rigInletName(cfg.water3DRigInlet), holes, 1000.0 * jetD, jetD / w3.dx, setLps, U, U * jetD / nu,
                1000.0 * crest, 1000.0 * notchW, w3.params.freeSlipWalls ? 0 : 1, w3.stats().backendName, clock.nextFrame, simT, clock.stepsTotal, wall, wall > 0 ? simT / wall : 0.0,
                maxTimeError, pictureFiles);
    // the fill: the trough's volume up to the notch's sill (minus the plates and pins) over the set rate, plus half the ramp
    const double fillVolume = Water3DSetup::rigFloorAreaM2(cfg) * crest;
    std::printf("RIG_FLOW start_L=%.6f delivered_L=%.6f requested_L=%.6f inside_L=%.6f out_L=%.6f lost_L=%.6f lost_share=%.2e lost_max_L=%.6f in_solids_max=%lld "
                "chamber_before_overflow_L=%.6f first_out_s=%.3f fill_estimate_s=%.3f\n",
                clock.startLitres, 1000.0 * delivered, 1000.0 * requested, insideL, outL, 1000.0 * delivered - (insideL - clock.startLitres) - outL,
                delivered > 0 ? (1000.0 * delivered - (insideL - clock.startLitres) - outL) / (1000.0 * delivered) : 0.0, lostMax, inSolidsMax, 1000.0 * chamberBeforeOut, firstOutT,
                setLps > 0 ? fillVolume / (0.001 * setLps) + 0.5 * Water3DSetup::kChannelRampS : 0.0);
    // the outflow and the level once the water leaves through the notch: means over the run's last 10 s (from 5 s after the first outflow)
    if (firstOutT >= 0.0 && !full) {
        const double t0 = std::max(firstOutT + 5.0, simT - 10.0);
        double l = 0, lc = 0; int nl = 0;
        double oa = 0, ob = 0, ta = -1, tb = -1;
        for (std::size_t q = 0; q < levelSeries.size(); ++q) {
            if (levelSeries[q].first < t0) continue;
            l += levelSeries[q].second; lc += levelCountSeries[q].second; ++nl;
            if (ta < 0) { ta = outSeries[q].first; oa = outSeries[q].second; }
            tb = outSeries[q].first; ob = outSeries[q].second;
        }
        const double qOut = (tb > ta) ? 0.001 * (ob - oa) / (tb - ta) : 0.0;   // m^3/s
        // the rectangular notch as a sharp-crested contracted weir, Kindsvater-Carter (USBR Water Measurement Manual ch. 7 sec. 6,
        // Table 7-1): Q = Cd (2/3) sqrt(2 g) (b + kb) (h + kh)^1.5, Cd = 0.596 + 0.0444 h / P at b / B = 0.8 (the table's C2 3.189 and
        // C1 0.2376 ft^0.5/s over (2/3) sqrt(2 g)), kh = 0.003 ft = 0.9 mm, kb about 4 mm at b / B = 0.8 (the manual's figure 7-4, read
        // from the commonly reproduced curve, not checked); valid there for b >= 152 mm, P >= 102 mm, h >= 61 mm: the rig's notch
        // (80 mm wide, 75 mm sill, 10-20 mm heads) is outside on all three, so this is an estimate (a low head's surface tension and
        // viscosity raise the true coefficient).  Solved for h by iteration; both with and without kb.
        auto notchHead = [&](double q, double kb) {
            double h = 0.01;
            for (int it = 0; it < 50; ++it) {
                const double cd = 0.596 + 0.0444 * h / crest;
                h = std::pow(std::max(0.0, q) / (cd * (2.0 / 3.0) * std::sqrt(2.0 * g) * (notchW + kb)), 2.0 / 3.0) - 0.0009;
            }
            return h;
        };
        const double hKC = notchHead(qOut, 0.004), hKC0 = notchHead(qOut, 0.0);
        std::printf("RIG_LEVEL from_s=%.2f frames=%d level_top_mm=%.2f level_count_mm=%.2f sill_mm=%.2f head_top_mm=%.2f head_count_mm=%.2f "
                    "head_notch_formula_mm=%.2f head_notch_formula_no_kb_mm=%.2f out_lps=%.5f set_lps=%.5f out_over_set=%.4f\n",
                    t0, nl, nl ? 1000.0 * l / nl : 0.0, nl ? 1000.0 * lc / nl : 0.0, 1000.0 * crest, nl ? 1000.0 * (l / nl - crest) : 0.0,
                    nl ? 1000.0 * (lc / nl - crest) : 0.0, 1000.0 * hKC, 1000.0 * hKC0, 1000.0 * qOut, setLps, setLps > 0 ? 1000.0 * qOut / setLps : 0.0);
    }
    if (!outSeries.empty()) {   // RIG_OUTFLOW: the outflow over the run's last 3 s against the set rate; the water in the tank, first and last frame
        std::size_t a = 0;
        while (a + 1 < outSeries.size() && outSeries[a].first < simT - 3.0 - 1.0e-6) ++a;
        const std::size_t b = outSeries.size() - 1;
        const double dt = outSeries[b].first - outSeries[a].first;
        const double q = dt > 0.0 ? 0.001 * (outSeries[b].second - outSeries[a].second) / dt : 0.0;
        const double v0 = insideSeries.front().second, v1 = insideSeries.back().second;
        std::printf("RIG_OUTFLOW window_s=%.2f-%.2f out_lps=%.5f set_lps=%.5f out_over_set=%.4f inside_first_L=%.6f inside_last_L=%.6f inside_change=%.3e\n",
                    outSeries[a].first, outSeries[b].first, 1000.0 * q, setLps, setLps > 0 ? 1000.0 * q / setLps : 0.0, v0, v1, v0 > 0 ? (v1 - v0) / v0 : 0.0);
    }
    const bool emptyStart = cfg.water3DRigModeRunning == 0 || (o.brk == "dye_surface" && !full);   // the jets fall through air onto the dry floor
    if (emptyStart && jetFrames > 0) {   // where the jets meet the band 4-12 mm over the floor, against a ballistic throw from the hole
        const double yb = 0.008;
        const double ballistic = U * std::sqrt(2.0 * std::max(0.0, holeY - yb) / g);
        std::printf("RIG_JET window_s=1.5-2.5 frames=%lld jet_x_mm=%.2f ballistic_x_mm=%.2f hole_height_mm=%.1f hole_speed_m_s=%.4f\n",
                    jetFrames, 1000.0 * jetSum / jetFrames, 1000.0 * ballistic, 1000.0 * holeY, U);
    }
    if (emptyStart) {
        std::string fr;
        for (double ts : {0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0}) {
            for (const auto& pr : frontSeries) if (pr.first >= ts - 1.0e-6) { char b2[48]; std::snprintf(b2, sizeof(b2), " t%.1f=%.0f", ts, 1000.0 * pr.second); fr += b2; break; }
        }
        std::printf("RIG_FRONT front_x_mm%s\n", fr.c_str());
        // the body (>= 2 mm deep) and the loose water ahead of it (2026-11-30), and when each reaches 10 mm before the outlet wall
        std::string bf, lf;
        for (double ts : {0.5, 1.0, 1.5, 2.0, 3.0}) {
            for (std::size_t q = 0; q < bodySeries.size(); ++q)
                if (bodySeries[q].first >= ts - 1.0e-6) {
                    char b2[64];
                    std::snprintf(b2, sizeof(b2), " t%.1f=%.0f", ts, 1000.0 * bodySeries[q].second); bf += b2;
                    std::snprintf(b2, sizeof(b2), " t%.1f=%.1f", ts, 1000.0 * looseSeries[q].second); lf += b2;
                    break;
                }
        }
        double tipT = -1.0, bodyT = -1.0;
        for (const auto& pr : frontSeries) if (tipT < 0.0 && pr.second >= xWeir - 0.010) tipT = pr.first;
        for (const auto& pr : bodySeries) if (bodyT < 0.0 && pr.second >= xWeir - 0.010) bodyT = pr.first;
        std::printf("RIG_BODY body_front_mm%s loose_ml%s tip_at_wall_s=%.3f body_at_wall_s=%.3f\n", bf.c_str(), lf.c_str(), tipT, bodyT);
    }
    {
        long long din = 0, dout = 0, dlost = 0;
        for (int c = 0; c < 3; ++c) { din += w3.dyeTracersIn[c]; dout += w3.dyeTracersOut[c]; dlost += w3.dyeTracersLost[c]; }
        long long alive = 0, inAir = 0;
        if (w3.dyeActive() && w3.dyeTracersOn()) {
            // tracers with no water particle in their cell or its 26 neighbours at the end (the free-surface rule keeps this ~0)
            w3.syncHostParticles();
            std::vector<uint8_t> occ((std::size_t)nx * ny * nz, 0);
            for (const MACWater3D::Particle& p : w3.particles) {
                if (p.phase == MACWater3D::kPhaseAir) continue;
                const int i = std::clamp((int)(p.x / w3.dx), 0, nx - 1), j = std::clamp((int)(p.y / w3.dx), 0, ny - 1), k = std::clamp((int)(p.z / w3.dx), 0, nz - 1);
                occ[(std::size_t)i + (std::size_t)nx * ((std::size_t)j + (std::size_t)ny * k)] = 1;
            }
            const std::vector<float>& tr = w3.dyeTracers();
            alive = (long long)(tr.size() / 4);
            for (std::size_t q = 0; q + 3 < tr.size(); q += 4) {
                const int ci = std::clamp((int)(tr[q] / w3.dx), 0, nx - 1), cj = std::clamp((int)(tr[q + 1] / w3.dx), 0, ny - 1), ck = std::clamp((int)(tr[q + 2] / w3.dx), 0, nz - 1);
                bool near = false;
                for (int c = -1; c <= 1 && !near; ++c)
                    for (int b = -1; b <= 1 && !near; ++b)
                        for (int a = -1; a <= 1 && !near; ++a) {
                            const int i = ci + a, j = cj + b, k = ck + c;
                            if (i >= 0 && j >= 0 && k >= 0 && i < nx && j < ny && k < nz) near = occ[(std::size_t)i + (std::size_t)nx * ((std::size_t)j + (std::size_t)ny * k)] != 0;
                        }
                if (!near) ++inAir;
            }
        }
        std::printf("RIG_DYE on=%d free_surface_rule=%d in=%lld out=%lld lost=%lld inside_counted=%lld inside_store=%lld balance=%lld lost_share=%.2e "
                    "in_air_at_end=%lld dropped=%lld born_before_start=%lld born_after_stop=%lld\n",
                    w3.dyeActive() ? 1 : 0, w3.dyeFreeSurface ? 1 : 0, din, dout, dlost, w3.dyeTracersAlive(), alive, din - dout - dlost - alive,
                    din > 0 ? (double)dlost / (double)din : 0.0, inAir, w3.dyeTracersDropped, bornAtStart, bornAtStop >= 0 ? din - bornAtStop : -1LL);
    }
    if (!changes.empty()) {   // the live changes: the rate applied 1.5 s after each one against the set rate
        for (const Change& c : changes) {
            if (c.lps < 0.0f) continue;
            double got = -1.0;
            for (const auto& pr : appliedSeries) if (pr.first >= c.t + 1.5 - 1.0e-6) { got = pr.second; break; }
            std::printf("RIG_RATE at_s=%.3f set_lps=%.4f applied_lps_after_1.5s=%.5f\n", c.t, c.lps, got);
        }
    }
    {   // RIG_MIX: the columns with water in at least a fifth of the samples a full column would have
        double sum = 0.0, sum2 = 0.0, mx = -1.0e9; int bins = 0;
        double nMax = 0.0;
        for (double c : mixN) nMax = std::max(nMax, c);
        for (std::size_t q = 0; q < mixN.size(); ++q) {
            if (!(mixN[q] > 0.2 * nMax) || nMax <= 0.0) continue;
            const double um = mixU[q] / mixN[q];
            sum += um; sum2 += um * um; mx = std::max(mx, um); ++bins;
        }
        const double mean = bins > 0 ? sum / bins : 0.0;
        const double rmsDev = bins > 0 ? std::sqrt(std::max(0.0, sum2 / bins - mean * mean)) : 0.0;
        std::printf("RIG_MIX x_mm=110-130 last_s=5 columns=%d u_mean_m_s=%.5f u_max_over_mean=%.3f rms_over_mean=%.3f\n", bins, mean,
                    mean != 0.0 ? mx / mean : 0.0, mean != 0.0 ? rmsDev / std::fabs(mean) : 0.0);
    }
    {
        std::string by;
        for (std::size_t q = 0; q < rigSpecs.size(); ++q) if (inSolidBy[q] > 0) by += " " + std::to_string(inSolidBy[q]) + "_in_" + rigSpecs[q].name;
        std::printf("RIG_SOLIDS in_solids_last_frame_by_solid:%s deepest_mm=%.3f (cell %.1f mm)\n", by.empty() ? " none" : by.c_str(), 1000.0 * deepest, 1000.0 * w3.dx);
    }
    std::printf("RIG_STABLE max_speed_m_s=%.4f rms_max_m_s=%.4f fastest_over_jet=%.2f\n", maxSpeedMax, rmsMax, U > 0 ? maxSpeedMax / U : 0.0);
    if (o.hash) {
        w3.syncHostAll();
        auto fnv = [](uint64_t hsh, const void* data, std::size_t bytes) {
            const unsigned char* c = (const unsigned char*)data;
            for (std::size_t i = 0; i < bytes; ++i) { hsh ^= c[i]; hsh *= 1099511628211ull; }
            return hsh;
        };
        uint64_t hp = 1469598103934665603ull, hg = 1469598103934665603ull;
        for (const MACWater3D::Particle& p : w3.particles) { const float q[6] = {p.x, p.y, p.z, p.u, p.v, p.w}; hp = fnv(hp, q, sizeof(q)); }
        hg = fnv(hg, w3.u.data(), w3.u.size() * sizeof(float)); hg = fnv(hg, w3.v.data(), w3.v.size() * sizeof(float));
        hg = fnv(hg, w3.w.data(), w3.w.size() * sizeof(float)); hg = fnv(hg, w3.pressure.data(), w3.pressure.size() * sizeof(float));
        std::printf("HASH particles=%016llx grid=%016llx n=%zu\n", (unsigned long long)hp, (unsigned long long)hg, w3.particles.size());
    }
    return 0;
}

}  // namespace
