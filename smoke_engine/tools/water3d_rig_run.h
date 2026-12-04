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
// Plan step 50 (2026-12-01, free-surface benchmarks; all off by default): --rig-no-inflow 1 and --rig-face-inlet H (test
// inlets), --jet-dump 1 (OUT/jet_particles.bin, RIG_JETMETA), --rig-wake 1 (OUT/rig_wake.csv): output and test devices only.
// Plan step 61 (2026-12-01; all off by default): --rig-straightener 1 (+ --straight-*), --rig-section, --rig-level-profile,
// --rig-slice, --film-until S.  Plan step 62 (2026-12-01; off by default): --plate-dye MASK (+ --plate-dye-*), --dye-probe 1,
// --dye-map-every N, --truth dye (rig).

#include "tools/water3d_rig_truth.h"   // --truth in the rig path (2026-11-30)

namespace {

// Plan step 61 (2026-12-01): the flow straightener (--rig-straightener 1) is built by Water3DSetup::rigStraightenerSpecs /
// addRigStraightener (src/water3d_setup.cpp; moved there unchanged on 2026-12-03 so the viewer's switch builds the same boxes);
// the --straight-* options fill Settings::water3DRigStraight*.

int runRig(const Options& o) {
    // 2026-12-03 (bug scan P2-O1): an option the rig does not use is refused.  Before, the rig path accepted and ignored
    // the other scenes' options with exit 0 (--apic 0, --density-projection 0, --verify-state 1, --truth-verify 1, --state*,
    // --subgrid ...): switches that did nothing, checks that checked nothing.
    {
        struct NotUsed { const char* option; const char* instead; bool zeroAsksNothing; };   // zeroAsksNothing: "--state 0" is what the rig does anyway
        static const NotUsed kNotUsed[] = {
            {"--apic", "--param useAPIC=0|1", false}, {"--flip-blend", "--param flipBlend=B", false}, {"--density-projection", "--param densityProjection=0|1", false},
            {"--visc-slip", "--param viscositySlipWalls=0|1", false}, {"--theta-min", "--param frictionThetaMin=F", false}, {"--subgrid", "--param subgridModel=1|2", true},
            {"--subgrid-c", "--param subgridConstant=C", false}, {"--wall-friction", "--rig-friction 0|1", false}, {"--plate-friction", "--rig-friction 0|1", false},
            {"--fill-mm", "--rig-fill-mm H", false}, {"--inlet-lps", "--rig-lps Q", false}, {"--ramp-s", "--rig-ramp-s S", false}, {"--dye-colours", "--rig-dye-colours C,C,...", false},
            {"--inlet-density-fix", "--param inflowParticlesToFace / densityMeanWithOutlet", false}, {"--inflow-to-face", "--param inflowParticlesToFace=0|1", false},
            {"--density-mean-outlet", "--param densityMeanWithOutlet=0|1", false}, {"--density-mean-band", "--param densityMeanOutletBand=B", false},
            {"--body", nullptr, true}, {"--check-from", nullptr, true}, {"--cyl-d-mm", nullptr, true}, {"--cyl-h-d", nullptr, true}, {"--cyl-len-d", nullptr, true}, {"--diag", nullptr, true},
            {"--dp-check", nullptr, true}, {"--dye-absorb-scale", nullptr, true}, {"--dye-count", nullptr, true}, {"--dye-depth-panel", nullptr, true}, {"--dye-edge-x", nullptr, true},
            {"--dye-fill", nullptr, true}, {"--dye-flux", nullptr, true}, {"--dye-interp", nullptr, true}, {"--dye-jet-mm", nullptr, true}, {"--dye-jets-across", nullptr, true},
            {"--dye-lines", nullptr, true}, {"--dye-maccormack", nullptr, true}, {"--dye-ports", nullptr, true}, {"--dye-slab-mm", nullptr, true}, {"--dye-stripe-mm", nullptr, true},
            {"--dye-wall-band", nullptr, true}, {"--fast-factor", nullptr, true}, {"--flow-from", nullptr, true}, {"--flux-x", nullptr, true}, {"--force-from", nullptr, true},
            {"--ink", nullptr, true}, {"--ink-check", nullptr, true}, {"--ink-check-from", nullptr, true}, {"--ink-holes", nullptr, false}, {"--ink-moved", nullptr, true}, {"--ink-port", nullptr, true},
            {"--ink-ports", nullptr, true}, {"--ink-stripe-mm", nullptr, true}, {"--inlet", nullptr, true}, {"--obstacle", nullptr, true}, {"--obstacle-force", nullptr, true},
            {"--old-settings", nullptr, true}, {"--picture-speed-max", nullptr, true}, {"--plate-angle", nullptr, true}, {"--plate-thick-mm", nullptr, true}, {"--plates", "--rig-plate-x / --rig-plate-deg", true},
            {"--probes", nullptr, true}, {"--profile", nullptr, true}, {"--profile-check", nullptr, true}, {"--profile-from", nullptr, true}, {"--push-speed", nullptr, true}, {"--re", nullptr, true},
            {"--rest-check", nullptr, true}, {"--slot-angle", nullptr, true}, {"--slot-depth-cells", nullptr, true}, {"--slot-entrance", nullptr, true}, {"--slot-from", nullptr, true},
            {"--slot-gap-mm", nullptr, true}, {"--slot-len-mm", nullptr, true}, {"--slot-margin-mm", nullptr, true}, {"--slot-parabola", nullptr, true}, {"--slot-plenum-mm", nullptr, true},
            {"--slot-pre", nullptr, true}, {"--slot-speed", nullptr, true}, {"--slot-start", nullptr, true}, {"--slot-windows", nullptr, true}, {"--split-check", nullptr, true},
            {"--start-flow", nullptr, true}, {"--state", nullptr, true}, {"--state-every", nullptr, true}, {"--state-format", nullptr, true}, {"--state-thin", nullptr, true}, {"--tg", nullptr, true},
            {"--tg-shape-min", nullptr, true}, {"--track", nullptr, true}, {"--truth-check", nullptr, true}, {"--truth-check-from", nullptr, true}, {"--truth-tracers-thin", nullptr, true},
            {"--truth-verify", nullptr, true}, {"--verify-state", nullptr, true}, {"--visc-check", nullptr, true}, {"--visc-reltol", "--param viscosityRelTol=T", false}, {"--vortex", nullptr, true},
            {"--wake-from", "--rig-wake 1", true}};
        bool refused = false;
        for (const NotUsed& n : kNotUsed) {
            if (!o.given.count(n.option)) continue;
            const auto gv = o.givenValue.find(n.option);
            if (n.zeroAsksNothing && gv != o.givenValue.end() && gv->second == "0") continue;   // switched off: nothing asked of the rig
            if (n.instead != nullptr) std::fprintf(stderr, "%s is not used by --scene rig; use %s\n", n.option, n.instead);
            else std::fprintf(stderr, "%s is not used by --scene rig (it belongs to another scene); remove it\n", n.option);
            refused = true;
        }
        if (refused) return 2;
    }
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
    // 2026-12-04: --film 1 is the start option FILM for the checks too.  Before, --set FILM_ANGLE / FILM_BRAKE / FILM_UNTIL
    // with --film 1 was refused with "acts only with the floor's film model (FILM=1)":
    // the tool put --film into the settings only after the start options had been checked against each other.
    if (o.film == 1 && !opts.count("FILM")) opts["FILM"] = "1";
    // 2026-12-04 (speed work): the same for --solver-fixes: --surface-step with --solver-fixes 1 was refused with "acts only
    // with surface tension" although the recipe's own pool-surface set (band + surface tension) was coming.
    if (o.solverFixes >= 0 && !opts.count("FIXES")) opts["FIXES"] = (o.solverFixes != 0) ? "1" : "0";
    UI::Settings cfg;
    std::vector<std::string> optionErrors;   // 2026-12-03 (bug scan P2-O3): a bad value stops the run instead of being replaced
    Water3DSetup::applyStartOptions(cfg, [&](const char* n) -> const char* {
        auto it = opts.find(n);
        return it == opts.end() ? nullptr : it->second.c_str();
    }, &optionErrors);
    if (!optionErrors.empty()) {
        for (const std::string& e : optionErrors) std::fprintf(stderr, "start option %s\n", e.c_str());
        return 2;
    }
    if (opts.count("BACKEND")) { std::fprintf(stderr, "--set BACKEND: use --backend cuda|cpu (the run's backend is not a start option here)\n"); return 2; }
    if (opts.count("TWO_PHASE") && cfg.water3DTwoPhase) { std::fprintf(stderr, "--set TWO_PHASE=1: the rig is single phase (air is empty space at zero pressure)\n"); return 2; }
    cfg.water3DBackendMode = (o.backend == "cpu") ? 1 : 2;
    // 2026-12-03 (bug scan P2-V1): this tool's solver and start options are the viewer's settings; the shared set-up
    // (Water3DSetup::startAsSetUp -> seedRig, applyRecipe) builds the scene and its solver from them, for the tool, the
    // live view and the bake alike.  Before, the blocks below this point set the solver here, and the viewer never got them.
    if (o.solverFixes >= 0) cfg.water3DSolverFixes = o.solverFixes;                     // --solver-fixes 0|1 (FIXES)
    if (o.film == 1) cfg.water3DFilm = true;                                             // --film 1 (FILM)
    if (o.given.count("--film-angle")) cfg.water3DFilmAngleDeg = std::max(0.0f, o.filmAngle);
    if (o.filmUntil > 0.0f) cfg.water3DFilmUntilS = o.filmUntil;                         // --film-until S (FILM_UNTIL)
    if (cfg.water3DFilmUntilS > 0.0f && !cfg.water3DFilm) { std::fprintf(stderr, "--film-until needs --film 1\n"); return 2; }
    if (o.rigAirMM > 0.0f) cfg.water3DRigAirMM = o.rigAirMM;                             // --rig-air-mm H (RIG_AIR_MM)
    if (o.given.count("--rig-air-mm") && !(o.rigAirMM >= 0.0f && o.rigAirMM <= 400.0f)) { std::fprintf(stderr, "--rig-air-mm wants 0 to 400 mm\n"); return 2; }
    if (o.given.count("--rig-fill-mm")) {                                                // --rig-fill-mm H (RIG_FILL_MM)
        if (!(o.rigFillMM > 0.0f && o.rigFillMM <= Water3DSetup::kRigHeightMM)) { std::fprintf(stderr, "--rig-fill-mm wants a height above 0 and up to the rim (%g mm)\n", (double)Water3DSetup::kRigHeightMM); return 2; }
        cfg.water3DRigFillMM = o.rigFillMM;
    }
    if (cfg.water3DRigFillMM > 0.0f && cfg.water3DRigMode == 1) { std::fprintf(stderr, "--rig-fill-mm needs --rig-mode filled or empty (start full is full)\n"); return 2; }
    if (o.rigStraightener) cfg.water3DRigStraightener = true;                            // --rig-straightener 1 (RIG_STRAIGHTENER)
    {   // --straight-*: taken whenever given, also with --set RIG_STRAIGHTENER=1 (2026-12-04: they were read only under
        // --rig-straightener 1 and ignored otherwise); given without any straightener: refused
        bool any = false;
        auto size = [&](const char* name, float value, float& out) { if (o.given.count(name)) { out = value; any = true; } else if (o.rigStraightener) out = value; };
        size("--straight-baffle-x", o.straightBaffleX, cfg.water3DRigStraightBaffleXMM);
        size("--straight-plate-x", o.straightPlateX, cfg.water3DRigStraightPlateXMM);
        size("--straight-hole-mm", o.straightHole, cfg.water3DRigStraightHoleMM);
        size("--straight-bar-mm", o.straightBar, cfg.water3DRigStraightBarMM);
        size("--straight-thick-mm", o.straightThick, cfg.water3DRigStraightThickMM);
        size("--straight-offset-mm", o.straightOffset, cfg.water3DRigStraightOffsetMM);
        if (o.given.count("--straight-baffle-y")) { cfg.water3DRigStraightBaffleLoMM = o.straightBaffleLo; cfg.water3DRigStraightBaffleHiMM = o.straightBaffleHi; any = true; }
        else if (o.rigStraightener) { cfg.water3DRigStraightBaffleLoMM = o.straightBaffleLo; cfg.water3DRigStraightBaffleHiMM = o.straightBaffleHi; }
        if (any && !cfg.water3DRigStraightener) { std::fprintf(stderr, "--straight-*: no straightener is set up; add --rig-straightener 1\n"); return 2; }
    }
    if (o.viscosityX >= 0.0f) cfg.water3DViscosity = 1.0e-6f * o.viscosityX;             // --viscosity-x M
    {   // --level-set 1 and --param NAME=VALUE: solver settings by name, in this order, after the recipe's own (PARAM)
        std::string list = cfg.water3DParamOverrides;
        auto add = [&](const std::string& item) { if (!list.empty()) list += ';'; list += item; };
        if (o.levelSet == 1) { add("levelSetGhost=1"); add("levelSetMask=1"); }
        for (const auto& kv : o.solverParams) add(kv.first + "=" + kv.second);
        if (list.size() >= sizeof(cfg.water3DParamOverrides)) { std::fprintf(stderr, "--param: too many solver settings (the list is %zu characters, at most %zu)\n", list.size(), sizeof(cfg.water3DParamOverrides) - 1); return 2; }
        std::snprintf(cfg.water3DParamOverrides, sizeof(cfg.water3DParamOverrides), "%s", list.c_str());
    }
    if (o.dtMax > 0.0f) cfg.dtMax = o.dtMax;
    if (o.cfl > 0.0f) cfg.cfl = o.cfl;
    if (o.dtMin >= 0.0f) cfg.dtMin = o.dtMin;
    if (cfg.dtMax < cfg.dtMin) {
        // 2026-12-04: the step rule never goes under the smallest step, so a cap below it was silently raised to it
        // (--dt-max 0.00069 ran at 1 ms)
        std::fprintf(stderr, "--dt-max %g s is below the smallest step (--dt-min, %g s): the cap would be ignored; give --dt-min %g as well\n",
                     (double)cfg.dtMax, (double)cfg.dtMin, (double)cfg.dtMax);
        return 2;
    }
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
    for (const std::string& s : o.rateAt) {   // read strictly since 2026-12-04, as --rig-dye-at ("1:0.2x" and "1:0.2:7" were taken before)
        const std::size_t c = s.find(':');
        double t = 0.0, q = 0.0;
        if (c == std::string::npos || !water3d_params::readNumber(s.substr(0, c), t) || !water3d_params::readNumber(s.substr(c + 1), q) || t < 0.0 ||
            !(q >= 0.0 && q <= 2.0)) {
            std::fprintf(stderr, "--rate-at %s: wants T:LPS (seconds from 0, litres per second from 0 to 2)\n", s.c_str());
            return 2;
        }
        changes.push_back(Change{t, (float)q, "", -1});
    }
    for (const std::string& s : o.rigDyeAt) {
        const std::size_t c = s.find(':');
        if (c == std::string::npos) { std::fprintf(stderr, "--rig-dye-at wants T:MASK\n"); return 2; }
        double at = 0.0;
        if (!water3d_params::readNumber(s.substr(0, c), at) || at < 0.0) { std::fprintf(stderr, "--rig-dye-at %s: the time is not a number of seconds (T:MASK)\n", s.c_str()); return 2; }
        const std::string mask = s.substr(c + 1);
        bool maskOk = !mask.empty() && mask.size() <= (std::size_t)Water3DSetup::kRigMaxHoles;
        for (char ch : mask) maskOk = maskOk && (ch == '0' || ch == '1');
        if (!maskOk) { std::fprintf(stderr, "--rig-dye-at %s: the mask wants 1 to %d characters, each 0 or 1 (T:MASK)\n", s.c_str(), Water3DSetup::kRigMaxHoles); return 2; }
        changes.push_back(Change{at, -1.0f, mask, -1});
    }
    // 2026-12-04 (bug scan P2-S7): in time order; changes given for the same time keep the command line's order.  Before,
    // changes that came due in the same step were applied in command-line order, and the summary's set_lps took the last
    // --rate-at of the command line that had been applied, not the latest in time (--rate-at 0.05:0.4 --rate-at 0.04:0.1 ran
    // 0.4 L/s at the end and reported set_lps 0.1).
    std::stable_sort(changes.begin(), changes.end(), [](const Change& a, const Change& b) { return a.t < b.t; });
    std::vector<bool> changeDone(changes.size(), false);
    long long bornAtStart = -1, bornAtStop = -1;   // tracers born when the Dye switch went on / off (--dye-start / --dye-stop)

    MACWater3D w3(1, 1, 1, 1.0f, Water3DSetup::kDtInitial);
    w3.strictBackend = (o.backend != "cpu");   // a card run never goes on with the CPU solver (MACWater3D::fault, 2026-12-03)
    if (o.brk == "no_push") w3.solidTest.noPush = true;
    if (o.brk == "nan_face") w3.faultTestNaNStep = 3;   // deliberate error: one NaN velocity face at step 3 (the run must stop with RUN_ERROR)
    if (o.brk == "nan_particle") w3.faultTestNaNParticleStep = 3;   // deliberate error: the first particle's velocity NaN from step 3 on (the scan's P2-N3)
    if (o.dyeWallsBefore >= 0) w3.dyeWallsBefore = o.dyeWallsBefore != 0;   // --dye-walls-before 1: the tracers' wall rules before 2026-12-03
    std::string recipeRefused;
    const bool recipeOk = Water3DSetup::startAsSetUp(w3, cfg, &recipeRefused);
    // 2026-12-03 (bug scan P2-B1): the backend that runs is the one asked for.  Before, a missing card gave a CPU run with
    // exit 0, the card-only physics (film, gravity move, ballistic drops) silently off and still printed as on.
    if (o.backend != "cpu" && !w3.isCudaEnabled()) {
        std::printf("RUN_ERROR no usable graphics card: this run was asked for on the card (--backend cuda, the default); use --backend cpu for the CPU solver\n");
        std::fprintf(stderr, "no usable graphics card (--backend cuda); nothing was run\n");
        return 3;
    }
    if (!recipeOk) { std::fprintf(stderr, "%s\n", recipeRefused.c_str()); return 2; }   // a card-only model on the CPU solver, a bad --param
    const bool full = cfg.water3DRigModeRunning == 1;
    // plan step 50 (2026-12-01, test inlets; off unless given): --rig-no-inflow 1 closes the holes (no inflow at all: the water
    // at rest); --rig-face-inlet H replaces them by one plug inflow over the inlet wall's whole width from the floor to H mm, with
    // the holes' total rate, ramp and body (a calm approach flow for the plates' wakes: a test device, not the rig's inlet)
    if (o.rigNoInflow || o.rigFaceInletMM > 0.0f) {
        const Vec3 tk = w3.tankInterior();
        const MACWater3D::EmitterSpec hole0 = w3.emitterCount() > 0 ? w3.emitterSpec(0) : MACWater3D::EmitterSpec{};
        w3.clearEmitters();
        if (!o.rigNoInflow) {
            MACWater3D::EmitterSpec e = hole0;   // start, ramp, inflow boundary and body depth as the holes'
            const float h = std::min(0.001f * o.rigFaceInletMM, tk.y);
            e.shape = MACWater3D::EmitterShape::Rectangle;
            e.profile = MACWater3D::EmitterProfile::Plug;
            e.center = Vec3{1.0e-4f * w3.dx, 0.5f * h, 0.5f * tk.z};   // just inside the wall face, from the floor up
            e.direction = Vec3{1.0f, 0.0f, 0.0f};
            e.widthAxis = Vec3{0.0f, 0.0f, 1.0f};
            e.width = tk.z;
            e.height = h;
            e.flowRate = 0.001f * cfg.water3DRigLps;
            e.meanSpeed = 0.0f;
            w3.addEmitter(e);
        }
        w3.refreshEmitters();
        if (w3.emitterCount() > 0) {
            const MACWater3D::EmitterReport r = w3.emitterReport(0);
            std::printf("RIG_TEST_INLET face_mm=%.1f width_mm=%.1f area_mm2=%.1f flow_lps=%.4f mean_speed_m_s=%.5f\n", o.rigFaceInletMM,
                        1000.0 * tk.z, 1.0e6 * r.area, cfg.water3DRigLps, r.area > 0.0 ? 0.001 * cfg.water3DRigLps / r.area : 0.0);
        } else std::printf("RIG_TEST_INLET none (the holes closed)\n");
    }
    // --rig-ramp-s S (2026-12-02, rig leftovers item 5; a test device, off unless given): the inflow's start ramp in seconds
    // instead of Water3DSetup::kChannelRampS (1 s, half cosine): 0 = full flow from the first step.
    if (o.rigRampS >= 0.0f && w3.emitterCount() > 0) {
        std::vector<MACWater3D::EmitterSpec> es;
        for (int q = 0; q < w3.emitterCount(); ++q) { MACWater3D::EmitterSpec e = w3.emitterSpec(q); e.rampTime = o.rigRampS; es.push_back(e); }
        w3.clearEmitters();
        for (const MACWater3D::EmitterSpec& e : es) w3.addEmitter(e);
        w3.refreshEmitters();
        std::printf("RIG_RAMP ramp_s=%.3f emitters=%zu\n", o.rigRampS, es.size());
    }
    // plan step 61 (2026-12-01): the flow straightener (off unless --rig-straightener 1 / RIG_STRAIGHTENER=1), built by the shared
    // set-up with the rig's solids, BEFORE the water since 2026-12-03 (Water3DSetup::seedRig); here only its record
    std::vector<MACWater3D::SolidSpec> straightSpecs;
    if (cfg.water3DRigStraightenerRunning) {
        const bool frictionNow = (cfg.water3DRigFriction < 0) ? full : (cfg.water3DRigFriction != 0);   // as addRigStraightener
        straightSpecs = Water3DSetup::rigStraightenerSpecs(cfg, w3.tankInterior(), frictionNow);
        double vol = 0.0, volGrid = 0.0;
        for (int q = 0; q < w3.solidCount(); ++q) {
            const MACWater3D::SolidReport r = w3.solidReport(q);
            if (std::string(w3.solidSpec(q).name).rfind("straightener", 0) == 0) { vol += r.volume; volGrid += r.volumeOnGrid; }
        }
        std::printf("RIG_STRAIGHTENER boxes=%zu baffle_x_mm=%.1f baffle_y_mm=%.1f,%.1f plate_x_mm=%.1f hole_mm=%.1f bar_mm=%.1f thick_mm=%.1f offset_mm=%.1f "
                    "friction=%d volume_mL=%.2f volume_on_grid_mL=%.2f added=%s\n", straightSpecs.size(), cfg.water3DRigStraightBaffleXMM, cfg.water3DRigStraightBaffleLoMM,
                    cfg.water3DRigStraightBaffleHiMM, cfg.water3DRigStraightPlateXMM, cfg.water3DRigStraightHoleMM, cfg.water3DRigStraightBarMM,
                    cfg.water3DRigStraightThickMM, cfg.water3DRigStraightOffsetMM, frictionNow ? 1 : 0, 1.0e6 * vol, 1.0e6 * volGrid,
                    cfg.water3DRigStraightenerLate ? "after_the_water(test)" : "before_the_water");
    }
    // plan step 62 (2026-12-01): dye ports on the plates (off unless --plate-dye MASK).  The options fill the viewer's settings
    // (Settings::water3DRigPlateDye*), and Water3DSetup::syncRigDye -> syncRigPlateDye builds the ports from them every step,
    // as in the viewer: each port is a MACWater3D::DyeSource, a small box in the water beside the plate where tracer dye is
    // born at a set rate (passive marking: no water is added).  tip: just beyond the free edge; up: on the face that meets
    // the flow, 2 mm back from the edge; down: the lee face.  The holes' own dye is a separate switch (--dye 1).
    struct PlateDyeEvent { double t; std::string mask; bool done = false; };
    std::vector<PlateDyeEvent> plateDyeEvents;
    bool plateDyeStopDone = false;
    // 2026-12-04 (bug scan P2-D2): each option changes its setting only when it is given (before, --plate-dye wrote the tool's
    // defaults over --set RIG_PLATE_DYE_*), every --plate-dye-* option is refused while the ports are off (before: ignored
    // without a word), and masks, colours, heights and times are read strictly.
    if (o.given.count("--plate-dye")) {
        bool ok = !o.plateDye.empty() && o.plateDye.size() <= 3;
        for (char ch : o.plateDye) ok = ok && (ch == '0' || ch == '1');
        if (!ok) { std::fprintf(stderr, "--plate-dye %s: wants 1 to 3 characters, each 0 or 1 (plates A B C)\n", o.plateDye.c_str()); return 2; }
        cfg.water3DRigPlateDyeOn = true;   // on also with 000: --plate-dye-at can open the ports later
        for (int q = 0; q < 3; ++q) cfg.water3DRigPlateDyePlate[q] = q < (int)o.plateDye.size() && o.plateDye[(std::size_t)q] == '1';
    }
    {
        static const char* const kPlateDyeOptions[] = {"--plate-dye-where", "--plate-dye-y", "--plate-dye-mm", "--plate-dye-rate", "--plate-dye-colours",
                                                       "--plate-dye-colour", "--plate-dye-start", "--plate-dye-stop", "--plate-dye-at", "--plate-dye-pulse"};
        if (!cfg.water3DRigPlateDyeOn) {
            for (const char* name : kPlateDyeOptions) {
                if (!o.given.count(name)) continue;
                std::fprintf(stderr, "%s: the plates' dye ports are off; give --plate-dye MASK (or --set RIG_PLATE_DYE=MASK) with it\n", name);
                return 2;
            }
        }
    }
    if (cfg.water3DRigPlateDyeOn) {
        if (o.given.count("--plate-dye-where")) {
            const int whereMask = Water3DSetup::rigPlateDyeWhereMask(o.plateDyeWhere.c_str());
            if (whereMask <= 0) { std::fprintf(stderr, "--plate-dye-where: tip, up or down[,..] (got %s)\n", o.plateDyeWhere.c_str()); return 2; }
            cfg.water3DRigPlateDyeWhere = whereMask;
        }
        if (o.given.count("--plate-dye-y")) {
            if (!(o.plateDyeYLo >= 0.0f && o.plateDyeYHi > o.plateDyeYLo && o.plateDyeYHi <= Water3DSetup::kRigHeightMM)) {
                std::fprintf(stderr, "--plate-dye-y: wants Y from 1 to %.0f mm or LO,HI with 0 <= LO < HI <= %.0f mm over the floor\n",
                             (double)Water3DSetup::kRigHeightMM - 1.0, (double)Water3DSetup::kRigHeightMM);
                return 2;
            }
            cfg.water3DRigPlateDyeYLoMM = o.plateDyeYLo;
            cfg.water3DRigPlateDyeYHiMM = o.plateDyeYHi;
        }
        if (o.given.count("--plate-dye-mm")) {
            if (!(o.plateDyeMM >= 0.5f && o.plateDyeMM <= 20.0f)) { std::fprintf(stderr, "--plate-dye-mm: wants 0.5 to 20 mm\n"); return 2; }
            cfg.water3DRigPlateDyeSizeMM = o.plateDyeMM;
        }
        if (o.given.count("--plate-dye-rate")) {
            if (!(o.plateDyeRate >= 0.0f && o.plateDyeRate <= 1000.0f)) { std::fprintf(stderr, "--plate-dye-rate: wants 0 to 1000 mL/min per mm of port height\n"); return 2; }
            cfg.water3DRigPlateDyeRate = o.plateDyeRate;
        }
        if (o.given.count("--plate-dye-colours")) {   // up to three whole numbers 0..2, one per plate from A on
            int n = 0;
            std::size_t at = 0;
            bool ok = !o.plateDyeColours.empty();
            while (ok && at <= o.plateDyeColours.size()) {
                const std::size_t comma = std::min(o.plateDyeColours.find(',', at), o.plateDyeColours.size());
                long long c = 0;
                ok = n < 3 && water3d_params::readWhole(o.plateDyeColours.substr(at, comma - at), c) && c >= 0 && c <= 2;
                if (ok) cfg.water3DRigPlateDyeColour[n++] = (int)c;
                at = comma + 1;
            }
            if (!ok) { std::fprintf(stderr, "--plate-dye-colours %s: wants one to three whole numbers 0, 1 or 2 separated by commas\n", o.plateDyeColours.c_str()); return 2; }
        }
        if (o.given.count("--plate-dye-colour")) {
            if (o.plateDyeColour < 0 || o.plateDyeColour > 2) { std::fprintf(stderr, "--plate-dye-colour: 0, 1 or 2\n"); return 2; }
            for (int q = 0; q < 3; ++q) cfg.water3DRigPlateDyeColour[q] = o.plateDyeColour;
        }
        if (o.given.count("--plate-dye-start")) {
            if (!(o.plateDyeStart >= 0.0f)) { std::fprintf(stderr, "--plate-dye-start: wants seconds from 0\n"); return 2; }
            cfg.water3DRigPlateDyeStartS = o.plateDyeStart;
        }
        if (o.given.count("--plate-dye-stop") && !(o.plateDyeStop >= 0.0f)) { std::fprintf(stderr, "--plate-dye-stop: wants seconds from 0\n"); return 2; }
        if (o.given.count("--plate-dye-pulse")) {
            if (o.plateDyePulseOn < 0.0f || o.plateDyePulseOff < 0.0f || ((o.plateDyePulseOn > 0.0f) != (o.plateDyePulseOff > 0.0f))) {
                std::fprintf(stderr, "--plate-dye-pulse ON,OFF: both above 0 (or 0,0 for a steady bleed)\n");
                return 2;
            }
            cfg.water3DRigPlateDyePulseOnS = o.plateDyePulseOn;
            cfg.water3DRigPlateDyePulseOffS = o.plateDyePulseOff;
        }
        for (const std::string& ev : o.plateDyeAt) {
            const std::size_t cpos = ev.find(':');
            double at = 0.0;
            const std::string mask = cpos == std::string::npos ? std::string() : ev.substr(cpos + 1);
            bool ok = cpos != std::string::npos && water3d_params::readNumber(ev.substr(0, cpos), at) && at >= 0.0 && !mask.empty() && mask.size() <= 3;
            for (char ch : mask) ok = ok && (ch == '0' || ch == '1');
            if (!ok) { std::fprintf(stderr, "--plate-dye-at %s: wants T:MASK (seconds from 0; 1 to 3 characters, each 0 or 1)\n", ev.c_str()); return 2; }
            plateDyeEvents.push_back(PlateDyeEvent{at, mask});
        }
        std::stable_sort(plateDyeEvents.begin(), plateDyeEvents.end(), [](const PlateDyeEvent& a, const PlateDyeEvent& b) { return a.t < b.t; });
    }
    if (cfg.water3DRigPlateDyeOn) {   // --plate-dye or --set RIG_PLATE_DYE=MASK: the ports now (then every step)
        Water3DSetup::syncRigDye(w3, cfg);
        for (const Water3DSetup::RigPlateDyePort& p : Water3DSetup::rigPlateDyePorts(cfg, w3)) {
            const Vec3& c = p.centreTank;
            const float sdf = w3.solidDistance(c);
            const MACWater3D::DyeSource& d = p.source;
            std::printf("RIG_DYE_PORT plate=%c where=%s open=%d colour=%d centre_tank_mm=%.1f,%.1f,%.1f size_mm=%.1f y_mm=%.1f-%.1f rate_ml_min=%.3f solid_distance_mm=%.2f\n",
                        (char)('A' + p.plate), Water3DSetup::rigPlateDyeWhereName(p.where), d.enabled ? 1 : 0, d.colour, 1000.0 * c.x, 1000.0 * c.y, 1000.0 * c.z,
                        1000.0 * (d.hi[0] - d.lo[0]),
                        1000.0 * (d.lo[1] - w3.tankOrigin().y), 1000.0 * (d.hi[1] - w3.tankOrigin().y), p.rateMlMin, 1000.0 * sdf);
        }
    }
    // --rig-fill-mm H / RIG_FILL_MM (2026-11-30; in the shared set-up since 2026-12-03, Water3DSetup::seedRig): the trough at rest
    // up to H mm.  The line gives the water that is really there (before 2026-12-03 "added_particles" counted lattice points
    // inside the walls and solids too).
    if (cfg.water3DRigFillMM > 0.0f)
        std::printf("RIG_FILL fill_mm=%.1f mode=%s particles_at_start=%d liquid_L=%.6f (at rest)\n", cfg.water3DRigFillMM,
                    cfg.water3DRigModeRunning == 2 ? "filled" : "empty", w3.stats().particleCount, Water3DSetup::liquidLitres(w3));
    // --test-particle X,Y,Z,U,V,W (2026-12-02, rig leftovers item 4; a test device, off unless given): one particle more at tank
    // millimetres X,Y,Z with velocity U,V,W m/s (a lone particle next to a plate, say), after the scene is set up
    if (!o.testParticles.empty()) {
        std::vector<Vec3> tp, tv;
        const Vec3 or0 = w3.tankOrigin();
        for (const std::string& q : o.testParticles) {
            float a[6] = {0, 0, 0, 0, 0, 0};
            if (std::sscanf(q.c_str(), "%f,%f,%f,%f,%f,%f", &a[0], &a[1], &a[2], &a[3], &a[4], &a[5]) != 6) { std::fprintf(stderr, "--test-particle wants X,Y,Z,U,V,W\n"); return 2; }
            // 2026-12-03 (bug scan P2-N3): a non-finite number is refused here (before, "nan" was accepted and spread over the grid)
            for (float value : a) if (!std::isfinite(value)) { std::fprintf(stderr, "--test-particle %s: every number must be finite\n", q.c_str()); return 2; }
            tp.push_back({or0.x + 0.001f * a[0], or0.y + 0.001f * a[1], or0.z + 0.001f * a[2]});
            tv.push_back({a[3], a[4], a[5]});
            std::printf("RIG_TEST_PARTICLE tank_mm=%.3f,%.3f,%.3f velocity=%.4f,%.4f,%.4f solid_distance_mm=%.4f\n", a[0], a[1], a[2], a[3], a[4], a[5],
                        1000.0f * w3.solidDistance({0.001f * a[0], 0.001f * a[1], 0.001f * a[2]}));
        }
        w3.addParticlesDirect(tp, tv);
    }
    if (o.brk == "dye_surface") cfg.water3DRigModeRunning = 1;   // syncRigDye then turns MACWater3D::dyeFreeSurface off
    // The solver's recipe (--solver-fixes, --rig-air-mm, --film, --level-set, --param) was applied by the shared set-up
    // (Water3DSetup::applyRecipe, called by startAsSetUp above): the blocks that stood here until 2026-12-03 live there now.
    if ((o.lsDiag || o.surfaceLs) && o.backend == "cpu") { std::fprintf(stderr, "--ls-diag / --surface-ls: the level set runs on the card only (--backend cuda)\n"); return 2; }
    if (o.surfaceLs && !listHas(o.truth, "surface") && !listHas(o.truth, "all")) { std::fprintf(stderr, "--surface-ls 1 needs --truth surface\n"); return 2; }
    std::printf("RIG_LEFTOVER_FIXES sliver_cells_closed=%d step_water_faces=%d ballistic_drops=%d density_surface_mm=%.1f (2026-12-02)\n",
                w3.params.solidSliverCellsClosed ? 1 : 0, w3.params.stepSpeedWaterFaces ? 1 : 0, w3.params.isolatedDropsBallistic ? 1 : 0,
                1000.0f * w3.params.densitySurfaceDepth);
    {   // 2026-12-04 (bug scan S1): what each surface is for the water, stage by stage (the record used to print freeSlipWalls only)
        const MACWater3D::Params& wp = w3.params;
        const bool film = wp.filmFloorPressure || wp.filmFloorFriction;
        const bool viscOn = wp.viscosity > 0.0f && wp.diffuseIters > 0;
        const char* boxT = wp.freeSlipWalls ? "free-slip" : "no-slip";
        const char* boxV = !viscOn ? "none" : (wp.viscositySlipWalls ? "free-slip" : "no-slip");
        const bool same = !viscOn || (wp.freeSlipWalls == wp.viscositySlipWalls);
        std::printf("RIG_WALLS glass_transport=%s glass_viscosity=%s floor_transport=%s floor_viscosity=%s floor_film=%s solids=%s film_walls_as_set=%d stages_agree=%s\n",
                    boxT, boxV, (film && wp.filmWallsAsSet && !wp.freeSlipWalls) ? "no-slip(free-slip_under_a_film)" : boxT, boxV,
                    !film ? "off" : (wp.filmWallsAsSet ? "friction_3nu/h^2_less_the_viscosity_wall" : "friction_3nu/h^2_on_top"),
                    w3.frictionOn() ? "no-slip" : "free-slip", wp.filmWallsAsSet ? 1 : 0, same ? "yes" : "NO");
    }
    std::printf("RIG_FIXES_2026_12 reflection_smooth_limit=%g drops_pinned=%d box_faces_under_solids_held=%d (--param pressureReflectionSmoothLimit=0 / isolatedDropsPinned=0 / solidBoxFacesHeld=0: the set before)\n",
                (double)w3.reflectionSmoothLimitInUse(), (w3.isCudaEnabled() && w3.params.isolatedDropsBallistic && w3.params.isolatedDropsPinned) ? 1 : 0,   // the drops' rules are the card's
                w3.params.solidBoxFacesHeld ? 1 : 0);
    {   // the pool-surface set in force, read from the solver's settings (2026-12-04; --surface-set 0 is the set before)
        const MACWater3D::Params& sp = w3.params;
        const bool band = sp.transferCompensation > 0.0f && !sp.transferCompensationThinOnly && sp.transferCompensationSurfaceBand > 0;
        std::printf("RIG_SURFACE_SET set=%d band_cells=%d surface_tension=%d step_factor=%g (0 none, 1 the top layer without transfer compensation, 2 that and surface tension, 3 surface tension alone)\n",
                    sp.capillaryPressure ? (band ? 2 : 3) : (band ? 1 : 0), band ? sp.transferCompensationSurfaceBand : 0, sp.capillaryPressure ? 1 : 0,
                    sp.capillaryPressure ? (double)sp.capillaryStepFactor : 0.0);
    }
    if (w3.params.levelSetGhost || w3.params.levelSetMask)
        std::printf("RIG_LEVEL_SET ghost=%d mask=%d kernel_spacings=%.2f radius_spacings=%.2f (plan step 30)\n", w3.params.levelSetGhost ? 1 : 0,
                    w3.params.levelSetMask ? 1 : 0, w3.params.levelSetKernel, w3.params.levelSetRadius);
    if (w3.params.capillaryPressure || w3.params.filmEdgeBrake)   // plan step 31 (2026-12-02)
        std::printf("RIG_SURFACE_TENSION capillary=%d smooth=%d fade=%.3f floor_rows=%d step_limit_ms=%.3f film_edge_brake=%d cox_voinov_log=%.1f "
                    "contact_angle_deg=%.1f sigma=%.4f\n", w3.params.capillaryPressure ? 1 : 0, w3.params.capillarySmoothPasses,
                    w3.params.capillaryKappaFade, w3.params.capillaryFloorBand, w3.capillaryTimeStep() * 1000.0f,
                    (w3.params.filmEdgeBrake && w3.params.filmFloorPressure && w3.params.filmContactAngleDeg > 0.0f) ? 1 : 0,
                    w3.params.filmCoxVoinovLog, w3.params.filmContactAngleDeg,
                    w3.params.surfaceTension > 0.0f ? w3.params.surfaceTension : 0.072f);
    // --cut-diag 1 (2026-12-02, rig leftovers item 1; output only): the SDF solids' degenerate cut faces.  A face that is open
    // (fraction over kFaceClosedThreshold) between two cells of which one holds almost no open volume (under 1 %) is a pressure
    // face into a cell of no volume; such faces come from solid surfaces lying exactly in a plane of cell faces, where the open
    // fraction follows the signs of rounding errors (Params::solidSurfaceFacesClosed closes them).  Prints the counts and the
    // first ones in tank millimetres.
    if (o.cutDiag) {
        w3.refreshSolids();
        const std::vector<float>& co = w3.cellOpenFractions();
        if (co.empty()) std::printf("RIG_CUTDIAG no SDF solids\n");
        else {
            const int nx = w3.nx, ny = w3.ny, nz = w3.nz;
            const Vec3 org = w3.tankOrigin();
            auto cellOpen = [&](int i, int j, int k) { return co[(std::size_t)i + (std::size_t)nx * ((std::size_t)j + (std::size_t)ny * k)]; };
            long long cutFaces = 0, zeroFaces = 0, zeroCellsTouched = 0;
            float maxOpen = 0.0f;
            std::vector<std::pair<float, std::string>> worst;   // the largest open fractions
            long long strong = 0;   // of those, open 0.2 or more
            std::vector<uint8_t> seen((std::size_t)nx * ny * nz, 0);
            const std::vector<float>* fo[3] = {&w3.faceOpenU(), &w3.faceOpenV(), &w3.faceOpenW()};
            for (int ax = 0; ax < 3; ++ax) {
                const int sx = nx + (ax == 0), sy = ny + (ax == 1), sz = nz + (ax == 2);
                for (int k = 0; k < sz; ++k)
                    for (int j = 0; j < sy; ++j)
                        for (int i = 0; i < sx; ++i) {
                            const int a0 = (ax == 0) ? i - 1 : i, b0 = (ax == 1) ? j - 1 : j, c0 = (ax == 2) ? k - 1 : k;
                            if (a0 < 0 || b0 < 0 || c0 < 0 || i >= nx || j >= ny || k >= nz) continue;   // box border faces
                            const float f = (*fo[ax])[(std::size_t)i + (std::size_t)sx * ((std::size_t)j + (std::size_t)sy * k)];
                            const float fc = (f <= 1.0e-3f) ? 0.0f : std::min(1.0f, f);   // faceOpenCoeff (kFaceClosedThreshold 1e-3)
                            if (fc <= 0.0f || fc >= 0.999999f) continue;
                            ++cutFaces;
                            const float o0 = cellOpen(a0, b0, c0), o1 = cellOpen(i, j, k);
                            if (std::min(o0, o1) >= 0.01f) continue;
                            const float px = ((float)i + (ax == 0 ? 0.0f : 0.5f)) * w3.dx - org.x, py = ((float)j + (ax == 1 ? 0.0f : 0.5f)) * w3.dx - org.y,
                                        pz = ((float)k + (ax == 2 ? 0.0f : 0.5f)) * w3.dx - org.z;
                            // inside the tank only (the plates and posts reach into the glass layer, where every cell is solid anyway)
                            const Vec3 ti = w3.tankInterior();
                            if (px < 0.0f || py < 0.0f || pz < 0.0f || px > ti.x || py > ti.y || pz > ti.z) continue;
                            ++zeroFaces;
                            maxOpen = std::max(maxOpen, fc);
                            const bool lowIsA = o0 < o1;
                            const std::size_t zc = lowIsA ? (std::size_t)a0 + (std::size_t)nx * ((std::size_t)b0 + (std::size_t)ny * c0)
                                                          : (std::size_t)i + (std::size_t)nx * ((std::size_t)j + (std::size_t)ny * k);
                            if (!seen[zc]) { seen[zc] = 1; ++zeroCellsTouched; }
                            if (fc >= 0.2f) ++strong;
                            if (worst.size() < 12 || fc > worst.back().first) {
                                char buf[160];
                                std::snprintf(buf, sizeof buf, " %c@%.2f,%.2f,%.2f:open=%.3f,cells=%.4f/%.4f", "uvw"[ax], 1000.0f * px, 1000.0f * py, 1000.0f * pz, fc, o0, o1);
                                worst.emplace_back(fc, buf);
                                std::stable_sort(worst.begin(), worst.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                                if (worst.size() > 12) worst.pop_back();
                            }
                        }
            }
            std::string fl;
            for (const auto& q : worst) fl += q.second;
            std::printf("RIG_CUTDIAG surface_faces_closed=%d cut_faces=%lld zero_volume_faces_in_tank=%lld of_them_open_0.2_or_more=%lld zero_volume_cells=%lld max_open_of_those=%.3f worst:%s\n",
                        w3.params.solidSurfaceFacesClosed ? 1 : 0, cutFaces, zeroFaces, strong, zeroCellsTouched, maxOpen, fl.c_str());
        }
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
    // 2026-12-04 (bug scan P2-E1): a hole that lies partly in a wall, in a solid or outside the trough emits through its open
    // part only, and that part carries the hole's whole flow rate (more particles at the set speed); holes that overlap share
    // faces (the later hole's speed is used there, both holes' inflow counts).  Both ran without a word (status ok).  The run
    // goes on as before (the set flow rate is delivered); the line RIG_HOLES records it and RIG_WARNING names each hole.
    if (holes > 0) {
        double openMin = 1.0e30;
        int partly = 0, shared = 0, built = 0;
        for (int q = 0; q < holes; ++q) {
            const MACWater3D::EmitterReport r = w3.emitterReport(q);
            if (!r.valid) {
                std::printf("RIG_WARNING hole=%d emits nothing (status %s): no face of the grid can carry it\n", q, MACWater3D::emitterStatusName(r.status));
                continue;
            }
            ++built;
            openMin = std::min(openMin, r.openShare);
            shared += r.sharedFaces;
            if (r.openShare < Water3DSetup::kOpeningOpenShareWarn) {
                ++partly;
                std::printf("RIG_WARNING hole=%d open_share=%.4f: %.1f %% of the opening lies in a wall, in a solid or outside the trough; the open part "
                            "carries the hole's whole flow rate\n", q, r.openShare, 100.0 * (1.0 - r.openShare));
            }
            if (r.sharedFaces > 0)
                std::printf("RIG_WARNING hole=%d shares %d of its %d faces with another hole (overlapping openings: one hole's speed is used there, "
                            "the inflow of both is counted)\n", q, r.sharedFaces, r.faces);
        }
        std::printf("RIG_HOLES holes=%d built=%d open_share_min=%.4f partly_blocked=%d shared_faces=%d (warning under %.2f)\n", holes, built,
                    built > 0 ? openMin : 0.0, partly, shared, Water3DSetup::kOpeningOpenShareWarn);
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
    // --secondary-full 1 (2026-12-01, plan steps 51, 35, 36; tools/water3d_secondary_full.h): the full form of the look-only
    // particles, run after the solver's steps (one-way: it reads the state after syncHostAll and writes nothing back)
    secfull::System secf;
    // --sec verify=1 (2026-12-02, rig leftovers item 6): a second copy of the module, fed by syncHostAll at every call, writes its
    // tables into OUT/secverify; the run compares them with the main copy's (fed by MACWater3D::lookOnlyState): SECF_VERIFY
    secfull::System secRef;
    std::vector<float> secLean;
    {
        bool ok = true;
        rtw.setup(o, w3, ok);
        if (o.secondary) { sec.setup(w3.dx); rtw.sec = &sec; }
        if (!ok) return 2;
        if (o.secondaryFull) {
            std::string err;
            if (!secf.setup(w3, o.secSettings, out, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 2; }
            rtw.secFull = &secf;
            if (secf.s.verify) {
                std::filesystem::create_directories(out / "secverify");
                std::vector<std::string> refSets = o.secSettings;
                refSets.push_back("sync=0");
                refSets.push_back("verify=0");
                if (!secRef.setup(w3, refSets, out / "secverify", err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 2; }
            }
        } else if (!o.secSettings.empty()) { std::fprintf(stderr, "--sec needs --secondary-full 1\n"); return 2; }
        // --rerun RUN.json for the rig (2026-12-04, bug scan P2-R2), as the other scenes do it (tools/water3d_run.cpp): every
        // solver setting is taken from the file, and the scene, the grid, the holes and the solids are checked against it
        // (the record's "physics" follows from the settings).  Before, the rig only replayed the file's command line: once a default changes, the rerun would
        // differ from the run without a word.
        if (!o.rerunFrom.empty()) {
            truth::J file;
            std::string err;
            if (!truth::parseJsonFile(o.rerunFrom, file, err)) { std::fprintf(stderr, "--rerun %s: %s\n", o.rerunFrom.c_str(), err.c_str()); return 2; }
            const truth::J* pj = file.get("params");
            if (!pj || pj->t != truth::J::T::Obj || !rtw.on || !rtw.params) {
                std::fprintf(stderr, "--rerun %s: the file holds no solver settings (\"params\"; written with --truth ...,params), or this run writes none\n", o.rerunFrom.c_str());
                return 2;
            }
            MACWater3D::Params p = w3.params;
            std::string changed;
            int missing = 0;
            const int diff = truth::paramsFromJson(*pj, p, changed, missing);
            if (diff > 0) w3.setParams(p);   // only when a value differs: an unchanged solver is left untouched
            rtw.paramsStart = truth::paramsJson(w3.params);
            const truth::J now = rtw.buildRunJson(o, w3, cfg, opts, clock, false);
            std::string bad;
            int onlyFile = 0, onlyNow = 0;
            const std::vector<std::string> results = {"delivered_m3"};   // what a hole delivered: a result (0 at the start), not the set-up
            for (const char* key : {"scene", "grid", "emitters", "solids"}) {
                const truth::J* a = file.get(key);
                const truth::J* b = now.get(key);
                if (!a || !b) { if (a) ++onlyFile; if (b) ++onlyNow; continue; }
                std::string where;
                if (!truth::sameWhereBoth(*a, *b, key, where, onlyFile, onlyNow, &results)) bad += std::string(bad.empty() ? "" : ",") + where;
            }
            std::printf("RERUN from=%s params_differing=%d params_missing=%d changed=%s geometry=%s keys_only_in_file=%d keys_only_now=%d\n", o.rerunFrom.c_str(), diff,
                        missing, changed.empty() ? "-" : changed.c_str(), bad.empty() ? "same" : bad.c_str(), onlyFile, onlyNow);
            if (!bad.empty()) { std::fprintf(stderr, "--rerun: the set-up differs from the file in %s\n", bad.c_str()); return 3; }
        }
        if (rtw.on) { rtw.writeStatic(w3); rtw.writeRunJson(o, w3, cfg, opts, clock, false); }
    }
    auto secfRun = [&]() {   // the state as the last step left it: copied to the host (card), then read only
        const auto ts = std::chrono::steady_clock::now();
        // rig leftovers item 6 (2026-12-02): only what the module reads (--sec sync=1, default); syncHostAll with sync=0 or if
        // the card's copy fails
        const bool lean = secf.s.sync == 1 && w3.lookOnlyState(secLean);
        if (!lean) w3.syncHostAll();
        const double msSync = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts).count();
        secf.lean = lean ? &secLean : nullptr;
        secf.process(w3, w3.simulatedTime(), msSync);
        secf.lean = nullptr;
        if (secRef.on) {   // --sec verify=1: the same call on the full copy of the same state
            const auto tr = std::chrono::steady_clock::now();
            w3.syncHostAll();
            secRef.process(w3, w3.simulatedTime(), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr).count());
        }
    };
    std::ofstream frames(out / "frames.txt", std::ios::trunc);
    {
        std::string hdr = Water3DSetup::frameRecordHeader();
        hdr.pop_back();
        frames << hdr << " set_lps applied_lps delivered_L requested_L inside_L out_L lost_L chamber_L in_solids level_top_mm level_count_mm"
                         " jet_x_mm jet_n front_x_mm rms_host_m_s max_host_m_s dye_in dye_out dye_lost dye_inside"
               << (cfg.water3DRigAirMM > 0.0f ? " spilled_L top_mm top_trough_mm top_out_L" : "") << "\n";   // --rig-air-mm (2026-11-30; top_out_L 2026-12-01)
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
    // plan step 50 (2026-12-01, output only): --jet-dump 1 (the jets' particles, x < 120 mm and 4 mm over the floor and up, in a window of frames) and --rig-wake 1 (the
    // channel's wake probes of step 10 in the rig's axes: the cross-flow w 30 mm past each plate's downstream end, at the tip and
    // 6 mm further into the gap, over 2 x 2 cells (x, z) and the water's depth; plus the depth-averaged u along lines 10 and 20 mm
    // off each plate's wall from its pin to 200 mm behind it, for the time-mean recirculation)
    std::ofstream jetBin, wakeCsv;
    long long jetDumped = 0, jetFramesDumped = 0;
    // --sheet-diag 1 (2026-12-02, plan step 31, output only): per frame, the water ahead of the body (the strips past RIG_BODY's
    // body front, inside the trough) by the depth of its column (particles counted up from the floor to the first empty cell):
    // under half a cell (the film model's), half a cell to 2 mm, 2 mm and more, and the particles above a column's first gap
    // (airborne); OUT/sheet_diag.csv
    std::vector<int> sheetCells;
    std::ofstream sheetCsv;
    if (o.sheetDiag) {
        sheetCells.assign((std::size_t)nx * ny * nz, 0);
        sheetCsv.open(out / "sheet_diag.csv", std::ios::trunc);
        sheetCsv << "t_s,body_mm,film_ml,half_to_2mm_ml,deep_ml,airborne_ml,film_columns\n";
    }
    if (o.jetDump) {
        jetBin.open(out / "jet_particles.bin", std::ios::binary | std::ios::trunc);
        for (int q = 0; q < holes; ++q) {
            const MACWater3D::EmitterSpec& es = w3.emitterSpec(q);
            const MACWater3D::EmitterReport er = w3.emitterReport(q);
            std::printf("RIG_JETMETA hole=%d y_mm=%.3f z_mm=%.3f d_jet_mm=%.3f area_mm2=%.3f flow_lps=%.6f u0_m_s=%.5f window_s=%.3f,%.3f\n", q,
                        1000.0 * es.center.y, 1000.0 * es.center.z, 1000.0 * es.diameter, 1.0e6 * er.area, 1000.0 * es.flowRate,
                        er.area > 0.0 ? (double)es.flowRate / er.area : 0.0, o.jetFrom, o.jetTo);
        }
    }
    struct WakeProbeR { char name; double x, z1, z2; };
    struct WakeLineR { char name; double off; int k, i0, i1; };
    std::vector<WakeProbeR> wProbes;
    std::vector<WakeLineR> wLines;
    if (o.rigWake) {
        const double xEnd = xWeir - 0.002;
        for (const Water3DSetup::RigPlate& pl : Water3DSetup::rigPlates(cfg, tank)) {
            const double tx = pl.foot.x + pl.length * pl.dir.x, tz = pl.foot.z + pl.length * pl.dir.z;
            const double sgn = pl.backWall ? -1.0 : 1.0;   // into the gap, away from the plate's wall
            wProbes.push_back(WakeProbeR{pl.name[0], std::max((double)pl.foot.x, tx) + 0.030, tz, tz + sgn * 0.006});
            for (double off : {0.010, 0.020}) {
                const double zl = pl.backWall ? (double)tank.z - off : off;
                WakeLineR L{pl.name[0], off, (int)std::floor((zl + origin.z) / w3.dx), (int)std::floor((pl.foot.x + origin.x) / w3.dx),
                            (int)std::floor((std::min(xEnd, (double)pl.foot.x + 0.200) + origin.x) / w3.dx)};
                wLines.push_back(L);
            }
        }
        wakeCsv.open(out / "rig_wake.csv", std::ios::trunc);
        wakeCsv << "# probes (tank mm):";
        for (const WakeProbeR& p : wProbes) wakeCsv << " " << p.name << "@x" << 1000.0 * p.x << "_z" << 1000.0 * p.z1 << "," << 1000.0 * p.z2;
        wakeCsv << "\n# lines: plate off_mm k i0 i1 (cell centre x = (i + 0.5) dx - origin.x):";
        for (const WakeLineR& L : wLines) wakeCsv << " " << L.name << "," << 1000.0 * L.off << "," << L.k << "," << L.i0 << "," << L.i1;
        wakeCsv << "\n# dx_m=" << w3.dx << " origin_x_m=" << origin.x << " origin_z_m=" << origin.z << "\nt";
        for (const WakeProbeR& p : wProbes) wakeCsv << ",w1_" << p.name << ",w2_" << p.name;
        for (const WakeLineR& L : wLines) for (int i = L.i0; i <= L.i1; ++i) wakeCsv << ",u_" << L.name << (int)std::lround(1000.0 * L.off) << "_" << i;
        wakeCsv << "\n";
    }
    auto wakeRow = [&](double t) {   // the grid as the last step left it (copied to the host)
        w3.syncHostAll();
        auto idxW = [&](int i, int j, int k) { return (std::size_t)i + (std::size_t)nx * ((std::size_t)j + (std::size_t)ny * k); };        // MACWater3D's w layout
        auto idxU = [&](int i, int j, int k) { return (std::size_t)i + (std::size_t)(nx + 1) * ((std::size_t)j + (std::size_t)ny * k); };  // and u's
        auto water = [&](int I, int J, int K) {
            const std::size_t c = (std::size_t)I + (std::size_t)nx * ((std::size_t)J + (std::size_t)ny * K);
            return c < w3.liquid.size() && w3.liquid[c] && !(c < w3.solid.size() && w3.solid[c]);
        };
        auto wAt = [&](double x, double z) {
            const int i0 = (int)std::floor((x + origin.x) / w3.dx - 0.5), k0 = (int)std::floor((z + origin.z) / w3.dx - 0.5);
            double sum = 0.0; long long c = 0;
            for (int dk = 0; dk < 2; ++dk)
                for (int di = 0; di < 2; ++di) {
                    const int I = std::clamp(i0 + di, bt, nx - bt - 1), K = std::clamp(k0 + dk, bt, nz - bt - 1);
                    for (int J = bt; J < ny - bt; ++J) {
                        if (!water(I, J, K)) continue;
                        sum += 0.5 * ((double)w3.w[idxW(I, J, K)] + (double)w3.w[idxW(I, J, K + 1)]); ++c;
                    }
                }
            return c ? sum / (double)c : 0.0;
        };
        auto uCol = [&](int I, int K) {
            double sum = 0.0; long long c = 0;
            for (int J = bt; J < ny - bt; ++J) {
                if (!water(I, J, K)) continue;
                sum += 0.5 * ((double)w3.u[idxU(I, J, K)] + (double)w3.u[idxU(I + 1, J, K)]); ++c;
            }
            return c ? sum / (double)c : 0.0;
        };
        char b[64];
        std::snprintf(b, sizeof(b), "%.5f", t);
        wakeCsv << b;
        for (const WakeProbeR& p : wProbes) { std::snprintf(b, sizeof(b), ",%.6e,%.6e", wAt(p.x, p.z1), wAt(p.x, p.z2)); wakeCsv << b; }
        for (const WakeLineR& L : wLines)
            for (int i = L.i0; i <= L.i1; ++i) { std::snprintf(b, sizeof(b), ",%.6e", uCol(std::clamp(i, bt, nx - bt - 1), std::clamp(L.k, bt, nz - bt - 1))); wakeCsv << b; }
        wakeCsv << "\n";
    };
    // plan step 61 (2026-12-01, output only): --rig-section X,... (the grid velocity at the cell centres of the plane through
    // x = X mm: per cell the time mean and the time rms of u, and the means of v, w and of v'^2 + w'^2, over the frames from
    // --section-from; a cell counts in a frame when it is water, not a solid, at least half open and has water above it, so the
    // surface row is left out), --rig-level-profile 1 (per cell column along x: the median over z, 10 mm off the side walls, of
    // the columns' top particle + a quarter cell, time-averaged), --rig-slice Y (the plane y = Y mm, x up to 300 mm: time-mean u, w)
    struct SectionAcc { float xmm; int i; std::vector<double> n, su, su2, sv, sw, svw2; long long frames = 0; };
    std::vector<SectionAcc> sections;
    for (float xs : o.sectionX) {
        SectionAcc a;
        a.xmm = xs;
        a.i = std::clamp((int)std::floor((0.001 * xs + origin.x) / w3.dx), bt, nx - bt - 1);
        const std::size_t m = (std::size_t)ny * nz;
        a.n.assign(m, 0.0); a.su.assign(m, 0.0); a.su2.assign(m, 0.0); a.sv.assign(m, 0.0); a.sw.assign(m, 0.0); a.svw2.assign(m, 0.0);
        sections.push_back(a);
    }
    std::vector<double> lpSum((std::size_t)nx, 0.0), lpN((std::size_t)nx, 0.0);
    long long lpFrames = 0;
    const int sliceJ = o.sliceY >= 0.0f ? std::clamp((int)std::floor((0.001 * o.sliceY + origin.y) / w3.dx), bt, ny - bt - 1) : -1;
    const int sliceI1 = std::clamp((int)std::floor((0.300 + origin.x) / w3.dx), bt, nx - bt - 1);
    std::vector<double> slN((std::size_t)nx * nz, 0.0), slU((std::size_t)nx * nz, 0.0), slW((std::size_t)nx * nz, 0.0);
    long long slFrames = 0;
    auto measureRow = [&](double t) {   // the grid as the last step left it (copied to the host)
        if (t < (double)o.sectionFrom - 1.0e-9) return;
        if (!sections.empty() || sliceJ >= 0) w3.syncHostAll();
        const std::vector<float>& openF = w3.cellOpenFractions();
        auto cellId = [&](int i, int j, int k) { return (std::size_t)i + (std::size_t)nx * ((std::size_t)j + (std::size_t)ny * k); };
        auto waterCell = [&](int i, int j, int k) {
            const std::size_t c = cellId(i, j, k);
            if (c >= w3.liquid.size() || !w3.liquid[c] || (c < w3.solid.size() && w3.solid[c])) return false;
            if (openF.size() == w3.liquid.size() && openF[c] < 0.5f) return false;
            return j + 1 < ny && w3.liquid[cellId(i, j + 1, k)] != 0;   // not the surface row
        };
        auto U = [&](int i, int j, int k) { return 0.5 * ((double)w3.u[(std::size_t)i + (std::size_t)(nx + 1) * ((std::size_t)j + (std::size_t)ny * k)]
                                                         + (double)w3.u[(std::size_t)(i + 1) + (std::size_t)(nx + 1) * ((std::size_t)j + (std::size_t)ny * k)]); };
        auto V = [&](int i, int j, int k) { return 0.5 * ((double)w3.v[(std::size_t)i + (std::size_t)nx * ((std::size_t)j + (std::size_t)(ny + 1) * k)]
                                                         + (double)w3.v[(std::size_t)i + (std::size_t)nx * ((std::size_t)(j + 1) + (std::size_t)(ny + 1) * k)]); };
        auto Wc = [&](int i, int j, int k) { return 0.5 * ((double)w3.w[cellId(i, j, k)] + (double)w3.w[(std::size_t)i + (std::size_t)nx * ((std::size_t)j + (std::size_t)ny * (k + 1))]); };
        for (SectionAcc& a : sections) {
            ++a.frames;
            for (int k = bt; k < nz - bt; ++k)
                for (int j = bt; j < ny - bt; ++j) {
                    if (!waterCell(a.i, j, k)) continue;
                    const std::size_t q = (std::size_t)j + (std::size_t)ny * k;
                    const double u = U(a.i, j, k), v = V(a.i, j, k), wv = Wc(a.i, j, k);
                    a.n[q] += 1.0; a.su[q] += u; a.su2[q] += u * u; a.sv[q] += v; a.sw[q] += wv; a.svw2[q] += v * v + wv * wv;
                }
        }
        if (sliceJ >= 0) {
            ++slFrames;
            for (int k = bt; k < nz - bt; ++k)
                for (int i = bt; i <= sliceI1; ++i) {
                    if (!waterCell(i, sliceJ, k)) continue;
                    const std::size_t q = (std::size_t)i + (std::size_t)nx * k;
                    slN[q] += 1.0; slU[q] += U(i, sliceJ, k); slW[q] += Wc(i, sliceJ, k);
                }
        }
        if (o.levelProfile) {
            ++lpFrames;
            std::vector<float> tops;
            for (int i = bt; i < nx - bt; ++i) {
                if ((double)(i + 0.5) * w3.dx - origin.x >= xWeir) break;
                tops.clear();
                for (int k = wk0; k <= wk1; ++k) { const float tp = colTop[(std::size_t)i + (std::size_t)nx * k]; if (tp >= 0.0f) tops.push_back(tp); }
                if (tops.size() * 2 <= (std::size_t)(wk1 - wk0 + 1)) continue;   // more than half of the columns wet
                std::nth_element(tops.begin(), tops.begin() + tops.size() / 2, tops.end());
                lpSum[(std::size_t)i] += (double)tops[tops.size() / 2] + 0.25 * w3.dx;   // colTop holds tank metres
                lpN[(std::size_t)i] += 1.0;
            }
        }
    };
    // plan step 62 (2026-12-01, output only): --dye-probe 1 (per frame, the dye through the depth over the 2 x 2 water cells of each
    // plate's wake probe, metres of full dye, per colour: OUT/rig_dye_probes.csv) and --dye-map-every N (every N-th frame: the top
    // view's dye, metres of full dye through the depth, per colour, for x up to 360 mm: OUT/dyemap/top_NNNNNN.npy float16
    // [colour][z][x]; and the haze of the whole trough's top view: OUT/rig_dye_haze.csv, opacity 1 - exp(-120.4 x metres of full
    // dye), the pictures' rule: 10 mm of full dye covers 70 %)
    std::ofstream dyeProbeCsv, dyeHazeCsv;
    struct DyeProbeR { char name; double x, z1, z2; };
    std::vector<DyeProbeR> dyeProbes;
    if (o.dyeProbe || o.dyeMapEvery > 0) {
        for (const Water3DSetup::RigPlate& pl : Water3DSetup::rigPlates(cfg, tank)) {
            const double tx = pl.foot.x + pl.length * pl.dir.x, tz = pl.foot.z + pl.length * pl.dir.z;
            dyeProbes.push_back(DyeProbeR{pl.name[0], std::max((double)pl.foot.x, tx) + 0.030, tz, tz + (pl.backWall ? -0.006 : 0.006)});
        }
        if (o.dyeProbe) {
            dyeProbeCsv.open(out / "rig_dye_probes.csv", std::ios::trunc);
            dyeProbeCsv << "# metres of full dye through the depth over the 2 x 2 water cells at the wake probes (x, z1 / z2 tank m); per colour 0 1 2\nt";
            for (const DyeProbeR& p : dyeProbes) for (int z = 1; z <= 2; ++z) for (int c = 0; c < 3; ++c) dyeProbeCsv << ",d" << z << "_" << p.name << "_c" << c;
            dyeProbeCsv << "\n";
        }
        if (o.dyeMapEvery > 0) {
            fs::create_directories(out / "dyemap", ec);
            dyeHazeCsv.open(out / "rig_dye_haze.csv", std::ios::trunc);
            dyeHazeCsv << "# share of the trough's top view (x 0-500 mm) with opacity over 0.1 / 0.3 / 0.5 (all colours), mean opacity; per colour the share over 0.3\n"
                          "t,frame,haze01,haze03,haze05,mean_opacity,haze03_c0,haze03_c1,haze03_c2,dye_m3_c0,dye_m3_c1,dye_m3_c2\n";
        }
    }
    auto dyeRow = [&](double t, int frame) {
        if (!w3.dyeActive()) return;
        const std::vector<float>& D = w3.dyeField();
        const int fx = w3.dyeNx(), fy = w3.dyeNy(), fz = w3.dyeNz(), f = w3.dyeFactorClamped();
        if (D.size() != (std::size_t)3 * fx * fy * fz || fx <= 0) return;
        const double hD = w3.dyeCellSize();
        auto at = [&](int i, int j, int k, int c) { return (double)D[(std::size_t)3 * ((std::size_t)i + (std::size_t)fx * ((std::size_t)j + (std::size_t)fy * k)) + c]; };
        if (o.dyeProbe && dyeProbeCsv.is_open()) {
            char b[64];
            std::snprintf(b, sizeof(b), "%.5f", t);
            dyeProbeCsv << b;
            for (const DyeProbeR& p : dyeProbes)
                for (int z = 1; z <= 2; ++z) {
                    const double zz = z == 1 ? p.z1 : p.z2;
                    const int i0 = (int)std::floor((p.x + origin.x) / hD) - f, k0 = (int)std::floor((zz + origin.z) / hD) - f;
                    for (int c = 0; c < 3; ++c) {
                        double sum = 0.0;
                        for (int k = std::max(0, k0); k < std::min(fz, k0 + 2 * f); ++k)
                            for (int i = std::max(0, i0); i < std::min(fx, i0 + 2 * f); ++i)
                                for (int j = 0; j < fy; ++j) sum += at(i, j, k, c);
                        std::snprintf(b, sizeof(b), ",%.6e", sum * hD / (double)(4 * f * f));
                        dyeProbeCsv << b;
                    }
                }
            dyeProbeCsv << "\n";
        }
        if (o.dyeMapEvery > 0 && frame % o.dyeMapEvery == 0) {
            const int iEnd = std::min(fx, (int)std::floor((0.360 + origin.x) / hD) + 1);
            const int iWeir = std::min(fx, (int)std::floor((xWeir + origin.x) / hD));
            const int iIn = std::max(0, (int)std::ceil(origin.x / hD)), kIn0 = std::max(0, (int)std::ceil(origin.z / hD)), kIn1 = std::min(fz, (int)std::floor((origin.z + tank.z) / hD));
            std::vector<uint16_t> top((std::size_t)3 * fz * iEnd, 0);
            long long n01 = 0, n03 = 0, n05 = 0, nAll = 0, n03c[3] = {0, 0, 0};
            double sumA = 0.0, m3[3] = {0, 0, 0};
            for (int k = 0; k < fz; ++k)
                for (int i = 0; i < fx; ++i) {
                    double col[3] = {0, 0, 0};
                    for (int j = 0; j < fy; ++j) for (int c = 0; c < 3; ++c) col[c] += at(i, j, k, c);
                    for (int c = 0; c < 3; ++c) { col[c] *= hD; m3[c] += col[c] * hD * hD; }
                    if (i < iEnd) for (int c = 0; c < 3; ++c) top[(std::size_t)c * fz * iEnd + (std::size_t)k * iEnd + i] = truth::toHalf((float)col[c]);
                    if (i >= iIn && i < iWeir && k >= kIn0 && k < kIn1) {
                        const double a = 1.0 - std::exp(-120.4 * (col[0] + col[1] + col[2]));
                        ++nAll; sumA += a; if (a > 0.1) ++n01; if (a > 0.3) ++n03; if (a > 0.5) ++n05;
                        for (int c = 0; c < 3; ++c) if (1.0 - std::exp(-120.4 * col[c]) > 0.3) ++n03c[c];
                    }
                }
            char fn[64];
            std::snprintf(fn, sizeof(fn), "top_%06d.npy", frame);
            std::ofstream nf(out / "dyemap" / fn, std::ios::binary | std::ios::trunc);
            char hdr[256];
            int hl = std::snprintf(hdr, sizeof(hdr), "{'descr': '<f2', 'fortran_order': False, 'shape': (3, %d, %d), }", fz, iEnd);
            std::string h(hdr, (std::size_t)hl);
            while ((h.size() + 11) % 64 != 0) h += ' ';
            h += '\n';
            const uint16_t hlen = (uint16_t)h.size();
            nf.write("\x93NUMPY\x01\x00", 8); nf.write((const char*)&hlen, 2); nf.write(h.data(), (std::streamsize)h.size());
            nf.write((const char*)top.data(), (std::streamsize)(top.size() * 2));
            if (dyeHazeCsv.is_open()) {
                const double N = nAll > 0 ? (double)nAll : 1.0;
                char row[320];
                std::snprintf(row, sizeof(row), "%.4f,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.6e,%.6e,%.6e\n", t, frame, n01 / N, n03 / N, n05 / N, sumA / N,
                              n03c[0] / N, n03c[1] / N, n03c[2] / N, m3[0], m3[1], m3[2]);
                dyeHazeCsv << row;
                dyeHazeCsv.flush();
            }
        }
    };
    // how jet-like the flow still is just before plate A (x 110-130 mm): the mean u per (y, z) cell column over the run's last 5 s
    std::vector<double> mixU((std::size_t)ny * nz, 0.0), mixN((std::size_t)ny * nz, 0.0);
    // which solid a particle inside the solids is in (the last frame), and how deep the deepest is (all frames)
    std::vector<MACWater3D::SolidSpec> rigSpecs = Water3DSetup::rigSolids(cfg, tank, false);
    rigSpecs.insert(rigSpecs.end(), straightSpecs.begin(), straightSpecs.end());   // --rig-straightener (step 61)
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
    // --ls-diag 1 (2026-12-02, plan step 30, output only): the level set of every frame, built from the frame's particles as a
    // step with --level-set builds it (w3.levelSetSnapshot; with the level set off it is a measurement only): its volume against
    // the particles', the water outside it (particles where it is positive: drops, sheets it does not resolve), its build time
    // on the card, and the height of its top surface per column in two windows (the jets' landing zone, x 8-100 mm under the
    // holes' lower edge; the calm pool, x 320-460 mm), OUT/ls_heights.bin (float32: per frame t, then per window
    // [k][i] heights in mm over the floor, NaN where dry or over the window), analysed on the Mac.
    std::ofstream lsTxt, lsBin;
    struct LsWin { const char* name; int i0, i1, k0, k1, jMax; };
    std::vector<LsWin> lsWins;
    double lsBuildMsSum = 0.0, lsBuildMsMax = 0.0, lsHostMs = 0.0, lsRatioMin = 1.0e9, lsRatioMax = -1.0e9, lsOutsideMaxMl = 0.0;
    long long lsFrames = 0;
    std::vector<float> lsPhi;
    if (o.lsDiag) {
        lsTxt.open(out / "ls_diag.txt", std::ios::trunc);
        lsTxt << "# frame t_s particles_L level_set_L ratio outside_ml outside_particles outside_trough_ml build_ms\n";
        lsBin.open(out / "ls_heights.bin", std::ios::binary | std::ios::trunc);
        const int btL = w3.effectiveBorderThickness();
        auto cellAt = [&](double mmTank, int n, double org) { return std::clamp((int)std::floor((org + 0.001 * mmTank) / w3.dx), btL, n - btL - 1); };
        const int jHoles = std::clamp((int)std::floor((origin.y + 0.036) / w3.dx), btL + 1, ny - btL - 1);   // under the holes' lower edge (38 mm)
        lsWins.push_back({"landing", cellAt(8, nx, origin.x), cellAt(100, nx, origin.x), cellAt(4, nz, origin.z), cellAt(96, nz, origin.z), jHoles});
        lsWins.push_back({"pool", cellAt(320, nx, origin.x), cellAt(460, nx, origin.x), cellAt(4, nz, origin.z), cellAt(96, nz, origin.z), ny - btL - 1});
        // header: "LSH1", dx (m), the floor's height (m, grid), window count, then per window i0 i1 k0 k1 jMax (grid cells)
        const char magic[4] = {'L', 'S', 'H', '1'};
        lsBin.write(magic, 4);
        const float hdr[2] = {(float)w3.dx, (float)(btL * w3.dx)};
        lsBin.write((const char*)hdr, sizeof(hdr));
        const int nw = (int)lsWins.size();
        lsBin.write((const char*)&nw, sizeof(int));
        for (const LsWin& wv : lsWins) { const int v[5] = {wv.i0, wv.i1, wv.k0, wv.k1, wv.jMax}; lsBin.write((const char*)v, sizeof(v)); }
    }
    auto lsDiagRow = [&](double t, int frame) {
        const auto h0 = std::chrono::steady_clock::now();
        float ms = 0.0f;
        double volLs = 0.0;
        if (!w3.levelSetSnapshot(&lsPhi, nullptr, nullptr, &ms, &volLs) || lsPhi.size() != (std::size_t)nx * ny * nz) {
            std::fprintf(stderr, "--ls-diag: no level set (the card backend is needed)\n");
            std::exit(1);
        }
        const auto h1 = std::chrono::steady_clock::now();
        w3.syncHostParticles();
        auto phiAt = [&](float x, float y, float z) {   // trilinear, cell-centred
            const float fx = x / w3.dx - 0.5f, fy = y / w3.dx - 0.5f, fz = z / w3.dx - 0.5f;
            const int i0 = std::clamp((int)std::floor(fx), 0, nx - 1), j0 = std::clamp((int)std::floor(fy), 0, ny - 1), k0 = std::clamp((int)std::floor(fz), 0, nz - 1);
            const int i1 = std::min(i0 + 1, nx - 1), j1 = std::min(j0 + 1, ny - 1), k1 = std::min(k0 + 1, nz - 1);
            const float tx = std::clamp(fx - i0, 0.0f, 1.0f), ty = std::clamp(fy - j0, 0.0f, 1.0f), tz = std::clamp(fz - k0, 0.0f, 1.0f);
            auto P = [&](int a, int b, int c) { return lsPhi[(std::size_t)a + (std::size_t)nx * ((std::size_t)b + (std::size_t)ny * c)]; };
            const float c00 = P(i0, j0, k0) + (P(i1, j0, k0) - P(i0, j0, k0)) * tx, c10 = P(i0, j1, k0) + (P(i1, j1, k0) - P(i0, j1, k0)) * tx;
            const float c01 = P(i0, j0, k1) + (P(i1, j0, k1) - P(i0, j0, k1)) * tx, c11 = P(i0, j1, k1) + (P(i1, j1, k1) - P(i0, j1, k1)) * tx;
            const float c0 = c00 + (c10 - c00) * ty, c1 = c01 + (c11 - c01) * ty;
            return c0 + (c1 - c0) * tz;
        };
        long long nLiq = 0, outside = 0, outsideTrough = 0;
        for (const MACWater3D::Particle& p : w3.particles) {
            if (p.phase == MACWater3D::kPhaseAir || p.age < 0.0f) continue;
            ++nLiq;
            if (phiAt(p.x, p.y, p.z) > 0.0f) { ++outside; if (p.x - origin.x < xWeir) ++outsideTrough; }
        }
        const double partL = 1000.0 * (double)nLiq * Vp, lsL = 1000.0 * volLs;
        const double ratio = partL > 0.0 ? lsL / partL : 1.0;
        const double outMl = 1.0e6 * (double)outside * Vp, outTroughMl = 1.0e6 * (double)outsideTrough * Vp;
        if (partL > 0.05) { lsRatioMin = std::min(lsRatioMin, ratio); lsRatioMax = std::max(lsRatioMax, ratio); }   // over 50 mL of water
        lsOutsideMaxMl = std::max(lsOutsideMaxMl, outMl);
        lsBuildMsSum += ms; lsBuildMsMax = std::max(lsBuildMsMax, (double)ms); ++lsFrames;
        char row[256];
        std::snprintf(row, sizeof(row), "%d %.4f %.6f %.6f %.5f %.3f %lld %.3f %.3f\n", frame, t, partL, lsL, ratio, outMl, outside, outTroughMl, ms);
        lsTxt << row;
        lsTxt.flush();
        // the top surface's height per column of each window
        const float tf = (float)t;
        lsBin.write((const char*)&tf, sizeof(float));
        const int btL = w3.effectiveBorderThickness();
        for (const LsWin& wv : lsWins) {
            std::vector<float> hgt;
            hgt.reserve((std::size_t)(wv.i1 - wv.i0 + 1) * (wv.k1 - wv.k0 + 1));
            for (int k = wv.k0; k <= wv.k1; ++k)
                for (int i = wv.i0; i <= wv.i1; ++i) {
                    auto P = [&](int j) { return lsPhi[(std::size_t)i + (std::size_t)nx * ((std::size_t)j + (std::size_t)ny * k)]; };
                    float h = std::numeric_limits<float>::quiet_NaN();
                    if (P(wv.jMax) >= 0.0f) {   // water over the window's top: NaN
                        for (int j = wv.jMax - 1; j >= btL; --j) {
                            const float a = P(j), b = P(j + 1);
                            if (a < 0.0f) {
                                const double y = (j + 0.5) * w3.dx + w3.dx * (double)(-a) / std::max(1.0e-12, (double)(b - a));
                                h = (float)(1000.0 * (y - btL * w3.dx));
                                break;
                            }
                        }
                    }
                    hgt.push_back(h);
                }
            lsBin.write((const char*)hgt.data(), (std::streamsize)(hgt.size() * sizeof(float)));
        }
        lsBin.flush();
        lsHostMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - h1).count() +
                    std::chrono::duration<double, std::milli>(h1 - h0).count();
        (void)frame;
    };
    const auto wall0 = std::chrono::steady_clock::now();

    auto takeFrame = [&](int frame) {
        // --secondary-full 1: brought up to the frame's time first (with --sec every=N the last call may lie a few steps back)
        if (secf.on && frame > 0 && secf.tLast < w3.simulatedTime() - 1.0e-12) secfRun();
        maxTimeError = std::max(maxTimeError, std::fabs(w3.simulatedTime() - clock.frameTime(frame)));
        std::string line = Water3DSetup::frameRecordLine(w3, clock, frame);
        line.pop_back();
        double delivered = 0.0, requested = 0.0;
        for (int q = 0; q < holes; ++q) { const MACWater3D::EmitterReport r = w3.emitterReport(q); delivered += r.delivered; requested += r.requested; }
        const double outL = 1000.0 * (double)w3.stats().particlesLeftDomain * Vp;
        const double spilledL = 1000.0 * (double)w3.particlesSpilledRim * Vp;   // --rig-air-mm: over the rim (0 otherwise)
        const double topOutL = 1000.0 * (double)w3.particlesLeftTop * Vp;      // --rig-air-mm: out of the open top (2026-12-01)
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
            if (o.sheetDiag) ++sheetCells[(std::size_t)i + (std::size_t)nx * ((std::size_t)j + (std::size_t)ny * k)];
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
            if (o.sheetDiag && sheetCsv.is_open()) {   // plan step 31, output only
                const int jb = std::max(1, w3.params.borderThickness);
                double film = 0.0, mid = 0.0, deep = 0.0, air = 0.0;
                long long filmCols = 0;
                for (int k = 0; k < nz; ++k)
                    for (int i = 0; i < nx; ++i) {
                        const double xt = (i + 0.5) * (double)w3.dx - origin.x;
                        if (xt >= xWeir || (int)std::floor(xt / w3.dx) <= last || xt < 0.0) continue;
                        long long col = 0, all = 0;
                        bool connected = true;
                        for (int j = jb; j < ny; ++j) {
                            const int c = sheetCells[(std::size_t)i + (std::size_t)nx * ((std::size_t)j + (std::size_t)ny * k)];
                            all += c;
                            if (connected && c > 0) col += c; else connected = false;
                        }
                        const double depth = (double)col * Vp / ((double)w3.dx * w3.dx);
                        const double ml = 1.0e6 * (double)col * Vp;
                        if (col > 0 && depth < 0.5 * w3.dx) { film += ml; ++filmCols; }
                        else if (col > 0 && depth < 0.002) mid += ml;
                        else deep += ml;
                        air += 1.0e6 * (double)(all - col) * Vp;
                    }
                char sb[256];
                std::snprintf(sb, sizeof(sb), "%.4f,%.1f,%.3f,%.3f,%.3f,%.3f,%lld\n", w3.simulatedTime(), 1000.0 * bodyX, film, mid, deep, air, filmCols);
                sheetCsv << sb;
                sheetCsv.flush();
                std::fill(sheetCells.begin(), sheetCells.end(), 0);
            }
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
        const double lost = 1000.0 * delivered - (inside - clock.startLitres) - outL - spilledL - topOutL;   // start full: the water at the start counts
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
        if (cfg.water3DRigAirMM > 0.0f) { char air[128]; std::snprintf(air, sizeof(air), " %.6f %.2f %.2f %.6f", spilledL, 1000.0 * topY, 1000.0 * topTroughY, topOutL); frames << air; }
        frames << "\n";
        frames.flush();
        if (o.jetDump && jetBin.is_open() && t >= (double)o.jetFrom - 1.0e-9 && t <= (double)o.jetTo + 1.0e-9) {   // plan step 50, output only
            for (const MACWater3D::Particle& p : w3.particles) {
                if (p.phase == MACWater3D::kPhaseAir) continue;
                const float x = p.x - origin.x, y = p.y - origin.y, z = p.z - origin.z;
                if (x > 0.120f || y < 0.004f) continue;
                const float rec[7] = {(float)t, x, y, z, p.u, p.v, p.w};
                jetBin.write((const char*)rec, sizeof(rec));
                ++jetDumped;
            }
            ++jetFramesDumped;
        }
        if (o.rigWake && wakeCsv.is_open()) wakeRow(t);   // plan step 50, output only
        if (!sections.empty() || o.levelProfile || sliceJ >= 0) measureRow(t);   // plan step 61, output only
        if (o.dyeProbe || o.dyeMapEvery > 0) dyeRow(t, frame);   // plan step 62, output only
        if (o.lsDiag) lsDiagRow(t, frame);   // plan step 30, output only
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
            if (secf.on) {   // --secondary-full 1: the look-only particles over both views (bubbles cyan, surface bubbles white, drops orange)
                for (const secfull::System::Row& rw : secf.rows(w3.simulatedTime())) {
                    const float cr = rw.kind == 0 ? 0.0f : (rw.kind == 1 ? 255.0f : 255.0f), cg = rw.kind == 0 ? 230.0f : (rw.kind == 1 ? 255.0f : 160.0f),
                                cb = rw.kind == 0 ? 255.0f : (rw.kind == 1 ? 255.0f : 0.0f);
                    const int ix = (int)std::floor(rw.x / w3.dx * S);
                    const int iy = H1 - 1 - (int)std::floor(rw.y / w3.dx * S), iz = H1 + gap + H2 - 1 - (int)std::floor(rw.z / w3.dx * S);
                    for (int b = 0; b < 2; ++b)
                        for (int a = 0; a < 2; ++a) {
                            if (ix + a >= 0 && ix + a < W && iy - b >= 0 && iy - b < H1) put(ix + a, iy - b, cr, cg, cb);
                            if (ix + a >= 0 && ix + a < W && iz - b >= H1 + gap && iz - b < H) put(ix + a, iz - b, cr, cg, cb);
                        }
                }
            }
            char name[64];
            std::snprintf(name, sizeof(name), "frame_%06d.png", frame);
            if (writePng(out / "pictures" / name, W, H, img)) ++pictureFiles;
        }
        if (secf.on) secf.frameRow(w3, frame, w3.simulatedTime());   // --secondary-full 1: the frame's row of secondary_full.csv
        if (secRef.on) secRef.frameRow(w3, frame, w3.simulatedTime());   // --sec verify=1
    };

    // --fast-diag V (2026-12-02, plan step 55): after a step whose fastest particle or face is faster than V m/s, where the
    // fastest particles are (from the inlet wall, the floor and the near glass; the distance to the nearest SDF solid),
    // their velocity, the grid's velocity there, their APIC term x dx, their cell (0 air, 1 interior, 2 surface) and how many
    // particles share it, and the fastest face.  Output only: the host copy is read, the step is not changed.
    int fastDiagLines = 0;
    long long stepRuleSteps = 0, stepRuleOther = 0;   // 2026-12-02 (item 2): RIG_STEPRULE
    double stepRuleOtherMax = 0.0, stepRuleRatioMax = 0.0, stepRuleDtMin = 1.0e30;
    auto fastDiagStep = [&]() {
        // The trigger is the fastest PARTICLE (Stats::maxParticleSpeed, kept by every step since 2026-12-03), as the help
        // says.  Before it was the fastest face anywhere, which the mirrored ghost faces behind the walls set off in most
        // steps, so the lines ran out (--fast-diag-max) before the real events.
        const float umax = w3.stats().maxParticleSpeed;
        if (std::isfinite(umax) && umax <= o.fastDiag) return;
        w3.syncHostAll();
        struct Fast { float s; std::size_t q; };
        std::vector<Fast> fast;
        for (std::size_t q = 0; q < w3.particles.size(); ++q) {
            const MACWater3D::Particle& p = w3.particles[q];
            if (p.phase == MACWater3D::kPhaseAir || p.age < 0.0f) continue;
            const float s = std::sqrt(p.u * p.u + p.v * p.v + p.w * p.w);
            if (!(s <= o.fastDiag)) fast.push_back({std::isfinite(s) ? s : 1.0e30f, q});
        }
        std::sort(fast.begin(), fast.end(), [](const Fast& A, const Fast& B) { return A.s > B.s; });
        float fmax = 0.0f;
        int fAxis = -1;
        std::size_t fId = 0;
        const std::vector<float>* faces[3] = {&w3.u, &w3.v, &w3.w};
        for (int ax = 0; ax < 3; ++ax)
            for (std::size_t q = 0; q < faces[ax]->size(); ++q) {
                const float s = std::fabs((*faces[ax])[q]);
                if (!(s <= fmax)) { fmax = std::isfinite(s) ? s : 1.0e30f; fAxis = ax; fId = q; }
            }
        ++fastDiagLines;
        std::printf("FAST t=%.6f frame=%d step=%lld frame_dt_min_ms=%.4f umax=%.4g particles_over=%zu\n", w3.simulatedTime(), clock.nextFrame,
                    clock.stepsTotal, 1000.0 * clock.dtMinSeen, (double)umax, fast.size());
        if (fAxis >= 0) {
            const int sx = w3.nx + (fAxis == 0 ? 1 : 0), sy = w3.ny + (fAxis == 1 ? 1 : 0);
            const int fi = (int)(fId % (std::size_t)sx), fj = (int)((fId / (std::size_t)sx) % (std::size_t)sy), fk = (int)(fId / ((std::size_t)sx * sy));
            const double fx = (fi + (fAxis == 0 ? 0.0 : 0.5)) * w3.dx - origin.x, fy = (fj + (fAxis == 1 ? 0.0 : 0.5)) * w3.dx - origin.y;
            const double fz = (fk + (fAxis == 2 ? 0.0 : 0.5)) * w3.dx - origin.z;
            std::printf("FASTF axis=%d face=%d,%d,%d x=%.2f y=%.2f z=%.2f mm value=%.4g\n", fAxis, fi, fj, fk, 1000.0 * fx, 1000.0 * fy, 1000.0 * fz, (double)fmax);
        }
        for (std::size_t r = 0; r < fast.size() && r < 6; ++r) {
            const MACWater3D::Particle& p = w3.particles[fast[r].q];
            const float xt = p.x - origin.x, yf = p.y - origin.y, zt = p.z - origin.z;
            const int i = std::clamp((int)(p.x / w3.dx), 0, w3.nx - 1), j = std::clamp((int)(p.y / w3.dx), 0, w3.ny - 1), k = std::clamp((int)(p.z / w3.dx), 0, w3.nz - 1);
            const std::size_t c = (std::size_t)i + (std::size_t)w3.nx * ((std::size_t)j + (std::size_t)w3.ny * k);
            const bool liq = c < w3.liquid.size() && w3.liquid[c];
            const std::size_t a = c + (std::size_t)w3.nx;
            const bool above = j + 1 < w3.ny && a < w3.liquid.size() && (w3.liquid[a] || w3.solid[a]);
            const int state = !liq ? 0 : (above ? 1 : 2);
            int same = 0, block = 0, nbrLiquid = 0;   // block: particles in the 3 x 3 x 3 cells around it; nbrLiquid: liquid cells of its 26 neighbours
            for (const MACWater3D::Particle& p2 : w3.particles) {
                const int a2 = (int)(p2.x / w3.dx), b2 = (int)(p2.y / w3.dx), c2 = (int)(p2.z / w3.dx);
                if (a2 == i && b2 == j && c2 == k) ++same;
                if (std::abs(a2 - i) <= 1 && std::abs(b2 - j) <= 1 && std::abs(c2 - k) <= 1) ++block;
            }
            for (int dk = -1; dk <= 1; ++dk)
                for (int dj = -1; dj <= 1; ++dj)
                    for (int di = -1; di <= 1; ++di) {
                        if (!di && !dj && !dk) continue;
                        const int a2 = i + di, b2 = j + dj, c2 = k + dk;
                        if (a2 < 0 || b2 < 0 || c2 < 0 || a2 >= w3.nx || b2 >= w3.ny || c2 >= w3.nz) continue;
                        const std::size_t cc = (std::size_t)a2 + (std::size_t)w3.nx * ((std::size_t)b2 + (std::size_t)w3.ny * c2);
                        if (cc < w3.liquid.size() && w3.liquid[cc] && !(cc < w3.solid.size() && w3.solid[cc])) ++nbrLiquid;
                    }
            const float sd = w3.hasSdfSolids() ? w3.solidDistance({xt, yf, zt}) : -1.0f;
            float gu, gv, gw;
            secondary::System::velocityAt(w3, p.x, p.y, p.z, gu, gv, gw);
            const float cn = std::sqrt(p.c00 * p.c00 + p.c01 * p.c01 + p.c02 * p.c02 + p.c10 * p.c10 + p.c11 * p.c11 + p.c12 * p.c12 +
                                       p.c20 * p.c20 + p.c21 * p.c21 + p.c22 * p.c22) * w3.dx;
            std::printf("FASTP %zu x=%.2f y=%.2f z=%.2f mm u=%.3f v=%.3f w=%.3f s=%.4g grid=%.3f,%.3f,%.3f solid_mm=%.2f cell=%d,%d,%d state=%d same=%d block=%d nbr_liquid=%d apic_dx=%.3f age=%.4f\n",
                        r, 1000.0 * xt, 1000.0 * yf, 1000.0 * zt, p.u, p.v, p.w, (double)fast[r].s, gu, gv, gw, 1000.0 * sd, i, j, k, state, same, block, nbrLiquid, cn, p.age);
        }
        std::fflush(stdout);
    };
    // 2026-12-02 (plan step 55): the run stops when the card fails (the solver would go on with the CPU solver, hours per
    // frame at 1 mm) or when a frame needs more than --max-frame-steps steps (a collapsed time step)
    const bool cudaAtStart = w3.isCudaEnabled();
    bool runStopped = false;
    std::string stopReason;   // why a run stopped early (run.json "stopped"; 2026-12-03, bug scan P2-R1)
    // 2026-12-03: where a step's time goes (line RIG_TIMING; the solver's own stage timers, output only)
    struct StageSums { double step = 0, p2g = 0, visc = 0, project = 0, extrap = 0, advect = 0, reseed = 0, raster = 0, dye = 0, pressure = 0, iters = 0; long long n = 0; double stepMax = 0; } tsum;
    // 2026-12-03 (bug scan P2-S5): the fastest particle of EVERY step (Stats::maxParticleSpeed) against the speed the
    // inflow's energy allows, sqrt(U^2 + 2 g H): U the jets' speed at the holes (the largest set rate of the run), H the
    // highest still water source above the floor (the holes' top edge; the start level plus 15 mm of weir head when the
    // trough starts filled).  Steady inviscid flow cannot exceed it anywhere (Bernoulli); a first impact's thin ejecta can
    // for an instant, which a grid of this size cannot resolve.  Line RIG_SPEED (output only; a limit is the gate's).
    struct SpeedSums { double bound = 0, U = 0, H = 0, fastest = 0, fastestT = -1; long long over = 0, over15 = 0, steps = 0; double overFirstT = -1, overLastT = -1, last = 0;
                       double move = 0, moveT = -1; long long moveOver = 0, moveOver15 = 0; } spd;   // move: Stats::maxParticleMoveSpeed, how fast the water really went
    {
        double lpsMax = setLpsIntended;
        for (const Change& c : changes) if (c.lps >= 0.0f) lpsMax = std::max(lpsMax, (double)c.lps);
        spd.U = holeArea > 0.0 ? 0.001 * lpsMax / holeArea : 0.0;
        double top = 0.0;
        if (holes > 0) for (const Water3DSetup::RigHoleMM& h : Water3DSetup::rigHoles(cfg.water3DRigInlet, cfg.water3DRigHoleMM)) top = std::max(top, 0.001 * ((double)h.y + 0.5 * (double)h.d));
        const double startLevel = (cfg.water3DRigFillMM > 0.0f) ? std::max(0.001 * (double)cfg.water3DRigFillMM, cfg.water3DRigModeRunning == 2 ? crest : 0.0)
                                                              : (cfg.water3DRigModeRunning == 2 ? crest : 0.0);
        if (startLevel > 0.0) top = std::max(top, startLevel + 0.015);
        if (full) top = std::max(top, (double)tank.y);
        spd.H = top;
        spd.bound = std::sqrt(spd.U * spd.U + 2.0 * g * top);
    }
    if (w3.fault() != MACWater3D::Fault::None) {   // the set-up itself raised a fault (MACWater3D::fault)
        stopReason = std::string(MACWater3D::faultName(w3.fault())) + ": " + w3.faultMessage();
        std::printf("RUN_ERROR %s during the set-up; the run stops\n", stopReason.c_str());
        runStopped = true;
    }
    while (!runStopped && clock.nextFrame < clock.totalFrames) {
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
        if (!w3.dyeSources.empty()) {   // plan step 62: the plate ports' switches (the settings; syncRigDye applies them at the next step)
            const double tn = w3.simulatedTime();
            if (o.plateDyeStop >= 0.0f && !plateDyeStopDone && tn >= (double)o.plateDyeStop - 1.0e-9) {
                cfg.water3DRigPlateDyeOn = false;
                plateDyeStopDone = true;
                std::printf("RIG_CHANGE t=%.4f plate_dye=off\n", tn);
            }
            for (PlateDyeEvent& ev : plateDyeEvents) {
                if (ev.done || tn < ev.t - 1.0e-9) continue;
                cfg.water3DRigPlateDyeOn = true;
                for (int q = 0; q < 3; ++q) cfg.water3DRigPlateDyePlate[q] = q < (int)ev.mask.size() && ev.mask[(std::size_t)q] == '1';
                ev.done = true;
                std::printf("RIG_CHANGE t=%.4f plate_dye=%s\n", tn, ev.mask.c_str());
            }
        }
        if (clock.stepTowardsFrame(w3, cfg)) {
            if (o.fastDiag > 0.0f && fastDiagLines < o.fastDiagMax) fastDiagStep();
            {
                const MACWater3D::Stats& st = w3.stats();
                const SimStageTimings& tm = st.timings;
                tsum.step += st.lastStepMs; tsum.stepMax = std::max(tsum.stepMax, (double)st.lastStepMs);
                tsum.p2g += tm.particleToGridMs; tsum.visc += tm.diffuseVelocityMs; tsum.project += tm.projectMs; tsum.extrap += tm.extrapolateMs;
                tsum.advect += tm.advectParticlesMs + tm.gridToParticlesMs; tsum.reseed += tm.reseedMs; tsum.raster += tm.rasterizeMs;
                tsum.dye += w3.dyeLastStepMs; tsum.pressure += st.pressureMs; tsum.iters += st.pressureIters; ++tsum.n;
                const double fastestNow = (double)st.maxParticleSpeed;   // the step's fastest particle
                ++spd.steps;
                spd.last = fastestNow;
                const double moveNow = (double)w3.stats().maxParticleMoveSpeed;
                if (moveNow > spd.move) { spd.move = moveNow; spd.moveT = w3.simulatedTime(); }
                if (moveNow > spd.bound) ++spd.moveOver;
                if (moveNow > 1.15 * spd.bound) ++spd.moveOver15;
                // 2026-12-04 (X14): water moved 20 times faster than gravity and the jets can make it is a blown-up run, also
                // when the step rule followed the speed down (seen: 147 m/s with exit 0).  Not a physics limit: the bound is.
                if (spd.bound > 0.0 && moveNow > 20.0 * spd.bound && w3.fault() == MACWater3D::Fault::None) {
                    char msg[160];
                    std::snprintf(msg, sizeof msg, "the water moved at %.4g m/s, over 20 times the rig's energy bound of %.4g m/s", moveNow, spd.bound);
                    w3.raiseFault(MACWater3D::Fault::Diverged, msg);
                }
                if (fastestNow > spd.fastest) { spd.fastest = fastestNow; spd.fastestT = w3.simulatedTime(); }
                if (fastestNow > spd.bound) { ++spd.over; if (spd.overFirstT < 0.0) spd.overFirstT = w3.simulatedTime(); spd.overLastT = w3.simulatedTime(); }
                if (fastestNow > 1.15 * spd.bound) ++spd.over15;
            }
            {   // 2026-12-02 (rig leftovers item 2): steps whose fastest face anywhere is not a face that carries water
                const MACWater3D::Stats& st = w3.stats();
                ++stepRuleSteps;
                if (std::isfinite(st.maxSpeed) && st.maxSpeed > 1.1f * st.maxWaterFaceSpeed && st.maxSpeed > 0.05f) {
                    ++stepRuleOther;
                    stepRuleOtherMax = std::max(stepRuleOtherMax, (double)st.maxSpeed);
                    stepRuleRatioMax = std::max(stepRuleRatioMax, (double)st.maxSpeed / std::max(1.0e-6, (double)st.maxWaterFaceSpeed));
                }
                stepRuleDtMin = std::min(stepRuleDtMin, (double)st.dt);
            }
            if (w3.fault() != MACWater3D::Fault::None || (cudaAtStart && !w3.isCudaEnabled())) {
                // MACWater3D::fault (2026-12-03): non-finite values, a failed card, the card out of memory
                stopReason = (w3.fault() != MACWater3D::Fault::None) ? std::string(MACWater3D::faultName(w3.fault())) + ": " + w3.faultMessage() : "the card failed";
                std::printf("RUN_ERROR %s at t=%.6f s (frame %d, step %lld); the run stops\n", stopReason.c_str(), w3.simulatedTime(), clock.nextFrame, clock.stepsTotal);
                runStopped = true;
                break;
            }
            if (o.maxFrameSteps > 0 && clock.stepsThisFrame > o.maxFrameSteps) {
                std::printf("RUN_STALL frame %d needs more than %d steps (t=%.6f s, smallest step %.3g s, max speed %.4g m/s); the run stops\n",
                            clock.nextFrame, o.maxFrameSteps, w3.simulatedTime(), (double)clock.dtMinSeen, (double)w3.stats().maxSpeed);
                stopReason = "stalled: a frame needed more steps than --max-frame-steps";
                runStopped = true;
                break;
            }
            if (secf.on && secf.due()) secfRun();   // --secondary-full 1: after the step (every N-th with --sec every=N)
            continue;
        }
        takeFrame(clock.nextFrame);
        clock.frameTaken();
    }
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
    if (tsum.n > 0) {
        const double n = (double)tsum.n;
        std::printf("RIG_TIMING steps=%lld mean_ms: step=%.3f p2g=%.3f viscosity=%.3f projection=%.3f extrapolate_transfer=%.3f advect_sort=%.3f reseed=%.3f "
                    "raster=%.3f dye=%.3f | pressure_host_ms=%.3f projection_iters=%.2f step_max_ms=%.2f wall_per_step_ms=%.3f (wall includes frame output and checks)\n",
                    tsum.n, tsum.step / n, tsum.p2g / n, tsum.visc / n, tsum.project / n, tsum.extrap / n, tsum.advect / n, tsum.reseed / n, tsum.raster / n,
                    tsum.dye / n, tsum.pressure / n, tsum.iters / n, tsum.stepMax, 1000.0 * wall / n);
    }
    std::printf("RIG_STEPRULE water_faces_rule=%d steps=%lld steps_fastest_face_not_water=%lld (over 1.1 x the water faces' speed) "
                "their_fastest_m_s=%.4g ratio_max=%.4g smallest_step_ms=%.5g\n", w3.params.stepSpeedWaterFaces ? 1 : 0, stepRuleSteps,
                stepRuleOther, stepRuleOtherMax, stepRuleRatioMax, 1000.0 * stepRuleDtMin);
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
    if (secf.on) secf.finish(out, simT);   // --secondary-full 1: RIG_SECONDARY_FULL lines, secondary_full_bubbles.csv / _drops.csv
    if (secRef.on) {   // --sec verify=1: the reference copy's lines (prefixed) and tables in OUT/secverify
        std::printf("SECF_VERIFY reference (syncHostAll) follows; compare OUT/secondary_full*.csv with OUT/secverify/ (the ms column differs)\n");
        secRef.finish(out / "secverify", simT);
        const bool same = secRef.emittedD == secf.emittedD && secRef.spawned == secf.spawned && secRef.dropsMade == secf.dropsMade &&
                          secRef.popped == secf.popped && secRef.burst == secf.burst && secRef.airTotal == secf.airTotal;
        std::printf("SECF_VERIFY same_sizes_counts_air=%d bubbles=%lld/%lld drops=%lld/%lld air_m3=%.9e/%.9e\n", same ? 1 : 0, secf.spawned, secRef.spawned,
                    secf.dropsMade, secRef.dropsMade, secf.airTotal, secRef.airTotal);
    }
    if (o.lsDiag)   // plan step 30 (2026-12-02): the level set of the frames (output only)
        std::printf("RIG_LS frames=%lld build_ms_mean=%.3f build_ms_max=%.3f diag_ms_per_frame=%.1f volume_ratio_min=%.5f volume_ratio_max=%.5f "
                    "outside_ml_max=%.3f ghost=%d mask=%d kernel_spacings=%.2f radius_spacings=%.2f files=ls_diag.txt,ls_heights.bin\n",
                    lsFrames, lsFrames ? lsBuildMsSum / lsFrames : 0.0, lsBuildMsMax, lsFrames ? lsHostMs / lsFrames : 0.0,
                    lsRatioMin < 1.0e8 ? lsRatioMin : 0.0, lsRatioMax > -1.0e8 ? lsRatioMax : 0.0, lsOutsideMaxMl,
                    w3.params.levelSetGhost ? 1 : 0, w3.params.levelSetMask ? 1 : 0, w3.params.levelSetKernel, w3.params.levelSetRadius);
    if (rtw.on && rtw.surfaceLs) std::printf("RIG_SURFACE_LS last_frame_particles_outside=%lld (drawn as spheres)\n", rtw.lsUnresolvedLast);
    if (rtw.on) {
        rtw.stopReason = stopReason;   // 2026-12-03 (bug scan P2-R1): a stopped run is not "complete"
        rtw.writeRunJson(o, w3, cfg, opts, clock, !runStopped);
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
    const double outL = 1000.0 * (double)w3.stats().particlesLeftDomain * Vp + 1000.0 * (double)(w3.particlesSpilledRim + w3.particlesLeftTop) * Vp;   // + over the rim, out of the top (--rig-air-mm)
    if (cfg.water3DRigAirMM > 0.0f)   // the setting (--rig-air-mm or --set RIG_AIR_MM), not the tool's own option (2026-12-04)
        std::printf("RIG_AIR air_mm=%.1f grid=%dx%dx%d cells=%lld spilled_L=%.6f top_out_L=%.6f out_notch_L=%.6f (out_L below = notch + spilled + top)\n", cfg.water3DRigAirMM, w3.nx, w3.ny, w3.nz,
                    (long long)w3.nx * w3.ny * w3.nz, 1000.0 * (double)w3.particlesSpilledRim * Vp, 1000.0 * (double)w3.particlesLeftTop * Vp,
                    1000.0 * (double)w3.stats().particlesLeftDomain * Vp);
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
                // from the water the trough starts with (2026-12-04, bug scan D5: a 40 mm start was estimated as a dry one)
                setLps > 0 ? std::max(0.0, fillVolume - 0.001 * clock.startLitres) / (0.001 * setLps) + 0.5 * Water3DSetup::kChannelRampS : 0.0);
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
                h = std::max(0.0, std::pow(std::max(0.0, q) / (cd * (2.0 / 3.0) * std::sqrt(2.0 * g) * (notchW + kb)), 2.0 / 3.0) - 0.0009);
            }
            return h;
        };
        // 2026-12-04 (work list X5): fewer than two frames in the window measure no outflow; the line said out_lps 0 and a formula
        // head of -0.9 mm then (the formula's kh with no flow).  Now the line says the window is too short; the head is never below 0.
        if (!(tb > ta)) std::printf("RIG_LEVEL_NOTE the window from %.2f s holds %d frame(s): the outflow and the formula's head below are not measured (0)\n", t0, nl);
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
    // the jets fall through air onto the DRY floor: not with water in the trough at the start (2026-12-04, bug scan D5: with
    // --rig-fill-mm the lines RIG_JET, RIG_FRONT and RIG_BODY were printed as if the floor were dry, front 500 mm at 0.5 s)
    const bool emptyStart = (cfg.water3DRigModeRunning == 0 || (o.brk == "dye_surface" && !full)) && !(cfg.water3DRigFillMM > 0.0f);
    if (cfg.water3DRigModeRunning == 0 && cfg.water3DRigFillMM > 0.0f)
        std::printf("RIG_NOTE the trough starts with water (%.1f mm): RIG_JET, RIG_FRONT and RIG_BODY measure a dry floor's fill and are left out\n", cfg.water3DRigFillMM);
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
    if (w3.hasSdfSolids()) {
        // 2026-12-03 (review E3): the faces of the box's closed wall planes that lie inside an SDF solid (plate feet, pins,
        // the outlet wall), and the largest velocity through such a face in the last step's field.  Physics: 0 (the floor
        // is the floor under a plate too).  Output only.
        w3.syncHostAll();
        const int bt2 = w3.effectiveBorderThickness();
        const std::vector<float>& ou = w3.faceOpenU(); const std::vector<float>& ov = w3.faceOpenV(); const std::vector<float>& ow = w3.faceOpenW();
        long long nFloor = 0, nWalls = 0;
        double mFloor = 0.0, mWalls = 0.0;
        if (ov.size() == w3.v.size() && ou.size() == w3.u.size() && ow.size() == w3.w.size()) {
            for (int k = bt2; k < w3.nz - bt2; ++k)
                for (int i = bt2; i < w3.nx - bt2; ++i) {
                    const std::size_t f = (std::size_t)i + (std::size_t)w3.nx * ((std::size_t)bt2 + (std::size_t)(w3.ny + 1) * k);
                    if (ov[f] <= 0.0f) { ++nFloor; mFloor = std::max(mFloor, (double)std::fabs(w3.v[f])); }
                }
            for (int j = bt2; j < w3.ny - bt2; ++j)
                for (int i = bt2; i < w3.nx - bt2; ++i)
                    for (int side = 0; side < 2; ++side) {
                        const int k = side == 0 ? bt2 : w3.nz - bt2;
                        const std::size_t f = (std::size_t)i + (std::size_t)w3.nx * ((std::size_t)j + (std::size_t)w3.ny * k);
                        if (ow[f] <= 0.0f) { ++nWalls; mWalls = std::max(mWalls, (double)std::fabs(w3.w[f])); }
                    }
        }
        std::printf("RIG_WALLFACES floor_faces_inside_solids=%lld largest_through_m_s=%.5f glass_faces_inside_solids=%lld largest_through_m_s=%.5f held=%d (physics: 0)\n",
                    nFloor, mFloor, nWalls, mWalls, w3.params.solidBoxFacesHeld ? 1 : 0);
    }
    std::printf("RIG_SPEED bound_m_s=%.4f (jets %.4f m/s, source height %.1f mm) fastest_particle_m_s=%.4f at_s=%.4f fastest_over_bound=%.3f "
                "steps=%lld steps_over_bound=%lld steps_over_1.15_bound=%lld first_over_s=%.4f last_over_s=%.4f fastest_in_last_step_m_s=%.5f "
                "fastest_move_m_s=%.4f move_at_s=%.4f move_over_bound=%.3f steps_move_over_bound=%lld steps_move_over_1.15_bound=%lld\n",
                spd.bound, spd.U, 1000.0 * spd.H, spd.fastest, spd.fastestT, spd.bound > 0 ? spd.fastest / spd.bound : 0.0,
                spd.steps, spd.over, spd.over15, spd.overFirstT, spd.overLastT, spd.last,
                spd.move, spd.moveT, spd.bound > 0 ? spd.move / spd.bound : 0.0, spd.moveOver, spd.moveOver15);
    {   // how the pressure solves ended (2026-12-03, review B9; output only)
        const MACWater3D::PressureSolveTotals& pt = w3.pressureSolveTotals();
        std::printf("RIG_SOLVE steps=%lld solves_per_step=%.2f iterations_per_solve=%.2f iterations_per_step=%.2f cap_hits=%lld steps_with_cap_hit=%lld breakdowns=%lld\n",
                    pt.steps, pt.steps > 0 ? (double)pt.solves / (double)pt.steps : 0.0, pt.solves > 0 ? (double)pt.iterations / (double)pt.solves : 0.0,
                    pt.steps > 0 ? (double)pt.iterations / (double)pt.steps : 0.0, pt.capHits, pt.stepsWithCapHit, pt.breakdowns);
    }
    {   // Params::pressureReflectionSmoothLimit (2026-12-03): how often and how widely the limit acted (output only)
        const MACWater3D::ReflectionLimitTotals& rt = w3.reflectionLimitTotals();
        const double ns = rt.steps > 0 ? (double)rt.steps : 1.0;
        std::printf("RIG_REFLECTION smooth_limit=%g gravity_x=%g steps=%lld steps_limited=%lld limited_cells_per_step=%.2f stopped_cells_per_step=%.2f "
                    "liquid_cells_per_step=%.0f limited_share_of_liquid=%.6f max_limited_cells=%d\n",
                    (double)w3.reflectionSmoothLimitInUse(), (double)w3.params.pressureReflectionSmoothGravity, rt.steps, rt.limitedSteps,
                    rt.limitedCells / ns, rt.stoppedCells / ns, rt.liquidCells / ns,
                    rt.liquidCells > 0.0 ? rt.limitedCells / rt.liquidCells : 0.0, rt.maxLimitedCells);
    }
    if (o.jetDump) std::printf("RIG_JETDUMP frames=%lld particles=%lld file=jet_particles.bin (float32 t x y z u v w, tank m)\n", jetFramesDumped, jetDumped);
    if (o.rigWake) std::printf("RIG_WAKE probes=%zu lines=%zu file=rig_wake.csv\n", wProbes.size(), wLines.size());
    if (!w3.dyeSources.empty()) {   // plan step 62
        unsigned long long born = 0;
        int open = 0;
        for (const MACWater3D::DyeSource& d : w3.dyeSources) { born += d.serial; open += d.enabled ? 1 : 0; }
        std::printf("RIG_PLATE_DYE ports=%zu open_at_end=%d tracers_born_at_ports=%llu (each %.3e m^3 of dyed water)\n", w3.dyeSources.size(), open, born,
                    std::pow((double)w3.dyeTracerSpacing(), 3.0));
    }
    // plan step 61: the sections, the level profile, the slice
    for (const SectionAcc& a : sections) {
        char fn[64];
        std::snprintf(fn, sizeof(fn), "rig_section_%03.0f.csv", (double)a.xmm);
        std::ofstream f(out / fn, std::ios::trunc);
        f << "# x_mm=" << a.xmm << " i=" << a.i << " frames=" << a.frames << " from_s=" << o.sectionFrom << " (cell centres; tank mm)\nj,k,y_mm,z_mm,frames,mean_u,rms_u,mean_v,mean_w,rms_vw\n";
        std::vector<double> mu, ru, cr;
        for (int k = bt; k < nz - bt; ++k)
            for (int j = bt; j < ny - bt; ++j) {
                const std::size_t q = (std::size_t)j + (std::size_t)ny * k;
                if (!(a.n[q] > 0.0)) continue;
                const double n = a.n[q], m = a.su[q] / n, r = std::sqrt(std::max(0.0, a.su2[q] / n - m * m));
                const double mv = a.sv[q] / n, mw = a.sw[q] / n, rvw = std::sqrt(std::max(0.0, a.svw2[q] / n - mv * mv - mw * mw));
                char row[256];
                std::snprintf(row, sizeof(row), "%d,%d,%.2f,%.2f,%.0f,%.6e,%.6e,%.6e,%.6e,%.6e\n", j, k, 1000.0 * ((j + 0.5) * w3.dx - origin.y),
                              1000.0 * ((k + 0.5) * w3.dx - origin.z), n, m, r, mv, mw, rvw);
                f << row;
                if (n >= 0.9 * (double)a.frames) { mu.push_back(m); ru.push_back(r); cr.push_back(rvw); }
            }
        double mean = 0.0, mx = -1e9, mn = 1e9, dev = 0.0, turb = 0.0, cross = 0.0;
        for (double v : mu) { mean += v; mx = std::max(mx, v); mn = std::min(mn, v); }
        if (!mu.empty()) mean /= (double)mu.size();
        for (std::size_t q = 0; q < mu.size(); ++q) { dev += (mu[q] - mean) * (mu[q] - mean); turb += ru[q]; cross += cr[q]; }
        if (!mu.empty()) { dev = std::sqrt(dev / (double)mu.size()); turb /= (double)mu.size(); cross /= (double)mu.size(); }
        std::printf("RIG_SECTION x_mm=%.1f frames=%lld cells=%zu area_mm2=%.0f mean_u_m_s=%.5f flux_lps=%.4f nonuniformity_rms=%.4f max_over_mean=%.3f "
                    "min_over_mean=%.3f turbulence_u=%.4f turbulence_vw=%.4f file=%s\n", (double)a.xmm, a.frames, mu.size(), 1.0e6 * (double)mu.size() * w3.dx * w3.dx,
                    mean, 1000.0 * mean * (double)mu.size() * w3.dx * w3.dx, mean != 0.0 ? dev / std::fabs(mean) : 0.0, mean != 0.0 ? mx / mean : 0.0,
                    mean != 0.0 ? mn / mean : 0.0, mean != 0.0 ? turb / std::fabs(mean) : 0.0, mean != 0.0 ? cross / std::fabs(mean) : 0.0, fn);
    }
    if (o.levelProfile) {
        std::ofstream f(out / "rig_level_profile.csv", std::ios::trunc);
        f << "# from_s=" << o.sectionFrom << " frames=" << lpFrames << " (median over z, 10 mm off the side walls, of the cell columns' top particle + a quarter cell)\nx_mm,frames,level_mm\n";
        auto windowMean = [&](double a, double b) {
            double s = 0.0, n = 0.0;
            for (int i = 0; i < nx; ++i) {
                const double x = 1000.0 * ((i + 0.5) * w3.dx - origin.x);
                if (x < a || x > b || !(lpN[(std::size_t)i] > 0.5 * (double)lpFrames)) continue;
                s += lpSum[(std::size_t)i] / lpN[(std::size_t)i]; n += 1.0;
            }
            return n > 0.0 ? 1000.0 * s / n : -1.0;
        };
        for (int i = 0; i < nx; ++i) {
            if (!(lpN[(std::size_t)i] > 0.0)) continue;
            char row[96];
            std::snprintf(row, sizeof(row), "%.1f,%.0f,%.4f\n", 1000.0 * ((i + 0.5) * w3.dx - origin.x), lpN[(std::size_t)i], 1000.0 * lpSum[(std::size_t)i] / lpN[(std::size_t)i]);
            f << row;
        }
        std::printf("RIG_LEVEL_PROFILE from_s=%.1f frames=%lld level_mm_x4-18=%.3f x29-53=%.3f x65-105=%.3f x140-200=%.3f x400-460=%.3f\n", o.sectionFrom, lpFrames,
                    windowMean(4, 18), windowMean(29, 53), windowMean(65, 105), windowMean(140, 200), windowMean(400, 460));
    }
    if (sliceJ >= 0) {
        std::ofstream f(out / "rig_slice.csv", std::ios::trunc);
        f << "# y_mm=" << o.sliceY << " j=" << sliceJ << " frames=" << slFrames << " from_s=" << o.sectionFrom << "\ni,k,x_mm,z_mm,frames,mean_u,mean_w\n";
        for (int k = bt; k < nz - bt; ++k)
            for (int i = bt; i <= sliceI1; ++i) {
                const std::size_t q = (std::size_t)i + (std::size_t)nx * k;
                if (!(slN[q] > 0.0)) continue;
                char row[160];
                std::snprintf(row, sizeof(row), "%d,%d,%.2f,%.2f,%.0f,%.6e,%.6e\n", i, k, 1000.0 * ((i + 0.5) * w3.dx - origin.x), 1000.0 * ((k + 0.5) * w3.dx - origin.z),
                              slN[q], slU[q] / slN[q], slW[q] / slN[q]);
                f << row;
            }
        std::printf("RIG_SLICE y_mm=%.1f frames=%lld file=rig_slice.csv\n", o.sliceY, slFrames);
    }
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
    return runStopped ? 3 : 0;
}

}  // namespace
