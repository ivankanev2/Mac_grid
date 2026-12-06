// Water3DRun: a run of the 3D water solver from the command line, with no window and no desktop session (plan
// step 7 of the 22 Nov work order, 2026-11-22).  It works over plain SSH while the screen is locked.
//
//   build/Water3DRun --scene tap10|glass|channel|rig --time S --fps F --out DIR [options]
//
// The run is "the workspace as set up", exactly like the viewer's bake of the workspace as set up: the scene is
// a set of the viewer's start options (VIZIOR_WATER3D_* without the prefix) read by the same parser, the solver
// is started, configured, stepped and its frames timed by the same code (src/water3d_setup.h).  Frame k is taken
// at exactly k / fps seconds of simulated time: the solver's own step rule picks the steps and the remainder
// before a frame is split into equal pieces (Water3DSetup::FrameClock).
//
// Output folder:
//   job.txt      what was set up and what was run (same lines as the bake's), run speed
//   units.txt    the solver's units record + how the run advanced (same keys as the bake's)
//   frames.txt   one line per frame: the bake's 12 columns, then the time error, what set the steps of the frame,
//                and numbers taken from the particles at the frame time (count, litres, speeds, centre of mass)
//   state/state_NNNNNN.w3d   the particles (raw format below), --state 0 to switch off, --state-every N
//   pictures/frame_NNNNNN.png  a side view through the depth (no OpenGL): top panel the water's depth fraction
//                (a channel full of water: its spin, vorticity about z averaged through the depth, blue clockwise,
//                red anticlockwise, full at 2 x the speed range over 5 cells), middle panel its mean speed (0 ..
//                --picture-speed-max m/s, colours navy, cyan, yellow, red), with --ink 1 a bottom panel with the
//                ink through the depth (colour 0 orange, colour 1 blue, full colour where the ink fills the depth of
//                one port); solids grey, tank walls dark; --pictures 0 to switch off
//
// Ground truth (plan step 15, 2026-11-26, tools/water3d_truth.h; all off by default): --truth LIST writes OUT/truth/:
//   run.json (the parameters file: scene, grid, units, frame times, physics, inlet, outlet, solids, ink ports, every
//   MACWater3D::Params value, backend, git state, formats, the arrays' description, the files and their sizes),
//   frames.jsonl (one record per frame), grid/ once (SDF, open fractions, solids as OBJ) and frames/NNNNNN/*.npy per
//   frame (MAC face velocity, cell-centred velocity, pressure in Pa, ink and particles per cell, cell flags), NumPy
//   .npy arrays [k][j][i].  --state-format compact|both adds 14-byte particle records, --rerun RUN.json repeats a
//   run from its parameters file.  No liquid surface mesh: the dataset channel has no free surface.
//
// State file, version 2 (raw; the particles of the dataset, read by tools/water3d_truth_read.py):
//   little-endian, a 128-byte header then `count` records of 8 float32: x y z (m, tank coordinates: metres from
//   the inner corner of the walls, x along the width, y up, z the depth), u v w (m/s) and ink0 ink1 (0..1, plan
//   step 9; 0 without ink).  Liquid particles only.  Version 1 (2026-11-22/23) has the same header with 6 floats
//   per particle (no ink) and is still read (--read, --verify-state reads what it wrote).
//   header: char magic[8] "W3DSTATE" | u32 version | u32 header bytes (128) | u64 count | i32 frame |
//           i32 nx ny nz (grid cells, walls included) | u32 floats per particle (8; 6 in v1) | u32 flags (bit 0:
//           two-phase run, air particles left out) | f64 time (s) | f64 frame time k x interval (s) | f64 frame
//           interval (s) | f64 particle volume (m^3) | f32 cell size (m) | f32 tank interior W H D (m) | f32 tank
//           origin in grid metres x y z (grid = tank + origin) | 20 reserved bytes (0)
//   bytes per frame = 128 + 32 x particles (v1: 24 x particles).
//
// Checks (tools/check_all.sh): --verify-state 1 reads every state file back and compares it with the particles;
// the summary line "RUN ..." carries the largest frame time error.  --break NAME puts in a deliberate error
// for the gate's audit rows: frame_late (frames at the first step past the frame time), state_io (the writer
// stores v where w belongs), frame_emitter (the nozzle is rebuilt at every frame), setup (flow rate +10 %, a
// mis-copied constant), no_push (channel: particles not pushed out of the plates), no_extend (empty cut cells
// are zero-pressure holes).
//
// Channel (reports/scene-specification-pipe-2026-11-22.md): closed box 500 x 100 x 100 mm (300 mm until
// 2026-11-24), 2 mm cells, three slanted full-depth plates at 135 / 215 / 235 mm (Water3DSetup::channelPlates),
// full of water (--fill-mm H for a free surface at H mm instead; full: Params::liquidFillsBox, no cell of the box
// is air), gravity on.
// --push-speed U starts the water in one big eddy along the channel (stream function sin(pi x/W) sin(pi y/H),
// U = the largest speed, along the floor in +x), which drives it over and against the plates.  Every frame
// counts particles inside a plate (deeper than 0.1 cell) and particles faster than --fast-factor (5) x a
// reference speed; --track 1 follows every particle (an id in `age`; an id two particles carry is dropped, the
// ids of particles that left are reused) and counts the ones that changed sides of a plate between two frames
// while in its shadow (along the plate, short of the last 2 cells at the tip).
//
// Channel flow (plan step 8, 2026-11-23), --inlet 1: the inlet is a nozzle as large as the whole left face (the
// step-4 emitter: exact flow-rate bookkeeping, faces scaled to exactly Q, particles seeded in the slab each step
// sweeps; the laminar duct profile, White eq. 3-48, or flat), --inlet-lps Q (0.2 since 2026-11-24; --old-settings 1 = 0.3 L/s), ramped from 0 over --ramp-s
// (1 s, half cosine, EmitterSpec::rampTime).  The outlet is the whole right face at p = 0 (Params::outletPlusX):
// particles past it are removed and counted; a face where the water would be drawn back in is shut for that
// step (no backflow).  The box walls hold the water (Params::freeSlipWalls off; --wall-friction 0 for free
// slip); the plates are free slip (SDF solids ignore the setting).  Gravity is folded into the pressure (see
// below at "flow").  frames.txt adds delivered and outflow litres, flow in and out per frame and the water in
// the channel; the summary line "FLOW ..." gives the bookkeeping, out over in after the ramp, the particle count
// against the full channel and the outlet's shut area; --profile-check 1 the profile at 1/4, 1/2, 3/4 of the
// length against the analytic one ("PROFILE ..."); --probes FILE the depth-averaged velocity per frame and
// --compare A,B compares two such files (an outlet against a longer channel).
//
// Ink (plan step 9, 2026-11-24), --ink 1 with --inlet 1: ports on the inlet face (default four, 4 x 4 mm, at 20,
// 40, 60, 80 mm height, mid depth, colours 0 1 0 1, continuous; --ink-port to set them) give the particles the
// inlet creates inside them ink 1 of their colour (MACWater3D::inkPorts; the particle's own emission time decides
// a pulse edge).  The solver never reads the ink.  A particle the reseeding moves gets the ink of the nearest
// particle in its new cell (--ink-moved nearest, the default: sharp, the bookkeeping 1-2 % off in 30 s) or the deleted
// particle's (keep: exact bookkeeping, the ink jumps a cell per move; every particle is moved about 3 times in 30 s).  frames.txt adds the ink
// put in, inside and left per colour; the summary line "INK ..." gives the bookkeeping, mixed colours, the
// reseeding's moves inside the ink and the holes in the streaks; --ink-check 1 the streaks' centres and widths at
// 1/4, 1/2, 3/4 of the length and a pulse's arrival there ("INK_STREAK", "INK_PULSE").
//
// Realistic dye (2026-11-28): the dye is carried by tracer particles of its own by default (--dye-scheme tracers: no
// numerical diffusion; the dye grid is their count, --dye-count tent|cell, --dye-tracers N per dye cell and axis); the grid
// scheme described next is --dye-scheme grid.  --dye-pulse ON,OFF: pulsed injection.  "DYE_TRACERS ..." gives the tracer
// counts, "DYE_EDGE_SLAB ..." the stripe edges' width from the share of part-dyed cells in the 10 mm slab.  run.json's
// "dye" records the scheme, the tracer spacing, the injection and that there is no physical diffusion.
// Dye (2026-11-27), --dye 1 with --inlet 1: a smooth dye field (MACWater3D::dyeEnabled, Water3D/water3d_dye_core.h),
// two colours 0..1 on a grid --dye-factor (1|2, default 2) times finer than the water grid, carried every step by the
// projected velocity (plain semi-Lagrangian; --dye-maccormack 1 = the MacCormack comparison), the inlet's wall cells set to the
// layout --dye-ports streaks|sheets|stripes (stripes; Water3DSetup::channelInkPorts, --dye-stripe-mm H).  The flow
// never reads it.  frames.txt adds the dye put in, inside and left per colour (L at concentration 1) and its range;
// the pictures a bottom panel with the dye in a mid-depth slab (--dye-slab-mm, 10; 0 = the whole depth); "DYE ..."
// gives the cost, the bookkeeping and the range, "DYE_EDGE ..." (stripes) the 10-90 % width of the stripe edges at
// stations (10, 20, 40 mm and --dye-edge-x MM, 80; each edge followed where it sits).  --truth dye writes frames/NNNNNN/dye.npy (float16, [colour][k][j][i]).
//
// Solver damping (plan step 10, 2026-11-24), --scene box: a closed box full of water, no gravity, walls without
// friction, started with --tg CELLS,U: the Taylor-Green pattern u = U sin(pi x/a) cos(pi y/a), v = -U cos(pi x/a)
// sin(pi y/a), uniform through the depth (a = CELLS cells, the box a whole number of a; default box 128 x 128 x
// 16 mm).  Physics: every vortex keeps its shape and the energy falls as exp(-4 nu (pi/a)^2 t).  "TG ..." gives the
// fitted effective viscosity over the frames the pattern keeps its shape (energy share in the pattern >= 0.9) as a
// multiple of water, and the largest energy rise above the start.  A --vortex in a channel or box (no --tg)
// reports its own energy against the uniform flow inside 3 R of its centre, which moves with that flow ("VORTEX
// ..."; the rest of the channel's motion stays out): Taylor's vortex decays as (t0 / (t0 + t))^2
// with t0 = R^2 / (2 nu), which gives the effective viscosity of a vortex carried through the grid.

#include "src/water3d_setup.h"
#include "Sim/mac_water3d.h"
#include "UI/panels.h"
#include "tools/water3d_slot.h"
#include "tools/water3d_obstacle.h"
#include "tools/water3d_truth.h"

#include <cctype>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>
#if W3DRUN_ZLIB
#include <zlib.h>
#endif

namespace fs = std::filesystem;
using Vec3 = MACWater3D::Vec3;

namespace {

// ---------------------------------------------------------------- state file
#pragma pack(push, 1)
struct StateHeader {
    char magic[8] = {'W', '3', 'D', 'S', 'T', 'A', 'T', 'E'};
    uint32_t version = 2;
    uint32_t headerBytes = 128;
    uint64_t count = 0;
    int32_t frame = 0;
    int32_t nx = 0, ny = 0, nz = 0;
    uint32_t floatsPerParticle = 8;
    uint32_t flags = 0;
    double time = 0.0;
    double frameTime = 0.0;
    double frameInterval = 0.0;
    double particleVolume = 0.0;
    float cellSize = 0.0f;
    float tank[3] = {0, 0, 0};
    float origin[3] = {0, 0, 0};
    uint32_t reserved[5] = {0, 0, 0, 0, 0};
};
#pragma pack(pop)
static_assert(sizeof(StateHeader) == 128, "state header must be 128 bytes");

bool writeState(const fs::path& path, const StateHeader& h, const std::vector<float>& rec) {
    FILE* f = std::fopen(path.string().c_str(), "wb");
    if (!f) return false;
    bool ok = std::fwrite(&h, sizeof(h), 1, f) == 1;
    if (!rec.empty()) ok = ok && std::fwrite(rec.data(), sizeof(float), rec.size(), f) == rec.size();
    return std::fclose(f) == 0 && ok;
}

bool readState(const fs::path& path, StateHeader& h, std::vector<float>& rec, std::string& err) {
    FILE* f = std::fopen(path.string().c_str(), "rb");
    if (!f) { err = "cannot open"; return false; }
    bool ok = std::fread(&h, sizeof(h), 1, f) == 1;
    if (!ok || std::memcmp(h.magic, "W3DSTATE", 8) != 0) { std::fclose(f); err = "not a state file"; return false; }
    // version 1: 6 floats (no ink); version 2: 8 floats (ink0 ink1 added, plan step 9)
    const bool v1 = h.version == 1 && h.floatsPerParticle == 6, v2 = h.version == 2 && h.floatsPerParticle == 8;
    if (!(v1 || v2) || h.headerBytes != 128) { std::fclose(f); err = "unknown version"; return false; }
    rec.assign((std::size_t)h.count * h.floatsPerParticle, 0.0f);
    if (!rec.empty()) ok = std::fread(rec.data(), sizeof(float), rec.size(), f) == rec.size();
    char extra;
    const bool atEnd = std::fread(&extra, 1, 1, f) == 0;
    std::fclose(f);
    if (!ok) { err = "file shorter than its count"; return false; }
    if (!atEnd) { err = "file longer than its count"; return false; }
    return true;
}

// ---------------------------------------------------------------- PNG without zlib (stored deflate blocks)
uint32_t crc32(const unsigned char* d, std::size_t n, uint32_t c = 0xffffffffu) {
    static uint32_t table[256];
    static bool init = false;
    if (!init) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t r = i;
            for (int k = 0; k < 8; ++k) r = (r & 1) ? 0xedb88320u ^ (r >> 1) : r >> 1;
            table[i] = r;
        }
        init = true;
    }
    for (std::size_t i = 0; i < n; ++i) c = table[(c ^ d[i]) & 0xff] ^ (c >> 8);
    return c;
}

bool writePng(const fs::path& path, int w, int h, const std::vector<unsigned char>& rgb) {
    std::vector<unsigned char> raw;
    raw.reserve((std::size_t)(w * 3 + 1) * h);
    for (int y = 0; y < h; ++y) {
        raw.push_back(0);
        raw.insert(raw.end(), rgb.begin() + (std::size_t)y * w * 3, rgb.begin() + (std::size_t)(y + 1) * w * 3);
    }
    std::vector<unsigned char> z;
#if W3DRUN_ZLIB
    uLongf zn = compressBound((uLong)raw.size());
    z.resize(zn);
    if (compress2(z.data(), &zn, raw.data(), (uLong)raw.size(), 6) != Z_OK) return false;
    z.resize(zn);
#else
    z = {0x78, 0x01};
    uint32_t a = 1, b = 0;
    for (unsigned char c : raw) { a = (a + c) % 65521; b = (b + a) % 65521; }
    std::size_t pos = 0;
    do {
        const std::size_t n = std::min<std::size_t>(65535, raw.size() - pos);
        const bool last = pos + n == raw.size();
        z.push_back(last ? 1 : 0);
        z.push_back(n & 0xff); z.push_back((n >> 8) & 0xff);
        z.push_back(~n & 0xff); z.push_back((~n >> 8) & 0xff);
        z.insert(z.end(), raw.begin() + pos, raw.begin() + pos + n);
        pos += n;
    } while (pos < raw.size());
    const uint32_t adler = (b << 16) | a;
    for (int s = 24; s >= 0; s -= 8) z.push_back((adler >> s) & 0xff);
#endif
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    auto be32 = [&](uint32_t v) { unsigned char q[4] = {(unsigned char)(v >> 24), (unsigned char)(v >> 16), (unsigned char)(v >> 8), (unsigned char)v}; f.write((char*)q, 4); };
    auto chunk = [&](const char* type, const std::vector<unsigned char>& data) {
        be32((uint32_t)data.size());
        std::vector<unsigned char> td(type, type + 4);
        td.insert(td.end(), data.begin(), data.end());
        f.write((const char*)td.data(), (std::streamsize)td.size());
        be32(crc32(td.data(), td.size()) ^ 0xffffffffu);
    };
    const unsigned char sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    f.write((const char*)sig, 8);
    std::vector<unsigned char> ihdr = {(unsigned char)(w >> 24), (unsigned char)(w >> 16), (unsigned char)(w >> 8), (unsigned char)w,
                                       (unsigned char)(h >> 24), (unsigned char)(h >> 16), (unsigned char)(h >> 8), (unsigned char)h,
                                       8, 2, 0, 0, 0};
    chunk("IHDR", ihdr);
    chunk("IDAT", z);
    chunk("IEND", {});
    return (bool)f;
}

// ---------------------------------------------------------------- options
struct Options {
    std::set<std::string> given;   // every option on the command line, by name (2026-12-03: an option a scene does not use is refused)
    std::map<std::string, std::string> givenValue;   // ... and the word after it (its value)
    std::string scene = "tap10";
    double seconds = 1.0;
    double fps = 30.0;
    float frameMs = -1.0f;
    std::string out;
    std::string backend = "cuda";
    bool state = true;
    int stateEvery = 1;
    bool pictures = true;
    int pictureScale = 0;
    float pictureSpeedMax = -1.0f;
    bool verifyState = false;
    std::vector<std::pair<std::string, std::string>> sets;
    float dtMax = -1.0f, cfl = -1.0f, dtMin = -1.0f;
    float fillMM = -1.0f;
    float pushSpeed = 0.0f;
    bool track = false;
    bool diag = false;
    bool plates = true;
    std::string plateNames;   // --plates AB: only the named plates (empty = all three)
    // channel flow (plan step 8)
    bool inlet = false;               // --inlet 1: inlet on the whole left face, outlet on the whole right face
    float inletLps = -1.0f;           // --inlet-lps (L/s); default 0.2 (the channel's setting chosen by step 10, 2026-11-24; 0.3 before)
    bool oldSettings = false;         // --old-settings 1: the channel's inlet before 2026-11-24 (0.3 L/s)
    std::string profile = "developed";   // --profile developed|flat
    float rampS = 1.0f;               // --ramp-s (s)
    int wallFriction = -1;            // --wall-friction 0|1: the box walls hold the liquid (Params::freeSlipWalls off); default on with --inlet 1
    bool startFlow = false;           // --start-flow 1: the channel starts with the inlet's flow everywhere (no ramp)
    std::string vortex;               // --vortex X_MM,Y_MM,R_MM,U: a spanwise vortex added to the start
    std::string probes;               // --probes FILE: depth-averaged u, v of every x-y cell column per frame
    bool profileCheck = false;        // --profile-check 1: the profile at 1/4, 1/2, 3/4 of the length vs the analytic one
    float profileFrom = -1.0f;        // --profile-from S: average the profile check over the frames from S s on
    std::string compare;              // --compare A,B: compare two probe files and exit
    float compareX0 = 0.0f, compareX1 = 1.0e9f, compareT0 = 0.0f, compareT1 = 1.0e9f;   // --compare-x MM,MM --compare-t S,S
    float fastFactor = 5.0f;          // --fast-factor: "fast" = this many times the reference speed
    float flowFrom = -1.0f;           // --flow-from S: start of the flow window (default: the ramp + 1 s; 0.5 s with --start-flow)
    // ink (plan step 9)
    bool ink = false;                 // --ink 1: ink ports on the inlet face
    std::vector<std::string> inkPorts;   // --ink-port Y_MM,Z_MM,W_MM,H_MM,COLOUR,START_S,ON_S,OFF_S (repeatable)
    std::string inkKind = "streaks";  // --ink-ports streaks|sheets|stripes: the default ports (sheets: full depth, 8 mm tall; stripes: the whole face; Water3DSetup::channelInkPorts)
    float inkStripeMM = 10.0f;        // --ink-stripe-mm H: the stripes' layer height
    std::string inkMoved = "nearest"; // --ink-moved nearest|keep (nearest since 2026-11-24: the reseeding moves particles often)
    bool inkCheck = false;            // --ink-check 1: streak centres and widths, pulse arrival
    float inkCheckFrom = 0.0f;        // --ink-check-from S: average the streak check over the frames from S s on
    bool inkHoles = true;             // --ink-holes 0: skip the holes count (it reads every cell each frame)
    // dye (2026-11-27)
    bool dye = false;                 // --dye 1: the smooth dye field from the inlet
    std::string dyeKind = "stripes";  // --dye-ports stripes|lines (also streaks|sheets: the ink's layouts; Water3DSetup::channelInkPorts / channelDyeLines)
    int dyeLines = 4;                 // --dye-lines N (1-4): lines layout with N lines (sets --dye-ports lines)
    float dyeStripeMM = 10.0f;        // --dye-stripe-mm H
    int dyeFactor = 2;                // --dye-factor 1|2: dye cells per water cell per axis
    bool dyeMacCormack = false;       // --dye-maccormack 1: the MacCormack correction (comparison; creates dye in sparse dye)
    float dyeSlabMM = 10.0f;          // --dye-slab-mm: the picture panel's slab at mid depth (0 = the whole depth)
    bool dyeDepthPanel = false;       // --dye-depth-panel 1 (2026-11-29): one more picture panel, the dye seen through the whole depth (display only)
    float dyeAbsorbScale = 1.0f;      // --dye-absorb-scale S: that panel's absorption x S (S = 1: the Houdini bridge's numbers per metre)
    float dyeEdgeXMM = 80.0f;         // --dye-edge-x MM: where the stripe edges' width is measured (and at 10 mm)
    // realistic dye (2026-11-28)
    std::string dyeScheme = "tracers";   // --dye-scheme tracers|grid: tracer particles (no numerical diffusion; default) or the grid scheme of 2026-11-27
    int dyeTracers = 2;               // --dye-tracers N (1-3): tracers per dye cell along each axis where the water comes in dyed
    float dyePulseOn = 0.0f, dyePulseOff = 0.0f;   // --dye-pulse ON,OFF (s): the inlet's dye on for ON s, off for OFF s, repeating (0,0: steady)
    std::string dyeCount = "tent";    // --dye-count tent|cell: how the tracers are counted into the dye grid (tent weights over 8 cells, or the own cell)
    int dyeColours = 2;               // --dye-colours 2|3: 2 = green, red in turn from the top down (the Houdini data); 3 = white, green, red
    int truthTracerThin = 1;          // --truth-tracers-thin N: --truth dye_tracers writes every N-th tracer
    // the dye in three dimensions and next to the plates (2026-11-28)
    float dyeWallBand = -1.0f;        // --dye-wall-band C: MACWater3D::dyeWallBandCells (cells; 0 = off, the rule before; default: the solver's 2)
    std::string dyeInterp = "df";     // --dye-interp df|trilinear: MACWater3D::dyeTracerInterp (divergence-free, the default; trilinear = before)
    int dyeFill = -1;                 // --dye-fill CH (test): the whole channel dyed at the start with tracers of colour CH (MACWater3D::dyeFillTracers)
    int dyeFlux = -1;                 // --dye-flux 0|1: MACWater3D::dyeFluxForm (velocity x open face fraction at the plates; default 1; 0 = before)
    int dyeWallsBefore = -1;          // --dye-walls-before 1: MACWater3D::dyeWallsBefore (the tracers' inlet-wall and outlet rules before 2026-12-03; every scene)
    int dyeJetsAcross = 3;            // --dye-jets-across N (1-4): the jets layout's ports across the depth (--dye-ports jets; --dye-lines = rows)
    float dyeJetMM = 8.0f;            // --dye-jet-mm D: diameter of a jet's round port
    // solver damping (plan step 10)
    std::string tg;                   // --tg CELLS,U: the Taylor-Green start (scene box)
    float viscosityX = -1.0f;         // --viscosity-x M: viscosity = M x water (1e-6 m^2/s)
    int apic = -1;                    // --apic 0|1: Params::useAPIC
    float flipBlend = -1.0f;          // --flip-blend B: Params::flipBlend (per 10 ms)
    float tgShapeMin = 0.9f;          // --tg-shape-min: the fit uses the frames whose energy share in the pattern is at least this
    int viscSlip = -1;                // --visc-slip 0|1: Params::viscositySlipWalls (default: on in the box, off elsewhere)
    float wakeFrom = 10.0f;           // --wake-from S: the wake measure (WAKE lines) uses the frames from S s on
    // wall friction on SDF solids (plan step 11)
    int plateFriction = -1;           // --plate-friction 0|1: SolidSpec::wallFriction of the plates (default 1: the channel's setting since step 11)
    float thetaMin = -1.0f;           // --theta-min F: Params::frictionThetaMin
    float slotAngle = 0.0f;           // --slot-angle DEG (scene slot)
    float slotGapMM = 20.0f;          // --slot-gap-mm H
    float slotLenMM = 200.0f;         // --slot-len-mm L (along the axis)
    float slotPlenumMM = 20.0f;       // --slot-plenum-mm P (each end)
    float slotMarginMM = 10.0f;       // --slot-margin-mm M (slab below and above the band at its ends)
    int slotDepthCells = 4;           // --slot-depth-cells N (tank depth)
    float slotSpeed = 0.02f;          // --slot-speed U: mean speed in the slot (m/s)
    bool slotStart = false;           // --slot-start 1: Stokes' first problem at the plates (see --slot-pre)
    float slotPre = 1.5f;             // --slot-pre S: the start-up's first S seconds run without viscosity and with free-slip plates
    float slotFrom = 4.0f;            // --slot-from S: steady slot: average the faces over the frames from S s on
    float slotWin[4] = {2.0f, 3.0f, 4.0f, 5.0f};   // --slot-windows A,B,C,D: start-up: the two time windows of the SLOT_STARTUP means
    bool hash = false;                // --hash 1: a hash of the particles and the grid at the end (HASH line)
    float viscRelTol = -1.0f;         // --visc-reltol F: Params::viscosityRelTol (the viscosity solve's tolerance; 1e-3)
    int viscCheck = 0;                // --visc-check N: Params::viscosityCheckSweeps (card: the solve against one with N sweeps)
    std::string obstacle;             // --obstacle sphere|cylinder: the channel without plates, one SDF obstacle (plan step 11)
    // smooth-flow benchmarks with exact answers (plan step 12)
    bool dpCheck = false;             // --dp-check 1: the duct's pressure gradient along x against the exact laminar one (DUCT_DP)
    bool restCheck = false;           // --rest-check 1: water at rest: the pressure against the hydrostatic one (REST_P)
    bool slotParabola = false;        // --slot-parabola 1: the slot starts with the exact parabola (steady flow kept?)
    bool slotEntrance = false;        // --slot-entrance 1: the centreline speed along the slot (0 deg; SLOT_ENTRANCE, SLOT_CENTRE)
    bool slotFlux = false;            // --slot-flux 1: the flow through whole vertical planes along the slot (SLOT_FLUX)
    bool splitCheck = false;          // --split-check 1: dt x the pressure gradient along no-slip walls (SPLIT)
    float checkFrom = 1.0f;           // --check-from S: --dp-check / --rest-check / --split-check use the frames from S s on
    int densityProjection = -1;       // --density-projection 0|1: Params::densityProjection (a numerical device; diagnosis)
    // obstacle benchmarks (plan step 13): --scene cylinder | plate (the slot at 0 deg sized by the body), the force meter
    float cylDmm = 20.0f;             // --cyl-d-mm D: the cylinder's diameter or the plate's chord (the reference length)
    float cylRe = -1.0f;              // --re R: the viscosity from Re = Ubar D / nu (Ubar = --slot-speed); else --viscosity-x
    float cylLenD = 22.0f;            // --cyl-len-d L: the channel's length in D (Schaefer-Turek: 22)
    float cylHD = 4.1f;               // --cyl-h-d H: the channel's height in D (Schaefer-Turek: 4.1; the plate's blockage test)
    float plateAngle = 45.0f;         // --plate-angle A (deg, against the flow)
    float plateThickMM = 0.0f;        // --plate-thick-mm T (0: 2 cells)
    float forceFrom = -1.0f;          // --force-from S: the meter's window (default: half the run)
    int bodyPresent = 1;              // --body 0: the channel without the body (the zero-force check)
    int obstacleForce = 0;            // --obstacle-force 1: the meter on the channel's --obstacle cylinder (the buoyancy check at rest)
    std::string benchBody;            // set by main: "cylinder" | "plate" for those scenes
    int inletDensityFix = -1;         // --inlet-density-fix 0|1: both switches of plan step 13 (0 = before 2026-11-25, to the bit)
    int inflowToFace = -1;            // --inflow-to-face 0|1: Params::inflowParticlesToFace alone
    int densityMeanOutlet = -1;       // --density-mean-outlet 0|1: Params::densityMeanWithOutlet alone
    float densityMeanBand = -1.0f;    // --density-mean-band B: Params::densityMeanOutletBand (5e-4)
    std::vector<std::pair<std::string, std::string>> solverParams;   // --param NAME=VALUE: a solver Params field by name (diagnosis)
    int solverFixes = -1;              // --solver-fixes 0|1: the fixes after plan step 14 (default 1 where the box is full; 0 = before, to the bit)
    float reboundDiag = 0.0f;          // --rebound-diag V (2026-11-30, rig): where particles faster than V m/s are (output only)
    float fastDiag = 0.0f;             // --fast-diag V (2026-12-02, plan step 55, rig): after each step with a particle faster than V m/s, the fastest (output only)
    int fastDiagMax = 300;             // --fast-diag-max N: at most N such steps printed
    int maxFrameSteps = 20000;         // --max-frame-steps N (2026-12-02): stop (exit 3) when a frame needs more than N steps; 0 = no limit
    float rigRampS = -1.0f;            // --rig-ramp-s S (2026-12-02, rig leftovers item 5, test): the holes' start ramp (default: Water3DSetup::kChannelRampS, 1 s)
    int cutDiag = 0;                   // --cut-diag 1 (2026-12-02, rig leftovers item 1, rig, output only): the SDF solids' zero-volume cut faces
    int secondary = 0;                 // --secondary 1 (2026-11-30, rig): look-only bubbles, foam and drops (tools/water3d_secondary.h)
    int secondaryFull = 0;             // --secondary-full 1 (2026-12-01, rig; plan steps 51, 35, 36): the full form (tools/water3d_secondary_full.h)
    std::vector<std::string> secSettings;   // --sec NAME=VALUE (repeatable): its settings (secfull::Settings::set)
    int subgrid = -1;                  // --subgrid off|wale|sigma (2026-11-29): Params::subgridModel (default off: the solver as tested)
    float subgridC = -1.0f;            // --subgrid-c C: Params::subgridConstant (0 = the published constant: WALE 0.5, sigma 1.5)
    // ground truth (plan step 15, tools/water3d_truth.h); everything off by default (runs and gate rows unchanged)
    std::string truth;                 // --truth LIST: faces,centres,pressure,ink,flags,grid,params (or all)
    int truthEvery = 1;                // --truth-every N: the grid fields of every N-th frame (frames.jsonl: every frame)
    bool truthVerify = false;          // --truth-verify 1: every file read back and compared with the solver's arrays, bit for bit
    bool truthCheck = false;           // --truth-check 1: physics checks on the arrays read back (TRUTH_CHECK line)
    float truthCheckFrom = 0.0f;       // --truth-check-from S: the pressure checks use the frames from S s on
    std::string stateFormat = "full";  // --state-format full|compact|both: the particle files (compact: 14 bytes per particle)
    int stateThin = 1;                 // --state-thin N: the compact file keeps every N-th liquid particle
    std::string truthCompare;          // --truth-compare A,B: two runs' truth folders, frame by frame (TRUTH_COMPARE) and exit
    std::vector<std::string> argvAll;  // the run's options as parsed (run.json "command_line"; --rerun merges a file's)
    std::string rerunFrom;             // --rerun FILE: the file the options came from
    std::string brk;
    bool quiet = false;
    std::string read;
    // the rig (2026-11-29, --scene rig; tools/water3d_rig_run.h): the --rig-* options are start options (RIG_*, into `sets`)
    std::vector<std::string> rateAt;     // --rate-at T:LPS (repeatable): the live flow control at simulated time T
    std::vector<std::string> testParticles;   // --test-particle X,Y,Z,U,V,W (2026-12-02, item 4, rig, test; repeatable): one more particle, tank mm and m/s
    std::vector<std::string> rigDyeAt;   // --rig-dye-at T:MASK (repeatable): the dye buttons of the holes at T
    int picturesEvery = 1;               // --pictures-every N: a picture every N-th frame
    // the rig's value files (2026-11-30, tools/water3d_rig_truth.h): --truth ...,surface writes the liquid particles' surface field
    int surfaceFactor = 2;               // --surface-factor F: surface voxels per solver cell along each axis (2: 1 mm at 2 mm cells)
    double surfaceRadius = 1.0;          // --surface-radius S: Zhu-Bridson radius r in particle spacings
    double surfaceKernel = 4.0;          // --surface-kernel S: Zhu-Bridson kernel radius R in particle spacings
    float filmAngle = 30.0f;            // --film-angle DEG: Params::filmContactAngleDeg with --film 1 (assumed advancing angle on glass; 0 = off)
    float rigFillMM = 0.0f;             // --rig-fill-mm H (2026-11-30, a test of step 60): start filled to H mm (with --rig-mode filled)
    float rigAirMM = 0.0f;              // --rig-air-mm H (2026-11-30, plan step 60): H mm of open air above the rig's rim (Params::rimSpillHeight)
    int film = 0;                       // --film 1 (2026-11-30, plan step 46): the rig floor's film model (Params::filmFloorPressure / filmFloorFriction, free-slip box walls)
    int surfaceWallFill = 0;            // --surface-wall-fill 1 (2026-11-30): the rig surface field reaches the walls where the solve has water
    int surfaceClip = 0;                // --surface-clip 1 (2026-12-04, bug scan D3): the rig surface field ends at the closed walls and the solids' surfaces
    // plan step 30 (2026-12-02, the single-phase level set; all off by default)
    int levelSet = 0;                   // --level-set 1: Params::levelSetGhost + levelSetMask (the pressure's surface and the liquid mask; card only)
    int lsDiag = 0;                     // --ls-diag 1: the level set of every frame measured (OUT/ls_diag.txt, OUT/ls_heights.bin; output only)
    int surfaceLs = 0;                  // --surface-ls 1: --truth surface writes the solver's level set (with spheres for the water it does not resolve)
    float dyeStartS = -1.0f;             // --dye-start S: the rig's Dye switch on at S s (the holes' dye from then on; implies the dye)
    float dyeStopS = -1.0f;              // --dye-stop S: the rig's Dye switch off at S s (the dye in the water keeps moving)
    // plan step 50 (2026-12-01, free-surface benchmarks; all off by default, the rig's run is unchanged without them)
    int rigNoInflow = 0;                 // --rig-no-inflow 1: the holes closed, no inflow at all (the rest test)
    float rigFaceInletMM = 0.0f;         // --rig-face-inlet H: the holes replaced by one plug inflow over the inlet wall's whole width, floor to H mm
    int sheetDiag = 0;                   // --sheet-diag 1 (plan step 31, output only): OUT/sheet_diag.csv, the water ahead of the body by column depth
    int jetDump = 0;                     // --jet-dump 1: the jets' particles (x < 120 mm, 4 mm over the floor and up) to OUT/jet_particles.bin
    float jetFrom = 1.2f, jetTo = 2.0f;  // --jet-window A,B: the frames dumped (s)
    int rigWake = 0;                     // --rig-wake 1: the wake probes and recirculation lines behind the plates to OUT/rig_wake.csv
    // plan step 61 (2026-12-01, a flow straightener between the inlet wall and plate A; all off by default)
    int rigStraightener = 0;             // --rig-straightener 1: a baffle the jets hit, then a perforated plate (SDF solids)
    float straightBaffleX = 21.0f;       // --straight-baffle-x MM: the baffle's upstream face (0: no baffle)
    float straightBaffleLo = 21.0f, straightBaffleHi = 67.0f;   // --straight-baffle-y LO,HI: its bottom and top edge over the floor (mm)
    float straightPlateX = 57.0f;        // --straight-plate-x MM: the perforated plate's upstream face (0: no plate)
    float straightHole = 12.0f;          // --straight-hole-mm H: square holes
    float straightBar = 4.0f;            // --straight-bar-mm B: the bars between the holes
    float straightThick = 4.0f;          // --straight-thick-mm T: baffle and plate thickness along the flow
    float straightOffset = 1.0f;         // --straight-offset-mm O: the hole pattern's shift from the front wall and the floor
    std::vector<float> sectionX;         // --rig-section X[,X...]: time-mean and rms of the grid velocity in the planes x = X mm
    float sectionFrom = 10.0f;           // --section-from S: the window of --rig-section, --rig-level-profile, --rig-slice
    int levelProfile = 0;                // --rig-level-profile 1: the time-mean water level along the trough (OUT/rig_level_profile.csv)
    float sliceY = -1.0f;                // --rig-slice Y: the time-mean u, w in the plane y = Y mm (OUT/rig_slice.csv)
    float filmUntil = -1.0f;             // --film-until S: with --film 1, the film model off and the glass no-slip from S s on
    // plan step 62 (2026-12-01, dye ports on the rig's plates; all off by default)
    std::string plateDye;                // --plate-dye MASK: ports on plates A, B, C (1 on, 0 off), e.g. 111
    std::string plateDyeWhere = "tip";   // --plate-dye-where tip|up|down[,...]: the port's place (several: one port each, the colour by place: tip red, up green, down white)
    float plateDyeYLo = 6.0f, plateDyeYHi = 80.0f;    // --plate-dye-y Y | LO,HI: height over the floor (mm; one value = a 2 mm point port)
    float plateDyeMM = 2.0f;             // --plate-dye-mm S: the port's size across (mm)
    float plateDyeRate = 0.5f;           // --plate-dye-rate R: mL/min of water marked at full strength per mm of port height
    std::string plateDyeColours;          // --plate-dye-colours a,b,c: per plate (default 0,1,2: red, green, white)
    int plateDyeColour = -1;             // --plate-dye-colour C: one colour for every plate port
    float plateDyeStart = 0.0f, plateDyeStop = -1.0f;   // --plate-dye-start S, --plate-dye-stop S
    std::vector<std::string> plateDyeAt; // --plate-dye-at T:MASK (repeatable)
    float plateDyePulseOn = 0.0f, plateDyePulseOff = 0.0f;   // --plate-dye-pulse ON,OFF (s)
    int dyeProbe = 0;                    // --dye-probe 1: the dye behind each plate per frame (OUT/rig_dye_probes.csv)
    int dyeMapEvery = 0;                 // --dye-map-every N: top / side dye maps every N frames (OUT/dyemap/*.npy)
};

void usage() {
    std::printf(
        "Water3DRun: a run of the 3D water solver with no window, frames at exact simulated times (plan step 7).\n"
        "  --scene tap10|glass|channel|box   tap10: the gate's tap pour (10 cm tank, 2 mm cells, 8 mm nozzle, 0.05 L/s);\n"
        "                                glass: the same tank with the viewer's glass and 0.03 L/s;\n"
        "                                channel: step 6's channel, 500 x 100 x 100 mm, three plates, full of water;\n"
        "                                box: a closed box full of water, no gravity, free slip (step 10, --tg)\n"
        "  --time S (1)  --fps F (30)  --out DIR (required)  --backend cuda|cpu (cuda)\n"
        "  --frame-ms MS   the frame interval as the viewer's bake reads its setting (float milliseconds; the float of\n"
        "                  1000 / N ms for a whole rate N is exactly 1 / N s, anything else 0.001 x MS); instead of --fps\n"
        "  --state 0|1 (1)  --state-every N (1)  --pictures 0|1 (1)  --picture-scale PX  --picture-speed-max M/S\n"
        "  --set NAME=VALUE   a viewer start option without VIZIOR_WATER3D_ (repeatable), also EMITTER_STOP=S\n"
        "  --dt-max S  --cfl C  --dt-min S   the viewer's time step settings (0.02, 0.9, 0.001); --dt-min is not a floor: a step\n"
        "      the flow asks for (cell crossing, gravity, surface tension) is taken however small\n"
        "  --max-frame-steps N (20000)   stop (exit 3, line RUN_STALL) when a frame needs more than N steps (a time step that\n"
        "                  collapsed); 0 = no limit.  A card run also stops (exit 3, line RUN_ERROR) when the card fails, instead of\n"
        "                  going on with the CPU solver\n"
        "  channel: --fill-mm H (full)  --push-speed M/S (0)  --track 0|1 (0)  --diag 1 (where the particles in a plate and the fast ones are)  --plates 0|AB (0 = empty box, letters = only those plates; empty box)\n"
        "  --verify-state 1  --break frame_late|state_io|frame_emitter|setup|no_push|no_extend  --quiet 1\n"
        "  --read FILE   print the header of a state file and exit\n"
        "  channel flow (step 8): --inlet 1 (inlet on the left face, outlet on the right face; gravity folded into the pressure)\n"
  "      --inlet-lps Q (0.2)  --profile developed|flat (developed)  --ramp-s T (1)  --wall-friction 0|1 (1 with an inlet, else 0)\n"
        "      the channel's inlet (step 10, 2026-11-24): 0.2 L/s (2 cm/s mean); --old-settings 1 gives the one before (0.3 L/s);\n"
        "      an explicit --inlet-lps wins over both\n"
        "      --start-flow 1 (start with the inlet's flow everywhere, no ramp)  --vortex X_MM,Y_MM,R_MM,U (spanwise vortex at the start)\n"
        "      --profile-check 1 [--profile-from S]  --probes FILE  --fast-factor F (5)  --flow-from S (window start: ramp + 1 s)\n"
        "  --compare A,B --compare-x MM,MM --compare-t S,S   compare two probe files (outlet reflection test) and exit\n"
        "  ink (step 9, with --inlet 1): --ink 1  --ink-port Y_MM,Z_MM,W_MM,H_MM,COLOUR,START_S,ON_S,OFF_S (repeatable; OFF 0 =\n"
        "      continuous; default 4 ports 4 x 4 mm at 20/40/60/80 mm, z 50 mm, colours 0 1 0 1)  --ink-moved nearest|keep (nearest)\n"
        "      --ink-ports streaks|sheets|stripes (streaks; sheets = the same four heights and colours, full depth, 8 mm tall; stripes = the\n"
        "      whole inlet face in full-depth layers of alternating colour, --ink-stripe-mm H (10); ignored with --ink-port)\n"
        "      --ink-check 1 [--ink-check-from S]  --ink-holes 0|1 (1)\n"
        "  dye (2026-11-27, with --inlet 1): --dye 1  --dye-ports stripes|lines (stripes; streaks|sheets = the ink's)  --dye-stripe-mm H (10)\n"
        "      --dye-lines N (1-4: N full-depth lines 8 mm tall, evenly spaced; sets lines)\n"
        "      --dye-factor 1|2 (2: dye cells half the water cell)  --dye-maccormack 0|1 (0: plain semi-Lagrangian; 1: the\n"
        "      MacCormack comparison)  --dye-slab-mm MM (10, the picture's mid-depth slab; 0 = whole depth)  --dye-edge-x MM (80)\n"
        "      --dye-depth-panel 1 (one more picture panel: the dye seen through the whole depth, an absorbing dye in front of a\n"
        "      white back-light, Beer-Lambert with the Houdini bridge's absorption per metre; display only)  --dye-absorb-scale S (1)\n"
        "      --dye-scheme tracers|grid (tracers: the dye is carried by tracer particles of its own, no numerical diffusion, the\n"
        "      field is their count per dye cell; grid: the semi-Lagrangian field of 2026-11-27, blurs)  --dye-tracers N (2: tracers\n"
        "      per dye cell and axis, 1-3)  --dye-pulse ON,OFF (s: the inlet's dye ON s on, OFF s off, repeating; default steady)\n"
        "      --dye-count tent|cell (tent: each tracer shared between the 8 nearest dye cells, half the grain; cell: counted in its own)\n"
        "      --dye-colours 2|3 (2: the lines / stripes are green, red in turn from the top down; 3: white, green, red)\n"
        "      --truth dye_tracers (not part of all): the tracers themselves, frames/NNNNNN/dye_tracers.npy, float32 [n][4] = x, y, z\n"
        "      (grid metres) and the colour channel; --truth-tracers-thin N writes every N-th (16 bytes each: 26 million = 416 MB a frame)\n"
        "  solver damping (step 10): --scene box --tg CELLS,U (Taylor-Green; box 128 x 128 x 16 mm unless --set TANK=...)\n"
        "      --viscosity-x M  --apic 0|1  --flip-blend B  --tg-shape-min F (0.9)  --visc-slip 0|1 (the viscosity solve's walls\n"
        "      free slip too; 1 in the box, else 0); a --vortex without --tg reports its energy\n"
        "  wake (channel flow with plates): --wake-from S (10): the swirl behind each plate (WAKE lines)\n"
        "  wall friction (step 11): --plate-friction 0|1 (1: the plates hold the water at their surface; 0 = before step 11)\n"
        "      --theta-min F (Params::frictionThetaMin)  --hash 1 (HASH line: the particles and the grid at the end)\n"
        "  --scene slot: flow between two SDF plates (tools/water3d_slot.h): --slot-angle DEG (0) --slot-gap-mm H (20)\n"
        "      --slot-len-mm L (200) --slot-plenum-mm P (20) --slot-margin-mm M (10) --slot-depth-cells N (4) --slot-speed U (0.02)\n"
        "      --slot-start 0|1 (0: from rest, Poiseuille; 1: Stokes' first problem)  --slot-from S (4)  --slot-pre S (1.5: the start-up\n"
        "      runs S seconds without viscosity and with free-slip plates, then both switch on; its times count from then)\n"
        "      --slot-windows A,B,C,D (2,3,4,5: the start-up's two time windows, s)\n"
        "  --obstacle sphere|cylinder (channel): no plates, a sphere (radius 10 mm) or a spanwise cylinder through the depth\n"
        "      (radius 10 mm) at x 150 mm, mid-height; OBSTACLE line (particles inside it), WAKE line 30 mm behind it\n"
        "  ink and damping --break: ink_zero (a moved particle loses its ink), ink_blend (it takes the mean of two),\n"
        "      ink_unsorted (the sort leaves the ink where it was), ink_frame (ports placed in grid, not tank, metres),\n"
        "      ink_seed (each inked particle comes with a second one: the ink changes the flow), ink_skip (a port inks only\n"
        "      every other particle: holes), pic (pure PIC transfer)\n"
        "  more --break: air_holes (full box: the old rule, gaps are zero-pressure air), inlet_rate (+10 %%), outlet_gravity\n"
        "      (gravity kept with the p = 0 outlet), outlet_closed (no outlet), flat_profile (the inlet ignores --profile),\n"
        "      outlet_backflow (every outlet face stays open, also one that draws water in)\n"
        "  smooth-flow benchmarks (step 12, tools/smooth_bench.sh): --dp-check 1 (channel without plates: the pressure gradient\n"
        "      along x over 20-80 %% of the length against the exact laminar duct value, DUCT_DP)  --rest-check 1 (no inlet: the\n"
        "      pressure against rho g (H - y), REST_P)  --split-check 1 (dt x the pressure gradient along the no-slip walls, the\n"
        "      viscosity-then-pressure splitting's slip, SPLIT)  --check-from S (1)\n"
        "      slot: --slot-parabola 1 (start with the exact parabola)  --slot-entrance 1 (0 deg: the centreline speed along the\n"
        "      slot from its mouth, the development length against Durst et al. 2005, SLOT_ENTRANCE / SLOT_CENTRE; use\n"
        "      --slot-plenum-mm 0 and an odd number of cells across the gap)  --slot-flux 1 (the flow through whole vertical\n"
        "      planes along the slot, SLOT_FLUX; --flux-x 1 in the channel: FLUX_X every 10 mm)  --density-projection 0|1\n"
        "  obstacle benchmarks (step 13): --scene cylinder (Schaefer-Turek 1996 2D: channel 4.1 D x 22 D between SDF slabs, the\n"
        "      cylinder 2 D behind the mouth and 2 D above the lower wall, parabolic inflow of mean --slot-speed, p = 0 outlet,\n"
        "      free-slip front and back) | --scene plate (the same channel, a flat plate of chord D at mid-height):\n"
        "      --cyl-d-mm D (20) --re R (sets the viscosity; else --viscosity-x) --cyl-len-d L (22) --cyl-h-d H (4.1) --plate-angle A (45)\n"
        "      --plate-thick-mm T (2 cells) --force-from S (half the run) --body 0 (no body: the zero-force check); OBSTACLE,\n"
        "      OBSTACLE_PERIODIC, OBSTACLE_CYCLE lines and obstacle.txt (per frame); --obstacle-force 1: the same meter on the\n"
        "      channel's --obstacle cylinder (at rest: the buoyancy check, OBSTACLE_REST)\n"
        "  fixes after step 14 (2026-11-25): --solver-fixes 0|1 (1 where the box is full of water: the solver's own damping,\n"
        "      Params::pressureReflection 0.9, transferCompensation 0.8 x 2 round trips (none on faces at cut cells),\n"
        "      particlesToWalls, reseedAffine; the wall slip of the\n"
        "      viscosity-then-pressure splitting, viscosityPressurePredictor; the density correction on the particles only,\n"
        "      densityCorrectsPositions; 0 = the solver before, to the bit)\n"
        "      --param NAME=VALUE sets one solver setting by its Params name (after the defaults)\n"
        "      --scene rig: --solver-fixes 1 switches them on at the free surface of start empty / filled too (off by default\n"
        "      there; start full has them); --param works there as well (2026-11-30)\n"
        "      since 2026-12-02 also solidSliverCellsClosed, stepSpeedWaterFaces, isolatedDropsBallistic (line RIG_LEFTOVER_FIXES;\n"
        "      --param NAME=0 gives the earlier set)\n"
        "      line RIG_WALLS (2026-12-04) says what the glass, the floor and the solids are in each stage: with --film 1 the box\n"
        "      walls are free slip in the transport and hold the water through the viscosity solve\n"
        "      --surface-set 0|1|2|3 (2026-12-04, the creased pool surface).  Not given: 2 with --solver-fixes 1 at a free surface\n"
        "      (the default since 2026-12-04), nothing otherwise.  0 = none, the set before.  1 = no transfer compensation in the top\n"
        "      8.5 mm at all air (a numerical device); 2 = that and surface tension as a pressure jump (physics; card only);\n"
        "      3 = surface tension alone, without the device; with 2 or 3\n"
        "      --surface-step F its step factor.  Not given: 0.94 at cells of 2 mm and coarser (no extra steps; measured as\n"
        "      smooth near the jets, 2.4-3.8 %% of the pool top steeper than 30 degrees away from them against 0.5 %%), 0.235 at\n"
        "      finer cells (0.34 ms steps at 1.25 mm, 2.7 x the steps: the pool roughens there as F grows).  --surface-step 0.235\n"
        "      gives the steps before 2026-12-04 at 2 mm (0.69 ms, 2.3 x the steps).  RIG_SURFACE_SET names the factor in force.\n"
        "      since 2026-12-03 also pressureReflectionSmoothLimit 0.25 (an impact's pressure push is not handed on: the speed\n"
        "      kicks), isolatedDropsPinned (a lone drop on a wall or the floor is held by its contact line), solidBoxFacesHeld\n"
        "      (line RIG_FIXES_2026_12; --param NAME=0 gives the set before).  Lines RIG_SPEED (the fastest particle of every\n"
        "      step, carried velocity and real move, against the energy bound), RIG_REFLECTION, RIG_SOLVE, RIG_WALLFACES\n"
        "  subgrid turbulence (2026-11-29, off by default): --subgrid off|wale|sigma (an eddy viscosity for the eddies smaller than\n"
        "      a cell, Params::subgridModel; wale: Nicoud & Ducros 1999, zero for pure shear; sigma: Baya Toda et al. 2010, zero for\n"
        "      any two-dimensional flow, pure shear and solid rotation; card only)  --subgrid-c C (0 = the published constant,\n"
        "      WALE 0.5, sigma 1.5); SUBGRID line: the eddy viscosity's mean and largest value against water's\n"
        "  inlet density fix (step 13, default on): --inlet-density-fix 0|1 (0 = before 2026-11-25, to the bit), or alone\n"
        "      --inflow-to-face 0|1 (particles may sit between an inflow face and the half cell), --density-mean-outlet 0|1 (the\n"
        "      global mean term in full with an outlet), --density-mean-band B (5e-4: with an outlet only the mean beyond it)\n"
        "      breaks: visc_half (the solver gets half the set viscosity), rest_gravity (the solver's gravity 10 %% strong)\n"
        "  the rig (2026-11-29, --scene rig; reports/rig-scene-2026-11-29.md): the user's CAD trough, holes in the left wall,\n"
        "      three vertical plates on pins, a notch in the right wall (outlet); set up by the viewer's code (start options RIG_*):\n"
        "      --rig-mode empty|full|filled (empty: open trough filled through the holes, free surface; full: lid, full of water;\n"
        "      filled: the open trough at rest up to the notch's sill)\n"
        "      --rig-inlet 1|4|5|8 (inlet plate by its holes; 4)  --rig-lps Q (0.2, the sum over the holes)  --rig-hole-mm D\n"
        "      --rig-cc C (jet area / hole area, 1)  --rig-notch-w-mm W (80)  --rig-notch-d-mm D (25)  --rig-sill-mm H (75)  --rig-plate-x XA,XB,XC\n"
        "      --rig-plate-deg A,B,C (120,120,60: from the downstream direction)  --rig-pins 0|1  --rig-friction 0|1\n"
        "      --dye 1 (the Dye switch on from the start) or --dye-start S [--dye-stop S]  --rig-dye MASK (per hole 0|1)\n"
        "      --dye-walls-before 1 (every scene): the dye tracers' rules at the inlet's wall and the open outlet as before 2026-12-03\n"
        "                (the closed part of the inlet wall copied its face, tracers collected on it; a tracer that crossed the\n"
        "                outlet's plane under the floor's level was put back and never left); default 0\n"
        "      --rig-dye-colours C,C,... (0 red, 1 green, 2 white) or --rig-dye-colour C (one for every hole)  --rate-at T:LPS\n"
        "      --rig-dye-at T:MASK (changes while running)  --pictures-every N; lines RIG RIG_FLOW RIG_LEVEL RIG_JET RIG_FRONT\n"
        "      RIG_DYE RIG_RATE RIG_STABLE\n"
        "      value files (tools/water3d_rig_truth.h, off by default): --truth LIST with faces,centres,pressure,flags,grid,params,surface|all\n"
        "      (surface: the liquid particles' surface field, frames/NNNNNN/surface.npy, Zhu-Bridson, --surface-factor F (2)\n"
        "      --surface-radius S (1.0) --surface-kernel S (4.0) in particle spacings); --truth-every N; line RIG_TRUTH\n"
        "      --secondary 1: look-only bubbles, foam and drops (one-way; written as secondary.npy with the surface; line RIG_SECONDARY)\n"
        "      --secondary-full 1: the full form (2026-12-01): per step, one-way, look-only; bubbles where the jets enter the pool\n"
        "                (onset and air flux from measurements), surface bubbles, drops = the simulator's own detached water;\n"
        "                OUT/secondary_full*.csv, frames/NNNNNN/secondary_full.npy with the surface, lines RIG_SECONDARY_FULL*;\n"
        "                --sec NAME=VALUE (onset beta_c every d50_mm sigma dmin_mm dmax_mm foam_life drops pool ...; off by default)\n"
        "      --fast-diag V: after every step with a particle faster than V m/s, where the fastest are (lines FAST, FASTP, FASTF;\n"
        "                output only; --fast-diag-max N steps, 300)\n"
        "      --cut-diag 1: the SDF solids' zero-volume cut faces (line RIG_CUTDIAG; output only; 2026-12-02)\n"
        "      --sec sync=0|1 (1: copy only what the module reads), verify=1 (a second copy on the full copy, compared: SECF_VERIFY)\n"
        "      test devices (2026-12-02, off unless given): --rig-ramp-s S (the holes' start ramp, default 1 s; 0 = full flow at once),\n"
        "                --test-particle X,Y,Z,U,V,W (one more particle, tank mm and m/s; repeatable)\n"
        "      --film 1: the floor's film model (sub-cell layers: no pressure cell, shallow-water push, laminar film friction;\n"
        "                free-slip box walls; card only; off by default)\n"
        "      --rig-air-mm H: H mm of open air above the rim instead of the lid (taller grid, open top; water that goes over the\n"
        "                side or inlet walls, or out of the top, is removed and counted as spilled_L; card only; off by default)\n"
        "      --rig-fill-mm H: with --rig-mode filled, the trough at rest up to H mm instead of the sill (a test of the rim); with\n"
        "                --rig-mode empty (plan step 50), the trough at rest filled to H mm, any height (e.g. under the sill)\n"
        "      --film-angle DEG: with --film 1, the film's dry-edge contact angle (assumed advancing angle; 30; 0 = off)\n"
        "      plan step 50 (free-surface benchmarks, 2026-12-01; off by default): --rig-no-inflow 1 (the holes closed: water at rest)\n"
        "      --rig-face-inlet H (the holes replaced by one plug inflow over the inlet wall's whole width from the floor to H mm, the\n"
        "                same rate and ramp: a calm approach flow, a test device)  --jet-dump 1 [--jet-window A,B] (the jets' particles,\n"
        "                x < 120 mm and 4 mm over the floor and up, in the frames of A-B s (1.2,2.0): OUT/jet_particles.bin, float32\n"
        "                t x y z u v w in tank metres; RIG_JETMETA lines per hole)  --rig-wake 1 (OUT/rig_wake.csv per frame: the\n"
        "                channel's wake probes behind each plate in the rig's axes and the depth-averaged u along lines 10 / 20 mm off\n"
        "                each plate's wall)\n"
        "      plan step 61 (flow straightener, 2026-12-01; off by default): --rig-straightener 1 (a solid baffle across the trough that\n"
        "                the jets hit, water passing under and over it, then a perforated plate with square holes from the floor to the\n"
        "                rim; SDF solids with the plates' wall friction)  --straight-baffle-x MM (21; 0 = none)  --straight-baffle-y LO,HI\n"
        "                (21,67)  --straight-plate-x MM (57; 0 = none)  --straight-hole-mm H (12)  --straight-bar-mm B (4)\n"
        "                --straight-thick-mm T (4)  --straight-offset-mm O (1: the hole pattern's shift from the front wall and floor)\n"
        "                --rig-section X[,X] (the grid's u, v, w in the planes x = X mm: time mean and rms per cell, OUT/rig_section_X.csv,\n"
        "                RIG_SECTION lines)  --rig-level-profile 1 (time-mean level along x, OUT/rig_level_profile.csv, RIG_LEVEL_PROFILE)\n"
        "                --rig-slice Y (time-mean u, w in the plane y = Y mm, OUT/rig_slice.csv)  --section-from S (10: their window)\n"
        "                --film-until S (with --film 1: the film model off and the box walls no-slip from S s on)\n"
        "      plan step 62 (dye ports on the plates, 2026-12-01; off by default): --plate-dye MASK (ports on plates A, B, C, e.g. 111;\n"
        "                tracer dye born in a small box in the water beside the plate at a set rate: passive marking, no water added)\n"
        "                --plate-dye-where tip|up|down[,..] (tip, the default: just beyond the free edge; up: the upstream face 2 mm back from\n"
        "                the edge; down: the lee face; several: one port each, then the colour goes by place, tip red, up green, down white)\n"
        "                --plate-dye-y Y | LO,HI (6,80 mm: a line)  --plate-dye-mm S (2)\n"
        "                --plate-dye-rate R (0.5 mL/min of fully dyed water per mm of port height)  --plate-dye-colours a,b,c (0,1,2) |\n"
        "                --plate-dye-colour C  --plate-dye-start S  --plate-dye-stop S  --plate-dye-at T:MASK  --plate-dye-pulse ON,OFF\n"
        "                (each option changes its setting only when given, so --set RIG_PLATE_DYE_* stay; without --plate-dye or\n"
        "                --set RIG_PLATE_DYE the --plate-dye-* options are refused)\n"
        "                --dye-probe 1 (the dye 30 mm behind each plate per frame, OUT/rig_dye_probes.csv)  --dye-map-every N (top / side\n"
        "                maps of the dye, metres of full dye through the depth / the width, OUT/dyemap/*.npy)  --truth dye (rig: frames/\n"
        "                NNNNNN/dye.npy float16 [colour][z][y][x] and run.json \"dye\" as the channel writes it)\n"
        "      --surface-wall-fill 1: the surface field reaches the walls and solids inside the water the solve counts as water (off by default)\n"
        "      --surface-clip 1: the surface field holds no water inside the closed box walls and the solids (phi = max(phi, -distance);\n"
        "                off by default: the field then marks water up to a particle radius inside them and a reader masks it)\n"
        "      plan step 30 (the single-phase level set, 2026-12-02; off by default; card only): --level-set 1 (Params::levelSetGhost +\n"
        "                levelSetMask: the pressure's surface at the level set's zero and the liquid mask from it; --param levelSetGhost=1 /\n"
        "                levelSetMask=1 one at a time; --param levelSetKernel=R / levelSetRadius=r in particle spacings, 4 / 1)\n"
        "      plan step 31 (surface tension, 2026-12-02; off by default; card only): --param capillaryPressure=1 (the pressure jump\n"
        "                sigma kappa at the free surface, kappa from the level set; capillarySmoothPasses 2, capillaryKappaFade 0.5,\n"
        "                capillaryFloorBand 2; its step limit, capillaryStepFactor 0.235 x Brackbill's = 0.70 ms at 2 mm, joins the cap),\n"
        "                --param filmEdgeBrake=1 (with --film 1: the film's dry\n"
        "                edge brakes an advancing edge, Cox-Voinov angle; filmCoxVoinovLog 14, 0 = static angle)\n"
        "                --ls-diag 1 (output only: per frame the level set's volume, build time, water outside it, and the height of its\n"
        "                top surface in two windows, OUT/ls_diag.txt, OUT/ls_heights.bin; line RIG_LS)  --surface-ls 1 (with --truth\n"
        "                surface: surface.npy is the solver's level set, interpolated to the surface voxels, plus spheres of radius\n"
        "                --surface-radius for the particles outside it)\n"
        "  ground truth (step 15, tools/water3d_truth.h; all off by default): --truth LIST into OUT/truth/, LIST of\n"
        "      faces (u v w on the MAC faces, m/s), centres (vel_cc, the faces averaged to the cell centres), pressure (Pa),\n"
        "      ink (ink per cell + particles per cell), dye (with --dye 1: the dye field, float16), flags (liquid / solid / cut / outlet / wall bits), grid (once: SDF at\n"
        "      the nodes and the cell centres, face and cell open fractions, the solids as OBJ), params (run.json, frames.jsonl);\n"
        "      all = every part.  --truth-every N (1)  --truth-verify 1 (read back, bit for bit)  --truth-check 1 [--truth-check-from S]\n"
        "      (divergence, flux through the sections, cell centres, ink against the particles, pressure at rest / in the duct)\n"
        "      --state-format full|compact|both (full; compact: 14 bytes per particle, uint16 positions, float16 velocity, uint8 ink)\n"
        "      --state-thin N (1: the compact file keeps every N-th particle)  --rerun RUN.json (the options and every solver\n"
        "      setting from a run.json; the geometry must match it)  --truth-compare A,B (two runs' OUT folders) and exit\n"
        "      breaks: truth_order (u written x slowest), truth_stagger (u at the cell centres), truth_cc (cell centres from one\n"
        "      face), truth_ink_cell (particles binned in tank instead of grid metres), truth_pressure_dt (pressure x dt_proj / dt)\n");
}

// A number given to an option, read strictly (2026-12-03, bug scan P2-O3): "--time abc" or "--cfl 1x" stops with exit 2
// (std::atof read them as 0 or 1 without a word).
double numArg(const std::string& option, const std::string& text) {
    double v = 0.0;
    if (!water3d_params::readNumber(text, v)) { std::fprintf(stderr, "%s %s: not a number\n", option.c_str(), text.c_str()); std::exit(2); }
    return v;
}
int intArg(const std::string& option, const std::string& text) {
    long long v = 0;
    if (!water3d_params::readWhole(text, v)) { std::fprintf(stderr, "%s %s: not a whole number\n", option.c_str(), text.c_str()); std::exit(2); }
    return (int)v;
}

bool parse(int argc, char** argv, Options& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a.rfind("--", 0) == 0) { o.given.insert(a); o.givenValue[a] = (i + 1 < argc) ? argv[i + 1] : ""; }
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") { usage(); std::exit(0); }
        else if (a == "--scene") o.scene = val();
        else if (a == "--time") o.seconds = numArg(a, val());
        else if (a == "--fps") o.fps = numArg(a, val());
        else if (a == "--frame-ms") o.frameMs = (float)numArg(a, val());
        else if (a == "--out") o.out = val();
        else if (a == "--backend") o.backend = val();
        else if (a == "--state") o.state = intArg(a, val()) != 0;
        else if (a == "--state-every") o.stateEvery = std::max(1, intArg(a, val()));
        else if (a == "--pictures") o.pictures = intArg(a, val()) != 0;
        else if (a == "--picture-scale") o.pictureScale = std::max(1, intArg(a, val()));
        else if (a == "--picture-speed-max") o.pictureSpeedMax = (float)numArg(a, val());
        else if (a == "--verify-state") o.verifyState = intArg(a, val()) != 0;
        else if (a == "--set") {
            const std::string kv = val();
            const std::size_t eq = kv.find('=');
            if (eq == std::string::npos) { std::fprintf(stderr, "--set wants NAME=VALUE\n"); return false; }
            o.sets.push_back({kv.substr(0, eq), kv.substr(eq + 1)});
        }
        else if (a == "--dt-max") o.dtMax = (float)numArg(a, val());
        else if (a == "--cfl") o.cfl = (float)numArg(a, val());
        else if (a == "--dt-min") o.dtMin = (float)numArg(a, val());
        else if (a == "--fill-mm") o.fillMM = (float)numArg(a, val());
        else if (a == "--push-speed") o.pushSpeed = (float)numArg(a, val());
        else if (a == "--track") o.track = intArg(a, val()) != 0;
        else if (a == "--diag") o.diag = intArg(a, val()) != 0;
        else if (a == "--plates") { const std::string pv = val(); if (!pv.empty() && std::isalpha((unsigned char)pv[0])) { o.plates = true; o.plateNames = pv; } else o.plates = intArg(a, pv) != 0; }
        else if (a == "--break") {
            // 2026-12-03: a deliberate error must be one that exists (a misspelt name ran the plain case with exit 0, and
            // a gate row built on it would then report that the check did not catch its error, or worse, pass)
            static const char* const kBreaks[] = {"air_holes", "corr_inflow", "dye_surface", "flat_profile", "frame_emitter", "frame_late", "friction_all_solids",
                "friction_free_mirror", "friction_inside_to_wall", "friction_mirror_closed_only", "friction_staircase", "ink_blend", "ink_frame",
                "ink_seed", "ink_skip", "ink_unsorted", "ink_zero", "inlet_rate", "nan_face", "nan_particle", "no_extend", "no_push", "outlet_backflow", "outlet_closed",
                "outlet_gravity", "pic", "rest_gravity", "rig_rate", "setup", "state_io", "truth_cc", "truth_ink_cell", "truth_order",
                "truth_pressure_dt", "truth_stagger", "visc_half"};
            o.brk = val();
            bool known = false;
            for (const char* k : kBreaks) known = known || (o.brk == k);
            if (!known) { std::fprintf(stderr, "--break %s: not a deliberate error this tool knows\n", o.brk.c_str()); return false; }
        }
        else if (a == "--quiet") o.quiet = intArg(a, val()) != 0;
        else if (a == "--read") o.read = val();
        else if (a == "--inlet") o.inlet = intArg(a, val()) != 0;
        else if (a == "--inlet-lps") o.inletLps = (float)numArg(a, val());
        else if (a == "--old-settings") o.oldSettings = intArg(a, val()) != 0;
        else if (a == "--profile") o.profile = val();
        else if (a == "--ramp-s") o.rampS = (float)numArg(a, val());
        else if (a == "--wall-friction") o.wallFriction = intArg(a, val()) != 0 ? 1 : 0;
        else if (a == "--start-flow") o.startFlow = intArg(a, val()) != 0;
        else if (a == "--vortex") o.vortex = val();
        else if (a == "--probes") o.probes = val();
        else if (a == "--profile-check") o.profileCheck = intArg(a, val()) != 0;
        else if (a == "--profile-from") o.profileFrom = (float)numArg(a, val());
        else if (a == "--compare") o.compare = val();
        else if (a == "--compare-x") { const std::string v = val(); char junk = 0; if (std::sscanf(v.c_str(), "%f,%f%c", &o.compareX0, &o.compareX1, &junk) != 2) { std::fprintf(stderr, "--compare-x %s: wants two numbers X0,X1\n", v.c_str()); std::exit(2); } }
        else if (a == "--compare-t") { const std::string v = val(); char junk = 0; if (std::sscanf(v.c_str(), "%f,%f%c", &o.compareT0, &o.compareT1, &junk) != 2) { std::fprintf(stderr, "--compare-t %s: wants two numbers T0,T1\n", v.c_str()); std::exit(2); } }
        else if (a == "--fast-factor") o.fastFactor = (float)numArg(a, val());
        else if (a == "--flow-from") o.flowFrom = (float)numArg(a, val());
        else if (a == "--ink") o.ink = intArg(a, val()) != 0;
        else if (a == "--ink-port") o.inkPorts.push_back(val());
        else if (a == "--ink-moved") o.inkMoved = val();
        else if (a == "--ink-ports") o.inkKind = val();
        else if (a == "--ink-stripe-mm") o.inkStripeMM = (float)numArg(a, val());
        else if (a == "--ink-check") o.inkCheck = intArg(a, val()) != 0;
        else if (a == "--ink-check-from") o.inkCheckFrom = (float)numArg(a, val());
        else if (a == "--ink-holes") o.inkHoles = intArg(a, val()) != 0;
        else if (a == "--dye") o.dye = intArg(a, val()) != 0;
        else if (a == "--dye-ports") o.dyeKind = val();   // "jets" stays when --dye-lines (its rows) comes after it
        else if (a == "--dye-lines") { o.dyeLines = intArg(a, val()); if (o.dyeKind != "jets") o.dyeKind = "lines"; }   // with jets: the rows
        else if (a == "--dye-stripe-mm") o.dyeStripeMM = (float)numArg(a, val());
        else if (a == "--dye-factor") o.dyeFactor = intArg(a, val());
        else if (a == "--dye-maccormack") o.dyeMacCormack = intArg(a, val()) != 0;
        else if (a == "--dye-slab-mm") o.dyeSlabMM = (float)numArg(a, val());
        else if (a == "--dye-depth-panel") o.dyeDepthPanel = intArg(a, val()) != 0;
        else if (a == "--dye-absorb-scale") o.dyeAbsorbScale = std::max(0.0f, (float)numArg(a, val()));
        else if (a == "--dye-edge-x") o.dyeEdgeXMM = (float)numArg(a, val());
        else if (a == "--dye-scheme") o.dyeScheme = val();
        else if (a == "--dye-tracers") o.dyeTracers = intArg(a, val());
        else if (a == "--dye-count") o.dyeCount = val();
        else if (a == "--dye-colours") o.dyeColours = intArg(a, val());
        else if (a == "--truth-tracers-thin") o.truthTracerThin = std::max(1, intArg(a, val()));
        else if (a == "--dye-wall-band") o.dyeWallBand = (float)numArg(a, val());
        else if (a == "--dye-interp") o.dyeInterp = val();
        else if (a == "--dye-fill") o.dyeFill = intArg(a, val());
        else if (a == "--dye-flux") o.dyeFlux = intArg(a, val()) != 0 ? 1 : 0;
        else if (a == "--dye-walls-before") o.dyeWallsBefore = intArg(a, val()) != 0 ? 1 : 0;
        else if (a == "--dye-jets-across") o.dyeJetsAcross = intArg(a, val());
        else if (a == "--dye-jet-mm") o.dyeJetMM = (float)numArg(a, val());
        else if (a == "--dye-pulse") {
            const std::string s = val();
            const std::size_t c = s.find(',');
            if (c == std::string::npos) { std::fprintf(stderr, "--dye-pulse ON,OFF (seconds)\n"); return false; }
            o.dyePulseOn = (float)numArg(a, s.substr(0, c));
            o.dyePulseOff = (float)numArg(a, s.substr(c + 1));
        }
        else if (a == "--tg") o.tg = val();
        else if (a == "--viscosity-x") o.viscosityX = (float)numArg(a, val());
        else if (a == "--apic") o.apic = intArg(a, val()) != 0 ? 1 : 0;
        else if (a == "--flip-blend") o.flipBlend = (float)numArg(a, val());
        else if (a == "--tg-shape-min") o.tgShapeMin = (float)numArg(a, val());
        else if (a == "--visc-slip") o.viscSlip = intArg(a, val()) != 0 ? 1 : 0;
        else if (a == "--wake-from") o.wakeFrom = (float)numArg(a, val());
        else if (a == "--plate-friction") o.plateFriction = intArg(a, val()) != 0 ? 1 : 0;
        else if (a == "--theta-min") o.thetaMin = (float)numArg(a, val());
        else if (a == "--slot-angle") o.slotAngle = (float)numArg(a, val());
        else if (a == "--slot-gap-mm") o.slotGapMM = (float)numArg(a, val());
        else if (a == "--slot-len-mm") o.slotLenMM = (float)numArg(a, val());
        else if (a == "--slot-plenum-mm") o.slotPlenumMM = (float)numArg(a, val());
        else if (a == "--slot-margin-mm") o.slotMarginMM = (float)numArg(a, val());
        else if (a == "--slot-depth-cells") o.slotDepthCells = std::max(1, intArg(a, val()));
        else if (a == "--slot-speed") o.slotSpeed = (float)numArg(a, val());
        else if (a == "--slot-start") o.slotStart = intArg(a, val()) != 0;
        else if (a == "--slot-pre") o.slotPre = std::max(0.0f, (float)numArg(a, val()));
        else if (a == "--slot-from") o.slotFrom = (float)numArg(a, val());
        else if (a == "--slot-windows") { const std::string v = val(); char junk = 0; if (std::sscanf(v.c_str(), "%f,%f,%f,%f%c", &o.slotWin[0], &o.slotWin[1], &o.slotWin[2], &o.slotWin[3], &junk) != 4) { std::fprintf(stderr, "--slot-windows %s: wants four numbers\n", v.c_str()); std::exit(2); } }
        else if (a == "--hash") o.hash = intArg(a, val()) != 0;
        else if (a == "--visc-reltol") o.viscRelTol = (float)numArg(a, val());
        else if (a == "--visc-check") o.viscCheck = std::max(0, intArg(a, val()));
        else if (a == "--obstacle") o.obstacle = val();
        else if (a == "--dp-check") o.dpCheck = intArg(a, val()) != 0;
        else if (a == "--rest-check") o.restCheck = intArg(a, val()) != 0;
        else if (a == "--slot-parabola") o.slotParabola = intArg(a, val()) != 0;
        else if (a == "--slot-entrance") o.slotEntrance = intArg(a, val()) != 0;
        else if (a == "--slot-flux" || a == "--flux-x") o.slotFlux = intArg(a, val()) != 0;
        else if (a == "--split-check") o.splitCheck = intArg(a, val()) != 0;
        else if (a == "--check-from") o.checkFrom = (float)numArg(a, val());
        else if (a == "--density-projection") o.densityProjection = intArg(a, val()) != 0 ? 1 : 0;
        else if (a == "--cyl-d-mm") o.cylDmm = (float)numArg(a, val());
        else if (a == "--re") o.cylRe = (float)numArg(a, val());
        else if (a == "--cyl-len-d") o.cylLenD = (float)numArg(a, val());
        else if (a == "--cyl-h-d") o.cylHD = (float)numArg(a, val());
        else if (a == "--plate-angle") o.plateAngle = (float)numArg(a, val());
        else if (a == "--plate-thick-mm") o.plateThickMM = (float)numArg(a, val());
        else if (a == "--force-from") o.forceFrom = (float)numArg(a, val());
        else if (a == "--body") o.bodyPresent = intArg(a, val());
        else if (a == "--obstacle-force") o.obstacleForce = intArg(a, val());
        else if (a == "--inlet-density-fix") o.inletDensityFix = intArg(a, val()) != 0 ? 1 : 0;
        else if (a == "--inflow-to-face") o.inflowToFace = intArg(a, val()) != 0 ? 1 : 0;
        else if (a == "--density-mean-outlet") o.densityMeanOutlet = intArg(a, val()) != 0 ? 1 : 0;
        else if (a == "--density-mean-band") o.densityMeanBand = (float)numArg(a, val());
        else if (a == "--solver-fixes") o.solverFixes = intArg(a, val()) != 0 ? 1 : 0;
        else if (a == "--rebound-diag") o.reboundDiag = (float)numArg(a, val());
        else if (a == "--fast-diag") o.fastDiag = (float)numArg(a, val());
        else if (a == "--fast-diag-max") o.fastDiagMax = std::max(1, intArg(a, val()));
        else if (a == "--max-frame-steps") o.maxFrameSteps = std::max(0, intArg(a, val()));
        else if (a == "--cut-diag") o.cutDiag = intArg(a, val());
        else if (a == "--rig-ramp-s") o.rigRampS = (float)numArg(a, val());
        else if (a == "--secondary") o.secondary = intArg(a, val()) != 0 ? 1 : 0;
        else if (a == "--secondary-full") o.secondaryFull = intArg(a, val()) != 0 ? 1 : 0;
        else if (a == "--sec") o.secSettings.push_back(val());
        else if (a == "--subgrid") {
            const std::string s = val();
            if (s == "off" || s == "0") o.subgrid = 0;
            else if (s == "wale" || s == "1") o.subgrid = 1;
            else if (s == "sigma" || s == "2") o.subgrid = 2;
            else { std::fprintf(stderr, "--subgrid off|wale|sigma\n"); return false; }
        }
        else if (a == "--subgrid-c") o.subgridC = (float)numArg(a, val());
        else if (a == "--truth") o.truth = val();
        else if (a == "--truth-every") o.truthEvery = std::max(1, intArg(a, val()));
        else if (a == "--truth-verify") o.truthVerify = intArg(a, val()) != 0;
        else if (a == "--truth-check") o.truthCheck = intArg(a, val()) != 0;
        else if (a == "--truth-check-from") o.truthCheckFrom = (float)numArg(a, val());
        else if (a == "--state-format") o.stateFormat = val();
        else if (a == "--state-thin") o.stateThin = std::max(1, intArg(a, val()));
        else if (a == "--truth-compare") o.truthCompare = val();
        else if (a == "--rerun") o.rerunFrom = val();   // read by main before the parse
        else if (a == "--param") {
            const std::string kv = val();
            const std::size_t eq = kv.find('=');
            if (eq == std::string::npos) { std::fprintf(stderr, "--param wants NAME=VALUE\n"); return false; }
            o.solverParams.emplace_back(kv.substr(0, eq), kv.substr(eq + 1));
        }
        else if (a == "--rig-mode") o.sets.push_back({"RIG_MODE", val()});   // the rig (2026-11-29): start options
        else if (a == "--rig-inlet") o.sets.push_back({"RIG_INLET", val()});
        else if (a == "--rig-lps") o.sets.push_back({"RIG_LPS", val()});
        else if (a == "--rig-dye") o.sets.push_back({"RIG_DYE", val()});
        else if (a == "--rig-dye-colours") o.sets.push_back({"RIG_DYE_COLOURS", val()});
        else if (a == "--rig-notch-w-mm") o.sets.push_back({"RIG_NOTCH_W_MM", val()});
        else if (a == "--rig-notch-d-mm") o.sets.push_back({"RIG_NOTCH_D_MM", val()});
        else if (a == "--rig-sill-mm") o.sets.push_back({"RIG_SILL_MM", val()});
        else if (a == "--rig-hole-mm") o.sets.push_back({"RIG_HOLE_MM", val()});
        else if (a == "--rig-cc") o.sets.push_back({"RIG_CC", val()});
        else if (a == "--rig-plate-x") o.sets.push_back({"RIG_PLATE_X", val()});
        else if (a == "--rig-plate-deg") o.sets.push_back({"RIG_PLATE_DEG", val()});
        else if (a == "--rig-pins") o.sets.push_back({"RIG_PINS", val()});
        else if (a == "--rig-friction") o.sets.push_back({"RIG_FRICTION", val()});
        else if (a == "--rate-at") o.rateAt.push_back(val());
        else if (a == "--test-particle") o.testParticles.push_back(val());
        else if (a == "--rig-dye-at") o.rigDyeAt.push_back(val());
        else if (a == "--pictures-every") o.picturesEvery = std::max(1, intArg(a, val()));
        else if (a == "--surface-factor") o.surfaceFactor = intArg(a, val());
        else if (a == "--surface-radius") o.surfaceRadius = numArg(a, val());
        else if (a == "--surface-kernel") o.surfaceKernel = numArg(a, val());
        else if (a == "--surface-wall-fill") o.surfaceWallFill = intArg(a, val()) != 0 ? 1 : 0;
        else if (a == "--surface-clip") o.surfaceClip = intArg(a, val()) != 0 ? 1 : 0;
        else if (a == "--level-set") o.levelSet = intArg(a, val()) != 0 ? 1 : 0;      // plan step 30 (2026-12-02)
        else if (a == "--ls-diag") o.lsDiag = intArg(a, val()) != 0 ? 1 : 0;          // plan step 30
        else if (a == "--surface-ls") o.surfaceLs = intArg(a, val()) != 0 ? 1 : 0;    // plan step 30
        else if (a == "--film") o.film = intArg(a, val()) != 0 ? 1 : 0;
        else if (a == "--rig-air-mm") o.rigAirMM = (float)numArg(a, val());
        else if (a == "--rig-fill-mm") o.rigFillMM = (float)numArg(a, val());
        else if (a == "--film-angle") o.filmAngle = (float)numArg(a, val());
        else if (a == "--dye-start") o.dyeStartS = (float)numArg(a, val());
        else if (a == "--dye-stop") o.dyeStopS = (float)numArg(a, val());
        else if (a == "--rig-no-inflow") o.rigNoInflow = intArg(a, val()) != 0 ? 1 : 0;
        else if (a == "--rig-face-inlet") o.rigFaceInletMM = (float)numArg(a, val());
        else if (a == "--jet-dump") o.jetDump = intArg(a, val()) != 0 ? 1 : 0;
        else if (a == "--sheet-diag") o.sheetDiag = intArg(a, val()) != 0 ? 1 : 0;   // plan step 31, output only
        else if (a == "--jet-window") { if (std::sscanf(val().c_str(), "%f,%f", &o.jetFrom, &o.jetTo) != 2) { std::fprintf(stderr, "--jet-window wants A,B\n"); return false; } }
        else if (a == "--rig-wake") o.rigWake = intArg(a, val()) != 0 ? 1 : 0;
        else if (a == "--rig-straightener") o.rigStraightener = intArg(a, val()) != 0 ? 1 : 0;
        else if (a == "--straight-baffle-x") o.straightBaffleX = (float)numArg(a, val());
        else if (a == "--straight-baffle-y") { if (std::sscanf(val().c_str(), "%f,%f", &o.straightBaffleLo, &o.straightBaffleHi) != 2) { std::fprintf(stderr, "--straight-baffle-y wants LO,HI\n"); return false; } }
        else if (a == "--straight-plate-x") o.straightPlateX = (float)numArg(a, val());
        else if (a == "--straight-hole-mm") o.straightHole = (float)numArg(a, val());
        else if (a == "--straight-bar-mm") o.straightBar = (float)numArg(a, val());
        else if (a == "--straight-thick-mm") o.straightThick = (float)numArg(a, val());
        else if (a == "--straight-offset-mm") o.straightOffset = (float)numArg(a, val());
        else if (a == "--rig-section") {
            std::stringstream ss(val());
            std::string item;
            while (std::getline(ss, item, ',')) if (!item.empty()) o.sectionX.push_back((float)numArg(a, item));
        }
        else if (a == "--section-from") o.sectionFrom = (float)numArg(a, val());
        else if (a == "--rig-level-profile") o.levelProfile = intArg(a, val()) != 0 ? 1 : 0;
        else if (a == "--rig-slice") o.sliceY = (float)numArg(a, val());
        else if (a == "--film-until") o.filmUntil = (float)numArg(a, val());
        else if (a == "--surface-set") o.sets.push_back({"SURFACE", val()});         // the pool's surface (2026-12-04): start option SURFACE
        else if (a == "--surface-step") o.sets.push_back({"SURFACE_STEP", val()});   // ... SURFACE_STEP
        else if (a == "--plate-dye") o.plateDye = val();
        else if (a == "--plate-dye-where") o.plateDyeWhere = val();
        else if (a == "--plate-dye-y") {   // Y | LO,HI, read strictly since 2026-12-04 (before, "abc" gave a port from -1 to 1 mm)
            const std::string v = val();
            const std::size_t comma = v.find(',');
            if (comma == std::string::npos) { const float y = (float)numArg(a, v); o.plateDyeYLo = y - 1.0f; o.plateDyeYHi = y + 1.0f; }
            else { o.plateDyeYLo = (float)numArg(a, v.substr(0, comma)); o.plateDyeYHi = (float)numArg(a, v.substr(comma + 1)); }
        }
        else if (a == "--plate-dye-mm") o.plateDyeMM = (float)numArg(a, val());
        else if (a == "--plate-dye-rate") o.plateDyeRate = (float)numArg(a, val());
        else if (a == "--plate-dye-colours") o.plateDyeColours = val();
        else if (a == "--plate-dye-colour") o.plateDyeColour = intArg(a, val());
        else if (a == "--plate-dye-start") o.plateDyeStart = (float)numArg(a, val());
        else if (a == "--plate-dye-stop") o.plateDyeStop = (float)numArg(a, val());
        else if (a == "--plate-dye-at") o.plateDyeAt.push_back(val());
        else if (a == "--plate-dye-pulse") {   // ON,OFF, read strictly since 2026-12-04
            const std::string v = val();
            const std::size_t comma = v.find(',');
            if (comma == std::string::npos) { std::fprintf(stderr, "--plate-dye-pulse wants ON,OFF\n"); return false; }
            o.plateDyePulseOn = (float)numArg(a, v.substr(0, comma));
            o.plateDyePulseOff = (float)numArg(a, v.substr(comma + 1));
        }
        else if (a == "--dye-probe") o.dyeProbe = intArg(a, val()) != 0 ? 1 : 0;
        else if (a == "--dye-map-every") o.dyeMapEvery = std::max(0, intArg(a, val()));
        else if (a == "--rig-dye-colour") o.sets.push_back({"RIG_DYE_COLOUR", val()});
        else { std::fprintf(stderr, "unknown option %s (--help)\n", a.c_str()); return false; }
    }
    return true;
}

// The scenes as viewer start options (the same names the viewer's environment switches use).
bool sceneOptions(const std::string& scene, std::map<std::string, std::string>& m) {
    if (scene == "tap10") {
        // = tools/check_all.sh "baked tap pour": VIZIOR_WATER3D_TANK=0.1,0.1,0.1 _CELL_MM=2 _EMITTER=liquid _EMITTER_MM=8 _EMITTER_LPS=0.05
        m = {{"TANK", "0.1,0.1,0.1"}, {"CELL_MM", "2"}, {"EMITTER", "liquid"}, {"EMITTER_MM", "8"}, {"EMITTER_LPS", "0.05"}};
    } else if (scene == "glass") {
        // the viewer's glass (MACWater3D::solidPreset) in the same tank, filled by the default-placed nozzle
        // (top centre) at the gate's glass flow rate
        m = {{"TANK", "0.1,0.1,0.1"}, {"CELL_MM", "2"}, {"SOLID", "glass"}, {"EMITTER", "liquid"}, {"EMITTER_MM", "8"}, {"EMITTER_LPS", "0.03"}};
    } else if (scene == "channel") {
        m = {{"TANK", UI::kChannelTankText}, {"CELL_MM", UI::kChannelCellMMText}};   // 0.5,0.1,0.1 at 2 mm (300 mm until 2026-11-24, the user lengthened it behind plate C); shared with the viewer's channel scene
    } else if (scene == "box") {
        m = {{"TANK", "0.128,0.128,0.016"}, {"CELL_MM", "2"}};   // 64 x 64 x 8 cells (plan step 10)
    } else if (scene == "slot") {
        m = {{"CELL_MM", "2"}};   // TANK from the slot's size (main)
    } else {
        return false;
    }
    return true;
}

struct PlateCount {
    long long inside = 0;      // particles deeper than 0.1 cell inside a plate (this frame)
    long long crossings = 0;   // id changed sides in the plate's shadow since the last frame
};

// ---------------------------------------------------------------- probe file (--probes; outlet reflection test)
// little-endian: char magic[8] "W3DPROBE" | i32 nx | i32 ny (cells of the tank interior along x and y) | f32 cell (m)
// | f32 reference speed (m/s, the inlet's mean) | then per frame: f64 time (s) | f32 u[ny][nx] | f32 v[ny][nx]: the
// velocity at the cell centres averaged through the depth (m/s, x along the length, y up).
struct ProbeFile {
    int nx = 0, ny = 0;
    float cell = 0.0f, ref = 0.0f;
    std::vector<double> t;
    std::vector<std::vector<float>> u, v;
};

bool readProbes(const std::string& path, ProbeFile& pf) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    char magic[8];
    bool ok = std::fread(magic, 1, 8, f) == 8 && std::memcmp(magic, "W3DPROBE", 8) == 0 &&
              std::fread(&pf.nx, 4, 1, f) == 1 && std::fread(&pf.ny, 4, 1, f) == 1 &&
              std::fread(&pf.cell, 4, 1, f) == 1 && std::fread(&pf.ref, 4, 1, f) == 1 && pf.nx > 0 && pf.ny > 0;
    const std::size_t n = ok ? (std::size_t)pf.nx * pf.ny : 0;
    while (ok) {
        double t;
        if (std::fread(&t, 8, 1, f) != 1) break;
        std::vector<float> u(n), v(n);
        if (std::fread(u.data(), 4, n, f) != n || std::fread(v.data(), 4, n, f) != n) { ok = false; break; }
        pf.t.push_back(t); pf.u.push_back(std::move(u)); pf.v.push_back(std::move(v));
    }
    std::fclose(f);
    return ok;
}

// --compare A,B: per frame of A with a frame of B at the same time inside [t0, t1], the difference of the two
// fields over the columns whose centre lies in [x0, x1] mm (B may be longer: the columns are matched by x).
int compareProbes(const Options& o) {
    const std::size_t comma = o.compare.find(',');
    if (comma == std::string::npos) { std::fprintf(stderr, "--compare wants A,B\n"); return 2; }
    ProbeFile a, b;
    if (!readProbes(o.compare.substr(0, comma), a) || !readProbes(o.compare.substr(comma + 1), b)) { std::fprintf(stderr, "cannot read the probe files\n"); return 1; }
    if (a.ny != b.ny || std::fabs(a.cell - b.cell) > 1e-9f) { std::fprintf(stderr, "probe files of different cross-sections\n"); return 1; }
    int frames = 0;
    double rmsMax = 0.0, rmsSum = 0.0, absMax = 0.0, tAtMax = 0.0, magA = 0.0;
    for (std::size_t fa = 0; fa < a.t.size(); ++fa) {
        if (a.t[fa] < o.compareT0 - 1e-9 || a.t[fa] > o.compareT1 + 1e-9) continue;
        std::size_t fb = 0;
        while (fb < b.t.size() && std::fabs(b.t[fb] - a.t[fa]) > 1e-6) ++fb;
        if (fb == b.t.size()) continue;
        double s2 = 0.0, m2 = 0.0, mx = 0.0;
        long long cnt = 0;
        for (int j = 0; j < a.ny; ++j)
            for (int i = 0; i < std::min(a.nx, b.nx); ++i) {
                const float xmm = 1000.0f * (i + 0.5f) * a.cell;
                if (xmm < o.compareX0 || xmm > o.compareX1) continue;
                const std::size_t ia = (std::size_t)i + (std::size_t)a.nx * j, ib = (std::size_t)i + (std::size_t)b.nx * j;
                const double du = (double)a.u[fa][ia] - b.u[fb][ib], dv = (double)a.v[fa][ia] - b.v[fb][ib];
                const double d2 = du * du + dv * dv;
                s2 += d2; ++cnt; mx = std::max(mx, std::sqrt(d2));
                const double ua = (double)a.u[fa][ia] - a.ref, va = a.v[fa][ia];
                m2 += ua * ua + va * va;
            }
        if (cnt == 0) continue;
        const double rms = std::sqrt(s2 / cnt);
        ++frames; rmsSum += rms;
        if (rms > rmsMax) { rmsMax = rms; tAtMax = a.t[fa]; }
        absMax = std::max(absMax, mx);
        magA = std::max(magA, std::sqrt(m2 / cnt));
        if (!o.quiet) std::printf("compare t=%.4f rms_diff=%.6f max_diff=%.6f m/s (A's own departure from the mean flow rms %.6f)\n", a.t[fa], rms, mx, std::sqrt(m2 / cnt));
    }
    std::printf("COMPARE frames=%d x_mm=%g,%g t_s=%g,%g rms_diff_max_m_s=%.6f at_t=%.3f rms_diff_mean_m_s=%.6f max_diff_m_s=%.6f ref_m_s=%.6f departure_rms_max_m_s=%.6f\n",
                frames, o.compareX0, o.compareX1, o.compareT0, o.compareT1, rmsMax, tAtMax, frames ? rmsSum / frames : 0.0, absMax, a.ref, magA);
    return frames > 0 ? 0 : 1;
}

double vortexBaseFor(bool flow, const Options& o, double inletMean) { return (flow && o.tg.empty()) ? inletMean : 0.0; }

float plateSdf(const Water3DSetup::ChannelPlate& p, float x, float y) {
    const float mid = 0.5f * (p.length - p.wallOverlap);
    const float half = 0.5f * (p.length + p.wallOverlap);
    const float rx = x - (p.foot.x + mid * p.dir.x), ry = y - (p.foot.y + mid * p.dir.y);
    const float s = rx * p.dir.x + ry * p.dir.y, q = rx * p.normal.x + ry * p.normal.y;
    return std::max(std::fabs(s) - half, std::fabs(q) - p.halfThickness);
}

// ---------------------------------------------------------------- ground truth helpers (plan step 15)
std::string shellLine(const std::string& cmd) {   // the first line a command prints ("" on failure)
    std::string r;
    FILE* p = popen(cmd.c_str(), "r");
    if (!p) return r;
    char buf[512];
    if (std::fgets(buf, sizeof(buf), p)) r = buf;
    pclose(p);
    while (!r.empty() && (r.back() == '\n' || r.back() == '\r' || r.back() == ' ')) r.pop_back();
    return r;
}

truth::J gitRecord() {   // the source tree the binary was built from: HEAD, whether it differs from HEAD, a hash of the difference
    using truth::J;
    J g = J::obj();
#ifdef W3DRUN_SOURCE_DIR
    const std::string dir = W3DRUN_SOURCE_DIR;
#else
    const std::string dir = ".";
#endif
    const std::string q = "git -C '" + dir + "' ";
    const std::string head = shellLine(q + "rev-parse HEAD 2>/dev/null");
    const std::string changed = shellLine(q + "status --porcelain --untracked-files=no 2>/dev/null | wc -l");
    const std::string untracked = shellLine(q + "status --porcelain 2>/dev/null | grep -c '^[?][?]'");
    const std::string diff = shellLine(q + "diff HEAD 2>/dev/null | sha1sum | cut -d' ' -f1");
    g.set("source_dir_note", J::str("the folder the binary was built from (CMake source dir of smoke_engine)"));
    g.set("head", head.empty() ? J() : J::str(head));
    const long long nc = std::atoll(changed.c_str()), nu = std::atoll(untracked.c_str());
    g.set("dirty", J::boolean(nc + nu > 0));
    g.set("changed_tracked_files", J::integer(nc));
    g.set("untracked_files", J::integer(nu));
    g.set("diff_head_sha1", diff.empty() ? J() : J::str(diff));
    g.set("note", J::str("the source at the time of the run, not necessarily the source the binary was built from if it was edited after the build"));
    return g;
}

// --truth-compare A,B: the grid fields of two runs (their OUT folders) frame by frame: the rms of the difference of the
// faces over the rms of A's faces, and the same for the pressure (run-to-run spread of the card, the --rerun check).
int compareTruth(const std::string& spec) {
    const std::size_t comma = spec.find(',');
    if (comma == std::string::npos) { std::fprintf(stderr, "--truth-compare wants A,B\n"); return 2; }
    const fs::path a = fs::path(spec.substr(0, comma)) / "truth" / "frames", b = fs::path(spec.substr(comma + 1)) / "truth" / "frames";
    std::vector<std::string> names;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(a, ec)) if (e.is_directory() && fs::exists(b / e.path().filename())) names.push_back(e.path().filename().string());
    std::sort(names.begin(), names.end());
    int frames = 0;
    double velMax = 0.0, presMax = 0.0, velLast = 0.0, presLast = 0.0;
    long long identical = 0;
    for (const std::string& n : names) {
        double dv = 0, rv = 0, dp = 0, rp = 0;
        bool any = false, same = true;
        for (const char* f : {"u", "v", "w", "pressure"}) {
            truth::NpyArray x, y;
            std::string err;
            if (!truth::readNpy(a / n / (std::string(f) + ".npy"), x, err) || !truth::readNpy(b / n / (std::string(f) + ".npy"), y, err)) continue;
            if (x.descr != "<f4" || x.data.size() != y.data.size()) { std::fprintf(stderr, "%s/%s: different arrays\n", n.c_str(), f); return 1; }
            any = true;
            if (x.data != y.data) same = false;
            const bool p = std::strcmp(f, "pressure") == 0;
            for (std::size_t i = 0; i < x.count(); ++i) {
                const double d = (double)y.f32()[i] - x.f32()[i], r = x.f32()[i];
                (p ? dp : dv) += d * d; (p ? rp : rv) += r * r;
            }
        }
        if (!any) continue;
        ++frames;
        if (same) ++identical;
        velLast = rv > 0 ? std::sqrt(dv / rv) : 0.0; presLast = rp > 0 ? std::sqrt(dp / rp) : 0.0;
        velMax = std::max(velMax, velLast); presMax = std::max(presMax, presLast);
    }
    std::printf("TRUTH_COMPARE frames=%d identical=%lld vel_rms_diff_over_rms_max=%.6e vel_last=%.6e pressure_rms_diff_over_rms_max=%.6e pressure_last=%.6e\n",
                frames, identical, velMax, velLast, presMax, presLast);
    return frames > 0 ? 0 : 1;
}

bool listHas(const std::string& list, const char* item) {
    std::size_t p = 0;
    while (p <= list.size()) {
        const std::size_t q = list.find(',', p);
        if (list.compare(p, (q == std::string::npos ? list.size() : q) - p, item) == 0 && std::strlen(item) == (q == std::string::npos ? list.size() : q) - p) return true;
        if (q == std::string::npos) break;
        p = q + 1;
    }
    return false;
}

// --param NAME=VALUE (the channel path since plan step 14, the rig path since 2026-11-30): solver settings by their
// Params name, applied in the order given.  false (and a message) for an unknown name.
bool applySolverParamOverrides(MACWater3D::Params& p, const Options& o) {
    // 2026-12-03 (bug scan P2-O1 / P2-O3): every field of MACWater3D::Params can be set by its name (the list:
    // Sim/Water3D/water3d_params_list.h; before, a hand-kept table lacked useAPIC, flipBlend, densityProjection,
    // viscositySlipWalls and others), and a value that is not a number / a whole number / 0 or 1 stops the run
    // (before, "filmEdgeBrake=true" and "=abc" were read as 0).  Not settable here: what the scene's geometry and
    // seeding were built with (set those with the scene's own options), and the parked two-phase mode.
    static const char* const kBuiltWith[] = {"particlesPerCell", "borderThickness", "maxParticles", "openTop", "outletPlusX", "liquidFillsBox"};
    for (const auto& kv : o.solverParams) {
        const std::string& n = kv.first;
        for (const char* b : kBuiltWith)
            if (n == b) { std::fprintf(stderr, "--param %s: the scene is built with this setting; it cannot be changed after the set-up\n", n.c_str()); return false; }
        if (n.rfind("twoPhase", 0) == 0 || n == "airDensity") { std::fprintf(stderr, "--param %s: the two-phase air mode is not part of this tool's scenes\n", n.c_str()); return false; }
        std::string why;
        if (!water3d_params::setByName(p, n, kv.second, &why)) { std::fprintf(stderr, "--param %s=%s: %s\n", n.c_str(), kv.second.c_str(), why.c_str()); return false; }
    }
    return true;
}

}  // namespace

#include "tools/water3d_rig_run.h"   // --scene rig (2026-11-29)

int main(int argc, char** argv) {
    // --rerun RUN.json (plan step 15): the options of the run that wrote the file (its "command_line", without --out),
    // then the options given here (later options win; give --out).  Every solver setting is then set from the file's
    // "params" (see below) and the geometry is checked against it.
    std::vector<std::string> args(argv + 1, argv + argc);
    truth::J rerunJson;
    for (std::size_t i = 0; i + 1 < args.size(); ++i) {
        if (args[i] != "--rerun") continue;
        std::string err;
        if (!truth::parseJsonFile(args[i + 1], rerunJson, err)) { std::fprintf(stderr, "--rerun %s: %s\n", args[i + 1].c_str(), err.c_str()); return 2; }
        const truth::J* cl = rerunJson.get("command_line");
        if (!cl || cl->t != truth::J::T::Arr) { std::fprintf(stderr, "--rerun %s: no command_line\n", args[i + 1].c_str()); return 2; }
        std::vector<std::string> merged;
        for (std::size_t q = 0; q < cl->a.size(); ++q) {
            const std::string& s = cl->a[q].s;
            if ((s == "--out" || s == "--rerun") && q + 1 < cl->a.size()) { ++q; continue; }
            merged.push_back(s);
        }
        for (std::size_t q = 0; q < args.size(); ++q) merged.push_back(args[q]);
        args = merged;
        break;
    }
    std::vector<char*> av{argv[0]};
    for (std::string& s : args) av.push_back(&s[0]);
    Options o;
    if (!parse((int)av.size(), av.data(), o)) return 2;
    for (std::size_t q = 0; q < args.size(); ++q) {   // the options as run, without --rerun (run.json's "command_line")
        if (args[q] == "--rerun" && q + 1 < args.size()) { ++q; continue; }
        o.argvAll.push_back(args[q]);
    }
    if (!o.truthCompare.empty()) return compareTruth(o.truthCompare);
    if (!o.read.empty()) {
        StateHeader h; std::vector<float> rec; std::string err;
        if (!readState(o.read, h, rec, err)) { std::fprintf(stderr, "%s: %s\n", o.read.c_str(), err.c_str()); return 1; }
        std::printf("state version=%u count=%llu frame=%d time=%.9f frame_time=%.9f interval=%.9f grid=%dx%dx%d cell=%g m tank=%g,%g,%g m origin=%g,%g,%g particle_volume=%g m^3 flags=%u\n",
                    h.version, (unsigned long long)h.count, h.frame, h.time, h.frameTime, h.frameInterval, h.nx, h.ny, h.nz, h.cellSize,
                    h.tank[0], h.tank[1], h.tank[2], h.origin[0], h.origin[1], h.origin[2], h.particleVolume, h.flags);
        if (h.count > 0) std::printf("first x=%g y=%g z=%g u=%g v=%g w=%g\n", rec[0], rec[1], rec[2], rec[3], rec[4], rec[5]);
        return 0;
    }
    if (!o.compare.empty()) return compareProbes(o);
    if (o.out.empty() || !(o.fps > 0.0) || !(o.seconds >= 0.0)) { usage(); return 2; }
    if (o.scene == "rig") return runRig(o);   // the rig (2026-11-29): its own path, tools/water3d_rig_run.h
    // 2026-12-04, the mirror of bug scan P2-O1: these options are read by the rig's path only.  Every other scene took them
    // and did nothing, exit 0 (--scene channel --dye 1 --dye-start 2 dyed from the first step, --film 1 ran without a film
    // model, --rate-at changed no rate, --pictures-every 5 wrote every picture).  Refused here, as the rig refuses the other
    // scenes' options.  A switch or an amount given as 0 asks nothing and passes.
    {
        struct RigOnly { const char* option; bool zeroAsksNothing; };
        static const RigOnly kRigOnly[] = {
            {"--cut-diag", true}, {"--dye-map-every", true}, {"--dye-probe", true}, {"--dye-start", false}, {"--dye-stop", false}, {"--fast-diag", true},
            {"--fast-diag-max", false}, {"--film", true}, {"--film-angle", false}, {"--film-until", true}, {"--jet-dump", true}, {"--jet-window", false},
            {"--pictures-every", false}, {"--plate-dye", false}, {"--plate-dye-at", false}, {"--plate-dye-colour", false}, {"--plate-dye-colours", false},
            {"--plate-dye-mm", false}, {"--plate-dye-pulse", false}, {"--plate-dye-rate", false}, {"--plate-dye-start", false}, {"--plate-dye-stop", false},
            {"--plate-dye-where", false}, {"--plate-dye-y", false}, {"--rate-at", false}, {"--rebound-diag", true}, {"--rig-air-mm", true},
            {"--rig-dye-at", false}, {"--rig-face-inlet", true}, {"--rig-fill-mm", true}, {"--rig-level-profile", true}, {"--rig-no-inflow", true},
            {"--rig-ramp-s", false}, {"--rig-section", false}, {"--rig-slice", false}, {"--rig-straightener", true}, {"--rig-wake", true}, {"--secondary", true},
            {"--section-from", false}, {"--sheet-diag", true}, {"--straight-baffle-x", false}, {"--straight-baffle-y", false}, {"--straight-bar-mm", false},
            {"--straight-hole-mm", false}, {"--straight-offset-mm", false}, {"--straight-plate-x", false}, {"--straight-thick-mm", false},
            {"--surface-factor", false}, {"--surface-kernel", false}, {"--surface-radius", false}, {"--surface-wall-fill", true}, {"--surface-clip", true}, {"--test-particle", false},
            // the rig's start options (RIG_*; a --set RIG_* is refused below)
            {"--rig-mode", false}, {"--rig-inlet", false}, {"--rig-lps", false}, {"--rig-dye", false}, {"--rig-dye-colours", false}, {"--rig-dye-colour", false},
            {"--rig-notch-w-mm", false}, {"--rig-notch-d-mm", false}, {"--rig-sill-mm", false}, {"--rig-hole-mm", false}, {"--rig-cc", false},
            {"--rig-plate-x", false}, {"--rig-plate-deg", false}, {"--rig-pins", false}, {"--rig-friction", false}};
        bool refused = false;
        for (const RigOnly& n : kRigOnly) {
            if (!o.given.count(n.option)) continue;
            const auto gv = o.givenValue.find(n.option);
            if (n.zeroAsksNothing && gv != o.givenValue.end() && gv->second == "0") continue;
            std::fprintf(stderr, "%s is used by --scene rig only (this is --scene %s); remove it\n", n.option, o.scene.c_str());
            refused = true;
        }
        bool sceneSetToRig = false;   // --set SCENE=rig without --scene rig: the start options then build the rig's tank, RIG_* belong to it
        for (const auto& kv : o.sets) if (kv.first == "SCENE" && kv.second == "rig") sceneSetToRig = true;
        if (!refused && !sceneSetToRig) {   // (a refused --rig-* option above is in `sets` as its RIG_* too: named once)
            for (const auto& kv : o.sets) {
                if (kv.first.rfind("RIG_", 0) != 0) continue;
                std::fprintf(stderr, "--set %s=%s: a start option of the rig (this is --scene %s); remove it\n", kv.first.c_str(), kv.second.c_str(), o.scene.c_str());
                refused = true;
            }
        }
        if (refused) return 2;
    }
    if (o.secondaryFull || !o.secSettings.empty()) { std::fprintf(stderr, "--secondary-full / --sec: the rig only (--scene rig)\n"); return 2; }
    if (o.levelSet || o.lsDiag || o.surfaceLs) { std::fprintf(stderr, "--level-set / --ls-diag / --surface-ls: the rig only (--scene rig; elsewhere --param levelSetGhost=1 / levelSetMask=1)\n"); return 2; }
    // The channel's inlet, chosen by plan step 10 on 2026-11-24 (reports/step10-solver-damping-2026-11-24.md): of the
    // inlet speeds, carriers and time steps tried in the channel with its three plates, 2 cm/s mean (0.2 L/s) with
    // APIC and the usual 20 ms time step cap was the least damped setting (3.9 x water at the plates' gap against 5.6
    // for 3 cm/s) that kept every check and clear vortices behind all three plates (a 10 ms cap damps less, 3.5 x,
    // but moves the inlet profile 2.9 % off, over its 2 % limit).  --old-settings 1: 0.3 L/s.
    if (o.inletLps < 0.0f) o.inletLps = (o.oldSettings || o.scene != "channel") ? 0.3f : 0.2f;
    std::map<std::string, std::string> opts;
    if (o.scene == "cylinder" || o.scene == "plate") {   // plan step 13: the slot at 0 deg sized by the body (Schaefer-Turek 2D)
        o.benchBody = o.scene;
        o.scene = "slot";
        o.slotAngle = 0.0f;
        o.slotPlenumMM = 0.0f;
        o.slotGapMM = o.cylHD * o.cylDmm;
        o.slotLenMM = o.cylLenD * o.cylDmm;
        // the cylinder: Schaefer-Turek's parabola, the channel started with it; the plate: a uniform stream (the published
        // plate data are for a uniform approach flow), the channel started with that stream everywhere and the inlet at the
        // full rate.  Started at rest, a plate at 2 mm blew up at the first step for most sizes (2-1775 m/s; also with the
        // solver before step 13 and not with the density projection off; seen 2026-11-25, not located)
        o.slotParabola = true;
        if (o.benchBody == "plate") o.rampS = 0.0f;
        if (o.cylRe > 0.0f) o.viscosityX = (float)((double)o.slotSpeed * 0.001 * o.cylDmm / ((double)o.cylRe * 1.0e-6));
    }
    if (!sceneOptions(o.scene, opts)) { std::fprintf(stderr, "unknown scene %s\n", o.scene.c_str()); return 2; }
    const auto& names = Water3DSetup::startOptionNames();
    for (const auto& kv : o.sets) {
        if (kv.first == "EMITTER_STOP") { setenv("VIZIOR_WATER3D_EMITTER_STOP", kv.second.c_str(), 1); continue; }
        if (std::find(names.begin(), names.end(), kv.first) == names.end()) {
            std::fprintf(stderr, "--set %s: not a start option\n", kv.first.c_str());
            return 2;
        }
        opts[kv.first] = kv.second;
    }
    if (o.scene == "slot") {   // plan step 11: the tank from the slot's size, its depth a few cells
        const double cell = 0.001 * std::atof(opts["CELL_MM"].c_str());
        if (!o.benchBody.empty()) o.slotMarginMM = (float)(3000.0 * cell);   // plan step 13: slabs of 3 cells above and below
        double X, Y, Z;
        slot::tankFor(o.slotAngle, 0.001 * o.slotGapMM, 0.001 * o.slotLenMM, 0.001 * o.slotPlenumMM, 0.001 * o.slotMarginMM,
                      o.slotDepthCells * cell, X, Y, Z);
        char tk[96];
        std::snprintf(tk, sizeof(tk), "%.6f,%.6f,%.6f", X, Y, Z);
        if (!opts.count("TANK")) opts["TANK"] = tk;
        o.inlet = true;
    }
    if (o.brk == "setup" && opts.count("EMITTER_LPS")) {   // deliberate error: a mis-copied flow rate (+10 %)
        opts["EMITTER_LPS"] = std::to_string(1.1 * std::atof(opts["EMITTER_LPS"].c_str()));
    }
    const bool box = (o.scene == "box");             // plan step 10: a closed box full of water, no gravity, free slip
    const bool slotScene = (o.scene == "slot");      // plan step 11: flow between two SDF plates
    const bool channel = (o.scene == "channel") || box || slotScene;   // the box and the slot run through the channel's set-up (full, no plates)
    if (box && o.inlet) { std::fprintf(stderr, "--scene box has no inlet\n"); return 2; }
    // 2026-12-04 (bug scan P2-C1): the channel with its inlet is a full conduit; gravity is folded into the pressure there,
    // which holds only without a free surface.  With --fill-mm it ran a free surface with gravity 0 (exit 0).  Refused.
    if (channel && o.inlet && o.fillMM > 0.0f) {
        std::fprintf(stderr, "--fill-mm with an inlet: the channel with its inlet runs full of water (gravity is folded into the pressure, which holds only "
                             "without a free surface). Give --inlet 0 with --fill-mm, or use --scene rig for a part-filled trough with a through-flow\n");
        return 2;
    }
    if (o.ink && !(o.scene == "channel" && o.inlet)) { std::fprintf(stderr, "--ink needs --scene channel --inlet 1\n"); return 2; }
    if (o.dye && !(o.scene == "channel" && o.inlet)) { std::fprintf(stderr, "--dye needs --scene channel --inlet 1\n"); return 2; }
    if (o.dye && o.dyeFactor != 1 && o.dyeFactor != 2) { std::fprintf(stderr, "--dye-factor 1|2\n"); return 2; }
    if (o.dye && o.dyeKind != "streaks" && o.dyeKind != "sheets" && o.dyeKind != "stripes" && o.dyeKind != "lines" && o.dyeKind != "jets") { std::fprintf(stderr, "--dye-ports stripes|lines|jets|streaks|sheets\n"); return 2; }
    if (o.dye && o.dyeInterp != "df" && o.dyeInterp != "trilinear") { std::fprintf(stderr, "--dye-interp df|trilinear\n"); return 2; }
    if (o.dye && (o.dyeJetsAcross < 1 || o.dyeJetsAcross > 4)) { std::fprintf(stderr, "--dye-jets-across 1|2|3|4\n"); return 2; }
    if (o.dye && !(o.dyeJetMM >= 2.0f && o.dyeJetMM <= 40.0f)) { std::fprintf(stderr, "--dye-jet-mm wants 2 to 40 mm\n"); return 2; }
    if (o.dyeFill > 2) { std::fprintf(stderr, "--dye-fill 0|1|2 (the colour)\n"); return 2; }
    if (o.dye && (o.dyeLines < 1 || o.dyeLines > 4)) { std::fprintf(stderr, "--dye-lines 1|2|3|4\n"); return 2; }
    if (o.dye && !(o.dyeStripeMM >= 1.0f)) { std::fprintf(stderr, "--dye-stripe-mm wants 1 mm or more\n"); return 2; }
    if (o.dye && o.dyeScheme != "tracers" && o.dyeScheme != "grid") { std::fprintf(stderr, "--dye-scheme tracers|grid\n"); return 2; }
    if (o.dye && (o.dyeTracers < 1 || o.dyeTracers > 3)) { std::fprintf(stderr, "--dye-tracers 1|2|3\n"); return 2; }
    if (o.dye && o.dyeCount != "tent" && o.dyeCount != "cell") { std::fprintf(stderr, "--dye-count tent|cell\n"); return 2; }
    if (o.dye && o.dyeColours != 2 && o.dyeColours != 3) { std::fprintf(stderr, "--dye-colours 2|3\n"); return 2; }
    if (o.dye && (o.dyePulseOn < 0.0f || o.dyePulseOff < 0.0f || ((o.dyePulseOn > 0.0f) != (o.dyePulseOff > 0.0f)))) { std::fprintf(stderr, "--dye-pulse ON,OFF: both above 0 (or 0,0 for steady)\n"); return 2; }
    if (o.dyeMacCormack) o.dyeScheme = "grid";   // the MacCormack comparison is a grid scheme
    const bool plateFriction = o.plateFriction != 0;   // plan step 11: the plates hold the water at their surface (default)
    if (!o.tg.empty() && !box) { std::fprintf(stderr, "--tg needs --scene box\n"); return 2; }

    // ---- set up exactly as the viewer's bake of the workspace as set up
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
    cfg.water3DBackendMode = (o.backend == "cpu") ? 1 : 2;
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
    cfg.water3DMaxParticles = std::clamp(cfg.water3DMaxParticles, 10000, 50000000);   // as the viewer's panels do
    MACWater3D w3(1, 1, 1, 1.0f, Water3DSetup::kDtInitial);
    // Params::pressureReflectionSmoothLimit (2026-12-03): one line, however the run ends, on how often and how widely the
    // limit acted (a smooth flow must show steps_limited=0); printed only when the limit is on
    struct ReflectionLine {
        const MACWater3D& sim;
        ~ReflectionLine() {
            const MACWater3D::PressureSolveTotals& pt = sim.pressureSolveTotals();   // review B9: how the pressure solves ended
            if (pt.steps > 0)
                std::printf("RUN_SOLVE steps=%lld solves_per_step=%.2f iterations_per_solve=%.2f iterations_per_step=%.2f cap_hits=%lld steps_with_cap_hit=%lld breakdowns=%lld\n",
                            pt.steps, (double)pt.solves / (double)pt.steps, pt.solves > 0 ? (double)pt.iterations / (double)pt.solves : 0.0,
                            (double)pt.iterations / (double)pt.steps, pt.capHits, pt.stepsWithCapHit, pt.breakdowns);
            const MACWater3D::ReflectionLimitTotals& rt = sim.reflectionLimitTotals();
            if (rt.steps <= 0 || sim.reflectionSmoothLimitInUse() <= 0.0f) return;
            const double ns = (double)rt.steps;
            std::printf("RUN_REFLECTION smooth_limit=%g gravity_x=%g steps=%lld steps_limited=%lld limited_cells_per_step=%.2f stopped_cells_per_step=%.2f "
                        "liquid_cells_per_step=%.0f limited_share_of_liquid=%.6f max_limited_cells=%d\n",
                        (double)sim.reflectionSmoothLimitInUse(), (double)sim.params.pressureReflectionSmoothGravity, rt.steps, rt.limitedSteps,
                        rt.limitedCells / ns, rt.stoppedCells / ns, rt.liquidCells / ns,
                        rt.liquidCells > 0.0 ? rt.limitedCells / rt.liquidCells : 0.0, rt.maxLimitedCells);
        }
    } reflectionLine{w3};
    w3.strictBackend = (o.backend != "cpu");   // a card run never goes on with the CPU solver (MACWater3D::fault, 2026-12-03)
    if (o.brk == "no_push") w3.solidTest.noPush = true;
    if (o.brk == "nan_face") w3.faultTestNaNStep = 3;   // deliberate error: one NaN velocity face at step 3 (the run must stop with RUN_ERROR)
    if (o.brk == "nan_particle") w3.faultTestNaNParticleStep = 3;   // deliberate error: the first particle's velocity NaN from step 3 on (the scan's P2-N3)
    if (o.brk == "corr_inflow") w3.correctionKeepsInflowFaces = true;   // deliberate error (CPU): the correction field carries the inflow velocity (review G, 8)
    if (o.brk == "no_extend") w3.solidTest.noLiquidExtend = true;
    if (o.brk == "outlet_backflow") w3.solidTest.outletBackflow = true;
    if (o.brk == "ink_unsorted") w3.inkTestUnsorted = true;
    if (o.brk == "ink_skip") w3.inkTestSkip = true;
    if (slotScene) w3.solidTest.slipBoxWallsOnly = true;   // the front and back walls free slip, the plates as in the channel
    // wall friction (plan step 11): deliberate errors and the measuring switch
    if (o.brk == "friction_staircase") w3.solidTest.frictionStaircase = true;
    if (o.brk == "friction_free_mirror") w3.solidTest.frictionFreeMirror = true;
    if (o.brk == "friction_all_solids") w3.solidTest.frictionAllSolids = true;
    if (o.brk == "friction_inside_to_wall") w3.solidTest.frictionInsideToWall = true;
    if (o.brk == "friction_mirror_closed_only") w3.solidTest.frictionMirrorClosedOnly = true;
    if (channel) {
        // 2026-12-04 (patch review F3): the channel, the box, the slot and the benchmark bodies are built by this tool
        // AFTER the start as set up, with its own solver block (--solver-fixes, --param, ...).  The recipe's start options
        // would act on the scene that is thrown away, or be overwritten: refused here, with the option that does work.
        static const char* const kRecipeOptions[] = {"FIXES", "PARAM", "FILM", "FILM_ANGLE", "FILM_BRAKE", "FILM_UNTIL", "SURFACE", "SURFACE_STEP"};
        for (const auto& kv : o.sets)
            for (const char* name : kRecipeOptions)
                if (kv.first == name) {
                    std::fprintf(stderr, "--set %s: scene %s builds its solver from this tool's own options; use --solver-fixes 0|1 and --param NAME=VALUE (the film model is for free-surface scenes)\n",
                                 name, o.scene.c_str());
                    return 2;
                }
    }
    {
        std::string recipeRefused;   // FIXES / FILM / PARAM given with --set (2026-12-03: the shared recipe, Water3DSetup::applyRecipe)
        if (!Water3DSetup::startAsSetUp(w3, cfg, &recipeRefused)) { std::fprintf(stderr, "%s\n", recipeRefused.c_str()); return 2; }
    }
    // 2026-12-03 (bug scan P2-B1): the backend that runs is the one asked for.  Before, a missing card gave a CPU run with
    // exit 0 (the card-only physics silently off).
    if (o.backend != "cpu" && !w3.isCudaEnabled()) {
        std::printf("RUN_ERROR no usable graphics card: this run was asked for on the card (--backend cuda, the default); use --backend cpu for the CPU solver\n");
        std::fprintf(stderr, "no usable graphics card (--backend cuda); nothing was run\n");
        return 3;
    }

    const Vec3 tank = w3.tankInterior();
    const Vec3 origin = w3.tankOrigin();
    std::vector<Water3DSetup::ChannelPlate> plates;
    const slot::Geom slotGeom = slot::geomFor(o.slotAngle, 0.001 * o.slotGapMM, 0.001 * o.slotLenMM, tank);
    const float kObstacleRadius = 0.010f;
    obst::Body bench;   // plan step 13: the benchmark body (--scene cylinder | plate)
    const Vec3 obstacleCentre{0.150f, 0.5f * tank.y, 0.5f * tank.z};   // tank metres
    // Channel flow (plan step 8): the inlet is a nozzle the size of the whole left face (the step-4 emitter:
    // exact flow-rate bookkeeping, the laminar duct profile of White eq. 3-48 or flat, faces scaled to exactly Q,
    // particles seeded in the slab each step sweeps), the outlet the whole right face at p = 0
    // (Params::outletPlusX), the conduit full (Params::liquidFillsBox).  Gravity is folded into the pressure: in
    // a closed conduit completely full of uniform water it only adds the hydrostatic part rho g (H - y), which
    // moves nothing, and a p = 0 outlet cannot hold that part (it would drain the bottom and draw water in at
    // the top; --break outlet_gravity).
    const bool flow = channel && o.inlet;
    MACWater3D::EmitterSpec inletSpec;
    double inletMean = 0.0;      // m/s, Q / A of the inlet
    long long particlesFull = 0; // the particles of the full channel at the start
    if (channel) {
        if (o.plates && !box && !slotScene && o.obstacle.empty()) plates = Water3DSetup::channelPlates(tank);
        if (!o.plateNames.empty()) { std::vector<Water3DSetup::ChannelPlate> kept; for (const auto& p : plates) if (o.plateNames.find(p.name) != std::string::npos) kept.push_back(p); plates = kept; }
        for (const auto& p : plates) {
            MACWater3D::SolidSpec ps = Water3DSetup::channelPlateSolid(p, tank);
            ps.wallFriction = plateFriction;
            w3.addSolid(ps);
        }
        if (slotScene) for (const MACWater3D::SolidSpec& ss : slot::solids(slotGeom, tank, plateFriction)) w3.addSolid(ss);
        if (!o.benchBody.empty()) {   // plan step 13: the cylinder or the plate (obst::Body)
            const double D = 0.001 * o.cylDmm;
            bench.cylinder = (o.benchBody == "cylinder");
            bench.present = o.bodyPresent != 0;
            bench.D = D;
            bench.R = 0.5 * D;
            bench.chord = D;
            bench.thick = o.plateThickMM > 0.0f ? 0.001 * o.plateThickMM : 2.0 * w3.dx;
            bench.angleDeg = o.plateAngle;
            bench.Ubar = o.slotSpeed;
            bench.cx = slotGeom.x0 + 2.0 * D;
            bench.cy = bench.cylinder ? slotGeom.my - 0.5 * slotGeom.h + 2.0 * D : slotGeom.my;
            // the control volume: 1.5 D in front, 2.5 D behind, 1.4 D above and below the centre (inside the 4.1 D channel)
            bench.ax = bench.cx - 1.5 * D; bench.bx = bench.cx + 2.5 * D;
            bench.ay = bench.cy - 1.4 * D; bench.by = std::min(bench.cy + 1.4 * D, slotGeom.my + 0.5 * slotGeom.h - 0.25 * D);
            if (bench.present) w3.addSolid(obst::solidOf(bench, tank, plateFriction));
        }
        if (!o.obstacle.empty()) {   // plan step 11: a sphere or a spanwise cylinder instead of the plates
            MACWater3D::SolidSpec ob;
            ob.name = o.obstacle;
            ob.center = {obstacleCentre.x, obstacleCentre.y, obstacleCentre.z};
            ob.radius = kObstacleRadius;
            ob.thicken = false;
            ob.wallFriction = plateFriction;
            if (o.obstacle == "sphere") ob.shape = MACWater3D::SolidShape::Sphere;
            else if (o.obstacle == "cylinder") {
                ob.shape = MACWater3D::SolidShape::Cylinder;
                ob.axis = {0.0f, 0.0f, 1.0f};
                ob.widthAxis = {1.0f, 0.0f, 0.0f};
                ob.length = tank.z + 0.016f;   // through the front and back walls
            } else { std::fprintf(stderr, "--obstacle sphere|cylinder\n"); return 2; }
            w3.addSolid(ob);
        }
        w3.refreshSolids();
        const float fy = (o.fillMM > 0.0f) ? (origin.y + 0.001f * o.fillMM) / (w3.ny * w3.dx) : 1.0f;
        std::vector<Vec3> pos, vel;
        Water3DSetup::latticeBlock(w3, 1.0f, fy, 1.0f, pos, vel);
        if (flow) {
            // the channel's inlet (Water3DSetup::channelInletSpec, shared with the viewer's channel scene)
            const bool flat = (o.profile == "flat") || o.brk == "flat_profile";
            inletSpec = Water3DSetup::channelInletSpec(w3, o.inletLps, flat, o.startFlow ? 0.0f : std::max(0.0f, o.rampS),
                                                       o.brk == "inlet_rate" ? 1.1f : 1.0f);
            if (slotScene) {   // a nozzle on the left wall in front of the slot's lower mouth, the slot's rate (flat)
                inletSpec.profile = MACWater3D::EmitterProfile::Plug;
                if (o.benchBody == "cylinder") {   // plan step 13: Schaefer-Turek's parabolic inflow (plane Poiseuille across the gap, uniform in depth)
                    inletSpec.shape = MACWater3D::EmitterShape::Slot;
                    inletSpec.profile = MACWater3D::EmitterProfile::Parabolic;
                }
                inletSpec.center = Vec3{1.0e-4f * w3.dx, (float)slotGeom.mouthY, 0.5f * tank.z};
                inletSpec.height = (float)std::min(slotGeom.mouthH, (double)tank.y);
                inletSpec.flowRate = (float)((double)o.slotSpeed * slotGeom.h * tank.z) * (o.brk == "inlet_rate" ? 1.1f : 1.0f);
                inletSpec.rampTime = o.slotStart ? std::min(std::max(0.0f, o.rampS), 0.5f * o.slotPre) : std::max(0.0f, o.rampS);
                // --slot-parabola (step 12): the slot already flows at the set rate, so the inlet starts at it too (a ramp
                // from 0 would stop the whole column at once: velocities of metres per second in the first 0.1 s, once a
                // run that never ended)
                if (o.slotParabola && !o.slotStart) inletSpec.rampTime = 0.0f;
                o.inletLps = 1000.0f * inletSpec.flowRate / (o.brk == "inlet_rate" ? 1.1f : 1.0f);   // the FLOW line's set rate
            }
            inletMean = (double)inletSpec.flowRate / ((double)inletSpec.height * tank.z);
            // no particle in the outlet cells: it would leave at the first step and count as outflow
            Water3DSetup::dropOutletParticles(w3, pos, vel);
            if (slotScene && (o.slotStart || o.slotParabola)) {   // the slot at U along its axis (or the exact parabola, step 12), the inlet plenum at the inlet's speed
                for (std::size_t n = 0; n < pos.size(); ++n) {
                    const double x = pos[n].x - origin.x, y = pos[n].y - origin.y;
                    const double nn = slotGeom.n(x, y);
                    if (slotGeom.inSlabRange(x) && nn > 0.0 && nn < slotGeom.h) {
                        const double us = o.slotSpeed * (o.slotParabola && !o.slotStart && o.benchBody != "plate" ? slot::poiseuille(nn, slotGeom.h) : 1.0);
                        vel[n].x = (float)(us * slotGeom.tx); vel[n].y = (float)(us * slotGeom.ty);
                    } else if (x <= slotGeom.x0 && std::fabs(y - slotGeom.mouthY) < 0.5 * slotGeom.mouthH) {
                        vel[n].x = (float)inletMean;
                    }
                }
            }
            if (o.startFlow && !slotScene) {   // the inlet's flow everywhere (the developed duct flow is steady; flat is not)
                MACWater3D::EmitterSpec probe = inletSpec;
                std::map<std::pair<float, float>, float> table;   // the lattice repeats its (y, z): the 100-term series once each
                for (std::size_t n = 0; n < pos.size(); ++n) {
                    const std::pair<float, float> key{pos[n].y, pos[n].z};
                    auto it = table.find(key);
                    if (it == table.end()) {
                        const double a = (double)(pos[n].z - origin.z) - 0.5 * tank.z, b = (double)(pos[n].y - origin.y) - 0.5 * tank.y;
                        it = table.emplace(key, (float)(inletMean * MACWater3D::emitterProfileValue(probe, a, b))).first;
                    }
                    vel[n].x = it->second;
                }
            }
        }
        if (!o.vortex.empty()) {   // a spanwise Taylor vortex: u_theta = U (r/R) exp((1 - r^2/R^2) / 2), no far field
            float vx = 0, vy = 0, vr = 0, vu = 0;
            if (std::sscanf(o.vortex.c_str(), "%f,%f,%f,%f", &vx, &vy, &vr, &vu) != 4 || !(vr > 0.0f)) { std::fprintf(stderr, "--vortex wants X_MM,Y_MM,R_MM,U\n"); return 2; }
            const double x0 = 0.001 * vx, y0 = 0.001 * vy, R = 0.001 * vr;
            for (std::size_t n = 0; n < pos.size(); ++n) {
                const double x = (double)(pos[n].x - origin.x) - x0, y = (double)(pos[n].y - origin.y) - y0;
                const double g = (double)vu / R * std::exp(0.5 * (1.0 - (x * x + y * y) / (R * R)));
                vel[n].x += (float)(-y * g);
                vel[n].y += (float)(x * g);
            }
        }
        if (!o.tg.empty()) {   // Taylor-Green (plan step 10): vortices of side a, the walls on their edges
            float cells = 0.0f, U = 0.0f;
            if (std::sscanf(o.tg.c_str(), "%f,%f", &cells, &U) != 2 || !(cells > 0.0f)) { std::fprintf(stderr, "--tg wants CELLS,U\n"); return 2; }
            const double a = (double)cells * w3.dx, pi = 3.14159265358979323846;
            const double rx = tank.x / a, ry = tank.y / a;
            if (std::fabs(rx - std::round(rx)) > 1e-3 || std::fabs(ry - std::round(ry)) > 1e-3) {
                std::fprintf(stderr, "--tg: the box (%g x %g mm) must be a whole number of vortices of %g mm\n", 1000.0 * tank.x, 1000.0 * tank.y, 1000.0 * a);
                return 2;
            }
            for (std::size_t n = 0; n < pos.size(); ++n) {
                const double x = (double)(pos[n].x - origin.x), y = (double)(pos[n].y - origin.y);
                vel[n].x = (float)(U * std::sin(pi * x / a) * std::cos(pi * y / a));
                vel[n].y = (float)(-U * std::cos(pi * x / a) * std::sin(pi * y / a));
                vel[n].z = 0.0f;
            }
        }
        if (o.pushSpeed != 0.0f) {
            const float pi = 3.14159265358979f;
            for (std::size_t n = 0; n < pos.size(); ++n) {
                const float x = pos[n].x - origin.x, y = pos[n].y - origin.y;
                vel[n].x = o.pushSpeed * std::sin(pi * x / tank.x) * std::cos(pi * y / tank.y);
                vel[n].y = -o.pushSpeed * (tank.y / tank.x) * std::cos(pi * x / tank.x) * std::sin(pi * y / tank.y);
            }
        }
        if (!o.benchBody.empty() && bench.present) {   // plan step 13: none inside the body
            std::size_t keep = 0;
            for (std::size_t n = 0; n < pos.size(); ++n)
                if (w3.solidDistance({pos[n].x - origin.x, pos[n].y - origin.y, pos[n].z - origin.z}) > 0.0f) { pos[keep] = pos[n]; vel[keep] = vel[n]; ++keep; }
            pos.resize(keep); vel.resize(keep);
        }
        Water3DSetup::raiseParticleCap(w3, cfg, (int)std::min<std::size_t>(pos.size() + pos.size() / 4, (std::size_t)50000000));
        w3.addParticlesDirect(pos, vel);
        particlesFull = (long long)pos.size();
        MACWater3D::Params p = w3.params;
        // full: no air in the box, a cell without particles is a gap in the sampling (Params::liquidFillsBox);
        // --break air_holes keeps the old rule (a gap of more than 4 cells is a zero-pressure air cell)
        if (o.fillMM <= 0.0f && o.brk != "air_holes") p.liquidFillsBox = true;
        if (flow) {   // outlet, gravity folded into the pressure, no ghost-fluid surface (Water3DSetup::channelFlowParams)
            const float gravityKept = p.gravity;
            Water3DSetup::channelFlowParams(p, o.brk != "outlet_closed");
            if (o.brk == "outlet_gravity") p.gravity = gravityKept;
        }
        if (o.wallFriction >= 0 || flow) p.freeSlipWalls = !(o.wallFriction != 0);   // default: friction with an inlet
        if (box) { p.gravity = 0.0f; if (o.wallFriction < 0) p.freeSlipWalls = true; }
        if (slotScene && o.wallFriction < 0) p.freeSlipWalls = true;   // the front and back walls: a 2D flow
        w3.setParams(p);
        if (flow) { w3.addEmitter(inletSpec); w3.refreshEmitters(); }
    }
    double nuIntended = 0.0, gIntended = 0.0;   // the set viscosity and gravity (before a step-12 deliberate error)
    {   // the velocity carrier and the viscosity (plan step 10), any scene
        MACWater3D::Params p = w3.params;
        if (o.viscosityX >= 0.0f) p.viscosity = 1.0e-6f * o.viscosityX;   // 0 = inviscid
        if (o.apic >= 0) p.useAPIC = o.apic != 0;
        if (o.flipBlend >= 0.0f) p.flipBlend = o.flipBlend;
        if (o.brk == "pic") { p.useAPIC = false; p.flipBlend = 0.0f; }   // deliberate error: pure PIC, the most damping carrier
        // walls without any friction: also the viscosity solve free slip (the box's default; Params::viscositySlipWalls)
        // (assigned only where this tool decides it: in a scene started as set up, tap10 or the glass, a value from the
        // recipe or --set PARAM= is kept; 2026-12-04, patch review F3)
        if (o.viscSlip >= 0) p.viscositySlipWalls = o.viscSlip != 0;
        else if (channel) p.viscositySlipWalls = (box || slotScene);
        if (o.thetaMin > 0.0f) p.frictionThetaMin = o.thetaMin;
        if (o.viscRelTol > 0.0f) p.viscosityRelTol = o.viscRelTol;
        if (o.viscCheck > 0) p.viscosityCheckSweeps = o.viscCheck;
        if (o.densityProjection >= 0) p.densityProjection = o.densityProjection != 0;
        // plan step 13: the inlet's density fix (default on; 0 = the solver before 2026-11-25)
        if (o.inletDensityFix >= 0) { p.inflowParticlesToFace = o.inletDensityFix != 0; p.densityMeanWithOutlet = o.inletDensityFix == 0; }
        if (o.inflowToFace >= 0) p.inflowParticlesToFace = o.inflowToFace != 0;
        if (o.densityMeanOutlet >= 0) p.densityMeanWithOutlet = o.densityMeanOutlet != 0;
        if (o.densityMeanBand >= 0.0f) p.densityMeanOutletBand = o.densityMeanBand;
        // fixes after plan step 14 (2026-11-25): the solver's own damping.  On where the box is full of water (the
        // channel, the slot, the benchmark bodies, the Taylor-Green box); --solver-fixes 0 = the solver before, to the bit.
        if ((o.solverFixes >= 0) ? (o.solverFixes != 0) : p.liquidFillsBox) Water3DSetup::applySolverFixes(p);
        // --subgrid (2026-11-29): the subgrid turbulence model, off unless asked for
        if (o.subgrid >= 0) p.subgridModel = o.subgrid;
        if (o.subgridC > 0.0f) p.subgridConstant = o.subgridC;
        // --param NAME=VALUE: solver settings by their Params name (diagnosis and the fixes' switches)
        if (!applySolverParamOverrides(p, o)) return 2;
        if (p.subgridModel != 0 && o.backend == "cpu") { std::fprintf(stderr, "--subgrid: the subgrid model runs on the card only (--backend cuda)\n"); return 2; }
        if ((p.levelSetGhost || p.levelSetMask || p.capillaryPressure) && o.backend == "cpu") { std::fprintf(stderr, "levelSetGhost / levelSetMask / capillaryPressure: the level set runs on the card only (--backend cuda)\n"); return 2; }
        // plan step 12: the exact answers use the intended values; the deliberate errors change only the solver's
        nuIntended = p.viscosity; gIntended = p.gravity;
        if (o.brk == "visc_half") p.viscosity *= 0.5f;
        if (o.brk == "rest_gravity") p.gravity *= 1.1f;
        w3.setParams(p);
    }
    // plan step 13: the force meter (tools/water3d_obstacle.h), on the benchmark body or the channel's --obstacle cylinder
    obst::Meter meter;
    bool meterOn = false;
    if (!o.benchBody.empty()) {
        meter.b = bench;
        meterOn = true;
    } else if (o.obstacleForce && o.obstacle == "cylinder") {
        bench.cylinder = true;
        bench.cx = obstacleCentre.x; bench.cy = obstacleCentre.y;
        bench.R = kObstacleRadius; bench.D = 2.0 * kObstacleRadius;
        bench.Ubar = flow ? inletMean : 0.0;
        bench.ax = bench.cx - 2.0 * bench.D; bench.bx = bench.cx + 2.0 * bench.D;
        bench.ay = bench.cy - 1.5 * bench.D; bench.by = bench.cy + 1.5 * bench.D;
        meter.b = bench;
        meterOn = true;
    }
    if (meterOn) {
        meter.nu = nuIntended;
        meter.b.gravity = w3.params.gravity;   // the solver's gravity (folded into the pressure with an inlet: 0)
        meter.from = o.forceFrom >= 0.0f ? (double)o.forceFrom : 0.5 * o.seconds;
    }
    // Ink ports (plan step 9) on the inlet face: Y,Z the centre (mm, tank), W along z, H along y, colour, schedule
    using PortMM = Water3DSetup::InkPortMM;   // shared with the viewer's channel scene (its default four ports)
    std::vector<PortMM> portsMM;
    float portDepthFrac = 0.04f;   // the widest port's share of the depth (the ink panel's full colour)
    if (o.ink) {
        if (o.inkPorts.empty()) {
            if (o.inkKind != "streaks" && o.inkKind != "sheets" && o.inkKind != "stripes") { std::fprintf(stderr, "--ink-ports streaks|sheets|stripes\n"); return 2; }
            if (!(o.inkStripeMM >= 1.0f)) { std::fprintf(stderr, "--ink-stripe-mm wants 1 mm or more\n"); return 2; }
            const int kind = (o.inkKind == "stripes") ? Water3DSetup::kInkStripes : (o.inkKind == "sheets") ? Water3DSetup::kInkSheets : Water3DSetup::kInkStreaks;
            portsMM = Water3DSetup::channelInkPorts(kind, 1000.0f * tank.z, 1000.0f * tank.y, o.inkStripeMM);
        } else {
            for (const std::string& ps : o.inkPorts) {
                PortMM pm{};
                if (std::sscanf(ps.c_str(), "%f,%f,%f,%f,%d,%f,%f,%f", &pm.y, &pm.z, &pm.w, &pm.h, &pm.colour, &pm.start, &pm.on, &pm.off) != 8 ||
                    !(pm.w > 0.0f && pm.h > 0.0f) || pm.colour < 0 || pm.colour > 1 || (pm.off > 0.0f && !(pm.on > 0.0f))) {
                    std::fprintf(stderr, "--ink-port wants Y_MM,Z_MM,W_MM,H_MM,COLOUR(0|1),START_S,ON_S,OFF_S\n");
                    return 2;
                }
                portsMM.push_back(pm);
            }
        }
        // deliberate error ink_frame: the ports placed in grid metres as if they were tank metres (off by the walls)
        const Vec3 po = (o.brk == "ink_frame") ? Vec3{0.0f, 0.0f, 0.0f} : origin;
        portDepthFrac = 0.0f;
        for (const PortMM& pm : portsMM) {
            w3.inkPorts.push_back(Water3DSetup::inkPortFromMM(pm, po));
            portDepthFrac = std::max(portDepthFrac, 0.001f * pm.w / tank.z);
            if (o.brk == "ink_seed") {   // deliberate error: each port is also a nozzle of its own (more water comes in)
                MACWater3D::EmitterSpec es = inletSpec;
                es.profile = MACWater3D::EmitterProfile::Plug;
                es.center = Vec3{1.0e-4f * w3.dx, 0.001f * pm.y, 0.001f * pm.z};
                es.width = 0.001f * pm.w; es.height = 0.001f * pm.h;
                es.flowRate = (float)(inletMean * 1.0e-6 * pm.w * pm.h);
                es.inflowBoundary = false;
                w3.addEmitter(es);
            }
        }
        if (o.brk == "ink_seed") w3.refreshEmitters();
        w3.inkMoved = (o.inkMoved == "keep") ? MACWater3D::InkMoved::Keep : MACWater3D::InkMoved::Nearest;
        if (o.brk == "ink_zero") w3.inkMoved = MACWater3D::InkMoved::Zero;
        if (o.brk == "ink_blend") w3.inkMoved = MACWater3D::InkMoved::Blend;
        w3.inkEnabled = true;
        w3.resetInkCounters();
    }
    // Dye (2026-11-27): the same layouts as the ink, on the dye grid; the solver carries it after every step
    std::vector<PortMM> dyePortsMM;
    if (o.dye) {
        const int kind = (o.dyeKind == "stripes") ? Water3DSetup::kInkStripes : (o.dyeKind == "sheets") ? Water3DSetup::kInkSheets : Water3DSetup::kInkStreaks;
        dyePortsMM = (o.dyeKind == "lines") ? Water3DSetup::channelDyeLines(o.dyeLines, 1000.0f * tank.z, 1000.0f * tank.y)
                   : (o.dyeKind == "jets") ? Water3DSetup::channelDyeJets(o.dyeLines, o.dyeJetsAcross, o.dyeJetMM, 1000.0f * tank.z, 1000.0f * tank.y)
                                            : Water3DSetup::channelInkPorts(kind, 1000.0f * tank.z, 1000.0f * tank.y, o.dyeStripeMM);
        w3.dyePorts.clear();
        for (const PortMM& pm : dyePortsMM) w3.dyePorts.push_back(Water3DSetup::inkPortFromMM(pm, origin));
        for (MACWater3D::InkPort& p : w3.dyePorts) { p.on = o.dyePulseOn; p.off = o.dyePulseOff; }   // pulsed injection (2026-11-28); 0, 0 = steady
        for (std::size_t q = 0; q < w3.dyePorts.size(); ++q) {   // colours (2026-11-28): from the top down white, green, red (3) or green, red (2)
            // jets: every port of a row has the row's colour (the ports come row by row from the floor up)
            const int rows = (o.dyeKind == "jets") ? o.dyeLines : (int)w3.dyePorts.size();
            const int row = (o.dyeKind == "jets") ? (int)q / std::max(1, o.dyeJetsAcross) : (int)q;
            w3.dyePorts[q].colour = Water3DSetup::dyePortChannel(row, rows, o.dyeColours);
            if (q < dyePortsMM.size()) dyePortsMM[q].colour = w3.dyePorts[q].colour;
        }
        w3.dyeFactor = o.dyeFactor;
        w3.dyeScheme = (o.dyeScheme == "grid") ? 0 : 1;
        w3.dyeTracersPerAxis = o.dyeTracers;
        w3.dyeDepositTent = (o.dyeCount != "cell");
        w3.dyeMacCormack = o.dyeMacCormack;
        if (o.dyeWallBand >= 0.0f) w3.dyeWallBandCells = o.dyeWallBand;
        w3.dyeTracerInterp = (o.dyeInterp == "trilinear") ? 0 : 1;
        if (o.dyeFlux >= 0) w3.dyeFluxForm = o.dyeFlux != 0;
        if (o.dyeWallsBefore >= 0) w3.dyeWallsBefore = o.dyeWallsBefore != 0;
        w3.dyeEnabled = true;
        w3.clearDye();
        if (o.dyeFill >= 0) w3.dyeFillTracers(o.dyeFill);   // test: the whole channel dyed from the start
    }

    Water3DSetup::FrameClock clock;
    // Frame k at exactly k x frameInterval (double): 1 / fps, or the bake's float milliseconds (--frame-ms) read
    // as the bake reads them (Water3DSetup::frameIntervalFromMs: 33.333333 -> exactly 1/30 s).
    clock.frameInterval = (o.frameMs > 0.0f) ? Water3DSetup::frameIntervalFromMs(o.frameMs) : 1.0 / o.fps;
    clock.totalFrames = (int)std::llround(o.seconds / clock.frameInterval) + 1;

    fs::path out(o.out);
    std::error_code ec;
    fs::create_directories(out, ec);
    if (o.state) { fs::remove_all(out / "state", ec); fs::create_directories(out / "state", ec); }
    if (o.pictures) { fs::remove_all(out / "pictures", ec); fs::create_directories(out / "pictures", ec); }
    const char* caller = "Water3DRun, command-line run of the workspace as set up (steps from the time step rule, frames at multiples of the frame interval)";

    const int bt = w3.effectiveBorderThickness();
    const int nzIn = std::max(1, w3.nz - 2 * bt);
    const int ppc = std::max(1, w3.params.particlesPerCell);
    // (with the dye at least one pixel per dye cell)
    const int scale = o.pictureScale > 0 ? o.pictureScale : std::max(o.dye ? o.dyeFactor : 1, 320 / std::max(w3.nx, w3.ny));
    // speed panel range: twice the push speed, with an inlet twice the mean speed through the plates' gap
    const float plateReach = 0.045f * Water3DSetup::channelScale();   // the plates reach 45 mm into the channel (x CHANNEL_SCALE, 2026-11-29)
    const float gapSpeedPic = flow ? (float)(inletMean / (plates.empty() ? 1.0 : (double)(tank.y - plateReach) / tank.y)) : 0.0f;
    const float speedMax = o.pictureSpeedMax > 0.0f ? o.pictureSpeedMax
                         : (channel ? std::max(0.01f, 2.0f * std::max(std::fabs(o.pushSpeed), gapSpeedPic)) : 1.5f);
    // Depth fraction of solid per (i, j) column (SDF solids; walls drawn separately).
    std::vector<float> solidCol((std::size_t)w3.nx * w3.ny, 0.0f);
    auto buildSolidColumns = [&]() {
        const std::vector<float>& open = w3.cellOpenFractions();
        if (open.size() == (std::size_t)w3.nx * w3.ny * w3.nz)
            for (int j = 0; j < w3.ny; ++j)
                for (int i = 0; i < w3.nx; ++i) {
                    double s = 0.0;
                    for (int k = bt; k < w3.nz - bt; ++k) s += 1.0 - open[(std::size_t)i + (std::size_t)w3.nx * (j + (std::size_t)w3.ny * k)];
                    solidCol[(std::size_t)i + (std::size_t)w3.nx * j] = (float)(s / nzIn);
                }
        if (w3.solid.size() == (std::size_t)w3.nx * w3.ny * w3.nz)   // voxel solids: nozzle bodies, solids
            for (int j = bt; j < w3.ny - bt; ++j)
                for (int i = bt; i < w3.nx - bt; ++i) {
                    int c = 0;
                    for (int k = bt; k < w3.nz - bt; ++k) c += w3.solid[(std::size_t)i + (std::size_t)w3.nx * (j + (std::size_t)w3.ny * k)] ? 1 : 0;
                    float& f = solidCol[(std::size_t)i + (std::size_t)w3.nx * j];
                    f = std::max(f, (float)c / nzIn);
                }
    };

    // ---- per-frame work
    std::ofstream frames(out / "frames.txt", std::ios::trunc);
    {
        std::string hdr = Water3DSetup::frameRecordHeader();
        hdr.pop_back();
        frames << hdr << " t_error_s set_cap set_cell set_gravity set_floor set_frame n_host liquid_host_L rms_host_m_s max_host_m_s"
                         " cx_m cy_m cz_m kinetic_J density_err_mean density_err_max pressure_iters pressure_residual"
               << (channel ? " in_plates crossings fast" : "") << (flow ? " delivered_L out_L flow_in_Lps flow_out_Lps water_L" : "")
               << (o.ink ? " ink_in0 ink_in1 ink_inside0 ink_inside1 ink_left0 ink_left1 ink_mixed ink_holes_share" : "")
               << (o.dye ? " dye_in0_L dye_in1_L dye_in2_L dye_inside0_L dye_inside1_L dye_inside2_L dye_left0_L dye_left1_L dye_left2_L dye_min dye_max dye_ms" : "")
               << (box && !o.tg.empty() ? " tg_amplitude tg_shape" : "") << (!o.vortex.empty() && o.tg.empty() ? " vortex_energy_J" : "") << "\n";
    }
    double maxTimeError = 0.0;
    // dye (2026-11-27): range over the frames, cost per step
    float dyeMinSeen = 1.0e30f, dyeMaxSeen = -1.0e30f, dyeSumMaxSeen = 0.0f;
    double dyeInsideLast[3] = {0.0, 0.0, 0.0};
    double dyeMsSum = 0.0, dyeMsMax = 0.0; long long dyeMsSteps = 0;
    long long stateFiles = 0, stateBytes = 0, stateFailed = 0, pictureBytes = 0, pictureFiles = 0;
    long long maxInPlates = 0, totalCrossings = 0;
    double maxRmsChannel = 0.0, maxSpeedChannel = 0.0;
    long long obstacleInsideMax = 0, obstacleInsideLast = 0;   // --obstacle: particles deeper than 0.1 cell inside it
    long long nFirst = -1, nMin = 0, nMax = 0;
    const float kIdBase = 1048576.0f;   // ids >= 2^20: the solver's age += dt (dt <= 0.02 s) rounds away
    std::vector<float> idSide;          // per id and plate: last q / last s (packed 2 per plate)
    std::vector<uint8_t> idSeen;
    long long nextId = 0, duplicateIds = 0;
    std::vector<float> rec;
    std::vector<unsigned char> img;
    const auto wall0 = std::chrono::steady_clock::now();
    std::string backendName;
    double diagStepMs = 0, diagProjMs = 0, diagViscMs = 0, diagP2GMs = 0, diagG2PMs = 0, diagReseedMs = 0; long long diagSteps = 0;
    long long diagAirMax = 0, diagAirSteps = 0;   // --diag, over the steps of the frame
    float diagFastFace = 0.0f, diagResidual = 0.0f;
    // "fast" particles: fastFactor x a reference speed (the push speed, or with an inlet the mean speed through
    // the plates' gap: Q over the open part of the cross-section; the inlet mean without plates)
    const double gapFraction = plates.empty() ? 1.0 : (double)(tank.y - plateReach) / tank.y;
    const double refSpeed = (o.pushSpeed != 0.0f) ? std::fabs((double)o.pushSpeed) : (flow ? inletMean / gapFraction : 0.01);
    const float fastSpeed = (float)(o.fastFactor * std::max(0.01, refSpeed));
    long long fastMax = 0, fastTotal = 0;
    // flow bookkeeping (--inlet 1): the window after the ramp (ramp + 1 s; 0.5 s with --start-flow)
    const double flowFrom = flow ? (o.flowFrom >= 0.0f ? (double)o.flowFrom : (o.startFlow ? 0.5 : (double)inletSpec.rampTime + 1.0)) : 0.0;
    long long leftBase = -1;
    double lastDeliveredL = 0.0, lastOutL = 0.0;
    bool winStarted = false;
    double win0T = 0, win0In = 0, win0Out = 0, win1T = 0, win1In = 0, win1Out = 0;
    long long winNMin = 0, winNMax = 0;
    double backFracMax = 0.0, backFracSum = 0.0, backRateSum = 0.0, backRateMax = 0.0; long long backFrames = 0;
    std::vector<long long> freeIds;   // --track: ids of particles that left, given to new ones
    // ink (plan step 9): bookkeeping per frame, mixed colours, holes, streak and pulse checks
    double inkResidualMax[2] = {0.0, 0.0}, inkInsideLast[2] = {0.0, 0.0};
    long long inkMixedMax = 0, inkFracMax = 0, inkCountGapMax = 0, inkedLast = 0;
    double holesLast = 0.0, holesMax = 0.0, holesAllLast = 0.0, holesAllMax = 0.0; long long streakCellsLast = 0;
    double holesUpTo = 1.0e9;   // m (tank): the holes are judged before the first plate
    for (const auto& pl : plates) holesUpTo = std::min(holesUpTo, (double)std::min(pl.foot.x, pl.foot.x + pl.length * pl.dir.x) - 0.010);
    double inkedShareSum = 0.0; long long inkedShareFrames = 0;
    struct StreakAcc { double n = 0, y = 0, y2 = 0, z = 0, z2 = 0; };
    std::vector<StreakAcc> streakAcc;          // [station * ports + port]
    int streakFrames = 0;
    struct PulseRow { double t; std::vector<double> beyond; double all; };
    std::vector<std::vector<PulseRow>> pulseRows;   // per port: per frame
    // Taylor-Green / vortex energy (plan step 10)
    float tgCells = 0.0f, tgU = 0.0f;
    if (!o.tg.empty()) std::sscanf(o.tg.c_str(), "%f,%f", &tgCells, &tgU);
    const double tgA = (double)tgCells * w3.dx, tgPi = 3.14159265358979323846;
    std::vector<double> tgT, tgE, tgAmp, tgShape, vxT, vxE;
    // the wake behind each plate (plan step 10, choosing the channel's settings): two probes 30 mm past the plate's
    // downstream end, at the tip's height and 6 mm further into the gap; the cross-flow v averaged over 2 x 2 cells
    // through the whole depth (the depth average takes the particle noise out)
    struct WakeProbe { double x, y1, y2; std::vector<double> t, v1, v2; };
    std::vector<WakeProbe> wake;
    std::vector<char> wakeName;
    if (!o.obstacle.empty()) {   // 30 mm behind the obstacle, on its centre line and 6 mm off it
        wake.push_back(WakeProbe{(double)obstacleCentre.x + kObstacleRadius + 0.030, (double)obstacleCentre.y, (double)obstacleCentre.y + 0.006, {}, {}, {}});
        wakeName.push_back('O');
    }
    for (const auto& pl : plates) wakeName.push_back(pl.name[0]);
    for (const auto& pl : plates) {
        const double tx = pl.foot.x + pl.length * pl.dir.x, ty = pl.foot.y + pl.length * pl.dir.y;
        const double sgn = (pl.foot.y > 0.5f * tank.y) ? -1.0 : 1.0;   // into the gap, away from the plate's wall
        const double ks = (double)Water3DSetup::channelScale();   // 30 mm behind, 6 mm off (x CHANNEL_SCALE, 2026-11-29)
        wake.push_back(WakeProbe{std::max((double)pl.foot.x, tx) + 0.030 * ks, ty, ty + sgn * 0.006 * ks, {}, {}, {}});
    }
    const double stationX[3] = {0.25 * tank.x, 0.5 * tank.x, 0.75 * tank.x};   // ink checks: 1/4, 1/2, 3/4 of the length
    double vxX0 = 0.0, vxY0 = 0.0, vxR = 1.0;   // --vortex (m, tank)
    if (!o.vortex.empty()) { float a = 0, b = 0, c = 0, d = 0; std::sscanf(o.vortex.c_str(), "%f,%f,%f,%f", &a, &b, &c, &d); vxX0 = 0.001 * a; vxY0 = 0.001 * b; vxR = 0.001 * c; }
    // --profile-check: the u faces of the cross-sections at 1/4, 1/2, 3/4 of the length, summed over frames
    const double stations[3] = {0.25, 0.5, 0.75};
    std::vector<double> profSum[3];
    int profFrames = 0;
    std::FILE* probeFile = nullptr;
    if (!o.probes.empty() && channel) {
        probeFile = std::fopen(o.probes.c_str(), "wb");
        if (!probeFile) { std::fprintf(stderr, "cannot write %s\n", o.probes.c_str()); return 1; }
        const int pnx = w3.nx - 2 * w3.effectiveBorderThickness(), pny = w3.ny - 2 * w3.effectiveBorderThickness();
        const float cell = w3.dx, ref = (float)inletMean;
        std::fwrite("W3DPROBE", 1, 8, probeFile); std::fwrite(&pnx, 4, 1, probeFile); std::fwrite(&pny, 4, 1, probeFile);
        std::fwrite(&cell, 4, 1, probeFile); std::fwrite(&ref, 4, 1, probeFile);
    }
    // analytic profile of the inlet (the developed one unless --profile flat), face-averaged over 4 x 4 points
    MACWater3D::EmitterSpec analytic = inletSpec;
    analytic.profile = (o.profile == "flat") ? MACWater3D::EmitterProfile::Plug : MACWater3D::EmitterProfile::Parabolic;
    std::vector<double> analyticTable;   // per (j, k) face, built at the first use
    auto analyticFace = [&](int j, int k) {
        if (analyticTable.empty()) {
            analyticTable.assign((std::size_t)w3.ny * w3.nz, 0.0);
            for (int kk = 0; kk < w3.nz; ++kk)
                for (int jj = 0; jj < w3.ny; ++jj) {
                    double s = 0.0;
                    for (int b = 0; b < 4; ++b)
                        for (int a = 0; a < 4; ++a) {
                            const double z = ((double)kk + (a + 0.5) / 4.0) * w3.dx - origin.z - 0.5 * tank.z;
                            const double y = ((double)jj + (b + 0.5) / 4.0) * w3.dx - origin.y - 0.5 * tank.y;
                            s += MACWater3D::emitterProfileValue(analytic, z, y);
                        }
                    analyticTable[(std::size_t)jj + (std::size_t)w3.ny * kk] = inletMean * s / 16.0;
                }
        }
        return analyticTable[(std::size_t)j + (std::size_t)w3.ny * k];
    };

    // ---- the slot (plan step 11, tools/water3d_slot.h): the faces of the window in the middle of the slot (axis
    // coordinate within +-h of the middle, centre in the gap), their sums over the frames of the steady window, the
    // pressure gradient along the axis, the particles by their distance from the nearer plate, particles in a slab
    std::vector<slot::WindowFace> slotFaces;
    std::vector<double> slotFaceSum;
    int slotFrames = 0;
    double slotGradSum = 0.0; int slotGradFrames = 0;
    long long slotInSolidMax = 0, slotInSolidLast = 0;
    const int kSlotBins = 8;
    const double slotBinEdge[kSlotBins + 1] = {0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0};   // cells from the nearer plate
    std::vector<double> slotPU(kSlotBins, 0.0), slotPE(kSlotBins, 0.0), slotPN(kSlotBins, 0.0);
    slot::Reference1D slotRef;
    const double slotNu = std::max(1.0e-12, nuIntended);   // the set viscosity (the solver's differs only with --break visc_half)
    if (slotScene && o.slotStart) slotRef.build(std::max(0.02, 60.0 * slotNu * std::max(0.1, o.seconds - (double)o.slotPre) / (slotGeom.h * slotGeom.h)));
    double slotStartRmsMax = 0.0, slotStartRmsSum = 0.0; int slotStartFrames = 0;
    double slotFirst[2] = {0.0, 0.0}, slotFirstRef[2] = {0.0, 0.0};   // faces within a cell of a plate, summed over 2-3 s and 4-5 s
    struct SlotNuFit { double t, nuEff, rms, rmsWater; };
    std::vector<SlotNuFit> slotNuFits;
    // plan step 13 (gate row 8u well conditioned): every frame's binned profile, for one fit of the viscosity to all
    // frames of a window at once (a single frame's fit could run away to the search's edge: 5.01 x set once)
    struct SlotFrameBins { double t; std::vector<double> m, n; };
    std::vector<SlotFrameBins> slotFrameBins;
    std::vector<int> slotFaceBin;
    // ---- plan step 12 (smooth-flow benchmarks): sums over the frames of the checks' windows
    std::vector<double> entC, entW, entF;   // --slot-entrance: per u-face column, the centreline, the first face row at the plates, the flow (m^3/s)
    std::vector<double> entProf, entProfN;  // --slot-entrance: per cell row, the u faces of the far region (0.75-0.9 of the length): the steady profile
    int entFrames = 0;
    std::vector<double> fluxSum;       // --slot-flux: per u-face column, the flow through the whole vertical plane (m^3/s)
    std::vector<double> densSum;       // --flux-x (channel): per cell column along x, the particles (summed over frames)
    int fluxFrames = 0;
    std::vector<double> dpG;           // --dp-check: per frame, G = -dp/dx (kinematic, m/s^2)
    std::vector<double> restSlope, restRes;   // --rest-check: per frame, dp/dy over g and the rms of p - fit over g H
    std::vector<float> splitPlates, splitBox; // --split-check: dt_cap x |tangential dp| at no-slip walls (m/s), all frames
    // --split-check, time mean: per wall cell (and wall), the tangential pressure gradient summed over the frames; the
    // systematic part of the splitting's slip is dt x |its mean| (the density projection's pressure noise averages out)
    struct SplitCell { std::size_t cell; int kind; double sx, sy, sz; };   // kind 0: SDF solid, 1 / 2 / 3: box wall across y / z / x
    std::vector<SplitCell> splitCells;
    std::vector<std::size_t> splitCellOf;   // 4 x cell + kind -> entry + 1 (0: none)
    int splitFrames = 0;
    // ---- ground truth (plan step 15, tools/water3d_truth.h): --truth LIST writes OUT/truth/ (format in the header
    // of that file, in run.json "arrays" and in reports/step15-ground-truth-2026-11-26.md).  Nothing here changes the
    // run: the writer reads the solver's arrays after the frame's steps (syncHostAll on the card) and the particles.
    using truth::J;
    struct TruthState {
        bool on = false, faces = false, centres = false, pressure = false, ink = false, dye = false, flags = false, grid = false, params = false;
        bool dyeTracers = false;   // 2026-11-28: the dye's tracer particles (asked for by name; not part of "all": they are large)
        long long dyeTracersInSolids = 0;
    long long dyeTracersLast = 0;
        fs::path dir;
        long long framesWritten = 0, verifyFailed = 0, verifyArrays = 0, projectedFrames = 0;
        std::vector<std::pair<std::string, long long>> frameFileBytes;   // name -> bytes (the same every frame: the grid is fixed)
        std::vector<std::pair<std::string, long long>> staticFiles;      // path (relative to truth/) -> bytes
        std::map<std::string, double> ms;                                // wall ms per part, summed over the frames
        long long jsonlBytes = 0, jsonlLines = 0;
        // checks (--truth-check)
        long long checkFrames = 0;
        double divMax = 0.0, divRelMax = 0.0, solverPostDivMax = 0.0, tol = 0.0;
        double fluxErrMax = 0.0, fluxInletErrMax = 0.0; long long fluxFrames = 0; double fluxMinRatio = 1e30, fluxMaxRatio = -1e30;
        long long ccMismatch = 0, ccCompared = 0;
        double inkTotalRelMax = 0.0, inkCentroidMaxMM = 0.0; long long inkCentroidSamples = 0; double inkTotalLast = 0.0;
        std::vector<double> restSlope, restRes, ductG;
        double timeErrMax = 0.0;
        // compact particle files
        long long compactFiles = 0, compactBytes = 0, compactFailed = 0, compactClamped = 0, compactCount = 0;
        double compactPosErrMax = 0.0, compactVelErrRelMax = 0.0, compactVelErrAbsMax = 0.0, compactInkErrMax = 0.0;
        double fullStateMs = 0.0, compactMs = 0.0;
        J start;            // run.json as written at the start (the parts the end adds to)
        J paramsStart;
    } tr;
    if (o.stateFormat != "full" && o.stateFormat != "compact" && o.stateFormat != "both") { std::fprintf(stderr, "--state-format full|compact|both\n"); return 2; }
    if (!o.truth.empty()) {
        const bool all = listHas(o.truth, "all");
        tr.faces = all || listHas(o.truth, "faces");
        tr.centres = all || listHas(o.truth, "centres");
        tr.pressure = all || listHas(o.truth, "pressure");
        tr.ink = all || listHas(o.truth, "ink");
        tr.dye = (all && o.dye) || listHas(o.truth, "dye");
        if (tr.dye && !o.dye) { std::fprintf(stderr, "--truth dye needs --dye 1\n"); return 2; }
        tr.dyeTracers = listHas(o.truth, "dye_tracers");
        if (tr.dyeTracers && !(o.dye && o.dyeScheme == "tracers")) { std::fprintf(stderr, "--truth dye_tracers needs --dye 1 with --dye-scheme tracers\n"); return 2; }
        tr.flags = all || listHas(o.truth, "flags");
        tr.grid = all || listHas(o.truth, "grid");
        tr.params = all || listHas(o.truth, "params");
        for (std::size_t p = 0; p <= o.truth.size();) {   // refuse a misspelt part
            const std::size_t q = std::min(o.truth.find(',', p), o.truth.size());
            const std::string item = o.truth.substr(p, q - p);
            if (!(item == "all" || item == "faces" || item == "centres" || item == "pressure" || item == "ink" || item == "dye" || item == "dye_tracers" || item == "flags" || item == "grid" || item == "params")) {
                std::fprintf(stderr, "--truth: unknown part '%s' (faces,centres,pressure,ink,dye,dye_tracers,flags,grid,params,all)\n", item.c_str());
                return 2;
            }
            p = q + 1;
        }
        tr.on = true;
        tr.dir = out / "truth";
        std::error_code tec;
        fs::remove_all(tr.dir, tec);
        fs::create_directories(tr.dir / "frames", tec);
        if (tr.grid) fs::create_directories(tr.dir / "grid", tec);
    }
    const std::size_t nCells = (std::size_t)w3.nx * w3.ny * w3.nz;
    const std::size_t nU = (std::size_t)(w3.nx + 1) * w3.ny * w3.nz, nV = (std::size_t)w3.nx * (w3.ny + 1) * w3.nz, nW = (std::size_t)w3.nx * w3.ny * (w3.nz + 1);
    const std::vector<std::size_t> shapeC{(std::size_t)w3.nz, (std::size_t)w3.ny, (std::size_t)w3.nx};
    const std::vector<std::size_t> shapeU{(std::size_t)w3.nz, (std::size_t)w3.ny, (std::size_t)w3.nx + 1};
    const std::vector<std::size_t> shapeV{(std::size_t)w3.nz, (std::size_t)w3.ny + 1, (std::size_t)w3.nx};
    const std::vector<std::size_t> shapeW{(std::size_t)w3.nz + 1, (std::size_t)w3.ny, (std::size_t)w3.nx};
    const std::vector<std::size_t> shapeN{(std::size_t)w3.nz + 1, (std::size_t)w3.ny + 1, (std::size_t)w3.nx + 1};
    auto cId = [&](int i, int j, int k) { return (std::size_t)i + (std::size_t)w3.nx * ((std::size_t)j + (std::size_t)w3.ny * k); };
    auto uIdx = [&](int i, int j, int k) { return (std::size_t)i + (std::size_t)(w3.nx + 1) * ((std::size_t)j + (std::size_t)w3.ny * k); };
    auto vIdx = [&](int i, int j, int k) { return (std::size_t)i + (std::size_t)w3.nx * ((std::size_t)j + (std::size_t)(w3.ny + 1) * k); };
    auto wIdx = [&](int i, int j, int k) { return (std::size_t)i + (std::size_t)w3.nx * ((std::size_t)j + (std::size_t)w3.ny * k); };
    // the face open fractions the pressure solve uses (1 everywhere without SDF solids)
    auto openOr1 = [&](const std::vector<float>& v, std::size_t n) { return v.size() == n ? v : std::vector<float>(n, 1.0f); };
    // the weight of a face in the pressure solve and its divergence: the open fraction, 0 at or below 1e-3
    // (water3d_internal::faceOpenCoeff, kFaceClosedThreshold)
    auto weightsOf = [&](const std::vector<float>& v, std::size_t n) {
        std::vector<float> r = openOr1(v, n);
        for (float& x : r) x = (x <= 1.0e-3f) ? 0.0f : std::min(1.0f, x);
        return r;
    };
    // the cells of the p = 0 outlet (Params::outletPlusX): the open +x wall cells inside the cross-section
    auto isOutletCell = [&](int i, int j, int k) {
        return w3.params.outletPlusX && i >= w3.nx - bt && j >= bt && (w3.params.openTop ? true : j < w3.ny - bt) && k >= bt && k < w3.nz - bt;
    };
    const truth::CellBinner binner{w3.nx, w3.ny, w3.nz, (double)w3.dx,
                                   o.brk == "truth_ink_cell" ? 0.0 : (double)origin.x, o.brk == "truth_ink_cell" ? 0.0 : (double)origin.y,
                                   o.brk == "truth_ink_cell" ? 0.0 : (double)origin.z};

    // the arrays, described once (run.json "arrays")
    auto arraysJson = [&]() {
        J a = J::obj();
        auto add = [&](const char* name, const char* dtype, const std::vector<std::size_t>& shape, const char* where, const char* units, const char* what) {
            J e = J::obj();
            e.set("dtype", J::str(dtype));
            J sh = J::arr(); for (std::size_t s : shape) sh.push(J::integer((long long)s));
            e.set("shape", sh);
            e.set("where", J::str(where)).set("units", J::str(units)).set("meaning", J::str(what));
            a.set(name, e);
        };
        const std::vector<std::size_t> shapeCC{(std::size_t)w3.nz, (std::size_t)w3.ny, (std::size_t)w3.nx, 3};
        const std::vector<std::size_t> shapeInk{2, (std::size_t)w3.nz, (std::size_t)w3.ny, (std::size_t)w3.nx};
        add("frames/NNNNNN/u", "<f4", shapeU, "x faces: [k][j][i] at grid x = i dx, y = (j + 0.5) dx, z = (k + 0.5) dx", "m/s",
            "the grid velocity along x of the frame's last step as the projection left it (MACWater3D::keepProjectedField): divergence-free over the liquid cells "
            "to the pressure solve's tolerance with the face weights of grid/open_*, boundary values set, extrapolated into the faces no liquid cell defines; "
            "before the SDF solids' face constraint (the solver's own u, v, w then carry, on faces at the solids, the velocity the particles read: closed faces "
            "the tangential part, friction solids the mirrored no-slip ghosts). Frame 0 is the start, before the first step: the solver's grid then (not projected)");
        add("frames/NNNNNN/v", "<f4", shapeV, "y faces: [k][j][i] at x = (i + 0.5) dx, y = j dx, z = (k + 0.5) dx", "m/s", "as u, along y (up)");
        add("frames/NNNNNN/w", "<f4", shapeW, "z faces: [k][j][i] at x = (i + 0.5) dx, y = (j + 0.5) dx, z = k dx", "m/s", "as u, along z (depth)");
        add("frames/NNNNNN/vel_cc", "<f4", shapeCC, "cell centres [k][j][i][axis]", "m/s",
            "the faces averaged to the cell centre in float32: 0.5f * (u[i] + u[i+1]) etc. (a convenience copy: not divergence-free)");
        add("frames/NNNNNN/pressure", "<f4", shapeC, "cell centres [k][j][i]", "Pa",
            "the pressure solve's field x the liquid density (float32 product). Defined in liquid cells (flags bit 0); other cells hold what the solver left there. "
            "With an inlet the hydrostatic part is folded out (see physics.gravity_folded_into_pressure): physical pressure = pressure + rho g_folded (y_ref - y)");
        add("frames/NNNNNN/ink", "<f4", shapeInk, "[colour][k][j][i], cell centres", "1 (volume fraction)",
            "per colour: the sum of the ink of the cell's liquid particles over their number (0 without particles); a particle's cell is floor((x_tank + origin) / dx) per axis in double precision");
        if (o.dye) {
            const std::vector<std::size_t> shapeDye{(std::size_t)o.dyeColours, (std::size_t)w3.dyeNz(), (std::size_t)w3.dyeNy(), (std::size_t)w3.dyeNx()};
            add("frames/NNNNNN/dye", "<f2", shapeDye, "[colour][k][j][i], dye cell centres at ((i + 0.5) h, (j + 0.5) h, (k + 0.5) h), h = dx / dye.factor (grid metres)",
                "1 (concentration; the inlet layout = 1)",
                w3.dyeTracersOn()
                    ? "the dye (MACWater3D dye, tracer scheme 2026-11-28) after the frame's last step, float16: per colour the tracers counted in the dye cell (dye.tracers.counted) / "
                      "tracers per full cell (dye.tracers.per_dye_cell): the cell mean of dyed water, with sampling noise (a full cell reads 1 +- noise, may pass 1); the tracers are carried "
                      "by the projected velocity with no numerical diffusion and no physical diffusion"
                    : "the smooth dye field (MACWater3D dye, 2026-11-27) after the frame's last step, float16: per colour 0..1, 0 in solids and box walls; carried by the "
                      "projected velocity with a plain semi-Lagrangian step (no physical diffusion; its numerical blur is far larger than real dye's)");
        }
        add("frames/NNNNNN/count", "<u2", shapeC, "cell centres [k][j][i]", "particles", "liquid particles per cell (the ink's denominator; 65535 at most)");
        add("frames/NNNNNN/flags", "|u1", shapeC, "cell centres [k][j][i]", "bits",
            "1 liquid (the solver's liquid mask), 2 solid for the pressure solve (walls, nozzle bodies, voxel solids), 4 covered by an SDF solid, "
            "8 cut by an SDF solid (0 < open fraction < 1), 16 outlet cell (p = 0), 32 box wall layer; air = neither 1 nor 2");
        add("grid/sdf_node", "<f4", shapeN, "grid nodes [k][j][i] at (i dx, j dx, k dx)", "m",
            "the SDF solids' signed distance the solver interpolates (negative inside a solid; 1e9 without SDF solids); box walls are not in it");
        add("grid/sdf_cell", "<f4", shapeC, "cell centres [k][j][i]", "m", "the exact combined SDF of the solids at the cell centre (MACWater3D::solidDistance; 1e9 without)");
        add("grid/open_u", "<f4", shapeU, "x faces", "1", "open area fraction of each face (cut cells, Batty 2007); 1 without SDF solids. The pressure solve weighs a face by it, 0 at or below 1e-3 (closed)");
        add("grid/open_v", "<f4", shapeV, "y faces", "1", "as open_u");
        add("grid/open_w", "<f4", shapeW, "z faces", "1", "as open_u");
        add("grid/open_cell", "<f4", shapeC, "cell centres", "1", "open volume fraction of each cell; 1 without SDF solids");
        return a;
    };
    auto gridJson = [&]() {
        J g = J::obj();
        g.set("nx", J::integer(w3.nx)).set("ny", J::integer(w3.ny)).set("nz", J::integer(w3.nz));
        g.set("dx_m", J::f32(w3.dx));
        g.set("border_cells", J::integer(bt));
        g.set("origin_m", truth::vec3(origin));
        g.set("tank_interior_m", truth::vec3(tank));
        g.set("axis_order", J::str("arrays [k][j][i]: z slowest, x fastest (numpy shape (nz, ny, nx)); x along the channel, y up (gravity along -y), z the depth"));
        g.set("coordinates", J::str("grid metres: cell (i, j, k) spans [i dx, (i + 1) dx] x [j dx, (j + 1) dx] x [k dx, (k + 1) dx], walls included; "
                                    "tank metres (state files, solids, inlet, ink ports) = grid metres - origin_m; the tank's inner corner is at origin_m"));
        g.set("cells", J::integer((long long)nCells));
        return g;
    };
    auto writeArray = [&](const fs::path& rel, const char* descr, const std::vector<std::size_t>& shape, const void* data, std::size_t bytes, bool perFrame, const char* name) {
        const long long b = truth::writeNpy(tr.dir / rel, descr, shape, data, bytes);
        if (b <= 0) { std::fprintf(stderr, "cannot write %s\n", (tr.dir / rel).string().c_str()); std::exit(1); }
        if (perFrame) {
            bool seen = false;
            for (auto& fb : tr.frameFileBytes) if (fb.first == name) seen = true;
            if (!seen) tr.frameFileBytes.emplace_back(name, b);
        } else {
            tr.staticFiles.emplace_back(rel.string(), b);
        }
        return b;
    };
    // the read-back check: the file's array, bit for bit, against the solver's (or the derived buffer written)
    auto verifyArray = [&](const fs::path& rel, const char* descr, const void* want, std::size_t bytes, truth::NpyArray* keep) {
        truth::NpyArray a;
        std::string err;
        ++tr.verifyArrays;
        bool ok = truth::readNpy(tr.dir / rel, a, err) && a.descr == descr && a.data.size() == bytes && std::memcmp(a.data.data(), want, bytes) == 0;
        if (!ok) { ++tr.verifyFailed; if (!o.quiet) std::printf("truth_verify %s FAIL %s\n", rel.string().c_str(), err.c_str()); }
        if (keep) *keep = std::move(a);
        return ok;
    };
    // the derived per-frame buffers (also used by the checks)
    std::vector<float> trCC, trP, trInk;
    std::vector<uint16_t> trDye;   // --truth dye (float16)
    std::vector<float> trTracers;  // --truth dye_tracers (x, y, z, channel)
    std::vector<uint16_t> trCount;
    std::vector<uint8_t> trFlags;
    std::vector<float> trUout;   // u as written (the deliberate errors write a changed copy)
    std::vector<float> trPU, trPV, trPW;   // the projected faces with the inflow faces set
    auto buildFlags = [&]() {
        trFlags.assign(nCells, 0);
        const std::vector<uint8_t>& sdfMask = w3.sdfSolidMask();
        const std::vector<float>& openC = w3.cellOpenFractions();
        for (int k = 0; k < w3.nz; ++k)
            for (int j = 0; j < w3.ny; ++j)
                for (int i = 0; i < w3.nx; ++i) {
                    const std::size_t c = cId(i, j, k);
                    uint8_t f = 0;
                    if (c < w3.liquid.size() && w3.liquid[c]) f |= 1;
                    if (c < w3.solid.size() && w3.solid[c]) f |= 2;
                    if (c < sdfMask.size() && sdfMask[c]) f |= 4;
                    if (c < openC.size() && openC[c] > 0.0f && openC[c] < 1.0f) f |= 8;
                    if (isOutletCell(i, j, k)) f |= 16;
                    if (i < bt || i >= w3.nx - bt || j < bt || j >= w3.ny - bt || k < bt || k >= w3.nz - bt) f |= 32;
                    trFlags[c] = f;
                }
    };
    auto buildCentres = [&](const float* uu, const float* vv, const float* ww, std::vector<float>& cc) {
        cc.assign(nCells * 3, 0.0f);
        for (int k = 0; k < w3.nz; ++k)
            for (int j = 0; j < w3.ny; ++j)
                for (int i = 0; i < w3.nx; ++i) {
                    float* d = &cc[3 * cId(i, j, k)];
                    d[0] = 0.5f * (uu[uIdx(i, j, k)] + (o.brk == "truth_cc" ? uu[uIdx(i, j, k)] : uu[uIdx(i + 1, j, k)]));
                    d[1] = 0.5f * (vv[vIdx(i, j, k)] + vv[vIdx(i, j + 1, k)]);
                    d[2] = 0.5f * (ww[wIdx(i, j, k)] + ww[wIdx(i, j, k + 1)]);
                }
    };
    auto buildInk = [&]() {
        std::vector<double> s0(nCells, 0.0), s1(nCells, 0.0);
        std::vector<uint32_t> cnt(nCells, 0);
        for (const MACWater3D::Particle& p : w3.particles) {
            if (p.age < 0.0f || p.phase == MACWater3D::kPhaseAir) continue;
            const float xt = p.x - origin.x, yt = p.y - origin.y, zt = p.z - origin.z;   // as the state file holds them
            const std::size_t c = (std::size_t)binner.index(xt, yt, zt);
            s0[c] += p.ink0; s1[c] += p.ink1; ++cnt[c];
        }
        trInk.assign(2 * nCells, 0.0f);
        trCount.assign(nCells, 0);
        for (std::size_t c = 0; c < nCells; ++c) {
            trCount[c] = (uint16_t)std::min<uint32_t>(cnt[c], 65535u);
            if (cnt[c] > 0) { trInk[c] = (float)(s0[c] / cnt[c]); trInk[nCells + c] = (float)(s1[c] / cnt[c]); }
        }
    };
    // the static files: grid description, SDF, open fractions, solids as OBJ
    auto writeStatic = [&]() {
        if (!tr.grid) return;
        w3.refreshSolids();   // the solids as the steps will use them (2026-12-03, bug scan D1; see the rig's writer)
        w3.syncHostAll();
        std::vector<float> node = w3.solidNodePhi();
        if (node.size() != (std::size_t)(w3.nx + 1) * (w3.ny + 1) * (w3.nz + 1)) node.assign((std::size_t)(w3.nx + 1) * (w3.ny + 1) * (w3.nz + 1), 1.0e9f);
        writeArray("grid/sdf_node.npy", "<f4", shapeN, node.data(), node.size() * 4, false, "sdf_node");
        std::vector<float> sdfc(nCells, 1.0e9f);
        for (int k = 0; k < w3.nz; ++k)
            for (int j = 0; j < w3.ny; ++j)
                for (int i = 0; i < w3.nx; ++i)
                    sdfc[cId(i, j, k)] = w3.solidDistance(Vec3{(i + 0.5f) * w3.dx - origin.x, (j + 0.5f) * w3.dx - origin.y, (k + 0.5f) * w3.dx - origin.z});
        writeArray("grid/sdf_cell.npy", "<f4", shapeC, sdfc.data(), sdfc.size() * 4, false, "sdf_cell");
        const std::vector<float> ou = openOr1(w3.faceOpenU(), nU), ov = openOr1(w3.faceOpenV(), nV), ow = openOr1(w3.faceOpenW(), nW), oc = openOr1(w3.cellOpenFractions(), nCells);
        writeArray("grid/open_u.npy", "<f4", shapeU, ou.data(), ou.size() * 4, false, "open_u");
        writeArray("grid/open_v.npy", "<f4", shapeV, ov.data(), ov.size() * 4, false, "open_v");
        writeArray("grid/open_w.npy", "<f4", shapeW, ow.data(), ow.size() * 4, false, "open_w");
        writeArray("grid/open_cell.npy", "<f4", shapeC, oc.data(), oc.size() * 4, false, "open_cell");
        if (o.truthVerify) {
            verifyArray("grid/sdf_node.npy", "<f4", node.data(), node.size() * 4, nullptr);
            verifyArray("grid/open_u.npy", "<f4", ou.data(), ou.size() * 4, nullptr);
            verifyArray("grid/open_v.npy", "<f4", ov.data(), ov.size() * 4, nullptr);
            verifyArray("grid/open_w.npy", "<f4", ow.data(), ow.size() * 4, nullptr);
            verifyArray("grid/open_cell.npy", "<f4", oc.data(), oc.size() * 4, nullptr);
            verifyArray("grid/sdf_cell.npy", "<f4", sdfc.data(), sdfc.size() * 4, nullptr);
        }
        for (int s = 0; s < w3.solidCount(); ++s) {
            std::string nm = w3.solidSpec(s).name;
            for (char& c : nm) if (!std::isalnum((unsigned char)c)) c = '_';
            char fn[96];
            std::snprintf(fn, sizeof(fn), "grid/solid_%02d_%s.obj", s, nm.empty() ? "solid" : nm.c_str());
            if (!w3.exportSolidObj(s, (tr.dir / fn).string())) { std::fprintf(stderr, "cannot write %s\n", fn); std::exit(1); }
            std::error_code e2;
            tr.staticFiles.emplace_back(fn, (long long)fs::file_size(tr.dir / fn, e2));
        }
    };
    // one frame's grid fields (after syncHostAll); returns the bytes written
    auto writeTruthFrame = [&](int k) -> long long {
        char fdir[32];
        std::snprintf(fdir, sizeof(fdir), "frames/%06d", k);
        std::error_code e2;
        fs::create_directories(tr.dir / fdir, e2);
        const fs::path rel(fdir);
        long long bytes = 0;
        auto t0 = std::chrono::steady_clock::now();
        auto lap = [&](const char* part) {
            const auto t1 = std::chrono::steady_clock::now();
            tr.ms[part] += std::chrono::duration<double, std::milli>(t1 - t0).count();
            t0 = t1;
        };
        // The faces: the field as the projection left it (MACWater3D::keepProjectedField, on with --truth faces or
        // centres), not u, v, w themselves, which carry the SDF solids' face constraint (closed faces: the extrapolated
        // tangential velocity; friction solids: the mirrored ghosts) for the particles.  Frame 0 comes before the
        // first step: the solver's own grid then (no projection yet).
        const bool proj = w3.projectedU.size() == nU && w3.projectedV.size() == nV && w3.projectedW.size() == nW;
        if (proj) {
            // the inflow faces carry the inlet's prescribed velocity, as the step's last boundary pass writes them
            // (MACWater3D::applyEmitterFaces): the solve itself sees an inflow face as a divergence source of the
            // cell behind it, so the card's copy, taken before that pass, still holds 0 there
            trPU = w3.projectedU; trPV = w3.projectedV; trPW = w3.projectedW;
            const MACWater3D::EmitterBoundary& eb = w3.emitterBoundary();
            for (std::size_t q = 0; q < eb.faceIndex.size() && q < eb.faceAxis.size() && q < eb.faceValue.size(); ++q) {
                std::vector<float>& f = eb.faceAxis[q] == 0 ? trPU : (eb.faceAxis[q] == 1 ? trPV : trPW);
                if (eb.faceIndex[q] >= 0 && (std::size_t)eb.faceIndex[q] < f.size()) f[(std::size_t)eb.faceIndex[q]] = eb.faceValue[q];
            }
        }
        const float* U0 = proj ? trPU.data() : w3.u.data();
        const float* V0 = proj ? trPV.data() : w3.v.data();
        const float* W0 = proj ? trPW.data() : w3.w.data();
        tr.projectedFrames += proj ? 1 : 0;
        // u as written: the solver's array, or a deliberate error
        const float* uw = U0;
        if (o.brk == "truth_order") {   // the x faces written x slowest (Fortran order) under a C-order header
            trUout.resize(nU);
            std::size_t q = 0;
            for (int i = 0; i <= w3.nx; ++i) for (int j = 0; j < w3.ny; ++j) for (int kk = 0; kk < w3.nz; ++kk) trUout[q++] = U0[uIdx(i, j, kk)];
            uw = trUout.data();
        } else if (o.brk == "truth_stagger") {   // the x velocity of the cell centre stored on the face (a staggering mix-up)
            trUout.resize(nU);
            for (int kk = 0; kk < w3.nz; ++kk) for (int j = 0; j < w3.ny; ++j) for (int i = 0; i <= w3.nx; ++i)
                trUout[uIdx(i, j, kk)] = 0.5f * (U0[uIdx(i, j, kk)] + U0[uIdx(std::min(i + 1, w3.nx), j, kk)]);
            uw = trUout.data();
        }
        if (tr.faces) {
            bytes += writeArray(rel / "u.npy", "<f4", shapeU, uw, nU * 4, true, "u");
            bytes += writeArray(rel / "v.npy", "<f4", shapeV, V0, nV * 4, true, "v");
            bytes += writeArray(rel / "w.npy", "<f4", shapeW, W0, nW * 4, true, "w");
            lap("faces");
        }
        if (tr.centres) {
            buildCentres(U0, V0, W0, trCC);
            bytes += writeArray(rel / "vel_cc.npy", "<f4", {(std::size_t)w3.nz, (std::size_t)w3.ny, (std::size_t)w3.nx, 3}, trCC.data(), trCC.size() * 4, true, "vel_cc");
            lap("centres");
        }
        if (tr.pressure) {
            const float rho = w3.pressureToPascal();
            // deliberate error truth_pressure_dt: the field scaled by the projection's step over the step (what the
            // grid's push per step would give if the reflection's 1 / (1 + r) were taken for a pressure scale)
            const float scale = (o.brk == "truth_pressure_dt" && w3.dt > 0.0f) ? w3.projectionDt() / w3.dt : 1.0f;
            trP.resize(nCells);
            for (std::size_t c = 0; c < nCells; ++c) trP[c] = (scale == 1.0f) ? rho * w3.pressure[c] : rho * w3.pressure[c] * scale;
            bytes += writeArray(rel / "pressure.npy", "<f4", shapeC, trP.data(), nCells * 4, true, "pressure");
            lap("pressure");
        }
        if (tr.ink) {
            buildInk();
            bytes += writeArray(rel / "ink.npy", "<f4", {2, (std::size_t)w3.nz, (std::size_t)w3.ny, (std::size_t)w3.nx}, trInk.data(), trInk.size() * 4, true, "ink");
            bytes += writeArray(rel / "count.npy", "<u2", shapeC, trCount.data(), trCount.size() * 2, true, "count");
            lap("ink");
        }
        if (tr.dye) {   // the dye field, float16, [colour][k][j][i]
            const std::vector<float>& dc = w3.dyeField();
            const std::size_t nd = (std::size_t)w3.dyeCellCount();
            const std::size_t nc = (std::size_t)o.dyeColours, K = (std::size_t)MACWater3D::kDyeChannels;   // the channels in use: the first 2 or all 3
            trDye.resize(nc * nd);
            if (dc.size() == K * nd)
                for (std::size_t ch = 0; ch < nc; ++ch)
                    for (std::size_t c = 0; c < nd; ++c) trDye[ch * nd + c] = truth::toHalf(dc[K * c + ch]);
            else std::fill(trDye.begin(), trDye.end(), (uint16_t)0);
            bytes += writeArray(rel / "dye.npy", "<f2", {nc, (std::size_t)w3.dyeNz(), (std::size_t)w3.dyeNy(), (std::size_t)w3.dyeNx()}, trDye.data(), trDye.size() * 2, true, "dye");
            lap("dye");
        }
        if (tr.dyeTracers) {   // the dye's tracers: x, y, z (grid metres, the dye file's frame) and the colour channel, float32 [n][4]
            const std::vector<float>& tv = w3.dyeTracers();
            const std::size_t all = tv.size() / 4, thin = (std::size_t)std::max(1, o.truthTracerThin);
            trTracers.clear();
            trTracers.reserve(4 * (all / thin + 1));
            // A tracer inside a solid is left out (2026-11-28): with the volume-flux form the tracers of the water next
            // to a plate may sit up to MACWater3D::dyeSolidDepthCells inside it, where there is no water to show.
            tr.dyeTracersInSolids = 0;
            for (std::size_t q = 0; q < all; q += thin) {
                if (tv[4 * q + 3] < 0.0f) continue;
                if (w3.pointInSdfSolid(tv[4 * q], tv[4 * q + 1], tv[4 * q + 2])) { ++tr.dyeTracersInSolids; continue; }
                trTracers.insert(trTracers.end(), tv.begin() + (std::ptrdiff_t)(4 * q), tv.begin() + (std::ptrdiff_t)(4 * q + 4));
            }
            const std::size_t nt = trTracers.size() / 4;
            static const float none[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            bytes += writeArray(rel / "dye_tracers.npy", "<f4", {nt, 4}, nt > 0 ? (const void*)trTracers.data() : (const void*)none, nt * 16, true, "dye_tracers");
            tr.dyeTracersLast = (long long)nt;
            lap("dye_tracers");
        }
        if (tr.flags) {
            buildFlags();
            bytes += writeArray(rel / "flags.npy", "|u1", shapeC, trFlags.data(), trFlags.size(), true, "flags");
            lap("flags");
        }
        if (o.truthVerify || o.truthCheck) {
            // read every array back; the faces and the pressure against the solver's own arrays, the derived ones
            // against the buffers built from them (their meaning is the checks' business)
            truth::NpyArray ru, rv, rw, rp, rc, ri, rn, rf;
            if (tr.faces) {
                verifyArray(rel / "u.npy", "<f4", U0, nU * 4, &ru);
                verifyArray(rel / "v.npy", "<f4", V0, nV * 4, &rv);
                verifyArray(rel / "w.npy", "<f4", W0, nW * 4, &rw);
            }
            if (tr.pressure) {
                std::vector<float> want(nCells);
                const float rho = w3.pressureToPascal();
                for (std::size_t c = 0; c < nCells; ++c) want[c] = rho * w3.pressure[c];
                verifyArray(rel / "pressure.npy", "<f4", want.data(), nCells * 4, &rp);
            }
            if (tr.centres) verifyArray(rel / "vel_cc.npy", "<f4", trCC.data(), trCC.size() * 4, &rc);
            if (tr.ink) {
                verifyArray(rel / "ink.npy", "<f4", trInk.data(), trInk.size() * 4, &ri);
                verifyArray(rel / "count.npy", "<u2", trCount.data(), trCount.size() * 2, &rn);
            }
            if (tr.flags) verifyArray(rel / "flags.npy", "|u1", trFlags.data(), trFlags.size(), &rf);
            lap("verify");
            if (o.truthCheck) {
                ++tr.checkFrames;
                const std::vector<float> ou = weightsOf(w3.faceOpenU(), nU), ov = weightsOf(w3.faceOpenV(), nV), ow = weightsOf(w3.faceOpenW(), nW);
                const bool haveFaces = ru.count() == nU && rv.count() == nV && rw.count() == nW;
                const bool haveFlags = rf.count() == nCells;
                // (a) divergence of the stored faces over the liquid cells (weighted as the solve weighs them); the
                //     inflow faces are in the field, so the emitter's divergence sources (the solve's stand-in for
                //     them in the cell behind) are not subtracted
                if (haveFaces && haveFlags) {
                    const std::vector<float> src(nCells, 0.0f);
                    const float* U = ru.f32(); const float* V = rv.f32(); const float* W = rw.f32();
                    double dmax = 0.0, umax = 1e-12;
                    for (int kk = 0; kk < w3.nz; ++kk)
                        for (int j = 0; j < w3.ny; ++j)
                            for (int i = 0; i < w3.nx; ++i) {
                                const std::size_t c = cId(i, j, kk);
                                if (!(rf.data[c] & 1) || (rf.data[c] & 16)) continue;
                                const double d = ((double)ou[uIdx(i + 1, j, kk)] * U[uIdx(i + 1, j, kk)] - (double)ou[uIdx(i, j, kk)] * U[uIdx(i, j, kk)] +
                                                  (double)ov[vIdx(i, j + 1, kk)] * V[vIdx(i, j + 1, kk)] - (double)ov[vIdx(i, j, kk)] * V[vIdx(i, j, kk)] +
                                                  (double)ow[wIdx(i, j, kk + 1)] * W[wIdx(i, j, kk + 1)] - (double)ow[wIdx(i, j, kk)] * W[wIdx(i, j, kk)]) / w3.dx - src[c];
                                dmax = std::max(dmax, std::fabs(d));
                                umax = std::max({umax, (double)std::fabs(U[uIdx(i, j, kk)]), (double)std::fabs(V[vIdx(i, j, kk)]), (double)std::fabs(W[wIdx(i, j, kk)])});
                            }
                    tr.divMax = std::max(tr.divMax, dmax);
                    tr.divRelMax = std::max(tr.divRelMax, dmax * w3.dx / umax);
                    tr.solverPostDivMax = std::max(tr.solverPostDivMax, (double)w3.stats().postProjectionMaxDivergence);
                    tr.tol = w3.effectivePressureTol();
                }
                // (b) the flow through every x section of the channel (between the inlet and the outlet face) against
                //     the SET rate (run.json inlet.flow_rate_m3_s), after the ramp
                if (haveFaces && flow && w3.simulatedTime() >= (double)inletSpec.rampTime + clock.frameInterval - 1e-9) {
                    const double qSet = 0.001 * o.inletLps;
                    const float* U = ru.f32();
                    double inletF = 0.0;
                    for (int i = bt; i <= w3.nx - bt; ++i) {
                        double F = 0.0;
                        for (int kk = bt; kk < w3.nz - bt; ++kk)
                            for (int j = bt; j < w3.ny - bt; ++j) F += (double)ou[uIdx(i, j, kk)] * U[uIdx(i, j, kk)];
                        F *= (double)w3.dx * w3.dx;
                        if (i == bt) { inletF = F; tr.fluxInletErrMax = std::max(tr.fluxInletErrMax, std::fabs(F / qSet - 1.0)); continue; }
                        if (i == w3.nx - bt) continue;   // the outlet face (shut faces are 0 there; the outlet cells hold no water)
                        tr.fluxErrMax = std::max(tr.fluxErrMax, std::fabs(F / qSet - 1.0));
                        tr.fluxMinRatio = std::min(tr.fluxMinRatio, F / qSet); tr.fluxMaxRatio = std::max(tr.fluxMaxRatio, F / qSet);
                    }
                    (void)inletF;
                    ++tr.fluxFrames;
                }
                // (c) the cell-centred copy against its faces (float32, bit for bit)
                if (haveFaces && rc.count() == nCells * 3) {
                    std::vector<float> cc;
                    cc.assign(nCells * 3, 0.0f);
                    const float* U = ru.f32(); const float* V = rv.f32(); const float* W = rw.f32();
                    for (int kk = 0; kk < w3.nz; ++kk)
                        for (int j = 0; j < w3.ny; ++j)
                            for (int i = 0; i < w3.nx; ++i) {
                                float* d = &cc[3 * cId(i, j, kk)];
                                d[0] = 0.5f * (U[uIdx(i, j, kk)] + U[uIdx(i + 1, j, kk)]);
                                d[1] = 0.5f * (V[vIdx(i, j, kk)] + V[vIdx(i, j + 1, kk)]);
                                d[2] = 0.5f * (W[wIdx(i, j, kk)] + W[wIdx(i, j, kk + 1)]);
                            }
                    for (std::size_t q = 0; q < cc.size(); ++q) { ++tr.ccCompared; if (std::memcmp(&cc[q], rc.f32() + q, 4) != 0) ++tr.ccMismatch; }
                }
                // (d) ink per cell against the particles: the total, and each port's streak (its ink-weighted centre
                //     in y and z per 20 mm slab along x, from the cells' centres against the particles' positions)
                if (ri.count() == 2 * nCells && rn.count() == nCells) {
                    const float* I = ri.f32();
                    const uint16_t* N = reinterpret_cast<const uint16_t*>(rn.data.data());
                    double cellTot[2] = {0, 0}, partTot[2] = {0, 0};
                    for (std::size_t c = 0; c < nCells; ++c) { cellTot[0] += (double)I[c] * N[c]; cellTot[1] += (double)I[nCells + c] * N[c]; }
                    const int slabs = std::max(1, (int)std::ceil(tank.x / 0.020));
                    const std::size_t nP = std::max<std::size_t>(1, portsMM.size());
                    std::vector<double> pw(nP * slabs, 0), py(nP * slabs, 0), pz(nP * slabs, 0), cw(nP * slabs, 0), cy(nP * slabs, 0), cz(nP * slabs, 0);
                    for (const MACWater3D::Particle& p : w3.particles) {
                        if (p.age < 0.0f || p.phase == MACWater3D::kPhaseAir) continue;
                        partTot[0] += p.ink0; partTot[1] += p.ink1;
                        const float xt = p.x - origin.x, yt = p.y - origin.y, zt = p.z - origin.z;
                        for (std::size_t q = 0; q < portsMM.size(); ++q) {
                            const float ink = portsMM[q].colour == 1 ? p.ink1 : p.ink0;
                            if (ink == 0.0f || std::fabs(1000.0 * yt - portsMM[q].y) >= 10.0 || std::fabs(1000.0 * zt - portsMM[q].z) >= 10.0) continue;
                            const int s = std::clamp((int)(xt / 0.020f), 0, slabs - 1);
                            pw[q * slabs + s] += ink; py[q * slabs + s] += ink * yt; pz[q * slabs + s] += ink * zt;
                        }
                    }
                    for (int kk = 0; kk < w3.nz; ++kk)
                        for (int j = 0; j < w3.ny; ++j)
                            for (int i = 0; i < w3.nx; ++i) {
                                const std::size_t c = cId(i, j, kk);
                                if (N[c] == 0) continue;
                                const double xt = (i + 0.5) * w3.dx - origin.x, yt = (j + 0.5) * w3.dx - origin.y, zt = (kk + 0.5) * w3.dx - origin.z;
                                for (std::size_t q = 0; q < portsMM.size(); ++q) {
                                    const double ink = (double)I[(std::size_t)portsMM[q].colour * nCells + c] * N[c];
                                    if (ink == 0.0 || std::fabs(1000.0 * yt - portsMM[q].y) >= 10.0 || std::fabs(1000.0 * zt - portsMM[q].z) >= 10.0) continue;
                                    const int s = std::clamp((int)(xt / 0.020), 0, slabs - 1);
                                    cw[q * slabs + s] += ink; cy[q * slabs + s] += ink * yt; cz[q * slabs + s] += ink * zt;
                                }
                            }
                    for (std::size_t q = 0; q < pw.size(); ++q) {
                        if (pw[q] < 16.0 || cw[q] < 16.0) continue;   // at least two cells' worth of inked particles
                        const double dy = cy[q] / cw[q] - py[q] / pw[q], dz = cz[q] / cw[q] - pz[q] / pw[q];
                        tr.inkCentroidMaxMM = std::max(tr.inkCentroidMaxMM, 1000.0 * std::sqrt(dy * dy + dz * dz));
                        ++tr.inkCentroidSamples;
                    }
                    for (int c = 0; c < 2; ++c) {
                        const double rel = std::fabs(cellTot[c] - partTot[c]) / std::max(1.0, partTot[c]);
                        tr.inkTotalRelMax = std::max(tr.inkTotalRelMax, rel);
                    }
                    tr.inkTotalLast = partTot[0] + partTot[1];
                }
                // (e) pressure at rest (gravity on, no inlet): p (Pa) against y over the liquid cells more than a cell
                //     from any SDF solid: slope over rho g, rms of the rest over rho g H; (f) the duct (no plates, an
                //     inlet): G = -dp/dx / rho over 20-80 % of the length against the exact laminar gradient
                if (rp.count() == nCells && haveFlags && w3.simulatedTime() >= (double)o.truthCheckFrom - 1e-9) {
                    const float* P = rp.f32();
                    const double rho = w3.pressureToPascal();
                    if (!flow && w3.params.gravity != 0.0f) {
                        double sy = 0, sp = 0, syy = 0, syp = 0, c = 0;
                        std::vector<std::pair<double, double>> yp;
                        for (int kk = bt; kk < w3.nz - bt; ++kk)
                            for (int j = bt; j < w3.ny - bt; ++j)
                                for (int i = bt; i < w3.nx - bt; ++i) {
                                    const std::size_t cc2 = cId(i, j, kk);
                                    if (!(rf.data[cc2] & 1) || (rf.data[cc2] & (2 | 4 | 8 | 16))) continue;
                                    if (w3.hasSdfSolids() && w3.solidDistance(Vec3{(i + 0.5f) * w3.dx - origin.x, (j + 0.5f) * w3.dx - origin.y, (kk + 0.5f) * w3.dx - origin.z}) < w3.dx) continue;
                                    const double y = (j + 0.5) * w3.dx - origin.y;
                                    yp.emplace_back(y, (double)P[cc2]);
                                    sy += y; sp += P[cc2]; syy += y * y; syp += y * P[cc2]; c += 1;
                                }
                        const double d = c * syy - sy * sy;
                        if (c > 2 && d > 0.0) {
                            const double slope = (c * syp - sy * sp) / d, icpt = (sp - slope * sy) / c;
                            double r2 = 0.0;
                            for (const auto& q : yp) { const double r = q.second - (icpt + slope * q.first); r2 += r * r; }
                            tr.restSlope.push_back(slope / (rho * gIntended));
                            tr.restRes.push_back(std::sqrt(r2 / c) / (rho * std::fabs(gIntended) * tank.y));
                        }
                    }
                    if (flow && plates.empty() && w3.solidCount() == 0) {
                        double sx = 0, sp = 0, sxx = 0, sxp = 0; long long c = 0;
                        for (int i = bt; i < w3.nx - bt; ++i) {
                            const double x = (i + 0.5) * w3.dx - origin.x;
                            if (x < 0.2 * tank.x || x > 0.8 * tank.x) continue;
                            double pm = 0.0; long long m = 0;
                            for (int kk = bt; kk < w3.nz - bt; ++kk) for (int j = bt; j < w3.ny - bt; ++j) { pm += P[cId(i, j, kk)]; ++m; }
                            pm /= (double)std::max(1LL, m);
                            sx += x; sp += pm; sxx += x * x; sxp += x * pm; ++c;
                        }
                        const double d = (double)c * sxx - sx * sx;
                        if (c > 2 && d > 0.0) tr.ductG.push_back(-((double)c * sxp - sx * sp) / d / rho);
                    }
                }
                lap("checks");
            }
        }
        ++tr.framesWritten;
        return bytes;
    };
    // run.json: the parameters file (everything to rerun and to label the run)
    auto emitterJson = [&](const MACWater3D::EmitterSpec& e) {
        J j = J::obj();
        j.set("enabled", J::boolean(e.enabled)).set("air", J::boolean(e.air));
        j.set("shape", J::integer((int)e.shape)).set("shape_note", J::str("0 circle, 1 rectangle, 2 slot (MACWater3D::EmitterShape)"));
        j.set("profile", J::integer((int)e.profile)).set("profile_note", J::str("0 plug (flat), 1 parabolic (rectangle: the developed laminar duct profile, White eq. 3-48)"));
        j.set("center_tank_m", truth::vec3(e.center)).set("direction", truth::vec3(e.direction)).set("width_axis", truth::vec3(e.widthAxis));
        j.set("diameter_m", J::f32(e.diameter)).set("width_m", J::f32(e.width)).set("height_m", J::f32(e.height));
        j.set("flow_rate_m3_s", J::f32(e.flowRate)).set("mean_speed_m_s", J::f32(e.meanSpeed));
        j.set("start_time_s", J::f32(e.startTime)).set("stop_time_s", J::f32(e.stopTime)).set("ramp_time_s", J::f32(e.rampTime));
        j.set("ramp_note", J::str("half cosine from 0 at start_time to flow_rate at start_time + ramp_time: Q(t) = Q (1 - cos(pi t / T)) / 2"));
        j.set("inflow_boundary", J::boolean(e.inflowBoundary)).set("pipe_length_m", J::f32(e.pipeLength)).set("body_cells", J::integer(e.bodyCells));
        return j;
    };
    auto solidJson = [&](int s) {
        const MACWater3D::SolidSpec& ss = w3.solidSpec(s);
        const MACWater3D::SolidReport sr = w3.solidReport(s);
        J j = J::obj();
        j.set("name", J::str(ss.name)).set("shape", J::str(MACWater3D::solidShapeName(ss.shape))).set("enabled", J::boolean(ss.enabled));
        j.set("center_tank_m", truth::vec3(ss.center)).set("axis", truth::vec3(ss.axis)).set("width_axis", truth::vec3(ss.widthAxis));
        j.set("half_extents_m", truth::vec3(ss.halfExtents)).set("radius_m", J::f32(ss.radius)).set("wall_m", J::f32(ss.wall));
        j.set("base_m", J::f32(ss.base)).set("length_m", J::f32(ss.length)).set("mesh_path", J::str(ss.meshPath)).set("mesh_scale", J::f32(ss.meshScale));
        j.set("carve", J::boolean(ss.carve)).set("thicken", J::boolean(ss.thicken)).set("wall_friction", J::boolean(ss.wallFriction));
        j.set("status", J::str(MACWater3D::solidStatusName(sr.status))).set("volume_m3", J::num(sr.volume)).set("volume_on_grid_m3", J::num(sr.volumeOnGrid));
        j.set("cells_covered", J::integer(sr.cellsCovered)).set("cells_cut", J::integer(sr.cellsCut));
        return j;
    };
    auto buildRunJson = [&](bool complete) {
        J r = J::obj();
        r.set("format", J::str("vizior-water3d-truth")).set("format_version", J::integer(1));
        r.set("written_by", J::str("Water3DRun (smoke_engine/tools/water3d_run.cpp, plan step 15)"));
        r.set("complete", J::boolean(complete));
        J cl = J::arr();
        for (const std::string& a : o.argvAll) cl.push(J::str(a));
        r.set("command_line", cl);
        r.set("rerun_note", J::str("build/Water3DRun --rerun run.json --out DIR repeats the run: these options without --out, then every solver setting from \"params\"; the geometry (grid, solids, inlet, ink) must match"));
        if (!o.rerunFrom.empty()) r.set("rerun_of", J::str(o.rerunFrom));
        r.set("git", gitRecord());
        J fmt = J::obj();
        fmt.set("truth", J::integer(1)).set("npy", J::str("NumPy format 1.0, little-endian, C order (numpy.load reads it)"));
        fmt.set("state", J::str("state/state_NNNNNN.w3d: raw format v2 (128-byte header + 8 float32 per liquid particle: x y z (tank m) u v w (m/s) ink0 ink1)"));
        fmt.set("compact", J::str("state/compact_NNNNNN.w3c: v1 (128-byte header + 14 bytes per particle: uint16 x y z (tank m = q x header step), float16 u v w, uint8 ink0 ink1)"));
        fmt.set("frames_record", J::str("frames.jsonl: one JSON object per frame"));
        r.set("formats", fmt);
        // the scene
        J sc = J::obj();
        sc.set("name", J::str(o.benchBody.empty() ? o.scene : o.benchBody));
        J so = J::obj();
        for (const auto& kv : opts) so.set(kv.first, J::str(kv.second));
        sc.set("start_options", so);
        sc.set("full_of_water", J::boolean(w3.params.liquidFillsBox));
        sc.set("fill_mm", J::f32(o.fillMM)).set("push_speed_m_s", J::f32(o.pushSpeed));
        if (!o.vortex.empty()) sc.set("vortex", J::str(o.vortex));
        if (!o.tg.empty()) sc.set("taylor_green", J::str(o.tg));
        if (!o.obstacle.empty()) sc.set("obstacle", J::str(o.obstacle));
        J pl = J::arr();
        for (const auto& p : plates) {
            J q = J::obj();
            q.set("name", J::str(p.name)).set("foot_tank_m", truth::vec3(p.foot)).set("dir", truth::vec3(p.dir)).set("normal", truth::vec3(p.normal));
            q.set("length_m", J::f32(p.length)).set("half_thickness_m", J::f32(p.halfThickness)).set("wall_overlap_m", J::f32(p.wallOverlap));
            pl.push(q);
        }
        sc.set("plates", pl);
        sc.set("plate_friction", J::boolean(plateFriction));
        r.set("scene", sc);
        r.set("grid", gridJson());
        J ti = J::obj();
        ti.set("frame_interval_s", J::num(clock.frameInterval)).set("fps", J::num(o.fps)).set("frames", J::integer(clock.totalFrames));
        ti.set("seconds", J::num(o.seconds)).set("frame_time_rule", J::str("frame k at exactly k x frame_interval_s of simulated time (Water3DSetup::FrameClock)"));
        ti.set("dt_max_s", J::f32(cfg.dtMax)).set("cfl", J::f32(cfg.cfl)).set("dt_min_s", J::f32(cfg.dtMin));
        ti.set("truth_every", J::integer(o.truthEvery));
        r.set("time", ti);
        J ph = J::obj();
        ph.set("viscosity_m2_s", J::f32(w3.params.viscosity)).set("viscosity_set_m2_s", J::num(nuIntended));
        ph.set("viscosity_over_water", J::num(w3.params.viscosity / 1.0e-6, 6));
        ph.set("liquid_density_kg_m3", J::f32(w3.params.liquidDensity));
        ph.set("gravity_solver_m_s2", J::f32(w3.params.gravity)).set("gravity_axis", J::str("y (negative: down)"));
        ph.set("gravity_folded_into_pressure", J::boolean(flow && o.brk != "outlet_gravity"));
        ph.set("gravity_physical_m_s2", J::f32(flow ? -9.8f : w3.params.gravity));
        ph.set("pressure_note", J::str(flow ? "full conduit with an inlet: the solver runs without gravity and its pressure is the dynamic part (the outlet cells at p = 0); "
                                              "the physical pressure adds rho g (y_ref - y) for a reference height y_ref of your choice (it moves nothing in a full conduit of uniform water)"
                                            : "the solver's pressure includes gravity (hydrostatic at rest)"));
        ph.set("particle_volume_m3", J::num(w3.particleVolume())).set("particles_per_cell", J::integer(w3.params.particlesPerCell));
        r.set("physics", ph);
        J in = J::obj();
        in.set("present", J::boolean(flow));
        if (flow && w3.emitterCount() > 0) {
            in.set("set_flow_rate_m3_s", J::num(0.001 * o.inletLps * (o.brk == "inlet_rate" ? 1.1 : 1.0)));
            in.set("set_flow_rate_l_s", J::f32(o.inletLps)).set("mean_speed_m_s", J::num(inletMean)).set("profile", J::str(o.profile));
            in.set("start_flow", J::boolean(o.startFlow)).set("ramp_s", J::f32(inletSpec.rampTime));
            in.set("emitter", emitterJson(w3.emitterSpec(0)));
            const MACWater3D::EmitterReport er = w3.emitterReport(0);
            in.set("report_area_m2", J::num(er.area)).set("report_flow_rate_m3_s", J::num(er.flowRate)).set("report_grid_inflow_m3_s", J::num(er.gridInflow));
        }
        r.set("inlet", in);
        J outl = J::obj();
        outl.set("plus_x", J::boolean(w3.params.outletPlusX)).set("pressure_pa", J::integer(0));
        outl.set("no_backflow", J::boolean(w3.params.outletPlusX && !w3.solidTest.outletBackflow));
        outl.set("note", J::str("the whole +x face inside the cross-section is open at p = 0; particles past it leave; a face that would draw water back in is shut for that step"));
        r.set("outlet", outl);
        J em = J::arr();
        for (int e = 0; e < w3.emitterCount(); ++e) em.push(emitterJson(w3.emitterSpec(e)));
        r.set("emitters", em);
        J sl = J::arr();
        for (int s = 0; s < w3.solidCount(); ++s) sl.push(solidJson(s));
        r.set("solids", sl);
        J ink = J::obj();
        ink.set("on", J::boolean(o.ink)).set("moved_rule", J::str(o.inkMoved));
        J ports = J::arr();
        for (std::size_t q = 0; q < portsMM.size() && q < w3.inkPorts.size(); ++q) {
            const PortMM& pm = portsMM[q];
            const MACWater3D::InkPort& ip = w3.inkPorts[q];
            J pj = J::obj();
            pj.set("y_mm", J::f32(pm.y)).set("z_mm", J::f32(pm.z)).set("w_mm", J::f32(pm.w)).set("h_mm", J::f32(pm.h)).set("colour", J::integer(pm.colour));
            pj.set("start_s", J::f32(pm.start)).set("on_s", J::f32(pm.on)).set("off_s", J::f32(pm.off));
            pj.set("lo_grid_m", truth::f32arr(ip.lo, 3)).set("hi_grid_m", truth::f32arr(ip.hi, 3)).set("emitter", J::integer(ip.emitter));
            ports.push(pj);
        }
        ink.set("ports", ports);
        r.set("ink", ink);
        if (o.dye) {   // 2026-11-27
            J dj = J::obj();
            dj.set("on", J::boolean(true)).set("layout", J::str(o.dyeKind)).set("stripe_mm", J::f32(o.dyeStripeMM)).set("factor", J::integer(w3.dyeFactorClamped()));
            if (o.dyeKind == "lines") dj.set("lines", J::integer(o.dyeLines));
            if (o.dyeKind == "jets") dj.set("jet_rows", J::integer(o.dyeLines)).set("jets_across_the_depth", J::integer(o.dyeJetsAcross)).set("jet_diameter_mm", J::f32(o.dyeJetMM));
            dj.set("cell_m", J::f32(w3.dyeCellSize())).set("nx", J::integer(w3.dyeNx())).set("ny", J::integer(w3.dyeNy())).set("nz", J::integer(w3.dyeNz()));
            // the dye's physical and numerical parameters (2026-11-28)
            dj.set("scheme_name", J::str(w3.dyeTracersOn() ? "tracers" : (o.dyeMacCormack ? "grid_maccormack" : "grid_semi_lagrangian")));
            dj.set("scheme", J::str(w3.dyeTracersOn()
                ? "tracer particles of the dye's own (not the water's particles): born at the inlet plane where the layout has dye, one per tracer spacing of water "
                  "that comes in per lattice column; moved every step through the projected velocity, RK2 midpoint, second order in time (first slope: the field of the "
                  "step before; half-way: the mean of that and this step's field); never averaged, so no numerical diffusion; the dye field is their count per dye cell"
                : (o.dyeMacCormack ? "semi-Lagrangian RK2 path + MacCormack correction, reverted to the plain value outside the 8 values interpolated (Selle et al. 2008)"
                                   : "semi-Lagrangian RK2 path, trilinear (no correction); numerical blur about 8e-7 m^2/s")));
            dj.set("physical_diffusion", J::str("none"));
            dj.set("physical_diffusion_note", J::str("a real dye (fluorescein in water, about 4.25e-10 m^2/s at 25 C; Schmidt number about 2400) widens an edge by "
                                                     "about 0.4 mm over the channel's 25 s: below the dye cell, not resolvable, left out"));
            if (w3.dyeTracersOn()) {
                const int m = w3.dyeTracersPerAxisClamped();
                J tj = J::obj();
                tj.set("per_axis", J::integer(m)).set("per_dye_cell", J::integer(m * m * m)).set("spacing_m", J::f32(w3.dyeTracerSpacing()));
                tj.set("water_per_tracer_m3", J::num(std::pow((double)w3.dyeTracerSpacing(), 3.0)));
                tj.set("counted", J::str(w3.dyeDepositTent ? "tent weights over the 8 nearest dye cells (a share that would fall into a wall or a plate goes to the tracer's own cell)"
                                                           : "each in its own dye cell"));
                tj.set("at_solids", J::str("a tracer that ends inside a plate is put back on its surface along the SDF gradient; box walls stop it; past the outlet it is removed"));
                dj.set("tracers", tj);
            }
            // the colour channels in use and how the files map to a Houdini volume and points (2026-11-28; Houdini is not installed
            // here: the mapping is written from Houdini's documentation and not tried)
            dj.set("colours", J::integer(o.dyeColours));
            dj.set("colour_order", J::str(o.dyeColours >= 3 ? "lines / stripes from the top down: white, green, red in turn" : "lines / stripes from the top down: green, red in turn"));
            J chj = J::arr();
            for (int ch = 0; ch < o.dyeColours; ++ch) {
                const Water3DSetup::DyeColour& col = Water3DSetup::dyeColour(ch);
                J cj = J::obj();
                J rgb = J::arr(); rgb.push(J::integer(col.r)).push(J::integer(col.g)).push(J::integer(col.b));
                cj.set("index", J::integer(ch)).set("name", J::str(col.name)).set("display_rgb", rgb);
                chj.push(cj);
            }
            dj.set("channels", chj);
            dj.set("channels_note", J::str("dye.npy's first axis and a tracer's 4th number are this index; the colours are display only (the solver treats the channels alike)"));
            {
                const float h = w3.dyeCellSize();
                J hj = J::obj();
                hj.set("tested_in_houdini", J::boolean(false));
                hj.set("frame", J::str("grid metres: x along the channel (the flow goes to +x), y up, z through the depth; right-handed, metres, y up, as Houdini's defaults. "
                                       "The origin (0, 0, 0) is the outer corner of the box at the inlet end (lowest x), under the floor (lowest y), at the lowest z: "
                                       "the corner of the first dye voxel, not its centre. The water's box starts at tank_origin_m inside it (the wall's thickness)."));
                J tor = J::arr(); tor.push(J::f32(origin.x)).push(J::f32(origin.y)).push(J::f32(origin.z));
                hj.set("tank_origin_m", tor);
                J vj = J::obj();
                J res = J::arr(); res.push(J::integer(w3.dyeNx())).push(J::integer(w3.dyeNy())).push(J::integer(w3.dyeNz()));
                J bmin = J::arr(); bmin.push(J::f32(0.0f)).push(J::f32(0.0f)).push(J::f32(0.0f));
                J bmax = J::arr(); bmax.push(J::f32(h * (float)w3.dyeNx())).push(J::f32(h * (float)w3.dyeNy())).push(J::f32(h * (float)w3.dyeNz()));
                vj.set("file", J::str("frames/NNNNNN/dye.npy")).set("dtype", J::str("float16 (little endian)"));
                vj.set("array_axes", J::str("[channel][z][y][x]: C order, x runs fastest"));
                vj.set("resolution_xyz", res).set("voxel_size_m", J::f32(h)).set("bounds_min_m", bmin).set("bounds_max_m", bmax);
                vj.set("voxel_centre", J::str("voxel (i, j, k) along (x, y, z) has its centre at ((i + 0.5) h, (j + 0.5) h, (k + 0.5) h)"));
                vj.set("one_volume_per_channel", J::str("a = numpy.load(file).astype(numpy.float32); for channel c: geo.createVolume(nx, ny, nz, hou.BoundingBox(0, 0, 0, nx h, ny h, nz h)).setAllVoxels(a[c].ravel()) "
                                                        "(a[c].ravel() is x fastest, then y, then z: the order Houdini's volumes are reported to take; check once with a known pattern)"));
                vj.set("values", J::str("density 0..1 of dyed water per voxel (1 = fully dyed; tracer scheme: sampling noise of about 0.2 around the value with 8 tracers per voxel, "
                                        "so single voxels of fully dyed water reach about 2); 0 in walls and in voxels that lie wholly inside a plate; a voxel a plate cuts holds the "
                                        "density of the water in it"));
                hj.set("volume", vj);
                if (w3.dyeTracersOn()) {
                    J pj = J::obj();
                    pj.set("file", J::str("frames/NNNNNN/dye_tracers.npy (--truth dye_tracers)")).set("written", J::boolean(tr.dyeTracers));
                    pj.set("dtype", J::str("float32 (little endian)")).set("array_axes", J::str("[n][4]: x, y, z in grid metres (the volume's frame), then the channel index as a float"));
                    pj.set("thin", J::integer(std::max(1, o.truthTracerThin)));
                    pj.set("water_per_point_m3", J::num(std::pow((double)w3.dyeTracerSpacing(), 3.0) * (double)std::max(1, o.truthTracerThin)));
                    pj.set("rows", J::str("frames.jsonl: dye_tracers per frame (the count changes from frame to frame)"));
                    pj.set("inside_solids", J::str("left out: the tracers that stand for the water in the cells a plate cuts may sit up to 1.5 cells inside the plate; the file holds only "
                                                   "tracers in the water (frames.jsonl: dye_tracers_in_solids per frame is the number left out)"));
                    pj.set("as_points", J::str("one point per row with P = (x, y, z) and an integer attribute for the channel; rasterise per channel (for example Volume Rasterize "
                                               "Attributes) with each point worth water_per_point_m3 of dyed water"));
                    hj.set("points", pj);
                }
                dj.set("houdini", hj);
            }
            J ij = J::obj();
            ij.set("mode", J::str(o.dyePulseOn > 0.0f ? "pulsed" : "steady")).set("on_s", J::f32(o.dyePulseOn)).set("off_s", J::f32(o.dyePulseOff));
            ij.set("where", J::str("the inlet face, where a port covers the dye cell's centre; concentration 1 there"));
            dj.set("injection", ij);
            if (w3.dyeTracersOn()) {
                dj.set("tracer_interpolation", J::str(w3.dyeTracerInterp != 0
                    ? "each velocity component: quadratic B-spline along its own axis, linear across (divergence-free where the grid field is)" : "trilinear"));
                dj.set("tracer_velocity", J::str(w3.dyeFluxForm
                    ? "face velocity x open face fraction (the volume flux the pressure solve conserves in cells a plate cuts), mirrored into the box walls"
                    : "face velocity, mirrored into the box walls"));
                dj.set("count", J::str("tent weights over the 8 nearest voxels; a voxel at a box wall is divided by the part of its tent that lies in the box"));
                dj.set("tracer_sort_interval_steps", J::integer(w3.dyeTracerSortInterval));
            }
            dj.set("boundaries", J::str(w3.dyeTracersOn()
                ? "the velocity is the projected field with the inlet faces set; tracers stay inside the box, stay within 1.5 cells of a plate's surface (volume-flux form) or are pushed out of SDF solids (without it), and are removed past the outlet"
                : "inlet wall cells hold the layout (colour c = 1 where a port of colour c covers the cell centre); outlet wall cells copy the "
                  "last cell inside; solids and walls 0 and never sampled; the velocity is the projected field with the inlet faces set"));
            J dp = J::arr();
            for (const PortMM& pm : dyePortsMM) {
                J pj = J::obj();
                pj.set("y_mm", J::f32(pm.y)).set("z_mm", J::f32(pm.z)).set("w_mm", J::f32(pm.w)).set("h_mm", J::f32(pm.h)).set("colour", J::integer(pm.colour));
                dp.push(pj);
            }
            dj.set("ports", dp);
            r.set("dye", dj);
        }
        J fx = J::obj();
        fx.set("on", J::boolean(w3.pressureReflectionInUse() > 0.0f || w3.transferCompensationInUse() > 0.0f));
        fx.set("pressureReflection", J::f32(w3.params.pressureReflection)).set("transferCompensation", J::f32(w3.params.transferCompensation));
        fx.set("transferCompensationIters", J::integer(w3.params.transferCompensationIters)).set("transferCompensationCutCells", J::f32(w3.params.transferCompensationCutCells));
        fx.set("particlesToWalls", J::boolean(w3.params.particlesToWalls)).set("viscosityPressurePredictor", J::boolean(w3.params.viscosityPressurePredictor));
        fx.set("densityCorrectsPositions", J::boolean(w3.params.densityCorrectsPositions)).set("reseedAffine", J::boolean(w3.params.reseedAffine));
        fx.set("pressureReflectionGravityMove", J::boolean(w3.params.pressureReflectionGravityMove));
        fx.set("transferCompensationSurfaceBand", J::integer(w3.params.transferCompensationSurfaceBand));
        fx.set("transferCompensationMaxShare", J::f32(w3.params.transferCompensationMaxShare));
        fx.set("transferCompensationThinOnly", J::boolean(w3.params.transferCompensationThinOnly));
        r.set("solver_fixes", fx);
        r.set("params", tr.paramsStart.t == J::T::Obj ? tr.paramsStart : truth::paramsJson(w3.params));
        J be = J::obj();
        be.set("requested", J::str(o.backend)).set("name", J::str(w3.stats().backendName)).set("cuda", J::boolean(w3.stats().cudaEnabled));
        r.set("backend", be);
        if (!o.brk.empty()) r.set("deliberate_error", J::str(o.brk));
        r.set("arrays", arraysJson());
        J parts = J::obj();
        parts.set("faces", J::boolean(tr.faces)).set("centres", J::boolean(tr.centres)).set("pressure", J::boolean(tr.pressure)).set("ink", J::boolean(tr.ink));
        parts.set("dye", J::boolean(tr.dye)).set("dye_tracers", J::boolean(tr.dyeTracers));
        parts.set("flags", J::boolean(tr.flags)).set("grid", J::boolean(tr.grid)).set("params", J::boolean(tr.params));
        parts.set("surface_mesh", J::str("not written: no free surface in a full conduit; a liquid surface mesher is left to the step that brings back free-surface scenes"));
        r.set("parts", parts);
        return r;
    };
    auto writeRunJson = [&](const J& r) {
        std::string s;
        truth::dump(s, r, 0);
        s += '\n';
        if (!truth::writeText(tr.dir / "run.json", s)) { std::fprintf(stderr, "cannot write run.json\n"); std::exit(1); }
    };
    // frames.jsonl: one line per frame
    auto appendFrameRecord = [&](int k, double t, long long n, double deliveredM3, double outM3, double vmax, double rms, long long bytes, bool grid) {
        J f = J::obj();
        f.set("frame", J::integer(k)).set("time_s", J::num(t)).set("frame_time_s", J::num(clock.frameTime(k))).set("time_error_s", J::num(t - clock.frameTime(k), 6));
        f.set("steps_total", J::integer(clock.stepsTotal)).set("steps_in_frame", J::integer(clock.stepsThisFrame));
        f.set("dt_min_s", J::f32(clock.dtMinSeen)).set("dt_max_s", J::f32(clock.dtMaxSeen));
        f.set("particles", J::integer(n)).set("liquid_m3", J::num((double)n * w3.particleVolume()));
        f.set("delivered_m3", J::num(deliveredM3)).set("outflow_m3", J::num(outM3));
        f.set("max_speed_m_s", J::f32((float)vmax)).set("rms_speed_m_s", J::num(rms, 9));
        f.set("pressure_iters", J::integer(w3.stats().pressureIters)).set("pressure_residual", J::f32(w3.stats().pressureResidual));
        f.set("post_projection_max_divergence_1_s", J::f32(w3.stats().postProjectionMaxDivergence));
        if (o.dye) {
            J a = J::arr(), b = J::arr(), c = J::arr();   // per colour in use
            for (int ch = 0; ch < o.dyeColours; ++ch) { a.push(J::num(w3.dyeEmitted[ch])); b.push(J::num(w3.dyeLeft[ch])); c.push(J::num(dyeInsideLast[ch])); }
            f.set("dye_put_in_m3", a); f.set("dye_left_m3", b); f.set("dye_inside_m3", c);
        }
        if (o.ink) {
            J a = J::arr(); a.push(J::num(w3.inkEmitted[0])).push(J::num(w3.inkEmitted[1])); f.set("ink_put_in", a);
            J b = J::arr(); b.push(J::num(w3.inkLeft[0])).push(J::num(w3.inkLeft[1])); f.set("ink_left", b);
        }
        if (tr.dyeTracers && grid) f.set("dye_tracers", J::integer(tr.dyeTracersLast));   // rows of this frame's dye_tracers.npy
        if (tr.dyeTracers && grid) f.set("dye_tracers_in_solids", J::integer(tr.dyeTracersInSolids));   // left out of it (inside a plate)
        f.set("grid_fields", J::boolean(grid)).set("bytes_written", J::integer(bytes));
        if (!grid && clock.stepsTotal == 0) f.set("grid_note", J::str("the start, before the solver's first step: no grid fields (the particles are in the state file)"));
        const std::string line = truth::dumpLine(f) + "\n";
        FILE* fp = std::fopen((tr.dir / "frames.jsonl").string().c_str(), k == 0 ? "wb" : "ab");
        if (!fp || std::fwrite(line.data(), 1, line.size(), fp) != line.size()) { std::fprintf(stderr, "cannot write frames.jsonl\n"); std::exit(1); }
        std::fclose(fp);
        tr.jsonlBytes += (long long)line.size(); ++tr.jsonlLines;
        tr.timeErrMax = std::max(tr.timeErrMax, std::fabs(t - clock.frameTime(k)));
    };
    // Dye lines (2026-11-27): how far downstream the lines stay separate.  In a 10 mm slab at mid depth (the mean over
    // the slab, as the viewer shows it), at stations every 20 mm: the bands = runs of dye cells where colour 0 + colour 1
    // >= 0.5 (at least half strength) along the height, each band's peak and colour purity (mean of max(c0, c1) / (c0 +
    // c1): 1 = one colour, 0.5 = an even orange/blue mix).  A station is "intact" when it has exactly as many bands as
    // lines and every band is at least 0.9 pure; DYE_LINES_SUMMARY gives the last intact station before the first one
    // that is not (scanning from the inlet) and the furthest station with any band.  Every 5 s; the stations at the end.
    auto dyeLinesReport = [&](double t, bool detail) {
        if (!o.dye || o.dyeKind != "lines") return;
        const float zc = origin.z + 0.5f * tank.z;
        std::vector<float> slab;
        w3.dyeSlabImage(zc - 0.005f, zc + 0.005f, slab);
        const int fxD = w3.dyeNx(), fyD = w3.dyeNy();
        const float h = w3.dyeCellSize();
        if ((long long)slab.size() != 4LL * fxD * fyD) return;
        double intactTo = 0.0, dyedTo = 0.0;
        bool broken = false;
        std::string firstBad = "-";
        for (double xmm = 10.0; xmm < 1000.0 * tank.x; xmm += 20.0) {
            const int ii = std::clamp((int)((origin.x + 0.001 * xmm) / h), 0, fxD - 1);
            int bands = 0; double peakMin = 1e9, purityMin = 1e9;
            double peak = 0.0, sw = 0.0, pur = 0.0; bool in = false;
            auto closeBand = [&]() { if (in) { ++bands; peakMin = std::min(peakMin, peak); purityMin = std::min(purityMin, sw > 0 ? pur / sw : 1.0); } in = false; peak = sw = pur = 0.0; };
            for (int jj = 0; jj < fyD; ++jj) {
                const float* s = &slab[(std::size_t)4 * ((std::size_t)ii + (std::size_t)fxD * jj)];
                const double sum = (s[3] >= 0.5f) ? (double)s[0] + s[1] + s[2] : 0.0;
                if (sum >= 0.5) { in = true; peak = std::max(peak, sum); sw += sum; pur += std::max({s[0], s[1], s[2]}); }
                else closeBand();
            }
            closeBand();
            if (bands > 0) dyedTo = xmm;
            const bool intact = bands == o.dyeLines && purityMin >= 0.9;
            if (!broken && intact) intactTo = xmm;
            if (!broken && !intact) { broken = true; char b[96]; std::snprintf(b, sizeof(b), "%.0f(bands=%d,purity=%.2f)", xmm, bands, bands > 0 ? purityMin : 0.0); firstBad = b; }
            if (detail) std::printf("DYE_LINES t=%.2f x_mm=%.0f bands=%d peak_min=%.3f purity_min=%.3f\n", t, xmm, bands, bands > 0 ? peakMin : 0.0, bands > 0 ? purityMin : 0.0);
        }
        std::printf("DYE_LINES_SUMMARY t=%.2f lines=%d intact_to_mm=%.0f first_not_intact=%s dyed_to_mm=%.0f\n", t, o.dyeLines, intactTo, firstBad.c_str(), dyedTo);
    };
    auto takeFrame = [&](int k) {
        w3.syncHostParticles();
        if (backendName.empty()) backendName = w3.stats().backendName;
        const double t = w3.simulatedTime();
        const double err = t - clock.frameTime(k);
        maxTimeError = std::max(maxTimeError, std::fabs(err));
        rec.clear();
        double ke = 0.0, sumSq = 0.0, cx = 0.0, cy = 0.0, cz = 0.0;
        float vmax = 0.0f;
        std::vector<float> colN, colV, colI0, colI1;
        if (o.pictures) { colN.assign((std::size_t)w3.nx * w3.ny, 0.0f); colV.assign((std::size_t)w3.nx * w3.ny, 0.0f); }
        if (o.pictures && o.ink) { colI0.assign((std::size_t)w3.nx * w3.ny, 0.0f); colI1.assign((std::size_t)w3.nx * w3.ny, 0.0f); }
        double inkIn[2] = {0.0, 0.0};
        long long inkMixed = 0, inkFrac = 0, inked = 0;
        std::vector<int> cellAll, cellInk;
        const bool holesNow = o.ink && o.inkHoles;
        if (holesNow) { cellAll.assign((std::size_t)w3.nx * w3.ny * w3.nz, 0); cellInk.assign((std::size_t)w3.nx * w3.ny * w3.nz, 0); }
        const bool streakNow = o.ink && o.inkCheck && t >= (double)o.inkCheckFrom - 1e-9;
        if (o.ink && o.inkCheck && streakAcc.empty()) { streakAcc.assign(3 * portsMM.size(), StreakAcc{}); pulseRows.assign(portsMM.size(), {}); }
        std::vector<PulseRow> pulseNow;
        if (o.ink && o.inkCheck) { pulseNow.assign(portsMM.size(), PulseRow{t, std::vector<double>(3, 0.0), 0.0}); }
        double tgUP = 0.0, tgPP = 0.0, vortexE = 0.0;
        const double vortexBase = (flow && o.tg.empty()) ? inletMean : 0.0;   // the vortex's own velocity: against the uniform flow
        PlateCount pc;
        // --diag: particles inside a plate (per plate: count, deepest, along-plate position) and particles faster
        // than 5 x the push speed (distance to the nearest plate and to the nearest box wall, in cells)
        long long dIn[3] = {0, 0, 0}; float dDeep[3] = {0, 0, 0}; double dS[3] = {0, 0, 0};
        long long dInSeenOutside = 0;   // inside the exact plate but outside it as the solver sees it (node SDF)
        long long dOut = 0; double dOutU = 0.0; float dOutMaxX = 0.0f;   // --diag with an outlet: the last two cells
        long long dFast = 0, dFastNearPlate = 0, dFastNearWall = 0; float dFastMax = 0.0f; float dFastPos[3] = {0, 0, 0}; float dFastPlate = 0.0f;
        std::vector<uint8_t> seenNow;
        // an id carried by more than one particle this frame (reseeding copies a neighbour, its age with it) says
        // nothing about where that particle was: every copy gets a new id and no crossing test
        std::vector<uint8_t> idCount;
        if (o.track) {
            seenNow.assign(idSeen.size(), 0);
            idCount.assign(idSeen.size(), 0);
            for (const MACWater3D::Particle& p : w3.particles) {
                if (p.age < kIdBase - 0.5f || p.phase == MACWater3D::kPhaseAir) continue;
                const long long id = std::llround((double)p.age - kIdBase);
                if (id >= 0 && id < (long long)idCount.size() && idCount[(std::size_t)id] < 255) ++idCount[(std::size_t)id];
            }
        }
        int crossPrinted = 0;
        long long obstacleInsideNow = 0;
        for (MACWater3D::Particle& p : w3.particles) {
            if (p.age < 0.0f || p.phase == MACWater3D::kPhaseAir) continue;
            const float x = p.x - origin.x, y = p.y - origin.y, z = p.z - origin.z;
            rec.insert(rec.end(), {x, y, z, p.u, p.v, o.brk == "state_io" ? p.v : p.w, p.ink0, p.ink1});
            const double s2 = (double)p.u * p.u + (double)p.v * p.v + (double)p.w * p.w;
            if (o.ink) {
                inkIn[0] += p.ink0; inkIn[1] += p.ink1;
                const bool has = p.ink0 != 0.0f || p.ink1 != 0.0f;
                if (has) ++inked;
                if (p.ink0 != 0.0f && p.ink1 != 0.0f) ++inkMixed;
                if ((p.ink0 != 0.0f && p.ink0 != 1.0f) || (p.ink1 != 0.0f && p.ink1 != 1.0f)) ++inkFrac;
                if (holesNow) {
                    const std::size_t c = (std::size_t)std::clamp((int)(p.x / w3.dx), 0, w3.nx - 1) + (std::size_t)w3.nx *
                        ((std::size_t)std::clamp((int)(p.y / w3.dx), 0, w3.ny - 1) + (std::size_t)w3.ny * (std::size_t)std::clamp((int)(p.z / w3.dx), 0, w3.nz - 1));
                    ++cellAll[c]; if (has) ++cellInk[c];
                }
                if (o.pictures) {
                    const std::size_t c = (std::size_t)std::clamp((int)(p.x / w3.dx), 0, w3.nx - 1) + (std::size_t)w3.nx * (std::size_t)std::clamp((int)(p.y / w3.dx), 0, w3.ny - 1);
                    colI0[c] += p.ink0; colI1[c] += p.ink1;
                }
                if (o.inkCheck && has) {
                    for (std::size_t q = 0; q < portsMM.size(); ++q) {
                        const PortMM& pm = portsMM[q];
                        const float ink = pm.colour == 1 ? p.ink1 : p.ink0;
                        const double dy = 1000.0 * y - pm.y, dz = 1000.0 * z - pm.z;
                        if (ink == 0.0f || std::fabs(dy) >= 10.0 || std::fabs(dz) >= 10.0) continue;
                        pulseNow[q].all += ink;
                        for (int st = 0; st < 3; ++st) {
                            if (x > stationX[st]) pulseNow[q].beyond[(std::size_t)st] += ink;
                            if (streakNow && std::fabs(x - stationX[st]) < 0.5f * w3.dx) {
                                StreakAcc& a = streakAcc[(std::size_t)st * portsMM.size() + q];
                                a.n += ink; a.y += ink * dy; a.y2 += ink * dy * dy; a.z += ink * dz; a.z2 += ink * dz * dz;
                            }
                        }
                    }
                }
            }
            if (!o.tg.empty()) {   // the Taylor-Green pattern at the particle
                const double fx = std::sin(tgPi * x / tgA) * std::cos(tgPi * y / tgA), fy = -std::cos(tgPi * x / tgA) * std::sin(tgPi * y / tgA);
                tgUP += (double)p.u * fx + (double)p.v * fy; tgPP += fx * fx + fy * fy;
            }
            if (!o.vortex.empty() && o.tg.empty()) {
                // the vortex's own energy: inside 3 R of its centre, which moves with the uniform flow (99.9 % of a
                // Taylor vortex's energy; the background motion of the rest of the channel stays out)
                const double rx = (double)x - (vxX0 + vortexBase * t), ry = (double)y - vxY0;
                if (rx * rx + ry * ry <= 9.0 * vxR * vxR) {
                    const double du = (double)p.u - vortexBase;
                    vortexE += du * du + (double)p.v * p.v + (double)p.w * p.w;
                }
            }
            sumSq += s2; vmax = std::max(vmax, (float)std::sqrt(s2));
            cx += x; cy += y; cz += z;
            if (o.pictures) {
                const int i = std::clamp((int)(p.x / w3.dx), 0, w3.nx - 1), j = std::clamp((int)(p.y / w3.dx), 0, w3.ny - 1);
                colN[(std::size_t)i + (std::size_t)w3.nx * j] += 1.0f;
                colV[(std::size_t)i + (std::size_t)w3.nx * j] += (float)std::sqrt(s2);
            }
            if (!o.obstacle.empty() && w3.solidDistance({x, y, z}) < -0.1f * w3.dx) ++obstacleInsideNow;
            if (channel) {
                float nearest = 1e9f;
                for (std::size_t q = 0; q < plates.size(); ++q) {
                    const auto& pl = plates[q];
                    const float d = plateSdf(pl, x, y);
                    nearest = std::min(nearest, d);
                    if (d < -0.1f * w3.dx) {
                        ++pc.inside;
                        if (o.diag && w3.solidNodeDistance({x, y, z}) > -0.1f * w3.dx) ++dInSeenOutside;
                        if (o.diag && q < 3) { ++dIn[q]; dDeep[q] = std::min(dDeep[q], d / w3.dx); dS[q] += (x - pl.foot.x) * pl.dir.x + (y - pl.foot.y) * pl.dir.y; }
                    }
                }
                if (o.diag && flow && x > tank.x - 2.0f * w3.dx) { ++dOut; dOutU += p.u; dOutMaxX = std::max(dOutMaxX, x); }
                if (std::sqrt(s2) > fastSpeed) {
                    ++dFast;
                    const float wallD = std::min({x, tank.x - x, y, tank.y - y, z, tank.z - z});
                    if (nearest < 2.0f * w3.dx) ++dFastNearPlate;
                    if (wallD < 2.0f * w3.dx) ++dFastNearWall;
                    if (std::sqrt(s2) > dFastMax) { dFastMax = (float)std::sqrt(s2); dFastPos[0] = x; dFastPos[1] = y; dFastPos[2] = z; dFastPlate = nearest / w3.dx; }
                }
                if (o.track) {
                    long long id;
                    if (p.age >= kIdBase - 0.5f) id = std::llround((double)p.age - kIdBase);
                    else id = -1;
                    if (id >= 0 && id < (long long)idCount.size() && idCount[(std::size_t)id] > 1) { ++duplicateIds; id = -1; }
                    if (id < 0) {
                        if (!freeIds.empty()) { id = freeIds.back(); freeIds.pop_back(); }
                        else id = nextId++;
                        if ((std::size_t)id >= idSeen.size()) {
                            const std::size_t want = (std::size_t)id + 1 + 65536;
                            idSeen.resize(want, 0); seenNow.resize(want, 0); idSide.resize(want * 2 * plates.size(), 0.0f);
                        }
                    } else if (idSeen[(std::size_t)id]) {
                        for (std::size_t q = 0; q < plates.size(); ++q) {
                            const auto& pl = plates[q];
                            const float s = (x - pl.foot.x) * pl.dir.x + (y - pl.foot.y) * pl.dir.y;
                            const float qq = (x - pl.foot.x) * pl.normal.x + (y - pl.foot.y) * pl.normal.y;
                            const float sPrev = idSide[((std::size_t)id * plates.size() + q) * 2 + 1];
                            const float qPrev = idSide[((std::size_t)id * plates.size() + q) * 2];
                            const float shadowEnd = pl.length - 2.0f * w3.dx;
                            if (s >= 0.0f && s <= shadowEnd && sPrev >= 0.0f && sPrev <= shadowEnd &&
                                std::fabs(qq) >= pl.halfThickness && std::fabs(qPrev) >= pl.halfThickness && (qq > 0.0f) != (qPrev > 0.0f)) {
                                ++pc.crossings;
                                if (o.diag && crossPrinted < 5) {
                                    ++crossPrinted;
                                    std::printf("DIAG frame=%d crossing plate %c id %lld: s %.2f -> %.2f mm, q %.2f -> %.2f mm, now at x=%.1f y=%.1f z=%.1f mm\n",
                                                k, (char)('A' + q), id, 1000.0f * sPrev, 1000.0f * s, 1000.0f * qPrev, 1000.0f * qq, 1000.0f * x, 1000.0f * y, 1000.0f * z);
                                }
                            }
                        }
                    }
                    for (std::size_t q = 0; q < plates.size(); ++q) {
                        const auto& pl = plates[q];
                        idSide[((std::size_t)id * plates.size() + q) * 2] = (x - pl.foot.x) * pl.normal.x + (y - pl.foot.y) * pl.normal.y;
                        idSide[((std::size_t)id * plates.size() + q) * 2 + 1] = (x - pl.foot.x) * pl.dir.x + (y - pl.foot.y) * pl.dir.y;
                    }
                    idSeen[(std::size_t)id] = 1;
                    seenNow[(std::size_t)id] = 1;
                    p.age = kIdBase + (float)id;
                }
            }
        }
        if (o.track) {
            w3.hostParticlesEdited();   // the ids go back to the device
            // ids seen at the last frame and not at this one: the particle left (outlet) or was removed; free them
            const std::size_t m = std::min(idSeen.size(), seenNow.size());
            for (std::size_t id = 0; id < m; ++id)
                if (idSeen[id] && !seenNow[id]) { idSeen[id] = 0; freeIds.push_back((long long)id); }
        }
        if (o.diag && channel) {
            std::printf("DIAG frame=%d in_plate A=%lld(deepest %.2f cells, mean s %.1f mm) B=%lld(%.2f, %.1f) C=%lld(%.2f, %.1f) "
                        "solver_sees_outside=%lld fast(>%.3g m/s)=%lld near_plate=%lld near_wall=%lld fastest=%.3f m/s at x=%.1f y=%.1f z=%.1f mm, %.2f cells from a plate\n",
                        k, dIn[0], dDeep[0], dIn[0] ? 1000.0 * dS[0] / dIn[0] : 0.0, dIn[1], dDeep[1], dIn[1] ? 1000.0 * dS[1] / dIn[1] : 0.0,
                        dIn[2], dDeep[2], dIn[2] ? 1000.0 * dS[2] / dIn[2] : 0.0, dInSeenOutside, fastSpeed, dFast, dFastNearPlate, dFastNearWall, dFastMax,
                        1000.0f * dFastPos[0], 1000.0f * dFastPos[1], 1000.0f * dFastPos[2], dFastPlate);
            std::printf("DIAG frame=%d air_cells_max=%lld steps_with_air=%d/%d fastest_face=%.3f m/s residual_max=%.3g\n",
                        k, diagAirMax, (int)diagAirSteps, clock.stepsThisFrame, diagFastFace, diagResidual);
            if (flow) std::printf("DIAG frame=%d last_two_cells particles=%lld mean_u=%.5f max_x=%.4f mm (outlet at %.4f mm) left=%d\n",
                                  k, dOut, dOut ? dOutU / dOut : 0.0, 1000.0f * dOutMaxX, 1000.0f * tank.x, w3.stats().particlesLeftDomain);
            if (flow) {
                w3.syncHostAll();
                const int b0 = w3.effectiveBorderThickness();
                auto faceMean = [&](int i) {
                    double sum = 0.0; long long c = 0;
                    for (int kk = b0; kk < w3.nz - b0; ++kk)
                        for (int j = b0; j < w3.ny - b0; ++j) { sum += w3.u[(std::size_t)i + (std::size_t)(w3.nx + 1) * (j + (std::size_t)w3.ny * kk)]; ++c; }
                    return c ? sum / c : 0.0;
                };
                const int mid = b0 + (w3.nx - 2 * b0) / 2;
                std::printf("DIAG frame=%d grid u mean: inlet face %.5f, x=%.0f mm %.5f, face before outlet %.5f, outlet face %.5f, behind %.5f m/s; p last cell %.4g\n",
                            k, faceMean(b0), 1000.0 * (mid - b0) * w3.dx, faceMean(mid), faceMean(w3.nx - b0 - 1), faceMean(w3.nx - b0), faceMean(w3.nx - b0 + 1),
                            w3.pressure.empty() ? 0.0 : (double)w3.pressure[(std::size_t)(w3.nx - b0 - 1) + (std::size_t)w3.nx * (w3.ny / 2 + (std::size_t)w3.ny * (w3.nz / 2))]);
            }
            // particles per open cell by distance from the nearest box wall (layer 0 = the cells touching a wall)
            std::vector<int> cnt((std::size_t)w3.nx * w3.ny * w3.nz, 0);
            for (const MACWater3D::Particle& p : w3.particles) {
                if (p.age < 0.0f || p.phase == MACWater3D::kPhaseAir) continue;
                const int i = std::clamp((int)(p.x / w3.dx), 0, w3.nx - 1), j = std::clamp((int)(p.y / w3.dx), 0, w3.ny - 1),
                          kk = std::clamp((int)(p.z / w3.dx), 0, w3.nz - 1);
                ++cnt[(std::size_t)i + (std::size_t)w3.nx * (j + (std::size_t)w3.ny * kk)];
            }
            const std::vector<uint8_t>& sm = w3.deviceSolidMask();
            double lsum[4] = {0, 0, 0, 0}; long long lcells[4] = {0, 0, 0, 0}, lempty[4] = {0, 0, 0, 0}, wallEmpty[6] = {0, 0, 0, 0, 0, 0};
            long long lmin[4] = {1 << 30, 1 << 30, 1 << 30, 1 << 30};
            for (int kk = bt; kk < w3.nz - bt; ++kk)
                for (int j = bt; j < w3.ny - bt; ++j)
                    for (int i = bt; i < w3.nx - bt; ++i) {
                        const std::size_t c = (std::size_t)i + (std::size_t)w3.nx * (j + (std::size_t)w3.ny * kk);
                        if (c < sm.size() && sm[c]) continue;
                        const int dw[6] = {i - bt, w3.nx - 1 - bt - i, j - bt, w3.ny - 1 - bt - j, kk - bt, w3.nz - 1 - bt - kk};
                        int d = dw[0], which = 0;
                        for (int q = 1; q < 6; ++q) if (dw[q] < d) { d = dw[q]; which = q; }
                        const int L = std::min(d, 3);
                        lsum[L] += cnt[c]; ++lcells[L]; lmin[L] = std::min<long long>(lmin[L], cnt[c]);
                        if (cnt[c] == 0) { ++lempty[L]; if (L == 0) ++wallEmpty[which]; }
                    }
            std::printf("DIAG frame=%d per-cell particles by wall layer: L0 mean %.2f min %lld empty %lld | L1 %.2f %lld %lld | L2 %.2f %lld %lld | L3+ %.2f %lld %lld"
                        " | empty L0 by wall left %lld right %lld bottom %lld top %lld front %lld back %lld\n",
                        k, lcells[0] ? lsum[0] / lcells[0] : 0.0, lmin[0], lempty[0], lcells[1] ? lsum[1] / lcells[1] : 0.0, lmin[1], lempty[1],
                        lcells[2] ? lsum[2] / lcells[2] : 0.0, lmin[2], lempty[2], lcells[3] ? lsum[3] / lcells[3] : 0.0, lmin[3], lempty[3],
                        wallEmpty[0], wallEmpty[1], wallEmpty[2], wallEmpty[3], wallEmpty[4], wallEmpty[5]);
        }
        const long long n = (long long)(rec.size() / 8);
        if (nFirst < 0) { nFirst = nMin = nMax = n; if (channel) particlesFull = n; }
        nMin = std::min(nMin, n); nMax = std::max(nMax, n);
        ke = 0.5 * w3.particleMass() * sumSq;
        const double rms = n > 0 ? std::sqrt(sumSq / n) : 0.0;
        double holesShare = 0.0;
        if (o.ink) {
            for (int c = 0; c < 2; ++c) {
                inkInsideLast[c] = inkIn[c];
                inkResidualMax[c] = std::max(inkResidualMax[c], std::fabs(w3.inkEmitted[c] - inkIn[c] - w3.inkLeft[c]));
            }
            inkMixedMax = std::max(inkMixedMax, inkMixed);
            inkFracMax = std::max(inkFracMax, inkFrac);
            // particles holding ink against the ink put in minus the ink that left (equal when each holds 0 or 1)
            const double book = w3.inkEmitted[0] + w3.inkEmitted[1] - w3.inkLeft[0] - w3.inkLeft[1];
            inkCountGapMax = std::max(inkCountGapMax, (long long)std::llround(std::fabs((double)inked - book)));
            inkedLast = inked;
            if (n > 0 && inked > 0) { inkedShareSum += (double)inked / n; ++inkedShareFrames; }
            if (holesNow) {
                // holes: inside a streak (a cell holding ink with inked cells on both sides along one axis) the share
                // of the particles that hold no ink; a streak carried intact keeps it near 0, a rule that drops the
                // ink of moved particles raises it (the wake's stretching thins a streak below the particle spacing)
                const int X = w3.nx, Y = w3.ny, Z = w3.nz;
                auto inkAt = [&](int i, int j, int kk) { return i >= 0 && j >= 0 && kk >= 0 && i < X && j < Y && kk < Z &&
                                                          cellInk[(std::size_t)i + (std::size_t)X * (j + (std::size_t)Y * kk)] > 0; };
                // judged before the first plate (10 mm short of its upstream end), where the streaks are not yet
                // stretched by the plates' wake; the whole channel is reported too (holes_all_*)
                long long inkedCells = 0, inside = 0, plain = 0, insideAll = 0, plainAll = 0;
                for (int kk = 0; kk < Z; ++kk) for (int j = 0; j < Y; ++j) for (int i = 0; i < X; ++i) {
                    const std::size_t c = (std::size_t)i + (std::size_t)X * (j + (std::size_t)Y * kk);
                    if (cellInk[c] == 0) continue;
                    ++inkedCells;
                    if (!((inkAt(i - 1, j, kk) && inkAt(i + 1, j, kk)) || (inkAt(i, j - 1, kk) && inkAt(i, j + 1, kk)) || (inkAt(i, j, kk - 1) && inkAt(i, j, kk + 1)))) continue;
                    insideAll += cellAll[c]; plainAll += cellAll[c] - cellInk[c];
                    if ((double)(i + 0.5) * w3.dx - origin.x >= holesUpTo) continue;
                    inside += cellAll[c]; plain += cellAll[c] - cellInk[c];
                }
                holesShare = inside > 0 ? (double)plain / (double)inside : 0.0;
                const double holesAll = insideAll > 0 ? (double)plainAll / (double)insideAll : 0.0;
                holesAllLast = holesAll;
                if (t >= 2.0 - 1e-9) holesAllMax = std::max(holesAllMax, holesAll);
                holesLast = holesShare; streakCellsLast = inkedCells;
                if (t >= 2.0 - 1e-9) holesMax = std::max(holesMax, holesShare);
            }
            if (o.inkCheck) {
                if (streakNow) ++streakFrames;
                for (std::size_t q = 0; q < portsMM.size(); ++q) pulseRows[q].push_back(pulseNow[q]);
            }
        }
        if (!o.tg.empty()) {
            const double amp = tgPP > 0 ? tgUP / tgPP : 0.0;
            tgT.push_back(t); tgE.push_back(ke); tgAmp.push_back(amp);
            tgShape.push_back(sumSq > 0 ? amp * amp * tgPP / sumSq : 0.0);
        }
        if (!o.vortex.empty() && o.tg.empty()) { vxT.push_back(t); vxE.push_back(0.5 * w3.particleMass() * vortexE); }
        if (n > 0) { cx /= n; cy /= n; cz /= n; }
        if (k == 0 && clock.startLitres == 0.0) clock.startLitres = 1000.0 * n * w3.particleVolume();
        obstacleInsideMax = std::max(obstacleInsideMax, obstacleInsideNow);
        obstacleInsideLast = obstacleInsideNow;
        if (channel) {
            maxInPlates = std::max(maxInPlates, pc.inside);
            totalCrossings += pc.crossings;
            if (k > 0) { maxRmsChannel = std::max(maxRmsChannel, rms); maxSpeedChannel = std::max(maxSpeedChannel, (double)vmax); }
            fastMax = std::max(fastMax, dFast);
            fastTotal += dFast;
        }
        double deliveredL = 0.0, outL = 0.0, flowIn = 0.0, flowOut = 0.0;
        double backFrac = 0.0, backRate = 0.0;   // the outlet face: area shut (u <= 0), volume rate drawn back in (u < 0, m^3/s)
        if (flow) {
            w3.syncHostAll();
            const int b0 = w3.effectiveBorderThickness();
            const int io = w3.nx - b0;
            long long c = 0, neg = 0;
            for (int kk = b0; kk < w3.nz - b0; ++kk)
                for (int j = b0; j < w3.ny - b0; ++j) {
                    const float uf = w3.u[(std::size_t)io + (std::size_t)(w3.nx + 1) * (j + (std::size_t)w3.ny * kk)];
                    ++c;
                    if (uf <= 0.0f) ++neg;
                    if (uf < 0.0f) backRate -= (double)uf * w3.dx * w3.dx;
                }
            backFrac = c ? (double)neg / c : 0.0;
            if (t >= flowFrom - 1e-9) {
                backFracMax = std::max(backFracMax, backFrac); backFracSum += backFrac;
                backRateSum += backRate; ++backFrames; backRateMax = std::max(backRateMax, backRate);
            }
        }
        if (flow) {
            const MACWater3D::EmitterReport er = w3.emitterReport(0);
            const long long leftNow = (long long)w3.stats().particlesLeftDomain;
            if (leftBase < 0) leftBase = leftNow;
            deliveredL = 1000.0 * er.delivered;
            outL = 1000.0 * (double)(leftNow - leftBase) * w3.particleVolume();
            if (k > 0) { flowIn = (deliveredL - lastDeliveredL) / clock.frameInterval; flowOut = (outL - lastOutL) / clock.frameInterval; }
            lastDeliveredL = deliveredL; lastOutL = outL;
            if (t >= flowFrom - 1e-9) {
                if (!winStarted) { winStarted = true; win0T = t; win0In = deliveredL; win0Out = outL; winNMin = winNMax = n; }
                win1T = t; win1In = deliveredL; win1Out = outL;
                winNMin = std::min(winNMin, n); winNMax = std::max(winNMax, n);
            }
        }
        if (flow && !wake.empty()) {
            const int b0 = w3.effectiveBorderThickness();
            auto vAt = [&](double x, double y) {
                const int i0 = (int)std::floor((x + origin.x) / w3.dx - 0.5), j0 = (int)std::floor((y + origin.y) / w3.dx - 0.5);
                double sum = 0.0; long long c = 0;
                for (int kk = b0; kk < w3.nz - b0; ++kk)
                    for (int dj = 0; dj < 2; ++dj)
                        for (int di = 0; di < 2; ++di) {
                            const int I = std::clamp(i0 + di, b0, w3.nx - b0 - 1), J = std::clamp(j0 + dj, b0, w3.ny - b0 - 1);
                            const std::size_t iv = (std::size_t)I + (std::size_t)w3.nx * (J + (std::size_t)(w3.ny + 1) * kk);
                            sum += 0.5 * ((double)w3.v[iv] + w3.v[iv + (std::size_t)w3.nx]); ++c;
                        }
                return c ? sum / c : 0.0;
            };
            for (WakeProbe& wp : wake) { wp.t.push_back(t); wp.v1.push_back(vAt(wp.x, wp.y1)); wp.v2.push_back(vAt(wp.x, wp.y2)); }
        }
        if (meterOn) {   // plan step 13
            w3.syncHostAll();
            meter.frame(w3, origin, t, (double)w3.params.viscosity);
        }
        if (slotScene) {
            w3.syncHostAll();
            const slot::Geom& G = slotGeom;
            const double dxs = w3.dx, h = G.h, Um = o.slotSpeed;
            const int b0 = w3.effectiveBorderThickness();
            if (slotFaces.empty()) {
                for (int axis = 0; axis < 2; ++axis) {
                    const int sx = axis == 0 ? w3.nx + 1 : w3.nx, sy = axis == 1 ? w3.ny + 1 : w3.ny;
                    for (int kk = b0; kk < w3.nz - b0; ++kk)
                        for (int j = 0; j < sy; ++j)
                            for (int i = 0; i < sx; ++i) {
                                const double x = (i + (axis == 0 ? 0.0 : 0.5)) * dxs - origin.x, y = (j + (axis == 1 ? 0.0 : 0.5)) * dxs - origin.y;
                                const double nn = G.n(x, y), ss = G.s(x, y);
                                if (std::fabs(ss) > h || !(nn > 0.0 && nn < h)) continue;
                                slotFaces.push_back(slot::WindowFace{axis, (std::size_t)i + (std::size_t)sx * ((std::size_t)j + (std::size_t)sy * kk), nn, ss, axis == 0 ? G.tx : G.ty});
                            }
                }
                slotFaceSum.assign(slotFaces.size(), 0.0);
            }
            auto faceVal = [&](const slot::WindowFace& f) { return (double)(f.axis == 0 ? w3.u[f.id] : w3.v[f.id]); };
            const double tStart = o.slotStart ? t - (double)o.slotPre : t;   // the start-up's own time (from the switch)
            const double tau = slotNu * std::max(0.0, tStart) / (h * h);
            auto exactAt = [&](double nn, double tq) { return o.slotStart ? slotRef.at(nn / h, tq) : slot::poiseuille(nn, h); };   // / Um
            if (!o.slotStart && t >= (double)o.slotFrom - 1e-9) {
                for (std::size_t q = 0; q < slotFaces.size(); ++q) slotFaceSum[q] += faceVal(slotFaces[q]);
                ++slotFrames;
                // the pressure gradient along the axis: cells whose centre lies a cell or more inside the gap, least squares
                {
                    double sumS = 0, sumP = 0, sumSS = 0, sumSP = 0; long long c = 0;
                    for (int kk = b0; kk < w3.nz - b0; ++kk)
                        for (int j = b0; j < w3.ny - b0; ++j)
                            for (int i = b0; i < w3.nx - b0; ++i) {
                                const double x = (i + 0.5) * dxs - origin.x, y = (j + 0.5) * dxs - origin.y;
                                const double nn = G.n(x, y), ss = G.s(x, y);
                                if (std::fabs(ss) > h || nn < dxs || nn > h - dxs) continue;
                                const double pv = w3.pressure[(std::size_t)i + (std::size_t)w3.nx * ((std::size_t)j + (std::size_t)w3.ny * kk)];
                                sumS += ss; sumP += pv; sumSS += ss * ss; sumSP += ss * pv; ++c;
                            }
                    const double d = c * sumSS - sumS * sumS;
                    if (c > 2 && d > 0) { slotGradSum += (c * sumSP - sumS * sumP) / d; ++slotGradFrames; }
                }
            }
            if (o.slotStart && tStart > 1.0e-9) {
                // against the 1D start-up at water's (the set) viscosity, and the viscosity that fits best
                // the faces binned by the distance from the nearer plate (half cells; the component along the axis, faces
                // with |t_c| >= 0.45): a bin averages over a few hundred faces, so the particle noise of single faces
                // (about 1.6 mm/s) drops out; the rms over the bins against the 1D solution's mean over the same faces
                const int nbS = std::max(1, (int)std::ceil(0.5 * h / (0.5 * dxs)));
                std::vector<double> bmS((std::size_t)nbS, 0.0), bnS((std::size_t)nbS, 0.0);
                std::vector<int> faceBin(slotFaces.size(), -1);
                for (std::size_t q = 0; q < slotFaces.size(); ++q) {
                    const auto& f = slotFaces[q];
                    if (std::fabs(f.tc) < 0.45) continue;
                    const int b = std::min(nbS - 1, (int)(std::min(f.n, h - f.n) / (0.5 * dxs)));
                    faceBin[q] = b; bmS[(std::size_t)b] += faceVal(f) / f.tc; bnS[(std::size_t)b] += 1.0;
                }
                auto err2 = [&](double tq) {
                    std::vector<double> be((std::size_t)nbS, 0.0);
                    for (std::size_t q = 0; q < slotFaces.size(); ++q) if (faceBin[q] >= 0) be[(std::size_t)faceBin[q]] += Um * exactAt(slotFaces[q].n, tq);
                    double e2 = 0, w = 0;
                    for (int b = 0; b < nbS; ++b) if (bnS[(std::size_t)b] > 0) { const double d = (bmS[(std::size_t)b] - be[(std::size_t)b]) / bnS[(std::size_t)b]; e2 += bnS[(std::size_t)b] * d * d; w += bnS[(std::size_t)b]; }
                    return w > 0 ? e2 / w : 0.0;
                };
                const double rmsW = std::sqrt(err2(tau)) / Um;
                slotFrameBins.push_back(SlotFrameBins{tStart, bmS, bnS});
                if (slotFaceBin.empty()) slotFaceBin = faceBin;
                double lo = std::log(tau / 20.0), hi = std::log(tau * 50.0);
                for (int it = 0; it < 60; ++it) {   // golden-section search on log tau
                    const double a = hi - 0.618033988749895 * (hi - lo), b = lo + 0.618033988749895 * (hi - lo);
                    if (err2(std::exp(a)) < err2(std::exp(b))) hi = b; else lo = a;
                }
                const double tauFit = std::exp(0.5 * (lo + hi));
                const double nuEff = tauFit * h * h / tStart;
                slotNuFits.push_back(SlotNuFit{tStart, nuEff, std::sqrt(err2(tauFit)) / Um, rmsW});
                if (tStart >= o.slotWin[0] - 1e-3) { slotStartRmsMax = std::max(slotStartRmsMax, rmsW); slotStartRmsSum += rmsW; ++slotStartFrames; }
                // the first cell at the plates (faces nearer than a cell to a plate): measured over the 1D solution
                const int win = (tStart >= o.slotWin[0] - 1e-3 && tStart <= o.slotWin[1] + 1e-3) ? 0 : (tStart >= o.slotWin[2] - 1e-3 && tStart <= o.slotWin[3] + 1e-3) ? 1 : -1;
                double fm = 0, fr = 0;
                for (const auto& f : slotFaces) {
                    if (std::fabs(f.tc) < 0.45 || std::min(f.n, h - f.n) >= dxs) continue;
                    fm += faceVal(f) / f.tc; fr += Um * exactAt(f.n, tau);
                }
                if (win >= 0 && fr > 0) { slotFirst[win] += fm; slotFirstRef[win] += fr; }
                std::printf("SLOT_FRAME frame=%d t=%.4f t_start=%.4f rms_over_mean=%.5f first_cell_over_exact=%.4f nu_fit_over_set=%.3f rms_at_fit=%.5f\n",
                            k, t, tStart, rmsW, fr > 0 ? fm / fr : 0.0, nuEff / slotNu, std::sqrt(err2(tauFit)) / Um);
                if (o.diag) {   // the core's u and v faces apart (along the axis: u / tx, v / ty), then the binned profile
                    double su = 0, nu = 0, sv = 0, nv = 0, sun = 0, svn = 0;
                    for (const auto& f : slotFaces) {
                        if (std::min(f.n, h - f.n) < 0.3 * h) continue;
                        const double val = faceVal(f);
                        if (f.axis == 0) { su += val; nu += 1; } else { sv += val; nv += 1; }
                        (void)sun; (void)svn;
                    }
                    std::printf("SLOT_FRAME_CORE frame=%d u_mean=%.5f v_mean=%.5f along_from_u=%.5f along_from_v=%.5f across=%.5f\n", k, nu ? su / nu : 0.0, nv ? sv / nv : 0.0,
                                nu && std::fabs(G.tx) > 1e-6 ? su / nu / G.tx : 0.0, nv && std::fabs(G.ty) > 1e-6 ? sv / nv / G.ty : 0.0,
                                (nu ? su / nu : 0.0) * G.nx + (nv ? sv / nv : 0.0) * G.ny);
                }
                if (o.diag) {   // the binned profile against the 1D solution at the set viscosity
                    std::vector<double> be((std::size_t)nbS, 0.0);
                    for (std::size_t q = 0; q < slotFaces.size(); ++q) if (faceBin[q] >= 0) be[(std::size_t)faceBin[q]] += Um * exactAt(slotFaces[q].n, tau);
                    for (int b = 0; b < nbS; ++b) if (bnS[(std::size_t)b] > 0)
                        std::printf("SLOT_FRAME_BIN frame=%d d_cells=%.1f faces=%.0f measured_over_mean=%.4f exact_over_mean=%.4f\n", k, 0.5 * b,
                                    bnS[(std::size_t)b], bmS[(std::size_t)b] / bnS[(std::size_t)b] / Um, be[(std::size_t)b] / bnS[(std::size_t)b] / Um);
                }
            }
            // particles: inside a slab (deeper than 0.1 cell, exact SDF), and by the distance from the nearer plate
            long long inSolid = 0;
            const bool binNow = o.slotStart ? tStart >= (double)o.slotWin[0] - 1e-9 : t >= (double)o.slotFrom - 1e-9;
            for (const MACWater3D::Particle& p : w3.particles) {
                if (p.age < 0.0f || p.phase == MACWater3D::kPhaseAir) continue;
                const float x = p.x - origin.x, y = p.y - origin.y, z = p.z - origin.z;
                if (w3.solidDistance({x, y, z}) < -0.1f * w3.dx) ++inSolid;
                if (!binNow) continue;
                const double nn = G.n(x, y), ss = G.s(x, y);
                if (std::fabs(ss) > h || !(nn > 0.0 && nn < h)) continue;
                const double d = std::min(nn, h - nn) / dxs;
                for (int b = 0; b < kSlotBins; ++b)
                    if (d >= slotBinEdge[b] && d < slotBinEdge[b + 1]) {
                        slotPU[b] += (double)p.u * G.tx + (double)p.v * G.ty; slotPE[b] += Um * exactAt(nn, tau); slotPN[b] += 1; break;
                    }
            }
            slotInSolidMax = std::max(slotInSolidMax, inSolid);
            slotInSolidLast = inSolid;
        }
        const bool wantGrid = flow && ((o.profileCheck && t >= (double)o.profileFrom - 1e-9) || probeFile != nullptr);
        if (wantGrid) w3.syncHostAll();
        if (flow && o.profileCheck && t >= (double)o.profileFrom - 1e-9) {
            const int bt0 = w3.effectiveBorderThickness();
            const int nyIn = w3.ny - 2 * bt0, nzIn2 = w3.nz - 2 * bt0;
            for (int q = 0; q < 3; ++q) {
                if (profSum[q].empty()) profSum[q].assign((std::size_t)nyIn * nzIn2, 0.0);
                const double xg = stations[q] * tank.x + origin.x;
                const int f0 = (int)std::floor(xg / w3.dx);
                const double fr = xg / w3.dx - f0;
                double e2 = 0.0, a2 = 0.0, wm = 0.0, wa = 0.0;
                for (int kk = 0; kk < nzIn2; ++kk)
                    for (int j = 0; j < nyIn; ++j) {
                        const int J = j + bt0, K = kk + bt0;
                        const std::size_t i0 = (std::size_t)f0 + (std::size_t)(w3.nx + 1) * (J + (std::size_t)w3.ny * K);
                        const double um = (1.0 - fr) * w3.u[i0] + fr * w3.u[i0 + 1];
                        profSum[q][(std::size_t)j + (std::size_t)nyIn * kk] += um;
                        const double ua = analyticFace(J, K);
                        e2 += (um - ua) * (um - ua); a2 += 1.0;
                        if (j == 0 || j == nyIn - 1 || kk == 0 || kk == nzIn2 - 1) { wm += um; wa += ua; }
                    }
                // per frame (also with --quiet): the rms error and the first face row at the walls against the analytic one
                std::printf("PROFILE_FRAME frame=%d t=%.4f x_mm=%.0f rms_error_over_mean=%.5f wall_row_over_analytic=%.4f\n", k, t,
                            1000.0 * stations[q] * tank.x, std::sqrt(e2 / std::max(1.0, a2)) / std::max(1e-12, inletMean), wa > 0 ? wm / wa : 0.0);
            }
            ++profFrames;
        }
        if (probeFile != nullptr) {
            const int bt0 = w3.effectiveBorderThickness();
            const int pnx = w3.nx - 2 * bt0, pny = w3.ny - 2 * bt0, pnz = w3.nz - 2 * bt0;
            std::vector<float> pu((std::size_t)pnx * pny, 0.0f), pv((std::size_t)pnx * pny, 0.0f);
            for (int j = 0; j < pny; ++j)
                for (int i = 0; i < pnx; ++i) {
                    double su = 0.0, sv = 0.0;
                    for (int kk = 0; kk < pnz; ++kk) {
                        const int I = i + bt0, J = j + bt0, K = kk + bt0;
                        const std::size_t iu = (std::size_t)I + (std::size_t)(w3.nx + 1) * (J + (std::size_t)w3.ny * K);
                        const std::size_t iv = (std::size_t)I + (std::size_t)w3.nx * (J + (std::size_t)(w3.ny + 1) * K);
                        su += 0.5 * ((double)w3.u[iu] + w3.u[iu + 1]);
                        sv += 0.5 * ((double)w3.v[iv] + w3.v[iv + (std::size_t)w3.nx]);
                    }
                    pu[(std::size_t)i + (std::size_t)pnx * j] = (float)(su / pnz);
                    pv[(std::size_t)i + (std::size_t)pnx * j] = (float)(sv / pnz);
                }
            std::fwrite(&t, 8, 1, probeFile);
            std::fwrite(pu.data(), 4, pu.size(), probeFile);
            std::fwrite(pv.data(), 4, pv.size(), probeFile);
            std::fflush(probeFile);
        }

        // ---- plan step 12 (smooth-flow benchmarks): the duct's pressure gradient, the pressure at rest, the slot's
        // centreline and flux along its length, dt x the pressure gradient along the no-slip walls
        {
            const bool now12 = t >= (double)o.checkFrom - 1e-9;
            const bool entNow = slotScene && o.slotEntrance && t >= (double)o.slotFrom - 1e-9;
            const bool fluxNow = o.slotFlux && ((slotScene && t >= (double)o.slotFrom - 1e-9) || (flow && !slotScene && t >= (double)o.checkFrom - 1e-9));
            const bool dpNow = now12 && flow && o.dpCheck;
            const bool restNow = now12 && channel && !flow && o.restCheck && gIntended != 0.0;
            const bool splitNow = now12 && o.splitCheck;
            if (entNow || fluxNow || dpNow || restNow || splitNow) w3.syncHostAll();
            const int b12 = w3.effectiveBorderThickness();
            auto cellId = [&](int i, int j, int kk) { return (std::size_t)i + (std::size_t)w3.nx * ((std::size_t)j + (std::size_t)w3.ny * kk); };
            auto uId = [&](int i, int j, int kk) { return (std::size_t)i + (std::size_t)(w3.nx + 1) * ((std::size_t)j + (std::size_t)w3.ny * kk); };
            auto tankPt = [&](double gx, double gy, double gz) { return Vec3{(float)(gx - origin.x), (float)(gy - origin.y), (float)(gz - origin.z)}; };
            if (entNow) {
                const slot::Geom& G = slotGeom;
                if (entC.empty()) { entC.assign((std::size_t)w3.nx + 1, 0.0); entW.assign((std::size_t)w3.nx + 1, 0.0); entF.assign((std::size_t)w3.nx + 1, 0.0); }
                const auto& foE = w3.faceOpenU();
                // u faces sit at cell-centre heights: the centre line's row (or the two rows around it, interpolated)
                const double jf = (G.my + origin.y) / w3.dx - 0.5;
                const int j0 = (int)std::floor(jf + 1e-6);
                const double fj = std::max(0.0, jf - j0);
                // the first face rows inside the gap at both plates (n = dx / 2 at 0 deg with the plates on cell faces)
                const int jw0 = (int)std::lround((G.my - 0.5 * G.h + origin.y) / w3.dx);
                const int jw1 = (int)std::lround((G.my + 0.5 * G.h + origin.y) / w3.dx) - 1;
                for (int i = 0; i <= w3.nx; ++i) {
                    double sc = 0.0, sw = 0.0; int n = 0;
                    for (int kk = b12; kk < w3.nz - b12; ++kk) {
                        const double a = w3.u[uId(i, j0, kk)], b = fj > 1e-3 ? (double)w3.u[uId(i, j0 + 1, kk)] : a;
                        sc += (1.0 - fj) * a + fj * b;
                        sw += 0.5 * ((double)w3.u[uId(i, jw0, kk)] + w3.u[uId(i, jw1, kk)]);
                        ++n;
                    }
                    entC[(std::size_t)i] += n ? sc / n : 0.0;
                    entW[(std::size_t)i] += n ? sw / n : 0.0;
                    // the flow through the whole vertical plane (open fraction x u, as the pressure solve counts it): the
                    // section's own mean speed, so the centre line can be judged against the flow that actually passes
                    // (the density projection moves the flow along the slot by a few per cent)
                    double f = 0.0;
                    if (i >= b12 && i <= w3.nx - b12)
                        for (int kk = b12; kk < w3.nz - b12; ++kk)
                            for (int j = b12; j < w3.ny - b12; ++j) {
                                const std::size_t id = uId(i, j, kk);
                                f += (foE.size() > id ? (foE[id] <= 1.0e-3f ? 0.0 : (double)foE[id]) : 1.0) * w3.u[id];
                            }
                    entF[(std::size_t)i] += f * (double)w3.dx * w3.dx;
                    // the far region's profile (the steady flow the solver settles to from a flat inlet)
                    const double xr = i * w3.dx - origin.x - G.x0;
                    if (xr >= 0.75 * G.len && xr <= 0.9 * G.len) {
                        if (entProf.empty()) { entProf.assign((std::size_t)w3.ny, 0.0); entProfN.assign((std::size_t)w3.ny, 0.0); }
                        for (int j = b12; j < w3.ny - b12; ++j)
                            for (int kk = b12; kk < w3.nz - b12; ++kk) { entProf[(std::size_t)j] += w3.u[uId(i, j, kk)]; entProfN[(std::size_t)j] += 1.0; }
                    }
                }
                ++entFrames;
            }
            if (fluxNow) {   // every u face of the vertical plane x its open fraction (as the pressure solve's divergence counts it)
                if (fluxSum.empty()) fluxSum.assign((std::size_t)w3.nx + 1, 0.0);
                const auto& fo = w3.faceOpenU();
                for (int i = b12; i <= w3.nx - b12; ++i) {
                    double f = 0.0;
                    for (int kk = b12; kk < w3.nz - b12; ++kk)
                        for (int j = b12; j < w3.ny - b12; ++j) {
                            const std::size_t id = uId(i, j, kk);
                            const double wgt = fo.size() > id ? (fo[id] <= 1.0e-3f ? 0.0 : (double)fo[id]) : 1.0;
                            f += wgt * w3.u[id];
                        }
                    fluxSum[(std::size_t)i] += f * (double)w3.dx * w3.dx;
                }
                if (densSum.empty()) densSum.assign((std::size_t)w3.nx, 0.0);
                for (const MACWater3D::Particle& p : w3.particles) {
                    if (p.age < 0.0f || p.phase == MACWater3D::kPhaseAir) continue;
                    densSum[(std::size_t)std::clamp((int)(p.x / w3.dx), 0, w3.nx - 1)] += 1.0;
                }
                ++fluxFrames;
            }
            if (dpNow) {   // G = -dp/dx: the cross-sections' mean pressure over 20-80 % of the length, least squares
                double sx = 0, sp = 0, sxx = 0, sxp = 0; long long c = 0;
                for (int i = b12; i < w3.nx - b12; ++i) {
                    const double x = (i + 0.5) * w3.dx - origin.x;
                    if (x < 0.2 * tank.x || x > 0.8 * tank.x) continue;
                    double pm = 0.0; long long m = 0;
                    for (int kk = b12; kk < w3.nz - b12; ++kk)
                        for (int j = b12; j < w3.ny - b12; ++j) { pm += w3.pressure[cellId(i, j, kk)]; ++m; }
                    pm /= (double)std::max(1LL, m);
                    sx += x; sp += pm; sxx += x * x; sxp += x * pm; ++c;
                }
                const double d = (double)c * sxx - sx * sx;
                if (c > 2 && d > 0.0) dpG.push_back(-((double)c * sxp - sx * sp) / d);
            }
            if (restNow) {   // p against y over the cells more than a cell from any solid: slope over g, rms of the rest over g H
                std::vector<std::pair<double, double>> yp;
                yp.reserve((std::size_t)w3.nx * w3.ny * w3.nz);
                for (int kk = b12; kk < w3.nz - b12; ++kk)
                    for (int j = b12; j < w3.ny - b12; ++j)
                        for (int i = b12; i < w3.nx - b12; ++i) {
                            if (!plates.empty() && w3.solidDistance(tankPt((i + 0.5) * w3.dx, (j + 0.5) * w3.dx, (kk + 0.5) * w3.dx)) < w3.dx) continue;
                            yp.emplace_back((j + 0.5) * w3.dx - origin.y, (double)w3.pressure[cellId(i, j, kk)]);
                        }
                double sy = 0, sp = 0, syy = 0, syp = 0; const double c = (double)yp.size();
                for (const auto& q : yp) { sy += q.first; sp += q.second; syy += q.first * q.first; syp += q.first * q.second; }
                const double d = c * syy - sy * sy;
                if (c > 2 && d > 0.0) {
                    const double slope = (c * syp - sy * sp) / d, icpt = (sp - slope * sy) / c;
                    double r2 = 0.0;
                    for (const auto& q : yp) { const double r = q.second - (icpt + slope * q.first); r2 += r * r; }
                    restSlope.push_back(slope / gIntended);
                    restRes.push_back(std::sqrt(r2 / c) / (std::fabs(gIntended) * tank.y));
                }
            }
            if (splitNow) {   // |dp_tangential| x the step cap at the cells next to no-slip walls: the slip the splitting leaves
                // Params::pressureReflection: the grid applies 1 / (1 + r) of the push after the viscosity solve
                const double dtc = cfg.dtMax * (double)w3.projectionDt() / std::max(1.0e-12, (double)w3.dt);
                const std::vector<float>& openF = w3.cellOpenFractions();
                const bool haveOpen = openF.size() == (std::size_t)w3.nx * w3.ny * w3.nz;
                auto isOpen = [&](int i, int j, int kk) {
                    if (i < b12 || j < b12 || kk < b12 || i >= w3.nx - b12 || j >= w3.ny - b12 || kk >= w3.nz - b12) return false;
                    return !haveOpen || openF[cellId(i, j, kk)] >= 0.99f;
                };
                auto d1 = [&](int i, int j, int kk, int ax) {   // dp along axis ax at the cell centre (central, else one-sided)
                    const int di = ax == 0, dj = ax == 1, dk = ax == 2;
                    const bool lo = isOpen(i - di, j - dj, kk - dk), hi = isOpen(i + di, j + dj, kk + dk);
                    const double pc = w3.pressure[cellId(i, j, kk)];
                    if (lo && hi) return ((double)w3.pressure[cellId(i + di, j + dj, kk + dk)] - w3.pressure[cellId(i - di, j - dj, kk - dk)]) / (2.0 * w3.dx);
                    if (hi) return ((double)w3.pressure[cellId(i + di, j + dj, kk + dk)] - pc) / w3.dx;
                    if (lo) return (pc - (double)w3.pressure[cellId(i - di, j - dj, kk - dk)]) / w3.dx;
                    return 0.0;
                };
                const bool boxNoSlip = !w3.params.freeSlipWalls;
                if (splitCellOf.empty()) splitCellOf.assign((std::size_t)w3.nx * w3.ny * w3.nz * 4, 0);
                auto addMean = [&](std::size_t c, int kind, double tx, double ty, double tz) {   // the entry of (cell, kind), made at first use
                    std::size_t& e = splitCellOf[c * 4 + (std::size_t)kind];
                    if (e == 0) { splitCells.push_back(SplitCell{c, kind, 0.0, 0.0, 0.0}); e = splitCells.size(); }
                    splitCells[e - 1].sx += tx; splitCells[e - 1].sy += ty; splitCells[e - 1].sz += tz;
                };
                for (int kk = b12; kk < w3.nz - b12; ++kk)
                    for (int j = b12; j < w3.ny - b12; ++j)
                        for (int i = b12; i < w3.nx - b12; ++i) {
                            if (!isOpen(i, j, kk)) continue;
                            const double gx = d1(i, j, kk, 0), gy = d1(i, j, kk, 1), gz = d1(i, j, kk, 2);
                            const double cx = (i + 0.5) * w3.dx, cy = (j + 0.5) * w3.dx, cz = (kk + 0.5) * w3.dx;
                            const float dS = w3.solidDistance(tankPt(cx, cy, cz));
                            if (dS > 0.0f && dS <= 1.5f * w3.dx) {   // next to an SDF solid: the tangential part of the gradient
                                const double e = 0.25 * w3.dx;
                                double nx_ = w3.solidDistance(tankPt(cx + e, cy, cz)) - w3.solidDistance(tankPt(cx - e, cy, cz));
                                double ny_ = w3.solidDistance(tankPt(cx, cy + e, cz)) - w3.solidDistance(tankPt(cx, cy - e, cz));
                                double nz_ = w3.solidDistance(tankPt(cx, cy, cz + e)) - w3.solidDistance(tankPt(cx, cy, cz - e));
                                const double nl = std::sqrt(nx_ * nx_ + ny_ * ny_ + nz_ * nz_);
                                if (nl > 0.0) {
                                    nx_ /= nl; ny_ /= nl; nz_ /= nl;
                                    const double gn = gx * nx_ + gy * ny_ + gz * nz_;
                                    const double tx = gx - gn * nx_, ty = gy - gn * ny_, tz = gz - gn * nz_;
                                    splitPlates.push_back((float)(dtc * std::sqrt(tx * tx + ty * ty + tz * tz)));
                                    addMean(cellId(i, j, kk), 0, tx, ty, tz);
                                }
                            }
                            if (boxNoSlip) {   // the box walls' first interior layer (x walls only without an inlet / outlet)
                                if (j == b12 || j == w3.ny - b12 - 1) { splitBox.push_back((float)(dtc * std::sqrt(gx * gx + gz * gz))); addMean(cellId(i, j, kk), 1, gx, 0.0, gz); }
                                if (kk == b12 || kk == w3.nz - b12 - 1) { splitBox.push_back((float)(dtc * std::sqrt(gx * gx + gy * gy))); addMean(cellId(i, j, kk), 2, gx, gy, 0.0); }
                                if (!flow && (i == b12 || i == w3.nx - b12 - 1)) { splitBox.push_back((float)(dtc * std::sqrt(gy * gy + gz * gz))); addMean(cellId(i, j, kk), 3, 0.0, gy, gz); }
                            }
                        }
                ++splitFrames;
            }
        }

        // state file (--state-format full: the raw v2 file; compact: 14 bytes per particle; both)
        if (o.state && k % o.stateEvery == 0 && o.stateFormat != "full") {
            const auto c0 = std::chrono::steady_clock::now();
            truth::CompactHeader ch;
            ch.frame = k; ch.nx = w3.nx; ch.ny = w3.ny; ch.nz = w3.nz; ch.thin = (uint32_t)o.stateThin;
            ch.time = t; ch.frameTime = clock.frameTime(k); ch.frameInterval = clock.frameInterval;
            ch.particleVolume = w3.particleVolume(); ch.cellSize = w3.dx;
            ch.tank[0] = tank.x; ch.tank[1] = tank.y; ch.tank[2] = tank.z;
            ch.origin[0] = origin.x; ch.origin[1] = origin.y; ch.origin[2] = origin.z;
            for (int a = 0; a < 3; ++a) ch.step[a] = ch.tank[a] / 65535.0f;
            std::vector<truth::CompactRecord> cr;
            cr.reserve(rec.size() / 8 / (std::size_t)o.stateThin + 1);
            long long clamped = 0;
            for (std::size_t q = 0, idx = 0; q + 8 <= rec.size(); q += 8, ++idx) {
                if (idx % (std::size_t)o.stateThin != 0) continue;
                truth::CompactRecord r;
                for (int a = 0; a < 3; ++a) { r.q[a] = truth::quantise(rec[q + a], ch.step[a], clamped); r.v[a] = truth::toHalf(rec[q + 3 + a]); }
                r.ink[0] = truth::inkByte(rec[q + 6]); r.ink[1] = truth::inkByte(rec[q + 7]);
                cr.push_back(r);
            }
            ch.count = (uint64_t)cr.size();
            char name[64];
            std::snprintf(name, sizeof(name), "compact_%06d.w3c", k);
            const fs::path path = out / "state" / name;
            FILE* f = std::fopen(path.string().c_str(), "wb");
            bool ok = f && std::fwrite(&ch, sizeof(ch), 1, f) == 1 && (cr.empty() || std::fwrite(cr.data(), sizeof(truth::CompactRecord), cr.size(), f) == cr.size());
            if (f) ok = (std::fclose(f) == 0) && ok;
            if (!ok) { std::fprintf(stderr, "cannot write %s\n", path.string().c_str()); std::exit(1); }
            tr.compactMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count();
            ++tr.compactFiles; tr.compactBytes += (long long)fs::file_size(path, ec); tr.compactClamped += clamped; tr.compactCount = (long long)cr.size();
            if (o.truthVerify) {   // read back: the records equal, and the error against the full particles
                truth::CompactHeader rh; std::vector<truth::CompactRecord> back;
                FILE* g = std::fopen(path.string().c_str(), "rb");
                bool rok = g && std::fread(&rh, sizeof(rh), 1, g) == 1 && std::memcmp(rh.magic, "W3DCMPCT", 8) == 0 && rh.count == ch.count;
                if (rok) { back.resize((std::size_t)rh.count); rok = back.empty() || std::fread(back.data(), sizeof(truth::CompactRecord), back.size(), g) == back.size(); }
                if (g) std::fclose(g);
                rok = rok && std::memcmp(back.data(), cr.data(), cr.size() * sizeof(truth::CompactRecord)) == 0;
                if (!rok) ++tr.compactFailed;
                for (std::size_t q = 0, idx = 0, m = 0; rok && q + 8 <= rec.size(); q += 8, ++idx) {
                    if (idx % (std::size_t)o.stateThin != 0) continue;
                    const truth::CompactRecord& r = back[m++];
                    double sp = 0.0;
                    for (int a = 0; a < 3; ++a) {
                        tr.compactPosErrMax = std::max(tr.compactPosErrMax, std::fabs((double)r.q[a] * rh.step[a] - rec[q + a]));
                        const double dv = std::fabs((double)truth::fromHalf(r.v[a]) - rec[q + 3 + a]);
                        tr.compactVelErrAbsMax = std::max(tr.compactVelErrAbsMax, dv);
                        sp += (double)rec[q + 3 + a] * rec[q + 3 + a];
                        if (std::fabs(rec[q + 3 + a]) > 1.0e-4f) tr.compactVelErrRelMax = std::max(tr.compactVelErrRelMax, dv / std::fabs(rec[q + 3 + a]));
                    }
                    for (int a = 0; a < 2; ++a) tr.compactInkErrMax = std::max(tr.compactInkErrMax, std::fabs(r.ink[a] / 255.0 - rec[q + 6 + a]));
                    (void)sp;
                }
            }
        }
        if (o.state && k % o.stateEvery == 0 && o.stateFormat != "compact") {
            const auto s0 = std::chrono::steady_clock::now();
            StateHeader h;
            h.count = (uint64_t)n; h.frame = k; h.nx = w3.nx; h.ny = w3.ny; h.nz = w3.nz;
            h.flags = w3.params.twoPhase ? 1u : 0u;
            h.time = t; h.frameTime = clock.frameTime(k); h.frameInterval = clock.frameInterval;
            h.particleVolume = w3.particleVolume(); h.cellSize = w3.dx;
            h.tank[0] = tank.x; h.tank[1] = tank.y; h.tank[2] = tank.z;
            h.origin[0] = origin.x; h.origin[1] = origin.y; h.origin[2] = origin.z;
            char name[64];
            std::snprintf(name, sizeof(name), "state_%06d.w3d", k);
            const fs::path path = out / "state" / name;
            if (!writeState(path, h, rec)) { std::fprintf(stderr, "cannot write %s\n", path.string().c_str()); std::exit(1); }
            ++stateFiles;
            stateBytes += (long long)fs::file_size(path, ec);
            tr.fullStateMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s0).count();
            if (o.verifyState) {
                // Read back and compare with the particles themselves (not with the writer's buffer).
                StateHeader r; std::vector<float> back; std::string why;
                bool ok = readState(path, r, back, why);
                ok = ok && r.count == (uint64_t)n && r.frame == k && r.nx == w3.nx && r.ny == w3.ny && r.nz == w3.nz && r.time == t &&
                     r.frameTime == clock.frameTime(k) && r.cellSize == w3.dx && r.tank[0] == tank.x && r.tank[1] == tank.y &&
                     r.tank[2] == tank.z && r.particleVolume == w3.particleVolume();
                std::size_t q = 0;
                for (const MACWater3D::Particle& p : w3.particles) {
                    if (!ok) break;
                    if (p.age < 0.0f || p.phase == MACWater3D::kPhaseAir) continue;
                    const float want[8] = {p.x - origin.x, p.y - origin.y, p.z - origin.z, p.u, p.v, p.w, p.ink0, p.ink1};
                    if (q + 8 > back.size() || std::memcmp(want, &back[q], sizeof(want)) != 0) ok = false;
                    q += 8;
                }
                ok = ok && q == back.size();
                if (!ok) { ++stateFailed; if (!o.quiet) std::printf("state_check frame=%d FAIL %s\n", k, why.c_str()); }
            }
        }

        // ground truth (plan step 15): the grid fields of the frame and its record
        if (tr.on) {
            long long tb = 0;
            // not at the start (frame 0 before the first step): the solver has no projected field and no pressure yet
            // (its grid is zero), which would be a wrong label for a start that flows or sits under gravity
            const bool gridNow = (tr.faces || tr.centres || tr.pressure || tr.ink || tr.dye || tr.dyeTracers || tr.flags) && k % o.truthEvery == 0 && clock.stepsTotal > 0;
            if (gridNow) {
                const auto s0 = std::chrono::steady_clock::now();
                w3.syncHostAll();
                tr.ms["sync"] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s0).count();
                tb = writeTruthFrame(k);
            }
            if (tr.params) {
                double delM3 = 0.0;
                if (w3.emitterCount() > 0) delM3 = w3.emitterReport(0).delivered;
                appendFrameRecord(k, t, n, delM3, flow ? 0.001 * outL : 0.0, vmax, rms, tb, gridNow);
            }
        }

        // picture: side view through the depth
        if (o.pictures) {
            if (k == 0) buildSolidColumns();
            // A channel full of water: the top panel shows the spin (vorticity about z, averaged through the depth,
            // from the grid; blue clockwise, red anticlockwise, full colour at +-omegaMax) instead of the depth
            // fraction, which is 1 everywhere.
            const bool spinPanel = channel && o.fillMM <= 0.0f;
            std::vector<float> spin;
            const float omegaMax = 2.0f * speedMax / (5.0f * w3.dx);   // 1/s: the panel's speed range over 5 cells
            if (spinPanel) {
                w3.syncHostAll();
                spin.assign((std::size_t)w3.nx * w3.ny, 0.0f);
                for (int j = bt; j < w3.ny - bt; ++j)
                    for (int i = bt; i < w3.nx - bt; ++i) {
                        double sum = 0.0;
                        for (int kk = bt; kk < w3.nz - bt; ++kk) {
                            // at the cell centre: dv/dx - du/dy from the four neighbouring faces' averages
                            auto U = [&](int fi, int fj) { return 0.5 * ((double)w3.u[(std::size_t)fi + (std::size_t)(w3.nx + 1) * (fj + (std::size_t)w3.ny * kk)] +
                                                                      w3.u[(std::size_t)fi + 1 + (std::size_t)(w3.nx + 1) * (fj + (std::size_t)w3.ny * kk)]); };
                            auto V = [&](int fi, int fj) { return 0.5 * ((double)w3.v[(std::size_t)fi + (std::size_t)w3.nx * (fj + (std::size_t)(w3.ny + 1) * kk)] +
                                                                      w3.v[(std::size_t)fi + (std::size_t)w3.nx * (fj + 1 + (std::size_t)(w3.ny + 1) * kk)]); };
                            sum += (V(i + 1, j) - V(i - 1, j) - U(i, j + 1) + U(i, j - 1)) / (2.0 * w3.dx);
                        }
                        spin[(std::size_t)i + (std::size_t)w3.nx * j] = (float)(sum / std::max(1, w3.nz - 2 * bt));
                    }
            }
            const int inkPanel = o.ink ? 2 : -1;
            const int dyePanel = o.dye ? (o.ink ? 3 : 2) : -1;
            const int depthPanel = (o.dye && o.dyeDepthPanel) ? dyePanel + 1 : -1;   // --dye-depth-panel 1 (2026-11-29)
            const int panels = 2 + (o.ink ? 1 : 0) + (o.dye ? 1 : 0) + (depthPanel >= 0 ? 1 : 0);
            const int W = w3.nx * scale, H = w3.ny * scale * panels + scale * (panels - 1);
            img.assign((std::size_t)W * H * 3, 255);
            auto put = [&](int px, int py, int r, int g, int b) {
                unsigned char* d = &img[((std::size_t)py * W + px) * 3]; d[0] = (unsigned char)r; d[1] = (unsigned char)g; d[2] = (unsigned char)b;
            };
            for (int panel = 0; panel < panels; ++panel)
                for (int j = 0; j < w3.ny; ++j)
                    for (int i = 0; i < w3.nx; ++i) {
                        int r = 255, g = 255, b = 255;
                        const std::size_t c = (std::size_t)i + (std::size_t)w3.nx * j;
                        const bool wall = i < bt || i >= w3.nx - bt || j < bt || (!w3.params.openTop && j >= w3.ny - bt);
                        if (wall) { r = g = b = 60; }
                        else {
                            if (panel == 0 && spinPanel) {
                                const float q = std::clamp(spin[c] / omegaMax, -1.0f, 1.0f);
                                if (q >= 0.0f) { r = 255; g = (int)(255 - 215 * q); b = (int)(255 - 225 * q); }
                                else { r = (int)(255 + 225 * q); g = (int)(255 + 175 * q); b = 255; }
                            } else if (panel == dyePanel || panel == depthPanel) {   // drawn below, per pixel (the dye grid is finer)
                            } else if (panel == inkPanel) {   // ink through the depth: full colour where it fills one port's depth
                                const float nn = std::max(1.0f, colN[c]);
                                const float a0 = std::clamp(colI0[c] / nn / portDepthFrac, 0.0f, 1.0f), a1 = std::clamp(colI1[c] / nn / portDepthFrac, 0.0f, 1.0f);
                                r = (int)std::clamp(255.0f - a0 * (255 - 235) - a1 * (255 - 30), 0.0f, 255.0f);
                                g = (int)std::clamp(255.0f - a0 * (255 - 120) - a1 * (255 - 90), 0.0f, 255.0f);
                                b = (int)std::clamp(255.0f - a0 * (255 - 20) - a1 * (255 - 220), 0.0f, 255.0f);
                            } else if (panel == 0) {
                                const float f = std::min(1.0f, colN[c] / (float)(ppc * nzIn));
                                const float s = std::sqrt(f);
                                r = (int)(255 - s * 235); g = (int)(255 - s * 175); b = (int)(255 - s * 55);
                            } else if (colN[c] > 0.0f) {
                                const float v = std::clamp(colV[c] / colN[c] / speedMax, 0.0f, 1.0f);
                                const float stops[4][3] = {{20, 30, 90}, {0, 170, 200}, {250, 220, 60}, {220, 40, 30}};
                                const float u = v * 3.0f; const int a = std::min(2, (int)u); const float fr = u - a;
                                r = (int)(stops[a][0] + fr * (stops[a + 1][0] - stops[a][0]));
                                g = (int)(stops[a][1] + fr * (stops[a + 1][1] - stops[a][1]));
                                b = (int)(stops[a][2] + fr * (stops[a + 1][2] - stops[a][2]));
                            }
                            const float sf = solidCol[c];
                            if (sf > 0.0f) { const float m = std::min(1.0f, sf); r = (int)(r * (1 - m) + 150 * m); g = (int)(g * (1 - m) + 150 * m); b = (int)(b * (1 - m) + 150 * m); }
                        }
                        const int y0 = panel * (w3.ny * scale + scale) + (w3.ny - 1 - j) * scale;
                        for (int dy = 0; dy < scale; ++dy) for (int dx = 0; dx < scale; ++dx) put(i * scale + dx, y0 + dy, r, g, b);
                    }
            if (dyePanel >= 0) {
                // the dye in a slab at mid depth (or the whole depth): colour 0 red, 1 green, 2 white, blue without dye,
                // solids grey, walls dark; one pixel per dye cell or finer (the picture's scale is at least the factor)
                const float zc = origin.z + 0.5f * tank.z, half = 0.0005f * o.dyeSlabMM;
                std::vector<float> slab;
                // the whole depth: the grid's own z range (2026-11-29; +-1e30 overflowed the slab's int bounds, the
                // panel came out plain grey)
                w3.dyeSlabImage(o.dyeSlabMM > 0.0f ? zc - half : 0.0f, o.dyeSlabMM > 0.0f ? zc + half : (float)w3.nz * w3.dx, slab);
                const int fxD = w3.dyeNx(), fyD = w3.dyeNy();
                const int rows = w3.ny * scale;
                for (int py = 0; py < rows; ++py)
                    for (int px = 0; px < W; ++px) {
                        const int jj = (rows - 1 - py) * fyD / rows, ii = px * fxD / W;
                        const int ci = px / scale, cj = (rows - 1 - py) / scale;
                        int r = 24, g = 70, b = 134;   // water without dye: blue (2026-11-28; it was white, on which white dye cannot be seen)
                        const bool wall = ci < bt || ci >= w3.nx - bt || cj < bt || (!w3.params.openTop && cj >= w3.ny - bt);
                        if (wall) { r = g = b = 60; }
                        else if ((std::size_t)4 * ((std::size_t)ii + (std::size_t)fxD * jj) + 3 < slab.size()) {
                            const float* s = &slab[(std::size_t)4 * ((std::size_t)ii + (std::size_t)fxD * jj)];
                            if (s[3] < 0.5f) { r = g = b = 150; }
                            else {   // red, green, white (Water3DSetup::dyeColour) mixed by their shares, over the blue by min(1, sum)
                                float a[3], sum = 0.0f, rgb[3] = {0.0f, 0.0f, 0.0f};
                                for (int ch = 0; ch < 3; ++ch) { a[ch] = std::clamp(s[ch], 0.0f, 1.0f); sum += a[ch]; }
                                if (sum > 1.0e-4f) {
                                    for (int ch = 0; ch < 3; ++ch) {
                                        const Water3DSetup::DyeColour& col = Water3DSetup::dyeColour(ch);
                                        rgb[0] += a[ch] / sum * (float)col.r; rgb[1] += a[ch] / sum * (float)col.g; rgb[2] += a[ch] / sum * (float)col.b;
                                    }
                                    const float cover = std::min(1.0f, sum);
                                    r = (int)std::clamp((1.0f - cover) * 24.0f + cover * rgb[0], 0.0f, 255.0f);
                                    g = (int)std::clamp((1.0f - cover) * 70.0f + cover * rgb[1], 0.0f, 255.0f);
                                    b = (int)std::clamp((1.0f - cover) * 134.0f + cover * rgb[2], 0.0f, 255.0f);
                                }
                            }
                        }
                        put(px, dyePanel * (w3.ny * scale + scale) + py, r, g, b);
                    }
            }
            if (depthPanel >= 0) {
                // 2026-11-29 (--dye-depth-panel 1): the dye seen through the whole depth, as a camera sees an absorbing
                // dye in front of a white back-light: per pixel and per primary (red, green, blue light) the
                // transmission exp(-S x sum over the colours of k x the colour's integral through the water's depth),
                // k the Houdini bridge's absorption per metre of fully dyed water (red dye 40 / 420 / 380, green
                // 430 / 60 / 330; white, not in the bridge, a grey 100), S = --dye-absorb-scale.  Plates grey, walls
                // dark.  Display only: no glass, no refraction, no blur; the dye's values are not changed.
                static const float kAbs[3][3] = {{40.0f, 420.0f, 380.0f}, {430.0f, 60.0f, 330.0f}, {100.0f, 100.0f, 100.0f}};
                std::vector<float> col;
                w3.dyeSlabImage(0.0f, (float)w3.nz * w3.dx, col);
                const int fxD = w3.dyeNx(), fyD = w3.dyeNy(), fzD = std::max(1, w3.dyeNz());
                const float hD = (float)w3.nz * w3.dx / (float)fzD;
                const int rows = w3.ny * scale;
                for (int py = 0; py < rows; ++py)
                    for (int px = 0; px < W; ++px) {
                        const int jj = (rows - 1 - py) * fyD / rows, ii = px * fxD / W;
                        const int ci = px / scale, cj = (rows - 1 - py) / scale;
                        int r = 255, g = 255, b = 255;   // the back-light
                        const bool wall = ci < bt || ci >= w3.nx - bt || cj < bt || (!w3.params.openTop && cj >= w3.ny - bt);
                        if (wall) { r = g = b = 60; }
                        else if ((std::size_t)4 * ((std::size_t)ii + (std::size_t)fxD * jj) + 3 < col.size()) {
                            const float* s = &col[(std::size_t)4 * ((std::size_t)ii + (std::size_t)fxD * jj)];
                            if (s[3] <= 0.0f) { r = g = b = 150; }   // no water in the column
                            else {
                                const float depthM = s[3] * (float)fzD * hD;   // the water's depth in this column (m): open dye cells x h
                                float tau[3] = {0.0f, 0.0f, 0.0f};
                                for (int ch = 0; ch < 3; ++ch) {
                                    const float integral = std::max(0.0f, s[ch]) * depthM;   // concentration x metres
                                    for (int c = 0; c < 3; ++c) tau[c] += o.dyeAbsorbScale * kAbs[ch][c] * integral;
                                }
                                r = (int)std::clamp(255.0f * std::exp(-tau[0]), 0.0f, 255.0f);
                                g = (int)std::clamp(255.0f * std::exp(-tau[1]), 0.0f, 255.0f);
                                b = (int)std::clamp(255.0f * std::exp(-tau[2]), 0.0f, 255.0f);
                                const float sf = solidCol[(std::size_t)ci + (std::size_t)w3.nx * cj];   // plates grey, as in the other panels
                                if (sf > 0.0f) { const float m = std::min(1.0f, sf); r = (int)(r * (1 - m) + 150 * m); g = (int)(g * (1 - m) + 150 * m); b = (int)(b * (1 - m) + 150 * m); }
                            }
                        }
                        put(px, depthPanel * (w3.ny * scale + scale) + py, r, g, b);
                    }
            }
            char name[64];
            std::snprintf(name, sizeof(name), "frame_%06d.png", k);
            const fs::path path = out / "pictures" / name;
            if (!writePng(path, W, H, img)) { std::fprintf(stderr, "cannot write %s\n", path.string().c_str()); std::exit(1); }
            ++pictureFiles;
            pictureBytes += (long long)fs::file_size(path, ec);
        }

        // frames.txt
        const MACWater3D::Stats& st = w3.stats();
        std::string line = Water3DSetup::frameRecordLine(w3, clock, k);
        line.pop_back();
        char extra[640];
        std::snprintf(extra, sizeof(extra), " %.3e %d %d %d %d %d %lld %.6f %.6f %.5f %.7f %.7f %.7f %.6e %.4f %.4f %d %.3g",
                      err, clock.setByThisFrame[0], clock.setByThisFrame[1], clock.setByThisFrame[2], clock.setByThisFrame[3],
                      clock.setByThisFrame[4], n, 1000.0 * n * w3.particleVolume(), rms, vmax, cx, cy, cz, ke,
                      st.meanDensityError, st.maxDensityError, st.pressureIters, st.pressureResidual);
        frames << line << extra;
        if (channel) frames << " " << pc.inside << " " << pc.crossings << " " << dFast;
        if (flow) {
            char fl[200];
            std::snprintf(fl, sizeof(fl), " %.6f %.6f %.5f %.5f %.6f", deliveredL, outL, flowIn, flowOut, 1000.0 * n * w3.particleVolume());
            frames << fl;
        }
        if (o.ink) {
            char il[240];
            std::snprintf(il, sizeof(il), " %.0f %.0f %.0f %.0f %.0f %.0f %lld %.5f", w3.inkEmitted[0], w3.inkEmitted[1], inkIn[0], inkIn[1],
                          w3.inkLeft[0], w3.inkLeft[1], inkMixed, holesShare);
            frames << il;
        }
        if (o.dye) {
            double inside[3]; float lo[3], hi[3], sumHi = 0.0f;
            w3.dyeTotals(inside, lo, hi, &sumHi);
            for (int ch = 0; ch < 3; ++ch) dyeInsideLast[ch] = inside[ch];
            float loUsed = lo[0], hiUsed = hi[0];   // over the colours in use
            for (int ch = 1; ch < o.dyeColours; ++ch) { loUsed = std::min(loUsed, lo[ch]); hiUsed = std::max(hiUsed, hi[ch]); }
            if (clock.stepsTotal > 0) {
                dyeMinSeen = std::min(dyeMinSeen, loUsed);
                dyeMaxSeen = std::max(dyeMaxSeen, hiUsed);
                dyeSumMaxSeen = std::max(dyeSumMaxSeen, sumHi);
            }
            char dl[480];
            std::snprintf(dl, sizeof(dl), " %.7f %.7f %.7f %.7f %.7f %.7f %.7f %.7f %.7f %.6f %.6f %.3f", 1000.0 * w3.dyeEmitted[0], 1000.0 * w3.dyeEmitted[1], 1000.0 * w3.dyeEmitted[2],
                          1000.0 * inside[0], 1000.0 * inside[1], 1000.0 * inside[2], 1000.0 * w3.dyeLeft[0], 1000.0 * w3.dyeLeft[1], 1000.0 * w3.dyeLeft[2],
                          loUsed, hiUsed, (double)w3.dyeLastStepMs);
            frames << dl;
        }
        if (o.dye && o.dyeKind == "lines" && k > 0) {
            const double r = std::fmod(t + 1e-6, 5.0);
            if (r < 2e-6) dyeLinesReport(t, k + 1 == clock.totalFrames);
        }
        if (!o.tg.empty()) { char tl[80]; std::snprintf(tl, sizeof(tl), " %.6e %.5f", tgAmp.back(), tgShape.back()); frames << tl; }
        if (!o.vortex.empty() && o.tg.empty()) { char vl[40]; std::snprintf(vl, sizeof(vl), " %.6e", vxE.back()); frames << vl; }
        frames << "\n";
        frames.flush();
        if (!o.quiet && (k % std::max(1, (int)std::llround(o.fps)) == 0 || k + 1 == clock.totalFrames)) {
            const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
            std::printf("frame %d t=%.4f n=%lld rms=%.5f max=%.4f liquid=%.6f L%s wall=%.1f s\n", k, t, n, rms, vmax,
                        1000.0 * n * w3.particleVolume(),
                        channel ? (" in_plates=" + std::to_string(pc.inside) + " crossings=" + std::to_string(pc.crossings)).c_str() : "", wall);
            std::fflush(stdout);
        }
        if (o.brk == "frame_emitter" && w3.emitterCount() > 0) {   // deliberate error: the nozzle rebuilt at every frame
            w3.clearEmitters();
            Water3DSetup::syncEmitter(w3, cfg, false);
        }
    };

    {   // job.txt (start)
        std::ofstream job(out / "job.txt", std::ios::trunc);
        job << "Vizior Water3DRun\nMode: the workspace as set up, command-line run (no window)\nWorkspace: Water 3D\n"
            << "Scene: " << o.scene << "\nFrames: " << clock.totalFrames << "\nFrames per second: " << o.fps << "\n"
            << "Backend requested: " << o.backend << "\n";
        for (const auto& kv : opts) job << "Start option: " << kv.first << "=" << kv.second << "\n";
        if (channel) {
            job << "Plate friction (plan step 11): " << (plateFriction ? "on (no-slip at the plates' surface)" : "off (as before step 11)") << "\n";
            job << "Channel plates: " << plates.size() << " (" << (o.fillMM > 0 ? "filled to " + std::to_string(o.fillMM) + " mm" : std::string("full"))
                << ", push " << o.pushSpeed << " m/s)\n";
        }
        if (o.ink) {
            job << "Ink ports: " << portsMM.size() << ", moved particles: " << o.inkMoved << "\n";
            for (const PortMM& pm : portsMM)
                job << "Ink port: y " << pm.y << " mm, z " << pm.z << " mm, " << pm.w << " x " << pm.h << " mm, colour " << pm.colour
                    << ", from " << pm.start << " s" << (pm.off > 0 ? ", on " + std::to_string(pm.on) + " s off " + std::to_string(pm.off) + " s" : std::string(", continuous")) << "\n";
        }
        if (box) job << "Box: closed, full, gravity 0, " << (w3.params.freeSlipWalls ? "free slip" : "no slip") << (w3.params.viscositySlipWalls ? " (viscosity too)" : " (viscosity no-slip)") << (o.tg.empty() ? "" : ", Taylor-Green " + o.tg) << "\n";
        if (!o.brk.empty()) job << "DELIBERATE ERROR: " << o.brk << "\n";
        job << Water3DSetup::manifestSetUpLines(w3, cfg, clock);
        job << "State files: " << (o.state ? "state/state_NNNNNN.w3d every " + std::to_string(o.stateEvery) + " frame(s), raw format v2 (see tools/water3d_run.cpp)" : std::string("off")) << "\n";
        job << "Pictures: " << (o.pictures ? "pictures/frame_NNNNNN.png, side view through the depth, speed panel 0.." + std::to_string(speedMax) + " m/s" : std::string("off")) << "\n";
        std::ofstream units(out / "units.txt", std::ios::trunc);
        units << Water3DSetup::unitsRecordText(w3, cfg, clock, caller);
    }

    {   // What the run will write, before it writes anything (an estimate; the free space is not checked).
        long long n0 = channel ? particlesFull : (long long)w3.particles.size();
        double growth = 0.0;   // particles a nozzle adds over the run (none for the channel: in = out)
        if (!flow && w3.emitterCount() > 0) growth = MACWater3D::emitterFlowRate(w3.emitterSpec(0)) * o.seconds / w3.particleVolume();
        const double nMean = (double)n0 + 0.5 * growth;
        const long long stateOut = o.state ? (clock.totalFrames + o.stateEvery - 1) / o.stateEvery : 0;
        const double stateBytes = (double)stateOut * (128.0 + 32.0 * nMean);
        const double pictureBytes = o.pictures ? clock.totalFrames * 20.0e3 : 0.0;   // 3-20 KB each, measured
        std::printf("OUTPUT estimate: %lld state files of about %.1f MB = %.2f GB, %d pictures up to %.1f MB, total %.2f GB in %s%s\n",
                    stateOut, (128.0 + 32.0 * nMean) / 1.0e6, stateBytes / 1.0e9, o.pictures ? clock.totalFrames : 0, pictureBytes / 1.0e6,
                    (stateBytes + pictureBytes) / 1.0e9, out.string().c_str(),
                    (stateBytes > 4.0e9 ? " (large: --state-every N or --state 0)" : ""));
        std::fflush(stdout);
    }
    // --diag: open cells the solver does not count as liquid (zero-pressure cells) after each step of the frame
    long long openCells = 0;
    if (o.diag) {
        const std::vector<uint8_t>& sm = w3.deviceSolidMask();
        for (int k = 0; k < w3.nz; ++k)
            for (int j = 0; j < w3.ny; ++j)
                for (int i = 0; i < w3.nx; ++i) {
                    const std::size_t c = (std::size_t)i + (std::size_t)w3.nx * (j + (std::size_t)w3.ny * k);
                    const bool border = i < bt || i >= w3.nx - bt || j < bt || j >= w3.ny - bt || k < bt || k >= w3.nz - bt;
                    if (!border && (c >= sm.size() || !sm[c])) ++openCells;
                }
    }
    // the slot's start-up (plan step 11): without viscosity and with free-slip plates until --slot-pre, then both on
    bool slotSwitched = !(slotScene && o.slotStart);
    if (!slotSwitched) {
        MACWater3D::Params p = w3.params;
        p.viscosity = 0.0f;
        w3.setParams(p);
        w3.solidTest.frictionFreeMirror = true;
    }
    // ---- ground truth (plan step 15): --rerun sets every solver setting from the file (then checks the geometry
    // against it); the static files and run.json are written before frame 0
    if (!o.rerunFrom.empty()) {
        const J* pj = rerunJson.get("params");
        if (!pj || pj->t != J::T::Obj) { std::fprintf(stderr, "--rerun %s: no params\n", o.rerunFrom.c_str()); return 2; }
        MACWater3D::Params p = w3.params;
        std::string changed;
        int missing = 0;
        const int diff = truth::paramsFromJson(*pj, p, changed, missing);
        if (diff > 0) w3.setParams(p);   // only when a value differs: an unchanged solver is left untouched
        const J now = buildRunJson(false);
        std::string bad;
        for (const char* key : {"grid", "solids", "emitters", "inlet", "ink"}) {
            const J* a = rerunJson.get(key);
            const J* b = now.get(key);
            std::string sa, sb;
            if (a) truth::dump(sa, *a);
            if (b) truth::dump(sb, *b);
            if (sa != sb) bad += std::string(bad.empty() ? "" : ",") + key;
        }
        std::printf("RERUN from=%s params_differing=%d params_missing=%d changed=%s geometry=%s\n", o.rerunFrom.c_str(), diff, missing,
                    changed.empty() ? "-" : changed.c_str(), bad.empty() ? "same" : bad.c_str());
        if (!bad.empty()) { std::fprintf(stderr, "--rerun: the set-up differs from the file in %s\n", bad.c_str()); return 3; }
    }
    if (tr.on) {
        if (tr.faces || tr.centres) w3.keepProjectedField = true;   // a copy per step, the step itself unchanged
        tr.paramsStart = truth::paramsJson(w3.params);
        writeStatic();
        if (tr.params) { tr.start = buildRunJson(false); writeRunJson(tr.start); }
    }
    // 2026-12-02 (plan step 55): a card run stops when the card fails (the solver would go on with the CPU solver,
    // hours per frame on a large grid) or when a frame needs more than --max-frame-steps steps (a collapsed time step)
    const bool cudaAtStart = w3.isCudaEnabled();
    bool runStopped = false;
    std::string stopReason;   // why a run stopped early (run.json "stopped"; 2026-12-03, bug scan P2-R1)
    while (clock.nextFrame < clock.totalFrames) {
        if (!slotSwitched && w3.simulatedTime() >= (double)o.slotPre - 1.0e-9) {
            MACWater3D::Params p = w3.params;
            p.viscosity = (float)slotNu * (o.brk == "visc_half" ? 0.5f : 1.0f);
            w3.setParams(p);
            w3.solidTest.frictionFreeMirror = (o.brk == "friction_free_mirror");
            slotSwitched = true;
        }
        bool stepped;
        if (o.brk == "frame_late") {   // deliberate error: the frame is taken at the first step that ends past its time
            stepped = false;
            if (w3.simulatedTime() < clock.frameTime(clock.nextFrame) - 1.0e-6 * clock.frameInterval) {
                MACWater3D::StepLimit binding;
                const float dt = Water3DSetup::ruleStep(w3, cfg, binding);
                Water3DSetup::step(w3, cfg, dt);
                ++clock.stepsTotal; ++clock.stepsThisFrame; ++clock.setBy[(int)binding > 3 ? 1 : (int)binding];
                clock.dtMinSeen = clock.stepsThisFrame == 1 ? dt : std::min(clock.dtMinSeen, dt);
                clock.dtMaxSeen = clock.stepsThisFrame == 1 ? dt : std::max(clock.dtMaxSeen, dt);
                stepped = true;
            }
        } else {
            stepped = clock.stepTowardsFrame(w3, cfg);
        }
        if (stepped && (w3.fault() != MACWater3D::Fault::None || (cudaAtStart && !w3.isCudaEnabled()))) {
            // MACWater3D::fault (2026-12-03): non-finite values, a failed card, the card out of memory
            stopReason = (w3.fault() != MACWater3D::Fault::None) ? std::string(MACWater3D::faultName(w3.fault())) + ": " + w3.faultMessage() : "the card failed";
            std::printf("RUN_ERROR %s at t=%.6f s (frame %d, step %lld); the run stops\n", stopReason.c_str(), w3.simulatedTime(), clock.nextFrame, clock.stepsTotal);
            runStopped = true;
            break;
        }
        if (stepped && o.maxFrameSteps > 0 && clock.stepsThisFrame > o.maxFrameSteps) {
            std::printf("RUN_STALL frame %d needs more than %d steps (t=%.6f s, smallest step %.3g s, max speed %.4g m/s); the run stops\n",
                        clock.nextFrame, o.maxFrameSteps, w3.simulatedTime(), (double)clock.dtMinSeen, (double)w3.stats().maxSpeed);
            stopReason = "stalled: a frame needed more steps than --max-frame-steps";
            runStopped = true;
            break;
        }
        if (stepped) {
            if (o.dye) { dyeMsSum += w3.dyeLastStepMs; dyeMsMax = std::max(dyeMsMax, (double)w3.dyeLastStepMs); ++dyeMsSteps; }
            if (o.diag) {
                const SimStageTimings& tm = w3.stats().timings;
                diagStepMs += tm.totalMs; diagProjMs += tm.projectMs; diagViscMs += tm.diffuseVelocityMs; diagP2GMs += tm.particleToGridMs;
                diagG2PMs += tm.gridToParticlesMs + tm.advectParticlesMs; diagReseedMs += tm.reseedMs; diagSteps += 1;
                const long long air = openCells - (long long)w3.stats().liquidCells;
                diagAirMax = std::max(diagAirMax, air);
                if (air > 0) ++diagAirSteps;
                diagFastFace = std::max(diagFastFace, w3.stats().maxSpeed);
                diagResidual = std::max(diagResidual, w3.stats().pressureResidual);
            }
            continue;
        }
        takeFrame(clock.nextFrame);
        diagAirMax = 0; diagAirSteps = 0; diagFastFace = 0.0f; diagResidual = 0.0f;
        clock.frameTaken();
    }
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
    const double simT = w3.simulatedTime();
    if (o.diag && diagSteps > 0)
        std::printf("DIAG timing per step (solver's own): total %.2f ms, pressure %.2f, viscosity %.2f, p2g %.2f, g2p+advect %.2f, reseed %.2f; wall per step %.2f ms\n",
                    diagStepMs / diagSteps, diagProjMs / diagSteps, diagViscMs / diagSteps, diagP2GMs / diagSteps, diagG2PMs / diagSteps,
                    diagReseedMs / diagSteps, 1000.0 * wall / diagSteps);
    const MACWater3D::Stats& st = w3.stats();
    const bool wantCuda = (o.backend != "cpu");
    {
        std::ofstream units(out / "units.txt", std::ios::trunc);
        units << Water3DSetup::unitsRecordText(w3, cfg, clock, caller);
        std::ofstream job(out / "job.txt", std::ios::app);
        job << Water3DSetup::manifestEndLines(w3, clock);
        job << "Backend: " << st.backendName << "\n";
        job << "Largest frame time error (s): " << maxTimeError << "\n";
        job << "Wall time (s): " << wall << ", simulated seconds per wall second: " << (wall > 0 ? simT / wall : 0.0) << "\n";
        job << "State bytes per frame: " << (stateFiles > 0 ? stateBytes / stateFiles : 0) << ", picture bytes per frame: "
            << (pictureFiles > 0 ? pictureBytes / pictureFiles : 0) << "\n";
    }
    if (tr.on) {   // plan step 15: the final run.json, the sizes and timings, the checks
        long long perFrame = 0, staticBytes = 0;
        for (const auto& fb : tr.frameFileBytes) perFrame += fb.second;
        for (const auto& sf : tr.staticFiles) staticBytes += sf.second;
        if (tr.params) {
            // 2026-12-03 (bug scan P2-R1): a run that stopped early is not "complete" (before: true, with the planned frame count)
            J r = buildRunJson(!runStopped);
            if (runStopped) r.set("stopped", J::str(stopReason));
            J files = J::obj();
            J sa = J::arr();
            for (const auto& sf : tr.staticFiles) { J e = J::obj(); e.set("path", J::str(sf.first)).set("bytes", J::integer(sf.second)); sa.push(e); }
            files.set("static", sa);
            J pf = J::obj();
            pf.set("pattern", J::str("frames/{frame:06d}/{name}.npy (every truth_every-th frame, not frame 0: the start has no projected field)"));
            J pa = J::arr();
            for (const auto& fb : tr.frameFileBytes) { J e = J::obj(); e.set("name", J::str(fb.first)).set("bytes", J::integer(fb.second)); pa.push(e); }
            pf.set("files", pa).set("bytes_per_frame", J::integer(perFrame)).set("frames_written", J::integer(tr.framesWritten)).set("every", J::integer(o.truthEvery));
            pf.set("note", J::str("every frame folder holds these files with exactly these sizes (the grid does not change)"));
            files.set("per_frame", pf);
            J sj = J::obj();
            sj.set("full_files", J::integer(stateFiles)).set("full_bytes", J::integer(stateBytes)).set("full_every", J::integer(o.stateEvery));
            sj.set("full_pattern", J::str("../state/state_{frame:06d}.w3d"));
            sj.set("compact_files", J::integer(tr.compactFiles)).set("compact_bytes", J::integer(tr.compactBytes)).set("compact_thin", J::integer(o.stateThin));
            sj.set("compact_pattern", J::str("../state/compact_{frame:06d}.w3c"));
            files.set("state", sj);
            J fj = J::obj();
            fj.set("path", J::str("frames.jsonl")).set("bytes", J::integer(tr.jsonlBytes)).set("lines", J::integer(tr.jsonlLines));
            files.set("frames_record", fj);
            files.set("total_bytes_without_run_json", J::integer(staticBytes + perFrame * tr.framesWritten + stateBytes + tr.compactBytes + tr.jsonlBytes));
            r.set("files", files);
            J rr = J::obj();
            rr.set("wall_s", J::num(wall, 6)).set("sim_s", J::num(simT)).set("frames", J::integer(clock.nextFrame)).set("steps", J::integer(clock.stepsTotal));
            rr.set("max_time_error_s", J::num(maxTimeError, 6)).set("particles_first", J::integer(nFirst)).set("particles_min", J::integer(nMin)).set("particles_max", J::integer(nMax));
            rr.set("delivered_m3", J::num(w3.emitterCount() > 0 ? w3.emitterReport(0).delivered : 0.0));
            r.set("run", rr);
            const J pe = truth::paramsJson(w3.params);
            std::string a, b;
            truth::dump(a, pe); truth::dump(b, tr.paramsStart);
            if (a != b) r.set("params_end", pe);   // a setting the run changed on its way (the slot's start-up)
            r.set("units_record", J::str(Water3DSetup::unitsRecordText(w3, cfg, clock, caller)));
            writeRunJson(r);
        }
        const double fw = std::max<long long>(1, tr.framesWritten);
        auto msOf = [&](const char* part) { auto it = tr.ms.find(part); return it == tr.ms.end() ? 0.0 : it->second / fw; };
        std::string sizes;
        for (const auto& fb : tr.frameFileBytes) sizes += std::string(sizes.empty() ? "" : ",") + fb.first + ":" + std::to_string(fb.second);
        std::printf("TRUTH frames_projected=%lld frames_written=%lld bytes_per_frame=%lld static_bytes=%lld sizes=%s verify_arrays=%lld verify_failed=%lld "
                    "ms_per_frame_sync=%.2f faces=%.2f centres=%.2f pressure=%.2f ink=%.2f flags=%.2f verify=%.2f checks=%.2f "
                    "state_full_ms_per_file=%.2f state_compact_ms_per_file=%.2f wall_per_frame_s=%.4f jsonl_bytes=%lld\n",
                    tr.projectedFrames, tr.framesWritten, perFrame, staticBytes, sizes.empty() ? "-" : sizes.c_str(), tr.verifyArrays, tr.verifyFailed,
                    msOf("sync"), msOf("faces"), msOf("centres"), msOf("pressure"), msOf("ink"), msOf("flags"), msOf("verify"), msOf("checks"),
                    stateFiles > 0 ? tr.fullStateMs / stateFiles : 0.0, tr.compactFiles > 0 ? tr.compactMs / tr.compactFiles : 0.0,
                    clock.nextFrame > 0 ? wall / clock.nextFrame : 0.0, tr.jsonlBytes);
        if (o.truthCheck) {
            auto meanOf = [](const std::vector<double>& v) { double m = 0.0; for (double x : v) m += x; return v.empty() ? 0.0 : m / v.size(); };
            double gExact = 0.0;
            if (flow) {   // the exact laminar gradient of the rectangular duct (as DUCT_DP: White eq. 3-48)
                const double a = 0.5 * std::min(tank.y, tank.z), b = 0.5 * std::max(tank.y, tank.z), pi = 3.14159265358979323846;
                double sum = 0.0;
                for (int i = 1; i < 400; i += 2) sum += std::tanh(i * pi * b / (2.0 * a)) / std::pow((double)i, 5.0);
                gExact = 3.0 * nuIntended * inletMean / (a * a * (1.0 - 192.0 * a / (std::pow(pi, 5.0) * b) * sum));
            }
            std::printf("TRUTH_CHECK frames=%lld div_max_1_s=%.4e div_rel_max=%.4e solver_post_div_max_1_s=%.4e tol_1_s=%.4e flux_frames=%lld flux_err_max=%.4e "
                        "flux_ratio_min=%.7f flux_ratio_max=%.7f inlet_face_err_max=%.4e cc_compared=%lld cc_mismatch=%lld ink_total_rel_max=%.3e "
                        "ink_centroid_max_mm=%.4f ink_samples=%lld ink_total_last=%.1f rest_frames=%zu rest_slope_mean=%.7f rest_slope_min=%.7f rest_slope_max=%.7f "
                        "rest_resid_max=%.3e duct_frames=%zu duct_G_over_exact=%.5f time_err_max_s=%.3e\n",
                        tr.checkFrames, tr.divMax, tr.divRelMax, tr.solverPostDivMax, tr.tol, tr.fluxFrames, tr.fluxErrMax,
                        tr.fluxFrames ? tr.fluxMinRatio : 0.0, tr.fluxFrames ? tr.fluxMaxRatio : 0.0, tr.fluxInletErrMax, tr.ccCompared, tr.ccMismatch,
                        tr.inkTotalRelMax, tr.inkCentroidMaxMM, tr.inkCentroidSamples, tr.inkTotalLast, tr.restSlope.size(), meanOf(tr.restSlope),
                        tr.restSlope.empty() ? 0.0 : *std::min_element(tr.restSlope.begin(), tr.restSlope.end()),
                        tr.restSlope.empty() ? 0.0 : *std::max_element(tr.restSlope.begin(), tr.restSlope.end()),
                        tr.restRes.empty() ? 0.0 : *std::max_element(tr.restRes.begin(), tr.restRes.end()), tr.ductG.size(),
                        gExact > 0.0 ? meanOf(tr.ductG) / gExact : 0.0, tr.timeErrMax);
        }
    }
    if (tr.compactFiles > 0)
        std::printf("COMPACT files=%lld bytes_per_file=%lld particles_per_file=%lld thin=%d failed=%lld clamped=%lld pos_err_max_m=%.3e vel_err_abs_max_m_s=%.3e "
                    "vel_err_rel_max=%.3e ink_err_max=%.3e ms_per_file=%.2f full_ms_per_file=%.2f\n",
                    tr.compactFiles, tr.compactBytes / tr.compactFiles, tr.compactCount, o.stateThin, tr.compactFailed, tr.compactClamped,
                    tr.compactPosErrMax, tr.compactVelErrAbsMax, tr.compactVelErrRelMax, tr.compactInkErrMax, tr.compactMs / tr.compactFiles,
                    stateFiles > 0 ? tr.fullStateMs / stateFiles : 0.0);
    std::printf("RUN scene=%s backend=\"%s\" frames=%d sim_s=%.6f steps=%lld wall_s=%.2f sim_per_wall=%.4f max_time_error_s=%.3e "
                "particles_first=%lld particles_min=%lld particles_max=%lld state_files=%lld state_bytes_per_frame=%lld state_failed=%lld "
                "picture_bytes_per_frame=%lld set_by=%d,%d,%d,%d,%d delivered_L=%.6f requested_L=%.6f\n",
                o.scene.c_str(), st.backendName, clock.nextFrame, simT, clock.stepsTotal, wall, wall > 0 ? simT / wall : 0.0, maxTimeError,
                nFirst, nMin, nMax, stateFiles, stateFiles > 0 ? stateBytes / stateFiles : 0LL, stateFailed,
                pictureFiles > 0 ? pictureBytes / pictureFiles : 0LL, clock.setBy[0], clock.setBy[1], clock.setBy[2], clock.setBy[3], clock.setBy[4],
                w3.emitterCount() > 0 ? 1000.0 * w3.emitterReport(0).delivered : 0.0, w3.emitterCount() > 0 ? 1000.0 * w3.emitterReport(0).requested : 0.0);
    if (w3.params.subgridModel != 0) {   // 2026-11-29: the subgrid model over the whole run (cells where it is on, every step)
        const double nuW = std::max(1.0e-12, (double)w3.params.viscosity);
        const double cells = (double)std::max(1, (w3.nx - 2) * (w3.ny - 2) * (w3.nz - 2));
        const float cm = w3.params.subgridConstant > 0.0f ? w3.params.subgridConstant : (w3.params.subgridModel == 2 ? 1.5f : 0.5f);
        std::printf("SUBGRID model=%s c=%.3f steps=%lld nu_mean_over_water=%.4f nu_max_over_water=%.3f on_share=%.4f clamped_cells=%lld max_cfl=%.3f\n",
                    w3.params.subgridModel == 1 ? "wale" : (w3.params.subgridModel == 2 ? "sigma" : "unknown"), cm, w3.subgridSteps,
                    w3.subgridCells > 0 ? w3.subgridNuSum / (double)w3.subgridCells / nuW : 0.0, w3.subgridNuMax / nuW,
                    w3.subgridSteps > 0 ? (double)w3.subgridCells / ((double)w3.subgridSteps * cells) : 0.0, w3.subgridClamped, w3.params.subgridMaxCfl);
    }
    if (channel)
        std::printf("CHANNEL max_rms_m_s=%.6f max_speed_m_s=%.6f max_in_plates=%lld crossings=%lld duplicate_ids=%lld tracked=%d particles_first=%lld particles_last_min_max=%lld,%lld"
                    " fast_speed_m_s=%.4f fast_max_per_frame=%lld fast_total=%lld ref_speed_m_s=%.5f max_over_ref=%.3f\n",
                    maxRmsChannel, maxSpeedChannel, maxInPlates, totalCrossings, duplicateIds, o.track ? 1 : 0, nFirst, nMin, nMax,
                    fastSpeed, fastMax, fastTotal, refSpeed, refSpeed > 0 ? maxSpeedChannel / refSpeed : 0.0);
    if (probeFile) std::fclose(probeFile);
    if (!o.obstacle.empty())
        std::printf("OBSTACLE shape=%s radius_mm=%.1f x_mm=%.1f friction=%d in_solid_max=%lld in_solid_last=%lld\n", o.obstacle.c_str(),
                    1000.0 * kObstacleRadius, 1000.0 * obstacleCentre.x, plateFriction ? 1 : 0, obstacleInsideMax, obstacleInsideLast);
    if (flow) {
        const MACWater3D::EmitterReport er = w3.emitterReport(0);
        const double Q = 0.001 * o.inletLps;   // the set rate (L/s -> m^3/s), not the spec (--break inlet_rate)
        const double T = (double)inletSpec.rampTime;
        double analyticRamp = 0.0;   // Q x the ramp's integral to simT: Q (t - T/2) once the ramp is over
        {
            const double x = simT;
            analyticRamp = (T > 0.0) ? (x >= T ? 0.5 * T + (x - T) : 0.5 * x - T / (2.0 * 3.14159265358979323846) * std::sin(3.14159265358979323846 * x / T)) : x;
            analyticRamp *= 1000.0 * Q;
        }
        const double winIn = win1In - win0In, winOut = win1Out - win0Out;
        std::printf("FLOW set_Lps=%.6f profile=%s ramp_s=%.3f wall_friction=%d status=%s requested_L=%.9f delivered_L=%.9f analytic_L=%.9f delivered_over_analytic=%.9f"
                    " carry_particles=%.3f grid_inflow_over_set=%.6f face_flux_over_set=%.6f out_L=%.6f window_s=%.3f,%.3f in_window_L=%.6f out_window_L=%.6f out_over_in=%.6f"
                    " particles_full=%lld window_particles_min_max=%lld,%lld water_dev_max=%.6f outlet_shut_area_mean=%.4f outlet_shut_area_max=%.4f back_rate_mean_over_set=%.6f back_rate_max_over_set=%.6f\n",
                    o.inletLps, inletSpec.profile == MACWater3D::EmitterProfile::Plug ? "flat" : "developed", T, w3.params.freeSlipWalls ? 0 : 1,
                    MACWater3D::emitterStatusName(er.status), 1000.0 * er.requested, 1000.0 * er.delivered, analyticRamp,
                    analyticRamp > 0 ? 1000.0 * er.delivered / analyticRamp : 0.0, er.carry / w3.particleVolume(),
                    Q > 0 ? er.gridInflow / Q : 0.0, Q > 0 ? er.faceFluxTotal / Q : 0.0, lastOutL, win0T, win1T, winIn, winOut,
                    winIn > 0 ? winOut / winIn : 0.0, particlesFull, winNMin, winNMax,
                    particlesFull > 0 ? std::max(std::fabs((double)winNMin / particlesFull - 1.0), std::fabs((double)winNMax / particlesFull - 1.0)) : 0.0,
                    backFrames > 0 ? backFracSum / backFrames : 0.0, backFracMax, (Q > 0 && backFrames > 0) ? backRateSum / backFrames / Q : 0.0, Q > 0 ? backRateMax / Q : 0.0);
        if (!w3.isCudaEnabled() && o.scene == "channel") {
            // 2026-12-04 (review G, difference 8): how full the first cell layer behind the inlet is, CPU runs (the particles
            // are on the host).  With the CPU's old density correction (--break corr_inflow) the layer is thinned out.
            const int bt0 = w3.effectiveBorderThickness();
            const double x0 = (double)bt0 * w3.dx, x1 = x0 + (double)w3.dx;
            long long inLayer = 0;
            for (const MACWater3D::Particle& q : w3.particles)
                if (q.phase != MACWater3D::kPhaseAir && q.x >= x0 && q.x < x1) ++inLayer;
            const double nominal = (double)std::max(1, w3.params.particlesPerCell) * (double)(w3.ny - 2 * bt0) * (double)(w3.nz - 2 * bt0);
            std::printf("FLOW_INLET_LAYER backend=cpu particles=%lld nominal=%.0f fill=%.4f (the first cell layer behind the inlet face; 1 = as seeded)\n",
                        inLayer, nominal, nominal > 0.0 ? (double)inLayer / nominal : 0.0);
        }
        if (o.profileCheck && profFrames > 0) {
            const int bt0 = w3.effectiveBorderThickness();
            const int nyIn = w3.ny - 2 * bt0, nzIn2 = w3.nz - 2 * bt0;
            for (int q = 0; q < 3; ++q) {
                double e2 = 0.0, cnt = 0.0, peakM = 0.0, peakA = 0.0, meanM = 0.0, wallM = 0.0, wallA = 0.0, wallN = 0.0;
                for (int kk = 0; kk < nzIn2; ++kk)
                    for (int j = 0; j < nyIn; ++j) {
                        const double um = profSum[q][(std::size_t)j + (std::size_t)nyIn * kk] / profFrames;
                        const double ua = analyticFace(j + bt0, kk + bt0);
                        e2 += (um - ua) * (um - ua); cnt += 1.0;
                        peakM = std::max(peakM, um); peakA = std::max(peakA, ua); meanM += um;
                        if (j == 0 || j == nyIn - 1 || kk == 0 || kk == nzIn2 - 1) { wallM += um; wallA += ua; wallN += 1.0; }
                    }
                meanM /= std::max(1.0, cnt);
                std::printf("PROFILE x_mm=%.0f frames=%d rms_error_over_mean=%.5f peak_over_mean=%.4f analytic_peak_over_mean=%.4f mean_over_set=%.5f wall_row_over_analytic=%.4f\n",
                            1000.0 * stations[q] * tank.x, profFrames, std::sqrt(e2 / std::max(1.0, cnt)) / std::max(1e-12, inletMean),
                            meanM > 0 ? peakM / meanM : 0.0, inletMean > 0 ? peakA / inletMean : 0.0, inletMean > 0 ? meanM / inletMean : 0.0,
                            wallA > 0 ? wallM / wallA : 0.0);
            }
        }
    }
    if (o.dye) {
        // the bookkeeping: put in = inside + left up to the scheme's error (semi-Lagrangian steps do not conserve)
        // 2026-12-04 (review D-11): the tracers the free-surface rule removed ("lost") are part of the books: put in = inside +
        // left + lost.  Before, a run with that rule on printed its lost dye as a balance error and DYE_TRACERS did not name it.
        const double tracerVol = w3.dyeTracersOn() ? std::pow((double)w3.dyeTracerSpacing(), 3.0) : 0.0;
        const double lostVol = tracerVol * (double)(w3.dyeTracersLost[0] + w3.dyeTracersLost[1] + w3.dyeTracersLost[2]);
        const double in = w3.dyeEmitted[0] + w3.dyeEmitted[1] + w3.dyeEmitted[2], left = w3.dyeLeft[0] + w3.dyeLeft[1] + w3.dyeLeft[2] + lostVol,
                     inside = dyeInsideLast[0] + dyeInsideLast[1] + dyeInsideLast[2];
        std::printf("DYE factor=%d cells=%lld cell_mm=%.3f MB=%.1f ms_per_step_mean=%.3f ms_per_step_max=%.3f steps=%lld scheme=%s ports=%s colours=%d"
                    " put_in_L=%.6f,%.6f,%.6f inside_L=%.6f,%.6f,%.6f left_L=%.6f,%.6f,%.6f balance_error_of_put_in=%.5f min=%.6f max=%.6f sum_max=%.6f\n",
                    w3.dyeFactorClamped(), w3.dyeCellCount(), 1000.0 * w3.dyeCellSize(), w3.dyeMegabytes(), dyeMsSteps > 0 ? dyeMsSum / dyeMsSteps : 0.0, dyeMsMax,
                    dyeMsSteps, w3.dyeTracersOn() ? "tracers" : o.dyeMacCormack ? "maccormack" : "semi_lagrangian", o.dyeKind.c_str(), o.dyeColours,
                    1000.0 * w3.dyeEmitted[0], 1000.0 * w3.dyeEmitted[1], 1000.0 * w3.dyeEmitted[2], 1000.0 * dyeInsideLast[0], 1000.0 * dyeInsideLast[1], 1000.0 * dyeInsideLast[2],
                    1000.0 * w3.dyeLeft[0], 1000.0 * w3.dyeLeft[1], 1000.0 * w3.dyeLeft[2], in > 0.0 ? (in - inside - left) / in : 0.0,
                    dyeMinSeen < 1e29f ? dyeMinSeen : 0.0f, dyeMaxSeen > -1e29f ? dyeMaxSeen : 0.0f, dyeSumMaxSeen);
        if (w3.dyeTracersOn())   // 2026-11-28: the tracer scheme's own numbers (its bookkeeping is exact by construction: a tracer is in, inside or out)
            std::printf("DYE_TRACERS per_dye_cell=%d spacing_mm=%.3f born=%lld,%lld,%lld gone=%lld,%lld,%lld alive=%lld slots=%lld not_born_store_full=%lld store_MB=%.1f pulse_on_off_s=%.3f,%.3f"
                        " interp=%s volume_flux=%d wall_band_cells=%.2f pushed_out_of_solids=%lld lost_at_the_surface=%lld,%lld,%lld\n",
                        w3.dyeTracersPerAxisClamped() * w3.dyeTracersPerAxisClamped() * w3.dyeTracersPerAxisClamped(), 1000.0 * w3.dyeTracerSpacing(),
                        w3.dyeTracersIn[0], w3.dyeTracersIn[1], w3.dyeTracersIn[2], w3.dyeTracersOut[0], w3.dyeTracersOut[1], w3.dyeTracersOut[2], w3.dyeTracersAlive(), w3.dyeTracerSlots,
                        w3.dyeTracersDropped, w3.dyeTracerStoreMB, o.dyePulseOn, o.dyePulseOff,
                        w3.dyeTracerInterp != 0 ? "divergence_free" : "trilinear", w3.dyeFluxForm ? 1 : 0, w3.dyeWallBandCells, w3.dyeTracersPushed,
                        w3.dyeTracersLost[0], w3.dyeTracersLost[1], w3.dyeTracersLost[2]);
        if (w3.dyeTracersOn()) {
            // DYE_SPREAD (2026-11-28): how evenly the dye's tracers lie.  With --dye-fill (all water dyed from the
            // start) the sum of the colours has to read 1 in every dye cell of the water for as long as the run goes:
            // what it reads instead, by zone, is the tracers' own transport error (bunching, thinning out, piling up
            // at a surface) plus the count's grain.  Without the fill the rows say where dyed water reads above 1.
            // Zones: plate = the cell's centre within 2 mm outside (or 1 mm inside) a plate's surface; wall = the
            // dye cell at a box wall; upstream = the rest ahead of plate A's tip (x < 100 mm); wake = the rest.
            const std::vector<float>& dc = w3.dyeField();
            const std::vector<uint8_t>& dt = w3.dyeCellTypes();
            const int fx = w3.dyeNx(), fy = w3.dyeNy(), fz = w3.dyeNz(), f = w3.dyeFactorClamped(), K = MACWater3D::kDyeChannels;
            const float h = w3.dyeCellSize();
            const Vec3 org = w3.tankOrigin();
            const Vec3 tin = w3.tankInterior();
            const int w0 = bt * f;
            static const char* zoneName[4] = {"plate", "wall", "upstream", "wake"};
            std::vector<float> vals[4];
            if (dc.size() == (std::size_t)K * fx * fy * fz && dt.size() == (std::size_t)fx * fy * fz) {
                for (int k = 0; k < fz; ++k)
                    for (int j = 0; j < fy; ++j)
                        for (int i = 0; i < fx; ++i) {
                            const std::size_t id = (std::size_t)i + (std::size_t)fx * ((std::size_t)j + (std::size_t)fy * (std::size_t)k);
                            if (dt[id] != 0) continue;   // water3d_dye::kFluid
                            float sum = 0.0f;
                            for (int ch = 0; ch < K; ++ch) sum += dc[(std::size_t)K * id + ch];
                            const float x = ((float)i + 0.5f) * h - org.x, y = ((float)j + 0.5f) * h - org.y, z = ((float)k + 0.5f) * h - org.z;
                            const float d = w3.hasSdfSolids() ? w3.solidNodeDistance({x, y, z}) : 1.0e9f;
                            int zone;
                            if (d > -0.001f && d < 0.002f) zone = 0;
                            else if (j == w0 || j == fy - 1 - w0 || k == w0 || k == fz - 1 - w0) zone = 1;
                            else zone = (x < 0.100f) ? 2 : 3;
                            (void)tin;
                            vals[zone].push_back(sum);
                        }
                for (int zn = 0; zn < 4; ++zn) {
                    std::vector<float>& v = vals[zn];
                    if (v.empty()) continue;
                    double m = 0.0, m2 = 0.0;
                    long long over15 = 0, over2 = 0, under05 = 0, dyed = 0;
                    for (float a : v) { m += a; m2 += (double)a * a; if (a > 1.5f) ++over15; if (a > 2.0f) ++over2; if (a < 0.5f) ++under05; if (a > 0.05f) ++dyed; }
                    m /= (double)v.size(); m2 = std::sqrt(std::max(0.0, m2 / (double)v.size() - m * m));
                    std::sort(v.begin(), v.end());
                    auto pct = [&](double q) { return v[(std::size_t)std::min<double>((double)v.size() - 1.0, q * (double)v.size())]; };
                    std::printf("DYE_SPREAD zone=%s cells=%zu with_dye=%lld mean=%.4f std=%.4f min=%.3f p01=%.3f p50=%.3f p99=%.3f max=%.3f above_1.5=%lld above_2=%lld below_0.5=%lld\n",
                                zoneName[zn], v.size(), dyed, m, m2, v.front(), pct(0.01), pct(0.50), pct(0.99), v.back(), over15, over2, under05);
                }
            }
        }
        if (o.dyeKind == "stripes") {
            // the stripe edges' 10-90 % width in y (colour 0 at mid depth, one dye cell deep) at stations along the
            // channel: every place where colour 0 crosses 0.5 between 25 and 75 mm height, from there outwards to its
            // 0.1 and 0.9 crossings (the edges need not sit at their inlet heights: the flow bends them ahead of plate A)
            const std::vector<float>& dc = w3.dyeField();
            const int fxD = w3.dyeNx(), fyD = w3.dyeNy();
            const float h = w3.dyeCellSize();
            const std::vector<uint8_t>& fl = w3.dyeCellTypes();
            const int kk = std::clamp((int)((origin.z + 0.5f * tank.z) / h), 0, w3.dyeNz() - 1);
            // 2026-11-28, "DYE_EDGE_SLAB": the edges' width on the mean over the 10 mm slab at mid depth (what the pictures
            // show), for both schemes alike, measured below from the share of part-dyed cells
            std::vector<float> slabE;
            { const float zc = origin.z + 0.5f * tank.z; w3.dyeSlabImage(zc - 0.005f, zc + 0.005f, slabE); }
            const bool slabOk = (long long)slabE.size() == 4LL * fxD * fyD;
            for (int mode = 0; mode < 1; ++mode)
            for (const float xmm : {10.0f, 20.0f, 40.0f, 60.0f, o.dyeEdgeXMM}) {
                if (mode == 0 && xmm == 60.0f) continue;   // the 2026-11-27 list of stations
                const int ii = std::clamp((int)((origin.x + 0.001f * xmm) / h), 0, fxD - 1);
                std::vector<double> prof((std::size_t)fyD, -1.0);
                for (int jj = 0; jj < fyD; ++jj) {
                    if (mode == 1) {
                        double s = 0.0; int n = 0;
                        for (int q = std::max(0, ii - 2); q <= std::min(fxD - 1, ii + 2); ++q) {
                            const float* px = &slabE[(std::size_t)4 * ((std::size_t)q + (std::size_t)fxD * jj)];
                            if (px[3] >= 0.999f) { s += px[0]; ++n; }
                        }
                        if (n == 5) prof[(std::size_t)jj] = s / n;
                        continue;
                    }
                    const std::size_t id = (std::size_t)ii + (std::size_t)fxD * ((std::size_t)jj + (std::size_t)fyD * kk);
                    if (3 * id + 2 < dc.size() && id < fl.size() && fl[id] == 0) prof[(std::size_t)jj] = dc[3 * id];
                }
                // from cell j outwards (step -1 or +1): the first crossing of level q; NaN when none
                auto walk = [&](double q, int j, int step) {
                    for (int k = j; k + step >= 0 && k + step < fyD; k += step) {
                        const double a = prof[(std::size_t)k], b = prof[(std::size_t)(k + step)];
                        if (a < 0.0 || b < 0.0) break;
                        if ((a - q) * (b - q) <= 0.0 && a != b) return ((double)k + 0.5 + step * (q - a) / (b - a)) * h;
                    }
                    return std::numeric_limits<double>::quiet_NaN();
                };
                double sum = 0.0, worst = 0.0; int edges = 0;
                for (int jj = 0; jj + 1 < fyD; ++jj) {
                    const double a = prof[(std::size_t)jj], b = prof[(std::size_t)jj + 1];
                    if (a < 0.0 || b < 0.0 || (a - 0.5) * (b - 0.5) >= 0.0) continue;
                    const double yc = 1000.0 * (((double)jj + 1.0) * h - origin.y);
                    if (yc < 25.0 || yc > 75.0) continue;
                    const bool up = b > a;
                    const double y10 = up ? walk(0.1, jj + 1, -1) : walk(0.1, jj, 1);
                    const double y90 = up ? walk(0.9, jj, 1) : walk(0.9, jj + 1, -1);
                    if (std::isnan(y10) || std::isnan(y90)) continue;
                    const double wmm = 1000.0 * std::fabs(y90 - y10);
                    sum += wmm; worst = std::max(worst, wmm); ++edges;
                }
                std::printf("%s x_mm=%.0f edges=%d width_10_90_mean_mm=%.3f width_10_90_max_mm=%.3f dye_cell_mm=%.3f sharp_step_mm=%.3f\n",
                            mode == 1 ? "DYE_EDGE_SLAB" : "DYE_EDGE", xmm, edges, edges > 0 ? sum / edges : 0.0, worst, 1000.0 * h, 800.0 * h);
            }
            // DYE_EDGE_SLAB: in the dye columns within 5 mm of the station, the cells between 25 and 75 mm height whose slab
            // mean of colour 0 is part-dyed (0.1 to 0.9), over the edges there (0.5 crossings), x the cell.  This is the
            // 10-90 % width for a wide edge; a perfectly sharp edge reads 0.8 cells (1.1 with the tracers' tent count)
            // wherever it sits in its cell and however it is tilted (the first-crossing width above reads 0.8 to 1.6 then).
            if (slabOk)
                for (const float xmm : {10.0f, 20.0f, 30.0f, 40.0f, 50.0f, 60.0f, 70.0f, o.dyeEdgeXMM, 90.0f}) {
                    const int ii = std::clamp((int)((origin.x + 0.001f * xmm) / h), 0, fxD - 1);
                    long long band = 0, cross = 0; int cols = 0;
                    for (int q = std::max(0, ii - 5); q <= std::min(fxD - 1, ii + 5); ++q) {
                        ++cols;
                        for (int jj = 0; jj + 1 < fyD; ++jj) {
                            const float* a = &slabE[(std::size_t)4 * ((std::size_t)q + (std::size_t)fxD * jj)];
                            const float* b = &slabE[(std::size_t)4 * ((std::size_t)q + (std::size_t)fxD * (jj + 1))];
                            const double yc = 1000.0 * (((double)jj + 0.5) * h - origin.y);
                            if (yc < 25.0 || yc > 75.0 || a[3] < 0.999f || b[3] < 0.999f) continue;
                            if (a[0] > 0.1f && a[0] < 0.9f) ++band;
                            if ((a[0] - 0.5f) * (b[0] - 0.5f) < 0.0f) ++cross;
                        }
                    }
                    std::printf("DYE_EDGE_SLAB x_mm=%.0f edges_per_column=%.2f width_10_90_mm=%.3f dye_cell_mm=%.3f\n", xmm, cols > 0 ? (double)cross / cols : 0.0,
                                cross > 0 ? 1000.0 * h * (double)band / (double)cross : 0.0, 1000.0 * h);
                }
        }
    }
    if (o.ink) {
        const char* moved = o.brk == "ink_zero" ? "zero" : o.brk == "ink_blend" ? "blend" : o.inkMoved.c_str();
        std::printf("INK ports=%zu moved=%s emitted=%.0f,%.0f inside=%.0f,%.0f left=%.0f,%.0f residual_max=%.0f,%.0f mixed_max=%lld fractional_max=%lld"
                    " inked_vs_book_max=%lld inked_last=%lld reseed_moves=%lld reseed_moves_inked=%lld inked_share_of_moves=%.6f inked_share_of_particles=%.6f"
                    " holes_share_last=%.5f holes_share_max=%.5f holes_up_to_mm=%.0f holes_all_last=%.5f holes_all_max=%.5f streak_cells_last=%lld\n",
                    portsMM.size(), moved, w3.inkEmitted[0], w3.inkEmitted[1], inkInsideLast[0], inkInsideLast[1], w3.inkLeft[0], w3.inkLeft[1],
                    inkResidualMax[0], inkResidualMax[1], inkMixedMax, inkFracMax, inkCountGapMax, inkedLast, w3.reseedMovesTotal, w3.reseedMovesInked,
                    w3.reseedMovesTotal > 0 ? (double)w3.reseedMovesInked / w3.reseedMovesTotal : 0.0,
                    inkedShareFrames > 0 ? inkedShareSum / inkedShareFrames : 0.0, holesLast, holesMax, holesUpTo < 1e8 ? 1000.0 * holesUpTo : 1000.0 * tank.x,
                    holesAllLast, holesAllMax, streakCellsLast);
        if (o.inkCheck) {
            // streaks: the continuous ports' ink in a one-cell slab at 1/4, 1/2, 3/4 of the length, averaged over the frames
            double worstC = 0.0, worstW = 0.0; int lines = 0;
            for (int stn = 0; stn < 3; ++stn)
                for (std::size_t q = 0; q < portsMM.size(); ++q) {
                    const PortMM& pm = portsMM[q];
                    if (pm.off > 0.0f) continue;
                    const StreakAcc& a = streakAcc[(std::size_t)stn * portsMM.size() + q];
                    if (!(a.n > 0)) { std::printf("INK_STREAK x_mm=%.0f port_y_mm=%g particles=0\n", 1000.0 * stationX[stn], pm.y); worstC = 1e9; continue; }
                    const double my = a.y / a.n, mz = a.z / a.n;
                    const double sy = std::sqrt(std::max(0.0, a.y2 / a.n - my * my)), sz = std::sqrt(std::max(0.0, a.z2 / a.n - mz * mz));
                    const double wy = std::sqrt(12.0) * sy, wz = std::sqrt(12.0) * sz;   // full width of a uniform band
                    const double c = std::sqrt(my * my + mz * mz);
                    worstC = std::max(worstC, c); worstW = std::max({worstW, std::fabs(wy - pm.h), std::fabs(wz - pm.w)});
                    ++lines;
                    std::printf("INK_STREAK x_mm=%.0f port_y_mm=%g frames=%d particles_per_frame=%.1f centre_dy_mm=%.3f centre_dz_mm=%.3f width_y_mm=%.3f width_z_mm=%.3f port_mm=%gx%g\n",
                                1000.0 * stationX[stn], pm.y, streakFrames, streakFrames ? a.n / streakFrames : 0.0, my, mz, wy, wz, pm.w, pm.h);
                }
            if (lines > 0) std::printf("INK_STREAK_SUMMARY streaks=%d worst_centre_mm=%.3f worst_width_error_mm=%.3f\n", lines, worstC, worstW);
            // pulses: the time half of a pulse has passed each station, against its middle's time + distance / the inlet speed
            double worstP = 0.0; int pl = 0;
            for (std::size_t q = 0; q < portsMM.size(); ++q) {
                const PortMM& pm = portsMM[q];
                if (!(pm.off > 0.0f)) continue;
                const std::vector<PulseRow>& rows = pulseRows[q];
                double nPulse = 0.0;
                for (const PulseRow& r : rows) nPulse = std::max(nPulse, r.all);
                for (int stn = 0; stn < 3; ++stn) {
                    double arrive = -1.0;
                    for (std::size_t f = 1; f < rows.size(); ++f) {
                        const double b0 = rows[f - 1].beyond[(std::size_t)stn], b1 = rows[f].beyond[(std::size_t)stn], h = 0.5 * nPulse;
                        if (nPulse > 0 && b0 < h && b1 >= h) { arrive = rows[f - 1].t + (rows[f].t - rows[f - 1].t) * (h - b0) / std::max(1e-12, b1 - b0); break; }
                    }
                    const double expect = (double)pm.start + 0.5 * (double)pm.on + stationX[stn] / std::max(1e-12, inletMean);
                    const double e = arrive >= 0.0 ? arrive - expect : 1e9;
                    worstP = std::max(worstP, std::fabs(e)); ++pl;
                    std::printf("INK_PULSE port_y_mm=%g x_mm=%.0f particles=%.0f arrival_s=%.4f expected_s=%.4f error_s=%.4f\n", pm.y, 1000.0 * stationX[stn], nPulse, arrive, expect, e);
                }
            }
            if (pl > 0) std::printf("INK_PULSE_SUMMARY stations=%d worst_error_s=%.4f frame_s=%.4f cell_over_speed_s=%.4f\n", pl, worstP, clock.frameInterval, w3.dx / std::max(1e-12, inletMean));
        }
    }
    if (meterOn) {   // plan step 13: the force meter's summary and its per-frame file
        meter.write(o.out + "/obstacle.txt");
        meter.summary("OBSTACLE");
        if (!flow) {   // at rest: the buoyancy check (exact: g pi R^2 up per unit depth, nothing along x)
            double sx = 0, sy = 0, cx = 0, cy = 0; int n = 0;
            for (std::size_t i = 0; i < meter.rows.size(); ++i) {
                if (meter.rows[i].t < meter.from - 1e-9) continue;
                double fx, fy; meter.cvForce(i, fx, fy);
                sx += meter.rows[i].sfx; sy += meter.rows[i].sfy; cx += fx; cy += fy; ++n;
            }
            const double exact = std::fabs((double)gIntended) * obst::kPi * meter.b.R * meter.b.R;
            if (n > 0) std::printf("OBSTACLE_REST frames=%d exact_up=%.6e surface_x=%.6e surface_y=%.6e surface_over_exact=%.5f cv_x=%.6e cv_y=%.6e cv_over_exact=%.5f\n",
                                   n, exact, sx / n, sy / n, sy / n / exact, cx / n, cy / n, cy / n / exact);
        }
    }
    if (flow && !wake.empty()) {
        // per plate over the frames from --wake-from: the variation of the cross-flow (rms about its mean, over the gap
        // speed), the two probes' correlation (a vortex moves both, particle noise does not), the strongest frequency
        // of the detrended signal (whole periods >= 2 in the window) and its share of the variance (+-1 bin), Strouhal
        // number f x reach (45 mm) / gap speed
        const double gap = inletMean / gapFraction;
        double worstVar = 1e9, worstCorr = 1e9;
        for (std::size_t q = 0; q < wake.size(); ++q) {
            const WakeProbe& wp = wake[q];
            std::vector<double> a, b; double t0 = -1, t1 = 0;
            for (std::size_t f = 0; f < wp.t.size(); ++f) if (wp.t[f] >= (double)o.wakeFrom - 1e-9) { a.push_back(wp.v1[f]); b.push_back(wp.v2[f]); if (t0 < 0) t0 = wp.t[f]; t1 = wp.t[f]; }
            const std::size_t m = a.size();
            if (m < 8) { std::printf("WAKE plate=%c frames=%zu (too few: --wake-from %.1f)\n", wakeName[q], m, o.wakeFrom); worstVar = worstCorr = 0; continue; }
            // detrend (least squares line)
            auto detrend = [&](std::vector<double>& y) {
                double st = 0, sy = 0, stt = 0, sty = 0;
                for (std::size_t i = 0; i < m; ++i) { st += i; sy += y[i]; stt += (double)i * i; sty += i * y[i]; }
                const double d = m * stt - st * st, k = d > 0 ? (m * sty - st * sy) / d : 0.0, c = (sy - k * st) / m;
                for (std::size_t i = 0; i < m; ++i) y[i] -= c + k * i;
            };
            double meanA = 0; for (double v : a) meanA += v; meanA /= m;
            detrend(a); detrend(b);
            double saa = 0, sbb = 0, sab = 0;
            for (std::size_t i = 0; i < m; ++i) { saa += a[i] * a[i]; sbb += b[i] * b[i]; sab += a[i] * b[i]; }
            const double rmsA = std::sqrt(saa / m), corr = (saa > 0 && sbb > 0) ? sab / std::sqrt(saa * sbb) : 0.0;
            std::vector<double> P(m / 2 + 1, 0.0); double Ptot = 0;
            for (std::size_t k = 1; k <= m / 2; ++k) {
                double re = 0, im = 0;
                for (std::size_t i = 0; i < m; ++i) { const double ph = 2.0 * 3.14159265358979323846 * (double)k * i / m; re += a[i] * std::cos(ph); im -= a[i] * std::sin(ph); }
                P[k] = re * re + im * im; Ptot += P[k];
            }
            std::size_t kp = 2; for (std::size_t k = 2; k <= m / 2; ++k) if (P[k] > P[kp]) kp = k;
            const double share = Ptot > 0 ? (P[kp - 1] + P[kp] + (kp + 1 <= m / 2 ? P[kp + 1] : 0.0)) / Ptot : 0.0;
            const double T = (t1 - t0) * (double)m / std::max<std::size_t>(1, m - 1), fpk = kp / T;
            worstVar = std::min(worstVar, rmsA / gap); worstCorr = std::min(worstCorr, corr);
            std::printf("WAKE plate=%c x_mm=%.0f y_mm=%.0f,%.0f window_s=%.2f,%.2f v_mean_m_s=%.5f v_rms_m_s=%.5f v_rms_over_gap=%.4f probe_corr=%.3f peak_hz=%.4f peak_share=%.3f strouhal=%.3f\n",
                        wakeName[q], 1000.0 * wp.x, 1000.0 * wp.y1, 1000.0 * wp.y2, t0, t1, meanA, rmsA, rmsA / gap, corr, fpk, share, fpk * 0.045 * Water3DSetup::channelScale() / gap);
        }
        std::printf("WAKE_SUMMARY plates=%zu gap_m_s=%.5f worst_v_rms_over_gap=%.4f worst_probe_corr=%.3f\n", wake.size(), gap, worstVar, worstCorr);
    }
    if (slotScene) {
        const slot::Geom& G = slotGeom;
        const double h = G.h, Um = o.slotSpeed, dxs = w3.dx;
        const float alphaLast = (float)(slotNu * w3.dt / (dxs * dxs));
        std::printf("SLOT angle_deg=%.2f gap_mm=%.2f len_mm=%.1f depth_mm=%.2f cell_mm=%.3f speed_m_s=%.5f viscosity_x=%.3f friction=%d theta_min=%.3f start=%d"
                    " alpha=%.4f gpu_sweeps=%d visc_reltol=%g wall_s=%.2f backend=\"%s\"\n",
                    o.slotAngle, 1000.0 * h, 1000.0 * G.len, 1000.0 * tank.z, 1000.0 * dxs, Um, slotNu / 1.0e-6, plateFriction ? 1 : 0,
                    w3.params.frictionThetaMin, o.slotStart ? 1 : 0, alphaLast, MACWater3D::viscositySweepCount(w3.params, alphaLast),
                    w3.params.viscosityRelTol, wall, st.backendName);
        // particles by the distance from the nearer plate: their speed along the axis over the exact one there
        for (int b = 0; b < kSlotBins; ++b)
            std::printf("SLOT_PARTICLES d_cells=%.2f,%.2f particles=%.0f speed_over_exact=%.4f mean_exact_over_mean=%.4f\n",
                        slotBinEdge[b], slotBinEdge[b + 1], slotPN[b], slotPE[b] != 0 ? slotPU[b] / slotPE[b] : 0.0, slotPN[b] > 0 ? slotPE[b] / slotPN[b] / Um : 0.0);
        if (!o.slotStart && slotFrames > 0) {
            // the faces averaged over the window against the exact Poiseuille value of their component
            double e2 = 0, emax = 0;
            const int nb = (int)std::ceil(0.5 * h / (0.5 * dxs));
            std::vector<double> bm(nb, 0.0), be(nb, 0.0), bn(nb, 0.0);
            double S0 = 0, S1 = 0, S2 = 0, S3 = 0, S4 = 0, T0 = 0, T1 = 0, T2 = 0;   // least squares U = a + b n + c n^2
            for (std::size_t q = 0; q < slotFaces.size(); ++q) {
                const auto& f = slotFaces[q];
                const double um = slotFaceSum[q] / slotFrames, ue = Um * slot::poiseuille(f.n, h) * f.tc;
                e2 += (um - ue) * (um - ue); emax = std::max(emax, std::fabs(um - ue));
                if (std::fabs(f.tc) < 0.45) continue;
                const double U = um / f.tc, nn = f.n;
                const int b = std::min(nb - 1, (int)(std::min(nn, h - nn) / (0.5 * dxs)));
                bm[b] += U; be[b] += Um * slot::poiseuille(nn, h); bn[b] += 1;
                S0 += 1; S1 += nn; S2 += nn * nn; S3 += nn * nn * nn; S4 += nn * nn * nn * nn; T0 += U; T1 += U * nn; T2 += U * nn * nn;
            }
            const double rms = std::sqrt(e2 / std::max<std::size_t>(1, slotFaces.size())) / Um;
            // solve the 3 x 3 normal equations (Cramer)
            auto det3 = [](double a, double b, double c, double d, double e, double f, double g, double hh, double i) { return a * (e * i - f * hh) - b * (d * i - f * g) + c * (d * hh - e * g); };
            const double D = det3(S0, S1, S2, S1, S2, S3, S2, S3, S4);
            double ca = 0, cb = 0, cc = 0;
            if (std::fabs(D) > 0) {
                ca = det3(T0, S1, S2, T1, S2, S3, T2, S3, S4) / D;
                cb = det3(S0, T0, S2, S1, T1, S3, S2, T2, S4) / D;
                cc = det3(S0, S1, T0, S1, S2, T1, S2, S3, T2) / D;
            }
            double r0 = 0, r1 = h;
            if (cc != 0) { const double disc = cb * cb - 4 * cc * ca; if (disc >= 0) { const double q1 = (-cb - std::sqrt(disc)) / (2 * cc), q2 = (-cb + std::sqrt(disc)) / (2 * cc); r0 = std::min(q1, q2); r1 = std::max(q1, q2); } }
            const double nPeak = cc != 0 ? -cb / (2 * cc) : 0.5 * h, peak = ca + cb * nPeak + cc * nPeak * nPeak;
            const double qFit = ca * h + cb * h * h / 2 + cc * h * h * h / 3;   // the fitted profile's flow rate per width over the gap
            const double gExact = 12.0 * slotNu * Um / (h * h), gMeas = slotGradFrames > 0 ? -slotGradSum / slotGradFrames : 0.0;
            // the systematic part: the bins' mean against the exact mean (the faces' particle noise averages out in a bin)
            double b2 = 0, bw = 0, bmax = 0, sumM = 0, sumE = 0;
            for (int b = 0; b < nb; ++b) if (bn[b] > 0) { const double d = (bm[b] - be[b]) / bn[b] / Um; b2 += bn[b] * d * d; bw += bn[b]; bmax = std::max(bmax, std::fabs(d)); sumM += bm[b]; sumE += be[b]; }
            const double binRms = bw > 0 ? std::sqrt(b2 / bw) : 0.0;
            // the shape alone: the measured profile scaled to the exact flow rate over the gap (the bins are equal
            // widths of the distance from the nearer plate, so their face-weighted mean is the gap's mean speed)
            const double flowWin = sumE != 0 ? sumM / sumE : 0.0;
            double s2 = 0;
            for (int b = 0; b < nb; ++b) if (bn[b] > 0 && flowWin > 0) { const double d = (bm[b] / flowWin - be[b]) / bn[b] / Um; s2 += bn[b] * d * d; }
            const double shapeRms = bw > 0 ? std::sqrt(s2 / bw) : 0.0;
            std::printf("SLOT_STEADY frames=%d faces=%zu profile_rms_over_mean=%.5f profile_max_over_mean=%.5f wall_offset_lo_cells=%.4f wall_offset_hi_cells=%.4f"
                        " peak_over_mean=%.4f exact_peak=1.5000 flow_fit_over_set=%.5f dpds_over_exact=%.4f dpds_frames=%d in_solid_max=%lld in_solid_last=%lld"
                        " bins_rms_over_mean=%.5f bins_max_over_mean=%.5f flow_window_over_set=%.5f shape_rms_over_mean=%.5f\n",
                        slotFrames, slotFaces.size(), rms, emax / Um, r0 / dxs, (h - r1) / dxs, peak / Um, qFit / (Um * h), gExact > 0 ? gMeas / gExact : 0.0,
                        slotGradFrames, slotInSolidMax, slotInSolidLast, binRms, bmax, flowWin, shapeRms);
            for (int b = 0; b < nb; ++b)
                if (bn[b] > 0) std::printf("SLOT_PROFILE d_cells=%.2f,%.2f faces=%.0f measured_over_mean=%.5f exact_over_mean=%.5f ratio=%.4f\n",
                                           0.5 * b, 0.5 * (b + 1), bn[b], bm[b] / bn[b] / Um, be[b] / bn[b] / Um, be[b] != 0 ? bm[b] / be[b] : 0.0);
        }
        if (o.slotStart) {
            double nuEarly = 0, nuLate = 0; int ne = 0, nl = 0;
            std::vector<double> fitsE, fitsL;
            for (const auto& fz : slotNuFits) {
                if (fz.t >= o.slotWin[0] - 1e-3 && fz.t <= o.slotWin[1] + 1e-3) { nuEarly += fz.nuEff; ++ne; fitsE.push_back(fz.nuEff); }
                if (fz.t >= o.slotWin[2] - 1e-3 && fz.t <= o.slotWin[3] + 1e-3) { nuLate += fz.nuEff; ++nl; fitsL.push_back(fz.nuEff); }
            }
            // plan step 13: one viscosity for all frames of a window (the frames' squared bin errors summed, each frame at
            // its own tau = nu t / h^2; golden-section search on log nu over 1/20 .. 50 x set) and the median of the
            // single-frame fits; the joint fit is what the window reports (nu_fit_over_set_win*), the mean of the single
            // fits (the measure before step 13) is printed as nu_mean_single_win*
            const double hS = slotGeom.h, UmS = o.slotSpeed;
            auto jointFit = [&](double t0w, double t1w) -> double {
                std::vector<const SlotFrameBins*> fr;
                for (const auto& fb : slotFrameBins) if (fb.t >= t0w - 1e-3 && fb.t <= t1w + 1e-3) fr.push_back(&fb);
                if (fr.empty() || slotFaceBin.empty()) return 0.0;
                const int nbS = (int)fr[0]->m.size();
                auto err = [&](double nuq) {
                    double e2 = 0, wsum = 0;
                    for (const SlotFrameBins* fb : fr) {
                        const double tq = nuq * fb->t / (hS * hS);
                        std::vector<double> be((std::size_t)nbS, 0.0);
                        for (std::size_t q = 0; q < slotFaces.size() && q < slotFaceBin.size(); ++q)
                            if (slotFaceBin[q] >= 0) be[(std::size_t)slotFaceBin[q]] += UmS * slotRef.at(slotFaces[q].n / hS, tq);
                        for (int bq = 0; bq < nbS; ++bq) if (fb->n[(std::size_t)bq] > 0) { const double d = (fb->m[(std::size_t)bq] - be[(std::size_t)bq]) / fb->n[(std::size_t)bq]; e2 += fb->n[(std::size_t)bq] * d * d; wsum += fb->n[(std::size_t)bq]; }
                    }
                    return wsum > 0 ? e2 / wsum : 0.0;
                };
                double lo = std::log(slotNu / 20.0), hi = std::log(slotNu * 50.0);
                for (int it = 0; it < 60; ++it) {
                    const double a = hi - 0.618033988749895 * (hi - lo), bb = lo + 0.618033988749895 * (hi - lo);
                    if (err(std::exp(a)) < err(std::exp(bb))) hi = bb; else lo = a;
                }
                return std::exp(0.5 * (lo + hi));
            };
            auto median = [](std::vector<double> v) { if (v.empty()) return 0.0; std::sort(v.begin(), v.end()); return v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]); };
            const double jE = jointFit(o.slotWin[0], o.slotWin[1]), jL = jointFit(o.slotWin[2], o.slotWin[3]);
            std::printf("SLOT_STARTUP_FIT nu_joint_over_set_win1=%.4f nu_joint_over_set_win2=%.4f nu_median_single_win1=%.4f nu_median_single_win2=%.4f nu_mean_single_win1=%.4f nu_mean_single_win2=%.4f\n",
                        jE / slotNu, jL / slotNu, median(fitsE) / slotNu, median(fitsL) / slotNu, ne ? nuEarly / ne / slotNu : 0.0, nl ? nuLate / nl / slotNu : 0.0);
            if (jE > 0.0) { nuEarly = jE * ne; }
            if (jL > 0.0) { nuLate = jL * nl; }
            std::printf("SLOT_STARTUP frames=%d windows_s=%g,%g,%g,%g rms_over_mean_max=%.5f rms_over_mean_mean=%.5f first_cell_win1=%.4f first_cell_win2=%.4f nu_fit_over_set_win1=%.3f nu_fit_over_set_win2=%.3f in_solid_max=%lld\n",
                        slotStartFrames, o.slotWin[0], o.slotWin[1], o.slotWin[2], o.slotWin[3], slotStartRmsMax, slotStartFrames ? slotStartRmsSum / slotStartFrames : 0.0,
                        slotFirstRef[0] > 0 ? slotFirst[0] / slotFirstRef[0] : 0.0, slotFirstRef[1] > 0 ? slotFirst[1] / slotFirstRef[1] : 0.0,
                        ne ? nuEarly / ne / slotNu : 0.0, nl ? nuLate / nl / slotNu : 0.0, slotInSolidMax);
        }
    }
    // ---- plan step 12 summaries
    auto meanSd = [](const std::vector<double>& v, double& m, double& sd) {
        m = 0.0; sd = 0.0;
        if (v.empty()) return;
        for (double x : v) m += x;
        m /= (double)v.size();
        for (double x : v) sd += (x - m) * (x - m);
        sd = v.size() > 1 ? std::sqrt(sd / (double)(v.size() - 1)) : 0.0;
    };
    if (flow && o.dpCheck && !dpG.empty()) {
        // the exact laminar gradient of a rectangular duct (White, Viscous Fluid Flow, eq. 3-48; half sides a <= b):
        // U = a^2 G / (3 nu) [1 - 192 a / (pi^5 b) sum_{i odd} tanh(i pi b / (2 a)) / i^5]  (square: f Re = 56.908)
        const double a = 0.5 * std::min(tank.y, tank.z), b = 0.5 * std::max(tank.y, tank.z), pi = 3.14159265358979323846;
        double sum = 0.0;
        for (int i = 1; i < 400; i += 2) sum += std::tanh(i * pi * b / (2.0 * a)) / std::pow((double)i, 5.0);
        const double bracket = 1.0 - 192.0 * a / (std::pow(pi, 5.0) * b) * sum;
        const double gExact = 3.0 * nuIntended * inletMean / (a * a * bracket);
        double m, sd; meanSd(dpG, m, sd);
        std::vector<double> h1(dpG.begin(), dpG.begin() + (long)(dpG.size() / 2)), h2(dpG.begin() + (long)(dpG.size() / 2), dpG.end());
        double m1, s1, m2, s2; meanSd(h1, m1, s1); meanSd(h2, m2, s2);
        std::printf("DUCT_DP frames=%zu from_s=%.2f G_m_s2=%.6e G_exact_m_s2=%.6e G_over_exact=%.5f sd_frame_over_exact=%.5f sem_over_exact=%.5f"
                    " first_half_over_exact=%.5f second_half_over_exact=%.5f nu_set_x=%.3f nu_eff_x=%.3f dp_window_Pa=%.6f dp_exact_window_Pa=%.6f\n",
                    dpG.size(), o.checkFrom, m, gExact, gExact > 0 ? m / gExact : 0.0, gExact > 0 ? sd / gExact : 0.0,
                    gExact > 0 ? sd / std::sqrt((double)dpG.size()) / gExact : 0.0, gExact > 0 ? m1 / gExact : 0.0, gExact > 0 ? m2 / gExact : 0.0,
                    nuIntended / 1.0e-6, gExact > 0 ? m / gExact * nuIntended / 1.0e-6 : 0.0, 1000.0 * m * 0.6 * tank.x, 1000.0 * gExact * 0.6 * tank.x);
    }
    if (!restSlope.empty()) {
        double m, sd; meanSd(restSlope, m, sd);
        const double lo = *std::min_element(restSlope.begin(), restSlope.end()), hi = *std::max_element(restSlope.begin(), restSlope.end());
        const double rmax = *std::max_element(restRes.begin(), restRes.end());
        std::printf("REST_P frames=%zu g_set=%.4f slope_over_g_mean=%.7f slope_over_g_min=%.7f slope_over_g_max=%.7f resid_rms_over_gH_max=%.3e\n",
                    restSlope.size(), gIntended, m, lo, hi, rmax);
    }
    if (o.splitCheck) {
        const double ref = slotScene ? (double)o.slotSpeed : (flow ? refSpeed : std::max(1e-6, maxRmsChannel));
        auto rep = [&](const char* name, std::vector<float>& v) {
            if (v.empty()) { std::printf("SPLIT region=%s cells=0\n", name); return; }
            double s = 0, s2 = 0; for (float x : v) { s += x; s2 += (double)x * x; }
            const double mean = s / v.size(), rms = std::sqrt(s2 / v.size());
            std::nth_element(v.begin(), v.begin() + (long)(0.95 * (v.size() - 1)), v.end());
            const double p95 = v[(std::size_t)(0.95 * (v.size() - 1))];
            const double mx = *std::max_element(v.begin(), v.end());
            std::printf("SPLIT region=%s samples=%zu dt_cap_s=%.4f dt_mean_s=%.5f ref_m_s=%.5f mean_over_ref=%.5f rms_over_ref=%.5f p95_over_ref=%.5f max_over_ref=%.5f\n",
                        name, v.size(), cfg.dtMax, clock.stepsTotal > 0 ? simT / clock.stepsTotal : 0.0, ref, mean / ref, rms / ref, p95 / ref, mx / ref);
        };
        rep("sdf_solids", splitPlates);
        rep("box_walls", splitBox);
        // the systematic part: dt x |the frames' mean tangential gradient| per wall cell (the mean step's dt, and the cap)
        // (Params::pressureReflection: 1 / (1 + r) of it; with Params::viscosityPressurePredictor on, this is the slip
        // the splitting would leave WITHOUT the predictor: what stays is the change of the push from step to step)
        const double pushShare = (double)w3.projectionDt() / std::max(1.0e-12, (double)w3.dt);
        std::printf("SPLIT_NOTE push_share=%.4f predictor=%d\n", pushShare, w3.pressurePredictorOn() ? 1 : 0);
        const double dtMean = (clock.stepsTotal > 0 ? simT / clock.stepsTotal : (double)cfg.dtMax) * pushShare;
        for (int region = 0; region < 2; ++region) {
            std::vector<double> v;
            for (const SplitCell& sc : splitCells)
                if ((region == 0) == (sc.kind == 0) && splitFrames > 0)
                    v.push_back(std::sqrt(sc.sx * sc.sx + sc.sy * sc.sy + sc.sz * sc.sz) / splitFrames);
            if (v.empty()) continue;
            double s = 0; for (double x : v) s += x;
            const double mean = s / v.size();
            std::nth_element(v.begin(), v.begin() + (long)(0.95 * (v.size() - 1)), v.end());
            const double p95 = v[(std::size_t)(0.95 * (v.size() - 1))];
            std::printf("SPLIT_MEAN region=%s cells=%zu frames=%d dt_mean_s=%.5f dt_cap_s=%.4f ref_m_s=%.5f G_mean_m_s2=%.4e slip_mean_over_ref=%.5f slip_p95_over_ref=%.5f slip_mean_cap_over_ref=%.5f\n",
                        region == 0 ? "sdf_solids" : "box_walls", v.size(), splitFrames, dtMean, cfg.dtMax, ref, mean,
                        dtMean * mean / ref, dtMean * p95 / ref, cfg.dtMax * pushShare * mean / ref);
        }
    }
    if (slotScene && o.slotEntrance && entFrames > 0) {
        const slot::Geom& G = slotGeom;
        const double Um = o.slotSpeed, H = G.h, nuS = nuIntended;
        std::vector<double> xs, uc, uw, us;   // us: the centre line over the section's own mean speed (flow / (h x depth))
        for (int i = 0; i <= w3.nx; ++i) {
            const double x = i * w3.dx - origin.x;
            if (x < G.x0 - 1e-9 || x > G.x1 + 1e-9) continue;
            xs.push_back(x - G.x0); uc.push_back(entC[(std::size_t)i] / entFrames / Um); uw.push_back(entW[(std::size_t)i] / entFrames / Um);
            const double um = entF[(std::size_t)i] / entFrames / (H * tank.z);
            us.push_back(um > 0 ? entC[(std::size_t)i] / entFrames / um : 0.0);
        }
        double far = 0.0, farS = 0.0; int nf = 0;
        for (std::size_t q = 0; q < xs.size(); ++q) if (xs[q] >= 0.75 * G.len && xs[q] <= 0.9 * G.len) { far += uc[q]; farS += us[q]; ++nf; }
        far = nf ? far / nf : 0.0; farS = nf ? farS / nf : 0.0;
        auto reachIn = [&](const std::vector<double>& u, double level) {   // the first distance from the mouth where u reaches `level` (linear)
            for (std::size_t q = 1; q < xs.size(); ++q)
                if (u[q - 1] < level && u[q] >= level) return xs[q - 1] + (xs[q] - xs[q - 1]) * (level - u[q - 1]) / std::max(1e-12, u[q] - u[q - 1]);
            return u.empty() || u[0] < level ? -1.0 : 0.0;
        };
        auto reach = [&](double level) { return reachIn(uc, level); };
        double flowMin = 1e9, flowMax = -1e9;
        for (std::size_t q = 0; q < xs.size(); ++q) { const double fq = us[q] > 0 ? uc[q] / us[q] : 0.0; flowMin = std::min(flowMin, fq); flowMax = std::max(flowMax, fq); }
        const double lShape = reachIn(us, 0.99 * 1.5), lShapeOwn = reachIn(us, 0.99 * farS);
        const double ReH = Um * H / nuS;
        const double lDurst = H * std::pow(std::pow(0.631, 1.6) + std::pow(0.0442 * ReH, 1.6), 1.0 / 1.6);
        const double lOwn = reach(0.99 * far), lAn = reach(0.99 * 1.5);
        auto nuFromL = [&](double L) {   // the viscosity whose Durst length is L (only past the creeping limit 0.631 H)
            const double q = std::pow(L / H, 1.6) - std::pow(0.631, 1.6);
            return (L > 0 && q > 0) ? Um * H / (std::pow(q, 1.0 / 1.6) / 0.0442) : 0.0;
        };
        // L99_shape: the centre line over the section's own mean speed reaches 0.99 x 1.5 (Durst's definition with the
        // flow that passes there); the plain lines (centre over the set mean) are kept for comparison
        std::printf("SLOT_ENTRANCE frames=%d gap_mm=%.2f len_mm=%.1f Re_H=%.3f L_durst_mm=%.3f far_over_mean=%.5f L99_own_mm=%.3f L99_own_over_durst=%.5f"
                    " L99_analytic_mm=%.3f L99_analytic_over_durst=%.5f nu_eff_from_L_x=%.3f nu_set_x=%.3f cell_mm=%.3f"
                    " far_shape=%.5f L99_shape_mm=%.3f L99_shape_over_durst=%.5f L99_shape_own_over_durst=%.5f nu_eff_from_shape_x=%.3f flow_min_over_Q=%.5f flow_max_over_Q=%.5f\n",
                    entFrames, 1000.0 * H, 1000.0 * G.len, ReH, 1000.0 * lDurst, far, 1000.0 * lOwn, lDurst > 0 ? lOwn / lDurst : 0.0,
                    1000.0 * lAn, (lDurst > 0 && lAn >= 0) ? lAn / lDurst : -1.0, nuFromL(lOwn) / 1.0e-6, nuS / 1.0e-6, 1000.0 * w3.dx,
                    farS, 1000.0 * lShape, (lDurst > 0 && lShape >= 0) ? lShape / lDurst : -1.0, (lDurst > 0 && lShapeOwn >= 0) ? lShapeOwn / lDurst : -1.0,
                    nuFromL(lShape) / 1.0e-6, flowMin, flowMax);
        {   // the far region's profile against the parabola, scaled to its own mean (the shape the solver settles to)
            double sumU = 0.0, sumE = 0.0; std::vector<std::pair<double, double>> pr;
            for (int j = 0; j < (int)entProf.size(); ++j) {
                if (entProfN[(std::size_t)j] <= 0) continue;
                const double nn = (j + 0.5) * w3.dx - origin.y - (G.my - 0.5 * H);
                if (nn <= 0.0 || nn >= H) continue;
                pr.emplace_back(nn, entProf[(std::size_t)j] / entProfN[(std::size_t)j]);
                sumU += pr.back().second; sumE += slot::poiseuille(nn, H);
            }
            double e2 = 0.0, emax = 0.0;
            for (const auto& q : pr) { const double d = q.second / (sumU / pr.size()) - slot::poiseuille(q.first, H) / (sumE / pr.size()); e2 += d * d; emax = std::max(emax, std::fabs(d)); }
            if (!pr.empty()) std::printf("SLOT_FAR_PROFILE rows=%zu shape_rms_over_mean=%.5f shape_max_over_mean=%.5f\n", pr.size(), std::sqrt(e2 / pr.size()), emax);
            for (const auto& q : pr) std::printf("SLOT_FAR_ROW n_over_h=%.4f measured_over_mean=%.5f exact_over_mean=%.5f\n", q.first / H, q.second / (sumU / pr.size()), slot::poiseuille(q.first, H) / (sumE / pr.size()));
        }
        for (std::size_t q = 0; q < xs.size(); ++q)
            std::printf("SLOT_CENTRE x_mm=%.2f centre_over_mean=%.5f wall_row_over_mean=%.5f centre_over_section_mean=%.5f section_flow_over_Q=%.5f\n",
                        1000.0 * xs[q], uc[q], uw[q], us[q], us[q] > 0 ? uc[q] / us[q] : 0.0);
    }
    if (slotScene && o.slotFlux && fluxFrames > 0) {
        const slot::Geom& G = slotGeom;
        const double Q = (double)inletSpec.flowRate;
        double wsum = 0.0; int wn = 0; double lo = 1e9, hi = -1e9;
        for (int i = 0; i <= w3.nx; ++i) {
            const double x = i * w3.dx - origin.x;
            if (x < G.x0 + 0.1 * G.len * G.tx || x > G.x1 - 0.1 * G.len * G.tx) continue;
            const double f = fluxSum[(std::size_t)i] / fluxFrames / Q;
            lo = std::min(lo, f); hi = std::max(hi, f);
            if (std::fabs(x - G.mx) <= G.h) { wsum += f; ++wn; }
        }
        std::printf("SLOT_FLUX frames=%d planes_min_over_Q=%.5f planes_max_over_Q=%.5f window_planes_over_Q=%.5f\n", fluxFrames, lo, hi, wn ? wsum / wn : 0.0);
        for (int st = -4; st <= 4; ++st) {
            const double xs = G.mx + 0.1 * st * G.len * G.tx;
            const int i = std::clamp((int)std::lround((xs + origin.x) / w3.dx), 0, w3.nx);
            std::printf("SLOT_FLUX_AT s_mm=%.1f x_mm=%.1f flux_over_Q=%.5f\n", 100.0 * st * G.len, 1000.0 * (i * w3.dx - origin.x), fluxSum[(std::size_t)i] / fluxFrames / Q);
        }
    }
    if (flow && !slotScene && o.slotFlux && fluxFrames > 0) {   // the channel: the flow through every cross-section along x
        const double Q = 0.001 * o.inletLps;
        for (int i = 0; i <= w3.nx; i += 5) {
            const double x = i * w3.dx - origin.x;
            if (x < 0.0 || x > tank.x) continue;
            std::printf("FLUX_X x_mm=%.1f flux_over_Q=%.5f\n", 1000.0 * x, fluxSum[(std::size_t)i] / fluxFrames / Q);
        }
        // the particles per cell along x over the particles per cell set (the channel without solids: every interior cell open)
        const int bd = w3.effectiveBorderThickness();
        const double cellsPerColumn = (double)(w3.ny - 2 * bd) * (w3.nz - 2 * bd) * std::max(1, w3.params.particlesPerCell);
        for (int i = bd; i < w3.nx - bd; ++i)
            if (i < bd + 8 || (i - bd) % 10 == 0)
                std::printf("DENS_X x_mm=%.1f particles_over_set=%.5f\n", 1000.0 * ((i + 0.5) * w3.dx - origin.x), densSum[(std::size_t)i] / fluxFrames / cellsPerColumn);
    }
    if (o.viscCheck > 0)
        std::printf("VISC_CHECK sweeps_ref=%d error_max_m_s=%.4e speed_max_m_s=%.4e error_over_speed=%.4e abs_tol=%g rel_tol=%g\n", o.viscCheck,
                    w3.viscosityCheckError, w3.viscosityCheckSpeed, w3.viscosityCheckSpeed > 0 ? w3.viscosityCheckError / w3.viscosityCheckSpeed : 0.0,
                    w3.params.viscosityAbsTol, w3.params.viscosityRelTol);
    if (o.hash) {   // FNV-1a over the particles (positions, velocities) and the grid (u, v, w, pressure) at the end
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
    const double nuWater = 1.0e-6;
    if (!o.tg.empty() && tgT.size() >= 3) {
        // fit ln E (and ln A^2) against t over the frames from the start while the pattern keeps its shape
        std::size_t m = 0;
        while (m < tgT.size() && tgShape[m] >= (double)o.tgShapeMin) ++m;
        auto slope = [&](const std::vector<double>& y, bool square) {
            double st = 0, sy = 0, stt = 0, sty = 0; std::size_t c = 0;
            for (std::size_t i = 0; i < m; ++i) {
                const double v = square ? y[i] * y[i] : y[i];
                if (!(v > 0)) continue;
                const double ly = std::log(v);
                st += tgT[i]; sy += ly; stt += tgT[i] * tgT[i]; sty += tgT[i] * ly; ++c;
            }
            const double d = c * stt - st * st;
            return (c >= 2 && d > 0) ? (c * sty - st * sy) / d : 0.0;
        };
        const double k2 = 4.0 * (tgPi / tgA) * (tgPi / tgA);   // energy rate = k2 x nu
        const double nuE = -slope(tgE, false) / k2, nuA = -slope(tgAmp, true) / k2;
        double rise = 0.0;
        for (double e : tgE) rise = std::max(rise, e / std::max(1e-30, tgE[0]) - 1.0);
        std::printf("TG cells=%g U=%g a_mm=%.1f cell_mm=%.2f dt_max_s=%.5f apic=%d flip_blend=%.3f viscosity_set_x=%.3f visc_slip=%d frames_fit=%zu fit_to_s=%.3f"
                    " shape_last=%.4f energy_last_over_start=%.6f nu_eff_over_water=%.4f nu_eff_mode_over_water=%.4f nu_numerical_over_water=%.4f"
                    " energy_rise_max=%.6f water_energy_last_over_start=%.6f backend=\"%s\"\n",
                    tgCells, tgU, 1000.0 * tgA, 1000.0 * w3.dx, cfg.dtMax, w3.params.useAPIC ? 1 : 0, w3.params.flipBlend, w3.params.viscosity / nuWater,
                    w3.params.viscositySlipWalls ? 1 : 0, m, m > 0 ? tgT[m - 1] : 0.0, tgShape.back(), tgE.back() / std::max(1e-30, tgE[0]), nuE / nuWater, nuA / nuWater,
                    (nuE - w3.params.viscosity) / nuWater, rise, std::exp(-k2 * nuWater * (tgT.back() - tgT[0])), st.backendName);
    }
    if (!o.vortex.empty() && o.tg.empty() && vxT.size() >= 2) {
        float vx = 0, vy = 0, vr = 0, vu = 0;
        std::sscanf(o.vortex.c_str(), "%f,%f,%f,%f", &vx, &vy, &vr, &vu);
        const double R = 0.001 * vr, T = vxT.back() - vxT[0], rho = vxE.back() / std::max(1e-30, vxE[0]);
        // Taylor's vortex: E(t) / E(0) = (t0 / (t0 + t))^2, t0 = R^2 / (2 nu)
        const double t0 = (rho > 0 && rho < 1) ? T / (1.0 / std::sqrt(rho) - 1.0) : 1e30;
        const double nuEff = R * R / (2.0 * t0);
        auto expect = [&](double nu) { const double a = R * R / (2.0 * nu); return (a / (a + T)) * (a / (a + T)); };
        std::printf("VORTEX window=3R R_mm=%g U=%g carried_m_s=%.5f time_s=%.3f energy_start_J=%.6e energy_end_J=%.6e energy_ratio=%.5f water_ratio=%.5f set_ratio=%.5f nu_eff_over_water=%.3f\n",
                    vr, vu, vortexBaseFor(flow, o, inletMean), T, vxE[0], vxE.back(), rho, expect(nuWater), expect(w3.params.viscosity), nuEff / nuWater);
    }
    if (wantCuda && !st.cudaEnabled) { std::fprintf(stderr, "the CUDA backend was requested but did not run (%s)\n", st.backendName); return 3; }
    return runStopped ? 3 : 0;
}
