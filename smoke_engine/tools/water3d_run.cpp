// Water3DRun: a run of the 3D water solver from the command line, with no window and no desktop session (plan
// step 7 of the 22 Nov work order, 2026-11-22).  It works over plain SSH while the screen is locked.
//
//   build/Water3DRun --scene tap10|glass|channel --time S --fps F --out DIR [options]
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
//   pictures/frame_NNNNNN.png  a side view through the depth (no OpenGL): top panel the water's depth fraction,
//                bottom panel its mean speed (0 .. --picture-speed-max m/s, colours navy, cyan, yellow, red);
//                solids grey, tank walls dark; --pictures 0 to switch off
//
// State file, version 1 (a simple raw format for checks and hand-over; NOT the final Houdini format, step 15):
//   little-endian, a 128-byte header then `count` records of 6 float32: x y z (m, tank coordinates: metres from
//   the inner corner of the walls, x along the width, y up, z the depth) and u v w (m/s).  Liquid particles only.
//   header: char magic[8] "W3DSTATE" | u32 version | u32 header bytes (128) | u64 count | i32 frame |
//           i32 nx ny nz (grid cells, walls included) | u32 floats per particle (6) | u32 flags (bit 0: two-phase
//           run, air particles left out) | f64 time (s) | f64 frame time k x interval (s) | f64 frame interval (s) |
//           f64 particle volume (m^3) | f32 cell size (m) | f32 tank interior W H D (m) | f32 tank origin in grid
//           metres x y z (grid = tank + origin) | 20 reserved bytes (0)
//   bytes per frame = 128 + 24 x particles.
//
// Checks (tools/check_all.sh): --verify-state 1 reads every state file back and compares it with the particles;
// the summary line "RUN ..." carries the largest frame time error.  --break NAME puts in a deliberate error
// for the gate's audit rows: frame_late (frames at the first step past the frame time), state_io (the writer
// stores v where w belongs), frame_emitter (the nozzle is rebuilt at every frame), setup (flow rate +10 %, a
// mis-copied constant), no_push (channel: particles not pushed out of the plates), no_extend (empty cut cells
// are zero-pressure holes).
//
// Channel (reports/scene-specification-pipe-2026-11-22.md): closed box 300 x 100 x 100 mm, 2 mm cells, three
// slanted full-depth plates (Water3DSetup::channelPlates), full of water (--fill-mm H for a free surface at H
// mm instead), gravity on, no inlet, outlet or ink (steps 8, 9).  --push-speed U starts the water in one big
// eddy along the channel (stream function sin(pi x/W) sin(pi y/H), U = the largest speed, along the floor in
// +x), which drives it over and against the plates.  Every frame counts particles inside a plate (deeper than
// 0.1 cell); --track 1 follows every particle (an id in `age`) and counts the ones that changed sides of a
// plate between two frames while in its shadow (along the plate, short of the last 2 cells at the tip).

#include "src/water3d_setup.h"
#include "Sim/mac_water3d.h"
#include "UI/panels.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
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
    uint32_t version = 1;
    uint32_t headerBytes = 128;
    uint64_t count = 0;
    int32_t frame = 0;
    int32_t nx = 0, ny = 0, nz = 0;
    uint32_t floatsPerParticle = 6;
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
    if (h.version != 1 || h.headerBytes != 128 || h.floatsPerParticle != 6) { std::fclose(f); err = "unknown version"; return false; }
    rec.assign((std::size_t)h.count * 6, 0.0f);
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
    std::string brk;
    bool quiet = false;
    std::string read;
};

void usage() {
    std::printf(
        "Water3DRun: a run of the 3D water solver with no window, frames at exact simulated times (plan step 7).\n"
        "  --scene tap10|glass|channel   tap10: the gate's tap pour (10 cm tank, 2 mm cells, 8 mm nozzle, 0.05 L/s);\n"
        "                                glass: the same tank with the viewer's glass and 0.03 L/s;\n"
        "                                channel: step 6's channel with three plates, full of water\n"
        "  --time S (1)  --fps F (30)  --out DIR (required)  --backend cuda|cpu (cuda)\n"
        "  --frame-ms MS   the frame interval as the viewer's bake holds it (float milliseconds: 1000/30 is 33.333332 ms,\n"
        "                  so its frame k is at k x 33.333332 ms, not k / 30 s); instead of --fps, to repeat a bake\n"
        "  --state 0|1 (1)  --state-every N (1)  --pictures 0|1 (1)  --picture-scale PX  --picture-speed-max M/S\n"
        "  --set NAME=VALUE   a viewer start option without VIZIOR_WATER3D_ (repeatable), also EMITTER_STOP=S\n"
        "  --dt-max S  --cfl C  --dt-min S   the viewer's time step settings (0.02, 0.9, 0.001)\n"
        "  channel: --fill-mm H (full)  --push-speed M/S (0)  --track 0|1 (0)  --diag 1 (where the particles in a plate and the fast ones are)  --plates 0 (empty box)\n"
        "  --verify-state 1  --break frame_late|state_io|frame_emitter|setup|no_push|no_extend  --quiet 1\n"
        "  --read FILE   print the header of a state file and exit\n");
}

bool parse(int argc, char** argv, Options& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") { usage(); std::exit(0); }
        else if (a == "--scene") o.scene = val();
        else if (a == "--time") o.seconds = std::atof(val().c_str());
        else if (a == "--fps") o.fps = std::atof(val().c_str());
        else if (a == "--frame-ms") o.frameMs = (float)std::atof(val().c_str());
        else if (a == "--out") o.out = val();
        else if (a == "--backend") o.backend = val();
        else if (a == "--state") o.state = std::atoi(val().c_str()) != 0;
        else if (a == "--state-every") o.stateEvery = std::max(1, std::atoi(val().c_str()));
        else if (a == "--pictures") o.pictures = std::atoi(val().c_str()) != 0;
        else if (a == "--picture-scale") o.pictureScale = std::max(1, std::atoi(val().c_str()));
        else if (a == "--picture-speed-max") o.pictureSpeedMax = (float)std::atof(val().c_str());
        else if (a == "--verify-state") o.verifyState = std::atoi(val().c_str()) != 0;
        else if (a == "--set") {
            const std::string kv = val();
            const std::size_t eq = kv.find('=');
            if (eq == std::string::npos) { std::fprintf(stderr, "--set wants NAME=VALUE\n"); return false; }
            o.sets.push_back({kv.substr(0, eq), kv.substr(eq + 1)});
        }
        else if (a == "--dt-max") o.dtMax = (float)std::atof(val().c_str());
        else if (a == "--cfl") o.cfl = (float)std::atof(val().c_str());
        else if (a == "--dt-min") o.dtMin = (float)std::atof(val().c_str());
        else if (a == "--fill-mm") o.fillMM = (float)std::atof(val().c_str());
        else if (a == "--push-speed") o.pushSpeed = (float)std::atof(val().c_str());
        else if (a == "--track") o.track = std::atoi(val().c_str()) != 0;
        else if (a == "--diag") o.diag = std::atoi(val().c_str()) != 0;
        else if (a == "--plates") o.plates = std::atoi(val().c_str()) != 0;
        else if (a == "--break") o.brk = val();
        else if (a == "--quiet") o.quiet = std::atoi(val().c_str()) != 0;
        else if (a == "--read") o.read = val();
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
        m = {{"TANK", "0.3,0.1,0.1"}, {"CELL_MM", "2"}};
    } else {
        return false;
    }
    return true;
}

struct PlateCount {
    long long inside = 0;      // particles deeper than 0.1 cell inside a plate (this frame)
    long long crossings = 0;   // id changed sides in the plate's shadow since the last frame
};

float plateSdf(const Water3DSetup::ChannelPlate& p, float x, float y) {
    const float mid = 0.5f * (p.length - Water3DSetup::kChannelPlateWallOverlap);
    const float half = 0.5f * (p.length + Water3DSetup::kChannelPlateWallOverlap);
    const float rx = x - (p.foot.x + mid * p.dir.x), ry = y - (p.foot.y + mid * p.dir.y);
    const float s = rx * p.dir.x + ry * p.dir.y, q = rx * p.normal.x + ry * p.normal.y;
    return std::max(std::fabs(s) - half, std::fabs(q) - p.halfThickness);
}

}  // namespace

int main(int argc, char** argv) {
    Options o;
    if (!parse(argc, argv, o)) return 2;
    if (!o.read.empty()) {
        StateHeader h; std::vector<float> rec; std::string err;
        if (!readState(o.read, h, rec, err)) { std::fprintf(stderr, "%s: %s\n", o.read.c_str(), err.c_str()); return 1; }
        std::printf("state version=%u count=%llu frame=%d time=%.9f frame_time=%.9f interval=%.9f grid=%dx%dx%d cell=%g m tank=%g,%g,%g m origin=%g,%g,%g particle_volume=%g m^3 flags=%u\n",
                    h.version, (unsigned long long)h.count, h.frame, h.time, h.frameTime, h.frameInterval, h.nx, h.ny, h.nz, h.cellSize,
                    h.tank[0], h.tank[1], h.tank[2], h.origin[0], h.origin[1], h.origin[2], h.particleVolume, h.flags);
        if (h.count > 0) std::printf("first x=%g y=%g z=%g u=%g v=%g w=%g\n", rec[0], rec[1], rec[2], rec[3], rec[4], rec[5]);
        return 0;
    }
    if (o.out.empty() || !(o.fps > 0.0) || !(o.seconds >= 0.0)) { usage(); return 2; }
    std::map<std::string, std::string> opts;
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
    if (o.brk == "setup" && opts.count("EMITTER_LPS")) {   // deliberate error: a mis-copied flow rate (+10 %)
        opts["EMITTER_LPS"] = std::to_string(1.1 * std::atof(opts["EMITTER_LPS"].c_str()));
    }
    const bool channel = (o.scene == "channel");

    // ---- set up exactly as the viewer's bake of the workspace as set up
    UI::Settings cfg;
    Water3DSetup::applyStartOptions(cfg, [&](const char* n) -> const char* {
        auto it = opts.find(n);
        return it == opts.end() ? nullptr : it->second.c_str();
    });
    cfg.water3DBackendMode = (o.backend == "cpu") ? 1 : 2;
    if (o.dtMax > 0.0f) cfg.dtMax = o.dtMax;
    if (o.cfl > 0.0f) cfg.cfl = o.cfl;
    if (o.dtMin >= 0.0f) cfg.dtMin = o.dtMin;
    cfg.water3DMaxParticles = std::clamp(cfg.water3DMaxParticles, 10000, 50000000);   // as the viewer's panels do
    MACWater3D w3(1, 1, 1, 1.0f, Water3DSetup::kDtInitial);
    if (o.brk == "no_push") w3.solidTest.noPush = true;
    if (o.brk == "no_extend") w3.solidTest.noLiquidExtend = true;
    Water3DSetup::startAsSetUp(w3, cfg);

    const Vec3 tank = w3.tankInterior();
    const Vec3 origin = w3.tankOrigin();
    std::vector<Water3DSetup::ChannelPlate> plates;
    if (channel) {
        if (o.plates) plates = Water3DSetup::channelPlates(tank);
        for (const auto& p : plates) w3.addSolid(Water3DSetup::channelPlateSolid(p, tank));
        w3.refreshSolids();
        const float fy = (o.fillMM > 0.0f) ? (origin.y + 0.001f * o.fillMM) / (w3.ny * w3.dx) : 1.0f;
        std::vector<Vec3> pos, vel;
        Water3DSetup::latticeBlock(w3, 1.0f, fy, 1.0f, pos, vel);
        if (o.pushSpeed != 0.0f) {
            const float pi = 3.14159265358979f;
            for (std::size_t n = 0; n < pos.size(); ++n) {
                const float x = pos[n].x - origin.x, y = pos[n].y - origin.y;
                vel[n].x = o.pushSpeed * std::sin(pi * x / tank.x) * std::cos(pi * y / tank.y);
                vel[n].y = -o.pushSpeed * (tank.y / tank.x) * std::cos(pi * x / tank.x) * std::sin(pi * y / tank.y);
            }
        }
        Water3DSetup::raiseParticleCap(w3, cfg, (int)std::min<std::size_t>(pos.size() + pos.size() / 4, (std::size_t)50000000));
        w3.addParticlesDirect(pos, vel);
    }

    Water3DSetup::FrameClock clock;
    // Frame k at exactly k x frameInterval (double): 1 / fps, or the bake's float milliseconds (--frame-ms).
    clock.frameInterval = (o.frameMs > 0.0f) ? 0.001 * (double)o.frameMs : 1.0 / o.fps;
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
    const int scale = o.pictureScale > 0 ? o.pictureScale : std::max(1, 320 / std::max(w3.nx, w3.ny));
    const float speedMax = o.pictureSpeedMax > 0.0f ? o.pictureSpeedMax : (channel ? std::max(0.01f, 2.0f * std::fabs(o.pushSpeed)) : 1.5f);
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
               << (channel ? " in_plates crossings" : "") << "\n";
    }
    double maxTimeError = 0.0;
    long long stateFiles = 0, stateBytes = 0, stateFailed = 0, pictureBytes = 0, pictureFiles = 0;
    long long maxInPlates = 0, totalCrossings = 0;
    double maxRmsChannel = 0.0, maxSpeedChannel = 0.0;
    long long nFirst = -1, nMin = 0, nMax = 0;
    const float kIdBase = 1048576.0f;   // ids >= 2^20: the solver's age += dt (dt <= 0.02 s) rounds away
    std::vector<float> idSide;          // per id and plate: last q / last s (packed 2 per plate)
    std::vector<uint8_t> idSeen;
    long long nextId = 0, duplicateIds = 0;
    std::vector<float> rec;
    std::vector<unsigned char> img;
    const auto wall0 = std::chrono::steady_clock::now();
    std::string backendName;

    auto takeFrame = [&](int k) {
        w3.syncHostParticles();
        if (backendName.empty()) backendName = w3.stats().backendName;
        const double t = w3.simulatedTime();
        const double err = t - clock.frameTime(k);
        maxTimeError = std::max(maxTimeError, std::fabs(err));
        rec.clear();
        double ke = 0.0, sumSq = 0.0, cx = 0.0, cy = 0.0, cz = 0.0;
        float vmax = 0.0f;
        std::vector<float> colN, colV;
        if (o.pictures) { colN.assign((std::size_t)w3.nx * w3.ny, 0.0f); colV.assign((std::size_t)w3.nx * w3.ny, 0.0f); }
        PlateCount pc;
        // --diag: particles inside a plate (per plate: count, deepest, along-plate position) and particles faster
        // than 5 x the push speed (distance to the nearest plate and to the nearest box wall, in cells)
        long long dIn[3] = {0, 0, 0}; float dDeep[3] = {0, 0, 0}; double dS[3] = {0, 0, 0};
        long long dInSeenOutside = 0;   // inside the exact plate but outside it as the solver sees it (node SDF)
        long long dFast = 0, dFastNearPlate = 0, dFastNearWall = 0; float dFastMax = 0.0f; float dFastPos[3] = {0, 0, 0}; float dFastPlate = 0.0f;
        const float fastSpeed = 5.0f * std::max(0.01f, std::fabs(o.pushSpeed));
        std::vector<uint8_t> seenNow;
        if (o.track) seenNow.assign(idSeen.size(), 0);
        for (MACWater3D::Particle& p : w3.particles) {
            if (p.age < 0.0f || p.phase == MACWater3D::kPhaseAir) continue;
            const float x = p.x - origin.x, y = p.y - origin.y, z = p.z - origin.z;
            rec.insert(rec.end(), {x, y, z, p.u, p.v, o.brk == "state_io" ? p.v : p.w});
            const double s2 = (double)p.u * p.u + (double)p.v * p.v + (double)p.w * p.w;
            sumSq += s2; vmax = std::max(vmax, (float)std::sqrt(s2));
            cx += x; cy += y; cz += z;
            if (o.pictures) {
                const int i = std::clamp((int)(p.x / w3.dx), 0, w3.nx - 1), j = std::clamp((int)(p.y / w3.dx), 0, w3.ny - 1);
                colN[(std::size_t)i + (std::size_t)w3.nx * j] += 1.0f;
                colV[(std::size_t)i + (std::size_t)w3.nx * j] += (float)std::sqrt(s2);
            }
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
                if (o.diag && std::sqrt(s2) > fastSpeed) {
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
                    if (id >= 0 && id < (long long)seenNow.size() && seenNow[(std::size_t)id]) { ++duplicateIds; id = -1; }
                    if (id < 0) {
                        id = nextId++;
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
                                std::fabs(qq) >= pl.halfThickness && std::fabs(qPrev) >= pl.halfThickness && (qq > 0.0f) != (qPrev > 0.0f))
                                ++pc.crossings;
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
        if (o.track) w3.hostParticlesEdited();   // the ids go back to the device
        if (o.diag && channel) {
            std::printf("DIAG frame=%d in_plate A=%lld(deepest %.2f cells, mean s %.1f mm) B=%lld(%.2f, %.1f) C=%lld(%.2f, %.1f) "
                        "solver_sees_outside=%lld fast(>%.3g m/s)=%lld near_plate=%lld near_wall=%lld fastest=%.3f m/s at x=%.1f y=%.1f z=%.1f mm, %.2f cells from a plate\n",
                        k, dIn[0], dDeep[0], dIn[0] ? 1000.0 * dS[0] / dIn[0] : 0.0, dIn[1], dDeep[1], dIn[1] ? 1000.0 * dS[1] / dIn[1] : 0.0,
                        dIn[2], dDeep[2], dIn[2] ? 1000.0 * dS[2] / dIn[2] : 0.0, dInSeenOutside, fastSpeed, dFast, dFastNearPlate, dFastNearWall, dFastMax,
                        1000.0f * dFastPos[0], 1000.0f * dFastPos[1], 1000.0f * dFastPos[2], dFastPlate);
        }
        const long long n = (long long)(rec.size() / 6);
        if (nFirst < 0) { nFirst = nMin = nMax = n; }
        nMin = std::min(nMin, n); nMax = std::max(nMax, n);
        ke = 0.5 * w3.particleMass() * sumSq;
        const double rms = n > 0 ? std::sqrt(sumSq / n) : 0.0;
        if (n > 0) { cx /= n; cy /= n; cz /= n; }
        if (k == 0 && clock.startLitres == 0.0) clock.startLitres = 1000.0 * n * w3.particleVolume();
        if (channel) {
            maxInPlates = std::max(maxInPlates, pc.inside);
            totalCrossings += pc.crossings;
            if (k > 0) { maxRmsChannel = std::max(maxRmsChannel, rms); maxSpeedChannel = std::max(maxSpeedChannel, (double)vmax); }
        }

        // state file
        if (o.state && k % o.stateEvery == 0) {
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
                    const float want[6] = {p.x - origin.x, p.y - origin.y, p.z - origin.z, p.u, p.v, p.w};
                    if (q + 6 > back.size() || std::memcmp(want, &back[q], sizeof(want)) != 0) ok = false;
                    q += 6;
                }
                ok = ok && q == back.size();
                if (!ok) { ++stateFailed; if (!o.quiet) std::printf("state_check frame=%d FAIL %s\n", k, why.c_str()); }
            }
        }

        // picture: side view through the depth
        if (o.pictures) {
            if (k == 0) buildSolidColumns();
            const int W = w3.nx * scale, H = w3.ny * scale * 2 + scale;
            img.assign((std::size_t)W * H * 3, 255);
            auto put = [&](int px, int py, int r, int g, int b) {
                unsigned char* d = &img[((std::size_t)py * W + px) * 3]; d[0] = (unsigned char)r; d[1] = (unsigned char)g; d[2] = (unsigned char)b;
            };
            for (int panel = 0; panel < 2; ++panel)
                for (int j = 0; j < w3.ny; ++j)
                    for (int i = 0; i < w3.nx; ++i) {
                        int r = 255, g = 255, b = 255;
                        const std::size_t c = (std::size_t)i + (std::size_t)w3.nx * j;
                        const bool wall = i < bt || i >= w3.nx - bt || j < bt || (!w3.params.openTop && j >= w3.ny - bt);
                        if (wall) { r = g = b = 60; }
                        else {
                            if (panel == 0) {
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
        if (channel) frames << " " << pc.inside << " " << pc.crossings;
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
            job << "Channel plates: " << plates.size() << " (" << (o.fillMM > 0 ? "filled to " + std::to_string(o.fillMM) + " mm" : std::string("full"))
                << ", push " << o.pushSpeed << " m/s)\n";
        }
        if (!o.brk.empty()) job << "DELIBERATE ERROR: " << o.brk << "\n";
        job << Water3DSetup::manifestSetUpLines(w3, cfg, clock);
        job << "State files: " << (o.state ? "state/state_NNNNNN.w3d every " + std::to_string(o.stateEvery) + " frame(s), raw format v1 (see tools/water3d_run.cpp)" : std::string("off")) << "\n";
        job << "Pictures: " << (o.pictures ? "pictures/frame_NNNNNN.png, side view through the depth, speed panel 0.." + std::to_string(speedMax) + " m/s" : std::string("off")) << "\n";
        std::ofstream units(out / "units.txt", std::ios::trunc);
        units << Water3DSetup::unitsRecordText(w3, cfg, clock, caller);
    }

    while (clock.nextFrame < clock.totalFrames) {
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
        if (stepped) continue;
        takeFrame(clock.nextFrame);
        clock.frameTaken();
    }
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
    const double simT = w3.simulatedTime();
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
    std::printf("RUN scene=%s backend=\"%s\" frames=%d sim_s=%.6f steps=%lld wall_s=%.2f sim_per_wall=%.4f max_time_error_s=%.3e "
                "particles_first=%lld particles_min=%lld particles_max=%lld state_files=%lld state_bytes_per_frame=%lld state_failed=%lld "
                "picture_bytes_per_frame=%lld set_by=%d,%d,%d,%d,%d delivered_L=%.6f requested_L=%.6f\n",
                o.scene.c_str(), st.backendName, clock.nextFrame, simT, clock.stepsTotal, wall, wall > 0 ? simT / wall : 0.0, maxTimeError,
                nFirst, nMin, nMax, stateFiles, stateFiles > 0 ? stateBytes / stateFiles : 0LL, stateFailed,
                pictureFiles > 0 ? pictureBytes / pictureFiles : 0LL, clock.setBy[0], clock.setBy[1], clock.setBy[2], clock.setBy[3], clock.setBy[4],
                w3.emitterCount() > 0 ? 1000.0 * w3.emitterReport(0).delivered : 0.0, w3.emitterCount() > 0 ? 1000.0 * w3.emitterReport(0).requested : 0.0);
    if (channel)
        std::printf("CHANNEL max_rms_m_s=%.6f max_speed_m_s=%.6f max_in_plates=%lld crossings=%lld duplicate_ids=%lld tracked=%d particles_first=%lld particles_last_min_max=%lld,%lld\n",
                    maxRmsChannel, maxSpeedChannel, maxInPlates, totalCrossings, duplicateIds, o.track ? 1 : 0, nFirst, nMin, nMax);
    if (wantCuda && !st.cudaEnabled) { std::fprintf(stderr, "the CUDA backend was requested but did not run (%s)\n", st.backendName); return 3; }
    return 0;
}
