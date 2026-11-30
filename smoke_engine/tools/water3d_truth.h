#pragma once
// Ground truth of a command-line run (plan step 15, 2026-11-26): the files Water3DRun --truth writes so that the
// renderer (Houdini, step 16) can load a run and the training code can read it as labels.  Included once by
// tools/water3d_run.cpp.  No library: arrays are NumPy .npy files (format 1.0, little-endian, C order) that
// numpy.load reads directly (also Houdini's Python), records are JSON.
//
// Layout of OUT/truth/ (every part switchable with --truth LIST; nothing is written without --truth):
//   run.json                the parameters file: everything to rerun and to label the run (written at the start,
//                           rewritten at the end with the files and their sizes; "complete": true once finished)
//   frames.jsonl            one JSON object per frame (time, steps, particles, delivered volume, ...)
//   grid/                   once per run: sdf_node.npy, sdf_cell.npy, open_u/v/w.npy, open_cell.npy, solid_NN_name.obj
//   frames/NNNNNN/          per frame: u.npy v.npy w.npy (MAC faces), vel_cc.npy (cell centres), pressure.npy (Pa),
//                           ink.npy + count.npy (ink per cell and particles per cell), flags.npy
// Arrays are indexed [k][j][i] (z slowest, x fastest: the solver's own memory order, numpy shape (nz, ny, nx));
// the u faces have nx + 1 entries along x, v ny + 1 along y, w nz + 1 along z.  Cell (i, j, k) spans
// [i dx, (i + 1) dx] x ... in GRID metres (walls included); tank metres = grid metres - origin (run.json "grid").
// The full description is in run.json ("arrays") and in the step-15 report.

#include "Sim/mac_water3d.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace truth {

// ---------------------------------------------------------------- .npy
inline std::string npyHeader(const char* descr, const std::vector<std::size_t>& shape) {
    std::string d = std::string("{'descr': '") + descr + "', 'fortran_order': False, 'shape': (";
    for (std::size_t i = 0; i < shape.size(); ++i) d += (i ? ", " : "") + std::to_string(shape[i]);
    if (shape.size() == 1) d += ",";
    d += "), }";
    const std::size_t total = 10 + d.size() + 1;
    d.append((64 - total % 64) % 64, ' ');
    d += '\n';
    std::string h("\x93NUMPY", 6);
    h += (char)1; h += (char)0;
    h += (char)(d.size() & 0xff); h += (char)((d.size() >> 8) & 0xff);
    return h + d;
}

inline std::size_t itemSize(const std::string& descr) {
    if (descr == "<f4" || descr == "<i4" || descr == "<u4") return 4;
    if (descr == "<u2" || descr == "<f2") return 2;
    if (descr == "|u1" || descr == "|i1") return 1;
    if (descr == "<f8") return 8;
    return 0;
}

// Writes one array; returns the file's size in bytes (0 on error).
inline long long writeNpy(const std::filesystem::path& path, const char* descr, const std::vector<std::size_t>& shape,
                          const void* data, std::size_t bytes) {
    std::size_t n = 1;
    for (std::size_t s : shape) n *= s;
    if (n * itemSize(descr) != bytes) { std::fprintf(stderr, "npy %s: %zu bytes for %zu items of %s\n", path.string().c_str(), bytes, n, descr); return 0; }
    const std::string h = npyHeader(descr, shape);
    FILE* f = std::fopen(path.string().c_str(), "wb");
    if (!f) return 0;
    bool ok = std::fwrite(h.data(), 1, h.size(), f) == h.size();
    if (bytes > 0) ok = ok && std::fwrite(data, 1, bytes, f) == bytes;
    ok = (std::fclose(f) == 0) && ok;
    return ok ? (long long)(h.size() + bytes) : 0;
}

struct NpyArray {
    std::string descr;
    std::vector<std::size_t> shape;
    std::vector<unsigned char> data;
    std::size_t count() const { std::size_t n = 1; for (std::size_t s : shape) n *= s; return n; }
    const float* f32() const { return reinterpret_cast<const float*>(data.data()); }
};

inline bool readNpy(const std::filesystem::path& path, NpyArray& a, std::string& err) {
    FILE* f = std::fopen(path.string().c_str(), "rb");
    if (!f) { err = "cannot open"; return false; }
    unsigned char pre[10];
    if (std::fread(pre, 1, 10, f) != 10 || std::memcmp(pre, "\x93NUMPY", 6) != 0 || pre[6] != 1) { std::fclose(f); err = "not npy 1.0"; return false; }
    const std::size_t hl = (std::size_t)pre[8] | ((std::size_t)pre[9] << 8);
    std::string h(hl, '\0');
    if (std::fread(&h[0], 1, hl, f) != hl) { std::fclose(f); err = "short header"; return false; }
    auto field = [&](const char* key) -> std::string {
        const std::size_t p = h.find(key);
        return p == std::string::npos ? std::string() : h.substr(p + std::strlen(key));
    };
    std::string ds = field("'descr': '");
    a.descr = ds.substr(0, ds.find('\''));
    if (field("'fortran_order': ").compare(0, 5, "False") != 0) { std::fclose(f); err = "fortran order"; return false; }
    std::string ss = field("'shape': (");
    ss = ss.substr(0, ss.find(')'));
    a.shape.clear();
    for (std::size_t p = 0; p < ss.size();) {
        while (p < ss.size() && (ss[p] == ' ' || ss[p] == ',')) ++p;
        if (p >= ss.size()) break;
        a.shape.push_back((std::size_t)std::strtoull(ss.c_str() + p, nullptr, 10));
        while (p < ss.size() && ss[p] != ',') ++p;
    }
    const std::size_t bytes = a.count() * itemSize(a.descr);
    if (itemSize(a.descr) == 0) { std::fclose(f); err = "unknown dtype " + a.descr; return false; }
    a.data.assign(bytes, 0);
    const bool ok = bytes == 0 || std::fread(a.data.data(), 1, bytes, f) == bytes;
    char extra;
    const bool atEnd = std::fread(&extra, 1, 1, f) == 0;
    std::fclose(f);
    if (!ok) { err = "file shorter than its shape"; return false; }
    if (!atEnd) { err = "file longer than its shape"; return false; }
    return true;
}

// ---------------------------------------------------------------- JSON (a small value tree, numbers kept as text)
struct J {
    enum class T { Null, Bool, Num, Str, Arr, Obj } t = T::Null;
    bool b = false;
    std::string s;   // string, or the number's text
    std::vector<J> a;
    std::vector<std::pair<std::string, J>> o;

    static J null() { return J(); }
    static J boolean(bool v) { J j; j.t = T::Bool; j.b = v; return j; }
    static J str(const std::string& v) { J j; j.t = T::Str; j.s = v; return j; }
    static J raw(const std::string& text) { J j; j.t = T::Num; j.s = text; return j; }
    static J num(double v, int digits = 17) {
        if (!std::isfinite(v)) return J();
        char buf[40];
        std::snprintf(buf, sizeof(buf), "%.*g", digits, v);
        return raw(buf);
    }
    static J f32(float v) { return num((double)v, 9); }   // round-trips a float exactly
    static J integer(long long v) { return raw(std::to_string(v)); }
    static J arr() { J j; j.t = T::Arr; return j; }
    static J obj() { J j; j.t = T::Obj; return j; }
    J& set(const std::string& k, const J& v) {
        for (auto& kv : o) if (kv.first == k) { kv.second = v; return *this; }
        o.emplace_back(k, v);
        return *this;
    }
    J& push(const J& v) { a.push_back(v); return *this; }
    const J* get(const std::string& k) const {
        for (const auto& kv : o) if (kv.first == k) return &kv.second;
        return nullptr;
    }
    double number() const { return t == T::Num ? std::strtod(s.c_str(), nullptr) : (t == T::Bool ? (b ? 1.0 : 0.0) : 0.0); }
};

inline J vec3(const MACWater3D::Vec3& v) { J a = J::arr(); a.push(J::f32(v.x)).push(J::f32(v.y)).push(J::f32(v.z)); return a; }
inline J f32arr(const float* v, int n) { J a = J::arr(); for (int i = 0; i < n; ++i) a.push(J::f32(v[i])); return a; }

inline void escape(std::string& out, const std::string& s) {
    out += '"';
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\t': out += "\\t"; break;
            case '\r': out += "\\r"; break;
            default:
                if ((unsigned char)c < 0x20) { char b[8]; std::snprintf(b, sizeof(b), "\\u%04x", (unsigned)c); out += b; }
                else out += c;
        }
    }
    out += '"';
}

// Pretty print: objects one key per line; arrays of plain values on one line.
inline void dump(std::string& out, const J& j, int indent = 0) {
    switch (j.t) {
        case J::T::Null: out += "null"; return;
        case J::T::Bool: out += j.b ? "true" : "false"; return;
        case J::T::Num: out += j.s; return;
        case J::T::Str: escape(out, j.s); return;
        case J::T::Arr: {
            bool flat = true;
            for (const J& e : j.a) if (e.t == J::T::Arr || e.t == J::T::Obj) flat = false;
            out += '[';
            for (std::size_t i = 0; i < j.a.size(); ++i) {
                if (i) out += flat ? ", " : ",";
                if (!flat) { out += '\n'; out.append((std::size_t)indent + 2, ' '); }
                dump(out, j.a[i], indent + 2);
            }
            if (!flat && !j.a.empty()) { out += '\n'; out.append((std::size_t)indent, ' '); }
            out += ']';
            return;
        }
        case J::T::Obj: {
            out += '{';
            for (std::size_t i = 0; i < j.o.size(); ++i) {
                if (i) out += ',';
                out += '\n'; out.append((std::size_t)indent + 2, ' ');
                escape(out, j.o[i].first);
                out += ": ";
                dump(out, j.o[i].second, indent + 2);
            }
            if (!j.o.empty()) { out += '\n'; out.append((std::size_t)indent, ' '); }
            out += '}';
            return;
        }
    }
}
inline std::string dumpLine(const J& j) {   // one line (frames.jsonl)
    std::string s;
    dump(s, j, 0);
    std::string o;
    o.reserve(s.size());
    bool inStr = false;
    for (std::size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (c == '"' && (i == 0 || s[i - 1] != '\\')) inStr = !inStr;
        if (!inStr && c == '\n') { while (i + 1 < s.size() && s[i + 1] == ' ') ++i; if (!o.empty() && o.back() != '{' && o.back() != '[') o += ' '; continue; }
        o += c;
    }
    return o;
}

struct JParser {
    const std::string& s;
    std::size_t p = 0;
    bool ok = true;
    explicit JParser(const std::string& text) : s(text) {}
    void ws() { while (p < s.size() && (s[p] == ' ' || s[p] == '\n' || s[p] == '\r' || s[p] == '\t')) ++p; }
    std::string str() {
        std::string r;
        if (s[p] != '"') { ok = false; return r; }
        ++p;
        while (p < s.size() && s[p] != '"') {
            if (s[p] == '\\' && p + 1 < s.size()) {
                const char e = s[++p];
                if (e == 'n') r += '\n'; else if (e == 't') r += '\t'; else if (e == 'r') r += '\r';
                else if (e == 'u' && p + 4 < s.size()) { r += (char)std::strtol(s.substr(p + 1, 4).c_str(), nullptr, 16); p += 4; }
                else r += e;
                ++p;
            } else r += s[p++];
        }
        if (p >= s.size()) { ok = false; return r; }
        ++p;
        return r;
    }
    J value() {
        ws();
        if (p >= s.size()) { ok = false; return J(); }
        const char c = s[p];
        if (c == '{') {
            ++p; J j = J::obj(); ws();
            if (p < s.size() && s[p] == '}') { ++p; return j; }
            while (ok) {
                ws(); std::string k = str(); ws();
                if (p >= s.size() || s[p] != ':') { ok = false; break; }
                ++p;
                j.o.emplace_back(k, value());
                ws();
                if (p < s.size() && s[p] == ',') { ++p; continue; }
                if (p < s.size() && s[p] == '}') { ++p; break; }
                ok = false;
            }
            return j;
        }
        if (c == '[') {
            ++p; J j = J::arr(); ws();
            if (p < s.size() && s[p] == ']') { ++p; return j; }
            while (ok) {
                j.a.push_back(value());
                ws();
                if (p < s.size() && s[p] == ',') { ++p; continue; }
                if (p < s.size() && s[p] == ']') { ++p; break; }
                ok = false;
            }
            return j;
        }
        if (c == '"') return J::str(str());
        if (s.compare(p, 4, "true") == 0) { p += 4; return J::boolean(true); }
        if (s.compare(p, 5, "false") == 0) { p += 5; return J::boolean(false); }
        if (s.compare(p, 4, "null") == 0) { p += 4; return J(); }
        const std::size_t q = p;
        while (p < s.size() && (std::isdigit((unsigned char)s[p]) || s[p] == '-' || s[p] == '+' || s[p] == '.' || s[p] == 'e' || s[p] == 'E')) ++p;
        if (p == q) { ok = false; return J(); }
        return J::raw(s.substr(q, p - q));
    }
};

inline bool parseJsonFile(const std::filesystem::path& path, J& out, std::string& err) {
    FILE* f = std::fopen(path.string().c_str(), "rb");
    if (!f) { err = "cannot open"; return false; }
    std::string text;
    char buf[65536];
    std::size_t n;
    while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) text.append(buf, n);
    std::fclose(f);
    JParser pr(text);
    out = pr.value();
    if (!pr.ok || out.t != J::T::Obj) { err = "not a JSON object (byte " + std::to_string(pr.p) + ")"; return false; }
    return true;
}

inline bool writeText(const std::filesystem::path& path, const std::string& text) {
    FILE* f = std::fopen(path.string().c_str(), "wb");
    if (!f) return false;
    const bool ok = std::fwrite(text.data(), 1, text.size(), f) == text.size();
    return (std::fclose(f) == 0) && ok;
}

// ---------------------------------------------------------------- every MACWater3D::Params field, by name
// The list must follow the struct (Sim/mac_water3d.h) field by field; ParamsMirror below fails to compile when a
// field was added or removed without this list (a bool added into existing padding would slip through: check the
// list when the struct changes).
#define W3D_TRUTH_PARAMS(X) \
    X(f, waterDissipation) X(f, gravity) X(f, velDamping) X(f, referenceBoxSize) X(f, gravityStepLimit) X(f, viscosity) \
    X(b, viscosityWallOnFace) X(b, viscositySlipWalls) X(f, frictionThetaMin) X(b, viscosityConverge) X(f, viscosityRelTol) \
    X(f, viscosityAbsTol) X(i, viscosityMaxIters) X(i, viscosityCheckSweeps) X(f, flipBlend) X(f, flipBlendRefTime) \
    X(f, pressureReflection) X(f, transferCompensation) X(b, pressureReflectionGravityMove) X(i, transferCompensationIters) X(b, transferCompensationGhosts) \
    X(f, transferCompensationCutCells) X(i, transferCompensationSurfaceBand) X(b, transferCompensationThinOnly) X(f, transferCompensationMaxShare) X(b, particlesToWalls) X(b, liquidSurfaceByFraction) X(b, wallGhostMirror) X(b, filmFloorPressure) X(b, filmFloorFriction) X(f, filmContactAngleDeg) X(f, rimSpillHeight) X(b, reseedAffine) X(b, viscosityPressurePredictor) \
    X(i, subgridModel) X(f, subgridConstant) X(f, subgridMaxCfl) \
    X(i, particlesPerCell) X(i, borderThickness) X(i, maxParticles) X(i, maskDilations) X(i, extrapolationIters) \
    X(i, pressureIters) X(i, pressureMGVCycles) X(i, pressureMGCoarseIters) X(i, diffuseIters) X(i, pressureSolverMode) \
    X(i, reseedRelaxIters) X(i, reseedInterval) X(f, pressureTol) X(f, pressureOmega) X(f, pressureMGOmega) \
    X(b, pressureMGKeepSurface) X(b, pressureFlexibleCG) X(f, pressureMGRelativeTol) X(f, diffuseOmega) \
    X(f, reseedRelaxStrength) X(b, openTop) X(b, liquidFillsBox) X(b, outletPlusX) X(b, useAPIC) X(b, freeSlipWalls) \
    X(b, ghostFluidSurface) X(b, densityProjection) X(f, densityRelaxTime) X(f, densityDeadBand) X(f, densityMaxError) \
    X(b, inflowParticlesToFace) X(b, densityCorrectsPositions) X(b, densityMeanWithOutlet) X(f, densityMeanOutletBand) \
    X(b, twoPhase) X(f, liquidDensity) X(f, airDensity) X(f, surfaceTension) X(f, twoPhaseParticleRadius) \
    X(f, twoPhaseEscapeRadius) X(b, twoPhaseBumping) X(f, twoPhaseCarveRadius) X(b, twoPhaseVolumeControl) \
    X(f, twoPhaseVolumeGain) X(f, twoPhaseVolumeRefDt) X(f, twoPhaseAirMaxSpeed) X(b, twoPhaseLiquidInterface) \
    X(b, twoPhaseLiquidFaces) X(b, twoPhasePhaseCoefficients) X(b, twoPhaseRefillLiquid) X(f, twoPhaseRefillClearance) \
    X(b, twoPhasePocketVolume) X(f, twoPhasePocketRelaxTime) X(f, twoPhasePocketMinCells) X(b, emitterCoveredInflow) \
    X(b, twoPhaseUseMultigrid) X(i, twoPhasePCGIters)

struct ParamsMirror {
#define W3D_TRUTH_MIRROR(t, n) decltype(MACWater3D::Params::n) n;
    W3D_TRUTH_PARAMS(W3D_TRUTH_MIRROR)
#undef W3D_TRUTH_MIRROR
};
static_assert(sizeof(ParamsMirror) == sizeof(MACWater3D::Params), "MACWater3D::Params changed: update W3D_TRUTH_PARAMS in tools/water3d_truth.h");

inline J paramsJson(const MACWater3D::Params& p) {
    J o = J::obj();
#define W3D_TRUTH_OUT_f(n) o.set(#n, J::f32(p.n));
#define W3D_TRUTH_OUT_i(n) o.set(#n, J::integer(p.n));
#define W3D_TRUTH_OUT_b(n) o.set(#n, J::boolean(p.n));
#define W3D_TRUTH_OUT(t, n) W3D_TRUTH_OUT_##t(n)
    W3D_TRUTH_PARAMS(W3D_TRUTH_OUT)
#undef W3D_TRUTH_OUT
#undef W3D_TRUTH_OUT_f
#undef W3D_TRUTH_OUT_i
#undef W3D_TRUTH_OUT_b
    return o;
}

// Sets every field the object holds; returns the number of fields whose value differed, names in `changed`.
inline int paramsFromJson(const J& o, MACWater3D::Params& p, std::string& changed, int& missing) {
    int diff = 0;
    missing = 0;
#define W3D_TRUTH_IN_f(n) { const J* v = o.get(#n); if (!v) ++missing; else { const float x = (float)std::strtod(v->s.c_str(), nullptr); if (std::memcmp(&x, &p.n, sizeof(float)) != 0) { ++diff; changed += std::string(changed.empty() ? "" : ",") + #n; } p.n = x; } }
#define W3D_TRUTH_IN_i(n) { const J* v = o.get(#n); if (!v) ++missing; else { const int x = (int)std::strtol(v->s.c_str(), nullptr, 10); if (x != p.n) { ++diff; changed += std::string(changed.empty() ? "" : ",") + #n; } p.n = x; } }
#define W3D_TRUTH_IN_b(n) { const J* v = o.get(#n); if (!v) ++missing; else { const bool x = v->b; if (x != p.n) { ++diff; changed += std::string(changed.empty() ? "" : ",") + #n; } p.n = x; } }
#define W3D_TRUTH_IN(t, n) W3D_TRUTH_IN_##t(n)
    W3D_TRUTH_PARAMS(W3D_TRUTH_IN)
#undef W3D_TRUTH_IN
#undef W3D_TRUTH_IN_f
#undef W3D_TRUTH_IN_i
#undef W3D_TRUTH_IN_b
    return diff;
}

// ---------------------------------------------------------------- float16 (round to nearest even)
inline uint16_t toHalf(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t e = (int32_t)((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (((x >> 23) & 0xff) == 0xff) return (uint16_t)(sign | 0x7c00u | (m ? 0x200u : 0u));   // inf / nan
    if (e >= 31) return (uint16_t)(sign | 0x7c00u);                                            // overflow: inf
    if (e <= 0) {                                                                                // subnormal or 0
        if (e < -10) return (uint16_t)sign;
        m |= 0x800000u;
        const int shift = 14 - e;
        uint32_t h = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1u))) ++h;
        return (uint16_t)(sign | h);
    }
    uint32_t h = ((uint32_t)e << 10) | (m >> 13);
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;   // may carry into the exponent (correct)
    return (uint16_t)(sign | h);
}
inline float fromHalf(uint16_t h) {
    const uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1f, m = h & 0x3ffu;
    float f;
    if (e == 0) f = std::ldexp((float)m, -24);
    else if (e == 31) f = m ? NAN : INFINITY;
    else f = std::ldexp((float)(m | 0x400u), (int)e - 25);
    uint32_t x;
    std::memcpy(&x, &f, 4);
    x |= sign;
    std::memcpy(&f, &x, 4);
    return f;
}

// ---------------------------------------------------------------- compact particle file
// state/compact_NNNNNN.w3c: a 128-byte header then `count` records of 14 bytes: uint16 qx qy qz (position in tank
// metres = q x step, step = tank side / 65535: 7.6 um along the channel's 0.5 m, 1.5 um across), float16 u v w
// (m/s, relative error <= 2^-11), uint8 ink0 ink1 (ink x 255 rounded; the dataset's ink is 0 or 1, kept exactly).
// --state-thin N keeps the liquid particles whose index in the solver's order is a multiple of N (the card sorts its
// particles by cell, so this is an even spatial subset; it is not the same particles from frame to frame).
#pragma pack(push, 1)
struct CompactHeader {
    char magic[8] = {'W', '3', 'D', 'C', 'M', 'P', 'C', 'T'};
    uint32_t version = 1;
    uint32_t headerBytes = 128;
    uint64_t count = 0;
    int32_t frame = 0;
    int32_t nx = 0, ny = 0, nz = 0;
    uint32_t recordBytes = 14;
    uint32_t thin = 1;              // every thin-th liquid particle
    double time = 0.0;
    double frameTime = 0.0;
    double frameInterval = 0.0;
    double particleVolume = 0.0;    // m^3 of one solver particle (a kept particle stands for `thin` of them)
    float cellSize = 0.0f;
    float tank[3] = {0, 0, 0};
    float origin[3] = {0, 0, 0};
    float step[3] = {0, 0, 0};      // m per unit of q (tank / 65535)
    uint32_t reserved[2] = {0, 0};
};
struct CompactRecord {
    uint16_t q[3];
    uint16_t v[3];
    uint8_t ink[2];
};
#pragma pack(pop)
static_assert(sizeof(CompactHeader) == 128, "compact header must be 128 bytes");
static_assert(sizeof(CompactRecord) == 14, "compact record must be 14 bytes");

inline uint16_t quantise(float x, float step, long long& clamped) {
    const double q = std::nearbyint((double)x / (double)step);
    if (q < 0.0) { ++clamped; return 0; }
    if (q > 65535.0) { ++clamped; return 65535; }
    return (uint16_t)q;
}
inline uint8_t inkByte(float v) { return (uint8_t)std::lround(std::min(1.0f, std::max(0.0f, v)) * 255.0f); }

// ---------------------------------------------------------------- per-cell fields from the particles
// Ink per cell (plan step 15): for colour c, the share of the cell's liquid particles that carry it, weighted by
// their ink: ink_c = (sum of ink_c over the liquid particles in the cell) / (their number); 0 in a cell without
// particles (count.npy tells those apart).  Every particle stands for the same volume of water, so this is the
// volume fraction of the cell's water dyed colour c, as the particles sample it (8 per cell).  A particle's cell is
// floor((x_tank + origin) / dx) per axis in double precision from the float32 tank position the state file holds,
// so a reader of the state file rebins it to the same cell (tools/water3d_truth_read.py does).
struct CellBinner {
    int nx = 0, ny = 0, nz = 0;
    double dx = 1.0, ox = 0.0, oy = 0.0, oz = 0.0;
    long long index(float xt, float yt, float zt) const {
        const int i = std::clamp((int)std::floor(((double)xt + ox) / dx), 0, nx - 1);
        const int j = std::clamp((int)std::floor(((double)yt + oy) / dx), 0, ny - 1);
        const int k = std::clamp((int)std::floor(((double)zt + oz) / dx), 0, nz - 1);
        return (long long)i + (long long)nx * ((long long)j + (long long)ny * k);
    }
};

}  // namespace truth
