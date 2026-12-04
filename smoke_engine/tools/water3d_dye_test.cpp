// Known-answer advection tests for the dye code alone (2026-11-28): the per-cell and per-tracer rules of
// Sim/Water3D/water3d_dye_core.h (the ones the solver runs on the CPU and on the card) with a prescribed velocity
// instead of the solver's.  build/Water3DDyeTest [--cells N] [--depth D] [--step-cells C] [--tracers M] [--pgm DIR]
//
// Grid: N x N x D water cells (dx = 0.1 m / N) with a one-cell wall all round, dye grid 2 x finer (the default dye
// set-up), the velocity on the MAC faces from a stream function on the grid nodes (so it is discretely divergence-
// free), the same along the depth, no flow in depth.  The time step moves the fastest water C water cells (0.5).
// Tests:
//   rotation  Zalesak's slotted disk carried once round by a solid-body rotation (Zalesak 1979): the exact answer
//             is the start.
//   swirl     LeVeque's time-reversed deformation flow, T = 8 (LeVeque 1996): a disk is wound into a thin spiral
//             and unwound: exact answer at T = the start; at T / 2 (most wound) the exact cell means come from
//             tracing 6 x 6 points per dye cell back through the exact velocity (RK4, small steps).
// Schemes (as the solver runs them):
//   grid     plain semi-Lagrangian (forwardCell), the field after the step (2026-11-27's default)
//   grid_mc  + the MacCormack correction with the revert rule (correctCell)
//   tracers  tracer particles (moveTracer: the field before the step and the mean of before and after at the
//            half-way point), M per dye cell and axis on a jittered lattice inside the dye; the field is their count
//            with tent weights (tracerShares, the default); tracers_cell_count: the same tracers counted per cell;
//            they read the velocity with the divergence-free interpolation and the mirrored wall cells (the solver's
//            default since 2026-11-28); tracers_trilinear: the same with the trilinear interpolation of 2026-11-27
// 2026-11-28, two tests of the tracers' interpolation on a velocity as rough as the grid can hold (a random stream
// function on the nodes, zero on the walls, so the grid field is divergence-free and nothing flows through a wall):
//   DYE_TEST_DIVERGENCE  the divergence of the interpolated field at 20 000 random points (central differences),
//             rms x cell size over the rms speed.  The divergence-free interpolation has to give 0 (part of PASS);
//             the trilinear one gives a divergence of the order of the velocity's change per cell.
//   DYE_TEST_SPREAD  the whole box full of tracers carried through that field (steady, 400 steps of 0.2 cells): the
//             tracers per block of 4 x 4 dye cells over the even share (512 with 8 per cell; chance alone gives a
//             standard deviation of 0.044), inside and in the blocks at the walls.  The divergence-free one has to
//             stay even (part of PASS); the trilinear one bunches.
// Per test and scheme, "DYE_TEST ..." with: l1 = sum |c - exact| / sum exact; edge_cells = cells with 0.1 < c < 0.9
// over the outline's length, in dye cells (the exact field: about 0.7); total = sum c / sum exact - 1; min, max;
// false_dye = the dye in cells where the exact answer has none within 2 cells, over the dye put in.
#include "../Sim/Water3D/water3d_dye_core.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
using water3d_dye::Grid;
const double kPi = 3.14159265358979323846;
const double kL = 0.1;        // the box, m
const double kT = 8.0;        // the swirl's period, in units of L / U
const double kU = 0.02;       // speed scale, m/s

struct Test {
    bool swirl = false;
    bool rough = false;   // a random stream function on the grid's nodes (faces()): the roughest field the grid holds
    // time in seconds; the flow's own time unit is kL / kU
    double psi(double x, double y, double t) const {   // x, y in 0..1 (box units), returns box units^2 per time unit
        if (!swirl) return -kPi * ((x - 0.5) * (x - 0.5) + (y - 0.5) * (y - 0.5));
        const double sx = std::sin(kPi * x), sy = std::sin(kPi * y);
        return sx * sx * sy * sy * std::cos(kPi * t / kT) / kPi;
    }
    void vel(double x, double y, double t, double& a, double& b) const {
        if (!swirl) { a = -2.0 * kPi * (y - 0.5); b = 2.0 * kPi * (x - 0.5); return; }
        const double g = std::cos(kPi * t / kT);
        a = std::sin(kPi * x) * std::sin(kPi * x) * 2.0 * std::sin(kPi * y) * std::cos(kPi * y) * g;
        b = -2.0 * std::sin(kPi * x) * std::cos(kPi * x) * std::sin(kPi * y) * std::sin(kPi * y) * g;
    }
    double period() const { return swirl ? kT : 1.0; }
    double umax() const { return (swirl || rough) ? 1.0 : kPi; }
    bool shape(double x, double y) const {
        const double r = std::hypot(x - 0.5, y - 0.75);
        if (r >= 0.15) return false;
        if (!swirl && std::fabs(x - 0.5) < 0.025 && y < 0.85) return false;   // Zalesak's slot
        return true;
    }
};

struct Setup {
    Grid g;
    int bt = 1;
    double scale = 1.0;      // box units -> grid metres: the fluid box is [bt dx, (n - bt) dx]
    double off = 0.0;
    std::vector<uint8_t> flags;
    water3d_dye::TracerBox box;
};

// the MAC faces at time t (box time units), in m/s of the grid
void faces(const Setup& s, const Test& t, double time, std::vector<float>& u, std::vector<float>& v, std::vector<float>& w) {
    const Grid& g = s.g;
    u.assign((std::size_t)(g.nx + 1) * g.ny * g.nz, 0.0f);
    v.assign((std::size_t)g.nx * (g.ny + 1) * g.nz, 0.0f);
    w.assign((std::size_t)g.nx * g.ny * (g.nz + 1), 0.0f);
    const int n = g.nx - 2 * s.bt;                       // fluid cells along x and y
    const double vs = kU;                                // box units per time unit -> m/s: (kL per (kL / kU))
    const double hBox = 1.0 / n;
    auto psiNode = [&](int i, int j) {                   // node (i, j) of the water grid
        if (t.rough) {   // a random value per node, zero on the walls: speeds up to one box unit per time unit
            const int a = i - s.bt, b = j - s.bt;
            if (a <= 0 || b <= 0 || a >= n || b >= n) return 0.0;
            return ((double)water3d_dye::hash01((uint32_t)a, (uint32_t)b + 77u) - 0.5) * hBox;
        }
        const double x = std::clamp((double)(i - s.bt) / n, 0.0, 1.0), y = std::clamp((double)(j - s.bt) / n, 0.0, 1.0);
        return t.psi(x, y, time);
    };
    for (int k = 0; k < g.nz; ++k) {
        for (int j = 0; j < g.ny; ++j)
            for (int i = 0; i <= g.nx; ++i)
                u[(std::size_t)i + (std::size_t)(g.nx + 1) * ((std::size_t)j + (std::size_t)g.ny * k)] = (float)(vs * (psiNode(i, j + 1) - psiNode(i, j)) / hBox);
        for (int j = 0; j <= g.ny; ++j)
            for (int i = 0; i < g.nx; ++i)
                v[(std::size_t)i + (std::size_t)g.nx * ((std::size_t)j + (std::size_t)(g.ny + 1) * k)] = (float)(-vs * (psiNode(i + 1, j) - psiNode(i, j)) / hBox);
    }
}

// exact cell means of the dye at `time` on one layer of the dye grid: 6 x 6 points per cell traced back to t = 0
std::vector<double> exactLayer(const Setup& s, const Test& t, double time) {
    const Grid& g = s.g;
    std::vector<double> out((std::size_t)g.fx * g.fy, 0.0);
    const int ss = 6;
    const int steps = time > 0.0 ? (int)std::ceil(time / 0.004) : 0;
    const double dt = steps > 0 ? -time / steps : 0.0;
    for (int j = 0; j < g.fy; ++j)
        for (int i = 0; i < g.fx; ++i) {
            double acc = 0.0;
            for (int b = 0; b < ss; ++b)
                for (int a = 0; a < ss; ++a) {
                    double x = (((double)i + (a + 0.5) / ss) * g.h - s.off) / s.scale, y = (((double)j + (b + 0.5) / ss) * g.h - s.off) / s.scale;
                    if (x <= 0.0 || x >= 1.0 || y <= 0.0 || y >= 1.0) continue;
                    double tt = time;
                    for (int q = 0; q < steps; ++q) {
                        double k1x, k1y, k2x, k2y, k3x, k3y, k4x, k4y;
                        t.vel(x, y, tt, k1x, k1y);
                        t.vel(x + 0.5 * dt * k1x, y + 0.5 * dt * k1y, tt + 0.5 * dt, k2x, k2y);
                        t.vel(x + 0.5 * dt * k2x, y + 0.5 * dt * k2y, tt + 0.5 * dt, k3x, k3y);
                        t.vel(x + dt * k3x, y + dt * k3y, tt + dt, k4x, k4y);
                        x += dt / 6.0 * (k1x + 2 * k2x + 2 * k3x + k4x);
                        y += dt / 6.0 * (k1y + 2 * k2y + 2 * k3y + k4y);
                        tt += dt;
                    }
                    if (t.shape(x, y)) acc += 1.0;
                }
            out[(std::size_t)i + (std::size_t)g.fx * j] = acc / (ss * ss);
        }
    return out;
}

struct Result { double l1, edge, total, lo, hi, falseDye; };

Result measure(const Setup& s, const std::vector<float>& c, const std::vector<double>& exact) {
    const Grid& g = s.g;
    // the outline's length from the exact field's 0.5 crossings (staircase -> smooth: x pi / 4)
    long long cross = 0;
    for (int j = 0; j < g.fy; ++j)
        for (int i = 0; i < g.fx; ++i) {
            const bool a = exact[(std::size_t)i + (std::size_t)g.fx * j] > 0.5;
            if (i + 1 < g.fx && a != (exact[(std::size_t)i + 1 + (std::size_t)g.fx * j] > 0.5)) ++cross;
            if (j + 1 < g.fy && a != (exact[(std::size_t)i + (std::size_t)g.fx * (j + 1)] > 0.5)) ++cross;
        }
    const double outline = std::max(1.0, cross * kPi / 4.0);
    std::vector<uint8_t> near((std::size_t)g.fx * g.fy, 0);
    for (int j = 0; j < g.fy; ++j)
        for (int i = 0; i < g.fx; ++i) {
            bool any = false;
            for (int b = -2; b <= 2 && !any; ++b)
                for (int a = -2; a <= 2 && !any; ++a) {
                    const int ii = i + a, jj = j + b;
                    if (ii >= 0 && jj >= 0 && ii < g.fx && jj < g.fy && exact[(std::size_t)ii + (std::size_t)g.fx * jj] > 0.0) any = true;
                }
            near[(std::size_t)i + (std::size_t)g.fx * j] = any ? 1 : 0;
        }
    Result r{0, 0, 0, 1e30, -1e30, 0};
    double sumE = 0.0, sumC = 0.0, band = 0.0;
    long long layers = 0;
    for (int k = 0; k < g.fz; ++k) {
        if (s.flags[(std::size_t)(g.fx / 2) + (std::size_t)g.fx * ((std::size_t)(g.fy / 2) + (std::size_t)g.fy * k)] != water3d_dye::kFluid) continue;
        ++layers;
        for (int j = 0; j < g.fy; ++j)
            for (int i = 0; i < g.fx; ++i) {
                const std::size_t id = (std::size_t)i + (std::size_t)g.fx * ((std::size_t)j + (std::size_t)g.fy * k);
                if (s.flags[id] != water3d_dye::kFluid) continue;
                const double v = c[water3d_dye::kChannels * id], e = exact[(std::size_t)i + (std::size_t)g.fx * j];
                r.l1 += std::fabs(v - e); sumE += e; sumC += v;
                r.lo = std::min(r.lo, v); r.hi = std::max(r.hi, v);
                if (v > 0.1 && v < 0.9) band += 1.0;
                if (!near[(std::size_t)i + (std::size_t)g.fx * j]) r.falseDye += v;
            }
    }
    r.l1 /= sumE; r.falseDye /= sumE; r.total = sumC / sumE - 1.0;
    r.edge = band / std::max<long long>(1, layers) / outline;
    return r;
}

void writePgm(const std::string& path, const Setup& s, const std::vector<float>& c) {
    const Grid& g = s.g;
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return;
    std::fprintf(f, "P5\n%d %d\n255\n", g.fx, g.fy);
    const int k = g.fz / 2;
    for (int j = g.fy - 1; j >= 0; --j)
        for (int i = 0; i < g.fx; ++i) {
            const float v = c[water3d_dye::kChannels * ((std::size_t)i + (std::size_t)g.fx * ((std::size_t)j + (std::size_t)g.fy * k))];
            std::fputc((int)std::lround(255.0 * (1.0 - std::clamp(v, 0.0f, 1.0f))), f);
        }
    std::fclose(f);
}
// The share of a dye cell's tent that lies in the water: an eighth is cut off per wall cell beside it, along each axis.
float tentShare(const Setup& s, long long id) {
    const Grid& g = s.g;
    const long long step[3] = {1, (long long)g.fx, (long long)g.fx * g.fy};
    float share = 1.0f;
    for (int a = 0; a < 3; ++a) {
        int walls = 0;
        if (s.flags[(std::size_t)(id - step[a])] != water3d_dye::kFluid) ++walls;
        if (s.flags[(std::size_t)(id + step[a])] != water3d_dye::kFluid) ++walls;
        share *= 1.0f - 0.125f * (float)walls;
    }
    return share;
}

// The tracers' copy of the velocity: the wall cells (one cell thick here) mirror the water beside them
// (water3d_dye::mirroredFace, as the solver's dye step).
void mirrorWalls(const Grid& g, std::vector<float>& u, std::vector<float>& v, std::vector<float>& w) {
    water3d_dye::WallBox wb;
    wb.lo[0] = wb.lo[1] = wb.lo[2] = 1;
    wb.hi[0] = g.nx - 1; wb.hi[1] = g.ny - 1; wb.hi[2] = g.nz - 1;
    for (int a = 0; a < 3; ++a) wb.mirror[a][0] = wb.mirror[a][1] = 1;
    const std::vector<float> su = u, sv = v, sw = w;
    for (int k = 0; k < g.nz; ++k)
        for (int j = 0; j < g.ny; ++j)
            for (int i = 0; i <= g.nx; ++i) u[(std::size_t)i + (std::size_t)(g.nx + 1) * ((std::size_t)j + (std::size_t)g.ny * k)] = water3d_dye::mirroredFace(wb, su.data(), nullptr, 0, g.nx + 1, g.ny, i, j, k);
    for (int k = 0; k < g.nz; ++k)
        for (int j = 0; j <= g.ny; ++j)
            for (int i = 0; i < g.nx; ++i) v[(std::size_t)i + (std::size_t)g.nx * ((std::size_t)j + (std::size_t)(g.ny + 1) * k)] = water3d_dye::mirroredFace(wb, sv.data(), nullptr, 1, g.nx, g.ny + 1, i, j, k);
    for (int k = 0; k <= g.nz; ++k)
        for (int j = 0; j < g.ny; ++j)
            for (int i = 0; i < g.nx; ++i) w[(std::size_t)i + (std::size_t)g.nx * ((std::size_t)j + (std::size_t)g.ny * k)] = water3d_dye::mirroredFace(wb, sw.data(), nullptr, 2, g.nx, g.ny, i, j, k);
}
}  // namespace

int main(int argc, char** argv) {
    int N = 50, D = 2, M = 2;
    double stepCells = 0.5;
    std::string pgm;
    for (int a = 1; a < argc; ++a) {
        const std::string s = argv[a];
        auto val = [&]() { return a + 1 < argc ? std::string(argv[++a]) : std::string(); };
        if (s == "--cells") N = std::atoi(val().c_str());
        else if (s == "--depth") D = std::atoi(val().c_str());
        else if (s == "--tracers") M = std::atoi(val().c_str());
        else if (s == "--step-cells") stepCells = std::atof(val().c_str());
        else if (s == "--pgm") pgm = val();
        else { std::printf("Water3DDyeTest [--cells N (50)] [--depth D (2)] [--step-cells C (0.5)] [--tracers M (2)] [--pgm DIR]\n"); return s == "--help" ? 0 : 2; }
    }
    N = std::clamp(N, 16, 400); D = std::clamp(D, 1, 16); M = std::clamp(M, 1, 3);
    Setup s;
    Grid& g = s.g;
    g.nx = N + 2; g.ny = N + 2; g.nz = D + 2;
    g.dx = (float)(kL / N);
    g.f = 2;
    g.fx = g.nx * 2; g.fy = g.ny * 2; g.fz = g.nz * 2;
    g.h = g.dx / 2.0f;
    s.scale = kL; s.off = (double)g.dx;
    s.flags.assign((std::size_t)g.fx * g.fy * g.fz, water3d_dye::kSolid);
    for (int k = 2; k < g.fz - 2; ++k)
        for (int j = 2; j < g.fy - 2; ++j)
            for (int i = 2; i < g.fx - 2; ++i) s.flags[(std::size_t)i + (std::size_t)g.fx * ((std::size_t)j + (std::size_t)g.fy * k)] = water3d_dye::kFluid;
    for (int a = 0; a < 3; ++a) { s.box.lo[a] = g.dx; s.box.hi[a] = (float)((a == 2 ? g.nz : g.nx) - 1) * g.dx; }
    const long long cells = (long long)g.fx * g.fy * g.fz;
    std::printf("DYE_TEST_SETUP water_cells=%d dye_cells=%d dye_cell_mm=%.3f depth_dye_cells=%d step_water_cells=%.2f tracers_per_dye_cell=%d\n",
                N, 2 * N, 1000.0 * g.h, 2 * D, stepCells, M * M * M);
    int failures = 0;
    for (int ti = 0; ti < 3; ++ti) {
        Test t;
        t.swirl = ti > 0;
        const double tEnd = (ti == 1) ? 0.5 * kT : t.period();         // box time units
        const char* name = ti == 0 ? "rotation_1_turn" : ti == 1 ? "swirl_most_wound" : "swirl_back_at_start";
        const double unit = kL / kU;                                   // seconds per time unit
        const int steps = (int)std::ceil(tEnd * t.umax() * N / stepCells);
        const double dtU = tEnd / steps;
        const float dt = (float)(dtU * unit);
        const std::vector<double> exact0 = exactLayer(s, t, 0.0);
        const std::vector<double> exact = (ti == 1) ? exactLayer(s, t, tEnd) : exact0;
        for (int scheme = 0; scheme < 4; ++scheme) {   // 2: tracers (divergence-free interpolation, both counts), 3: tracers with the trilinear interpolation
            std::vector<float> c((std::size_t)(water3d_dye::kChannels * cells), 0.0f), hat((std::size_t)(water3d_dye::kChannels * cells), 0.0f), nw((std::size_t)(water3d_dye::kChannels * cells), 0.0f);
            std::vector<float> tr;
            const int df = (scheme == 2) ? 1 : 0;
            if (scheme < 2) {
                for (int k = 0; k < g.fz; ++k)
                    for (int j = 0; j < g.fy; ++j)
                        for (int i = 0; i < g.fx; ++i) {
                            const std::size_t id = (std::size_t)i + (std::size_t)g.fx * ((std::size_t)j + (std::size_t)g.fy * k);
                            if (s.flags[id] == water3d_dye::kFluid) c[water3d_dye::kChannels * id] = (float)exact0[(std::size_t)i + (std::size_t)g.fx * j];
                        }
            } else {   // a jittered lattice of M per dye cell and axis, kept where the dye is
                const float sp = g.h / (float)M;
                for (int kk = 2 * M; kk < (g.fz - 2) * M; ++kk)
                    for (int jj = 2 * M; jj < (g.fy - 2) * M; ++jj)
                        for (int ii = 2 * M; ii < (g.fx - 2) * M; ++ii) {
                            const uint32_t col = (uint32_t)(ii + (g.fx * M) * (jj + (g.fy * M) * kk));
                            const float x = ((float)ii + water3d_dye::hash01(col, 1u)) * sp, y = ((float)jj + water3d_dye::hash01(col, 2u)) * sp;
                            const float z = ((float)kk + water3d_dye::hash01(col, 3u)) * sp;
                            if (!t.shape(((double)x - s.off) / s.scale, ((double)y - s.off) / s.scale)) continue;
                            tr.push_back(x); tr.push_back(y); tr.push_back(z); tr.push_back(0.0f);
                        }
            }
            std::vector<float> u0, v0, w0, u1, v1, w1, um, vm, wm;
            faces(s, t, 0.0, u0, v0, w0);
            if (df) mirrorWalls(g, u0, v0, w0);
            long long left = 0;
            for (int n = 0; n < steps; ++n) {
                faces(s, t, (n + 1) * dtU, u1, v1, w1);   // the field after the step, as the solver's projection leaves it
                if (df) mirrorWalls(g, u1, v1, w1);       // the tracers' copy: the wall cells mirror the water (as the solver's dye step)
                if (scheme < 2) {
                    for (long long id = 0; id < cells; ++id) water3d_dye::forwardCell(g, id, u1.data(), v1.data(), w1.data(), c.data(), s.flags.data(), dt, hat.data());
                    if (scheme == 1) {
                        for (long long id = 0; id < cells; ++id) water3d_dye::correctCell(g, id, u1.data(), v1.data(), w1.data(), c.data(), hat.data(), s.flags.data(), dt, 1, nw.data());
                        c.swap(nw);
                    } else c.swap(hat);
                } else {
                    um.resize(u0.size()); vm.resize(v0.size()); wm.resize(w0.size());
                    for (std::size_t q = 0; q < u0.size(); ++q) um[q] = 0.5f * (u0[q] + u1[q]);
                    for (std::size_t q = 0; q < v0.size(); ++q) vm[q] = 0.5f * (v0[q] + v1[q]);
                    for (std::size_t q = 0; q < w0.size(); ++q) wm[q] = 0.5f * (w0[q] + w1[q]);
                    for (std::size_t q = 0; q + 3 < tr.size(); q += 4)
                        if (tr[q + 3] >= 0.0f && water3d_dye::moveTracer(g, u0.data(), v0.data(), w0.data(), um.data(), vm.data(), wm.data(), s.flags.data(), nullptr, nullptr, 0.0f, df, 0.0f, s.box, dt, &tr[q]) == 1) { tr[q + 3] = -1.0f; ++left; }
                }
                u0.swap(u1); v0.swap(v1); w0.swap(w1);
            }
            for (int tent = (scheme >= 2 ? 1 : 0); tent >= (scheme == 3 ? 1 : 0); --tent) {   // tracers: both counts (trilinear: the tent count)
            if (scheme >= 2) {
                std::fill(c.begin(), c.end(), 0.0f);
                const float wgt = 1.0f / (float)(M * M * M);
                for (std::size_t q = 0; q + 3 < tr.size(); q += 4) {
                    if (tr[q + 3] < 0.0f) continue;
                    long long ids[8];
                    float wts[8];
                    const int cnt = water3d_dye::tracerShares(g, s.flags.data(), &tr[q], tent, ids, wts);
                    for (int a = 0; a < cnt; ++a) c[water3d_dye::kChannels * (std::size_t)ids[a]] += wgt * wts[a];
                }
                // a cell at a wall: over the share of its tent that lies in the water (as MACWater3D::dyeNormTent: an
                // eighth of the tent is cut off per wall the cell touches)
                if (tent)
                    for (long long id = 0; id < cells; ++id)
                        if (s.flags[(std::size_t)id] == water3d_dye::kFluid) c[water3d_dye::kChannels * (std::size_t)id] /= tentShare(s, id);
            }
            const Result r = measure(s, c, exact);
            const char* sn = scheme == 0 ? "grid" : scheme == 1 ? "grid_mc" : scheme == 3 ? "tracers_trilinear" : tent ? "tracers" : "tracers_cell_count";
            std::printf("DYE_TEST test=%s scheme=%s steps=%d l1=%.4f edge_cells=%.2f total=%+.4f min=%.4f max=%.4f false_dye=%.4f%s\n", name, sn, steps, r.l1,
                        r.edge, r.total, r.lo, r.hi, r.falseDye, scheme >= 2 ? (" tracers=" + std::to_string(tr.size() / 4) + " left=" + std::to_string(left)).c_str() : "");
            if (scheme == 2 && ti != 1 && !(r.l1 < 0.10 && r.falseDye < 0.005 && std::fabs(r.total) < 0.005)) ++failures;   // the tracers come back to the start
            if (!pgm.empty()) writePgm(pgm + "/" + name + "_" + sn + ".pgm", s, c);
            }
        }
        if (!pgm.empty()) {
            std::vector<float> e((std::size_t)(water3d_dye::kChannels * cells), 0.0f);
            for (int k = 0; k < g.fz; ++k)
                for (int j = 0; j < g.fy; ++j)
                    for (int i = 0; i < g.fx; ++i) e[water3d_dye::kChannels * ((std::size_t)i + (std::size_t)g.fx * ((std::size_t)j + (std::size_t)g.fy * k))] = (float)exact[(std::size_t)i + (std::size_t)g.fx * j];
            writePgm(pgm + "/" + name + "_exact.pgm", s, e);
        }
    }
    // 2026-11-28: the tracers' interpolation on a velocity as rough as the grid can hold
    {
        Test t;
        t.rough = true;
        std::vector<float> u, v, w;
        faces(s, t, 0.0, u, v, w);
        for (int df = 1; df >= 0; --df) {
            std::vector<float> uu = u, vv = v, ww = w;
            if (df) mirrorWalls(g, uu, vv, ww);
            // the divergence of the interpolated field at random points of the water
            double sumDiv = 0.0, sumSpeed = 0.0, worst = 0.0;
            const int points = 20000;
            const float eps = 0.002f * g.dx;   // small against the cell: the difference quotient is exact inside a piece of the spline
            for (int q = 0; q < points; ++q) {
                float p[3];
                for (int a = 0; a < 3; ++a) p[a] = s.box.lo[a] + 2.0f * eps + (s.box.hi[a] - s.box.lo[a] - 4.0f * eps) * water3d_dye::hash01((uint32_t)q, 100u + (uint32_t)a);
                float d[3] = {0.0f, 0.0f, 0.0f};
                for (int a = 0; a < 3; ++a) {
                    float hi3[3], lo3[3], pp[3] = {p[0], p[1], p[2]};
                    pp[a] = p[a] + eps; water3d_dye::velocityAtDF(g, uu.data(), vv.data(), ww.data(), df, pp[0], pp[1], pp[2], hi3[0], hi3[1], hi3[2]);
                    pp[a] = p[a] - eps; water3d_dye::velocityAtDF(g, uu.data(), vv.data(), ww.data(), df, pp[0], pp[1], pp[2], lo3[0], lo3[1], lo3[2]);
                    d[a] = (hi3[a] - lo3[a]) / (2.0f * eps);
                }
                float c3[3];
                water3d_dye::velocityAtDF(g, uu.data(), vv.data(), ww.data(), df, p[0], p[1], p[2], c3[0], c3[1], c3[2]);
                const double div = (double)d[0] + d[1] + d[2];
                sumDiv += div * div; worst = std::max(worst, std::fabs(div));
                sumSpeed += (double)c3[0] * c3[0] + (double)c3[1] * c3[1] + (double)c3[2] * c3[2];
            }
            const double speed = std::sqrt(sumSpeed / points);
            const double rel = std::sqrt(sumDiv / points) * g.dx / std::max(1.0e-30, speed);
            std::printf("DYE_TEST_DIVERGENCE field=random_stream_function interp=%s points=%d rms_divergence_x_cell_over_rms_speed=%.6f largest=%.6f\n",
                        df ? "divergence_free" : "trilinear", points, rel, worst * g.dx / std::max(1.0e-30, speed));
            if (df && !(rel < 1.0e-3)) ++failures;
            // the whole box full of tracers through that field
            std::vector<float> tr;
            const float sp = g.h / (float)M;
            for (int kk = 2 * M; kk < (g.fz - 2) * M; ++kk)
                for (int jj = 2 * M; jj < (g.fy - 2) * M; ++jj)
                    for (int ii = 2 * M; ii < (g.fx - 2) * M; ++ii) {
                        const uint32_t col = (uint32_t)(ii + (g.fx * M) * (jj + (g.fy * M) * kk));
                        tr.push_back(((float)ii + water3d_dye::hash01(col, 1u)) * sp); tr.push_back(((float)jj + water3d_dye::hash01(col, 2u)) * sp);
                        tr.push_back(((float)kk + water3d_dye::hash01(col, 3u)) * sp); tr.push_back(0.0f);
                    }
            const int steps = 400;
            const float dt = (float)(0.2 * g.dx / kU);
            for (int n = 0; n < steps; ++n)
                for (std::size_t q = 0; q + 3 < tr.size(); q += 4)
                    (void)water3d_dye::moveTracer(g, uu.data(), vv.data(), ww.data(), uu.data(), vv.data(), ww.data(), s.flags.data(), nullptr, nullptr, 0.0f, df, 0.0f, s.box, dt, &tr[q]);
            const int B = 4, bx = (g.fx - 4) / B, by = (g.fy - 4) / B;
            std::vector<double> blocks((std::size_t)bx * by, 0.0);
            for (std::size_t q = 0; q + 3 < tr.size(); q += 4) {
                const int i = std::clamp((int)(tr[q] / g.h) - 2, 0, bx * B - 1) / B, j = std::clamp((int)(tr[q + 1] / g.h) - 2, 0, by * B - 1) / B;
                blocks[(std::size_t)i + (std::size_t)bx * j] += 1.0;
            }
            const double even = (double)(B * B * (g.fz - 4)) * M * M * M;
            double m[2] = {0, 0}, m2[2] = {0, 0}, lo[2] = {1e30, 1e30}, hi[2] = {0, 0};
            long long cnt[2] = {0, 0};
            for (int j = 0; j < by; ++j)
                for (int i = 0; i < bx; ++i) {
                    const int z = (i == 0 || j == 0 || i == bx - 1 || j == by - 1) ? 1 : 0;
                    const double r = blocks[(std::size_t)i + (std::size_t)bx * j] / even;
                    m[z] += r; m2[z] += r * r; lo[z] = std::min(lo[z], r); hi[z] = std::max(hi[z], r); ++cnt[z];
                }
            double sd[2];
            for (int z = 0; z < 2; ++z) { m[z] /= (double)std::max(1LL, cnt[z]); sd[z] = std::sqrt(std::max(0.0, m2[z] / (double)std::max(1LL, cnt[z]) - m[z] * m[z])); }
            std::printf("DYE_TEST_SPREAD field=random_stream_function interp=%s steps=%d tracers=%zu per_block=%.0f chance_std=%.4f inside: mean=%.4f std=%.4f min=%.3f max=%.3f; at_walls: mean=%.4f std=%.4f min=%.3f max=%.3f\n",
                        df ? "divergence_free" : "trilinear", steps, tr.size() / 4, even, 1.0 / std::sqrt(even), m[0], sd[0], lo[0], hi[0], m[1], sd[1], lo[1], hi[1]);
            // even within twice what chance gives, no block a quarter off, the blocks at the walls neither emptied nor filled up
            if (df && !(sd[0] < 2.0 / std::sqrt(even) && lo[0] > 0.75 && hi[0] < 1.25 && std::fabs(m[1] - 1.0) < 0.03)) ++failures;
        }
    }
    // ---- 2026-12-03 (bug scan P2-T1; review D-1): the open outlet.  A box of 12 x 8 x 6 water cells with a one-cell
    // wall, the +x wall open (outlet cells behind the plane, inside the cross-section), u = U everywhere, and water
    // that sinks in the last water column and in the outlet's column (v = -V above the floor, the floor's own faces
    // 0): the flow of a drawdown towards an open end.  Four tracers start 0.1 cell before the plane, 0.001 to 0.3 cell
    // over the floor.  Physics: each crosses the plane within one step (U dt = 0.25 cell) and has left.  The rules
    // before 2026-12-03 put the lowest ones back at the floor's edge for ever (the check that this test can fail).
    for (int rules = 0; rules < 2; ++rules) {
        Grid og;
        og.nx = 14; og.ny = 10; og.nz = 8;
        og.dx = 0.002f; og.f = 2; og.fx = og.nx * 2; og.fy = og.ny * 2; og.fz = og.nz * 2; og.h = og.dx / 2.0f;
        const int lo = 1, hx = og.nx - 1, hy = og.ny - 1, hz = og.nz - 1;
        std::vector<uint8_t> flags((std::size_t)og.fx * og.fy * og.fz, water3d_dye::kSolid);
        for (int k = 0; k < og.fz; ++k)
            for (int j = 0; j < og.fy; ++j)
                for (int i = 0; i < og.fx; ++i) {
                    const int ci = i / 2, cj = j / 2, ck = k / 2;
                    const bool cross = cj >= lo && cj < hy && ck >= lo && ck < hz;
                    uint8_t t = water3d_dye::kSolid;
                    if (cross && ci >= lo && ci < hx) t = water3d_dye::kFluid;
                    else if (cross && ci >= hx) t = water3d_dye::kOutlet;
                    flags[(std::size_t)i + (std::size_t)og.fx * ((std::size_t)j + (std::size_t)og.fy * k)] = t;
                }
        const float U = 0.5f * og.dx, V = 0.2f * og.dx, dt = 0.5f;   // cells per time unit, as review D-1's port
        std::vector<float> su((std::size_t)(og.nx + 1) * og.ny * og.nz, U), sv((std::size_t)og.nx * (og.ny + 1) * og.nz, 0.0f), sw((std::size_t)og.nx * og.ny * (og.nz + 1), 0.0f);
        for (int k = 0; k < og.nz; ++k)
            for (int j = lo + 1; j <= og.ny; ++j)
                for (int i = hx - 1; i < og.nx; ++i) sv[(std::size_t)i + (std::size_t)og.nx * ((std::size_t)j + (std::size_t)(og.ny + 1) * k)] = -V;
        water3d_dye::WallBox wb;
        wb.lo[0] = wb.lo[1] = wb.lo[2] = lo; wb.hi[0] = hx; wb.hi[1] = hy; wb.hi[2] = hz;
        for (int a = 0; a < 3; ++a) wb.mirror[a][0] = wb.mirror[a][1] = 1;
        wb.mirror[0][1] = 0;
        wb.outletHigh = rules == 0 ? 1 : 0;
        std::vector<float> u(su.size()), v(sv.size()), w(sw.size());
        for (int k = 0; k < og.nz; ++k)
            for (int j = 0; j < og.ny; ++j)
                for (int i = 0; i <= og.nx; ++i) u[(std::size_t)i + (std::size_t)(og.nx + 1) * ((std::size_t)j + (std::size_t)og.ny * k)] = water3d_dye::mirroredFace(wb, su.data(), nullptr, 0, og.nx + 1, og.ny, i, j, k);
        for (int k = 0; k < og.nz; ++k)
            for (int j = 0; j <= og.ny; ++j)
                for (int i = 0; i < og.nx; ++i) v[(std::size_t)i + (std::size_t)og.nx * ((std::size_t)j + (std::size_t)(og.ny + 1) * k)] = water3d_dye::mirroredFace(wb, sv.data(), nullptr, 1, og.nx, og.ny + 1, i, j, k);
        for (int k = 0; k <= og.nz; ++k)
            for (int j = 0; j < og.ny; ++j)
                for (int i = 0; i < og.nx; ++i) w[(std::size_t)i + (std::size_t)og.nx * ((std::size_t)j + (std::size_t)og.ny * k)] = water3d_dye::mirroredFace(wb, sw.data(), nullptr, 2, og.nx, og.ny, i, j, k);
        water3d_dye::TracerBox box;
        box.lo[0] = box.lo[1] = box.lo[2] = (float)lo * og.dx;
        box.hi[0] = (float)hx * og.dx; box.hi[1] = (float)hy * og.dx; box.hi[2] = (float)hz * og.dx;
        box.legacy = rules == 0 ? 0 : 1;
        const float over[4] = {0.001f, 0.004f, 0.02f, 0.3f};
        int left = 0, lastStep = 0;
        for (int q = 0; q < 4; ++q) {
            float p[4] = {((float)hx - 0.1f) * og.dx, ((float)lo + over[q]) * og.dx, 0.5f * (float)og.nz * og.dx, 0.0f};
            for (int n = 0; n < 200; ++n)
                if (water3d_dye::moveTracer(og, u.data(), v.data(), w.data(), u.data(), v.data(), w.data(), flags.data(), nullptr, nullptr, 0.0f, 1, 0.0f, box, dt, p) == 1) {
                    ++left; lastStep = std::max(lastStep, n + 1);
                    break;
                }
        }
        std::printf("DYE_TEST_OUTLET rules=%s tracers=4 left_through_the_outlet=%d latest_step=%d (physics: 4, within 1 step)%s\n",
                    rules == 0 ? "2026-12-03" : "before", left, lastStep, rules == 0 ? "" : "  [the defect: must NOT be 4]");
        if (rules == 0 && !(left == 4 && lastStep <= 2)) ++failures;
        if (rules == 1 && left == 4) ++failures;   // the test must be able to fail
    }
    // ---- 2026-12-03 (bug scan P2-T1; review D-2): the closed part of an inlet's wall.  A box of 24 x 40 x 8 water
    // cells, the low x wall an inlet's wall (one inflow column far away at the top), and the stagnation flow
    // u = -a (x - x_wall), v = a (y - y_c) against it (divergence-free on the grid; the wall's own face is 0).  The whole
    // box starts full of tracers, 216 per water cell.  Physics: a divergence-free flow keeps the tracers' density, so
    // after a time 2 / a (the water next to the wall was squeezed e^2 = 7.4 times towards it) the layer within 0.1 cell
    // of the wall, 5 cells either side of y_c, still holds 1 x its share.  The rule before 2026-12-03 lets 1/8 of the
    // first face's speed through the wall plane and the tracers collect there.
    for (int rules = 0; rules < 2; ++rules) {
        Grid ig;
        ig.nx = 26; ig.ny = 42; ig.nz = 10;
        ig.dx = 0.002f; ig.f = 2; ig.fx = ig.nx * 2; ig.fy = ig.ny * 2; ig.fz = ig.nz * 2; ig.h = ig.dx / 2.0f;
        const int lo = 1, hx = ig.nx - 1, hy = ig.ny - 1, hz = ig.nz - 1;
        std::vector<uint8_t> flags((std::size_t)ig.fx * ig.fy * ig.fz, water3d_dye::kSolid);
        for (int k = 2 * lo; k < 2 * hz; ++k)
            for (int j = 2 * lo; j < 2 * hy; ++j)
                for (int i = 2 * lo; i < 2 * hx; ++i) flags[(std::size_t)i + (std::size_t)ig.fx * ((std::size_t)j + (std::size_t)ig.fy * k)] = water3d_dye::kFluid;
        const float a = 1.0f, yc = 0.5f * (float)ig.ny * ig.dx, dt = 0.05f;
        std::vector<float> su((std::size_t)(ig.nx + 1) * ig.ny * ig.nz, 0.0f), sv((std::size_t)ig.nx * (ig.ny + 1) * ig.nz, 0.0f), sw((std::size_t)ig.nx * ig.ny * (ig.nz + 1), 0.0f);
        for (int k = 0; k < ig.nz; ++k)
            for (int j = 0; j < ig.ny; ++j)
                for (int i = lo; i <= ig.nx; ++i) su[(std::size_t)i + (std::size_t)(ig.nx + 1) * ((std::size_t)j + (std::size_t)ig.ny * k)] = -a * (float)(i - lo) * ig.dx;
        for (int k = 0; k < ig.nz; ++k)
            for (int j = 0; j <= ig.ny; ++j)
                for (int i = 0; i < ig.nx; ++i) sv[(std::size_t)i + (std::size_t)ig.nx * ((std::size_t)j + (std::size_t)(ig.ny + 1) * k)] = a * ((float)j * ig.dx - yc);
        // the one inflow face that makes this wall "the inlet's wall": top corner, far from the window that is measured
        su[(std::size_t)lo + (std::size_t)(ig.nx + 1) * ((std::size_t)(hy - 1) + (std::size_t)ig.ny * (std::size_t)(hz - 1))] = 0.01f;
        water3d_dye::WallBox wb;
        wb.lo[0] = wb.lo[1] = wb.lo[2] = lo; wb.hi[0] = hx; wb.hi[1] = hy; wb.hi[2] = hz;
        for (int q = 0; q < 3; ++q) wb.mirror[q][0] = wb.mirror[q][1] = 1;
        wb.mirror[1][0] = wb.mirror[1][1] = 0;   // the flow leaves through the y ends (not judged)
        wb.mirror[0][1] = 0;                     // and comes in through the far x end
        wb.inletLow = 1;
        if (rules == 1) wb.mirror[0][0] = 0;     // before 2026-12-03: the whole wall copies its plane face
        std::vector<float> u(su.size()), v(sv.size()), w(sw.size());
        for (int k = 0; k < ig.nz; ++k)
            for (int j = 0; j < ig.ny; ++j)
                for (int i = 0; i <= ig.nx; ++i) u[(std::size_t)i + (std::size_t)(ig.nx + 1) * ((std::size_t)j + (std::size_t)ig.ny * k)] = water3d_dye::mirroredFace(wb, su.data(), nullptr, 0, ig.nx + 1, ig.ny, i, j, k);
        for (int k = 0; k < ig.nz; ++k)
            for (int j = 0; j <= ig.ny; ++j)
                for (int i = 0; i < ig.nx; ++i) v[(std::size_t)i + (std::size_t)ig.nx * ((std::size_t)j + (std::size_t)(ig.ny + 1) * k)] = water3d_dye::mirroredFace(wb, sv.data(), nullptr, 1, ig.nx, ig.ny + 1, i, j, k);
        for (int k = 0; k <= ig.nz; ++k)
            for (int j = 0; j < ig.ny; ++j)
                for (int i = 0; i < ig.nx; ++i) w[(std::size_t)i + (std::size_t)ig.nx * ((std::size_t)j + (std::size_t)ig.ny * k)] = water3d_dye::mirroredFace(wb, sw.data(), nullptr, 2, ig.nx, ig.ny, i, j, k);
        // the two rules as numbers: the face behind the closed wall, and the face behind the inflow face
        const float behindClosed = u[(std::size_t)(lo - 1) + (std::size_t)(ig.nx + 1) * ((std::size_t)(ig.ny / 2) + (std::size_t)ig.ny * (std::size_t)(ig.nz / 2))];
        const float firstWater = su[(std::size_t)(lo + 1) + (std::size_t)(ig.nx + 1) * ((std::size_t)(ig.ny / 2) + (std::size_t)ig.ny * (std::size_t)(ig.nz / 2))];
        const float behindInflow = u[(std::size_t)(lo - 1) + (std::size_t)(ig.nx + 1) * ((std::size_t)(hy - 1) + (std::size_t)ig.ny * (std::size_t)(hz - 1))];
        water3d_dye::TracerBox box;
        box.lo[0] = box.lo[1] = box.lo[2] = (float)lo * ig.dx;
        box.hi[0] = (float)hx * ig.dx; box.hi[1] = (float)hy * ig.dx; box.hi[2] = (float)hz * ig.dx;
        box.legacy = rules;
        const int M3 = 3;
        const float sp = ig.h / (float)M3;
        std::vector<float> tr;
        for (int kk = 2 * lo * M3; kk < 2 * hz * M3; ++kk)
            for (int jj = 2 * lo * M3; jj < 2 * hy * M3; ++jj)
                for (int ii = 2 * lo * M3; ii < 2 * hx * M3; ++ii) {
                    const uint32_t col = (uint32_t)(ii + (ig.fx * M3) * (jj + (ig.fy * M3) * kk));
                    tr.push_back(((float)ii + water3d_dye::hash01(col, 1u)) * sp); tr.push_back(((float)jj + water3d_dye::hash01(col, 2u)) * sp);
                    tr.push_back(((float)kk + water3d_dye::hash01(col, 3u)) * sp); tr.push_back(0.0f);
                }
        const int steps = (int)std::lround(2.0 / (a * dt));
        for (int n = 0; n < steps; ++n)
            for (std::size_t q = 0; q + 3 < tr.size(); q += 4)
                (void)water3d_dye::moveTracer(ig, u.data(), v.data(), w.data(), u.data(), v.data(), w.data(), flags.data(), nullptr, nullptr, 0.0f, 1, 0.0f, box, dt, &tr[q]);
        const float xw = (float)lo * ig.dx, depth = 0.1f * ig.dx, half = 5.0f * ig.dx;
        long long inLayer = 0, onPlane = 0;
        for (std::size_t q = 0; q + 3 < tr.size(); q += 4) {
            if (std::fabs(tr[q + 1] - yc) >= half) continue;
            if (tr[q] - xw < depth) ++inLayer;
            if (tr[q] - xw < 2.5e-3f * ig.h) ++onPlane;
        }
        const double even = 216.0 * 0.1 * 10.0 * (double)(hz - lo);   // tracers per water cell x the layer's volume in water cells
        const double density = (double)inLayer / even;
        std::printf("DYE_TEST_INLET_WALL rules=%s face_behind_closed_wall_over_first_water_face=%.4f (mirror: -1) face_behind_inflow_face=%.4f (the inflow: 0.0100) "
                    "wall_layer_density=%.4f (physics: 1; chance alone +-%.3f) tracers_on_the_wall_plane=%lld of %.0f%s\n",
                    rules == 0 ? "2026-12-03" : "before", firstWater != 0.0f ? behindClosed / firstWater : 0.0f, behindInflow, density, 1.0 / std::sqrt(even), onPlane, even,
                    rules == 0 ? "" : "  [the defect: density must be over 1.10]");
        if (rules == 0 && !(std::fabs(density - 1.0) < 0.08 && std::fabs(behindInflow - 0.01f) < 1.0e-6f && std::fabs(behindClosed / firstWater + 1.0f) < 1.0e-5f)) ++failures;
        if (rules == 1 && !(density > 1.10)) ++failures;   // the test must be able to fail
    }
    std::printf("DYE_TEST_RESULT %s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
