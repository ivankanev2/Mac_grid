#pragma once
// Dye field (2026-11-27): the numerics shared by the CPU path (water3d_dye.h) and the CUDA path
// (water3d_cuda_dye.cuh).  Every per-cell rule lives here once, so the two backends compute the same thing.
//
// The dye is a passive concentration with kChannels colour channels (0 red, 1 green, 2 white), each 0..1, on a regular grid
// `f` times finer than the water grid along each axis (f = 1 or 2; dye cell h = dx / f), cell centres at
// ((i + 0.5) h, (j + 0.5) h, (k + 0.5) h) in grid metres, stored as kChannels floats per cell, index i + fx (j + fy k).
// It is carried by the water's velocity as the projection left it (the field plan step 15 stores, with the inlet's
// faces set), each step, and never read by the flow.
//
// Two schemes (MACWater3D::dyeScheme).  The default since 2026-11-28 is the tracer scheme at the end of this file
// ("Tracer particles"): the dye rides on particles of its own, nothing is averaged, the grid below is only their
// count.  What follows here is the grid scheme of 2026-11-27, kept for comparison (it blurs an edge to 5.7 mm in 80 mm).
//
// Grid scheme: plain semi-Lagrangian: the new value of a cell is the old dye at the start of the path that ends at
// the cell's centre (RK2 midpoint path over dt through the projected velocity), interpolated trilinearly:
//   hat  = A(c)
// Every new value is a weighted mean of old values with weights >= 0, so it stays inside their range with no limiter
// (0 <= c <= 1, c0 + c1 <= 1).  Its cost is numerical blur (about half a cell per step where the path ends between
// cells; reported, not hidden) and a small loss of dye (interpolation does not conserve).
//
// Comparison switch (MACWater3D::dyeMacCormack, Water3DRun --dye-maccormack 1): the MacCormack correction (Selle et
// al. 2008, "An unconditionally stable MacCormack method"):
//   back = A^R(hat)      the same carried forward again (path over -dt)
//   c'   = hat + (c - back) / 2,  kept only when both colours and their sum stay inside the range of the 8 values
//          `hat` was interpolated from; otherwise the cell takes hat (Selle's "revert" rule, applied to the two colours
//          together: clamping each colour on its own let the sum of the two pass 1 in the mixed wake, 2026-11-27).
// Second order where the field is smooth and no new extremes, but NOT the default: in sparse dye (lines, the wake's
// thin haze) the range check almost only ever stops values from going below 0, so the correction's small swings are
// kept one way only and dye is created (one line: +23 % of the dye put in after 12 s, +37 % after 20 s; plain
// semi-Lagrangian -3.8 % at 12 s).  Neither scheme conserves exactly; the callers report the bookkeeping.
//
// Cells: kFluid (advected), kSolid (box walls, inside an SDF solid or a voxel solid: always 0, never sampled: a
// stencil that touches one uses only its open corners, so dye neither enters nor crosses a solid), kInlet (the box
// wall cells behind the inlet's faces: hold the inlet layout's value), kOutlet (the outlet's open wall cells: hold
// the value of the last fluid cell in front of them, so dye leaves without a reflection).
#include "water3d_common.h"

#include <cstdint>

namespace water3d_dye {

enum : uint8_t { kFluid = 0, kSolid = 1, kInlet = 2, kOutlet = 3 };

// Colour channels per dye cell (2026-11-28, was 2): 0 red, 1 green, 2 white (display names only: the channels are
// treated alike).  A layout uses the first two or all three; an unused channel stays 0 and costs its memory.
constexpr int kChannels = 3;
W3D_HD inline int tracerChannel(float colour) { const int c = (int)(colour + 0.5f); return c < 0 ? 0 : (c >= kChannels ? kChannels - 1 : c); }

struct Grid {
    int nx = 0, ny = 0, nz = 0;   // water grid cells (walls included)
    float dx = 1.0f;              // water cell, m
    int f = 1;                    // dye cells per water cell along each axis
    int fx = 0, fy = 0, fz = 0;   // dye cells
    float h = 1.0f;               // dye cell, m
};

W3D_HD inline float clampF(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
W3D_HD inline int clampI(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

// Trilinear interpolation on one lattice of samples at ((i + ox) d, (j + oy) d, (k + oz) d), i < sx ..., clamped to it.
W3D_HD inline float sampleLattice(const float* q, int sx, int sy, int sz, float ox, float oy, float oz, float d,
                                  float x, float y, float z) {
    const float gx = clampF(x / d - ox, 0.0f, (float)(sx - 1));
    const float gy = clampF(y / d - oy, 0.0f, (float)(sy - 1));
    const float gz = clampF(z / d - oz, 0.0f, (float)(sz - 1));
    const int i0 = clampI((int)gx, 0, sx > 1 ? sx - 2 : 0), j0 = clampI((int)gy, 0, sy > 1 ? sy - 2 : 0), k0 = clampI((int)gz, 0, sz > 1 ? sz - 2 : 0);
    const int i1 = sx > 1 ? i0 + 1 : i0, j1 = sy > 1 ? j0 + 1 : j0, k1 = sz > 1 ? k0 + 1 : k0;
    const float tx = gx - (float)i0, ty = gy - (float)j0, tz = gz - (float)k0;
    auto at = [&](int i, int j, int k) { return q[(long long)i + (long long)sx * ((long long)j + (long long)sy * k)]; };
    const float a = at(i0, j0, k0) + (at(i1, j0, k0) - at(i0, j0, k0)) * tx;
    const float b = at(i0, j1, k0) + (at(i1, j1, k0) - at(i0, j1, k0)) * tx;
    const float c = at(i0, j0, k1) + (at(i1, j0, k1) - at(i0, j0, k1)) * tx;
    const float e = at(i0, j1, k1) + (at(i1, j1, k1) - at(i0, j1, k1)) * tx;
    const float ab = a + (b - a) * ty, ce = c + (e - c) * ty;
    return ab + (ce - ab) * tz;
}

// The water's velocity at a point (grid metres) from the MAC faces u ((nx+1) ny nz), v, w.
W3D_HD inline void velocityAt(const Grid& g, const float* u, const float* v, const float* w, float x, float y, float z,
                              float& ou, float& ov, float& ow) {
    ou = sampleLattice(u, g.nx + 1, g.ny, g.nz, 0.0f, 0.5f, 0.5f, g.dx, x, y, z);
    ov = sampleLattice(v, g.nx, g.ny + 1, g.nz, 0.5f, 0.0f, 0.5f, g.dx, x, y, z);
    ow = sampleLattice(w, g.nx, g.ny, g.nz + 1, 0.5f, 0.5f, 0.0f, g.dx, x, y, z);
}

// The tracers' interpolation (2026-11-28): each component with a quadratic B-spline along its own axis and linear
// across it (3 x 2 x 2 samples).  With this pair of kernels the divergence of the interpolated field at a point is
// the trilinear mean of the grid's own divergence in the cells around it (the B-spline's derivative along the axis
// is the difference of two hats centred on the cells): where the projection made the water's velocity
// divergence-free on the grid, the field the tracers are moved with is divergence-free at every point, so they
// neither bunch nor thin out.  Trilinear interpolation (velocityAt) does not have this property: its divergence is
// of the order of the velocity's change from cell to cell, and tracers clustered in the wakes (cells of 2 to 4 x the
// full value after 12 s).  Second order like the trilinear one (it reproduces a linear field).
W3D_HD inline float sampleLatticeDF(const float* q, int sx, int sy, int sz, int own, float ox, float oy, float oz, float d,
                                    float x, float y, float z) {
    const float gp[3] = {x / d - ox, y / d - oy, z / d - oz};
    const int sn[3] = {sx, sy, sz};
    int idx[3][3];
    float wt[3][3];
    int cnt[3];
    for (int a = 0; a < 3; ++a) {
        if (a == own) {   // quadratic B-spline over the three nearest samples
            const float b = floorf(gp[a] + 0.5f);
            const float t = gp[a] - b;
            const int c = (int)b;
            wt[a][0] = 0.5f * (0.5f - t) * (0.5f - t); wt[a][1] = 0.75f - t * t; wt[a][2] = 0.5f * (0.5f + t) * (0.5f + t);
            for (int m = 0; m < 3; ++m) idx[a][m] = clampI(c - 1 + m, 0, sn[a] - 1);
            cnt[a] = 3;
        } else {          // linear between the two nearest
            const float b = floorf(gp[a]);
            const float t = gp[a] - b;
            const int c = (int)b;
            wt[a][0] = 1.0f - t; wt[a][1] = t; wt[a][2] = 0.0f;
            idx[a][0] = clampI(c, 0, sn[a] - 1); idx[a][1] = clampI(c + 1, 0, sn[a] - 1); idx[a][2] = idx[a][1];
            cnt[a] = 2;
        }
    }
    float sum = 0.0f;
    for (int c = 0; c < cnt[2]; ++c) {
        const long long oz2 = (long long)sx * sy * idx[2][c];
        for (int b = 0; b < cnt[1]; ++b) {
            const long long oy2 = oz2 + (long long)sx * idx[1][b];
            const float wyz = wt[1][b] * wt[2][c];
            for (int a = 0; a < cnt[0]; ++a) sum += wt[0][a] * wyz * q[oy2 + idx[0][a]];
        }
    }
    return sum;
}

// The water's velocity at a point for the tracers: divergence-free interpolation (`df` != 0, the default) or the
// trilinear one of 2026-11-27 (`df` = 0, kept for comparison).
W3D_HD inline void velocityAtDF(const Grid& g, const float* u, const float* v, const float* w, int df, float x, float y, float z,
                                float& ou, float& ov, float& ow) {
    if (!df) { velocityAt(g, u, v, w, x, y, z, ou, ov, ow); return; }
    ou = sampleLatticeDF(u, g.nx + 1, g.ny, g.nz, 0, 0.0f, 0.5f, 0.5f, g.dx, x, y, z);
    ov = sampleLatticeDF(v, g.nx, g.ny + 1, g.nz, 1, 0.5f, 0.0f, 0.5f, g.dx, x, y, z);
    ow = sampleLatticeDF(w, g.nx, g.ny, g.nz + 1, 2, 0.5f, 0.5f, 0.0f, g.dx, x, y, z);
}

// The tracers' copy of the velocity next to the box walls (2026-11-28): the faces in the wall cells take the
// mirror image of the water beside the wall, the part across the wall reversed.  Then the interpolated field is
// zero across the wall's plane and stays divergence-free up to it (the wall cells' own grid divergence is the
// mirror of the water cells', zero), so no tracer is carried into a wall and none bunch in the half cell in front
// of it.  (With the wall cells' faces held at zero, as the water's particles read them, the tracers piled up in the
// dye cell at the wall wherever the water moved towards it.)  Along the wall the tracers in that half cell then
// move with the first cell's velocity; the solver's wall friction acts through that cell's value.
// Returns the mirrored value of face (i, j, k) of lattice `axis` from the unmirrored field `q` (its own lattice), or
// the face's own value when it is not in a wall.  lo / hi: the first and one-past-the-last water cell along each
// axis; mirror[a][s]: wall a (0 x, 1 y, 2 z), side s (0 low, 1 high) is a closed wall (not the inlet, outlet or an
// open top).  inletLow: the low x wall is an inlet: the faces behind it take the inlet face's value.
//
// The volume flux (2026-11-28, `open` not null: MACWater3D::dyeFluxForm): every face's velocity is multiplied by the
// face's open fraction (the solver's own coefficient: 1 for a whole face, 0 for a face a solid closes).  That is
// the quantity the pressure solve makes divergence-free in the cells a plate cuts (sum of velocity x open area = 0),
// so with it the tracers' field is divergence-free there too and no dye piles up on a plate or thins out in front of
// it.  The price: the cut cells are read as a layer the water seeps through at velocity x open fraction, so the dye
// within a cell of a plate moves slower than the solver's velocity there, and tracers may sit up to about a cell
// inside the plate's surface (not drawn, not exported).  A NUMERICAL DEVICE of the dye's interpolation.
//
// 2026-12-03 (bug scan P2-T1; review D-1, D-2), two rules at the open ends:
//  - the inlet's wall (inletLow with mirror[0][0] = 1): only the faces behind a plane face that carries inflow take that
//    face's value; behind the CLOSED part of the wall the faces mirror like any closed wall.  Before (mirror[0][0] = 0
//    with inletLow) the whole wall copied its plane face, so the closed part let 1/8 of the first water face's speed
//    through and tracers collected in a sheet on it (values over 3 in the first dye cell).
//  - the open outlet (outletHigh): the mirrors of the floor, the side walls and a lid go on through the outlet's
//    column to the grid's end.  Before they stopped at the last water column, the last half cell before the open
//    plane was read half from unmirrored wall faces, and a tracer could dip under the floor there (moveTracer).
struct WallBox { int lo[3] = {0, 0, 0}, hi[3] = {0, 0, 0}; int mirror[3][2] = {{0, 0}, {0, 0}, {0, 0}}; int inletLow = 0; int outletHigh = 0; };
W3D_HD inline float mirroredFace(const WallBox& b, const float* q, const float* open, int axis, int sx, int sy, int i, int j, int k) {
    int p[3] = {i, j, k};
    float sign = 1.0f;
    bool changed = false;
    for (int a = 0; a < 3; ++a) {
        if (a == axis) {   // the face index along its own axis: the wall planes are faces lo and hi
            if (p[a] < b.lo[a]) {
                // behind the inlet's plane: the inflow face's value where that face carries inflow (everywhere, with
                // the rule before 2026-12-03: mirror[0][0] = 0), else the closed wall's mirror
                const bool inflow = (a == 0 && b.inletLow != 0) &&
                    (!b.mirror[a][0] || q[(long long)b.lo[a] + (long long)sx * ((long long)j + (long long)sy * k)] != 0.0f);
                if (inflow) { p[a] = b.lo[a]; changed = true; }
                else if (b.mirror[a][0]) { p[a] = 2 * b.lo[a] - p[a]; sign = -sign; changed = true; }
            } else if (p[a] > b.hi[a]) {
                if (b.mirror[a][1]) { p[a] = 2 * b.hi[a] - p[a]; sign = -sign; changed = true; }
            }
        } else {           // a cell index across: the wall planes lie between cells lo - 1 | lo and hi - 1 | hi
            if (p[a] < b.lo[a]) { if (b.mirror[a][0]) { p[a] = 2 * b.lo[a] - 1 - p[a]; changed = true; } }
            else if (p[a] >= b.hi[a]) { if (b.mirror[a][1]) { p[a] = 2 * b.hi[a] - 1 - p[a]; changed = true; } }
        }
    }
    const long long ownId = (long long)i + (long long)sx * ((long long)j + (long long)sy * k);
    const float own = q[ownId] * (open != nullptr ? open[ownId] : 1.0f);
    if (!changed) return own;
    // the image must lie in the water's box (a wall is two cells thick: one mirror layer is all the tracers read)
    for (int a = 0; a < 3; ++a) {
        int top = (a == axis) ? b.hi[a] : b.hi[a] - 1;
        if (a == 0 && b.outletHigh != 0) top = sx - 1;   // the open outlet's column: the other walls' mirrors go on through it
        if (p[a] < b.lo[a] || p[a] > top) return own;
    }
    const long long img = (long long)p[0] + (long long)sx * ((long long)p[1] + (long long)sy * p[2]);
    return sign * q[img] * (open != nullptr ? open[img] : 1.0f);
}

// The end of the path through the velocity field over `s` seconds (negative: backwards) from (x, y, z), RK2
// midpoint, kept inside the grid.
W3D_HD inline void tracePath(const Grid& g, const float* u, const float* v, const float* w, float s,
                             float& x, float& y, float& z) {
    float a, b, c;
    velocityAt(g, u, v, w, x, y, z, a, b, c);
    const float mx = x + 0.5f * s * a, my = y + 0.5f * s * b, mz = z + 0.5f * s * c;
    velocityAt(g, u, v, w, mx, my, mz, a, b, c);
    x = clampF(x + s * a, 0.0f, (float)g.nx * g.dx);
    y = clampF(y + s * b, 0.0f, (float)g.ny * g.dx);
    z = clampF(z + s * c, 0.0f, (float)g.nz * g.dx);
}

// The dye at a point: trilinear over the 8 surrounding dye cells that are not solid (their weights renormalised;
// 0 when all 8 are solid), and the smallest and largest value of those cells per channel and of the sum of the
// channels (lo / hi: kChannels + 1 entries, the last one the sum's).
W3D_HD inline void sampleDye(const Grid& g, const float* c, const uint8_t* flags, float x, float y, float z,
                             float* val, float* lo, float* hi) {
    const float gx = clampF(x / g.h - 0.5f, 0.0f, (float)(g.fx - 1));
    const float gy = clampF(y / g.h - 0.5f, 0.0f, (float)(g.fy - 1));
    const float gz = clampF(z / g.h - 0.5f, 0.0f, (float)(g.fz - 1));
    const int i0 = clampI((int)gx, 0, g.fx - 2), j0 = clampI((int)gy, 0, g.fy - 2), k0 = clampI((int)gz, 0, g.fz - 2);
    const float tx = gx - (float)i0, ty = gy - (float)j0, tz = gz - (float)k0;
    float sw = 0.0f;
    float s[kChannels], mn[kChannels + 1], mx[kChannels + 1];
    for (int ch = 0; ch < kChannels; ++ch) s[ch] = 0.0f;
    for (int ch = 0; ch <= kChannels; ++ch) { mn[ch] = 1.0e30f; mx[ch] = -1.0e30f; }
    for (int n = 0; n < 8; ++n) {
        const int di = n & 1, dj = (n >> 1) & 1, dk = (n >> 2) & 1;
        const long long id = (long long)(i0 + di) + (long long)g.fx * ((long long)(j0 + dj) + (long long)g.fy * (k0 + dk));
        if (flags[id] == kSolid) continue;
        const float wgt = (di ? tx : 1.0f - tx) * (dj ? ty : 1.0f - ty) * (dk ? tz : 1.0f - tz);
        sw += wgt;
        float sum = 0.0f;
        for (int ch = 0; ch < kChannels; ++ch) {
            const float a = c[kChannels * id + ch];
            s[ch] += wgt * a; sum += a;
            mn[ch] = a < mn[ch] ? a : mn[ch]; mx[ch] = a > mx[ch] ? a : mx[ch];
        }
        mn[kChannels] = sum < mn[kChannels] ? sum : mn[kChannels]; mx[kChannels] = sum > mx[kChannels] ? sum : mx[kChannels];
    }
    if (!(mx[0] >= mn[0])) {
        for (int ch = 0; ch < kChannels; ++ch) val[ch] = 0.0f;
        for (int ch = 0; ch <= kChannels; ++ch) lo[ch] = hi[ch] = 0.0f;
        return;
    }
    for (int ch = 0; ch < kChannels; ++ch) val[ch] = sw > 1.0e-12f ? s[ch] / sw : 0.5f * (mn[ch] + mx[ch]);   // else: only open corners of zero weight
    for (int ch = 0; ch <= kChannels; ++ch) { lo[ch] = mn[ch]; hi[ch] = mx[ch]; }
}

W3D_HD inline void cellCentre(const Grid& g, long long id, float& x, float& y, float& z) {
    const long long i = id % g.fx, r = id / g.fx;
    const long long j = r % g.fy, k = r / g.fy;
    x = ((float)i + 0.5f) * g.h; y = ((float)j + 0.5f) * g.h; z = ((float)k + 0.5f) * g.h;
}

// Boundary cells before a step: inlet cells take the layout (kChannels floats per (j, k) of the dye grid), outlet
// cells the value of the cell in front of the outlet (i = iFront, the last dye cell inside the box), solid cells 0.
W3D_HD inline void boundaryCell(const Grid& g, long long id, const uint8_t* flags, const float* inlet, int iFront, float* c) {
    const uint8_t t = flags[id];
    if (t == kFluid) return;
    const long long r = id / g.fx;   // j + fy k
    const long long front = (long long)iFront + (long long)g.fx * r;
    for (int ch = 0; ch < kChannels; ++ch) {
        float v = 0.0f;
        if (t == kInlet) v = inlet[kChannels * r + ch];
        else if (t == kOutlet && flags[front] == kFluid) v = c[kChannels * front + ch];
        c[kChannels * id + ch] = v;
    }
}

// Step 1: hat = the dye at the start of the backward path (boundary cells keep their value).
W3D_HD inline void forwardCell(const Grid& g, long long id, const float* u, const float* v, const float* w,
                               const float* c, const uint8_t* flags, float dt, float* hat) {
    if (flags[id] != kFluid) { for (int ch = 0; ch < kChannels; ++ch) hat[kChannels * id + ch] = c[kChannels * id + ch]; return; }
    float x, y, z;
    cellCentre(g, id, x, y, z);
    tracePath(g, u, v, w, -dt, x, y, z);
    float val[kChannels], lo[kChannels + 1], hi[kChannels + 1];
    sampleDye(g, c, flags, x, y, z, val, lo, hi);
    for (int ch = 0; ch < kChannels; ++ch) hat[kChannels * id + ch] = val[ch];
}

// Step 2: the MacCormack correction with the revert rule.  `limited` = 0 gives the plain semi-Lagrangian step (hat).
W3D_HD inline void correctCell(const Grid& g, long long id, const float* u, const float* v, const float* w,
                               const float* c, const float* hat, const uint8_t* flags, float dt, int limited, float* out) {
    if (flags[id] != kFluid || !limited) { for (int ch = 0; ch < kChannels; ++ch) out[kChannels * id + ch] = hat[kChannels * id + ch]; return; }
    float cx, cy, cz;
    cellCentre(g, id, cx, cy, cz);
    float x = cx, y = cy, z = cz;
    tracePath(g, u, v, w, -dt, x, y, z);
    float val[kChannels], lo[kChannels + 1], hi[kChannels + 1];
    sampleDye(g, c, flags, x, y, z, val, lo, hi);
    x = cx; y = cy; z = cz;
    tracePath(g, u, v, w, dt, x, y, z);
    float back[kChannels], blo[kChannels + 1], bhi[kChannels + 1];
    sampleDye(g, hat, flags, x, y, z, back, blo, bhi);
    const float eps = 1.0e-6f;   // float rounding of a value that sits on its bound
    float r[kChannels];
    float sum = 0.0f;
    bool keep = true;
    for (int ch = 0; ch < kChannels; ++ch) {
        r[ch] = hat[kChannels * id + ch] + 0.5f * (c[kChannels * id + ch] - back[ch]);
        if (r[ch] < lo[ch] - eps || r[ch] > hi[ch] + eps) keep = false;
        r[ch] = clampF(r[ch], lo[ch], hi[ch]);
        sum += r[ch];
    }
    if (sum < lo[kChannels] - eps || sum > hi[kChannels] + eps) keep = false;
    for (int ch = 0; ch < kChannels; ++ch) out[kChannels * id + ch] = keep ? r[ch] : hat[kChannels * id + ch];
}

// The dye carried across the inlet plane (x = iIn dx) and the outlet plane (x = iOut dx) at one (j, k) of the dye
// grid during a step of dt: face velocity of the water face behind it (the dye field's velocity: inflow faces set)
// x dye cell face area x dt x the value carried (inlet: the layout; outlet: the last fluid cell in front).
// in / out: kChannels entries each.
W3D_HD inline void planeFlux(const Grid& g, int jk, const float* u, const float* c, const uint8_t* flags,
                             const float* inlet, int iIn, int iOut, float dt, double* in, double* out) {
    const int j = jk % g.fy, k = jk / g.fy;
    const int cj = j / g.f, ck = k / g.f;
    const double area = (double)g.h * (double)g.h;
    for (int ch = 0; ch < kChannels; ++ch) in[ch] = out[ch] = 0.0;
    if (iIn > 0) {
        const long long inside = (long long)iIn * g.f + (long long)g.fx * ((long long)j + (long long)g.fy * k);
        const long long ghost = inside - 1;
        const float ui = u[(long long)iIn + (long long)(g.nx + 1) * ((long long)cj + (long long)g.ny * ck)];
        if (ui > 0.0f && flags[ghost] == kInlet)
            for (int ch = 0; ch < kChannels; ++ch) in[ch] = (double)ui * area * dt * inlet[kChannels * jk + ch];
    }
    if (iOut > 0 && iOut < g.nx) {
        const long long front = (long long)iOut * g.f - 1 + (long long)g.fx * ((long long)j + (long long)g.fy * k);
        const float uo = u[(long long)iOut + (long long)(g.nx + 1) * ((long long)cj + (long long)g.ny * ck)];
        if (uo > 0.0f && flags[front] == kFluid && flags[front + 1] == kOutlet)
            for (int ch = 0; ch < kChannels; ++ch) out[ch] = (double)uo * area * dt * c[kChannels * front + ch];
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Tracer particles (2026-11-28; MACWater3D::dyeScheme 1, the default): the dye is carried by particles of its own
// (not the water's FLIP particles; the reseeding never touches them).  A tracer is 4 floats: x, y, z in grid metres
// and its colour (the channel 0, 1 or 2 as a float; below 0: the slot is free).  It is born at the inlet plane where the layout has dye, one
// per `spacing` of water that comes in per column of a lattice of that spacing (so each stands for spacing^3 of dyed
// water), keeps its colour for life and is removed past the outlet.  Every step it moves through the water's
// velocity as the projection left it; no value is ever averaged with a neighbour's, so the scheme has no numerical
// diffusion.  The dye grid's value is a count: each tracer's shares (tracerShares) x (spacing / h)^3, the cell
// mean a camera pixel of that size would record, with sampling noise.  No physical diffusion (real dye:
// about 4e-10 m^2/s, 0.4 mm over the channel's length, below the dye cell).

// The SDF solids' signed distance (negative inside) from the water grid's node values ((nx+1)(ny+1)(nz+1)) and its
// gradient, trilinear (as MACWater3D::solidPhiAt).
W3D_HD inline float solidPhiNode(const Grid& g, const float* phiN, float x, float y, float z, float* gx, float* gy, float* gz) {
    const int sx = g.nx + 1, sy = g.ny + 1;
    const float fx = clampF(x / g.dx, 0.0f, (float)g.nx), fy = clampF(y / g.dx, 0.0f, (float)g.ny), fz = clampF(z / g.dx, 0.0f, (float)g.nz);
    const int i = clampI((int)fx, 0, g.nx - 1), j = clampI((int)fy, 0, g.ny - 1), k = clampI((int)fz, 0, g.nz - 1);
    const float tx = fx - (float)i, ty = fy - (float)j, tz = fz - (float)k;
    const long long o = (long long)i + (long long)sx * ((long long)j + (long long)sy * k);
    const long long oy = sx, oz = (long long)sx * sy;
    const float p000 = phiN[o], p100 = phiN[o + 1], p010 = phiN[o + oy], p110 = phiN[o + oy + 1];
    const float p001 = phiN[o + oz], p101 = phiN[o + oz + 1], p011 = phiN[o + oz + oy], p111 = phiN[o + oz + oy + 1];
    const float c00 = p000 + (p100 - p000) * tx, c10 = p010 + (p110 - p010) * tx;
    const float c01 = p001 + (p101 - p001) * tx, c11 = p011 + (p111 - p011) * tx;
    const float c0 = c00 + (c10 - c00) * ty, c1 = c01 + (c11 - c01) * ty;
    const float inv = 1.0f / g.dx;
    const float dx00 = p100 - p000, dx10 = p110 - p010, dx01 = p101 - p001, dx11 = p111 - p011;
    *gx = ((dx00 + (dx10 - dx00) * ty) * (1.0f - tz) + (dx01 + (dx11 - dx01) * ty) * tz) * inv;
    *gy = ((c10 - c00) * (1.0f - tz) + (c11 - c01) * tz) * inv;
    *gz = (c1 - c0) * inv;
    return c0 + (c1 - c0) * tz;
}

// Where the tracers may be: the water's box (the faces of the box walls), grid metres.
// legacy = 1: the outlet test before 2026-12-03 (moveTracer), kept for one release (MACWater3D::dyeWallsBefore).
struct TracerBox { float lo[3] = {0, 0, 0}, hi[3] = {0, 0, 0}; int legacy = 0; };

W3D_HD inline long long dyeCellOf(const Grid& g, float x, float y, float z) {
    const int i = clampI((int)(x / g.h), 0, g.fx - 1), j = clampI((int)(y / g.h), 0, g.fy - 1), k = clampI((int)(z / g.h), 0, g.fz - 1);
    return (long long)i + (long long)g.fx * ((long long)j + (long long)g.fy * k);
}

// The velocity a tracer is moved with (2026-11-28, the dye next to plates).  Away from SDF solids: the water's
// projected velocity, trilinear (velocityAt).  Next to an SDF solid that field is not tangent to the surface: the
// faces inside the solid hold values extrapolated from the water, so the interpolated velocity carries tracers into
// the surface, where they were pushed back and piled up (0.2 % of the dye in cells of up to 10 x the full value).
// Within `band` (m) of the surface the part of the velocity along the surface's normal is therefore rebuilt: it is
// the normal part found `band` out along the normal (where no face of the stencil lies in the solid) times
// distance / band: zero on the surface, linear in between.  The part along the surface is kept as interpolated.
// That is the shape continuity gives next to a wall when the flow along it changes little across the band
// (d v_n / d n = - the divergence of the flow along the wall), so tracers neither reach the surface nor thin out
// in front of it.  A NUMERICAL DEVICE for the interpolation (the water's velocity on the grid is not changed).
// `near`: per water cell, 1 where an SDF solid is closer than the band (nullptr: every cell is tested); band 0: off.
W3D_HD inline void tracerVelocity(const Grid& g, const float* u, const float* v, const float* w, const float* phiN,
                                  const uint8_t* near, float band, int df, float x, float y, float z, float& ou, float& ov, float& ow) {
    velocityAtDF(g, u, v, w, df, x, y, z, ou, ov, ow);
    if (phiN == nullptr || !(band > 0.0f)) return;
    if (near != nullptr) {
        const int ci = clampI((int)(x / g.dx), 0, g.nx - 1), cj = clampI((int)(y / g.dx), 0, g.ny - 1), ck = clampI((int)(z / g.dx), 0, g.nz - 1);
        if (!near[(long long)ci + (long long)g.nx * ((long long)cj + (long long)g.ny * ck)]) return;
    }
    float gx, gy, gz;
    const float phi = solidPhiNode(g, phiN, x, y, z, &gx, &gy, &gz);
    if (phi >= band) return;
    const float len2 = gx * gx + gy * gy + gz * gz;
    if (!(len2 > 1.0e-8f)) return;
    const float inv = 1.0f / sqrtf(len2);
    const float nx = gx * inv, ny = gy * inv, nz = gz * inv;
    const float r = band - phi;                    // to the band's edge along the normal (also from inside the solid)
    float ax, ay, az;
    velocityAtDF(g, u, v, w, df, x + r * nx, y + r * ny, z + r * nz, ax, ay, az);
    const float want = (ax * nx + ay * ny + az * nz) * ((phi > 0.0f ? phi : 0.0f) / band);
    const float vn = ou * nx + ov * ny + ow * nz;
    ou += (want - vn) * nx; ov += (want - vn) * ny; ow += (want - vn) * nz;
}

// One step of a tracer at p (x, y, z): RK2 midpoint, second order in time too: the first slope from the field at
// the start of the step (u0: the projected field of the step before), the second at the half-way point from the
// mean of that and this step's field (um); both through tracerVelocity (`df`: the divergence-free interpolation;
// the wall band next to SDF solids).  Then:
// past the outlet -> returns 1 (it has left); inside an SDF solid -> pushed out to its surface along the SDF's
// gradient (a guard: with the wall band a tracer hardly ever gets there; band 0 = the rule before 2026-11-28, where
// this push-out was what kept the dye out of the plates; solidDepth > 0, with the volume flux: a tracer may sit up
// to that far inside the surface); kept inside the box; still inside a solid -> it stays where it was.  Returns 0
// otherwise, 2 when it was pushed out (counted).
// Free surface (2026-11-29, MACWater3D::dyeFreeSurface; `liquid` = the water grid's liquid cells of the step, 1 =
// liquid; nullptr = no such rule, the full channel): a tracer whose water cell after its step is not liquid and has
// no liquid cell among its 26 neighbours has left the water -> returns 3 (the caller removes it and counts it).
W3D_HD inline bool tracerNearLiquid(const Grid& g, const uint8_t* liquid, float x, float y, float z) {
    const int ci = clampI((int)(x / g.dx), 0, g.nx - 1), cj = clampI((int)(y / g.dx), 0, g.ny - 1), ck = clampI((int)(z / g.dx), 0, g.nz - 1);
    for (int c = -1; c <= 1; ++c)
        for (int b = -1; b <= 1; ++b)
            for (int a = -1; a <= 1; ++a) {
                const int i = ci + a, j = cj + b, k = ck + c;
                if (i < 0 || j < 0 || k < 0 || i >= g.nx || j >= g.ny || k >= g.nz) continue;
                if (liquid[(long long)i + (long long)g.nx * ((long long)j + (long long)g.ny * k)] != 0) return true;
            }
    return false;
}
W3D_HD inline int moveTracer(const Grid& g, const float* u0, const float* v0, const float* w0,
                             const float* um, const float* vm, const float* wm, const uint8_t* flags, const float* phiN,
                             const uint8_t* near, float band, int df, float solidDepth, const TracerBox& box, float dt, float* p,
                             const uint8_t* liquid = nullptr) {
    const float x0 = p[0], y0 = p[1], z0 = p[2];
    float a, b, c;
    tracerVelocity(g, u0, v0, w0, phiN, near, band, df, x0, y0, z0, a, b, c);
    tracerVelocity(g, um, vm, wm, phiN, near, band, df, x0 + 0.5f * dt * a, y0 + 0.5f * dt * b, z0 + 0.5f * dt * c, a, b, c);
    float x = x0 + dt * a, y = y0 + dt * b, z = z0 + dt * c;
    if (box.legacy != 0) {
        if (flags[dyeCellOf(g, x, y, z)] == kOutlet) return 1;
    } else {
        // Past the outlet's plane the tracer has left, wherever its y and z ended, as the water's particles do
        // (2026-12-03, bug scan P2-T1 / review D-1).  Before, an end point past the plane but under the floor (or in a
        // side wall) lay in a wall cell: the tracer was put back at the floor's edge 0.001 dye cell inside the plane,
        // from where the same step repeats, so it never left (dye values of 18-42 on the catch chamber's floor).
        const float e0 = 1.0e-3f * g.h;
        if (flags[dyeCellOf(g, x, clampF(y, box.lo[1] + e0, box.hi[1] - e0), clampF(z, box.lo[2] + e0, box.hi[2] - e0))] == kOutlet) return 1;
    }
    // where the push-out puts a tracer: just outside the surface (solidDepth 0), or, with the volume flux, no
    // deeper than solidDepth inside it (the flux field is zero deeper in: a guard against creeping through a plate)
    const float gap = solidDepth > 0.0f ? -solidDepth : 0.01f * g.dx;
    int pushed = 0;
    if (phiN != nullptr) {
        bool test = true;
        if (near != nullptr) {
            const int ci = clampI((int)(x / g.dx), 0, g.nx - 1), cj = clampI((int)(y / g.dx), 0, g.ny - 1), ck = clampI((int)(z / g.dx), 0, g.nz - 1);
            test = near[(long long)ci + (long long)g.nx * ((long long)cj + (long long)g.ny * ck)] != 0;
        }
        for (int it = 0; test && it < 2; ++it) {
            float gx, gy, gz;
            const float phi = solidPhiNode(g, phiN, x, y, z, &gx, &gy, &gz);
            if (phi >= gap) break;
            const float len2 = gx * gx + gy * gy + gz * gz;
            if (!(len2 > 1.0e-8f)) break;
            const float s = (gap - phi) / len2;
            x += s * gx; y += s * gy; z += s * gz;
            pushed = 2;
        }
    }
    const float e = 1.0e-3f * g.h;
    x = clampF(x, box.lo[0] + e, box.hi[0] - e);
    y = clampF(y, box.lo[1] + e, box.hi[1] - e);
    z = clampF(z, box.lo[2] + e, box.hi[2] - e);
    const uint8_t t = flags[dyeCellOf(g, x, y, z)];
    if (t == kOutlet) return 1;
    bool inside = false;
    if (t == kSolid) {
        if (phiN == nullptr) inside = true;                    // a voxel solid
        else { float gx, gy, gz; inside = solidPhiNode(g, phiN, x, y, z, &gx, &gy, &gz) < (solidDepth > 0.0f ? -1.5f * solidDepth : 0.0f); }   // else: a cut cell, its water side
    }
    if (inside) { x = x0; y = y0; z = z0; }
    p[0] = x; p[1] = y; p[2] = z;
    if (liquid != nullptr && !tracerNearLiquid(g, liquid, x, y, z)) return 3;   // left the water (dyeFreeSurface)
    return pushed;
}

// The dye cells a tracer counts in and its share in each (returns how many, at most 8; a share of a cell that is
// not water has the weight 0).  tent = 0: its own dye cell (the plain count: edges 0.8 cells wide, most grain).
// tent = 1 (default): spread over the 8 nearest cell centres with trilinear weights (the "cloud-in-cell" count of
// particle methods: the cell mean seen through a one-cell tent, edges 1.1 cells wide, about half the grain).
// Since 2026-11-28 the count of a cell is divided by the part of its tent (or of the cell) that lies in the water
// (MACWater3D::dyeNorm*, made once from the walls and the solids' distance field), so a cell next to a wall or cut
// by a plate reads the concentration of its water: not dimmed, and the tracers in the water part of a cell whose
// centre lies in a plate are no longer left out.  (Before: a share that fell into a wall went to the tracer's own
// cell, and a cell with its centre in a plate was not counted at all.)
W3D_HD inline int tracerShares(const Grid& g, const uint8_t* flags, const float* p, int tent, long long* ids, float* wts) {
    const long long home = dyeCellOf(g, p[0], p[1], p[2]);
    if (!tent) { ids[0] = home; wts[0] = flags[home] == kFluid ? 1.0f : 0.0f; return 1; }
    const float gx = p[0] / g.h - 0.5f, gy = p[1] / g.h - 0.5f, gz = p[2] / g.h - 0.5f;
    const float fx = floorf(gx), fy = floorf(gy), fz = floorf(gz);
    const int i0 = (int)fx, j0 = (int)fy, k0 = (int)fz;
    const float tx = gx - fx, ty = gy - fy, tz = gz - fz;
    for (int n = 0; n < 8; ++n) {
        const int di = n & 1, dj = (n >> 1) & 1, dk = (n >> 2) & 1;
        const int i = i0 + di, j = j0 + dj, k = k0 + dk;
        long long id = home;
        float wgt = 0.0f;
        if (i >= 0 && j >= 0 && k >= 0 && i < g.fx && j < g.fy && k < g.fz) {
            const long long c = (long long)i + (long long)g.fx * ((long long)j + (long long)g.fy * k);
            if (flags[c] == kFluid) { id = c; wgt = (di ? tx : 1.0f - tx) * (dj ? ty : 1.0f - ty) * (dk ? tz : 1.0f - tz); }
        }
        ids[n] = id;
        wts[n] = wgt;
    }
    return 8;
}

// A 0..1 number from two integers (the seeding's small offsets; the same on the CPU and the card).
W3D_HD inline float hash01(uint32_t a, uint32_t b) {
    uint32_t h = a * 0x9E3779B1u ^ (b + 0x7F4A7C15u) * 0x85EBCA77u;
    h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 12; h *= 0x297A2D39u; h ^= h >> 15;
    return (float)(h >> 8) * (1.0f / 16777216.0f);
}

}  // namespace water3d_dye
