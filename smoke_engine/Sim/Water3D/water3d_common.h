#pragma once

#include <cmath>
#include <cstdint>

// Helpers below marked W3D_HD are compiled for the device too (no std calls
// inside them), so both backends run the same arithmetic.
#if defined(__CUDACC__)
#define W3D_HD __host__ __device__
#else
#define W3D_HD
#endif

namespace water3d_internal {

// Particle relaxation (push-apart after seeding) keeps every particle inside
// the cell it was binned in, this margin (in cells) away from the cell faces,
// and inside the particle bounds of the box.  The cell bins therefore stay
// valid through the relaxation and the transfer can run on them directly.
constexpr float kRelaxCellMargin = 0.02f;

W3D_HD inline float relaxClampAxis(float value, int cell, float dx, float lo, float hi) {
    float a = ((float)cell + kRelaxCellMargin) * dx;
    float b = ((float)cell + 1.0f - kRelaxCellMargin) * dx;
    if (a < lo) a = lo;
    if (b > hi) b = hi;
    if (b < a) b = a;
    return value < a ? a : (value > b ? b : value);
}

// Params::inflowParticlesToFace (plan step 13, 2026-11-25): every particle is
// held half a cell from the box walls, but in front of an emitter's inflow
// face on the box border a particle may sit between the face and that half
// cell (kInflowFaceMargin cells from the face).  Without it the inlet's new
// particles were pinned to the plane half a cell out, the first cell held
// 0.61-0.77 of its particles and the density projection answered with a sink
// (step 12: 0.93 Q behind the inlet).  Bits of MACWater3D::inflowSides() per
// cell (the cell in front of the face): bit 2a = face on the cell's lower
// side along axis a, bit 2a + 1 = upper side.
constexpr float kInflowFaceMargin = 0.01f;
// Bit 6 of the same mask: the cell lies within kInflowNearCells cells behind
// an inflow face on the border (the face's front cell included).  The density
// projection treats such a cell like a surface cell (only pile-ups over 30 %
// are relaxed, no deficit): the emitter delivers exactly Q in particles, so a
// deficit there is the emission's sampling (new particles arrive in sheets),
// not lost water.  Without it a few hundred cells behind the inlet dipped
// just past the 10 % dead band on some steps and their sinks put noise of
// twice the laminar pressure drop into the duct's pressure at water (step 13).
constexpr unsigned kInflowNearBit = 0x40u;
// Params::densityMeanOutletBand: the part of v beyond +-band (band <= 0: v).
W3D_HD inline float softThreshold(float v, float band) {
    if (!(band > 0.0f)) return v;
    return v > band ? v - band : (v < -band ? v + band : 0.0f);
}
constexpr int kInflowNearCells = 3;

// The particle bounds [lo, hi] along one axis for a particle whose (border-
// clamped) cell carries `bits`; lo / hi are the half-cell bounds otherwise.
W3D_HD inline void inflowAxisBounds(unsigned bits, int axis, int bt, int n, float dx, float& lo, float& hi) {
    if (bits & (1u << (2 * axis))) lo = ((float)bt + kInflowFaceMargin) * dx;
    if (bits & (1u << (2 * axis + 1))) hi = ((float)(n - bt) - kInflowFaceMargin) * dx;
}

// The cell inside the box's open part (border cells excluded) that holds a
// particle at x along one axis: the cell whose inflow bits decide its bounds.
W3D_HD inline int inflowCellAxis(float x, float dx, int bt, int n) {
    int c = (int)floorf(x / dx);
    if (c < bt) c = bt;
    if (c > n - bt - 1) c = n - bt - 1;
    return c;
}

inline int clampi(int v, int lo, int hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

inline float clampf(float v, float lo, float hi) {
    if (!std::isfinite(v)) return lo;
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

inline float clamp01(float v) {
    return clampf(v, 0.0f, 1.0f);
}


// Faces with an open area fraction at or below this count as closed (the
// cut-cell weight would only add a nearly singular row).
inline constexpr float kFaceClosedThreshold = 1.0e-3f;

inline float faceOpenRaw(float v) {
    return clamp01(v);
}

// The weight of a face in the pressure solve and the divergence: its open
// area fraction (variational cut cells, Batty, Bertails, Bridson 2007), zero
// at or below kFaceClosedThreshold.  Exactly 1 for a full face.  (Before plan
// row 5 it was ((f - 0.05) / 0.95)^2 and also scaled sampled velocities; no
// caller set fractions then.)
inline float faceOpenCoeff(float v) {
    const float open = faceOpenRaw(v);
    if (open <= kFaceClosedThreshold) return 0.0f;
    return open;
}

// Quadratic B-spline weights along one axis.
// `f` is the sample position in node-lattice units (node n sits at f == n).
// Returns the first node index and the three weights for nodes base, base+1,
// base+2.  The weights sum to one and the second moment is exactly 1/4
// (in cell units) for every f, which is what makes the APIC inertia tensor
// D_p = (dx^2/4) I a constant [Jiang et al. 2015; Ding, Shinar, Schroeder 2019].
inline void quadraticBSpline1D(float f, int& base, float w[3]) {
    base = (int)std::floor(f - 0.5f);
    const float t = f - (float)base;  // in [0.5, 1.5)
    w[0] = 0.5f * (1.5f - t) * (1.5f - t);
    w[1] = 0.75f - (t - 1.0f) * (t - 1.0f);
    w[2] = 0.5f * (t - 0.5f) * (t - 0.5f);
}

// APIC: C_p = B_p D_p^{-1} with D_p = (dx^2/4) I for the quadratic kernel.
inline float apicInverseInertia(float dx) {
    return (dx > 0.0f) ? (4.0f / (dx * dx)) : 0.0f;
}

// Particle count bands used by reseeding (Zhu & Bridson 2005 style):
// cells deep inside the liquid are topped up when they fall below the low
// band and thinned when they exceed the high band.  Surface cells are never
// touched so reseeding cannot create or destroy liquid volume.
inline int reseedLowBand(int particlesPerCell) {
    const int ppc = particlesPerCell < 1 ? 1 : particlesPerCell;
    const int low = (ppc * 3) / 8;
    return low < 1 ? 1 : low;
}

inline int reseedHighBand(int particlesPerCell) {
    const int ppc = particlesPerCell < 1 ? 1 : particlesPerCell;
    const int high = (ppc * 3) / 2;
    return high < ppc + 1 ? ppc + 1 : high;
}

// Reseeding moves particles between FACE-ADJACENT interior cells only
// (2026-11-19).  A sparse interior cell (under the low band) receives one
// particle per pass from each interior face neighbour that is full (at least
// particlesPerCell): a donor loses one particle for each receiver it serves,
// serving -x, +x, -y, +y, -z, +z in that order while it keeps at least half
// of particlesPerCell.  Where no cell is full (a film of one or two particles
// per cell) nothing moves: with any richer neighbour as a donor the particles
// of a floor film were re-created once a second each.  The
// rule reads the counts of a cell and its six neighbours only, so the donor
// and the receiver derive the same transfers from the same counts (the CUDA
// kernels evaluate it per cell, the CPU loop per donor): every particle
// deleted is matched by one created in the next cell, the particle count is
// conserved exactly, nothing moves further than one cell and nothing crosses
// a solid (interior cells are whole cells; the face between two of them is
// open).  NUMERICAL DEVICE: it keeps the sampling of the liquid even; the
// new particle takes the grid velocity at its place.
// Before that date thinning and refilling were budgeted over the whole grid
// ("pinned to the injected mass"): particles deleted in a crowded cell came
// back in any sparse interior cell, which carried liquid between bodies that
// do not touch.  Measured in the viewer's tank: 12.6 % of the water of an
// overflowing glass moved to the floor film outside it in 20 s, 10 % of a
// draining pipe's water to the tank floor.
// neighbour(d): the count of the neighbour in direction d (0 -x, 1 +x, 2 -y,
// 3 +y, 4 -z, 5 +z) when it is an interior cell, else -1.  Returns the bit
// mask of the directions the donor (an interior cell holding `count`) gives
// one particle to.
template <typename NeighbourCount>
W3D_HD inline int reseedGiveMask(int count, int lowBand, int particlesPerCell, NeighbourCount&& neighbour) {
    if (count < particlesPerCell) return 0;
    const int keep = (particlesPerCell / 2 > lowBand) ? particlesPerCell / 2 : lowBand;
    int spare = count - keep;
    int mask = 0;
    for (int d = 0; d < 6 && spare > 0; ++d) {
        const int c = neighbour(d);
        if (c < 0 || c >= lowBand) continue;
        mask |= 1 << d;
        --spare;
    }
    return mask;
}

// Density projection (velocity form of the implicit density projection,
// Kugelstadt et al. 2021).  The particle number density is blurred over liquid
// cells only: `blurredDensity` is the blur of count/ppc on liquid cells and
// `liquidFraction` the blur of the liquid indicator, so their ratio is the
// liquid-normalised density and a fraction below one means the blur support
// touches air.  Cells that touch air are only corrected when compressed (a
// partially filled surface cell is not rarefied).  Returns the target
// divergence in 1/s that makes the error decay with time constant 1/invTau;
// `rawErr` receives the (surface-clamped) relative error for statistics.
// `meanErr` is the mean relative error over interior cells (noise-free): the
// part of it inside the dead band is added to every interior cell so a
// uniform density offset, which the local dead band would leave alone, is
// corrected too and the liquid level follows the injected mass exactly.
// `fullFraction`: the liquid's share of the open space in the blur's support
// (1 = no air in it).  Without SDF solids it is liquidFraction itself.  With
// them liquidFraction is the blur of the cells' OPEN volume and stays under 1
// within two cells of every cut cell although no air is near: taken for the
// interior test, a glass 7 cells deep had one row of interior cells, the
// rarefied rows below a pour were never refilled and the particles sorted
// themselves into layers (0.8 of the nominal density low down, 1.3-1.4 under
// the surface, 30 s after a pour; a grid-aligned cup stayed at 1.00; audit of
// 2026-11-19).  The share is liquidFraction over the same blur of the open
// volume of every cell that is not solid.
inline float densityTargetDivergence(float blurredDensity, float liquidFraction, float fullFraction, bool surface,
                                     float deadBand, float maxErr, float invTau, float meanErr, float& rawErr) {
    rawErr = 0.0f;
    if (liquidFraction <= 1.0e-6f) return 0.0f;
    float err = blurredDensity / liquidFraction - 1.0f;
    const bool interior = !surface && fullFraction > 0.999f;
    if (!interior && err < 0.0f) err = 0.0f;
    rawErr = err;
    // Cells whose blur touches air hold a fluctuating particle count by
    // nature; a wider band there keeps the projection from stirring the
    // surface while still relaxing real pile-ups (> 30 %).
    const float band = interior ? deadBand : (deadBand > 0.3f ? deadBand : 0.3f);
    if (err > band) err -= band;
    else if (err < -band) err += band;
    else err = 0.0f;
    if (interior) {
        float g = meanErr;
        if (g > deadBand) g = deadBand;
        else if (g < -deadBand) g = -deadBand;
        err += g;
    }
    if (err > maxErr) err = maxErr;
    else if (err < -maxErr) err = -maxErr;
    // Pile-ups under the surface relax four times more slowly than the
    // interior: fast corrections there kept a settled surface churning.
    return err * (interior ? invTau : 0.25f * invTau);
}

inline float densityTargetDivergence(float blurredDensity, float liquidFraction, bool surface,
                                     float deadBand, float maxErr, float invTau, float meanErr, float& rawErr) {
    return densityTargetDivergence(blurredDensity, liquidFraction, liquidFraction, surface, deadBand, maxErr, invTau, meanErr, rawErr);
}

// Separable triangular blur {1,2,3,2,1} along one axis, skipping solid cells
// and renormalising over the taps used.  Shared by the density raster and the
// density projection so both backends smooth identically.
inline void blurTriangular5Axis(const float* src, float* dst, const uint8_t* solid,
                                int nx, int ny, int nz, int axis) {
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                const int id = i + nx * (j + ny * k);
                if (solid[id]) { dst[id] = 0.0f; continue; }
                float acc = 0.0f;
                float wsum = 0.0f;
                for (int off = -2; off <= 2; ++off) {
                    int ii = i, jj = j, kk = k;
                    if (axis == 0) ii += off; else if (axis == 1) jj += off; else kk += off;
                    if (ii < 0 || ii >= nx || jj < 0 || jj >= ny || kk < 0 || kk >= nz) continue;
                    const int nid = ii + nx * (jj + ny * kk);
                    if (solid[nid]) continue;
                    const float wgt = (float)(3 - (off < 0 ? -off : off));
                    acc += wgt * src[nid];
                    wsum += wgt;
                }
                dst[id] = (wsum > 0.0f) ? (acc / wsum) : src[id];
            }
        }
    }
}

// The same blur for the display raster: a solid cell ends the taps on its
// side (the blur above skips it and reads on beyond).  Read through a wall,
// the water on one side of a 2-cell wall showed on the other: a pipe with
// water running over it was drawn wet inside its dry bore (2026-11-19).
// With no solid between the taps the result is the one above.
inline void blurTriangular5AxisWalled(const float* src, float* dst, const uint8_t* solid,
                                      int nx, int ny, int nz, int axis) {
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                const int id = i + nx * (j + ny * k);
                if (solid[id]) { dst[id] = 0.0f; continue; }
                float acc = 3.0f * src[id];
                float wsum = 3.0f;
                for (int side = -1; side <= 1; side += 2) {
                    for (int step = 1; step <= 2; ++step) {
                        int ii = i, jj = j, kk = k;
                        if (axis == 0) ii += side * step; else if (axis == 1) jj += side * step; else kk += side * step;
                        if (ii < 0 || ii >= nx || jj < 0 || jj >= ny || kk < 0 || kk >= nz) break;
                        const int nid = ii + nx * (jj + ny * kk);
                        if (solid[nid]) break;
                        const float wgt = (float)(3 - step);
                        acc += wgt * src[nid];
                        wsum += wgt;
                    }
                }
                dst[id] = acc / wsum;
            }
        }
    }
}

// MAC face classification against voxel solids (free-slip walls), shared by
// both backends (device mirror: faceKindDev in the CUDA backend).
//   kFaceOpen        neither owner cell is solid: carries fluid velocity.
//   kFaceNormal      exactly one owner is solid (or the box wall): the
//                    no-penetration face, always zero, never extrapolated into.
//   kFaceTangential  both owners solid but a cell beside them, across the
//                    face's plane, is open: the face runs along a wall and is
//                    filled by extrapolation, so particles near the wall sample
//                    the free-slip tangential velocity instead of a one-cell
//                    no-slip layer (which made liquid stick to walls).
//   kFaceDeep        both owners solid with nothing open beside them: zero.
// Outside the grid counts as solid, except above the open top.
enum FaceKind : uint8_t { kFaceOpen = 0, kFaceNormal = 1, kFaceTangential = 2, kFaceDeep = 3 };

template <typename SolidAt>   // SolidAt(i, j, k) -> bool, only called inside the grid
inline FaceKind classifyFace(int axis, int i, int j, int k, int nx, int ny, int nz, bool openTop, SolidAt solidAt) {
    auto inside = [&](int ci, int cj, int ck) {
        return ci >= 0 && cj >= 0 && ck >= 0 && ci < nx && cj < ny && ck < nz;
    };
    int ai = i, aj = j, ak = k;              // owner behind the face
    if (axis == 0) --ai; else if (axis == 1) --aj; else --ak;
    const int bi = i, bj = j, bk = k;        // owner ahead of the face
    const bool aIn = inside(ai, aj, ak);
    const bool bIn = inside(bi, bj, bk);
    const bool aSolid = aIn ? solidAt(ai, aj, ak) : true;
    const bool bSolid = bIn ? solidAt(bi, bj, bk) : !(axis == 1 && bj == ny && openTop);
    if (!aSolid && !bSolid) return kFaceOpen;
    if (aSolid != bSolid) return kFaceNormal;
    const int d1 = (axis == 0) ? 1 : 0;      // the two axes across the face's plane
    const int d2 = (axis == 2) ? 1 : 2;
    const int owners[2][3] = {{ai, aj, ak}, {bi, bj, bk}};
    const bool ownerIn[2] = {aIn, bIn};
    for (int o = 0; o < 2; ++o) {
        if (!ownerIn[o]) continue;
        for (int d = 0; d < 2; ++d) {
            const int axisD = (d == 0) ? d1 : d2;
            for (int s = -1; s <= 1; s += 2) {
                int ci = owners[o][0], cj = owners[o][1], ck = owners[o][2];
                if (axisD == 0) ci += s; else if (axisD == 1) cj += s; else ck += s;
                if (inside(ci, cj, ck) && !solidAt(ci, cj, ck)) return kFaceTangential;
            }
        }
    }
    return kFaceDeep;
}

// Ghost-fluid free surface (Enright et al. 2003, Gibou et al. 2002, as in
// Bridson's book): for a liquid cell next to an air cell the pressure is zero
// at the actual surface instead of at the air cell centre.  With the liquid
// fraction rho of each cell (particle density, 1 = full) the surface sits
//   theta = clamp((rho_liq - 0.5) / (rho_liq - rho_air), kGhostThetaMin, 1)
// of the way from the liquid cell centre to the air cell centre, and both the
// Dirichlet coupling in the matrix and the pressure gradient across that face
// scale by 1/theta.  Without it the surface is quantised to cell boundaries
// and every particle crossing into the cell above kicks the pressure, which
// keeps a settled pool "boiling".
inline constexpr float kGhostThetaMin = 0.05f;

inline float ghostFluidTheta(float rhoLiquid, float rhoAir) {
    const float denom = rhoLiquid - rhoAir;
    if (denom <= 1.0e-6f) return kGhostThetaMin;
    float theta = (rhoLiquid - 0.5f) / denom;
    if (theta < kGhostThetaMin) theta = kGhostThetaMin;
    if (theta > 1.0f) theta = 1.0f;
    return theta;
}

// The same on a face a solid partly closes (SDF solids, open area fraction
// `faceWeight` w): theta is at least kGhostThetaCutMax - (kGhostThetaCutMax -
// kGhostThetaMin) w, i.e. 0.05 on a whole face (unchanged) rising to 0.25 on
// a face that is almost closed.  NUMERICAL DEVICE with a derived bound.  The
// pressure gradient a liquid-air face receives is the pressure p_n of the
// liquid behind the cell times
//     A = S / (theta S + w),   S = the cell's face weights to liquid (<= 5):
// the 1 / theta factor is tempered because the same factor ties the cell's
// pressure to zero in the matrix (weight w / theta).  On a whole face A is at
// most 5 / (0.25 + 1) = 4.  Through a sliver face the tie is weak, the cell
// keeps the pressure behind it and A reaches 1 / theta = 20: the faces of the
// sliver cells at a glass's wall took 14-23 m/s at the first impact of a pour
// (audit of 2026-11-19).  theta >= 0.25 - 0.2 w keeps A <= 4 for every w.
// A floor of 1 - 0.95 w was tried first: it removed the spikes but placed the
// surface most of a cell above the centre of every cut cell at a free
// surface, and the water stood half a cell off the outside of a glass (depth
// 0.19 of 1.25 cells in the first half cell at the wall).
// The price of this floor: a cut cell under three quarters full reads fuller
// than it is, so a layer half a cell deep at rest around a glass keeps moving
// at 6.5 mm/s (0.3 before the audit, 0.8 with no floor).  The exact bound
// with the cell's own S, theta >= 1/4 - w / S, was tried for that: the layer
// 3.3 mm/s, but the water in a glass 3 % less dense in the bulk (the cut
// cells of the surface row at the wall took it), its fastest face at rest
// 0.28 -> 0.95 of sqrt(2 g depth), and 2 particles through the wall in the
// throw at 4 cells per step (S11).  Kept: S = 5.  Owner of the thin layer:
// the film pressure (plan row 17).
inline constexpr float kGhostThetaCutMax = 0.25f;

inline float ghostFluidThetaFace(float rhoLiquid, float rhoAir, float faceWeight) {
    const float theta = ghostFluidTheta(rhoLiquid, rhoAir);
    if (faceWeight >= 1.0f) return theta;
    const float least = kGhostThetaCutMax - (kGhostThetaCutMax - kGhostThetaMin) * (faceWeight > 0.0f ? faceWeight : 0.0f);
    return theta > least ? theta : least;
}

// Faces that are held at zero: the no-penetration faces and faces deep
// inside solids.  Open and tangential faces carry (extrapolated) velocity.
inline bool faceHeldAtZero(FaceKind kind, bool freeSlip) {
    if (kind == kFaceTangential) return !freeSlip;
    return kind == kFaceNormal || kind == kFaceDeep;
}

inline uint32_t hash_u32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

inline float rand01(uint32_t& state) {
    state = hash_u32(state);
    return (float)(state & 0x00FFFFFFU) / (float)0x01000000U;
}

}  // namespace water3d_internal
