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


inline constexpr float kFaceClosedThreshold = 5.0e-2f;

inline float faceOpenRaw(float v) {
    return clamp01(v);
}

// Maps a raw face open fraction in [0,1] to the weight used by the solver.
// Applied exactly once per face everywhere (sampling, transfers, pressure).
inline float faceOpenCoeff(float v) {
    const float open = faceOpenRaw(v);
    if (open <= kFaceClosedThreshold) return 0.0f;
    const float t = (open - kFaceClosedThreshold) / (1.0f - kFaceClosedThreshold);
    return t * t;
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

// Mass-aware reseeding in two phases, shared by both backends.
//
// Phase 1 thins interior cells above `thinAbove` particles, deleting at most
// `deleteBudget`.  Phase 2 refills interior cells below the low band with a
// budget of (injected mass - live particles after thinning).  The delete
// budget is the excess over the injected mass plus whatever phase 2 can
// re-spawn, so particles are redistributed from crowded to sparse interior
// cells while the total count stays pinned to the injected mass.  Without a
// mass reference the classic Zhu-Bridson bands apply on both sides.
struct ReseedPolicy {
    int thinAbove = 0;        // interior cells above this count are thinned to it
    int deleteBudget = 0;     // at most this many deletions this step
};

inline ReseedPolicy reseedThinPolicy(int particlesPerCell, int liveCount, float desiredMass,
                                     int spawnableDeficit, int genericSpawnBudget) {
    ReseedPolicy policy;
    const int ppc = particlesPerCell < 1 ? 1 : particlesPerCell;
    if (desiredMass <= 0.0f) {
        policy.thinAbove = reseedHighBand(ppc);
        policy.deleteBudget = 0x7fffffff;
        return policy;
    }
    const int desired = (int)(desiredMass + 0.5f);
    const int excess = liveCount - desired;
    int redistribute = (spawnableDeficit < genericSpawnBudget) ? spawnableDeficit : genericSpawnBudget;
    if (redistribute < 0) redistribute = 0;
    policy.thinAbove = (excess > 0) ? ppc : reseedHighBand(ppc);
    policy.deleteBudget = (excess > 0 ? excess : 0) + redistribute;
    return policy;
}

inline int reseedSpawnBudget(int liveCountAfterThinning, float desiredMass, int genericSpawnBudget) {
    if (desiredMass <= 0.0f) return genericSpawnBudget;
    const int desired = (int)(desiredMass + 0.5f);
    const int deficit = desired - liveCountAfterThinning;
    if (deficit <= 0) return 0;
    return (deficit < genericSpawnBudget) ? deficit : genericSpawnBudget;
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
inline float densityTargetDivergence(float blurredDensity, float liquidFraction, bool surface,
                                     float deadBand, float maxErr, float invTau, float meanErr, float& rawErr) {
    rawErr = 0.0f;
    if (liquidFraction <= 1.0e-6f) return 0.0f;
    float err = blurredDensity / liquidFraction - 1.0f;
    const bool interior = !surface && liquidFraction > 0.999f;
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
