#pragma once

#include "water3d_common.h"
#include "water3d_grid.h"
#include "../chunk_worker_pool.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

// -----------------------------------------------------------------------------
// MultiFLIP two-phase mode of the CPU path (Boyd & Bridson 2012, "MultiFLIP
// for Energetic Two-Phase Fluid Simulation", ACM TOG 31(2)).
//
// With Params::twoPhase the air is a second incompressible fluid: every
// non-solid cell without liquid holds air particles, each particle carries a
// phase (Particle::phase) and the two phases keep separate MAC velocity
// fields, u/v/w for the liquid and uA/vA/wA for the air.  Per step
// (MACWater3D::stepCpuTwoPhase):
//   1. level set from both particle sets (paper 3.1): per phase the signed
//      distance to the union of spheres of radius r_s around its particles
//      (positive side exact from the nearest particle, negative side rebuilt
//      by fast sweeping), phi = (phi_L - phi_A) / 2, isolated cells flipped,
//      redistanced; curvature at the cell centres
//   2. particle -> grid per phase (APIC), faces no particle of a phase
//      touched are extrapolated; the air field equals the liquid field inside
//      the liquid (paper 3.4)
//   3. bumping (paper 3.1.1): particles closer than r_s to the interface, or
//      on the wrong side by less than r_e, move along grad phi to the +-r_s
//      isocontour; high-curvature features are let go.  Particles further
//      than r_e on the wrong side are escaped: for the projection phi is
//      carved into a sphere of radius r_e around them (paper 3.1.2)
//   4. viscosity on the liquid field, gravity on both
//   5. one pressure solve over every non-solid cell: the divergence of a
//      cell is the liquid flux through the liquid fraction of each face plus
//      the air flux through the rest (paper eq. 13/14); the face coefficient
//      is 1 / rho_hat with rho_hat = theta rho_L + (1 - theta) rho_A on faces
//      the interface crosses (ghost fluid, eq. 19); surface tension enters as
//      the pressure jump sigma kappa (eq. 21/22); the proportional volume
//      controller of paper 3.5 holds the liquid volume at the injected volume
//   6. both fields updated from the pressure and extrapolated again
//   7. grid -> particle and RK2 advection through the own phase's field
//   8. reseeding: liquid as in single phase, air cells and cells left empty
//      are refilled; a new particle takes its phase from the sign of phi and
//      nothing is seeded inside the +-r_s band around the interface
//
// The matrix stays the 7-point stencil of PressureSolver3D: the per-face
// coefficient rho_L / rho_hat is folded into the face weights, so the solver
// and its multigrid hierarchy are untouched.  The pressure is kinematic
// (p / rho_L) like the single-phase pressure.  The CUDA backend mirrors this
// file stage by stage (water3d_cuda_twophase.cuh).
//
// Defaults since 2026-11-05 (energy audit, IMPLEMENTATION_STATUS.md) replace
// five of the paper's rules listed above, each behind a Params switch:
//   twoPhaseLiquidInterface     the interface is the liquid's own particle
//                               surface, shared midway with the air only
//                               where the two sphere unions overlap; the
//                               liquid is bumped only off the wrong side
//   twoPhaseLiquidFaces         every face that touches a liquid centre is
//                               carried by the liquid field in the divergence
//   twoPhasePhaseCoefficients   the liquid part of a face between two air
//                               cells is projected with 1 / rho_L and gets
//                               gravity (water3d_twophase::faceCoefficients)
//   twoPhaseRefillLiquid (off), twoPhaseRefillClearance
//                               the air refill creates air only, one cell
//                               clear of the +-r_s band
//   twoPhaseCarveRadius         escaped particles are carved at the particle
//                               radius, not the escape radius
//   twoPhaseVolumeControl (off) the volume controller of paper 3.5
// -----------------------------------------------------------------------------

namespace water3d_twophase {

constexpr float kFar = 1.0e30f;
constexpr uint8_t kStateUnknown = 0;    // solved by the sweep
constexpr uint8_t kStateFixed = 1;      // boundary value
constexpr uint8_t kStateExcluded = 2;   // neither source nor target

// Godunov upwind solution of |grad f| = h^-1 ... i.e. |grad f| = 1 at one
// cell from the smallest known neighbour per axis (kFar = none).
inline float eikonalUpdate(float a0, float a1, float a2, float h) {
    float a[3] = {a0, a1, a2};
    if (a[0] > a[1]) std::swap(a[0], a[1]);
    if (a[1] > a[2]) std::swap(a[1], a[2]);
    if (a[0] > a[1]) std::swap(a[0], a[1]);
    float x = a[0] + h;
    if (a[1] < kFar && x > a[1]) {
        const float s = 2.0f * h * h - (a[0] - a[1]) * (a[0] - a[1]);
        x = (s > 0.0f) ? 0.5f * (a[0] + a[1] + std::sqrt(s)) : a[1];
        if (a[2] < kFar && x > a[2]) {
            const float sum = a[0] + a[1] + a[2];
            const float t = sum * sum - 3.0f * (a[0] * a[0] + a[1] * a[1] + a[2] * a[2] - h * h);
            if (t > 0.0f) x = (sum + std::sqrt(t)) / 3.0f;
        }
    }
    return x;
}

// Fast sweeping (Zhao 2005): unknown cells take the Eikonal solution from
// fixed cells and already-updated unknown cells; excluded cells are skipped
// as sources and targets.  `rounds` passes of the eight sweep directions.
inline void fastSweep(std::vector<float>& f, const std::vector<uint8_t>& state,
                      int nx, int ny, int nz, float h, int rounds) {
    auto at = [&](int i, int j, int k) -> float {
        if (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz) return kFar;
        const int id = i + nx * (j + ny * k);
        if (state[(std::size_t)id] == kStateExcluded) return kFar;
        return f[(std::size_t)id];
    };
    for (int round = 0; round < rounds; ++round) {
        for (int dir = 0; dir < 8; ++dir) {
            const int si = (dir & 1) ? -1 : 1;
            const int sj = (dir & 2) ? -1 : 1;
            const int sk = (dir & 4) ? -1 : 1;
            for (int kk = 0; kk < nz; ++kk) {
                const int k = (sk > 0) ? kk : (nz - 1 - kk);
                for (int jj = 0; jj < ny; ++jj) {
                    const int j = (sj > 0) ? jj : (ny - 1 - jj);
                    for (int ii = 0; ii < nx; ++ii) {
                        const int i = (si > 0) ? ii : (nx - 1 - ii);
                        const int id = i + nx * (j + ny * k);
                        if (state[(std::size_t)id] != kStateUnknown) continue;
                        const float ax = std::min(at(i - 1, j, k), at(i + 1, j, k));
                        const float ay = std::min(at(i, j - 1, k), at(i, j + 1, k));
                        const float az = std::min(at(i, j, k - 1), at(i, j, k + 1));
                        if (ax >= kFar && ay >= kFar && az >= kFar) continue;
                        const float x = eikonalUpdate(ax, ay, az, h);
                        if (x < f[(std::size_t)id]) f[(std::size_t)id] = x;
                    }
                }
            }
        }
    }
}

// Liquid area fraction of a face from the phi values of its two owner cells
// (paper eq. 14): the fraction of the face under the plane through the two
// samples, clamped to [0, 1].
inline float faceLiquidFraction(float phiA, float phiB, float dx) {
    const float diff = phiB - phiA;
    float d2 = dx * dx - diff * diff;
    const float floor2 = 1.0e-4f * dx * dx;
    if (d2 < floor2) d2 = floor2;
    const float d = std::sqrt(d2);
    const float frac = 0.5f - (phiA + phiB) / (2.0f * d);
    return water3d_internal::clamp01(frac);
}

// Liquid fraction theta of the segment between the two cell centres (the
// interface position used by the ghost-fluid density rho_hat, paper eq. 19).
inline float segmentLiquidFraction(float phiA, float phiB) {
    const bool la = phiA < 0.0f;
    const bool lb = phiB < 0.0f;
    if (la && lb) return 1.0f;
    if (!la && !lb) return 0.0f;
    const float n = la ? -phiA : -phiB;
    const float p = la ? phiB : phiA;
    return water3d_internal::clamp01(n / std::max(1.0e-12f, n + p));
}

// Pressure-gradient coefficients of one face in units of 1 / rho_L: `coefL`
// scales the update of the liquid field, `coefA` that of the air field; the
// solver weight of the face is frac * coefL + (1 - frac) * coefA (times the
// open fraction), so the combined flux frac u_L + (1 - frac) u_A changes by
// exactly what the matrix assumed.
//   theta in (0, 1), the interface crosses the segment between the two
//     pressure samples: both fields take rho_L / rho_hat (ghost fluid, paper
//     eq. 19/22); the normal velocity is continuous across the interface.
//   theta = 1, both centres in the liquid: 1 for both; the air field equals
//     the liquid field inside the liquid (paper 3.4).
//   theta = 0, both centres in the air: the air takes rho_L / rho_A.  With
//     `perPhase` the liquid part of the face (frac > 0: the face runs along
//     the interface on its air side) takes the liquid's own coefficient 1:
//     the pressure is continuous across the interface, so the liquid under
//     it sees the same tangential gradient, divided by its own density.
//     Without it the liquid takes rho_L / rho_A like the air (the paper's
//     single coefficient per face, Params::twoPhasePhaseCoefficients).
inline void faceCoefficients(float theta, float rhoL, float rhoA, bool perPhase,
                             float& coefL, float& coefA) {
    const float both = rhoL / (rhoL * theta + rhoA * (1.0f - theta));
    coefA = both;
    coefL = (perPhase && theta <= 0.0f) ? 1.0f : both;
}

}  // namespace water3d_twophase


// -----------------------------------------------------------------------------
// MACWater3D two-phase members.
// -----------------------------------------------------------------------------

inline int MACWater3D::countParticlesOfPhase(uint8_t phase) const {
    int n = 0;
    for (const Particle& p : particles) if (p.phase == phase) ++n;
    return n;
}

// Velocity boundary conditions on an arbitrary MAC field (the body of
// applyBoundary, which handles the liquid field).
inline void MACWater3D::applyBoundaryTo(std::vector<float>& fu, std::vector<float>& fv, std::vector<float>& fw) {
    // as applyBoundary: faces the SDF solids close carry the constrained velocity
    const bool partial = partialFacesPresent && !sdfSolidsPresent;
    auto solidAt = [&](int i, int j, int k) { return isSolidCell(i, j, k); };
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i <= nx; ++i) {
                const int faceId = idxU(i, j, k);
                const bool closed = partial && (water3dFaceOpenClamped(uFaceOpen, faceId) <= 0.0f);
                if (sdfClosedFace(uFaceOpen, faceId)) continue;   // SDF solids: constrained, never held
                if (closed || water3d_internal::faceHeldAtZero(
                        water3d_internal::classifyFace(0, i, j, k, nx, ny, nz, params.openTop, solidAt), params.freeSlipWalls)) {
                    fu[(std::size_t)faceId] = 0.0f;
                }
            }
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i < nx; ++i) {
                const int faceId = idxV(i, j, k);
                const bool closed = partial && (water3dFaceOpenClamped(vFaceOpen, faceId) <= 0.0f);
                if (sdfClosedFace(vFaceOpen, faceId)) continue;   // SDF solids: constrained, never held
                if (closed || water3d_internal::faceHeldAtZero(
                        water3d_internal::classifyFace(1, i, j, k, nx, ny, nz, params.openTop, solidAt), params.freeSlipWalls)) {
                    fv[(std::size_t)faceId] = 0.0f;
                }
            }
    for (int k = 0; k <= nz; ++k)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                const int faceId = idxW(i, j, k);
                const bool closed = partial && (water3dFaceOpenClamped(wFaceOpen, faceId) <= 0.0f);
                if (sdfClosedFace(wFaceOpen, faceId)) continue;   // SDF solids: constrained, never held
                if (closed || water3d_internal::faceHeldAtZero(
                        water3d_internal::classifyFace(2, i, j, k, nx, ny, nz, params.openTop, solidAt), params.freeSlipWalls)) {
                    fw[(std::size_t)faceId] = 0.0f;
                }
            }
    // Inflow faces of the emitters carry their prescribed velocity (both fields).
    if (!emitterBC.faceIndex.empty()) applyEmitterFaces(fu, fv, fw);
}

// Counting sort of the particles by cell (all phases) plus per-phase counts.
inline void MACWater3D::buildParticleBins() {
    const int cellCount = nx * ny * nz;
    const std::size_t n = particles.size();
    if ((int)binOffsets.size() != cellCount + 1) binOffsets.assign((std::size_t)cellCount + 1u, 0);
    if ((int)binCountL.size() != cellCount) binCountL.assign((std::size_t)cellCount, 0);
    if ((int)binCountA.size() != cellCount) binCountA.assign((std::size_t)cellCount, 0);
    if (binParticles.size() < n) binParticles.resize(n);
    if (particleCellIndex.size() < n) particleCellIndex.resize(n);
    std::fill(binOffsets.begin(), binOffsets.end(), 0);
    std::fill(binCountL.begin(), binCountL.end(), 0);
    std::fill(binCountA.begin(), binCountA.end(), 0);
    binLiquidTotal = 0;
    binAirTotal = 0;
    for (std::size_t p = 0; p < n; ++p) {
        const Particle& q = particles[p];
        const int i = water3d_internal::clampi((int)std::floor(q.x / dx), 0, nx - 1);
        const int j = water3d_internal::clampi((int)std::floor(q.y / dx), 0, ny - 1);
        const int k = water3d_internal::clampi((int)std::floor(q.z / dx), 0, nz - 1);
        const int id = idxCell(i, j, k);
        particleCellIndex[p] = id;
        ++binOffsets[(std::size_t)id + 1u];
        if (q.phase == kPhaseAir) { ++binCountA[(std::size_t)id]; ++binAirTotal; }
        else { ++binCountL[(std::size_t)id]; ++binLiquidTotal; }
    }
    for (int id = 0; id < cellCount; ++id) binOffsets[(std::size_t)id + 1u] += binOffsets[(std::size_t)id];
    std::vector<int>& cursor = relaxBucketCursor;   // scratch (rebuilt by relaxParticles)
    if ((int)cursor.size() != cellCount) cursor.assign((std::size_t)cellCount, 0);
    std::copy(binOffsets.begin(), binOffsets.begin() + cellCount, cursor.begin());
    for (std::size_t p = 0; p < n; ++p) {
        const int id = particleCellIndex[p];
        binParticles[(std::size_t)cursor[(std::size_t)id]++] = (int)p;
    }
}

// Level set from both particle sets (paper 3.1) plus its gradient and
// curvature.  Needs buildParticleBins().
inline void MACWater3D::buildLevelSet() {
    using namespace water3d_twophase;
    const int cellCount = nx * ny * nz;
    const float rs = std::max(0.05f, params.twoPhaseParticleRadius) * dx;
    const float cap = 4.0f * dx;
    const float searchMax = 1.5f * dx;   // beyond this the 27-cell search may miss a closer particle

    auto ensure = [&](std::vector<float>& f) { if ((int)f.size() != cellCount) f.assign((std::size_t)cellCount, 0.0f); };
    ensure(phi); ensure(phiProj); ensure(kappa);
    ensure(gradPhiX); ensure(gradPhiY); ensure(gradPhiZ);
    ensure(phiScratchA); ensure(phiScratchB); ensure(phiScratchC);
    if ((int)phiState.size() != cellCount) phiState.assign((std::size_t)cellCount, (uint8_t)0);

    std::vector<float>& rawL = phiScratchA;
    std::vector<float>& rawA = phiScratchB;
    std::vector<float>& work = phiScratchC;

    // 1. Distance to the nearest particle of each phase at the cell centres,
    //    minus r_s (paper 3.1: the union of spheres of radius r_s).  A cell
    //    that holds particles of a phase is inside that phase whatever the
    //    distance says: at the centre of a 2x2x2 particle lattice the nearest
    //    particle is 0.43 dx away, more than r_s, so the plain distance would
    //    call every filled cell "outside" its own spheres.  Such cells carry
    //    a small negative marker and get their distance from the inside
    //    sweep.  Cells with no particle of a phase within the 27-cell block
    //    are far.  Unlike a kernel-averaged position this has no bias next
    //    to walls, where the particle support is one-sided.
    const float insideMarker = -1.0e-3f * dx;
    auto nearestSlab = [&](int k0, int k1) {
        for (int k = k0; k < k1; ++k) {
            for (int j = 0; j < ny; ++j) {
                for (int i = 0; i < nx; ++i) {
                    const int id = idxCell(i, j, k);
                    if (solid[(std::size_t)id]) { rawL[(std::size_t)id] = kFar; rawA[(std::size_t)id] = kFar; continue; }
                    const float cx = (i + 0.5f) * dx, cy = (j + 0.5f) * dx, cz = (k + 0.5f) * dx;
                    float minL = kFar, minA = kFar;
                    for (int dk = -1; dk <= 1; ++dk) {
                        const int kk = k + dk;
                        if (kk < 0 || kk >= nz) continue;
                        for (int dj = -1; dj <= 1; ++dj) {
                            const int jj = j + dj;
                            if (jj < 0 || jj >= ny) continue;
                            for (int di = -1; di <= 1; ++di) {
                                const int ii = i + di;
                                if (ii < 0 || ii >= nx) continue;
                                const int nid = idxCell(ii, jj, kk);
                                const int b0 = binOffsets[(std::size_t)nid], b1 = binOffsets[(std::size_t)nid + 1u];
                                for (int b = b0; b < b1; ++b) {
                                    const Particle& p = particles[(std::size_t)binParticles[(std::size_t)b]];
                                    const float ex = p.x - cx, ey = p.y - cy, ez = p.z - cz;
                                    const float d2 = ex * ex + ey * ey + ez * ez;
                                    if (p.phase == kPhaseAir) { if (d2 < minA) minA = d2; }
                                    else { if (d2 < minL) minL = d2; }
                                }
                            }
                        }
                    }
                    auto signedDist = [&](float min2, int count) -> float {
                        if (min2 >= kFar) return kFar;
                        const float d = std::sqrt(min2);
                        if (d > searchMax) return kFar;
                        float r = d - rs;
                        if (count > 0 && r > insideMarker) r = insideMarker;
                        return r;
                    };
                    rawL[(std::size_t)id] = signedDist(minL, binCountL[(std::size_t)id]);
                    rawA[(std::size_t)id] = signedDist(minA, binCountA[(std::size_t)id]);
                }
            }
        }
    };
    if (water3dWorkerPool().maxWorkers() > 1 && cellCount >= 32768) {
        water3dWorkerPool().parallelFor(nz, 2, nearestSlab);
    } else {
        nearestSlab(0, nz);
    }

    // 2. Signed distance per phase: the positive side near the particles is
    //    exact, the far outside and the whole inside come from the sweeps.
    std::vector<float>& inside = gradPhiX;   // scratch until step 7
    auto buildPhase = [&](std::vector<float>& raw) -> bool {
        bool anyFixed = false;
        for (int id = 0; id < cellCount; ++id) {
            const float r = raw[(std::size_t)id];
            if (solid[(std::size_t)id]) { phiState[(std::size_t)id] = kStateExcluded; work[(std::size_t)id] = kFar; }
            else if (r < kFar && r >= 0.0f) { phiState[(std::size_t)id] = kStateFixed; work[(std::size_t)id] = r; anyFixed = true; }
            else if (r < 0.0f) { phiState[(std::size_t)id] = kStateExcluded; work[(std::size_t)id] = kFar; }
            else { phiState[(std::size_t)id] = kStateUnknown; work[(std::size_t)id] = kFar; }
        }
        if (!anyFixed) return false;
        fastSweep(work, phiState, nx, ny, nz, dx, 2);
        for (int id = 0; id < cellCount; ++id) {
            const float r = raw[(std::size_t)id];
            if (solid[(std::size_t)id]) { phiState[(std::size_t)id] = kStateExcluded; inside[(std::size_t)id] = kFar; }
            else if (r < kFar && r >= 0.0f) { phiState[(std::size_t)id] = kStateFixed; inside[(std::size_t)id] = -r; }
            else if (r < 0.0f) { phiState[(std::size_t)id] = kStateUnknown; inside[(std::size_t)id] = kFar; }
            else { phiState[(std::size_t)id] = kStateExcluded; inside[(std::size_t)id] = kFar; }
        }
        fastSweep(inside, phiState, nx, ny, nz, dx, 2);
        for (int id = 0; id < cellCount; ++id) {
            const float r = raw[(std::size_t)id];
            if (solid[(std::size_t)id]) { raw[(std::size_t)id] = kFar; continue; }
            if (r < 0.0f) {
                const float v = inside[(std::size_t)id];
                raw[(std::size_t)id] = (v >= kFar) ? -cap : -water3d_internal::clampf(v, 0.0f, cap);
            } else if (r < kFar) {
                raw[(std::size_t)id] = std::min(r, cap);
            } else {
                const float v = work[(std::size_t)id];
                raw[(std::size_t)id] = (v >= kFar) ? cap : std::min(v, cap);
            }
        }
        return true;
    };
    const bool hasL = buildPhase(rawL);
    const bool hasA = buildPhase(rawA);

    // 3. Merge (paper eq. 7, or the liquid alone).  A missing phase leaves the
    //    other one alone.
    for (int id = 0; id < cellCount; ++id) {
        if (solid[(std::size_t)id]) { phi[(std::size_t)id] = kFar; continue; }
        float v;
        // Liquid-defined interface (Params::twoPhaseLiquidInterface): the
        // liquid's own distance, shared with the air only where the air's
        // particle spheres reach into it (rawA < 0: the zero is then where
        // the two distances are equal); otherwise midway everywhere.
        if (hasL && hasA) v = params.twoPhaseLiquidInterface
            ? rawL[(std::size_t)id] - std::min(0.0f, rawA[(std::size_t)id])
            : 0.5f * (rawL[(std::size_t)id] - rawA[(std::size_t)id]);
        else if (hasL) v = rawL[(std::size_t)id];
        else if (hasA) v = -rawA[(std::size_t)id];
        else v = cap;
        phi[(std::size_t)id] = v;
    }

    // 4. Isolated cells (sign differs from all 26 neighbours) are flipped.
    {
        std::vector<uint8_t>& flip = phiState;
        std::fill(flip.begin(), flip.end(), (uint8_t)0);
        for (int k = 0; k < nz; ++k) {
            for (int j = 0; j < ny; ++j) {
                for (int i = 0; i < nx; ++i) {
                    const int id = idxCell(i, j, k);
                    if (solid[(std::size_t)id]) continue;
                    const bool neg = phi[(std::size_t)id] < 0.0f;
                    bool anyNeighbour = false, anySame = false;
                    for (int dk = -1; dk <= 1 && !anySame; ++dk) {
                        const int kk = k + dk; if (kk < 0 || kk >= nz) continue;
                        for (int dj = -1; dj <= 1 && !anySame; ++dj) {
                            const int jj = j + dj; if (jj < 0 || jj >= ny) continue;
                            for (int di = -1; di <= 1; ++di) {
                                const int ii = i + di; if (ii < 0 || ii >= nx) continue;
                                if (di == 0 && dj == 0 && dk == 0) continue;
                                const int nid = idxCell(ii, jj, kk);
                                if (solid[(std::size_t)nid]) continue;
                                anyNeighbour = true;
                                if ((phi[(std::size_t)nid] < 0.0f) == neg) { anySame = true; break; }
                            }
                        }
                    }
                    if (anyNeighbour && !anySame) flip[(std::size_t)id] = 1;
                }
            }
        }
        for (int id = 0; id < cellCount; ++id) {
            if (!flip[(std::size_t)id]) continue;
            float v = -phi[(std::size_t)id];
            if (v == 0.0f) v = -0.01f * dx;
            phi[(std::size_t)id] = v;
        }
    }

    // 5. Redistance: interface cells from the zero crossings on their faces,
    //    each side swept separately.
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                const int id = idxCell(i, j, k);
                if (solid[(std::size_t)id]) { work[(std::size_t)id] = kFar; phiState[(std::size_t)id] = kStateExcluded; continue; }
                const float pc = phi[(std::size_t)id];
                const bool neg = pc < 0.0f;
                float invSum = 0.0f;
                int count = 0;
                auto cross = [&](int ii, int jj, int kk) {
                    if (ii < 0 || jj < 0 || kk < 0 || ii >= nx || jj >= ny || kk >= nz) return;
                    const int nid = idxCell(ii, jj, kk);
                    if (solid[(std::size_t)nid]) return;
                    const float pn = phi[(std::size_t)nid];
                    if ((pn < 0.0f) == neg) return;
                    float t = std::fabs(pc) / std::max(1.0e-12f, std::fabs(pc) + std::fabs(pn)) * dx;
                    if (t < 1.0e-4f * dx) t = 1.0e-4f * dx;
                    invSum += 1.0f / (t * t);
                    ++count;
                };
                cross(i - 1, j, k); cross(i + 1, j, k);
                cross(i, j - 1, k); cross(i, j + 1, k);
                cross(i, j, k - 1); cross(i, j, k + 1);
                if (count > 0) { work[(std::size_t)id] = 1.0f / std::sqrt(invSum); phiState[(std::size_t)id] = kStateFixed; }
                else { work[(std::size_t)id] = kFar; phiState[(std::size_t)id] = kStateUnknown; }
            }
        }
    }
    // Keep the interface values; sweep the negative side, then the positive
    // (the other side is excluded, so no distance runs across the interface).
    for (int side = 0; side < 2; ++side) {
        const bool negSide = (side == 0);
        for (int id = 0; id < cellCount; ++id) {
            if (solid[(std::size_t)id]) { phiState[(std::size_t)id] = kStateExcluded; continue; }
            const bool neg = phi[(std::size_t)id] < 0.0f;
            if (neg != negSide) { phiState[(std::size_t)id] = kStateExcluded; continue; }
            phiState[(std::size_t)id] = (work[(std::size_t)id] < kFar) ? kStateFixed : kStateUnknown;
        }
        fastSweep(work, phiState, nx, ny, nz, dx, 2);
    }
    for (int id = 0; id < cellCount; ++id) {
        if (solid[(std::size_t)id]) continue;
        const bool neg = phi[(std::size_t)id] < 0.0f;
        const float d = std::min(work[(std::size_t)id], cap);
        phi[(std::size_t)id] = neg ? -d : d;
    }

    // 6. Solid cells continue the field of their neighbours (no interface at
    //    walls); two passes cover the two-cell border.
    for (int pass = 0; pass < 2; ++pass) {
        for (int k = 0; k < nz; ++k) {
            for (int j = 0; j < ny; ++j) {
                for (int i = 0; i < nx; ++i) {
                    const int id = idxCell(i, j, k);
                    if (!solid[(std::size_t)id] || phi[(std::size_t)id] < kFar) continue;
                    float sum = 0.0f;
                    int count = 0;
                    auto take = [&](int ii, int jj, int kk) {
                        if (ii < 0 || jj < 0 || kk < 0 || ii >= nx || jj >= ny || kk >= nz) return;
                        const float v = phi[(std::size_t)idxCell(ii, jj, kk)];
                        if (v >= kFar) return;
                        sum += v; ++count;
                    };
                    take(i - 1, j, k); take(i + 1, j, k);
                    take(i, j - 1, k); take(i, j + 1, k);
                    take(i, j, k - 1); take(i, j, k + 1);
                    if (count > 0) work[(std::size_t)id] = sum / (float)count;
                    else work[(std::size_t)id] = kFar;
                }
            }
        }
        for (int id = 0; id < cellCount; ++id) {
            if (solid[(std::size_t)id] && phi[(std::size_t)id] >= kFar && work[(std::size_t)id] < kFar) phi[(std::size_t)id] = work[(std::size_t)id];
        }
    }
    for (int id = 0; id < cellCount; ++id) if (phi[(std::size_t)id] >= kFar) phi[(std::size_t)id] = cap;
    // 6b. SDF solids: a mostly covered cut cell takes the level set of the
    //     cells it is open to (no interface along the wall, as in 6).
    extendLevelSetIntoCutCells();
    // 6c. ... and a cut cell without particles under the liquid is liquid
    //     (the single-phase rule for empty cut cells, on the level set).
    extendLevelSetByLiquidRule();

    // 7. Gradient and curvature (Osher & Fedkiw), |kappa| <= 1/dx.
    const float invDx = 1.0f / dx;
    const float kappaMax = invDx;
    auto at = [&](int i, int j, int k) -> float {
        i = water3d_internal::clampi(i, 0, nx - 1);
        j = water3d_internal::clampi(j, 0, ny - 1);
        k = water3d_internal::clampi(k, 0, nz - 1);
        return phi[(std::size_t)idxCell(i, j, k)];
    };
    auto curvatureSlab = [&](int k0, int k1) {
        for (int k = k0; k < k1; ++k) {
            for (int j = 0; j < ny; ++j) {
                for (int i = 0; i < nx; ++i) {
                    const int id = idxCell(i, j, k);
                    const float px = 0.5f * (at(i + 1, j, k) - at(i - 1, j, k)) * invDx;
                    const float py = 0.5f * (at(i, j + 1, k) - at(i, j - 1, k)) * invDx;
                    const float pz = 0.5f * (at(i, j, k + 1) - at(i, j, k - 1)) * invDx;
                    gradPhiX[(std::size_t)id] = px;
                    gradPhiY[(std::size_t)id] = py;
                    gradPhiZ[(std::size_t)id] = pz;
                    if (solid[(std::size_t)id]) { kappa[(std::size_t)id] = 0.0f; continue; }
                    const float c = at(i, j, k);
                    const float pxx = (at(i + 1, j, k) - 2.0f * c + at(i - 1, j, k)) * invDx * invDx;
                    const float pyy = (at(i, j + 1, k) - 2.0f * c + at(i, j - 1, k)) * invDx * invDx;
                    const float pzz = (at(i, j, k + 1) - 2.0f * c + at(i, j, k - 1)) * invDx * invDx;
                    const float pxy = 0.25f * (at(i + 1, j + 1, k) - at(i + 1, j - 1, k) - at(i - 1, j + 1, k) + at(i - 1, j - 1, k)) * invDx * invDx;
                    const float pxz = 0.25f * (at(i + 1, j, k + 1) - at(i + 1, j, k - 1) - at(i - 1, j, k + 1) + at(i - 1, j, k - 1)) * invDx * invDx;
                    const float pyz = 0.25f * (at(i, j + 1, k + 1) - at(i, j + 1, k - 1) - at(i, j - 1, k + 1) + at(i, j - 1, k - 1)) * invDx * invDx;
                    const float g2 = px * px + py * py + pz * pz;
                    float kap = 0.0f;
                    if (g2 > 1.0e-8f) {
                        const float g = std::sqrt(g2);
                        kap = (pxx * (py * py + pz * pz) + pyy * (px * px + pz * pz) + pzz * (px * px + py * py)
                               - 2.0f * px * py * pxy - 2.0f * px * pz * pxz - 2.0f * py * pz * pyz) / (g2 * g);
                    }
                    kappa[(std::size_t)id] = water3d_internal::clampf(kap, -kappaMax, kappaMax);
                }
            }
        }
    };
    if (water3dWorkerPool().maxWorkers() > 1 && cellCount >= 32768) {
        water3dWorkerPool().parallelFor(nz, 2, curvatureSlab);
    } else {
        curvatureSlab(0, nz);
    }
    phiProj = phi;
}

// Particle bumping (paper 3.1.1) and the escaped-particle test (3.1.2).
inline void MACWater3D::bumpParticles() {
    const std::size_t n = particles.size();
    if (particleEscaped.size() != n) particleEscaped.resize(n);
    std::fill(particleEscaped.begin(), particleEscaped.end(), (uint8_t)0);
    escapedList.clear();
    bumpedLastStep = 0;
    escapedLastStep = 0;
    if (n == 0 || phi.empty()) return;

    const float rs = std::max(0.05f, params.twoPhaseParticleRadius) * dx;
    const float re = std::max(rs, params.twoPhaseEscapeRadius * dx);
    const float kHigh = 0.5f / dx;    // 1 / (2 dx)
    const float kMid = 0.25f / dx;    // 1 / (4 dx)
    const float maxMove = 1.5f * dx;
    const bool bumping = params.twoPhaseBumping;
    const bool liquidInterface = params.twoPhaseLiquidInterface;

    const int maxBt = std::max(1, (std::min({nx, ny, nz}) / 2) - 1);
    const int bt = water3d_internal::clampi(params.borderThickness, 1, maxBt);
    const float minX = (bt + 0.5f) * dx, maxX = (nx - bt - 0.5f) * dx;
    const float minY = (bt + 0.5f) * dx, maxY = params.openTop ? ((float)ny - 0.001f) * dx : (ny - bt - 0.5f) * dx;
    const float minZ = (bt + 0.5f) * dx, maxZ = (nz - bt - 0.5f) * dx;

    const bool sdfGuard = sdfSolidsPresent && !solidPhiNode.empty() && !solidTest.bumpThroughWalls;
    std::atomic<int> bumped{0};
    auto range = [&](int begin, int end) {
        int local = 0;
        for (int pi = begin; pi < end; ++pi) {
            Particle& p = particles[(std::size_t)pi];
            const bool air = (p.phase == kPhaseAir);
            const float d = sampleCellCentered(phi, p.x, p.y, p.z);
            const float kap = sampleCellCentered(kappa, p.x, p.y, p.z);
            const float s = air ? 1.0f : -1.0f;
            const float sd = s * d;
            const float reLocal = (std::fabs(kap) > kHigh) ? 0.5f * re : re;
            if (sd < -reLocal) { particleEscaped[(std::size_t)pi] = 1; continue; }
            if (!bumping) continue;
            const float sk = -s * kap;            // curvature of the own-phase feature
            if (sk > kHigh) continue;             // tendrils and small bubbles leave freely
            const float target = (sk > kMid) ? 0.0f : rs;
            // Liquid-defined interface: the liquid sits r_s inside a surface it
            // defines itself, so it is only bumped when it is on the wrong
            // side (inside the air's share of an overlap); bumping it off its
            // own band would walk the surface inwards step after step.
            const float trigger = (liquidInterface && !air) ? 0.0f : target;
            if (sd >= trigger) continue;
            const float gx = sampleCellCentered(gradPhiX, p.x, p.y, p.z);
            const float gy = sampleCellCentered(gradPhiY, p.x, p.y, p.z);
            const float gz = sampleCellCentered(gradPhiZ, p.x, p.y, p.z);
            const float gl = std::sqrt(gx * gx + gy * gy + gz * gz);
            if (gl < 1.0e-6f) continue;
            float move = s * target - d;
            move = water3d_internal::clampf(move, -maxMove, maxMove);
            // SDF solids: the level set continues through a wall (no interface
            // at walls), so its gradient can point through one: a film on the
            // outside of a glass was bumped into the wall and came out inside
            // (2026-11-19: up to 50 particles in an overflow, moved 2.8-2.9
            // cells in a step).  The bumped point and the straight way to it
            // stay outside the solid; else half and a quarter of the move are
            // tried, else the particle stays.
            for (int attempt = 0; attempt < (sdfGuard ? 3 : 1); ++attempt) {
                const float part = move * (attempt == 0 ? 1.0f : (attempt == 1 ? 0.5f : 0.25f));
                const float x = water3d_internal::clampf(p.x + part * gx / gl, minX, maxX);
                const float y = water3d_internal::clampf(p.y + part * gy / gl, minY, maxY);
                const float z = water3d_internal::clampf(p.z + part * gz / gl, minZ, maxZ);
                const int ci = water3d_internal::clampi((int)std::floor(x / dx), 0, nx - 1);
                const int cj = water3d_internal::clampi((int)std::floor(y / dx), 0, ny - 1);
                const int ck = water3d_internal::clampi((int)std::floor(z / dx), 0, nz - 1);
                if (solid[(std::size_t)idxCell(ci, cj, ck)]) continue;
                if (sdfGuard) {
                    bool clear = solidPhiAt(x, y, z, nullptr, nullptr, nullptr) >= 0.01f * dx;   // water3d_solid::kSolidParticleGap
                    for (int q = 1; q <= 3 && clear; ++q) {
                        const float t = 0.25f * (float)q;
                        clear = solidPhiAt(p.x + t * (x - p.x), p.y + t * (y - p.y), p.z + t * (z - p.z), nullptr, nullptr, nullptr) >= 0.0f;
                    }
                    if (!clear) continue;
                }
                p.x = x; p.y = y; p.z = z;
                ++local;
                break;
            }
        }
        bumped.fetch_add(local, std::memory_order_relaxed);
    };
    if (water3dWorkerPool().maxWorkers() > 1 && n >= 4096u) {
        water3dWorkerPool().parallelFor((int)n, 256, range);
    } else {
        range(0, (int)n);
    }
    bumpedLastStep = bumped.load();
    for (std::size_t pi = 0; pi < n; ++pi) if (particleEscaped[pi]) escapedList.push_back((int)pi);
    escapedLastStep = (int)escapedList.size();
}

// phi for the projection: a sphere around every escaped particle (paper
// eq. 10) of radius Params::twoPhaseCarveRadius (the particle radius by
// default; 0 = the escape radius r_e).
inline void MACWater3D::carveEscapedParticles() {
    const int cellCount = nx * ny * nz;
    if ((int)phiProj.size() != cellCount) phiProj = phi;
    else std::copy(phi.begin(), phi.end(), phiProj.begin());
    if (escapedList.empty()) return;
    const float rs = std::max(0.05f, params.twoPhaseParticleRadius) * dx;
    // Carved radius: Params::twoPhaseCarveRadius, or the escape radius.
    const float re = (params.twoPhaseCarveRadius > 0.0f) ? params.twoPhaseCarveRadius * dx
                                                         : std::max(rs, params.twoPhaseEscapeRadius * dx);
    const float reach = re + 2.0f * dx;
    const int R = (int)std::ceil(reach / dx);
    for (int pi : escapedList) {
        const Particle& p = particles[(std::size_t)pi];
        const float s = (p.phase == kPhaseAir) ? 1.0f : -1.0f;
        const int ci = water3d_internal::clampi((int)std::floor(p.x / dx), 0, nx - 1);
        const int cj = water3d_internal::clampi((int)std::floor(p.y / dx), 0, ny - 1);
        const int ck = water3d_internal::clampi((int)std::floor(p.z / dx), 0, nz - 1);
        for (int k = std::max(0, ck - R); k <= std::min(nz - 1, ck + R); ++k) {
            for (int j = std::max(0, cj - R); j <= std::min(ny - 1, cj + R); ++j) {
                for (int i = std::max(0, ci - R); i <= std::min(nx - 1, ci + R); ++i) {
                    const int id = idxCell(i, j, k);
                    if (solid[(std::size_t)id]) continue;
                    const float ex = (i + 0.5f) * dx - p.x, ey = (j + 0.5f) * dx - p.y, ez = (k + 0.5f) * dx - p.z;
                    const float d = std::sqrt(ex * ex + ey * ey + ez * ez);
                    if (d > reach) continue;
                    const float v = re - d;
                    float& cur = phiProj[(std::size_t)id];
                    if (s * cur < v) cur = s * v;
                }
            }
        }
    }
}

// Liquid fraction of every face (divergence, paper eq. 14), the interface
// position theta on the centre-to-centre segment (rho_hat) and the liquid
// cell mask, all from phiProj.
inline void MACWater3D::buildFaceFractions() {
    const int cellCount = nx * ny * nz;
    const std::size_t uCount = u.size(), vCount = v.size(), wCount = w.size();
    if (faceFracU.size() != uCount) faceFracU.assign(uCount, 0.0f);
    if (faceFracV.size() != vCount) faceFracV.assign(vCount, 0.0f);
    if (faceFracW.size() != wCount) faceFracW.assign(wCount, 0.0f);
    if (faceThetaU.size() != uCount) faceThetaU.assign(uCount, 0.0f);
    if (faceThetaV.size() != vCount) faceThetaV.assign(vCount, 0.0f);
    if (faceThetaW.size() != wCount) faceThetaW.assign(wCount, 0.0f);
    if ((int)liquid.size() != cellCount) liquid.assign((std::size_t)cellCount, (uint8_t)0);

    for (int id = 0; id < cellCount; ++id) {
        liquid[(std::size_t)id] = (!solid[(std::size_t)id] && phiProj[(std::size_t)id] < 0.0f) ? (uint8_t)1 : (uint8_t)0;
    }
    auto cellOk = [&](int i, int j, int k) -> bool {
        return i >= 0 && j >= 0 && k >= 0 && i < nx && j < ny && k < nz && !solid[(std::size_t)idxCell(i, j, k)];
    };
    const bool liquidFaces = params.twoPhaseLiquidFaces;
    auto fractions = [&](bool okA, float phiA, bool okB, float phiB, float& frac, float& theta) {
        if (okA && okB) {
            frac = water3d_twophase::faceLiquidFraction(phiA, phiB, dx);
            theta = water3d_twophase::segmentLiquidFraction(phiA, phiB);
            // The liquid carries every face that touches a liquid centre
            // (Params::twoPhaseLiquidFaces); the area fraction stays on the
            // faces between two air cells.
            if (liquidFaces && theta > 0.0f) frac = 1.0f;
        } else if (okA || okB) {
            const float pv = okA ? phiA : phiB;
            frac = theta = (pv < 0.0f) ? 1.0f : 0.0f;
        } else {
            frac = theta = 0.0f;
        }
    };
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i <= nx; ++i) {
                const bool okA = cellOk(i - 1, j, k), okB = cellOk(i, j, k);
                const float pa = okA ? phiProj[(std::size_t)idxCell(i - 1, j, k)] : 0.0f;
                const float pb = okB ? phiProj[(std::size_t)idxCell(i, j, k)] : 0.0f;
                const int id = idxU(i, j, k);
                fractions(okA, pa, okB, pb, faceFracU[(std::size_t)id], faceThetaU[(std::size_t)id]);
            }
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i < nx; ++i) {
                const bool okA = cellOk(i, j - 1, k), okB = cellOk(i, j, k);
                const float pa = okA ? phiProj[(std::size_t)idxCell(i, j - 1, k)] : 0.0f;
                const float pb = okB ? phiProj[(std::size_t)idxCell(i, j, k)] : 0.0f;
                const int id = idxV(i, j, k);
                fractions(okA, pa, okB, pb, faceFracV[(std::size_t)id], faceThetaV[(std::size_t)id]);
            }
    for (int k = 0; k <= nz; ++k)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                const bool okA = cellOk(i, j, k - 1), okB = cellOk(i, j, k);
                const float pa = okA ? phiProj[(std::size_t)idxCell(i, j, k - 1)] : 0.0f;
                const float pb = okB ? phiProj[(std::size_t)idxCell(i, j, k)] : 0.0f;
                const int id = idxW(i, j, k);
                fractions(okA, pa, okB, pb, faceFracW[(std::size_t)id], faceThetaW[(std::size_t)id]);
            }
}

// Liquid volume implied by phiProj (linear cell fraction, paper 3.5).
// `momentY` receives the first moment in y of the same fractions (volume
// times height of the cell centre), the level-set potential energy up to
// density and gravity (Stats::potentialEnergyLevelSet).
inline float MACWater3D::liquidVolumeFromPhi(double* momentY) const {
    const int cellCount = nx * ny * nz;
    if (momentY != nullptr) *momentY = 0.0;
    if ((int)phiProj.size() != cellCount) return 0.0f;
    double sum = 0.0, moment = 0.0;
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            const double yc = ((double)j + 0.5) * (double)dx;
            double rowSum = 0.0;
            for (int i = 0; i < nx; ++i) {
                const int id = idxCell(i, j, k);
                if (solid[(std::size_t)id]) continue;
                rowSum += (double)water3d_internal::clamp01(0.5f - phiProj[(std::size_t)id] / dx);
            }
            sum += rowSum;
            moment += rowSum * yc;
        }
    }
    const double cellVolume = (double)dx * (double)dx * (double)dx;
    if (momentY != nullptr) *momentY = moment * cellVolume;
    return (float)(sum * cellVolume);
}

// Closed air pockets (Params::twoPhasePocketVolume, water3d_pockets.h): the
// air regions of phiProj (6-connected through faces that are not closed;
// numbered in the scan order of their first cell), their volumes, their links
// to the last step's pockets through the cells they share and the air
// injected since the last step, then water3d_pockets::advance.  Writes
// airPockets (targets, sources) and airPocketCell (the code of every cell),
// which the projection reads and the next labelling links from.
inline void MACWater3D::labelAirPocketsCpu() {
    using water3d_pockets::Region;
    const int cellCount = nx * ny * nz;
    if (cellCount <= 0 || (int)phiProj.size() != cellCount || (int)solid.size() != cellCount) { resetAirPockets(); return; }
    const bool partial = partialFacesPresent;
    const int bt = effectiveBorderThickness();
    // The tank's top row: the atmosphere of a sealed box, the open boundary otherwise.
    const int jOpen = params.openTop ? ny - 1 : ny - 1 - bt;
    const float invDx = 1.0f / dx;
    auto isAir = [&](int id) { return solid[(std::size_t)id] == 0 && phiProj[(std::size_t)id] > 0.0f; };
    auto faceOk = [&](const std::vector<float>& open, int fid) {
        return !partial || water3d_internal::faceOpenCoeff(open[(std::size_t)fid]) > 0.0f;
    };

    std::vector<int>& label = airPocketLabel;
    label.assign((std::size_t)cellCount, -1);
    std::vector<int>& stack = airPocketStack;
    stack.clear();
    std::vector<Region> regions;
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                const int seed = idxCell(i, j, k);
                if (label[(std::size_t)seed] >= 0 || !isAir(seed)) continue;
                const int r = (int)regions.size();
                Region reg;
                label[(std::size_t)seed] = r;
                stack.push_back(seed);
                while (!stack.empty()) {
                    const int id = stack.back();
                    stack.pop_back();
                    const int ci = id % nx, cj = (id / nx) % ny, ck = id / (nx * ny);
                    reg.volume += (double)water3d_internal::clamp01(0.5f + phiProj[(std::size_t)id] * invDx);
                    ++reg.cells;
                    if (cj == jOpen) reg.open = true;
                    auto visit = [&](int ni, int nj, int nk, bool through) {
                        if (!through || ni < 0 || nj < 0 || nk < 0 || ni >= nx || nj >= ny || nk >= nz) return;
                        const int nid = idxCell(ni, nj, nk);
                        if (label[(std::size_t)nid] >= 0 || !isAir(nid)) return;
                        label[(std::size_t)nid] = r;
                        stack.push_back(nid);
                    };
                    visit(ci - 1, cj, ck, faceOk(uFaceOpen, idxU(ci, cj, ck)));
                    visit(ci + 1, cj, ck, faceOk(uFaceOpen, idxU(ci + 1, cj, ck)));
                    visit(ci, cj - 1, ck, faceOk(vFaceOpen, idxV(ci, cj, ck)));
                    visit(ci, cj + 1, ck, faceOk(vFaceOpen, idxV(ci, cj + 1, ck)));
                    visit(ci, cj, ck - 1, faceOk(wFaceOpen, idxW(ci, cj, ck)));
                    visit(ci, cj, ck + 1, faceOk(wFaceOpen, idxW(ci, cj, ck + 1)));
                }
                regions.push_back(reg);
            }
        }
    }
    // Liquid cells that still hold air (-dx/2 < phiProj <= 0) give their air
    // fraction to the first closed region next to them (the benchmark probe's rule).
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                const int id = idxCell(i, j, k);
                if (label[(std::size_t)id] >= 0 || solid[(std::size_t)id] != 0) continue;
                const float f = 0.5f + phiProj[(std::size_t)id] * invDx;
                if (!(f > 0.0f)) continue;
                const int nb[6][3] = {{-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}};
                for (const auto& o : nb) {
                    const int ni = i + o[0], nj = j + o[1], nk = k + o[2];
                    if (ni < 0 || nj < 0 || nk < 0 || ni >= nx || nj >= ny || nk >= nz) continue;
                    const int m = label[(std::size_t)idxCell(ni, nj, nk)];
                    if (m >= 0 && !regions[(std::size_t)m].open) {
                        regions[(std::size_t)m].volume += (double)water3d_internal::clamp01(f);
                        break;
                    }
                }
            }
        }
    }
    // Links to the last step's pockets and the injected air.
    std::vector<std::pair<int, int>> links;
    const bool havePrev = !airPocketsFresh && (int)airPocketCell.size() == cellCount;
    if (havePrev && !airPockets.empty()) {
        for (int id = 0; id < cellCount; ++id) {
            const int r = label[(std::size_t)id];
            if (r < 0) continue;
            const int o = water3d_pockets::pocketOfCode(airPocketCell[(std::size_t)id]);
            if (o >= 0) links.emplace_back(r, o);
        }
        std::sort(links.begin(), links.end());
        links.erase(std::unique(links.begin(), links.end()), links.end());
    }
    std::vector<std::pair<int, double>> injected;
    for (const AirInjection& a : airPocketInjections) {
        if (a.cell < 0 || a.cell >= cellCount) continue;
        const int r = label[(std::size_t)a.cell];
        if (r >= 0) injected.emplace_back(r, a.volume);
    }
    airPocketInjections.clear();

    water3d_pockets::Settings settings;
    settings.minCells = (double)std::max(0.0f, params.twoPhasePocketMinCells);
    settings.tau = (double)pocketRelaxTimeForStep(dt);
    settings.dt = (double)dt;
    std::vector<int> pocketOf;
    std::vector<water3d_pockets::Pocket> next;
    const std::vector<water3d_pockets::Pocket> none;
    water3d_pockets::advance(havePrev ? airPockets : none, regions, links, injected, settings, pocketOf, next);
    airPockets.swap(next);
    airPocketCell.assign((std::size_t)cellCount, -1);
    for (int id = 0; id < cellCount; ++id) {
        const int r = label[(std::size_t)id];
        if (r < 0) continue;
        const int p = pocketOf[(std::size_t)r];
        if (p >= 0) airPocketCell[(std::size_t)id] = water3d_pockets::cellCode(airPockets[(std::size_t)p], p);
    }
    airPocketsFresh = false;
}

// Both fields extrapolated.  Before the projection a face is valid when a
// particle of the phase touched it (transfer weight > 0); after it, when the
// phase has a nonzero fraction of the face (paper 3.2.2 / 3.4).  Inside the
// liquid the air field is set to the liquid field instead of extrapolated.
inline void MACWater3D::extrapolateTwoPhaseFields(bool afterProjection) {
    auto bothLiquid = [&](int axis, int i, int j, int k) -> bool {
        int ai = i, aj = j, ak = k;
        if (axis == 0) --ai; else if (axis == 1) --aj; else --ak;
        if (ai < 0 || aj < 0 || ak < 0) return false;
        if (i >= nx || j >= ny || k >= nz) return false;
        return liquid[(std::size_t)idxCell(ai, aj, ak)] != 0 && liquid[(std::size_t)idxCell(i, j, k)] != 0;
    };
    // Air field inside the liquid: copy the liquid field.
    for (int k = 0; k < nz; ++k) for (int j = 0; j < ny; ++j) for (int i = 0; i <= nx; ++i)
        if (bothLiquid(0, i, j, k)) { const int id = idxU(i, j, k); uA[(std::size_t)id] = u[(std::size_t)id]; }
    for (int k = 0; k < nz; ++k) for (int j = 0; j <= ny; ++j) for (int i = 0; i < nx; ++i)
        if (bothLiquid(1, i, j, k)) { const int id = idxV(i, j, k); vA[(std::size_t)id] = v[(std::size_t)id]; }
    for (int k = 0; k <= nz; ++k) for (int j = 0; j < ny; ++j) for (int i = 0; i < nx; ++i)
        if (bothLiquid(2, i, j, k)) { const int id = idxW(i, j, k); wA[(std::size_t)id] = w[(std::size_t)id]; }

    const int iters = std::max(0, params.extrapolationIters);
    // SDF solids: faces they close are filled by the extrapolation after the
    // projection, then lose their normal component (constrainSolidFaces).
    const bool sdf = sdfSolidsPresent;
    auto sdfClosed = [&](int axis, int id) {
        return sdf && water3d_internal::faceOpenCoeff((axis == 0 ? uFaceOpen : axis == 1 ? vFaceOpen : wFaceOpen)[(std::size_t)id]) <= 0.0f;
    };
    if (afterProjection) {
        extrapolateMacField(u, v, w, validU, validV, validW, validUNext, validVNext, validWNext,
            extrapFrontierU, extrapFrontierV, extrapFrontierW, extrapNextFrontierU, extrapNextFrontierV, extrapNextFrontierW, iters,
            [&](int axis, int, int, int, int id) {
                const float f = (axis == 0) ? faceFracU[(std::size_t)id] : (axis == 1) ? faceFracV[(std::size_t)id] : faceFracW[(std::size_t)id];
                return f > 0.0f && !sdfClosed(axis, id);
            });
        extrapolateMacField(uA, vA, wA, validUA, validVA, validWA, validUNext, validVNext, validWNext,
            extrapFrontierU, extrapFrontierV, extrapFrontierW, extrapNextFrontierU, extrapNextFrontierV, extrapNextFrontierW, iters,
            [&](int axis, int i, int j, int k, int id) {
                const float f = (axis == 0) ? faceFracU[(std::size_t)id] : (axis == 1) ? faceFracV[(std::size_t)id] : faceFracW[(std::size_t)id];
                return (f < 1.0f || bothLiquid(axis, i, j, k)) && !sdfClosed(axis, id);
            });
        constrainSolidFaces(u, v, w);
        constrainSolidFaces(uA, vA, wA);
    } else {
        extrapolateMacField(u, v, w, validU, validV, validW, validUNext, validVNext, validWNext,
            extrapFrontierU, extrapFrontierV, extrapFrontierW, extrapNextFrontierU, extrapNextFrontierV, extrapNextFrontierW, iters,
            [&](int axis, int, int, int, int id) {
                const float wgt = (axis == 0) ? uWeight[(std::size_t)id] : (axis == 1) ? vWeight[(std::size_t)id] : wWeight[(std::size_t)id];
                return wgt > 1.0e-6f;
            });
        extrapolateMacField(uA, vA, wA, validUA, validVA, validWA, validUNext, validVNext, validWNext,
            extrapFrontierU, extrapFrontierV, extrapFrontierW, extrapNextFrontierU, extrapNextFrontierV, extrapNextFrontierW, iters,
            [&](int axis, int i, int j, int k, int id) {
                const float wgt = (axis == 0) ? uWeightA[(std::size_t)id] : (axis == 1) ? vWeightA[(std::size_t)id] : wWeightA[(std::size_t)id];
                return wgt > 1.0e-6f || bothLiquid(axis, i, j, k);
            });
    }
}

// Double-precision Jacobi-preconditioned CG for the two-phase system: the
// 7-point stencil of the solver weights faceWeightU/V/W on every non-solid
// cell of the full grid.  Float arithmetic cannot resolve the residual of
// the air rows, whose weights (rho_L / rho_A, about 800) multiply nearly
// equal pressures.  `tolRhs` caps max |r| in rhs units (divergence / dt),
// `relTol` is relative to the initial residual.  Returns the iterations.
inline int MACWater3D::solveTwoPhasePressureDouble(std::vector<float>& p, const std::vector<float>& rhs,
                                                   int maxIters, float tolRhs, float relTol, bool removeMean) {
    const int cellCount = nx * ny * nz;
    if (cellCount <= 0) return 0;
    const double invDx2 = 1.0 / ((double)dx * (double)dx);
    auto ensure = [&](std::vector<double>& f) { if ((int)f.size() != cellCount) f.assign((std::size_t)cellCount, 0.0); };
    ensure(pcgX); ensure(pcgR); ensure(pcgZ); ensure(pcgD); ensure(pcgQ); ensure(pcgDiag); ensure(pcgDiagInv);

    int fluidCount = 0;
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                const int id = idxCell(i, j, k);
                if (solid[(std::size_t)id]) { pcgDiag[(std::size_t)id] = 0.0; pcgDiagInv[(std::size_t)id] = 0.0; pcgX[(std::size_t)id] = 0.0; continue; }
                const double diag = ((double)faceWeightU[(std::size_t)idxU(i, j, k)] + (double)faceWeightU[(std::size_t)idxU(i + 1, j, k)] +
                                     (double)faceWeightV[(std::size_t)idxV(i, j, k)] + (double)faceWeightV[(std::size_t)idxV(i, j + 1, k)] +
                                     (double)faceWeightW[(std::size_t)idxW(i, j, k)] + (double)faceWeightW[(std::size_t)idxW(i, j, k + 1)]) * invDx2;
                pcgDiag[(std::size_t)id] = diag;
                pcgDiagInv[(std::size_t)id] = (diag > 0.0) ? 1.0 / diag : 0.0;
                pcgX[(std::size_t)id] = (double)p[(std::size_t)id];
                ++fluidCount;
            }
        }
    }
    if (fluidCount == 0) return 0;

    auto applyA = [&](const std::vector<double>& in, std::vector<double>& out) {
        auto slab = [&](int k0, int k1) {
            for (int k = k0; k < k1; ++k) {
                for (int j = 0; j < ny; ++j) {
                    for (int i = 0; i < nx; ++i) {
                        const int id = idxCell(i, j, k);
                        if (solid[(std::size_t)id]) { out[(std::size_t)id] = 0.0; continue; }
                        double sum = 0.0;
                        auto take = [&](int ni, int nj, int nk, float wgt) {
                            if (wgt <= 0.0f) return;
                            if (ni < 0 || nj < 0 || nk < 0 || ni >= nx || nj >= ny || nk >= nz) return;
                            const int nid = idxCell(ni, nj, nk);
                            if (solid[(std::size_t)nid]) return;
                            sum += (double)wgt * in[(std::size_t)nid];
                        };
                        take(i - 1, j, k, faceWeightU[(std::size_t)idxU(i, j, k)]);
                        take(i + 1, j, k, faceWeightU[(std::size_t)idxU(i + 1, j, k)]);
                        take(i, j - 1, k, faceWeightV[(std::size_t)idxV(i, j, k)]);
                        take(i, j + 1, k, faceWeightV[(std::size_t)idxV(i, j + 1, k)]);
                        take(i, j, k - 1, faceWeightW[(std::size_t)idxW(i, j, k)]);
                        take(i, j, k + 1, faceWeightW[(std::size_t)idxW(i, j, k + 1)]);
                        out[(std::size_t)id] = pcgDiag[(std::size_t)id] * in[(std::size_t)id] - sum * invDx2;
                    }
                }
            }
        };
        if (water3dWorkerPool().maxWorkers() > 1 && cellCount >= 16384) water3dWorkerPool().parallelFor(nz, 1, slab);
        else slab(0, nz);
    };
    auto dot = [&](const std::vector<double>& a, const std::vector<double>& b) {
        double s = 0.0;
        for (int id = 0; id < cellCount; ++id) if (!solid[(std::size_t)id]) s += a[(std::size_t)id] * b[(std::size_t)id];
        return s;
    };
    auto maxAbs = [&](const std::vector<double>& a) {
        double m = 0.0;
        for (int id = 0; id < cellCount; ++id) if (!solid[(std::size_t)id]) m = std::max(m, std::fabs(a[(std::size_t)id]));
        return m;
    };
    auto fluidMean = [&](const std::vector<double>& a) {
        double s = 0.0;
        for (int id = 0; id < cellCount; ++id) if (!solid[(std::size_t)id]) s += a[(std::size_t)id];
        return s / (double)fluidCount;
    };

    // Pure Neumann box: the system is consistent only for a mean-free rhs.
    double bMean = 0.0;
    if (removeMean) {
        double s = 0.0;
        for (int id = 0; id < cellCount; ++id) if (!solid[(std::size_t)id]) s += (double)rhs[(std::size_t)id];
        bMean = s / (double)fluidCount;
    }
    applyA(pcgX, pcgQ);
    for (int id = 0; id < cellCount; ++id) {
        pcgR[(std::size_t)id] = solid[(std::size_t)id] ? 0.0 : ((double)rhs[(std::size_t)id] - bMean - pcgQ[(std::size_t)id]);
    }
    const double rInf0 = maxAbs(pcgR);
    int iters = 0;
    if (rInf0 > (double)tolRhs) {
        for (int id = 0; id < cellCount; ++id) { pcgZ[(std::size_t)id] = pcgR[(std::size_t)id] * pcgDiagInv[(std::size_t)id]; pcgD[(std::size_t)id] = pcgZ[(std::size_t)id]; }
        double deltaNew = dot(pcgR, pcgZ);
        for (int it = 0; it < maxIters && deltaNew > 0.0; ++it) {
            ++iters;
            applyA(pcgD, pcgQ);
            const double dq = dot(pcgD, pcgQ);
            if (!(dq > 0.0) || !std::isfinite(dq)) break;
            const double alpha = deltaNew / dq;
            for (int id = 0; id < cellCount; ++id) {
                pcgX[(std::size_t)id] += alpha * pcgD[(std::size_t)id];
                pcgR[(std::size_t)id] -= alpha * pcgQ[(std::size_t)id];
            }
            const double rInf = maxAbs(pcgR);
            if (!std::isfinite(rInf) || rInf <= (double)tolRhs || rInf <= (double)relTol * rInf0) break;
            for (int id = 0; id < cellCount; ++id) pcgZ[(std::size_t)id] = pcgR[(std::size_t)id] * pcgDiagInv[(std::size_t)id];
            const double deltaOld = deltaNew;
            deltaNew = dot(pcgR, pcgZ);
            const double beta = deltaNew / deltaOld;
            for (int id = 0; id < cellCount; ++id) pcgD[(std::size_t)id] = pcgZ[(std::size_t)id] + beta * pcgD[(std::size_t)id];
        }
    }
    if (removeMean) {
        const double mean = fluidMean(pcgX);
        for (int id = 0; id < cellCount; ++id) if (!solid[(std::size_t)id]) pcgX[(std::size_t)id] -= mean;
    }
    for (int id = 0; id < cellCount; ++id) p[(std::size_t)id] = solid[(std::size_t)id] ? 0.0f : (float)pcgX[(std::size_t)id];
    return iters;
}

// -----------------------------------------------------------------------------
// Double-precision multigrid-preconditioned CG for the two-phase system.
//
// Geometric 2:1 coarsening with the Galerkin coarse operator of piecewise-
// constant prolongation P and cell-averaging restriction R = P^T / 8: with
// A = (1/h^2) sum_f w_f (e_a - e_b)(e_a - e_b)^T, fine faces inside a coarse
// cell drop out and a coarse face carries half the sum of the fine face
// weights across it (R A P with H = 2h), so every level keeps the 7-point
// stencil, parallel conductances add, and the coarse-grid correction is
// variational: it cannot diverge on this SPD system whatever the coefficient
// jump, which is what defeated the arithmetic averaging of the single-phase
// multigrid.  Dirichlet couplings (the open top) that fall inside a coarse
// cell are summed into that cell's diagonal the same way.  Red-black
// Gauss-Seidel smoothing, two sweeps before and two after in mirrored colour
// order so the V-cycle is symmetric (a valid CG preconditioner),
// pressureMGCoarseIters sweeps on the coarsest level.  Everything in double:
// see solveTwoPhasePressureDouble for why float cannot evaluate the residual.
// -----------------------------------------------------------------------------

inline void MACWater3D::buildTwoPhaseMGLevels() {
    const int cellCount = nx * ny * nz;
    const bool rebuild = twoPhaseMG.empty() || twoPhaseMG[0].nx != nx || twoPhaseMG[0].ny != ny || twoPhaseMG[0].nz != nz;
    if (rebuild) {
        twoPhaseMG.clear();
        int lx = nx, ly = ny, lz = nz;
        for (int lev = 0; lev < 10; ++lev) {
            TwoPhaseMGLevel L;
            L.nx = lx; L.ny = ly; L.nz = lz;
            const std::size_t n = (std::size_t)lx * ly * lz;
            L.active.assign(n, (uint8_t)0);
            L.wU.assign((std::size_t)(lx + 1) * ly * lz, 0.0);
            L.wV.assign((std::size_t)lx * (ly + 1) * lz, 0.0);
            L.wW.assign((std::size_t)lx * ly * (lz + 1), 0.0);
            L.dirichlet.assign(n, 0.0);
            L.diag.assign(n, 0.0);
            L.x.assign(n, 0.0);
            L.b.assign(n, 0.0);
            L.r.assign(n, 0.0);
            twoPhaseMG.push_back(std::move(L));
            if (lx <= 4 || ly <= 4 || lz <= 4) break;
            const int cx = std::max(2, (lx + 1) / 2), cy = std::max(2, (ly + 1) / 2), cz = std::max(2, (lz + 1) / 2);
            if (cx == lx && cy == ly && cz == lz) break;
            lx = cx; ly = cy; lz = cz;
        }
    }

    // Level 0 from the solver weights (open-top faces at j == ny are part of wV).
    {
        TwoPhaseMGLevel& L = twoPhaseMG[0];
        L.invDx2 = 1.0 / ((double)dx * (double)dx);
        for (int id = 0; id < cellCount; ++id) L.active[(std::size_t)id] = solid[(std::size_t)id] ? (uint8_t)0 : (uint8_t)1;
        for (std::size_t i = 0; i < faceWeightU.size(); ++i) L.wU[i] = (double)faceWeightU[i];
        for (std::size_t i = 0; i < faceWeightV.size(); ++i) L.wV[i] = (double)faceWeightV[i];
        for (std::size_t i = 0; i < faceWeightW.size(); ++i) L.wW[i] = (double)faceWeightW[i];
        std::fill(L.dirichlet.begin(), L.dirichlet.end(), 0.0);
    }

    // Coarser levels.
    for (std::size_t lev = 1; lev < twoPhaseMG.size(); ++lev) {
        const TwoPhaseMGLevel& F = twoPhaseMG[lev - 1];
        TwoPhaseMGLevel& C = twoPhaseMG[lev];
        C.invDx2 = 0.25 * F.invDx2;
        std::fill(C.active.begin(), C.active.end(), (uint8_t)0);
        std::fill(C.wU.begin(), C.wU.end(), 0.0);
        std::fill(C.wV.begin(), C.wV.end(), 0.0);
        std::fill(C.wW.begin(), C.wW.end(), 0.0);
        std::fill(C.dirichlet.begin(), C.dirichlet.end(), 0.0);
        for (int K = 0; K < C.nz; ++K) {
            for (int J = 0; J < C.ny; ++J) {
                for (int I = 0; I < C.nx; ++I) {
                    const int cid = C.cellIndex(I, J, K);
                    bool any = false;
                    double dir = 0.0;
                    for (int dk = 0; dk < 2; ++dk) {
                        const int fk = 2 * K + dk; if (fk >= F.nz) continue;
                        for (int dj = 0; dj < 2; ++dj) {
                            const int fj = 2 * J + dj; if (fj >= F.ny) continue;
                            for (int di = 0; di < 2; ++di) {
                                const int fi = 2 * I + di; if (fi >= F.nx) continue;
                                const int fid = F.cellIndex(fi, fj, fk);
                                if (F.active[(std::size_t)fid]) any = true;
                                dir += F.dirichlet[(std::size_t)fid];
                                // Fine boundary faces no coarse face reaches (odd sizes)
                                // stay as Dirichlet couplings of the parent.
                                if (fi + 1 == F.nx && (fi + 1) % 2 == 1) dir += F.wU[(std::size_t)F.uIndex(fi + 1, fj, fk)];
                                if (fj + 1 == F.ny && (fj + 1) % 2 == 1) dir += F.wV[(std::size_t)F.vIndex(fi, fj + 1, fk)];
                                if (fk + 1 == F.nz && (fk + 1) % 2 == 1) dir += F.wW[(std::size_t)F.wIndex(fi, fj, fk + 1)];
                            }
                        }
                    }
                    C.active[(std::size_t)cid] = any ? (uint8_t)1 : (uint8_t)0;
                    C.dirichlet[(std::size_t)cid] = 0.5 * dir;
                }
            }
        }
        // Coarse faces: half the sum of the fine faces across them.
        for (int K = 0; K < C.nz; ++K)
            for (int J = 0; J < C.ny; ++J)
                for (int I = 0; I <= C.nx; ++I) {
                    const int fi = 2 * I;
                    if (fi > F.nx) continue;
                    double s = 0.0;
                    for (int dk = 0; dk < 2; ++dk) { const int fk = 2 * K + dk; if (fk >= F.nz) continue;
                        for (int dj = 0; dj < 2; ++dj) { const int fj = 2 * J + dj; if (fj >= F.ny) continue;
                            s += F.wU[(std::size_t)F.uIndex(fi, fj, fk)]; } }
                    C.wU[(std::size_t)C.uIndex(I, J, K)] = 0.5 * s;
                }
        for (int K = 0; K < C.nz; ++K)
            for (int J = 0; J <= C.ny; ++J)
                for (int I = 0; I < C.nx; ++I) {
                    const int fj = 2 * J;
                    if (fj > F.ny) continue;
                    double s = 0.0;
                    for (int dk = 0; dk < 2; ++dk) { const int fk = 2 * K + dk; if (fk >= F.nz) continue;
                        for (int di = 0; di < 2; ++di) { const int fi = 2 * I + di; if (fi >= F.nx) continue;
                            s += F.wV[(std::size_t)F.vIndex(fi, fj, fk)]; } }
                    C.wV[(std::size_t)C.vIndex(I, J, K)] = 0.5 * s;
                }
        for (int K = 0; K <= C.nz; ++K)
            for (int J = 0; J < C.ny; ++J)
                for (int I = 0; I < C.nx; ++I) {
                    const int fk = 2 * K;
                    if (fk > F.nz) continue;
                    double s = 0.0;
                    for (int dj = 0; dj < 2; ++dj) { const int fj = 2 * J + dj; if (fj >= F.ny) continue;
                        for (int di = 0; di < 2; ++di) { const int fi = 2 * I + di; if (fi >= F.nx) continue;
                            s += F.wW[(std::size_t)F.wIndex(fi, fj, fk)]; } }
                    C.wW[(std::size_t)C.wIndex(I, J, K)] = 0.5 * s;
                }
    }

    // Diagonals.
    for (TwoPhaseMGLevel& L : twoPhaseMG) {
        for (int k = 0; k < L.nz; ++k)
            for (int j = 0; j < L.ny; ++j)
                for (int i = 0; i < L.nx; ++i) {
                    const int id = L.cellIndex(i, j, k);
                    if (!L.active[(std::size_t)id]) { L.diag[(std::size_t)id] = 0.0; continue; }
                    L.diag[(std::size_t)id] = L.wU[(std::size_t)L.uIndex(i, j, k)] + L.wU[(std::size_t)L.uIndex(i + 1, j, k)] +
                                              L.wV[(std::size_t)L.vIndex(i, j, k)] + L.wV[(std::size_t)L.vIndex(i, j + 1, k)] +
                                              L.wW[(std::size_t)L.wIndex(i, j, k)] + L.wW[(std::size_t)L.wIndex(i, j, k + 1)] +
                                              L.dirichlet[(std::size_t)id];
                }
    }
}

// out = A in on one level (7-point stencil, scaled by invDx2).
inline void MACWater3D::twoPhaseMGApply(int lev, const std::vector<double>& in, std::vector<double>& out) {
    const TwoPhaseMGLevel& L = twoPhaseMG[(std::size_t)lev];
    auto slab = [&](int k0, int k1) {
        for (int k = k0; k < k1; ++k) {
            for (int j = 0; j < L.ny; ++j) {
                for (int i = 0; i < L.nx; ++i) {
                    const int id = L.cellIndex(i, j, k);
                    if (!L.active[(std::size_t)id]) { out[(std::size_t)id] = 0.0; continue; }
                    double sum = 0.0;
                    if (i > 0)          sum += L.wU[(std::size_t)L.uIndex(i, j, k)] * in[(std::size_t)L.cellIndex(i - 1, j, k)];
                    if (i + 1 < L.nx)   sum += L.wU[(std::size_t)L.uIndex(i + 1, j, k)] * in[(std::size_t)L.cellIndex(i + 1, j, k)];
                    if (j > 0)          sum += L.wV[(std::size_t)L.vIndex(i, j, k)] * in[(std::size_t)L.cellIndex(i, j - 1, k)];
                    if (j + 1 < L.ny)   sum += L.wV[(std::size_t)L.vIndex(i, j + 1, k)] * in[(std::size_t)L.cellIndex(i, j + 1, k)];
                    if (k > 0)          sum += L.wW[(std::size_t)L.wIndex(i, j, k)] * in[(std::size_t)L.cellIndex(i, j, k - 1)];
                    if (k + 1 < L.nz)   sum += L.wW[(std::size_t)L.wIndex(i, j, k + 1)] * in[(std::size_t)L.cellIndex(i, j, k + 1)];
                    out[(std::size_t)id] = (L.diag[(std::size_t)id] * in[(std::size_t)id] - sum) * L.invDx2;
                }
            }
        }
    };
    if (water3dWorkerPool().maxWorkers() > 1 && (std::size_t)L.nx * L.ny * L.nz >= 16384u) water3dWorkerPool().parallelFor(L.nz, 1, slab);
    else slab(0, L.nz);
}

// Red-black Gauss-Seidel sweeps on x with rhs b; `reverse` sweeps black then red.
inline void MACWater3D::twoPhaseMGSmooth(int lev, int sweeps, bool reverse) {
    TwoPhaseMGLevel& L = twoPhaseMG[(std::size_t)lev];
    std::vector<double>& x = L.x;
    const std::vector<double>& b = L.b;
    const double invInvDx2 = 1.0 / L.invDx2;
    auto sweepColor = [&](int color) {
        auto slab = [&](int k0, int k1) {
            for (int k = k0; k < k1; ++k) {
                for (int j = 0; j < L.ny; ++j) {
                    for (int i = ((j + k) & 1) ^ color; i < L.nx; i += 2) {
                        const int id = L.cellIndex(i, j, k);
                        const double diag = L.diag[(std::size_t)id];
                        if (!L.active[(std::size_t)id] || diag <= 0.0) continue;
                        double sum = 0.0;
                        if (i > 0)          sum += L.wU[(std::size_t)L.uIndex(i, j, k)] * x[(std::size_t)L.cellIndex(i - 1, j, k)];
                        if (i + 1 < L.nx)   sum += L.wU[(std::size_t)L.uIndex(i + 1, j, k)] * x[(std::size_t)L.cellIndex(i + 1, j, k)];
                        if (j > 0)          sum += L.wV[(std::size_t)L.vIndex(i, j, k)] * x[(std::size_t)L.cellIndex(i, j - 1, k)];
                        if (j + 1 < L.ny)   sum += L.wV[(std::size_t)L.vIndex(i, j + 1, k)] * x[(std::size_t)L.cellIndex(i, j + 1, k)];
                        if (k > 0)          sum += L.wW[(std::size_t)L.wIndex(i, j, k)] * x[(std::size_t)L.cellIndex(i, j, k - 1)];
                        if (k + 1 < L.nz)   sum += L.wW[(std::size_t)L.wIndex(i, j, k + 1)] * x[(std::size_t)L.cellIndex(i, j, k + 1)];
                        x[(std::size_t)id] = (b[(std::size_t)id] * invInvDx2 + sum) / diag;
                    }
                }
            }
        };
        if (water3dWorkerPool().maxWorkers() > 1 && (std::size_t)L.nx * L.ny * L.nz >= 16384u) water3dWorkerPool().parallelFor(L.nz, 1, slab);
        else slab(0, L.nz);
    };
    for (int s = 0; s < sweeps; ++s) {
        if (reverse) { sweepColor(1); sweepColor(0); }
        else         { sweepColor(0); sweepColor(1); }
    }
}

inline void MACWater3D::twoPhaseMGVCycle(int lev) {
    TwoPhaseMGLevel& L = twoPhaseMG[(std::size_t)lev];
    const bool coarsest = ((std::size_t)lev + 1u == twoPhaseMG.size());
    if (coarsest) {
        const int sweeps = std::max(4, params.pressureMGCoarseIters / 2);
        twoPhaseMGSmooth(lev, sweeps, false);
        twoPhaseMGSmooth(lev, sweeps, true);
        return;
    }
    twoPhaseMGSmooth(lev, 2, false);
    twoPhaseMGApply(lev, L.x, L.r);
    for (std::size_t i = 0; i < L.r.size(); ++i) L.r[i] = L.b[i] - L.r[i];

    TwoPhaseMGLevel& C = twoPhaseMG[(std::size_t)lev + 1u];
    std::fill(C.b.begin(), C.b.end(), 0.0);
    std::fill(C.x.begin(), C.x.end(), 0.0);
    for (int k = 0; k < L.nz; ++k)
        for (int j = 0; j < L.ny; ++j)
            for (int i = 0; i < L.nx; ++i) {
                const int id = L.cellIndex(i, j, k);
                if (!L.active[(std::size_t)id]) continue;
                C.b[(std::size_t)C.cellIndex(i >> 1, j >> 1, k >> 1)] += 0.125 * L.r[(std::size_t)id];
            }
    twoPhaseMGVCycle(lev + 1);
    for (int k = 0; k < L.nz; ++k)
        for (int j = 0; j < L.ny; ++j)
            for (int i = 0; i < L.nx; ++i) {
                const int id = L.cellIndex(i, j, k);
                if (!L.active[(std::size_t)id]) continue;
                L.x[(std::size_t)id] += C.x[(std::size_t)C.cellIndex(i >> 1, j >> 1, k >> 1)];
            }
    twoPhaseMGSmooth(lev, 2, true);
}

inline int MACWater3D::solveTwoPhasePressureMG(std::vector<float>& p, const std::vector<float>& rhs,
                                               int maxIters, float tolRhs, float relTol, bool removeMean) {
    const int cellCount = nx * ny * nz;
    if (cellCount <= 0) return 0;
    buildTwoPhaseMGLevels();
    TwoPhaseMGLevel& L0 = twoPhaseMG[0];
    auto ensure = [&](std::vector<double>& f) { if ((int)f.size() != cellCount) f.assign((std::size_t)cellCount, 0.0); };
    ensure(pcgX); ensure(pcgR); ensure(pcgZ); ensure(pcgD); ensure(pcgQ);

    int fluidCount = 0;
    for (int id = 0; id < cellCount; ++id) if (L0.active[(std::size_t)id]) ++fluidCount;
    if (fluidCount == 0) return 0;

    auto dot = [&](const std::vector<double>& a, const std::vector<double>& b) {
        double s = 0.0;
        for (int id = 0; id < cellCount; ++id) if (L0.active[(std::size_t)id]) s += a[(std::size_t)id] * b[(std::size_t)id];
        return s;
    };
    auto maxAbs = [&](const std::vector<double>& a) {
        double m = 0.0;
        for (int id = 0; id < cellCount; ++id) if (L0.active[(std::size_t)id]) m = std::max(m, std::fabs(a[(std::size_t)id]));
        return m;
    };
    auto subtractMean = [&](std::vector<double>& a) {
        if (!removeMean) return;
        double s = 0.0;
        for (int id = 0; id < cellCount; ++id) if (L0.active[(std::size_t)id]) s += a[(std::size_t)id];
        const double mean = s / (double)fluidCount;
        for (int id = 0; id < cellCount; ++id) if (L0.active[(std::size_t)id]) a[(std::size_t)id] -= mean;
    };
    // z = V-cycle(r), mean-free in a sealed box.
    auto precondition = [&](const std::vector<double>& rIn, std::vector<double>& zOut) {
        for (int id = 0; id < cellCount; ++id) { L0.b[(std::size_t)id] = L0.active[(std::size_t)id] ? rIn[(std::size_t)id] : 0.0; L0.x[(std::size_t)id] = 0.0; }
        twoPhaseMGVCycle(0);
        for (int id = 0; id < cellCount; ++id) zOut[(std::size_t)id] = L0.active[(std::size_t)id] ? L0.x[(std::size_t)id] : 0.0;
        subtractMean(zOut);
    };

    double bMean = 0.0;
    if (removeMean) {
        double s = 0.0;
        for (int id = 0; id < cellCount; ++id) if (L0.active[(std::size_t)id]) s += (double)rhs[(std::size_t)id];
        bMean = s / (double)fluidCount;
    }
    for (int id = 0; id < cellCount; ++id) pcgX[(std::size_t)id] = L0.active[(std::size_t)id] ? (double)p[(std::size_t)id] : 0.0;
    twoPhaseMGApply(0, pcgX, pcgQ);
    for (int id = 0; id < cellCount; ++id) {
        pcgR[(std::size_t)id] = L0.active[(std::size_t)id] ? ((double)rhs[(std::size_t)id] - bMean - pcgQ[(std::size_t)id]) : 0.0;
    }
    const double rInf0 = maxAbs(pcgR);
    int iters = 0;
    int restarts = 0;
    if (rInf0 > (double)tolRhs) {
        precondition(pcgR, pcgZ);
        for (int id = 0; id < cellCount; ++id) pcgD[(std::size_t)id] = pcgZ[(std::size_t)id];
        double deltaNew = dot(pcgR, pcgZ);
        for (int it = 0; it < maxIters && deltaNew > 0.0; ++it) {
            ++iters;
            twoPhaseMGApply(0, pcgD, pcgQ);
            const double dq = dot(pcgD, pcgQ);
            if (!(dq > 0.0) || !std::isfinite(dq)) break;
            const double alpha = deltaNew / dq;
            for (int id = 0; id < cellCount; ++id) {
                pcgX[(std::size_t)id] += alpha * pcgD[(std::size_t)id];
                pcgR[(std::size_t)id] -= alpha * pcgQ[(std::size_t)id];
            }
            const double rInf = maxAbs(pcgR);
            if (!std::isfinite(rInf) || rInf <= (double)tolRhs || rInf <= (double)relTol * rInf0) break;
            precondition(pcgR, pcgZ);
            const double deltaOld = deltaNew;
            deltaNew = dot(pcgR, pcgZ);
            if (!(deltaNew > 0.0)) {
                // r.z <= 0: the V-cycle is not positive on this residual
                // (extreme rows at a film rupture).  Restart from the plain
                // residual, always a descent direction, a few times before
                // giving up with the current iterate.
                if (++restarts > 4) break;
                for (int id = 0; id < cellCount; ++id) pcgZ[(std::size_t)id] = pcgR[(std::size_t)id];
                deltaNew = dot(pcgR, pcgR);
                if (!(deltaNew > 0.0)) break;
                for (int id = 0; id < cellCount; ++id) pcgD[(std::size_t)id] = pcgZ[(std::size_t)id];
                continue;
            }
            const double beta = deltaNew / deltaOld;
            for (int id = 0; id < cellCount; ++id) pcgD[(std::size_t)id] = pcgZ[(std::size_t)id] + beta * pcgD[(std::size_t)id];
        }
    }
    subtractMean(pcgX);
    for (int id = 0; id < cellCount; ++id) p[(std::size_t)id] = L0.active[(std::size_t)id] ? (float)pcgX[(std::size_t)id] : 0.0f;
    return iters;
}

// Combined liquid/air pressure projection (paper 3.2).
inline void MACWater3D::projectTwoPhase() {
    using clock = std::chrono::high_resolution_clock;
    const int cellCount = nx * ny * nz;
    if (cellCount <= 0) { lastPressureSolveMs = 0.0f; lastPressureIterations = 0; return; }

    const float safeDt = std::max(1.0e-8f, dt);
    const float invDx = 1.0f / dx;
    const float invDt = 1.0f / safeDt;
    const bool partial = partialFacesPresent;
    const float rhoL = std::max(1.0e-6f, params.liquidDensity);
    const float rhoA = std::max(1.0e-6f, params.airDensity);
    const float sigma = std::max(0.0f, params.surfaceTension) / rhoL;   // kinematic
    const bool tension = sigma > 0.0f;

    auto faceWU = [&](int i, int j, int k) -> float { return partial ? water3d_internal::faceOpenCoeff(uFaceOpen[(std::size_t)idxU(i, j, k)]) : 1.0f; };
    auto faceWV = [&](int i, int j, int k) -> float { return partial ? water3d_internal::faceOpenCoeff(vFaceOpen[(std::size_t)idxV(i, j, k)]) : 1.0f; };
    auto faceWW = [&](int i, int j, int k) -> float { return partial ? water3d_internal::faceOpenCoeff(wFaceOpen[(std::size_t)idxW(i, j, k)]) : 1.0f; };

    auto solidAt = [&](int i, int j, int k) -> bool {
        if (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz) return true;
        return solid[(std::size_t)idxCell(i, j, k)] != 0;
    };
    // Combined flux through a face: liquid velocity over the liquid fraction,
    // air velocity over the rest (eq. 13).
    auto fluxU = [&](int i, int j, int k) -> float {
        const int id = idxU(i, j, k);
        const float f = faceFracU[(std::size_t)id];
        return (f * u[(std::size_t)id] + (1.0f - f) * uA[(std::size_t)id]) * faceWU(i, j, k);
    };
    auto fluxV = [&](int i, int j, int k) -> float {
        const int id = idxV(i, j, k);
        const float f = faceFracV[(std::size_t)id];
        return (f * v[(std::size_t)id] + (1.0f - f) * vA[(std::size_t)id]) * faceWV(i, j, k);
    };
    auto fluxW = [&](int i, int j, int k) -> float {
        const int id = idxW(i, j, k);
        const float f = faceFracW[(std::size_t)id];
        return (f * w[(std::size_t)id] + (1.0f - f) * wA[(std::size_t)id]) * faceWW(i, j, k);
    };
    auto cellDivergence = [&](int i, int j, int k) -> float {
        float uL = solidAt(i - 1, j, k) ? 0.0f : fluxU(i, j, k);
        float uR = solidAt(i + 1, j, k) ? 0.0f : fluxU(i + 1, j, k);
        float vB = solidAt(i, j - 1, k) ? 0.0f : fluxV(i, j, k);
        float vT = (j + 1 >= ny) ? ((params.openTop) ? fluxV(i, j + 1, k) : 0.0f)
                                 : (solidAt(i, j + 1, k) ? 0.0f : fluxV(i, j + 1, k));
        float wBk = solidAt(i, j, k - 1) ? 0.0f : fluxW(i, j, k);
        float wFr = solidAt(i, j, k + 1) ? 0.0f : fluxW(i, j, k + 1);
        return (uR - uL + vT - vB + wFr - wBk) * invDx;
    };

    preProjectionMaxDivergence = 0.0f;
    for (int k = 0; k < nz; ++k) for (int j = 0; j < ny; ++j) for (int i = 0; i < nx; ++i) {
        if (solid[(std::size_t)idxCell(i, j, k)]) continue;
        preProjectionMaxDivergence = std::max(preProjectionMaxDivergence, std::fabs(cellDivergence(i, j, k)));
    }

    // Density projection of the liquid (liquid cells only) and the global
    // volume controller (paper 3.5): all-liquid cells share the correction,
    // all-air cells take the opposite so a sealed box stays consistent.
    buildDensityTarget();
    // Emitter inflow (Water3D/water3d_emitter.h): the volume the opening's
    // faces bring into the cells in front of them, liquid or air.
    const bool emitterSources = !emitterBC.sourceCell.empty();
    if (emitterSources) addEmitterSources(densityTarget);
    // Closed air pockets (Params::twoPhasePocketVolume, water3d_pockets.h),
    // labelled on the level set this projection uses: the air cells of a
    // held pocket take its source instead of the free air's, and nAir below
    // counts the free all-air cells only (all of them when no pocket is held).
    const bool pocketsOn = params.twoPhasePocketVolume;
    lastStats.airPocketMs = 0.0f;
    if (pocketsOn) {
        const auto pocketStart = clock::now();
        labelAirPocketsCpu();
        lastStats.airPocketMs = std::chrono::duration<float, std::milli>(clock::now() - pocketStart).count();
    } else if (!airPockets.empty() || !airPocketCell.empty()) {
        resetAirPockets();
    }
    const bool pocketCodes = pocketsOn && (int)airPocketCell.size() == cellCount;
    auto pocketCode = [&](int id) -> int { return pocketCodes ? airPocketCell[(std::size_t)id] : -1; };
    std::vector<uint8_t>& cellClass = phiState;   // 0 mixed, 1 all-liquid, 2 all-air
    if ((int)cellClass.size() != cellCount) cellClass.assign((std::size_t)cellCount, (uint8_t)0);
    int nLiq = 0, nAir = 0;
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                const int id = idxCell(i, j, k);
                cellClass[(std::size_t)id] = 0;
                if (solid[(std::size_t)id]) continue;
                const bool liq = liquid[(std::size_t)id] != 0;
                bool uniform = true;
                auto check = [&](int ii, int jj, int kk) {
                    if (ii < 0 || jj < 0 || kk < 0 || ii >= nx || jj >= ny || kk >= nz) return;
                    const int nid = idxCell(ii, jj, kk);
                    if (solid[(std::size_t)nid]) return;
                    if ((liquid[(std::size_t)nid] != 0) != liq) uniform = false;
                };
                check(i - 1, j, k); check(i + 1, j, k);
                check(i, j - 1, k); check(i, j + 1, k);
                check(i, j, k - 1); check(i, j, k + 1);
                if (!uniform) continue;
                cellClass[(std::size_t)id] = liq ? (uint8_t)1 : (uint8_t)2;
                if (liq) ++nLiq; else if (pocketCode(id) < 0) ++nAir;
            }
        }
    }
    liquidVolumeLast = liquidVolumeFromPhi(&liquidMomentYLast);
    const int ppc = std::max(1, params.particlesPerCell);
    // Volume reference (paper 3.5): the level-set volume of the first
    // controlled step, moved with the liquid injected or removed since
    // (desiredMass counts the injected liquid particles).  The level set
    // sits a fraction of a cell outside the particles, so the particle count
    // itself is not the reference: that offset would be "corrected" away.
    if (desiredMass >= 0.0f && volumeReferenceMass < 0.0f) {
        volumeReference = liquidVolumeLast;
        volumeReferenceMass = desiredMass;
    }
    liquidVolumeTargetLast = (volumeReferenceMass >= 0.0f)
        ? volumeReference + ((desiredMass - volumeReferenceMass) / (float)ppc) * dx * dx * dx
        : liquidVolumeLast;
    float liquidSrc = 0.0f, airSrc = 0.0f;   // 1/s per all-liquid / all-air cell
    float airSrcDensity = 0.0f;              // the part of airSrc that balances the density projection
    if (params.twoPhaseVolumeControl && nLiq > 0 && volumeReferenceMass >= 0.0f) {
        // Gain and clamp per the reference time (Params::twoPhaseVolumeRefDt),
        // so a CFL-shrunk step does not demand the whole correction at once.
        const float invDtRef = 1.0f / std::max(safeDt, effectiveVolumeRefDt());
        const float dV = (std::max(0.0f, params.twoPhaseVolumeGain) * invDtRef) * (liquidVolumeTargetLast - liquidVolumeLast);
        float src = dV / ((float)nLiq * dx * dx * dx);
        const float srcMax = 0.1f * invDtRef;   // at most 10 % of a cell per reference step
        src = water3d_internal::clampf(src, -srcMax, srcMax);
        liquidSrc = src;
        if (nAir > 0) airSrc = -src * (float)nLiq / (float)nAir;
    }
    const float airSrcVolume = airSrc;
    if (!params.openTop && nAir > 0) {
        double sum = 0.0;
        // With emitters the inflow of every cell counts (an air nozzle's front
        // cell need not be liquid): the free air balances it, i.e. the box
        // vents the displaced air.
        for (int id = 0; id < cellCount; ++id) {
            if ((liquid[(std::size_t)id] || emitterSources) && !solid[(std::size_t)id]) sum += (double)densityTarget[(std::size_t)id];
        }
        airSrcDensity = -(float)(sum / (double)nAir);
        airSrc += airSrcDensity;
    }
    // A sealed box balances the held pockets' sources in the free air
    // (water3d_pockets::balanceSealedBox).
    float airSrcPocket = 0.0f;
    if (pocketCodes && !params.openTop) airSrcPocket = water3d_pockets::balanceSealedBox(airPockets, nAir);
    airSrc += airSrcPocket;

    // Solver inputs on the full grid.
    pressureRegion.ensureSize((std::size_t)cellCount);
    pressureRegion.i0 = 0; pressureRegion.i1 = nx; pressureRegion.j0 = 0; pressureRegion.j1 = ny; pressureRegion.k0 = 0; pressureRegion.k1 = nz;
    const std::size_t uCount = u.size(), vCount = v.size(), wCount = w.size();
    if (faceWeightU.size() != uCount) faceWeightU.assign(uCount, 0.0f);
    if (faceWeightV.size() != vCount) faceWeightV.assign(vCount, 0.0f);
    if (faceWeightW.size() != wCount) faceWeightW.assign(wCount, 0.0f);
    auto rhoHatOf = [&](float theta) -> float { return rhoL * theta + rhoA * (1.0f - theta); };
    // Coefficients of a face in units of 1 / rho_L (water3d_twophase::
    // faceCoefficients): the liquid and the air field's own and the solver
    // weight, which is their area-weighted sum (Params::twoPhasePhaseCoefficients).
    const bool phaseCoef = params.twoPhasePhaseCoefficients;
    auto solverWeight = [&](float theta, float frac) -> float {
        float cL, cA;
        water3d_twophase::faceCoefficients(theta, rhoL, rhoA, phaseCoef, cL, cA);
        return frac * cL + (1.0f - frac) * cA;
    };
    for (int k = 0; k < nz; ++k) for (int j = 0; j < ny; ++j) for (int i = 0; i <= nx; ++i) {
        const int id = idxU(i, j, k);
        float wgt = 0.0f;
        if (!solidAt(i - 1, j, k) && !solidAt(i, j, k)) wgt = faceWU(i, j, k) * solverWeight(faceThetaU[(std::size_t)id], faceFracU[(std::size_t)id]);
        faceWeightU[(std::size_t)id] = wgt;
    }
    for (int k = 0; k < nz; ++k) for (int j = 0; j <= ny; ++j) for (int i = 0; i < nx; ++i) {
        const int id = idxV(i, j, k);
        float wgt = 0.0f;
        const bool topOpen = (j == ny) && params.openTop && !solidAt(i, j - 1, k);
        if (topOpen || (!solidAt(i, j - 1, k) && !solidAt(i, j, k))) wgt = faceWV(i, j, k) * solverWeight(faceThetaV[(std::size_t)id], faceFracV[(std::size_t)id]);
        faceWeightV[(std::size_t)id] = wgt;
    }
    for (int k = 0; k <= nz; ++k) for (int j = 0; j < ny; ++j) for (int i = 0; i < nx; ++i) {
        const int id = idxW(i, j, k);
        float wgt = 0.0f;
        if (!solidAt(i, j, k - 1) && !solidAt(i, j, k)) wgt = faceWW(i, j, k) * solverWeight(faceThetaW[(std::size_t)id], faceFracW[(std::size_t)id]);
        faceWeightW[(std::size_t)id] = wgt;
    }

    // Curvature at an interface face: the two cell curvatures weighted by the
    // distance of the interface to each centre.
    auto faceKappa = [&](int ida, int idb) -> float {
        const float pa = std::fabs(phiProj[(std::size_t)ida]), pb = std::fabs(phiProj[(std::size_t)idb]);
        return (pb * kappa[(std::size_t)ida] + pa * kappa[(std::size_t)idb]) / std::max(1.0e-12f, pa + pb);
    };
    auto interfaceFace = [&](float theta) -> bool { return theta > 0.0f && theta < 1.0f; };

    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                const int id = idxCell(i, j, k);
                const bool isSolid = solid[(std::size_t)id] != 0;
                pressureRegion.solid[(std::size_t)id] = isSolid ? (uint8_t)1 : (uint8_t)0;
                pressureRegion.fluid[(std::size_t)id] = isSolid ? (uint8_t)0 : (uint8_t)1;
                if (isSolid) { pressureRegion.rhs[(std::size_t)id] = 0.0f; pressureRegion.pressure[(std::size_t)id] = 0.0f; continue; }
                float warm = pressure[(std::size_t)id];
                if (!std::isfinite(warm)) warm = 0.0f;
                pressureRegion.pressure[(std::size_t)id] = warm;
                float target = densityTarget[(std::size_t)id];
                const int code = pocketCode(id);
                if (code >= 0) target += airPockets[(std::size_t)code].source;
                else if (cellClass[(std::size_t)id] == 1) target += liquidSrc;
                else if (cellClass[(std::size_t)id] == 2) target += airSrc;
                float rhs = (target - cellDivergence(i, j, k)) * invDt;
                if (tension) {
                    // Pressure jump sigma kappa across the interface faces of this
                    // cell (ghost fluid, eq. 21): + on the liquid side, - on the air.
                    const float sc = liquid[(std::size_t)id] ? 1.0f : -1.0f;
                    auto jump = [&](int ni, int nj, int nk, float theta, float wgt) {
                        if (!interfaceFace(theta) || wgt <= 0.0f) return;
                        if (solidAt(ni, nj, nk)) return;
                        rhs += sc * wgt * sigma * faceKappa(id, idxCell(ni, nj, nk)) * invDx * invDx;
                    };
                    jump(i - 1, j, k, faceThetaU[(std::size_t)idxU(i, j, k)], faceWeightU[(std::size_t)idxU(i, j, k)]);
                    jump(i + 1, j, k, faceThetaU[(std::size_t)idxU(i + 1, j, k)], faceWeightU[(std::size_t)idxU(i + 1, j, k)]);
                    jump(i, j - 1, k, faceThetaV[(std::size_t)idxV(i, j, k)], faceWeightV[(std::size_t)idxV(i, j, k)]);
                    if (j + 1 < ny) jump(i, j + 1, k, faceThetaV[(std::size_t)idxV(i, j + 1, k)], faceWeightV[(std::size_t)idxV(i, j + 1, k)]);
                    jump(i, j, k - 1, faceThetaW[(std::size_t)idxW(i, j, k)], faceWeightW[(std::size_t)idxW(i, j, k)]);
                    jump(i, j, k + 1, faceThetaW[(std::size_t)idxW(i, j, k + 1)], faceWeightW[(std::size_t)idxW(i, j, k + 1)]);
                }
                pressureRegion.rhs[(std::size_t)id] = rhs;
            }
        }
    }

    const auto solveStart = clock::now();
    const bool hasDirichlet = params.openTop;
    {
        const float tolRhs = effectivePressureTol() / safeDt;   // scaled with the box (Params::referenceBoxSize)
        const int maxIters = std::max(1, params.twoPhasePCGIters);
        if (params.twoPhaseUseMultigrid) {
            lastPressureIterations = solveTwoPhasePressureMG(pressureRegion.pressure, pressureRegion.rhs,
                                                             maxIters, tolRhs, 1.0e-6f, /*removeMean=*/!hasDirichlet);
        } else {
            lastPressureIterations = solveTwoPhasePressureDouble(pressureRegion.pressure, pressureRegion.rhs,
                                                                 maxIters, tolRhs, 1.0e-6f, /*removeMean=*/!hasDirichlet);
        }
    }
    const auto solveEnd = clock::now();
    lastPressureSolveMs = std::chrono::duration<float, std::milli>(solveEnd - solveStart).count();
    for (int id = 0; id < cellCount; ++id) {
        pressure[(std::size_t)id] = pressureRegion.fluid[(std::size_t)id] ? pressureRegion.pressure[(std::size_t)id] : 0.0f;
    }
    if (energyAuditEnabled) {
        // Pressure work of the divergence sources (EnergyAudit): a cell that
        // gains volume at the rate s against the pressure p receives p s dx^3
        // per second.  The sources of each device sum to zero over a sealed
        // box, so the gauge of p drops out.
        double workVolume = 0.0, workDensity = 0.0, workPocket = 0.0;
        for (int id = 0; id < cellCount; ++id) {
            if (solid[(std::size_t)id]) continue;
            const double p = (double)pressure[(std::size_t)id];
            const uint8_t cls = cellClass[(std::size_t)id];
            const int code = pocketCode(id);
            if (code >= 0) workPocket += p * (double)airPockets[(std::size_t)code].source;
            else if (cls == 1) workVolume += p * (double)liquidSrc;
            else if (cls == 2) {
                workVolume += p * (double)airSrcVolume;
                workDensity += p * (double)airSrcDensity;
                workPocket += p * (double)airSrcPocket;
            }
            workDensity += p * (double)densityTarget[(std::size_t)id];
        }
        const double scale = (double)rhoL * (double)dx * (double)dx * (double)dx * (double)dt;
        if (emitterSources) {
            const double workEmitter = emitterSourceWork(pressure);
            workDensity -= workEmitter;
            energyAudit.sourceEmitter += workEmitter * scale;
        }
        energyAudit.sourceVolume += workVolume * scale;
        energyAudit.sourceDensity += workDensity * scale;
        energyAudit.sourcePocket += workPocket * scale;
    }
    int nonSolid = 0;
    for (int id = 0; id < cellCount; ++id) if (!solid[(std::size_t)id]) ++nonSolid;
    pressureActiveCellCount = nonSolid;
    pressureComponentCount = (nonSolid > 0) ? 1 : 0;
    pressureOpenFaceCount = 0; pressureBlockedFaceCount = 0; pressureWeightedFaceCount = 0;
    pressureNeighborLinkCount = 0; pressureDirichletFaceCount = 0;

    // Velocity update (eq. 22): both fields take the same pressure gradient
    // scaled by rho_L / rho_hat; the liquid field only where the face has
    // liquid, the air field only where it has air.  Interface faces carry the
    // sigma kappa jump.
    const float scale = dt * invDx;
    for (int k = 0; k < nz; ++k) for (int j = 0; j < ny; ++j) for (int i = 0; i <= nx; ++i) {
        const int id = idxU(i, j, k);
        const float wgt = faceWeightU[(std::size_t)id];
        const float geo = faceWU(i, j, k);
        if (wgt <= 0.0f || geo <= 0.0f) { u[(std::size_t)id] = 0.0f; uA[(std::size_t)id] = 0.0f; continue; }
        const int ida = idxCell(i - 1, j, k), idb = idxCell(i, j, k);
        float grad = pressure[(std::size_t)idb] - pressure[(std::size_t)ida];
        const float theta = faceThetaU[(std::size_t)id];
        if (tension && interfaceFace(theta)) {
            const float dir = (phiProj[(std::size_t)idb] >= 0.0f) ? 1.0f : -1.0f;   // air ahead: +1
            grad += dir * sigma * faceKappa(ida, idb);
        }
        const float f = faceFracU[(std::size_t)id];
        float cL, cA;
        water3d_twophase::faceCoefficients(theta, rhoL, rhoA, phaseCoef, cL, cA);
        if (f > 0.0f) u[(std::size_t)id] -= scale * cL * grad;
        if (f < 1.0f) uA[(std::size_t)id] -= scale * cA * grad;
    }
    for (int k = 0; k < nz; ++k) for (int j = 0; j <= ny; ++j) for (int i = 0; i < nx; ++i) {
        const int id = idxV(i, j, k);
        const float wgt = faceWeightV[(std::size_t)id];
        const float geo = faceWV(i, j, k);
        if (wgt <= 0.0f || geo <= 0.0f) { v[(std::size_t)id] = 0.0f; vA[(std::size_t)id] = 0.0f; continue; }
        const int ida = idxCell(i, j - 1, k);
        const bool topOpen = (j == ny);
        const int idb = topOpen ? -1 : idxCell(i, j, k);
        const float pb = topOpen ? 0.0f : pressure[(std::size_t)idb];
        float grad = pb - pressure[(std::size_t)ida];
        const float theta = faceThetaV[(std::size_t)id];
        if (tension && !topOpen && interfaceFace(theta)) {
            const float dir = (phiProj[(std::size_t)idb] >= 0.0f) ? 1.0f : -1.0f;
            grad += dir * sigma * faceKappa(ida, idb);
        }
        const float f = faceFracV[(std::size_t)id];
        float cL, cA;
        water3d_twophase::faceCoefficients(theta, rhoL, rhoA, phaseCoef, cL, cA);
        if (f > 0.0f) v[(std::size_t)id] -= scale * cL * grad;
        if (f < 1.0f) vA[(std::size_t)id] -= scale * cA * grad;
    }
    for (int k = 0; k <= nz; ++k) for (int j = 0; j < ny; ++j) for (int i = 0; i < nx; ++i) {
        const int id = idxW(i, j, k);
        const float wgt = faceWeightW[(std::size_t)id];
        const float geo = faceWW(i, j, k);
        if (wgt <= 0.0f || geo <= 0.0f) { w[(std::size_t)id] = 0.0f; wA[(std::size_t)id] = 0.0f; continue; }
        const int ida = idxCell(i, j, k - 1), idb = idxCell(i, j, k);
        float grad = pressure[(std::size_t)idb] - pressure[(std::size_t)ida];
        const float theta = faceThetaW[(std::size_t)id];
        if (tension && interfaceFace(theta)) {
            const float dir = (phiProj[(std::size_t)idb] >= 0.0f) ? 1.0f : -1.0f;
            grad += dir * sigma * faceKappa(ida, idb);
        }
        const float f = faceFracW[(std::size_t)id];
        float cL, cA;
        water3d_twophase::faceCoefficients(theta, rhoL, rhoA, phaseCoef, cL, cA);
        if (f > 0.0f) w[(std::size_t)id] -= scale * cL * grad;
        if (f < 1.0f) wA[(std::size_t)id] -= scale * cA * grad;
    }
    applyBoundaryTo(u, v, w);
    applyBoundaryTo(uA, vA, wA);

    // Air speed cap (Params::twoPhaseAirMaxSpeed), component-wise on the air
    // field; the air particles are clamped in gridToParticles.  The clamp
    // leaves a divergence in the capped cells that the next projection
    // removes; the post-projection divergence below includes it.
    if (params.twoPhaseAirMaxSpeed > 0.0f) {
        const float cap = params.twoPhaseAirMaxSpeed;
        for (float& a : uA) a = std::clamp(a, -cap, cap);
        for (float& a : vA) a = std::clamp(a, -cap, cap);
        for (float& a : wA) a = std::clamp(a, -cap, cap);
    }

    // W3D_DEBUG_COLUMN=i,k prints one vertical column after the solve.
    if (const char* col = std::getenv("W3D_DEBUG_COLUMN")) {
        int ci = 0, ck = 0;
        if (std::sscanf(col, "%d,%d", &ci, &ck) == 2 && ci >= 0 && ci < nx && ck >= 0 && ck < nz) {
            std::fprintf(stderr, "[w3d column %d,%d] step %d: j phi liquid class p | face j: frac theta w' v vA\n", ci, ck, stepCounter);
            for (int j = 0; j < ny; ++j) {
                const int id = idxCell(ci, j, ck);
                const int fid = idxV(ci, j, ck);
                std::fprintf(stderr, "  %2d %+9.5f %d %d %+10.6f | %2d: %6.4f %6.4f %9.4f %+10.6f %+10.6f\n",
                             j, phiProj[(std::size_t)id], (int)liquid[(std::size_t)id], (int)cellClass[(std::size_t)id],
                             pressure[(std::size_t)id], j, faceFracV[(std::size_t)fid], faceThetaV[(std::size_t)fid],
                             faceWeightV[(std::size_t)fid], v[(std::size_t)fid], vA[(std::size_t)fid]);
            }
        }
    }

    postProjectionMaxDivergence = 0.0f;
    for (int k = 0; k < nz; ++k) for (int j = 0; j < ny; ++j) for (int i = 0; i < nx; ++i) {
        const int id = idxCell(i, j, k);
        if (solid[(std::size_t)id]) continue;
        float target = densityTarget[(std::size_t)id];
        const int code = pocketCode(id);
        if (code >= 0) target += airPockets[(std::size_t)code].source;
        else if (cellClass[(std::size_t)id] == 1) target += liquidSrc;
        else if (cellClass[(std::size_t)id] == 2) target += airSrc;
        postProjectionMaxDivergence = std::max(postProjectionMaxDivergence, std::fabs(cellDivergence(i, j, k) - target));
    }
    lastPressureResidual = postProjectionMaxDivergence;
}

// Initial air fill: every non-solid cell without a liquid particle gets
// particlesPerCell air particles at rest.
inline void MACWater3D::seedAirPhase() {
    const int cellCount = nx * ny * nz;
    if (cellCount <= 0 || params.particlesPerCell <= 0) return;
    buildReseedCounts();
    const int ppc = std::max(1, params.particlesPerCell);
    const int n1 = (int)std::ceil(std::cbrt((float)ppc));
    std::vector<Particle> fresh;
    bool truncated = false;
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                const int id = idxCell(i, j, k);
                if (solid[(std::size_t)id] || reseedCounts[(std::size_t)id] > 0) continue;
                if ((int)reseedCountsAir.size() == cellCount && reseedCountsAir[(std::size_t)id] > 0) continue;
                if (cutCellNextToLiquid(i, j, k)) continue;   // SDF solids: liquid by extrapolation
                if (params.maxParticles > 0 && (int)(particles.size() + fresh.size()) >= params.maxParticles) { truncated = true; break; }
                int made = 0;
                for (int c = 0; c < n1 && made < ppc; ++c)
                    for (int b = 0; b < n1 && made < ppc; ++b)
                        for (int a = 0; a < n1 && made < ppc; ++a) {
                            uint32_t seed = (uint32_t)(i + 73856093U * j + 19349663U * k + 83492791U * (made + 1));
                            Particle p;
                            p.x = (i + (a + 0.5f + 0.3f * (water3d_internal::rand01(seed) - 0.5f)) / n1) * dx;
                            p.y = (j + (b + 0.5f + 0.3f * (water3d_internal::rand01(seed) - 0.5f)) / n1) * dx;
                            p.z = (k + (c + 0.5f + 0.3f * (water3d_internal::rand01(seed) - 0.5f)) / n1) * dx;
                            p.phase = kPhaseAir;
                            ++made;
                            // SDF solids: not inside the solid (as the CUDA seed's dead slots)
                            if (!solidPhiNode.empty() && solidPhiAt(p.x, p.y, p.z, nullptr, nullptr, nullptr) < 0.01f * dx) continue;
                            fresh.push_back(p);
                        }
            }
        }
    }
    particles.insert(particles.end(), fresh.begin(), fresh.end());
    if (truncated) {
        long long nonSolid = 0;
        for (int id = 0; id < cellCount; ++id) if (!solid[(std::size_t)id]) ++nonSolid;
        std::fprintf(stderr,
                     "[water3d] seedAirPhase: Params::maxParticles=%d reached at %zu particles; the air fill is "
                     "incomplete (a full box needs about %lld). Raise maxParticles before enabling twoPhase.\n",
                     params.maxParticles, particles.size(), nonSolid * (long long)ppc);
    }
    enforceParticleBounds();
}

inline void MACWater3D::removeAirParticles() {
    std::size_t write = 0;
    for (std::size_t r = 0; r < particles.size(); ++r) {
        if (particles[r].phase == kPhaseAir) continue;
        particles[write++] = particles[r];
    }
    particles.resize(write);
}

// Two-phase air injection (MACWater3D::addAirSourceSphere): the liquid
// particles inside the sphere are dropped (the injected mass follows) and
// every non-solid cell whose centre lies in the sphere is topped up to
// particlesPerCell air particles moving with `velocity`, on the jittered
// lattice of seedAirPhase.  Inside the liquid this carves a bubble; a held
// brush or a call every step is a nozzle.
inline void MACWater3D::addAirSourceSphereCpu(const Vec3& center, float radius, const Vec3& velocity) {
    if (!params.twoPhase) return;
    rebuildBorderSolids();
    const float r = std::max(0.0f, radius);
    const int cellCount = nx * ny * nz;
    if (r <= 0.0f || cellCount <= 0 || params.particlesPerCell <= 0) return;
    const float r2 = r * r;

    // 1. Liquid inside the sphere leaves.
    std::size_t write = 0;
    for (std::size_t n = 0; n < particles.size(); ++n) {
        const Particle& q = particles[n];
        if (q.phase != kPhaseAir) {
            const float ex = q.x - center.x, ey = q.y - center.y, ez = q.z - center.z;
            if (ex * ex + ey * ey + ez * ez <= r2) continue;
        }
        particles[write++] = q;
    }
    const std::size_t removed = particles.size() - write;
    particles.resize(write);
    if (desiredMass >= 0.0f) desiredMass = std::max(0.0f, desiredMass - (float)removed);
    // The liquid volume replaced by air joins the target of the pocket the
    // sphere lies in at the next step (Params::twoPhasePocketVolume).
    if (params.twoPhasePocketVolume && removed > 0) {
        AirInjection a;
        a.cell = idxCell(water3d_internal::clampi((int)std::floor(center.x / dx), 0, nx - 1),
                         water3d_internal::clampi((int)std::floor(center.y / dx), 0, ny - 1),
                         water3d_internal::clampi((int)std::floor(center.z / dx), 0, nz - 1));
        a.volume = (double)removed / (double)std::max(1, params.particlesPerCell);
        airPocketInjections.push_back(a);
    }

    // 2. Air up to particlesPerCell in the sphere's cells.
    buildReseedCounts();
    const int ppc = std::max(1, params.particlesPerCell);
    const int n1 = (int)std::ceil(std::cbrt((float)ppc));
    const int minI = water3d_internal::clampi((int)std::floor((center.x - r) / dx), 0, nx - 1);
    const int maxI = water3d_internal::clampi((int)std::floor((center.x + r) / dx), 0, nx - 1);
    const int minJ = water3d_internal::clampi((int)std::floor((center.y - r) / dx), 0, ny - 1);
    const int maxJ = water3d_internal::clampi((int)std::floor((center.y + r) / dx), 0, ny - 1);
    const int minK = water3d_internal::clampi((int)std::floor((center.z - r) / dx), 0, nz - 1);
    const int maxK = water3d_internal::clampi((int)std::floor((center.z + r) / dx), 0, nz - 1);
    bool capped = false;
    for (int k = minK; k <= maxK && !capped; ++k) {
        for (int j = minJ; j <= maxJ && !capped; ++j) {
            for (int i = minI; i <= maxI && !capped; ++i) {
                const int id = idxCell(i, j, k);
                if (solid[(std::size_t)id]) continue;
                const float cx = (i + 0.5f) * dx, cy = (j + 0.5f) * dx, cz = (k + 0.5f) * dx;
                const float d2 = (cx - center.x) * (cx - center.x) + (cy - center.y) * (cy - center.y) + (cz - center.z) * (cz - center.z);
                if (d2 > r2) continue;
                const int have = ((int)reseedCountsAir.size() == cellCount) ? reseedCountsAir[(std::size_t)id] : 0;
                int made = 0;
                for (int c = 0; c < n1 && made < ppc && !capped; ++c)
                    for (int b = 0; b < n1 && made < ppc && !capped; ++b)
                        for (int a = 0; a < n1 && made < ppc && !capped; ++a) {
                            if (made < have) { ++made; continue; }   // lattice slots already taken
                            if (params.maxParticles > 0 && (int)particles.size() >= params.maxParticles) { capped = true; break; }
                            uint32_t seed = (uint32_t)(i + 73856093U * j + 19349663U * k + 83492791U * (made + 1) + stepCounter * 131U);
                            Particle p;
                            p.x = (i + (a + 0.5f + 0.3f * (water3d_internal::rand01(seed) - 0.5f)) / n1) * dx;
                            p.y = (j + (b + 0.5f + 0.3f * (water3d_internal::rand01(seed) - 0.5f)) / n1) * dx;
                            p.z = (k + (c + 0.5f + 0.3f * (water3d_internal::rand01(seed) - 0.5f)) / n1) * dx;
                            p.u = velocity.x; p.v = velocity.y; p.w = velocity.z;
                            p.phase = kPhaseAir;
                            particles.push_back(p);
                            ++made;
                        }
            }
        }
    }

    enforceParticleBounds();
    removeParticlesInSolids();
    buildLiquidMask();
    rasterizeWaterField();
    clearCudaHostStateDirtyAll();
    updateStats(0.0f);
}

// After liquid was injected: air particles in cells that now hold liquid
// particles are dropped (they would otherwise be escaped air inside the new
// liquid and carve bubbles into it).
inline void MACWater3D::removeAirInLiquidCells() {
    if (!params.twoPhase) return;
    buildReseedCounts();
    std::size_t write = 0;
    for (std::size_t r = 0; r < particles.size(); ++r) {
        const Particle& p = particles[r];
        if (p.phase == kPhaseAir) {
            const int i = water3d_internal::clampi((int)std::floor(p.x / dx), 0, nx - 1);
            const int j = water3d_internal::clampi((int)std::floor(p.y / dx), 0, ny - 1);
            const int k = water3d_internal::clampi((int)std::floor(p.z / dx), 0, nz - 1);
            if (reseedCounts[(std::size_t)idxCell(i, j, k)] > 0) continue;
            if (cutCellNextToLiquid(i, j, k)) continue;   // SDF solids: liquid by extrapolation
        }
        particles[write++] = p;
    }
    particles.resize(write);
}

// Air reseeding and refilling of cells left empty (paper 3.1.1): air cells
// above twice the target are thinned; cells with no liquid particle and too
// few air particles are refilled, every new particle taking its phase from
// the sign of phi at its position, and nothing is placed inside the +-r_s
// band around the interface.  Needs the counts of buildReseedCounts().
inline void MACWater3D::reseedAirParticles() {
    const int cellCount = nx * ny * nz;
    if (cellCount <= 0 || params.particlesPerCell <= 0 || phi.empty()) return;
    const int target = std::max(1, params.particlesPerCell);
    const int lowBand = water3d_internal::reseedLowBand(target);
    const int highBand = 2 * target;
    const float rs = std::max(0.05f, params.twoPhaseParticleRadius) * dx;
    const float refillClearance = std::max(0.0f, params.twoPhaseRefillClearance) * dx;
    if ((int)reseedCountsAir.size() != cellCount) return;

    // Thinning of crowded air cells.
    {
        std::vector<int>& excess = relaxBucketCounts;   // scratch
        if ((int)excess.size() != cellCount) excess.assign((std::size_t)cellCount, 0);
        bool any = false;
        for (int id = 0; id < cellCount; ++id) {
            const int e = reseedCountsAir[(std::size_t)id] - highBand;
            excess[(std::size_t)id] = e > 0 ? e : 0;
            if (e > 0) any = true;
        }
        if (any) {
            std::size_t write = 0;
            int deleted = 0;
            for (std::size_t r = 0; r < particles.size(); ++r) {
                const Particle& p = particles[r];
                if (p.phase == kPhaseAir) {
                    const int i = water3d_internal::clampi((int)std::floor(p.x / dx), 0, nx - 1);
                    const int j = water3d_internal::clampi((int)std::floor(p.y / dx), 0, ny - 1);
                    const int k = water3d_internal::clampi((int)std::floor(p.z / dx), 0, nz - 1);
                    int& e = excess[(std::size_t)idxCell(i, j, k)];
                    if (e > 0) { --e; ++deleted; continue; }
                }
                particles[write++] = p;
            }
            particles.resize(write);
            thinnedLastStep += deleted;
        }
    }

    // Refill.
    if ((int)relaxMask.size() != cellCount) relaxMask.assign((std::size_t)cellCount, (uint8_t)0);
    std::vector<Particle> fresh;
    int spawnedAir = 0, spawnedLiquid = 0;
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                const int id = idxCell(i, j, k);
                if (solid[(std::size_t)id]) continue;
                if (reseedCounts[(std::size_t)id] > 0) continue;        // liquid cells: liquid policy
                if (cutCellNextToLiquid(i, j, k)) continue;             // SDF solids: liquid by extrapolation
                const int haveAir = reseedCountsAir[(std::size_t)id];
                if (haveAir >= lowBand) continue;
                if (params.maxParticles > 0 && (int)(particles.size() + fresh.size()) >= params.maxParticles) break;
                int need = target - haveAir;
                for (int n = 0; n < need; ++n) {
                    uint32_t seed = (uint32_t)(i + 92821U * j + 68917U * k + 131U * (n + 1) + 17U * stepCounter + 7U);
                    bool placed = false;
                    for (int attempt = 0; attempt < 2 && !placed; ++attempt) {
                        Particle p;
                        p.x = (i + 0.1f + 0.8f * water3d_internal::rand01(seed)) * dx;
                        p.y = (j + 0.1f + 0.8f * water3d_internal::rand01(seed)) * dx;
                        p.z = (k + 0.1f + 0.8f * water3d_internal::rand01(seed)) * dx;
                        // SDF solids: never inside the solid
                        if (!solidPhiNode.empty() && solidPhiAt(p.x, p.y, p.z, nullptr, nullptr, nullptr) < 0.01f * dx) continue;
                        const float ph = sampleCellCentered(phi, p.x, p.y, p.z);
                        if (std::fabs(ph) < rs) continue;   // inside the interface band
                        if (ph < 0.0f) {
                            // Liquid is conserved particle by particle unless the
                            // paper's rule is asked for (Params::twoPhaseRefillLiquid).
                            if (!params.twoPhaseRefillLiquid) continue;
                            p.phase = kPhaseLiquid;
                            velAt(p.x, p.y, p.z, u, v, w, p.u, p.v, p.w);
                            ++spawnedLiquid;
                        } else {
                            // New air keeps clear of the interface: seeded at the
                            // band's edge it would move the level set into the
                            // liquid (Params::twoPhaseRefillClearance).
                            if (ph < rs + refillClearance) continue;
                            p.phase = kPhaseAir;
                            velAt(p.x, p.y, p.z, uA, vA, wA, p.u, p.v, p.w);
                            ++spawnedAir;
                        }
                        fresh.push_back(p);
                        relaxMask[(std::size_t)id] = (uint8_t)1;
                        placed = true;
                    }
                }
            }
        }
    }
    if (!fresh.empty()) {
        particles.insert(particles.end(), fresh.begin(), fresh.end());
        relaxPending = true;
        reseededLastStep += (int)fresh.size();
    }
    airSpawnedLastStep = spawnedAir;
    liquidSpawnedFromPhiLastStep = spawnedLiquid;
}
