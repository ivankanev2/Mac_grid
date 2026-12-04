#pragma once

#include "water3d_common.h"
#include "../chunk_worker_pool.h"

#include <algorithm>
#include <cmath>

// -----------------------------------------------------------------------------
// Grid operations for the CPU 3D water path.
//
// Transfers use the quadratic B-spline kernel (27 faces per component) so the
// APIC inertia tensor is the exact constant D_p = dx^2/4 I.  Advection samples
// the grid with the cheaper trilinear kernel, which is standard for RK2
// position updates.  The CUDA backend mirrors every choice made here.
// -----------------------------------------------------------------------------

// Velocity sampling and the transfers do not weigh faces by their open
// fraction (plan row 5): the velocity is a field defined up to and into the
// solids (extrapolated, normal component removed); the fractions act in the
// pressure solve only.  Kept as a function so every sampler reads alike.
inline float water3dGridFaceOpenSample(const std::vector<float>& faceOpen, int idx) {
    (void)faceOpen;
    (void)idx;
    return 1.0f;
}

inline ChunkWorkerPool& water3dWorkerPool() { return sharedChunkWorkerPool(); }

namespace water3d_internal {

// Describes one MAC face lattice: the half-cell offsets of its nodes and the
// node counts along each axis.  index(i,j,k) matches MACWater3D::idxU/V/W.
struct FaceLattice {
    float ox = 0.0f;
    float oy = 0.0f;
    float oz = 0.0f;
    int sx = 0;
    int sy = 0;
    int sz = 0;

    inline int index(int i, int j, int k) const { return i + sx * (j + sy * k); }
};

inline FaceLattice latticeU(int nx, int ny, int nz) { return FaceLattice{0.0f, 0.5f, 0.5f, nx + 1, ny, nz}; }
inline FaceLattice latticeV(int nx, int ny, int nz) { return FaceLattice{0.5f, 0.0f, 0.5f, nx, ny + 1, nz}; }
inline FaceLattice latticeW(int nx, int ny, int nz) { return FaceLattice{0.5f, 0.5f, 0.0f, nx, ny, nz + 1}; }

// Quadratic B-spline stencil of a point on one face lattice.
struct QuadraticStencil {
    int base[3] = {0, 0, 0};
    float wx[3] = {0.0f, 0.0f, 0.0f};
    float wy[3] = {0.0f, 0.0f, 0.0f};
    float wz[3] = {0.0f, 0.0f, 0.0f};
};

inline QuadraticStencil quadraticStencil(const FaceLattice& L, float x, float y, float z, float dx) {
    QuadraticStencil s;
    quadraticBSpline1D(x / dx - L.ox, s.base[0], s.wx);
    quadraticBSpline1D(y / dx - L.oy, s.base[1], s.wy);
    quadraticBSpline1D(z / dx - L.oz, s.base[2], s.wz);
    return s;
}

// Sample a face field with the quadratic kernel.  Face-open weights are folded
// into the sampled values exactly as the trilinear samplers do.
inline float sampleFaceQuadratic(const std::vector<float>& field,
                                 const std::vector<float>& faceOpen,
                                 const FaceLattice& L,
                                 float x, float y, float z, float dx) {
    const QuadraticStencil s = quadraticStencil(L, x, y, z, dx);
    float value = 0.0f;
    for (int c = 0; c < 3; ++c) {
        const int kk = clampi(s.base[2] + c, 0, L.sz - 1);
        for (int b = 0; b < 3; ++b) {
            const int jj = clampi(s.base[1] + b, 0, L.sy - 1);
            const float wyz = s.wy[b] * s.wz[c];
            for (int a = 0; a < 3; ++a) {
                const int ii = clampi(s.base[0] + a, 0, L.sx - 1);
                const int id = L.index(ii, jj, kk);
                value += s.wx[a] * wyz * field[(std::size_t)id] * water3dGridFaceOpenSample(faceOpen, id);
            }
        }
    }
    return value;
}

}  // namespace water3d_internal

inline float MACWater3D::sampleCellCentered(
    const std::vector<float>& field, float x, float y, float z) const {
    if (field.empty() || nx <= 0 || ny <= 0 || nz <= 0) return 0.0f;

    const float fx = x / dx - 0.5f;
    const float fy = y / dx - 0.5f;
    const float fz = z / dx - 0.5f;

    int i0 = water3d_internal::clampi((int)std::floor(fx), 0, nx - 1);
    int j0 = water3d_internal::clampi((int)std::floor(fy), 0, ny - 1);
    int k0 = water3d_internal::clampi((int)std::floor(fz), 0, nz - 1);

    const int i1 = std::min(i0 + 1, nx - 1);
    const int j1 = std::min(j0 + 1, ny - 1);
    const int k1 = std::min(k0 + 1, nz - 1);

    const float tx = water3d_internal::clampf(fx - (float)i0, 0.0f, 1.0f);
    const float ty = water3d_internal::clampf(fy - (float)j0, 0.0f, 1.0f);
    const float tz = water3d_internal::clampf(fz - (float)k0, 0.0f, 1.0f);

    float value = 0.0f;
    for (int dk = 0; dk < 2; ++dk) {
        const int kk = (dk == 0) ? k0 : k1;
        const float wz = (dk == 0) ? (1.0f - tz) : tz;
        for (int dj = 0; dj < 2; ++dj) {
            const int jj = (dj == 0) ? j0 : j1;
            const float wy = (dj == 0) ? (1.0f - ty) : ty;
            for (int di = 0; di < 2; ++di) {
                const int ii = (di == 0) ? i0 : i1;
                const float wx = (di == 0) ? (1.0f - tx) : tx;
                value += wx * wy * wz * field[(std::size_t)idxCell(ii, jj, kk)];
            }
        }
    }
    return value;
}

namespace water3d_internal {

// Trilinear face sampling shared by sampleU/V/W (used for RK2 advection and
// debug fields).
inline float sampleFaceTrilinear(const std::vector<float>& field,
                                 const std::vector<float>& faceOpen,
                                 const FaceLattice& L,
                                 float x, float y, float z, float dx) {
    if (field.empty()) return 0.0f;

    const float fx = x / dx - L.ox;
    const float fy = y / dx - L.oy;
    const float fz = z / dx - L.oz;

    const int i0 = clampi((int)std::floor(fx), 0, L.sx - 1);
    const int j0 = clampi((int)std::floor(fy), 0, L.sy - 1);
    const int k0 = clampi((int)std::floor(fz), 0, L.sz - 1);
    const int i1 = std::min(i0 + 1, L.sx - 1);
    const int j1 = std::min(j0 + 1, L.sy - 1);
    const int k1 = std::min(k0 + 1, L.sz - 1);

    const float tx = clampf(fx - (float)i0, 0.0f, 1.0f);
    const float ty = clampf(fy - (float)j0, 0.0f, 1.0f);
    const float tz = clampf(fz - (float)k0, 0.0f, 1.0f);

    float value = 0.0f;
    for (int dk = 0; dk < 2; ++dk) {
        const int kk = (dk == 0) ? k0 : k1;
        const float wz = (dk == 0) ? (1.0f - tz) : tz;
        for (int dj = 0; dj < 2; ++dj) {
            const int jj = (dj == 0) ? j0 : j1;
            const float wy = (dj == 0) ? (1.0f - ty) : ty;
            for (int di = 0; di < 2; ++di) {
                const int ii = (di == 0) ? i0 : i1;
                const float wx = (di == 0) ? (1.0f - tx) : tx;
                const int id = L.index(ii, jj, kk);
                value += wx * wy * wz * field[(std::size_t)id] * water3dGridFaceOpenSample(faceOpen, id);
            }
        }
    }
    return value;
}

}  // namespace water3d_internal

inline float MACWater3D::sampleU(const std::vector<float>& field, float x, float y, float z) const {
    return water3d_internal::sampleFaceTrilinear(field, uFaceOpen, water3d_internal::latticeU(nx, ny, nz), x, y, z, dx);
}

inline float MACWater3D::sampleV(const std::vector<float>& field, float x, float y, float z) const {
    return water3d_internal::sampleFaceTrilinear(field, vFaceOpen, water3d_internal::latticeV(nx, ny, nz), x, y, z, dx);
}

inline float MACWater3D::sampleW(const std::vector<float>& field, float x, float y, float z) const {
    return water3d_internal::sampleFaceTrilinear(field, wFaceOpen, water3d_internal::latticeW(nx, ny, nz), x, y, z, dx);
}

inline void MACWater3D::velAt(
    float x, float y, float z,
    const std::vector<float>& fu,
    const std::vector<float>& fv,
    const std::vector<float>& fw,
    float& outU, float& outV, float& outW) const {
    outU = sampleU(fu, x, y, z);
    outV = sampleV(fv, x, y, z);
    outW = sampleW(fw, x, y, z);
}

inline void MACWater3D::particleToGrid() {
    using water3d_internal::FaceLattice;
    using water3d_internal::QuadraticStencil;

    const bool apic = params.useAPIC;
    const bool edgeTrue = params.transferEdgeTruePositions;   // 2026-12-01 (off: as before)

    // Scatter one velocity component of one particle onto its 27-face stencil.
    auto scatterFace = [&](const Particle& p,
                           const FaceLattice& L,
                           const std::vector<float>& faceOpen,
                           std::vector<float>& dst,
                           std::vector<float>& weight,
                           float base,
                           float c0, float c1, float c2) {
        const QuadraticStencil s = water3d_internal::quadraticStencil(L, p.x, p.y, p.z, dx);
        for (int c = 0; c < 3; ++c) {
            const int kk = water3d_internal::clampi(s.base[2] + c, 0, L.sz - 1);
            const float pzFace = ((float)kk + L.oz) * dx;
            if (edgeTrue && kk != s.base[2] + c) continue;   // Params::transferEdgeTruePositions: no node past the edge (as the card)
            for (int b = 0; b < 3; ++b) {
                const int jj = water3d_internal::clampi(s.base[1] + b, 0, L.sy - 1);
                const float pyFace = ((float)jj + L.oy) * dx;
                if (edgeTrue && jj != s.base[1] + b) continue;
                const float wyz = s.wy[b] * s.wz[c];
                for (int a = 0; a < 3; ++a) {
                    const int ii = water3d_internal::clampi(s.base[0] + a, 0, L.sx - 1);
                    const float pxFace = ((float)ii + L.ox) * dx;
                    if (edgeTrue && ii != s.base[0] + a) continue;
                    const int id = L.index(ii, jj, kk);
                    const float open = water3dGridFaceOpenSample(faceOpen, id);
                    if (open <= 0.0f) continue;

                    float value = base;
                    if (apic) {
                        value += c0 * (pxFace - p.x) + c1 * (pyFace - p.y) + c2 * (pzFace - p.z);
                    }
                    const float effW = s.wx[a] * wyz * open;
                    dst[(std::size_t)id] += effW * value;
                    weight[(std::size_t)id] += effW;
                }
            }
        }
    };

    // Two-phase: liquid particles go to u/v/w, air particles to uA/vA/wA.
    const bool twoPhaseFields = params.twoPhase && uA.size() == u.size();

    auto processComponent = [&](const FaceLattice& L,
                                const std::vector<float>& faceOpen,
                                std::vector<float>& dst,
                                std::vector<float>& weight,
                                int component,
                                uint8_t phase) {
        std::fill(dst.begin(), dst.end(), 0.0f);
        std::fill(weight.begin(), weight.end(), 0.0f);
        for (const Particle& p : particles) {
            if (twoPhaseFields && p.phase != phase) continue;
            switch (component) {
                case 0: scatterFace(p, L, faceOpen, dst, weight, p.u, p.c00, p.c01, p.c02); break;
                case 1: scatterFace(p, L, faceOpen, dst, weight, p.v, p.c10, p.c11, p.c12); break;
                default: scatterFace(p, L, faceOpen, dst, weight, p.w, p.c20, p.c21, p.c22); break;
            }
        }
        for (std::size_t i = 0; i < dst.size(); ++i) {
            dst[i] = (weight[i] > 1e-6f) ? (dst[i] / weight[i]) : 0.0f;
        }
    };

    const FaceLattice LU = water3d_internal::latticeU(nx, ny, nz);
    const FaceLattice LV = water3d_internal::latticeV(nx, ny, nz);
    const FaceLattice LW = water3d_internal::latticeW(nx, ny, nz);

    auto runTask = [&](int task) {
        const bool air = (task >= 3);
        const uint8_t phase = air ? kPhaseAir : kPhaseLiquid;
        switch (task % 3) {
            case 0: processComponent(LU, uFaceOpen, air ? uA : u, air ? uWeightA : uWeight, 0, phase); break;
            case 1: processComponent(LV, vFaceOpen, air ? vA : v, air ? vWeightA : vWeight, 1, phase); break;
            default: processComponent(LW, wFaceOpen, air ? wA : w, air ? wWeightA : wWeight, 2, phase); break;
        }
    };
    const int tasks = twoPhaseFields ? 6 : 3;

    const std::size_t totalFaces = u.size() + v.size() + w.size();
    const bool parallelComponents = (water3dWorkerPool().maxWorkers() > 1) &&
                                    (particles.size() >= 4096u) &&
                                    (totalFaces >= 65536u);

    if (parallelComponents) {
        water3dWorkerPool().parallelFor(tasks, 1, [&](int begin, int end) {
            for (int task = begin; task < end; ++task) runTask(task);
        });
    } else {
        for (int task = 0; task < tasks; ++task) runTask(task);
    }

    applyBoundary();
    if (twoPhaseFields) applyBoundaryTo(uA, vA, wA);
}

inline void MACWater3D::buildLiquidMask(bool applyDilations) {
    const int cellCount = nx * ny * nz;
    if ((int)liquid.size() != cellCount) liquid.assign((std::size_t)cellCount, (uint8_t)0);
    std::fill(liquid.begin(), liquid.end(), (uint8_t)0);

    for (const Particle& p : particles) {
        int i = water3d_internal::clampi((int)std::floor(p.x / dx), 0, nx - 1);
        int j = water3d_internal::clampi((int)std::floor(p.y / dx), 0, ny - 1);
        int k = water3d_internal::clampi((int)std::floor(p.z / dx), 0, nz - 1);
        const int id = idxCell(i, j, k);
        if (solid[(std::size_t)id]) continue;
        liquid[(std::size_t)id] = (uint8_t)1;
    }
    extendLiquidIntoCutCells();   // empty cut cells of SDF solids; single phase: empty cells enclosed by liquid
    // Params::outletPlusX: the outlet cells are air (p = 0), also while a particle on its way out sits in one.
    auto outletAir = [&]() {
        if (!params.outletPlusX || params.twoPhase) return;
        const int bt = effectiveBorderThickness();
        for (int k = 0; k < nz; ++k)
            for (int j = 0; j < ny; ++j)
                for (int i = std::max(0, nx - bt); i < nx; ++i) liquid[(std::size_t)idxCell(i, j, k)] = (uint8_t)0;
    };
    outletAir();

    if (!applyDilations) return;

    const int dilations = std::max(0, params.maskDilations);
    if (dilations <= 0) return;

    std::vector<uint8_t>& next = reseedOccupied;  // scratch: rebuilt by reseeding
    if ((int)next.size() != cellCount) next.assign((std::size_t)cellCount, (uint8_t)0);
    for (int it = 0; it < dilations; ++it) {
        std::copy(liquid.begin(), liquid.end(), next.begin());
        for (int k = 0; k < nz; ++k) {
            for (int j = 0; j < ny; ++j) {
                for (int i = 0; i < nx; ++i) {
                    const int id = idxCell(i, j, k);
                    if (solid[(std::size_t)id] || liquid[(std::size_t)id]) continue;

                    const bool isNear =
                        (i > 0 && liquid[(std::size_t)idxCell(i - 1, j, k)]) ||
                        (i + 1 < nx && liquid[(std::size_t)idxCell(i + 1, j, k)]) ||
                        (j > 0 && liquid[(std::size_t)idxCell(i, j - 1, k)]) ||
                        (j + 1 < ny && liquid[(std::size_t)idxCell(i, j + 1, k)]) ||
                        (k > 0 && liquid[(std::size_t)idxCell(i, j, k - 1)]) ||
                        (k + 1 < nz && liquid[(std::size_t)idxCell(i, j, k + 1)]);
                    if (isNear) next[(std::size_t)id] = (uint8_t)1;
                }
            }
        }
        for (int id = 0; id < cellCount; ++id) {
            if (solid[(std::size_t)id]) next[(std::size_t)id] = 0;
        }
        liquid.swap(next);
    }
    outletAir();
}

inline void MACWater3D::rebuildDiffusionStencils() {
    uDiffusionStencil.clear();
    vDiffusionStencil.clear();
    wDiffusionStencil.clear();

    auto appendStencil = [](DiffusionStencilSet& set,
                            int face,
                            int xm,
                            int xp,
                            int ym,
                            int yp,
                            int zm,
                            int zp,
                            uint8_t neighborCount,
                            uint8_t wallHalves) {
        set.face.push_back(face);
        set.xm.push_back(xm);
        set.xp.push_back(xp);
        set.ym.push_back(ym);
        set.yp.push_back(yp);
        set.zm.push_back(zm);
        set.zp.push_back(zp);
        set.neighborCount.push_back(neighborCount);
        set.wallHalves.push_back(wallHalves);
    };

    // A face is fixed (Dirichlet, velocity 0) when it touches a solid cell or
    // a closed domain wall.  Fixed faces still count towards the Laplacian
    // diagonal of their neighbours, which is the no-slip condition.
    // Faces an SDF solid closes are walls too (plan row 5): the no-slip
    // wall then sits on the closed face, first order like the voxel walls.
    const bool sdf = sdfSolidsPresent;
    auto sdfClosed = [&](const std::vector<float>& open, int id) {
        return sdf && water3d_internal::faceOpenCoeff(open[(std::size_t)id]) <= 0.0f;
    };
    // Wall friction of SDF solids (plan step 11, rebuildFrictionLinks): a face whose centre lies in a friction
    // solid is no unknown (it is inside the wall); a neighbour across the surface is a link to the wall at the true
    // distance theta dx (bit t of the face's mask: no neighbour, weight 1 / theta in wallDiag, u_wall / theta in
    // wallRhs) instead of a zero one cell away or the wall on the cell face.  Without friction the masks are 0.
    const bool fric = frictionOn();
    diffusionStencilFriction = fric;
    diffusionStencilFrictionVersion = frictionVersion;
    auto fmask = [&](int axis, int id) -> uint8_t { return fric ? friction[axis].mask[(std::size_t)id] : (uint8_t)0; };
    auto fricInside = [&](int axis, int id) { return fric && (friction[axis].mask[(std::size_t)id] & 64u) != 0; };
    auto appendFriction = [&](DiffusionStencilSet& set, int axis, int id) {
        if (!fric) return;
        set.wallDiag.push_back(friction[axis].diag[(std::size_t)id]);
        set.wallRhs.push_back(friction[axis].rhs[(std::size_t)id]);
    };
    auto isFixedU = [&](int i, int j, int k) {
        if (i == 0 || i == nx) return true;
        return isSolidCell(i - 1, j, k) || isSolidCell(i, j, k) || sdfClosed(uFaceOpen, idxU(i, j, k)) || fricInside(0, idxU(i, j, k));
    };

    // At an open top the face j == ny is fixed when the cell below it is
    // solid (it is the top of that solid, held at zero by enforceVBoundary),
    // as in the CUDA kernel diffuseJacobiKernel; before 2026-11-11 the CPU
    // left it free there, so the liquid next to a solid column that reaches
    // the open top saw a free surface instead of the column's wall.
    auto isFixedV = [&](int i, int j, int k) {
        if (j == 0) return true;
        if (j == ny) return !params.openTop || isSolidCell(i, ny - 1, k);
        return isSolidCell(i, j - 1, k) || isSolidCell(i, j, k) || sdfClosed(vFaceOpen, idxV(i, j, k)) || fricInside(1, idxV(i, j, k));
    };

    auto isFixedW = [&](int i, int j, int k) {
        if (k == 0 || k == nz) return true;
        return isSolidCell(i, j, k - 1) || isSolidCell(i, j, k) || sdfClosed(wFaceOpen, idxW(i, j, k)) || fricInside(2, idxW(i, j, k));
    };

    // A fixed neighbour across a tangential direction (for u: in y or z) is a
    // face of the wall the liquid slides along.  The wall itself lies on the
    // cell face between the two samples, half a cell away, over the part of
    // that face a solid cell covers: all of it when the neighbour lies
    // between two solid cells, half of it when between one solid and one open
    // cell.  wallHalves counts those halves; with Params::viscosityWallOnFace
    // each adds half a neighbour to the diagonal (the mirror image of the
    // sample in the wall), so a full wall weighs 2 instead of 1.
    auto solidAt = [&](int i, int j, int k) -> uint8_t {
        if (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz) return (uint8_t)0;
        return isSolidCell(i, j, k) ? (uint8_t)1 : (uint8_t)0;
    };
    auto wallHalvesU = [&](int i, int j, int k) -> uint8_t { return (uint8_t)(solidAt(i - 1, j, k) + solidAt(i, j, k)); };
    auto wallHalvesV = [&](int i, int j, int k) -> uint8_t { return (uint8_t)(solidAt(i, j - 1, k) + solidAt(i, j, k)); };
    auto wallHalvesW = [&](int i, int j, int k) -> uint8_t { return (uint8_t)(solidAt(i, j, k - 1) + solidAt(i, j, k)); };
    // Params::viscositySlipWalls: a fixed neighbour across a tangential
    // direction drops out of the stencil (zero shear stress at the wall, its
    // mirror image equal to the sample); the wall's own face (normal
    // direction) stays fixed.  Off (default): no-slip, as before.
    const bool slip = params.viscositySlipWalls;
    diffusionStencilSlip = slip;
    // A fixed tangential neighbour is a no-slip wall unless slip; with the test switch slipBoxWallsOnly a face an
    // SDF solid closes stays no-slip (plan step 11: a 2D slot between SDF plates, free-slip front and back walls).
    const bool slipSdf = slip && !solidTest.slipBoxWallsOnly;
    diffusionStencilSlipSdf = slipSdf;
    auto noSlip = [&](const std::vector<float>& open, int id) -> bool {
        if (!slip) return true;
        return !slipSdf && sdfClosed(open, id);
    };

    const std::size_t uReserve = ((std::size_t)(nx + 1) * (std::size_t)ny * (std::size_t)nz) / 2u + 1u;
    uDiffusionStencil.face.reserve(uReserve);
    uDiffusionStencil.xm.reserve(uReserve);
    uDiffusionStencil.xp.reserve(uReserve);
    uDiffusionStencil.ym.reserve(uReserve);
    uDiffusionStencil.yp.reserve(uReserve);
    uDiffusionStencil.zm.reserve(uReserve);
    uDiffusionStencil.zp.reserve(uReserve);
    uDiffusionStencil.neighborCount.reserve(uReserve);
    uDiffusionStencil.wallHalves.reserve(uReserve);
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i <= nx; ++i) {
                if (isFixedU(i, j, k)) continue;
                uint8_t count = 0, wall = 0;
                int xm = -1, xp = -1, ym = -1, yp = -1, zm = -1, zp = -1;
                const uint8_t fm = fmask(0, idxU(i, j, k));
                if (i > 0 && !(fm & 1u))  { ++count; if (!isFixedU(i - 1, j, k)) xm = idxU(i - 1, j, k); }
                if (i < nx && !(fm & 2u)) { ++count; if (!isFixedU(i + 1, j, k)) xp = idxU(i + 1, j, k); }
                if (j > 0 && !(fm & 4u))      { if (!isFixedU(i, j - 1, k)) { ++count; ym = idxU(i, j - 1, k); } else if (noSlip(uFaceOpen, idxU(i, j - 1, k))) { ++count; wall = (uint8_t)(wall + wallHalvesU(i, j - 1, k)); } }
                if (j + 1 < ny && !(fm & 8u)) { if (!isFixedU(i, j + 1, k)) { ++count; yp = idxU(i, j + 1, k); } else if (noSlip(uFaceOpen, idxU(i, j + 1, k))) { ++count; wall = (uint8_t)(wall + wallHalvesU(i, j + 1, k)); } }
                if (k > 0 && !(fm & 16u))      { if (!isFixedU(i, j, k - 1)) { ++count; zm = idxU(i, j, k - 1); } else if (noSlip(uFaceOpen, idxU(i, j, k - 1))) { ++count; wall = (uint8_t)(wall + wallHalvesU(i, j, k - 1)); } }
                if (k + 1 < nz && !(fm & 32u)) { if (!isFixedU(i, j, k + 1)) { ++count; zp = idxU(i, j, k + 1); } else if (noSlip(uFaceOpen, idxU(i, j, k + 1))) { ++count; wall = (uint8_t)(wall + wallHalvesU(i, j, k + 1)); } }
                appendStencil(uDiffusionStencil, idxU(i, j, k), xm, xp, ym, yp, zm, zp, count, wall);
                appendFriction(uDiffusionStencil, 0, idxU(i, j, k));
            }
        }
    }

    const std::size_t vReserve = ((std::size_t)nx * (std::size_t)(ny + 1) * (std::size_t)nz) / 2u + 1u;
    vDiffusionStencil.face.reserve(vReserve);
    vDiffusionStencil.xm.reserve(vReserve);
    vDiffusionStencil.xp.reserve(vReserve);
    vDiffusionStencil.ym.reserve(vReserve);
    vDiffusionStencil.yp.reserve(vReserve);
    vDiffusionStencil.zm.reserve(vReserve);
    vDiffusionStencil.zp.reserve(vReserve);
    vDiffusionStencil.neighborCount.reserve(vReserve);
    vDiffusionStencil.wallHalves.reserve(vReserve);
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j <= ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                if (isFixedV(i, j, k)) continue;
                uint8_t count = 0, wall = 0;
                int xm = -1, xp = -1, ym = -1, yp = -1, zm = -1, zp = -1;
                const uint8_t fm = fmask(1, idxV(i, j, k));
                if (i > 0 && !(fm & 1u))      { if (!isFixedV(i - 1, j, k)) { ++count; xm = idxV(i - 1, j, k); } else if (noSlip(vFaceOpen, idxV(i - 1, j, k))) { ++count; wall = (uint8_t)(wall + wallHalvesV(i - 1, j, k)); } }
                if (i + 1 < nx && !(fm & 2u)) { if (!isFixedV(i + 1, j, k)) { ++count; xp = idxV(i + 1, j, k); } else if (noSlip(vFaceOpen, idxV(i + 1, j, k))) { ++count; wall = (uint8_t)(wall + wallHalvesV(i + 1, j, k)); } }
                if (j > 0 && !(fm & 4u))  { ++count; if (!isFixedV(i, j - 1, k)) ym = idxV(i, j - 1, k); }
                if (j < ny && !(fm & 8u)) { ++count; if (!isFixedV(i, j + 1, k)) yp = idxV(i, j + 1, k); }
                if (k > 0 && !(fm & 16u))      { if (!isFixedV(i, j, k - 1)) { ++count; zm = idxV(i, j, k - 1); } else if (noSlip(vFaceOpen, idxV(i, j, k - 1))) { ++count; wall = (uint8_t)(wall + wallHalvesV(i, j, k - 1)); } }
                if (k + 1 < nz && !(fm & 32u)) { if (!isFixedV(i, j, k + 1)) { ++count; zp = idxV(i, j, k + 1); } else if (noSlip(vFaceOpen, idxV(i, j, k + 1))) { ++count; wall = (uint8_t)(wall + wallHalvesV(i, j, k + 1)); } }
                appendStencil(vDiffusionStencil, idxV(i, j, k), xm, xp, ym, yp, zm, zp, count, wall);
                appendFriction(vDiffusionStencil, 1, idxV(i, j, k));
            }
        }
    }

    const std::size_t wReserve = ((std::size_t)nx * (std::size_t)ny * (std::size_t)(nz + 1)) / 2u + 1u;
    wDiffusionStencil.face.reserve(wReserve);
    wDiffusionStencil.xm.reserve(wReserve);
    wDiffusionStencil.xp.reserve(wReserve);
    wDiffusionStencil.ym.reserve(wReserve);
    wDiffusionStencil.yp.reserve(wReserve);
    wDiffusionStencil.zm.reserve(wReserve);
    wDiffusionStencil.zp.reserve(wReserve);
    wDiffusionStencil.neighborCount.reserve(wReserve);
    wDiffusionStencil.wallHalves.reserve(wReserve);
    for (int k = 0; k <= nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                if (isFixedW(i, j, k)) continue;
                uint8_t count = 0, wall = 0;
                int xm = -1, xp = -1, ym = -1, yp = -1, zm = -1, zp = -1;
                const uint8_t fm = fmask(2, idxW(i, j, k));
                if (i > 0 && !(fm & 1u))      { if (!isFixedW(i - 1, j, k)) { ++count; xm = idxW(i - 1, j, k); } else if (noSlip(wFaceOpen, idxW(i - 1, j, k))) { ++count; wall = (uint8_t)(wall + wallHalvesW(i - 1, j, k)); } }
                if (i + 1 < nx && !(fm & 2u)) { if (!isFixedW(i + 1, j, k)) { ++count; xp = idxW(i + 1, j, k); } else if (noSlip(wFaceOpen, idxW(i + 1, j, k))) { ++count; wall = (uint8_t)(wall + wallHalvesW(i + 1, j, k)); } }
                if (j > 0 && !(fm & 4u))      { if (!isFixedW(i, j - 1, k)) { ++count; ym = idxW(i, j - 1, k); } else if (noSlip(wFaceOpen, idxW(i, j - 1, k))) { ++count; wall = (uint8_t)(wall + wallHalvesW(i, j - 1, k)); } }
                if (j + 1 < ny && !(fm & 8u)) { if (!isFixedW(i, j + 1, k)) { ++count; yp = idxW(i, j + 1, k); } else if (noSlip(wFaceOpen, idxW(i, j + 1, k))) { ++count; wall = (uint8_t)(wall + wallHalvesW(i, j + 1, k)); } }
                if (k > 0 && !(fm & 16u))  { ++count; if (!isFixedW(i, j, k - 1)) zm = idxW(i, j, k - 1); }
                if (k < nz && !(fm & 32u)) { ++count; if (!isFixedW(i, j, k + 1)) zp = idxW(i, j, k + 1); }
                appendStencil(wDiffusionStencil, idxW(i, j, k), xm, xp, ym, yp, zm, zp, count, wall);
                appendFriction(wDiffusionStencil, 2, idxW(i, j, k));
            }
        }
    }

    diffusionStencilDirty = false;
}

// Faces that carry liquid: at least one adjacent cell is liquid (and not
// solid).  The viscous solve is restricted to these faces; air faces act as a
// zero-stress (Neumann) boundary instead of a no-slip wall.
inline void MACWater3D::buildViscosityActiveFaces() {
    if (viscosityActiveU.size() != u.size()) viscosityActiveU.assign(u.size(), (uint8_t)0);
    if (viscosityActiveV.size() != v.size()) viscosityActiveV.assign(v.size(), (uint8_t)0);
    if (viscosityActiveW.size() != w.size()) viscosityActiveW.assign(w.size(), (uint8_t)0);

    auto isLiquidCell = [&](int i, int j, int k) -> bool {
        if (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz) return false;
        const int id = idxCell(i, j, k);
        return liquid[(std::size_t)id] != 0 && solid[(std::size_t)id] == 0;
    };

    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i <= nx; ++i) {
                viscosityActiveU[(std::size_t)idxU(i, j, k)] =
                    (isLiquidCell(i - 1, j, k) || isLiquidCell(i, j, k)) ? (uint8_t)1 : (uint8_t)0;
            }
        }
    }
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j <= ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                viscosityActiveV[(std::size_t)idxV(i, j, k)] =
                    (isLiquidCell(i, j - 1, k) || isLiquidCell(i, j, k)) ? (uint8_t)1 : (uint8_t)0;
            }
        }
    }
    for (int k = 0; k <= nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                viscosityActiveW[(std::size_t)idxW(i, j, k)] =
                    (isLiquidCell(i, j, k - 1) || isLiquidCell(i, j, k)) ? (uint8_t)1 : (uint8_t)0;
            }
        }
    }
}

inline void MACWater3D::diffuseVelocityImplicit() {
    if (params.viscosity <= 0.0f || params.diffuseIters <= 0) return;

    const float alphaInvDx2 = (params.viscosity * dt) / (dx * dx);
    if (alphaInvDx2 <= 0.0f) return;

    refreshFrictionWeights();   // plan step 11: Params::frictionThetaMin changed since the links were built
    if (diffusionStencilDirty || diffusionStencilSlip != params.viscositySlipWalls ||
        diffusionStencilSlipSdf != (params.viscositySlipWalls && !solidTest.slipBoxWallsOnly) ||
        diffusionStencilFriction != frictionOn() || (frictionOn() && diffusionStencilFrictionVersion != frictionVersion)) {
        rebuildDiffusionStencils();
    }
    buildViscosityActiveFaces();

    auto enforceUBoundary = [&]() {
        for (int k = 0; k < nz; ++k) {
            for (int j = 0; j < ny; ++j) {
                u[(std::size_t)idxU(0, j, k)] = 0.0f;
                u[(std::size_t)idxU(nx, j, k)] = 0.0f;
                for (int i = 1; i < nx; ++i) {
                    if (isSolidCell(i - 1, j, k) || isSolidCell(i, j, k)) {
                        u[(std::size_t)idxU(i, j, k)] = 0.0f;
                    }
                }
            }
        }
    };

    auto enforceVBoundary = [&]() {
        for (int k = 0; k < nz; ++k) {
            for (int i = 0; i < nx; ++i) {
                v[(std::size_t)idxV(i, 0, k)] = 0.0f;
                if (!params.openTop) {
                    v[(std::size_t)idxV(i, ny, k)] = 0.0f;
                }
            }

            for (int j = 1; j < ny; ++j) {
                for (int i = 0; i < nx; ++i) {
                    if (isSolidCell(i, j - 1, k) || isSolidCell(i, j, k)) {
                        v[(std::size_t)idxV(i, j, k)] = 0.0f;
                    }
                }
            }

            if (params.openTop) {
                for (int i = 0; i < nx; ++i) {
                    if (isSolidCell(i, ny - 1, k)) {
                        v[(std::size_t)idxV(i, ny, k)] = 0.0f;
                    }
                }
            }
        }
    };

    auto enforceWBoundary = [&]() {
        for (int k = 0; k <= nz; ++k) {
            for (int j = 0; j < ny; ++j) {
                for (int i = 0; i < nx; ++i) {
                    if (k == 0 || k == nz) {
                        w[(std::size_t)idxW(i, j, k)] = 0.0f;
                        continue;
                    }
                    if (isSolidCell(i, j, k - 1) || isSolidCell(i, j, k)) {
                        w[(std::size_t)idxW(i, j, k)] = 0.0f;
                    }
                }
            }
        }
    };

    enforceUBoundary();
    enforceVBoundary();
    enforceWBoundary();

    // Right-hand side of (I - alpha L) u_new = u_old.
    uTmp = u;
    vTmp = v;
    wTmp = w;
    // An emitter's inflow face is a fixed neighbour of the face downstream
    // of it with the inflow velocity, not zero: its Dirichlet value goes to
    // the right-hand side (Water3D/water3d_emitter.h).
    for (std::size_t n = 0; n < emitterBC.viscFace.size(); ++n) {
        const int axis = emitterBC.viscAxis[n];
        const int face = emitterBC.viscFace[n];
        std::vector<float>& rhsField = (axis == 0) ? uTmp : (axis == 1 ? vTmp : wTmp);
        const std::vector<uint8_t>& activeField = (axis == 0) ? viscosityActiveU : (axis == 1 ? viscosityActiveV : viscosityActiveW);
        if (face < 0 || (std::size_t)face >= rhsField.size() || (std::size_t)face >= activeField.size()) continue;
        if (activeField[(std::size_t)face]) rhsField[(std::size_t)face] += alphaInvDx2 * emitterBC.viscValue[n];
    }
    // Wall friction (plan step 11): a link's wall velocity goes to the right-hand side with its weight 1 / theta
    // (zero while the solids do not move).
    if (diffusionStencilFriction) {
        auto wallTerms = [&](const DiffusionStencilSet& set, std::vector<float>& rhsField, const std::vector<uint8_t>& activeField) {
            for (std::size_t idx = 0; idx < set.size(); ++idx) {
                const float r = set.wallRhs[idx];
                if (r != 0.0f && activeField[(std::size_t)set.face[idx]]) rhsField[(std::size_t)set.face[idx]] += alphaInvDx2 * r;
            }
        };
        wallTerms(uDiffusionStencil, uTmp, viscosityActiveU);
        wallTerms(vDiffusionStencil, vTmp, viscosityActiveV);
        wallTerms(wDiffusionStencil, wTmp, viscosityActiveW);
    }

    // Weight of half a cell face of wall next to a sample (see
    // rebuildDiffusionStencils): with the wall on the cell face the sample's
    // mirror image adds half a neighbour for each.
    const float wallHalfWeight = params.viscosityWallOnFace ? 0.5f : 0.0f;
    const float tolSpeed = effectiveViscosityTolerance();   // m/s
    const float unitSpeed = boxTimeScale();                 // 1 m/s of the reference box

    // Jacobi-preconditioned CG on the active (liquid) faces of one component.
    auto solveComponent = [&](std::vector<float>& x,
                              const std::vector<float>& b,
                              const DiffusionStencilSet& stencilSet,
                              const std::vector<uint8_t>& active,
                              DiffusionScratchSet& scratch) {
        if (stencilSet.size() == 0u) return;

        scratch.ensureSize(x.size());
        std::vector<float>& r = scratch.r;
        std::vector<float>& z = scratch.z;
        std::vector<float>& p = scratch.p;
        std::vector<float>& q = scratch.q;

        auto isActiveRow = [&](std::size_t idx) -> bool {
            return active[(std::size_t)stencilSet.face[idx]] != 0;
        };

        // Diagonal of the operator for one stencil row.  Fixed (solid / wall)
        // neighbours keep their Dirichlet contribution; non-fixed neighbours
        // that are not liquid faces are dropped (zero-gradient free surface).
        auto rowDiag = [&](std::size_t idx) -> float {
            int count = (int)stencilSet.neighborCount[idx];
            int n = stencilSet.xm[idx]; if (n >= 0 && !active[(std::size_t)n]) --count;
            n = stencilSet.xp[idx];     if (n >= 0 && !active[(std::size_t)n]) --count;
            n = stencilSet.ym[idx];     if (n >= 0 && !active[(std::size_t)n]) --count;
            n = stencilSet.yp[idx];     if (n >= 0 && !active[(std::size_t)n]) --count;
            n = stencilSet.zm[idx];     if (n >= 0 && !active[(std::size_t)n]) --count;
            n = stencilSet.zp[idx];     if (n >= 0 && !active[(std::size_t)n]) --count;
            if (!stencilSet.wallDiag.empty())   // wall friction (plan step 11): the links' 1 / theta
                return 1.0f + alphaInvDx2 * ((float)std::max(0, count) + wallHalfWeight * (float)stencilSet.wallHalves[idx] + stencilSet.wallDiag[idx]);
            return 1.0f + alphaInvDx2 * ((float)std::max(0, count) + wallHalfWeight * (float)stencilSet.wallHalves[idx]);
        };

        auto applyA = [&](const std::vector<float>& in, std::vector<float>& out) {
            for (std::size_t idx = 0; idx < stencilSet.size(); ++idx) {
                if (!isActiveRow(idx)) continue;
                float sumN = 0.0f;
                int n = stencilSet.xm[idx]; if (n >= 0 && active[(std::size_t)n]) sumN += in[(std::size_t)n];
                n = stencilSet.xp[idx];     if (n >= 0 && active[(std::size_t)n]) sumN += in[(std::size_t)n];
                n = stencilSet.ym[idx];     if (n >= 0 && active[(std::size_t)n]) sumN += in[(std::size_t)n];
                n = stencilSet.yp[idx];     if (n >= 0 && active[(std::size_t)n]) sumN += in[(std::size_t)n];
                n = stencilSet.zm[idx];     if (n >= 0 && active[(std::size_t)n]) sumN += in[(std::size_t)n];
                n = stencilSet.zp[idx];     if (n >= 0 && active[(std::size_t)n]) sumN += in[(std::size_t)n];
                const int face = stencilSet.face[idx];
                out[(std::size_t)face] = rowDiag(idx) * in[(std::size_t)face] - alphaInvDx2 * sumN;
            }
        };

        auto dotActive = [&](const std::vector<float>& a, const std::vector<float>& bvec) {
            double sum = 0.0;
            for (std::size_t idx = 0; idx < stencilSet.size(); ++idx) {
                if (!isActiveRow(idx)) continue;
                const int face = stencilSet.face[idx];
                sum += (double)a[(std::size_t)face] * (double)bvec[(std::size_t)face];
            }
            return (float)sum;
        };

        auto maxAbsActive = [&](const std::vector<float>& a) {
            float m = 0.0f;
            for (std::size_t idx = 0; idx < stencilSet.size(); ++idx) {
                if (!isActiveRow(idx)) continue;
                const int face = stencilSet.face[idx];
                m = std::max(m, std::fabs(a[(std::size_t)face]));
            }
            return m;
        };

        applyA(x, q);

        float bInf = 0.0f;
        float rInf = 0.0f;
        bool anyActive = false;
        for (std::size_t idx = 0; idx < stencilSet.size(); ++idx) {
            if (!isActiveRow(idx)) continue;
            anyActive = true;
            const int face = stencilSet.face[idx];
            const float diag = rowDiag(idx);
            r[(std::size_t)face] = b[(std::size_t)face] - q[(std::size_t)face];
            z[(std::size_t)face] = r[(std::size_t)face] / diag;
            p[(std::size_t)face] = z[(std::size_t)face];
            bInf = std::max(bInf, std::fabs(b[(std::size_t)face]));
            rInf = std::max(rInf, std::fabs(r[(std::size_t)face]));
        }
        if (!anyActive) return;

        // Stop at 1e-6 of the largest velocity or 1e-4 of the first residual,
        // neither below an absolute floor: 1e-6 m/s (and a velocity scale of
        // 1 m/s) in the reference box, scaled with the speeds of this box
        // (Params::referenceBoxSize).
        const float absTol = std::max(tolSpeed, 1.0e-6f * std::max(unitSpeed, bInf));
        const float relTol = std::max(tolSpeed, 1.0e-4f * std::max(rInf, tolSpeed));
        if (rInf <= std::max(absTol, relTol)) {
            return;
        }

        float deltaNew = dotActive(r, z);
        if (!std::isfinite(deltaNew) || deltaNew <= 1.0e-20f) {
            return;
        }

        // Params::viscosityConverge: the tolerance above decides, up to
        // viscosityMaxIters; off: at most diffuseIters (the rule before
        // 2026-11-11, which capped large nu dt / dx^2).
        const int maxIters = params.viscosityConverge
            ? std::max({1, params.diffuseIters, params.viscosityMaxIters})
            : std::max(1, params.diffuseIters);
        for (int it = 0; it < maxIters; ++it) {
            applyA(p, q);
            const float denom = dotActive(p, q);
            if (!std::isfinite(denom) || std::fabs(denom) < 1.0e-20f) {
                break;
            }

            const float alpha = deltaNew / denom;
            for (std::size_t idx = 0; idx < stencilSet.size(); ++idx) {
                if (!isActiveRow(idx)) continue;
                const int face = stencilSet.face[idx];
                x[(std::size_t)face] += alpha * p[(std::size_t)face];
                r[(std::size_t)face] -= alpha * q[(std::size_t)face];
            }

            rInf = maxAbsActive(r);
            if (!std::isfinite(rInf) || rInf <= std::max(absTol, relTol)) {
                break;
            }

            for (std::size_t idx = 0; idx < stencilSet.size(); ++idx) {
                if (!isActiveRow(idx)) continue;
                const int face = stencilSet.face[idx];
                z[(std::size_t)face] = r[(std::size_t)face] / rowDiag(idx);
            }

            const float deltaOld = deltaNew;
            deltaNew = dotActive(r, z);
            if (!std::isfinite(deltaNew) || deltaNew <= 1.0e-20f) {
                break;
            }

            const float beta = deltaNew / (deltaOld + 1.0e-20f);
            for (std::size_t idx = 0; idx < stencilSet.size(); ++idx) {
                if (!isActiveRow(idx)) continue;
                const int face = stencilSet.face[idx];
                p[(std::size_t)face] = z[(std::size_t)face] + beta * p[(std::size_t)face];
            }
        }
    };

    const std::size_t totalUnknowns = uDiffusionStencil.size() + vDiffusionStencil.size() + wDiffusionStencil.size();
    int activeComponents = 0;
    if (!uDiffusionStencil.face.empty()) ++activeComponents;
    if (!vDiffusionStencil.face.empty()) ++activeComponents;
    if (!wDiffusionStencil.face.empty()) ++activeComponents;

    const bool parallelComponents = (water3dWorkerPool().maxWorkers() > 1) &&
                                    (activeComponents > 1) &&
                                    (totalUnknowns >= 32768u);

    if (parallelComponents) {
        water3dWorkerPool().parallelFor(3, 1, [&](int begin, int end) {
            for (int component = begin; component < end; ++component) {
                switch (component) {
                    case 0:
                        solveComponent(u, uTmp, uDiffusionStencil, viscosityActiveU, uDiffusionScratch);
                        enforceUBoundary();
                        break;
                    case 1:
                        solveComponent(v, vTmp, vDiffusionStencil, viscosityActiveV, vDiffusionScratch);
                        enforceVBoundary();
                        break;
                    case 2:
                        solveComponent(w, wTmp, wDiffusionStencil, viscosityActiveW, wDiffusionScratch);
                        enforceWBoundary();
                        break;
                    default:
                        break;
                }
            }
        });
    } else {
        solveComponent(u, uTmp, uDiffusionStencil, viscosityActiveU, uDiffusionScratch);
        enforceUBoundary();

        solveComponent(v, vTmp, vDiffusionStencil, viscosityActiveV, vDiffusionScratch);
        enforceVBoundary();

        solveComponent(w, wTmp, wDiffusionStencil, viscosityActiveW, wDiffusionScratch);
        enforceWBoundary();
    }
    if (diffusionStencilFriction && solidTest.frictionInsideToWall) {
        // measuring switch (plan step 11): an open face whose centre lies in a friction solid takes the wall's velocity
        for (int axis = 0; axis < 3; ++axis) {
            std::vector<float>& f = (axis == 0) ? u : (axis == 1 ? v : w);
            const std::vector<uint8_t>& m = friction[axis].mask;
            const int sx = (axis == 0) ? nx + 1 : nx, sy = (axis == 1) ? ny + 1 : ny;
            for (std::size_t id = 0; id < m.size(); ++id) {
                if (!(m[id] & 64u)) continue;
                const int i = (int)(id % (std::size_t)sx), j = (int)((id / (std::size_t)sx) % (std::size_t)sy), k = (int)(id / ((std::size_t)sx * sy));
                f[id] = frictionWallVelocity(axis, (i + (axis == 0 ? 0.0f : 0.5f)) * dx, (j + (axis == 1 ? 0.0f : 0.5f)) * dx, (k + (axis == 2 ? 0.0f : 0.5f)) * dx);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Generic MAC-face extrapolation: layer by layer, each unknown face takes the
// average of its valid 6-neighbours (same lattice).  `seedValid(axis, i, j,
// k, faceId)` says which faces start valid.  Faces held at zero by the solid
// classification are zeroed and never written.  Used by the single-phase
// extrapolation (valid = faces touching a liquid cell) and by every two-phase
// extrapolation.
// -----------------------------------------------------------------------------
template <typename SeedValid>
inline void MACWater3D::extrapolateMacField(std::vector<float>& fu, std::vector<float>& fv, std::vector<float>& fw,
                                            std::vector<uint8_t>& validU, std::vector<uint8_t>& validV, std::vector<uint8_t>& validW,
                                            std::vector<uint8_t>& nextU, std::vector<uint8_t>& nextV, std::vector<uint8_t>& nextW,
                                            std::vector<int>& frontierU, std::vector<int>& frontierV, std::vector<int>& frontierW,
                                            std::vector<int>& nextFrontierU, std::vector<int>& nextFrontierV, std::vector<int>& nextFrontierW,
                                            int iters, SeedValid seedValid) {
    if (validU.size() != fu.size()) validU.assign(fu.size(), (uint8_t)0);
    if (validV.size() != fv.size()) validV.assign(fv.size(), (uint8_t)0);
    if (validW.size() != fw.size()) validW.assign(fw.size(), (uint8_t)0);
    if (nextU.size() != fu.size()) nextU.assign(fu.size(), (uint8_t)0);
    if (nextV.size() != fv.size()) nextV.assign(fv.size(), (uint8_t)0);
    if (nextW.size() != fw.size()) nextW.assign(fw.size(), (uint8_t)0);
    std::fill(validU.begin(), validU.end(), (uint8_t)0);
    std::fill(validV.begin(), validV.end(), (uint8_t)0);
    std::fill(validW.begin(), validW.end(), (uint8_t)0);
    std::fill(nextU.begin(), nextU.end(), (uint8_t)0);
    std::fill(nextV.begin(), nextV.end(), (uint8_t)0);
    std::fill(nextW.begin(), nextW.end(), (uint8_t)0);
    frontierU.clear(); frontierV.clear(); frontierW.clear();
    nextFrontierU.clear(); nextFrontierV.clear(); nextFrontierW.clear();

    auto solidAt = [&](int i, int j, int k) { return isSolidCell(i, j, k); };
    const bool openTop = params.openTop;
    const bool freeSlip = params.freeSlipWalls;
    auto isOpen = [&](int axis, int i, int j, int k) {
        // faces an SDF solid closes are filled (then constrained), never held
        if (sdfSolidsPresent) {
            const int id = (axis == 0) ? idxU(i, j, k) : (axis == 1) ? idxV(i, j, k) : idxW(i, j, k);
            if (sdfClosedFace(axis == 0 ? uFaceOpen : axis == 1 ? vFaceOpen : wFaceOpen, id)) return !boxPlaneFaceHeld(axis, i, j, k);
        }
        return !water3d_internal::faceHeldAtZero(water3d_internal::classifyFace(axis, i, j, k, nx, ny, nz, openTop, solidAt), freeSlip);
    };

    for (int k = 0; k < nz; ++k)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i <= nx; ++i) {
                const int id = idxU(i, j, k);
                if (!isOpen(0, i, j, k)) { fu[(std::size_t)id] = 0.0f; continue; }
                if (seedValid(0, i, j, k, id)) { validU[(std::size_t)id] = 1; frontierU.push_back(id); }
            }
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i < nx; ++i) {
                const int id = idxV(i, j, k);
                if (!isOpen(1, i, j, k)) { fv[(std::size_t)id] = 0.0f; continue; }
                if (seedValid(1, i, j, k, id)) { validV[(std::size_t)id] = 1; frontierV.push_back(id); }
            }
    for (int k = 0; k <= nz; ++k)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                const int id = idxW(i, j, k);
                if (!isOpen(2, i, j, k)) { fw[(std::size_t)id] = 0.0f; continue; }
                if (seedValid(2, i, j, k, id)) { validW[(std::size_t)id] = 1; frontierW.push_back(id); }
            }

    // One lattice: sx, sy, sz node counts; decode / encode by stride.
    auto propagate = [&](int axis, std::vector<float>& f, std::vector<uint8_t>& valid, std::vector<uint8_t>& next,
                         std::vector<int>& frontier, std::vector<int>& nextFrontier) -> bool {
        if (frontier.empty()) return false;
        const int sx = (axis == 0) ? nx + 1 : nx;
        const int sy = (axis == 1) ? ny + 1 : ny;
        const int sz = (axis == 2) ? nz + 1 : nz;
        auto index = [&](int i, int j, int k) { return i + sx * (j + sy * k); };
        nextFrontier.clear();
        for (int id : frontier) {
            const int i = id % sx;
            const int t = id / sx;
            const int j = t % sy;
            const int k = t / sy;
            const int nb[6][3] = {{i - 1, j, k}, {i + 1, j, k}, {i, j - 1, k}, {i, j + 1, k}, {i, j, k - 1}, {i, j, k + 1}};
            for (const auto& n : nb) {
                const int ni = n[0], nj = n[1], nk = n[2];
                if (ni < 0 || nj < 0 || nk < 0 || ni >= sx || nj >= sy || nk >= sz) continue;
                const int nid = index(ni, nj, nk);
                if (valid[(std::size_t)nid] || next[(std::size_t)nid]) continue;
                if (!isOpen(axis, ni, nj, nk)) continue;
                next[(std::size_t)nid] = 1;
                nextFrontier.push_back(nid);
            }
        }
        if (nextFrontier.empty()) return false;
        std::size_t write = 0;
        for (int nid : nextFrontier) {
            const int i = nid % sx;
            const int t = nid / sx;
            const int j = t % sy;
            const int k = t / sy;
            float sum = 0.0f;
            int count = 0;
            auto take = [&](int ii, int jj, int kk) {
                if (ii < 0 || jj < 0 || kk < 0 || ii >= sx || jj >= sy || kk >= sz) return;
                const int n = index(ii, jj, kk);
                if (valid[(std::size_t)n]) { sum += f[(std::size_t)n]; ++count; }
            };
            take(i - 1, j, k); take(i + 1, j, k);
            take(i, j - 1, k); take(i, j + 1, k);
            take(i, j, k - 1); take(i, j, k + 1);
            next[(std::size_t)nid] = 0;
            if (count <= 0) continue;
            f[(std::size_t)nid] = sum / (float)count;
            nextFrontier[write++] = nid;
        }
        nextFrontier.resize(write);
        for (int nid : nextFrontier) valid[(std::size_t)nid] = 1;
        frontier.swap(nextFrontier);
        return !frontier.empty();
    };

    for (int it = 0; it < std::max(0, iters); ++it) {
        bool any = false;
        any = propagate(0, fu, validU, nextU, frontierU, nextFrontierU) || any;
        any = propagate(1, fv, validV, nextV, frontierV, nextFrontierV) || any;
        any = propagate(2, fw, validW, nextW, frontierW, nextFrontierW) || any;
        if (!any) break;
    }
}

inline void MACWater3D::extrapolateVelocity() {
    // A face is valid when the projection defined it: at least one adjacent
    // cell is liquid.  Faces further out only hold raw particle-to-grid data
    // (never projected) and are replaced by extrapolation, which stops the
    // APIC affine term from feeding on unprojected values.
    auto liquidCellAt = [&](int i, int j, int k) -> bool {
        if (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz) return false;
        const int id = idxCell(i, j, k);
        return liquid[(std::size_t)id] != 0 && solid[(std::size_t)id] == 0;
    };
    extrapolateMacField(
        u, v, w, validU, validV, validW, validUNext, validVNext, validWNext,
        extrapFrontierU, extrapFrontierV, extrapFrontierW, extrapNextFrontierU, extrapNextFrontierV, extrapNextFrontierW,
        params.extrapolationIters,
        [&](int axis, int i, int j, int k, int id) {
            int ai = i, aj = j, ak = k;
            if (axis == 0) --ai; else if (axis == 1) --aj; else --ak;
            // faces an SDF solid closes are filled by the extrapolation
            if (sdfSolidsPresent && water3d_internal::faceOpenCoeff(
                    (axis == 0 ? uFaceOpen : axis == 1 ? vFaceOpen : wFaceOpen)[(std::size_t)id]) <= 0.0f) return false;
            return liquidCellAt(ai, aj, ak) || liquidCellAt(i, j, k);
        });
    if (keepProjectedField) { projectedU = u; projectedV = v; projectedW = w; }   // plan step 15: before the constraint
    if (dyeCaptureThisStep) { dyeU = u; dyeV = v; dyeW = w; }   // the dye's field (2026-11-27): the same copy
    constrainSolidFaces(u, v, w);

    applyBoundary();
}

inline void MACWater3D::sampleApic(Particle& p, const std::vector<float>& fu, const std::vector<float>& fv, const std::vector<float>& fw) const {
    using water3d_internal::FaceLattice;
    using water3d_internal::QuadraticStencil;
    const float invD = water3d_internal::apicInverseInertia(dx);
    auto gather = [&](const FaceLattice& L, const std::vector<float>& field, const std::vector<float>& faceOpen,
                      float& outPic, float& outC0, float& outC1, float& outC2) {
        const QuadraticStencil s = water3d_internal::quadraticStencil(L, p.x, p.y, p.z, dx);
        const bool edgeTrue = params.transferEdgeTruePositions;   // 2026-12-01: the moment at the true node position
        float pic = 0.0f, sumDx = 0.0f, sumDy = 0.0f, sumDz = 0.0f;
        for (int c = 0; c < 3; ++c) {
            const int kk = water3d_internal::clampi(s.base[2] + c, 0, L.sz - 1);
            const float pzFace = ((float)(edgeTrue ? s.base[2] + c : kk) + L.oz) * dx;
            for (int b = 0; b < 3; ++b) {
                const int jj = water3d_internal::clampi(s.base[1] + b, 0, L.sy - 1);
                const float pyFace = ((float)(edgeTrue ? s.base[1] + b : jj) + L.oy) * dx;
                const float wyz = s.wy[b] * s.wz[c];
                for (int a = 0; a < 3; ++a) {
                    const int ii = water3d_internal::clampi(s.base[0] + a, 0, L.sx - 1);
                    const float pxFace = ((float)(edgeTrue ? s.base[0] + a : ii) + L.ox) * dx;
                    const int id = L.index(ii, jj, kk);
                    const float wght = s.wx[a] * wyz;
                    const float faceVal = field[(std::size_t)id] * water3dGridFaceOpenSample(faceOpen, id);
                    pic += wght * faceVal;
                    sumDx += wght * faceVal * (pxFace - p.x);
                    sumDy += wght * faceVal * (pyFace - p.y);
                    sumDz += wght * faceVal * (pzFace - p.z);
                }
            }
        }
        outPic = pic; outC0 = invD * sumDx; outC1 = invD * sumDy; outC2 = invD * sumDz;
    };
    gather(water3d_internal::latticeU(nx, ny, nz), fu, uFaceOpen, p.u, p.c00, p.c01, p.c02);
    gather(water3d_internal::latticeV(nx, ny, nz), fv, vFaceOpen, p.v, p.c10, p.c11, p.c12);
    gather(water3d_internal::latticeW(nx, ny, nz), fw, wFaceOpen, p.w, p.c20, p.c21, p.c22);
}

inline void MACWater3D::gridToParticles() {
    using water3d_internal::FaceLattice;
    using water3d_internal::QuadraticStencil;

    const bool apic = params.useAPIC;
    const float blend = apic ? 0.0f : flipBlendForStep(dt);   // Params::flipBlendRefTime
    const float picWeight = 1.0f - blend;
    const float invD = water3d_internal::apicInverseInertia(dx);

    const FaceLattice LU = water3d_internal::latticeU(nx, ny, nz);
    const FaceLattice LV = water3d_internal::latticeV(nx, ny, nz);
    const FaceLattice LW = water3d_internal::latticeW(nx, ny, nz);

    // One pass over the 27-face stencil of a component: returns the PIC
    // velocity sample, the FLIP delta sample, and the APIC affine row.
    auto gather = [&](const Particle& p,
                      const FaceLattice& L,
                      const std::vector<float>& field,
                      const std::vector<float>& delta,
                      const std::vector<float>& faceOpen,
                      float& outPic,
                      float& outDelta,
                      float& outC0,
                      float& outC1,
                      float& outC2) {
        const QuadraticStencil s = water3d_internal::quadraticStencil(L, p.x, p.y, p.z, dx);
        float pic = 0.0f;
        float del = 0.0f;
        float sumDx = 0.0f;
        float sumDy = 0.0f;
        float sumDz = 0.0f;
        const bool edgeTrue = params.transferEdgeTruePositions;   // 2026-12-01: the moment at the true node position
        for (int c = 0; c < 3; ++c) {
            const int kk = water3d_internal::clampi(s.base[2] + c, 0, L.sz - 1);
            const float pzFace = ((float)(edgeTrue ? s.base[2] + c : kk) + L.oz) * dx;
            for (int b = 0; b < 3; ++b) {
                const int jj = water3d_internal::clampi(s.base[1] + b, 0, L.sy - 1);
                const float pyFace = ((float)(edgeTrue ? s.base[1] + b : jj) + L.oy) * dx;
                const float wyz = s.wy[b] * s.wz[c];
                for (int a = 0; a < 3; ++a) {
                    const int ii = water3d_internal::clampi(s.base[0] + a, 0, L.sx - 1);
                    const float pxFace = ((float)(edgeTrue ? s.base[0] + a : ii) + L.ox) * dx;
                    const int id = L.index(ii, jj, kk);
                    const float open = water3dGridFaceOpenSample(faceOpen, id);
                    const float wght = s.wx[a] * wyz;
                    const float faceVal = field[(std::size_t)id] * open;
                    pic += wght * faceVal;
                    if (blend > 0.0f) del += wght * delta[(std::size_t)id] * open;
                    if (apic) {
                        sumDx += wght * faceVal * (pxFace - p.x);
                        sumDy += wght * faceVal * (pyFace - p.y);
                        sumDz += wght * faceVal * (pzFace - p.z);
                    }
                }
            }
        }
        outPic = pic;
        outDelta = del;
        outC0 = invD * sumDx;
        outC1 = invD * sumDy;
        outC2 = invD * sumDz;
    };

    // Two-phase: each particle reads its own phase's field.
    const bool twoPhaseFields = params.twoPhase && uA.size() == u.size();
    const float airCap = twoPhaseFields ? params.twoPhaseAirMaxSpeed : 0.0f;
    // Params::pressureReflection / transferCompensation: the particles read the combined field stepCpu left in
    // uDelta (u + r (u - u_before_projection) + c (that field - its transfer round trip)).
    const bool transferFix = transferFixOn();

    auto processParticles = [&](int begin, int end) {
        for (int pi = begin; pi < end; ++pi) {
            Particle& p = particles[(std::size_t)pi];
            const bool air = twoPhaseFields && p.phase == kPhaseAir;
            float picU, picV, picW;
            float dU, dV, dW;
            float c00, c01, c02, c10, c11, c12, c20, c21, c22;
            if (transferFix) {
                gather(p, LU, uDelta, uDelta, uFaceOpen, picU, dU, c00, c01, c02);
                gather(p, LV, vDelta, vDelta, vFaceOpen, picV, dV, c10, c11, c12);
                gather(p, LW, wDelta, wDelta, wFaceOpen, picW, dW, c20, c21, c22);
                p.u = picU; p.v = picV; p.w = picW;
                p.c00 = c00; p.c01 = c01; p.c02 = c02;
                p.c10 = c10; p.c11 = c11; p.c12 = c12;
                p.c20 = c20; p.c21 = c21; p.c22 = c22;
                continue;
            }
            gather(p, LU, air ? uA : u, air ? uDeltaA : uDelta, uFaceOpen, picU, dU, c00, c01, c02);
            gather(p, LV, air ? vA : v, air ? vDeltaA : vDelta, vFaceOpen, picV, dV, c10, c11, c12);
            gather(p, LW, air ? wA : w, air ? wDeltaA : wDelta, wFaceOpen, picW, dW, c20, c21, c22);

            if (!apic && blend > 0.0f) {
                p.u = picWeight * picU + blend * (p.u + dU);
                p.v = picWeight * picV + blend * (p.v + dV);
                p.w = picWeight * picW + blend * (p.w + dW);
            } else {
                p.u = picU;
                p.v = picV;
                p.w = picW;
            }

            if (apic) {
                p.c00 = c00; p.c01 = c01; p.c02 = c02;
                p.c10 = c10; p.c11 = c11; p.c12 = c12;
                p.c20 = c20; p.c21 = c21; p.c22 = c22;
            } else {
                p.c00 = p.c01 = p.c02 = 0.0f;
                p.c10 = p.c11 = p.c12 = 0.0f;
                p.c20 = p.c21 = p.c22 = 0.0f;
            }

            // Air speed cap (Params::twoPhaseAirMaxSpeed), see projectTwoPhase.
            if (air && airCap > 0.0f) {
                const float s2 = p.u * p.u + p.v * p.v + p.w * p.w;
                if (s2 > airCap * airCap) {
                    const float s = airCap / std::sqrt(s2);
                    p.u *= s; p.v *= s; p.w *= s;
                }
            }
        }
    };

    const bool parallelParticles = (water3dWorkerPool().maxWorkers() > 1) && (particles.size() >= 4096u);
    if (parallelParticles) {
        water3dWorkerPool().parallelFor((int)particles.size(), 256, processParticles);
    } else {
        processParticles(0, (int)particles.size());
    }
}
