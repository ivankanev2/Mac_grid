#pragma once

#include "water3d_common.h"

#include <algorithm>
#include <chrono>
#include <cmath>

// -----------------------------------------------------------------------------
// Free-surface pressure projection (CPU path).
//
// One solver only: multigrid-preconditioned conjugate gradient
// (PressureSolver3D::solveMG), run per connected liquid component on its
// bounding box.  Boundary conditions follow the variational cut-cell
// formulation [Batty, Bertails, Bridson 2007]:
//   - solid neighbours: Neumann (no contribution),
//   - air neighbours and the open top: Dirichlet p = 0,
//   - every face carries a weight w_f (its open area fraction) that scales both
//     the divergence  div = sum_f w_f u_f / dx  and the matrix coupling.
// The velocity update u_f -= dt/dx (p_n - p_c) is applied WITHOUT the face
// weight; that is what makes the weighted divergence vanish after projection.
// -----------------------------------------------------------------------------

inline void MACWater3D::projectLiquid() {
    using clock = std::chrono::high_resolution_clock;

    const int cellCount = nx * ny * nz;
    if (cellCount <= 0) {
        lastPressureSolveMs = 0.0f;
        lastPressureIterations = 0;
        pressureRegion.previousBoxValid = false;
        return;
    }

    if ((int)pressureTmp.size() != cellCount) pressureTmp.assign((std::size_t)cellCount, 0.0f);
    else std::fill(pressureTmp.begin(), pressureTmp.end(), 0.0f);

    if ((int)pressureComponentLabel.size() != cellCount) {
        pressureComponentLabel.assign((std::size_t)cellCount, -1);
    } else {
        std::fill(pressureComponentLabel.begin(), pressureComponentLabel.end(), -1);
    }
    pressureComponentQueue.clear();
    pressureComponentCells.clear();

    pressureRegion.previousBoxValid = false;

    const float safeDt = std::max(1.0e-8f, projectionDt());   // Params::pressureReflection: dt / (1 + r), else dt
    const float invDx = 1.0f / dx;
    const float invDt = 1.0f / safeDt;
    const bool partial = partialFacesPresent;

    preProjectionMaxDivergence = 0.0f;
    postProjectionMaxDivergence = 0.0f;
    pressureOpenFaceCount = 0;
    pressureBlockedFaceCount = 0;
    pressureWeightedFaceCount = 0;
    pressureActiveCellCount = 0;
    pressureComponentCount = 0;
    pressureNeighborLinkCount = 0;
    pressureDirichletFaceCount = 0;

    auto isFluidCellGlobal = [&](int i, int j, int k) -> bool {
        if (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz) return false;
        const int id = idxCell(i, j, k);
        return !solid[(std::size_t)id] && liquid[(std::size_t)id];
    };

    // Face weights (open area fraction mapped through faceOpenCoeff, once).
    auto faceWU = [&](int i, int j, int k) -> float {
        if (!partial) return 1.0f;
        return water3d_internal::faceOpenCoeff(uFaceOpen[(std::size_t)idxU(i, j, k)]);
    };
    auto faceWV = [&](int i, int j, int k) -> float {
        if (!partial) return 1.0f;
        return water3d_internal::faceOpenCoeff(vFaceOpen[(std::size_t)idxV(i, j, k)]);
    };
    auto faceWW = [&](int i, int j, int k) -> float {
        if (!partial) return 1.0f;
        return water3d_internal::faceOpenCoeff(wFaceOpen[(std::size_t)idxW(i, j, k)]);
    };

    auto cellDivergence = [&](int i, int j, int k) -> float {
        float uL = u[(std::size_t)idxU(i, j, k)] * faceWU(i, j, k);
        float uR = u[(std::size_t)idxU(i + 1, j, k)] * faceWU(i + 1, j, k);
        float vB = v[(std::size_t)idxV(i, j, k)] * faceWV(i, j, k);
        float vT = v[(std::size_t)idxV(i, j + 1, k)] * faceWV(i, j + 1, k);
        float wBk = w[(std::size_t)idxW(i, j, k)] * faceWW(i, j, k);
        float wFr = w[(std::size_t)idxW(i, j, k + 1)] * faceWW(i, j, k + 1);

        if (i - 1 >= 0 && solid[(std::size_t)idxCell(i - 1, j, k)]) uL = 0.0f;
        if (i + 1 < nx && solid[(std::size_t)idxCell(i + 1, j, k)]) uR = 0.0f;
        if (j - 1 >= 0 && solid[(std::size_t)idxCell(i, j - 1, k)]) vB = 0.0f;
        if (j + 1 < ny && solid[(std::size_t)idxCell(i, j + 1, k)]) vT = 0.0f;
        if (k - 1 >= 0 && solid[(std::size_t)idxCell(i, j, k - 1)]) wBk = 0.0f;
        if (k + 1 < nz && solid[(std::size_t)idxCell(i, j, k + 1)]) wFr = 0.0f;

        return (uR - uL + vT - vB + wFr - wBk) * invDx;
    };

    // Density projection source term (zero everywhere when disabled).  The
    // projected velocity then carries the divergence densityTarget instead of
    // zero, which moves crowded particles apart over the next advection.
    buildDensityTarget();
    // Emitter inflow (Water3D/water3d_emitter.h): the cells in front of an
    // opening receive the flux its faces prescribe (the divergence below sees
    // those solid faces as zero).
    if (!emitterBC.sourceCell.empty() && !projectionDensityOnly) addEmitterSources(densityTarget);
    // Ghost-fluid free surface: liquid fraction per cell (empty when off).
    buildGhostFluidDensity();
    const bool ghost = !ghostRho.empty();
    auto rhoAt = [&](int i, int j, int k) -> float {
        if (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz) return 0.0f;
        return ghostRho[(std::size_t)idxCell(i, j, k)];
    };

    for (int kz = 0; kz < nz; ++kz) {
        for (int jy = 0; jy < ny; ++jy) {
            for (int ix = 0; ix < nx; ++ix) {
                if (!isFluidCellGlobal(ix, jy, kz)) continue;
                preProjectionMaxDivergence = std::max(preProjectionMaxDivergence, std::fabs(cellDivergence(ix, jy, kz)));
            }
        }
    }

    auto labelFluidComponent = [&](int seedId, int componentId,
                                   int& minI, int& maxI,
                                   int& minJ, int& maxJ,
                                   int& minK, int& maxK) {
        pressureComponentQueue.clear();
        pressureComponentCells.clear();
        pressureComponentQueue.push_back(seedId);
        pressureComponentLabel[(std::size_t)seedId] = componentId;

        std::size_t head = 0;
        while (head < pressureComponentQueue.size()) {
            const int id = pressureComponentQueue[head++];
            pressureComponentCells.push_back(id);

            const int plane = nx * ny;
            const int k = id / plane;
            const int rem = id - k * plane;
            const int j = rem / nx;
            const int i = rem - j * nx;

            minI = std::min(minI, i);
            maxI = std::max(maxI, i);
            minJ = std::min(minJ, j);
            maxJ = std::max(maxJ, j);
            minK = std::min(minK, k);
            maxK = std::max(maxK, k);

            auto tryPush = [&](int ni, int nj, int nk, float faceW) {
                if (faceW <= 0.0f) return;
                if (ni < 0 || nj < 0 || nk < 0 || ni >= nx || nj >= ny || nk >= nz) return;
                const int nid = idxCell(ni, nj, nk);
                if (solid[(std::size_t)nid] || !liquid[(std::size_t)nid]) return;
                if (pressureComponentLabel[(std::size_t)nid] >= 0) return;
                pressureComponentLabel[(std::size_t)nid] = componentId;
                pressureComponentQueue.push_back(nid);
            };

            tryPush(i - 1, j, k, faceWU(i, j, k));
            tryPush(i + 1, j, k, faceWU(i + 1, j, k));
            tryPush(i, j - 1, k, faceWV(i, j, k));
            tryPush(i, j + 1, k, faceWV(i, j + 1, k));
            tryPush(i, j, k - 1, faceWW(i, j, k));
            tryPush(i, j, k + 1, faceWW(i, j, k + 1));
        }
    };

    float totalPressureMs = 0.0f;
    int totalPressureIterations = 0;
    int componentCount = 0;
    int activePressureCells = 0;
    int pressureNeighborLinks = 0;
    int pressureDirichletFaces = 0;

    for (int seedId = 0; seedId < cellCount; ++seedId) {
        if (solid[(std::size_t)seedId] || !liquid[(std::size_t)seedId]) continue;
        if (pressureComponentLabel[(std::size_t)seedId] >= 0) continue;

        int minI = nx;
        int maxI = -1;
        int minJ = ny;
        int maxJ = -1;
        int minK = nz;
        int maxK = -1;
        const int componentId = componentCount++;
        labelFluidComponent(seedId, componentId, minI, maxI, minJ, maxJ, minK, maxK);
        if (pressureComponentCells.empty()) continue;
        activePressureCells += (int)pressureComponentCells.size();

        const int i0 = std::max(0, minI - 1);
        const int i1 = std::min(nx, maxI + 2);
        const int j0 = std::max(0, minJ - 1);
        const int j1 = std::min(ny, maxJ + 2);
        const int k0 = std::max(0, minK - 1);
        const int k1 = std::min(nz, maxK + 2);

        const int sx = std::max(1, i1 - i0);
        const int sy = std::max(1, j1 - j0);
        const int sz = std::max(1, k1 - k0);
        const std::size_t subCount = (std::size_t)sx * (std::size_t)sy * (std::size_t)sz;
        const bool subOpenTop = params.openTop && (j1 >= ny);

        pressureRegion.ensureSize(subCount);
        if (ghost) {
            pressureRegion.rho.assign(subCount, 0.0f);
            for (int sk = 0; sk < sz; ++sk)
                for (int sj = 0; sj < sy; ++sj)
                    for (int si = 0; si < sx; ++si)
                        pressureRegion.rho[(std::size_t)(si + sx * (sj + sy * sk))] = rhoAt(i0 + si, j0 + sj, k0 + sk);
        }
        pressureRegion.i0 = i0;
        pressureRegion.i1 = i1;
        pressureRegion.j0 = j0;
        pressureRegion.j1 = j1;
        pressureRegion.k0 = k0;
        pressureRegion.k1 = k1;

        auto subIdx = [&](int i, int j, int k) -> int {
            return i + sx * (j + sy * k);
        };

        auto isAirNeighborComponent = [&](int ni, int nj, int nk, float faceW) -> bool {
            if (faceW <= 0.0f) return false;
            if (ni < 0 || nk < 0 || ni >= nx || nk >= nz) return false;
            if (nj < 0) return false;
            if (nj >= ny) return params.openTop;
            const int nid = idxCell(ni, nj, nk);
            return !solid[(std::size_t)nid] && pressureComponentLabel[(std::size_t)nid] != componentId;
        };

        bool hasDirichletReference = false;

        for (int sk = 0; sk < sz; ++sk) {
            const int gk = k0 + sk;
            for (int sj = 0; sj < sy; ++sj) {
                const int gj = j0 + sj;
                for (int si = 0; si < sx; ++si) {
                    const int gi = i0 + si;
                    const int gid = idxCell(gi, gj, gk);
                    const int sid = subIdx(si, sj, sk);

                    const bool isSolid = solid[(std::size_t)gid] != 0;
                    const bool isFluid = !isSolid && (pressureComponentLabel[(std::size_t)gid] == componentId);
                    pressureRegion.solid[(std::size_t)sid] = isSolid ? (uint8_t)1 : (uint8_t)0;
                    pressureRegion.fluid[(std::size_t)sid] = isFluid ? (uint8_t)1 : (uint8_t)0;

                    if (!isFluid) {
                        pressureRegion.rhs[(std::size_t)sid] = 0.0f;
                        pressureRegion.pressure[(std::size_t)sid] = 0.0f;
                        continue;
                    }

                    float warm = pressure[(std::size_t)gid];
                    if (!std::isfinite(warm)) warm = 0.0f;
                    pressureRegion.pressure[(std::size_t)sid] = warm;

                    const float divCell = cellDivergence(gi, gj, gk);
                    pressureRegion.rhs[(std::size_t)sid] = (densityTarget[(std::size_t)gid] - divCell) * invDt;

                    if (!hasDirichletReference) {
                        hasDirichletReference =
                            isAirNeighborComponent(gi - 1, gj, gk, faceWU(gi, gj, gk)) ||
                            isAirNeighborComponent(gi + 1, gj, gk, faceWU(gi + 1, gj, gk)) ||
                            isAirNeighborComponent(gi, gj - 1, gk, faceWV(gi, gj, gk)) ||
                            isAirNeighborComponent(gi, gj + 1, gk, faceWV(gi, gj + 1, gk)) ||
                            isAirNeighborComponent(gi, gj, gk - 1, faceWW(gi, gj, gk)) ||
                            isAirNeighborComponent(gi, gj, gk + 1, faceWW(gi, gj, gk + 1));
                    }
                }
            }
        }

        // Sub-box face weights (only built when cut faces exist).
        const std::vector<float>* subFaceU = nullptr;
        const std::vector<float>* subFaceV = nullptr;
        const std::vector<float>* subFaceW = nullptr;
        if (partial) {
            pressureRegion.faceOpenU.assign((std::size_t)(sx + 1) * (std::size_t)sy * (std::size_t)sz, 1.0f);
            pressureRegion.faceOpenV.assign((std::size_t)sx * (std::size_t)(sy + 1) * (std::size_t)sz, 1.0f);
            pressureRegion.faceOpenW.assign((std::size_t)sx * (std::size_t)sy * (std::size_t)(sz + 1), 1.0f);
            for (int sk = 0; sk < sz; ++sk) {
                for (int sj = 0; sj < sy; ++sj) {
                    for (int si = 0; si <= sx; ++si) {
                        const int gi = i0 + si;
                        if (gi > nx) continue;
                        pressureRegion.faceOpenU[(std::size_t)si + (std::size_t)(sx + 1) * ((std::size_t)sj + (std::size_t)sy * (std::size_t)sk)] =
                            faceWU(gi, j0 + sj, k0 + sk);
                    }
                }
            }
            for (int sk = 0; sk < sz; ++sk) {
                for (int sj = 0; sj <= sy; ++sj) {
                    const int gj = j0 + sj;
                    if (gj > ny) continue;
                    for (int si = 0; si < sx; ++si) {
                        pressureRegion.faceOpenV[(std::size_t)si + (std::size_t)sx * ((std::size_t)sj + (std::size_t)(sy + 1) * (std::size_t)sk)] =
                            faceWV(i0 + si, gj, k0 + sk);
                    }
                }
            }
            for (int sk = 0; sk <= sz; ++sk) {
                const int gk = k0 + sk;
                if (gk > nz) continue;
                for (int sj = 0; sj < sy; ++sj) {
                    for (int si = 0; si < sx; ++si) {
                        pressureRegion.faceOpenW[(std::size_t)si + (std::size_t)sx * ((std::size_t)sj + (std::size_t)sy * (std::size_t)sk)] =
                            faceWW(i0 + si, j0 + sj, gk);
                    }
                }
            }
            subFaceU = &pressureRegion.faceOpenU;
            subFaceV = &pressureRegion.faceOpenV;
            subFaceW = &pressureRegion.faceOpenW;
        }

        const auto solveStart = clock::now();

        pressurePoisson.configure(
            sx, sy, sz, dx,
            subOpenTop,
            pressureRegion.solid,
            pressureRegion.fluid,
            /*removeMeanForGauge=*/!hasDirichletReference,
            subFaceU, subFaceV, subFaceW,
            ghost ? &pressureRegion.rho : nullptr);
        pressurePoisson.setMGControls(
            std::max(1, params.pressureMGCoarseIters),
            std::max(0.0f, params.pressureMGRelativeTol));
        pressurePoisson.setMGSmoother(true, water3d_internal::clampf(params.pressureMGOmega, 0.1f, 1.95f));
        pressurePoisson.setMGKeepSurface(params.pressureMGKeepSurface);
        pressurePoisson.setFlexibleCG(params.pressureFlexibleCG);
        pressurePoisson.solveMG(
            pressureRegion.pressure,
            pressureRegion.rhs,
            std::max(1, params.pressureMGVCycles),
            effectivePressureTol(),   // 1/s, scaled with the box (Params::referenceBoxSize)
            projectionDt());
        const int componentIters = pressurePoisson.lastIterations();
        notePressureSolve(componentIters, componentIters >= std::max(1, params.pressureMGVCycles), false);   // review B9: ended at the cap

        const auto solveEnd = clock::now();
        totalPressureMs += std::chrono::duration<float, std::milli>(solveEnd - solveStart).count();
        totalPressureIterations += componentIters;

        for (int sk = 0; sk < sz; ++sk) {
            const int gk = k0 + sk;
            for (int sj = 0; sj < sy; ++sj) {
                const int gj = j0 + sj;
                for (int si = 0; si < sx; ++si) {
                    const int gi = i0 + si;
                    const int gid = idxCell(gi, gj, gk);
                    const int sid = subIdx(si, sj, sk);
                    if (pressureRegion.fluid[(std::size_t)sid]) {
                        pressureTmp[(std::size_t)gid] = pressureRegion.pressure[(std::size_t)sid];
                    }
                }
            }
        }
    }

    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i <= nx; ++i) {
                const bool leftFluid = (i - 1 >= 0) ? isFluidCellGlobal(i - 1, j, k) : false;
                const bool rightFluid = (i < nx) ? isFluidCellGlobal(i, j, k) : false;
                if (!leftFluid && !rightFluid) continue;
                const float coeff = faceWU(i, j, k);
                if (coeff <= 0.0f) ++pressureBlockedFaceCount;
                else {
                    ++pressureOpenFaceCount;
                    if (coeff < 0.9999f) ++pressureWeightedFaceCount;
                    if (leftFluid && rightFluid) ++pressureNeighborLinks;
                    else ++pressureDirichletFaces;
                }
            }
        }
    }
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j <= ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                const bool botFluid = (j - 1 >= 0) ? isFluidCellGlobal(i, j - 1, k) : false;
                const bool topFluid = (j < ny) ? isFluidCellGlobal(i, j, k) : false;
                if (!botFluid && !topFluid) continue;
                const float coeff = faceWV(i, j, k);
                if (coeff <= 0.0f) ++pressureBlockedFaceCount;
                else {
                    ++pressureOpenFaceCount;
                    if (coeff < 0.9999f) ++pressureWeightedFaceCount;
                    if (botFluid && topFluid) ++pressureNeighborLinks;
                    else ++pressureDirichletFaces;
                }
            }
        }
    }
    for (int k = 0; k <= nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                const bool backFluid = (k - 1 >= 0) ? isFluidCellGlobal(i, j, k - 1) : false;
                const bool frontFluid = (k < nz) ? isFluidCellGlobal(i, j, k) : false;
                if (!backFluid && !frontFluid) continue;
                const float coeff = faceWW(i, j, k);
                if (coeff <= 0.0f) ++pressureBlockedFaceCount;
                else {
                    ++pressureOpenFaceCount;
                    if (coeff < 0.9999f) ++pressureWeightedFaceCount;
                    if (backFluid && frontFluid) ++pressureNeighborLinks;
                    else ++pressureDirichletFaces;
                }
            }
        }
    }

    if (componentCount == 0) {
        std::fill(pressure.begin(), pressure.end(), 0.0f);
        lastPressureSolveMs = 0.0f;
        lastPressureIterations = 0;
        pressureRegion.previousBoxValid = false;
        return;
    }

    pressure.swap(pressureTmp);
    lastPressureSolveMs = totalPressureMs;
    lastPressureIterations = totalPressureIterations;
    pressureActiveCellCount = activePressureCells;
    pressureComponentCount = componentCount;
    pressureNeighborLinkCount = pressureNeighborLinks;
    pressureDirichletFaceCount = pressureDirichletFaces;
    pressureRegion.previousBoxValid = false;

    const float scale = projectionDt() / dx;

    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i <= nx; ++i) {
                const int id = idxU(i, j, k);
                const bool leftSolid = (i - 1 >= 0) ? isSolidCell(i - 1, j, k) : true;
                const bool rightSolid = (i < nx) ? isSolidCell(i, j, k) : true;
                if (leftSolid || rightSolid || faceWU(i, j, k) <= 0.0f) {
                    u[(std::size_t)id] = 0.0f;
                    continue;
                }

                const bool leftFluid = (i - 1 >= 0) ? isFluidCellGlobal(i - 1, j, k) : false;
                const bool rightFluid = (i < nx) ? isFluidCellGlobal(i, j, k) : false;
                if (!leftFluid && !rightFluid) continue;

                const float pL = leftFluid ? pressure[(std::size_t)idxCell(i - 1, j, k)] : 0.0f;
                const float pR = rightFluid ? pressure[(std::size_t)idxCell(i, j, k)] : 0.0f;
                float faceScale = scale;
                if (ghost && leftFluid != rightFluid) {
                    faceScale /= leftFluid ? water3d_internal::ghostFluidThetaFace(rhoAt(i - 1, j, k), rhoAt(i, j, k), faceWU(i, j, k))
                                           : water3d_internal::ghostFluidThetaFace(rhoAt(i, j, k), rhoAt(i - 1, j, k), faceWU(i, j, k));
                }
                u[(std::size_t)id] -= faceScale * (pR - pL);
            }
        }
    }

    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j <= ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                const int id = idxV(i, j, k);
                const bool botSolid = (j - 1 >= 0) ? isSolidCell(i, j - 1, k) : true;
                const bool topSolid = (j < ny) ? isSolidCell(i, j, k) : !params.openTop;
                if (botSolid || topSolid || faceWV(i, j, k) <= 0.0f) {
                    v[(std::size_t)id] = 0.0f;
                    continue;
                }

                const bool botFluid = (j - 1 >= 0) ? isFluidCellGlobal(i, j - 1, k) : false;
                const bool topFluid = (j < ny) ? isFluidCellGlobal(i, j, k) : false;
                if (!botFluid && !topFluid) continue;

                const float pB = botFluid ? pressure[(std::size_t)idxCell(i, j - 1, k)] : 0.0f;
                const float pT = topFluid ? pressure[(std::size_t)idxCell(i, j, k)] : 0.0f;
                float faceScale = scale;
                if (ghost && botFluid != topFluid) {
                    faceScale /= botFluid ? water3d_internal::ghostFluidThetaFace(rhoAt(i, j - 1, k), rhoAt(i, j, k), faceWV(i, j, k))
                                          : water3d_internal::ghostFluidThetaFace(rhoAt(i, j, k), rhoAt(i, j - 1, k), faceWV(i, j, k));
                }
                v[(std::size_t)id] -= faceScale * (pT - pB);
            }
        }
    }

    for (int k = 0; k <= nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                const int id = idxW(i, j, k);
                const bool backSolid = (k - 1 >= 0) ? isSolidCell(i, j, k - 1) : true;
                const bool frontSolid = (k < nz) ? isSolidCell(i, j, k) : true;
                if (backSolid || frontSolid || faceWW(i, j, k) <= 0.0f) {
                    w[(std::size_t)id] = 0.0f;
                    continue;
                }

                const bool backFluid = (k - 1 >= 0) ? isFluidCellGlobal(i, j, k - 1) : false;
                const bool frontFluid = (k < nz) ? isFluidCellGlobal(i, j, k) : false;
                if (!backFluid && !frontFluid) continue;

                const float pBk = backFluid ? pressure[(std::size_t)idxCell(i, j, k - 1)] : 0.0f;
                const float pFr = frontFluid ? pressure[(std::size_t)idxCell(i, j, k)] : 0.0f;
                float faceScale = scale;
                if (ghost && backFluid != frontFluid) {
                    faceScale /= backFluid ? water3d_internal::ghostFluidThetaFace(rhoAt(i, j, k - 1), rhoAt(i, j, k), faceWW(i, j, k))
                                           : water3d_internal::ghostFluidThetaFace(rhoAt(i, j, k), rhoAt(i, j, k - 1), faceWW(i, j, k));
                }
                w[(std::size_t)id] -= faceScale * (pFr - pBk);
            }
        }
    }

    applyBoundary();

    for (int kz = 0; kz < nz; ++kz) {
        for (int jy = 0; jy < ny; ++jy) {
            for (int ix = 0; ix < nx; ++ix) {
                if (!isFluidCellGlobal(ix, jy, kz)) continue;
                const float target = densityTarget[(std::size_t)idxCell(ix, jy, kz)];
                postProjectionMaxDivergence = std::max(postProjectionMaxDivergence,
                                                       std::fabs(cellDivergence(ix, jy, kz) - target));
            }
        }
    }
    // max |r| in divergence / dt units (1/s^2), as Stats::pressureResidual documents it and as the card reports it
    // (2026-12-04, bug scan P2-N2: this was the divergence itself, 1/s, so a CPU run's number was 1 / dt = 200-800 times
    // smaller than the card's for the same field; the parked two-phase step keeps its own line)
    lastPressureResidual = postProjectionMaxDivergence / std::max(1.0e-8f, projectionDt());
}

// Ghost-fluid liquid fraction per cell from the particle mass splat; empty
// when the ghost-fluid surface is off.  Mirrors liquidFractionKernel.
inline void MACWater3D::buildGhostFluidDensity() {
    if (!params.ghostFluidSurface || params.particlesPerCell <= 0) {
        ghostRho.clear();
        return;
    }
    splatParticleMass(ghostRho);
    const float invPpc = 1.0f / (float)std::max(1, params.particlesPerCell);
    if (!cellOpenFrac.empty()) {
        // a cut cell holds particles in its open part only (plan row 5)
        for (std::size_t id = 0; id < ghostRho.size(); ++id)
            ghostRho[id] = water3d_internal::clamp01(ghostRho[id] * invPpc / std::max(0.05f, cellOpenFrac[id]));
        return;
    }
    for (float& value : ghostRho) value = water3d_internal::clamp01(value * invPpc);
}

// Density projection source term (Params::densityProjection): the target
// divergence per cell in 1/s from the particle number density at the current
// positions, zero everywhere when the projection is off.  Mirrors the CUDA
// kernels densityFromCountsKernel / blurDensityAxisKernel / densityTargetKernel.
inline void MACWater3D::buildDensityTarget() {
    const int cellCount = nx * ny * nz;
    if ((int)densityTarget.size() != cellCount) densityTarget.assign((std::size_t)cellCount, 0.0f);
    else std::fill(densityTarget.begin(), densityTarget.end(), 0.0f);
    maxDensityError = 0.0f;
    meanDensityError = 0.0f;
    if (!params.densityProjection || params.particlesPerCell <= 0 || cellCount <= 0) return;
    if (densityTargetSuppressed) return;   // Params::densityCorrectsPositions: the plain projection

    buildReseedCounts();   // particle counts at the current positions
    if ((int)densityNum.size() != cellCount) densityNum.resize((std::size_t)cellCount);
    if ((int)densityDen.size() != cellCount) densityDen.resize((std::size_t)cellCount);
    if ((int)densityScratch.size() != cellCount) densityScratch.resize((std::size_t)cellCount);

    // Surface cells (a liquid cell with an air neighbour) are partially
    // filled by nature; they are left out of the estimate like air, so the
    // blur never reads their low count as a deficit of the cells below and
    // the projection only acts from one cell under the surface downwards.
    const float invPpc = 1.0f / (float)std::max(1, params.particlesPerCell);
    auto airAt = [&](int i, int j, int k) -> bool {
        if (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz) return false;
        const int id = idxCell(i, j, k);
        return solid[(std::size_t)id] == 0 && liquid[(std::size_t)id] == 0;
    };
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                const int id = idxCell(i, j, k);
                bool liq = liquid[(std::size_t)id] != 0 && solid[(std::size_t)id] == 0;
                if (liq && (airAt(i - 1, j, k) || airAt(i + 1, j, k) || airAt(i, j - 1, k) ||
                            airAt(i, j + 1, k) || airAt(i, j, k - 1) || airAt(i, j, k + 1))) {
                    liq = false;
                }
                densityNum[(std::size_t)id] = liq ? (float)reseedCounts[(std::size_t)id] * invPpc : 0.0f;
                // a cut cell (SDF solid) can hold its open volume's share only
                densityDen[(std::size_t)id] = liq ? cellOpenAt(id) : 0.0f;
            }
        }
    }
    auto blur3 = [&](std::vector<float>& f) {
        water3d_internal::blurTriangular5Axis(f.data(), densityScratch.data(), solid.data(), nx, ny, nz, 0);
        water3d_internal::blurTriangular5Axis(densityScratch.data(), f.data(), solid.data(), nx, ny, nz, 1);
        water3d_internal::blurTriangular5Axis(f.data(), densityScratch.data(), solid.data(), nx, ny, nz, 2);
        f.swap(densityScratch);
    };
    blur3(densityNum);
    blur3(densityDen);
    // SDF solids: the liquid's share of the open space around each cell
    // (water3d_common.h, densityTargetDivergence: fullFraction)
    const bool cutCells = !cellOpenFrac.empty();
    if (cutCells) {
        if ((int)densityOpenAll.size() != cellCount) densityOpenAll.resize((std::size_t)cellCount);
        for (int id = 0; id < cellCount; ++id) densityOpenAll[(std::size_t)id] = solid[(std::size_t)id] ? 0.0f : cellOpenFrac[(std::size_t)id];
        blur3(densityOpenAll);
    }
    auto fullAt = [&](int id) -> float {
        const float den = densityDen[(std::size_t)id];
        if (!cutCells) return den;
        const float all = densityOpenAll[(std::size_t)id];
        return (all > 1.0e-6f) ? std::min(1.0f, den / all) : 0.0f;
    };

    // Relaxation time scaled with the box (Params::referenceBoxSize).
    const float tau = std::max(effectiveDensityRelaxTime(), 4.0f * std::max(1.0e-8f, dt));
    const float invTau = 1.0f / tau;
    const float deadBand = std::max(0.0f, params.densityDeadBand);
    const float maxErr = std::max(0.0f, params.densityMaxError);

    // Mean error over interior cells (mirrors densityMeanKernel).
    double meanSum = 0.0;
    int meanCount = 0;
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            const bool surfaceRow = params.openTop && (j == ny - 1);
            if (surfaceRow) continue;
            for (int i = 0; i < nx; ++i) {
                const int id = idxCell(i, j, k);
                if (solid[(std::size_t)id] || !liquid[(std::size_t)id]) continue;
                const float frac = densityDen[(std::size_t)id];
                if (fullAt(id) <= 0.999f) continue;
                meanSum += (double)(densityNum[(std::size_t)id] / frac - 1.0f);
                ++meanCount;
            }
        }
    }
    const float meanMeasured = (meanCount > 0) ? (float)(meanSum / (double)meanCount) : 0.0f;
    meanDensityError = meanMeasured;
    // Params::densityMeanWithOutlet off (default): with an outlet only the part
    // of the mean beyond +-densityMeanOutletBand (mirrors densityTargetKernel's
    // meanBand).
    const bool banded = !params.densityMeanWithOutlet && params.outletPlusX && !params.twoPhase;
    const float meanErr = banded ? water3d_internal::softThreshold(meanMeasured, params.densityMeanOutletBand) : meanMeasured;

    // Params::inflowParticlesToFace: the cells just behind an inflow face are
    // treated like surface cells (water3d_common.h, kInflowNearBit).
    const uint8_t* inflowNear = inflowSideMask.empty() ? nullptr : inflowSideMask.data();
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            // The open top is a free surface the blur cannot see (no cells above).
            const bool topRow = params.openTop && (j == ny - 1);
            for (int i = 0; i < nx; ++i) {
                const int id = idxCell(i, j, k);
                if (solid[(std::size_t)id] || !liquid[(std::size_t)id]) continue;
                const bool surfaceRow = topRow || (inflowNear != nullptr && (inflowNear[(std::size_t)id] & water3d_internal::kInflowNearBit) != 0);
                float rawErr = 0.0f;
                // The solve's divergence of a cell is its face fluxes over the
                // WHOLE cell's volume; the liquid of a cut cell fills its open
                // part only, so a relative expansion rate D of that liquid is
                // D x open volume there.  Without the factor a sliver cell
                // (3 % open) pushed 30 times the volume it holds through its
                // small faces (audit of 2026-11-19).
                densityTarget[(std::size_t)id] = cellOpenAt(id) * water3d_internal::densityTargetDivergence(
                    densityNum[(std::size_t)id], densityDen[(std::size_t)id], fullAt(id), surfaceRow,
                    deadBand, maxErr, invTau, meanErr, rawErr);
                maxDensityError = std::max(maxDensityError, rawErr);
            }
        }
    }
}
