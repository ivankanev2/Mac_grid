#pragma once

#include "water3d_common.h"
#include "water3d_cuda_backend.h"

#include <algorithm>

inline float water3dFaceOpenClamped(const std::vector<float>& faceOpen, int idx) {
    if (idx < 0 || (std::size_t)idx >= faceOpen.size()) return 1.0f;
    return water3d_internal::faceOpenCoeff(faceOpen[(std::size_t)idx]);
}

inline void MACWater3D::rebuildBorderSolids() {
    const int cellCount = nx * ny * nz;
    if ((int)solidUser.size() != cellCount) {
        solidUser.assign((std::size_t)cellCount, (uint8_t)0);
    }

    solid = solidUser;
    // Nozzle bodies of the emitters (MACWater3D::EmitterSpec::inflowBoundary).
    if (solidEmitter.size() == solid.size()) {
        for (std::size_t id = 0; id < solid.size(); ++id) if (solidEmitter[id]) solid[id] = (uint8_t)1;
    }
    // Cells the SDF solids cover completely (Water3D/water3d_solid_sdf.h).
    if (solidSdf.size() == solid.size()) {
        for (std::size_t id = 0; id < solid.size(); ++id) if (solidSdf[id]) solid[id] = (uint8_t)1;
    }

    const int maxBt = std::max(1, (std::min({nx, ny, nz}) / 2) - 1);
    const int bt = water3d_internal::clampi(params.borderThickness, 1, maxBt);

    auto setSolid = [&](int i, int j, int k) {
        if (i < 0 || i >= nx || j < 0 || j >= ny || k < 0 || k >= nz) return;
        solid[(std::size_t)idxCell(i, j, k)] = (uint8_t)1;
    };

    // Params::outletPlusX: the wall at x max is open inside the cross-section
    // (the y and z walls below close its edges).
    const bool outletX = params.outletPlusX && !params.twoPhase;
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int t = 0; t < bt; ++t) {
                setSolid(t, j, k);
                if (!outletX) setSolid(nx - 1 - t, j, k);
            }
        }
    }

    for (int k = 0; k < nz; ++k) {
        for (int i = 0; i < nx; ++i) {
            for (int t = 0; t < bt; ++t) {
                setSolid(i, t, k);
                if (!params.openTop) setSolid(i, ny - 1 - t, k);
            }
        }
    }

    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            for (int t = 0; t < bt; ++t) {
                setSolid(i, j, t);
                setSolid(i, j, nz - 1 - t);
            }
        }
    }

    for (int id = 0; id < cellCount; ++id) {
        if (!solid[(std::size_t)id]) continue;
        if ((int)liquid.size() == cellCount) liquid[(std::size_t)id] = 0;
        if ((int)water.size() == cellCount) water[(std::size_t)id] = 0.0f;
    }

    diffusionStencilDirty = true;
    topologyDirty = false;
}

// True when any face carries a partial open fraction, i.e. pipe/cut-cell
// geometry is present.  Lets the plain box case skip per-face work.
inline bool MACWater3D::nearWallFaceCheckNeeded() const {
    return partialFacesPresent;
}

inline void MACWater3D::refreshPartialFaceFlag() {
    partialFacesPresent = false;
    auto scan = [&](const std::vector<float>& faces) {
        for (float f : faces) {
            if (f < 0.9999f) { partialFacesPresent = true; return; }
        }
    };
    scan(uFaceOpen);
    if (!partialFacesPresent) scan(vFaceOpen);
    if (!partialFacesPresent) scan(wFaceOpen);
}

// Velocity boundary conditions on the grid: faces touching a solid cell, a
// closed domain wall, or a fully closed cut face are set to zero.  Partially
// open faces keep their fluid velocity; their reduced area enters through the
// face weights of the pressure operator instead of by repeatedly scaling the
// velocity (which previously compounded on every call).
// Free-slip walls: only the no-penetration faces, faces deep inside solids
// and closed cut faces are held at zero (water3d_internal::classifyFace).
// Faces running along a wall keep the velocity the extrapolation gave them.
inline void MACWater3D::applyBoundary() {
    // Faces the SDF solids close are not zeroed here: they carry the
    // extrapolated tangential velocity (constrainSolidFaces).
    const bool partial = partialFacesPresent && !sdfSolidsPresent;
    auto solidAt = [&](int i, int j, int k) { return isSolidCell(i, j, k); };

    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i <= nx; ++i) {
                const int faceId = idxU(i, j, k);
                const bool closed = partial && (water3dFaceOpenClamped(uFaceOpen, faceId) <= 0.0f);
                if (sdfClosedFace(uFaceOpen, faceId)) {   // SDF solids: constrained, not held, except on a box wall's plane (Params::solidBoxFacesHeld)
                    if (boxPlaneFaceHeld(0, i, j, k)) u[(std::size_t)faceId] = 0.0f;
                    continue;
                }
                if (closed || water3d_internal::faceHeldAtZero(
                        water3d_internal::classifyFace(0, i, j, k, nx, ny, nz, params.openTop, solidAt), params.freeSlipWalls)) {
                    u[(std::size_t)faceId] = 0.0f;
                }
            }
        }
    }

    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j <= ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                const int faceId = idxV(i, j, k);
                const bool closed = partial && (water3dFaceOpenClamped(vFaceOpen, faceId) <= 0.0f);
                if (sdfClosedFace(vFaceOpen, faceId)) {
                    if (boxPlaneFaceHeld(1, i, j, k)) v[(std::size_t)faceId] = 0.0f;
                    continue;
                }
                if (closed || water3d_internal::faceHeldAtZero(
                        water3d_internal::classifyFace(1, i, j, k, nx, ny, nz, params.openTop, solidAt), params.freeSlipWalls)) {
                    v[(std::size_t)faceId] = 0.0f;
                }
            }
        }
    }

    for (int k = 0; k <= nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                const int faceId = idxW(i, j, k);
                const bool closed = partial && (water3dFaceOpenClamped(wFaceOpen, faceId) <= 0.0f);
                if (sdfClosedFace(wFaceOpen, faceId)) {
                    if (boxPlaneFaceHeld(2, i, j, k)) w[(std::size_t)faceId] = 0.0f;
                    continue;
                }
                if (closed || water3d_internal::faceHeldAtZero(
                        water3d_internal::classifyFace(2, i, j, k, nx, ny, nz, params.openTop, solidAt), params.freeSlipWalls)) {
                    w[(std::size_t)faceId] = 0.0f;
                }
            }
        }
    }
    // Inflow faces of the emitters carry their prescribed velocity.  Not in the density correction's solve
    // (solveDensityCorrection: u, v, w are then the CORRECTION field, whose inflow faces are 0, as the card's are).
    // Before 2026-12-04 the CPU wrote the inflow velocity into the correction field too, and with
    // Params::densityCorrectsPositions every particle within a cell of an inflow face was moved by up to one extra
    // inflow step per step (review G, difference 8; MACWater3D::correctionKeepsInflowFaces gives that back for the test).
    if (!emitterBC.faceIndex.empty() && !(projectionDensityOnly && !correctionKeepsInflowFaces)) applyEmitterFaces(u, v, w);
}
