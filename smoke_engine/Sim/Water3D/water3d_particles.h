#pragma once

#include "water3d_common.h"
#include "water3d_cuda_backend.h"
#include "../chunk_worker_pool.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <vector>

inline void MACWater3D::removeParticlesInSolids() {
    if (particles.empty()) return;

    const int maxRad = 2;

    std::size_t write = 0;
    for (std::size_t read = 0; read < particles.size(); ++read) {
        Particle p = particles[read];

        int i = water3d_internal::clampi((int)std::floor(p.x / dx), 0, nx - 1);
        int j = water3d_internal::clampi((int)std::floor(p.y / dx), 0, ny - 1);
        int k = water3d_internal::clampi((int)std::floor(p.z / dx), 0, nz - 1);

        if (!solid[(std::size_t)idxCell(i, j, k)]) {
            particles[write++] = p;
            continue;
        }

        bool found = false;
        int bestI = i;
        int bestJ = j;
        int bestK = k;
        float bestD2 = 1e30f;

        for (int rad = 1; rad <= maxRad && !found; ++rad) {
            for (int dk = -rad; dk <= rad; ++dk) {
                for (int dj = -rad; dj <= rad; ++dj) {
                    for (int di = -rad; di <= rad; ++di) {
                        const int ii = water3d_internal::clampi(i + di, 0, nx - 1);
                        const int jj = water3d_internal::clampi(j + dj, 0, ny - 1);
                        const int kk = water3d_internal::clampi(k + dk, 0, nz - 1);
                        const int id = idxCell(ii, jj, kk);
                        if (solid[(std::size_t)id]) continue;

                        const float dx0 = (float)(ii - i);
                        const float dy0 = (float)(jj - j);
                        const float dz0 = (float)(kk - k);
                        const float d2 = dx0 * dx0 + dy0 * dy0 + dz0 * dz0;
                        if (d2 < bestD2) {
                            bestD2 = d2;
                            bestI = ii;
                            bestJ = jj;
                            bestK = kk;
                            found = true;
                        }
                    }
                }
            }
        }

        if (!found) continue;

        p.x = (bestI + 0.5f) * dx;
        p.y = (bestJ + 0.5f) * dx;
        p.z = (bestK + 0.5f) * dx;
        p.u = 0.0f;
        p.v = 0.0f;
        p.w = 0.0f;
        p.c00 = p.c01 = p.c02 = 0.0f;
        p.c10 = p.c11 = p.c12 = 0.0f;
        p.c20 = p.c21 = p.c22 = 0.0f;

        particles[write++] = p;
    }

    particles.resize(write);
}

inline void MACWater3D::enforceParticleBounds() {
    const int maxBt = std::max(1, (std::min({nx, ny, nz}) / 2) - 1);
    const int bt = water3d_internal::clampi(params.borderThickness, 1, maxBt);

    const float minX = (bt + 0.5f) * dx;
    const float maxX = (nx - bt - 0.5f) * dx;
    const float minY = (bt + 0.5f) * dx;
    const float maxY = (ny - bt - 0.5f) * dx;   // closed top only
    const float topY = (float)ny * dx;          // open top: particles beyond it leave
    const float minZ = (bt + 0.5f) * dx;
    const float maxZ = (nz - bt - 0.5f) * dx;

    // With an open top the pressure solve lets liquid flow out, so particles
    // that cross the top are removed instead of being pinned to the ceiling
    // (pinning them made the transfers blow up).  Mirrors enforceParticleBoundsDev.
    // Params::outletPlusX: a particle that reaches the outlet cells leaves too.
    const bool outletX = params.outletPlusX && !params.twoPhase;
    const float outX = (float)(nx - bt) * dx;
    std::size_t write = 0;
    int left = 0;   // liquid particles that left (the injected mass); air is not counted
    // Params::inflowParticlesToFace: in front of an inflow face on the border
    // the bound on that side is the face itself (mirrors enforceParticleBoundsDev).
    const uint8_t* inflow = inflowSideMask.empty() ? nullptr : inflowSideMask.data();
    for (std::size_t read = 0; read < particles.size(); ++read) {
        Particle p = particles[read];
        float loX = minX, hiX = maxX, loY = minY, hiY = maxY, loZ = minZ, hiZ = maxZ;
        if (inflow != nullptr) {
            const unsigned bits = inflow[(std::size_t)idxCell(water3d_internal::inflowCellAxis(p.x, dx, bt, nx),
                                                              water3d_internal::inflowCellAxis(p.y, dx, bt, ny),
                                                              water3d_internal::inflowCellAxis(p.z, dx, bt, nz))];
            water3d_internal::inflowAxisBounds(bits, 0, bt, nx, dx, loX, hiX);
            water3d_internal::inflowAxisBounds(bits, 1, bt, ny, dx, loY, hiY);
            water3d_internal::inflowAxisBounds(bits, 2, bt, nz, dx, loZ, hiZ);
        }
        if (p.x < loX) { p.x = loX; if (p.u < 0.0f) p.u = 0.0f; }
        if (outletX) {   // no wall at x max; a particle past the outlet plane has left
            if (p.x >= outX) { if (p.phase != kPhaseAir) { ++left; inkLeft[0] += p.ink0; inkLeft[1] += p.ink1; } continue; }
        } else if (p.x > hiX) {
            p.x = hiX; if (p.u > 0.0f) p.u = 0.0f;
        }
        if (p.y < loY) { p.y = loY; if (p.v < 0.0f) p.v = 0.0f; }
        if (params.openTop) {
            if (p.y >= topY) { if (p.phase != kPhaseAir) { ++left; inkLeft[0] += p.ink0; inkLeft[1] += p.ink1; } continue; }
        } else if (p.y > hiY) {
            p.y = hiY; if (p.v > 0.0f) p.v = 0.0f;
        }
        if (p.z < loZ) { p.z = loZ; if (p.w < 0.0f) p.w = 0.0f; }
        if (p.z > hiZ) { p.z = hiZ; if (p.w > 0.0f) p.w = 0.0f; }
        particles[write++] = p;
    }
    particles.resize(write);
    if (left > 0) {
        particlesLeftDomain += left;
        if (desiredMass >= 0.0f) desiredMass = std::max(0.0f, desiredMass - (float)left);
    }
}

inline void MACWater3D::applyExternalForces() {
    const bool liquidSlivers = params.twoPhase && params.twoPhasePhaseCoefficients && faceFracV.size() == v.size();
    // Params::pressureReflection r: the grid adds dt g / (1 + r), the reflection hands the particles the rest.
    const float reflectG = pressureReflectionInUse();
    const float dtGravity = (reflectG > 0.0f) ? dt * params.gravity / (1.0f + reflectG) : dt * params.gravity;
    if (params.gravity != 0.0f) {
        for (int k = 0; k < nz; ++k) {
            for (int j = 0; j <= ny; ++j) {
                for (int i = 0; i < nx; ++i) {
                    const bool lowerLiquid =
                        (j > 0) &&
                        liquid[(std::size_t)idxCell(i, j - 1, k)] &&
                        !solid[(std::size_t)idxCell(i, j - 1, k)];
                    const bool upperLiquid =
                        (j < ny) &&
                        liquid[(std::size_t)idxCell(i, j, k)] &&
                        !solid[(std::size_t)idxCell(i, j, k)];
                    // Two-phase with per-phase coefficients: the liquid part of a
                    // face between two air cells is liquid too and falls like it
                    // (Params::twoPhasePhaseCoefficients).
                    const bool liquidSliver = liquidSlivers && faceFracV[(std::size_t)idxV(i, j, k)] > 0.0f;
                    if (!(lowerLiquid || upperLiquid || liquidSliver)) continue;

                    if (j == 0) continue;
                    if (j == ny) {
                        if (!params.openTop || !lowerLiquid) continue;
                    } else {
                        const bool botSolid = solid[(std::size_t)idxCell(i, j - 1, k)] != 0;
                        const bool topSolid = solid[(std::size_t)idxCell(i, j, k)] != 0;
                        if (botSolid || topSolid) continue;
                    }

                    v[(std::size_t)idxV(i, j, k)] += dtGravity;
                }
            }
        }
    }

    // Two-phase: gravity acts on the air field too (every face between two
    // open cells, plus the open top), which is where buoyancy comes from.
    if (params.twoPhase && params.gravity != 0.0f && vA.size() == v.size()) {
        for (int k = 0; k < nz; ++k) {
            for (int j = 1; j <= ny; ++j) {
                for (int i = 0; i < nx; ++i) {
                    const bool lowerOpen = !solid[(std::size_t)idxCell(i, j - 1, k)];
                    if (!lowerOpen) continue;
                    if (j == ny) {
                        if (!params.openTop) continue;
                    } else if (solid[(std::size_t)idxCell(i, j, k)]) {
                        continue;
                    }
                    vA[(std::size_t)idxV(i, j, k)] += dt * params.gravity;
                }
            }
        }
    }

    if (params.velDamping > 0.0f) {
        const float damp = std::exp(-params.velDamping * dt);
        for (float& value : u) value *= damp;
        for (float& value : v) value *= damp;
        for (float& value : w) value *= damp;
        if (params.twoPhase) {
            for (float& value : uA) value *= damp;
            for (float& value : vA) value *= damp;
            for (float& value : wA) value *= damp;
        }
    }
}

// RK2 (midpoint) position update through the projected grid velocity field.
// The particle's own velocity (set by gridToParticles) is kept: overwriting it
// with the grid sample would silently turn FLIP/APIC into plain PIC.
inline void MACWater3D::advectParticles() {
    particlesNearWallCount = 0;
    particlesInsideWallCount = 0;
    if (particles.empty()) return;

    const float domainX = nx * dx;
    const float domainY = ny * dx;
    const float domainZ = nz * dx;

    auto faceOpenAt = [&](const std::vector<float>& faceOpen, int idx) {
        if (idx < 0 || (std::size_t)idx >= faceOpen.size()) return 1.0f;
        return water3d_internal::faceOpenCoeff(faceOpen[(std::size_t)idx]);
    };

    auto minFaceOpenAt = [&](float x, float y, float z) {
        if (nx <= 0 || ny <= 0 || nz <= 0 || dx <= 0.0f) return 1.0f;
        const int i = water3d_internal::clampi((int)std::floor(x / dx), 0, nx - 1);
        const int j = water3d_internal::clampi((int)std::floor(y / dx), 0, ny - 1);
        const int k = water3d_internal::clampi((int)std::floor(z / dx), 0, nz - 1);
        float minOpen = 1.0f;
        minOpen = std::min(minOpen, faceOpenAt(uFaceOpen, idxU(i, j, k)));
        minOpen = std::min(minOpen, faceOpenAt(uFaceOpen, idxU(i + 1, j, k)));
        minOpen = std::min(minOpen, faceOpenAt(vFaceOpen, idxV(i, j, k)));
        minOpen = std::min(minOpen, faceOpenAt(vFaceOpen, idxV(i, j + 1, k)));
        minOpen = std::min(minOpen, faceOpenAt(wFaceOpen, idxW(i, j, k)));
        minOpen = std::min(minOpen, faceOpenAt(wFaceOpen, idxW(i, j, k + 1)));
        return minOpen;
    };

    // Legacy device for externally set face fractions (scales the velocity of
    // particles near closed faces); SDF solids push particles out instead.
    const bool anyPartialFaces = nearWallFaceCheckNeeded() && !sdfSolidsPresent;
    // Two-phase: air particles move through the air field.
    const bool twoPhaseFields = params.twoPhase && uA.size() == u.size();

    std::atomic<int> nearWall{0};
    std::atomic<int> insideWall{0};
    // SDF solids (plan row 5): each particle is pushed out right after its
    // move, back along its path (pushParticleOutOfSolid; the CUDA pass too).
    const bool sdfPush = sdfSolidsPresent && !solidPhiNode.empty() && !solidTest.noPush;
    std::atomic<int> sdfPushed{0};
    std::atomic<float> moveMaxSq{0.0f};   // Stats::maxParticleMoveSpeed (2026-12-03)
    const bool densCorr = densityCorrectionReady && !twoPhaseFields && corrU.size() == u.size();

    auto advectRange = [&](int begin, int end) {
        int localNear = 0;
        int localInside = 0;
        int localPushed = 0;
        float localMoveSq = 0.0f;
        for (int pi = begin; pi < end; ++pi) {
            Particle& p = particles[(std::size_t)pi];
            const bool air = twoPhaseFields && p.phase == kPhaseAir;
            const std::vector<float>& fu = air ? uA : u;
            const std::vector<float>& fv = air ? vA : v;
            const std::vector<float>& fw = air ? wA : w;
            float u1, v1, w1;
            velAt(p.x, p.y, p.z, fu, fv, fw, u1, v1, w1);

            const float midX = water3d_internal::clampf(p.x + 0.5f * dt * u1, 0.0f, domainX);
            const float midY = water3d_internal::clampf(p.y + 0.5f * dt * v1, 0.0f, domainY);
            const float midZ = water3d_internal::clampf(p.z + 0.5f * dt * w1, 0.0f, domainZ);

            float u2, v2, w2;
            velAt(midX, midY, midZ, fu, fv, fw, u2, v2, w2);
            if (!air) { const float m2 = u2 * u2 + v2 * v2 + w2 * w2; if (m2 > localMoveSq) localMoveSq = m2; }   // the flow's move (no relocation)

            const float start[3] = {p.x, p.y, p.z};
            if (densCorr) {
                // Params::densityCorrectsPositions: the density correction moves the particle; it is a relocation,
                // not a flow, so the particle takes the velocity its own affine field has at the new place
                float cu, cv, cw;
                velAt(p.x, p.y, p.z, corrU, corrV, corrW, cu, cv, cw);
                u2 += cu; v2 += cv; w2 += cw;
                const float sx = dt * cu, sy = dt * cv, sz = dt * cw;
                p.u += p.c00 * sx + p.c01 * sy + p.c02 * sz;
                p.v += p.c10 * sx + p.c11 * sy + p.c12 * sz;
                p.w += p.c20 * sx + p.c21 * sy + p.c22 * sz;
            }
            p.x += dt * u2;
            p.y += dt * v2;
            p.z += dt * w2;
            if (sdfPush && pushParticleOutOfSolid(p, solidTest.noPath ? nullptr : start)) ++localPushed;

            if (anyPartialFaces) {
                const float minOpen = minFaceOpenAt(p.x, p.y, p.z);
                if (minOpen < 0.35f) {
                    ++localNear;
                    const float scale = water3d_internal::clampf(minOpen / 0.35f, 0.0f, 1.0f);
                    p.u *= scale;
                    p.v *= scale;
                    p.w *= scale;
                }
            }

            const int ci = water3d_internal::clampi((int)std::floor(p.x / dx), 0, nx - 1);
            const int cj = water3d_internal::clampi((int)std::floor(p.y / dx), 0, ny - 1);
            const int ck = water3d_internal::clampi((int)std::floor(p.z / dx), 0, nz - 1);
            if (solid[(std::size_t)idxCell(ci, cj, ck)]) {
                ++localInside;
            }

            p.age += dt;
        }
        nearWall.fetch_add(localNear, std::memory_order_relaxed);
        insideWall.fetch_add(localInside, std::memory_order_relaxed);
        sdfPushed.fetch_add(localPushed, std::memory_order_relaxed);
        float seen = moveMaxSq.load(std::memory_order_relaxed);
        while (localMoveSq > seen && !moveMaxSq.compare_exchange_weak(seen, localMoveSq, std::memory_order_relaxed)) {}
    };

    const bool parallelParticles = (sharedChunkWorkerPool().maxWorkers() > 1) && (particles.size() >= 4096u);
    if (parallelParticles) {
        sharedChunkWorkerPool().parallelFor((int)particles.size(), 256, advectRange);
    } else {
        advectRange(0, (int)particles.size());
    }

    particlesNearWallCount = nearWall.load();
    particlesInsideWallCount = insideWall.load();
    if (sdfPush) solidPushedLastStep = sdfPushed.load();
    stepMaxMoveSq = moveMaxSq.load();
}

inline void MACWater3D::applyDissipation() {
    const float diss = water3d_internal::clamp01(params.waterDissipation);
    if (diss >= 0.999999f) return;

    const std::size_t before = particles.size();
    const float dtRef = effectiveDissipationRefTime();   // 20 ms in the reference box (Params::referenceBoxSize)
    const float keepProb = std::pow(diss, dt / std::max(1e-6f, dtRef));

    std::size_t write = 0;
    uint32_t seed = (uint32_t)(stepCounter * 9781 + 17);
    for (std::size_t read = 0; read < particles.size(); ++read) {
        // Dissipation removes liquid only; air particles are kept (same
        // random sequence as before, so single-phase runs are unchanged).
        const bool keep = (water3d_internal::rand01(seed) <= keepProb);
        if (keep || particles[read].phase == kPhaseAir) {
            particles[write++] = particles[read];
        }
    }
    particles.resize(write);

    if (desiredMass >= 0.0f) {
        const std::size_t after = particles.size();
        const std::size_t removed = (before > after) ? (before - after) : 0;
        desiredMass = std::max(0.0f, desiredMass - (float)removed);
    }
}

// Counts particles per cell and flags interior cells: occupied cells whose six
// face neighbours are all occupied, solid, or outside the grid.  Only interior
// cells are reseeded or thinned, so the free surface is never modified.
inline void MACWater3D::buildReseedCounts() {
    const int cellCount = nx * ny * nz;
    if ((int)reseedCounts.size() != cellCount) reseedCounts.assign((std::size_t)cellCount, 0);
    if ((int)reseedOccupied.size() != cellCount) reseedOccupied.assign((std::size_t)cellCount, (uint8_t)0);
    if ((int)reseedRegion.size() != cellCount) reseedRegion.assign((std::size_t)cellCount, (uint8_t)0);
    if ((int)reseedCountsAir.size() != cellCount) reseedCountsAir.assign((std::size_t)cellCount, 0);
    std::fill(reseedCounts.begin(), reseedCounts.end(), 0);
    std::fill(reseedOccupied.begin(), reseedOccupied.end(), (uint8_t)0);
    std::fill(reseedRegion.begin(), reseedRegion.end(), (uint8_t)0);
    std::fill(reseedCountsAir.begin(), reseedCountsAir.end(), 0);

    // The counts and the occupancy describe the liquid; air particles
    // (two-phase mode) are counted separately.
    for (const Particle& p : particles) {
        int i = water3d_internal::clampi((int)std::floor(p.x / dx), 0, nx - 1);
        int j = water3d_internal::clampi((int)std::floor(p.y / dx), 0, ny - 1);
        int k = water3d_internal::clampi((int)std::floor(p.z / dx), 0, nz - 1);
        const int id = idxCell(i, j, k);
        if (solid[(std::size_t)id]) continue;
        if (p.phase == kPhaseAir) { reseedCountsAir[(std::size_t)id]++; continue; }
        reseedCounts[(std::size_t)id]++;
        reseedOccupied[(std::size_t)id] = (uint8_t)1;
    }

    // A neighbour an SDF solid cuts closes the cell like a solid one: cut
    // cells hold few particles and are often empty, and a whole cell beside
    // one then never counted as interior, was never topped up and ran empty
    // (the row of cells along a wall held the zero-pressure holes that were
    // left after a pour, audit of 2026-11-19).
    auto closed = [&](int i, int j, int k) -> bool {
        if (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz) return true;
        const int id = idxCell(i, j, k);
        return solid[(std::size_t)id] != 0 || reseedOccupied[(std::size_t)id] != 0 ||
               (!cellOpenFrac.empty() && cellOpenFrac[(std::size_t)id] < 1.0f);
    };

    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                const int id = idxCell(i, j, k);
                if (solid[(std::size_t)id] || !reseedOccupied[(std::size_t)id]) continue;
                const bool interior =
                    closed(i - 1, j, k) && closed(i + 1, j, k) &&
                    closed(i, j - 1, k) && closed(i, j + 1, k) &&
                    closed(i, j, k - 1) && closed(i, j, k + 1);
                // Cells an SDF solid cuts are left alone (a spawn could land
                // in the solid part, the bands assume a whole cell).
                const bool cut = !cellOpenFrac.empty() && cellOpenFrac[(std::size_t)id] < 1.0f;
                reseedRegion[(std::size_t)id] = (interior && !cut) ? (uint8_t)1 : (uint8_t)0;
            }
        }
    }
}

inline void MACWater3D::reseedParticles() {
    reseededLastStep = 0;
    thinnedLastStep = 0;
    if (params.particlesPerCell <= 0) return;

    const int cellCount = nx * ny * nz;
    if (cellCount <= 0) return;

    buildReseedCounts();

    const int target = std::max(1, params.particlesPerCell);
    const int lowBand = water3d_internal::reseedLowBand(target);

    // The plan: one particle from an interior cell to each sparse interior
    // face neighbour (water3d_common.h, reseedGiveMask).  Deleted and created
    // particles are equal in number and one cell apart.
    if ((int)reseedPlan.size() != cellCount) reseedPlan.assign((std::size_t)cellCount, (uint8_t)0);
    else std::fill(reseedPlan.begin(), reseedPlan.end(), (uint8_t)0);
    static const int kDir[6][3] = {{-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}};
    int moves = 0;
    // Ink (plan step 9, inkEnabled): each move pairs one deleted particle with
    // one created one.  The moves of a donor are listed in direction order;
    // the donor's n-th deleted particle gives its ink to its n-th move, and a
    // receiver's k-th created particle takes the ink of its k-th incoming
    // move (incoming in the order the donors are visited).
    const bool ink = inkEnabled;
    struct InkMove { int donor, receiver; float ink0, ink1; };
    std::vector<InkMove> inkMoves;
    std::vector<int> donorCursor;
    if (ink) donorCursor.assign((std::size_t)cellCount, -1);
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                const int id = idxCell(i, j, k);
                if (!reseedRegion[(std::size_t)id]) continue;
                const int have = reseedCounts[(std::size_t)id];
                if (have < target) continue;
                auto neighbourId = [&](int d) -> int {
                    const int ni = i + kDir[d][0], nj = j + kDir[d][1], nk = k + kDir[d][2];
                    if (ni < 0 || nj < 0 || nk < 0 || ni >= nx || nj >= ny || nk >= nz) return -1;
                    return idxCell(ni, nj, nk);
                };
                const int mask = water3d_internal::reseedGiveMask(have, lowBand, target, [&](int d) -> int {
                    const int nid = neighbourId(d);
                    return (nid >= 0 && reseedRegion[(std::size_t)nid]) ? reseedCounts[(std::size_t)nid] : -1;
                });
                for (int d = 0; d < 6; ++d) {
                    if (!((mask >> d) & 1)) continue;
                    reseedPlan[(std::size_t)id] = (uint8_t)(reseedPlan[(std::size_t)id] + 1);
                    reseedPlan[(std::size_t)neighbourId(d)] = (uint8_t)(reseedPlan[(std::size_t)neighbourId(d)] + 16);
                    ++moves;
                    if (ink) {
                        if (donorCursor[(std::size_t)id] < 0) donorCursor[(std::size_t)id] = (int)inkMoves.size();
                        inkMoves.push_back(InkMove{id, neighbourId(d), 0.0f, 0.0f});
                    }
                }
            }
        }
    }
    if (moves == 0) return;

    // The donors' particles (liquid only).
    {
        int deleted = 0;
        std::size_t write = 0;
        for (std::size_t read = 0; read < particles.size(); ++read) {
            const Particle& p = particles[read];
            const int i = water3d_internal::clampi((int)std::floor(p.x / dx), 0, nx - 1);
            const int j = water3d_internal::clampi((int)std::floor(p.y / dx), 0, ny - 1);
            const int k = water3d_internal::clampi((int)std::floor(p.z / dx), 0, nz - 1);
            const int id = idxCell(i, j, k);
            if (p.phase != kPhaseAir && (reseedPlan[(std::size_t)id] & 15) != 0) {
                reseedPlan[(std::size_t)id] = (uint8_t)(reseedPlan[(std::size_t)id] - 1);
                reseedCounts[(std::size_t)id]--;
                ++deleted;
                if (ink) {
                    InkMove& m = inkMoves[(std::size_t)donorCursor[(std::size_t)id]++];
                    m.ink0 = p.ink0; m.ink1 = p.ink1;
                    ++reseedMovesTotal;
                    if (p.ink0 > 0.0f || p.ink1 > 0.0f) ++reseedMovesInked;
                }
                continue;
            }
            particles[write++] = p;
        }
        particles.resize(write);
        thinnedLastStep = deleted;
    }

    // The receivers' particles.
    if ((int)relaxMask.size() != cellCount) relaxMask.assign((std::size_t)cellCount, (uint8_t)0);
    int spawned = 0;
    // ink: the incoming moves per receiver (counting sort, donors' order kept)
    // and, for nearest / blend, the liquid particles already in each receiver
    std::vector<int> recvStart, recvMoves, recvCursor;
    std::vector<std::vector<int>> recvParticles;
    std::vector<int> recvSlot;
    const bool inkNear = ink && (inkMoved == InkMoved::Nearest || inkMoved == InkMoved::Blend);
    if (ink) {
        recvStart.assign((std::size_t)cellCount + 1, 0);
        for (const InkMove& m : inkMoves) recvStart[(std::size_t)m.receiver + 1]++;
        for (int c = 0; c < cellCount; ++c) recvStart[(std::size_t)c + 1] += recvStart[(std::size_t)c];
        recvMoves.assign(inkMoves.size(), 0);
        recvCursor.assign(recvStart.begin(), recvStart.end() - 1);
        for (std::size_t m = 0; m < inkMoves.size(); ++m) recvMoves[(std::size_t)recvCursor[(std::size_t)inkMoves[m].receiver]++] = (int)m;
        recvCursor.assign(recvStart.begin(), recvStart.end() - 1);
        if (inkNear) {
            recvSlot.assign((std::size_t)cellCount, -1);
            for (int c = 0; c < cellCount; ++c) {
                if ((reseedPlan[(std::size_t)c] >> 4) == 0) continue;
                recvSlot[(std::size_t)c] = (int)recvParticles.size();
                recvParticles.emplace_back();
            }
            for (std::size_t pi = 0; pi < particles.size(); ++pi) {
                const Particle& p = particles[pi];
                if (p.phase == kPhaseAir) continue;
                const int i = water3d_internal::clampi((int)std::floor(p.x / dx), 0, nx - 1);
                const int j = water3d_internal::clampi((int)std::floor(p.y / dx), 0, ny - 1);
                const int k = water3d_internal::clampi((int)std::floor(p.z / dx), 0, nz - 1);
                const int slot = recvSlot[(std::size_t)idxCell(i, j, k)];
                if (slot >= 0) recvParticles[(std::size_t)slot].push_back((int)pi);
            }
        }
    }
    std::vector<Particle> newParticles;
    newParticles.reserve((std::size_t)moves);
    const bool reseedAffine = params.reseedAffine && params.useAPIC && !params.twoPhase;

    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                const int id = idxCell(i, j, k);
                int need = reseedPlan[(std::size_t)id] >> 4;
                while (need-- > 0) {
                    uint32_t seed = (uint32_t)(i + 92821U * j + 68917U * k + 131U * (spawned + 1) + 17U * stepCounter);
                    Particle p;
                    p.x = (i + 0.1f + 0.8f * water3d_internal::rand01(seed)) * dx;
                    p.y = (j + 0.1f + 0.8f * water3d_internal::rand01(seed)) * dx;
                    p.z = (k + 0.1f + 0.8f * water3d_internal::rand01(seed)) * dx;
                    if (reseedAffine) {   // Params::reseedAffine: as every other particle read this step
                        if (transferFixOn()) sampleApic(p, uDelta, vDelta, wDelta); else sampleApic(p, u, v, w);
                    } else {
                    velAt(p.x, p.y, p.z, u, v, w, p.u, p.v, p.w);
                    p.c00 = p.c01 = p.c02 = 0.0f;
                    p.c10 = p.c11 = p.c12 = 0.0f;
                    p.c20 = p.c21 = p.c22 = 0.0f;
                    }
                    p.age = 0.0f;
                    if (ink && recvCursor[(std::size_t)id] < recvStart[(std::size_t)id + 1]) {
                        const InkMove& m = inkMoves[(std::size_t)recvMoves[(std::size_t)recvCursor[(std::size_t)id]++]];
                        float a0 = m.ink0, a1 = m.ink1;   // keep: the deleted particle's
                        if (inkNear && recvSlot[(std::size_t)id] >= 0 && !recvParticles[(std::size_t)recvSlot[(std::size_t)id]].empty()) {
                            float best = 1.0e30f, b0 = 0.0f, b1 = 0.0f;
                            for (int pi : recvParticles[(std::size_t)recvSlot[(std::size_t)id]]) {
                                const Particle& q = particles[(std::size_t)pi];
                                const float d2 = (q.x - p.x) * (q.x - p.x) + (q.y - p.y) * (q.y - p.y) + (q.z - p.z) * (q.z - p.z);
                                if (d2 < best) { best = d2; b0 = q.ink0; b1 = q.ink1; }
                            }
                            if (inkMoved == InkMoved::Nearest) { a0 = b0; a1 = b1; }
                            else { a0 = 0.5f * (a0 + b0); a1 = 0.5f * (a1 + b1); }
                        }
                        if (inkMoved == InkMoved::Zero) a0 = a1 = 0.0f;
                        p.ink0 = a0; p.ink1 = a1;
                    }
                    newParticles.push_back(p);
                    relaxMask[(std::size_t)id] = (uint8_t)1;   // relaxed at the start of the next step
                    spawned++;
                }
            }
        }
    }

    if (!newParticles.empty()) {
        particles.insert(particles.end(), newParticles.begin(), newParticles.end());
        relaxPending = true;
        reseededLastStep = (int)newParticles.size();
    }
}

// Push-apart of newly seeded particles (water3d_common.h, relaxClampAxis):
// only the cells flagged by the seeding passes, dilated by one cell, are
// relaxed; the rest of the liquid is never touched.  Jacobi over the 27
// neighbouring cells with every particle kept inside its own cell, mirroring
// relaxDisplaceKernel / relaxApplyKernel of the CUDA backend.  Runs at the
// start of a step on the particles seeded during the previous one.
inline void MACWater3D::relaxParticles(int iters, float strength) {
    if (!relaxPending) return;
    relaxPending = false;
    const int cellCount = nx * ny * nz;
    if ((int)relaxMask.size() != cellCount) relaxMask.assign((std::size_t)cellCount, (uint8_t)0);
    if (particles.empty() || iters <= 0 || strength <= 0.0f || cellCount <= 0) {
        std::fill(relaxMask.begin(), relaxMask.end(), (uint8_t)0);
        return;
    }

    // 27-neighbourhood dilation of the seeded cells (mirrors dilateMask27Kernel).
    if ((int)relaxMaskDilated.size() != cellCount) relaxMaskDilated.assign((std::size_t)cellCount, (uint8_t)0);
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                const int id = idxCell(i, j, k);
                uint8_t hit = relaxMask[(std::size_t)id];
                for (int dk = -1; dk <= 1 && !hit; ++dk) {
                    const int kk = k + dk;
                    if (kk < 0 || kk >= nz) continue;
                    for (int dj = -1; dj <= 1 && !hit; ++dj) {
                        const int jj = j + dj;
                        if (jj < 0 || jj >= ny) continue;
                        for (int di = -1; di <= 1; ++di) {
                            const int ii = i + di;
                            if (ii < 0 || ii >= nx) continue;
                            if (relaxMask[(std::size_t)idxCell(ii, jj, kk)]) { hit = 1; break; }
                        }
                    }
                }
                relaxMaskDilated[(std::size_t)id] = hit;
            }
        }
    }
    std::fill(relaxMask.begin(), relaxMask.end(), (uint8_t)0);

    // Bucket the particles by cell once: positions never leave their cell
    // below, so the buckets hold for every iteration.
    if ((int)relaxBucketCounts.size() != cellCount) relaxBucketCounts.assign((std::size_t)cellCount, 0);
    if ((int)relaxBucketOffsets.size() != cellCount + 1) relaxBucketOffsets.assign((std::size_t)cellCount + 1u, 0);
    if ((int)relaxBucketCursor.size() != cellCount) relaxBucketCursor.assign((std::size_t)cellCount, 0);
    if (relaxBucketParticles.size() < particles.size()) relaxBucketParticles.resize(particles.size());
    if (relaxMove.size() < 3u * particles.size()) relaxMove.resize(3u * particles.size());

    auto bucketId = [&](const Particle& p) {
        const int i = water3d_internal::clampi((int)std::floor(p.x / dx), 0, nx - 1);
        const int j = water3d_internal::clampi((int)std::floor(p.y / dx), 0, ny - 1);
        const int k = water3d_internal::clampi((int)std::floor(p.z / dx), 0, nz - 1);
        return idxCell(i, j, k);
    };
    std::fill(relaxBucketCounts.begin(), relaxBucketCounts.end(), 0);
    for (const Particle& p : particles) {
        const int id = bucketId(p);
        if (!solid[(std::size_t)id]) ++relaxBucketCounts[(std::size_t)id];
    }
    relaxBucketOffsets[0] = 0;
    for (int id = 0; id < cellCount; ++id) {
        relaxBucketOffsets[(std::size_t)id + 1u] = relaxBucketOffsets[(std::size_t)id] + relaxBucketCounts[(std::size_t)id];
    }
    std::copy(relaxBucketOffsets.begin(), relaxBucketOffsets.begin() + cellCount, relaxBucketCursor.begin());
    for (int p = 0; p < (int)particles.size(); ++p) {
        const int id = bucketId(particles[(std::size_t)p]);
        if (solid[(std::size_t)id]) continue;
        relaxBucketParticles[(std::size_t)relaxBucketCursor[(std::size_t)id]++] = p;
    }

    // Push-apart radius scales with the mean particle spacing so a denser
    // seeding does not over-relax: spacing ~ dx / cbrt(ppc).
    const float ppcCbrt = std::cbrt((float)std::max(1, params.particlesPerCell));
    const float r = (0.35f * std::cbrt(2.0f) / ppcCbrt) * dx;
    const float r2 = r * r;
    // Particles closer than 1e-6 m in the reference box (scaled with the box,
    // Params::referenceBoxSize) have no direction to be pushed along.
    const float coincident2 = effectiveCoincidenceDistSq();

    const int maxBt = std::max(1, (std::min({nx, ny, nz}) / 2) - 1);
    const int bt = water3d_internal::clampi(params.borderThickness, 1, maxBt);
    const bool outletX = params.outletPlusX && !params.twoPhase;   // Params::outletPlusX: up to the outlet plane
    const float minX = (bt + 0.5f) * dx, maxX = outletX ? (float)(nx - bt) * dx : (nx - bt - 0.5f) * dx;
    const float minY = (bt + 0.5f) * dx, maxY = params.openTop ? (float)ny * dx : (ny - bt - 0.5f) * dx;
    const float minZ = (bt + 0.5f) * dx, maxZ = (nz - bt - 0.5f) * dx;

    for (int it = 0; it < iters; ++it) {
        // Displacements from the current positions (Jacobi).
        for (int k = 0; k < nz; ++k) {
            for (int j = 0; j < ny; ++j) {
                for (int i = 0; i < nx; ++i) {
                    const int id = idxCell(i, j, k);
                    if (!relaxMaskDilated[(std::size_t)id] || solid[(std::size_t)id]) continue;
                    const int aBegin = relaxBucketOffsets[(std::size_t)id];
                    const int aEnd = relaxBucketOffsets[(std::size_t)id + 1u];
                    for (int ai = aBegin; ai < aEnd; ++ai) {
                        const int a = relaxBucketParticles[(std::size_t)ai];
                        const Particle& pa = particles[(std::size_t)a];
                        float moveX = 0.0f, moveY = 0.0f, moveZ = 0.0f;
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
                                    if (solid[(std::size_t)nid]) continue;
                                    const int bBegin = relaxBucketOffsets[(std::size_t)nid];
                                    const int bEnd = relaxBucketOffsets[(std::size_t)nid + 1u];
                                    for (int bi = bBegin; bi < bEnd; ++bi) {
                                        const int b = relaxBucketParticles[(std::size_t)bi];
                                        if (b == a) continue;
                                        const Particle& pb = particles[(std::size_t)b];
                                        const float ddx = pb.x - pa.x;
                                        const float ddy = pb.y - pa.y;
                                        const float ddz = pb.z - pa.z;
                                        const float d2 = ddx * ddx + ddy * ddy + ddz * ddz;
                                        if (d2 >= r2 || d2 < coincident2) continue;
                                        const float d = std::sqrt(d2);
                                        const float push = 0.5f * (r - d) * strength / d;
                                        moveX -= push * ddx;
                                        moveY -= push * ddy;
                                        moveZ -= push * ddz;
                                    }
                                }
                            }
                        }
                        relaxMove[(std::size_t)a * 3u + 0u] = moveX;
                        relaxMove[(std::size_t)a * 3u + 1u] = moveY;
                        relaxMove[(std::size_t)a * 3u + 2u] = moveZ;
                    }
                }
            }
        }
        // Apply, clamped to the cell and the particle bounds.
        for (int k = 0; k < nz; ++k) {
            for (int j = 0; j < ny; ++j) {
                for (int i = 0; i < nx; ++i) {
                    const int id = idxCell(i, j, k);
                    if (!relaxMaskDilated[(std::size_t)id] || solid[(std::size_t)id]) continue;
                    const int aBegin = relaxBucketOffsets[(std::size_t)id];
                    const int aEnd = relaxBucketOffsets[(std::size_t)id + 1u];
                    // Params::inflowParticlesToFace: the inflow side's bound is the face (mirrors relaxApplyKernel)
                    float loX = minX, hiX = maxX, loY = minY, hiY = maxY, loZ = minZ, hiZ = maxZ;
                    if (!inflowSideMask.empty()) {
                        const unsigned bits = inflowSideMask[(std::size_t)id];
                        water3d_internal::inflowAxisBounds(bits, 0, bt, nx, dx, loX, hiX);
                        water3d_internal::inflowAxisBounds(bits, 1, bt, ny, dx, loY, hiY);
                        water3d_internal::inflowAxisBounds(bits, 2, bt, nz, dx, loZ, hiZ);
                    }
                    for (int ai = aBegin; ai < aEnd; ++ai) {
                        const int a = relaxBucketParticles[(std::size_t)ai];
                        Particle& p = particles[(std::size_t)a];
                        p.x = water3d_internal::relaxClampAxis(p.x + relaxMove[(std::size_t)a * 3u + 0u], i, dx, loX, hiX);
                        p.y = water3d_internal::relaxClampAxis(p.y + relaxMove[(std::size_t)a * 3u + 1u], j, dx, loY, hiY);
                        p.z = water3d_internal::relaxClampAxis(p.z + relaxMove[(std::size_t)a * 3u + 2u], k, dx, loZ, hiZ);
                    }
                }
            }
        }
    }
}
