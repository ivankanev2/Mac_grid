#pragma once

#include "water3d_common.h"

#include <algorithm>
#include <cmath>

// Trilinear splat of unit particle masses to cell centres (solid cells get
// nothing; the weights are renormalised).  Shared by the display raster and
// the ghost-fluid liquid fraction.
inline void MACWater3D::splatParticleMass(std::vector<float>& mass) {
    const int cellCount = nx * ny * nz;
    if ((int)mass.size() != cellCount) mass.assign((std::size_t)cellCount, 0.0f);
    else std::fill(mass.begin(), mass.end(), 0.0f);
    for (const Particle& p : particles) {
        if (p.phase == kPhaseAir) continue;   // the raster shows the liquid
        const float fx = p.x / dx - 0.5f;
        const float fy = p.y / dx - 0.5f;
        const float fz = p.z / dx - 0.5f;

        int i0 = water3d_internal::clampi((int)std::floor(fx), 0, nx - 1);
        int j0 = water3d_internal::clampi((int)std::floor(fy), 0, ny - 1);
        int k0 = water3d_internal::clampi((int)std::floor(fz), 0, nz - 1);

        const int i1 = std::min(i0 + 1, nx - 1);
        const int j1 = std::min(j0 + 1, ny - 1);
        const int k1 = std::min(k0 + 1, nz - 1);

        float tx = water3d_internal::clampf(fx - (float)i0, 0.0f, 1.0f);
        float ty = water3d_internal::clampf(fy - (float)j0, 0.0f, 1.0f);
        float tz = water3d_internal::clampf(fz - (float)k0, 0.0f, 1.0f);

        float w000 = (1.0f - tx) * (1.0f - ty) * (1.0f - tz);
        float w100 = tx * (1.0f - ty) * (1.0f - tz);
        float w010 = (1.0f - tx) * ty * (1.0f - tz);
        float w110 = tx * ty * (1.0f - tz);
        float w001 = (1.0f - tx) * (1.0f - ty) * tz;
        float w101 = tx * (1.0f - ty) * tz;
        float w011 = (1.0f - tx) * ty * tz;
        float w111 = tx * ty * tz;

        const int id000 = idxCell(i0, j0, k0);
        const int id100 = idxCell(i1, j0, k0);
        const int id010 = idxCell(i0, j1, k0);
        const int id110 = idxCell(i1, j1, k0);
        const int id001 = idxCell(i0, j0, k1);
        const int id101 = idxCell(i1, j0, k1);
        const int id011 = idxCell(i0, j1, k1);
        const int id111 = idxCell(i1, j1, k1);

        float wSum = 0.0f;
        if (!solid[(std::size_t)id000]) wSum += w000; else w000 = 0.0f;
        if (!solid[(std::size_t)id100]) wSum += w100; else w100 = 0.0f;
        if (!solid[(std::size_t)id010]) wSum += w010; else w010 = 0.0f;
        if (!solid[(std::size_t)id110]) wSum += w110; else w110 = 0.0f;
        if (!solid[(std::size_t)id001]) wSum += w001; else w001 = 0.0f;
        if (!solid[(std::size_t)id101]) wSum += w101; else w101 = 0.0f;
        if (!solid[(std::size_t)id011]) wSum += w011; else w011 = 0.0f;
        if (!solid[(std::size_t)id111]) wSum += w111; else w111 = 0.0f;

        if (wSum <= 1e-12f) continue;
        const float inv = 1.0f / wSum;
        mass[(std::size_t)id000] += w000 * inv;
        mass[(std::size_t)id100] += w100 * inv;
        mass[(std::size_t)id010] += w010 * inv;
        mass[(std::size_t)id110] += w110 * inv;
        mass[(std::size_t)id001] += w001 * inv;
        mass[(std::size_t)id101] += w101 * inv;
        mass[(std::size_t)id011] += w011 * inv;
        mass[(std::size_t)id111] += w111 * inv;
    }

}

inline void MACWater3D::rasterizeWaterField() {
    const int cellCount = nx * ny * nz;
    if ((int)water.size() != cellCount) water.assign((std::size_t)cellCount, 0.0f);
    if ((int)divergence.size() != cellCount) divergence.assign((std::size_t)cellCount, 0.0f);
    if ((int)speed.size() != cellCount) speed.assign((std::size_t)cellCount, 0.0f);
    std::vector<float>& mass = pressureTmp;

    splatParticleMass(mass);

    const float invPpc = 1.0f / (float)std::max(1, params.particlesPerCell);
    double sumMass = 0.0;

    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                const int id = idxCell(i, j, k);
                if (solid[(std::size_t)id]) {
                    water[(std::size_t)id] = 0.0f;
                    continue;
                }

                const float m = mass[(std::size_t)id];
                sumMass += (double)m;
                // SDF solids: the cell's water volume, at most its open part; the
                // blurred field is divided by the open volume blurred the same way
                // below (the water's share of the open space around the cell).
                water[(std::size_t)id] = cellOpenFrac.empty() ? water3d_internal::clamp01(m * invPpc / 1.0f)
                                                              : std::min(m * invPpc, cellOpenFrac[(std::size_t)id]);
            }
        }
    }

    // --- Smooth the rendered density field ---------------------------------
    // With only a few particles per cell the raw mass splat is noisy at the
    // cell grid scale, which makes the ray-marched surface look dimpled even
    // when the liquid is at rest.  Two separable triangular blurs
    // ({1,2,3,2,1}, rendering-only; the liquid mask and the pressure solve are
    // unaffected) round the density so the isosurface and alpha paths show a
    // smooth body of liquid; more passes erase one-cell films and drops.
    // The CUDA raster uses the same count (kRasterBlurPasses).
    {
        const int cellCountAll = nx * ny * nz;
        static thread_local std::vector<float> blurScratch;
        if ((int)blurScratch.size() != cellCountAll) {
            blurScratch.assign((std::size_t)cellCountAll, 0.0f);
        }
        for (int pass = 0; pass < 2; ++pass) {
            water3d_internal::blurTriangular5AxisWalled(water.data(), blurScratch.data(), solid.data(), nx, ny, nz, 0);
            water3d_internal::blurTriangular5AxisWalled(blurScratch.data(), water.data(), solid.data(), nx, ny, nz, 1);
            water3d_internal::blurTriangular5AxisWalled(water.data(), blurScratch.data(), solid.data(), nx, ny, nz, 2);
            std::copy(blurScratch.begin(), blurScratch.end(), water.begin());
        }
        // SDF solids (plan row 5): the blurred water volume over the blurred
        // open volume, the water's share of the open space around each cell.
        // A cell the solid mostly covers weighs its open part only: water at a
        // wall reads full (before 2026-11-18 it read its open fraction and
        // vanished from the view), and a particle or two in a sliver of a cell
        // stays a trace (dividing the cell's own count by its open volume
        // drew each as a blob on the wall: the ring around a glass's base,
        // 2026-11-19).
        if (!cellOpenFrac.empty()) {
            static thread_local std::vector<float> openBlur;
            openBlur.resize((std::size_t)cellCountAll);
            for (int id = 0; id < cellCountAll; ++id) openBlur[(std::size_t)id] = solid[(std::size_t)id] ? 0.0f : cellOpenFrac[(std::size_t)id];
            for (int pass = 0; pass < 2; ++pass) {
                water3d_internal::blurTriangular5AxisWalled(openBlur.data(), blurScratch.data(), solid.data(), nx, ny, nz, 0);
                water3d_internal::blurTriangular5AxisWalled(blurScratch.data(), openBlur.data(), solid.data(), nx, ny, nz, 1);
                water3d_internal::blurTriangular5AxisWalled(openBlur.data(), blurScratch.data(), solid.data(), nx, ny, nz, 2);
                std::copy(blurScratch.begin(), blurScratch.end(), openBlur.begin());
            }
            for (int id = 0; id < cellCountAll; ++id) {
                const float o = openBlur[(std::size_t)id];
                water[(std::size_t)id] = (solid[(std::size_t)id] || o < 1.0e-3f) ? 0.0f : water3d_internal::clamp01(water[(std::size_t)id] / o);
            }
        }
    }

    targetMass = (float)sumMass;
    if (desiredMass < 0.0f && targetMass > 0.0f) {
        desiredMass = targetMass;
    }

    derivedFieldsDirty = true;
}

inline void MACWater3D::ensureDerivedDebugFields() {
    if (!derivedFieldsDirty) return;

    const int cellCount = nx * ny * nz;
    if ((int)divergence.size() != cellCount) divergence.assign((std::size_t)cellCount, 0.0f);
    if ((int)speed.size() != cellCount) speed.assign((std::size_t)cellCount, 0.0f);

    // The divergence shown is the one the pressure solve drives to its
    // target (2026-11-19): with SDF solids every face counts by its open area
    // (a closed face keeps the tangential velocity of the free-slip wall and
    // carries no flux; unweighted, every cut cell showed a divergence the
    // solve does not have, drawn inside the solid's wall), and in two-phase
    // a face carries the liquid over its liquid fraction and the air over
    // the rest (the liquid field alone is an extrapolation in the air).
    const bool divWeighted = sdfSolidsPresent && !solidTest.plainDivergenceField &&
                             uFaceOpen.size() == u.size() && vFaceOpen.size() == v.size() && wFaceOpen.size() == w.size();
    const bool divMixed = params.twoPhase && !solidTest.plainDivergenceField &&
                          uA.size() == u.size() && vA.size() == v.size() && wA.size() == w.size() &&
                          faceFracU.size() == u.size() && faceFracV.size() == v.size() && faceFracW.size() == w.size();
    // Single phase: a cut cell that holds no liquid shows nothing; its
    // velocity is the extrapolation that gives the wall its free slip, no
    // solve constrains it, and it was drawn inside the solid's wall (5 times
    // the liquid's largest value in a sloshing glass).
    const bool divDryCut = divWeighted && !params.twoPhase && cellOpenFrac.size() == (std::size_t)cellCount &&
                           liquid.size() == (std::size_t)cellCount;
    auto faceFlux = [&](const std::vector<float>& liq, const std::vector<float>& air, const std::vector<float>& frac,
                        const std::vector<float>& open, int id) -> float {
        float value = liq[(std::size_t)id];
        if (divMixed) { const float f = frac[(std::size_t)id]; value = f * value + (1.0f - f) * air[(std::size_t)id]; }
        if (divWeighted) value *= water3d_internal::faceOpenCoeff(open[(std::size_t)id]);
        return value;
    };

    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                const int id = idxCell(i, j, k);
                if (solid[(std::size_t)id]) {
                    divergence[(std::size_t)id] = 0.0f;
                    speed[(std::size_t)id] = 0.0f;
                    continue;
                }

                float uL = faceFlux(u, uA, faceFracU, uFaceOpen, idxU(i, j, k));
                float uR = faceFlux(u, uA, faceFracU, uFaceOpen, idxU(i + 1, j, k));
                float vB = faceFlux(v, vA, faceFracV, vFaceOpen, idxV(i, j, k));
                float vT = faceFlux(v, vA, faceFracV, vFaceOpen, idxV(i, j + 1, k));
                float wBk = faceFlux(w, wA, faceFracW, wFaceOpen, idxW(i, j, k));
                float wFr = faceFlux(w, wA, faceFracW, wFaceOpen, idxW(i, j, k + 1));

                if (i - 1 >= 0 && solid[(std::size_t)idxCell(i - 1, j, k)]) uL = 0.0f;
                if (i + 1 < nx && solid[(std::size_t)idxCell(i + 1, j, k)]) uR = 0.0f;
                if (j - 1 >= 0 && solid[(std::size_t)idxCell(i, j - 1, k)]) vB = 0.0f;
                if (j + 1 < ny && solid[(std::size_t)idxCell(i, j + 1, k)]) vT = 0.0f;
                if (k - 1 >= 0 && solid[(std::size_t)idxCell(i, j, k - 1)]) wBk = 0.0f;
                if (k + 1 < nz && solid[(std::size_t)idxCell(i, j, k + 1)]) wFr = 0.0f;

                divergence[(std::size_t)id] = (uR - uL + vT - vB + wFr - wBk) / dx;
                if (divDryCut && !liquid[(std::size_t)id] && cellOpenFrac[(std::size_t)id] < 1.0f) divergence[(std::size_t)id] = 0.0f;

                const float cx = (i + 0.5f) * dx;
                const float cy = (j + 0.5f) * dx;
                const float cz = (k + 0.5f) * dx;
                float uc, vc, wc;
                velAt(cx, cy, cz, u, v, w, uc, vc, wc);
                speed[(std::size_t)id] = std::sqrt(uc * uc + vc * vc + wc * wc);
            }
        }
    }

    derivedFieldsDirty = false;
}

inline void MACWater3D::rasterizeDebugFields() {
    rasterizeWaterField();
    ensureDerivedDebugFields();
}

// Mechanical energy of the host particles (Stats::kineticEnergyLiquid etc.):
// a particle carries density * dx^3 / particlesPerCell.
inline MACWater3D::ParticleEnergy MACWater3D::particleEnergy() const {
    ParticleEnergy e;
    const double cellVolume = (double)dx * (double)dx * (double)dx;
    const double perCell = (double)std::max(1, params.particlesPerCell);
    const double massL = (double)std::max(0.0f, params.liquidDensity) * cellVolume / perCell;
    const double massA = (double)std::max(0.0f, params.airDensity) * cellVolume / perCell;
    const double g = std::fabs((double)params.gravity);
    double sumSqL = 0.0, sumYL = 0.0, sumSqA = 0.0, sumYA = 0.0;
    float maxY = 0.0f;
    for (const Particle& p : particles) {
        const double s2 = (double)p.u * p.u + (double)p.v * p.v + (double)p.w * p.w;
        if (p.phase == kPhaseAir) { sumSqA += s2; sumYA += (double)p.y; }
        else { sumSqL += s2; sumYL += (double)p.y; if (p.y > maxY) maxY = p.y; }
    }
    e.kineticLiquid = 0.5 * massL * sumSqL;
    e.potentialLiquid = massL * g * sumYL;
    e.kineticAir = 0.5 * massA * sumSqA;
    e.potentialAir = massA * g * sumYA;
    e.maxLiquidY = maxY;
    return e;
}

inline void MACWater3D::updateStats(float stepMs) {
    // Patch A (diagnostic): per-step reset of the mid-open face flux counter.
    // The existing nearClosed* counters are intentionally NOT reset here to
    // preserve their historical semantics.
    midOpenFaceFluxCount = 0;
    maxMidOpenFaceFlux = 0.0f;

    lastStats.cudaEnabled = false;
    lastStats.backendReady = true;
    lastStats.nx = nx;
    lastStats.ny = ny;
    lastStats.nz = nz;
    lastStats.particleCount = (int)particles.size();
    lastStats.liquidCells = 0;
    lastStats.maxSpeed = 0.0f;
    lastStats.maxDivergence = 0.0f;
    lastStats.preProjectionMaxDivergence = preProjectionMaxDivergence;
    lastStats.postProjectionMaxDivergence = postProjectionMaxDivergence;
    lastStats.maxDensityError = maxDensityError;
    lastStats.meanDensityError = meanDensityError;
    lastStats.particlesLeftDomain = particlesLeftDomain;
    lastStats.particlesReseeded = reseededLastStep;
    lastStats.particlesThinned = thinnedLastStep;
    lastStats.pressureOpenFaceCount = pressureOpenFaceCount;
    lastStats.pressureBlockedFaceCount = pressureBlockedFaceCount;
    lastStats.pressureWeightedFaceCount = pressureWeightedFaceCount;
    lastStats.pressureActiveCellCount = pressureActiveCellCount;
    lastStats.pressureComponentCount = pressureComponentCount;
    lastStats.pressureNeighborLinkCount = pressureNeighborLinkCount;
    lastStats.pressureDirichletFaceCount = pressureDirichletFaceCount;
    lastStats.minFaceOpen = 1.0f;
    lastStats.faceOpenCountLt099 = 0;
    lastStats.faceOpenCountLt050 = 0;
    lastStats.faceOpenCountClosed = 0;
    auto accumulateFaceOpenDiagnostics = [&](const std::vector<float>& faces) {
        for (float f : faces) {
            const float clamped = std::max(0.0f, std::min(1.0f, f));
            lastStats.minFaceOpen = std::min(lastStats.minFaceOpen, clamped);
            if (clamped < 0.99f) ++lastStats.faceOpenCountLt099;
            if (clamped < 0.50f) ++lastStats.faceOpenCountLt050;
            if (clamped <= 1.0e-4f) ++lastStats.faceOpenCountClosed;
        }
    };
    accumulateFaceOpenDiagnostics(uFaceOpen);
    accumulateFaceOpenDiagnostics(vFaceOpen);
    accumulateFaceOpenDiagnostics(wFaceOpen);
    lastStats.dt = dt;
    lastStats.lastStepMs = stepMs;
    lastStats.targetMass = targetMass;
    lastStats.desiredMass = desiredMass;
    lastStats.backendName = "CPU MAC 3D";
    lastStats.nearClosedFaceFluxCount = nearClosedFaceFluxCount;
    lastStats.maxNearClosedFaceFlux = maxNearClosedFaceFlux;
    // Patch A (diagnostic): publish mid-open face flux to Stats.
    lastStats.midOpenFaceFluxCount = midOpenFaceFluxCount;
    lastStats.maxMidOpenFaceFlux = maxMidOpenFaceFlux;
    lastStats.particlesNearWallCount = particlesNearWallCount;
    lastStats.particlesInsideWallCount = particlesInsideWallCount;
    lastStats.bytesAllocated =
        u.size() * sizeof(float) +
        v.size() * sizeof(float) +
        w.size() * sizeof(float) +
        pressure.size() * sizeof(float) +
        pressureTmp.size() * sizeof(float) +
        rhs.size() * sizeof(float) +
        water.size() * sizeof(float) +
        divergence.size() * sizeof(float) +
        speed.size() * sizeof(float) +
        uWeight.size() * sizeof(float) +
        vWeight.size() * sizeof(float) +
        wWeight.size() * sizeof(float) +
        uPrev.size() * sizeof(float) +
        vPrev.size() * sizeof(float) +
        wPrev.size() * sizeof(float) +
        uDelta.size() * sizeof(float) +
        vDelta.size() * sizeof(float) +
        wDelta.size() * sizeof(float) +
        uTmp.size() * sizeof(float) +
        vTmp.size() * sizeof(float) +
        wTmp.size() * sizeof(float) +
        liquid.size() * sizeof(uint8_t) +
        solid.size() * sizeof(uint8_t) +
        solidUser.size() * sizeof(uint8_t) +
        validU.size() * sizeof(uint8_t) +
        validV.size() * sizeof(uint8_t) +
        validW.size() * sizeof(uint8_t) +
        validUNext.size() * sizeof(uint8_t) +
        validVNext.size() * sizeof(uint8_t) +
        validWNext.size() * sizeof(uint8_t) +
        (extrapFrontierU.size() + extrapFrontierV.size() + extrapFrontierW.size() +
         extrapNextFrontierU.size() + extrapNextFrontierV.size() + extrapNextFrontierW.size()) * sizeof(int) +
        (uDiffusionStencil.face.size() + uDiffusionStencil.xm.size() + uDiffusionStencil.xp.size() +
         uDiffusionStencil.ym.size() + uDiffusionStencil.yp.size() + uDiffusionStencil.zm.size() +
         uDiffusionStencil.zp.size()) * sizeof(int) +
        (uDiffusionStencil.neighborCount.size() + uDiffusionStencil.wallHalves.size()) * sizeof(uint8_t) +
        (vDiffusionStencil.face.size() + vDiffusionStencil.xm.size() + vDiffusionStencil.xp.size() +
         vDiffusionStencil.ym.size() + vDiffusionStencil.yp.size() + vDiffusionStencil.zm.size() +
         vDiffusionStencil.zp.size()) * sizeof(int) +
        (vDiffusionStencil.neighborCount.size() + vDiffusionStencil.wallHalves.size()) * sizeof(uint8_t) +
        (wDiffusionStencil.face.size() + wDiffusionStencil.xm.size() + wDiffusionStencil.xp.size() +
         wDiffusionStencil.ym.size() + wDiffusionStencil.yp.size() + wDiffusionStencil.zm.size() +
         wDiffusionStencil.zp.size()) * sizeof(int) +
        (wDiffusionStencil.neighborCount.size() + wDiffusionStencil.wallHalves.size()) * sizeof(uint8_t) +
        (uDiffusionScratch.r.size() + uDiffusionScratch.z.size() + uDiffusionScratch.p.size() + uDiffusionScratch.q.size() +
         vDiffusionScratch.r.size() + vDiffusionScratch.z.size() + vDiffusionScratch.p.size() + vDiffusionScratch.q.size() +
         wDiffusionScratch.r.size() + wDiffusionScratch.z.size() + wDiffusionScratch.p.size() + wDiffusionScratch.q.size()) * sizeof(float) +
        pressureRegion.solid.size() * sizeof(uint8_t) +
        pressureRegion.fluid.size() * sizeof(uint8_t) +
        (pressureRegion.rhs.size() + pressureRegion.pressure.size() + pressureRegion.tmp.size()) * sizeof(float) +
        pressureComponentLabel.size() * sizeof(int) +
        pressureComponentQueue.size() * sizeof(int) +
        pressureComponentCells.size() * sizeof(int) +
        reseedCounts.size() * sizeof(int) +
        reseedOccupied.size() * sizeof(uint8_t) +
        reseedRegion.size() * sizeof(uint8_t) +
        relaxBucketCounts.size() * sizeof(int) +
        relaxBucketOffsets.size() * sizeof(int) +
        relaxBucketCursor.size() * sizeof(int) +
        relaxBucketParticles.size() * sizeof(int) +
        particles.size() * sizeof(Particle);

    for (float value : u) lastStats.maxSpeed = std::max(lastStats.maxSpeed, std::fabs(value));
    for (float value : v) lastStats.maxSpeed = std::max(lastStats.maxSpeed, std::fabs(value));
    for (float value : w) lastStats.maxSpeed = std::max(lastStats.maxSpeed, std::fabs(value));
    // Non-finite faces (fault(), 2026-12-03): std::max above skips a NaN, so they are counted on their own.
    long long nonFiniteFaces = 0;
    for (float value : u) if (!std::isfinite(value)) ++nonFiniteFaces;
    for (float value : v) if (!std::isfinite(value)) ++nonFiniteFaces;
    for (float value : w) if (!std::isfinite(value)) ++nonFiniteFaces;
    // Params::stepSpeedWaterFaces (2026-12-02): the fastest face of a liquid cell or of a cell next to one
    lastStats.maxWaterFaceSpeed = lastStats.maxSpeed;
    if (params.stepSpeedWaterFaces && !params.twoPhase && liquid.size() == (std::size_t)nx * ny * nz) {
        std::vector<uint8_t> nearW(liquid.size(), 0);
        for (int k = 0; k < nz; ++k)
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i) {
                    if (!liquid[(std::size_t)idxCell(i, j, k)]) continue;
                    for (int c = std::max(0, k - 1); c <= std::min(nz - 1, k + 1); ++c)
                        for (int b = std::max(0, j - 1); b <= std::min(ny - 1, j + 1); ++b)
                            for (int a = std::max(0, i - 1); a <= std::min(nx - 1, i + 1); ++a) nearW[(std::size_t)idxCell(a, b, c)] = 1;
                }
        auto nearAt = [&](int i, int j, int k) { return i >= 0 && j >= 0 && k >= 0 && i < nx && j < ny && k < nz && nearW[(std::size_t)idxCell(i, j, k)]; };
        float m = 0.0f;
        for (int k = 0; k < nz; ++k)
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i <= nx; ++i)
                    if (nearAt(i - 1, j, k) || nearAt(i, j, k)) m = std::max(m, std::fabs(u[(std::size_t)idxU(i, j, k)]));
        for (int k = 0; k < nz; ++k)
            for (int j = 0; j <= ny; ++j)
                for (int i = 0; i < nx; ++i)
                    if (nearAt(i, j - 1, k) || nearAt(i, j, k)) m = std::max(m, std::fabs(v[(std::size_t)idxV(i, j, k)]));
        for (int k = 0; k <= nz; ++k)
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i)
                    if (nearAt(i, j, k - 1) || nearAt(i, j, k)) m = std::max(m, std::fabs(w[(std::size_t)idxW(i, j, k)]));
        lastStats.maxWaterFaceSpeed = m;
    }
    lastStats.twoPhaseActive = params.twoPhase;
    if (params.twoPhase) {
        // The air field counts towards the CFL speed.
        for (float value : uA) lastStats.maxSpeed = std::max(lastStats.maxSpeed, std::fabs(value));
        for (float value : vA) lastStats.maxSpeed = std::max(lastStats.maxSpeed, std::fabs(value));
        for (float value : wA) lastStats.maxSpeed = std::max(lastStats.maxSpeed, std::fabs(value));
    }
    {
        // RMS speed of the liquid particles; the air phase is reported apart.
        double sumSq = 0.0, sumSqAir = 0.0;
        long long nLiquid = 0, nAir = 0;
        float maxSq = 0.0f;   // Stats::maxParticleSpeed (2026-12-03)
        for (const Particle& p : particles) {
            const double s2 = (double)(p.u * p.u + p.v * p.v + p.w * p.w);
            if (p.phase == kPhaseAir) { sumSqAir += s2; ++nAir; }
            else { sumSq += s2; ++nLiquid; if ((float)s2 > maxSq) maxSq = (float)s2; }
        }
        lastStats.maxParticleSpeed = std::sqrt(maxSq);
        lastStats.maxParticleMoveSpeed = std::sqrt(std::max(0.0f, stepMaxMoveSq));
        lastStats.rmsParticleSpeed = (nLiquid > 0) ? (float)std::sqrt(sumSq / (double)nLiquid) : 0.0f;
        lastStats.rmsAirSpeed = (nAir > 0) ? (float)std::sqrt(sumSqAir / (double)nAir) : 0.0f;
        lastStats.liquidParticleCount = (int)nLiquid;
        lastStats.airParticleCount = (int)nAir;
        // fault() (2026-12-03): a non-finite face or particle velocity stops the run with a message
        if (nonFiniteFaces > 0 || !std::isfinite(sumSq) || !std::isfinite(sumSqAir)) {
            raiseFault(Fault::NonFinite, "CPU solver: " + std::to_string(nonFiniteFaces) + " non-finite velocity faces, particle speed sum " +
                                         ((std::isfinite(sumSq) && std::isfinite(sumSqAir)) ? "finite" : "non-finite"));
        }
    }
    lastStats.liquidVolume = liquidVolumeLast;
    lastStats.liquidVolumeTarget = liquidVolumeTargetLast;
    lastStats.particlesBumped = bumpedLastStep;
    lastStats.particlesEscaped = escapedLastStep;
    lastStats.airParticlesSeeded = airSpawnedLastStep;
    lastStats.liquidSpawnedFromPhi = liquidSpawnedFromPhiLastStep;
    {
        // Closed air pockets held at the last step (Params::twoPhasePocketVolume).
        const water3d_pockets::Summary ps = water3d_pockets::summarize(airPockets);
        const double cellVolume = (double)dx * (double)dx * (double)dx;
        lastStats.airPocketCount = ps.held;
        lastStats.airPocketVolume = (float)(ps.volume * cellVolume);
        lastStats.airPocketTarget = (float)(ps.target * cellVolume);
        lastStats.airPocketMaxError = (float)ps.maxError;
    }
    {
        const ParticleEnergy e = particleEnergy();
        lastStats.kineticEnergyLiquid = e.kineticLiquid;
        lastStats.potentialEnergyLiquid = e.potentialLiquid;
        lastStats.kineticEnergyAir = e.kineticAir;
        lastStats.potentialEnergyAir = e.potentialAir;
        lastStats.maxLiquidHeight = e.maxLiquidY;
        lastStats.potentialEnergyLevelSet = params.twoPhase
            ? (double)std::max(0.0f, params.liquidDensity) * std::fabs((double)params.gravity) * liquidMomentYLast : 0.0;
    }
    {
        double sumSq = 0.0;
        long long n = 0;
        auto liq = [&](int i, int j, int k) -> bool {
            if (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz) return false;
            const int id = idxCell(i, j, k);
            return liquid[(std::size_t)id] != 0 && solid[(std::size_t)id] == 0;
        };
        for (int k = 0; k < nz; ++k) for (int j = 0; j < ny; ++j) for (int i = 0; i <= nx; ++i)
            if (liq(i - 1, j, k) || liq(i, j, k)) { const float a = u[(std::size_t)idxU(i, j, k)]; sumSq += (double)a * a; ++n; }
        for (int k = 0; k < nz; ++k) for (int j = 0; j <= ny; ++j) for (int i = 0; i < nx; ++i)
            if (liq(i, j - 1, k) || liq(i, j, k)) { const float a = v[(std::size_t)idxV(i, j, k)]; sumSq += (double)a * a; ++n; }
        for (int k = 0; k <= nz; ++k) for (int j = 0; j < ny; ++j) for (int i = 0; i < nx; ++i)
            if (liq(i, j, k - 1) || liq(i, j, k)) { const float a = w[(std::size_t)idxW(i, j, k)]; sumSq += (double)a * a; ++n; }
        lastStats.rmsGridSpeed = (n > 0) ? (float)std::sqrt(3.0 * sumSq / (double)n) : 0.0f;
    }

    // Speed above which a flux through a partly closed face is counted
    // (diagnostics): 1e-4 m/s in the reference box, scaled with the box.
    const float fluxSpeed = effectiveDiagnosticSpeed();
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                const int id = idxCell(i, j, k);
                if (liquid[(std::size_t)id] && !solid[(std::size_t)id]) lastStats.liquidCells++;
                if (solid[(std::size_t)id]) continue;

                const int uLid = idxU(i, j, k);
                const int uRid = idxU(i + 1, j, k);
                const int vBid = idxV(i, j, k);
                const int vTid = idxV(i, j + 1, k);
                const int wBid = idxW(i, j, k);
                const int wFid = idxW(i, j, k + 1);
                auto faceCoeff = [](float open) {
                    constexpr float kClosedFace = 1.0e-4f;
                    return (open <= kClosedFace) ? 0.0f : water3d_internal::clampf(open, 0.0f, 1.0f);
                };
                float uL = u[(std::size_t)uLid] * faceCoeff(uFaceOpen[(std::size_t)uLid]);
                float uR = u[(std::size_t)uRid] * faceCoeff(uFaceOpen[(std::size_t)uRid]);
                float vB = v[(std::size_t)vBid] * faceCoeff(vFaceOpen[(std::size_t)vBid]);
                float vT = v[(std::size_t)vTid] * faceCoeff(vFaceOpen[(std::size_t)vTid]);
                float wBk = w[(std::size_t)wBid] * faceCoeff(wFaceOpen[(std::size_t)wBid]);
                float wFr = w[(std::size_t)wFid] * faceCoeff(wFaceOpen[(std::size_t)wFid]);

                if (i - 1 >= 0 && solid[(std::size_t)idxCell(i - 1, j, k)]) uL = 0.0f;
                if (i + 1 < nx && solid[(std::size_t)idxCell(i + 1, j, k)]) uR = 0.0f;
                if (j - 1 >= 0 && solid[(std::size_t)idxCell(i, j - 1, k)]) vB = 0.0f;
                if (j + 1 < ny && solid[(std::size_t)idxCell(i, j + 1, k)]) vT = 0.0f;
                if (k - 1 >= 0 && solid[(std::size_t)idxCell(i, j, k - 1)]) wBk = 0.0f;
                if (k + 1 < nz && solid[(std::size_t)idxCell(i, j, k + 1)]) wFr = 0.0f;

                const float divCell = (uR - uL + vT - vB + wFr - wBk) / dx;
                lastStats.maxDivergence = std::max(lastStats.maxDivergence, std::fabs(divCell));

                const float openThresh = 0.25f;
                auto trackFace = [&](float open, float vel) {
                    if (open < openThresh && std::fabs(vel) > fluxSpeed) {
                        ++nearClosedFaceFluxCount;
                        maxNearClosedFaceFlux = std::max(maxNearClosedFaceFlux, std::fabs(vel));
                    }
                    // Patch A (diagnostic): complement the near-closed tracker
                    // with a mid-open band [0.25, 0.75). This is where the
                    // single-cell wall shell's partial faces live.
                    if (open >= 0.25f && open < 0.75f && std::fabs(vel) > fluxSpeed) {
                        ++midOpenFaceFluxCount;
                        maxMidOpenFaceFlux = std::max(maxMidOpenFaceFlux, std::fabs(vel));
                    }
                };
                trackFace(water3d_internal::clampf(uFaceOpen[(std::size_t)uLid], 0.0f, 1.0f), u[(std::size_t)uLid]);
                trackFace(water3d_internal::clampf(uFaceOpen[(std::size_t)uRid], 0.0f, 1.0f), u[(std::size_t)uRid]);
                trackFace(water3d_internal::clampf(vFaceOpen[(std::size_t)vBid], 0.0f, 1.0f), v[(std::size_t)vBid]);
                trackFace(water3d_internal::clampf(vFaceOpen[(std::size_t)vTid], 0.0f, 1.0f), v[(std::size_t)vTid]);
                trackFace(water3d_internal::clampf(wFaceOpen[(std::size_t)wBid], 0.0f, 1.0f), w[(std::size_t)wBid]);
                trackFace(water3d_internal::clampf(wFaceOpen[(std::size_t)wFid], 0.0f, 1.0f), w[(std::size_t)wFid]);
            }
        }
    }
}
