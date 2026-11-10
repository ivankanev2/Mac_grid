#include "mac_water3d.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>

#include "Water3D/water3d_common.h"
#include "Water3D/water3d_solids.h"
#include "Water3D/water3d_particles.h"
#include "Water3D/water3d_grid.h"
#include "Water3D/water3d_pressure.h"
#include "Water3D/water3d_twophase.h"
#include "Water3D/water3d_fields.h"
#include "Water3D/water3d_slices.h"
#include "Water3D/water3d_cuda_backend.h"

class MACWater3DBackend {
public:
    virtual ~MACWater3DBackend() = default;
    virtual bool available() const = 0;
    virtual const char* name() const = 0;
    virtual void activate(MACWater3D& sim) = 0;
    virtual void setParams(MACWater3D& sim) = 0;
    virtual void step(MACWater3D& sim) = 0;
    virtual void addWaterSourceSphere(MACWater3D& sim,
                                      const MACWater3D::Vec3& center,
                                      float radius,
                                      const MACWater3D::Vec3& velocity) = 0;
    virtual void addAirSourceSphere(MACWater3D& sim,
                                    const MACWater3D::Vec3& center,
                                    float radius,
                                    const MACWater3D::Vec3& velocity) = 0;
    virtual void addParticlesDirect(MACWater3D& sim,
                                    const std::vector<MACWater3D::Vec3>& positions,
                                    const std::vector<MACWater3D::Vec3>& velocities) = 0;
    virtual void setVoxelSolids(MACWater3D& sim,
                                const std::vector<uint8_t>& mask) = 0;
    virtual void faceOpenFractionsChanged(MACWater3D& sim) = 0;
    virtual void syncHostAll(MACWater3D& sim) = 0;
    virtual void syncHostVolume(MACWater3D& sim) = 0;
    virtual void syncHostParticles(MACWater3D& sim) = 0;
    virtual void syncHostDebugField(MACWater3D& sim,
                                    MACWater3D::DebugField field) = 0;
    virtual bool blitVolumeToGL(MACWater3D&, unsigned int, unsigned int, int*) { return false; }
};

static inline void clearTransientStats(MACWater3D& sim, float stepMs = 0.0f) {
    sim.lastStats.lastStepMs = stepMs;
    sim.lastStats.pressureMs = 0.0f;
    sim.lastStats.pressureIters = 0;
    sim.lastStats.timings.reset();
    sim.lastStats.timings.totalMs = stepMs;
}

class Water3DBackendCpu final : public MACWater3DBackend {
public:
    bool available() const override { return true; }
    const char* name() const override { return "CPU MAC 3D"; }

    void activate(MACWater3D& sim) override {
        sim.clearCudaHostStateDirtyAll();
        sim.updateStats(0.0f);
        clearTransientStats(sim, 0.0f);
    }

    void setParams(MACWater3D& sim) override {
        sim.setParamsCpu();
    }

    void step(MACWater3D& sim) override {
        sim.stepCpu();
    }

    void addWaterSourceSphere(MACWater3D& sim,
                              const MACWater3D::Vec3& center,
                              float radius,
                              const MACWater3D::Vec3& velocity) override {
        sim.addWaterSourceSphereCpu(center, radius, velocity);
    }

    void addAirSourceSphere(MACWater3D& sim,
                            const MACWater3D::Vec3& center,
                            float radius,
                            const MACWater3D::Vec3& velocity) override {
        sim.addAirSourceSphereCpu(center, radius, velocity);
    }

    void addParticlesDirect(MACWater3D& sim,
                            const std::vector<MACWater3D::Vec3>& positions,
                            const std::vector<MACWater3D::Vec3>& velocities) override {
        sim.addParticlesDirectCpu(positions, velocities);
    }

    void setVoxelSolids(MACWater3D& sim,
                        const std::vector<uint8_t>& mask) override {
        sim.setVoxelSolidsCpu(mask);
    }

    void faceOpenFractionsChanged(MACWater3D& sim) override {
        sim.applyBoundary();
        sim.derivedFieldsDirty = true;
        sim.clearCudaHostStateDirtyAll();
    }

    void syncHostAll(MACWater3D& sim) override {
        sim.clearCudaHostStateDirtyAll();
    }

    void syncHostVolume(MACWater3D& sim) override {
        sim.clearCudaHostStateDirtyAll();
    }

    void syncHostParticles(MACWater3D& sim) override {
        sim.clearCudaHostStateDirtyAll();
    }

    void syncHostDebugField(MACWater3D& sim, MACWater3D::DebugField) override {
        sim.clearCudaHostStateDirtyAll();
    }
};

// CUDA backend facade.  Every entry point falls back to the CPU implementation
// when the device backend is missing or has reported a failure, so a grid that
// does not fit in device memory degrades to the CPU solver instead of
// terminating the application.
class Water3DBackendCuda final : public MACWater3DBackend {
public:
    Water3DBackendCuda() {
        backend_ = water3dCreateCudaBackend();
    }

    ~Water3DBackendCuda() override {
        if (backend_ != nullptr) {
            water3dDestroyCudaBackend(backend_);
            backend_ = nullptr;
        }
    }

    bool available() const override {
        return backend_ != nullptr && water3dCudaIsHealthy(backend_);
    }

    const char* name() const override { return "CUDA MAC 3D"; }

    void activate(MACWater3D& sim) override {
        if (!available()) {
            sim.clearCudaHostStateDirtyAll();
            sim.updateStats(0.0f);
            clearTransientStats(sim, 0.0f);
            return;
        }
        if (!water3dCudaReset(backend_, sim)) {
            // Device could not hold this grid: host state is still authoritative.
            sim.clearCudaHostStateDirtyAll();
            sim.updateStats(0.0f);
            clearTransientStats(sim, 0.0f);
            return;
        }
        sim.clearCudaHostStateDirtyAll();
        sim.derivedFieldsDirty = false;
    }

    void setParams(MACWater3D& sim) override {
        if (!available()) {
            sim.setParamsCpu();
            return;
        }
        water3dCudaSetParams(backend_, sim);
        sim.markCudaHostStateDirtyAll();
        sim.derivedFieldsDirty = false;
    }

    void step(MACWater3D& sim) override {
        if (!available()) {
            sim.stepCpu();
            return;
        }
        water3dCudaStep(backend_, sim);
        if (!water3dCudaIsHealthy(backend_)) {
            std::fprintf(stderr, "[water3d] CUDA backend failed during a step; continuing on the CPU.\n");
            sim.clearCudaHostStateDirtyAll();
            sim.updateStats(0.0f);
            return;
        }
        sim.markCudaHostStateDirtyAll();
        sim.derivedFieldsDirty = false;
    }

    void addWaterSourceSphere(MACWater3D& sim,
                              const MACWater3D::Vec3& center,
                              float radius,
                              const MACWater3D::Vec3& velocity) override {
        if (!available()) {
            sim.addWaterSourceSphereCpu(center, radius, velocity);
            return;
        }
        water3dCudaAddWaterSourceSphere(backend_, sim, center, radius, velocity);
        sim.markCudaHostStateDirtyAll();
        sim.derivedFieldsDirty = false;
    }

    void addAirSourceSphere(MACWater3D& sim,
                            const MACWater3D::Vec3& center,
                            float radius,
                            const MACWater3D::Vec3& velocity) override {
        if (!available()) {
            sim.addAirSourceSphereCpu(center, radius, velocity);
            return;
        }
        water3dCudaAddAirSourceSphere(backend_, sim, center, radius, velocity);
        sim.markCudaHostStateDirtyAll();
        sim.derivedFieldsDirty = false;
    }

    void addParticlesDirect(MACWater3D& sim,
                            const std::vector<MACWater3D::Vec3>& positions,
                            const std::vector<MACWater3D::Vec3>& velocities) override {
        if (!available()) {
            sim.addParticlesDirectCpu(positions, velocities);
            return;
        }
        water3dCudaAddParticlesDirect(backend_, sim, positions, velocities);
        sim.markCudaHostStateDirtyAll();
        sim.derivedFieldsDirty = false;
    }

    void setVoxelSolids(MACWater3D& sim,
                        const std::vector<uint8_t>& mask) override {
        if (!available()) {
            sim.setVoxelSolidsCpu(mask);
            return;
        }

        const int cellCount = std::max(1, sim.nx * sim.ny * sim.nz);
        sim.solidUser.assign((std::size_t)cellCount, (uint8_t)0);
        if ((int)mask.size() == cellCount) {
            sim.solidUser = mask;
        }

        water3dCudaSetVoxelSolids(backend_, sim);
        sim.markCudaHostStateDirtyAll();
        sim.derivedFieldsDirty = false;
    }

    void faceOpenFractionsChanged(MACWater3D& sim) override {
        if (!available()) {
            sim.applyBoundary();
            sim.derivedFieldsDirty = true;
            sim.clearCudaHostStateDirtyAll();
            return;
        }
        water3dCudaSetFaceOpenFractions(backend_, sim);
        sim.markCudaHostStateDirtyAll();
        sim.derivedFieldsDirty = false;
    }

    void syncHostAll(MACWater3D& sim) override {
        if (!available()) {
            sim.clearCudaHostStateDirtyAll();
            return;
        }
        water3dCudaDownloadHostAll(backend_, sim);
        sim.clearCudaHostStateDirtyAll();
        sim.derivedFieldsDirty = false;
    }

    void syncHostVolume(MACWater3D& sim) override {
        if (!available()) {
            sim.clearCudaHostStateDirtyAll();
            return;
        }
        water3dCudaDownloadHostVolume(backend_, sim);
        sim.cudaHostVolumeDirty = false;
        sim.derivedFieldsDirty = false;
    }

    void syncHostParticles(MACWater3D& sim) override {
        if (!available()) {
            sim.clearCudaHostStateDirtyAll();
            return;
        }
        water3dCudaDownloadHostParticles(backend_, sim);
        sim.cudaHostParticlesDirty = false;
    }

    void syncHostDebugField(MACWater3D& sim, MACWater3D::DebugField field) override {
        if (!available()) {
            sim.clearCudaHostStateDirtyAll();
            return;
        }
        water3dCudaDownloadHostDebugField(backend_, sim, field);
        if (field == MACWater3D::DebugField::Water) {
            sim.cudaHostVolumeDirty = false;
        } else if (field == MACWater3D::DebugField::Pressure) {
            sim.cudaHostPressureDirty = false;
        } else {
            sim.cudaHostDerivedDirty = false;
        }
        sim.derivedFieldsDirty = false;
    }

    bool blitVolumeToGL(MACWater3D& sim, unsigned int volumeTex, unsigned int solidTex, int bounds[6]) override {
        if (!available()) return false;
        return water3dCudaBlitVolumeToGL(backend_, sim, volumeTex, solidTex, bounds);
    }

private:
    MACWater3DCudaBackend* backend_ = nullptr;
};


MACWater3D::MACWater3D(int NX, int NY, int NZ, float DX, float DT)
    : nx(NX), ny(NY), nz(NZ), dx(DX), dt(DT),
      cpuBackendImpl(std::make_unique<Water3DBackendCpu>()),
      cudaBackendImpl(std::make_unique<Water3DBackendCuda>()) {
    reset();
}

MACWater3D::~MACWater3D() = default;

MACWater3DBackend* MACWater3D::activeBackend() const {
    MACWater3DBackend* cpu = cpuBackendImpl.get();
    MACWater3DBackend* cuda = cudaBackendImpl.get();
    const bool canUseCuda = (cuda != nullptr) && cuda->available();

    // Both backends implement the MultiFLIP two-phase mode (the device path
    // in Water3D/water3d_cuda_twophase.cuh).
    switch (backendPreference) {
        case BackendPreference::CPU:
            return cpu;
        case BackendPreference::CUDA:
            return canUseCuda ? cuda : cpu;
        case BackendPreference::Auto:
        default:
            return canUseCuda ? cuda : cpu;
    }
}

bool MACWater3D::isCudaAvailable() const {
    return cudaBackendImpl != nullptr && cudaBackendImpl->available();
}

bool MACWater3D::isCudaEnabled() const {
    return isCudaAvailable() && activeBackend() == cudaBackendImpl.get();
}

void MACWater3D::markCudaHostStateDirtyAll() {
    cudaHostVelocityDirty = true;
    cudaHostPressureDirty = true;
    cudaHostVolumeDirty = true;
    cudaHostDerivedDirty = true;
    cudaHostParticlesDirty = true;
}

void MACWater3D::clearCudaHostStateDirtyAll() {
    cudaHostVelocityDirty = false;
    cudaHostPressureDirty = false;
    cudaHostVolumeDirty = false;
    cudaHostDerivedDirty = false;
    cudaHostParticlesDirty = false;
}

void MACWater3D::reset() {
    const int cellCount = std::max(1, nx * ny * nz);
    const int uCount = std::max(1, (nx + 1) * ny * nz);
    const int vCount = std::max(1, nx * (ny + 1) * nz);
    const int wCount = std::max(1, nx * ny * (nz + 1));

    water.assign((std::size_t)cellCount, 0.0f);
    pressure.assign((std::size_t)cellCount, 0.0f);
    pressureTmp.assign((std::size_t)cellCount, 0.0f);
    rhs.assign((std::size_t)cellCount, 0.0f);
    divergence.assign((std::size_t)cellCount, 0.0f);
    speed.assign((std::size_t)cellCount, 0.0f);

    liquid.assign((std::size_t)cellCount, (uint8_t)0);
    solid.assign((std::size_t)cellCount, (uint8_t)0);
    solidUser.assign((std::size_t)cellCount, (uint8_t)0);

    u.assign((std::size_t)uCount, 0.0f);
    v.assign((std::size_t)vCount, 0.0f);
    w.assign((std::size_t)wCount, 0.0f);

    uWeight.assign((std::size_t)uCount, 0.0f);
    vWeight.assign((std::size_t)vCount, 0.0f);
    wWeight.assign((std::size_t)wCount, 0.0f);

    uFaceOpen.assign((std::size_t)uCount, 1.0f);
    vFaceOpen.assign((std::size_t)vCount, 1.0f);
    wFaceOpen.assign((std::size_t)wCount, 1.0f);
    partialFacesPresent = false;

    uPrev.assign((std::size_t)uCount, 0.0f);
    vPrev.assign((std::size_t)vCount, 0.0f);
    wPrev.assign((std::size_t)wCount, 0.0f);

    uDelta.assign((std::size_t)uCount, 0.0f);
    vDelta.assign((std::size_t)vCount, 0.0f);
    wDelta.assign((std::size_t)wCount, 0.0f);

    uTmp.assign((std::size_t)uCount, 0.0f);
    vTmp.assign((std::size_t)vCount, 0.0f);
    wTmp.assign((std::size_t)wCount, 0.0f);

    // Two-phase state (used only with Params::twoPhase).
    uA.assign((std::size_t)uCount, 0.0f);
    vA.assign((std::size_t)vCount, 0.0f);
    wA.assign((std::size_t)wCount, 0.0f);
    uWeightA.assign((std::size_t)uCount, 0.0f);
    vWeightA.assign((std::size_t)vCount, 0.0f);
    wWeightA.assign((std::size_t)wCount, 0.0f);
    uPrevA.assign((std::size_t)uCount, 0.0f);
    vPrevA.assign((std::size_t)vCount, 0.0f);
    wPrevA.assign((std::size_t)wCount, 0.0f);
    uDeltaA.assign((std::size_t)uCount, 0.0f);
    vDeltaA.assign((std::size_t)vCount, 0.0f);
    wDeltaA.assign((std::size_t)wCount, 0.0f);
    validUA.clear();
    validVA.clear();
    validWA.clear();
    phi.clear();
    phiProj.clear();
    kappa.clear();
    gradPhiX.clear();
    gradPhiY.clear();
    gradPhiZ.clear();
    phiScratchA.clear();
    phiScratchB.clear();
    phiScratchC.clear();
    phiState.clear();
    faceFracU.clear(); faceFracV.clear(); faceFracW.clear();
    faceThetaU.clear(); faceThetaV.clear(); faceThetaW.clear();
    faceWeightU.clear(); faceWeightV.clear(); faceWeightW.clear();
    binOffsets.clear();
    binParticles.clear();
    particleCellIndex.clear();
    binCountL.clear();
    binCountA.clear();
    reseedCountsAir.assign((std::size_t)cellCount, 0);
    particleEscaped.clear();
    escapedList.clear();
    binLiquidTotal = 0;
    binAirTotal = 0;
    bumpedLastStep = 0;
    escapedLastStep = 0;
    airSpawnedLastStep = 0;
    liquidSpawnedFromPhiLastStep = 0;
    liquidVolumeLast = 0.0f;
    liquidVolumeTargetLast = 0.0f;
    volumeReference = 0.0f;
    volumeReferenceMass = -1.0f;

    validU.assign((std::size_t)uCount, (uint8_t)0);
    validV.assign((std::size_t)vCount, (uint8_t)0);
    validW.assign((std::size_t)wCount, (uint8_t)0);
    validUNext.assign((std::size_t)uCount, (uint8_t)0);
    validVNext.assign((std::size_t)vCount, (uint8_t)0);
    validWNext.assign((std::size_t)wCount, (uint8_t)0);
    extrapFrontierU.clear();
    extrapFrontierV.clear();
    extrapFrontierW.clear();
    extrapNextFrontierU.clear();
    extrapNextFrontierV.clear();
    extrapNextFrontierW.clear();

    viscosityActiveU.clear();
    viscosityActiveV.clear();
    viscosityActiveW.clear();

    uDiffusionStencil.clear();
    vDiffusionStencil.clear();
    wDiffusionStencil.clear();
    uDiffusionScratch = DiffusionScratchSet{};
    vDiffusionScratch = DiffusionScratchSet{};
    wDiffusionScratch = DiffusionScratchSet{};
    reseedCounts.assign((std::size_t)cellCount, 0);
    reseedOccupied.assign((std::size_t)cellCount, (uint8_t)0);
    reseedRegion.assign((std::size_t)cellCount, (uint8_t)0);
    relaxBucketCounts.assign((std::size_t)cellCount, 0);
    relaxBucketOffsets.assign((std::size_t)cellCount + 1u, 0);
    relaxBucketCursor.assign((std::size_t)cellCount, 0);
    relaxBucketParticles.clear();
    relaxMask.assign((std::size_t)cellCount, (uint8_t)0);
    relaxMaskDilated.assign((std::size_t)cellCount, (uint8_t)0);
    relaxMove.clear();
    relaxPending = false;
    pressureComponentLabel.assign((std::size_t)cellCount, -1);
    pressureComponentQueue.clear();
    pressureComponentCells.clear();
    diffusionStencilDirty = true;

    particles.clear();
    stepCounter = 0;
    targetMass = 0.0f;
    desiredMass = -1.0f;
    particlesLeftDomain = 0;
    reseededLastStep = 0;
    thinnedLastStep = 0;
    topologyDirty = true;
    lastPressureResidual = 0.0f;
    pressureRegion.clear();

    rebuildBorderSolids();
    applyBoundary();
    buildLiquidMask();
    rasterizeWaterField();

    if (MACWater3DBackend* backend = activeBackend()) {
        backend->activate(*this);
    } else {
        clearCudaHostStateDirtyAll();
        updateStats(0.0f);
        clearTransientStats(*this, 0.0f);
    }
}

void MACWater3D::reset(int NX, int NY, int NZ, float DX, float DT) {
    nx = NX;
    ny = NY;
    nz = NZ;
    dx = DX;
    dt = DT;
    reset();
}

void MACWater3D::setParams(const Params& newParams) {
    MACWater3DBackend* oldBackend = activeBackend();
    const bool wasTwoPhase = params.twoPhase;
    params = newParams;
    diffusionStencilDirty = true;

    // A backend change brings the device state home first; the air phase is
    // seeded or dropped with the two-phase toggle (the CUDA backend handles
    // its own particles in water3dCudaSetParams and seeds the air at its
    // first two-phase step).
    MACWater3DBackend* newBackend = activeBackend();
    if (newBackend != oldBackend && oldBackend != nullptr && oldBackend == cudaBackendImpl.get()) {
        oldBackend->syncHostAll(*this);
        clearCudaHostStateDirtyAll();
    }
    if (wasTwoPhase && !params.twoPhase) {
        removeAirParticles();
        phi.clear();
        phiProj.clear();
        kappa.clear();
    }
    if (!wasTwoPhase && params.twoPhase) {
        rebuildBorderSolids();
        if (newBackend == cpuBackendImpl.get()) seedAirPhase();
        volumeReferenceMass = -1.0f;   // the volume controller restarts from the next step
    }
    if (newBackend != oldBackend && newBackend != nullptr) {
        newBackend->activate(*this);
    }

    if (newBackend != nullptr) {
        newBackend->setParams(*this);
    } else {
        setParamsCpu();
    }
}

void MACWater3D::setParamsCpu() {
    rebuildBorderSolids();
    removeParticlesInSolids();
    enforceParticleBounds();
    buildLiquidMask();
    rasterizeWaterField();
    clearCudaHostStateDirtyAll();
    updateStats(0.0f);
    clearTransientStats(*this, 0.0f);
}

void MACWater3D::refreshStats(float stepMs) {
    derivedFieldsDirty = false;
    updateStats(stepMs);
    lastStats.pressureMs = 0.0f;
    lastStats.pressureIters = 0;
    lastStats.timings.reset();
    lastStats.timings.totalMs = stepMs;
}

void MACWater3D::syncHostAll() {
    if (!isCudaEnabled()) {
        clearCudaHostStateDirtyAll();
        return;
    }
    if (!cudaHostVelocityDirty && !cudaHostPressureDirty && !cudaHostVolumeDirty &&
        !cudaHostDerivedDirty && !cudaHostParticlesDirty) {
        return;
    }
    if (MACWater3DBackend* backend = activeBackend()) {
        backend->syncHostAll(*this);
    }
}

void MACWater3D::syncHostVolume() {
    if (!isCudaEnabled()) return;
    if (!cudaHostVolumeDirty) return;
    if (MACWater3DBackend* backend = activeBackend()) {
        backend->syncHostVolume(*this);
    }
}

void MACWater3D::syncHostParticles() {
    if (!isCudaEnabled()) return;
    if (!cudaHostParticlesDirty) return;
    if (MACWater3DBackend* backend = activeBackend()) {
        backend->syncHostParticles(*this);
    }
}

bool MACWater3D::blitVolumeToGL(unsigned int volumeTex, unsigned int solidTex, int bounds[6]) {
    if (!isCudaEnabled()) return false;
    MACWater3DBackend* backend = activeBackend();
    return backend != nullptr && backend->blitVolumeToGL(*this, volumeTex, solidTex, bounds);
}

void MACWater3D::syncHostDebugField(DebugField field) {
    if (!isCudaEnabled()) return;
    switch (field) {
        case DebugField::Water:
            syncHostVolume();
            return;
        case DebugField::Pressure:
            if (!cudaHostPressureDirty) return;
            break;
        case DebugField::Divergence:
        case DebugField::Speed:
        case DebugField::LevelSet:
            if (!cudaHostDerivedDirty) return;
            break;
    }
    if (MACWater3DBackend* backend = activeBackend()) {
        backend->syncHostDebugField(*this, field);
    }
}

void MACWater3D::setBackendPreference(BackendPreference newPreference) {
    MACWater3DBackend* oldBackend = activeBackend();
    backendPreference = newPreference;
    MACWater3DBackend* newBackend = activeBackend();
    if (oldBackend != newBackend && oldBackend == cudaBackendImpl.get()) {
        oldBackend->syncHostAll(*this);
        clearCudaHostStateDirtyAll();
    }
    if (newBackend != oldBackend && newBackend != nullptr) {
        newBackend->activate(*this);
    }
}

void MACWater3D::step() {
    if (MACWater3DBackend* backend = activeBackend()) {
        backend->step(*this);
    } else {
        stepCpu();
    }
}

void MACWater3D::stepCpu() {
    if (params.twoPhase) {
        stepCpuTwoPhase();
        return;
    }

    using clock = std::chrono::high_resolution_clock;
    const auto frameStart = clock::now();
    auto stageStart = frameStart;
    SimStageTimings timings;
    lastPressureSolveMs = 0.0f;
    lastPressureIterations = 0;
    ++stepCounter;

    auto markStage = [&](float& bucket) {
        const auto now = clock::now();
        bucket += std::chrono::duration<float, std::milli>(now - stageStart).count();
        stageStart = now;
    };

    // W3D_DEBUG_STAGES=1 prints the velocity magnitude after every stage.
    static const bool debugStages = (std::getenv("W3D_DEBUG_STAGES") != nullptr);
    auto debugStage = [&](const char* name) {
        if (!debugStages) return;
        float mu = 0.0f, mv = 0.0f, mw = 0.0f;
        int nonFinite = 0;
        for (float x : u) { if (!std::isfinite(x)) ++nonFinite; else mu = std::max(mu, std::fabs(x)); }
        for (float x : v) { if (!std::isfinite(x)) ++nonFinite; else mv = std::max(mv, std::fabs(x)); }
        for (float x : w) { if (!std::isfinite(x)) ++nonFinite; else mw = std::max(mw, std::fabs(x)); }
        float mp = 0.0f;
        for (float x : pressure) { if (std::isfinite(x)) mp = std::max(mp, std::fabs(x)); else ++nonFinite; }
        std::fprintf(stderr, "[w3d step %d] %-14s max|u|=%g max|v|=%g max|w|=%g max|p|=%g nonfinite=%d particles=%zu\n",
                     stepCounter, name, mu, mv, mw, mp, nonFinite, particles.size());
    };

    if (topologyDirty) rebuildBorderSolids();
    removeParticlesInSolids();
    enforceParticleBounds();
    // Energy audit (EnergyAudit), as in the two-phase step: the single-phase
    // step has no bumping and its density-projection work is not separated
    // from `dynamics`.
    const bool audit = energyAuditEnabled;
    ParticleEnergy auditLast;
    if (audit) auditLast = particleEnergy();
    auto auditMark = [&]() -> double {
        if (!audit) return 0.0;
        const ParticleEnergy now = particleEnergy();
        const double delta = now.total() - auditLast.total();
        auditLast = now;
        return delta;
    };
    // Push-apart of the particles seeded last step (reseeding or the brush)
    // and of their neighbours; same placement as the CUDA backend.
    relaxParticles(params.reseedRelaxIters, params.reseedRelaxStrength);
    if (audit) { energyAudit.relax += auditMark(); ++energyAudit.steps; }
    markStage(timings.setupMs);

    if (particles.empty()) {
        std::fill(u.begin(), u.end(), 0.0f);
        std::fill(v.begin(), v.end(), 0.0f);
        std::fill(w.begin(), w.end(), 0.0f);
        buildLiquidMask();
        markStage(timings.liquidMaskMs);
        applyBoundary();
        markStage(timings.boundaryMs);
        rasterizeWaterField();
        markStage(timings.rasterizeMs);

        auto statsStart = clock::now();
        updateStats(0.0f);
        auto statsEnd = clock::now();
        timings.statsMs += std::chrono::duration<float, std::milli>(statsEnd - statsStart).count();

        const float stepMs = std::chrono::duration<float, std::milli>(statsEnd - frameStart).count();
        clearCudaHostStateDirtyAll();
        lastStats.lastStepMs = stepMs;
        lastStats.pressureMs = 0.0f;
        lastStats.pressureIters = 0;
        lastStats.timings = timings;
        lastStats.timings.totalMs = stepMs;
        return;
    }

    particleToGrid();
    markStage(timings.particleToGridMs);
    debugStage("p2g");

    buildLiquidMask();
    markStage(timings.liquidMaskMs);

    // FLIP baseline: the grid velocity right after the transfer, so that the
    // delta handed back to particles contains gravity, viscosity and pressure.
    uPrev = u;
    vPrev = v;
    wPrev = w;
    markStage(timings.setupMs);

    // Viscosity acts on the transferred (projected last step) velocity,
    // before gravity: solving it after adding gravity let the no-slip wall
    // faces damp the uniform g*dt increment, a creeping flow that slowly
    // stirred still liquid.  Same order as the CUDA backend.
    diffuseVelocityImplicit();
    markStage(timings.diffuseVelocityMs);
    debugStage("viscosity");

    applyBoundary();
    markStage(timings.boundaryMs);

    applyExternalForces();
    markStage(timings.forcesMs);
    debugStage("forces");

    applyBoundary();
    markStage(timings.boundaryMs);

    projectLiquid();
    markStage(timings.projectMs);
    debugStage("pressure");

    applyBoundary();
    markStage(timings.boundaryMs);

    for (std::size_t i = 0; i < u.size(); ++i) uDelta[i] = u[i] - uPrev[i];
    for (std::size_t i = 0; i < v.size(); ++i) vDelta[i] = v[i] - vPrev[i];
    for (std::size_t i = 0; i < w.size(); ++i) wDelta[i] = w[i] - wPrev[i];
    markStage(timings.setupMs);

    extrapolateVelocity();
    markStage(timings.extrapolateMs);
    debugStage("extrapolate");

    applyBoundary();
    markStage(timings.boundaryMs);

    gridToParticles();
    markStage(timings.gridToParticlesMs);

    advectParticles();
    enforceParticleBounds();
    removeParticlesInSolids();
    if (audit) energyAudit.dynamics += auditMark();
    markStage(timings.advectParticlesMs);

    // Interior reseeding every reseedInterval steps (same schedule as the
    // CUDA backend); the seeded particles are relaxed at the start of the
    // next step.
    reseededLastStep = 0;
    thinnedLastStep = 0;
    if (params.reseedInterval <= 1 || (stepCounter % std::max(1, params.reseedInterval)) == 0) {
        reseedParticles();
        if (audit) energyAudit.reseedLiquid += auditMark();
    }
    applyDissipation();
    if (audit) energyAudit.dissipation += auditMark();
    markStage(timings.reseedMs);

    buildLiquidMask();
    markStage(timings.liquidMaskMs);

    rasterizeWaterField();
    markStage(timings.rasterizeMs);

    auto statsStart = clock::now();
    updateStats(0.0f);
    auto statsEnd = clock::now();
    timings.statsMs += std::chrono::duration<float, std::milli>(statsEnd - statsStart).count();

    const float stepMs = std::chrono::duration<float, std::milli>(statsEnd - frameStart).count();
    clearCudaHostStateDirtyAll();
    lastStats.lastStepMs = stepMs;
    lastStats.pressureMs = lastPressureSolveMs;
    lastStats.pressureIters = lastPressureIterations;
    lastStats.pressureResidual = lastPressureResidual;
    lastStats.timings = timings;
    lastStats.timings.totalMs = stepMs;
}

// MultiFLIP two-phase step (Water3D/water3d_twophase.h).  Same skeleton as
// stepCpu with the air as a second fluid: level set from both particle sets,
// per-phase transfers, bumping, one combined projection and per-phase
// advection and reseeding.
void MACWater3D::stepCpuTwoPhase() {
    using clock = std::chrono::high_resolution_clock;
    const auto frameStart = clock::now();
    auto stageStart = frameStart;
    SimStageTimings timings;
    lastPressureSolveMs = 0.0f;
    lastPressureIterations = 0;
    ++stepCounter;

    auto markStage = [&](float& bucket) {
        const auto now = clock::now();
        bucket += std::chrono::duration<float, std::milli>(now - stageStart).count();
        stageStart = now;
    };

    static const bool debugStages = (std::getenv("W3D_DEBUG_STAGES") != nullptr);
    auto debugStage = [&](const char* name) {
        if (!debugStages) return;
        auto maxAbs = [](const std::vector<float>& f, int& nonFinite) {
            float m = 0.0f;
            for (float x : f) { if (!std::isfinite(x)) ++nonFinite; else m = std::max(m, std::fabs(x)); }
            return m;
        };
        int nonFinite = 0;
        const float mu = maxAbs(u, nonFinite), mv = maxAbs(v, nonFinite), mw = maxAbs(w, nonFinite);
        const float ma = std::max({maxAbs(uA, nonFinite), maxAbs(vA, nonFinite), maxAbs(wA, nonFinite)});
        const float mp = maxAbs(pressure, nonFinite);
        std::fprintf(stderr, "[w3d step %d] %-14s max|u|=%g max|v|=%g max|w|=%g max|uA|=%g max|p|=%g nonfinite=%d particles=%zu (liquid %d, air %d) escaped=%d bumped=%d\n",
                     stepCounter, name, mu, mv, mw, ma, mp, nonFinite, particles.size(), binLiquidTotal, binAirTotal,
                     escapedLastStep, bumpedLastStep);
        // Where the fastest V face of each field sits, with its liquid
        // fraction, interface position and solver weight.
        auto report = [&](const char* label, const std::vector<float>& f) {
            std::size_t best = 0;
            float bestV = -1.0f;
            for (std::size_t i = 0; i < f.size(); ++i) if (std::fabs(f[i]) > bestV) { bestV = std::fabs(f[i]); best = i; }
            if (bestV < 0.0f) return;
            const int i = (int)(best % (std::size_t)nx);
            const std::size_t t = best / (std::size_t)nx;
            const int j = (int)(t % (std::size_t)(ny + 1));
            const int k = (int)(t / (std::size_t)(ny + 1));
            const float frac = (faceFracV.size() == f.size()) ? faceFracV[best] : -1.0f;
            const float theta = (faceThetaV.size() == f.size()) ? faceThetaV[best] : -1.0f;
            const float wgt = (faceWeightV.size() == f.size()) ? faceWeightV[best] : -1.0f;
            const int below = (j > 0) ? (int)liquid[(std::size_t)idxCell(i, j - 1, k)] : -1;
            const int above = (j < ny) ? (int)liquid[(std::size_t)idxCell(i, j, k)] : -1;
            const int sBelow = (j > 0) ? (int)solid[(std::size_t)idxCell(i, j - 1, k)] : -1;
            const int sAbove = (j < ny) ? (int)solid[(std::size_t)idxCell(i, j, k)] : -1;
            std::fprintf(stderr, "    %s max at face (%d,%d,%d) = %g frac=%g theta=%g weight=%g liquid(below,above)=(%d,%d) solid=(%d,%d)\n",
                         label, i, j, k, f[best], frac, theta, wgt, below, above, sBelow, sAbove);
        };
        report("v ", v);
        report("vA", vA);
    };

    if (topologyDirty) rebuildBorderSolids();
    removeParticlesInSolids();
    enforceParticleBounds();
    // Energy audit (EnergyAudit): the particles' mechanical energy between
    // the stages; `auditMark` returns the change since the previous mark.
    const bool audit = energyAuditEnabled;
    ParticleEnergy auditLast;
    if (audit) auditLast = particleEnergy();
    auto auditMark = [&](double* liquidPart = nullptr) -> double {
        if (!audit) return 0.0;
        const ParticleEnergy now = particleEnergy();
        const double delta = now.total() - auditLast.total();
        if (liquidPart != nullptr) *liquidPart = now.liquid() - auditLast.liquid();
        auditLast = now;
        return delta;
    };
    relaxParticles(params.reseedRelaxIters, params.reseedRelaxStrength);
    if (audit) { energyAudit.relax += auditMark(); ++energyAudit.steps; }
    // The air fills every cell without liquid the first time a scene runs
    // two-phase (scenes are usually seeded after setParams).
    buildParticleBins();
    if (binAirTotal == 0 && binLiquidTotal > 0) {
        seedAirPhase();
        buildParticleBins();
        (void)auditMark();   // the initial air fill is not a stage
    }
    markStage(timings.setupMs);

    if (particles.empty()) {
        std::fill(u.begin(), u.end(), 0.0f);
        std::fill(v.begin(), v.end(), 0.0f);
        std::fill(w.begin(), w.end(), 0.0f);
        std::fill(uA.begin(), uA.end(), 0.0f);
        std::fill(vA.begin(), vA.end(), 0.0f);
        std::fill(wA.begin(), wA.end(), 0.0f);
        buildLiquidMask();
        markStage(timings.liquidMaskMs);
        applyBoundary();
        markStage(timings.boundaryMs);
        rasterizeWaterField();
        markStage(timings.rasterizeMs);

        auto statsStart = clock::now();
        updateStats(0.0f);
        auto statsEnd = clock::now();
        timings.statsMs += std::chrono::duration<float, std::milli>(statsEnd - statsStart).count();

        const float stepMs = std::chrono::duration<float, std::milli>(statsEnd - frameStart).count();
        clearCudaHostStateDirtyAll();
        lastStats.lastStepMs = stepMs;
        lastStats.pressureMs = 0.0f;
        lastStats.pressureIters = 0;
        lastStats.timings = timings;
        lastStats.timings.totalMs = stepMs;
        return;
    }

    // 1. Level set from both particle sets; the liquid mask and the face
    //    fractions follow from it.
    buildLevelSet();
    buildFaceFractions();
    markStage(timings.liquidMaskMs);

    // 2. Particle -> grid per phase; faces no particle of a phase touched are
    //    extrapolated, the air field equals the liquid field inside the liquid.
    particleToGrid();
    markStage(timings.particleToGridMs);
    extrapolateTwoPhaseFields(false);
    applyBoundaryTo(u, v, w);
    applyBoundaryTo(uA, vA, wA);
    markStage(timings.extrapolateMs);
    debugStage("p2g");

    // 3. Bumping and escaped particles; the projection sees the carved level set.
    bumpParticles();
    if (audit) energyAudit.bump += auditMark();
    carveEscapedParticles();
    buildFaceFractions();
    markStage(timings.liquidMaskMs);

    uPrev = u;
    vPrev = v;
    wPrev = w;
    uPrevA = uA;
    vPrevA = vA;
    wPrevA = wA;
    markStage(timings.setupMs);

    // 4. Viscosity on the liquid field, gravity on both.
    diffuseVelocityImplicit();
    markStage(timings.diffuseVelocityMs);
    applyBoundaryTo(u, v, w);
    applyExternalForces();
    applyBoundaryTo(u, v, w);
    applyBoundaryTo(uA, vA, wA);
    markStage(timings.forcesMs);
    debugStage("forces");

    // 5. Combined projection.
    projectTwoPhase();
    markStage(timings.projectMs);
    debugStage("pressure");

    for (std::size_t i = 0; i < u.size(); ++i) { uDelta[i] = u[i] - uPrev[i]; uDeltaA[i] = uA[i] - uPrevA[i]; }
    for (std::size_t i = 0; i < v.size(); ++i) { vDelta[i] = v[i] - vPrev[i]; vDeltaA[i] = vA[i] - vPrevA[i]; }
    for (std::size_t i = 0; i < w.size(); ++i) { wDelta[i] = w[i] - wPrev[i]; wDeltaA[i] = wA[i] - wPrevA[i]; }
    markStage(timings.setupMs);

    // 6. Both fields extrapolated from the faces the projection defined.
    extrapolateTwoPhaseFields(true);
    applyBoundaryTo(u, v, w);
    applyBoundaryTo(uA, vA, wA);
    markStage(timings.extrapolateMs);
    debugStage("extrapolate");

    // 7. Grid -> particle and advection through the own phase's field.
    gridToParticles();
    markStage(timings.gridToParticlesMs);
    advectParticles();
    enforceParticleBounds();
    removeParticlesInSolids();
    if (audit) energyAudit.dynamics += auditMark();
    markStage(timings.advectParticlesMs);

    // 8. Reseeding: liquid interior on the usual schedule, air every step.
    reseededLastStep = 0;
    thinnedLastStep = 0;
    if (params.reseedInterval <= 1 || (stepCounter % std::max(1, params.reseedInterval)) == 0) {
        reseedParticles();
        if (audit) energyAudit.reseedLiquid += auditMark();
    } else {
        buildReseedCounts();
    }
    reseedAirParticles();
    if (audit) {
        double liquidPart = 0.0;
        const double total = auditMark(&liquidPart);
        energyAudit.liquidFromPhi += liquidPart;
        energyAudit.reseedAir += total - liquidPart;
    }
    applyDissipation();
    if (audit) energyAudit.dissipation += auditMark();
    markStage(timings.reseedMs);

    buildLiquidMask();
    markStage(timings.liquidMaskMs);

    rasterizeWaterField();
    markStage(timings.rasterizeMs);

    auto statsStart = clock::now();
    updateStats(0.0f);
    auto statsEnd = clock::now();
    timings.statsMs += std::chrono::duration<float, std::milli>(statsEnd - statsStart).count();

    const float stepMs = std::chrono::duration<float, std::milli>(statsEnd - frameStart).count();
    clearCudaHostStateDirtyAll();
    lastStats.lastStepMs = stepMs;
    lastStats.pressureMs = lastPressureSolveMs;
    lastStats.pressureIters = lastPressureIterations;
    lastStats.pressureResidual = lastPressureResidual;
    lastStats.timings = timings;
    lastStats.timings.totalMs = stepMs;
}

void MACWater3D::addWaterSourceSphere(const Vec3& center, float radius, const Vec3& velocity) {
    if (MACWater3DBackend* backend = activeBackend()) {
        backend->addWaterSourceSphere(*this, center, radius, velocity);
    } else {
        addWaterSourceSphereCpu(center, radius, velocity);
    }
}

void MACWater3D::addAirSourceSphere(const Vec3& center, float radius, const Vec3& velocity) {
    if (!params.twoPhase) return;
    if (MACWater3DBackend* backend = activeBackend()) {
        backend->addAirSourceSphere(*this, center, radius, velocity);
    } else {
        addAirSourceSphereCpu(center, radius, velocity);
    }
}

// Fills the cells of a sphere up to particlesPerCell.  Cells that already hold
// enough particles are skipped, so holding an interactive brush over the same
// spot does not pile particles up without bound.
void MACWater3D::addWaterSourceSphereCpu(const Vec3& center, float radius, const Vec3& velocity) {
    rebuildBorderSolids();

    const float r = std::max(0.0f, radius);
    if (r <= 0.0f || params.particlesPerCell <= 0) return;

    buildReseedCounts();

    const int minI = water3d_internal::clampi((int)std::floor((center.x - r) / dx), 0, nx - 1);
    const int maxI = water3d_internal::clampi((int)std::floor((center.x + r) / dx), 0, nx - 1);
    const int minJ = water3d_internal::clampi((int)std::floor((center.y - r) / dx), 0, ny - 1);
    const int maxJ = water3d_internal::clampi((int)std::floor((center.y + r) / dx), 0, ny - 1);
    const int minK = water3d_internal::clampi((int)std::floor((center.z - r) / dx), 0, nz - 1);
    const int maxK = water3d_internal::clampi((int)std::floor((center.z + r) / dx), 0, nz - 1);

    const float r2 = r * r;
    const int spawnPerCell = std::max(1, params.particlesPerCell);
    const int cellCount = nx * ny * nz;
    if ((int)relaxMask.size() != cellCount) relaxMask.assign((std::size_t)cellCount, (uint8_t)0);

    for (int k = minK; k <= maxK; ++k) {
        for (int j = minJ; j <= maxJ; ++j) {
            for (int i = minI; i <= maxI; ++i) {
                const int id = idxCell(i, j, k);
                if (solid[(std::size_t)id]) continue;

                const float cx = (i + 0.5f) * dx;
                const float cy = (j + 0.5f) * dx;
                const float cz = (k + 0.5f) * dx;
                const float d2 =
                    (cx - center.x) * (cx - center.x) +
                    (cy - center.y) * (cy - center.y) +
                    (cz - center.z) * (cz - center.z);
                if (d2 > r2) continue;

                liquid[(std::size_t)id] = 1;

                const int have = reseedCounts[(std::size_t)id];
                if (have >= spawnPerCell) continue;

                const int canSpawn = (params.maxParticles > 0)
                    ? std::max(0, params.maxParticles - (int)particles.size())
                    : spawnPerCell;
                const int spawnCount = std::min(spawnPerCell - have, canSpawn);

                for (int n = 0; n < spawnCount; ++n) {
                    uint32_t seed =
                        (uint32_t)(i + 73856093U * j + 19349663U * k + 83492791U * (n + 1) + stepCounter * 131U);
                    Particle p;
                    p.x = (i + 0.1f + 0.8f * water3d_internal::rand01(seed)) * dx;
                    p.y = (j + 0.1f + 0.8f * water3d_internal::rand01(seed)) * dx;
                    p.z = (k + 0.1f + 0.8f * water3d_internal::rand01(seed)) * dx;
                    p.u = velocity.x;
                    p.v = velocity.y;
                    p.w = velocity.z;
                    particles.push_back(p);
                    relaxMask[(std::size_t)id] = (uint8_t)1;   // relaxed at the start of the next step
                    relaxPending = true;

                    if (desiredMass >= 0.0f) {
                        desiredMass += 1.0f;
                    }
                }

                if (params.maxParticles > 0 && (int)particles.size() >= params.maxParticles) {
                    break;
                }
            }
        }
    }

    enforceParticleBounds();
    removeParticlesInSolids();
    removeAirInLiquidCells();
    buildLiquidMask();
    rasterizeWaterField();
    clearCudaHostStateDirtyAll();
    updateStats(0.0f);
    clearTransientStats(*this, 0.0f);
}

void MACWater3D::addParticlesDirect(const std::vector<Vec3>& positions,
                                    const std::vector<Vec3>& velocities) {
    if (MACWater3DBackend* backend = activeBackend()) {
        backend->addParticlesDirect(*this, positions, velocities);
    } else {
        addParticlesDirectCpu(positions, velocities);
    }
}

void MACWater3D::addParticlesDirectCpu(const std::vector<Vec3>& positions,
                                       const std::vector<Vec3>& velocities) {
    rebuildBorderSolids();
    if (positions.size() != velocities.size()) return;
    if (positions.empty()) return;

    const float invDx = (dx > 0.0f) ? (1.0f / dx) : 0.0f;
    const int N = static_cast<int>(positions.size());

    for (int p_idx = 0; p_idx < N; ++p_idx) {
        const int canSpawn = (params.maxParticles > 0)
            ? std::max(0, params.maxParticles - (int)particles.size())
            : 1;
        if (canSpawn <= 0) break;

        const Vec3& pos = positions[p_idx];
        const Vec3& vel = velocities[p_idx];

        const int i = static_cast<int>(std::floor(pos.x * invDx));
        const int j = static_cast<int>(std::floor(pos.y * invDx));
        const int k = static_cast<int>(std::floor(pos.z * invDx));
        if (i < 0 || i >= nx || j < 0 || j >= ny || k < 0 || k >= nz) continue;
        const int id = idxCell(i, j, k);
        if (solid[(std::size_t)id]) continue;

        liquid[(std::size_t)id] = 1;

        Particle p;
        p.x = pos.x; p.y = pos.y; p.z = pos.z;
        p.u = vel.x; p.v = vel.y; p.w = vel.z;
        particles.push_back(p);

        if (desiredMass >= 0.0f) {
            desiredMass += 1.0f;
        }
    }

    removeAirInLiquidCells();
    derivedFieldsDirty = true;
    clearCudaHostStateDirtyAll();
}

void MACWater3D::setVoxelSolids(const std::vector<uint8_t>& mask) {
    if (MACWater3DBackend* backend = activeBackend()) {
        backend->setVoxelSolids(*this, mask);
    } else {
        setVoxelSolidsCpu(mask);
    }
}

void MACWater3D::setVoxelSolidsCpu(const std::vector<uint8_t>& mask) {
    const int cellCount = std::max(1, nx * ny * nz);
    solidUser.assign((std::size_t)cellCount, (uint8_t)0);

    if ((int)mask.size() == cellCount) {
        solidUser = mask;
    }

    topologyDirty = true;
    diffusionStencilDirty = true;
    rebuildBorderSolids();
    removeParticlesInSolids();
    enforceParticleBounds();
    buildLiquidMask();
    applyBoundary();
    rasterizeWaterField();
    clearCudaHostStateDirtyAll();
    updateStats(0.0f);
    clearTransientStats(*this, 0.0f);
}

void MACWater3D::setFaceOpenFractions(const std::vector<float>& uOpen,
                                      const std::vector<float>& vOpen,
                                      const std::vector<float>& wOpen) {
    const std::size_t uCount = (std::size_t)std::max(1, (nx + 1) * ny * nz);
    const std::size_t vCount = (std::size_t)std::max(1, nx * (ny + 1) * nz);
    const std::size_t wCount = (std::size_t)std::max(1, nx * ny * (nz + 1));

    uFaceOpen.assign(uCount, 1.0f);
    vFaceOpen.assign(vCount, 1.0f);
    wFaceOpen.assign(wCount, 1.0f);

    if (uOpen.size() == uCount) uFaceOpen = uOpen;
    if (vOpen.size() == vCount) vFaceOpen = vOpen;
    if (wOpen.size() == wCount) wFaceOpen = wOpen;

    refreshPartialFaceFlag();

    if (MACWater3DBackend* backend = activeBackend()) {
        backend->faceOpenFractionsChanged(*this);
    } else {
        applyBoundary();
        derivedFieldsDirty = true;
        clearCudaHostStateDirtyAll();
    }
}

MACWater3D::SliceData MACWater3D::copyDebugSlice(SliceAxis axis, int index, DebugField field) {
    if (isCudaEnabled()) {
        syncHostDebugField(field);
    }

    const std::vector<float>* src = &water;
    switch (field) {
        case DebugField::Water:      src = &water; break;
        case DebugField::Pressure:   src = &pressure; break;
        case DebugField::Divergence:
            if (!isCudaEnabled()) ensureDerivedDebugFields();
            src = &divergence;
            break;
        case DebugField::Speed:
            if (!isCudaEnabled()) ensureDerivedDebugFields();
            src = &speed;
            break;
        case DebugField::LevelSet:
            src = &phi;
            break;
    }

    SliceData out;
    if (nx <= 0 || ny <= 0 || nz <= 0 || src->empty()) return out;

    if (axis == SliceAxis::XY) {
        const int kk = water3d_internal::clampi(index, 0, nz - 1);
        out.width = nx;
        out.height = ny;
        out.values.assign((std::size_t)nx * (std::size_t)ny, 0.0f);
        out.solid.assign((std::size_t)nx * (std::size_t)ny, (uint8_t)0);

        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                const int srcId = idxCell(i, j, kk);
                const int dstId = i + nx * j;
                out.values[(std::size_t)dstId] = (*src)[(std::size_t)srcId];
                out.solid[(std::size_t)dstId] = solid[(std::size_t)srcId];
            }
        }
        return out;
    }

    if (axis == SliceAxis::XZ) {
        const int jj = water3d_internal::clampi(index, 0, ny - 1);
        out.width = nx;
        out.height = nz;
        out.values.assign((std::size_t)nx * (std::size_t)nz, 0.0f);
        out.solid.assign((std::size_t)nx * (std::size_t)nz, (uint8_t)0);

        for (int k = 0; k < nz; ++k) {
            for (int i = 0; i < nx; ++i) {
                const int srcId = idxCell(i, jj, k);
                const int dstId = i + nx * k;
                out.values[(std::size_t)dstId] = (*src)[(std::size_t)srcId];
                out.solid[(std::size_t)dstId] = solid[(std::size_t)srcId];
            }
        }
        return out;
    }

    const int ii = water3d_internal::clampi(index, 0, nx - 1);
    out.width = ny;
    out.height = nz;
    out.values.assign((std::size_t)ny * (std::size_t)nz, 0.0f);
    out.solid.assign((std::size_t)ny * (std::size_t)nz, (uint8_t)0);

    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            const int srcId = idxCell(ii, j, k);
            const int dstId = j + ny * k;
            out.values[(std::size_t)dstId] = (*src)[(std::size_t)srcId];
            out.solid[(std::size_t)dstId] = solid[(std::size_t)srcId];
        }
    }

    return out;
}
