#include "mac_water3d.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <limits>
#include <sstream>

#include "Water3D/water3d_common.h"
#include "Water3D/water3d_solids.h"
#include "Water3D/water3d_particles.h"
#include "Water3D/water3d_grid.h"
#include "Water3D/water3d_pressure.h"
#include "Water3D/water3d_twophase.h"
#include "Water3D/water3d_fields.h"
#include "Water3D/water3d_slices.h"
#include "Water3D/water3d_cuda_backend.h"

namespace {
// Params::wallGhostMirror (2026-11-30, plan step 45): the first ghost layer of one face lattice behind every closed box
// wall takes the mirror image of the open side (tangential: even with free-slip walls, odd with no-slip; the wall-normal
// component: odd about the wall face, 2 u_wall - u_mirror).  The mirror sources are open faces and wall faces, which this
// pass never writes, so it works in place.  As water3dMirrorWallGhostsKernel on the card.
void mirrorBoxWallGhosts(std::vector<float>& f, int axis, int nx, int ny, int nz, int bt, bool openTop, bool outletX, bool freeSlip) {
    if (bt < 1) return;
    const int n[3] = {nx, ny, nz};
    const int s[3] = {nx + (axis == 0 ? 1 : 0), ny + (axis == 1 ? 1 : 0), nz + (axis == 2 ? 1 : 0)};
    if ((int)f.size() != s[0] * s[1] * s[2]) return;
    auto at = [&](const int* c) { return (std::size_t)(c[0] + s[0] * (c[1] + s[1] * c[2])); };
    for (int k = 0; k < s[2]; ++k)
        for (int j = 0; j < s[1]; ++j)
            for (int i = 0; i < s[0]; ++i) {
                const int c[3] = {i, j, k};
                int src[3] = {i, j, k}, wall = -1;
                float sign = 1.0f;
                bool ghost = false;
                for (int d = 0; d < 3; ++d) {
                    const bool highOpen = (d == 1 && openTop) || (d == 0 && outletX);
                    if (d == axis) {
                        if (c[d] == bt - 1) { src[d] = bt + 1; wall = bt; ghost = true; }
                        else if (!highOpen && c[d] == n[d] - bt + 1) { src[d] = n[d] - bt - 1; wall = n[d] - bt; ghost = true; }
                    } else {
                        if (c[d] == bt - 1) { src[d] = bt; ghost = true; if (!freeSlip) sign = -sign; }
                        else if (!highOpen && c[d] == n[d] - bt) { src[d] = n[d] - bt - 1; ghost = true; if (!freeSlip) sign = -sign; }
                    }
                }
                if (!ghost) continue;
                if (src[0] < 0 || src[1] < 0 || src[2] < 0 || src[0] >= s[0] || src[1] >= s[1] || src[2] >= s[2]) continue;
                float value = f[at(src)];
                if (wall >= 0) { int wc[3] = {src[0], src[1], src[2]}; wc[axis] = wall; value = 2.0f * f[at(wc)] - value; }
                f[at(c)] = sign * value;
            }
}
}  // namespace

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
    // Emitters (Water3D/water3d_emitter.h): ready particles (with phase and
    // APIC matrix) appended as they are; the nozzle bodies changed.
    virtual void addParticlesRaw(MACWater3D& sim,
                                 const std::vector<MACWater3D::Particle>& added,
                                 bool liquid) = 0;
    virtual void solidsChanged(MACWater3D& sim) = 0;
    // The host particle set was edited (MACWater3D::relocateForSolidChange,
    // after syncHostParticles): the backend takes it as a whole.
    virtual void particlesEdited(MACWater3D& sim) = 0;
    virtual void faceOpenFractionsChanged(MACWater3D& sim) = 0;
    virtual void syncHostAll(MACWater3D& sim) = 0;
    virtual void syncHostVolume(MACWater3D& sim) = 0;
    virtual void syncHostParticles(MACWater3D& sim) = 0;
    // MACWater3D::lookOnlyState (2026-12-02): false = not done here (the CPU: the host state is the state)
    virtual bool lookOnlyState(MACWater3D&, std::vector<float>&) { return false; }
    virtual void syncHostDebugField(MACWater3D& sim,
                                    MACWater3D::DebugField field) = 0;
    virtual bool blitVolumeToGL(MACWater3D&, unsigned int, unsigned int, int*) { return false; }
    // -1: not answered here (the caller works on the host arrays)
    virtual int sparseDisplayParticles(MACWater3D&, float, const float*, int, std::vector<float>&) { return -1; }
    virtual int inkDisplayParticles(MACWater3D&, float, float, int, std::vector<float>&) { return -1; }
    // Dye (Water3D/water3d_dye.h): false = not done here (the caller uses the host path: the CPU step on dyeC).
    virtual bool dyeStep(MACWater3D&, float) { return false; }
    virtual bool dyeDownload(MACWater3D&) { return false; }
    virtual bool dyeTotals(MACWater3D&, double*, float*, float*, float*) { return false; }
    virtual bool dyeSlab(MACWater3D&, float, float, std::vector<float>&) { return false; }
    virtual bool dyeTracersDownload(MACWater3D&) { return false; }
    virtual bool dyeBlitToGL(MACWater3D&, unsigned int, std::vector<unsigned char>*, int, int*) { return false; }   // the display volume into an OpenGL 3D texture
    virtual void setWaitHook(void (*)(void*), void*) {}   // MACWater3D::setWaitHook
    // Plan step 30 (2026-12-02): the single-phase level set of the current particles (MACWater3D::levelSetSnapshot); card only
    virtual bool levelSetSnapshot(MACWater3D&, std::vector<float>*, std::vector<float>*, std::vector<float>*, float*, double*, std::vector<float>*) { return false; }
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

    void addParticlesRaw(MACWater3D& sim,
                         const std::vector<MACWater3D::Particle>& added,
                         bool liquid) override {
        sim.addParticlesRawCpu(added, liquid);
    }

    void solidsChanged(MACWater3D& sim) override {
        sim.solidsChangedCpu();
    }

    void particlesEdited(MACWater3D& sim) override { (void)sim; }   // the host set is the state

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

// CUDA backend facade.  With the backend preference Auto the entry points use the CPU implementation while the card is
// missing or has failed.  A step is different since 2026-12-03 (MACWater3D::step, fault()): a card that fails during a
// step, or holds no buffers for the grid because it did not fit, raises a fault and the simulation stops; it does not
// go on with the CPU solver from stale data.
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
            std::fprintf(stderr, "[water3d] CUDA backend failed during a step.\n");   // what happens next: MACWater3D::step (a fault)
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

    void addParticlesRaw(MACWater3D& sim,
                         const std::vector<MACWater3D::Particle>& added,
                         bool liquid) override {
        if (!available()) {
            sim.addParticlesRawCpu(added, liquid);
            return;
        }
        water3dCudaAddParticlesRaw(backend_, sim, added, liquid);
        sim.markCudaHostStateDirtyAll();
        sim.derivedFieldsDirty = false;
    }

    void particlesEdited(MACWater3D& sim) override {
        if (!available()) return;
        water3dCudaReplaceParticles(backend_, sim);
        sim.markCudaHostStateDirtyAll();
        sim.derivedFieldsDirty = false;
    }

    void solidsChanged(MACWater3D& sim) override {
        if (!available()) {
            sim.solidsChangedCpu();
            return;
        }
        // The host mask too (the emitters test it); the device combines the
        // user's solids and the bodies (MACWater3D::deviceSolidMask).
        sim.rebuildBorderSolids();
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

    bool lookOnlyState(MACWater3D& sim, std::vector<float>& posVel) override {
        if (!available()) return false;
        return water3dCudaLookOnlyState(backend_, sim, posVel);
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

    int sparseDisplayParticles(MACWater3D& sim, float iso, const float* eye, int cap, std::vector<float>& out) override {
        if (!available()) return -1;
        return water3dCudaSparseParticles(backend_, sim, iso, eye, cap, out);
    }

    int inkDisplayParticles(MACWater3D& sim, float zLo, float zHi, int cap, std::vector<float>& out) override {
        if (!available()) return -1;
        return water3dCudaInkParticles(backend_, sim, zLo, zHi, cap, out);
    }

    bool dyeStep(MACWater3D& sim, float stepDt) override {
        if (!available()) return false;
        if (!water3dCudaDyeStep(backend_, sim, stepDt)) return false;
        sim.dyeHostStale = true;
        sim.dyeTrHostStale = sim.dyeTracersOn();
        sim.dyeGridStale = false;       // the tracers and their count live on the card
        sim.dyeDepositTentNow = -1;
        return true;
    }
    bool dyeDownload(MACWater3D& sim) override { return available() && water3dCudaDyeDownload(backend_, sim); }
    bool dyeTotals(MACWater3D& sim, double* inside, float* lo, float* hi, float* sumHi) override {
        return available() && water3dCudaDyeTotals(backend_, sim, inside, lo, hi, sumHi);
    }
    bool dyeSlab(MACWater3D& sim, float zLo, float zHi, std::vector<float>& out) override {
        return available() && water3dCudaDyeSlab(backend_, sim, zLo, zHi, out);
    }
    bool dyeTracersDownload(MACWater3D& sim) override { return available() && water3dCudaDyeTracersDownload(backend_, sim); }
    bool dyeBlitToGL(MACWater3D& sim, unsigned int texture, std::vector<unsigned char>* occupancy, int occBlock, int dims[3]) override {
        return available() && water3dCudaDyeBlitToGL(backend_, sim, texture, occupancy, occBlock, dims);
    }
    void setWaitHook(void (*hook)(void*), void* user) override { if (available()) water3dCudaSetWaitHook(backend_, hook, user); }
    bool levelSetSnapshot(MACWater3D& sim, std::vector<float>* phi, std::vector<float>* kappa, std::vector<float>* grad,
                          float* buildMs, double* volumeM3, std::vector<float>* rawPhi) override {
        return available() && water3dCudaLevelSetSnapshot(backend_, sim, phi, kappa, grad, buildMs, volumeM3, rawPhi);
    }

private:
    MACWater3DCudaBackend* backend_ = nullptr;
};


// Emitter members (defined after the backend classes: they call them).
#include "Water3D/water3d_emitter.h"
#include "Water3D/water3d_solid_sdf.h"
#include "Water3D/water3d_dye.h"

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

// ---- Faults (2026-12-03): what stops a simulation, said once and kept (mac_water3d.h, fault()) ----
const char* MACWater3D::faultName(Fault f) {
    switch (f) {
        case Fault::None: return "none";
        case Fault::NonFinite: return "non-finite values";
        case Fault::DeviceFailed: return "graphics card failed";
        case Fault::OutOfMemory: return "graphics card out of memory";
        case Fault::BackendUnavailable: return "graphics card not available";
        case Fault::Diverged: return "diverged";
    }
    return "unknown";
}

void MACWater3D::raiseFault(Fault f, const std::string& message) {
    if (f == Fault::None || faultCode != Fault::None) return;   // the first fault is the one reported
    faultCode = f;
    faultText = message;
    std::fprintf(stderr, "[water3d] FAULT (%s) at step %d, t = %.6f s: %s\n", faultName(f), stepCounter, emitterClock, message.c_str());
    std::fflush(stderr);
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
    clearFault();   // a new scene starts clean (fault(), 2026-12-03)
    cudaSteppedOnce = false;
    reflectionTotals = ReflectionLimitTotals();
    solveTotals = PressureSolveTotals();
    incDt = 0.0f;   // Params::viscosityPressurePredictor: no pressure push of a last step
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
    resetAirPockets();
    airPocketLabel.clear();
    airPocketStack.clear();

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
    // Emitters stay configured; their clock and bookkeeping start over and
    // their bodies are rebuilt for this grid at the next step (refreshEmitters).
    emitterClock = 0.0;
    resetEmitterBookkeeping();
    solidEmitter.clear();
    solidCombined.clear();
    // SDF solids are kept and rebuilt for this grid at the next step (or
    // refreshSolids(), before seeding a scene around them).
    solidSdf.clear();
    solidPhiNode.clear();
    cellOpenFrac.clear();
    sdfSolidsPresent = false;
    sdfSolidsDirty = !solidsRt.empty();
    if (emitterBC.any() || !emitterBC.viscFace.empty()) {
        const unsigned version = emitterBC.version + 1u;
        emitterBC = EmitterBoundary{};
        emitterBC.version = version;
    }
    if (!inflowSideMask.empty() || !inflowSideKey.empty()) {   // Params::inflowParticlesToFace: rebuilt at the next step
        inflowSideMask.clear();
        inflowSideKey.clear();
        ++inflowSideVersion;
    }
    emitterGeometryDirty = true;
    particlesLeftDomain = 0;
    particlesSpilledRim = 0;
    particlesLeftTop = 0;
    reseededLastStep = 0;
    thinnedLastStep = 0;
    resetInkCounters();
    // the dye starts empty (the settings dyeEnabled, dyeFactor, dyePorts stay)
    dyeC.clear(); dyeHat.clear(); dyeNew.clear(); dyeFlags.clear(); dyeInlet.clear();
    dyeU.clear(); dyeV.clear(); dyeW.clear();
    dyeFactorNow = 0;
    dyeInflowKey.clear();
    dyeGeomSdf = 0xFFFFFFFFu;
    dyeIn = dyeOut = 0;
    for (int ch = 0; ch < kDyeChannels; ++ch) { dyeEmitted[ch] = dyeLeft[ch] = 0.0; dyeTracersIn[ch] = dyeTracersOut[ch] = 0; }
    dyeSteps = 0;
    dyeHostStale = false;
    dyeReloadDevice = true;
    // the tracers (2026-11-28)
    dyeTr.clear(); dyeTrNew.clear(); dyeSeedPhase.clear(); dyeSeedSerial.clear();
    dyeU0.clear(); dyeV0.clear(); dyeW0.clear(); dyeUm.clear(); dyeVm.clear(); dyeWm.clear();
    dyeNormCell.clear(); dyeNormTent.clear(); dyeNormOwn.clear(); dyeNear.clear();
    ++dyeNormVersion;
    dyeTracersPushed = 0;
    dyeTracersDropped = 0; dyeTracerSlots = 0; dyeTracerStoreMB = 0.0;
    dyeSchemeNow = -1; dyeTracersPerAxisNow = 0; dyeFluidCells = 0;
    dyeGridStale = false; dyePrevField = false; dyeDepositTentNow = -1; dyeTrHostStale = false;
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

float MACWater3D::boxLengthScale() const {
    if (!(params.referenceBoxSize > 0.0f)) return 1.0f;
    double L = (double)dx * (double)std::max({nx, ny, nz, 1}) / (double)params.referenceBoxSize;
    if (!(L > 0.0) || !std::isfinite(L)) return 1.0f;
    // Five significant digits: dx carries the float rounding of box / cells
    // (6e-8 relative), which must not make a 1 m box differ from the
    // reference box, nor a 0.25 m box from a quarter of it.
    const double digits = std::pow(10.0, 4.0 - std::floor(std::log10(L)));
    L = std::round(L * digits) / digits;
    return (float)L;
}

MACWater3D::TimeStepLimits MACWater3D::timeStepLimits(float dtCap, float cfl, float maxSpeed, float dtFloor) const {
    TimeStepLimits out;
    const float inf = std::numeric_limits<float>::infinity();
    out.capillary = capillaryTimeStep();   // Params::capillaryPressure (plan step 31): part of the cap; infinite when off
    if (out.capillary < dtCap) dtCap = out.capillary;
    out.cap = dtCap;
    out.cellCrossing = (cfl > 0.0f) ? cfl * dx / std::max(maxSpeed, 1.0e-6f) : inf;
    // Nozzle streams (EmitterStatus): every stream on within the next cap
    // leaves its opening at most min(cfl, kEmitterMaxCfl) cells per step.
    out.emitter = emitters.empty() ? inf : emitterStreamStepLimit(cfl, dtCap);
    const bool streamBinds = out.emitter < out.cellCrossing;
    if (streamBinds) out.cellCrossing = out.emitter;
    out.gravity = gravityTimeStep(dx, params.gravity, params.gravityStepLimit);
    out.dt = std::min(dtCap, out.cellCrossing);
    out.binding = (out.cellCrossing < dtCap) ? (streamBinds ? StepLimit::Emitter : StepLimit::CellCrossing) : StepLimit::Cap;
    if (out.gravity < out.dt) {
        out.dt = out.gravity;
        out.binding = StepLimit::Gravity;
    }
    if (dtFloor > out.dt) {
        out.dt = dtFloor;
        out.binding = StepLimit::Floor;
    }
    return out;
}

float MACWater3D::capillaryTimeStep() const {
    if (!params.capillaryPressure || params.twoPhase) return std::numeric_limits<float>::infinity();
    const float sigma = params.surfaceTension > 0.0f ? params.surfaceTension : 0.072f;
    const float rho = params.liquidDensity > 0.0f ? params.liquidDensity : 1000.0f;
    const float factor = params.capillaryStepFactor > 0.0f ? params.capillaryStepFactor : 1.0f;
    return factor * std::sqrt(rho * dx * dx * dx / (4.0f * 3.14159265f * sigma));
}

float MACWater3D::gravityTimeStep(float cellSize, float gravity, float gravityStepLimit) {
    const float g = std::fabs(gravity);
    if (!(gravityStepLimit > 0.0f) || !(g > 0.0f)) return std::numeric_limits<float>::infinity();
    return std::sqrt(gravityStepLimit * cellSize / g);
}

const char* MACWater3D::stepLimitName(StepLimit limit) {
    switch (limit) {
        case StepLimit::CellCrossing: return "cell crossing";
        case StepLimit::Gravity:      return "gravity";
        case StepLimit::Floor:        return "floor";
        case StepLimit::Emitter:      return "nozzle stream";
        case StepLimit::Cap:
        default:                      return "cap";
    }
}

float MACWater3D::flipBlendForStep(float stepDt) const {
    const float blend = water3d_internal::clamp01(params.flipBlend);
    const float refTime = effectiveFlipBlendRefTime();
    if (!(refTime > 0.0f) || !(stepDt > 0.0f) || blend <= 0.0f || blend >= 1.0f) return blend;
    const float exponent = stepDt / refTime;
    // A step of exactly the reference time uses flipBlend as written.
    return (exponent == 1.0f) ? blend : std::pow(blend, exponent);
}

bool MACWater3D::faceTouchesCutCell(int axis, int i, int j, int k) const {
    if (cellOpenFrac.empty()) return false;
    auto cut = [&](int ci, int cj, int ck) {
        if (ci < 0 || cj < 0 || ck < 0 || ci >= nx || cj >= ny || ck >= nz) return false;
        return cellOpenFrac[(std::size_t)idxCell(ci, cj, ck)] < 1.0f;
    };
    int ai = i, aj = j, ak = k;
    if (axis == 0) --ai; else if (axis == 1) --aj; else --ak;
    return cut(ai, aj, ak) || cut(i, j, k);
}

bool MACWater3D::faceDefinedByProjection(int axis, int i, int j, int k) const {
    auto liquidCellAt = [&](int ci, int cj, int ck) -> bool {
        if (ci < 0 || cj < 0 || ck < 0 || ci >= nx || cj >= ny || ck >= nz) return false;
        const int id = idxCell(ci, cj, ck);
        return liquid[(std::size_t)id] != 0 && solid[(std::size_t)id] == 0;
    };
    const int id = (axis == 0) ? idxU(i, j, k) : (axis == 1) ? idxV(i, j, k) : idxW(i, j, k);
    if (sdfSolidsPresent && water3d_internal::faceOpenCoeff(
            (axis == 0 ? uFaceOpen : axis == 1 ? vFaceOpen : wFaceOpen)[(std::size_t)id]) <= 0.0f) return false;
    int ai = i, aj = j, ak = k;
    if (axis == 0) --ai; else if (axis == 1) --aj; else --ak;
    return liquidCellAt(ai, aj, ak) || liquidCellAt(i, j, k);
}

// Params::pressureReflection: the reflected change (uDelta = r (u - u_before)) continues into the faces behind a
// wall the way the velocity does.  Left at zero there, the particles next to a FREE-SLIP wall got less of every push
// than the rest and the wall dragged (the first face row of an inviscid uniform channel ran at 0.77 of the mean).
// Held faces stay 0 (no-slip box walls: as before); SDF solids with wall friction keep 0 on their closed faces (as
// before), free-slip ones take the free-slip constraint.
void MACWater3D::extrapolateReflectedChange() {
    extrapolateMacField(
        uDelta, vDelta, wDelta, validU, validV, validW, validUNext, validVNext, validWNext,
        extrapFrontierU, extrapFrontierV, extrapFrontierW, extrapNextFrontierU, extrapNextFrontierV, extrapNextFrontierW,
        params.extrapolationIters,
        [&](int axis, int i, int j, int k, int) { return faceDefinedByProjection(axis, i, j, k); });
    if (!sdfSolidsPresent) return;
    if (frictionOn()) {
        for (std::size_t i = 0; i < uDelta.size(); ++i) if (sdfClosedFace(uFaceOpen, (int)i)) uDelta[i] = 0.0f;
        for (std::size_t i = 0; i < vDelta.size(); ++i) if (sdfClosedFace(vFaceOpen, (int)i)) vDelta[i] = 0.0f;
        for (std::size_t i = 0; i < wDelta.size(); ++i) if (sdfClosedFace(wFaceOpen, (int)i)) wDelta[i] = 0.0f;
    } else {
        constrainSolidFaces(uDelta, vDelta, wDelta);
    }
}

// Params::pressureReflectionSmoothLimit (2026-12-03): uDelta = r (u - u_before) keeps only the share of the push that
// is smooth in time; an impulse (an impact) is not handed on.  The rule is written out at the parameter; the CUDA step
// does the same in reflectPushSpeedKernel, reflectShareKernel and reflectDeltaSharedKernel.
void MACWater3D::limitReflectedChange() {
    lastStats.reflectionLimitedCells = 0;
    lastStats.reflectionStoppedCells = 0;
    const float limitB = reflectionSmoothLimitInUse();
    if (limitB <= 0.0f) return;
    const std::size_t n = (std::size_t)nx * ny * nz;
    if (liquid.size() != n || solid.size() != n) return;
    reflectShare.assign(n, 0.0f);     // pass 1: the push, squared; pass 2: the share
    reflectSpeedSq.assign(n, 0.0f);
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                const std::size_t c = (std::size_t)idxCell(i, j, k);
                if (!liquid[c] || solid[c]) continue;
                const std::size_t fu0 = (std::size_t)idxU(i, j, k), fu1 = (std::size_t)idxU(i + 1, j, k);
                const std::size_t fv0 = (std::size_t)idxV(i, j, k), fv1 = (std::size_t)idxV(i, j + 1, k);
                const std::size_t fw0 = (std::size_t)idxW(i, j, k), fw1 = (std::size_t)idxW(i, j, k + 1);
                float a[6] = {u[fu0], u[fu1], v[fv0], v[fv1], w[fw0], w[fw1]};
                float r[6] = {uRef[fu0], uRef[fu1], vRef[fv0], vRef[fv1], wRef[fw0], wRef[fw1]};
                // A face an SDF solid closes carries no flow and is no part of the push.  On the card the viscosity pass has
                // set such faces to 0 before the reference is taken; here the reference still holds what the particles
                // wrote there, which read as a push of that size and switched the reflection off along every plate where
                // the water moves (2026-12-04, review G, difference 4: the CPU twin now counts what the card counts).
                const bool shut[6] = {sdfClosedFace(uFaceOpen, (int)fu0), sdfClosedFace(uFaceOpen, (int)fu1), sdfClosedFace(vFaceOpen, (int)fv0),
                                      sdfClosedFace(vFaceOpen, (int)fv1), sdfClosedFace(wFaceOpen, (int)fw0), sdfClosedFace(wFaceOpen, (int)fw1)};
                for (int t = 0; t < 6; ++t) if (shut[t]) { a[t] = 0.0f; r[t] = 0.0f; }
                float push = 0.0f, after = 0.0f, before = 0.0f;
                for (int t = 0; t < 6; ++t) { const float d = a[t] - r[t]; push += d * d; after += a[t] * a[t]; before += r[t] * r[t]; }
                reflectShare[c] = 0.5f * push;
                reflectSpeedSq[c] = 0.5f * std::max(after, before);
            }
    const float allow = reflectionSmoothAllowance();
    int limited = 0, stopped = 0;
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                const std::size_t c = (std::size_t)idxCell(i, j, k);
                if (!liquid[c] || solid[c]) { reflectShare[c] = 1.0f; continue; }
                float fastest = 0.0f;
                for (int dk = -1; dk <= 1; ++dk)
                    for (int dj = -1; dj <= 1; ++dj)
                        for (int di = -1; di <= 1; ++di) {
                            const int qi = i + di, qj = j + dj, qk = k + dk;
                            if (qi < 0 || qj < 0 || qk < 0 || qi >= nx || qj >= ny || qk >= nz) continue;
                            fastest = std::max(fastest, reflectSpeedSq[(std::size_t)idxCell(qi, qj, qk)]);
                        }
                const float cap = limitB * std::sqrt(fastest) + allow;
                const float push = std::sqrt(reflectShare[c]);
                float share = 1.0f;
                if (push > cap) share = (cap > 0.0f) ? std::max(0.0f, 2.0f - push / cap) : 0.0f;
                reflectShare[c] = share;
                if (share < 1.0f) { ++limited; if (share <= 0.0f) ++stopped; }
            }
    lastStats.reflectionLimitedCells = limited;
    lastStats.reflectionStoppedCells = stopped;
    if (limited == 0) return;   // nothing to change: the step as without the limit, to the bit
    auto shareOf = [&](int i, int j, int k) -> float {
        if (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz) return 1.0f;
        return reflectShare[(std::size_t)idxCell(i, j, k)];
    };
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i <= nx; ++i) {
                const float s = std::min(shareOf(i - 1, j, k), shareOf(i, j, k));
                if (s < 1.0f) uDelta[(std::size_t)idxU(i, j, k)] *= s;
            }
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i < nx; ++i) {
                const float s = std::min(shareOf(i, j - 1, k), shareOf(i, j, k));
                if (s < 1.0f) vDelta[(std::size_t)idxV(i, j, k)] *= s;
            }
    for (int k = 0; k <= nz; ++k)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                const float s = std::min(shareOf(i, j, k - 1), shareOf(i, j, k));
                if (s < 1.0f) wDelta[(std::size_t)idxW(i, j, k)] *= s;
            }
}

// Params::densityCorrectsPositions: the density target alone through the projection's solve, on a zero field.
// What comes out on the faces is the correction field (its divergence is the target); the particles' positions
// are moved through it in advectParticles, the velocity field and the pressure are left as they are.
void MACWater3D::solveDensityCorrection() {
    if (corrU.size() != u.size()) corrU.assign(u.size(), 0.0f); else std::fill(corrU.begin(), corrU.end(), 0.0f);
    if (corrV.size() != v.size()) corrV.assign(v.size(), 0.0f); else std::fill(corrV.begin(), corrV.end(), 0.0f);
    if (corrW.size() != w.size()) corrW.assign(w.size(), 0.0f); else std::fill(corrW.begin(), corrW.end(), 0.0f);
    if (densityPsi.size() != pressure.size()) densityPsi.assign(pressure.size(), 0.0f);
    const float ms = lastPressureSolveMs, res = lastPressureResidual, pre = preProjectionMaxDivergence, post = postProjectionMaxDivergence;
    const int its = lastPressureIterations;
    u.swap(corrU); v.swap(corrV); w.swap(corrW); pressure.swap(densityPsi);
    projectionDensityOnly = true;
    projectLiquid();
    projectionDensityOnly = false;
    u.swap(corrU); v.swap(corrV); w.swap(corrW); pressure.swap(densityPsi);
    lastPressureSolveMs += ms; lastPressureResidual = res; lastPressureIterations = its;
    preProjectionMaxDivergence = pre; postProjectionMaxDivergence = post;
    densityCorrectionReady = true;
}

// Params::transferCompensation (XPIC(2)): the particles take the field (uDelta), give it back to the grid at
// their places (T uDelta, into u / v / w, whose own values wait in uTmp / vTmp / wTmp) and the field gets
// c x the difference.  The boundary faces come back with their boundary values, so they do not change.
void MACWater3D::compensateTransfer(float c, int iters) {
    const bool more = iters > 1;
    const float cCut = c * std::max(0.0f, std::min(1.0f, params.transferCompensationCutCells));   // next to a cut cell
    // Params::transferCompensationSurfaceBand (2026-11-30): no compensation on faces within `band` cells of air (as the CUDA step)
    const int band = std::max(0, params.transferCompensationSurfaceBand);
    std::vector<uint8_t> nearAir;
    if (band > 0) {
        nearAir.assign((std::size_t)nx * ny * nz, 0);
        for (std::size_t q = 0; q < nearAir.size(); ++q) nearAir[q] = (!liquid[q] && !solid[q]) ? 1 : 0;
        std::vector<uint8_t> nxt(nearAir.size());
        for (int d = 0; d < band; ++d) {
            for (int k = 0; k < nz; ++k)
                for (int j = 0; j < ny; ++j)
                    for (int i = 0; i < nx; ++i) {
                        uint8_t v = nearAir[(std::size_t)idxCell(i, j, k)];
                        for (int dk = -1; dk <= 1 && !v; ++dk)
                            for (int dj = -1; dj <= 1 && !v; ++dj)
                                for (int di = -1; di <= 1 && !v; ++di) {
                                    const int a = i + di, b2 = j + dj, c2 = k + dk;
                                    if (a < 0 || b2 < 0 || c2 < 0 || a >= nx || b2 >= ny || c2 >= nz) continue;
                                    v = nearAir[(std::size_t)idxCell(a, b2, c2)];
                                }
                        nxt[(std::size_t)idxCell(i, j, k)] = v;
                    }
            nearAir.swap(nxt);
        }
        if (params.transferCompensationThinOnly) {   // only where a solid is as near: thin water (as the CUDA step)
            std::vector<uint8_t> nearSolid(nearAir.size());
            for (std::size_t q = 0; q < nearSolid.size(); ++q) nearSolid[q] = solid[q] ? 1 : 0;
            for (int d = 0; d < band; ++d) {
                for (int k = 0; k < nz; ++k)
                    for (int j = 0; j < ny; ++j)
                        for (int i = 0; i < nx; ++i) {
                            uint8_t v = nearSolid[(std::size_t)idxCell(i, j, k)];
                            for (int dk = -1; dk <= 1 && !v; ++dk)
                                for (int dj = -1; dj <= 1 && !v; ++dj)
                                    for (int di = -1; di <= 1 && !v; ++di) {
                                        const int a = i + di, b2 = j + dj, c2 = k + dk;
                                        if (a < 0 || b2 < 0 || c2 < 0 || a >= nx || b2 >= ny || c2 >= nz) continue;
                                        v = nearSolid[(std::size_t)idxCell(a, b2, c2)];
                                    }
                            nxt[(std::size_t)idxCell(i, j, k)] = v;
                        }
                nearSolid.swap(nxt);
            }
            for (std::size_t q = 0; q < nearAir.size(); ++q) nearAir[q] = (nearAir[q] && nearSolid[q]) ? 1 : 0;
        }
    }
    // Params::transferCompensationMaxShare (2026-11-30): each correction at most this share of the local speed (as the CUDA step)
    const float share = std::max(0.0f, params.transferCompensationMaxShare);
    auto bounded = [&](int axis, int i, int j, int k, float corr, float target) -> float {
        if (share <= 0.0f) return corr;
        float spd2 = target * target;
        if (more) {
            auto vAt = [&](int a, int b, int cc) { a = std::clamp(a, 0, nx - 1); b = std::clamp(b, 0, ny); cc = std::clamp(cc, 0, nz - 1); return vRef[(std::size_t)idxV(a, b, cc)]; };
            auto uAt = [&](int a, int b, int cc) { a = std::clamp(a, 0, nx); b = std::clamp(b, 0, ny - 1); cc = std::clamp(cc, 0, nz - 1); return uRef[(std::size_t)idxU(a, b, cc)]; };
            auto wAt = [&](int a, int b, int cc) { a = std::clamp(a, 0, nx - 1); b = std::clamp(b, 0, ny - 1); cc = std::clamp(cc, 0, nz); return wRef[(std::size_t)idxW(a, b, cc)]; };
            float p, q;
            if (axis == 0) { p = 0.25f * (vAt(i - 1, j, k) + vAt(i - 1, j + 1, k) + vAt(i, j, k) + vAt(i, j + 1, k));
                             q = 0.25f * (wAt(i - 1, j, k) + wAt(i - 1, j, k + 1) + wAt(i, j, k) + wAt(i, j, k + 1)); }
            else if (axis == 1) { p = 0.25f * (uAt(i, j - 1, k) + uAt(i + 1, j - 1, k) + uAt(i, j, k) + uAt(i + 1, j, k));
                                  q = 0.25f * (wAt(i, j - 1, k) + wAt(i, j - 1, k + 1) + wAt(i, j, k) + wAt(i, j, k + 1)); }
            else { p = 0.25f * (uAt(i, j, k - 1) + uAt(i + 1, j, k - 1) + uAt(i, j, k) + uAt(i + 1, j, k));
                   q = 0.25f * (vAt(i, j, k - 1) + vAt(i, j + 1, k - 1) + vAt(i, j, k) + vAt(i, j + 1, k)); }
            spd2 += p * p + q * q;
        }
        const float lim = share * (std::sqrt(spd2) + 1.0e-3f);
        return std::min(std::max(corr, -lim), lim);
    };
    auto oneSided = [&](int axis, int i, int j, int k) -> bool {
        if (nearAir.empty()) return false;
        int ai = i, aj = j, ak = k;
        if (axis == 0) --ai; else if (axis == 1) --aj; else --ak;
        return (ai >= 0 && aj >= 0 && ak >= 0 && nearAir[(std::size_t)idxCell(ai, aj, ak)]) ||
               (i < nx && j < ny && k < nz && nearAir[(std::size_t)idxCell(i, j, k)]);
    };
    if (more) { uRef = uDelta; vRef = vDelta; wRef = wDelta; }   // the target (uRef.. are free after the reflection)
    const std::vector<float>& tu = more ? uRef : uDelta;
    const std::vector<float>& tv = more ? vRef : vDelta;
    const std::vector<float>& tw = more ? wRef : wDelta;
    for (int it = 0; it < std::max(1, iters); ++it) {
        gridToParticles();   // reads uDelta (transferFixOn)
        u.swap(uTmp); v.swap(vTmp); w.swap(wTmp);
        particleToGrid();
        for (int k = 0; k < nz; ++k)
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i <= nx; ++i) {
                    const std::size_t id = (std::size_t)idxU(i, j, k);
                    if (uWeight[id] > 1e-6f && faceDefinedByProjection(0, i, j, k) && !oneSided(0, i, j, k)) uDelta[id] += bounded(0, i, j, k, (faceTouchesCutCell(0, i, j, k) ? cCut : c) * (tu[id] - u[id]), tu[id]);
                }
        for (int k = 0; k < nz; ++k)
            for (int j = 0; j <= ny; ++j)
                for (int i = 0; i < nx; ++i) {
                    const std::size_t id = (std::size_t)idxV(i, j, k);
                    if (vWeight[id] > 1e-6f && faceDefinedByProjection(1, i, j, k) && !oneSided(1, i, j, k)) vDelta[id] += bounded(1, i, j, k, (faceTouchesCutCell(1, i, j, k) ? cCut : c) * (tv[id] - v[id]), tv[id]);
                }
        for (int k = 0; k <= nz; ++k)
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i) {
                    const std::size_t id = (std::size_t)idxW(i, j, k);
                    if (wWeight[id] > 1e-6f && faceDefinedByProjection(2, i, j, k) && !oneSided(2, i, j, k)) wDelta[id] += bounded(2, i, j, k, (faceTouchesCutCell(2, i, j, k) ? cCut : c) * (tw[id] - w[id]), tw[id]);
                }
        u.swap(uTmp); v.swap(vTmp); w.swap(wTmp);
        // the faces inside SDF solids (the wall-friction mirror, the closed faces) follow the corrected field
        if (params.transferCompensationGhosts && sdfSolidsPresent) constrainSolidFaces(uDelta, vDelta, wDelta);
    }
}

float MACWater3D::dissipationRate() const {
    const float keep = water3d_internal::clamp01(params.waterDissipation);
    if (keep >= 0.999999f) return 0.0f;
    if (keep <= 0.0f) return std::numeric_limits<float>::infinity();
    return -std::log(keep) / std::max(1.0e-6f, effectiveDissipationRefTime());
}

int MACWater3D::effectiveBorderThickness() const {
    const int maxBt = std::max(1, (std::min({nx, ny, nz}) / 2) - 1);
    return water3d_internal::clampi(params.borderThickness, 1, maxBt);   // as rebuildBorderSolids
}

MACWater3D::Vec3 MACWater3D::tankOrigin() const {
    const float o = (float)effectiveBorderThickness() * dx;
    return Vec3{o, o, o};
}

MACWater3D::Vec3 MACWater3D::tankInterior() const {
    const int bt = effectiveBorderThickness();
    return Vec3{(float)std::max(0, nx - 2 * bt) * dx,
                (float)std::max(0, ny - (params.openTop ? bt : 2 * bt)) * dx,
                (float)std::max(0, nz - 2 * bt) * dx};
}

MACWater3D::TankGrid MACWater3D::gridForTank(float width, float height, float depth, float cellSize,
                                             int borderThickness, bool openTop) {
    TankGrid g;
    if (!(cellSize > 0.0f)) return g;
    const int bt = std::max(1, borderThickness);
    auto cells = [&](float size) { return std::max(1, (int)std::lround((double)size / (double)cellSize)); };
    const int ix = cells(width), iy = cells(height), iz = cells(depth);
    g.nx = ix + 2 * bt;
    g.ny = iy + (openTop ? bt : 2 * bt);
    g.nz = iz + 2 * bt;
    g.dx = cellSize;
    g.interior = Vec3{(float)ix * cellSize, (float)iy * cellSize, (float)iz * cellSize};
    return g;
}

int MACWater3D::viscositySweepCount(const Params& p, float alpha) {
    // The rule before 2026-11-11: up to diffuseIters sweeps, fewer when the
    // factor 6a / (1 + 6a) (which leaves out the weight omega) reaches 1e-6.
    int sweeps = p.diffuseIters;
    const float contraction = (6.0f * alpha) / (1.0f + 6.0f * alpha);
    if (contraction > 0.0f && contraction < 1.0f) {
        sweeps = std::min(sweeps, std::max(1, (int)std::ceil(-13.8f / std::log(contraction))));
    }
    if (!p.viscosityConverge || !(alpha > 0.0f)) return sweeps;
    const int cap = std::max(p.diffuseIters, p.viscosityMaxIters);
    const double a = (double)alpha;
    const double omega = (double)std::clamp(p.diffuseOmega, 0.1f, 1.0f);   // as the kernels clamp it
    const double relTol = std::max(1.0e-9, (double)p.viscosityRelTol);
    const double absTol = std::max(1.0e-12, (double)p.viscosityAbsTol);
    // Cheap upper bound first (no scan): every mode's initial error is at
    // most 12a / (1 + 12a), every Jacobi factor at most gMax and every
    // target at least absTol, so kUpper sweeps always suffice.  Water takes
    // this exit (its old count is already enough), which keeps the scan's
    // few hundred exp/log calls off every step.
    {
        const double e0Max = 12.0 * a / (1.0 + 12.0 * a);
        if (e0Max <= absTol) return sweeps;
        const double gMax = std::max(std::fabs(1.0 - omega / (1.0 + 6.0 * a)),
                                     std::fabs(1.0 - omega * (1.0 + 12.0 * a) / (1.0 + 6.0 * a)));
        if (gMax <= 0.0) return std::max(sweeps, 1);
        if (gMax < 1.0) {
            const double kUpper = std::ceil(std::log(absTol / e0Max) / std::log(gMax));
            if (kUpper <= (double)sweeps) return std::min(cap, sweeps);
        }
    }
    // Modes from the one whose viscous change is just absTol (smoother ones
    // need no sweep) to the grid scale mu = 12, log-spaced.
    const double muLow = std::max(1.0e-12, 0.5 * absTol / a);
    int need = 0;
    if (muLow < 12.0) {
        const int samples = 256;
        const double ratio = std::log(12.0 / muLow);
        for (int s = 0; s <= samples; ++s) {
            const double mu = muLow * std::exp(ratio * (double)s / (double)samples);
            const double e0 = a * mu / (1.0 + a * mu);
            const double target = std::max(relTol * e0, absTol);
            if (e0 <= target) continue;
            const double g = std::fabs(1.0 - omega * (1.0 + a * mu) / (1.0 + 6.0 * a));
            if (!(g < 1.0)) return cap;
            if (g <= 0.0) { need = std::max(need, 1); continue; }
            const double k = std::ceil(std::log(target / e0) / std::log(g));
            if (!(k < (double)cap)) return cap;
            need = std::max(need, (int)k);
        }
    }
    return std::min(cap, std::max(sweeps, need));
}

std::string MACWater3D::unitsRecord(const UnitsContext& ctx) const {
    std::ostringstream os;
    os << std::setprecision(7);
    const Params& p = params;
    const int bt = effectiveBorderThickness();
    const Vec3 tank = tankInterior();
    const Vec3 origin = tankOrigin();
    const double L = boxLengthScale();
    const int liquidCount = liquidParticleCountNow();
    const double liquidVolume = (double)liquidCount * particleVolume();
    auto onOff = [](bool b) { return b ? "on" : "off"; };
    os << "# Water 3D units record (MACWater3D::unitsRecord, 2026-11-11). SI units.\n"
       << "# key = value unit  # note.  physics = a physical quantity; device = numerical device, not physics.\n";
    if (ctx.caller && ctx.caller[0]) os << "caller = " << ctx.caller << "\n";
    os << "backend = " << lastStats.backendName << "\n"
       << "grid_cells = " << nx << " x " << ny << " x " << nz << "  # nx x ny x nz, solid borders included\n"
       << "border_cells = " << bt << "  # solid cells on every side" << (p.openTop ? ", none on top (open top)" : "") << "\n"
       << "cell_size = " << dx << " m  # " << 1000.0 * (double)dx << " mm\n"
       << "box_size = " << boxSize() << " m  # longest grid side incl. borders\n"
       << "grid_size = " << nx * dx << " x " << ny * dx << " x " << nz * dx << " m\n"
       << "tank_interior = " << tank.x << " x " << tank.y << " x " << tank.z
       << " m  # width x height x depth inside the walls; tank coordinates = grid coordinates - "
       << origin.x << " m on every axis\n"
       << "gravity = " << p.gravity << " m/s^2  # physics, along y\n"
       << "viscosity = " << p.viscosity << " m^2/s  # physics, kinematic (water 1e-6)\n"
       << "liquid_density = " << p.liquidDensity << " kg/m^3  # physics\n"
       << "two_phase = " << onOff(p.twoPhase) << "\n"
       << "air_density = " << p.airDensity << " kg/m^3  # physics" << (p.twoPhase ? "" : " (unused: single phase)") << "\n"
       << "surface_tension = " << ((!p.twoPhase && surfaceTensionUsedSinglePhase()) ? (p.surfaceTension > 0.0f ? p.surfaceTension : 0.072f) : p.surfaceTension)
       << " N/m  # physics" << (p.twoPhase ? "" : surfaceTensionUsedSinglePhase()
                                    ? " (single phase: used by the floor film's dry edge, its edge brake, the capillary pressure jump or the pinned drops, whichever is on; set to 0 it is water's 0.072)"
                                    : " (unused: single phase with no film edge, capillary jump or pinned drops)") << "\n"
       << ((p.isolatedDropsBallistic && !p.twoPhase) ? std::string("isolated_drops = ballistic") + (p.isolatedDropsPinned
               ? ", held by their contact line where they touch a wall or solid (advancing " + std::to_string(p.dropAdvancingAngleDeg) + " deg, receding " + std::to_string(p.dropRecedingAngleDeg) + " deg: assumed angles)"
               : ", sliding without friction where they touch a wall or solid")
               + "  # model (card only): a drop smaller than a cell, alone in the air\n" : std::string())
       << "open_top = " << onOff(p.openTop) << "  # boundary: free surface + outflow on top when on\n"
       << "free_slip_walls = " << onOff(p.freeSlipWalls) << "  # boundary of the advection/projection\n"
       << "viscosity_wall_on_face = " << onOff(p.viscosityWallOnFace) << "  # no-slip wall of the viscosity solve on the cell face\n"
       << "solid_wall_friction = " << onOff(frictionOn()) << "  # SDF solids with wall friction: no-slip at their true surface (plan step 11)\n"
       << "friction_theta_min = " << p.frictionThetaMin << "  # device: the smallest wall distance a friction link uses, in cells\n"
       << "particles_per_cell = " << p.particlesPerCell << "  # device\n"
       << "particle_volume = " << particleVolume() << " m^3  # dx^3 / particles_per_cell\n"
       << "particle_mass = " << particleMass() << " kg\n"
       << "liquid_particles = " << liquidCount << "\n"
       << "liquid_volume = " << liquidVolume * 1000.0 << " L  # liquid particles x particle volume\n"
       << "liquid_mass = " << liquidVolume * (double)p.liquidDensity << " kg\n"
       << "pressure_field = p / liquid_density in m^2/s^2  # pressure in Pa = " << pressureToPascal()
       << " x field" << (p.twoPhase ? "; sealed two-phase box: differences only (gauge)" : "") << "\n";
    // Time step.
    const float g = std::fabs(p.gravity);
    const float gravityLimit = gravityTimeStep(dx, p.gravity, p.gravityStepLimit);
    os << "time_step_rule = dt = min(cap, cfl dx / max speed, sqrt(gravity_step_limit dx / |g|)), not below the floor\n"
       << "gravity_step_limit = " << p.gravityStepLimit << "  # device, cells (dt <= sqrt(C dx / g))\n";
    if (std::isfinite(gravityLimit)) os << "dt_gravity_limit = " << gravityLimit << " s\n";
    else os << "dt_gravity_limit = off\n";
    if (ctx.dtCap > 0.0f) os << "dt_cap = " << ctx.dtCap << " s\n";
    if (ctx.cfl > 0.0f) os << "cfl = " << ctx.cfl << " cells per step\n";
    if (ctx.dtFloor > 0.0f) os << "dt_floor = " << ctx.dtFloor << " s  # device of the caller\n";
    if (ctx.fixedDt > 0.0f) {
        os << "dt_fixed = " << ctx.fixedDt << " s  # the caller steps with this fixed dt";
        if (std::isfinite(gravityLimit) && ctx.fixedDt > gravityLimit) os << " (ABOVE the gravity limit)";
        os << "\n";
    }
    os << "dt_last = " << dt << " s\n";
    (void)g;
    // Scaled constants.
    os << "reference_box = " << p.referenceBoxSize << " m  # numerical constants with units are written for this box\n"
       << "length_scale = " << L << "  # box / reference box (5 digits); times x sqrt, rates / sqrt\n"
       << "density_projection = " << onOff(p.densityProjection) << "  # device (holds the particle density)\n"
       << "density_relax_time = " << effectiveDensityRelaxTime() << " s  # device; as written " << p.densityRelaxTime << " s\n"
       << "density_dead_band = " << p.densityDeadBand << "  # device, relative\n"
       << "inflow_particles_to_face = " << onOff(p.inflowParticlesToFace) << "  # device: particles may sit between an inflow face on the border and the half cell\n"
       << "density_mean_with_outlet = " << onOff(p.densityMeanWithOutlet) << "  # device: the density target's global mean term in full also with an outlet\n"
       << "density_mean_outlet_band = " << p.densityMeanOutletBand << "  # device, relative: with an outlet only the mean error beyond it acts\n"
       << "pressure_tol = " << effectivePressureTol() << " 1/s  # device, max divergence; as written " << p.pressureTol << "\n"
       << "pressure_rel_tol = " << p.pressureMGRelativeTol << "  # device, relative residual\n"
       << "pressure_max_iters = " << p.pressureMGVCycles << "  # device\n"
       << "pressure_mg_keep_surface = " << onOff(p.pressureMGKeepSurface) << "  # device (CPU single-phase solve)\n"
       << "pressure_flexible_cg = " << onOff(p.pressureFlexibleCG) << "  # device (CPU single-phase solve)\n"
       << "viscosity_cg_abs_tol = " << effectiveViscosityTolerance() << " m/s  # device (CPU viscosity solve)\n";
    {
        const float alpha = (p.viscosity > 0.0f && dx > 0.0f) ? p.viscosity * dt / (dx * dx) : 0.0f;
        os << "viscosity_alpha = " << alpha << "  # nu dt_last / dx^2\n"
           << "viscosity_converge = " << onOff(p.viscosityConverge) << "  # device; rel_tol " << p.viscosityRelTol
           << " of the viscous change per mode, abs_tol " << p.viscosityAbsTol << " of the velocity, cap "
           << std::max(p.diffuseIters, p.viscosityMaxIters) << "\n"
           << "viscosity_gpu_sweeps = " << (alpha > 1.0e-7f ? viscositySweepCount(p, alpha) : 0)
           << "  # device, weighted Jacobi sweeps at dt_last (omega " << p.diffuseOmega << ")\n";
    }
    os << "use_apic = " << onOff(p.useAPIC) << "  # transfer scheme\n"
       << "flip_blend = " << p.flipBlend << " kept per " << effectiveFlipBlendRefTime()
       << " s  # device (PIC damping), used only without APIC; per step at dt_last " << flipBlendForStep(dt)
       << (p.flipBlendRefTime > 0.0f ? "" : " (reference time 0: per step)") << "\n"
       << "pressure_reflection = " << pressureReflectionInUse() << "  # device (time integration): share of the pressure push handed to the particles ahead of the move; 0 = off\n"
       << "pressure_reflection_smooth_limit = " << reflectionSmoothLimitInUse() << " of the local speed + " << std::max(0.0f, p.pressureReflectionSmoothGravity)
       << " x gravity's push  # device (time integration): a larger push in one step is an impulse (an impact) and is not handed on; 0 = off (every push handed on)\n"
       << "transfer_compensation_max_share = " << std::max(0.0f, p.transferCompensationMaxShare)
       << "  # device (transfer): each correction at most this share of the local speed; 0 = no bound\n"
       << "transfer_compensation_surface_band = " << std::max(0, p.transferCompensationSurfaceBand)
       << " cells" << (p.transferCompensationThinOnly ? ", thin water only" : "") << "  # device (transfer): no compensation within this many cells of air"
       << (p.transferCompensationThinOnly ? " and of a solid" : "") << "; 0 = off\n"
       << "pressure_reflection_gravity_move = " << onOff(p.pressureReflectionGravityMove && pressureReflectionInUse() > 0.0f && p.gravity != 0.0f)
       << "  # device (time integration, card only): the particles move with gravity's full pressure response (a second solve); off = the move lags at a free surface\n"
       << "transfer_compensation = " << transferCompensationInUse() << " x " << std::max(1, p.transferCompensationIters)
       << " round trips  # device (transfer): the APIC round trip's loss added back; 0 = off\n"
       << "particles_to_walls = " << onOff(p.particlesToWalls && !p.twoPhase) << "  # device: particle bound at closed box walls (off: half a cell off them)\n"
       << "liquid_surface_by_fraction = " << onOff(p.liquidSurfaceByFraction && !p.twoPhase) << "  # device: surface cells under half full are air (off: every cell with a particle is liquid)\n"
       << "wall_ghost_mirror = " << onOff(p.wallGhostMirror && !p.twoPhase) << "  # device: the ghost faces behind the box walls mirror the open side (off: extrapolated, edges held at 0)\n"
       << "film_floor_pressure = " << onOff(p.filmFloorPressure && !p.twoPhase) << "  # physics + device (card only): floor cells under half a cell of water are no pressure cells; shallow-water push -g dh/dx\n"
       << "film_floor_friction = " << onOff(p.filmFloorFriction && !p.twoPhase) << "  # physics + device (card only): laminar film friction 3 mu u / h on the floor row\n"
       << "rim_spill_height = " << p.rimSpillHeight << " m  # model choice (card only): above it the -x and z walls end; water reaching them leaves, counted; 0 = off\n"
       << "film_contact_angle = " << p.filmContactAngleDeg << " deg  # physics, assumed angle (card only): a film's dry edge spreads only with rho g h^2 / 2 > sigma (1 - cos theta); 0 = off\n"
       << ((p.filmEdgeBrake && !p.twoPhase) ? std::string("film_edge_brake = on, Cox-Voinov ln(L/lambda) = ") + std::to_string(p.filmCoxVoinovLog) + "  # physics, assumed angle and log (card only, plan step 31): the dry edge's force also brakes an advancing edge (dynamic angle), never pulls it back\n" : std::string())
       << ((p.capillaryPressure && !p.twoPhase) ? std::string("capillary_pressure = on, ") + std::to_string(p.capillarySmoothPasses) + " smoothing passes, fade from |kappa| dx = " + std::to_string(p.capillaryKappaFade) + ", none in " + std::to_string(p.capillaryFloorBand) + " floor rows, step limit " + std::to_string(capillaryTimeStep() * 1000.0f) + " ms  # physics where resolved + device (card only, plan step 31): air side at sigma kappa\n" : std::string())
       << "viscosity_pressure_predictor = " << onOff(pressurePredictorOn()) << "  # device (time splitting): the viscosity solve sees the last step's pressure push\n"
       << "reseed_affine = " << onOff(p.reseedAffine && p.useAPIC && !p.twoPhase) << "  # device: a particle the reseeding moves reads velocity and affine matrix with the transfer's kernel\n"
       << "density_corrects_positions = " << onOff(densitySeparateOn()) << "  # device: the density projection as its own solve, moving particles only\n"
       << "water_dissipation = " << p.waterDissipation << " kept per " << effectiveDissipationRefTime()
       << " s  # device, deletes liquid; removal rate " << dissipationRate() << " 1/s\n"
       << "vel_damping = " << p.velDamping << " 1/s  # device\n"
       << "ghost_fluid_surface = " << onOff(p.ghostFluidSurface) << "  # sub-cell free surface in the pressure solve\n"
       << "reseed_interval = " << p.reseedInterval << " steps  # device\n"
       << "coincidence_guard = " << std::sqrt(effectiveCoincidenceDistSq()) << " m  # device (push-apart)\n"
       << "diagnostic_speed = " << effectiveDiagnosticSpeed() << " m/s  # statistics only\n";
    if (p.twoPhase) {
        os << "two_phase_particle_radius = " << p.twoPhaseParticleRadius << " cells  # device (" << p.twoPhaseParticleRadius * dx << " m)\n"
           << "two_phase_escape_radius = " << p.twoPhaseEscapeRadius << " cells  # device\n"
           << "two_phase_carve_radius = " << p.twoPhaseCarveRadius << " cells  # device\n"
           << "two_phase_volume_control = " << onOff(p.twoPhaseVolumeControl) << "  # device; ref dt "
           << effectiveVolumeRefDt() << " s, gain " << p.twoPhaseVolumeGain << "\n"
           << "two_phase_refill_clearance = " << p.twoPhaseRefillClearance << " cells  # device\n"
           << "two_phase_air_max_speed = " << p.twoPhaseAirMaxSpeed << " m/s  # device (0 = off)\n"
           << "two_phase_liquid_interface = " << onOff(p.twoPhaseLiquidInterface) << "\n"
           << "two_phase_liquid_faces = " << onOff(p.twoPhaseLiquidFaces) << "\n"
           << "two_phase_phase_coefficients = " << onOff(p.twoPhasePhaseCoefficients) << "\n"
           << "two_phase_refill_liquid = " << onOff(p.twoPhaseRefillLiquid) << "\n"
           << "two_phase_pocket_volume = " << onOff(p.twoPhasePocketVolume)
           << "  # device: closed air pockets keep their volume (divergence source per pocket)\n"
           << "two_phase_pocket_relax_time = " << effectivePocketRelaxTime() << " s  # device; as written "
           << p.twoPhasePocketRelaxTime << " s, at least 2 dt (" << pocketRelaxTimeForStep(dt) << " s at dt_last)\n"
           << "emitter_covered_inflow = " << onOff(p.emitterCoveredInflow)
           << "  # numerical: a nozzle face's divergence source counts the part the opening covers (plan row 5)\n"
           << "two_phase_pocket_min_cells = " << p.twoPhasePocketMinCells << " cells  # device, smallest pocket held ("
           << (double)p.twoPhasePocketMinCells * (double)dx * (double)dx * (double)dx * 1.0e6 << " cm^3)\n";
    }
    os << emitterUnitsRecord();
    os << solidUnitsRecord();
    return os.str();
}

void MACWater3D::setParams(const Params& newParams) {
    MACWater3DBackend* oldBackend = activeBackend();
    const bool wasTwoPhase = params.twoPhase;
    const bool wasPockets = params.twoPhasePocketVolume;
    const bool wasSurfaceClosed = params.solidSurfaceFacesClosed;
    const bool wasSliverClosed = params.solidSliverCellsClosed;
    params = newParams;
    if (wasSurfaceClosed != params.solidSurfaceFacesClosed && !solidsRt.empty()) sdfSolidsDirty = true;   // the cut cells again (2026-12-01)
    if (wasSliverClosed != params.solidSliverCellsClosed && !solidsRt.empty()) sdfSolidsDirty = true;   // the same (2026-12-02)
    diffusionStencilDirty = true;
    emitterGeometryDirty = true;   // borders, open top, particles per cell
    // The followed air pockets start over when the mode, the switch or the
    // backend changes (Params::twoPhasePocketVolume).
    if (wasTwoPhase != params.twoPhase || wasPockets != params.twoPhasePocketVolume || activeBackend() != oldBackend) {
        resetAirPockets();
    }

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

bool MACWater3D::levelSetSnapshot(std::vector<float>* phi, std::vector<float>* kappa, std::vector<float>* grad,
                                  float* buildMs, double* volumeM3, std::vector<float>* rawPhi) {
    MACWater3DBackend* be = activeBackend();
    return be != nullptr && be->levelSetSnapshot(*this, phi, kappa, grad, buildMs, volumeM3, rawPhi);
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

bool MACWater3D::lookOnlyState(std::vector<float>& posVel) {
    if (isCudaEnabled()) {
        MACWater3DBackend* backend = activeBackend();
        if (backend != nullptr && backend->lookOnlyState(*this, posVel)) return true;
        if (isCudaEnabled()) return false;   // the card is there but the copy failed
    }
    posVel.resize(particles.size() * 8);
    std::size_t m = 0;
    for (const Particle& p : particles) {
        float* o = &posVel[m]; m += 8;
        o[0] = p.x; o[1] = p.y; o[2] = p.z; o[3] = (p.phase == kPhaseAir) ? 1.0f : 0.0f;
        o[4] = p.u; o[5] = p.v; o[6] = p.w; o[7] = p.age;
    }
    return true;
}

void MACWater3D::hostParticlesEdited() {
    if (!isCudaEnabled()) return;
    if (MACWater3DBackend* backend = activeBackend()) backend->particlesEdited(*this);
}

bool MACWater3D::blitVolumeToGL(unsigned int volumeTex, unsigned int solidTex, int bounds[6]) {
    if (!isCudaEnabled()) return false;
    MACWater3DBackend* backend = activeBackend();
    return backend != nullptr && backend->blitVolumeToGL(*this, volumeTex, solidTex, bounds);
}

bool MACWater3D::dyeBlitToGL(unsigned int texture, std::vector<unsigned char>* occupancy, int occBlock, int occDims[3]) {
    if (!isCudaEnabled() || !dyeActive() || texture == 0 || dyeFlags.empty() || !dyeHostStale) return false;   // not stale: the host holds the dye
    MACWater3DBackend* backend = activeBackend();
    return backend != nullptr && backend->dyeBlitToGL(*this, texture, occupancy, occBlock, occDims);
}

float MACWater3D::particleDropRadius() const {
    return dx * std::cbrt(3.0f / (4.0f * 3.14159265358979f * (float)std::max(1, params.particlesPerCell)));
}

int MACWater3D::inkDisplayParticles(float zLo, float zHi, int cap, std::vector<float>& out) {
    out.clear();
    if (isCudaEnabled()) {
        if (MACWater3DBackend* backend = activeBackend()) {
            const int found = backend->inkDisplayParticles(*this, zLo, zHi, cap, out);
            if (found >= 0) return found;
        }
        syncHostParticles();
    }
    int found = 0;
    for (const Particle& p : particles) {
        if (p.age < 0.0f || p.phase == kPhaseAir) continue;
        if (!(p.ink0 > 0.5f || p.ink1 > 0.5f) || p.z < zLo || p.z > zHi) continue;
        if (found < cap) {
            out.push_back(p.x); out.push_back(p.y); out.push_back(p.z);
            out.push_back(p.ink1 > p.ink0 ? 1.0f : 0.0f);
        }
        ++found;
    }
    return found;
}

int MACWater3D::sparseDisplayParticles(float iso, const float* eye, int cap, std::vector<float>& out) {
    out.clear();
    if (cap <= 0) return 0;
    if (isCudaEnabled()) {
        if (MACWater3DBackend* backend = activeBackend()) {
            const int found = backend->sparseDisplayParticles(*this, iso, eye, cap, out);
            if (found >= 0) return found;
        }
        syncHostAll();
    }
    if ((long long)water.size() != (long long)nx * ny * nz || nx < 2 || ny < 2 || nz < 2) return 0;
    // the display raster at a point given in cells (cell centres at i + 0.5), trilinear
    auto raster = [&](float cx, float cy, float cz) {
        const float x = std::clamp(cx - 0.5f, 0.0f, (float)(nx - 1)), y = std::clamp(cy - 0.5f, 0.0f, (float)(ny - 1)), z = std::clamp(cz - 0.5f, 0.0f, (float)(nz - 1));
        const int i0 = std::min((int)x, nx - 2), j0 = std::min((int)y, ny - 2), k0 = std::min((int)z, nz - 2);
        const float tx = x - (float)i0, ty = y - (float)j0, tz = z - (float)k0;
        auto at = [&](int i, int j, int k) { return water[(std::size_t)idxCell(i, j, k)]; };
        const float a = at(i0, j0, k0) * (1.0f - tx) + at(i0 + 1, j0, k0) * tx, b = at(i0, j0 + 1, k0) * (1.0f - tx) + at(i0 + 1, j0 + 1, k0) * tx;
        const float c = at(i0, j0, k0 + 1) * (1.0f - tx) + at(i0 + 1, j0, k0 + 1) * tx, d = at(i0, j0 + 1, k0 + 1) * (1.0f - tx) + at(i0 + 1, j0 + 1, k0 + 1) * tx;
        return (a * (1.0f - ty) + b * ty) * (1.0f - tz) + (c * (1.0f - ty) + d * ty) * tz;
    };
    const float invDx = 1.0f / dx;
    int found = 0;
    for (const Particle& p : particles) {
        if (p.age < 0.0f || p.phase == kPhaseAir) continue;
        const float cx = p.x * invDx, cy = p.y * invDx, cz = p.z * invDx;
        if (raster(cx, cy, cz) >= iso) continue;
        bool hidden = false;
        if (eye != nullptr) {
            float ux = eye[0] * invDx - cx, uy = eye[1] * invDx - cy, uz = eye[2] * invDx - cz;
            const float len = std::sqrt(ux * ux + uy * uy + uz * uz);
            if (len > 1.0e-6f) {
                ux /= len; uy /= len; uz /= len;
                const int steps = (int)std::min(len, (float)(nx + ny + nz));
                for (int s = 1; s <= steps && !hidden; ++s) {
                    const float x = cx + ux * (float)s, y = cy + uy * (float)s, z = cz + uz * (float)s;
                    if (x < 0.0f || y < 0.0f || z < 0.0f || x > (float)nx || y > (float)ny || z > (float)nz) break;
                    hidden = raster(x, y, z) >= iso;
                }
            }
        }
        if (hidden) continue;
        if (found < cap) { out.push_back(p.x); out.push_back(p.y); out.push_back(p.z); }
        ++found;
    }
    return found;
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
    if (newBackend != oldBackend) resetAirPockets();   // the per-cell pocket codes live with the backend
    if (oldBackend != newBackend && oldBackend == cudaBackendImpl.get()) {
        if (dyeTrHostStale && dyeTracersOn() && oldBackend->dyeTracersDownload(*this)) dyeTrHostStale = false;   // the dye's tracers go along (2026-11-28)
        if (dyeHostStale && oldBackend->dyeDownload(*this)) dyeHostStale = false;   // the dye goes along
        dyeReloadDevice = true;
        dyePrevField = false;
        oldBackend->syncHostAll(*this);
        clearCudaHostStateDirtyAll();
    }
    if (newBackend != oldBackend && newBackend != nullptr) {
        newBackend->activate(*this);
    }
}

void MACWater3D::step() {
    // A faulted simulation does not advance (fault(), 2026-12-03): its state is not to be trusted.
    if (faultCode != Fault::None) return;
    if (strictBackend && backendPreference == BackendPreference::CUDA && !isCudaAvailable()) {
        if (cudaSteppedOnce) raiseFault(Fault::DeviceFailed, "the graphics card stopped working; the run does not go on with the CPU solver");
        else raiseFault(Fault::BackendUnavailable, "the CUDA backend was asked for but no usable graphics card was found; the run does not start on the CPU solver");
        return;
    }
    // Emitters (plan row 4): this step's boundary before the step, the
    // particles of the step after it (Water3D/water3d_emitter.h).
    const double t0 = emitterClock, t1 = emitterClock + (double)dt;
    // SDF solids (plan row 5) first: the nozzle bodies are built around them.
    if (sdfSolidsDirty) rebuildSdfSolids();
    const bool emitting = !emitters.empty() || emitterGeometryDirty;
    if (emitting) prepareEmittersForStep(t0, t1);
    else if (params.particlesToWalls || inflowSideWalls) rebuildInflowSides();   // Params::particlesToWalls without emitters (or just switched off)
    // Dye (2026-11-27): this step keeps a copy of the field as the projection left it; the dye is carried by it
    // after the step (it never feeds back into the flow).
    dyeCaptureThisStep = dyeActive();
    if (!dyeCaptureThisStep) dyePrevField = false;   // the tracers' "field of the step before" is only that when no step was skipped
    stepPressureSolves = stepPressureIters = stepPressureCapHits = stepPressureBreakdowns = 0;   // notePressureSolve
    MACWater3DBackend* const stepBackend = activeBackend();
    const bool onCard = (stepBackend != nullptr && stepBackend == cudaBackendImpl.get());
    if (stepBackend != nullptr) {
        // the viewer's wait hook (setWaitHook) for this step and its dye step only: display fetches wait as before
        if (waitHook != nullptr) stepBackend->setWaitHook(waitHook, waitHookUser);
        stepBackend->step(*this);
    } else {
        stepCpu();
    }
    // A card that failed inside the step is a fault whatever the backend preference: the host's copy of the state
    // is stale, so going on with the CPU solver would continue from old data (before 2026-12-03 it did, silently).
    if (onCard) {
        if (!isCudaAvailable()) raiseFault(Fault::DeviceFailed, "the graphics card failed during the step");
        else cudaSteppedOnce = true;
    }
    if (faultCode != Fault::None) {   // the step did not finish: no dye step, no emission, the clock stays
        dyeCaptureThisStep = false;
        if (stepBackend != nullptr && waitHook != nullptr && stepBackend->available()) stepBackend->setWaitHook(nullptr, nullptr);
        return;
    }
    if (dyeCaptureThisStep) stepDye(t0, t1);
    dyeCaptureThisStep = false;
    if (stepBackend != nullptr && waitHook != nullptr) stepBackend->setWaitHook(nullptr, nullptr);
    if (!emitters.empty()) emitAfterStep(t0, t1);
    emitterClock = t1;
    // Fault::Diverged: finite numbers, but a particle was moved more than kDivergedCellsPerStep cells in this step
    if (dx > 0.0f && lastStats.maxParticleMoveSpeed * dt > kDivergedCellsPerStep * dx) {
        char msg[200];
        std::snprintf(msg, sizeof msg, "a particle was moved %.0f cells in one step (%.4g m/s, step %.4g ms, cell %.4g mm): the solution has blown up",
                      (double)(lastStats.maxParticleMoveSpeed * dt / dx), (double)lastStats.maxParticleMoveSpeed, 1000.0 * (double)dt, 1000.0 * (double)dx);
        raiseFault(Fault::Diverged, msg);
    }
    lastStats.pressureSolves = stepPressureSolves;   // pressureSolveTotals(), review B9
    lastStats.pressureIterationsAll = stepPressureIters;
    lastStats.pressureCapHits = stepPressureCapHits;
    lastStats.pressureBreakdowns = stepPressureBreakdowns;
    ++solveTotals.steps;
    solveTotals.solves += stepPressureSolves;
    solveTotals.iterations += stepPressureIters;
    solveTotals.capHits += stepPressureCapHits;
    solveTotals.breakdowns += stepPressureBreakdowns;
    if (stepPressureCapHits > 0) ++solveTotals.stepsWithCapHit;
    if (pressureReflectionInUse() > 0.0f) {   // reflectionLimitTotals()
        ++reflectionTotals.steps;
        if (lastStats.reflectionLimitedCells > 0) ++reflectionTotals.limitedSteps;
        reflectionTotals.limitedCells += (double)lastStats.reflectionLimitedCells;
        reflectionTotals.stoppedCells += (double)lastStats.reflectionStoppedCells;
        reflectionTotals.liquidCells += (double)lastStats.liquidCells;
        reflectionTotals.maxLimitedCells = std::max(reflectionTotals.maxLimitedCells, lastStats.reflectionLimitedCells);
    }
}

// ---- Emitter API (plan row 4) ----
int MACWater3D::addEmitter(const EmitterSpec& spec) {
    EmitterRuntime e;
    e.spec = spec;
    e.specPeakSpeed = water3d_emitter::peakSpeedOf(spec);   // timeStepLimits before the geometry is built
    emitters.push_back(e);
    emitterGeometryDirty = true;
    return (int)emitters.size() - 1;
}

bool MACWater3D::setEmitter(int index, const EmitterSpec& spec) {
    if (index < 0 || index >= (int)emitters.size()) return false;
    emitters[(std::size_t)index].spec = spec;
    emitters[(std::size_t)index].specPeakSpeed = water3d_emitter::peakSpeedOf(spec);
    emitterGeometryDirty = true;
    return true;
}

void MACWater3D::removeEmitter(int index) {
    if (index < 0 || index >= (int)emitters.size()) return;
    emitters.erase(emitters.begin() + index);
    emitterGeometryDirty = true;
}

void MACWater3D::clearEmitters() {
    emitters.clear();
    emitterGeometryDirty = true;
}

void MACWater3D::refreshEmitters() {
    if (emitterGeometryDirty) rebuildEmitterGeometry();
}

void MACWater3D::setEmitterRateFactor(int index, double factor) {
    if (index < 0 || index >= (int)emitters.size()) return;
    emitters[(std::size_t)index].rateFactor = (factor > 0.0) ? factor : 0.0;
}

double MACWater3D::emitterRateFactor(int index) const {
    if (index < 0 || index >= (int)emitters.size()) return 1.0;
    return emitters[(std::size_t)index].rateFactor;
}

double MACWater3D::emitterArea(const EmitterSpec& spec) { return water3d_emitter::area(spec); }
double MACWater3D::emitterFlowRate(const EmitterSpec& spec) { return water3d_emitter::flowRate(spec); }

double MACWater3D::emitterProfileValue(const EmitterSpec& spec, double a, double b) {
    // The profile's mean is a 400 x 400 quadrature for the laminar rectangle:
    // kept for the last opening asked about, so a caller sampling one
    // profile in a loop pays it once.
    thread_local water3d_emitter::Opening lastOpening;
    thread_local double lastMean = -1.0;
    const water3d_emitter::Opening o = water3d_emitter::openingOf(spec);
    if (!(lastMean >= 0.0) || o.shape != lastOpening.shape || o.profile != lastOpening.profile ||
        o.radius != lastOpening.radius || o.hw != lastOpening.hw || o.hh != lastOpening.hh) {
        lastMean = water3d_emitter::profileMoments(o).mean;
        lastOpening = o;
    }
    return (lastMean > 0.0) ? water3d_emitter::shapeValue(o, a, b) / lastMean : 0.0;
}

MACWater3D::EmitterReport MACWater3D::emitterReport(int index) const {
    EmitterReport r;
    if (index < 0 || index >= (int)emitters.size()) return r;
    const EmitterRuntime& e = emitters[(std::size_t)index];
    r.valid = e.valid;
    r.area = water3d_emitter::area(e.spec);
    r.flowRate = water3d_emitter::flowRate(e.spec);
    r.meanSpeed = (r.area > 0.0) ? r.flowRate / r.area : 0.0;
    if (!emitterGeometryDirty) {
        // the geometry's own values (rebuildEmitterGeometry, the same formulas): the laminar rectangle's moments
        // are a 400 x 400 quadrature of a 100-term series, about a second per call (2026-11-23)
        r.centreToMean = e.centreToMean;
        r.momentumFactor = e.momentumFactor;
    } else {
        const water3d_emitter::Moments m = water3d_emitter::profileMoments(water3d_emitter::openingOf(e.spec));
        r.centreToMean = (m.mean > 0.0) ? 1.0 / m.mean : 1.0;
        r.momentumFactor = (m.mean > 0.0) ? m.meanSq / (m.mean * m.mean) : 1.0;
    }
    r.hydraulicDiameter = water3d_emitter::hydraulicDiameter(e.spec);
    r.faceFluxTotal = e.fluxTotal;
    r.gridInflow = e.gridInflow;
    r.gridInflowWholeFaces = e.gridInflowWholeFaces;
    r.gridScale = e.gridScale;
    r.openingOffset = e.openingOffset;
    r.openShare = (e.valid && e.quadratureScale > 0.0) ? 1.0 / e.quadratureScale : 1.0;
    r.sharedFaces = e.sharedFaces;
    r.faces = (int)e.faces.size();
    r.bodyCellCount = (int)e.bodyCells.size();
    r.activeLastStep = e.activeLastStep;
    r.particlesLastStep = e.particlesLastStep;
    r.particlesTotal = e.particlesTotal;
    r.requested = e.requested;
    r.delivered = e.delivered;
    r.blocked = e.blocked;
    r.carry = e.owed * particleVolume();
    r.momentumFluxLastStep = e.momentumFluxLastStep;
    r.status = emitterStatusNow((std::size_t)index);
    r.cellsAcross = (dx > 0.0f) ? water3d_emitter::narrowestSide(e.spec) / (double)dx : 0.0;
    r.peakSpeed = r.meanSpeed * r.centreToMean;
    r.speedLimit = e.speedLimit;
    r.appliedMeanSpeed = e.appliedMeanSpeed;
    r.appliedFlowRate = e.appliedFlowRate;
    r.refused = e.refused;
    r.bodyDisplaced = e.bodyDisplaced;
    r.bodyRemoved = e.bodyRemoved;
    return r;
}

const char* MACWater3D::emitterStatusName(EmitterStatus status) {
    switch (status) {
        case EmitterStatus::Ok:           return "ok";
        case EmitterStatus::Off:          return "off";
        case EmitterStatus::Inactive:     return "inactive";
        case EmitterStatus::TooSmall:     return "too_small";
        case EmitterStatus::NoFaces:      return "no_faces";
        case EmitterStatus::SpeedLimited: return "speed_limited";
    }
    return "unknown";
}

const std::vector<uint8_t>& MACWater3D::deviceSolidMask() const {
    const bool bodies = !solidEmitter.empty() && solidEmitter.size() == solidUser.size();
    const bool sdf = !solidSdf.empty() && solidSdf.size() == solidUser.size();
    if (!bodies && !sdf) return solidUser;
    solidCombined.resize(solidUser.size());
    for (std::size_t i = 0; i < solidUser.size(); ++i)
        solidCombined[i] = (uint8_t)((solidUser[i] | (bodies ? solidEmitter[i] : 0) | (sdf ? solidSdf[i] : 0)) ? 1 : 0);
    return solidCombined;
}

void MACWater3D::stepCpu() {
    // this step's own statistics start at zero (a step that returns early, with no particles, must not report the
    // step before it; 2026-12-04, patch review F7)
    lastStats.reflectionLimitedCells = 0;
    lastStats.reflectionStoppedCells = 0;
    stepMaxMoveSq = 0.0f;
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
    if (audit) { const double d = auditMark(); energyAudit.relax += d; energyAudit.relaxLiquid += d; ++energyAudit.steps; }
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

    if (faultTestNaNParticleStep > 0 && stepCounter >= faultTestNaNParticleStep && !particles.empty()) {   // test device (--break nan_particle)
        particles[0].u = std::numeric_limits<float>::quiet_NaN();
        faultTestNaNParticleStep = 0;
    }
    particleToGrid();
    markStage(timings.particleToGridMs);
    if (faultTestNaNStep > 0 && stepCounter == faultTestNaNStep && !u.empty())   // test device (fault(), --break nan_face)
        u[(std::size_t)idxU(nx / 2, ny / 2, nz / 2)] = std::numeric_limits<float>::quiet_NaN();
    debugStage("p2g");

    buildLiquidMask();
    if (params.liquidSurfaceByFraction && params.ghostFluidSurface && params.particlesPerCell > 0) {
        // Params::liquidSurfaceByFraction (2026-11-30, plan step 45; as surfaceByFractionKernel on the card): a liquid
        // cell under half full that touches air and a cell at least half full is air in this step
        buildGhostFluidDensity();
        if (!ghostRho.empty()) {
            std::vector<uint8_t> next(liquid);
            for (int k = 0; k < nz; ++k)
                for (int j = 0; j < ny; ++j)
                    for (int i = 0; i < nx; ++i) {
                        const int id = idxCell(i, j, k);
                        if (!liquid[(std::size_t)id] || ghostRho[(std::size_t)id] >= 0.5f) continue;
                        bool air = false, resolved = false;
                        const int d[6][3] = {{-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}};
                        for (int q = 0; q < 6; ++q) {
                            const int a = i + d[q][0], c = j + d[q][1], e = k + d[q][2];
                            if (a < 0 || c < 0 || e < 0 || a >= nx || c >= ny || e >= nz) {
                                if (params.openTop && c >= ny) air = true;
                                continue;
                            }
                            const int nid = idxCell(a, c, e);
                            if (solid[(std::size_t)nid]) continue;
                            if (!liquid[(std::size_t)nid]) air = true;
                            else if (ghostRho[(std::size_t)nid] >= 0.5f) resolved = true;
                        }
                        if (air && resolved) next[(std::size_t)id] = (uint8_t)0;
                    }
            liquid.swap(next);
        }
    }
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
    // Params::viscosityPressurePredictor: the viscosity sees the field with the last step's pressure push in it.
    const bool predictor = pressurePredictorOn() && incDt > 0.0f && uInc.size() == u.size();
    const float incScale = predictor ? dt / incDt : 0.0f;
    if (predictor) {
        for (std::size_t i = 0; i < u.size(); ++i) u[i] += incScale * uInc[i];
        for (std::size_t i = 0; i < v.size(); ++i) v[i] += incScale * vInc[i];
        for (std::size_t i = 0; i < w.size(); ++i) w[i] += incScale * wInc[i];
    }
    diffuseVelocityImplicit();
    if (predictor) {
        for (std::size_t i = 0; i < u.size(); ++i) u[i] -= incScale * uInc[i];
        for (std::size_t i = 0; i < v.size(); ++i) v[i] -= incScale * vInc[i];
        for (std::size_t i = 0; i < w.size(); ++i) w[i] -= incScale * wInc[i];
    }
    markStage(timings.diffuseVelocityMs);
    debugStage("viscosity");

    applyBoundary();
    markStage(timings.boundaryMs);

    // Params::pressureReflection / viscosityPressurePredictor: the field before gravity and the projection.  The
    // reflected change is gravity's and the pressure's together (at rest they cancel: a resting particle carries no
    // velocity), which is why the grid adds only dt g / (1 + r) (applyExternalForces).
    const bool keepPush = pressurePredictorOn();
    if (pressureReflectionInUse() > 0.0f || keepPush) { uRef = u; vRef = v; wRef = w; }

    applyExternalForces();
    markStage(timings.forcesMs);
    debugStage("forces");

    applyBoundary();
    markStage(timings.boundaryMs);

    // Params::outletPlusX without backflow (as the CUDA outletBackflowKernel): an outlet face whose velocity
    // points back into the box is set to 0 and its outlet cell is solid for this solve only.
    std::vector<int> outletClosed, outletClosedFaces;
    const bool unilateralOutlet = params.outletPlusX && !params.twoPhase && !solidTest.outletBackflow;
    if (unilateralOutlet) {
        const int bt = effectiveBorderThickness();
        const int io = nx - bt;
        for (int k = bt; k < nz - bt; ++k)
            for (int j = bt; j < (params.openTop ? ny : ny - bt); ++j) {
                const std::size_t f = (std::size_t)idxU(io, j, k), c = (std::size_t)idxCell(io, j, k);
                if (u[f] < 0.0f && !solid[c]) { u[f] = 0.0f; solid[c] = 1; outletClosed.push_back((int)c); outletClosedFaces.push_back((int)f); }
            }
    }
    // Params::pressureReflection / transferCompensation (fixes after step 14): the field the projection starts from.
    const float reflect = pressureReflectionInUse();
    const float compensate = transferCompensationInUse();
    const bool transferFix = transferFixOn();
    // Params::densityCorrectsPositions: the pressure solves below are the plain projection
    const bool densSeparate = densitySeparateOn();
    densityTargetSuppressed = densSeparate;
    densityCorrectionReady = false;
    if (!unilateralOutlet) {
        projectLiquid();
    } else {
        // unilateral outlet faces (as the CUDA step): an open face the solve turns inwards is shut too and the
        // step solves again from the field it had before (at most 3 more solves)
        const std::vector<float> u0 = u, v0 = v, w0 = w;
        projectLiquid();
        const int bt = effectiveBorderThickness();
        const int io = nx - bt;
        for (int pass = 0; pass < 3; ++pass) {
            int shut = 0;
            for (int k = bt; k < nz - bt; ++k)
                for (int j = bt; j < (params.openTop ? ny : ny - bt); ++j) {
                    const std::size_t f = (std::size_t)idxU(io, j, k), c = (std::size_t)idxCell(io, j, k);
                    if (!solid[c] && u[f] < 0.0f) { solid[c] = 1; outletClosed.push_back((int)c); outletClosedFaces.push_back((int)f); ++shut; }
                }
            if (shut == 0) break;
            u = u0; v = v0; w = w0;
            for (int f : outletClosedFaces) u[(std::size_t)f] = 0.0f;
            projectLiquid();
        }
    }
    if (keepProjectedField) {   // 2026-11-30 (value files): the projection's own cell types and target (as the CUDA step)
        projectedCellType.assign(solid.size(), 0);
        for (std::size_t c = 0; c < solid.size(); ++c)
            projectedCellType[c] = solid[c] ? 2 : ((c < liquid.size() && liquid[c]) ? 1 : 0);   // solid holds the shut outlet cells here
        projectedDivTarget.assign(solid.size(), 0.0f);
        for (std::size_t c = 0; c < solid.size() && c < densityTarget.size(); ++c)
            if (projectedCellType[c] == 1) projectedDivTarget[c] = densityTarget[c];
    }
    densityTargetSuppressed = false;
    if (densSeparate) solveDensityCorrection();   // with the outlet cells the projection shut
    for (int c : outletClosed) solid[(std::size_t)c] = 0;
    markStage(timings.projectMs);
    debugStage("pressure");

    applyBoundary();
    markStage(timings.boundaryMs);

    for (std::size_t i = 0; i < u.size(); ++i) uDelta[i] = u[i] - uPrev[i];
    for (std::size_t i = 0; i < v.size(); ++i) vDelta[i] = v[i] - vPrev[i];
    for (std::size_t i = 0; i < w.size(); ++i) wDelta[i] = w[i] - wPrev[i];
    if (keepPush) {
        // the pressure push of this step, for the next step's viscosity solve
        for (int f : outletClosedFaces) uRef[(std::size_t)f] = 0.0f;
        uInc.resize(u.size()); vInc.resize(v.size()); wInc.resize(w.size());
        for (std::size_t i = 0; i < u.size(); ++i) uInc[i] = u[i] - uRef[i];
        for (std::size_t i = 0; i < v.size(); ++i) vInc[i] = v[i] - vRef[i];
        for (std::size_t i = 0; i < w.size(); ++i) wInc[i] = w[i] - wRef[i];
        incDt = dt;
    } else {
        incDt = 0.0f;
    }
    if (transferFix) {
        // r (u - u_before_projection), on the faces the step defined (before the extrapolation)
        if (reflect > 0.0f) {
            for (int f : outletClosedFaces) uRef[(std::size_t)f] = 0.0f;   // a shut outlet face is a wall, not a pressure push
            for (std::size_t i = 0; i < u.size(); ++i) uDelta[i] = reflect * (u[i] - uRef[i]);
            for (std::size_t i = 0; i < v.size(); ++i) vDelta[i] = reflect * (v[i] - vRef[i]);
            for (std::size_t i = 0; i < w.size(); ++i) wDelta[i] = reflect * (w[i] - wRef[i]);
            limitReflectedChange();   // Params::pressureReflectionSmoothLimit: an impulse is not handed on
        } else {
            lastStats.reflectionLimitedCells = 0;
            lastStats.reflectionStoppedCells = 0;
            std::fill(uDelta.begin(), uDelta.end(), 0.0f);
            std::fill(vDelta.begin(), vDelta.end(), 0.0f);
            std::fill(wDelta.begin(), wDelta.end(), 0.0f);
        }
    }
    markStage(timings.setupMs);

    extrapolateVelocity();
    markStage(timings.extrapolateMs);
    debugStage("extrapolate");
    // Params::wallGhostMirror (2026-11-30, plan step 45): the ghost faces behind the box walls the particles read
    auto mirrorWallGhostsCpu = [&](bool transferField) {
        const int bt = effectiveBorderThickness();
        const bool outletX = params.outletPlusX && !params.twoPhase;
        mirrorBoxWallGhosts(transferField ? uDelta : u, 0, nx, ny, nz, bt, params.openTop, outletX, params.freeSlipWalls);
        mirrorBoxWallGhosts(transferField ? vDelta : v, 1, nx, ny, nz, bt, params.openTop, outletX, params.freeSlipWalls);
        mirrorBoxWallGhosts(transferField ? wDelta : w, 2, nx, ny, nz, bt, params.openTop, outletX, params.freeSlipWalls);
    };

    applyBoundary();
    for (int f : outletClosedFaces) u[(std::size_t)f] = 0.0f;   // the shut outlet faces stay shut for the transfer back
    if (keepProjectedField && projectedU.size() == u.size()) for (int f : outletClosedFaces) projectedU[(std::size_t)f] = 0.0f;
    if (dyeCaptureThisStep && dyeU.size() == u.size()) for (int f : outletClosedFaces) dyeU[(std::size_t)f] = 0.0f;   // the dye's copy too
    if (reflect > 0.0f) {
        extrapolateReflectedChange();
        for (int f : outletClosedFaces) uDelta[(std::size_t)f] = 0.0f;
    }
    if (transferFix) {
        // the field the particles read: u + the reflected change, then the transfer's own loss added back
        for (std::size_t i = 0; i < u.size(); ++i) uDelta[i] += u[i];
        for (std::size_t i = 0; i < v.size(); ++i) vDelta[i] += v[i];
        for (std::size_t i = 0; i < w.size(); ++i) wDelta[i] += w[i];
        if (params.wallGhostMirror && !params.twoPhase) mirrorWallGhostsCpu(true);   // Params::wallGhostMirror: what the round trip reads
        if (compensate > 0.0f) compensateTransfer(compensate, params.transferCompensationIters);
    }
    if (params.wallGhostMirror && !params.twoPhase) {   // Params::wallGhostMirror (2026-11-30): the fields the particles read and move with
        mirrorWallGhostsCpu(false);
        if (transferFix) mirrorWallGhostsCpu(true);
    }
    markStage(timings.boundaryMs);

    gridToParticles();
    if (audit) { const double d = auditMark(); energyAudit.dynamics += d; energyAudit.g2pLiquid += d; }
    markStage(timings.gridToParticlesMs);

    advectParticles();   // pushes particles out of SDF solids along their paths (as the CUDA pass)
    enforceParticleBounds();
    removeParticlesInSolids();
    if (audit) { const double d = auditMark(); energyAudit.dynamics += d; energyAudit.advectLiquid += d; }
    markStage(timings.advectParticlesMs);

    // Interior reseeding every reseedInterval steps (same schedule as the
    // CUDA backend); the seeded particles are relaxed at the start of the
    // next step.
    reseededLastStep = 0;
    thinnedLastStep = 0;
    if (params.reseedInterval <= 1 || (stepCounter % std::max(1, params.reseedInterval)) == 0) {
        reseedParticles();
        if (audit) { const double d = auditMark(); energyAudit.reseedLiquid += d; energyAudit.reseedLiquidLiquid += d; }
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
    if (audit) { double l = 0.0; energyAudit.relax += auditMark(&l); energyAudit.relaxLiquid += l; ++energyAudit.steps; }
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
    if (audit) { double l = 0.0; energyAudit.bump += auditMark(&l); energyAudit.bumpLiquid += l; }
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
    if (audit) { double l = 0.0; energyAudit.dynamics += auditMark(&l); energyAudit.g2pLiquid += l; }
    markStage(timings.gridToParticlesMs);
    advectParticles();   // pushes particles out of SDF solids along their paths (as the CUDA pass)
    enforceParticleBounds();
    removeParticlesInSolids();
    if (audit) { double l = 0.0; energyAudit.dynamics += auditMark(&l); energyAudit.advectLiquid += l; }
    markStage(timings.advectParticlesMs);

    // 8. Reseeding: liquid interior on the usual schedule, air every step.
    reseededLastStep = 0;
    thinnedLastStep = 0;
    if (params.reseedInterval <= 1 || (stepCounter % std::max(1, params.reseedInterval)) == 0) {
        reseedParticles();
        if (audit) { double l = 0.0; energyAudit.reseedLiquid += auditMark(&l); energyAudit.reseedLiquidLiquid += l; }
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
    // SDF solids: only the open space the centre sees, and a cut cell up to its open volume's share
    const bool sdfBrush = sdfSolidsPresent && !solidPhiNode.empty() && !solidTest.brushThroughWalls;
    const Vec3 brushRef = sdfBrush ? brushReference(center) : center;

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
                const int cellTarget = (sdfBrush && !cellOpenFrac.empty() && cellOpenFrac[(std::size_t)id] < 1.0f)
                    ? (int)std::lround((float)spawnPerCell * cellOpenFrac[(std::size_t)id]) : spawnPerCell;
                if (have >= cellTarget) continue;

                const int canSpawn = (params.maxParticles > 0)
                    ? std::max(0, params.maxParticles - (int)particles.size())
                    : spawnPerCell;
                const int spawnCount = std::min(cellTarget - have, canSpawn);

                for (int n = 0; n < spawnCount; ++n) {
                    uint32_t seed =
                        (uint32_t)(i + 73856093U * j + 19349663U * k + 83492791U * (n + 1) + stepCounter * 131U);
                    Particle p;
                    p.x = (i + 0.1f + 0.8f * water3d_internal::rand01(seed)) * dx;
                    p.y = (j + 0.1f + 0.8f * water3d_internal::rand01(seed)) * dx;
                    p.z = (k + 0.1f + 0.8f * water3d_internal::rand01(seed)) * dx;
                    if (sdfBrush && !brushSees(brushRef, p.x, p.y, p.z)) continue;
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
    // A particle with a non-finite position or velocity is refused, all of the call with it (fault(), 2026-12-03):
    // on the card one NaN velocity made 79 % of the velocity field non-finite within a frame.
    for (std::size_t n = 0; n < positions.size() && n < velocities.size(); ++n) {
        const Vec3& p = positions[n];
        const Vec3& q = velocities[n];
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z) ||
            !std::isfinite(q.x) || !std::isfinite(q.y) || !std::isfinite(q.z)) {
            raiseFault(Fault::NonFinite, "addParticlesDirect was given a particle with a non-finite position or velocity (index " + std::to_string(n) + ")");
            return;
        }
    }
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
    emitterGeometryDirty = true;   // the nozzle bodies and faces depend on the solids
    {
        // The liquid in cells that become solid moves out and cells left
        // below the liquid are refilled (relocateForSolidChange) before the
        // backend's own pass, which drops what has no free cell within two
        // cells and piles the rest on cell centres at rest.
        rebuildBorderSolids();
        const std::vector<uint8_t> before = solid;
        const int cellCount = std::max(1, nx * ny * nz);
        solidUser.assign((std::size_t)cellCount, (uint8_t)0);
        if ((int)mask.size() == cellCount) solidUser = mask;
        liquidForSolidChange(before, std::vector<int>());
    }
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
