#if SMOKE_ENABLE_CUDA

// -----------------------------------------------------------------------------
// CUDA backend for the 3D free-surface liquid solver.
//
// The whole step runs on the device: particle binning (counting sort, which
// also compacts dead particles), quadratic B-spline APIC/FLIP transfers,
// liquid mask, gravity, implicit viscosity on liquid faces, an on-device
// multigrid-preconditioned conjugate gradient pressure solve with cut-cell face
// weights, velocity extrapolation, RK2 advection, interior-only reseeding,
// Jacobi particle relaxation and the density raster.  Nothing is bridged back
// to the CPU during a step.  The MultiFLIP two-phase mode (Params::twoPhase)
// runs on the device too: water3d_cuda_twophase.cuh.
//
// Device errors never terminate the process: allocation failures are reported
// and the backend refuses the grid (the facade falls back to the CPU solver),
// and sticky errors mark the backend unhealthy.
// -----------------------------------------------------------------------------

#include "water3d_cuda_backend.h"
#include "water3d_common.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cub/cub.cuh>

// CUDA-OpenGL interop (water3dCudaBlitVolumeToGL) needs the OpenGL header
// that cuda_gl_interop.h pulls in; compiled out where it is not available.
#if defined(__APPLE__)
#define W3D_HAVE_GL_INTEROP 0
#elif defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <cuda_gl_interop.h>
#define W3D_HAVE_GL_INTEROP 1
#elif defined(__has_include)
#if __has_include(<GL/gl.h>)
#include <cuda_gl_interop.h>
#define W3D_HAVE_GL_INTEROP 1
#else
#define W3D_HAVE_GL_INTEROP 0
#endif
#else
#define W3D_HAVE_GL_INTEROP 0
#endif

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr int kThreads = 256;
constexpr int kMaxMGLevels = 8;
constexpr int kNumEvents = 12;
constexpr int kNumCounters = 16;
// Display raster blur passes (water3d_fields.h uses the same count).
constexpr int kRasterBlurPasses = 2;
constexpr float kDeadAge = -1.0f;
// Water dissipation is specified per 20 ms in the reference box
// (Params::waterDissipation; MACWater3DCudaBackend::dissipationRefDt holds
// the time scaled with the box).
// Multigrid levels with at most this many cells are handled by one fused
// kernel (a single thread block, mgFusedVCycleKernel).  The coarse part of a
// V-cycle is otherwise hundreds of launches of two microseconds each, which
// made the pressure solve launch-bound.
constexpr int kFusedMaxCells = 4096;
constexpr int kFusedThreads = 1024;
// Every fused level lives in dynamic shared memory for the whole kernel (x,
// b, r and the cell types): the pool holds the geometric sum of the fused
// level sizes (4096 + 512 + 64 + ...).  The coarsest level's sweeps run on a
// single warp when it has at most kFusedWarpSolveMaxCells cells.
constexpr int kFusedSharedPool = 4682;
constexpr int kFusedWarpSolveMaxCells = 512;
constexpr std::size_t kFusedDynamicSharedBytes = (std::size_t)kFusedSharedPool * (3 * sizeof(float) + sizeof(uint8_t));
// Pre- and post-smoothing sweeps per V-cycle level (red + black each).
constexpr int kMGSmoothSweeps = 2;
// Relaxation kernels run a fixed grid of warps over the compacted cell list.
constexpr int kRelaxBlocks = 2048;

// Device particle state as a structure of arrays, so every pass reads only
// the fields it needs (the host MACWater3D::Particle is a 68-byte record; a
// position with its phase and liveness is 16 bytes).  pos.w holds the phase
// (0 liquid, 1 air), negative meaning dead; vel.w is the age; the APIC rows
// are packed (c00 c01 c02 c10), (c11 c12 c20 c21), c22.  Every array has
// particleCapacity entries; two sets form the double buffer of the sort.
// The host record is rebuilt on download (devLoadParticle).
struct DevParticles {
    float4* pos = nullptr;
    float4* vel = nullptr;
    float4* cA = nullptr;
    float4* cB = nullptr;
    float* cC = nullptr;
};

__host__ __device__ inline float devPhaseTag(const MACWater3D::Particle& p) {
    return (p.age < 0.0f) ? -1.0f : ((p.phase == MACWater3D::kPhaseAir) ? 1.0f : 0.0f);
}

__device__ inline bool devLive(const float4& pos) { return pos.w >= 0.0f; }
__device__ inline bool devAir(const float4& pos) { return pos.w > 0.5f; }
__device__ inline void devKill(const DevParticles& P, int idx) { P.pos[idx].w = -1.0f; }

__device__ inline void devStoreParticle(const DevParticles& P, int idx, const MACWater3D::Particle& p) {
    P.pos[idx] = make_float4(p.x, p.y, p.z, devPhaseTag(p));
    P.vel[idx] = make_float4(p.u, p.v, p.w, p.age);
    P.cA[idx] = make_float4(p.c00, p.c01, p.c02, p.c10);
    P.cB[idx] = make_float4(p.c11, p.c12, p.c20, p.c21);
    P.cC[idx] = p.c22;
}

__device__ inline MACWater3D::Particle devLoadParticle(const DevParticles& P, int idx) {
    const float4 pos = P.pos[idx];
    const float4 vel = P.vel[idx];
    const float4 a = P.cA[idx];
    const float4 c = P.cB[idx];
    MACWater3D::Particle p;
    p.x = pos.x; p.y = pos.y; p.z = pos.z;
    p.u = vel.x; p.v = vel.y; p.w = vel.z;
    p.age = (pos.w < 0.0f) ? kDeadAge : vel.w;
    p.c00 = a.x; p.c01 = a.y; p.c02 = a.z; p.c10 = a.w;
    p.c11 = c.x; p.c12 = c.y; p.c20 = c.z; p.c21 = c.w;
    p.c22 = P.cC[idx];
    p.phase = (pos.w > 0.5f) ? MACWater3D::kPhaseAir : MACWater3D::kPhaseLiquid;
    return p;
}

struct MGLevelDevice {
    int nx = 0;
    int ny = 0;
    int nz = 0;
    float invDx2 = 1.0f;
    uint8_t* type = nullptr;   // 0 = air, 1 = fluid, 2 = solid
    float* wu = nullptr;       // face weights, nullptr == all open
    float* wv = nullptr;
    float* ww = nullptr;
    const float* rho = nullptr;   // ghost-fluid liquid fraction (finest level only)
    float* x = nullptr;
    float* b = nullptr;
    float* r = nullptr;
    bool ownsType = false;
    bool ownsWeights = false;
    bool ownsVectors = false;
};

// One level of the double-precision two-phase multigrid (water3d_cuda_twophase.cuh):
// the 7-point stencil with per-face weights, a Dirichlet diagonal term and
// the assembled diagonal; level 0 aliases the CG vectors (ownsVectors false).
struct TPLevelDevice {
    int nx = 0, ny = 0, nz = 0;
    double invDx2 = 1.0;
    double dx2 = 1.0;          // 1 / invDx2, formed on the host (the smoother scales b with it)
    uint8_t* active = nullptr;
    double* wU = nullptr;
    double* wV = nullptr;
    double* wW = nullptr;
    double* dirichlet = nullptr;
    double* diag = nullptr;
    double* invDiag = nullptr;  // 1 / diag (0 where diag is 0), for kTPSmootherReciprocal
    double* x = nullptr;
    double* b = nullptr;
    double* r = nullptr;
    bool ownsVectors = false;
};

// Reductions of the two-phase projection, read back once per step.
struct TPScalars {
    double liquidVolume = 0.0;     // level-set liquid volume (liquidVolumeFromPhi)
    double liquidMomentY = 0.0;    // sum of cell fraction * (j + 1/2): level-set potential energy
    double liquidTargetSum = 0.0;  // sum of the density target over liquid cells
    int nLiq = 0;                  // all-liquid cells (volume controller)
    int nAir = 0;                  // all-air cells
    int activeCount = 0;           // non-solid cells
};

// Scalars of the MGPCG loop kept on the device: alpha and beta are formed by
// the update kernels themselves, so one readback per iteration (the
// convergence check) is enough instead of three.
struct PcgScalars {
    double dq = 0.0;        // d . A d
    double deltaNew = 0.0;  // r . z
    double deltaOld = 0.0;
    double sum = 0.0;       // scratch for the gauge mean
    float rInf = 0.0f;      // max |r| over fluid cells (non-negative float bits, atomicMax)
    float pad = 0.0f;
};

// Scalars of the two-phase MGPCG loop, all on the device: the kernels form
// alpha and beta themselves, the update kernel's last block counts the
// iteration and applies the stopping rule, and the host only reads
// snapshots (pinned mirror) to know when to stop enqueueing iterations.
struct TPPcgControl {
    int done = 0;                  // stopping rule met or breakdown: the loop's kernels return at once
    int iters = 0;                 // completed iterations (done and iters are read as one int2)
    float rInf = 0.0f;             // max |r| (non-negative float bits, atomicMax)
    float rInf0 = 0.0f;            // initial max |r|
    double delta[2] = {0.0, 0.0};  // r . z of iteration it in delta[it & 1]
    double dq = 0.0;               // d . A d of the current iteration
    double zSum = 0.0;             // sum of the preconditioned residual (gauge of a sealed box)
    double xSum = 0.0;             // sum of x at the end (gauge)
    double rhsSum = 0.0;           // sum of the rhs over active cells (gauge)
    unsigned int ticket = 0;       // last-block detection of the max reductions
    int pad = 0;
};

// Per-step statistics accumulated on the device and read back once after the
// step; every reduction used to be its own kernel plus a synchronous copy.
// Float maxima are stored as non-negative float bits through atomicMax.
struct DeviceStats {
    float maxAbsU = 0.0f, maxAbsV = 0.0f, maxAbsW = 0.0f, maxAbsDiv = 0.0f;
    float preDiv = 0.0f, postDiv = 0.0f;   // max |div| before / after the projection
    float maxDensityErr = 0.0f;            // largest relative density excess
    float maxLiquidY = 0.0f;               // highest live liquid particle
    int liquidCells = 0;
    int liquidFaceCount = 0;
    int densMeanCount = 0;
    double particleSpeedSq = 0.0;
    double liquidFaceSpeedSq = 0.0;
    double densMeanSum = 0.0;
    double airSpeedSq = 0.0;               // two-phase: squared speeds of the air particles
    double liquidYSum = 0.0;               // sum of y over the live liquid particles (potential energy)
    double airYSum = 0.0;                  // two-phase: the same over the air particles
};

}  // namespace

struct MACWater3DCudaBackend {
    int nx = 0;
    int ny = 0;
    int nz = 0;
    float dx = 1.0f;
    float dt = 0.02f;
    // The solver's parameters as they apply in this box: densityRelaxTime,
    // twoPhaseVolumeRefDt and pressureTol hold MACWater3D::effective*()
    // (Params::referenceBoxSize), see takeParams().
    MACWater3D::Params params;
    float coincidentDistSq = 1.0e-12f;   // m^2, push-apart guard (MACWater3D::effectiveCoincidenceDistSq)
    float dissipationRefDt = 0.02f;      // s, MACWater3D::effectiveDissipationRefTime
    float flipBlendRefDt = 0.01f;        // s, MACWater3D::effectiveFlipBlendRefTime (0 = per step)

    int cellCount = 0;
    int uCount = 0;
    int vCount = 0;
    int wCount = 0;

    bool healthy = true;
    bool allocated = false;
    bool warnedCapacity = false;
    bool openTop = true;

    // Face-centred fields.
    float* d_u = nullptr;
    float* d_v = nullptr;
    float* d_w = nullptr;
    float* d_uWeight = nullptr;
    float* d_vWeight = nullptr;
    float* d_wWeight = nullptr;
    float* d_uPrev = nullptr;
    float* d_vPrev = nullptr;
    float* d_wPrev = nullptr;
    float* d_uDelta = nullptr;
    float* d_vDelta = nullptr;
    float* d_wDelta = nullptr;
    float* d_uTmp = nullptr;
    float* d_vTmp = nullptr;
    float* d_wTmp = nullptr;
    uint8_t* d_validU = nullptr;
    uint8_t* d_validV = nullptr;
    uint8_t* d_validW = nullptr;
    uint8_t* d_validUTmp = nullptr;
    uint8_t* d_validVTmp = nullptr;
    uint8_t* d_validWTmp = nullptr;
    uint8_t* d_viscU = nullptr;
    uint8_t* d_viscV = nullptr;
    uint8_t* d_viscW = nullptr;
    float* d_faceOpenU = nullptr;   // coefficient-mapped weights, only with cut faces
    float* d_faceOpenV = nullptr;
    float* d_faceOpenW = nullptr;
    bool hasFaceWeights = false;
    // SDF solids (plan row 5, MACWater3D::SolidSpec): node SDF (grid metres)
    // and the open volume fraction of every cell; null without SDF solids.
    float* d_solidPhi = nullptr;
    float* d_cellOpen = nullptr;
    float* d_openBlur = nullptr;   // the open volume blurred like the display raster (ensureWaterBlurred)
    float* d_openDens = nullptr;   // the open volume of every non-solid cell blurred like the density (launchOpenDensityBlur)
    bool sdf = false;            // an SDF solid is on the grid
    bool sdfPush = true;         // MACWater3D::SolidTestSwitches::noPush off
    bool sdfPath = true;         // ... noPath off: pushed back along the particle's path
    bool sdfConstrain = true;    // ... noConstraint off
    bool plainDivergenceField = false;   // solidTest.plainDivergenceField
    bool bumpSolidGuard = true;  // two-phase bumping stays outside SDF solids (solidTest.bumpThroughWalls off)
    bool liquidExtend = true;    // ... noLiquidExtend off

    // Cell-centred fields.
    float* d_pressure = nullptr;
    float* d_rhs = nullptr;
    float* d_water = nullptr;
    float* d_sparseOut = nullptr;       // display only: positions of the particles the raster does not show (water3dCudaSparseParticles)
    int* d_sparseCount = nullptr;
    int sparseCap = 0;
    float* d_divergence = nullptr;
    float* d_speed = nullptr;
    float* d_mass = nullptr;
    float* d_blurTmp = nullptr;
    float2* d_densA = nullptr;          // density projection: (count/ppc, liquid indicator)
    float2* d_densB = nullptr;
    float* d_densityTarget = nullptr;   // target divergence [1/s] of the projected velocity
    float* d_rho = nullptr;             // ghost-fluid liquid fraction per cell
    bool massValid = false;             // d_mass matches the current particle positions
    bool waterBlurPending = false;      // d_water holds the raw raster; the display blur runs on download
    uint8_t* d_faceHeld = nullptr;      // uCount + vCount + wCount: faces held at zero this step
    uint8_t* d_relaxMaskDilated = nullptr;
    int* d_relaxCells = nullptr;        // compacted list of cells to relax
    int appendedSinceBin = 0;           // particles appended after the last binning (not in the bins)
    PcgScalars* d_pcg = nullptr;
    DeviceStats* d_stats = nullptr;
    int* d_fluidList = nullptr;             // finest-level fluid cells: red from the front, black from the back
    int fluidRedCount = 0;                  // of the current solve
    int fluidBlackCount = 0;

    // CUDA-OpenGL interop for the viewer's 3D textures (water3dCudaBlitVolumeToGL).
    void* glVolumeRes = nullptr;            // cudaGraphicsResource*
    void* glSolidRes = nullptr;
    unsigned int glVolumeTex = 0, glSolidTex = 0;
    int glNx = 0, glNy = 0, glNz = 0;
    bool glInteropFailed = false;
    unsigned short* d_waterHalf = nullptr;  // display raster as half floats
    int* d_bounds = nullptr;                // active bounds of the raster (6 ints)
    MGLevelDevice* d_levelPack = nullptr;   // device copy of `levels` for the fused coarse V-cycle
    int fusedFirstLevel = -1;               // first level the fused kernel handles (-1: none)
    const float* packedRho = nullptr;       // rho pointer the level pack was uploaded with
    bool levelPackValid = false;
    int memInfoCountdown = 0;               // cudaMemGetInfo is slow: refreshed after allocations and every 600 steps
    float lastMemFraction = 0.0f;
    float* d_cgR = nullptr;
    float* d_cgZ = nullptr;
    float* d_cgD = nullptr;
    float* d_cgQ = nullptr;
    float* d_mgR0 = nullptr;
    uint8_t* d_liquid = nullptr;
    uint8_t* d_liquidTmp = nullptr;
    uint8_t* d_solid = nullptr;
    uint8_t* d_solidUser = nullptr;
    uint8_t* d_region = nullptr;
    uint8_t* d_relaxMask = nullptr;     // cells that received new particles since the last relaxation
    bool relaxPending = false;
    int deadPending = 0;                // particles killed at the end of the last step, compacted by the next binning
    uint8_t* d_type0 = nullptr;
    int* d_cellCounts = nullptr;    // cellCount + 1 entries: particles per cell of the bins
    int* d_cellOffsets = nullptr;   // cellCount + 1 entries
    int* d_binCountL = nullptr;     // liquid particles per cell of the bins (the bins hold the liquid first)
    int* d_binCountA = nullptr;     // air particles per cell (zero in single phase)
    int* d_binKillL = nullptr;      // two-phase thinning: particles the sort drops per cell
    int* d_reseedPlan = nullptr;    // reseeding: particles a cell gives (low 4 bits) / receives (high 4 bits)
    int* d_binKillA = nullptr;
    int binLiquidTotal = 0;         // live particles per phase after the last sort
    int binAirTotal = 0;

    // Particles (structure of arrays, double-buffered for the counting sort).
    DevParticles d_particles;
    DevParticles d_particlesAlt;
    int* d_particleCell = nullptr;  // sort keys of the particles: cell (-1 dead) and rank in the cell's phase run
    int* d_particleRank = nullptr;
    int particleCapacity = 0;
    int particleCount = 0;          // host mirror, may include dead particles
    int* d_counters = nullptr;      // kNumCounters ints: [0] spawn, [1] dead, [2] delete, [3] dissipated,
                                    // [5] reseed deficit, [6] left through the open top,
                                    // [8] fluid cells, [9] Dirichlet cells, [12] relax cells,
                                    // [13] liquid total, [14] air total (binTotalsKernel)

    // Multigrid hierarchy (level 0 aliases the CG vectors).
    std::vector<MGLevelDevice> levels;

    // Scalars and scratch.
    double* d_scalars = nullptr;    // [0..3]
    void* d_cubTemp = nullptr;
    std::size_t cubTempBytes = 0;

    // MultiFLIP two-phase state (water3d_cuda_twophase.cuh), allocated on
    // the first two-phase step and freed with the grid.
    bool twoPhaseAllocated = false;
    float* d_uA = nullptr; float* d_vA = nullptr; float* d_wA = nullptr;             // air field
    float* d_uWeightA = nullptr; float* d_vWeightA = nullptr; float* d_wWeightA = nullptr;
    float* d_uPrevA = nullptr; float* d_vPrevA = nullptr; float* d_wPrevA = nullptr;
    float* d_uDeltaA = nullptr; float* d_vDeltaA = nullptr; float* d_wDeltaA = nullptr;
    uint8_t* d_validUA = nullptr; uint8_t* d_validVA = nullptr; uint8_t* d_validWA = nullptr;
    float* d_phi = nullptr;             // level set (negative in liquid)
    float* d_phiProj = nullptr;         // carved around escaped particles, used by the projection
    float* d_kappa = nullptr;
    float* d_gradPhiX = nullptr; float* d_gradPhiY = nullptr; float* d_gradPhiZ = nullptr;
    float* d_lsA = nullptr; float* d_lsB = nullptr; float* d_lsC = nullptr; float* d_lsD = nullptr;   // level-set scratch
    float* d_lsE = nullptr; float* d_lsF = nullptr; float* d_lsG = nullptr; float* d_lsH = nullptr;   // (the solves of a step run as batches)
    uint8_t* d_lsState = nullptr;       // sweep states / flip flags / cell flags
    uint8_t* d_lsState2 = nullptr; uint8_t* d_lsState3 = nullptr; uint8_t* d_lsState4 = nullptr;   // states of the batched solves
    uint8_t* d_cellClass = nullptr;     // 0 mixed, 1 all-liquid, 2 all-air
    float* d_faceFracU = nullptr; float* d_faceFracV = nullptr; float* d_faceFracW = nullptr;       // liquid area fraction
    float* d_faceThetaU = nullptr; float* d_faceThetaV = nullptr; float* d_faceThetaW = nullptr;    // interface position
    float* d_faceWeightU = nullptr; float* d_faceWeightV = nullptr; float* d_faceWeightW = nullptr; // solver weights
    double* d_tpX = nullptr; double* d_tpR = nullptr; double* d_tpZ = nullptr;   // double CG vectors
    double* d_tpD = nullptr; double* d_tpQ = nullptr; double* d_tpR0 = nullptr;
    int* d_tpCounters = nullptr;
    TPScalars* d_tpScalars = nullptr;
    std::vector<TPLevelDevice> tpLevels;
    TPLevelDevice* d_tpLevelPack = nullptr;
    int tpFusedFirstLevel = -1;
    bool tpLevelPackValid = false;
    int tpCoopGrid = 0;                 // blocks of the cooperative V-cycle kernel (0: not available)
    int tpCoopLevel = -1;               // first level it runs (1)
    TPPcgControl* d_tpCtrl = nullptr;   // MGPCG loop scalars
    TPPcgControl* h_tpCtrl = nullptr;   // pinned snapshots: iteration parity 0/1, slot 2 = init / final
    cudaEvent_t tpCtrlEvents[3] = {};
    uint8_t* d_escaped = nullptr;
    int* d_escapedList = nullptr;
    int tpParticleCapacity = 0;
    float tpVolumeReference = 0.0f;     // volume controller (paper 3.5)
    float tpVolumeReferenceMass = -1.0f;
    float tpLiquidVolumeLast = 0.0f;
    float tpLiquidVolumeTargetLast = 0.0f;
    double tpLiquidMomentYLast = 0.0;   // level-set first moment in y (m^4): Stats::potentialEnergyLevelSet
    int tpBumped = 0;
    int tpEscaped = 0;
    int tpAirSeeded = 0;
    int tpLiquidFromPhi = 0;
    int tpLiquidCount = 0;              // live particles per phase at the end of the step
    int tpAirCount = 0;
    int tpLiquidAtG2P = 0;              // ... at the transfer (RMS speed denominators)
    int tpAirAtG2P = 0;

    // Closed air pockets (Params::twoPhasePocketVolume; water3d_pockets.h and
    // water3d_cuda_twophase.cuh, "Closed air pockets"): the regions are
    // labelled on the device, followed on the host (MACWater3D::airPockets).
    bool pocketAllocated = false;
    bool pocketPrevValid = false;       // d_pocketCodePrev holds the last step's codes
    bool pocketPending = false;         // labelled this step, waiting for resolvePocketsDevice
    bool pocketLinkPrev = false;        // the pending labelling linked to the last step's pockets
    int pocketInjectionCount = 0;       // injections sent with the pending labelling
    std::vector<double> pocketInjectionVolume;   // their volumes (cells)
    int* d_pocketLabel = nullptr;       // per cell: union-find parent, then the region's root (-1: not air)
    int* d_pocketRootCells = nullptr;   // per root cell: air cells of the region
    double* d_pocketRootVolume = nullptr;   // per root cell: volume (cells of volume)
    int* d_pocketRootFlags = nullptr;   // per root cell: 1 open, 2 holds a cell of a last-step pocket
    int* d_pocketRootIndex = nullptr;   // per root cell: index in the reported list (-1: not reported)
    int* d_pocketRootClass2 = nullptr;  // per root cell: all-air cells (no liquid face neighbour)
    int* d_pocketCode = nullptr;        // per cell: this step's pocket code (water3d_pockets)
    int* d_pocketCodePrev = nullptr;    // per cell: the last step's
    unsigned char* d_pocketDown = nullptr;   // header, reported regions, links, injections: one copy to the host
    unsigned char* h_pocketDown = nullptr;   // pinned mirror
    unsigned char* d_pocketUp = nullptr;     // region codes, pocket sources, injection cells
    unsigned char* h_pocketUp = nullptr;     // pinned mirror
    cudaEvent_t pocketEvents[3] = {};        // labelling start / end (device time), download done

    // Emitters (MACWater3D::emitterBoundary, plan row 4): prescribed inflow
    // faces (concatenated u, v, w index), divergence sources of the cells in
    // front of the openings, and the viscosity's Dirichlet values downstream.
    int* d_emFace = nullptr;  float* d_emFaceVal = nullptr;  int emFaceCount = 0;  int emFaceCap = 0;
    int* d_emSrc = nullptr;   float* d_emSrcVal = nullptr;   int emSrcCount = 0;   int emSrcCap = 0;
    int* d_emVisc = nullptr;  float* d_emViscVal = nullptr;  int emViscCount = 0;  int emViscCap = 0;
    unsigned emVersion = 0xFFFFFFFFu;        // version of the uploaded lists
    float pocketHostMs = 0.0f;               // host bookkeeping of the last step (ms)

    cudaEvent_t events[kNumEvents] = {};
    bool eventsCreated = false;

    float lastPressureMs = 0.0f;
    int lastPressureIters = 0;
    float lastPressureResidual = 0.0f;
    float lastDensityError = 0.0f;
    float lastDensityMean = 0.0f;
    float lastStepMs = 0.0f;
    SimStageTimings timings;
};

namespace {

// The backend's copy of the solver parameters.  The constants that carry
// seconds or metres are stored as they apply in this box
// (MACWater3D::Params::referenceBoxSize), so the device code only ever sees
// the scaled values; in the reference box they are the numbers as written.
inline void takeParams(MACWater3DCudaBackend* b, const MACWater3D& sim) {
    b->params = sim.params;
    b->params.densityRelaxTime = sim.effectiveDensityRelaxTime();
    b->params.twoPhaseVolumeRefDt = sim.effectiveVolumeRefDt();
    b->params.twoPhasePocketRelaxTime = sim.effectivePocketRelaxTime();
    b->params.pressureTol = sim.effectivePressureTol();
    b->coincidentDistSq = sim.effectiveCoincidenceDistSq();
    b->dissipationRefDt = sim.effectiveDissipationRefTime();
    b->flipBlendRefDt = sim.effectiveFlipBlendRefTime();
}

// The PIC/FLIP blend of this step (MACWater3D::flipBlendForStep): flipBlend
// is kept per flipBlendRefDt seconds, whatever the step size.
inline float flipBlendForStep(const MACWater3DCudaBackend* b) {
    const float blend = std::min(1.0f, std::max(0.0f, b->params.flipBlend));
    if (!(b->flipBlendRefDt > 0.0f) || !(b->dt > 0.0f) || blend <= 0.0f || blend >= 1.0f) return blend;
    const float exponent = b->dt / b->flipBlendRefDt;
    return (exponent == 1.0f) ? blend : std::pow(blend, exponent);
}

// ---------------------------------------------------------------------------
// Error handling: allocation failures are recoverable (the request is simply
// refused); anything else is treated as a sticky device failure.
// ---------------------------------------------------------------------------
bool cudaFail(MACWater3DCudaBackend* b, cudaError_t err, const char* what) {
    if (err == cudaSuccess) return false;
    std::fprintf(stderr, "[water3d CUDA] %s failed: %s\n", what, cudaGetErrorString(err));
    if (err != cudaErrorMemoryAllocation) {
        b->healthy = false;
    }
    (void)cudaGetLastError();
    return true;
}

#define W3D_CUDA_TRY(backend, expr) \
    do { if (cudaFail((backend), (expr), #expr)) return false; } while (0)

inline unsigned int gridFor(int count) {
    return (unsigned int)((std::max(count, 1) + kThreads - 1) / kThreads);
}

// Address of a member inside a device-resident struct (never dereferenced
// on the host); used with offsetof.
template <typename T>
inline T* devField(void* base, std::size_t offset) {
    return reinterpret_cast<T*>(static_cast<char*>(base) + offset);
}

template <typename T>
void freeArray(T*& ptr) {
    if (ptr != nullptr) {
        (void)cudaFree(ptr);
        ptr = nullptr;
    }
}

template <typename T>
bool allocArray(T*& ptr, std::size_t count, const char* what) {
    freeArray(ptr);
    if (count == 0) return true;
    const cudaError_t err = cudaMalloc(reinterpret_cast<void**>(&ptr), count * sizeof(T));
    if (err != cudaSuccess) {
        ptr = nullptr;
        (void)cudaGetLastError();
        std::fprintf(stderr, "[water3d CUDA] could not allocate %.1f MB for %s: %s\n",
                     (double)(count * sizeof(T)) / (1024.0 * 1024.0), what, cudaGetErrorString(err));
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Device math helpers (mirrors of water3d_common.h).
// ---------------------------------------------------------------------------
__host__ __device__ inline int idxCell3D(int i, int j, int k, int nx, int ny) {
    return i + nx * (j + ny * k);
}

__host__ __device__ inline int idxU3D(int i, int j, int k, int nx, int ny) {
    return i + (nx + 1) * (j + ny * k);
}

__host__ __device__ inline int idxV3D(int i, int j, int k, int nx, int ny) {
    return i + nx * (j + (ny + 1) * k);
}

__host__ __device__ inline int idxW3D(int i, int j, int k, int nx, int ny) {
    return i + nx * (j + ny * k);
}

__host__ __device__ inline int clampi3D(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

__host__ __device__ inline float clampf3D(float v, float lo, float hi) {
    if (!::isfinite(v)) return lo;
    return v < lo ? lo : (v > hi ? hi : v);
}

__host__ __device__ inline float clamp013D(float v) {
    return clampf3D(v, 0.0f, 1.0f);
}

__device__ inline float faceWeightAt(const float* weights, int id) {
    return (weights == nullptr) ? 1.0f : weights[id];
}

__host__ __device__ inline unsigned int hashU32(unsigned int x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

__host__ __device__ inline float rand01FromSeed(unsigned int& seed) {
    seed = hashU32(seed);
    return (float)(seed & 0x00FFFFFFU) / (float)0x01000000U;
}

__device__ inline void cellOf(float x, float y, float z, float dx, int nx, int ny, int nz,
                              int& i, int& j, int& k) {
    i = clampi3D((int)floorf(x / dx), 0, nx - 1);
    j = clampi3D((int)floorf(y / dx), 0, ny - 1);
    k = clampi3D((int)floorf(z / dx), 0, nz - 1);
}

__device__ inline void decode3(int idx, int sx, int sy, int& i, int& j, int& k) {
    const int plane = sx * sy;
    k = idx / plane;
    const int rem = idx - k * plane;
    j = rem / sx;
    i = rem - j * sx;
}

// One MAC face lattice (see water3d_grid.h).
struct DLattice {
    float ox, oy, oz;
    int sx, sy, sz;
    __host__ __device__ inline int index(int i, int j, int k) const { return i + sx * (j + sy * k); }
};

__host__ __device__ inline DLattice latticeU(int nx, int ny, int nz) { return DLattice{0.0f, 0.5f, 0.5f, nx + 1, ny, nz}; }
__host__ __device__ inline DLattice latticeV(int nx, int ny, int nz) { return DLattice{0.5f, 0.0f, 0.5f, nx, ny + 1, nz}; }
__host__ __device__ inline DLattice latticeW(int nx, int ny, int nz) { return DLattice{0.5f, 0.5f, 0.0f, nx, ny, nz + 1}; }

__device__ inline void quadraticBSpline1DDev(float f, int& base, float* w) {
    base = (int)floorf(f - 0.5f);
    const float t = f - (float)base;
    w[0] = 0.5f * (1.5f - t) * (1.5f - t);
    w[1] = 0.75f - (t - 1.0f) * (t - 1.0f);
    w[2] = 0.5f * (t - 0.5f) * (t - 0.5f);
}

// Trilinear sample of a face field (RK2 advection, reseeding, speed field).
__device__ float sampleFaceTrilinearDev(const float* field, const float* weights, const DLattice& L,
                                        float x, float y, float z, float dx) {
    const float fx = x / dx - L.ox;
    const float fy = y / dx - L.oy;
    const float fz = z / dx - L.oz;
    const int i0 = clampi3D((int)floorf(fx), 0, L.sx - 1);
    const int j0 = clampi3D((int)floorf(fy), 0, L.sy - 1);
    const int k0 = clampi3D((int)floorf(fz), 0, L.sz - 1);
    const int i1 = min(i0 + 1, L.sx - 1);
    const int j1 = min(j0 + 1, L.sy - 1);
    const int k1 = min(k0 + 1, L.sz - 1);
    const float tx = clampf3D(fx - (float)i0, 0.0f, 1.0f);
    const float ty = clampf3D(fy - (float)j0, 0.0f, 1.0f);
    const float tz = clampf3D(fz - (float)k0, 0.0f, 1.0f);

    float result = 0.0f;
    for (int dk = 0; dk < 2; ++dk) {
        const int kk = dk == 0 ? k0 : k1;
        const float wz = dk == 0 ? (1.0f - tz) : tz;
        for (int dj = 0; dj < 2; ++dj) {
            const int jj = dj == 0 ? j0 : j1;
            const float wy = dj == 0 ? (1.0f - ty) : ty;
            for (int di = 0; di < 2; ++di) {
                const int ii = di == 0 ? i0 : i1;
                const float wx = di == 0 ? (1.0f - tx) : tx;
                const int id = L.index(ii, jj, kk);
                result += wx * wy * wz * field[id] * faceWeightAt(weights, id);
            }
        }
    }
    return result;
}

__device__ inline void velAtDev(float x, float y, float z,
                                const float* u, const float* v, const float* w,
                                const float* fu, const float* fv, const float* fw,
                                int nx, int ny, int nz, float dx,
                                float& outU, float& outV, float& outW) {
    outU = sampleFaceTrilinearDev(u, fu, latticeU(nx, ny, nz), x, y, z, dx);
    outV = sampleFaceTrilinearDev(v, fv, latticeV(nx, ny, nz), x, y, z, dx);
    outW = sampleFaceTrilinearDev(w, fw, latticeW(nx, ny, nz), x, y, z, dx);
}

// ---------------------------------------------------------------------------
// Generic kernels.
// ---------------------------------------------------------------------------
template <typename T>
__global__ void fillKernel(T* data, int count, T value) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    data[idx] = value;
}

__global__ void copyKernel(const float* src, float* dst, int count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    dst[idx] = src[idx];
}

__global__ void scaleKernel(float* data, int count, float factor) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    data[idx] *= factor;
}

// ---------------------------------------------------------------------------
// Solids and velocity boundary conditions.
// ---------------------------------------------------------------------------
__global__ void rebuildSolidsKernel(const uint8_t* solidUser, uint8_t* solid,
                                    int nx, int ny, int nz, int bt, bool openTop) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int cellCount = nx * ny * nz;
    if (idx >= cellCount) return;
    int i, j, k;
    decode3(idx, nx, ny, i, j, k);
    uint8_t s = solidUser[idx];
    const bool wallX = (i < bt) || (i >= nx - bt);
    const bool wallY = (j < bt) || (!openTop && j >= ny - bt);
    const bool wallZ = (k < bt) || (k >= nz - bt);
    if (wallX || wallY || wallZ) s = 1;
    solid[idx] = s;
}

// Device mirror of water3d_internal::classifyFace (free-slip walls): 0 open,
// 1 normal (no-penetration, held at zero), 2 tangential (runs along a wall,
// filled by extrapolation), 3 deep inside solids (held at zero).
__device__ inline int faceKindDev(int axis, int i, int j, int k, const uint8_t* solid,
                                  int nx, int ny, int nz, bool openTop) {
    auto inside = [&](int ci, int cj, int ck) {
        return ci >= 0 && cj >= 0 && ck >= 0 && ci < nx && cj < ny && ck < nz;
    };
    int ai = i, aj = j, ak = k;
    if (axis == 0) --ai; else if (axis == 1) --aj; else --ak;
    const int bi = i, bj = j, bk = k;
    const bool aIn = inside(ai, aj, ak);
    const bool bIn = inside(bi, bj, bk);
    const bool aSolid = aIn ? (solid[idxCell3D(ai, aj, ak, nx, ny)] != 0) : true;
    const bool bSolid = bIn ? (solid[idxCell3D(bi, bj, bk, nx, ny)] != 0) : !(axis == 1 && bj == ny && openTop);
    if (!aSolid && !bSolid) return 0;
    if (aSolid != bSolid) return 1;
    const int d1 = (axis == 0) ? 1 : 0;
    const int d2 = (axis == 2) ? 1 : 2;
    for (int o = 0; o < 2; ++o) {
        const bool oin = (o == 0) ? aIn : bIn;
        if (!oin) continue;
        const int oi = (o == 0) ? ai : bi, oj = (o == 0) ? aj : bj, ok = (o == 0) ? ak : bk;
        for (int d = 0; d < 2; ++d) {
            const int axisD = (d == 0) ? d1 : d2;
            for (int s = -1; s <= 1; s += 2) {
                int ci = oi, cj = oj, ck = ok;
                if (axisD == 0) ci += s; else if (axisD == 1) cj += s; else ck += s;
                if (inside(ci, cj, ck) && solid[idxCell3D(ci, cj, ck, nx, ny)] == 0) return 2;
            }
        }
    }
    return 3;
}

__device__ inline bool faceHeldAtZeroDev(int kind, bool freeSlip) {
    if (kind == 2) return !freeSlip;
    return kind == 1 || kind == 3;
}

// The three face lattices are handled by one launch in several kernels:
// faces are numbered u, then v, then w.  Decodes the lattice and the face.
__device__ inline void faceOfConcat(int idx, int nx, int ny, int nz, int& axis, int& local, int& i, int& j, int& k) {
    const int uCount = (nx + 1) * ny * nz;
    const int vCount = nx * (ny + 1) * nz;
    if (idx < uCount) { axis = 0; local = idx; decode3(local, nx + 1, ny, i, j, k); }
    else if (idx < uCount + vCount) { axis = 1; local = idx - uCount; decode3(local, nx, ny + 1, i, j, k); }
    else { axis = 2; local = idx - uCount - vCount; decode3(local, nx, ny, i, j, k); }
}

// ---------------------------------------------------------------------------
// SDF solids (plan row 5; MACWater3D::solidPhiAt, pushParticlesOutOfSolids,
// constrainSolidFaces, extendLiquidIntoCutCells on the host).
// ---------------------------------------------------------------------------
constexpr float kSdfParticleGap = 0.01f;          // water3d_solid::kSolidParticleGap
constexpr float kSdfLiquidExtrapolateBelow = 0.5f;   // water3d_solid::kLiquidExtrapolateBelow

__device__ inline float solidPhiDev(const float* phiN, float x, float y, float z, int nx, int ny, int nz, float dx,
                                    float* gx, float* gy, float* gz) {
    const int sx = nx + 1, sy = ny + 1;
    const float fx = clampf3D(x / dx, 0.0f, (float)nx);
    const float fy = clampf3D(y / dx, 0.0f, (float)ny);
    const float fz = clampf3D(z / dx, 0.0f, (float)nz);
    const int i = min((int)fx, nx - 1), j = min((int)fy, ny - 1), k = min((int)fz, nz - 1);
    const float tx = fx - i, ty = fy - j, tz = fz - k;
    auto P = [&](int a, int b2, int c) { return phiN[(i + a) + sx * ((j + b2) + sy * (k + c))]; };
    const float p000 = P(0, 0, 0), p100 = P(1, 0, 0), p010 = P(0, 1, 0), p110 = P(1, 1, 0);
    const float p001 = P(0, 0, 1), p101 = P(1, 0, 1), p011 = P(0, 1, 1), p111 = P(1, 1, 1);
    const float c00 = p000 + (p100 - p000) * tx, c10 = p010 + (p110 - p010) * tx;
    const float c01 = p001 + (p101 - p001) * tx, c11 = p011 + (p111 - p011) * tx;
    const float c0 = c00 + (c10 - c00) * ty, c1 = c01 + (c11 - c01) * ty;
    if (gx != nullptr) {
        const float inv = 1.0f / dx;
        const float dx00 = p100 - p000, dx10 = p110 - p010, dx01 = p101 - p001, dx11 = p111 - p011;
        *gx = ((dx00 + (dx10 - dx00) * ty) * (1.0f - tz) + (dx01 + (dx11 - dx01) * ty) * tz) * inv;
        *gy = ((c10 - c00) * (1.0f - tz) + (c11 - c01) * tz) * inv;
        *gz = (c1 - c0) * inv;
    }
    return c0 + (c1 - c0) * tz;
}

// Pushes a particle out of the solid (free slip), back along its path from
// (x0, y0, z0) when `path` (MACWater3D::pushParticleOutOfSolid), else along
// the SDF gradient.
__device__ inline void pushOutOfSolidDev(MACWater3D::Particle& p, float x0, float y0, float z0, bool path,
                                         const float* phiN, int nx, int ny, int nz, float dx) {
    const float gap = kSdfParticleGap * dx;
    float gx, gy, gz;
    float phi = solidPhiDev(phiN, p.x, p.y, p.z, nx, ny, nz, dx, &gx, &gy, &gz);
    if (path) {
        const float sx = p.x - x0, sy = p.y - y0, sz = p.z - z0;
        const float len = sqrtf(sx * sx + sy * sy + sz * sz);
        if (len > 0.0f && solidPhiDev(phiN, x0, y0, z0, nx, ny, nz, dx, nullptr, nullptr, nullptr) > 0.0f) {
            const int n = min(64, max(1, (int)ceilf(len / (0.5f * dx))));
            float sOut = -1.0f, sIn = -1.0f;
            for (int q = 1; q <= n; ++q) {
                const float s = (float)q / (float)n;
                const float f = (q == n) ? phi : solidPhiDev(phiN, x0 + s * sx, y0 + s * sy, z0 + s * sz, nx, ny, nz, dx, nullptr, nullptr, nullptr);
                if (f < 0.0f) { sIn = s; sOut = (float)(q - 1) / (float)n; break; }
            }
            if (sIn > 0.0f) {
                for (int it = 0; it < 12; ++it) {
                    const float mid = 0.5f * (sOut + sIn);
                    if (solidPhiDev(phiN, x0 + mid * sx, y0 + mid * sy, z0 + mid * sz, nx, ny, nz, dx, nullptr, nullptr, nullptr) < 0.0f) sIn = mid;
                    else sOut = mid;
                }
                const float ex = x0 + sOut * sx, ey = y0 + sOut * sy, ez = z0 + sOut * sz;
                float nxv, nyv, nzv;
                solidPhiDev(phiN, ex, ey, ez, nx, ny, nz, dx, &nxv, &nyv, &nzv);
                const float gn = sqrtf(nxv * nxv + nyv * nyv + nzv * nzv);
                if (gn > 1e-6f) {
                    nxv /= gn; nyv /= gn; nzv /= gn;
                    const float depth = (ex - p.x) * nxv + (ey - p.y) * nyv + (ez - p.z) * nzv;
                    if (depth > 0.0f) {
                        const float target = fminf(0.5f * dx, fmaxf(gap, depth));
                        float cx = p.x + nxv * (depth + target), cy = p.y + nyv * (depth + target), cz = p.z + nzv * (depth + target);
                        bool keep = true;   // the motion along the surface (MACWater3D::pushParticleOutOfSolid)
                        const float lx = cx - ex, ly = cy - ey, lz = cz - ez;
                        const int m = min(64, max(1, (int)ceilf(sqrtf(lx * lx + ly * ly + lz * lz) / (0.5f * dx))));
                        for (int q = 1; q <= m && keep; ++q) {
                            const float s = (float)q / (float)m;
                            if (solidPhiDev(phiN, ex + s * lx, ey + s * ly, ez + s * lz, nx, ny, nz, dx, nullptr, nullptr, nullptr) < -0.5f * dx) keep = false;
                        }
                        if (keep) {
                            float hx, hy, hz;
                            if (solidPhiDev(phiN, cx, cy, cz, nx, ny, nz, dx, &hx, &hy, &hz) < gap && hx * nxv + hy * nyv + hz * nzv <= 0.0f) keep = false;
                        }
                        if (!keep) { cx = ex + nxv * target; cy = ey + nyv * target; cz = ez + nzv * target; }
                        p.x = cx; p.y = cy; p.z = cz;
                        const float vn = p.u * nxv + p.v * nyv + p.w * nzv;
                        if (vn < 0.0f) { p.u -= vn * nxv; p.v -= vn * nyv; p.w -= vn * nzv; }
                        phi = solidPhiDev(phiN, p.x, p.y, p.z, nx, ny, nz, dx, &gx, &gy, &gz);
                    }
                }
            }
        }
    }
    if (phi >= gap) return;
    const float target = fminf(0.5f * dx, fmaxf(gap, -phi));   // reflected (MACWater3D::pushParticleOutOfSolid)
    for (int it = 0; it < 3 && phi < gap; ++it) {
        const float gn = sqrtf(gx * gx + gy * gy + gz * gz);
        if (gn < 1e-6f) break;
        const float nxv = gx / gn, nyv = gy / gn, nzv = gz / gn;
        const float step = (target - phi) / fmaxf(0.2f, gn);
        p.x += nxv * step; p.y += nyv * step; p.z += nzv * step;
        const float vn = p.u * nxv + p.v * nyv + p.w * nzv;
        if (vn < 0.0f) { p.u -= vn * nxv; p.v -= vn * nyv; p.w -= vn * nzv; }
        phi = solidPhiDev(phiN, p.x, p.y, p.z, nx, ny, nz, dx, &gx, &gy, &gz);
    }
}

// Closed faces (weight 0) that are not held: the extrapolated velocity (read
// from su/sv/sw, copies) minus its component along the SDF normal.  With
// `zeroOnly` (test switch noConstraint) they are set to zero instead.
__global__ void constrainSolidFacesKernel(float* u, float* v, float* w, const float* su, const float* sv, const float* sw,
                                          const float* fu, const float* fv, const float* fwFaces, const uint8_t* held,
                                          const float* phiN, int nx, int ny, int nz, float dx, bool zeroOnly) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = (nx + 1) * ny * nz + nx * (ny + 1) * nz + nx * ny * (nz + 1);
    if (idx >= total) return;
    int axis, local, i, j, k;
    faceOfConcat(idx, nx, ny, nz, axis, local, i, j, k);
    const float* wgt = (axis == 0) ? fu : (axis == 1) ? fv : fwFaces;
    if (wgt == nullptr || wgt[local] > 0.0f) return;
    float* field = (axis == 0) ? u : (axis == 1) ? v : w;
    if (zeroOnly) { field[local] = 0.0f; return; }
    if (held[idx]) return;
    const float x = (i + (axis == 0 ? 0.0f : 0.5f)) * dx;
    const float y = (j + (axis == 1 ? 0.0f : 0.5f)) * dx;
    const float z = (k + (axis == 2 ? 0.0f : 0.5f)) * dx;
    float gx, gy, gz;
    const float phi = solidPhiDev(phiN, x, y, z, nx, ny, nz, dx, &gx, &gy, &gz);
    if (phi < -3.0f * dx) { field[local] = 0.0f; return; }
    const float gn = sqrtf(gx * gx + gy * gy + gz * gz);
    if (gn < 1e-6f) return;
    const float n0 = gx / gn, n1 = gy / gn, n2 = gz / gn;
    const float own = ((axis == 0) ? su : (axis == 1) ? sv : sw)[local];
    const float vel0 = (axis == 0) ? own : sampleFaceTrilinearDev(su, nullptr, latticeU(nx, ny, nz), x, y, z, dx);
    const float vel1 = (axis == 1) ? own : sampleFaceTrilinearDev(sv, nullptr, latticeV(nx, ny, nz), x, y, z, dx);
    const float vel2 = (axis == 2) ? own : sampleFaceTrilinearDev(sw, nullptr, latticeW(nx, ny, nz), x, y, z, dx);
    const float vn = vel0 * n0 + vel1 * n1 + vel2 * n2;
    field[local] = own - vn * ((axis == 0) ? n0 : (axis == 1) ? n1 : n2);
}

// No air is seeded in a cut cell (two-phase, MACWater3D::cutCellNextToLiquid)
// that is under half open (its level set comes from its neighbours) or open
// to a cell holding liquid particles (liquid by extrapolation).  False
// without SDF solids.
__device__ inline bool cutCellNextToLiquidDev(int idx, const int* countL, const float* cellOpen,
                                              const float* fu, const float* fv, const float* fw, int nx, int ny, int nz) {
    if (cellOpen == nullptr || cellOpen[idx] >= 1.0f) return false;
    if (cellOpen[idx] < kSdfLiquidExtrapolateBelow) return true;   // its phase comes from its neighbours
    int i, j, k;
    decode3(idx, nx, ny, i, j, k);
    auto wet = [&](int ni, int nj, int nk, float open) {
        if (ni < 0 || nj < 0 || nk < 0 || ni >= nx || nj >= ny || nk >= nz) return false;
        return open > 0.0f && countL[idxCell3D(ni, nj, nk, nx, ny)] > 0;
    };
    return wet(i - 1, j, k, fu[idxU3D(i, j, k, nx, ny)]) || wet(i + 1, j, k, fu[idxU3D(i + 1, j, k, nx, ny)]) ||
           wet(i, j - 1, k, fv[idxV3D(i, j, k, nx, ny)]) || wet(i, j + 1, k, fv[idxV3D(i, j + 1, k, nx, ny)]) ||
           wet(i, j, k - 1, fw[idxW3D(i, j, k, nx, ny)]) || wet(i, j, k + 1, fw[idxW3D(i, j, k + 1, nx, ny)]);
}

// Empty cells that count as liquid (MACWater3D::extendLiquidIntoCutCells): a
// cut cell that touches liquid and no dry whole cell (it lies under the
// liquid); with `fillWhole` (single phase) any cell of a group of at most
// kEnclosedVoidCellsDev empty cells that touches only liquid and solid.
// cellOpen and the face weights are null without SDF solids.
// A sliver (open volume under `sliverBelow` = 1 / particles per cell: it
// cannot hold one particle at the rest density) without particles is skipped
// like a solid cell and takes its state afterwards (sliverFollowKernel).
constexpr int kEnclosedVoidCellsDev = 4;   // water3d_solid::kEnclosedVoidCells
__device__ inline bool emptySliverDev(const uint8_t* liquid, const float* cellOpen, int id, float sliverBelow) {
    return cellOpen != nullptr && !liquid[id] && cellOpen[id] < sliverBelow;
}
__global__ void extendLiquidCutKernel(const uint8_t* liquid, uint8_t* out, const uint8_t* solid, const float* cellOpen,
                                      const float* fu, const float* fv, const float* fw, int nx, int ny, int nz,
                                      bool fillWhole, bool openTop, float sliverBelow, const int* airCount) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny * nz) return;
    uint8_t value = liquid[idx];
    const float open = (cellOpen != nullptr) ? cellOpen[idx] : 1.0f;
    // airCount (two-phase level set, extendLevelSetByLiquidRule): a cell holding air particles stays air
    const bool airHeld = airCount != nullptr && airCount[idx] > 0;
    if (!value && !solid[idx] && !airHeld && (open < 1.0f || fillWhole) && open >= sliverBelow) {
        int i, j, k;
        decode3(idx, nx, ny, i, j, k);
        int wetN = 0, dryN = 0, dryWhole = 0;
        auto look = [&](int ni, int nj, int nk, float faceOpen) {
            if (faceOpen <= 0.0f) return;
            if (nj >= ny) { if (openTop) { ++dryN; ++dryWhole; } return; }   // the open top is air
            if (ni < 0 || nj < 0 || nk < 0 || ni >= nx || nk >= nz) return;
            const int nid = idxCell3D(ni, nj, nk, nx, ny);
            if (solid[nid] || emptySliverDev(liquid, cellOpen, nid, sliverBelow)) return;
            if (liquid[nid]) ++wetN;
            else { ++dryN; if (cellOpen == nullptr || cellOpen[nid] >= 1.0f) ++dryWhole; }
        };
        look(i - 1, j, k, faceWeightAt(fu, idxU3D(i, j, k, nx, ny))); look(i + 1, j, k, faceWeightAt(fu, idxU3D(i + 1, j, k, nx, ny)));
        look(i, j - 1, k, faceWeightAt(fv, idxV3D(i, j, k, nx, ny))); look(i, j + 1, k, faceWeightAt(fv, idxV3D(i, j + 1, k, nx, ny)));
        look(i, j, k - 1, faceWeightAt(fw, idxW3D(i, j, k, nx, ny))); look(i, j, k + 1, faceWeightAt(fw, idxW3D(i, j, k + 1, nx, ny)));
        bool wet = (open < 1.0f) && wetN > 0 && dryWhole == 0;
        if (!wet && fillWhole && wetN > 0) {
            int group[kEnclosedVoidCellsDev];
            int count = 1;
            group[0] = idx;
            bool enclosed = true;
            for (int q = 0; q < count && enclosed; ++q) {
                int ci, cj, ck;
                decode3(group[q], nx, ny, ci, cj, ck);
                auto visit = [&](int ni, int nj, int nk, float faceOpen) {
                    if (!enclosed || faceOpen <= 0.0f) return;
                    if (nj >= ny) { if (openTop) enclosed = false; return; }
                    if (ni < 0 || nj < 0 || nk < 0 || ni >= nx || nk >= nz) return;
                    const int nid = idxCell3D(ni, nj, nk, nx, ny);
                    if (solid[nid] || liquid[nid] || emptySliverDev(liquid, cellOpen, nid, sliverBelow)) return;
                    for (int g = 0; g < count; ++g) if (group[g] == nid) return;
                    if (count == kEnclosedVoidCellsDev) { enclosed = false; return; }
                    group[count++] = nid;
                };
                visit(ci - 1, cj, ck, faceWeightAt(fu, idxU3D(ci, cj, ck, nx, ny))); visit(ci + 1, cj, ck, faceWeightAt(fu, idxU3D(ci + 1, cj, ck, nx, ny)));
                visit(ci, cj - 1, ck, faceWeightAt(fv, idxV3D(ci, cj, ck, nx, ny))); visit(ci, cj + 1, ck, faceWeightAt(fv, idxV3D(ci, cj + 1, ck, nx, ny)));
                visit(ci, cj, ck - 1, faceWeightAt(fw, idxW3D(ci, cj, ck, nx, ny))); visit(ci, cj, ck + 1, faceWeightAt(fw, idxW3D(ci, cj, ck + 1, nx, ny)));
            }
            wet = enclosed;
        }
        if (wet) value = 1;
    }
    out[idx] = value;
}

// Retract passes of MACWater3D::extendLiquidIntoCutCells: an empty cut cell
// the passes counted liquid (`occupied` = the mask from the particles alone)
// that still has an air cell next to it is air again (the liquid's edge),
// unless it has liquid below it and beside it (the surface row at a wall).
__global__ void retractLiquidCutKernel(const uint8_t* liquid, const uint8_t* occupied, uint8_t* out, const uint8_t* solid,
                                       const float* cellOpen, const float* fu, const float* fv, const float* fw,
                                       int nx, int ny, int nz, bool openTop, float sliverBelow) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny * nz) return;
    uint8_t value = liquid[idx];
    if (value && !occupied[idx] && !solid[idx] && cellOpen[idx] < 1.0f) {
        int i, j, k;
        decode3(idx, nx, ny, i, j, k);
        bool air = false;
        auto look = [&](int ni, int nj, int nk, float faceOpen) {
            if (air || faceOpen <= 0.0f) return;
            if (nj >= ny) { if (openTop) air = true; return; }
            if (ni < 0 || nj < 0 || nk < 0 || ni >= nx || nk >= nz) return;
            const int nid = idxCell3D(ni, nj, nk, nx, ny);
            if (!solid[nid] && !liquid[nid] && !emptySliverDev(liquid, cellOpen, nid, sliverBelow)) air = true;
        };
        look(i - 1, j, k, faceWeightAt(fu, idxU3D(i, j, k, nx, ny))); look(i + 1, j, k, faceWeightAt(fu, idxU3D(i + 1, j, k, nx, ny)));
        look(i, j - 1, k, faceWeightAt(fv, idxV3D(i, j, k, nx, ny))); look(i, j + 1, k, faceWeightAt(fv, idxV3D(i, j + 1, k, nx, ny)));
        look(i, j, k - 1, faceWeightAt(fw, idxW3D(i, j, k, nx, ny))); look(i, j, k + 1, faceWeightAt(fw, idxW3D(i, j, k + 1, nx, ny)));
        if (air) {
            // liquid below it and beside it: the surface row at a wall stays liquid
            auto wetAt = [&](int ni, int nj, int nk, float faceOpen) {
                if (faceOpen <= 0.0f || ni < 0 || nj < 0 || nk < 0 || ni >= nx || nj >= ny || nk >= nz) return false;
                const int nid = idxCell3D(ni, nj, nk, nx, ny);
                return !solid[nid] && liquid[nid] != 0;
            };
            const bool below = wetAt(i, j - 1, k, faceWeightAt(fv, idxV3D(i, j, k, nx, ny)));
            const bool beside = wetAt(i - 1, j, k, faceWeightAt(fu, idxU3D(i, j, k, nx, ny))) || wetAt(i + 1, j, k, faceWeightAt(fu, idxU3D(i + 1, j, k, nx, ny))) ||
                                wetAt(i, j, k - 1, faceWeightAt(fw, idxW3D(i, j, k, nx, ny))) || wetAt(i, j, k + 1, faceWeightAt(fw, idxW3D(i, j, k + 1, nx, ny)));
            if (below && beside) air = false;
        }
        if (air) value = 0;
    }
    out[idx] = value;
}

// Last pass: a sliver without particles takes the state of the cell across
// its most open face (the open top is air).
__global__ void sliverFollowKernel(const uint8_t* liquid, uint8_t* out, const uint8_t* solid, const float* cellOpen,
                                   const float* fu, const float* fv, const float* fw, int nx, int ny, int nz,
                                   bool openTop, float sliverBelow) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny * nz) return;
    uint8_t value = liquid[idx];
    if (!value && !solid[idx] && cellOpen[idx] < sliverBelow) {
        int i, j, k;
        decode3(idx, nx, ny, i, j, k);
        float best = 0.0f;
        int bestId = -1;
        auto look = [&](int ni, int nj, int nk, float faceOpen) {
            if (faceOpen <= best) return;
            if (nj >= ny) { if (openTop) { best = faceOpen; bestId = -1; } return; }
            if (ni < 0 || nj < 0 || nk < 0 || ni >= nx || nk >= nz) return;
            const int nid = idxCell3D(ni, nj, nk, nx, ny);
            if (solid[nid]) return;
            best = faceOpen;
            bestId = nid;
        };
        look(i - 1, j, k, faceWeightAt(fu, idxU3D(i, j, k, nx, ny))); look(i + 1, j, k, faceWeightAt(fu, idxU3D(i + 1, j, k, nx, ny)));
        look(i, j - 1, k, faceWeightAt(fv, idxV3D(i, j, k, nx, ny))); look(i, j + 1, k, faceWeightAt(fv, idxV3D(i, j + 1, k, nx, ny)));
        look(i, j, k - 1, faceWeightAt(fw, idxW3D(i, j, k, nx, ny))); look(i, j, k + 1, faceWeightAt(fw, idxW3D(i, j, k + 1, nx, ny)));
        if (bestId >= 0 && liquid[bestId]) value = 1;
    }
    out[idx] = value;
}

// Two-phase: the level set of a mostly covered cut cell is the mean over the
// cells it is open to that are at least half open (extendLevelSetIntoCutCells).
__global__ void extendLevelSetCutKernel(const float* phiIn, float* phiOut, const uint8_t* solid, const float* cellOpen,
                                        const float* fu, const float* fv, const float* fw, int nx, int ny, int nz) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny * nz) return;
    float value = phiIn[idx];
    if (!solid[idx] && cellOpen[idx] < kSdfLiquidExtrapolateBelow) {
        int i, j, k;
        decode3(idx, nx, ny, i, j, k);
        float sum = 0.0f;
        int count = 0;
        auto take = [&](int ni, int nj, int nk, float open) {
            if (ni < 0 || nj < 0 || nk < 0 || ni >= nx || nj >= ny || nk >= nz) return;
            if (open <= 0.0f) return;
            const int nid = idxCell3D(ni, nj, nk, nx, ny);
            if (solid[nid] || cellOpen[nid] < kSdfLiquidExtrapolateBelow) return;
            sum += phiIn[nid];
            ++count;
        };
        take(i - 1, j, k, fu[idxU3D(i, j, k, nx, ny)]); take(i + 1, j, k, fu[idxU3D(i + 1, j, k, nx, ny)]);
        take(i, j - 1, k, fv[idxV3D(i, j, k, nx, ny)]); take(i, j + 1, k, fv[idxV3D(i, j + 1, k, nx, ny)]);
        take(i, j, k - 1, fw[idxW3D(i, j, k, nx, ny)]); take(i, j, k + 1, fw[idxW3D(i, j, k + 1, nx, ny)]);
        if (count > 0) value = sum / (float)count;
    }
    phiOut[idx] = value;
}

// Faces held at zero for the whole step: the no-penetration faces, faces
// deep inside solids (free slip: faces along a wall are not held) and closed
// cut faces.  Built once per step from the solid mask; every boundary pass,
// the extrapolation seed and the extrapolation read this byte instead of
// re-classifying the face against up to nine solid cells.
__global__ void buildFaceHeldKernel(const uint8_t* solid, const float* fu, const float* fv, const float* fw,
                                    uint8_t* held, int nx, int ny, int nz, bool openTop, bool freeSlip, bool closedHeld) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = (nx + 1) * ny * nz + nx * (ny + 1) * nz + nx * ny * (nz + 1);
    if (idx >= total) return;
    int axis, local, i, j, k;
    faceOfConcat(idx, nx, ny, nz, axis, local, i, j, k);
    const float* weights = (axis == 0) ? fu : (axis == 1) ? fv : fw;
    // closedHeld false (SDF solids): closed faces are never held, also next to
    // a fully covered cell; they carry the constrained tangential velocity
    // (constrainSolidFacesKernel)
    const bool kindHeld = faceHeldAtZeroDev(faceKindDev(axis, i, j, k, solid, nx, ny, nz, openTop), freeSlip);
    const bool closed = faceWeightAt(weights, local) <= 0.0f;
    const bool h = closedHeld ? (kindHeld || closed) : (kindHeld && !closed);
    held[idx] = h ? (uint8_t)1 : (uint8_t)0;
}

// Velocity boundary conditions: one pass over all faces, zeroing the held ones.
__global__ void applyBoundaryFusedKernel(float* u, float* v, float* w, const uint8_t* held,
                                         int uCount, int vCount, int wCount) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= uCount + vCount + wCount) return;
    if (!held[idx]) return;
    if (idx < uCount) u[idx] = 0.0f;
    else if (idx < uCount + vCount) v[idx - uCount] = 0.0f;
    else w[idx - uCount - vCount] = 0.0f;
}

// Emitter inflow faces (MACWater3D::emitterBoundary): the prescribed
// velocity on each listed face (concatenated u, v, w index).
__global__ void emitterFacesKernel(float* u, float* v, float* w, const int* face, const float* value,
                                   int count, int uCount, int vCount) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const int f = face[idx];
    if (f < uCount) u[f] = value[idx];
    else if (f < uCount + vCount) v[f - uCount] = value[idx];
    else w[f - uCount - vCount] = value[idx];
}

// The viscosity's right-hand side of a face downstream of an inflow face:
// its fixed neighbour has the inflow velocity, not zero (alpha * value).
__global__ void emitterViscRhsKernel(float* bu, float* bv, float* bw, const uint8_t* au, const uint8_t* av, const uint8_t* aw,
                                     const int* face, const float* value, int count, int uCount, int vCount, float alpha) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const int f = face[idx];
    if (f < uCount) { if (au[f]) bu[f] += alpha * value[idx]; }
    else if (f < uCount + vCount) { const int l = f - uCount; if (av[l]) bv[l] += alpha * value[idx]; }
    else { const int l = f - uCount - vCount; if (aw[l]) bw[l] += alpha * value[idx]; }
}

// ---------------------------------------------------------------------------
// Particle housekeeping: solids, bounds, binning (counting sort).
// ---------------------------------------------------------------------------
// A particle inside a solid cell is moved to the nearest free cell centre
// within two cells (velocity zeroed); returns false when there is none.
__device__ inline bool resolveSolidParticleDev(MACWater3D::Particle& p, const uint8_t* solid,
                                               int nx, int ny, int nz, float dx) {
    int i, j, k;
    cellOf(p.x, p.y, p.z, dx, nx, ny, nz, i, j, k);
    if (!solid[idxCell3D(i, j, k, nx, ny)]) return true;

    bool found = false;
    int bestI = i, bestJ = j, bestK = k;
    float bestD2 = 1e30f;
    for (int rad = 1; rad <= 2 && !found; ++rad) {
        for (int dk = -rad; dk <= rad; ++dk) {
            for (int dj = -rad; dj <= rad; ++dj) {
                for (int di = -rad; di <= rad; ++di) {
                    const int ii = clampi3D(i + di, 0, nx - 1);
                    const int jj = clampi3D(j + dj, 0, ny - 1);
                    const int kk = clampi3D(k + dk, 0, nz - 1);
                    if (solid[idxCell3D(ii, jj, kk, nx, ny)]) continue;
                    const float d2 = (float)(di * di + dj * dj + dk * dk);
                    if (d2 < bestD2) {
                        bestD2 = d2;
                        bestI = ii; bestJ = jj; bestK = kk;
                        found = true;
                    }
                }
            }
        }
    }
    if (!found) return false;
    p.x = (bestI + 0.5f) * dx;
    p.y = (bestJ + 0.5f) * dx;
    p.z = (bestK + 0.5f) * dx;
    p.u = p.v = p.w = 0.0f;
    p.c00 = p.c01 = p.c02 = 0.0f;
    p.c10 = p.c11 = p.c12 = 0.0f;
    p.c20 = p.c21 = p.c22 = 0.0f;
    return true;
}

// Keeps a particle inside the open part of the box (border cells are solid).
// With an open top the pressure solve lets liquid flow out, so a particle
// that crosses the top leaves the domain (returns false) instead of being
// pinned to the ceiling, which made the transfers blow up.  Mirrors
// MACWater3D::enforceParticleBounds.
__device__ inline bool enforceParticleBoundsDev(MACWater3D::Particle& p, int nx, int ny, int nz,
                                                float dx, int bt, bool openTop) {
    const float minX = (bt + 0.5f) * dx;
    const float maxX = (nx - bt - 0.5f) * dx;
    const float minY = (bt + 0.5f) * dx;
    const float maxY = (ny - bt - 0.5f) * dx;
    const float topY = (float)ny * dx;
    const float minZ = (bt + 0.5f) * dx;
    const float maxZ = (nz - bt - 0.5f) * dx;
    if (p.x < minX) { p.x = minX; if (p.u < 0.0f) p.u = 0.0f; }
    if (p.x > maxX) { p.x = maxX; if (p.u > 0.0f) p.u = 0.0f; }
    if (p.y < minY) { p.y = minY; if (p.v < 0.0f) p.v = 0.0f; }
    if (openTop) {
        if (p.y >= topY) return false;
    } else if (p.y > maxY) {
        p.y = maxY; if (p.v > 0.0f) p.v = 0.0f;
    }
    if (p.z < minZ) { p.z = minZ; if (p.w < 0.0f) p.w = 0.0f; }
    if (p.z > maxZ) { p.z = maxZ; if (p.w > 0.0f) p.w = 0.0f; }
    return true;
}

__global__ void resolveSolidParticlesKernel(DevParticles P, int count,
                                            const uint8_t* solid, int* deadCounter,
                                            int nx, int ny, int nz, float dx) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    if (!devLive(P.pos[idx])) return;
    MACWater3D::Particle p = devLoadParticle(P, idx);
    if (!resolveSolidParticleDev(p, solid, nx, ny, nz, dx)) {
        devKill(P, idx);
        atomicAdd(deadCounter, 1);
        return;
    }
    devStoreParticle(P, idx, p);
}

__global__ void enforceParticleBoundsKernel(DevParticles P, int count,
                                            int* deadCounter, int* leftCounter,
                                            int nx, int ny, int nz, float dx, int bt, bool openTop) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const float4 pos = P.pos[idx];
    if (!devLive(pos)) return;
    MACWater3D::Particle p = devLoadParticle(P, idx);
    if (!enforceParticleBoundsDev(p, nx, ny, nz, dx, bt, openTop)) {
        devKill(P, idx);
        atomicAdd(deadCounter, 1);
        atomicAdd(leftCounter, 1);
        return;
    }
    P.pos[idx] = make_float4(p.x, p.y, p.z, pos.w);
    P.vel[idx] = make_float4(p.u, p.v, p.w, p.age);
}

// Counting pass of the sort: the cell of every live particle and its rank
// among the cell's particles of the same phase (a bin holds the liquid
// first, then the air, so each phase is a contiguous run).
__global__ void binCountKernel(const float4* pos, int count,
                               int* countL, int* countA, int* particleCell, int* particleRank,
                               int nx, int ny, int nz, float dx) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const float4 p = pos[idx];
    if (!devLive(p)) {
        particleCell[idx] = -1;
        return;
    }
    int i, j, k;
    cellOf(p.x, p.y, p.z, dx, nx, ny, nz, i, j, k);
    const int cell = idxCell3D(i, j, k, nx, ny);
    particleCell[idx] = cell;
    particleRank[idx] = atomicAdd((devAir(p) ? countA : countL) + cell, 1);
}

// Particles per cell from the per-phase counts (the scan runs on it) and the
// live totals per phase.
__global__ void binTotalsKernel(const int* countL, const int* countA, int* cellCounts, int cellCount,
                                int* totalL, int* totalA) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int l = 0, a = 0;
    if (idx < cellCount) {
        l = countL[idx];
        a = countA[idx];
        cellCounts[idx] = l + a;
    }
    for (int o = 16; o > 0; o >>= 1) {
        l += __shfl_down_sync(0xffffffffu, l, o);
        a += __shfl_down_sync(0xffffffffu, a, o);
    }
    if ((threadIdx.x & 31) == 0) {
        if (l) atomicAdd(totalL, l);
        if (a) atomicAdd(totalA, a);
    }
}

// Scatter pass of the sort: a particle goes to its cell's offset, plus the
// cell's liquid count when it is air, plus its rank.  The two-phase step
// thins cells before the sort (tpThin*CellsKernel): a particle of rank r in
// [highBand, highBand + kill[cell]) of its phase is dropped and the ranks
// above the window close the gap; particles appended after the thinning
// (idx >= oldCount) were ranked on the thinned counts and go where they are.
__global__ void binScatterKernel(DevParticles src, int count, int oldCount,
                                 const int* particleCell, const int* particleRank,
                                 const int* cellOffsets, const int* countL,
                                 const int* killL, int highBandL, const int* killA, int highBandA,
                                 DevParticles dst) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const int cell = particleCell[idx];
    if (cell < 0) return;
    const float4 pos = src.pos[idx];
    const bool air = devAir(pos);
    int rank = particleRank[idx];
    if (idx < oldCount) {
        const int* kill = air ? killA : killL;
        if (kill != nullptr) {
            const int hb = air ? highBandA : highBandL;
            const int k = kill[cell];
            if (k > 0 && rank >= hb) {
                if (rank < hb + k) return;
                rank -= k;
            }
        }
    }
    const int dest = cellOffsets[cell] + (air ? countL[cell] : 0) + rank;
    dst.pos[dest] = pos;
    dst.vel[dest] = src.vel[idx];
    dst.cA[dest] = src.cA[idx];
    dst.cB[dest] = src.cB[idx];
    dst.cC[dest] = src.cC[idx];
}

__global__ void liquidFromCountsKernel(const int* cellCounts, const uint8_t* solid, uint8_t* liquid, int cellCount) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= cellCount) return;
    liquid[idx] = (cellCounts[idx] > 0 && !solid[idx]) ? (uint8_t)1 : (uint8_t)0;
}

__global__ void markLiquidFromParticlesKernel(const float4* pos, int count,
                                              const uint8_t* solid, uint8_t* liquid,
                                              int nx, int ny, int nz, float dx) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const float4 p = pos[idx];
    if (!devLive(p)) return;
    int i, j, k;
    cellOf(p.x, p.y, p.z, dx, nx, ny, nz, i, j, k);
    const int id = idxCell3D(i, j, k, nx, ny);
    if (!solid[id]) liquid[id] = 1;
}

__global__ void dilateLiquidKernel(const uint8_t* solid, const uint8_t* liquid, uint8_t* out,
                                   int nx, int ny, int nz) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int cellCount = nx * ny * nz;
    if (idx >= cellCount) return;
    int i, j, k;
    decode3(idx, nx, ny, i, j, k);
    if (solid[idx]) { out[idx] = 0; return; }
    if (liquid[idx]) { out[idx] = 1; return; }
    const bool near =
        (i > 0 && liquid[idxCell3D(i - 1, j, k, nx, ny)]) ||
        (i + 1 < nx && liquid[idxCell3D(i + 1, j, k, nx, ny)]) ||
        (j > 0 && liquid[idxCell3D(i, j - 1, k, nx, ny)]) ||
        (j + 1 < ny && liquid[idxCell3D(i, j + 1, k, nx, ny)]) ||
        (k > 0 && liquid[idxCell3D(i, j, k - 1, nx, ny)]) ||
        (k + 1 < nz && liquid[idxCell3D(i, j, k + 1, nx, ny)]);
    out[idx] = near ? 1 : 0;
}

}  // namespace

namespace {

// ---------------------------------------------------------------------------
// Particle <-> grid transfers (quadratic B-spline, APIC with D = dx^2/4 I).
//
// P2G gathers per cell: particles are sorted by cell, so one warp owns one
// cell and its lanes own the 108 (lattice node, component) slots the cell's
// particles can touch (a 4x3x3 node box per face lattice).  Each particle is
// staged once and every lane accumulates its slots in registers, so there
// are no atomics inside a cell.  A block's eight warps own a 2x2x2 tile of
// cells; each warp parks its 108 sums in shared memory and the flush threads
// add the up to eight contributions of every tile node (plain loads: a
// shared float atomic is a compare-and-swap loop on this architecture), so
// the global flush writes the tile's 240 node slots instead of the cells'
// 864: a third of the global atomics, which bounded the pass.  Both phases of
// the two-phase mode are accumulated in one pass (a particle's phase is a
// warp-uniform choice of accumulator set); single phase passes null air
// fields.  Scatter-style shared-memory tiles per particle were no faster
// here because consecutive particles hit the same nodes and serialise the
// shared atomics.
// ---------------------------------------------------------------------------
// Lane layout: lanes 0-8 own the U nodes with transverse offsets (b, c) =
// (lane % 3, lane / 3) and the four nodes along x; lanes 9-17 the V nodes
// with (a, c) and the four nodes along y; lanes 18-26 the W nodes with
// (a, b) and the four nodes along z; lanes 27-31 are idle.  Every lane keeps
// four accumulator pairs per phase and no per-slot state, and the node work
// is the same on every lane.  The B-spline weights of a chunk of particles
// are computed once per particle by the staging lane and read back as shared
// broadcasts, so the inner loop is a handful of selects and FMAs per node.
constexpr int kP2GChunk = 8;             // particles staged per warp (shared memory: three blocks per SM)
constexpr int kP2GWarpsPerBlock = 8;     // one warp per cell of a 2x2x2 tile
constexpr int kP2GTileSlots = 80;        // node slots of one component over the tile (5x4x4)
constexpr int kP2GLanes = 27;            // lanes with node slots

struct P2GStaged {
    float x, y, z;
    float base[3];      // velocity components
    float c[3][3];      // APIC rows
    float wC[3][3];     // centred 3-node weights per axis (nodes cell-1 .. cell+1)
    float wF[3][3];     // face 3-node weights per axis, starting at node cell-1+offF
    int offF[3];
    int live;           // 0 none, 1 liquid, 2 air
};

// Quadratic B-spline weights of a particle for the cell-relative node boxes.
// "Centred" axes (lattice offset 0.5) always start at node cell-1; the face
// axis (offset 0) starts at cell-1 or cell, so it spans 4 nodes with one
// zero weight.  offF = start node - (cell-1).
__device__ inline void p2gAxisWeights(float f, int cell, float wC[3], float wF[3], int& offF) {
    int base;
    quadraticBSpline1DDev(f - 0.5f, base, wC);   // offset-0.5 lattice: base == cell-1
    quadraticBSpline1DDev(f, base, wF);           // offset-0 lattice: base in {cell-1, cell}
    offF = clampi3D(base - (cell - 1), 0, 1);
}

// One staged particle into a lane's four node accumulators.
__device__ inline void p2gAccumulateDev(const P2GStaged& s, int comp, int t0, int t1,
                                        float px0, float py0, float pz0, float dx, bool apic,
                                        float& accV0, float& accV1, float& accV2, float& accV3,
                                        float& accW0, float& accW1, float& accW2, float& accW3) {
    // Transverse weight (centred stencils) and the face-axis weights of the
    // four nodes (face stencil shifted by offF).
    const int ax0 = (comp == 0) ? 1 : 0;
    const int ax1 = (comp == 2) ? 1 : 2;
    const float wt = s.wC[ax0][t0] * s.wC[ax1][t1];
    const bool shifted = (s.offF[comp] != 0);
    const float f0 = s.wF[comp][0], f1 = s.wF[comp][1], f2 = s.wF[comp][2];
    const float wa0 = wt * (shifted ? 0.0f : f0);
    const float wa1 = wt * (shifted ? f0 : f1);
    const float wa2 = wt * (shifted ? f1 : f2);
    const float wa3 = wt * (shifted ? f2 : 0.0f);
    // Node value: the particle velocity plus the APIC affine term, which is
    // linear in the node position along the face axis.
    float value0 = s.base[comp];
    float step = 0.0f;
    if (apic) {
        const float cx = s.c[comp][0], cy = s.c[comp][1], cz = s.c[comp][2];
        value0 += cx * (px0 - s.x) + cy * (py0 - s.y) + cz * (pz0 - s.z);
        step = dx * s.c[comp][comp];
    }
    accV0 += wa0 * value0;                 accW0 += wa0;
    accV1 += wa1 * (value0 + step);        accW1 += wa1;
    accV2 += wa2 * (value0 + 2.0f * step); accW2 += wa2;
    accV3 += wa3 * (value0 + 3.0f * step); accW3 += wa3;
}

__global__ void __launch_bounds__(kP2GWarpsPerBlock * 32, 3)
particleToGridCellKernel(DevParticles P, const int* cellOffsets,
                         float* u, float* v, float* w,
                         float* uWeight, float* vWeight, float* wWeight,
                         float* uA, float* vA, float* wA,
                         float* uWeightA, float* vWeightA, float* wWeightA,
                         const float* fu, const float* fv, const float* fw,
                         int nx, int ny, int nz, float dx, bool apic) {
    __shared__ P2GStaged sP[kP2GWarpsPerBlock][kP2GChunk];
    __shared__ float sSum[kP2GWarpsPerBlock][2][kP2GLanes][4][2];   // [warp][phase][lane][node][sum, weight]
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const bool twoPhase = (uA != nullptr);

    // The block's tile and this warp's cell in it.
    const int tilesX = (nx + 1) >> 1, tilesY = (ny + 1) >> 1;
    int ti, tj, tk;
    decode3((int)blockIdx.x, tilesX, tilesY, ti, tj, tk);
    const int ci = warp & 1, cj = (warp >> 1) & 1, ck = warp >> 2;
    const int i = 2 * ti + ci, j = 2 * tj + cj, k = 2 * tk + ck;
    const bool hasCell = (i < nx && j < ny && k < nz);
    int pBegin = 0, pEnd = 0;
    if (hasCell) {
        const int cell = idxCell3D(i, j, k, nx, ny);
        pBegin = cellOffsets[cell];
        pEnd = cellOffsets[cell + 1];
    }
    if (!__syncthreads_or(pEnd > pBegin)) return;   // the whole tile is empty

    const int comp = (lane < 9) ? 0 : (lane < 18) ? 1 : (lane < 27) ? 2 : 0;
    const bool active = (lane < 27);
    const int pairIdx = lane - 9 * comp;
    const int t0 = pairIdx % 3, t1 = pairIdx / 3;
    const DLattice L = (comp == 0) ? latticeU(nx, ny, nz) : (comp == 1) ? latticeV(nx, ny, nz) : latticeW(nx, ny, nz);
    // Node base (a = 0) per component: U (i-1+a, j-1+t0, k-1+t1),
    // V (i-1+t0, j-1+a, k-1+t1), W (i-1+t0, j-1+t1, k-1+a).
    const int nb0 = i - 1 + ((comp == 0) ? 0 : t0);
    const int nb1 = j - 1 + ((comp == 0) ? t0 : (comp == 1) ? 0 : t1);
    const int nb2 = k - 1 + ((comp == 2) ? 0 : t1);
    // Node positions: the base node plus a*dx along the face axis.
    const float px0 = ((float)nb0 + L.ox) * dx;
    const float py0 = ((float)nb1 + L.oy) * dx;
    const float pz0 = ((float)nb2 + L.oz) * dx;

    float lV0 = 0.0f, lV1 = 0.0f, lV2 = 0.0f, lV3 = 0.0f, lW0 = 0.0f, lW1 = 0.0f, lW2 = 0.0f, lW3 = 0.0f;
    float aV0 = 0.0f, aV1 = 0.0f, aV2 = 0.0f, aV3 = 0.0f, aW0 = 0.0f, aW1 = 0.0f, aW2 = 0.0f, aW3 = 0.0f;

    for (int chunk = pBegin; chunk < pEnd; chunk += kP2GChunk) {   // warp-uniform
        __syncwarp();
        if (lane < kP2GChunk) {
            // Stage one particle: fields and its B-spline weights on all axes.
            const int mine = chunk + lane;
            P2GStaged s;
            s.live = 0;
            if (mine < pEnd) {
                const float4 q = P.pos[mine];
                if (devLive(q)) {
                    const float4 qv = P.vel[mine];
                    s.live = (twoPhase && devAir(q)) ? 2 : 1;
                    s.x = q.x; s.y = q.y; s.z = q.z;
                    s.base[0] = qv.x; s.base[1] = qv.y; s.base[2] = qv.z;
                    if (apic) {
                        const float4 a = P.cA[mine];
                        const float4 c = P.cB[mine];
                        s.c[0][0] = a.x; s.c[0][1] = a.y; s.c[0][2] = a.z;
                        s.c[1][0] = a.w; s.c[1][1] = c.x; s.c[1][2] = c.y;
                        s.c[2][0] = c.z; s.c[2][1] = c.w; s.c[2][2] = P.cC[mine];
                    }
                    p2gAxisWeights(q.x / dx, i, s.wC[0], s.wF[0], s.offF[0]);
                    p2gAxisWeights(q.y / dx, j, s.wC[1], s.wF[1], s.offF[1]);
                    p2gAxisWeights(q.z / dx, k, s.wC[2], s.wF[2], s.offF[2]);
                }
            }
            sP[warp][lane] = s;
        }
        __syncwarp();
        const int n = min(kP2GChunk, pEnd - chunk);
        for (int p = 0; p < n; ++p) {
            const P2GStaged& s = sP[warp][p];
            if (s.live == 0 || !active) continue;
            if (s.live == 2) {
                p2gAccumulateDev(s, comp, t0, t1, px0, py0, pz0, dx, apic, aV0, aV1, aV2, aV3, aW0, aW1, aW2, aW3);
            } else {
                p2gAccumulateDev(s, comp, t0, t1, px0, py0, pz0, dx, apic, lV0, lV1, lV2, lV3, lW0, lW1, lW2, lW3);
            }
        }
    }

    // Park the lane's node sums (zeros for an empty cell: the flush reads
    // every warp's slots).
    if (active) {
        float* mine = &sSum[warp][0][lane][0][0];
        mine[0] = lV0; mine[1] = lW0; mine[2] = lV1; mine[3] = lW1;
        mine[4] = lV2; mine[5] = lW2; mine[6] = lV3; mine[7] = lW3;
        if (twoPhase) {
            float* mineA = &sSum[warp][1][lane][0][0];
            mineA[0] = aV0; mineA[1] = aW0; mineA[2] = aV1; mineA[3] = aW1;
            mineA[4] = aV2; mineA[5] = aW2; mineA[6] = aV3; mineA[7] = aW3;
        }
    }
    __syncthreads();

    // Flush: each (tile node, phase) sums the contributions of the up to
    // eight cells whose node boxes hold it (cell (ci, cj, ck) reaches the
    // node through its lane (comp, t0, t1) and face node a), then one atomic
    // pair per node inside the lattice with weight.  The cut-face weight
    // scales the sums once here (a constant factor of every term).
    const int phases = twoPhase ? 2 : 1;
    for (int t = (int)threadIdx.x; t < phases * 3 * kP2GTileSlots; t += (int)blockDim.x) {
        const int ph = t / (3 * kP2GTileSlots);
        const int rem = t - ph * (3 * kP2GTileSlots);
        const int fc = rem / kP2GTileSlots;
        const int slot = rem - fc * kP2GTileSlots;
        int lx, ly, lz;
        if (fc == 0) { lx = slot % 5; ly = (slot / 5) % 4; lz = slot / 20; }
        else if (fc == 1) { lx = slot % 4; ly = (slot / 4) % 5; lz = slot / 20; }
        else { lx = slot % 4; ly = (slot / 4) % 4; lz = slot / 16; }
        float sum = 0.0f, wgt = 0.0f;
#pragma unroll
        for (int cw = 0; cw < kP2GWarpsPerBlock; ++cw) {
            const int wi = cw & 1, wj = (cw >> 1) & 1, wk = cw >> 2;
            const int a = (fc == 0) ? lx - wi : (fc == 1) ? ly - wj : lz - wk;
            const int s0 = (fc == 0) ? ly - wj : lx - wi;
            const int s1 = (fc == 2) ? ly - wj : lz - wk;
            if (a < 0 || a > 3 || s0 < 0 || s0 > 2 || s1 < 0 || s1 > 2) continue;
            const float* src = &sSum[cw][ph][fc * 9 + s1 * 3 + s0][a][0];
            sum += src[0];
            wgt += src[1];
        }
        if (wgt <= 0.0f) continue;
        const int gx = 2 * ti - 1 + lx, gy = 2 * tj - 1 + ly, gz = 2 * tk - 1 + lz;
        const DLattice FL = (fc == 0) ? latticeU(nx, ny, nz) : (fc == 1) ? latticeV(nx, ny, nz) : latticeW(nx, ny, nz);
        if (gx < 0 || gy < 0 || gz < 0 || gx >= FL.sx || gy >= FL.sy || gz >= FL.sz) continue;
        const int id = FL.index(gx, gy, gz);
        const float* faceW = (fc == 0) ? fu : (fc == 1) ? fv : fw;
        const float open = faceWeightAt(faceW, id);
        if (open <= 0.0f) continue;
        float* dstVal = (ph == 0) ? ((fc == 0) ? u : (fc == 1) ? v : w) : ((fc == 0) ? uA : (fc == 1) ? vA : wA);
        float* dstWgt = (ph == 0) ? ((fc == 0) ? uWeight : (fc == 1) ? vWeight : wWeight)
                                  : ((fc == 0) ? uWeightA : (fc == 1) ? vWeightA : wWeightA);
        atomicAdd(dstVal + id, open * sum);
        atomicAdd(dstWgt + id, open * wgt);
    }
}

// Blocks of the P2G pass: one per 2x2x2 tile of cells.
inline unsigned int p2gBlocksFor(int nx, int ny, int nz) {
    return (unsigned int)(((nx + 1) / 2) * ((ny + 1) / 2) * ((nz + 1) / 2));
}

__global__ void normalizeKernel(float* values, const float* weights, int count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const float wgt = weights[idx];
    values[idx] = (wgt > 1e-6f) ? (values[idx] / wgt) : 0.0f;
}

__device__ inline void gatherComponentDev(const MACWater3D::Particle& p, const DLattice& L,
                                          const float* field, const float* delta, const float* fw,
                                          float dx, bool apic, bool wantDelta, float invD,
                                          float& outPic, float& outDelta,
                                          float& c0, float& c1, float& c2) {
    int bx, by, bz;
    float wx[3], wy[3], wz[3];
    quadraticBSpline1DDev(p.x / dx - L.ox, bx, wx);
    quadraticBSpline1DDev(p.y / dx - L.oy, by, wy);
    quadraticBSpline1DDev(p.z / dx - L.oz, bz, wz);
    float pic = 0.0f, del = 0.0f, sx = 0.0f, sy = 0.0f, sz = 0.0f;
    for (int c = 0; c < 3; ++c) {
        const int kk = clampi3D(bz + c, 0, L.sz - 1);
        const float pz = ((float)kk + L.oz) * dx;
        for (int b = 0; b < 3; ++b) {
            const int jj = clampi3D(by + b, 0, L.sy - 1);
            const float py = ((float)jj + L.oy) * dx;
            const float wyz = wy[b] * wz[c];
            for (int a = 0; a < 3; ++a) {
                const int ii = clampi3D(bx + a, 0, L.sx - 1);
                const float px = ((float)ii + L.ox) * dx;
                const int id = L.index(ii, jj, kk);
                const float open = faceWeightAt(fw, id);
                const float wgt = wx[a] * wyz;
                const float val = field[id] * open;
                pic += wgt * val;
                if (wantDelta) del += wgt * delta[id] * open;
                if (apic) {
                    sx += wgt * val * (px - p.x);
                    sy += wgt * val * (py - p.y);
                    sz += wgt * val * (pz - p.z);
                }
            }
        }
    }
    outPic = pic;
    outDelta = del;
    c0 = invD * sx;
    c1 = invD * sy;
    c2 = invD * sz;
}

// Grid -> particle transfer fused with RK2 advection, the box bounds and the
// solid check: one read and one write per particle instead of four passes.
// Also sums the squared speeds of the live particles (RMS speed statistic),
// applies the dissipation (keepProb < 1: a liquid particle survives with
// that probability, decided here so a dropped particle never enters the
// bins) and does the counting pass of the following re-sort: cell id and
// rank in the cell's run of its phase for every live particle, -1 for dead
// ones; countL / countA must be zero on entry.
__global__ void gridToParticlesAdvectKernel(DevParticles P, int count,
                                            const float* u, const float* v, const float* w,
                                            const float* uDelta, const float* vDelta, const float* wDelta,
                                            const float* fu, const float* fv, const float* fw,
                                            const float* uA, const float* vA, const float* wA,
                                            const float* uDeltaA, const float* vDeltaA, const float* wDeltaA,
                                            double* airSpeedSqOut, bool twoPhase, const float* solidPhi, bool solidPath,
                                            const uint8_t* solid, int* deadCounter, int* leftCounter,
                                            int nx, int ny, int nz, float dx, float dt, int bt, bool openTop,
                                            float flipBlend, bool apic, double* speedSqOut,
                                            float keepProb, unsigned int dissipationSeed, int* dissipatedCounter,
                                            int* countL, int* countA, int* particleCell, int* particleRank,
                                            double* ySumOut, double* airYSumOut, float* maxYOut) {
    // Two-phase (twoPhase, air pointers set): an air particle reads the air
    // field and only liquid particles count towards the outflow and the
    // liquid RMS speed.  Single phase passes null air fields.
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float speedSq = 0.0f;
    float airSpeedSq = 0.0f;
    float ySum = 0.0f;       // heights of the live particles (energy statistics)
    float airYSum = 0.0f;
    float yMax = 0.0f;       // highest live liquid particle
    int cell = -1;
    bool air = false;
    float4 pos = make_float4(0.0f, 0.0f, 0.0f, -1.0f);
    if (idx < count) pos = P.pos[idx];
    if (devLive(pos)) {
        air = twoPhase && devAir(pos);
        const float4 vel = P.vel[idx];
        MACWater3D::Particle p;
        p.x = pos.x; p.y = pos.y; p.z = pos.z;
        p.u = vel.x; p.v = vel.y; p.w = vel.z;
        p.age = vel.w;
        p.phase = air ? MACWater3D::kPhaseAir : MACWater3D::kPhaseLiquid;
        const float* gu = air ? uA : u;
        const float* gv = air ? vA : v;
        const float* gw = air ? wA : w;
        const float* gdU = air ? uDeltaA : uDelta;
        const float* gdV = air ? vDeltaA : vDelta;
        const float* gdW = air ? wDeltaA : wDelta;
        const float blend = apic ? 0.0f : clamp013D(flipBlend);
        const bool wantDelta = (!apic && blend > 0.0f);
        const float invD = (dx > 0.0f) ? (4.0f / (dx * dx)) : 0.0f;

        float picU, picV, picW, dU, dV, dW;
        float c00, c01, c02, c10, c11, c12, c20, c21, c22;
        gatherComponentDev(p, latticeU(nx, ny, nz), gu, gdU, fu, dx, apic, wantDelta, invD, picU, dU, c00, c01, c02);
        gatherComponentDev(p, latticeV(nx, ny, nz), gv, gdV, fv, dx, apic, wantDelta, invD, picV, dV, c10, c11, c12);
        gatherComponentDev(p, latticeW(nx, ny, nz), gw, gdW, fw, dx, apic, wantDelta, invD, picW, dW, c20, c21, c22);

        if (wantDelta) {
            const float picWeight = 1.0f - blend;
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

        // RK2 midpoint advection through the grid field; keeps the particle velocity.
        const float domainX = nx * dx;
        const float domainY = ny * dx;
        const float domainZ = nz * dx;
        float u1, v1, w1;
        velAtDev(p.x, p.y, p.z, gu, gv, gw, fu, fv, fw, nx, ny, nz, dx, u1, v1, w1);
        const float midX = clampf3D(p.x + 0.5f * dt * u1, 0.0f, domainX);
        const float midY = clampf3D(p.y + 0.5f * dt * v1, 0.0f, domainY);
        const float midZ = clampf3D(p.z + 0.5f * dt * w1, 0.0f, domainZ);
        float u2, v2, w2;
        velAtDev(midX, midY, midZ, gu, gv, gw, fu, fv, fw, nx, ny, nz, dx, u2, v2, w2);
        const float x0 = p.x, y0 = p.y, z0 = p.z;
        p.x += dt * u2;
        p.y += dt * v2;
        p.z += dt * w2;

        if (fu != nullptr) {
            // Cut-cell geometry: damp particles that sit in nearly closed cells.
            int i, j, k;
            cellOf(p.x, p.y, p.z, dx, nx, ny, nz, i, j, k);
            float minOpen = 1.0f;
            minOpen = fminf(minOpen, fu[idxU3D(i, j, k, nx, ny)]);
            minOpen = fminf(minOpen, fu[idxU3D(i + 1, j, k, nx, ny)]);
            minOpen = fminf(minOpen, fv[idxV3D(i, j, k, nx, ny)]);
            minOpen = fminf(minOpen, fv[idxV3D(i, j + 1, k, nx, ny)]);
            minOpen = fminf(minOpen, fw[idxW3D(i, j, k, nx, ny)]);
            minOpen = fminf(minOpen, fw[idxW3D(i, j, k + 1, nx, ny)]);
            if (minOpen < 0.35f) {
                const float scale = clampf3D(minOpen / 0.35f, 0.0f, 1.0f);
                p.u *= scale; p.v *= scale; p.w *= scale;
            }
        }
        // SDF solids: out of the solid part of cut cells (free slip).
        if (solidPhi != nullptr) pushOutOfSolidDev(p, x0, y0, z0, solidPath, solidPhi, nx, ny, nz, dx);
        p.age += dt;

        bool dead = false;
        if (!enforceParticleBoundsDev(p, nx, ny, nz, dx, bt, openTop)) {
            dead = true;
            atomicAdd(deadCounter, 1);
            if (!air) atomicAdd(leftCounter, 1);
        } else if (!resolveSolidParticleDev(p, solid, nx, ny, nz, dx)) {
            dead = true;
            atomicAdd(deadCounter, 1);
        } else if (!air && keepProb < 1.0f) {
            unsigned int seed = dissipationSeed ^ (unsigned int)(idx * 9781U + 17U);
            if (rand01FromSeed(seed) > keepProb) {
                dead = true;
                atomicAdd(dissipatedCounter, 1);
            }
        }
        if (!dead) {
            const float s2 = p.u * p.u + p.v * p.v + p.w * p.w;
            if (air) { airSpeedSq = s2; airYSum = p.y; }
            else { speedSq = s2; ySum = p.y; yMax = p.y; }
            int ci, cj, ck;
            cellOf(p.x, p.y, p.z, dx, nx, ny, nz, ci, cj, ck);
            cell = idxCell3D(ci, cj, ck, nx, ny);
        }
        P.pos[idx] = make_float4(p.x, p.y, p.z, dead ? -1.0f : pos.w);
        P.vel[idx] = make_float4(p.u, p.v, p.w, p.age);
        P.cA[idx] = make_float4(p.c00, p.c01, p.c02, p.c10);
        P.cB[idx] = make_float4(p.c11, p.c12, p.c20, p.c21);
        P.cC[idx] = p.c22;
    }   // live particle
    if (idx < count) {
        particleCell[idx] = cell;
        if (cell >= 0) particleRank[idx] = atomicAdd((air ? countA : countL) + cell, 1);
    }

    // Warp reduction of the squared speeds, one atomic per warp (every lane
    // reaches this point: no early returns above).
    for (int o = 16; o > 0; o >>= 1) {
        speedSq += __shfl_down_sync(0xffffffffu, speedSq, o);
        airSpeedSq += __shfl_down_sync(0xffffffffu, airSpeedSq, o);
        ySum += __shfl_down_sync(0xffffffffu, ySum, o);
        airYSum += __shfl_down_sync(0xffffffffu, airYSum, o);
        yMax = fmaxf(yMax, __shfl_down_sync(0xffffffffu, yMax, o));
    }
    if ((threadIdx.x & 31) == 0) {
        if (speedSq > 0.0f) atomicAdd(speedSqOut, (double)speedSq);
        if (airSpeedSq > 0.0f && airSpeedSqOut != nullptr) atomicAdd(airSpeedSqOut, (double)airSpeedSq);
        // Heights are positive, so the float maximum is the maximum of the bit patterns.
        if (ySum > 0.0f) {
            atomicAdd(ySumOut, (double)ySum);
            atomicMax(reinterpret_cast<int*>(maxYOut), __float_as_int(yMax));
        }
        if (airYSum > 0.0f && airYSumOut != nullptr) atomicAdd(airYSumOut, (double)airYSum);
    }
}

// ---------------------------------------------------------------------------
// Body forces and implicit viscosity (restricted to liquid faces).
// ---------------------------------------------------------------------------
// `fracV` (two-phase with per-phase coefficients, else null): the liquid area
// fraction of the face; the liquid part of a face between two air cells
// falls too (MACWater3D::applyExternalForces).
__global__ void applyGravityKernel(float* v, const uint8_t* liquid, const uint8_t* solid,
                                   int nx, int ny, int nz, float dtGravity, bool openTop, const float* fracV) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int count = nx * (ny + 1) * nz;
    if (idx >= count) return;
    int i, j, k;
    decode3(idx, nx, ny + 1, i, j, k);
    if (j == 0) return;
    const bool lowerLiquid = liquid[idxCell3D(i, j - 1, k, nx, ny)] && !solid[idxCell3D(i, j - 1, k, nx, ny)];
    if (j == ny) {
        if (!openTop || !lowerLiquid) return;
        v[idx] += dtGravity;
        return;
    }
    const bool upperLiquid = liquid[idxCell3D(i, j, k, nx, ny)] && !solid[idxCell3D(i, j, k, nx, ny)];
    const bool liquidSliver = (fracV != nullptr) && fracV[idx] > 0.0f;
    if (!(lowerLiquid || upperLiquid || liquidSliver)) return;
    if (solid[idxCell3D(i, j - 1, k, nx, ny)] || solid[idxCell3D(i, j, k, nx, ny)]) return;
    v[idx] += dtGravity;
}

__device__ inline bool liquidCellDev(const uint8_t* liquid, const uint8_t* solid,
                                     int i, int j, int k, int nx, int ny, int nz) {
    if (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz) return false;
    const int id = idxCell3D(i, j, k, nx, ny);
    return liquid[id] != 0 && solid[id] == 0;
}

__global__ void viscosityActiveKernel(const uint8_t* liquid, const uint8_t* solid,
                                      uint8_t* activeU, uint8_t* activeV, uint8_t* activeW,
                                      int nx, int ny, int nz) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int uCount = (nx + 1) * ny * nz;
    const int vCount = nx * (ny + 1) * nz;
    const int wCount = nx * ny * (nz + 1);
    if (idx < uCount) {
        int i, j, k;
        decode3(idx, nx + 1, ny, i, j, k);
        activeU[idx] = (liquidCellDev(liquid, solid, i - 1, j, k, nx, ny, nz) ||
                        liquidCellDev(liquid, solid, i, j, k, nx, ny, nz)) ? 1 : 0;
    }
    if (idx < vCount) {
        int i, j, k;
        decode3(idx, nx, ny + 1, i, j, k);
        activeV[idx] = (liquidCellDev(liquid, solid, i, j - 1, k, nx, ny, nz) ||
                        liquidCellDev(liquid, solid, i, j, k, nx, ny, nz)) ? 1 : 0;
    }
    if (idx < wCount) {
        int i, j, k;
        decode3(idx, nx, ny, i, j, k);
        activeW[idx] = (liquidCellDev(liquid, solid, i, j, k - 1, nx, ny, nz) ||
                        liquidCellDev(liquid, solid, i, j, k, nx, ny, nz)) ? 1 : 0;
    }
}

// Weighted Jacobi sweep of (I - alpha L) x = b on one component.  Fixed faces
// (walls/solids) keep their value and act as Dirichlet 0 for neighbours;
// inactive (air) faces are excluded from the stencil (zero-stress surface).
// axis: 0 = u, 1 = v, 2 = w.
// wallOnFace (Params::viscosityWallOnFace): a fixed neighbour across a
// tangential direction is a face of the wall the liquid slides along; the
// wall itself lies on the cell face half a cell away, over the part of that
// face a solid cell covers.  Each covered half adds half a neighbour to the
// diagonal (the sample's mirror image), as rebuildDiffusionStencils does on
// the CPU.  Off: the value zero one whole cell away.
__global__ void diffuseJacobiKernel(const float* cur, const float* rhs, float* next,
                                    const uint8_t* solid, const uint8_t* active,
                                    int nx, int ny, int nz, float alpha, float omega,
                                    int axis, bool openTop, bool wallOnFace, const float* closedW) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int sx = (axis == 0) ? nx + 1 : nx;
    const int sy = (axis == 1) ? ny + 1 : ny;
    const int sz = (axis == 2) ? nz + 1 : nz;
    const int count = sx * sy * sz;
    if (idx >= count) return;
    int i, j, k;
    decode3(idx, sx, sy, i, j, k);

    bool fixed = false;
    if (axis == 0) {
        fixed = (i == 0 || i == nx) ||
                solid[idxCell3D(i - 1, j, k, nx, ny)] != 0 || solid[idxCell3D(i, j, k, nx, ny)] != 0;
    } else if (axis == 1) {
        if (j == 0) fixed = true;
        else if (j == ny) fixed = !openTop || solid[idxCell3D(i, ny - 1, k, nx, ny)] != 0;
        else fixed = solid[idxCell3D(i, j - 1, k, nx, ny)] != 0 || solid[idxCell3D(i, j, k, nx, ny)] != 0;
    } else {
        fixed = (k == 0 || k == nz) ||
                solid[idxCell3D(i, j, k - 1, nx, ny)] != 0 || solid[idxCell3D(i, j, k, nx, ny)] != 0;
    }
    // SDF solids (closedW non-null): a face they close is a wall too
    if (closedW != nullptr && closedW[idx] <= 0.0f) fixed = true;
    if (fixed) { next[idx] = 0.0f; return; }
    if (!active[idx]) { next[idx] = cur[idx]; return; }

    auto nbrFixed = [&](int ni, int nj, int nk) -> bool {
        if (closedW != nullptr && closedW[ni + sx * (nj + sy * nk)] <= 0.0f) return true;
        if (axis == 0) {
            if (ni == 0 || ni == nx) return true;
            return solid[idxCell3D(ni - 1, nj, nk, nx, ny)] != 0 || solid[idxCell3D(ni, nj, nk, nx, ny)] != 0;
        } else if (axis == 1) {
            if (nj == 0) return true;
            if (nj == ny) return !openTop || solid[idxCell3D(ni, ny - 1, nk, nx, ny)] != 0;
            return solid[idxCell3D(ni, nj - 1, nk, nx, ny)] != 0 || solid[idxCell3D(ni, nj, nk, nx, ny)] != 0;
        }
        if (nk == 0 || nk == nz) return true;
        return solid[idxCell3D(ni, nj, nk - 1, nx, ny)] != 0 || solid[idxCell3D(ni, nj, nk, nx, ny)] != 0;
    };

    // Solid cells among the two a face of this component lies between.
    auto nbrSolidCells = [&](int ni, int nj, int nk) -> int {
        const int li = ni - (axis == 0 ? 1 : 0);
        const int lj = nj - (axis == 1 ? 1 : 0);
        const int lk = nk - (axis == 2 ? 1 : 0);
        int count = 0;
        if (ni < nx && nj < ny && nk < nz && solid[idxCell3D(ni, nj, nk, nx, ny)] != 0) ++count;
        if (li >= 0 && lj >= 0 && lk >= 0 && solid[idxCell3D(li, lj, lk, nx, ny)] != 0) ++count;
        return count;
    };

    float sum = 0.0f;
    float n = 0.0f;
    const int offs[6][3] = {{-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}};
    for (int t = 0; t < 6; ++t) {
        const int ni = i + offs[t][0];
        const int nj = j + offs[t][1];
        const int nk = k + offs[t][2];
        if (ni < 0 || nj < 0 || nk < 0 || ni >= sx || nj >= sy || nk >= sz) continue;
        const int nid = ni + sx * (nj + sy * nk);
        if (nbrFixed(ni, nj, nk)) {                      // Dirichlet 0 (no-slip)
            n += 1.0f;
            if (wallOnFace && (t >> 1) != axis) n += 0.5f * (float)nbrSolidCells(ni, nj, nk);
            continue;
        }
        if (!active[nid]) continue;                      // free surface (Neumann)
        sum += cur[nid];
        n += 1.0f;
    }
    const float xNew = (rhs[idx] + alpha * sum) / (1.0f + alpha * n);
    next[idx] = (1.0f - omega) * cur[idx] + omega * xNew;
}

// ---------------------------------------------------------------------------
// Velocity extrapolation into air (layer by layer).
// ---------------------------------------------------------------------------
// Valid faces are those the projection defined (adjacent to a liquid cell);
// held faces are zeroed and never filled; everything else is extrapolated.
// One launch covers the three face lattices (concatenated u, v, w).
__global__ void seedValidFusedKernel(float* u, float* v, float* w,
                                     uint8_t* validU, uint8_t* validV, uint8_t* validW,
                                     const uint8_t* held, const uint8_t* liquid, const uint8_t* solid,
                                     int nx, int ny, int nz, const float* sdfU, const float* sdfV, const float* sdfW) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = (nx + 1) * ny * nz + nx * (ny + 1) * nz + nx * ny * (nz + 1);
    if (idx >= total) return;
    int axis, local, i, j, k;
    faceOfConcat(idx, nx, ny, nz, axis, local, i, j, k);
    float* field = (axis == 0) ? u : (axis == 1) ? v : w;
    uint8_t* valid = (axis == 0) ? validU : (axis == 1) ? validV : validW;
    if (held[idx]) {
        field[local] = 0.0f;
        valid[local] = 0;
        return;
    }
    bool adjacent;
    if (axis == 0) adjacent = liquidCellDev(liquid, solid, i - 1, j, k, nx, ny, nz) || liquidCellDev(liquid, solid, i, j, k, nx, ny, nz);
    else if (axis == 1) adjacent = liquidCellDev(liquid, solid, i, j - 1, k, nx, ny, nz) || liquidCellDev(liquid, solid, i, j, k, nx, ny, nz);
    else adjacent = liquidCellDev(liquid, solid, i, j, k - 1, nx, ny, nz) || liquidCellDev(liquid, solid, i, j, k, nx, ny, nz);
    // SDF solids: faces they close are filled by the extrapolation
    const float* sw = (axis == 0) ? sdfU : (axis == 1) ? sdfV : sdfW;
    if (sw != nullptr && sw[local] <= 0.0f) adjacent = false;
    valid[local] = adjacent ? 1 : 0;
}

// One layer of extrapolation on all three lattices: an invalid, non-held
// face takes the mean of its valid face neighbours.
__global__ void extrapolateFusedKernel(const float* u, const float* v, const float* w,
                                       float* nu, float* nv, float* nw,
                                       const uint8_t* validU, const uint8_t* validV, const uint8_t* validW,
                                       uint8_t* nValidU, uint8_t* nValidV, uint8_t* nValidW,
                                       const uint8_t* held, int nx, int ny, int nz) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = (nx + 1) * ny * nz + nx * (ny + 1) * nz + nx * ny * (nz + 1);
    if (idx >= total) return;
    int axis, local, i, j, k;
    faceOfConcat(idx, nx, ny, nz, axis, local, i, j, k);
    const float* cur = (axis == 0) ? u : (axis == 1) ? v : w;
    float* next = (axis == 0) ? nu : (axis == 1) ? nv : nw;
    const uint8_t* valid = (axis == 0) ? validU : (axis == 1) ? validV : validW;
    uint8_t* nextValid = (axis == 0) ? nValidU : (axis == 1) ? nValidV : nValidW;
    if (valid[local]) {
        next[local] = cur[local];
        nextValid[local] = 1;
        return;
    }
    if (held[idx]) {
        next[local] = 0.0f;
        nextValid[local] = 0;
        return;
    }
    const int sx = (axis == 0) ? nx + 1 : nx;
    const int sy = (axis == 1) ? ny + 1 : ny;
    const int sz = (axis == 2) ? nz + 1 : nz;
    float sum = 0.0f;
    int n = 0;
    const int offs[6][3] = {{-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}};
    for (int t = 0; t < 6; ++t) {
        const int ni = i + offs[t][0];
        const int nj = j + offs[t][1];
        const int nk = k + offs[t][2];
        if (ni < 0 || nj < 0 || nk < 0 || ni >= sx || nj >= sy || nk >= sz) continue;
        const int nid = ni + sx * (nj + sy * nk);
        if (valid[nid]) { sum += cur[nid]; ++n; }
    }
    if (n > 0) {
        next[local] = sum / (float)n;
        nextValid[local] = 1;
    } else {
        next[local] = cur[local];
        nextValid[local] = 0;
    }
}

// FLIP delta on all three lattices: delta = projected - baseline.
__global__ void subtract3Kernel(const float* u, const float* v, const float* w,
                                const float* pu, const float* pv, const float* pw,
                                float* du, float* dv, float* dw, int uCount, int vCount, int wCount) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= uCount + vCount + wCount) return;
    if (idx < uCount) du[idx] = u[idx] - pu[idx];
    else if (idx < uCount + vCount) { const int l = idx - uCount; dv[l] = v[l] - pv[l]; }
    else { const int l = idx - uCount - vCount; dw[l] = w[l] - pw[l]; }
}

}  // namespace

namespace {

// ---------------------------------------------------------------------------
// Pressure projection: MGPCG on the device.
//
// Cell types per level: 0 air (Dirichlet p = 0), 1 fluid, 2 solid (Neumann).
// Operator on a fluid cell c with face weights w_f:
//   (A p)_c = invDx2 * ( sum_{f, nbr not solid} w_f * p_c - sum_{f, nbr fluid} w_f * p_n )
// The top boundary (j + 1 == ny) is Dirichlet when the top is open.
// ---------------------------------------------------------------------------
constexpr uint8_t kTypeAir = 0;
constexpr uint8_t kTypeFluid = 1;
constexpr uint8_t kTypeSolid = 2;

__global__ void buildCellTypeAndRhsKernel(const float* u, const float* v, const float* w,
                                          const uint8_t* solid, const uint8_t* liquid,
                                          const float* fu, const float* fv, const float* fw,
                                          uint8_t* type, float* rhs, float* pressure,
                                          int nx, int ny, int nz, float invDx, float invDt) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int cellCount = nx * ny * nz;
    if (idx >= cellCount) return;
    int i, j, k;
    decode3(idx, nx, ny, i, j, k);

    if (solid[idx]) {
        type[idx] = kTypeSolid;
        rhs[idx] = 0.0f;
        pressure[idx] = 0.0f;
        return;
    }
    if (!liquid[idx]) {
        type[idx] = kTypeAir;
        rhs[idx] = 0.0f;
        pressure[idx] = 0.0f;
        return;
    }
    type[idx] = kTypeFluid;

    const int uL = idxU3D(i, j, k, nx, ny);
    const int uR = idxU3D(i + 1, j, k, nx, ny);
    const int vB = idxV3D(i, j, k, nx, ny);
    const int vT = idxV3D(i, j + 1, k, nx, ny);
    const int wB = idxW3D(i, j, k, nx, ny);
    const int wF = idxW3D(i, j, k + 1, nx, ny);

    float fl = u[uL] * faceWeightAt(fu, uL);
    float fr = u[uR] * faceWeightAt(fu, uR);
    float fb = v[vB] * faceWeightAt(fv, vB);
    float ft = v[vT] * faceWeightAt(fv, vT);
    float fk = w[wB] * faceWeightAt(fw, wB);
    float ff = w[wF] * faceWeightAt(fw, wF);
    if (i - 1 >= 0 && solid[idxCell3D(i - 1, j, k, nx, ny)]) fl = 0.0f;
    if (i + 1 < nx && solid[idxCell3D(i + 1, j, k, nx, ny)]) fr = 0.0f;
    if (j - 1 >= 0 && solid[idxCell3D(i, j - 1, k, nx, ny)]) fb = 0.0f;
    if (j + 1 < ny && solid[idxCell3D(i, j + 1, k, nx, ny)]) ft = 0.0f;
    if (k - 1 >= 0 && solid[idxCell3D(i, j, k - 1, nx, ny)]) fk = 0.0f;
    if (k + 1 < nz && solid[idxCell3D(i, j, k + 1, nx, ny)]) ff = 0.0f;

    const float div = (fr - fl + ft - fb + ff - fk) * invDx;
    rhs[idx] = -div * invDt;
    const float warm = pressure[idx];
    pressure[idx] = ::isfinite(warm) ? warm : 0.0f;
}

// Weighted divergence of the current field on fluid cells minus the target
// divergence of the density projection (diagnostics; target may be null).
__global__ void fluidDivergenceKernel(const float* u, const float* v, const float* w,
                                      const uint8_t* type,
                                      const float* fu, const float* fv, const float* fw,
                                      const float* target,
                                      float* out, int nx, int ny, int nz, float invDx) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int cellCount = nx * ny * nz;
    if (idx >= cellCount) return;
    if (type[idx] != kTypeFluid) { out[idx] = 0.0f; return; }
    int i, j, k;
    decode3(idx, nx, ny, i, j, k);
    const int uL = idxU3D(i, j, k, nx, ny);
    const int uR = idxU3D(i + 1, j, k, nx, ny);
    const int vB = idxV3D(i, j, k, nx, ny);
    const int vT = idxV3D(i, j + 1, k, nx, ny);
    const int wB = idxW3D(i, j, k, nx, ny);
    const int wF = idxW3D(i, j, k + 1, nx, ny);
    float fl = u[uL] * faceWeightAt(fu, uL);
    float fr = u[uR] * faceWeightAt(fu, uR);
    float fb = v[vB] * faceWeightAt(fv, vB);
    float ft = v[vT] * faceWeightAt(fv, vT);
    float fk = w[wB] * faceWeightAt(fw, wB);
    float ff = w[wF] * faceWeightAt(fw, wF);
    if (i - 1 >= 0 && type[idxCell3D(i - 1, j, k, nx, ny)] == kTypeSolid) fl = 0.0f;
    if (i + 1 < nx && type[idxCell3D(i + 1, j, k, nx, ny)] == kTypeSolid) fr = 0.0f;
    if (j - 1 >= 0 && type[idxCell3D(i, j - 1, k, nx, ny)] == kTypeSolid) fb = 0.0f;
    if (j + 1 < ny && type[idxCell3D(i, j + 1, k, nx, ny)] == kTypeSolid) ft = 0.0f;
    if (k - 1 >= 0 && type[idxCell3D(i, j, k - 1, nx, ny)] == kTypeSolid) fk = 0.0f;
    if (k + 1 < nz && type[idxCell3D(i, j, k + 1, nx, ny)] == kTypeSolid) ff = 0.0f;
    const float tgt = (target != nullptr) ? target[idx] : 0.0f;
    out[idx] = (fr - fl + ft - fb + ff - fk) * invDx - tgt;
}

// ---------------------------------------------------------------------------
// Density projection (mirrors MACWater3D::buildDensityTarget): the particle
// number density per cell with the liquid indicator as a second channel,
// blurred over liquid cells only, then turned into a target divergence that
// is added to the pressure RHS.
// ---------------------------------------------------------------------------
// Surface cells (liquid with an air neighbour) are left out like air: they
// are partially filled by nature and must not read as a deficit below them.
__global__ void densityFromCountsKernel(const int* counts, const uint8_t* liquid, const uint8_t* solid,
                                        float2* out, int nx, int ny, int nz, float invPpc, const float* cellOpen) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int cellCount = nx * ny * nz;
    if (idx >= cellCount) return;
    bool liq = liquid[idx] != 0 && solid[idx] == 0;
    if (liq) {
        int i, j, k;
        decode3(idx, nx, ny, i, j, k);
        auto air = [&](int ci, int cj, int ck) -> bool {
            if (ci < 0 || cj < 0 || ck < 0 || ci >= nx || cj >= ny || ck >= nz) return false;
            const int id = idxCell3D(ci, cj, ck, nx, ny);
            return solid[id] == 0 && liquid[id] == 0;
        };
        if (air(i - 1, j, k) || air(i + 1, j, k) || air(i, j - 1, k) || air(i, j + 1, k) || air(i, j, k - 1) || air(i, j, k + 1)) {
            liq = false;
        }
    }
    // a cut cell (SDF solid) holds its open volume's share only
    out[idx] = liq ? make_float2((float)counts[idx] * invPpc, cellOpen != nullptr ? cellOpen[idx] : 1.0f) : make_float2(0.0f, 0.0f);
}

// Separable {1,2,3,2,1} blur of both channels, skipping solids (same filter as
// blurAxisKernel / water3d_internal::blurTriangular5Axis).
__global__ void blurDensityAxisKernel(const float2* src, float2* dst, const uint8_t* solid,
                                      int nx, int ny, int nz, int axis) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int cellCount = nx * ny * nz;
    if (idx >= cellCount) return;
    if (solid[idx]) { dst[idx] = make_float2(0.0f, 0.0f); return; }
    int i, j, k;
    decode3(idx, nx, ny, i, j, k);
    float accX = 0.0f, accY = 0.0f, wsum = 0.0f;
    for (int off = -2; off <= 2; ++off) {
        int ii = i, jj = j, kk = k;
        if (axis == 0) ii += off; else if (axis == 1) jj += off; else kk += off;
        if (ii < 0 || ii >= nx || jj < 0 || jj >= ny || kk < 0 || kk >= nz) continue;
        const int nid = idxCell3D(ii, jj, kk, nx, ny);
        if (solid[nid]) continue;
        const float wgt = (float)(3 - abs(off));
        const float2 s = src[nid];
        accX += wgt * s.x;
        accY += wgt * s.y;
        wsum += wgt;
    }
    dst[idx] = (wsum > 0.0f) ? make_float2(accX / wsum, accY / wsum) : src[idx];
}

// One axis of the density blur for a single field (the taps of
// blurDensityAxisKernel): the open volume of the non-solid cells.
__global__ void blurSkipSolidAxisKernel(const float* src, float* dst, const uint8_t* solid,
                                        int nx, int ny, int nz, int axis) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int cellCount = nx * ny * nz;
    if (idx >= cellCount) return;
    if (solid[idx]) { dst[idx] = 0.0f; return; }
    int i, j, k;
    decode3(idx, nx, ny, i, j, k);
    float acc = 0.0f, wsum = 0.0f;
    for (int off = -2; off <= 2; ++off) {
        int ii = i, jj = j, kk = k;
        if (axis == 0) ii += off; else if (axis == 1) jj += off; else kk += off;
        if (ii < 0 || ii >= nx || jj < 0 || jj >= ny || kk < 0 || kk >= nz) continue;
        const int nid = idxCell3D(ii, jj, kk, nx, ny);
        if (solid[nid]) continue;
        const float wgt = (float)(3 - abs(off));
        acc += wgt * src[nid];
        wsum += wgt;
    }
    dst[idx] = (wsum > 0.0f) ? (acc / wsum) : src[idx];
}

// The liquid's share of the open space in the blur's support
// (water3d_internal::densityTargetDivergence, fullFraction); openAll null
// without SDF solids.
__device__ inline float densityFullFractionDev(float liquidFraction, const float* openAll, int idx) {
    if (openAll == nullptr) return liquidFraction;
    const float all = openAll[idx];
    return (all > 1.0e-6f) ? fminf(1.0f, liquidFraction / all) : 0.0f;
}

// Device mirror of water3d_internal::densityTargetDivergence.
__device__ inline float densityTargetDivergenceDev(float blurredDensity, float liquidFraction, float fullFraction, bool surface,
                                                   float deadBand, float maxErr, float invTau, float meanErr,
                                                   float& rawErr) {
    rawErr = 0.0f;
    if (liquidFraction <= 1.0e-6f) return 0.0f;
    float err = blurredDensity / liquidFraction - 1.0f;
    const bool interior = !surface && fullFraction > 0.999f;
    if (!interior && err < 0.0f) err = 0.0f;
    rawErr = err;
    const float band = interior ? deadBand : fmaxf(deadBand, 0.3f);
    if (err > band) err -= band;
    else if (err < -band) err += band;
    else err = 0.0f;
    if (interior) err += clampf3D(meanErr, -deadBand, deadBand);
    err = clampf3D(err, -maxErr, maxErr);
    return err * (interior ? invTau : 0.25f * invTau);
}

// Mean relative density error over interior fluid cells (sum and count).
__global__ void densityMeanKernel(const float2* dens, const uint8_t* type, int nx, int ny, int nz,
                                  bool openTop, double* sumOut, int* countOut, const float* openAll) {
    __shared__ double sSum[kThreads];
    __shared__ int sCnt[kThreads];
    const int tid = threadIdx.x;
    const int cellCount = nx * ny * nz;
    double local = 0.0;
    int cnt = 0;
    for (int idx = blockIdx.x * blockDim.x + tid; idx < cellCount; idx += gridDim.x * blockDim.x) {
        if (type[idx] != kTypeFluid) continue;
        const float2 d = dens[idx];
        if (densityFullFractionDev(d.y, openAll, idx) <= 0.999f) continue;
        int i, j, k;
        decode3(idx, nx, ny, i, j, k);
        if (openTop && j == ny - 1) continue;
        local += (double)(d.x / d.y - 1.0f);
        ++cnt;
    }
    sSum[tid] = local;
    sCnt[tid] = cnt;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) { sSum[tid] += sSum[tid + s]; sCnt[tid] += sCnt[tid + s]; }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(sumOut, sSum[0]);
        atomicAdd(countOut, sCnt[0]);
    }
}

// Emitter divergence sources (MACWater3D::emitterBoundary): the flux the
// inflow faces bring into the cells in front of them (unique cells), added
// to the target divergence and, when given, to the pressure RHS of fluid
// cells; `type` null: every non-solid cell (two-phase).
__global__ void emitterSourceKernel(const int* cell, const float* value, int count, const uint8_t* solid,
                                    const uint8_t* type, float* target, float* rhs, float invDt) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const int c = cell[idx];
    if (solid[c]) return;
    if (type != nullptr && type[c] != kTypeFluid) return;
    target[c] += value[idx];
    if (rhs != nullptr) rhs[c] += value[idx] * invDt;
}

// Writes the target divergence of fluid cells and adds it to the pressure RHS
// (rhs is in divergence/dt units).  maxErrBits accumulates the largest
// relative density excess as float bits (atomicMax on non-negative floats).
// The mean interior error comes from densityMeanKernel's sum and count on the
// device, so no readback sits between the two kernels.
__global__ void densityTargetKernel(const float2* dens, const uint8_t* type, float* rhs, float* target,
                                    int nx, int ny, int nz, float invTau, float invDt,
                                    float deadBand, float maxErr, const double* meanSum, const int* meanCount,
                                    bool openTop, float* maxErrOut, const float* cellOpen, const float* openAll) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int cellCount = nx * ny * nz;
    if (idx >= cellCount) return;
    if (type[idx] != kTypeFluid) { target[idx] = 0.0f; return; }
    const int cnt = *meanCount;
    const double s = *meanSum;
    const float meanErr = (cnt > 0 && ::isfinite(s)) ? (float)(s / (double)cnt) : 0.0f;
    int i, j, k;
    decode3(idx, nx, ny, i, j, k);
    const bool surface = openTop && (j == ny - 1);   // the open top is air the blur cannot see
    float rawErr = 0.0f;
    const float2 d = dens[idx];
    // times the cell's open volume: the divergence is per whole cell (MACWater3D::buildDensityTarget)
    const float D = (cellOpen != nullptr ? cellOpen[idx] : 1.0f) *
                    densityTargetDivergenceDev(d.x, d.y, densityFullFractionDev(d.y, openAll, idx), surface, deadBand, maxErr, invTau, meanErr, rawErr);
    target[idx] = D;
    rhs[idx] += D * invDt;
    if (rawErr > 0.0f) atomicMax(reinterpret_cast<int*>(maxErrOut), __float_as_int(rawErr));
}

// Per-solve setup in one pass: the number of fluid cells, the number of
// fluid cells next to a Dirichlet reference (air or the open top) and the
// largest |div| before the projection.  One readback instead of three.
__global__ void pressureSetupKernel(const uint8_t* type, const float* u, const float* v, const float* w,
                                    const float* fu, const float* fv, const float* fw,
                                    int nx, int ny, int nz, float invDx, bool openTop,
                                    int* fluidCount, int* dirichletCount, float* preDivOut) {
    __shared__ int sFluid;
    __shared__ int sDir;
    __shared__ int sDivBits;
    if (threadIdx.x == 0) { sFluid = 0; sDir = 0; sDivBits = 0; }
    __syncthreads();
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int cellCount = nx * ny * nz;
    int isFluid = 0, isDir = 0;
    float divAbs = 0.0f;
    if (idx < cellCount && type[idx] == kTypeFluid) {
        isFluid = 1;
        int i, j, k;
        decode3(idx, nx, ny, i, j, k);
        const int uL = idxU3D(i, j, k, nx, ny), uR = idxU3D(i + 1, j, k, nx, ny);
        const int vB = idxV3D(i, j, k, nx, ny), vT = idxV3D(i, j + 1, k, nx, ny);
        const int wB = idxW3D(i, j, k, nx, ny), wF = idxW3D(i, j, k + 1, nx, ny);
        float fl = u[uL] * faceWeightAt(fu, uL), fr = u[uR] * faceWeightAt(fu, uR);
        float fb = v[vB] * faceWeightAt(fv, vB), ft = v[vT] * faceWeightAt(fv, vT);
        float fk = w[wB] * faceWeightAt(fw, wB), ff = w[wF] * faceWeightAt(fw, wF);
        bool ref = false;
        if (i > 0) { const uint8_t t = type[idxCell3D(i - 1, j, k, nx, ny)]; if (t == kTypeSolid) fl = 0.0f; else if (t == kTypeAir) ref = true; }
        if (i + 1 < nx) { const uint8_t t = type[idxCell3D(i + 1, j, k, nx, ny)]; if (t == kTypeSolid) fr = 0.0f; else if (t == kTypeAir) ref = true; }
        if (j > 0) { const uint8_t t = type[idxCell3D(i, j - 1, k, nx, ny)]; if (t == kTypeSolid) fb = 0.0f; else if (t == kTypeAir) ref = true; }
        if (j + 1 < ny) { const uint8_t t = type[idxCell3D(i, j + 1, k, nx, ny)]; if (t == kTypeSolid) ft = 0.0f; else if (t == kTypeAir) ref = true; }
        else if (openTop) ref = true;
        if (k > 0) { const uint8_t t = type[idxCell3D(i, j, k - 1, nx, ny)]; if (t == kTypeSolid) fk = 0.0f; else if (t == kTypeAir) ref = true; }
        if (k + 1 < nz) { const uint8_t t = type[idxCell3D(i, j, k + 1, nx, ny)]; if (t == kTypeSolid) ff = 0.0f; else if (t == kTypeAir) ref = true; }
        isDir = ref ? 1 : 0;
        const float d = fabsf((fr - fl + ft - fb + ff - fk) * invDx);
        divAbs = ::isfinite(d) ? d : 0.0f;
    }
    for (int o = 16; o > 0; o >>= 1) {
        isFluid += __shfl_down_sync(0xffffffffu, isFluid, o);
        isDir += __shfl_down_sync(0xffffffffu, isDir, o);
        divAbs = fmaxf(divAbs, __shfl_down_sync(0xffffffffu, divAbs, o));
    }
    if ((threadIdx.x & 31) == 0) {
        if (isFluid) atomicAdd(&sFluid, isFluid);
        if (isDir) atomicAdd(&sDir, isDir);
        atomicMax(&sDivBits, __float_as_int(divAbs));
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        if (sFluid) atomicAdd(fluidCount, sFluid);
        if (sDir) atomicAdd(dirichletCount, sDir);
        atomicMax(reinterpret_cast<int*>(preDivOut), sDivBits);
    }
}

__global__ void coarsenTypeKernel(const uint8_t* fine, int fnx, int fny, int fnz,
                                  uint8_t* coarse, int cnx, int cny, int cnz) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int count = cnx * cny * cnz;
    if (idx >= count) return;
    int I, J, K;
    decode3(idx, cnx, cny, I, J, K);
    bool allSolid = true;
    bool anyFluid = false;
    bool anyInside = false;
    for (int dk = 0; dk < 2; ++dk) {
        for (int dj = 0; dj < 2; ++dj) {
            for (int di = 0; di < 2; ++di) {
                const int fi = 2 * I + di;
                const int fj = 2 * J + dj;
                const int fk = 2 * K + dk;
                if (fi >= fnx || fj >= fny || fk >= fnz) continue;
                anyInside = true;
                const uint8_t t = fine[idxCell3D(fi, fj, fk, fnx, fny)];
                if (t != kTypeSolid) allSolid = false;
                if (t == kTypeFluid) anyFluid = true;
            }
        }
    }
    uint8_t t = kTypeAir;
    if (anyInside && allSolid) t = kTypeSolid;
    else if (anyFluid) t = kTypeFluid;
    coarse[idx] = t;
}

// axis: 0 = u faces, 1 = v faces, 2 = w faces.  Coarse weight = mean of the
// four fine faces that lie on the same plane.
__global__ void coarsenFaceWeightsKernel(const float* fine, int fnx, int fny, int fnz,
                                         float* coarse, int cnx, int cny, int cnz, int axis) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int csx = (axis == 0) ? cnx + 1 : cnx;
    const int csy = (axis == 1) ? cny + 1 : cny;
    const int csz = (axis == 2) ? cnz + 1 : cnz;
    const int count = csx * csy * csz;
    if (idx >= count) return;
    int I, J, K;
    decode3(idx, csx, csy, I, J, K);
    const int fsx = (axis == 0) ? fnx + 1 : fnx;
    const int fsy = (axis == 1) ? fny + 1 : fny;
    const int fsz = (axis == 2) ? fnz + 1 : fnz;
    float sum = 0.0f;
    int n = 0;
    for (int d1 = 0; d1 < 2; ++d1) {
        for (int d0 = 0; d0 < 2; ++d0) {
            int fi, fj, fk;
            if (axis == 0) { fi = 2 * I; fj = 2 * J + d0; fk = 2 * K + d1; }
            else if (axis == 1) { fi = 2 * I + d0; fj = 2 * J; fk = 2 * K + d1; }
            else { fi = 2 * I + d0; fj = 2 * J + d1; fk = 2 * K; }
            if (fi < 0 || fj < 0 || fk < 0 || fi >= fsx || fj >= fsy || fk >= fsz) continue;
            sum += fine[fi + fsx * (fj + fsy * fk)];
            ++n;
        }
    }
    coarse[idx] = (n > 0) ? (sum / (float)n) : 0.0f;
}

// Accumulates the diagonal and the off-diagonal sum of the operator row at
// cell (i,j,k) of a level.  Returns false for non-fluid cells.
// Device mirror of water3d_internal::ghostFluidTheta.
__device__ inline float ghostFluidThetaDev(float rhoLiquid, float rhoAir) {
    const float denom = rhoLiquid - rhoAir;
    if (denom <= 1.0e-6f) return 0.05f;
    return clampf3D((rhoLiquid - 0.5f) / denom, 0.05f, 1.0f);
}

// Device mirror of water3d_internal::ghostFluidThetaFace (a face a solid
// partly closes: theta at least 0.25 - 0.2 x its open fraction).
__device__ inline float ghostFluidThetaFaceDev(float rhoLiquid, float rhoAir, float faceWeight) {
    const float theta = ghostFluidThetaDev(rhoLiquid, rhoAir);
    if (faceWeight >= 1.0f) return theta;
    return fmaxf(theta, 0.25f - 0.2f * fmaxf(faceWeight, 0.0f));
}

// Liquid fraction per cell from the trilinear mass splat.
__global__ void liquidFractionKernel(const float* mass, const uint8_t* solid, float* rho, int cellCount, float invPpc,
                                     const float* cellOpen) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= cellCount) return;
    if (cellOpen != nullptr) { rho[idx] = solid[idx] ? 0.0f : clamp013D(mass[idx] * invPpc / fmaxf(0.05f, cellOpen[idx])); return; }
    rho[idx] = solid[idx] ? 0.0f : clamp013D(mass[idx] * invPpc);
}

__device__ inline bool operatorRowDev(const MGLevelDevice& L, int i, int j, int k, int idx,
                                      const float* x, float& diag, float& nbrSum, bool openTop) {
    if (L.type[idx] != kTypeFluid) return false;
    diag = 0.0f;
    nbrSum = 0.0f;

    // Ghost fluid: a Dirichlet (air) neighbour couples with w / theta.
    auto visit = [&](int ni, int nj, int nk, float wf, bool outsideDirichlet) {
        if (wf <= 0.0f) return;
        if (ni < 0 || nj < 0 || nk < 0 || ni >= L.nx || nj >= L.ny || nk >= L.nz) {
            if (outsideDirichlet) diag += (L.rho != nullptr) ? wf / ghostFluidThetaFaceDev(L.rho[idx], 0.0f, wf) : wf;
            return;
        }
        const int nid = idxCell3D(ni, nj, nk, L.nx, L.ny);
        const uint8_t t = L.type[nid];
        if (t == kTypeSolid) return;
        if (t == kTypeFluid) {
            diag += wf;
            nbrSum += wf * x[nid];
        } else {
            diag += (L.rho != nullptr) ? wf / ghostFluidThetaFaceDev(L.rho[idx], L.rho[nid], wf) : wf;
        }
    };

    const float wxm = (L.wu != nullptr) ? L.wu[idxU3D(i, j, k, L.nx, L.ny)] : 1.0f;
    const float wxp = (L.wu != nullptr) ? L.wu[idxU3D(i + 1, j, k, L.nx, L.ny)] : 1.0f;
    const float wym = (L.wv != nullptr) ? L.wv[idxV3D(i, j, k, L.nx, L.ny)] : 1.0f;
    const float wyp = (L.wv != nullptr) ? L.wv[idxV3D(i, j + 1, k, L.nx, L.ny)] : 1.0f;
    const float wzm = (L.ww != nullptr) ? L.ww[idxW3D(i, j, k, L.nx, L.ny)] : 1.0f;
    const float wzp = (L.ww != nullptr) ? L.ww[idxW3D(i, j, k + 1, L.nx, L.ny)] : 1.0f;

    visit(i - 1, j, k, wxm, false);
    visit(i + 1, j, k, wxp, false);
    visit(i, j - 1, k, wym, false);
    visit(i, j + 1, k, wyp, openTop && (j + 1 >= L.ny));
    visit(i, j, k - 1, wzm, false);
    visit(i, j, k + 1, wzp, false);
    return true;
}

__global__ void mgResidualKernel(MGLevelDevice L, const float* x, const float* b, float* r, bool openTop) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int count = L.nx * L.ny * L.nz;
    if (idx >= count) return;
    int i, j, k;
    decode3(idx, L.nx, L.ny, i, j, k);
    float diag, sum;
    if (!operatorRowDev(L, i, j, k, idx, x, diag, sum, openTop)) { r[idx] = 0.0f; return; }
    r[idx] = b[idx] - L.invDx2 * (diag * x[idx] - sum);
}

// Red-black Gauss-Seidel sweep over cells of one colour.
__global__ void mgSmoothKernel(MGLevelDevice L, float* x, const float* b, int color, bool openTop) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int count = L.nx * L.ny * L.nz;
    if (idx >= count) return;
    int i, j, k;
    decode3(idx, L.nx, L.ny, i, j, k);
    if (((i + j + k) & 1) != color) return;
    float diag, sum;
    if (!operatorRowDev(L, i, j, k, idx, x, diag, sum, openTop)) return;
    if (diag <= 1.0e-12f) { x[idx] = 0.0f; return; }
    x[idx] = (b[idx] / L.invDx2 + sum) / diag;
}

// Coarse rhs = mean of the fine residual over the 8 children (zero where the
// coarse cell is not fluid).  Also resets the coarse correction to zero.
__global__ void mgRestrictKernel(const float* fineR, int fnx, int fny, int fnz,
                                 const uint8_t* coarseType, float* coarseB, float* coarseX,
                                 int cnx, int cny, int cnz) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int count = cnx * cny * cnz;
    if (idx >= count) return;
    coarseX[idx] = 0.0f;
    if (coarseType[idx] != kTypeFluid) { coarseB[idx] = 0.0f; return; }
    int I, J, K;
    decode3(idx, cnx, cny, I, J, K);
    float sum = 0.0f;
    for (int dk = 0; dk < 2; ++dk) {
        for (int dj = 0; dj < 2; ++dj) {
            for (int di = 0; di < 2; ++di) {
                const int fi = 2 * I + di;
                const int fj = 2 * J + dj;
                const int fk = 2 * K + dk;
                if (fi >= fnx || fj >= fny || fk >= fnz) continue;
                sum += fineR[idxCell3D(fi, fj, fk, fnx, fny)];
            }
        }
    }
    coarseB[idx] = 0.125f * sum;
}

__global__ void mgProlongateKernel(const float* coarseX, int cnx, int cny, int cnz,
                                   const uint8_t* fineType, float* fineX, int fnx, int fny, int fnz) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int count = fnx * fny * fnz;
    if (idx >= count) return;
    if (fineType[idx] != kTypeFluid) return;
    int i, j, k;
    decode3(idx, fnx, fny, i, j, k);
    const int I = min(i / 2, cnx - 1);
    const int J = min(j / 2, cny - 1);
    const int K = min(k / 2, cnz - 1);
    fineX[idx] += coarseX[idxCell3D(I, J, K, cnx, cny)];
}

// ---------------------------------------------------------------------------
// Fused coarse V-cycle: from level `first` down to the coarsest level every
// level has at most kFusedMaxCells cells, so one thread block runs all the
// sweeps, residuals and transfers with __syncthreads() between the phases
// instead of one launch each (at 128^3 that was ~150 launches per V-cycle,
// two microseconds of GPU time each).  The level descriptors come from a
// device copy of the host array (the finest level carries the ghost-fluid
// pointer, so the copy is refreshed when that changes).
// ---------------------------------------------------------------------------
__device__ inline void fusedSmoothColorStride(const MGLevelDevice& L, int color, bool openTop, int start, int stride) {
    const int count = L.nx * L.ny * L.nz;
    for (int idx = start; idx < count; idx += stride) {
        int i, j, k;
        decode3(idx, L.nx, L.ny, i, j, k);
        if (((i + j + k) & 1) != color) continue;
        float diag, sum;
        if (!operatorRowDev(L, i, j, k, idx, L.x, diag, sum, openTop)) continue;
        L.x[idx] = (diag <= 1.0e-12f) ? 0.0f : (L.b[idx] / L.invDx2 + sum) / diag;
    }
}

__device__ inline void fusedSmoothColor(const MGLevelDevice& L, int color, bool openTop) {
    fusedSmoothColorStride(L, color, openTop, (int)threadIdx.x, (int)blockDim.x);
}

__device__ inline void fusedResidual(const MGLevelDevice& L, bool openTop) {
    const int count = L.nx * L.ny * L.nz;
    for (int idx = threadIdx.x; idx < count; idx += blockDim.x) {
        int i, j, k;
        decode3(idx, L.nx, L.ny, i, j, k);
        float diag, sum;
        if (!operatorRowDev(L, i, j, k, idx, L.x, diag, sum, openTop)) { L.r[idx] = 0.0f; continue; }
        L.r[idx] = L.b[idx] - L.invDx2 * (diag * L.x[idx] - sum);
    }
}

__device__ inline void fusedRestrict(const MGLevelDevice& F, const MGLevelDevice& C) {
    const int count = C.nx * C.ny * C.nz;
    for (int idx = threadIdx.x; idx < count; idx += blockDim.x) {
        C.x[idx] = 0.0f;
        if (C.type[idx] != kTypeFluid) { C.b[idx] = 0.0f; continue; }
        int I, J, K;
        decode3(idx, C.nx, C.ny, I, J, K);
        float sum = 0.0f;
        for (int dk = 0; dk < 2; ++dk) {
            for (int dj = 0; dj < 2; ++dj) {
                for (int di = 0; di < 2; ++di) {
                    const int fi = 2 * I + di, fj = 2 * J + dj, fk = 2 * K + dk;
                    if (fi >= F.nx || fj >= F.ny || fk >= F.nz) continue;
                    sum += F.r[idxCell3D(fi, fj, fk, F.nx, F.ny)];
                }
            }
        }
        C.b[idx] = 0.125f * sum;
    }
}

__device__ inline void fusedProlongate(const MGLevelDevice& C, const MGLevelDevice& F) {
    const int count = F.nx * F.ny * F.nz;
    for (int idx = threadIdx.x; idx < count; idx += blockDim.x) {
        if (F.type[idx] != kTypeFluid) continue;
        int i, j, k;
        decode3(idx, F.nx, F.ny, i, j, k);
        const int I = min(i / 2, C.nx - 1), J = min(j / 2, C.ny - 1), K = min(k / 2, C.nz - 1);
        F.x[idx] += C.x[idxCell3D(I, J, K, C.nx, C.ny)];
    }
}

// The coarsest level's sweeps: one warp with warp-level syncs when the level
// is small (a block-wide barrier per colour cost more than the sweep), the
// whole block otherwise.  The sweep count is capped by the level's width:
// Gauss-Seidel on a grid a few cells wide converges in a few sweeps, and
// a sweep more costs about as much as the whole rest of the V-cycle.
__device__ inline void fusedCoarsestSolve(const MGLevelDevice& L, int coarseSweeps, bool openTop) {
    const int count = L.nx * L.ny * L.nz;
    const int maxDim = max(L.nx, max(L.ny, L.nz));
    const int sweeps = min(coarseSweeps, 2 + maxDim);
    if (count <= kFusedWarpSolveMaxCells) {
        if (threadIdx.x < 32) {
            for (int s = 0; s < sweeps; ++s) {
                fusedSmoothColorStride(L, 0, openTop, (int)threadIdx.x, 32); __syncwarp();
                fusedSmoothColorStride(L, 1, openTop, (int)threadIdx.x, 32); __syncwarp();
            }
        }
        __syncthreads();
        return;
    }
    for (int s = 0; s < sweeps; ++s) {
        fusedSmoothColor(L, 0, openTop); __syncthreads();
        fusedSmoothColor(L, 1, openTop); __syncthreads();
    }
}

__global__ void __launch_bounds__(kFusedThreads)
mgFusedVCycleKernel(const MGLevelDevice* levels, int first, int levelCount, int coarseSweeps, bool openTop) {
    // Level table in shared memory; every fused level (without cut-face
    // weights or ghost fluid) gets its x, b, r and cell types from the
    // dynamic shared pool for the whole kernel, so sweeps and transfers run
    // at shared-memory latency.  The global arrays of those levels are
    // scratch the host never reads.
    extern __shared__ float fusedPool[];
    float* sX = fusedPool;
    float* sB = sX + kFusedSharedPool;
    float* sR = sB + kFusedSharedPool;
    uint8_t* sT = reinterpret_cast<uint8_t*>(sR + kFusedSharedPool);
    __shared__ MGLevelDevice sLevels[kMaxMGLevels];
    __shared__ int sPoolBase[kMaxMGLevels];
    if (threadIdx.x == 0) {
        int used = 0;
        for (int lev = first; lev < levelCount; ++lev) {
            MGLevelDevice L = levels[lev];
            const int count = L.nx * L.ny * L.nz;
            sPoolBase[lev] = -1;
            if (used + count <= kFusedSharedPool && L.wu == nullptr && L.rho == nullptr) {
                sPoolBase[lev] = used;
                L.x = sX + used;
                L.b = sB + used;
                L.r = sR + used;
                L.type = sT + used;
                used += count;
            }
            sLevels[lev] = L;
        }
    }
    __syncthreads();
    for (int lev = first; lev < levelCount; ++lev) {
        if (sPoolBase[lev] < 0) continue;
        const MGLevelDevice G = levels[lev];
        const int count = G.nx * G.ny * G.nz;
        const int base = sPoolBase[lev];
        for (int idx = threadIdx.x; idx < count; idx += blockDim.x) sT[base + idx] = G.type[idx];
        if (lev == first) {
            // The first fused level carries the incoming correction and rhs.
            for (int idx = threadIdx.x; idx < count; idx += blockDim.x) {
                sX[base + idx] = G.x[idx];
                sB[base + idx] = G.b[idx];
            }
        }
    }
    __syncthreads();

    for (int lev = first; lev + 1 < levelCount; ++lev) {
        const MGLevelDevice& L = sLevels[lev];
        const MGLevelDevice& C = sLevels[lev + 1];
        for (int s = 0; s < kMGSmoothSweeps; ++s) {
            fusedSmoothColor(L, 0, openTop); __syncthreads();
            fusedSmoothColor(L, 1, openTop); __syncthreads();
        }
        fusedResidual(L, openTop); __syncthreads();
        fusedRestrict(L, C); __syncthreads();
    }
    fusedCoarsestSolve(sLevels[levelCount - 1], coarseSweeps, openTop);
    for (int lev = levelCount - 2; lev >= first; --lev) {
        const MGLevelDevice& L = sLevels[lev];
        const MGLevelDevice& C = sLevels[lev + 1];
        fusedProlongate(C, L); __syncthreads();
        for (int s = 0; s < kMGSmoothSweeps; ++s) {
            fusedSmoothColor(L, 1, openTop); __syncthreads();
            fusedSmoothColor(L, 0, openTop); __syncthreads();
        }
    }
    // The first fused level's correction goes back to its global array for
    // the prolongation of the level above.
    if (sPoolBase[first] >= 0) {
        const MGLevelDevice G = levels[first];
        const int count = G.nx * G.ny * G.nz;
        for (int idx = threadIdx.x; idx < count; idx += blockDim.x) G.x[idx] = sX[sPoolBase[first] + idx];
    }
}

// ---------------------------------------------------------------------------
// Finest-level fluid cells compacted into one list once per solve: red cells
// fill it from the front, black cells from the back (one atomic per warp
// and colour).  The smoother, residual, prolongation and every PCG vector
// operation on the finest level then run over the fluid cells only (a dam
// break fills ~13 % of the cells; the dense passes read the type of all).
// ---------------------------------------------------------------------------
// View of the compacted list: red cells occupy [0, redCount), black cells
// [blackStart, blackStart + blackCount); at(t) maps a linear index over all
// fluid cells to the right half.
struct FluidList {
    const int* list = nullptr;
    int redCount = 0;
    int blackCount = 0;
    int blackStart = 0;
    __host__ __device__ int count() const { return redCount + blackCount; }
    __device__ int at(int t) const { return (t < redCount) ? list[t] : list[blackStart + (t - redCount)]; }
};

__global__ void compactFluidCellsKernel(const uint8_t* type, int nx, int ny, int nz,
                                        int* list, int* redCount, int* blackCount) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;   // no early return: ballots below
    const int cellCount = nx * ny * nz;
    bool red = false, black = false;
    if (idx < cellCount && type[idx] == kTypeFluid) {
        int i, j, k;
        decode3(idx, nx, ny, i, j, k);
        if (((i + j + k) & 1) == 0) red = true; else black = true;
    }
    const unsigned int redMask = __ballot_sync(0xffffffffu, red);
    const unsigned int blackMask = __ballot_sync(0xffffffffu, black);
    const int lane = (int)(threadIdx.x & 31);
    const unsigned int lt = (1u << lane) - 1u;
    int redBase = 0, blackBase = 0;
    if (lane == 0) {
        if (redMask) redBase = atomicAdd(redCount, __popc(redMask));
        if (blackMask) blackBase = atomicAdd(blackCount, __popc(blackMask));
    }
    redBase = __shfl_sync(0xffffffffu, redBase, 0);
    blackBase = __shfl_sync(0xffffffffu, blackBase, 0);
    if (red) list[redBase + __popc(redMask & lt)] = idx;
    if (black) list[cellCount - 1 - (blackBase + __popc(blackMask & lt))] = idx;
}

__global__ void mgSmoothListKernel(MGLevelDevice L, const int* list, int count, bool openTop) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count) return;
    const int idx = list[t];
    int i, j, k;
    decode3(idx, L.nx, L.ny, i, j, k);
    float diag, sum;
    if (!operatorRowDev(L, i, j, k, idx, L.x, diag, sum, openTop)) return;
    L.x[idx] = (diag <= 1.0e-12f) ? 0.0f : (L.b[idx] / L.invDx2 + sum) / diag;
}

__global__ void mgApplyListKernel(MGLevelDevice L, FluidList fl, const float* x, float* out, bool openTop) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= fl.count()) return;
    const int idx = fl.at(t);
    int i, j, k;
    decode3(idx, L.nx, L.ny, i, j, k);
    float diag, sum;
    if (!operatorRowDev(L, i, j, k, idx, x, diag, sum, openTop)) { out[idx] = 0.0f; return; }
    out[idx] = L.invDx2 * (diag * x[idx] - sum);
}

// r on non-fluid cells is zeroed once per solve (the restriction reads it).
__global__ void mgResidualListKernel(MGLevelDevice L, FluidList fl,
                                     const float* x, const float* b, float* r, bool openTop) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= fl.count()) return;
    const int idx = fl.at(t);
    int i, j, k;
    decode3(idx, L.nx, L.ny, i, j, k);
    float diag, sum;
    if (!operatorRowDev(L, i, j, k, idx, x, diag, sum, openTop)) { r[idx] = 0.0f; return; }
    r[idx] = b[idx] - L.invDx2 * (diag * x[idx] - sum);
}

__global__ void mgProlongateListKernel(const float* coarseX, int cnx, int cny, int cnz,
                                       FluidList fl, float* fineX, int fnx, int fny) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= fl.count()) return;
    const int idx = fl.at(t);
    int i, j, k;
    decode3(idx, fnx, fny, i, j, k);
    const int I = min(i / 2, cnx - 1);
    const int J = min(j / 2, cny - 1);
    const int K = min(k / 2, cnz - 1);
    fineX[idx] += coarseX[idxCell3D(I, J, K, cnx, cny)];
}

__global__ void cgDotListKernel(const float* a, const float* b, FluidList fl, double* out) {
    __shared__ double shared[kThreads];
    const int tid = threadIdx.x;
    double local = 0.0;
    for (int t = blockIdx.x * blockDim.x + tid; t < fl.count(); t += gridDim.x * blockDim.x) {
        const int idx = fl.at(t);
        local += (double)a[idx] * (double)b[idx];
    }
    shared[tid] = local;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) shared[tid] += shared[tid + s];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(out, shared[0]);
}

__global__ void cgMaxAbsListKernel(const float* a, FluidList fl, float* out) {
    __shared__ float shared[kThreads];
    const int tid = threadIdx.x;
    float local = 0.0f;
    for (int t = blockIdx.x * blockDim.x + tid; t < fl.count(); t += gridDim.x * blockDim.x) {
        local = fmaxf(local, fabsf(a[fl.at(t)]));
    }
    shared[tid] = local;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) shared[tid] = fmaxf(shared[tid], shared[tid + s]);
        __syncthreads();
    }
    if (tid == 0) atomicMax(reinterpret_cast<int*>(out), __float_as_int(shared[0]));
}

__global__ void zeroListKernel(float* a, FluidList fl) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= fl.count()) return;
    a[fl.at(t)] = 0.0f;
}

__global__ void copyListKernel(const float* src, float* dst, FluidList fl) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= fl.count()) return;
    const int idx = fl.at(t);
    dst[idx] = src[idx];
}

__global__ void cgSumKernel(const float* a, const uint8_t* type, int count, double* out) {
    __shared__ double shared[kThreads];
    const int tid = threadIdx.x;
    double local = 0.0;
    for (int idx = blockIdx.x * blockDim.x + tid; idx < count; idx += gridDim.x * blockDim.x) {
        if (type[idx] == kTypeFluid) local += (double)a[idx];
    }
    shared[tid] = local;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) shared[tid] += shared[tid + s];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(out, shared[0]);
}

__global__ void cgShiftKernel(float* a, const uint8_t* type, int count, float shift) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    if (type[idx] == kTypeFluid) a[idx] -= shift;
    else a[idx] = 0.0f;
}

// alpha = (r.z) / (d.Ad) formed on the device; a breakdown (dq ~ 0 or not
// finite) gives alpha = 0 so the update is a no-op, and the host, which reads
// the scalars after this kernel, stops the iteration.
__device__ inline float pcgAlphaDev(const PcgScalars* s) {
    const double dq = s->dq;
    if (!::isfinite(dq) || fabs(dq) < 1.0e-30) return 0.0f;
    const double a = s->deltaNew / dq;
    return ::isfinite(a) ? (float)a : 0.0f;
}

// beta = (r.z)_new / (r.z)_old; a vanishing new product restarts with d = z.
__device__ inline float pcgBetaDev(const PcgScalars* s) {
    const double dn = s->deltaNew;
    if (!::isfinite(dn) || dn <= 1.0e-30) return 0.0f;
    const double bt = dn / (s->deltaOld + 1.0e-300);
    return ::isfinite(bt) ? (float)bt : 0.0f;
}

__global__ void cgUpdateListKernel(float* x, float* r, const float* d, const float* q,
                                   FluidList fl, const PcgScalars* scalars) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= fl.count()) return;
    const int idx = fl.at(t);
    const float alpha = pcgAlphaDev(scalars);
    x[idx] += alpha * d[idx];
    r[idx] -= alpha * q[idx];
}

__global__ void cgDirectionListKernel(float* d, const float* z, FluidList fl, const PcgScalars* scalars) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= fl.count()) return;
    const int idx = fl.at(t);
    const float beta = pcgBetaDev(scalars);
    d[idx] = z[idx] + beta * d[idx];
}

__global__ void maskToFluidKernel(float* a, const uint8_t* type, int count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    if (type[idx] != kTypeFluid) a[idx] = 0.0f;
}

// ---------------------------------------------------------------------------
// Pressure gradient update on all three lattices.  No face-weight factor
// here (see water3d_pressure.h).
// ---------------------------------------------------------------------------
__global__ void applyPressureFusedKernel(float* u, float* v, float* w, const float* pressure, const uint8_t* type,
                                         const float* fu, const float* fv, const float* fwFaces, const float* rho,
                                         int nx, int ny, int nz, float scale, bool openTop) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = (nx + 1) * ny * nz + nx * (ny + 1) * nz + nx * ny * (nz + 1);
    if (idx >= total) return;
    int axis, local, i, j, k;
    faceOfConcat(idx, nx, ny, nz, axis, local, i, j, k);
    float* field = (axis == 0) ? u : (axis == 1) ? v : w;
    const float* fw = (axis == 0) ? fu : (axis == 1) ? fv : fwFaces;

    int lo = -1, hi = -1;        // cell indices on either side (-1 = outside)
    bool loWall = false, hiWall = false;
    if (axis == 0) {
        if (i - 1 >= 0) lo = idxCell3D(i - 1, j, k, nx, ny); else loWall = true;
        if (i < nx) hi = idxCell3D(i, j, k, nx, ny); else hiWall = true;
    } else if (axis == 1) {
        if (j - 1 >= 0) lo = idxCell3D(i, j - 1, k, nx, ny); else loWall = true;
        if (j < ny) hi = idxCell3D(i, j, k, nx, ny); else hiWall = !openTop;
    } else {
        if (k - 1 >= 0) lo = idxCell3D(i, j, k - 1, nx, ny); else loWall = true;
        if (k < nz) hi = idxCell3D(i, j, k, nx, ny); else hiWall = true;
    }
    const bool loSolid = loWall || (lo >= 0 && type[lo] == kTypeSolid);
    const bool hiSolid = hiWall || (hi >= 0 && type[hi] == kTypeSolid);
    if (loSolid || hiSolid || faceWeightAt(fw, local) <= 0.0f) {
        field[local] = 0.0f;
        return;
    }
    const bool loFluid = (lo >= 0 && type[lo] == kTypeFluid);
    const bool hiFluid = (hi >= 0 && type[hi] == kTypeFluid);
    if (!loFluid && !hiFluid) return;
    const float pLo = loFluid ? pressure[lo] : 0.0f;
    const float pHi = hiFluid ? pressure[hi] : 0.0f;
    float faceScale = scale;
    if (rho != nullptr && loFluid != hiFluid) {
        // Ghost fluid: the gradient across a liquid/air face spans theta of a cell.
        const float rhoLiq = loFluid ? rho[lo] : rho[hi];
        const float rhoAir = loFluid ? ((hi >= 0) ? rho[hi] : 0.0f) : ((lo >= 0) ? rho[lo] : 0.0f);
        faceScale /= ghostFluidThetaFaceDev(rhoLiq, rhoAir, faceWeightAt(fw, local));
    }
    field[local] -= faceScale * (pHi - pLo);
}

}  // namespace

namespace {

// ---------------------------------------------------------------------------
// Reseeding (interior cells only), relaxation, dissipation, sources.
// ---------------------------------------------------------------------------
__global__ void interiorRegionKernel(const int* cellCounts, const uint8_t* solid, uint8_t* region,
                                     int nx, int ny, int nz, const float* cellOpen) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int cellCount = nx * ny * nz;
    if (idx >= cellCount) return;
    if (solid[idx] || cellCounts[idx] <= 0) { region[idx] = 0; return; }
    if (cellOpen != nullptr && cellOpen[idx] < 1.0f) { region[idx] = 0; return; }   // cut cells are not reseeded
    int i, j, k;
    decode3(idx, nx, ny, i, j, k);
    auto closed = [&](int ni, int nj, int nk) -> bool {
        if (ni < 0 || nj < 0 || nk < 0 || ni >= nx || nj >= ny || nk >= nz) return true;
        const int nid = idxCell3D(ni, nj, nk, nx, ny);
        // a cut neighbour closes the cell like a solid one (MACWater3D::buildReseedCounts)
        return solid[nid] != 0 || cellCounts[nid] > 0 || (cellOpen != nullptr && cellOpen[nid] < 1.0f);
    };
    const bool interior =
        closed(i - 1, j, k) && closed(i + 1, j, k) &&
        closed(i, j - 1, k) && closed(i, j + 1, k) &&
        closed(i, j, k - 1) && closed(i, j, k + 1);
    region[idx] = interior ? 1 : 0;
}

// The reseeding plan (water3d_common.h, reseedGiveMask): one particle from an
// interior cell to each sparse interior face neighbour.  plan = particles the
// cell gives (low 4 bits) or receives (high 4 bits); movesOut their total.
// A receiver evaluates each neighbour's give mask from the same counts the
// neighbour reads, so given and received particles pair up exactly.
__device__ inline int reseedGiveMaskDev(int idx, const int* cellCounts, const uint8_t* region,
                                        int nx, int ny, int nz, int lowBand, int ppc) {
    if (!region[idx]) return 0;
    const int have = cellCounts[idx];
    if (have < ppc) return 0;
    int i, j, k;
    decode3(idx, nx, ny, i, j, k);
    return water3d_internal::reseedGiveMask(have, lowBand, ppc, [&](int d) -> int {
        const int ni = i + (d == 1) - (d == 0), nj = j + (d == 3) - (d == 2), nk = k + (d == 5) - (d == 4);
        if (ni < 0 || nj < 0 || nk < 0 || ni >= nx || nj >= ny || nk >= nz) return -1;
        const int nid = idxCell3D(ni, nj, nk, nx, ny);
        return region[nid] ? cellCounts[nid] : -1;
    });
}

__global__ void reseedPlanKernel(const int* cellCounts, const uint8_t* region, int* plan,
                                 int nx, int ny, int nz, int lowBand, int ppc, int* movesOut) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny * nz) return;
    int value = 0;
    if (region[idx]) {
        const int have = cellCounts[idx];
        if (have >= ppc) {
            value = __popc((unsigned int)reseedGiveMaskDev(idx, cellCounts, region, nx, ny, nz, lowBand, ppc));
        } else if (have < lowBand) {
            int i, j, k;
            decode3(idx, nx, ny, i, j, k);
            int take = 0;
            for (int d = 0; d < 6; ++d) {
                const int ni = i + (d == 1) - (d == 0), nj = j + (d == 3) - (d == 2), nk = k + (d == 5) - (d == 4);
                if (ni < 0 || nj < 0 || nk < 0 || ni >= nx || nj >= ny || nk >= nz) continue;
                // the neighbour in direction d reaches this cell through its direction d ^ 1
                if ((reseedGiveMaskDev(idxCell3D(ni, nj, nk, nx, ny), cellCounts, region, nx, ny, nz, lowBand, ppc) >> (d ^ 1)) & 1) ++take;
            }
            value = take << 4;
            if (take > 0) atomicAdd(movesOut, take);
        }
    }
    plan[idx] = value;
}

// The donors' particles: the last ones of the cell's run (particles are
// sorted by cell) are dropped.
__global__ void reseedThinPlanKernel(DevParticles P, const int* cellOffsets, const int* cellCounts,
                                     const int* plan, int cellCount) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= cellCount) return;
    const int give = plan[idx] & 15;
    if (give <= 0) return;
    const int end = cellOffsets[idx] + cellCounts[idx];
    for (int r = 1; r <= give; ++r) devKill(P, end - r);
}

// With outCell set (two-phase step: the spawn precedes the sort) the new
// particles record their cell and rank and the cell's count is updated.
__global__ void spawnReseedKernel(DevParticles P, int base, int limit, int* spawnCounter,
                                  const uint8_t* region, const uint8_t* solid, int* cellCounts,
                                  const float* u, const float* v, const float* w,
                                  const float* fu, const float* fv, const float* fw,
                                  uint8_t* relaxMask,
                                  int nx, int ny, int nz, float dx, int ppc, int lowBand, int stepCounter,
                                  int* outCell, int* outRank, const int* plan) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int cellCount = nx * ny * nz;
    if (idx >= cellCount) return;
    if (!region[idx] || solid[idx]) return;
    const int have = cellCounts[idx];
    // the particles the plan gives this cell (reseedPlanKernel); without a plan: up to ppc under the low band
    const int want = (plan != nullptr) ? (plan[idx] >> 4) : ((have < lowBand) ? ppc - have : 0);
    if (want <= 0) return;
    int i, j, k;
    decode3(idx, nx, ny, i, j, k);
    int made = 0;
    for (int n = have; n < have + want; ++n) {
        const int slot = atomicAdd(spawnCounter, 1);
        if (slot >= limit) break;
        relaxMask[idx] = 1;
        unsigned int seed = (unsigned int)(i + 92821U * j + 68917U * k + 131U * (n + 1) + 17U * stepCounter + 1U);
        MACWater3D::Particle p;
        p.x = (i + 0.1f + 0.8f * rand01FromSeed(seed)) * dx;
        p.y = (j + 0.1f + 0.8f * rand01FromSeed(seed)) * dx;
        p.z = (k + 0.1f + 0.8f * rand01FromSeed(seed)) * dx;
        velAtDev(p.x, p.y, p.z, u, v, w, fu, fv, fw, nx, ny, nz, dx, p.u, p.v, p.w);
        p.age = 0.0f;
        p.c00 = p.c01 = p.c02 = 0.0f;
        p.c10 = p.c11 = p.c12 = 0.0f;
        p.c20 = p.c21 = p.c22 = 0.0f;
        devStoreParticle(P, base + slot, p);
        if (outCell != nullptr) {
            outCell[base + slot] = idx;
            outRank[base + slot] = n;
        }
        ++made;
    }
    if (outCell != nullptr && made > 0) cellCounts[idx] = have + made;
}

// 27-neighbourhood dilation of a cell mask (one pass).
__global__ void dilateMask27Kernel(const uint8_t* src, uint8_t* dst, int nx, int ny, int nz) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int cellCount = nx * ny * nz;
    if (idx >= cellCount) return;
    if (src[idx]) { dst[idx] = 1; return; }
    int i, j, k;
    decode3(idx, nx, ny, i, j, k);
    uint8_t hit = 0;
    for (int dk = -1; dk <= 1 && !hit; ++dk) {
        const int kk = k + dk;
        if (kk < 0 || kk >= nz) continue;
        for (int dj = -1; dj <= 1 && !hit; ++dj) {
            const int jj = j + dj;
            if (jj < 0 || jj >= ny) continue;
            for (int di = -1; di <= 1; ++di) {
                const int ii = i + di;
                if (ii < 0 || ii >= nx) continue;
                if (src[idxCell3D(ii, jj, kk, nx, ny)]) { hit = 1; break; }
            }
        }
    }
    dst[idx] = hit;
}

// Push-apart of newly seeded particles (water3d_common.h, relaxClampAxis):
// only the cells flagged by the seeding passes, dilated by one cell, are
// relaxed.  Those cells are compacted into a list and a warp per listed cell
// takes its particles lane by lane.  Positions are read from the sorted
// array and the displacement is parked in the sort buffer (Jacobi), then
// applied with the particle clamped to its own cell, so the bins stay valid
// and no bounds or solid pass is needed afterwards.
__global__ void relaxCompactKernel(const uint8_t* mask, const uint8_t* solid, const int* cellCounts,
                                   int cellCount, int* list, int* listCount) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= cellCount) return;
    if (!mask[idx] || solid[idx] || cellCounts[idx] <= 0) return;
    list[atomicAdd(listCount, 1)] = idx;
}

__global__ void relaxDisplaceKernel(const float4* pos, const int* cellOffsets, const uint8_t* solid,
                                    const int* list, const int* listCount, float4* scratch,
                                    int nx, int ny, int nz, float radius, float strength, float coincident2) {
    const int warpsPerGrid = (int)((gridDim.x * blockDim.x) >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int n = *listCount;
    const float r2 = radius * radius;
    for (int c = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5); c < n; c += warpsPerGrid) {
        const int cell = list[c];
        const int begin = cellOffsets[cell];
        const int end = cellOffsets[cell + 1];
        int i, j, k;
        decode3(cell, nx, ny, i, j, k);
        for (int pIdx = begin + lane; pIdx < end; pIdx += 32) {
            const float4 p = pos[pIdx];
            float moveX = 0.0f, moveY = 0.0f, moveZ = 0.0f;
            if (devLive(p)) {
                for (int dk = -1; dk <= 1; ++dk) {
                    const int kk = k + dk;
                    if (kk < 0 || kk >= nz) continue;
                    for (int dj = -1; dj <= 1; ++dj) {
                        const int jj = j + dj;
                        if (jj < 0 || jj >= ny) continue;
                        for (int di = -1; di <= 1; ++di) {
                            const int ii = i + di;
                            if (ii < 0 || ii >= nx) continue;
                            const int nc = idxCell3D(ii, jj, kk, nx, ny);
                            if (solid[nc]) continue;
                            const int qBegin = cellOffsets[nc];
                            const int qEnd = cellOffsets[nc + 1];
                            for (int q = qBegin; q < qEnd; ++q) {
                                if (q == pIdx) continue;
                                const float4 o = pos[q];
                                if (!devLive(o)) continue;
                                const float ddx = o.x - p.x;
                                const float ddy = o.y - p.y;
                                const float ddz = o.z - p.z;
                                const float d2 = ddx * ddx + ddy * ddy + ddz * ddz;
                                if (d2 >= r2 || d2 < coincident2) continue;
                                const float d = sqrtf(d2);
                                const float push = 0.5f * (radius - d) * strength / d;
                                moveX -= push * ddx;
                                moveY -= push * ddy;
                                moveZ -= push * ddz;
                            }
                        }
                    }
                }
            }
            scratch[pIdx] = make_float4(moveX, moveY, moveZ, 0.0f);
        }
    }
}

__global__ void relaxApplyKernel(float4* pos, const int* cellOffsets,
                                 const int* list, const int* listCount, const float4* scratch,
                                 int nx, int ny, int nz, float dx, int bt, bool openTop) {
    const int warpsPerGrid = (int)((gridDim.x * blockDim.x) >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int n = *listCount;
    const float minX = (bt + 0.5f) * dx, maxX = (nx - bt - 0.5f) * dx;
    const float minY = (bt + 0.5f) * dx, maxY = openTop ? (float)ny * dx : (ny - bt - 0.5f) * dx;
    const float minZ = (bt + 0.5f) * dx, maxZ = (nz - bt - 0.5f) * dx;
    for (int c = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5); c < n; c += warpsPerGrid) {
        const int cell = list[c];
        const int begin = cellOffsets[cell];
        const int end = cellOffsets[cell + 1];
        int i, j, k;
        decode3(cell, nx, ny, i, j, k);
        for (int pIdx = begin + lane; pIdx < end; pIdx += 32) {
            float4 p = pos[pIdx];
            if (!devLive(p)) continue;
            const float4 m = scratch[pIdx];
            p.x = water3d_internal::relaxClampAxis(p.x + m.x, i, dx, minX, maxX);
            p.y = water3d_internal::relaxClampAxis(p.y + m.y, j, dx, minY, maxY);
            p.z = water3d_internal::relaxClampAxis(p.z + m.z, k, dx, minZ, maxZ);
            pos[pIdx] = p;
        }
    }
}

// Sphere source: fills cells up to ppc using the current per-cell counts.
// With SDF solids (phiN set): only points outside the solids that the
// reference point (MACWater3D::brushReference) sees, and a cut cell up to its
// open volume's share (MACWater3D::addWaterSourceSphereCpu).
__global__ void addSphereKernel(DevParticles P, int base, int limit, int* spawnCounter,
                                const uint8_t* solid, const int* cellCounts, uint8_t* liquid, uint8_t* relaxMask,
                                int nx, int ny, int nz, float dx, int ppc,
                                float cx, float cy, float cz, float radius,
                                float velX, float velY, float velZ, int stepCounter,
                                const float* phiN, const float* cellOpen, float refX, float refY, float refZ) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int cellCount = nx * ny * nz;
    if (idx >= cellCount) return;
    if (solid[idx]) return;
    int i, j, k;
    decode3(idx, nx, ny, i, j, k);
    const float x = (i + 0.5f) * dx;
    const float y = (j + 0.5f) * dx;
    const float z = (k + 0.5f) * dx;
    const float d2 = (x - cx) * (x - cx) + (y - cy) * (y - cy) + (z - cz) * (z - cz);
    if (d2 > radius * radius) return;
    liquid[idx] = 1;
    const int have = cellCounts[idx];
    const int target = (phiN != nullptr && cellOpen != nullptr && cellOpen[idx] < 1.0f) ? (int)lroundf((float)ppc * cellOpen[idx]) : ppc;
    for (int n = have; n < target; ++n) {
        unsigned int seed = (unsigned int)(i + 73856093U * j + 19349663U * k + 83492791U * (n - have + 1) + stepCounter * 131U);
        MACWater3D::Particle p;
        p.x = (i + 0.1f + 0.8f * rand01FromSeed(seed)) * dx;
        p.y = (j + 0.1f + 0.8f * rand01FromSeed(seed)) * dx;
        p.z = (k + 0.1f + 0.8f * rand01FromSeed(seed)) * dx;
        if (phiN != nullptr) {
            if (solidPhiDev(phiN, p.x, p.y, p.z, nx, ny, nz, dx, nullptr, nullptr, nullptr) < kSdfParticleGap * dx) continue;
            const float lx = p.x - refX, ly = p.y - refY, lz = p.z - refZ;
            const int m = min(64, max(1, (int)ceilf(sqrtf(lx * lx + ly * ly + lz * lz) / (0.5f * dx))));
            bool seen = true;
            for (int q = 1; q < m && seen; ++q) {
                const float s = (float)q / (float)m;
                if (solidPhiDev(phiN, refX + s * lx, refY + s * ly, refZ + s * lz, nx, ny, nz, dx, nullptr, nullptr, nullptr) < 0.0f) seen = false;
            }
            if (!seen) continue;
        }
        const int slot = atomicAdd(spawnCounter, 1);
        if (slot >= limit) return;
        relaxMask[idx] = 1;
        p.u = velX; p.v = velY; p.w = velZ;
        p.age = 0.0f;
        p.c00 = p.c01 = p.c02 = 0.0f;
        p.c10 = p.c11 = p.c12 = 0.0f;
        p.c20 = p.c21 = p.c22 = 0.0f;
        devStoreParticle(P, base + slot, p);
    }
}

// Validates particles appended from the host (inside the grid, not in solids).
__global__ void validateAppendedKernel(DevParticles P, int base, int count,
                                       const uint8_t* solid, int* deadCounter,
                                       int nx, int ny, int nz, float dx) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const float4 p = P.pos[base + idx];
    const int i = (int)floorf(p.x / dx);
    const int j = (int)floorf(p.y / dx);
    const int k = (int)floorf(p.z / dx);
    const bool outside = (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz);
    if (outside || solid[idxCell3D(i, j, k, nx, ny)]) {
        devKill(P, base + idx);
        atomicAdd(deadCounter, 1);
    }
}

// ---------------------------------------------------------------------------
// Density raster and derived fields.
// ---------------------------------------------------------------------------
__global__ void scatterMassKernel(const float4* pos, int count,
                                  const uint8_t* solid, float* mass,
                                  int nx, int ny, int nz, float dx, bool liquidOnly) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const float4 p = pos[idx];
    if (!devLive(p)) return;
    if (liquidOnly && devAir(p)) return;   // two-phase: the raster shows the liquid
    const float fx = p.x / dx - 0.5f;
    const float fy = p.y / dx - 0.5f;
    const float fz = p.z / dx - 0.5f;
    const int i0 = clampi3D((int)floorf(fx), 0, nx - 1);
    const int j0 = clampi3D((int)floorf(fy), 0, ny - 1);
    const int k0 = clampi3D((int)floorf(fz), 0, nz - 1);
    const int i1 = min(i0 + 1, nx - 1);
    const int j1 = min(j0 + 1, ny - 1);
    const int k1 = min(k0 + 1, nz - 1);
    const float tx = clampf3D(fx - (float)i0, 0.0f, 1.0f);
    const float ty = clampf3D(fy - (float)j0, 0.0f, 1.0f);
    const float tz = clampf3D(fz - (float)k0, 0.0f, 1.0f);
    float weights[8] = {
        (1.0f - tx) * (1.0f - ty) * (1.0f - tz), tx * (1.0f - ty) * (1.0f - tz),
        (1.0f - tx) * ty * (1.0f - tz),          tx * ty * (1.0f - tz),
        (1.0f - tx) * (1.0f - ty) * tz,          tx * (1.0f - ty) * tz,
        (1.0f - tx) * ty * tz,                   tx * ty * tz
    };
    const int ids[8] = {
        idxCell3D(i0, j0, k0, nx, ny), idxCell3D(i1, j0, k0, nx, ny),
        idxCell3D(i0, j1, k0, nx, ny), idxCell3D(i1, j1, k0, nx, ny),
        idxCell3D(i0, j0, k1, nx, ny), idxCell3D(i1, j0, k1, nx, ny),
        idxCell3D(i0, j1, k1, nx, ny), idxCell3D(i1, j1, k1, nx, ny)
    };
    float sumW = 0.0f;
    for (int n = 0; n < 8; ++n) {
        if (solid[ids[n]]) weights[n] = 0.0f;
        sumW += weights[n];
    }
    if (sumW <= 1e-12f) return;
    const float inv = 1.0f / sumW;
    for (int n = 0; n < 8; ++n) {
        if (weights[n] > 0.0f) atomicAdd(mass + ids[n], weights[n] * inv);
    }
}

__global__ void finalizeDebugFieldsKernel(const uint8_t* solid, const float* mass,
                                          const float* u, const float* v, const float* w,
                                          const float* fu, const float* fv, const float* fw,
                                          float* water, float* divergence, float* speed,
                                          int nx, int ny, int nz, float dx, float invPpc, const float* cellOpen,
                                          bool divWeighted, const float* uA, const float* vA, const float* wA,
                                          const float* fracU, const float* fracV, const float* fracW, const uint8_t* liquidDryCut) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int cellCount = nx * ny * nz;
    if (idx >= cellCount) return;
    if (solid[idx]) {
        water[idx] = 0.0f;
        divergence[idx] = 0.0f;
        speed[idx] = 0.0f;
        return;
    }
    int i, j, k;
    decode3(idx, nx, ny, i, j, k);
    // SDF solids: the cell's water volume, at most its open part; divided by the
    // blurred open volume after the display blur (MACWater3D::rasterizeWaterField)
    water[idx] = (cellOpen != nullptr) ? fminf(mass[idx] * invPpc, cellOpen[idx]) : clamp013D(mass[idx] * invPpc / 1.0f);

    // The divergence the pressure solve drives to its target (MACWater3D::
    // ensureDerivedDebugFields): cut faces by their open area (divWeighted),
    // two-phase: the liquid over the face's liquid fraction, the air over the rest.
    auto faceFlux = [&](const float* liq, const float* air, const float* frac, const float* open, int id) {
        float value = liq[id];
        if (air != nullptr) { const float f = frac[id]; value = f * value + (1.0f - f) * air[id]; }
        if (divWeighted) value *= faceWeightAt(open, id);
        return value;
    };
    float uL = faceFlux(u, uA, fracU, fu, idxU3D(i, j, k, nx, ny));
    float uR = faceFlux(u, uA, fracU, fu, idxU3D(i + 1, j, k, nx, ny));
    float vB = faceFlux(v, vA, fracV, fv, idxV3D(i, j, k, nx, ny));
    float vT = faceFlux(v, vA, fracV, fv, idxV3D(i, j + 1, k, nx, ny));
    float wBk = faceFlux(w, wA, fracW, fw, idxW3D(i, j, k, nx, ny));
    float wFr = faceFlux(w, wA, fracW, fw, idxW3D(i, j, k + 1, nx, ny));
    if (i - 1 >= 0 && solid[idxCell3D(i - 1, j, k, nx, ny)]) uL = 0.0f;
    if (i + 1 < nx && solid[idxCell3D(i + 1, j, k, nx, ny)]) uR = 0.0f;
    if (j - 1 >= 0 && solid[idxCell3D(i, j - 1, k, nx, ny)]) vB = 0.0f;
    if (j + 1 < ny && solid[idxCell3D(i, j + 1, k, nx, ny)]) vT = 0.0f;
    if (k - 1 >= 0 && solid[idxCell3D(i, j, k - 1, nx, ny)]) wBk = 0.0f;
    if (k + 1 < nz && solid[idxCell3D(i, j, k + 1, nx, ny)]) wFr = 0.0f;
    divergence[idx] = (uR - uL + vT - vB + wFr - wBk) / dx;
    // single phase with SDF solids: a cut cell that holds no liquid shows nothing (extrapolated velocity)
    if (liquidDryCut != nullptr && cellOpen != nullptr && !liquidDryCut[idx] && cellOpen[idx] < 1.0f) divergence[idx] = 0.0f;

    const float cx = (i + 0.5f) * dx;
    const float cy = (j + 0.5f) * dx;
    const float cz = (k + 0.5f) * dx;
    float uc, vc, wc;
    velAtDev(cx, cy, cz, u, v, w, fu, fv, fw, nx, ny, nz, dx, uc, vc, wc);
    speed[idx] = sqrtf(uc * uc + vc * vc + wc * wc);
}

// Separable triangular blur {1,2,3,2,1} along one axis, skipping solids.
// Matches the CPU raster so both backends render identically.
__global__ void blurAxisKernel(const float* src, float* dst, const uint8_t* solid,
                               int nx, int ny, int nz, int axis) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int cellCount = nx * ny * nz;
    if (idx >= cellCount) return;
    if (solid[idx]) { dst[idx] = 0.0f; return; }
    int i, j, k;
    decode3(idx, nx, ny, i, j, k);
    // a solid cell ends the taps on its side (water3d_internal::blurTriangular5AxisWalled)
    float acc = 3.0f * src[idx];
    float wsum = 3.0f;
    for (int side = -1; side <= 1; side += 2) {
        for (int step = 1; step <= 2; ++step) {
            int ii = i, jj = j, kk = k;
            if (axis == 0) ii += side * step; else if (axis == 1) jj += side * step; else kk += side * step;
            if (ii < 0 || ii >= nx || jj < 0 || jj >= ny || kk < 0 || kk >= nz) break;
            const int nid = idxCell3D(ii, jj, kk, nx, ny);
            if (solid[nid]) break;
            const float wgt = (float)(3 - step);
            acc += wgt * src[nid];
            wsum += wgt;
        }
    }
    dst[idx] = acc / wsum;
}

// SDF solids: the open volume fraction of each cell (0 in the solid), blurred
// like the display raster (ensureWaterBlurred).
__global__ void openFractionKernel(const float* cellOpen, const uint8_t* solid, float* dst, int count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    dst[idx] = solid[idx] ? 0.0f : cellOpen[idx];
}

// The blurred water volume over the blurred open volume: the water's share of
// the open space around each cell (MACWater3D::rasterizeWaterField).
__global__ void divideOpenKernel(float* water, const float* openBlur, const uint8_t* solid, int count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const float o = openBlur[idx];
    water[idx] = (solid[idx] || o < 1.0e-3f) ? 0.0f : clamp013D(water[idx] / o);
}

// Display raster as half floats for the R16F texture of the viewer.
__global__ void floatToHalfKernel(const float* src, unsigned short* dst, int count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    dst[idx] = __half_as_ushort(__float2half_rn(src[idx]));
}

__global__ void initBoundsKernel(int* bounds, int nx, int ny, int nz) {
    if (threadIdx.x == 0) {
        bounds[0] = nx; bounds[1] = ny; bounds[2] = nz;
        bounds[3] = -1; bounds[4] = -1; bounds[5] = -1;
    }
}

// Inclusive cell bounds of the raster values above the threshold (the
// ray-marcher limits its march to them); block reduction, then atomics.
__global__ void activeBoundsKernel(const float* water, const uint8_t* solid, int nx, int ny, int nz,
                                   float threshold, int* bounds) {
    __shared__ int sMin[3];
    __shared__ int sMax[3];
    if (threadIdx.x == 0) { sMin[0] = nx; sMin[1] = ny; sMin[2] = nz; sMax[0] = sMax[1] = sMax[2] = -1; }
    __syncthreads();
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int cellCount = nx * ny * nz;
    if (idx < cellCount && !solid[idx] && water[idx] > threshold) {
        int i, j, k;
        decode3(idx, nx, ny, i, j, k);
        atomicMin(&sMin[0], i); atomicMin(&sMin[1], j); atomicMin(&sMin[2], k);
        atomicMax(&sMax[0], i); atomicMax(&sMax[1], j); atomicMax(&sMax[2], k);
    }
    __syncthreads();
    if (threadIdx.x == 0 && sMax[0] >= 0) {
        atomicMin(bounds + 0, sMin[0]); atomicMin(bounds + 1, sMin[1]); atomicMin(bounds + 2, sMin[2]);
        atomicMax(bounds + 3, sMax[0]); atomicMax(bounds + 4, sMax[1]); atomicMax(bounds + 5, sMax[2]);
    }
}

__global__ void countLiquidCellsKernel(const uint8_t* liquid, const uint8_t* solid, int count, int* out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    if (liquid[idx] != 0 && solid[idx] == 0) atomicAdd(out, 1);
}

// ---------------------------------------------------------------------------
// Reductions (CUB with a cached temporary buffer).
// ---------------------------------------------------------------------------


bool ensureCubTemp(MACWater3DCudaBackend* b, std::size_t bytes) {
    if (bytes <= b->cubTempBytes && b->d_cubTemp != nullptr) return true;
    freeArray(b->d_cubTemp);
    b->cubTempBytes = 0;
    const std::size_t want = std::max<std::size_t>(bytes, (std::size_t)1 << 20);
    const cudaError_t err = cudaMalloc(&b->d_cubTemp, want);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        b->d_cubTemp = nullptr;
        std::fprintf(stderr, "[water3d CUDA] could not allocate %.1f MB of reduction scratch\n",
                     (double)want / (1024.0 * 1024.0));
        return false;
    }
    b->cubTempBytes = want;
    return true;
}

__global__ void maxAbsAllKernel(const float* a, int count, float* out) {
    __shared__ float shared[kThreads];
    const int tid = threadIdx.x;
    float local = 0.0f;
    for (int idx = blockIdx.x * blockDim.x + tid; idx < count; idx += gridDim.x * blockDim.x) {
        const float v = fabsf(a[idx]);
        local = fmaxf(local, ::isfinite(v) ? v : 0.0f);
    }
    shared[tid] = local;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) shared[tid] = fmaxf(shared[tid], shared[tid + s]);
        __syncthreads();
    }
    if (tid == 0) atomicMax(reinterpret_cast<int*>(out), __float_as_int(shared[0]));
}

// Sums over the live particles for the RMS speed and the energy statistics
// when no step accumulated them (after a parameter change or an injection):
// squared speeds and heights per phase and the highest liquid particle.  In
// single phase every live particle is liquid.
__global__ void particleEnergySumsKernel(DevParticles P, int count, bool twoPhase, DeviceStats* out) {
    __shared__ double sSq[kThreads];
    __shared__ double sY[kThreads];
    __shared__ double sSqA[kThreads];
    __shared__ double sYA[kThreads];
    __shared__ float sMax[kThreads];
    const int tid = threadIdx.x;
    double sq = 0.0, y = 0.0, sqA = 0.0, yA = 0.0;
    float yMax = 0.0f;
    for (int idx = blockIdx.x * blockDim.x + tid; idx < count; idx += gridDim.x * blockDim.x) {
        const float4 p = P.pos[idx];
        if (!devLive(p)) continue;
        const float4 v = P.vel[idx];
        const double s2 = (double)(v.x * v.x + v.y * v.y + v.z * v.z);
        if (twoPhase && devAir(p)) { sqA += s2; yA += (double)p.y; }
        else { sq += s2; y += (double)p.y; yMax = fmaxf(yMax, p.y); }
    }
    sSq[tid] = sq; sY[tid] = y; sSqA[tid] = sqA; sYA[tid] = yA; sMax[tid] = yMax;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sSq[tid] += sSq[tid + s]; sY[tid] += sY[tid + s];
            sSqA[tid] += sSqA[tid + s]; sYA[tid] += sYA[tid + s];
            sMax[tid] = fmaxf(sMax[tid], sMax[tid + s]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(&out->particleSpeedSq, sSq[0]);
        atomicAdd(&out->liquidYSum, sY[0]);
        atomicAdd(&out->airSpeedSq, sSqA[0]);
        atomicAdd(&out->airYSum, sYA[0]);
        atomicMax(reinterpret_cast<int*>(&out->maxLiquidY), __float_as_int(sMax[0]));
    }
}

// Sum of squared face velocities on faces next to liquid, and their count.
__global__ void liquidFaceSpeedSqKernel(const float* field, const uint8_t* liquid, const uint8_t* solid,
                                        int nx, int ny, int nz, int axis, double* sumOut, int* countOut) {
    __shared__ double sSum[kThreads];
    __shared__ int sCnt[kThreads];
    const int tid = threadIdx.x;
    const int sx = (axis == 0) ? nx + 1 : nx;
    const int sy = (axis == 1) ? ny + 1 : ny;
    const int sz = (axis == 2) ? nz + 1 : nz;
    const int count = sx * sy * sz;
    double local = 0.0;
    int cnt = 0;
    for (int idx = blockIdx.x * blockDim.x + tid; idx < count; idx += gridDim.x * blockDim.x) {
        int i, j, k;
        decode3(idx, sx, sy, i, j, k);
        bool adj;
        if (axis == 0) adj = liquidCellDev(liquid, solid, i - 1, j, k, nx, ny, nz) || liquidCellDev(liquid, solid, i, j, k, nx, ny, nz);
        else if (axis == 1) adj = liquidCellDev(liquid, solid, i, j - 1, k, nx, ny, nz) || liquidCellDev(liquid, solid, i, j, k, nx, ny, nz);
        else adj = liquidCellDev(liquid, solid, i, j, k - 1, nx, ny, nz) || liquidCellDev(liquid, solid, i, j, k, nx, ny, nz);
        if (!adj) continue;
        const float a = field[idx];
        local += (double)a * a;
        ++cnt;
    }
    sSum[tid] = local;
    sCnt[tid] = cnt;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) { sSum[tid] += sSum[tid + s]; sCnt[tid] += sCnt[tid + s]; }
        __syncthreads();
    }
    if (tid == 0) { atomicAdd(sumOut, sSum[0]); atomicAdd(countOut, sCnt[0]); }
}

// Debug (W3D_DEBUG_MAXSPEED=1): position of the fastest face and the cell
// types around it, to locate instabilities.
__global__ void argMaxAbsKernel(const float* a, int count, unsigned long long* out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const float v = fabsf(a[idx]);
    if (!::isfinite(v)) return;
    const unsigned long long packed = ((unsigned long long)__float_as_uint(v) << 32) | (unsigned int)idx;
    atomicMax(out, packed);
}

void debugPrintMaxSpeed(MACWater3DCudaBackend* b, const MACWater3D& sim) {
    static const bool enabled = (std::getenv("W3D_DEBUG_MAXSPEED") != nullptr);
    if (!enabled) return;
    const float* fields[3] = {b->d_u, b->d_v, b->d_w};
    const int counts[3] = {b->uCount, b->vCount, b->wCount};
    const char* names[3] = {"u", "v", "w"};
    unsigned long long* d_packed = reinterpret_cast<unsigned long long*>(b->d_scalars);
    std::vector<uint8_t> solid((std::size_t)b->cellCount), liquid((std::size_t)b->cellCount);
    if (cudaMemcpy(solid.data(), b->d_solid, solid.size(), cudaMemcpyDeviceToHost) != cudaSuccess) return;
    if (cudaMemcpy(liquid.data(), b->d_liquid, liquid.size(), cudaMemcpyDeviceToHost) != cudaSuccess) return;
    for (int axis = 0; axis < 3; ++axis) {
        if (cudaMemset(d_packed, 0, sizeof(unsigned long long)) != cudaSuccess) return;
        argMaxAbsKernel<<<gridFor(counts[axis]), kThreads>>>(fields[axis], counts[axis], d_packed);
        unsigned long long packed = 0;
        if (cudaMemcpy(&packed, d_packed, sizeof(packed), cudaMemcpyDeviceToHost) != cudaSuccess) return;
        const unsigned int bits = (unsigned int)(packed >> 32);
        float value = 0.0f;
        std::memcpy(&value, &bits, sizeof(float));
        const int idx = (int)(packed & 0xffffffffu);
        const int sx = (axis == 0) ? b->nx + 1 : b->nx;
        const int sy = (axis == 1) ? b->ny + 1 : b->ny;
        const int k = idx / (sx * sy);
        const int j = (idx - k * sx * sy) / sx;
        const int i = idx - k * sx * sy - j * sx;
        auto cellStr = [&](int ci, int cj, int ck) -> const char* {
            if (ci < 0 || cj < 0 || ck < 0 || ci >= b->nx || cj >= b->ny || ck >= b->nz) return "out";
            const int id = idxCell3D(ci, cj, ck, b->nx, b->ny);
            if (solid[(std::size_t)id]) return "solid";
            return liquid[(std::size_t)id] ? "liquid" : "air";
        };
        int ai = i, aj = j, ak = k;
        if (axis == 0) --ai; else if (axis == 1) --aj; else --ak;
        std::fprintf(stderr, "[maxspeed] step %d t=%.4f %s=%.3f at face (%d,%d,%d): behind=%s ahead=%s | grid %dx%dx%d\n",
                     sim.stepCounter, sim.dt, names[axis], value, i, j, k, cellStr(ai, aj, ak), cellStr(i, j, k),
                     b->nx, b->ny, b->nz);
    }
}

bool exclusiveScanCounts(MACWater3DCudaBackend* b, int n) {
    std::size_t bytes = 0;
    W3D_CUDA_TRY(b, cub::DeviceScan::ExclusiveSum(nullptr, bytes, b->d_cellCounts, b->d_cellOffsets, n));
    if (!ensureCubTemp(b, bytes)) return false;
    bytes = b->cubTempBytes;
    W3D_CUDA_TRY(b, cub::DeviceScan::ExclusiveSum(b->d_cubTemp, bytes, b->d_cellCounts, b->d_cellOffsets, n));
    return true;
}

}  // namespace

namespace {

// ---------------------------------------------------------------------------
// Host-side resource management.
// ---------------------------------------------------------------------------
void destroyLevels(MACWater3DCudaBackend* b) {
    for (MGLevelDevice& L : b->levels) {
        if (L.ownsType) freeArray(L.type);
        if (L.ownsWeights) { freeArray(L.wu); freeArray(L.wv); freeArray(L.ww); }
        if (L.ownsVectors) { freeArray(L.x); freeArray(L.b); freeArray(L.r); }
    }
    b->levels.clear();
}

void unregisterGLTextures(MACWater3DCudaBackend* b) {
#if W3D_HAVE_GL_INTEROP
    if (b->glVolumeRes != nullptr) { (void)cudaGraphicsUnregisterResource(static_cast<cudaGraphicsResource*>(b->glVolumeRes)); b->glVolumeRes = nullptr; }
    if (b->glSolidRes != nullptr) { (void)cudaGraphicsUnregisterResource(static_cast<cudaGraphicsResource*>(b->glSolidRes)); b->glSolidRes = nullptr; }
    (void)cudaGetLastError();
#endif
    b->glVolumeTex = 0;
    b->glSolidTex = 0;
    b->glNx = b->glNy = b->glNz = 0;
}

// Two-phase state (water3d_cuda_twophase.cuh, included further down).
void freeTwoPhaseArrays(MACWater3DCudaBackend* b);
bool uploadTwoPhaseHostFields(MACWater3DCudaBackend* b, const MACWater3D& sim);
bool downloadTwoPhaseHostFields(MACWater3DCudaBackend* b, MACWater3D& sim);
bool removeAirOnDevice(MACWater3DCudaBackend* b);
bool removeAirInLiquidCellsDevice(MACWater3DCudaBackend* b);
bool seedAirAtToggleDevice(MACWater3DCudaBackend* b, int& seeded);

// Bytes per particle slot: two sets of the device arrays (68 bytes each,
// as the host record) plus the two sort keys.
constexpr std::size_t kDevParticleBytes = 4 * sizeof(float4) + sizeof(float);

std::size_t estimateParticleBytes(std::size_t capacity) {
    return capacity * (2 * kDevParticleBytes + 2 * sizeof(int));
}

void freeParticleArrays(DevParticles& P) {
    freeArray(P.pos); freeArray(P.vel); freeArray(P.cA); freeArray(P.cB); freeArray(P.cC);
}

bool allocParticleArrays(DevParticles& P, std::size_t count, const char* what) {
    if (allocArray(P.pos, count, what) && allocArray(P.vel, count, what) &&
        allocArray(P.cA, count, what) && allocArray(P.cB, count, what) && allocArray(P.cC, count, what)) {
        return true;
    }
    freeParticleArrays(P);
    return false;
}

// Device-to-device copy of the first `count` particles.
bool copyParticleArrays(MACWater3DCudaBackend* b, const DevParticles& src, const DevParticles& dst, int count) {
    if (count <= 0) return true;
    const std::size_t n = (std::size_t)count;
    const cudaError_t errs[5] = {
        cudaMemcpy(dst.pos, src.pos, n * sizeof(float4), cudaMemcpyDeviceToDevice),
        cudaMemcpy(dst.vel, src.vel, n * sizeof(float4), cudaMemcpyDeviceToDevice),
        cudaMemcpy(dst.cA, src.cA, n * sizeof(float4), cudaMemcpyDeviceToDevice),
        cudaMemcpy(dst.cB, src.cB, n * sizeof(float4), cudaMemcpyDeviceToDevice),
        cudaMemcpy(dst.cC, src.cC, n * sizeof(float), cudaMemcpyDeviceToDevice)};
    for (cudaError_t e : errs) {
        if (cudaFail(b, e, "particle copy")) return false;
    }
    return true;
}

void destroyBackendArrays(MACWater3DCudaBackend* b) {
    destroyLevels(b);
    unregisterGLTextures(b);
    freeTwoPhaseArrays(b);
    freeArray(b->d_waterHalf); freeArray(b->d_bounds);
    freeArray(b->d_u); freeArray(b->d_v); freeArray(b->d_w);
    freeArray(b->d_uWeight); freeArray(b->d_vWeight); freeArray(b->d_wWeight);
    freeArray(b->d_uPrev); freeArray(b->d_vPrev); freeArray(b->d_wPrev);
    freeArray(b->d_uDelta); freeArray(b->d_vDelta); freeArray(b->d_wDelta);
    freeArray(b->d_uTmp); freeArray(b->d_vTmp); freeArray(b->d_wTmp);
    freeArray(b->d_validU); freeArray(b->d_validV); freeArray(b->d_validW);
    freeArray(b->d_validUTmp); freeArray(b->d_validVTmp); freeArray(b->d_validWTmp);
    freeArray(b->d_viscU); freeArray(b->d_viscV); freeArray(b->d_viscW);
    freeArray(b->d_faceOpenU); freeArray(b->d_faceOpenV); freeArray(b->d_faceOpenW);
    b->hasFaceWeights = false;
    freeArray(b->d_solidPhi); freeArray(b->d_cellOpen); freeArray(b->d_openBlur); freeArray(b->d_openDens);
    b->sdf = false;
    freeArray(b->d_pressure); freeArray(b->d_rhs); freeArray(b->d_water);
    freeArray(b->d_sparseOut); freeArray(b->d_sparseCount); b->sparseCap = 0;
    freeArray(b->d_divergence); freeArray(b->d_speed); freeArray(b->d_mass); freeArray(b->d_blurTmp);
    freeArray(b->d_densA); freeArray(b->d_densB); freeArray(b->d_densityTarget); freeArray(b->d_rho);
    b->massValid = false;
    b->waterBlurPending = false;
    freeArray(b->d_cgR); freeArray(b->d_cgZ); freeArray(b->d_cgD); freeArray(b->d_cgQ); freeArray(b->d_mgR0);
    freeArray(b->d_liquid); freeArray(b->d_liquidTmp); freeArray(b->d_solid); freeArray(b->d_solidUser);
    freeArray(b->d_region); freeArray(b->d_relaxMask); freeArray(b->d_type0);
    freeArray(b->d_faceHeld); freeArray(b->d_relaxMaskDilated); freeArray(b->d_relaxCells);
    freeArray(b->d_pcg); freeArray(b->d_stats); freeArray(b->d_levelPack); freeArray(b->d_fluidList);
    freeArray(b->d_emFace); freeArray(b->d_emFaceVal); freeArray(b->d_emSrc); freeArray(b->d_emSrcVal);
    freeArray(b->d_emVisc); freeArray(b->d_emViscVal);
    b->emFaceCount = b->emFaceCap = b->emSrcCount = b->emSrcCap = b->emViscCount = b->emViscCap = 0;
    b->emVersion = 0xFFFFFFFFu;
    b->fluidRedCount = 0;
    b->fluidBlackCount = 0;
    b->levelPackValid = false;
    b->fusedFirstLevel = -1;
    b->appendedSinceBin = 0;
    b->relaxPending = false;
    freeArray(b->d_cellCounts); freeArray(b->d_cellOffsets);
    freeArray(b->d_binCountL); freeArray(b->d_binCountA); freeArray(b->d_binKillL); freeArray(b->d_binKillA); freeArray(b->d_reseedPlan);
    b->binLiquidTotal = 0;
    b->binAirTotal = 0;
    freeParticleArrays(b->d_particles); freeParticleArrays(b->d_particlesAlt);
    freeArray(b->d_particleCell); freeArray(b->d_particleRank);
    freeArray(b->d_counters);
    freeArray(b->d_scalars);
    freeArray(b->d_cubTemp);
    b->cubTempBytes = 0;
    b->particleCapacity = 0;
    b->particleCount = 0;
    b->allocated = false;
}

std::size_t estimateGridBytes(int nx, int ny, int nz) {
    const std::size_t cells = (std::size_t)nx * ny * nz;
    const std::size_t faces = (std::size_t)(nx + 1) * ny * nz + (std::size_t)nx * (ny + 1) * nz + (std::size_t)nx * ny * (nz + 1);
    std::size_t bytes = 0;
    bytes += faces * sizeof(float) * 5;            // u, weight, prev, delta, tmp
    bytes += faces * sizeof(uint8_t) * 4;          // valid, validTmp, visc, held
    bytes += cells * sizeof(float) * 14;           // pressure, rhs, water, div, speed, mass, blur, cg x4, mgR0, density target, rho
    bytes += cells * sizeof(float2) * 2;           // density projection blur ping-pong
    bytes += cells * sizeof(uint8_t) * 8;          // liquid x2, solid x2, region, relax mask x2, type0
    bytes += (cells + 1) * sizeof(int) * 4;        // counts, offsets, relax cell list, fluid cell list
    bytes += cells * sizeof(float) * 3 / 7 * 4;    // coarser levels (x, b, r, type) ~ 1/7 of the fine level
    return bytes;
}


bool ensureEvents(MACWater3DCudaBackend* b) {
    if (b->eventsCreated) return true;
    for (int e = 0; e < kNumEvents; ++e) {
        W3D_CUDA_TRY(b, cudaEventCreate(&b->events[e]));
    }
    b->eventsCreated = true;
    return true;
}

// Grows the particle buffers geometrically.  Returns false (keeping the old
// buffers) when the device has no room; callers then cap their spawn counts.
bool ensureParticleCapacity(MACWater3DCudaBackend* b, int requested) {
    if (requested <= b->particleCapacity) return true;
    int limit = (b->params.maxParticles > 0) ? b->params.maxParticles : (INT_MAX / 4);
    limit = std::max(limit, 1024);
    long long grow = std::max<long long>((long long)requested, (long long)b->particleCapacity * 3 / 2);
    grow = std::max<long long>(grow, 65536);
    int newCapacity = (int)std::min<long long>(grow, (long long)limit);
    if (newCapacity < requested) newCapacity = std::min(requested, limit);
    static const bool debugCapacity = (std::getenv("W3D_DEBUG_CAPACITY") != nullptr);
    if (debugCapacity) {
        std::fprintf(stderr, "[water3d CUDA] ensureParticleCapacity: requested %d, capacity %d, maxParticles %d -> new %d\n",
                     requested, b->particleCapacity, limit, newCapacity);
    }
    if (newCapacity <= b->particleCapacity) return false;

    std::size_t freeBytes = 0, totalBytes = 0;
    if (cudaMemGetInfo(&freeBytes, &totalBytes) == cudaSuccess) {
        const std::size_t need = estimateParticleBytes((std::size_t)newCapacity) + ((std::size_t)96 << 20);
        if (need > freeBytes) {
            // Try the exact request before giving up.
            const std::size_t needExact = estimateParticleBytes((std::size_t)requested) + ((std::size_t)96 << 20);
            if (needExact > freeBytes) {
                if (!b->warnedCapacity) {
                    std::fprintf(stderr, "[water3d CUDA] particle buffer growth to %d refused (%.1f MB needed, %.1f MB free); capping particle count.\n",
                                 requested, (double)needExact / (1024.0 * 1024.0), (double)freeBytes / (1024.0 * 1024.0));
                    b->warnedCapacity = true;
                }
                return false;
            }
            newCapacity = requested;
        }
    }

    DevParticles newA, newB;
    int* newCell = nullptr;
    int* newRank = nullptr;
    if (!allocParticleArrays(newA, (std::size_t)newCapacity, "particles") ||
        !allocParticleArrays(newB, (std::size_t)newCapacity, "particle sort buffer") ||
        !allocArray(newCell, (std::size_t)newCapacity, "particle cell ids") ||
        !allocArray(newRank, (std::size_t)newCapacity, "particle ranks")) {
        freeParticleArrays(newA); freeParticleArrays(newB); freeArray(newCell); freeArray(newRank);
        if (!b->warnedCapacity) {
            std::fprintf(stderr, "[water3d CUDA] particle buffer growth failed; capping particle count at %d.\n", b->particleCapacity);
            b->warnedCapacity = true;
        }
        return false;
    }
    if (b->d_particles.pos != nullptr && b->particleCount > 0) {
        // The sort keys travel too: the two-phase reseeding grows the buffers
        // after the transfer ranked the particles and before the sort.
        const std::size_t n = (std::size_t)b->particleCount;
        if (!copyParticleArrays(b, b->d_particles, newA, b->particleCount) ||
            cudaFail(b, cudaMemcpy(newCell, b->d_particleCell, n * sizeof(int), cudaMemcpyDeviceToDevice), "particle key copy") ||
            cudaFail(b, cudaMemcpy(newRank, b->d_particleRank, n * sizeof(int), cudaMemcpyDeviceToDevice), "particle key copy")) {
            freeParticleArrays(newA); freeParticleArrays(newB); freeArray(newCell); freeArray(newRank);
            return false;
        }
    }
    freeParticleArrays(b->d_particles); freeParticleArrays(b->d_particlesAlt);
    freeArray(b->d_particleCell); freeArray(b->d_particleRank);
    b->d_particles = newA;
    b->d_particlesAlt = newB;
    b->d_particleCell = newCell;
    b->d_particleRank = newRank;
    b->particleCapacity = newCapacity;
    b->memInfoCountdown = 0;   // the memory readout refreshes on the next step
    return true;
}

bool buildLevels(MACWater3DCudaBackend* b) {
    destroyLevels(b);
    MGLevelDevice L0;
    L0.nx = b->nx; L0.ny = b->ny; L0.nz = b->nz;
    L0.invDx2 = 1.0f / std::max(1e-12f, b->dx * b->dx);
    L0.type = b->d_type0;
    L0.wu = b->d_faceOpenU; L0.wv = b->d_faceOpenV; L0.ww = b->d_faceOpenW;
    L0.x = b->d_cgZ; L0.b = b->d_cgR; L0.r = b->d_mgR0;
    b->levels.push_back(L0);

    while ((int)b->levels.size() < kMaxMGLevels) {
        const MGLevelDevice& F = b->levels.back();
        if (F.nx <= 4 || F.ny <= 4 || F.nz <= 4) break;
        const int cnx = std::max(2, (F.nx + 1) / 2);
        const int cny = std::max(2, (F.ny + 1) / 2);
        const int cnz = std::max(2, (F.nz + 1) / 2);
        if (cnx == F.nx && cny == F.ny && cnz == F.nz) break;

        MGLevelDevice C;
        C.nx = cnx; C.ny = cny; C.nz = cnz;
        C.invDx2 = F.invDx2 * 0.25f;
        const std::size_t cells = (std::size_t)cnx * cny * cnz;
        if (!allocArray(C.type, cells, "mg cell types") ||
            !allocArray(C.x, cells, "mg x") || !allocArray(C.b, cells, "mg b") || !allocArray(C.r, cells, "mg r")) {
            freeArray(C.type); freeArray(C.x); freeArray(C.b); freeArray(C.r);
            return false;
        }
        C.ownsType = true;
        C.ownsVectors = true;
        if (b->hasFaceWeights) {
            if (!allocArray(C.wu, (std::size_t)(cnx + 1) * cny * cnz, "mg face weights u") ||
                !allocArray(C.wv, (std::size_t)cnx * (cny + 1) * cnz, "mg face weights v") ||
                !allocArray(C.ww, (std::size_t)cnx * cny * (cnz + 1), "mg face weights w")) {
                freeArray(C.wu); freeArray(C.wv); freeArray(C.ww);
                freeArray(C.type); freeArray(C.x); freeArray(C.b); freeArray(C.r);
                return false;
            }
            C.ownsWeights = true;
        }
        b->levels.push_back(C);
    }
    // First level small enough for the fused single-block V-cycle (every
    // level below it is smaller still).
    b->fusedFirstLevel = -1;
    const cudaError_t attrErr = cudaFuncSetAttribute(mgFusedVCycleKernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                     (int)kFusedDynamicSharedBytes);
    if (attrErr != cudaSuccess) {
        (void)cudaGetLastError();   // no fused coarse solve on this device: launched levels instead
    } else {
        for (std::size_t lev = 0; lev < b->levels.size(); ++lev) {
            const MGLevelDevice& L = b->levels[lev];
            if (L.nx * L.ny * L.nz <= kFusedMaxCells) { b->fusedFirstLevel = (int)lev; break; }
        }
    }
    b->levelPackValid = false;
    return true;
}

bool ensureAllocatedForSim(MACWater3DCudaBackend* b, const MACWater3D& sim) {
    const int cellCount = std::max(1, sim.nx * sim.ny * sim.nz);
    const int uCount = std::max(1, (sim.nx + 1) * sim.ny * sim.nz);
    const int vCount = std::max(1, sim.nx * (sim.ny + 1) * sim.nz);
    const int wCount = std::max(1, sim.nx * sim.ny * (sim.nz + 1));

    const bool dimsChanged = !b->allocated ||
        b->nx != sim.nx || b->ny != sim.ny || b->nz != sim.nz ||
        b->cellCount != cellCount || b->uCount != uCount || b->vCount != vCount || b->wCount != wCount;
    if (!dimsChanged) return true;

    destroyBackendArrays(b);
    b->nx = sim.nx; b->ny = sim.ny; b->nz = sim.nz;
    b->dx = sim.dx; b->dt = sim.dt;
    takeParams(b, sim);
    b->openTop = sim.params.openTop;
    b->cellCount = cellCount;
    b->uCount = uCount; b->vCount = vCount; b->wCount = wCount;
    b->warnedCapacity = false;

    // Refuse grids that cannot fit instead of letting cudaMalloc fail midway.
    std::size_t freeBytes = 0, totalBytes = 0;
    if (cudaMemGetInfo(&freeBytes, &totalBytes) == cudaSuccess) {
        const std::size_t need = estimateGridBytes(sim.nx, sim.ny, sim.nz) +
                                 estimateParticleBytes(std::max<std::size_t>(sim.particles.size(), 65536)) +
                                 ((std::size_t)128 << 20);
        if (need > freeBytes) {
            std::fprintf(stderr, "[water3d CUDA] grid %dx%dx%d needs about %.0f MB of device memory but only %.0f MB is free; using the CPU backend for this grid.\n",
                         sim.nx, sim.ny, sim.nz, (double)need / (1024.0 * 1024.0), (double)freeBytes / (1024.0 * 1024.0));
            return false;
        }
    }

    bool ok = true;
    ok = ok && allocArray(b->d_u, uCount, "u") && allocArray(b->d_v, vCount, "v") && allocArray(b->d_w, wCount, "w");
    ok = ok && allocArray(b->d_uWeight, uCount, "uWeight") && allocArray(b->d_vWeight, vCount, "vWeight") && allocArray(b->d_wWeight, wCount, "wWeight");
    ok = ok && allocArray(b->d_uPrev, uCount, "uPrev") && allocArray(b->d_vPrev, vCount, "vPrev") && allocArray(b->d_wPrev, wCount, "wPrev");
    ok = ok && allocArray(b->d_uDelta, uCount, "uDelta") && allocArray(b->d_vDelta, vCount, "vDelta") && allocArray(b->d_wDelta, wCount, "wDelta");
    ok = ok && allocArray(b->d_uTmp, uCount, "uTmp") && allocArray(b->d_vTmp, vCount, "vTmp") && allocArray(b->d_wTmp, wCount, "wTmp");
    ok = ok && allocArray(b->d_validU, uCount, "validU") && allocArray(b->d_validV, vCount, "validV") && allocArray(b->d_validW, wCount, "validW");
    ok = ok && allocArray(b->d_validUTmp, uCount, "validUTmp") && allocArray(b->d_validVTmp, vCount, "validVTmp") && allocArray(b->d_validWTmp, wCount, "validWTmp");
    ok = ok && allocArray(b->d_viscU, uCount, "viscU") && allocArray(b->d_viscV, vCount, "viscV") && allocArray(b->d_viscW, wCount, "viscW");
    ok = ok && allocArray(b->d_pressure, cellCount, "pressure") && allocArray(b->d_rhs, cellCount, "rhs");
    ok = ok && allocArray(b->d_water, cellCount, "water") && allocArray(b->d_divergence, cellCount, "divergence");
    ok = ok && allocArray(b->d_speed, cellCount, "speed") && allocArray(b->d_mass, cellCount, "mass") && allocArray(b->d_blurTmp, cellCount, "blur");
    ok = ok && allocArray(b->d_densA, cellCount, "density a") && allocArray(b->d_densB, cellCount, "density b");
    ok = ok && allocArray(b->d_densityTarget, cellCount, "density target") && allocArray(b->d_rho, cellCount, "liquid fraction");
    ok = ok && allocArray(b->d_cgR, cellCount, "cg r") && allocArray(b->d_cgZ, cellCount, "cg z");
    ok = ok && allocArray(b->d_cgD, cellCount, "cg d") && allocArray(b->d_cgQ, cellCount, "cg q") && allocArray(b->d_mgR0, cellCount, "mg r0");
    ok = ok && allocArray(b->d_liquid, cellCount, "liquid") && allocArray(b->d_liquidTmp, cellCount, "liquidTmp");
    ok = ok && allocArray(b->d_solid, cellCount, "solid") && allocArray(b->d_solidUser, cellCount, "solidUser");
    ok = ok && allocArray(b->d_region, cellCount, "region") && allocArray(b->d_type0, cellCount, "cell types");
    ok = ok && allocArray(b->d_relaxMask, cellCount, "relax mask");
    ok = ok && allocArray(b->d_relaxMaskDilated, cellCount, "relax mask dilated") && allocArray(b->d_relaxCells, cellCount, "relax cells");
    ok = ok && allocArray(b->d_faceHeld, (std::size_t)uCount + (std::size_t)vCount + (std::size_t)wCount, "held faces");
    ok = ok && allocArray(b->d_pcg, 1, "pcg scalars") && allocArray(b->d_stats, 1, "stats") && allocArray(b->d_levelPack, kMaxMGLevels, "level pack");
    ok = ok && allocArray(b->d_fluidList, cellCount, "fluid cell list");
    ok = ok && allocArray(b->d_cellCounts, (std::size_t)cellCount + 1, "cell counts") && allocArray(b->d_cellOffsets, (std::size_t)cellCount + 1, "cell offsets");
    ok = ok && allocArray(b->d_binCountL, cellCount, "liquid counts") && allocArray(b->d_binCountA, cellCount, "air counts");
    ok = ok && allocArray(b->d_binKillL, cellCount, "liquid thinning") && allocArray(b->d_binKillA, cellCount, "air thinning");
    ok = ok && allocArray(b->d_reseedPlan, cellCount, "reseed plan");
    ok = ok && allocArray(b->d_counters, kNumCounters, "counters") && allocArray(b->d_scalars, 4, "scalars");
    if (!ok) {
        destroyBackendArrays(b);
        return false;
    }
    if (cudaFail(b, cudaMemset(b->d_cellCounts, 0, ((std::size_t)cellCount + 1) * sizeof(int)), "count reset") ||
        cudaFail(b, cudaMemset(b->d_binCountL, 0, (std::size_t)cellCount * sizeof(int)), "count reset") ||
        cudaFail(b, cudaMemset(b->d_binCountA, 0, (std::size_t)cellCount * sizeof(int)), "count reset")) {
        destroyBackendArrays(b);
        return false;
    }
    if (!ensureEvents(b)) { destroyBackendArrays(b); return false; }
    if (!buildLevels(b)) { destroyBackendArrays(b); return false; }
    b->allocated = true;

    if (cudaFail(b, cudaMemset(b->d_counters, 0, kNumCounters * sizeof(int)), "counter reset")) { destroyBackendArrays(b); return false; }
    if (cudaFail(b, cudaMemset(b->d_densityTarget, 0, (std::size_t)cellCount * sizeof(float)), "density target reset")) { destroyBackendArrays(b); return false; }
    if (cudaFail(b, cudaMemset(b->d_relaxMask, 0, (std::size_t)cellCount), "relax mask reset")) { destroyBackendArrays(b); return false; }
    if (cudaFail(b, cudaMemset(b->d_stats, 0, sizeof(DeviceStats)), "stats reset")) { destroyBackendArrays(b); return false; }
    if (cudaFail(b, cudaMemset(b->d_pcg, 0, sizeof(PcgScalars)), "pcg reset")) { destroyBackendArrays(b); return false; }
    b->relaxPending = false;
    b->waterBlurPending = false;
    b->appendedSinceBin = 0;
    b->memInfoCountdown = 0;
    const int initialCapacity = (int)std::min<std::size_t>(
        std::max<std::size_t>(sim.particles.size() + 65536, (std::size_t)cellCount / 8 + 65536),
        (std::size_t)INT_MAX / 4);
    if (!ensureParticleCapacity(b, std::max(1024, initialCapacity))) {
        if (!ensureParticleCapacity(b, std::max(1024, (int)sim.particles.size()))) {
            destroyBackendArrays(b);
            return false;
        }
    }
    return true;
}

// Uploads (coefficient-mapped) cut-face weights, or drops them when all faces
// are open.  Rebuilds the multigrid hierarchy because its weight buffers depend
// on it.
// SDF solids: the node SDF and the cell fractions (freed without them).
bool uploadSdfFields(MACWater3DCudaBackend* b, const MACWater3D& sim) {
    const bool want = sim.hasSdfSolids() && !sim.solidNodePhi().empty() && !sim.cellOpenFractions().empty();
    b->sdfPush = !sim.solidTest.noPush;
    b->sdfPath = !sim.solidTest.noPath;
    b->sdfConstrain = !sim.solidTest.noConstraint;
    b->liquidExtend = !sim.solidTest.noLiquidExtend;
    b->bumpSolidGuard = !sim.solidTest.bumpThroughWalls;
    b->plainDivergenceField = sim.solidTest.plainDivergenceField;
    if (!want) {
        freeArray(b->d_solidPhi); freeArray(b->d_cellOpen); freeArray(b->d_openBlur); freeArray(b->d_openDens);
        b->sdf = false;
        return true;
    }
    const std::size_t nodes = (std::size_t)(b->nx + 1) * (b->ny + 1) * (b->nz + 1);
    if (sim.solidNodePhi().size() != nodes || sim.cellOpenFractions().size() != (std::size_t)b->cellCount) return false;
    if (b->d_solidPhi == nullptr && !allocArray(b->d_solidPhi, nodes, "solid SDF")) return false;
    if (b->d_cellOpen == nullptr && !allocArray(b->d_cellOpen, (std::size_t)b->cellCount, "cell open fractions")) return false;
    if (b->d_openDens == nullptr && !allocArray(b->d_openDens, (std::size_t)b->cellCount, "open volume, density blur")) return false;
    W3D_CUDA_TRY(b, cudaMemcpy(b->d_solidPhi, sim.solidNodePhi().data(), nodes * sizeof(float), cudaMemcpyHostToDevice));
    W3D_CUDA_TRY(b, cudaMemcpy(b->d_cellOpen, sim.cellOpenFractions().data(), (std::size_t)b->cellCount * sizeof(float), cudaMemcpyHostToDevice));
    b->sdf = true;
    return true;
}

bool uploadFaceWeights(MACWater3DCudaBackend* b, const MACWater3D& sim) {
    const bool wantWeights = sim.hasPartialFaces();
    if (!wantWeights) {
        freeArray(b->d_solidPhi); freeArray(b->d_cellOpen); freeArray(b->d_openBlur); freeArray(b->d_openDens);
        b->sdf = false;
        if (b->hasFaceWeights) {
            freeArray(b->d_faceOpenU); freeArray(b->d_faceOpenV); freeArray(b->d_faceOpenW);
            b->hasFaceWeights = false;
            if (!buildLevels(b)) return false;
        }
        return true;
    }
    if (!b->hasFaceWeights) {
        if (!allocArray(b->d_faceOpenU, b->uCount, "face weights u") ||
            !allocArray(b->d_faceOpenV, b->vCount, "face weights v") ||
            !allocArray(b->d_faceOpenW, b->wCount, "face weights w")) {
            freeArray(b->d_faceOpenU); freeArray(b->d_faceOpenV); freeArray(b->d_faceOpenW);
            return false;
        }
        b->hasFaceWeights = true;
        if (!buildLevels(b)) return false;
    }
    std::vector<float> mapped;
    auto uploadMapped = [&](const std::vector<float>& raw, float* dst, int count) -> bool {
        mapped.resize((std::size_t)count);
        for (int i = 0; i < count; ++i) {
            mapped[(std::size_t)i] = ((std::size_t)i < raw.size()) ? water3d_internal::faceOpenCoeff(raw[(std::size_t)i]) : 1.0f;
        }
        W3D_CUDA_TRY(b, cudaMemcpy(dst, mapped.data(), (std::size_t)count * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    };
    if (!uploadMapped(sim.faceOpenU(), b->d_faceOpenU, b->uCount)) return false;
    if (!uploadMapped(sim.faceOpenV(), b->d_faceOpenV, b->vCount)) return false;
    if (!uploadMapped(sim.faceOpenW(), b->d_faceOpenW, b->wCount)) return false;
    return uploadSdfFields(b, sim);
}

// Host records -> the device arrays, into the slots [base, base + count).
bool uploadParticleRange(MACWater3DCudaBackend* b, int base, const MACWater3D::Particle* src, int count) {
    if (count <= 0) return true;
    const std::size_t n = (std::size_t)count;
    std::vector<float4> pos(n), vel(n), cA(n), cB(n);
    std::vector<float> cC(n);
    for (std::size_t i = 0; i < n; ++i) {
        const MACWater3D::Particle& p = src[i];
        pos[i] = make_float4(p.x, p.y, p.z, devPhaseTag(p));
        vel[i] = make_float4(p.u, p.v, p.w, p.age);
        cA[i] = make_float4(p.c00, p.c01, p.c02, p.c10);
        cB[i] = make_float4(p.c11, p.c12, p.c20, p.c21);
        cC[i] = p.c22;
    }
    W3D_CUDA_TRY(b, cudaMemcpy(b->d_particles.pos + base, pos.data(), n * sizeof(float4), cudaMemcpyHostToDevice));
    W3D_CUDA_TRY(b, cudaMemcpy(b->d_particles.vel + base, vel.data(), n * sizeof(float4), cudaMemcpyHostToDevice));
    W3D_CUDA_TRY(b, cudaMemcpy(b->d_particles.cA + base, cA.data(), n * sizeof(float4), cudaMemcpyHostToDevice));
    W3D_CUDA_TRY(b, cudaMemcpy(b->d_particles.cB + base, cB.data(), n * sizeof(float4), cudaMemcpyHostToDevice));
    W3D_CUDA_TRY(b, cudaMemcpy(b->d_particles.cC + base, cC.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    return true;
}

bool uploadHostStateToDevice(MACWater3DCudaBackend* b, const MACWater3D& sim) {
    b->dx = sim.dx;
    b->dt = sim.dt;
    takeParams(b, sim);
    b->openTop = sim.params.openTop;
    if (!ensureAllocatedForSim(b, sim)) return false;
    if (!uploadFaceWeights(b, sim)) return false;
    if (!ensureParticleCapacity(b, std::max((int)sim.particles.size(), 1))) return false;

    W3D_CUDA_TRY(b, cudaMemcpy(b->d_u, sim.u.data(), (std::size_t)b->uCount * sizeof(float), cudaMemcpyHostToDevice));
    W3D_CUDA_TRY(b, cudaMemcpy(b->d_v, sim.v.data(), (std::size_t)b->vCount * sizeof(float), cudaMemcpyHostToDevice));
    W3D_CUDA_TRY(b, cudaMemcpy(b->d_w, sim.w.data(), (std::size_t)b->wCount * sizeof(float), cudaMemcpyHostToDevice));
    W3D_CUDA_TRY(b, cudaMemcpy(b->d_pressure, sim.pressure.data(), (std::size_t)b->cellCount * sizeof(float), cudaMemcpyHostToDevice));
    W3D_CUDA_TRY(b, cudaMemcpy(b->d_rhs, sim.rhs.data(), (std::size_t)b->cellCount * sizeof(float), cudaMemcpyHostToDevice));
    W3D_CUDA_TRY(b, cudaMemcpy(b->d_water, sim.water.data(), (std::size_t)b->cellCount * sizeof(float), cudaMemcpyHostToDevice));
    W3D_CUDA_TRY(b, cudaMemcpy(b->d_divergence, sim.divergence.data(), (std::size_t)b->cellCount * sizeof(float), cudaMemcpyHostToDevice));
    W3D_CUDA_TRY(b, cudaMemcpy(b->d_speed, sim.speed.data(), (std::size_t)b->cellCount * sizeof(float), cudaMemcpyHostToDevice));
    W3D_CUDA_TRY(b, cudaMemcpy(b->d_liquid, sim.liquid.data(), (std::size_t)b->cellCount * sizeof(uint8_t), cudaMemcpyHostToDevice));
    W3D_CUDA_TRY(b, cudaMemcpy(b->d_solid, sim.solid.data(), (std::size_t)b->cellCount * sizeof(uint8_t), cudaMemcpyHostToDevice));
    W3D_CUDA_TRY(b, cudaMemcpy(b->d_solidUser, sim.deviceSolidMask().data(), (std::size_t)b->cellCount * sizeof(uint8_t), cudaMemcpyHostToDevice));
    W3D_CUDA_TRY(b, cudaMemset(b->d_cellCounts, 0, ((std::size_t)b->cellCount + 1) * sizeof(int)));

    const int particleCount = (int)std::min<std::size_t>(sim.particles.size(), (std::size_t)b->particleCapacity);
    b->particleCount = particleCount;
    b->massValid = false;
    b->waterBlurPending = false;
    b->appendedSinceBin = particleCount;
    if (!uploadParticleRange(b, 0, sim.particles.data(), particleCount)) return false;
    if (!uploadTwoPhaseHostFields(b, sim)) return false;
    return true;
}

bool downloadParticlesToHost(MACWater3DCudaBackend* b, MACWater3D& sim);
bool ensureWaterBlurred(MACWater3DCudaBackend* b);

bool downloadDeviceStateToHost(MACWater3DCudaBackend* b, MACWater3D& sim) {
    if (!ensureWaterBlurred(b)) return false;
    W3D_CUDA_TRY(b, cudaMemcpy(sim.u.data(), b->d_u, (std::size_t)b->uCount * sizeof(float), cudaMemcpyDeviceToHost));
    W3D_CUDA_TRY(b, cudaMemcpy(sim.v.data(), b->d_v, (std::size_t)b->vCount * sizeof(float), cudaMemcpyDeviceToHost));
    W3D_CUDA_TRY(b, cudaMemcpy(sim.w.data(), b->d_w, (std::size_t)b->wCount * sizeof(float), cudaMemcpyDeviceToHost));
    W3D_CUDA_TRY(b, cudaMemcpy(sim.pressure.data(), b->d_pressure, (std::size_t)b->cellCount * sizeof(float), cudaMemcpyDeviceToHost));
    W3D_CUDA_TRY(b, cudaMemcpy(sim.rhs.data(), b->d_rhs, (std::size_t)b->cellCount * sizeof(float), cudaMemcpyDeviceToHost));
    W3D_CUDA_TRY(b, cudaMemcpy(sim.water.data(), b->d_water, (std::size_t)b->cellCount * sizeof(float), cudaMemcpyDeviceToHost));
    W3D_CUDA_TRY(b, cudaMemcpy(sim.divergence.data(), b->d_divergence, (std::size_t)b->cellCount * sizeof(float), cudaMemcpyDeviceToHost));
    W3D_CUDA_TRY(b, cudaMemcpy(sim.speed.data(), b->d_speed, (std::size_t)b->cellCount * sizeof(float), cudaMemcpyDeviceToHost));
    W3D_CUDA_TRY(b, cudaMemcpy(sim.liquid.data(), b->d_liquid, (std::size_t)b->cellCount * sizeof(uint8_t), cudaMemcpyDeviceToHost));
    W3D_CUDA_TRY(b, cudaMemcpy(sim.solid.data(), b->d_solid, (std::size_t)b->cellCount * sizeof(uint8_t), cudaMemcpyDeviceToHost));
    if (!downloadTwoPhaseHostFields(b, sim)) return false;
    return downloadParticlesToHost(b, sim);
}

bool downloadVolumeStateToHost(MACWater3DCudaBackend* b, MACWater3D& sim) {
    if (!ensureWaterBlurred(b)) return false;
    W3D_CUDA_TRY(b, cudaMemcpy(sim.water.data(), b->d_water, (std::size_t)b->cellCount * sizeof(float), cudaMemcpyDeviceToHost));
    W3D_CUDA_TRY(b, cudaMemcpy(sim.solid.data(), b->d_solid, (std::size_t)b->cellCount * sizeof(uint8_t), cudaMemcpyDeviceToHost));
    return true;
}

bool downloadPressureStateToHost(MACWater3DCudaBackend* b, MACWater3D& sim) {
    W3D_CUDA_TRY(b, cudaMemcpy(sim.pressure.data(), b->d_pressure, (std::size_t)b->cellCount * sizeof(float), cudaMemcpyDeviceToHost));
    W3D_CUDA_TRY(b, cudaMemcpy(sim.rhs.data(), b->d_rhs, (std::size_t)b->cellCount * sizeof(float), cudaMemcpyDeviceToHost));
    W3D_CUDA_TRY(b, cudaMemcpy(sim.solid.data(), b->d_solid, (std::size_t)b->cellCount * sizeof(uint8_t), cudaMemcpyDeviceToHost));
    return true;
}

bool downloadDerivedStateToHost(MACWater3DCudaBackend* b, MACWater3D& sim) {
    W3D_CUDA_TRY(b, cudaMemcpy(sim.divergence.data(), b->d_divergence, (std::size_t)b->cellCount * sizeof(float), cudaMemcpyDeviceToHost));
    W3D_CUDA_TRY(b, cudaMemcpy(sim.speed.data(), b->d_speed, (std::size_t)b->cellCount * sizeof(float), cudaMemcpyDeviceToHost));
    W3D_CUDA_TRY(b, cudaMemcpy(sim.solid.data(), b->d_solid, (std::size_t)b->cellCount * sizeof(uint8_t), cudaMemcpyDeviceToHost));
    return true;
}

// Downloads live particles only (dead ones are filtered on the host) and
// rebuilds the host records from the device arrays.
bool downloadParticlesToHost(MACWater3DCudaBackend* b, MACWater3D& sim) {
    const std::size_t n = (std::size_t)std::max(0, b->particleCount);
    sim.particles.clear();
    if (n > 0) {
        std::vector<float4> pos(n), vel(n), cA(n), cB(n);
        std::vector<float> cC(n);
        W3D_CUDA_TRY(b, cudaMemcpy(pos.data(), b->d_particles.pos, n * sizeof(float4), cudaMemcpyDeviceToHost));
        W3D_CUDA_TRY(b, cudaMemcpy(vel.data(), b->d_particles.vel, n * sizeof(float4), cudaMemcpyDeviceToHost));
        W3D_CUDA_TRY(b, cudaMemcpy(cA.data(), b->d_particles.cA, n * sizeof(float4), cudaMemcpyDeviceToHost));
        W3D_CUDA_TRY(b, cudaMemcpy(cB.data(), b->d_particles.cB, n * sizeof(float4), cudaMemcpyDeviceToHost));
        W3D_CUDA_TRY(b, cudaMemcpy(cC.data(), b->d_particles.cC, n * sizeof(float), cudaMemcpyDeviceToHost));
        sim.particles.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            if (pos[i].w < 0.0f) continue;
            MACWater3D::Particle p;
            p.x = pos[i].x; p.y = pos[i].y; p.z = pos[i].z;
            p.u = vel[i].x; p.v = vel[i].y; p.w = vel[i].z;
            p.age = vel[i].w;
            p.c00 = cA[i].x; p.c01 = cA[i].y; p.c02 = cA[i].z; p.c10 = cA[i].w;
            p.c11 = cB[i].x; p.c12 = cB[i].y; p.c20 = cB[i].z; p.c21 = cB[i].w;
            p.c22 = cC[i];
            p.phase = (pos[i].w > 0.5f) ? MACWater3D::kPhaseAir : MACWater3D::kPhaseLiquid;
            sim.particles.push_back(p);
        }
    }
    // The injected mass counts the liquid only (two-phase: the air is not mass).
    std::size_t liquidCount = sim.particles.size();
    if (sim.params.twoPhase) {
        liquidCount = 0;
        for (const MACWater3D::Particle& p : sim.particles) if (p.phase != MACWater3D::kPhaseAir) ++liquidCount;
    }
    sim.targetMass = (float)liquidCount;
    if (sim.desiredMass < 0.0f && sim.targetMass > 0.0f) {
        sim.desiredMass = sim.targetMass;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Step building blocks.
// ---------------------------------------------------------------------------
int faceTotal(const MACWater3DCudaBackend* b) { return b->uCount + b->vCount + b->wCount; }

// Face classification for the step (buildFaceHeldKernel); must follow
// launchRebuildSolids and any face-weight change.
void launchBuildFaceHeld(MACWater3DCudaBackend* b) {
    buildFaceHeldKernel<<<gridFor(faceTotal(b)), kThreads>>>(
        b->d_solid, b->d_faceOpenU, b->d_faceOpenV, b->d_faceOpenW, b->d_faceHeld,
        b->nx, b->ny, b->nz, b->openTop, b->params.freeSlipWalls, !b->sdf);
}

// Inflow faces of the emitters on any MAC field triple (after the zeroing).
// SDF solids: closed faces get the tangential part of the extrapolated
// velocity (copies in the Tmp fields, free after the extrapolation).
bool launchConstrainSolidFaces(MACWater3DCudaBackend* b, float* u, float* v, float* w) {
    if (!b->sdf) return true;
    W3D_CUDA_TRY(b, cudaMemcpyAsync(b->d_uTmp, u, (std::size_t)b->uCount * sizeof(float), cudaMemcpyDeviceToDevice));
    W3D_CUDA_TRY(b, cudaMemcpyAsync(b->d_vTmp, v, (std::size_t)b->vCount * sizeof(float), cudaMemcpyDeviceToDevice));
    W3D_CUDA_TRY(b, cudaMemcpyAsync(b->d_wTmp, w, (std::size_t)b->wCount * sizeof(float), cudaMemcpyDeviceToDevice));
    constrainSolidFacesKernel<<<gridFor(faceTotal(b)), kThreads>>>(
        u, v, w, b->d_uTmp, b->d_vTmp, b->d_wTmp, b->d_faceOpenU, b->d_faceOpenV, b->d_faceOpenW, b->d_faceHeld,
        b->d_solidPhi, b->nx, b->ny, b->nz, b->dx, !b->sdfConstrain);
    return true;
}

// SDF solids: the liquid mask extended into mostly covered cut cells.
void launchExtendLiquidCut(MACWater3DCudaBackend* b, const int* airCount = nullptr) {
    // SDF solids: empty cut cells; single phase: empty cells enclosed by liquid
    const bool fillWhole = !b->params.twoPhase;
    if ((!b->sdf && !fillWhole) || !b->liquidExtend) return;
    const int passes = b->sdf ? 3 : 1;   // water3d_solid::kLiquidExtendPasses
    const float sliverBelow = b->sdf ? 1.0f / (float)std::max(1, b->params.particlesPerCell) : 0.0f;
    // the mask from the particles alone, for the retract passes (d_region is free here: the reseeding fills and uses it in one go)
    if (b->sdf) (void)cudaMemcpyAsync(b->d_region, b->d_liquid, (std::size_t)b->cellCount * sizeof(uint8_t), cudaMemcpyDeviceToDevice);
    for (int pass = 0; pass < passes; ++pass) {
        extendLiquidCutKernel<<<gridFor(b->cellCount), kThreads>>>(b->d_liquid, b->d_liquidTmp, b->d_solid, b->sdf ? b->d_cellOpen : nullptr,
                                                                  b->d_faceOpenU, b->d_faceOpenV, b->d_faceOpenW, b->nx, b->ny, b->nz,
                                                                  fillWhole, b->openTop, sliverBelow, airCount);
        std::swap(b->d_liquid, b->d_liquidTmp);
    }
    if (b->sdf) {
        for (int pass = 0; pass < passes; ++pass) {
            retractLiquidCutKernel<<<gridFor(b->cellCount), kThreads>>>(b->d_liquid, b->d_region, b->d_liquidTmp, b->d_solid, b->d_cellOpen,
                                                                       b->d_faceOpenU, b->d_faceOpenV, b->d_faceOpenW, b->nx, b->ny, b->nz,
                                                                       b->openTop, sliverBelow);
            std::swap(b->d_liquid, b->d_liquidTmp);
        }
        sliverFollowKernel<<<gridFor(b->cellCount), kThreads>>>(b->d_liquid, b->d_liquidTmp, b->d_solid, b->d_cellOpen,
                                                               b->d_faceOpenU, b->d_faceOpenV, b->d_faceOpenW, b->nx, b->ny, b->nz,
                                                               b->openTop, sliverBelow);
        std::swap(b->d_liquid, b->d_liquidTmp);
    }
}

// SDF solids: the open volume of every non-solid cell under the density blur
// (d_openDens), for the density projection's interior test.  Per step: the
// solid mask changes with the nozzle bodies.
void launchOpenDensityBlur(MACWater3DCudaBackend* b) {
    if (!b->sdf || b->d_openDens == nullptr) return;
    const int n = b->cellCount;
    blurSkipSolidAxisKernel<<<gridFor(n), kThreads>>>(b->d_cellOpen, b->d_openDens, b->d_solid, b->nx, b->ny, b->nz, 0);
    blurSkipSolidAxisKernel<<<gridFor(n), kThreads>>>(b->d_openDens, b->d_blurTmp, b->d_solid, b->nx, b->ny, b->nz, 1);
    blurSkipSolidAxisKernel<<<gridFor(n), kThreads>>>(b->d_blurTmp, b->d_openDens, b->d_solid, b->nx, b->ny, b->nz, 2);
}

void launchEmitterFaces(MACWater3DCudaBackend* b, float* u, float* v, float* w) {
    if (b->emFaceCount <= 0) return;
    emitterFacesKernel<<<gridFor(b->emFaceCount), kThreads>>>(u, v, w, b->d_emFace, b->d_emFaceVal, b->emFaceCount,
                                                              b->uCount, b->vCount);
}

void launchApplyBoundary(MACWater3DCudaBackend* b) {
    applyBoundaryFusedKernel<<<gridFor(faceTotal(b)), kThreads>>>(b->d_u, b->d_v, b->d_w, b->d_faceHeld,
                                                                  b->uCount, b->vCount, b->wCount);
    launchEmitterFaces(b, b->d_u, b->d_v, b->d_w);
}

// The emitters' boundary lists of this step (MACWater3D::emitterBoundary),
// uploaded when they changed.
bool syncEmitterBoundary(MACWater3DCudaBackend* b, const MACWater3D& sim) {
    const MACWater3D::EmitterBoundary& bc = sim.emitterBoundary();
    if (bc.version == b->emVersion) return true;
    auto upload = [&](int*& dIdx, float*& dVal, int& count, int& cap, const std::vector<int>& idx,
                      const std::vector<float>& val, const char* what) -> bool {
        const int n = (int)idx.size();
        if (n > cap) {
            const int want = std::max(n, 2 * cap);
            if (!allocArray(dIdx, (std::size_t)want, what) || !allocArray(dVal, (std::size_t)want, what)) {
                freeArray(dIdx); freeArray(dVal); cap = 0; count = 0;
                return false;
            }
            cap = want;
        }
        count = n;
        if (n > 0) {
            W3D_CUDA_TRY(b, cudaMemcpy(dIdx, idx.data(), (std::size_t)n * sizeof(int), cudaMemcpyHostToDevice));
            W3D_CUDA_TRY(b, cudaMemcpy(dVal, val.data(), (std::size_t)n * sizeof(float), cudaMemcpyHostToDevice));
        }
        return true;
    };
    auto concat = [&](const std::vector<int>& axis, const std::vector<int>& face) {
        std::vector<int> out(face.size());
        for (std::size_t i = 0; i < face.size(); ++i) {
            out[i] = face[i] + (axis[i] >= 1 ? b->uCount : 0) + (axis[i] >= 2 ? b->vCount : 0);
        }
        return out;
    };
    if (!upload(b->d_emFace, b->d_emFaceVal, b->emFaceCount, b->emFaceCap, concat(bc.faceAxis, bc.faceIndex), bc.faceValue, "emitter faces")) return false;
    if (!upload(b->d_emSrc, b->d_emSrcVal, b->emSrcCount, b->emSrcCap, bc.sourceCell, bc.sourceValue, "emitter sources")) return false;
    if (!upload(b->d_emVisc, b->d_emViscVal, b->emViscCount, b->emViscCap, concat(bc.viscAxis, bc.viscFace), bc.viscValue, "emitter viscosity")) return false;
    b->emVersion = bc.version;
    return true;
}

// The viscosity's Dirichlet values of the faces downstream of inflow faces,
// into the right-hand side (d_uDelta etc. hold it during the sweeps).
void launchEmitterViscosityRhs(MACWater3DCudaBackend* b, float alpha) {
    if (b->emViscCount <= 0) return;
    emitterViscRhsKernel<<<gridFor(b->emViscCount), kThreads>>>(b->d_uDelta, b->d_vDelta, b->d_wDelta, b->d_viscU, b->d_viscV, b->d_viscW,
                                                                b->d_emVisc, b->d_emViscVal, b->emViscCount, b->uCount, b->vCount, alpha);
}

int borderThicknessFor(const MACWater3DCudaBackend* b) {
    const int maxBt = std::max(1, std::min({b->nx, b->ny, b->nz}) / 2 - 1);
    return clampi3D(b->params.borderThickness, 1, maxBt);
}

void launchRebuildSolids(MACWater3DCudaBackend* b) {
    rebuildSolidsKernel<<<gridFor(b->cellCount), kThreads>>>(
        b->d_solidUser, b->d_solid, b->nx, b->ny, b->nz, borderThicknessFor(b), b->openTop);
}

// Counting sort of the live particles by cell and phase.  Afterwards
// d_particles is sorted and compacted (each bin holds its liquid particles
// first, then its air particles), d_cellCounts / d_cellOffsets describe the
// bins, d_binCountL / d_binCountA the runs, binLiquidTotal / binAirTotal the
// live totals, and particleCount is exact.
bool binParticlesCounted(MACWater3DCudaBackend* b, int oldCount = -1,
                         const int* killL = nullptr, int highBandL = 0,
                         const int* killA = nullptr, int highBandA = 0);

// Zeroes the per-cell counts the counting passes accumulate into.
bool resetBinCounts(MACWater3DCudaBackend* b) {
    const std::size_t n = (std::size_t)b->cellCount;
    W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_cellCounts, 0, (n + 1) * sizeof(int)));
    W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_binCountL, 0, n * sizeof(int)));
    W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_binCountA, 0, n * sizeof(int)));
    return true;
}

bool binParticles(MACWater3DCudaBackend* b) {
    if (!resetBinCounts(b)) return false;
    if (b->particleCount > 0) {
        binCountKernel<<<gridFor(b->particleCount), kThreads>>>(
            b->d_particles.pos, b->particleCount, b->d_binCountL, b->d_binCountA, b->d_particleCell, b->d_particleRank,
            b->nx, b->ny, b->nz, b->dx);
    }
    return binParticlesCounted(b);
}

// Sums the per-phase counts into d_cellCounts and the live totals into the
// counters [13], [14] (binTotalsKernel).
bool launchBinTotals(MACWater3DCudaBackend* b) {
    W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_counters + 13, 0, 2 * sizeof(int)));
    binTotalsKernel<<<gridFor(b->cellCount), kThreads>>>(b->d_binCountL, b->d_binCountA, b->d_cellCounts, b->cellCount,
                                                         b->d_counters + 13, b->d_counters + 14);
    return true;
}

// Finishes a counting sort whose per-phase counts, cell ids and ranks were
// produced before (binCountKernel, or the advection pass plus the two-phase
// reseeding).  oldCount and the kill windows are the two-phase step's: see
// binScatterKernel.
bool binParticlesCounted(MACWater3DCudaBackend* b, int oldCount, const int* killL, int highBandL,
                         const int* killA, int highBandA) {
    if (!launchBinTotals(b)) return false;
    if (!exclusiveScanCounts(b, b->cellCount + 1)) return false;
    if (b->particleCount > 0) {
        binScatterKernel<<<gridFor(b->particleCount), kThreads>>>(
            b->d_particles, b->particleCount, (oldCount < 0) ? b->particleCount : oldCount,
            b->d_particleCell, b->d_particleRank, b->d_cellOffsets, b->d_binCountL,
            killL, highBandL, killA, highBandA, b->d_particlesAlt);
    }
    int total = 0;
    W3D_CUDA_TRY(b, cudaMemcpy(&total, b->d_cellOffsets + b->cellCount, sizeof(int), cudaMemcpyDeviceToHost));
    int totals[2] = {0, 0};
    W3D_CUDA_TRY(b, cudaMemcpy(totals, b->d_counters + 13, 2 * sizeof(int), cudaMemcpyDeviceToHost));
    std::swap(b->d_particles, b->d_particlesAlt);
    b->particleCount = total;
    b->binLiquidTotal = totals[0];
    b->binAirTotal = totals[1];
    b->appendedSinceBin = 0;
    return true;
}

// Liquid mask: from the cell bins when they cover every occupied cell (one
// read per cell), otherwise from the particles themselves.  Reseeding only
// appends into occupied interior cells, so the step passes binsCoverLiquid
// even with particles appended since the last binning; the brush does not.
void launchBuildLiquid(MACWater3DCudaBackend* b, bool applyDilations, bool binsCoverLiquid) {
    if (binsCoverLiquid || b->appendedSinceBin == 0) {
        liquidFromCountsKernel<<<gridFor(b->cellCount), kThreads>>>(b->d_cellCounts, b->d_solid, b->d_liquid, b->cellCount);
    } else {
        fillKernel<uint8_t><<<gridFor(b->cellCount), kThreads>>>(b->d_liquid, b->cellCount, (uint8_t)0);
        if (b->particleCount > 0) {
            markLiquidFromParticlesKernel<<<gridFor(b->particleCount), kThreads>>>(
                b->d_particles.pos, b->particleCount, b->d_solid, b->d_liquid, b->nx, b->ny, b->nz, b->dx);
        }
    }
    launchExtendLiquidCut(b);   // SDF solids only
    if (!applyDilations) return;
    for (int it = 0; it < std::max(0, b->params.maskDilations); ++it) {
        dilateLiquidKernel<<<gridFor(b->cellCount), kThreads>>>(b->d_solid, b->d_liquid, b->d_liquidTmp, b->nx, b->ny, b->nz);
        std::swap(b->d_liquid, b->d_liquidTmp);
    }
}

// Mass splat (also the ghost-fluid liquid fraction of the next solve) and
// the derived fields.  The display blur of d_water is deferred to the next
// download (ensureWaterBlurred): most steps are never shown.
void launchRasterize(MACWater3DCudaBackend* b) {
    (void)cudaMemsetAsync(b->d_mass, 0, (std::size_t)b->cellCount * sizeof(float));
    if (b->particleCount > 0) {
        scatterMassKernel<<<gridFor(b->particleCount), kThreads>>>(
            b->d_particles.pos, b->particleCount, b->d_solid, b->d_mass, b->nx, b->ny, b->nz, b->dx, b->params.twoPhase);
    }
    const float invPpc = 1.0f / (float)std::max(1, b->params.particlesPerCell);
    const bool divMixed = b->params.twoPhase && b->twoPhaseAllocated && !b->plainDivergenceField;
    finalizeDebugFieldsKernel<<<gridFor(b->cellCount), kThreads>>>(
        b->d_solid, b->d_mass, b->d_u, b->d_v, b->d_w, b->d_faceOpenU, b->d_faceOpenV, b->d_faceOpenW,
        b->d_water, b->d_divergence, b->d_speed, b->nx, b->ny, b->nz, b->dx, invPpc, b->sdf ? b->d_cellOpen : nullptr,
        b->sdf && !b->plainDivergenceField,
        divMixed ? b->d_uA : nullptr, divMixed ? b->d_vA : nullptr, divMixed ? b->d_wA : nullptr,
        divMixed ? b->d_faceFracU : nullptr, divMixed ? b->d_faceFracV : nullptr, divMixed ? b->d_faceFracW : nullptr,
        (b->sdf && !b->plainDivergenceField && !b->params.twoPhase) ? b->d_liquid : nullptr);
    b->massValid = true;   // d_mass now matches the current particle positions
    b->waterBlurPending = true;
}

// Two separable {1,2,3,2,1} blurs of the display raster (matches the CPU
// raster so both backends render identically).
bool ensureWaterBlurred(MACWater3DCudaBackend* b) {
    if (!b->waterBlurPending) return true;
    for (int pass = 0; pass < kRasterBlurPasses; ++pass) {
        blurAxisKernel<<<gridFor(b->cellCount), kThreads>>>(b->d_water, b->d_blurTmp, b->d_solid, b->nx, b->ny, b->nz, 0);
        blurAxisKernel<<<gridFor(b->cellCount), kThreads>>>(b->d_blurTmp, b->d_water, b->d_solid, b->nx, b->ny, b->nz, 1);
        blurAxisKernel<<<gridFor(b->cellCount), kThreads>>>(b->d_water, b->d_blurTmp, b->d_solid, b->nx, b->ny, b->nz, 2);
        copyKernel<<<gridFor(b->cellCount), kThreads>>>(b->d_blurTmp, b->d_water, b->cellCount);
    }
    if (b->sdf && b->d_cellOpen != nullptr) {
        // SDF solids: over the open volume blurred the same way
        if (b->d_openBlur == nullptr && !allocArray(b->d_openBlur, (std::size_t)b->cellCount, "open volume blur")) return false;
        openFractionKernel<<<gridFor(b->cellCount), kThreads>>>(b->d_cellOpen, b->d_solid, b->d_openBlur, b->cellCount);
        for (int pass = 0; pass < kRasterBlurPasses; ++pass) {
            blurAxisKernel<<<gridFor(b->cellCount), kThreads>>>(b->d_openBlur, b->d_blurTmp, b->d_solid, b->nx, b->ny, b->nz, 0);
            blurAxisKernel<<<gridFor(b->cellCount), kThreads>>>(b->d_blurTmp, b->d_openBlur, b->d_solid, b->nx, b->ny, b->nz, 1);
            blurAxisKernel<<<gridFor(b->cellCount), kThreads>>>(b->d_openBlur, b->d_blurTmp, b->d_solid, b->nx, b->ny, b->nz, 2);
            copyKernel<<<gridFor(b->cellCount), kThreads>>>(b->d_blurTmp, b->d_openBlur, b->cellCount);
        }
        divideOpenKernel<<<gridFor(b->cellCount), kThreads>>>(b->d_water, b->d_openBlur, b->d_solid, b->cellCount);
    }
    W3D_CUDA_TRY(b, cudaPeekAtLastError());
    b->waterBlurPending = false;
    return true;
}

bool readCounter(MACWater3DCudaBackend* b, int index, int& out) {
    W3D_CUDA_TRY(b, cudaMemcpy(&out, b->d_counters + index, sizeof(int), cudaMemcpyDeviceToHost));
    return true;
}

bool resetCounter(MACWater3DCudaBackend* b, int index) {
    W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_counters + index, 0, sizeof(int)));
    return true;
}

}  // namespace

namespace {

// ---------------------------------------------------------------------------
// MGPCG pressure solve.
// ---------------------------------------------------------------------------
// Finest-level sweeps over the compacted fluid list (red cells at the front,
// black cells at the back); coarser levels run the dense kernels.
FluidList fluidListOf(const MACWater3DCudaBackend* b) {
    FluidList fl;
    fl.list = b->d_fluidList;
    fl.redCount = b->fluidRedCount;
    fl.blackCount = b->fluidBlackCount;
    fl.blackStart = b->cellCount - b->fluidBlackCount;
    return fl;
}

void launchSmoothLevel0(MACWater3DCudaBackend* b, int color) {
    const MGLevelDevice& L = b->levels[0];
    const FluidList fl = fluidListOf(b);
    const int* list = (color == 0) ? fl.list : fl.list + fl.blackStart;
    const int count = (color == 0) ? fl.redCount : fl.blackCount;
    if (count <= 0) return;
    mgSmoothListKernel<<<gridFor(count), kThreads>>>(L, list, count, b->openTop);
}

void mgVCycle(MACWater3DCudaBackend* b, int lev, int coarseSweeps) {
    const bool openTop = b->openTop;
    if (b->fusedFirstLevel >= 0 && lev >= b->fusedFirstLevel && b->d_levelPack != nullptr) {
        // The remaining levels fit one thread block each (mgFusedVCycleKernel).
        mgFusedVCycleKernel<<<1, kFusedThreads, kFusedDynamicSharedBytes>>>(b->d_levelPack, lev, (int)b->levels.size(), coarseSweeps, openTop);
        return;
    }
    MGLevelDevice& L = b->levels[(std::size_t)lev];
    const int count = L.nx * L.ny * L.nz;
    const bool last = (lev + 1 >= (int)b->levels.size());
    const bool listed = (lev == 0);
    const int fluidCount = b->fluidRedCount + b->fluidBlackCount;

    if (last) {
        for (int s = 0; s < coarseSweeps; ++s) {
            if (listed) { launchSmoothLevel0(b, 0); launchSmoothLevel0(b, 1); }
            else {
                mgSmoothKernel<<<gridFor(count), kThreads>>>(L, L.x, L.b, 0, openTop);
                mgSmoothKernel<<<gridFor(count), kThreads>>>(L, L.x, L.b, 1, openTop);
            }
        }
        return;
    }

    // Pre-smoothing (red, black).
    for (int s = 0; s < kMGSmoothSweeps; ++s) {
        if (listed) { launchSmoothLevel0(b, 0); launchSmoothLevel0(b, 1); }
        else {
            mgSmoothKernel<<<gridFor(count), kThreads>>>(L, L.x, L.b, 0, openTop);
            mgSmoothKernel<<<gridFor(count), kThreads>>>(L, L.x, L.b, 1, openTop);
        }
    }
    if (listed) {
        if (fluidCount > 0) mgResidualListKernel<<<gridFor(fluidCount), kThreads>>>(L, fluidListOf(b), L.x, L.b, L.r, openTop);
    } else {
        mgResidualKernel<<<gridFor(count), kThreads>>>(L, L.x, L.b, L.r, openTop);
    }

    MGLevelDevice& C = b->levels[(std::size_t)lev + 1];
    const int ccount = C.nx * C.ny * C.nz;
    mgRestrictKernel<<<gridFor(ccount), kThreads>>>(L.r, L.nx, L.ny, L.nz, C.type, C.b, C.x, C.nx, C.ny, C.nz);
    mgVCycle(b, lev + 1, coarseSweeps);
    if (listed) {
        if (fluidCount > 0) mgProlongateListKernel<<<gridFor(fluidCount), kThreads>>>(C.x, C.nx, C.ny, C.nz, fluidListOf(b), L.x, L.nx, L.ny);
    } else {
        mgProlongateKernel<<<gridFor(count), kThreads>>>(C.x, C.nx, C.ny, C.nz, L.type, L.x, L.nx, L.ny, L.nz);
    }

    // Post-smoothing in reverse colour order keeps the cycle symmetric.
    for (int s = 0; s < kMGSmoothSweeps; ++s) {
        if (listed) { launchSmoothLevel0(b, 1); launchSmoothLevel0(b, 0); }
        else {
            mgSmoothKernel<<<gridFor(count), kThreads>>>(L, L.x, L.b, 1, openTop);
            mgSmoothKernel<<<gridFor(count), kThreads>>>(L, L.x, L.b, 0, openTop);
        }
    }
}

// Launch-only reductions into device scalars (no readback) over the compacted
// fluid list: the PCG loop reads PcgScalars once per iteration.
void launchDot(MACWater3DCudaBackend* b, const float* x, const float* y, double* out) {
    (void)cudaMemsetAsync(out, 0, sizeof(double));
    const int count = b->fluidRedCount + b->fluidBlackCount;
    if (count <= 0) return;
    const int blocks = (int)std::min<long long>(1024, (long long)gridFor(count));
    cgDotListKernel<<<blocks, kThreads>>>(x, y, fluidListOf(b), out);
}

void launchMaxAbsFluid(MACWater3DCudaBackend* b, const float* x, float* out) {
    (void)cudaMemsetAsync(out, 0, sizeof(float));
    const int count = b->fluidRedCount + b->fluidBlackCount;
    if (count <= 0) return;
    const int blocks = (int)std::min<long long>(1024, (long long)gridFor(count));
    cgMaxAbsListKernel<<<blocks, kThreads>>>(x, fluidListOf(b), out);
}

bool deviceSum(MACWater3DCudaBackend* b, const float* x, double& out) {
    W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_scalars, 0, sizeof(double)));
    const int blocks = (int)std::min<long long>(1024, (long long)gridFor(b->cellCount));
    cgSumKernel<<<blocks, kThreads>>>(x, b->d_type0, b->cellCount, b->d_scalars);
    W3D_CUDA_TRY(b, cudaMemcpy(&out, b->d_scalars, sizeof(double), cudaMemcpyDeviceToHost));
    return true;
}

// Removes the fluid-cell mean of a vector (gauge for sealed liquid).
bool removeMeanFluid(MACWater3DCudaBackend* b, float* x, int fluidCount) {
    if (fluidCount <= 0) return true;
    double sum = 0.0;
    if (!deviceSum(b, x, sum)) return false;
    const float mean = (float)(sum / (double)fluidCount);
    cgShiftKernel<<<gridFor(b->cellCount), kThreads>>>(x, b->d_type0, b->cellCount, mean);
    return true;
}

// Device copy of the level descriptors for the fused coarse V-cycle.  The
// finest level carries the ghost-fluid pointer, so the copy is refreshed
// when that changes (a few hundred bytes).
bool uploadLevelPack(MACWater3DCudaBackend* b) {
    if (b->levels.empty() || b->d_levelPack == nullptr) return true;
    if (b->levelPackValid && b->packedRho == b->levels[0].rho) return true;
    W3D_CUDA_TRY(b, cudaMemcpyAsync(b->d_levelPack, b->levels.data(),
                                    b->levels.size() * sizeof(MGLevelDevice), cudaMemcpyHostToDevice));
    b->levelPackValid = true;
    b->packedRho = b->levels[0].rho;
    return true;
}

bool solvePressureMGPCG(MACWater3DCudaBackend* b, MACWater3D& sim) {
    (void)sim;
    const auto solveStart = std::chrono::high_resolution_clock::now();
    const int n = b->cellCount;
    const float dxSafe = std::max(1.0e-6f, b->dx);
    const float dtSafe = std::max(1.0e-8f, b->dt);
    const float invDx = 1.0f / dxSafe;
    const float invDt = 1.0f / dtSafe;
    const bool openTop = b->openTop;
    PcgScalars* pcg = b->d_pcg;
    double* pcgDq = devField<double>(pcg, offsetof(PcgScalars, dq));
    double* pcgDeltaNew = devField<double>(pcg, offsetof(PcgScalars, deltaNew));
    double* pcgDeltaOld = devField<double>(pcg, offsetof(PcgScalars, deltaOld));
    float* pcgRInf = devField<float>(pcg, offsetof(PcgScalars, rInf));
    DeviceStats* st = b->d_stats;

    buildCellTypeAndRhsKernel<<<gridFor(n), kThreads>>>(
        b->d_u, b->d_v, b->d_w, b->d_solid, b->d_liquid,
        b->d_faceOpenU, b->d_faceOpenV, b->d_faceOpenW,
        b->d_type0, b->d_rhs, b->d_pressure, b->nx, b->ny, b->nz, invDx, invDt);

    // Ghost-fluid free surface: liquid fraction from the mass splat of the
    // current particle positions (the end-of-step raster unless particles
    // were added or moved since).
    const bool ghostOn = b->params.ghostFluidSurface && b->params.particlesPerCell > 0;
    const float* rhoPtr = nullptr;
    if (ghostOn) {
        if (!b->massValid) {
            W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_mass, 0, (std::size_t)n * sizeof(float)));
            if (b->particleCount > 0) {
                scatterMassKernel<<<gridFor(b->particleCount), kThreads>>>(
                    b->d_particles.pos, b->particleCount, b->d_solid, b->d_mass, b->nx, b->ny, b->nz, b->dx, b->params.twoPhase);
            }
            b->massValid = true;
        }
        const float invPpc = 1.0f / (float)std::max(1, b->params.particlesPerCell);
        liquidFractionKernel<<<gridFor(n), kThreads>>>(b->d_mass, b->d_solid, b->d_rho, n, invPpc, b->sdf ? b->d_cellOpen : nullptr);
        rhoPtr = b->d_rho;
    }
    b->levels[0].rho = rhoPtr;
    if (!uploadLevelPack(b)) return false;

    // Coarse hierarchy types and weights.
    for (std::size_t lev = 1; lev < b->levels.size(); ++lev) {
        const MGLevelDevice& F = b->levels[lev - 1];
        MGLevelDevice& C = b->levels[lev];
        const int ccount = C.nx * C.ny * C.nz;
        coarsenTypeKernel<<<gridFor(ccount), kThreads>>>(F.type, F.nx, F.ny, F.nz, C.type, C.nx, C.ny, C.nz);
        if (b->hasFaceWeights) {
            coarsenFaceWeightsKernel<<<gridFor((C.nx + 1) * C.ny * C.nz), kThreads>>>(F.wu, F.nx, F.ny, F.nz, C.wu, C.nx, C.ny, C.nz, 0);
            coarsenFaceWeightsKernel<<<gridFor(C.nx * (C.ny + 1) * C.nz), kThreads>>>(F.wv, F.nx, F.ny, F.nz, C.wv, C.nx, C.ny, C.nz, 1);
            coarsenFaceWeightsKernel<<<gridFor(C.nx * C.ny * (C.nz + 1)), kThreads>>>(F.ww, F.nx, F.ny, F.nz, C.ww, C.nx, C.ny, C.nz, 2);
        }
    }

    // Density projection source term (see water3d_common.h).  Uses the bins
    // of the current particle positions (d_cellCounts) and the liquid mask.
    const bool densityOn = b->params.densityProjection && b->params.particlesPerCell > 0;
    if (densityOn) {
        const float invPpc = 1.0f / (float)std::max(1, b->params.particlesPerCell);
        densityFromCountsKernel<<<gridFor(n), kThreads>>>(b->d_cellCounts, b->d_liquid, b->d_solid, b->d_densA, b->nx, b->ny, b->nz, invPpc,
                                                          b->sdf ? b->d_cellOpen : nullptr);
        blurDensityAxisKernel<<<gridFor(n), kThreads>>>(b->d_densA, b->d_densB, b->d_solid, b->nx, b->ny, b->nz, 0);
        blurDensityAxisKernel<<<gridFor(n), kThreads>>>(b->d_densB, b->d_densA, b->d_solid, b->nx, b->ny, b->nz, 1);
        blurDensityAxisKernel<<<gridFor(n), kThreads>>>(b->d_densA, b->d_densB, b->d_solid, b->nx, b->ny, b->nz, 2);
        const float tau = std::max(b->params.densityRelaxTime, 4.0f * dtSafe);   // scaled with the box (takeParams)
        // Mean interior error (noise-free) so a uniform offset is corrected
        // too; it stays on the device and feeds densityTargetKernel directly.
        double* meanSum = devField<double>(st, offsetof(DeviceStats, densMeanSum));
        int* meanCount = devField<int>(st, offsetof(DeviceStats, densMeanCount));
        {
            const int blocks = (int)std::min<long long>(1024, (long long)gridFor(n));
            launchOpenDensityBlur(b);
            densityMeanKernel<<<blocks, kThreads>>>(b->d_densB, b->d_type0, b->nx, b->ny, b->nz, openTop, meanSum, meanCount,
                                                    b->sdf ? b->d_openDens : nullptr);
        }
        densityTargetKernel<<<gridFor(n), kThreads>>>(
            b->d_densB, b->d_type0, b->d_rhs, b->d_densityTarget, b->nx, b->ny, b->nz,
            1.0f / tau, invDt, std::max(0.0f, b->params.densityDeadBand), std::max(0.0f, b->params.densityMaxError),
            meanSum, meanCount, openTop, devField<float>(st, offsetof(DeviceStats, maxDensityErr)),
            b->sdf ? b->d_cellOpen : nullptr, b->sdf ? b->d_openDens : nullptr);
    } else {
        W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_densityTarget, 0, (std::size_t)n * sizeof(float)));
    }
    // Emitter inflow (MACWater3D::emitterBoundary): the cells in front of an
    // opening receive the flux its faces prescribe (the divergence above sees
    // those solid faces as zero).
    const bool emitterSources = b->emSrcCount > 0;
    if (emitterSources) {
        emitterSourceKernel<<<gridFor(b->emSrcCount), kThreads>>>(b->d_emSrc, b->d_emSrcVal, b->emSrcCount, b->d_solid,
                                                                 b->d_type0, b->d_densityTarget, b->d_rhs, invDt);
    }
    const float* divTarget = (densityOn || emitterSources) ? b->d_densityTarget : nullptr;

    // Fluid cell count, Dirichlet reference count and the pre-projection
    // divergence in one pass, the compacted fluid list, and one readback.
    W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_counters + 8, 0, 7 * sizeof(int)));
    pressureSetupKernel<<<gridFor(n), kThreads>>>(
        b->d_type0, b->d_u, b->d_v, b->d_w, b->d_faceOpenU, b->d_faceOpenV, b->d_faceOpenW,
        b->nx, b->ny, b->nz, invDx, openTop, b->d_counters + 8, b->d_counters + 9,
        devField<float>(st, offsetof(DeviceStats, preDiv)));
    compactFluidCellsKernel<<<gridFor(n), kThreads>>>(b->d_type0, b->nx, b->ny, b->nz, b->d_fluidList,
                                                      b->d_counters + 13, b->d_counters + 14);
    int setup[7] = {0, 0, 0, 0, 0, 0, 0};
    W3D_CUDA_TRY(b, cudaMemcpy(setup, b->d_counters + 8, 7 * sizeof(int), cudaMemcpyDeviceToHost));
    const int fluidCount = setup[0];
    const int dirichletCells = setup[1];
    b->fluidRedCount = setup[5];
    b->fluidBlackCount = setup[6];
    if (fluidCount <= 0 || b->fluidRedCount + b->fluidBlackCount != fluidCount) {
        if (fluidCount > 0) std::fprintf(stderr, "[water3d CUDA] fluid list mismatch (%d vs %d)\n", b->fluidRedCount + b->fluidBlackCount, fluidCount);
        W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_pressure, 0, (std::size_t)n * sizeof(float)));
        b->lastPressureIters = 0;
        b->lastPressureResidual = 0.0f;
        b->lastPressureMs = 0.0f;
        return true;
    }
    const bool sealed = (dirichletCells == 0);
    if (sealed && !removeMeanFluid(b, b->d_rhs, fluidCount)) return false;

    // r = b - A p (warm start), masked to fluid cells.  The level-0 residual
    // and the CG residual are zero on non-fluid cells for the whole solve
    // (the list kernels never touch them; the restriction reads them).
    MGLevelDevice& L0 = b->levels[0];
    maskToFluidKernel<<<gridFor(n), kThreads>>>(b->d_pressure, b->d_type0, n);
    W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_cgR, 0, (std::size_t)n * sizeof(float)));
    W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_mgR0, 0, (std::size_t)n * sizeof(float)));
    W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_cgZ, 0, (std::size_t)n * sizeof(float)));
    W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_cgD, 0, (std::size_t)n * sizeof(float)));
    const FluidList fl = fluidListOf(b);
    mgResidualListKernel<<<gridFor(fluidCount), kThreads>>>(L0, fl, b->d_pressure, b->d_rhs, b->d_cgR, openTop);

    const float tolRhs = std::max(0.0f, b->params.pressureTol) * invDt;   // scaled with the box (takeParams)
    const float relTol = std::max(0.0f, b->params.pressureMGRelativeTol);
    const int maxIters = clampi3D(b->params.pressureMGVCycles, 1, 500);
    const int coarseSweeps = clampi3D(b->params.pressureMGCoarseIters, 4, 400);

    float rInf = 0.0f;
    launchMaxAbsFluid(b, b->d_cgR, pcgRInf);
    W3D_CUDA_TRY(b, cudaMemcpy(&rInf, pcgRInf, sizeof(float), cudaMemcpyDeviceToHost));
    const float rInf0 = std::max(rInf, 1.0e-30f);
    int iters = 0;

    if (rInf > tolRhs && std::isfinite(rInf)) {
        // z = M^-1 r via one V-cycle (level 0 vectors alias cgZ / cgR / mgR0).
        auto precondition = [&]() {
            zeroListKernel<<<gridFor(fluidCount), kThreads>>>(b->d_cgZ, fl);
            mgVCycle(b, 0, coarseSweeps);
        };

        precondition();
        if (sealed && !removeMeanFluid(b, b->d_cgZ, fluidCount)) return false;
        copyListKernel<<<gridFor(fluidCount), kThreads>>>(b->d_cgZ, b->d_cgD, fl);
        launchDot(b, b->d_cgR, b->d_cgZ, pcgDeltaNew);

        // One readback per iteration: alpha and beta are formed on the device
        // (cgUpdateListKernel / cgDirectionListKernel); the host checks convergence
        // and breakdown after the update.
        for (int it = 0; it < maxIters; ++it) {
            iters = it + 1;
            mgApplyListKernel<<<gridFor(fluidCount), kThreads>>>(L0, fl, b->d_cgD, b->d_cgQ, openTop);
            launchDot(b, b->d_cgD, b->d_cgQ, pcgDq);
            cgUpdateListKernel<<<gridFor(fluidCount), kThreads>>>(b->d_pressure, b->d_cgR, b->d_cgD, b->d_cgQ, fl, pcg);
            launchMaxAbsFluid(b, b->d_cgR, pcgRInf);

            PcgScalars h;
            W3D_CUDA_TRY(b, cudaMemcpy(&h, pcg, sizeof(PcgScalars), cudaMemcpyDeviceToHost));
            if (!std::isfinite(h.dq) || std::fabs(h.dq) < 1.0e-30) break;        // update skipped (alpha = 0)
            if (!std::isfinite(h.deltaNew) || h.deltaNew <= 1.0e-30) break;
            rInf = h.rInf;
            if (!std::isfinite(rInf)) break;
            if (rInf <= tolRhs) break;
            if (relTol > 0.0f && rInf <= relTol * rInf0) break;

            precondition();
            if (sealed && !removeMeanFluid(b, b->d_cgZ, fluidCount)) return false;
            W3D_CUDA_TRY(b, cudaMemcpyAsync(pcgDeltaOld, pcgDeltaNew, sizeof(double), cudaMemcpyDeviceToDevice));
            launchDot(b, b->d_cgR, b->d_cgZ, pcgDeltaNew);
            cgDirectionListKernel<<<gridFor(fluidCount), kThreads>>>(b->d_cgD, b->d_cgZ, fl, pcg);
        }
    }
    if (sealed && !removeMeanFluid(b, b->d_pressure, fluidCount)) return false;

    const float scale = dtSafe / dxSafe;
    applyPressureFusedKernel<<<gridFor(faceTotal(b)), kThreads>>>(
        b->d_u, b->d_v, b->d_w, b->d_pressure, b->d_type0, b->d_faceOpenU, b->d_faceOpenV, b->d_faceOpenW, rhoPtr,
        b->nx, b->ny, b->nz, scale, openTop);
    launchApplyBoundary(b);

    // Post-projection divergence (minus the density target) into the step statistics.
    fluidDivergenceKernel<<<gridFor(n), kThreads>>>(b->d_u, b->d_v, b->d_w, b->d_type0,
                                                    b->d_faceOpenU, b->d_faceOpenV, b->d_faceOpenW, divTarget,
                                                    b->d_cgQ, b->nx, b->ny, b->nz, invDx);
    launchMaxAbsFluid(b, b->d_cgQ, devField<float>(st, offsetof(DeviceStats, postDiv)));

    const auto solveEnd = std::chrono::high_resolution_clock::now();
    b->lastPressureMs = std::chrono::duration<float, std::milli>(solveEnd - solveStart).count();
    b->lastPressureIters = iters;
    b->lastPressureResidual = rInf;
    return true;
}

// ---------------------------------------------------------------------------
// One simulation step.
// ---------------------------------------------------------------------------
// Push-apart of the particles seeded during the previous step (reseeding or
// the brush) and of their neighbours, on bins that cover every particle.
// Each particle stays inside its cell (relaxApplyKernel), so the bins remain
// valid for the transfer and no bounds or solid pass follows.
bool relaxSeededParticles(MACWater3DCudaBackend* b, int bt) {
    if (!b->relaxPending) return true;
    const int n = b->cellCount;
    const bool enabled = b->params.reseedRelaxIters > 0 && b->params.reseedRelaxStrength > 0.0f && b->particleCount > 0;
    if (enabled) {
        const float ppcCbrt = std::cbrt((float)std::max(1, b->params.particlesPerCell));
        const float radius = (0.35f * std::cbrt(2.0f) / ppcCbrt) * b->dx;
        dilateMask27Kernel<<<gridFor(n), kThreads>>>(b->d_relaxMask, b->d_relaxMaskDilated, b->nx, b->ny, b->nz);
        W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_counters + 12, 0, sizeof(int)));
        relaxCompactKernel<<<gridFor(n), kThreads>>>(b->d_relaxMaskDilated, b->d_solid, b->d_cellCounts, n,
                                                     b->d_relaxCells, b->d_counters + 12);
        for (int it = 0; it < b->params.reseedRelaxIters; ++it) {
            relaxDisplaceKernel<<<kRelaxBlocks, kThreads>>>(
                b->d_particles.pos, b->d_cellOffsets, b->d_solid, b->d_relaxCells, b->d_counters + 12, b->d_particlesAlt.pos,
                b->nx, b->ny, b->nz, radius, b->params.reseedRelaxStrength, b->coincidentDistSq);
            relaxApplyKernel<<<kRelaxBlocks, kThreads>>>(
                b->d_particles.pos, b->d_cellOffsets, b->d_relaxCells, b->d_counters + 12, b->d_particlesAlt.pos,
                b->nx, b->ny, b->nz, b->dx, bt, b->openTop);
        }
        b->massValid = false;   // positions changed: the ghost-fluid splat is redone
    }
    W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_relaxMask, 0, (std::size_t)n));
    b->relaxPending = false;
    return true;
}

}  // namespace

// MultiFLIP two-phase step on the device (same translation unit).
#include "water3d_cuda_twophase.cuh"

namespace {

bool runCudaStepInternal(MACWater3DCudaBackend* b, MACWater3D& sim) {
    b->dt = sim.dt;
    b->dx = sim.dx;
    takeParams(b, sim);
    b->openTop = sim.params.openTop;
    if (!syncEmitterBoundary(b, sim)) return false;
    if (b->params.twoPhase) return runCudaStepTwoPhase(b, sim);
    const int n = b->cellCount;
    const int bt = borderThicknessFor(b);
    const int faces = faceTotal(b);
    DeviceStats* st = b->d_stats;

    W3D_CUDA_TRY(b, cudaEventRecord(b->events[0]));
    launchRebuildSolids(b);
    launchBuildFaceHeld(b);
    W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_counters, 0, kNumCounters * sizeof(int)));
    W3D_CUDA_TRY(b, cudaMemsetAsync(st, 0, sizeof(DeviceStats)));

    // Particles left the previous step inside the box and outside solids
    // (edits go through refreshAfterEdit), so binning is the only pass here;
    // it compacts particles killed at the end of the previous step and brings
    // the particles seeded then into the bins.  When neither happened the
    // bins of the previous step still describe every particle.
    if (b->deadPending > 0 || b->appendedSinceBin > 0) {
        if (!binParticles(b)) return false;
        b->deadPending = 0;
    }
    if (!relaxSeededParticles(b, bt)) return false;

    if (b->particleCount == 0) {
        W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_u, 0, (std::size_t)b->uCount * sizeof(float)));
        W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_v, 0, (std::size_t)b->vCount * sizeof(float)));
        W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_w, 0, (std::size_t)b->wCount * sizeof(float)));
        W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_pressure, 0, (std::size_t)n * sizeof(float)));
        launchBuildLiquid(b, true, true);
        launchApplyBoundary(b);
        launchRasterize(b);
        for (int e = 1; e < kNumEvents; ++e) W3D_CUDA_TRY(b, cudaEventRecord(b->events[e]));
        W3D_CUDA_TRY(b, cudaDeviceSynchronize());
        b->lastPressureIters = 0;
        b->lastPressureMs = 0.0f;
        b->lastPressureResidual = 0.0f;
        b->timings.reset();
        return true;
    }

    // 1. Particle -> grid.
    W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_u, 0, (std::size_t)b->uCount * sizeof(float)));
    W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_v, 0, (std::size_t)b->vCount * sizeof(float)));
    W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_w, 0, (std::size_t)b->wCount * sizeof(float)));
    W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_uWeight, 0, (std::size_t)b->uCount * sizeof(float)));
    W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_vWeight, 0, (std::size_t)b->vCount * sizeof(float)));
    W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_wWeight, 0, (std::size_t)b->wCount * sizeof(float)));
    particleToGridCellKernel<<<p2gBlocksFor(b->nx, b->ny, b->nz), kP2GWarpsPerBlock * 32>>>(
        b->d_particles, b->d_cellOffsets, b->d_u, b->d_v, b->d_w, b->d_uWeight, b->d_vWeight, b->d_wWeight,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, b->nx, b->ny, b->nz, b->dx, b->params.useAPIC);   // transfers ignore cut-face fractions (plan row 5)
    normalizeKernel<<<gridFor(b->uCount), kThreads>>>(b->d_u, b->d_uWeight, b->uCount);
    normalizeKernel<<<gridFor(b->vCount), kThreads>>>(b->d_v, b->d_vWeight, b->vCount);
    normalizeKernel<<<gridFor(b->wCount), kThreads>>>(b->d_w, b->d_wWeight, b->wCount);
    launchApplyBoundary(b);

    // 2. Liquid mask (from the bins) and FLIP baseline.
    liquidFromCountsKernel<<<gridFor(n), kThreads>>>(b->d_cellCounts, b->d_solid, b->d_liquid, n);
    launchExtendLiquidCut(b);   // SDF solids only
    for (int it = 0; it < std::max(0, b->params.maskDilations); ++it) {
        dilateLiquidKernel<<<gridFor(n), kThreads>>>(b->d_solid, b->d_liquid, b->d_liquidTmp, b->nx, b->ny, b->nz);
        std::swap(b->d_liquid, b->d_liquidTmp);
    }
    W3D_CUDA_TRY(b, cudaMemcpyAsync(b->d_uPrev, b->d_u, (std::size_t)b->uCount * sizeof(float), cudaMemcpyDeviceToDevice));
    W3D_CUDA_TRY(b, cudaMemcpyAsync(b->d_vPrev, b->d_v, (std::size_t)b->vCount * sizeof(float), cudaMemcpyDeviceToDevice));
    W3D_CUDA_TRY(b, cudaMemcpyAsync(b->d_wPrev, b->d_w, (std::size_t)b->wCount * sizeof(float), cudaMemcpyDeviceToDevice));
    W3D_CUDA_TRY(b, cudaEventRecord(b->events[1]));

    // 3. Implicit viscosity on liquid faces, then gravity and damping.
    // Viscosity acts on the transferred (projected last step) velocity:
    // solving it after adding gravity let the no-slip wall faces damp the
    // uniform g*dt increment, a creeping flow that slowly stirred still liquid.
    if (b->params.viscosity > 0.0f && b->params.diffuseIters > 0) {
        const float alpha = (b->params.viscosity * b->dt) / (b->dx * b->dx);
        // Sweep count from the error bound of weighted Jacobi on (I - alpha L)
        // (MACWater3D::viscositySweepCount, Params::viscosityConverge): a
        // small alpha needs a couple of sweeps, a large one up to the cap.
        const int sweeps = MACWater3D::viscositySweepCount(b->params, alpha);
        if (alpha > 1.0e-7f) {
            const int maxFaces = std::max({b->uCount, b->vCount, b->wCount});
            viscosityActiveKernel<<<gridFor(maxFaces), kThreads>>>(b->d_liquid, b->d_solid, b->d_viscU, b->d_viscV, b->d_viscW, b->nx, b->ny, b->nz);
            W3D_CUDA_TRY(b, cudaMemcpyAsync(b->d_uDelta, b->d_u, (std::size_t)b->uCount * sizeof(float), cudaMemcpyDeviceToDevice));
            W3D_CUDA_TRY(b, cudaMemcpyAsync(b->d_vDelta, b->d_v, (std::size_t)b->vCount * sizeof(float), cudaMemcpyDeviceToDevice));
            W3D_CUDA_TRY(b, cudaMemcpyAsync(b->d_wDelta, b->d_w, (std::size_t)b->wCount * sizeof(float), cudaMemcpyDeviceToDevice));
            launchEmitterViscosityRhs(b, alpha);
            const float omega = clampf3D(b->params.diffuseOmega, 0.1f, 1.0f);
            for (int it = 0; it < sweeps; ++it) {
                diffuseJacobiKernel<<<gridFor(b->uCount), kThreads>>>(b->d_u, b->d_uDelta, b->d_uTmp, b->d_solid, b->d_viscU, b->nx, b->ny, b->nz, alpha, omega, 0, b->openTop, b->params.viscosityWallOnFace, b->sdf ? b->d_faceOpenU : nullptr);
                diffuseJacobiKernel<<<gridFor(b->vCount), kThreads>>>(b->d_v, b->d_vDelta, b->d_vTmp, b->d_solid, b->d_viscV, b->nx, b->ny, b->nz, alpha, omega, 1, b->openTop, b->params.viscosityWallOnFace, b->sdf ? b->d_faceOpenV : nullptr);
                diffuseJacobiKernel<<<gridFor(b->wCount), kThreads>>>(b->d_w, b->d_wDelta, b->d_wTmp, b->d_solid, b->d_viscW, b->nx, b->ny, b->nz, alpha, omega, 2, b->openTop, b->params.viscosityWallOnFace, b->sdf ? b->d_faceOpenW : nullptr);
                std::swap(b->d_u, b->d_uTmp);
                std::swap(b->d_v, b->d_vTmp);
                std::swap(b->d_w, b->d_wTmp);
            }
            launchApplyBoundary(b);
        }
    }
    if (b->params.gravity != 0.0f) {
        applyGravityKernel<<<gridFor(b->vCount), kThreads>>>(b->d_v, b->d_liquid, b->d_solid, b->nx, b->ny, b->nz,
                                                              b->dt * b->params.gravity, b->openTop, nullptr);
    }
    if (b->params.velDamping > 0.0f) {
        const float damp = expf(-b->params.velDamping * b->dt);
        scaleKernel<<<gridFor(b->uCount), kThreads>>>(b->d_u, b->uCount, damp);
        scaleKernel<<<gridFor(b->vCount), kThreads>>>(b->d_v, b->vCount, damp);
        scaleKernel<<<gridFor(b->wCount), kThreads>>>(b->d_w, b->wCount, damp);
    }
    launchApplyBoundary(b);
    W3D_CUDA_TRY(b, cudaEventRecord(b->events[2]));

    // 4. Pressure projection.
    if (!solvePressureMGPCG(b, sim)) return false;
    W3D_CUDA_TRY(b, cudaEventRecord(b->events[3]));

    // 5. FLIP delta and extrapolation into air (one launch per layer for the
    // three lattices).
    subtract3Kernel<<<gridFor(faces), kThreads>>>(b->d_u, b->d_v, b->d_w, b->d_uPrev, b->d_vPrev, b->d_wPrev,
                                                   b->d_uDelta, b->d_vDelta, b->d_wDelta, b->uCount, b->vCount, b->wCount);
    seedValidFusedKernel<<<gridFor(faces), kThreads>>>(b->d_u, b->d_v, b->d_w, b->d_validU, b->d_validV, b->d_validW,
                                                        b->d_faceHeld, b->d_liquid, b->d_solid, b->nx, b->ny, b->nz,
                                                        b->sdf ? b->d_faceOpenU : nullptr, b->sdf ? b->d_faceOpenV : nullptr,
                                                        b->sdf ? b->d_faceOpenW : nullptr);
    for (int it = 0; it < std::max(0, b->params.extrapolationIters); ++it) {
        extrapolateFusedKernel<<<gridFor(faces), kThreads>>>(
            b->d_u, b->d_v, b->d_w, b->d_uTmp, b->d_vTmp, b->d_wTmp,
            b->d_validU, b->d_validV, b->d_validW, b->d_validUTmp, b->d_validVTmp, b->d_validWTmp,
            b->d_faceHeld, b->nx, b->ny, b->nz);
        std::swap(b->d_u, b->d_uTmp); std::swap(b->d_validU, b->d_validUTmp);
        std::swap(b->d_v, b->d_vTmp); std::swap(b->d_validV, b->d_validVTmp);
        std::swap(b->d_w, b->d_wTmp); std::swap(b->d_validW, b->d_validWTmp);
    }
    if (!launchConstrainSolidFaces(b, b->d_u, b->d_v, b->d_w)) return false;
    launchApplyBoundary(b);
    W3D_CUDA_TRY(b, cudaEventRecord(b->events[4]));

    // 6. Grid -> particle + advection + bounds + solid check + dissipation
    // (one pass); the pass also counts the particles per cell, so the re-sort
    // needs only the scan and the scatter.
    if (!resetBinCounts(b)) return false;
    const bool dissipating = b->params.waterDissipation < 0.999999f;
    const float keepProb = dissipating
        ? powf(clamp013D(b->params.waterDissipation), b->dt / std::max(1e-6f, b->dissipationRefDt)) : 1.0f;
    gridToParticlesAdvectKernel<<<gridFor(b->particleCount), kThreads>>>(
        b->d_particles, b->particleCount, b->d_u, b->d_v, b->d_w, b->d_uDelta, b->d_vDelta, b->d_wDelta,
        nullptr, nullptr, nullptr,   // sampling ignores cut-face fractions (plan row 5)
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, false, (b->sdf && b->sdfPush) ? b->d_solidPhi : nullptr, b->sdfPath,
        b->d_solid, b->d_counters + 1, b->d_counters + 6,
        b->nx, b->ny, b->nz, b->dx, b->dt, bt, b->openTop, flipBlendForStep(b), b->params.useAPIC,
        devField<double>(st, offsetof(DeviceStats, particleSpeedSq)),
        keepProb, (unsigned int)(sim.stepCounter * 9781 + 17), b->d_counters + 3,
        b->d_binCountL, b->d_binCountA, b->d_particleCell, b->d_particleRank,
        devField<double>(st, offsetof(DeviceStats, liquidYSum)), nullptr,
        devField<float>(st, offsetof(DeviceStats, maxLiquidY)));
    if (!binParticlesCounted(b)) return false;
    W3D_CUDA_TRY(b, cudaEventRecord(b->events[5]));
    if (dissipating) {
        // Dissipated particles reduce the injected mass (same as the CPU path),
        // otherwise reseeding would put them back.
        int dissipated = 0;
        if (!readCounter(b, 3, dissipated)) return false;
        if (dissipated > 0 && sim.desiredMass >= 0.0f) {
            sim.desiredMass = std::max(0.0f, sim.desiredMass - (float)dissipated);
        }
    }

    // 7. Reseeding (interior cells only) every reseedInterval steps:
    // thinning and spawning.  The push-apart of the spawned particles runs
    // at the start of the next step (relaxSeededParticles), on bins that
    // include them.
    auto applyOutflow = [&](int left) {
        // Outflow through the open top reduces the injected mass.
        if (left <= 0) return;
        sim.particlesLeftDomain += left;
        if (sim.desiredMass >= 0.0f) sim.desiredMass = std::max(0.0f, sim.desiredMass - (float)left);
    };
    int deadCount = 0;
    sim.reseededLastStep = 0;
    sim.thinnedLastStep = 0;
    const bool reseedThisStep = b->params.reseedInterval <= 1 ||
                                (sim.stepCounter % std::max(1, b->params.reseedInterval)) == 0;
    if (b->params.particlesPerCell > 0 && b->particleCount > 0 && reseedThisStep) {
        const int ppc = std::max(1, b->params.particlesPerCell);
        const int lowBand = water3d_internal::reseedLowBand(ppc);
        interiorRegionKernel<<<gridFor(n), kThreads>>>(b->d_cellCounts, b->d_solid, b->d_region, b->nx, b->ny, b->nz,
                                                      b->sdf ? b->d_cellOpen : nullptr);

        // Transfers between face-adjacent interior cells (water3d_common.h,
        // reseedGiveMask): the plan per cell, then the donors' particles are
        // dropped and the receivers' created.  The particle count is unchanged.
        W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_counters + 5, 0, sizeof(int)));
        reseedPlanKernel<<<gridFor(n), kThreads>>>(b->d_cellCounts, b->d_region, b->d_reseedPlan, b->nx, b->ny, b->nz,
                                                  lowBand, ppc, b->d_counters + 5);
        int c56[2] = {0, 0};   // particles to move, particles that left through the open top
        W3D_CUDA_TRY(b, cudaMemcpy(c56, b->d_counters + 5, 2 * sizeof(int), cudaMemcpyDeviceToHost));
        applyOutflow(c56[1]);
        const int moves = c56[0];
        // the created particles need room until the next binning drops the deleted ones
        if (moves > 0 && ensureParticleCapacity(b, b->particleCount + moves)) {
            reseedThinPlanKernel<<<gridFor(n), kThreads>>>(b->d_particles, b->d_cellOffsets, b->d_cellCounts, b->d_reseedPlan, n);
            deadCount = moves;
            sim.thinnedLastStep = moves;
            W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_counters, 0, sizeof(int)));
            spawnReseedKernel<<<gridFor(n), kThreads>>>(
                b->d_particles, b->particleCount, moves, b->d_counters,
                b->d_region, b->d_solid, b->d_cellCounts, b->d_u, b->d_v, b->d_w,
                nullptr, nullptr, nullptr, b->d_relaxMask,
                b->nx, b->ny, b->nz, b->dx, ppc, lowBand, sim.stepCounter, nullptr, nullptr, b->d_reseedPlan);
            b->particleCount += moves;
            b->appendedSinceBin += moves;
            sim.reseededLastStep = moves;
            b->relaxPending = true;
        }
    } else {
        int left = 0;
        if (!readCounter(b, 6, left)) return false;
        applyOutflow(left);
    }

    // Thinned particles stay in place (dead, skipped everywhere) until the
    // next step's binning compacts them; the live count is reported instead.
    b->deadPending = std::max(0, deadCount);
    W3D_CUDA_TRY(b, cudaEventRecord(b->events[6]));

    // 8. Liquid mask and density raster (the display blur is applied on
    // download).  Particles seeded this step sit in interior cells, so the
    // mask from the bins is complete.
    launchBuildLiquid(b, true, true);
    launchRasterize(b);
    W3D_CUDA_TRY(b, cudaEventRecord(b->events[7]));
    W3D_CUDA_TRY(b, cudaPeekAtLastError());
    W3D_CUDA_TRY(b, cudaDeviceSynchronize());

    float ms[kNumEvents] = {};
    for (int e = 1; e < 8; ++e) {   // the single-phase step records events 0..7
        W3D_CUDA_TRY(b, cudaEventElapsedTime(&ms[e], b->events[e - 1], b->events[e]));
    }
    b->timings.reset();
    b->timings.particleToGridMs = ms[1];
    b->timings.diffuseVelocityMs = ms[2];
    b->timings.projectMs = ms[3];
    b->timings.extrapolateMs = ms[4];
    b->timings.advectParticlesMs = ms[5];
    b->timings.reseedMs = ms[6];
    b->timings.rasterizeMs = ms[7];
    return true;
}

// Statistics after a step: the few reductions the step did not accumulate
// (max face speeds, max divergence, liquid cells, grid RMS) run back to back
// and the whole DeviceStats block is read once.
bool applyCudaStats(MACWater3DCudaBackend* b, MACWater3D& sim, float stepMs, bool particleSpeedAccumulated) {
    debugPrintMaxSpeed(b, sim);
    DeviceStats* st = b->d_stats;
    const int n = b->cellCount;
    auto blocksFor = [](int count) { return (int)std::min<long long>(1024, (long long)gridFor(count)); };
    maxAbsAllKernel<<<blocksFor(b->uCount), kThreads>>>(b->d_u, b->uCount, devField<float>(st, offsetof(DeviceStats, maxAbsU)));
    maxAbsAllKernel<<<blocksFor(b->vCount), kThreads>>>(b->d_v, b->vCount, devField<float>(st, offsetof(DeviceStats, maxAbsV)));
    maxAbsAllKernel<<<blocksFor(b->wCount), kThreads>>>(b->d_w, b->wCount, devField<float>(st, offsetof(DeviceStats, maxAbsW)));
    const bool twoPhase = b->params.twoPhase && b->twoPhaseAllocated;
    if (twoPhase) {
        // The air field counts towards the CFL speed.
        maxAbsAllKernel<<<blocksFor(b->uCount), kThreads>>>(b->d_uA, b->uCount, devField<float>(st, offsetof(DeviceStats, maxAbsU)));
        maxAbsAllKernel<<<blocksFor(b->vCount), kThreads>>>(b->d_vA, b->vCount, devField<float>(st, offsetof(DeviceStats, maxAbsV)));
        maxAbsAllKernel<<<blocksFor(b->wCount), kThreads>>>(b->d_wA, b->wCount, devField<float>(st, offsetof(DeviceStats, maxAbsW)));
    }
    maxAbsAllKernel<<<blocksFor(n), kThreads>>>(b->d_divergence, n, devField<float>(st, offsetof(DeviceStats, maxAbsDiv)));
    countLiquidCellsKernel<<<gridFor(n), kThreads>>>(b->d_liquid, b->d_solid, n, devField<int>(st, offsetof(DeviceStats, liquidCells)));
    if (!particleSpeedAccumulated && b->particleCount > 0) {
        particleEnergySumsKernel<<<blocksFor(b->particleCount), kThreads>>>(b->d_particles, b->particleCount, twoPhase, st);
    }
    {
        const float* fields[3] = {b->d_u, b->d_v, b->d_w};
        const int counts[3] = {b->uCount, b->vCount, b->wCount};
        for (int axis = 0; axis < 3; ++axis) {
            liquidFaceSpeedSqKernel<<<blocksFor(counts[axis]), kThreads>>>(
                fields[axis], b->d_liquid, b->d_solid, b->nx, b->ny, b->nz, axis,
                devField<double>(st, offsetof(DeviceStats, liquidFaceSpeedSq)),
                devField<int>(st, offsetof(DeviceStats, liquidFaceCount)));
        }
    }
    DeviceStats h;
    W3D_CUDA_TRY(b, cudaMemcpy(&h, st, sizeof(DeviceStats), cudaMemcpyDeviceToHost));

    // cudaMemGetInfo blocks the host for 16-80 ms on this driver (measured
    // 2026-11-04 at 90^3): refreshed after allocations and every 600 steps.
    if (b->memInfoCountdown <= 0) {
        std::size_t freeBytes = 0, totalBytes = 0;
        if (cudaMemGetInfo(&freeBytes, &totalBytes) == cudaSuccess && totalBytes > 0) {
            b->lastMemFraction = 1.0f - (float)((double)freeBytes / (double)totalBytes);
        }
        b->memInfoCountdown = 600;
    } else {
        --b->memInfoCountdown;
    }

    const int liveParticles = std::max(0, b->particleCount - b->deadPending);
    sim.targetMass = (float)(twoPhase ? std::max(0, b->tpLiquidCount) : liveParticles);
    if (sim.desiredMass < 0.0f && sim.targetMass > 0.0f) {
        sim.desiredMass = sim.targetMass;
    }
    sim.derivedFieldsDirty = false;
    sim.lastPressureSolveMs = b->lastPressureMs;
    sim.lastPressureIterations = b->lastPressureIters;
    sim.lastPressureResidual = b->lastPressureResidual;

    auto finite = [](float v) { return std::isfinite(v) ? v : 0.0f; };
    sim.lastStats.cudaEnabled = true;
    sim.lastStats.backendReady = true;
    sim.lastStats.nx = sim.nx;
    sim.lastStats.ny = sim.ny;
    sim.lastStats.nz = sim.nz;
    sim.lastStats.particleCount = liveParticles;
    sim.lastStats.liquidCells = h.liquidCells;
    sim.lastStats.maxSpeed = std::max(finite(h.maxAbsU), std::max(finite(h.maxAbsV), finite(h.maxAbsW)));
    const int speedCount = twoPhase ? std::max(0, b->tpLiquidAtG2P) : liveParticles;
    sim.lastStats.rmsParticleSpeed = (speedCount > 0 && std::isfinite(h.particleSpeedSq))
        ? (float)std::sqrt(h.particleSpeedSq / (double)speedCount) : 0.0f;
    sim.lastStats.twoPhaseActive = b->params.twoPhase;
    if (twoPhase) {
        sim.lastStats.liquidParticleCount = std::max(0, b->tpLiquidCount);
        sim.lastStats.airParticleCount = std::max(0, b->tpAirCount);
        sim.lastStats.rmsAirSpeed = (b->tpAirAtG2P > 0 && std::isfinite(h.airSpeedSq))
            ? (float)std::sqrt(h.airSpeedSq / (double)b->tpAirAtG2P) : 0.0f;
        sim.lastStats.liquidVolume = b->tpLiquidVolumeLast;
        sim.lastStats.liquidVolumeTarget = b->tpLiquidVolumeTargetLast;
        sim.lastStats.particlesBumped = b->tpBumped;
        sim.lastStats.particlesEscaped = b->tpEscaped;
        sim.lastStats.airParticlesSeeded = b->tpAirSeeded;
        sim.lastStats.liquidSpawnedFromPhi = b->tpLiquidFromPhi;
        // Closed air pockets held at the last step (followed on the host).
        const water3d_pockets::Summary ps = water3d_pockets::summarize(sim.airPockets);
        const double cellVolume = (double)b->dx * (double)b->dx * (double)b->dx;
        sim.lastStats.airPocketCount = ps.held;
        sim.lastStats.airPocketVolume = (float)(ps.volume * cellVolume);
        sim.lastStats.airPocketTarget = (float)(ps.target * cellVolume);
        sim.lastStats.airPocketMaxError = (float)ps.maxError;
    } else {
        sim.lastStats.liquidParticleCount = liveParticles;
        sim.lastStats.airParticleCount = 0;
        sim.lastStats.rmsAirSpeed = 0.0f;
        sim.lastStats.liquidVolume = 0.0f;
        sim.lastStats.liquidVolumeTarget = 0.0f;
        sim.lastStats.particlesBumped = 0;
        sim.lastStats.particlesEscaped = 0;
        sim.lastStats.airParticlesSeeded = 0;
        sim.lastStats.liquidSpawnedFromPhi = 0;
        sim.lastStats.airPocketCount = 0;
        sim.lastStats.airPocketVolume = 0.0f;
        sim.lastStats.airPocketTarget = 0.0f;
        sim.lastStats.airPocketMaxError = 0.0f;
    }
    {
        // Mechanical energy of the particles (Stats::kineticEnergyLiquid ...):
        // a particle carries density * dx^3 / particlesPerCell.
        const double cellVolume = (double)b->dx * (double)b->dx * (double)b->dx;
        const double perCell = (double)std::max(1, b->params.particlesPerCell);
        const double massL = (double)std::max(0.0f, b->params.liquidDensity) * cellVolume / perCell;
        const double massA = (double)std::max(0.0f, b->params.airDensity) * cellVolume / perCell;
        const double g = std::fabs((double)b->params.gravity);
        auto finiteD = [](double v) { return std::isfinite(v) ? v : 0.0; };
        sim.lastStats.kineticEnergyLiquid = 0.5 * massL * finiteD(h.particleSpeedSq);
        sim.lastStats.potentialEnergyLiquid = massL * g * finiteD(h.liquidYSum);
        sim.lastStats.kineticEnergyAir = twoPhase ? 0.5 * massA * finiteD(h.airSpeedSq) : 0.0;
        sim.lastStats.potentialEnergyAir = twoPhase ? massA * g * finiteD(h.airYSum) : 0.0;
        sim.lastStats.maxLiquidHeight = finite(h.maxLiquidY);
        sim.lastStats.potentialEnergyLevelSet = twoPhase
            ? (double)std::max(0.0f, b->params.liquidDensity) * g * b->tpLiquidMomentYLast : 0.0;
    }
    sim.lastStats.rmsGridSpeed = (h.liquidFaceCount > 0 && std::isfinite(h.liquidFaceSpeedSq))
        ? (float)std::sqrt(3.0 * h.liquidFaceSpeedSq / (double)h.liquidFaceCount) : 0.0f;
    sim.lastStats.maxDivergence = finite(h.maxAbsDiv);
    sim.lastStats.preProjectionMaxDivergence = finite(h.preDiv);
    sim.lastStats.postProjectionMaxDivergence = finite(h.postDiv);
    sim.lastStats.maxDensityError = finite(h.maxDensityErr);
    sim.lastStats.meanDensityError = (h.densMeanCount > 0 && std::isfinite(h.densMeanSum))
        ? (float)(h.densMeanSum / (double)h.densMeanCount) : 0.0f;
    b->lastDensityError = sim.lastStats.maxDensityError;
    b->lastDensityMean = sim.lastStats.meanDensityError;
    sim.lastStats.dt = sim.dt;
    sim.lastStats.lastStepMs = stepMs;
    sim.lastStats.pressureMs = b->lastPressureMs;
    sim.lastStats.pressureIters = b->lastPressureIters;
    sim.lastStats.pressureResidual = b->lastPressureResidual;
    sim.lastStats.particlesLeftDomain = sim.particlesLeftDomain;
    sim.lastStats.particlesReseeded = sim.reseededLastStep;
    sim.lastStats.particlesThinned = sim.thinnedLastStep;
    sim.lastStats.targetMass = sim.targetMass;
    sim.lastStats.desiredMass = sim.desiredMass;
    sim.lastStats.backendName = "CUDA MAC 3D (MGPCG)";
    sim.lastStats.bytesAllocated = estimateGridBytes(b->nx, b->ny, b->nz) + estimateParticleBytes((std::size_t)b->particleCapacity);
    sim.lastStats.deviceMemoryFraction = b->lastMemFraction;
    sim.lastStats.timings = b->timings;
    sim.lastStats.timings.totalMs = stepMs;
    sim.lastStats.pressureActiveCellCount = h.liquidCells;
    sim.lastStats.pressureComponentCount = (h.liquidCells > 0) ? 1 : 0;
    return true;
}

}  // namespace

// ---------------------------------------------------------------------------
// Public API.
// ---------------------------------------------------------------------------
namespace {

// Device-side refresh after a host-driven change (params, solids, sources).
bool refreshAfterEdit(MACWater3DCudaBackend* b, MACWater3D& sim) {
    const int bt = borderThicknessFor(b);
    launchRebuildSolids(b);
    launchBuildFaceHeld(b);
    W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_counters, 0, kNumCounters * sizeof(int)));
    W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_stats, 0, sizeof(DeviceStats)));
    if (b->particleCount > 0) {
        resolveSolidParticlesKernel<<<gridFor(b->particleCount), kThreads>>>(
            b->d_particles, b->particleCount, b->d_solid, b->d_counters + 1, b->nx, b->ny, b->nz, b->dx);
        enforceParticleBoundsKernel<<<gridFor(b->particleCount), kThreads>>>(
            b->d_particles, b->particleCount, b->d_counters + 1, b->d_counters + 6,
            b->nx, b->ny, b->nz, b->dx, bt, b->openTop);
        int left = 0;
        if (!readCounter(b, 6, left)) return false;
        if (left > 0) {
            sim.particlesLeftDomain += left;
            if (sim.desiredMass >= 0.0f) sim.desiredMass = std::max(0.0f, sim.desiredMass - (float)left);
        }
    }
    if (!binParticles(b)) return false;
    b->deadPending = 0;
    b->massValid = false;
    launchBuildLiquid(b, true, true);
    launchApplyBoundary(b);
    launchRasterize(b);
    W3D_CUDA_TRY(b, cudaPeekAtLastError());
    W3D_CUDA_TRY(b, cudaDeviceSynchronize());
    b->lastPressureIters = 0;
    b->lastPressureMs = 0.0f;
    b->timings.reset();
    return applyCudaStats(b, sim, 0.0f, false);
}

}  // namespace

MACWater3DCudaBackend* water3dCreateCudaBackend() {
    int deviceCount = 0;
    const cudaError_t err = cudaGetDeviceCount(&deviceCount);
    if (err != cudaSuccess || deviceCount <= 0) {
        (void)cudaGetLastError();
        return nullptr;
    }
    return new MACWater3DCudaBackend();
}

void water3dDestroyCudaBackend(MACWater3DCudaBackend* backend) {
    if (backend == nullptr) return;
    destroyBackendArrays(backend);
    if (backend->eventsCreated) {
        for (int e = 0; e < kNumEvents; ++e) (void)cudaEventDestroy(backend->events[e]);
        backend->eventsCreated = false;
    }
    delete backend;
}

bool water3dCudaIsHealthy(const MACWater3DCudaBackend* backend) {
    return backend != nullptr && backend->healthy;
}

bool water3dCudaReset(MACWater3DCudaBackend* backend, MACWater3D& sim) {
    if (backend == nullptr || !backend->healthy) return false;
    if (!uploadHostStateToDevice(backend, sim)) {
        // Leave the device empty so the next reset starts clean.
        destroyBackendArrays(backend);
        return false;
    }
    if (!refreshAfterEdit(backend, sim)) return false;
    return true;
}

void water3dCudaSetParams(MACWater3DCudaBackend* backend, MACWater3D& sim) {
    if (backend == nullptr || !backend->healthy || !backend->allocated) return;
    const bool wasTwoPhase = backend->params.twoPhase;
    backend->dx = sim.dx;
    backend->dt = sim.dt;
    takeParams(backend, sim);
    backend->openTop = sim.params.openTop;
    // Two-phase toggle: off drops the air particles (compacted by the binning
    // below); on restarts the volume controller, the air is seeded by the
    // first two-phase step (like the CPU's seedAirPhase).
    if (wasTwoPhase && !sim.params.twoPhase) {
        if (!removeAirOnDevice(backend)) return;
    }
    if (!wasTwoPhase && sim.params.twoPhase) {
        backend->tpVolumeReferenceMass = -1.0f;
        if (!refreshAfterEdit(backend, sim)) return;   // current bins for the air fill
        int seeded = 0;
        if (!seedAirAtToggleDevice(backend, seeded)) return;
        if (seeded == 0) return;
    }
    (void)refreshAfterEdit(backend, sim);
}

void water3dCudaSetVoxelSolids(MACWater3DCudaBackend* backend, MACWater3D& sim) {
    if (backend == nullptr || !backend->healthy || !backend->allocated) return;
    if (cudaFail(backend, cudaMemcpy(backend->d_solidUser, sim.deviceSolidMask().data(),
                                     (std::size_t)backend->cellCount * sizeof(uint8_t), cudaMemcpyHostToDevice),
                 "solid upload")) {
        return;
    }
    water3dCudaSetParams(backend, sim);
}

void water3dCudaSetFaceOpenFractions(MACWater3DCudaBackend* backend, MACWater3D& sim) {
    if (backend == nullptr || !backend->healthy || !backend->allocated) return;
    if (!uploadFaceWeights(backend, sim)) return;
    (void)refreshAfterEdit(backend, sim);   // rebuilds the held-face mask and applies it
}

void water3dCudaAddWaterSourceSphere(MACWater3DCudaBackend* backend, MACWater3D& sim,
                                     const MACWater3D::Vec3& center, float radius,
                                     const MACWater3D::Vec3& velocity) {
    MACWater3DCudaBackend* b = backend;
    if (b == nullptr || !b->healthy || !b->allocated) return;
    b->dt = sim.dt;
    b->dx = sim.dx;
    takeParams(b, sim);
    b->openTop = sim.params.openTop;
    const int ppc = std::max(1, b->params.particlesPerCell);
    if (radius <= 0.0f) return;

    launchRebuildSolids(b);
    launchBuildFaceHeld(b);
    if (b->appendedSinceBin > 0) {
        // Per-cell counts for the occupancy check must cover every particle
        // (binning also compacts dead ones).
        if (!binParticles(b)) return;
        b->deadPending = 0;
    }

    const float rCells = radius / std::max(1e-6f, b->dx);
    const float sphereCells = (4.0f / 3.0f) * 3.14159265358979f * rCells * rCells * rCells;
    long long estimated = (long long)std::ceil(std::max(1.0f, sphereCells) * (float)ppc) + 64;
    const int hardCap = (b->params.maxParticles > 0) ? b->params.maxParticles : (INT_MAX / 4);
    long long limitLL = std::min<long long>(estimated, (long long)std::max(0, hardCap - b->particleCount));
    int limit = (int)std::max<long long>(0, limitLL);
    if (limit > 0 && !ensureParticleCapacity(b, b->particleCount + limit)) {
        limit = std::max(0, b->particleCapacity - b->particleCount);
    }
    // Occupancy of the sphere's cells: in two-phase mode the liquid particles
    // at their current positions only (the air of a cell does not count, as
    // the CPU's reseedCounts: with the bins' total count every cell looked
    // full and the brush injected nothing), dead ones skipped; the recount
    // uses d_binKillL as scratch.  Single phase keeps the bins' counts.
    const int* occupancy = b->d_cellCounts;
    if (b->params.twoPhase) {
        int* liquidCounts = b->d_binKillL;
        if (cudaFail(b, cudaMemsetAsync(liquidCounts, 0, (std::size_t)b->cellCount * sizeof(int)), "liquid count reset")) return;
        if (b->particleCount > 0) {
            tpCountLiquidKernel<<<gridFor(b->particleCount), kThreads>>>(b->d_particles.pos, b->particleCount, liquidCounts,
                                                                          b->nx, b->ny, b->nz, b->dx);
        }
        occupancy = liquidCounts;
    }
    const int before = b->particleCount;
    // SDF solids: the brush wets the open space its centre sees (MACWater3D::brushReference)
    const bool sdfBrush = b->sdf && b->d_solidPhi != nullptr && !sim.solidTest.brushThroughWalls;
    const MACWater3D::Vec3 brushRef = sdfBrush ? sim.brushReference(center) : center;
    if (limit > 0) {
        if (!resetCounter(b, 0)) return;
        addSphereKernel<<<gridFor(b->cellCount), kThreads>>>(
            b->d_particles, b->particleCount, limit, b->d_counters,
            b->d_solid, occupancy, b->d_liquid, b->d_relaxMask,
            b->nx, b->ny, b->nz, b->dx, ppc,
            center.x, center.y, center.z, radius,
            velocity.x, velocity.y, velocity.z, sim.stepCounter,
            sdfBrush ? b->d_solidPhi : nullptr, sdfBrush ? b->d_cellOpen : nullptr, brushRef.x, brushRef.y, brushRef.z);
        int spawned = 0;
        if (!readCounter(b, 0, spawned)) return;
        spawned = std::min(spawned, limit);
        b->particleCount += spawned;
        b->appendedSinceBin += spawned;
        if (spawned > 0) b->relaxPending = true;
    }
    if (b->params.twoPhase) {
        // As the CPU: the air leaves every cell that holds liquid, whether or
        // not the brush added particles this call.
        if (!removeAirInLiquidCellsDevice(b)) return;
    }
    if (sim.desiredMass >= 0.0f && b->particleCount > before) {
        sim.desiredMass += (float)(b->particleCount - before);
    }
    // Interactive brush: refresh only what the next frame needs to show the
    // new liquid (mask + density raster); the next step recomputes stats.
    launchBuildLiquid(b, true, false);
    launchRasterize(b);
    if (cudaFail(b, cudaPeekAtLastError(), "brush kernels")) return;
    sim.lastStats.particleCount = b->particleCount;
    sim.targetMass = (float)b->particleCount;
    if (sim.desiredMass < 0.0f && sim.targetMass > 0.0f) sim.desiredMass = sim.targetMass;
}

// Two-phase air injection (MACWater3D::addAirSourceSphere, mirrors
// addAirSourceSphereCpu): the liquid inside the sphere is dropped (compacted
// by the next binning), the air particles per cell are recounted (the step
// rebuilds these counts at its start anyway) and the sphere's cells are
// topped up to particlesPerCell air particles with the brush velocity.
void water3dCudaAddAirSourceSphere(MACWater3DCudaBackend* backend, MACWater3D& sim,
                                   const MACWater3D::Vec3& center, float radius,
                                   const MACWater3D::Vec3& velocity) {
    MACWater3DCudaBackend* b = backend;
    if (b == nullptr || !b->healthy || !b->allocated) return;
    b->dt = sim.dt;
    b->dx = sim.dx;
    takeParams(b, sim);
    b->openTop = sim.params.openTop;
    if (!b->params.twoPhase || radius <= 0.0f) return;
    if (!ensureTwoPhaseArrays(b)) return;
    const int ppc = std::max(1, b->params.particlesPerCell);
    const int n1 = (int)std::ceil(std::cbrt((float)ppc));

    launchRebuildSolids(b);
    launchBuildFaceHeld(b);
    if (b->appendedSinceBin > 0) {
        if (!binParticles(b)) return;
        b->deadPending = 0;
    }

    // 1. Liquid inside the sphere leaves; the injected mass follows.
    if (b->particleCount > 0) {
        if (!resetCounter(b, 1)) return;
        tpKillLiquidInSphereKernel<<<gridFor(b->particleCount), kThreads>>>(
            b->d_particles.pos, b->particleCount, b->d_counters + 1, center.x, center.y, center.z, radius * radius);
        int dead = 0;
        if (!readCounter(b, 1, dead)) return;
        if (dead > 0) {
            b->deadPending += dead;
            b->massValid = false;
            if (sim.desiredMass >= 0.0f) sim.desiredMass = std::max(0.0f, sim.desiredMass - (float)dead);
            // The liquid volume replaced by air joins the target of the pocket
            // the sphere lies in at the next step (Params::twoPhasePocketVolume).
            if (b->params.twoPhasePocketVolume) {
                MACWater3D::AirInjection a;
                const int ci = clampi3D((int)floorf(center.x / b->dx), 0, b->nx - 1);
                const int cj = clampi3D((int)floorf(center.y / b->dx), 0, b->ny - 1);
                const int ck = clampi3D((int)floorf(center.z / b->dx), 0, b->nz - 1);
                a.cell = idxCell3D(ci, cj, ck, b->nx, b->ny);
                a.volume = (double)dead / (double)ppc;
                sim.airPocketInjections.push_back(a);
            }
        }
    }

    // 2. Air particles per cell at the current positions (scratch: the bin
    //    counts are rebuilt by the next step's sort).
    int* airCounts = b->d_binKillA;
    if (cudaFail(b, cudaMemsetAsync(airCounts, 0, (std::size_t)b->cellCount * sizeof(int)), "air count reset")) return;
    if (b->particleCount > 0) {
        tpCountAirKernel<<<gridFor(b->particleCount), kThreads>>>(b->d_particles.pos, b->particleCount, airCounts,
                                                                   b->nx, b->ny, b->nz, b->dx);
    }

    // 3. Top the sphere's cells up to ppc air particles.
    const float rCells = radius / std::max(1e-6f, b->dx);
    const float sphereCells = (4.0f / 3.0f) * 3.14159265358979f * rCells * rCells * rCells;
    long long estimated = (long long)std::ceil(std::max(1.0f, sphereCells) * (float)ppc) + 64;
    const int hardCap = (b->params.maxParticles > 0) ? b->params.maxParticles : (INT_MAX / 4);
    long long limitLL = std::min<long long>(estimated, (long long)std::max(0, hardCap - b->particleCount));
    int limit = (int)std::max<long long>(0, limitLL);
    if (limit > 0 && !ensureParticleCapacity(b, b->particleCount + limit)) {
        limit = std::max(0, b->particleCapacity - b->particleCount);
    }
    if (limit > 0) {
        if (!resetCounter(b, 0)) return;
        tpAddAirSphereKernel<<<gridFor(b->cellCount), kThreads>>>(
            b->d_particles, b->particleCount, limit, b->d_counters,
            b->d_solid, airCounts, b->nx, b->ny, b->nz, b->dx, ppc, n1,
            center.x, center.y, center.z, radius, velocity.x, velocity.y, velocity.z, sim.stepCounter);
        int spawned = 0;
        if (!readCounter(b, 0, spawned)) return;
        spawned = std::min(spawned, limit);
        b->particleCount += spawned;
        b->appendedSinceBin += spawned;
    }
    launchBuildLiquid(b, true, false);
    launchRasterize(b);
    if (cudaFail(b, cudaPeekAtLastError(), "air brush kernels")) return;
    sim.lastStats.particleCount = b->particleCount;
}

void water3dCudaAddParticlesDirect(MACWater3DCudaBackend* backend, MACWater3D& sim,
                                   const std::vector<MACWater3D::Vec3>& positions,
                                   const std::vector<MACWater3D::Vec3>& velocities) {
    MACWater3DCudaBackend* b = backend;
    if (b == nullptr || !b->healthy || !b->allocated) return;
    if (positions.empty() || positions.size() != velocities.size()) return;

    const int hardCap = (b->params.maxParticles > 0) ? b->params.maxParticles : (INT_MAX / 4);
    int n = (int)std::min<std::size_t>(positions.size(), (std::size_t)std::max(0, hardCap - b->particleCount));
    if (n <= 0) return;
    if (!ensureParticleCapacity(b, b->particleCount + n)) {
        n = std::max(0, b->particleCapacity - b->particleCount);
        if (n <= 0) return;
    }

    std::vector<MACWater3D::Particle> staged((std::size_t)n);
    for (int i = 0; i < n; ++i) {
        MACWater3D::Particle p;
        p.x = positions[(std::size_t)i].x; p.y = positions[(std::size_t)i].y; p.z = positions[(std::size_t)i].z;
        p.u = velocities[(std::size_t)i].x; p.v = velocities[(std::size_t)i].y; p.w = velocities[(std::size_t)i].z;
        staged[(std::size_t)i] = p;
    }
    if (!uploadParticleRange(b, b->particleCount, staged.data(), n)) return;
    if (!resetCounter(b, 1)) return;
    validateAppendedKernel<<<gridFor(n), kThreads>>>(b->d_particles, b->particleCount, n, b->d_solid,
                                                     b->d_counters + 1, b->nx, b->ny, b->nz, b->dx);
    int dead = 0;
    if (!readCounter(b, 1, dead)) return;
    if (n < (int)positions.size()) {
        std::fprintf(stderr, "[water3d CUDA] addParticlesDirect: particle cap reached: %zu requested, %d added (%d outside/solid dropped); "
                             "count before %d, capacity %d, Params::maxParticles %d.\n",
                     positions.size(), n, dead, b->particleCount, b->particleCapacity, b->params.maxParticles);
    }
    b->particleCount += n;
    b->appendedSinceBin += n;
    b->massValid = false;
    if (b->params.twoPhase && !removeAirInLiquidCellsDevice(b)) return;
    if (sim.desiredMass >= 0.0f) sim.desiredMass += (float)std::max(0, n - dead);
    sim.derivedFieldsDirty = true;
    sim.lastStats.particleCount = b->particleCount - dead;
}

// Emitter particles (MACWater3D::emitAfterStep): ready records with phase and
// APIC matrix, appended as they are.  The host placed them outside solids and
// within the particle cap; the validation kernel still drops any that are not
// (counted in the stats).  Liquid in two-phase drops the air of its cells and
// moves the injected mass, as addParticlesDirect does.
void water3dCudaAddParticlesRaw(MACWater3DCudaBackend* backend, MACWater3D& sim,
                                const std::vector<MACWater3D::Particle>& added, bool liquid) {
    MACWater3DCudaBackend* b = backend;
    if (b == nullptr || !b->healthy || !b->allocated || added.empty()) return;
    const int hardCap = (b->params.maxParticles > 0) ? b->params.maxParticles : (INT_MAX / 4);
    int n = (int)std::min<std::size_t>(added.size(), (std::size_t)std::max(0, hardCap - b->particleCount));
    if (n <= 0) return;
    if (!ensureParticleCapacity(b, b->particleCount + n)) {
        n = std::max(0, b->particleCapacity - b->particleCount);
        if (n <= 0) return;
    }
    if (!uploadParticleRange(b, b->particleCount, added.data(), n)) return;
    if (!resetCounter(b, 1)) return;
    validateAppendedKernel<<<gridFor(n), kThreads>>>(b->d_particles, b->particleCount, n, b->d_solid,
                                                     b->d_counters + 1, b->nx, b->ny, b->nz, b->dx);
    int dead = 0;
    if (!readCounter(b, 1, dead)) return;
    if (n < (int)added.size() || dead > 0) {
        std::fprintf(stderr, "[water3d CUDA] emitter: %zu particles requested, %d appended, %d in solids dropped; count %d, cap %d.\n",
                     added.size(), n, dead, b->particleCount, b->params.maxParticles);
    }
    b->particleCount += n;
    b->appendedSinceBin += n;
    b->deadPending += dead;
    b->massValid = false;
    if (liquid) {
        if (b->params.twoPhase && !removeAirInLiquidCellsDevice(b)) return;
        if (sim.desiredMass >= 0.0f) sim.desiredMass += (float)std::max(0, n - dead);
    }
    sim.derivedFieldsDirty = true;
    sim.lastStats.particleCount = b->particleCount - b->deadPending;
}

// The host particle set replaces the device's (MACWater3D::relocateForSolidChange
// edited it after a download of the live particles); the solid change that
// follows rebins them (refreshAfterEdit).
void water3dCudaReplaceParticles(MACWater3DCudaBackend* backend, MACWater3D& sim) {
    MACWater3DCudaBackend* b = backend;
    if (b == nullptr || !b->healthy || !b->allocated) return;
    const int n = (int)std::min<std::size_t>(sim.particles.size(), (std::size_t)(INT_MAX / 4));
    if (!ensureParticleCapacity(b, std::max(n, 1))) {
        std::fprintf(stderr, "[water3d CUDA] solid change: %d particles do not fit the device buffer; its particles stay.\n", n);
        return;
    }
    if (n > 0 && !uploadParticleRange(b, 0, sim.particles.data(), n)) return;
    b->particleCount = n;
    b->appendedSinceBin = n;
    b->deadPending = 0;
    b->massValid = false;
    sim.derivedFieldsDirty = true;
    sim.lastStats.particleCount = n;
}

void water3dCudaStep(MACWater3DCudaBackend* backend, MACWater3D& sim) {
    if (backend == nullptr || !backend->healthy || !backend->allocated) return;
    const auto start = std::chrono::high_resolution_clock::now();
    ++sim.stepCounter;
    if (!runCudaStepInternal(backend, sim)) {
        return;
    }
    const auto end = std::chrono::high_resolution_clock::now();
    const float stepMs = std::chrono::duration<float, std::milli>(end - start).count();
    backend->lastStepMs = stepMs;
    (void)applyCudaStats(backend, sim, stepMs, true);
}

void water3dCudaDownloadHostAll(MACWater3DCudaBackend* backend, MACWater3D& sim) {
    if (backend == nullptr || !backend->healthy || !backend->allocated) return;
    (void)downloadDeviceStateToHost(backend, sim);
}

void water3dCudaDownloadHostVolume(MACWater3DCudaBackend* backend, MACWater3D& sim) {
    if (backend == nullptr || !backend->healthy || !backend->allocated) return;
    (void)downloadVolumeStateToHost(backend, sim);
}

void water3dCudaDownloadHostParticles(MACWater3DCudaBackend* backend, MACWater3D& sim) {
    if (backend == nullptr || !backend->healthy || !backend->allocated) return;
    (void)downloadParticlesToHost(backend, sim);
}

// ---------------------------------------------------------------------------
// Display only: the liquid particles the display raster does not show
// (MACWater3D::sparseDisplayParticles; the viewer draws them as drops).
// ---------------------------------------------------------------------------
namespace {

// A cell-centred field at a point given in cells, trilinear.
__device__ inline float sampleCellsDev(const float* f, float cx, float cy, float cz, int nx, int ny, int nz) {
    const float x = fminf(fmaxf(cx - 0.5f, 0.0f), (float)(nx - 1)), y = fminf(fmaxf(cy - 0.5f, 0.0f), (float)(ny - 1)), z = fminf(fmaxf(cz - 0.5f, 0.0f), (float)(nz - 1));
    const int i0 = min((int)x, nx - 2), j0 = min((int)y, ny - 2), k0 = min((int)z, nz - 2);
    const float tx = x - (float)i0, ty = y - (float)j0, tz = z - (float)k0;
    const float a = f[idxCell3D(i0, j0, k0, nx, ny)] * (1.0f - tx) + f[idxCell3D(i0 + 1, j0, k0, nx, ny)] * tx;
    const float b = f[idxCell3D(i0, j0 + 1, k0, nx, ny)] * (1.0f - tx) + f[idxCell3D(i0 + 1, j0 + 1, k0, nx, ny)] * tx;
    const float c = f[idxCell3D(i0, j0, k0 + 1, nx, ny)] * (1.0f - tx) + f[idxCell3D(i0 + 1, j0, k0 + 1, nx, ny)] * tx;
    const float d = f[idxCell3D(i0, j0 + 1, k0 + 1, nx, ny)] * (1.0f - tx) + f[idxCell3D(i0 + 1, j0 + 1, k0 + 1, nx, ny)] * tx;
    return (a * (1.0f - ty) + b * ty) * (1.0f - tz) + (c * (1.0f - ty) + d * ty) * tz;
}

__global__ void sparseParticlesKernel(const float4* pos, int count, const float* water, int nx, int ny, int nz, float invDx,
                                      float iso, float ex, float ey, float ez, bool occlude, float* out, int cap, int* found) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const float4 p = pos[idx];
    if (!devLive(p) || devAir(p)) return;
    const float cx = p.x * invDx, cy = p.y * invDx, cz = p.z * invDx;
    if (sampleCellsDev(water, cx, cy, cz, nx, ny, nz) >= iso) return;
    if (occlude) {
        // towards the eye a cell at a time: drawn water in front hides it
        float ux = ex * invDx - cx, uy = ey * invDx - cy, uz = ez * invDx - cz;
        const float len = sqrtf(ux * ux + uy * uy + uz * uz);
        if (len > 1.0e-6f) {
            ux /= len; uy /= len; uz /= len;
            const int steps = (int)fminf(len, (float)(nx + ny + nz));
            for (int s = 1; s <= steps; ++s) {
                const float x = cx + ux * (float)s, y = cy + uy * (float)s, z = cz + uz * (float)s;
                if (x < 0.0f || y < 0.0f || z < 0.0f || x > (float)nx || y > (float)ny || z > (float)nz) break;
                if (sampleCellsDev(water, x, y, z, nx, ny, nz) >= iso) return;
            }
        }
    }
    const int slot = atomicAdd(found, 1);
    if (slot < cap) { out[3 * slot] = p.x; out[3 * slot + 1] = p.y; out[3 * slot + 2] = p.z; }
}

}  // namespace

int water3dCudaSparseParticles(MACWater3DCudaBackend* b, MACWater3D& sim, float iso, const float* eye, int cap, std::vector<float>& out) {
    (void)sim;
    out.clear();
    if (b == nullptr || !b->healthy || !b->allocated) return -1;
    if (cap <= 0 || b->particleCount <= 0 || b->nx < 2 || b->ny < 2 || b->nz < 2) return 0;
    if (!ensureWaterBlurred(b)) return -1;
    if (b->sparseCap < cap) {
        freeArray(b->d_sparseOut);
        b->sparseCap = 0;
        if (!allocArray(b->d_sparseOut, (std::size_t)cap * 3u, "sparse particles")) return -1;
        b->sparseCap = cap;
    }
    if (b->d_sparseCount == nullptr && !allocArray(b->d_sparseCount, 1, "sparse particle count")) return -1;
    if (cudaMemset(b->d_sparseCount, 0, sizeof(int)) != cudaSuccess) return -1;
    sparseParticlesKernel<<<gridFor(b->particleCount), kThreads>>>(b->d_particles.pos, b->particleCount, b->d_water, b->nx, b->ny, b->nz, 1.0f / b->dx,
                                                                   iso, eye ? eye[0] : 0.0f, eye ? eye[1] : 0.0f, eye ? eye[2] : 0.0f, eye != nullptr,
                                                                   b->d_sparseOut, cap, b->d_sparseCount);
    int found = 0;
    if (cudaMemcpy(&found, b->d_sparseCount, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
    const int n = std::min(found, cap);
    out.resize((std::size_t)n * 3u);
    if (n > 0 && cudaMemcpy(out.data(), b->d_sparseOut, (std::size_t)n * 3u * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) { out.clear(); return -1; }
    return found;
}

bool water3dCudaBlitVolumeToGL(MACWater3DCudaBackend* b, MACWater3D& sim,
                               unsigned int volumeTex, unsigned int solidTex, int bounds[6]) {
    (void)sim;
#if !W3D_HAVE_GL_INTEROP
    (void)b; (void)volumeTex; (void)solidTex; (void)bounds;
    return false;
#else
    if (b == nullptr || !b->healthy || !b->allocated || b->glInteropFailed) return false;
    if (volumeTex == 0 || solidTex == 0 || bounds == nullptr) return false;
    const int n = b->cellCount;
    if (!ensureWaterBlurred(b)) return false;

    auto fail = [&](const char* what, cudaError_t err) {
        (void)cudaGetLastError();
        std::fprintf(stderr, "[water3d CUDA] OpenGL interop %s failed (%s); the viewer uploads the volume from the host.\n",
                     what, cudaGetErrorString(err));
        unregisterGLTextures(b);
        b->glInteropFailed = true;
        return false;
    };

    // (Re)register when the textures or their storage (grid size) changed.
    if (b->glVolumeTex != volumeTex || b->glSolidTex != solidTex ||
        b->glNx != b->nx || b->glNy != b->ny || b->glNz != b->nz) {
        unregisterGLTextures(b);
        cudaGraphicsResource* volRes = nullptr;
        cudaGraphicsResource* solRes = nullptr;
        cudaError_t err = cudaGraphicsGLRegisterImage(&volRes, volumeTex, GL_TEXTURE_3D, cudaGraphicsRegisterFlagsWriteDiscard);
        if (err != cudaSuccess) return fail("texture registration", err);
        b->glVolumeRes = volRes;
        err = cudaGraphicsGLRegisterImage(&solRes, solidTex, GL_TEXTURE_3D, cudaGraphicsRegisterFlagsWriteDiscard);
        if (err != cudaSuccess) return fail("texture registration", err);
        b->glSolidRes = solRes;
        b->glVolumeTex = volumeTex;
        b->glSolidTex = solidTex;
        b->glNx = b->nx; b->glNy = b->ny; b->glNz = b->nz;
    }
    if (b->d_waterHalf == nullptr && !allocArray(b->d_waterHalf, (std::size_t)n, "half volume")) return false;
    if (b->d_bounds == nullptr && !allocArray(b->d_bounds, 6, "volume bounds")) return false;

    floatToHalfKernel<<<gridFor(n), kThreads>>>(b->d_water, b->d_waterHalf, n);
    initBoundsKernel<<<1, 32>>>(b->d_bounds, b->nx, b->ny, b->nz);
    activeBoundsKernel<<<gridFor(n), kThreads>>>(b->d_water, b->d_solid, b->nx, b->ny, b->nz, 1.0e-4f, b->d_bounds);

    cudaGraphicsResource* res[2] = {static_cast<cudaGraphicsResource*>(b->glVolumeRes),
                                    static_cast<cudaGraphicsResource*>(b->glSolidRes)};
    cudaError_t err = cudaGraphicsMapResources(2, res, 0);
    if (err != cudaSuccess) return fail("map", err);
    cudaArray_t volumeArray = nullptr;
    cudaArray_t solidArray = nullptr;
    err = cudaGraphicsSubResourceGetMappedArray(&volumeArray, res[0], 0, 0);
    if (err == cudaSuccess) err = cudaGraphicsSubResourceGetMappedArray(&solidArray, res[1], 0, 0);
    if (err == cudaSuccess) {
        cudaMemcpy3DParms p = {};
        p.srcPtr = make_cudaPitchedPtr(b->d_waterHalf, (std::size_t)b->nx * sizeof(unsigned short), (std::size_t)b->nx, (std::size_t)b->ny);
        p.dstArray = volumeArray;
        p.extent = make_cudaExtent((std::size_t)b->nx, (std::size_t)b->ny, (std::size_t)b->nz);
        p.kind = cudaMemcpyDeviceToDevice;
        err = cudaMemcpy3DAsync(&p, 0);
    }
    if (err == cudaSuccess) {
        cudaMemcpy3DParms q = {};
        q.srcPtr = make_cudaPitchedPtr(b->d_solid, (std::size_t)b->nx, (std::size_t)b->nx, (std::size_t)b->ny);
        q.dstArray = solidArray;
        q.extent = make_cudaExtent((std::size_t)b->nx, (std::size_t)b->ny, (std::size_t)b->nz);
        q.kind = cudaMemcpyDeviceToDevice;
        err = cudaMemcpy3DAsync(&q, 0);
    }
    const cudaError_t unmapErr = cudaGraphicsUnmapResources(2, res, 0);
    if (err != cudaSuccess) return fail("copy", err);
    if (unmapErr != cudaSuccess) return fail("unmap", unmapErr);
    W3D_CUDA_TRY(b, cudaMemcpy(bounds, b->d_bounds, 6 * sizeof(int), cudaMemcpyDeviceToHost));
    return true;
#endif
}

void water3dCudaDownloadHostDebugField(MACWater3DCudaBackend* backend, MACWater3D& sim,
                                       MACWater3D::DebugField field) {
    if (backend == nullptr || !backend->healthy || !backend->allocated) return;
    switch (field) {
        case MACWater3D::DebugField::Water:
            (void)downloadVolumeStateToHost(backend, sim);
            break;
        case MACWater3D::DebugField::Pressure:
            (void)downloadPressureStateToHost(backend, sim);
            break;
        case MACWater3D::DebugField::Divergence:
        case MACWater3D::DebugField::Speed:
            (void)downloadDerivedStateToHost(backend, sim);
            break;
        case MACWater3D::DebugField::LevelSet:
            (void)downloadTwoPhaseHostFields(backend, sim);
            break;
    }
}

#endif
