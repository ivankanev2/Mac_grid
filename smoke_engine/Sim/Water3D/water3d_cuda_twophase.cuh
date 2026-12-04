// -----------------------------------------------------------------------------
// MultiFLIP two-phase mode on the device (Boyd & Bridson 2012).  Textually
// included by water3d_cuda_backend.cu after the single-phase kernels (same
// translation unit, same anonymous namespace), so it uses the helpers defined
// there.  Every stage mirrors the CPU reference in Water3D/water3d_twophase.h
// and the order of MACWater3D::stepCpuTwoPhase; see the comments there for the
// algorithm.  Differences from the CPU are noted at each kernel:
//   - the fast sweeping of the level set runs as a Jacobi iteration of the same
//     Godunov update (kTPSweepIters passes, the independent solves of a step
//     batched into the same launches): within the 4 dx cap every value
//     depends on a chain of at most 4*sqrt(3) ~ 7 upwind cells, so the iterate
//     is the exact discrete solution there and both backends clamp the rest;
//   - the pressure solve is the same double-precision MGPCG (Galerkin
//     coarsening, red-black Gauss-Seidel; red-black is order independent
//     within a colour, so the device V-cycle matches the CPU V-cycle up to
//     rounding): the finest level launches its passes, every coarser level
//     runs in one cooperative kernel, and the CG loop keeps its scalars and
//     stopping rule on the device (see the solver section);
//   - particles are appended in cell order instead of scan order and the
//     reseed random seeds follow the per-cell counters (as in single phase).
// -----------------------------------------------------------------------------
#include <cooperative_groups.h>

namespace cg = cooperative_groups;

namespace {

constexpr float kTPFar = 1.0e30f;
constexpr uint8_t kTPUnknown = 0;
constexpr uint8_t kTPFixed = 1;
constexpr uint8_t kTPExcluded = 2;
// Jacobi passes of the Eikonal update per distance solve (see the header comment).
constexpr int kTPSweepIters = 10;
// Multigrid: the levels below the finest run in one cooperative kernel
// (kTPCoopThreads per block); levels of at most kTPBlockLevelMaxCells cells
// run on one block of it, staged in shared memory (the coarsest on one warp).
// Without cooperative launch, levels of at most kTPFusedMaxCells cells run in
// the same kernel as a single block.
constexpr int kTPCoopThreads = 128;
constexpr int kTPBlockLevelMaxCells = 256;
// Smoother divisor: false = divide by diag like the CPU (bitwise the CPU's
// update); true = multiply by the precomputed 1 / diag (last-bit difference,
// measured 10-15 % faster at 48^3 and no faster at 90^3, where the passes
// are bandwidth bound: see IMPLEMENTATION_STATUS.md).
constexpr bool kTPSmootherReciprocal = false;
constexpr int kTPFusedMaxCells = 8192;
constexpr int kTPFusedThreads = 256;   // also the kernel's launch bound (255 registers for the staged solves)
constexpr int kTPWarpSolveMaxCells = 256;
constexpr int kTPMaxLevels = 10;
constexpr int kNumTPCounters = 32;
enum TPCounter : int {
    kTPCntHasL = 0, kTPCntHasA, kTPCntEscaped, kTPCntBumped, kTPCntAirDemand, kTPCntSpawn,
    kTPCntLiquidFromPhi, kTPCntAirSpawned, kTPCntAirThinned, kTPCntLiquidThinned, kTPCntNLiq, kTPCntNAir,
    kTPCntLiquidTotal, kTPCntAirTotal, kTPCntSeedCells, kTPCntDeleteSlot, kTPCntDeficit, kTPCntDead, kTPCntKilled
};


// Signed float atomics for the level-set carving (CAS loops; a few hundred
// particles write a sphere each).
__device__ inline void atomicMaxFloatDev(float* addr, float v) {
    int* ia = reinterpret_cast<int*>(addr);
    int old = *ia;
    while (__int_as_float(old) < v) {
        const int prev = atomicCAS(ia, old, __float_as_int(v));
        if (prev == old) break;
        old = prev;
    }
}

__device__ inline void atomicMinFloatDev(float* addr, float v) {
    int* ia = reinterpret_cast<int*>(addr);
    int old = *ia;
    while (__int_as_float(old) > v) {
        const int prev = atomicCAS(ia, old, __float_as_int(v));
        if (prev == old) break;
        old = prev;
    }
}

// Trilinear sample of a cell-centred field (MACWater3D::sampleCellCentered).
__device__ inline float sampleCellCenteredDev(const float* field, float x, float y, float z,
                                              float dx, int nx, int ny, int nz) {
    const float fx = x / dx - 0.5f;
    const float fy = y / dx - 0.5f;
    const float fz = z / dx - 0.5f;
    const int i0 = clampi3D((int)floorf(fx), 0, nx - 1);
    const int j0 = clampi3D((int)floorf(fy), 0, ny - 1);
    const int k0 = clampi3D((int)floorf(fz), 0, nz - 1);
    const int i1 = min(i0 + 1, nx - 1);
    const int j1 = min(j0 + 1, ny - 1);
    const int k1 = min(k0 + 1, nz - 1);
    const float tx = clampf3D(fx - (float)i0, 0.0f, 1.0f);
    const float ty = clampf3D(fy - (float)j0, 0.0f, 1.0f);
    const float tz = clampf3D(fz - (float)k0, 0.0f, 1.0f);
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
                value += wx * wy * wz * field[idxCell3D(ii, jj, kk, nx, ny)];
            }
        }
    }
    return value;
}

__device__ inline bool tpSolidAtDev(const uint8_t* solid, int i, int j, int k, int nx, int ny, int nz) {
    if (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz) return true;
    return solid[idxCell3D(i, j, k, nx, ny)] != 0;
}

// ---------------------------------------------------------------------------
// Per-phase particle counts.  The bins' counts per phase (binCountL /
// binCountA of the CPU) are kept by the sort itself (water3d_cuda_backend.cu,
// binCountKernel / gridToParticlesAdvectKernel), and the sorted positions
// with their phase tag are the position array of the particles.
// ---------------------------------------------------------------------------
// Liquid particles per cell at the current positions (after the bumping moved
// them); the density projection reads the count like buildReseedCounts.
__global__ void tpCountLiquidKernel(const float4* pos, int count, int* countL,
                                    int nx, int ny, int nz, float dx) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const float4 p = pos[idx];
    if (!devLive(p) || devAir(p)) return;
    int i, j, k;
    cellOf(p.x, p.y, p.z, dx, nx, ny, nz, i, j, k);
    atomicAdd(countL + idxCell3D(i, j, k, nx, ny), 1);
}

// ---------------------------------------------------------------------------
// Initial air fill (MACWater3D::seedAirPhase): every non-solid cell without a
// liquid or air particle receives particlesPerCell air particles at rest on
// the same jittered lattice as the CPU.  The first kernel counts the cells.
// ---------------------------------------------------------------------------
__global__ void tpSeedAirCountKernel(const int* countL, const int* countA, const uint8_t* solid, int cellCount, int* out,
                                     const float* cellOpen, const float* fu, const float* fv, const float* fw,
                                     int nx, int ny, int nz) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int c = 0;
    if (idx < cellCount && !solid[idx] && countL[idx] == 0 && countA[idx] == 0 &&
        !cutCellNextToLiquidDev(idx, countL, cellOpen, fu, fv, fw, nx, ny, nz)) c = 1;
    for (int o = 16; o > 0; o >>= 1) c += __shfl_down_sync(0xffffffffu, c, o);
    if ((threadIdx.x & 31) == 0 && c) atomicAdd(out, c);
}

__global__ void tpSeedAirKernel(DevParticles P, int base, int limit, int* spawnCounter,
                                const int* countL, const int* countA, const uint8_t* solid,
                                int nx, int ny, int nz, float dx, int ppc, int n1,
                                const float* cellOpen, const float* fu, const float* fv, const float* fw,
                                const float* solidPhi) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int cellCount = nx * ny * nz;
    if (idx >= cellCount) return;
    if (solid[idx] || countL[idx] > 0 || countA[idx] > 0) return;
    if (cutCellNextToLiquidDev(idx, countL, cellOpen, fu, fv, fw, nx, ny, nz)) return;
    int i, j, k;
    decode3(idx, nx, ny, i, j, k);
    const int slot0 = atomicAdd(spawnCounter, ppc);
    int made = 0;
    for (int c = 0; c < n1 && made < ppc; ++c)
        for (int b = 0; b < n1 && made < ppc; ++b)
            for (int a = 0; a < n1 && made < ppc; ++a) {
                const int slot = slot0 + made;
                if (slot >= limit) return;
                unsigned int seed = (unsigned int)(i + 73856093U * j + 19349663U * k + 83492791U * (made + 1));
                MACWater3D::Particle p;
                p.x = (i + (a + 0.5f + 0.3f * (rand01FromSeed(seed) - 0.5f)) / n1) * dx;
                p.y = (j + (b + 0.5f + 0.3f * (rand01FromSeed(seed) - 0.5f)) / n1) * dx;
                p.z = (k + (c + 0.5f + 0.3f * (rand01FromSeed(seed) - 0.5f)) / n1) * dx;
                p.u = p.v = p.w = 0.0f;
                p.age = 0.0f;
                p.c00 = p.c01 = p.c02 = 0.0f;
                p.c10 = p.c11 = p.c12 = 0.0f;
                p.c20 = p.c21 = p.c22 = 0.0f;
                p.phase = MACWater3D::kPhaseAir;
                devStoreParticle(P, base + slot, p);
                // SDF solids: a position inside the solid would be pushed out
                // into a neighbouring (possibly liquid) cell: dead slot instead
                if (solidPhi != nullptr && solidPhiDev(solidPhi, p.x, p.y, p.z, nx, ny, nz, dx, nullptr, nullptr, nullptr) < kSdfParticleGap * dx)
                    devKill(P, base + slot);
                ++made;
            }
}

// Toggle off: the air particles are dropped (compacted by the next binning).
__global__ void tpKillAirKernel(DevParticles P, int count, int* deadCounter) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const float4 p = P.pos[idx];
    if (!devLive(p) || !devAir(p)) return;
    devKill(P, idx);
    atomicAdd(deadCounter, 1);
}

// After liquid was injected (brush, direct injection): the air particles of
// every cell that holds liquid are dropped (MACWater3D::removeAirInLiquidCells:
// liquid counts at the current positions, the new particles included).
__global__ void tpKillAirInLiquidCellsKernel(DevParticles P, int count, const int* liquidCounts,
                                             int* deadCounter, int nx, int ny, int nz, float dx,
                                             const float* cellOpen, const float* fu, const float* fv, const float* fw) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const float4 p = P.pos[idx];
    if (!devLive(p) || !devAir(p)) return;
    int i, j, k;
    cellOf(p.x, p.y, p.z, dx, nx, ny, nz, i, j, k);
    const int cell = idxCell3D(i, j, k, nx, ny);
    if (liquidCounts[cell] <= 0 && !cutCellNextToLiquidDev(cell, liquidCounts, cellOpen, fu, fv, fw, nx, ny, nz)) return;
    devKill(P, idx);
    atomicAdd(deadCounter, 1);
}

// Air injection (MACWater3D::addAirSourceSphereCpu): the liquid inside the
// sphere is dropped, air particles per cell are counted, and the sphere's
// cells are topped up to ppc air particles moving with the brush velocity.
__global__ void tpKillLiquidInSphereKernel(float4* pos, int count, int* deadCounter,
                                           float cx, float cy, float cz, float r2) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const float4 p = pos[idx];
    if (!devLive(p) || devAir(p)) return;
    const float ex = p.x - cx, ey = p.y - cy, ez = p.z - cz;
    if (ex * ex + ey * ey + ez * ez > r2) return;
    pos[idx].w = -1.0f;
    atomicAdd(deadCounter, 1);
}

__global__ void tpCountAirKernel(const float4* pos, int count, int* countA,
                                 int nx, int ny, int nz, float dx) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const float4 p = pos[idx];
    if (!devLive(p) || !devAir(p)) return;
    int i, j, k;
    cellOf(p.x, p.y, p.z, dx, nx, ny, nz, i, j, k);
    atomicAdd(countA + idxCell3D(i, j, k, nx, ny), 1);
}

__global__ void tpAddAirSphereKernel(DevParticles P, int base, int limit, int* spawnCounter,
                                     const uint8_t* solid, const int* countA,
                                     int nx, int ny, int nz, float dx, int ppc, int n1,
                                     float cx, float cy, float cz, float radius,
                                     float velX, float velY, float velZ, int stepCounter) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int cellCount = nx * ny * nz;
    if (idx >= cellCount) return;
    if (solid[idx]) return;
    int i, j, k;
    decode3(idx, nx, ny, i, j, k);
    const float x = (i + 0.5f) * dx, y = (j + 0.5f) * dx, z = (k + 0.5f) * dx;
    const float d2 = (x - cx) * (x - cx) + (y - cy) * (y - cy) + (z - cz) * (z - cz);
    if (d2 > radius * radius) return;
    const int have = (countA != nullptr) ? countA[idx] : 0;
    if (have >= ppc) return;
    const int slot0 = atomicAdd(spawnCounter, ppc - have);
    int made = 0, spawned = 0;
    for (int c = 0; c < n1 && made < ppc; ++c)
        for (int b = 0; b < n1 && made < ppc; ++b)
            for (int a = 0; a < n1 && made < ppc; ++a) {
                if (made < have) { ++made; continue; }   // lattice slots already taken
                const int slot = slot0 + spawned;
                if (slot >= limit) return;
                unsigned int seed = (unsigned int)(i + 73856093U * j + 19349663U * k + 83492791U * (made + 1) + stepCounter * 131U);
                MACWater3D::Particle p;
                p.x = (i + (a + 0.5f + 0.3f * (rand01FromSeed(seed) - 0.5f)) / n1) * dx;
                p.y = (j + (b + 0.5f + 0.3f * (rand01FromSeed(seed) - 0.5f)) / n1) * dx;
                p.z = (k + (c + 0.5f + 0.3f * (rand01FromSeed(seed) - 0.5f)) / n1) * dx;
                p.u = velX; p.v = velY; p.w = velZ;
                p.age = 0.0f;
                p.c00 = p.c01 = p.c02 = 0.0f;
                p.c10 = p.c11 = p.c12 = 0.0f;
                p.c20 = p.c21 = p.c22 = 0.0f;
                p.phase = MACWater3D::kPhaseAir;
                devStoreParticle(P, base + slot, p);
                ++made; ++spawned;
            }
}

// ---------------------------------------------------------------------------
// Level set (MACWater3D::buildLevelSet).
// ---------------------------------------------------------------------------
// 1. Distance to the nearest particle of each phase at the cell centre minus
//    r_s, from the 27 surrounding bins: one warp per cell; the three bins of
//    a row along x are one contiguous run of the sorted particles, so the
//    lanes sweep nine runs and reduce.  A cell holding particles of a phase
//    is inside that phase (small negative marker); nothing within the search
//    radius is far.
__global__ void tpNearestKernel(const float4* pos, const int* cellOffsets, const int* countL, const int* countA,
                                const uint8_t* solid, float* rawL, float* rawA,
                                int nx, int ny, int nz, float dx, float rs, float searchMax, float insideMarker) {
    const int lane = (int)(threadIdx.x & 31);
    const int idx = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int cellCount = nx * ny * nz;
    if (idx >= cellCount) return;
    if (solid[idx]) {
        if (lane == 0) { rawL[idx] = kTPFar; rawA[idx] = kTPFar; }
        return;
    }
    int i, j, k;
    decode3(idx, nx, ny, i, j, k);
    const float cx = (i + 0.5f) * dx, cy = (j + 0.5f) * dx, cz = (k + 0.5f) * dx;
    const int i0 = max(i - 1, 0), i1 = min(i + 1, nx - 1);
    // The nine row runs: lane r < 9 fetches row r's start, lane 9 + r its end
    // (one memory round trip for all offsets; rows outside the grid are empty).
    int rowOff = 0;
    if (lane < 18) {
        const int r = (lane < 9) ? lane : lane - 9;
        const int jj = j + (r % 3) - 1, kk = k + (r / 3) - 1;
        if (jj >= 0 && jj < ny && kk >= 0 && kk < nz) {
            rowOff = (lane < 9) ? cellOffsets[idxCell3D(i0, jj, kk, nx, ny)]
                                : cellOffsets[idxCell3D(i1, jj, kk, nx, ny) + 1];
        }
    }
    float minL = kTPFar, minA = kTPFar;
    auto consider = [&](const float4& q) {
        if (q.w < 0.0f) return;
        const float ex = q.x - cx, ey = q.y - cy, ez = q.z - cz;
        const float d2 = ex * ex + ey * ey + ez * ez;
        if (q.w > 0.5f) minA = fminf(minA, d2);
        else minL = fminf(minL, d2);
    };
    const float4 none = make_float4(0.0f, 0.0f, 0.0f, -1.0f);
    // Three rows at a time, two particles per lane and row issued together
    // (64 per row covers the usual runs); longer runs finish in the loop.
#pragma unroll
    for (int g = 0; g < 3; ++g) {
        int starts[3], ends[3];
        float4 q[6];
#pragma unroll
        for (int rr = 0; rr < 3; ++rr) {
            starts[rr] = __shfl_sync(0xffffffffu, rowOff, 3 * g + rr);
            ends[rr] = __shfl_sync(0xffffffffu, rowOff, 9 + 3 * g + rr);
            const int b = starts[rr] + lane;
            q[2 * rr] = (b < ends[rr]) ? pos[b] : none;
            q[2 * rr + 1] = (b + 32 < ends[rr]) ? pos[b + 32] : none;
        }
#pragma unroll
        for (int rr = 0; rr < 3; ++rr) {
            consider(q[2 * rr]);
            consider(q[2 * rr + 1]);
            for (int b = starts[rr] + 64 + lane; b < ends[rr]; b += 32) consider(pos[b]);
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        minL = fminf(minL, __shfl_xor_sync(0xffffffffu, minL, o));
        minA = fminf(minA, __shfl_xor_sync(0xffffffffu, minA, o));
    }
    if (lane != 0) return;
    auto signedDist = [&](float min2, int count) -> float {
        if (min2 >= kTPFar) return kTPFar;
        const float d = sqrtf(min2);
        if (d > searchMax) return kTPFar;
        float r = d - rs;
        if (count > 0 && r > insideMarker) r = insideMarker;
        return r;
    };
    rawL[idx] = signedDist(minL, countL[idx]);
    rawA[idx] = signedDist(minA, countA[idx]);
}

// Godunov upwind update of |grad f| = 1 (water3d_twophase::eikonalUpdate).
__device__ inline float tpEikonalUpdateDev(float a0, float a1, float a2, float h) {
    float a[3] = {a0, a1, a2};
    if (a[0] > a[1]) { const float t = a[0]; a[0] = a[1]; a[1] = t; }
    if (a[1] > a[2]) { const float t = a[1]; a[1] = a[2]; a[2] = t; }
    if (a[0] > a[1]) { const float t = a[0]; a[0] = a[1]; a[1] = t; }
    float x = a[0] + h;
    if (a[1] < kTPFar && x > a[1]) {
        const float s = 2.0f * h * h - (a[0] - a[1]) * (a[0] - a[1]);
        x = (s > 0.0f) ? 0.5f * (a[0] + a[1] + sqrtf(s)) : a[1];
        if (a[2] < kTPFar && x > a[2]) {
            const float sum = a[0] + a[1] + a[2];
            const float t = sum * sum - 3.0f * (a[0] * a[0] + a[1] * a[1] + a[2] * a[2] - h * h);
            if (t > 0.0f) x = (sum + sqrtf(t)) / 3.0f;
        }
    }
    return x;
}

// One Jacobi pass of the Eikonal update on the unknown cells (fixed and
// excluded cells are copied; excluded cells read as far).  A launch covers
// up to four independent problems (blocksPer blocks each): the distance
// solves of a step come in independent groups, so a group shares its passes.
struct TPEikProblemDev {
    const float* in;
    float* out;
    const uint8_t* state;
};
// Named members, picked with a switch: a parameter array indexed at run
// time would be copied to local memory by every thread.
struct TPEikBatch {
    TPEikProblemDev p0, p1, p2, p3;
    int count;
    int blocksPer;
};

__device__ inline const TPEikProblemDev& tpEikProblem(const TPEikBatch& B, int p) {
    switch (p) {
        case 0: return B.p0;
        case 1: return B.p1;
        case 2: return B.p2;
        default: return B.p3;
    }
}

__global__ void tpEikonalJacobiKernel(TPEikBatch B, int nx, int ny, int nz, float h) {
    const int p = (int)blockIdx.x / B.blocksPer;
    const int idx = ((int)blockIdx.x - p * B.blocksPer) * (int)blockDim.x + (int)threadIdx.x;
    const int cellCount = nx * ny * nz;
    if (idx >= cellCount) return;
    const TPEikProblemDev& P = tpEikProblem(B, p);
    const float* in = P.in;
    float* out = P.out;
    const uint8_t* state = P.state;
    const float cur = in[idx];
    if (state[idx] != kTPUnknown) { out[idx] = cur; return; }
    int i, j, k;
    decode3(idx, nx, ny, i, j, k);
    auto at = [&](int ii, int jj, int kk) -> float {
        if (ii < 0 || jj < 0 || kk < 0 || ii >= nx || jj >= ny || kk >= nz) return kTPFar;
        const int id = idxCell3D(ii, jj, kk, nx, ny);
        if (state[id] == kTPExcluded) return kTPFar;
        return in[id];
    };
    const float ax = fminf(at(i - 1, j, k), at(i + 1, j, k));
    const float ay = fminf(at(i, j - 1, k), at(i, j + 1, k));
    const float az = fminf(at(i, j, k - 1), at(i, j, k + 1));
    if (ax >= kTPFar && ay >= kTPFar && az >= kTPFar) { out[idx] = cur; return; }
    const float x = tpEikonalUpdateDev(ax, ay, az, h);
    out[idx] = (x < cur) ? x : cur;
}


// 2a. Positive side of one phase: the near band is fixed, the inside excluded.
__global__ void tpLsInitOutsideKernel(const float* raw, const uint8_t* solid, uint8_t* state, float* work,
                                      int cellCount, int* anyFixed) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int fixed = 0;
    if (idx < cellCount) {
        const float r = raw[idx];
        if (solid[idx]) { state[idx] = kTPExcluded; work[idx] = kTPFar; }
        else if (r < kTPFar && r >= 0.0f) { state[idx] = kTPFixed; work[idx] = r; fixed = 1; }
        else if (r < 0.0f) { state[idx] = kTPExcluded; work[idx] = kTPFar; }
        else { state[idx] = kTPUnknown; work[idx] = kTPFar; }
    }
    if (__ballot_sync(0xffffffffu, fixed) != 0u && (threadIdx.x & 31) == 0) atomicOr(anyFixed, 1);
}

// 2b. Negative side: the band seeds -r, the inside is unknown, the rest excluded.
__global__ void tpLsInitInsideKernel(const float* raw, const uint8_t* solid, uint8_t* state, float* inside, int cellCount) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= cellCount) return;
    const float r = raw[idx];
    if (solid[idx]) { state[idx] = kTPExcluded; inside[idx] = kTPFar; }
    else if (r < kTPFar && r >= 0.0f) { state[idx] = kTPFixed; inside[idx] = -r; }
    else if (r < 0.0f) { state[idx] = kTPUnknown; inside[idx] = kTPFar; }
    else { state[idx] = kTPExcluded; inside[idx] = kTPFar; }
}

// 2c. Signed distance of one phase, clamped to +-cap.
__global__ void tpLsFinalizePhaseKernel(float* raw, const float* work, const float* inside, const uint8_t* solid,
                                        int cellCount, float cap) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= cellCount) return;
    const float r = raw[idx];
    if (solid[idx]) { raw[idx] = kTPFar; return; }
    if (r < 0.0f) {
        const float v = inside[idx];
        raw[idx] = (v >= kTPFar) ? -cap : -clampf3D(v, 0.0f, cap);
    } else if (r < kTPFar) {
        raw[idx] = fminf(r, cap);
    } else {
        const float v = work[idx];
        raw[idx] = (v >= kTPFar) ? cap : fminf(v, cap);
    }
}

// 3. Merge (paper eq. 7); a missing phase leaves the other alone.
__global__ void tpLsMergeKernel(const float* rawL, const float* rawA, const uint8_t* solid, float* phi,
                                int cellCount, const int* hasFlags, float cap, bool liquidInterface) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= cellCount) return;
    if (solid[idx]) { phi[idx] = kTPFar; return; }
    const bool hasL = hasFlags[0] != 0, hasA = hasFlags[1] != 0;
    float v;
    // Liquid-defined interface (Params::twoPhaseLiquidInterface): the
    // liquid's own distance, shared with the air only where the air's
    // particle spheres reach into it (rawA < 0: the zero is then where the
    // two distances are equal); otherwise midway everywhere (paper eq. 7).
    if (hasL && hasA) v = liquidInterface ? rawL[idx] - fminf(0.0f, rawA[idx]) : 0.5f * (rawL[idx] - rawA[idx]);
    else if (hasL) v = rawL[idx];
    else if (hasA) v = -rawA[idx];
    else v = cap;
    phi[idx] = v;
}

// 4. Isolated cells (sign unlike all 26 neighbours) are flipped.
__global__ void tpLsFlipDetectKernel(const float* phi, const uint8_t* solid, uint8_t* flip, int nx, int ny, int nz) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int cellCount = nx * ny * nz;
    if (idx >= cellCount) return;
    flip[idx] = 0;
    if (solid[idx]) return;
    int i, j, k;
    decode3(idx, nx, ny, i, j, k);
    const bool neg = phi[idx] < 0.0f;
    bool anyNeighbour = false, anySame = false;
    for (int dk = -1; dk <= 1 && !anySame; ++dk) {
        const int kk = k + dk; if (kk < 0 || kk >= nz) continue;
        for (int dj = -1; dj <= 1 && !anySame; ++dj) {
            const int jj = j + dj; if (jj < 0 || jj >= ny) continue;
            for (int di = -1; di <= 1; ++di) {
                const int ii = i + di; if (ii < 0 || ii >= nx) continue;
                if (di == 0 && dj == 0 && dk == 0) continue;
                const int nid = idxCell3D(ii, jj, kk, nx, ny);
                if (solid[nid]) continue;
                anyNeighbour = true;
                if ((phi[nid] < 0.0f) == neg) { anySame = true; break; }
            }
        }
    }
    if (anyNeighbour && !anySame) flip[idx] = 1;
}

__global__ void tpLsFlipApplyKernel(float* phi, const uint8_t* flip, int cellCount, float dx) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= cellCount) return;
    if (!flip[idx]) return;
    float v = -phi[idx];
    if (v == 0.0f) v = -0.01f * dx;
    phi[idx] = v;
}

// 5. Redistancing seeds: interface cells take the distance implied by the
//    zero crossings on their faces; the rest is unknown.
__global__ void tpLsRedistInitKernel(const float* phi, const uint8_t* solid, float* work, uint8_t* state,
                                     int nx, int ny, int nz, float dx) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int cellCount = nx * ny * nz;
    if (idx >= cellCount) return;
    if (solid[idx]) { work[idx] = kTPFar; state[idx] = kTPExcluded; return; }
    int i, j, k;
    decode3(idx, nx, ny, i, j, k);
    const float pc = phi[idx];
    const bool neg = pc < 0.0f;
    float invSum = 0.0f;
    int count = 0;
    auto cross = [&](int ii, int jj, int kk) {
        if (ii < 0 || jj < 0 || kk < 0 || ii >= nx || jj >= ny || kk >= nz) return;
        const int nid = idxCell3D(ii, jj, kk, nx, ny);
        if (solid[nid]) return;
        const float pn = phi[nid];
        if ((pn < 0.0f) == neg) return;
        float t = fabsf(pc) / fmaxf(1.0e-12f, fabsf(pc) + fabsf(pn)) * dx;
        if (t < 1.0e-4f * dx) t = 1.0e-4f * dx;
        invSum += 1.0f / (t * t);
        ++count;
    };
    cross(i - 1, j, k); cross(i + 1, j, k);
    cross(i, j - 1, k); cross(i, j + 1, k);
    cross(i, j, k - 1); cross(i, j, k + 1);
    if (count > 0) { work[idx] = 1.0f / sqrtf(invSum); state[idx] = kTPFixed; }
    else { work[idx] = kTPFar; state[idx] = kTPUnknown; }
}

// Sweep states of both sides of the redistancing at once (the other side
// and the solids excluded) and a copy of the seeds for the positive side's
// solve: the two solves only read their own side, so they run as one batch.
__global__ void tpLsSideStatesKernel(const float* phi, const float* work, const uint8_t* solid, float* work2,
                                     uint8_t* stateNeg, uint8_t* statePos, int cellCount) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= cellCount) return;
    const float wv = work[idx];
    work2[idx] = wv;
    if (solid[idx]) { stateNeg[idx] = kTPExcluded; statePos[idx] = kTPExcluded; return; }
    const bool neg = phi[idx] < 0.0f;
    const uint8_t own = (wv < kTPFar) ? kTPFixed : kTPUnknown;
    stateNeg[idx] = neg ? own : kTPExcluded;
    statePos[idx] = neg ? kTPExcluded : own;
}

__global__ void tpLsRedistFinalizeKernel(float* phi, const float* workNeg, const float* workPos, const uint8_t* solid,
                                         int cellCount, float cap) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= cellCount) return;
    if (solid[idx]) return;
    const bool neg = phi[idx] < 0.0f;
    const float d = fminf(neg ? workNeg[idx] : workPos[idx], cap);
    phi[idx] = neg ? -d : d;
}

// 6. Solid cells continue the field of their neighbours (two passes).
__global__ void tpLsSolidFillComputeKernel(const float* phi, const uint8_t* solid, float* work, int nx, int ny, int nz) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int cellCount = nx * ny * nz;
    if (idx >= cellCount) return;
    if (!solid[idx] || phi[idx] < kTPFar) return;
    int i, j, k;
    decode3(idx, nx, ny, i, j, k);
    float sum = 0.0f;
    int count = 0;
    auto take = [&](int ii, int jj, int kk) {
        if (ii < 0 || jj < 0 || kk < 0 || ii >= nx || jj >= ny || kk >= nz) return;
        const float v = phi[idxCell3D(ii, jj, kk, nx, ny)];
        if (v >= kTPFar) return;
        sum += v; ++count;
    };
    take(i - 1, j, k); take(i + 1, j, k);
    take(i, j - 1, k); take(i, j + 1, k);
    take(i, j, k - 1); take(i, j, k + 1);
    work[idx] = (count > 0) ? (sum / (float)count) : kTPFar;
}

__global__ void tpLsSolidFillApplyKernel(float* phi, const float* work, const uint8_t* solid, int cellCount) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= cellCount) return;
    if (solid[idx] && phi[idx] >= kTPFar && work[idx] < kTPFar) phi[idx] = work[idx];
}

__global__ void tpLsCapFarKernel(float* phi, int cellCount, float cap) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= cellCount) return;
    if (phi[idx] >= kTPFar) phi[idx] = cap;
}

// 7. Gradient and curvature (Osher & Fedkiw), |kappa| <= 1/dx.
__global__ void tpLsCurvatureKernel(const float* phi, const uint8_t* solid, float* gradX, float* gradY, float* gradZ,
                                    float* kappa, int nx, int ny, int nz, float invDx) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int cellCount = nx * ny * nz;
    if (idx >= cellCount) return;
    int i, j, k;
    decode3(idx, nx, ny, i, j, k);
    auto at = [&](int ii, int jj, int kk) -> float {
        ii = clampi3D(ii, 0, nx - 1);
        jj = clampi3D(jj, 0, ny - 1);
        kk = clampi3D(kk, 0, nz - 1);
        return phi[idxCell3D(ii, jj, kk, nx, ny)];
    };
    const float px = 0.5f * (at(i + 1, j, k) - at(i - 1, j, k)) * invDx;
    const float py = 0.5f * (at(i, j + 1, k) - at(i, j - 1, k)) * invDx;
    const float pz = 0.5f * (at(i, j, k + 1) - at(i, j, k - 1)) * invDx;
    gradX[idx] = px;
    gradY[idx] = py;
    gradZ[idx] = pz;
    if (solid[idx]) { kappa[idx] = 0.0f; return; }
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
        const float g = sqrtf(g2);
        kap = (pxx * (py * py + pz * pz) + pyy * (px * px + pz * pz) + pzz * (px * px + py * py)
               - 2.0f * px * py * pxy - 2.0f * px * pz * pxz - 2.0f * py * pz * pyz) / (g2 * g);
    }
    kappa[idx] = clampf3D(kap, -invDx, invDx);
}

}  // namespace
namespace {

// ---------------------------------------------------------------------------
// Face fractions (MACWater3D::buildFaceFractions): the liquid area fraction of
// every face (paper eq. 14), the interface position theta on the
// centre-to-centre segment (rho_hat) and the liquid mask / cell types from
// the sign of phiProj.
// ---------------------------------------------------------------------------
__device__ inline float tpFaceLiquidFractionDev(float phiA, float phiB, float dx) {
    const float diff = phiB - phiA;
    float d2 = dx * dx - diff * diff;
    const float floor2 = 1.0e-4f * dx * dx;
    if (d2 < floor2) d2 = floor2;
    const float d = sqrtf(d2);
    const float frac = 0.5f - (phiA + phiB) / (2.0f * d);
    return clamp013D(frac);
}

__device__ inline float tpSegmentLiquidFractionDev(float phiA, float phiB) {
    const bool la = phiA < 0.0f;
    const bool lb = phiB < 0.0f;
    if (la && lb) return 1.0f;
    if (!la && !lb) return 0.0f;
    const float n = la ? -phiA : -phiB;
    const float p = la ? phiB : phiA;
    return clamp013D(n / fmaxf(1.0e-12f, n + p));
}

__global__ void tpFaceFractionsKernel(const float* phiProj, const uint8_t* solid,
                                      float* fracU, float* fracV, float* fracW,
                                      float* thetaU, float* thetaV, float* thetaW,
                                      int nx, int ny, int nz, float dx, bool liquidFaces) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = (nx + 1) * ny * nz + nx * (ny + 1) * nz + nx * ny * (nz + 1);
    if (idx >= total) return;
    int axis, local, i, j, k;
    faceOfConcat(idx, nx, ny, nz, axis, local, i, j, k);
    int ai = i, aj = j, ak = k;
    if (axis == 0) --ai; else if (axis == 1) --aj; else --ak;
    const bool okA = !tpSolidAtDev(solid, ai, aj, ak, nx, ny, nz);
    const bool okB = !tpSolidAtDev(solid, i, j, k, nx, ny, nz);
    const float pa = okA ? phiProj[idxCell3D(ai, aj, ak, nx, ny)] : 0.0f;
    const float pb = okB ? phiProj[idxCell3D(i, j, k, nx, ny)] : 0.0f;
    float frac, theta;
    if (okA && okB) {
        frac = tpFaceLiquidFractionDev(pa, pb, dx);
        theta = tpSegmentLiquidFractionDev(pa, pb);
    } else if (okA || okB) {
        const float pv = okA ? pa : pb;
        frac = theta = (pv < 0.0f) ? 1.0f : 0.0f;
    } else {
        frac = theta = 0.0f;
    }
    // The liquid carries every face that touches a liquid centre
    // (Params::twoPhaseLiquidFaces); the area fraction stays on the faces
    // between two air cells.
    if (liquidFaces && theta > 0.0f) frac = 1.0f;
    float* fracOut = (axis == 0) ? fracU : (axis == 1) ? fracV : fracW;
    float* thetaOut = (axis == 0) ? thetaU : (axis == 1) ? thetaV : thetaW;
    fracOut[local] = frac;
    thetaOut[local] = theta;
}

// Liquid mask and the cell types of the density projection kernels.
// The cut-cell liquid rule on the level set (MACWater3D::extendLevelSetByLiquidRule):
// the mask is the sign of the level set ...
__global__ void tpPhiSignMaskKernel(const float* phi, const uint8_t* solid, uint8_t* liquid, int cellCount) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= cellCount) return;
    liquid[idx] = (!solid[idx] && phi[idx] < 0.0f) ? (uint8_t)1 : (uint8_t)0;
}
// ... and a cell the passes counted liquid takes the mean level set of the
// liquid cells it is open to.
__global__ void tpPhiFromLiquidRuleKernel(const float* phiIn, float* phiOut, const uint8_t* liquid, const uint8_t* solid,
                                          const float* fu, const float* fv, const float* fw, int nx, int ny, int nz, float dx) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny * nz) return;
    float value = phiIn[idx];
    if (liquid[idx] && !solid[idx] && value >= 0.0f) {
        int i, j, k;
        decode3(idx, nx, ny, i, j, k);
        float sum = 0.0f;
        int count = 0;
        auto take = [&](int ni, int nj, int nk, float open) {
            if (ni < 0 || nj < 0 || nk < 0 || ni >= nx || nj >= ny || nk >= nz) return;
            if (open <= 0.0f) return;
            const int nid = idxCell3D(ni, nj, nk, nx, ny);
            if (solid[nid] || phiIn[nid] >= 0.0f) return;
            sum += phiIn[nid];
            ++count;
        };
        take(i - 1, j, k, faceWeightAt(fu, idxU3D(i, j, k, nx, ny))); take(i + 1, j, k, faceWeightAt(fu, idxU3D(i + 1, j, k, nx, ny)));
        take(i, j - 1, k, faceWeightAt(fv, idxV3D(i, j, k, nx, ny))); take(i, j + 1, k, faceWeightAt(fv, idxV3D(i, j + 1, k, nx, ny)));
        take(i, j, k - 1, faceWeightAt(fw, idxW3D(i, j, k, nx, ny))); take(i, j, k + 1, faceWeightAt(fw, idxW3D(i, j, k + 1, nx, ny)));
        value = (count > 0) ? sum / (float)count : -0.25f * dx;   // water3d_solid::kLevelSetWetDepth
        value = fminf(value, -1.0e-3f * dx);
    }
    phiOut[idx] = value;
}

__global__ void tpLiquidMaskKernel(const float* phiProj, const uint8_t* solid, uint8_t* liquid, uint8_t* type, int cellCount) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= cellCount) return;
    const bool s = solid[idx] != 0;
    const bool liq = !s && phiProj[idx] < 0.0f;
    liquid[idx] = liq ? (uint8_t)1 : (uint8_t)0;
    type[idx] = s ? kTypeSolid : (liq ? kTypeFluid : kTypeAir);
}

// ---------------------------------------------------------------------------
// Bumping (paper 3.1.1) and the escaped-particle test (3.1.2):
// MACWater3D::bumpParticles.  Escaped particles are listed for the carving.
// ---------------------------------------------------------------------------
__global__ void tpBumpKernel(float4* pos, int count,
                             const float* phi, const float* kappa, const float* gradX, const float* gradY, const float* gradZ,
                             const uint8_t* solid, uint8_t* escaped, int* escapedList, int* escapedCount, int* bumpedCount,
                             int nx, int ny, int nz, float dx, float rs, float re, bool bumping, int bt, bool openTop,
                             bool liquidInterface, const float* solidPhi) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int bumped = 0;
    if (idx < count) {
        escaped[idx] = 0;
        const float4 p = pos[idx];
        if (devLive(p)) {
            const float d = sampleCellCenteredDev(phi, p.x, p.y, p.z, dx, nx, ny, nz);
            const float kap = sampleCellCenteredDev(kappa, p.x, p.y, p.z, dx, nx, ny, nz);
            const bool air = devAir(p);
            const float s = air ? 1.0f : -1.0f;
            const float sd = s * d;
            const float kHigh = 0.5f / dx;
            const float kMid = 0.25f / dx;
            const float maxMove = 1.5f * dx;
            const float reLocal = (fabsf(kap) > kHigh) ? 0.5f * re : re;
            if (sd < -reLocal) {
                escaped[idx] = 1;
                escapedList[atomicAdd(escapedCount, 1)] = idx;
            } else if (bumping) {
                const float sk = -s * kap;
                if (sk <= kHigh) {
                    const float target = (sk > kMid) ? 0.0f : rs;
                    // Liquid-defined interface: the liquid sits r_s inside a
                    // surface it defines itself, so it is only bumped when it
                    // is on the wrong side (inside the air's share of an
                    // overlap); bumping it off its own band would walk the
                    // surface inwards step after step.
                    const float trigger = (liquidInterface && !air) ? 0.0f : target;
                    if (sd < trigger) {
                        const float gx = sampleCellCenteredDev(gradX, p.x, p.y, p.z, dx, nx, ny, nz);
                        const float gy = sampleCellCenteredDev(gradY, p.x, p.y, p.z, dx, nx, ny, nz);
                        const float gz = sampleCellCenteredDev(gradZ, p.x, p.y, p.z, dx, nx, ny, nz);
                        const float gl = sqrtf(gx * gx + gy * gy + gz * gz);
                        if (gl >= 1.0e-6f) {
                            const float minX = (bt + 0.5f) * dx, maxX = (nx - bt - 0.5f) * dx;
                            const float minY = (bt + 0.5f) * dx;
                            const float maxY = openTop ? ((float)ny - 0.001f) * dx : (ny - bt - 0.5f) * dx;
                            const float minZ = (bt + 0.5f) * dx, maxZ = (nz - bt - 0.5f) * dx;
                            float move = s * target - d;
                            move = clampf3D(move, -maxMove, maxMove);
                            // SDF solids (solidPhi): the bumped point and the straight way to it stay
                            // outside the solid, else half and a quarter of the move (MACWater3D::bumpParticles)
                            for (int attempt = 0; attempt < (solidPhi != nullptr ? 3 : 1) && !bumped; ++attempt) {
                                const float part = move * (attempt == 0 ? 1.0f : (attempt == 1 ? 0.5f : 0.25f));
                                const float x = clampf3D(p.x + part * gx / gl, minX, maxX);
                                const float y = clampf3D(p.y + part * gy / gl, minY, maxY);
                                const float z = clampf3D(p.z + part * gz / gl, minZ, maxZ);
                                const int ci = clampi3D((int)floorf(x / dx), 0, nx - 1);
                                const int cj = clampi3D((int)floorf(y / dx), 0, ny - 1);
                                const int ck = clampi3D((int)floorf(z / dx), 0, nz - 1);
                                if (solid[idxCell3D(ci, cj, ck, nx, ny)]) continue;
                                if (solidPhi != nullptr) {
                                    bool clear = solidPhiDev(solidPhi, x, y, z, nx, ny, nz, dx, nullptr, nullptr, nullptr) >= kSdfParticleGap * dx;
                                    for (int q = 1; q <= 3 && clear; ++q) {
                                        const float t = 0.25f * (float)q;
                                        clear = solidPhiDev(solidPhi, p.x + t * (x - p.x), p.y + t * (y - p.y), p.z + t * (z - p.z),
                                                            nx, ny, nz, dx, nullptr, nullptr, nullptr) >= 0.0f;
                                    }
                                    if (!clear) continue;
                                }
                                pos[idx] = make_float4(x, y, z, p.w);
                                bumped = 1;
                            }
                        }
                    }
                }
            }
        }
    }
    for (int o = 16; o > 0; o >>= 1) bumped += __shfl_down_sync(0xffffffffu, bumped, o);
    if ((threadIdx.x & 31) == 0 && bumped) atomicAdd(bumpedCount, bumped);
}

// phiProj carved into a sphere of radius r_e around every escaped particle
// (paper eq. 10; MACWater3D::carveEscapedParticles).  One thread per escaped
// particle; the count is read on the device so no readback sits in between.
__global__ void tpCarveKernel(const float4* pos, const int* escapedList, const int* escapedCount,
                              const uint8_t* solid, float* phiProj, int nx, int ny, int nz, float dx, float re, float reach, int R) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= *escapedCount) return;
    const float4 p = pos[escapedList[t]];
    const float s = devAir(p) ? 1.0f : -1.0f;
    const int ci = clampi3D((int)floorf(p.x / dx), 0, nx - 1);
    const int cj = clampi3D((int)floorf(p.y / dx), 0, ny - 1);
    const int ck = clampi3D((int)floorf(p.z / dx), 0, nz - 1);
    for (int k = max(0, ck - R); k <= min(nz - 1, ck + R); ++k) {
        for (int j = max(0, cj - R); j <= min(ny - 1, cj + R); ++j) {
            for (int i = max(0, ci - R); i <= min(nx - 1, ci + R); ++i) {
                const int id = idxCell3D(i, j, k, nx, ny);
                if (solid[id]) continue;
                const float ex = (i + 0.5f) * dx - p.x, ey = (j + 0.5f) * dx - p.y, ez = (k + 0.5f) * dx - p.z;
                const float d = sqrtf(ex * ex + ey * ey + ez * ez);
                if (d > reach) continue;
                const float v = re - d;
                if (s > 0.0f) atomicMaxFloatDev(phiProj + id, v);
                else atomicMinFloatDev(phiProj + id, -v);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Two-phase extrapolation seeds (MACWater3D::extrapolateTwoPhaseFields).
// ---------------------------------------------------------------------------
__device__ inline bool tpBothLiquidDev(int axis, int i, int j, int k, const uint8_t* liquid, int nx, int ny, int nz) {
    int ai = i, aj = j, ak = k;
    if (axis == 0) --ai; else if (axis == 1) --aj; else --ak;
    if (ai < 0 || aj < 0 || ak < 0) return false;
    if (i >= nx || j >= ny || k >= nz) return false;
    return liquid[idxCell3D(ai, aj, ak, nx, ny)] != 0 && liquid[idxCell3D(i, j, k, nx, ny)] != 0;
}

// Air field inside the liquid: the liquid field (paper 3.4).
__global__ void tpAirCopyInsideLiquidKernel(const float* u, const float* v, const float* w,
                                            float* uA, float* vA, float* wA, const uint8_t* liquid,
                                            int nx, int ny, int nz) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = (nx + 1) * ny * nz + nx * (ny + 1) * nz + nx * ny * (nz + 1);
    if (idx >= total) return;
    int axis, local, i, j, k;
    faceOfConcat(idx, nx, ny, nz, axis, local, i, j, k);
    if (!tpBothLiquidDev(axis, i, j, k, liquid, nx, ny, nz)) return;
    if (axis == 0) uA[local] = u[local];
    else if (axis == 1) vA[local] = v[local];
    else wA[local] = w[local];
}

// Seeds of one field: held faces are zeroed and invalid; a face starts valid
// when (mode 0) a particle of the phase touched it (aux = transfer weight) or
// (mode 1) the phase owns part of the face (aux = liquid fraction: > 0 for
// the liquid, < 1 for the air); the air is also valid inside the liquid.
__global__ void tpSeedValidKernel(float* fu, float* fv, float* fw,
                                  uint8_t* validU, uint8_t* validV, uint8_t* validW,
                                  const uint8_t* held, const float* auxU, const float* auxV, const float* auxW,
                                  const uint8_t* liquid, int mode, bool airField, int nx, int ny, int nz,
                                  const float* sdfU, const float* sdfV, const float* sdfW) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = (nx + 1) * ny * nz + nx * (ny + 1) * nz + nx * ny * (nz + 1);
    if (idx >= total) return;
    int axis, local, i, j, k;
    faceOfConcat(idx, nx, ny, nz, axis, local, i, j, k);
    float* field = (axis == 0) ? fu : (axis == 1) ? fv : fw;
    uint8_t* valid = (axis == 0) ? validU : (axis == 1) ? validV : validW;
    const float* aux = (axis == 0) ? auxU : (axis == 1) ? auxV : auxW;
    if (held[idx]) {
        field[local] = 0.0f;
        valid[local] = 0;
        return;
    }
    bool ok;
    if (mode == 0) ok = aux[local] > 1.0e-6f;
    else ok = airField ? (aux[local] < 1.0f) : (aux[local] > 0.0f);
    if (airField && !ok) ok = tpBothLiquidDev(axis, i, j, k, liquid, nx, ny, nz);
    // SDF solids: after the projection the faces they close are extrapolated
    const float* sw = (axis == 0) ? sdfU : (axis == 1) ? sdfV : sdfW;
    if (mode == 1 && sw != nullptr && sw[local] <= 0.0f) ok = false;
    valid[local] = ok ? (uint8_t)1 : (uint8_t)0;
}

// Gravity on the air field: every face between two open cells plus the open top.
__global__ void tpAirGravityKernel(float* vA, const uint8_t* solid, int nx, int ny, int nz, float dtGravity, bool openTop) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int count = nx * (ny + 1) * nz;
    if (idx >= count) return;
    int i, j, k;
    decode3(idx, nx, ny + 1, i, j, k);
    if (j == 0) return;
    if (solid[idxCell3D(i, j - 1, k, nx, ny)]) return;
    if (j == ny) {
        if (!openTop) return;
    } else if (solid[idxCell3D(i, j, k, nx, ny)]) {
        return;
    }
    vA[idx] += dtGravity;
}

// ---------------------------------------------------------------------------
// Combined projection (MACWater3D::projectTwoPhase).
// ---------------------------------------------------------------------------
struct TPFields {
    const float* u; const float* v; const float* w;
    const float* uA; const float* vA; const float* wA;
    const float* fracU; const float* fracV; const float* fracW;
    const float* fu; const float* fv; const float* fw;   // cut-face coefficients, nullptr = open
};

// Combined flux through a face: liquid velocity over the liquid fraction, air
// velocity over the rest (eq. 13).
__device__ inline float tpFluxDev(const float* f, const float* fA, const float* frac, const float* open, int id) {
    const float fr = frac[id];
    return (fr * f[id] + (1.0f - fr) * fA[id]) * faceWeightAt(open, id);
}

__device__ inline float tpCellDivergenceDev(const TPFields& F, const uint8_t* solid, int i, int j, int k,
                                            int nx, int ny, int nz, float invDx, bool openTop) {
    const float uL = tpSolidAtDev(solid, i - 1, j, k, nx, ny, nz) ? 0.0f : tpFluxDev(F.u, F.uA, F.fracU, F.fu, idxU3D(i, j, k, nx, ny));
    const float uR = tpSolidAtDev(solid, i + 1, j, k, nx, ny, nz) ? 0.0f : tpFluxDev(F.u, F.uA, F.fracU, F.fu, idxU3D(i + 1, j, k, nx, ny));
    const float vB = tpSolidAtDev(solid, i, j - 1, k, nx, ny, nz) ? 0.0f : tpFluxDev(F.v, F.vA, F.fracV, F.fv, idxV3D(i, j, k, nx, ny));
    const float vT = (j + 1 >= ny) ? (openTop ? tpFluxDev(F.v, F.vA, F.fracV, F.fv, idxV3D(i, j + 1, k, nx, ny)) : 0.0f)
                                   : (tpSolidAtDev(solid, i, j + 1, k, nx, ny, nz) ? 0.0f : tpFluxDev(F.v, F.vA, F.fracV, F.fv, idxV3D(i, j + 1, k, nx, ny)));
    const float wBk = tpSolidAtDev(solid, i, j, k - 1, nx, ny, nz) ? 0.0f : tpFluxDev(F.w, F.wA, F.fracW, F.fw, idxW3D(i, j, k, nx, ny));
    const float wFr = tpSolidAtDev(solid, i, j, k + 1, nx, ny, nz) ? 0.0f : tpFluxDev(F.w, F.wA, F.fracW, F.fw, idxW3D(i, j, k + 1, nx, ny));
    return (uR - uL + vT - vB + wFr - wBk) * invDx;
}

// Largest |div - target| over the non-solid cells (target may be null; the
// class sources are added when cellClass is given, a held pocket's source
// instead of the air's when pocketCode is given).
__global__ void tpMaxDivergenceKernel(TPFields F, const uint8_t* solid, const uint8_t* cellClass, const float* target,
                                      int nx, int ny, int nz, float invDx, bool openTop,
                                      float liquidSrc, float airSrc, float* out,
                                      const int* pocketCode, const float* pocketSrc) {
    __shared__ int sBits;
    if (threadIdx.x == 0) sBits = 0;
    __syncthreads();
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int cellCount = nx * ny * nz;
    float d = 0.0f;
    if (idx < cellCount && !solid[idx]) {
        int i, j, k;
        decode3(idx, nx, ny, i, j, k);
        float tgt = (target != nullptr) ? target[idx] : 0.0f;
        const int code = (pocketCode != nullptr) ? pocketCode[idx] : -1;
        if (code >= 0) {
            tgt += pocketSrc[code];
        } else if (cellClass != nullptr) {
            if (cellClass[idx] == 1) tgt += liquidSrc;
            else if (cellClass[idx] == 2) tgt += airSrc;
        }
        d = fabsf(tpCellDivergenceDev(F, solid, i, j, k, nx, ny, nz, invDx, openTop) - tgt);
        if (!::isfinite(d)) d = 0.0f;
    }
    for (int o = 16; o > 0; o >>= 1) d = fmaxf(d, __shfl_down_sync(0xffffffffu, d, o));
    if ((threadIdx.x & 31) == 0) atomicMax(&sBits, __float_as_int(d));
    __syncthreads();
    if (threadIdx.x == 0) atomicMax(reinterpret_cast<int*>(out), sBits);
}

// Cell classes of the volume controller (0 mixed, 1 all-liquid, 2 all-air),
// the level-set liquid volume and the sum of the density target over liquid
// cells, in one pass.
__global__ void tpCellClassKernel(const uint8_t* liquid, const uint8_t* solid, const float* phiProj, const float* densityTarget,
                                  uint8_t* cellClass, int nx, int ny, int nz, float dx, TPScalars* out, bool targetAllCells) {
    __shared__ double sVol[kThreads];
    __shared__ double sMom[kThreads];
    __shared__ double sTgt[kThreads];
    __shared__ int sLiq[kThreads];
    __shared__ int sAir[kThreads];
    __shared__ int sAct[kThreads];
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + tid;
    const int cellCount = nx * ny * nz;
    double vol = 0.0, mom = 0.0, tgt = 0.0;
    int nLiq = 0, nAir = 0, act = 0;
    if (idx < cellCount) {
        cellClass[idx] = 0;
        if (!solid[idx]) {
            act = 1;
            vol = (double)clamp013D(0.5f - phiProj[idx] / dx);
            const bool liq = liquid[idx] != 0;
            // With emitters every cell's target counts (an air nozzle's front
            // cell need not be liquid): the free air of a sealed box balances it.
            if ((liq || targetAllCells) && densityTarget != nullptr) tgt = (double)densityTarget[idx];
            int i, j, k;
            decode3(idx, nx, ny, i, j, k);
            mom = vol * ((double)j + 0.5);   // height of the cell centre in cells
            bool uniform = true;
            auto check = [&](int ii, int jj, int kk) {
                if (ii < 0 || jj < 0 || kk < 0 || ii >= nx || jj >= ny || kk >= nz) return;
                const int nid = idxCell3D(ii, jj, kk, nx, ny);
                if (solid[nid]) return;
                if ((liquid[nid] != 0) != liq) uniform = false;
            };
            check(i - 1, j, k); check(i + 1, j, k);
            check(i, j - 1, k); check(i, j + 1, k);
            check(i, j, k - 1); check(i, j, k + 1);
            if (uniform) {
                cellClass[idx] = liq ? (uint8_t)1 : (uint8_t)2;
                if (liq) nLiq = 1; else nAir = 1;
            }
        }
    }
    sVol[tid] = vol; sMom[tid] = mom; sTgt[tid] = tgt; sLiq[tid] = nLiq; sAir[tid] = nAir; sAct[tid] = act;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sVol[tid] += sVol[tid + s]; sMom[tid] += sMom[tid + s]; sTgt[tid] += sTgt[tid + s];
            sLiq[tid] += sLiq[tid + s]; sAir[tid] += sAir[tid + s]; sAct[tid] += sAct[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(&out->liquidVolume, sVol[0]);
        atomicAdd(&out->liquidMomentY, sMom[0]);
        atomicAdd(&out->liquidTargetSum, sTgt[0]);
        if (sLiq[0]) atomicAdd(&out->nLiq, sLiq[0]);
        if (sAir[0]) atomicAdd(&out->nAir, sAir[0]);
        if (sAct[0]) atomicAdd(&out->activeCount, sAct[0]);
    }
}

// Pressure-gradient coefficients of a face in units of 1 / rho_L
// (water3d_twophase::faceCoefficients): rho_L / rho_hat for both fields, or,
// with `perPhase`, 1 for the liquid part of a face whose two centres lie in
// the air (Params::twoPhasePhaseCoefficients).
__device__ inline void tpFaceCoefficientsDev(float theta, float rhoL, float rhoA, bool perPhase, float& coefL, float& coefA) {
    const float both = rhoL / (rhoL * theta + rhoA * (1.0f - theta));
    coefA = both;
    coefL = (perPhase && theta <= 0.0f) ? 1.0f : both;
}

// Solver weights: the open fraction times the area-weighted sum of the two
// fields' coefficients (rho_L / rho_hat, eq. 19, where they are equal) on
// faces between two open cells and on the open top.
__global__ void tpFaceWeightsKernel(const uint8_t* solid, const float* thetaU, const float* thetaV, const float* thetaW,
                                    const float* fracU, const float* fracV, const float* fracW,
                                    const float* fu, const float* fv, const float* fw,
                                    float* wU, float* wV, float* wW, int nx, int ny, int nz, bool openTop,
                                    float rhoL, float rhoA, bool perPhase) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = (nx + 1) * ny * nz + nx * (ny + 1) * nz + nx * ny * (nz + 1);
    if (idx >= total) return;
    int axis, local, i, j, k;
    faceOfConcat(idx, nx, ny, nz, axis, local, i, j, k);
    int ai = i, aj = j, ak = k;
    if (axis == 0) --ai; else if (axis == 1) --aj; else --ak;
    const bool aOpen = !tpSolidAtDev(solid, ai, aj, ak, nx, ny, nz);
    const bool bOpen = !tpSolidAtDev(solid, i, j, k, nx, ny, nz);
    bool coupled = aOpen && bOpen;
    if (axis == 1 && j == ny && openTop && aOpen) coupled = true;
    float wgt = 0.0f;
    if (coupled) {
        const float theta = (axis == 0) ? thetaU[local] : (axis == 1) ? thetaV[local] : thetaW[local];
        const float frac = (axis == 0) ? fracU[local] : (axis == 1) ? fracV[local] : fracW[local];
        const float geo = faceWeightAt((axis == 0) ? fu : (axis == 1) ? fv : fw, local);
        float cL, cA;
        tpFaceCoefficientsDev(theta, rhoL, rhoA, perPhase, cL, cA);
        wgt = geo * (frac * cL + (1.0f - frac) * cA);
    }
    float* out = (axis == 0) ? wU : (axis == 1) ? wV : wW;
    out[local] = wgt;
}

// Curvature at an interface face: the two cell curvatures weighted by the
// distance of the interface to each centre.
__device__ inline float tpFaceKappaDev(const float* phiProj, const float* kappa, int ida, int idb) {
    const float pa = fabsf(phiProj[ida]), pb = fabsf(phiProj[idb]);
    return (pb * kappa[ida] + pa * kappa[idb]) / fmaxf(1.0e-12f, pa + pb);
}

__device__ inline bool tpInterfaceFaceDev(float theta) { return theta > 0.0f && theta < 1.0f; }

// Right-hand side (divergence / dt units) and the sanitised warm start.
__global__ void tpRhsKernel(TPFields F, const uint8_t* solid, const uint8_t* liquid, const uint8_t* cellClass,
                            const float* densityTarget,
                            const float* thetaU, const float* thetaV, const float* thetaW,
                            const float* wU, const float* wV, const float* wW,
                            const float* phiProj, const float* kappa, float* rhs, float* pressure,
                            int nx, int ny, int nz, float invDx, float invDt, bool openTop,
                            float liquidSrc, float airSrc, float sigma,
                            const int* pocketCode, const float* pocketSrc) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int cellCount = nx * ny * nz;
    if (idx >= cellCount) return;
    if (solid[idx]) { rhs[idx] = 0.0f; pressure[idx] = 0.0f; return; }
    const float warm = pressure[idx];
    pressure[idx] = ::isfinite(warm) ? warm : 0.0f;
    int i, j, k;
    decode3(idx, nx, ny, i, j, k);
    float target = densityTarget[idx];
    // A held pocket's air cells take its source instead of the free air's
    // (Params::twoPhasePocketVolume).
    const int code = (pocketCode != nullptr) ? pocketCode[idx] : -1;
    if (code >= 0) target += pocketSrc[code];
    else if (cellClass[idx] == 1) target += liquidSrc;
    else if (cellClass[idx] == 2) target += airSrc;
    float r = (target - tpCellDivergenceDev(F, solid, i, j, k, nx, ny, nz, invDx, openTop)) * invDt;
    if (sigma > 0.0f) {
        const float sc = liquid[idx] ? 1.0f : -1.0f;
        auto jump = [&](int ni, int nj, int nk, float theta, float wgt) {
            if (!tpInterfaceFaceDev(theta) || wgt <= 0.0f) return;
            if (tpSolidAtDev(solid, ni, nj, nk, nx, ny, nz)) return;
            r += sc * wgt * sigma * tpFaceKappaDev(phiProj, kappa, idx, idxCell3D(ni, nj, nk, nx, ny)) * invDx * invDx;
        };
        jump(i - 1, j, k, thetaU[idxU3D(i, j, k, nx, ny)], wU[idxU3D(i, j, k, nx, ny)]);
        jump(i + 1, j, k, thetaU[idxU3D(i + 1, j, k, nx, ny)], wU[idxU3D(i + 1, j, k, nx, ny)]);
        jump(i, j - 1, k, thetaV[idxV3D(i, j, k, nx, ny)], wV[idxV3D(i, j, k, nx, ny)]);
        if (j + 1 < ny) jump(i, j + 1, k, thetaV[idxV3D(i, j + 1, k, nx, ny)], wV[idxV3D(i, j + 1, k, nx, ny)]);
        jump(i, j, k - 1, thetaW[idxW3D(i, j, k, nx, ny)], wW[idxW3D(i, j, k, nx, ny)]);
        jump(i, j, k + 1, thetaW[idxW3D(i, j, k + 1, nx, ny)], wW[idxW3D(i, j, k + 1, nx, ny)]);
    }
    rhs[idx] = r;
}

// Velocity update (eq. 22): each field takes the gradient scaled by its
// coefficient (tpFaceCoefficientsDev: rho_L / rho_hat for both except the
// liquid part of an air-side face with per-phase coefficients); the liquid
// field where the face has liquid, the air field where it has air.  Faces
// without a solver weight are zeroed in both.
__global__ void tpApplyPressureKernel(float* u, float* v, float* w, float* uA, float* vA, float* wA,
                                      const float* pressure, const float* wU, const float* wV, const float* wW,
                                      const float* fu, const float* fv, const float* fwFaces,
                                      const float* fracU, const float* fracV, const float* fracW,
                                      const float* thetaU, const float* thetaV, const float* thetaW,
                                      const float* phiProj, const float* kappa,
                                      int nx, int ny, int nz, float scale, float sigma, bool openTop,
                                      float rhoL, float rhoA, bool perPhase) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = (nx + 1) * ny * nz + nx * (ny + 1) * nz + nx * ny * (nz + 1);
    if (idx >= total) return;
    int axis, local, i, j, k;
    faceOfConcat(idx, nx, ny, nz, axis, local, i, j, k);
    float* field = (axis == 0) ? u : (axis == 1) ? v : w;
    float* fieldA = (axis == 0) ? uA : (axis == 1) ? vA : wA;
    const float wgt = ((axis == 0) ? wU : (axis == 1) ? wV : wW)[local];
    const float geo = faceWeightAt((axis == 0) ? fu : (axis == 1) ? fv : fwFaces, local);
    if (wgt <= 0.0f || geo <= 0.0f) { field[local] = 0.0f; fieldA[local] = 0.0f; return; }
    int ida, idb;
    bool topOpen = false;
    if (axis == 0) { ida = idxCell3D(i - 1, j, k, nx, ny); idb = idxCell3D(i, j, k, nx, ny); }
    else if (axis == 1) { ida = idxCell3D(i, j - 1, k, nx, ny); topOpen = (j == ny); idb = topOpen ? -1 : idxCell3D(i, j, k, nx, ny); }
    else { ida = idxCell3D(i, j, k - 1, nx, ny); idb = idxCell3D(i, j, k, nx, ny); }
    (void)openTop;
    const float pb = topOpen ? 0.0f : pressure[idb];
    float grad = pb - pressure[ida];
    const float theta = ((axis == 0) ? thetaU : (axis == 1) ? thetaV : thetaW)[local];
    if (sigma > 0.0f && !topOpen && tpInterfaceFaceDev(theta)) {
        const float dir = (phiProj[idb] >= 0.0f) ? 1.0f : -1.0f;
        grad += dir * sigma * tpFaceKappaDev(phiProj, kappa, ida, idb);
    }
    const float f = ((axis == 0) ? fracU : (axis == 1) ? fracV : fracW)[local];
    float cL, cA;
    tpFaceCoefficientsDev(theta, rhoL, rhoA, perPhase, cL, cA);
    if (f > 0.0f) field[local] -= scale * cL * grad;
    if (f < 1.0f) fieldA[local] -= scale * cA * grad;
}

}  // namespace
namespace {

// ---------------------------------------------------------------------------
// Double-precision multigrid-preconditioned CG (MACWater3D::solveTwoPhasePressureMG).
//
// Every level keeps the 7-point stencil: active cells, face weights wU/wV/wW,
// a Dirichlet diagonal term and the assembled diagonal.  Level 0 takes the
// solver weights of the projection; a coarse face carries half the sum of the
// fine faces across it (Galerkin operator of piecewise-constant prolongation
// and cell-averaging restriction), Dirichlet couplings that fall inside a
// coarse cell go into its diagonal.  Red-black Gauss-Seidel smoothing, two
// sweeps before and two after in mirrored colour order; the coarsest level
// gets max(4, coarseIters/2) sweeps each way.
//
// The arithmetic per cell is the CPU solver's; the launch structure is not
// (the solve is launch and FP64-issue bound at 48^3):
// - A colour pass indexes the cells of its colour compactly (thread t does the
//   t-th cell of the colour), so every lane of a warp has a row.  The V-cycle
//   starts from x = 0 on every level, so the first pass of a level reads no
//   neighbours and writes the zeros of the cells the smoother skips itself;
//   the residual is restricted straight from x (no residual array); the
//   prolongation is folded into the first two post-smoothing passes (a cell
//   the smoother updates only needs its neighbours' corrected values, which
//   the pass forms on the fly; cells it skips get the correction stored).
// - The finest level launches its passes.  Every coarser level runs inside
//   one cooperative kernel: levels above kTPBlockLevelMaxCells cells use the
//   whole grid with grid syncs between passes, smaller ones one block, and
//   the coarsest (<= kTPWarpSolveMaxCells cells) is staged in shared memory
//   and swept by one warp.  Without cooperative launch support the same
//   kernel runs as one block from the first level of at most kTPFusedMaxCells
//   cells and the levels above launch their passes.
// - The CG loop keeps alpha, beta, the sums and the stopping rule on the
//   device (TPPcgControl): the host enqueues iterations two ahead, reads a
//   snapshot through a pinned mirror and stops enqueueing once `done` is set;
//   every kernel of the loop returns at once when it is.  The gauge mean of a
//   sealed box is taken from a sum and subtracted where the vector is read.
// Only the order of the reductions differs from the CPU.
// ---------------------------------------------------------------------------
__device__ inline int tpIdxU(const TPLevelDevice& L, int i, int j, int k) { return i + (L.nx + 1) * (j + L.ny * k); }
__device__ inline int tpIdxV(const TPLevelDevice& L, int i, int j, int k) { return i + L.nx * (j + (L.ny + 1) * k); }
__device__ inline int tpIdxW(const TPLevelDevice& L, int i, int j, int k) { return i + L.nx * (j + L.ny * k); }
__device__ inline int tpIdxC(const TPLevelDevice& L, int i, int j, int k) { return i + L.nx * (j + L.ny * k); }
__host__ __device__ inline int tpCells(const TPLevelDevice& L) { return L.nx * L.ny * L.nz; }
// Slots of one colour: (nx + 1) / 2 per row (an odd row has one cell fewer of one colour).
__host__ __device__ inline int tpColorSlots(const TPLevelDevice& L) { return ((L.nx + 1) >> 1) * L.ny * L.nz; }

// Off-diagonal sum of the row at (i, j, k) against the vector x.
__device__ inline double tpRowSumDev(const TPLevelDevice& L, int i, int j, int k, const double* x) {
    double sum = 0.0;
    if (i > 0)          sum += L.wU[tpIdxU(L, i, j, k)] * x[tpIdxC(L, i - 1, j, k)];
    if (i + 1 < L.nx)   sum += L.wU[tpIdxU(L, i + 1, j, k)] * x[tpIdxC(L, i + 1, j, k)];
    if (j > 0)          sum += L.wV[tpIdxV(L, i, j, k)] * x[tpIdxC(L, i, j - 1, k)];
    if (j + 1 < L.ny)   sum += L.wV[tpIdxV(L, i, j + 1, k)] * x[tpIdxC(L, i, j + 1, k)];
    if (k > 0)          sum += L.wW[tpIdxW(L, i, j, k)] * x[tpIdxC(L, i, j, k - 1)];
    if (k + 1 < L.nz)   sum += L.wW[tpIdxW(L, i, j, k + 1)] * x[tpIdxC(L, i, j, k + 1)];
    return sum;
}

// The same sum with the coarse correction C.x added to the active
// neighbours (what the prolongation would have stored there).
__device__ inline double tpRowSumProlongDev(const TPLevelDevice& L, const TPLevelDevice& C, int i, int j, int k) {
    auto xc = [&](int ii, int jj, int kk) -> double {
        const int id = tpIdxC(L, ii, jj, kk);
        const double v = L.x[id];
        return L.active[id] ? v + C.x[tpIdxC(C, ii >> 1, jj >> 1, kk >> 1)] : v;
    };
    double sum = 0.0;
    if (i > 0)          sum += L.wU[tpIdxU(L, i, j, k)] * xc(i - 1, j, k);
    if (i + 1 < L.nx)   sum += L.wU[tpIdxU(L, i + 1, j, k)] * xc(i + 1, j, k);
    if (j > 0)          sum += L.wV[tpIdxV(L, i, j, k)] * xc(i, j - 1, k);
    if (j + 1 < L.ny)   sum += L.wV[tpIdxV(L, i, j + 1, k)] * xc(i, j + 1, k);
    if (k > 0)          sum += L.wW[tpIdxW(L, i, j, k)] * xc(i, j, k - 1);
    if (k + 1 < L.nz)   sum += L.wW[tpIdxW(L, i, j, k + 1)] * xc(i, j, k + 1);
    return sum;
}

// Block-wide sum / max of one value per thread (any block size up to 1024,
// every thread calls); the result is valid in thread 0.  `scratch` holds 32
// values and may be reused right after the call.
__device__ inline double tpBlockSumDev(double v, double* scratch) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    const int lane = (int)(threadIdx.x & 31u), warp = (int)(threadIdx.x >> 5);
    const int warps = (int)((blockDim.x + 31u) >> 5);
    __syncthreads();
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = (lane < warps) ? scratch[lane] : 0.0;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    }
    return v;
}

__device__ inline float tpBlockMaxDev(float v, float* scratch) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
    const int lane = (int)(threadIdx.x & 31u), warp = (int)(threadIdx.x >> 5);
    const int warps = (int)((blockDim.x + 31u) >> 5);
    __syncthreads();
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = (lane < warps) ? scratch[lane] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
    }
    return v;
}

// Level 0 from the projection's face weights: every non-solid cell is active,
// no Dirichlet term (the open top sits in wV at j == ny).  One launch covers
// the cells and the three face lattices.
__global__ void tpLevel0InitKernel(TPLevelDevice L, const uint8_t* solid, const float* wU, const float* wV, const float* wW,
                                   int cellCount, int uCount, int vCount, int wCount) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < cellCount) {
        L.active[idx] = solid[idx] ? (uint8_t)0 : (uint8_t)1;
        L.dirichlet[idx] = 0.0;
    }
    if (idx < uCount) L.wU[idx] = (double)wU[idx];
    if (idx < vCount) L.wV[idx] = (double)wV[idx];
    if (idx < wCount) L.wW[idx] = (double)wW[idx];
}

// Coarse cells: active when any child is; Dirichlet term = half the children's
// terms plus the fine boundary faces no coarse face reaches (odd sizes).
__global__ void tpCoarsenCellsKernel(TPLevelDevice F, TPLevelDevice C) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int count = C.nx * C.ny * C.nz;
    if (idx >= count) return;
    int I, J, K;
    decode3(idx, C.nx, C.ny, I, J, K);
    bool any = false;
    double dir = 0.0;
    for (int dk = 0; dk < 2; ++dk) {
        const int fk = 2 * K + dk; if (fk >= F.nz) continue;
        for (int dj = 0; dj < 2; ++dj) {
            const int fj = 2 * J + dj; if (fj >= F.ny) continue;
            for (int di = 0; di < 2; ++di) {
                const int fi = 2 * I + di; if (fi >= F.nx) continue;
                const int fid = tpIdxC(F, fi, fj, fk);
                if (F.active[fid]) any = true;
                dir += F.dirichlet[fid];
                if (fi + 1 == F.nx && (fi + 1) % 2 == 1) dir += F.wU[tpIdxU(F, fi + 1, fj, fk)];
                if (fj + 1 == F.ny && (fj + 1) % 2 == 1) dir += F.wV[tpIdxV(F, fi, fj + 1, fk)];
                if (fk + 1 == F.nz && (fk + 1) % 2 == 1) dir += F.wW[tpIdxW(F, fi, fj, fk + 1)];
            }
        }
    }
    C.active[idx] = any ? (uint8_t)1 : (uint8_t)0;
    C.dirichlet[idx] = 0.5 * dir;
}

// Coarse faces: half the sum of the (up to four) fine faces across them.
__global__ void tpCoarsenFacesKernel(TPLevelDevice F, TPLevelDevice C, int axis) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int csx = (axis == 0) ? C.nx + 1 : C.nx;
    const int csy = (axis == 1) ? C.ny + 1 : C.ny;
    const int csz = (axis == 2) ? C.nz + 1 : C.nz;
    if (idx >= csx * csy * csz) return;
    int I, J, K;
    decode3(idx, csx, csy, I, J, K);
    double s = 0.0;
    if (axis == 0) {
        const int fi = 2 * I;
        if (fi <= F.nx) {
            for (int dk = 0; dk < 2; ++dk) { const int fk = 2 * K + dk; if (fk >= F.nz) continue;
                for (int dj = 0; dj < 2; ++dj) { const int fj = 2 * J + dj; if (fj >= F.ny) continue;
                    s += F.wU[tpIdxU(F, fi, fj, fk)]; } }
        }
        C.wU[idx] = 0.5 * s;
    } else if (axis == 1) {
        const int fj = 2 * J;
        if (fj <= F.ny) {
            for (int dk = 0; dk < 2; ++dk) { const int fk = 2 * K + dk; if (fk >= F.nz) continue;
                for (int di = 0; di < 2; ++di) { const int fi = 2 * I + di; if (fi >= F.nx) continue;
                    s += F.wV[tpIdxV(F, fi, fj, fk)]; } }
        }
        C.wV[idx] = 0.5 * s;
    } else {
        const int fk = 2 * K;
        if (fk <= F.nz) {
            for (int dj = 0; dj < 2; ++dj) { const int fj = 2 * J + dj; if (fj >= F.ny) continue;
                for (int di = 0; di < 2; ++di) { const int fi = 2 * I + di; if (fi >= F.nx) continue;
                    s += F.wW[tpIdxW(F, fi, fj, fk)]; } }
        }
        C.wW[idx] = 0.5 * s;
    }
}

__global__ void tpDiagKernel(TPLevelDevice L) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int count = L.nx * L.ny * L.nz;
    if (idx >= count) return;
    if (!L.active[idx]) { L.diag[idx] = 0.0; L.invDiag[idx] = 0.0; return; }
    int i, j, k;
    decode3(idx, L.nx, L.ny, i, j, k);
    const double diag = L.wU[tpIdxU(L, i, j, k)] + L.wU[tpIdxU(L, i + 1, j, k)] +
                        L.wV[tpIdxV(L, i, j, k)] + L.wV[tpIdxV(L, i, j + 1, k)] +
                        L.wW[tpIdxW(L, i, j, k)] + L.wW[tpIdxW(L, i, j, k + 1)] +
                        L.dirichlet[idx];
    L.diag[idx] = diag;
    L.invDiag[idx] = (diag > 0.0) ? 1.0 / diag : 0.0;
}

// The smoother's division: x = (b dx^2 + sum) / diag as the CPU, or the
// product with the precomputed 1 / diag (kTPSmootherReciprocal; differs in
// the last bit, about half the FP64 time of a pass).  `d` holds diag or its
// reciprocal accordingly.
__device__ inline double tpSmoothDivideDev(double num, double d) {
    return kTPSmootherReciprocal ? num * d : num / d;
}

// --- Red-black Gauss-Seidel colour passes ------------------------------------
// Thread slot t of a colour -> cell (i, j, k); false past the end of an odd row.
__device__ inline bool tpColorCell(const TPLevelDevice& L, int color, int t, int& i, int& j, int& k, int& idx) {
    const int halfNx = (L.nx + 1) >> 1;
    const int m = t % halfNx;
    const int rest = t / halfNx;
    j = rest % L.ny;
    k = rest / L.ny;
    i = 2 * m + ((j + k + color) & 1);
    if (i >= L.nx) return false;
    idx = tpIdxC(L, i, j, k);
    return true;
}

enum TPPassMode : int {
    kTPPassPlain = 0,      // Gauss-Seidel update of the colour
    kTPPassFirst,          // first pass of a level: x is zero, no neighbour reads; skipped cells get 0
    kTPPassZeroSkipped,    // second pass of a level: the skipped cells of this colour still need their 0
    kTPPassProlongNbr,     // first post pass: neighbours read as x + coarse correction; skipped active cells corrected
    kTPPassProlongSelf     // second post pass: skipped active cells of this colour corrected
};

// One colour pass over the slots [start, slots) with the given stride.  With
// `sumOut` the final x of the active cells of the colour is accumulated into
// *sumOut (gauge mean; block reduction, `scratch` holds 32 doubles).
template <int Mode>
__device__ inline void tpColorPassDev(const TPLevelDevice& L, const TPLevelDevice* C, int color, int start, int stride,
                                      double* sumOut, double* scratch) {
    const int slots = tpColorSlots(L);
    const double invInvDx2 = L.dx2;
    double local = 0.0;
    for (int t = start; t < slots; t += stride) {
        int i, j, k, idx;
        if (!tpColorCell(L, color, t, i, j, k, idx)) continue;
        const bool act = L.active[idx] != 0;
        const double diag = L.diag[idx];
        double xv = 0.0;
        if (act && diag > 0.0) {
            double sum;
            if (Mode == kTPPassFirst) sum = 0.0;
            else if (Mode == kTPPassProlongNbr) sum = tpRowSumProlongDev(L, *C, i, j, k);
            else sum = tpRowSumDev(L, i, j, k, L.x);
            xv = tpSmoothDivideDev(L.b[idx] * invInvDx2 + sum, kTPSmootherReciprocal ? L.invDiag[idx] : diag);
            L.x[idx] = xv;
        } else if (Mode == kTPPassFirst || Mode == kTPPassZeroSkipped) {
            L.x[idx] = 0.0;
        } else if ((Mode == kTPPassProlongNbr || Mode == kTPPassProlongSelf) && act) {
            xv = L.x[idx] + C->x[tpIdxC(*C, i >> 1, j >> 1, k >> 1)];
            L.x[idx] = xv;
        } else if (sumOut != nullptr && act) {
            xv = L.x[idx];
        }
        if (act) local += xv;
    }
    if (sumOut != nullptr) {
        const double s = tpBlockSumDev(local, scratch);
        if (threadIdx.x == 0) atomicAdd(sumOut, s);
    }
}

// C.b = 1/8 of the sum of the active children's residuals b - A x, formed
// on the spot by pairs of lanes: lane h of a pair takes the children
// 4 h .. 4 h + 3 (child c = di + 2 dj + 4 dk) and the first lane adds the
// eight in the child order of the CPU loop.  Every lane of the warp takes
// part in the shuffles, so the item loop is warp-uniform.  C.x is not
// touched: C's first passes start from zero.
__device__ inline void tpRestrictGroupsDev(const TPLevelDevice& F, const TPLevelDevice& C, int start, int stride) {
    const int items = 2 * tpCells(C);
    const int lane = (int)(threadIdx.x & 31u);
    for (int item = start; item - lane < items; item += stride) {
        const bool valid = item < items;
        const int cidx = valid ? (item >> 1) : 0;
        const int half = item & 1;
        int I, J, K;
        decode3(cidx, C.nx, C.ny, I, J, K);
        double r[4];
        int act[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int child = 4 * half + c;
            const int fi = 2 * I + (child & 1), fj = 2 * J + ((child >> 1) & 1), fk = 2 * K + (child >> 2);
            r[c] = 0.0;
            act[c] = 0;
            if (valid && fi < F.nx && fj < F.ny && fk < F.nz) {
                const int fid = tpIdxC(F, fi, fj, fk);
                if (F.active[fid]) {
                    act[c] = 1;
                    const double sum = tpRowSumDev(F, fi, fj, fk, F.x);
                    r[c] = F.b[fid] - (F.diag[fid] * F.x[fid] - sum) * F.invDx2;
                }
            }
        }
        double s = 0.0;
#pragma unroll
        for (int c = 0; c < 4; ++c) if (act[c]) s += 0.125 * r[c];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const double rc = __shfl_down_sync(0xffffffffu, r[c], 1);
            const int ac = __shfl_down_sync(0xffffffffu, act[c], 1);
            if (ac) s += 0.125 * rc;
        }
        if (valid && half == 0) C.b[cidx] = s;
    }
}

// Scalars of one CG iteration zeroed by the first pass of the V-cycle (their
// readers of the previous iteration have finished).
__device__ inline void tpResetIterationScalars(TPPcgControl* c) {
    c->zSum = 0.0;
    c->delta[c->iters & 1] = 0.0;
    c->dq = 0.0;
    c->rInf = 0.0f;
}

// Launched passes of the levels above the cooperative kernel (the finest one).
template <int Mode>
__global__ void tpColorPassKernel(TPLevelDevice L, TPLevelDevice C, int color, TPPcgControl* ctrl, double* sumOut, int zeroScalars) {
    __shared__ double scratch[32];
    if (ctrl->done) return;
    if (zeroScalars && blockIdx.x == 0 && threadIdx.x == 0) tpResetIterationScalars(ctrl);
    tpColorPassDev<Mode>(L, &C, color, (int)(blockIdx.x * blockDim.x + threadIdx.x), (int)(gridDim.x * blockDim.x), sumOut, scratch);
}

__global__ void tpRestrictKernel(TPLevelDevice F, TPLevelDevice C, const TPPcgControl* ctrl) {
    if (ctrl->done) return;
    tpRestrictGroupsDev(F, C, (int)(blockIdx.x * blockDim.x + threadIdx.x), (int)(gridDim.x * blockDim.x));
}

// --- Small levels staged in shared memory -----------------------------------
// A level of at most kTPWarpSolveMaxCells cells as precomputed rows (neighbour
// index and weight in stencil order), b dx^2, diag, x, and the colour lists
// (red from the front, black from the back) of the cells the smoother updates.
struct TPStagedLevel {
    double x[kTPWarpSolveMaxCells];
    double bs[kTPWarpSolveMaxCells];
    double diag[kTPWarpSolveMaxCells];     // the divisor of the smoother: diag, or 1 / diag with kTPSmootherReciprocal
    double w[kTPWarpSolveMaxCells * 6];
    short nbr[kTPWarpSolveMaxCells * 6];   // -1 = no neighbour
    short list[kTPWarpSolveMaxCells];
    int counts[2];
    int count;
};

// Block-wide: rows, lists and x = 0 of the level (b dx^2 too when `loadB`).
__device__ inline void tpStageLevel(const TPLevelDevice& L, TPStagedLevel& S, bool loadB) {
    const int count = tpCells(L);
    const int tid = (int)threadIdx.x, bdim = (int)blockDim.x;
    if (tid < 2) S.counts[tid] = 0;
    if (tid == 0) S.count = count;
    __syncthreads();
    const double invInvDx2 = L.dx2;
    for (int idx = tid; idx < count; idx += bdim) {
        int i, j, k;
        decode3(idx, L.nx, L.ny, i, j, k);
        S.x[idx] = 0.0;
        if (loadB) S.bs[idx] = L.b[idx] * invInvDx2;
        S.diag[idx] = kTPSmootherReciprocal ? L.invDiag[idx] : L.diag[idx];
        const int base = idx * 6;
        S.nbr[base + 0] = (short)((i > 0) ? tpIdxC(L, i - 1, j, k) : -1);        S.w[base + 0] = (i > 0) ? L.wU[tpIdxU(L, i, j, k)] : 0.0;
        S.nbr[base + 1] = (short)((i + 1 < L.nx) ? tpIdxC(L, i + 1, j, k) : -1); S.w[base + 1] = (i + 1 < L.nx) ? L.wU[tpIdxU(L, i + 1, j, k)] : 0.0;
        S.nbr[base + 2] = (short)((j > 0) ? tpIdxC(L, i, j - 1, k) : -1);        S.w[base + 2] = (j > 0) ? L.wV[tpIdxV(L, i, j, k)] : 0.0;
        S.nbr[base + 3] = (short)((j + 1 < L.ny) ? tpIdxC(L, i, j + 1, k) : -1); S.w[base + 3] = (j + 1 < L.ny) ? L.wV[tpIdxV(L, i, j + 1, k)] : 0.0;
        S.nbr[base + 4] = (short)((k > 0) ? tpIdxC(L, i, j, k - 1) : -1);        S.w[base + 4] = (k > 0) ? L.wW[tpIdxW(L, i, j, k)] : 0.0;
        S.nbr[base + 5] = (short)((k + 1 < L.nz) ? tpIdxC(L, i, j, k + 1) : -1); S.w[base + 5] = (k + 1 < L.nz) ? L.wW[tpIdxW(L, i, j, k + 1)] : 0.0;
    }
    __syncthreads();
    for (int idx = tid; idx < count; idx += bdim) {
        if (!L.active[idx] || L.diag[idx] <= 0.0) continue;
        int i, j, k;
        decode3(idx, L.nx, L.ny, i, j, k);
        if (((i + j + k) & 1) == 0) S.list[atomicAdd(&S.counts[0], 1)] = (short)idx;
        else S.list[count - 1 - atomicAdd(&S.counts[1], 1)] = (short)idx;
    }
    __syncthreads();
}

// Gauss-Seidel update of one staged cell (the row sum in stencil order).
__device__ inline void tpStagedCellDev(TPStagedLevel& S, int c) {
    const int base = c * 6;
    double sum = 0.0;
#pragma unroll
    for (int d = 0; d < 6; ++d) {
        const int nb = S.nbr[base + d];
        if (nb >= 0) sum += S.w[base + d] * S.x[nb];
    }
    S.x[c] = tpSmoothDivideDev(S.bs[c] + sum, S.diag[c]);
}

// One colour pass by the whole block; ends with a block barrier.
__device__ inline void tpStagedPassBlock(TPStagedLevel& S, int color) {
    const int n = S.counts[color];
    const int begin = (color == 0) ? 0 : S.count - n;
    for (int t = (int)threadIdx.x; t < n; t += (int)blockDim.x) tpStagedCellDev(S, S.list[begin + t]);
    __syncthreads();
}

// The coarsest level's 2 * sweeps sweeps on one warp: every lane owns up to
// PerLane cells of each colour with their rows in registers, warp syncs
// between the colours (the 160 passes of a 3^3 level are a serial chain, so
// the latency of each pass is what counts).  Called by the whole block.
template <int PerLane>
__device__ inline void tpWarpSolveDev(TPStagedLevel& S, int sweeps) {
    if (threadIdx.x >= 32) return;
    const int lane = (int)threadIdx.x;
    const int redCount = S.counts[0], blackCount = S.counts[1];
    const int blackStart = S.count - blackCount;
    int cell[2][PerLane];
    int nbr[2][PerLane][6];
    double w[2][PerLane][6];
    double bs[2][PerLane], dg[2][PerLane];
#pragma unroll
    for (int col = 0; col < 2; ++col) {
#pragma unroll
        for (int p = 0; p < PerLane; ++p) {
            const int t = lane + 32 * p;
            const int n = (col == 0) ? redCount : blackCount;
            const int c = (t < n) ? (int)S.list[((col == 0) ? 0 : blackStart) + t] : -1;
            cell[col][p] = c;
            const int cc = (c >= 0) ? c : 0;
            bs[col][p] = S.bs[cc];
            dg[col][p] = S.diag[cc];
#pragma unroll
            for (int d = 0; d < 6; ++d) { nbr[col][p][d] = S.nbr[cc * 6 + d]; w[col][p][d] = S.w[cc * 6 + d]; }
        }
    }
    auto pass = [&](int col) {
#pragma unroll
        for (int p = 0; p < PerLane; ++p) {
            const int c = cell[col][p];
            if (c >= 0) {
                double sum = 0.0;
#pragma unroll
                for (int d = 0; d < 6; ++d) {
                    const int nb = nbr[col][p][d];
                    if (nb >= 0) sum += w[col][p][d] * S.x[nb];
                }
                S.x[c] = tpSmoothDivideDev(bs[col][p] + sum, dg[col][p]);
            }
        }
        __syncwarp();
    };
    for (int s = 0; s < sweeps; ++s) { pass(0); pass(1); }
    for (int s = 0; s < sweeps; ++s) { pass(1); pass(0); }
}

// The coarsest level's sweeps on a staged level: one warp when a colour has
// at most 64 cells, else block passes.  Ends with a block barrier.
__device__ inline void tpSolveStagedCoarsest(TPStagedLevel& S, int sweeps) {
    const int maxCount = max(S.counts[0], S.counts[1]);
    if (maxCount <= 32) {
        tpWarpSolveDev<1>(S, sweeps);
    } else if (maxCount <= 64) {
        tpWarpSolveDev<2>(S, sweeps);
    } else {
        for (int s = 0; s < sweeps; ++s) { tpStagedPassBlock(S, 0); tpStagedPassBlock(S, 1); }
        for (int s = 0; s < sweeps; ++s) { tpStagedPassBlock(S, 1); tpStagedPassBlock(S, 0); }
    }
    __syncthreads();
}

__device__ inline void tpStagedWriteBack(const TPLevelDevice& L, const TPStagedLevel& S) {
    const int count = tpCells(L);
    for (int idx = (int)threadIdx.x; idx < count; idx += (int)blockDim.x) L.x[idx] = S.x[idx];
    __syncthreads();
}

// Level A right above the coarsest B, both staged: A's pre-smoothing, the
// restriction of its residual into B's b, B's sweeps, the prolongation and
// A's post-smoothing in shared memory; x of both goes back to global memory
// (the level above prolongates from A's).
__device__ inline void tpStagedTwoLevelsDev(const TPLevelDevice& LA, const TPLevelDevice& LB, TPStagedLevel& A, TPStagedLevel& B,
                                            int sweeps) {
    const int tid = (int)threadIdx.x, bdim = (int)blockDim.x;
    tpStageLevel(LA, A, true);
    for (int s = 0; s < 2; ++s) { tpStagedPassBlock(A, 0); tpStagedPassBlock(A, 1); }
    tpStageLevel(LB, B, false);
    const int bcount = tpCells(LB);
    const double invInvDx2B = LB.dx2;
    for (int idx = tid; idx < bcount; idx += bdim) {
        int I, J, K;
        decode3(idx, LB.nx, LB.ny, I, J, K);
        double s = 0.0;
        for (int dk = 0; dk < 2; ++dk) {
            const int fk = 2 * K + dk; if (fk >= LA.nz) continue;
            for (int dj = 0; dj < 2; ++dj) {
                const int fj = 2 * J + dj; if (fj >= LA.ny) continue;
                for (int di = 0; di < 2; ++di) {
                    const int fi = 2 * I + di; if (fi >= LA.nx) continue;
                    const int fid = tpIdxC(LA, fi, fj, fk);
                    if (!LA.active[fid]) continue;
                    const int base = fid * 6;
                    double sum = 0.0;
#pragma unroll
                    for (int d = 0; d < 6; ++d) {
                        const int nb = A.nbr[base + d];
                        if (nb >= 0) sum += A.w[base + d] * A.x[nb];
                    }
                    const double r = LA.b[fid] - (LA.diag[fid] * A.x[fid] - sum) * LA.invDx2;
                    s += 0.125 * r;
                }
            }
        }
        B.bs[idx] = s * invInvDx2B;
    }
    __syncthreads();
    tpSolveStagedCoarsest(B, sweeps);
    const int acount = tpCells(LA);
    for (int idx = tid; idx < acount; idx += bdim) {
        if (!LA.active[idx]) continue;
        int i, j, k;
        decode3(idx, LA.nx, LA.ny, i, j, k);
        A.x[idx] += B.x[tpIdxC(LB, i >> 1, j >> 1, k >> 1)];
    }
    __syncthreads();
    for (int s = 0; s < 2; ++s) { tpStagedPassBlock(A, 1); tpStagedPassBlock(A, 0); }
    for (int idx = tid; idx < acount; idx += bdim) LA.x[idx] = A.x[idx];
    for (int idx = tid; idx < bcount; idx += bdim) LB.x[idx] = B.x[idx];
    __syncthreads();
}

// Block-level passes from global memory (levels that do not fit the staging).
__device__ inline void tpBlockLevelDown(const TPLevelDevice& L, const TPLevelDevice& C, double* scratch) {
    const int tid = (int)threadIdx.x, bdim = (int)blockDim.x;
    tpColorPassDev<kTPPassFirst>(L, nullptr, 0, tid, bdim, nullptr, scratch); __syncthreads();
    tpColorPassDev<kTPPassZeroSkipped>(L, nullptr, 1, tid, bdim, nullptr, scratch); __syncthreads();
    tpColorPassDev<kTPPassPlain>(L, nullptr, 0, tid, bdim, nullptr, scratch); __syncthreads();
    tpColorPassDev<kTPPassPlain>(L, nullptr, 1, tid, bdim, nullptr, scratch); __syncthreads();
    tpRestrictGroupsDev(L, C, tid, bdim);
    __syncthreads();
}

__device__ inline void tpBlockLevelUp(const TPLevelDevice& L, const TPLevelDevice& C, double* sumOut, double* scratch) {
    const int tid = (int)threadIdx.x, bdim = (int)blockDim.x;
    tpColorPassDev<kTPPassProlongNbr>(L, &C, 1, tid, bdim, nullptr, scratch); __syncthreads();
    tpColorPassDev<kTPPassProlongSelf>(L, &C, 0, tid, bdim, nullptr, scratch); __syncthreads();
    tpColorPassDev<kTPPassPlain>(L, nullptr, 1, tid, bdim, sumOut, scratch); __syncthreads();
    tpColorPassDev<kTPPassPlain>(L, nullptr, 0, tid, bdim, sumOut, scratch); __syncthreads();
}

// A coarsest level too large for the staging: its sweeps from global memory.
__device__ inline void tpCoarsestGlobalDev(const TPLevelDevice& L, int sweeps, double* scratch) {
    const int tid = (int)threadIdx.x, bdim = (int)blockDim.x;
    for (int s = 0; s < sweeps; ++s) {
        if (s == 0) {
            tpColorPassDev<kTPPassFirst>(L, nullptr, 0, tid, bdim, nullptr, scratch); __syncthreads();
            tpColorPassDev<kTPPassZeroSkipped>(L, nullptr, 1, tid, bdim, nullptr, scratch); __syncthreads();
        } else {
            tpColorPassDev<kTPPassPlain>(L, nullptr, 0, tid, bdim, nullptr, scratch); __syncthreads();
            tpColorPassDev<kTPPassPlain>(L, nullptr, 1, tid, bdim, nullptr, scratch); __syncthreads();
        }
    }
    for (int s = 0; s < sweeps; ++s) {
        tpColorPassDev<kTPPassPlain>(L, nullptr, 1, tid, bdim, nullptr, scratch); __syncthreads();
        tpColorPassDev<kTPPassPlain>(L, nullptr, 0, tid, bdim, nullptr, scratch); __syncthreads();
    }
}

// Sum of x over the active cells of a level (gauge of level 0 when it is the coarsest).
__device__ inline void tpSumActiveXDev(const TPLevelDevice& L, double* sumOut, double* scratch) {
    const int count = tpCells(L);
    double local = 0.0;
    for (int idx = (int)threadIdx.x; idx < count; idx += (int)blockDim.x) if (L.active[idx]) local += L.x[idx];
    const double s = tpBlockSumDev(local, scratch);
    if (threadIdx.x == 0) atomicAdd(sumOut, s);
    __syncthreads();
}

// The V-cycle of levels `first` and coarser in one kernel.  Coop: launched
// cooperatively; the levels above kTPBlockLevelMaxCells cells run on the
// whole grid with grid syncs between the passes, the rest on block 0 (the
// other blocks wait at the next grid sync).  Not Coop: one block does every
// level (no grid syncs; the single-block fallback and the tiny grids).  On
// block 0 the level right above the coarsest and the coarsest are staged in
// shared memory when they fit.  `zeroScalars` / `sumOut`: see
// tpColorPassKernel (level 0 inside this kernel).
template <bool Coop>
__global__ void __launch_bounds__(kTPFusedThreads)
tpVCycleLevelsKernel(const TPLevelDevice* levels, int first, int levelCount, int coarseSweeps,
                     TPPcgControl* ctrl, int zeroScalars, double* sumOut) {
    __shared__ TPLevelDevice sLevels[kTPMaxLevels];
    __shared__ TPStagedLevel sStage[2];
    __shared__ double scratch[32];
    if (ctrl->done) return;
    if (threadIdx.x < (unsigned int)levelCount) sLevels[threadIdx.x] = levels[threadIdx.x];
    if (zeroScalars && blockIdx.x == 0 && threadIdx.x == 0) tpResetIterationScalars(ctrl);
    __syncthreads();
    const int gStart = (int)(blockIdx.x * blockDim.x + threadIdx.x), gStride = (int)(gridDim.x * blockDim.x);
    // A level with fewer colour slots than a warp per block spreads them over
    // the blocks (slot = block + gridDim * thread), so every SM gets rows.
    auto passStart = [&](const TPLevelDevice& L) -> int {
        return (tpColorSlots(L) <= (int)(gridDim.x * 32u)) ? (int)(blockIdx.x + gridDim.x * threadIdx.x) : gStart;
    };
    cg::grid_group grid = cg::this_grid();

    int lev = first;
    if (Coop) {
        for (; lev + 1 < levelCount && tpCells(sLevels[lev]) > kTPBlockLevelMaxCells; ++lev) {
            const TPLevelDevice& L = sLevels[lev];
            const TPLevelDevice& C = sLevels[lev + 1];
            const int ps = passStart(L);
            tpColorPassDev<kTPPassFirst>(L, nullptr, 0, ps, gStride, nullptr, scratch); grid.sync();
            tpColorPassDev<kTPPassZeroSkipped>(L, nullptr, 1, ps, gStride, nullptr, scratch); grid.sync();
            tpColorPassDev<kTPPassPlain>(L, nullptr, 0, ps, gStride, nullptr, scratch); grid.sync();
            tpColorPassDev<kTPPassPlain>(L, nullptr, 1, ps, gStride, nullptr, scratch); grid.sync();
            tpRestrictGroupsDev(L, C, gStart, gStride);
            grid.sync();
        }
    }
    const int blockFirst = lev;
    if (blockIdx.x == 0) {
        const int last = levelCount - 1;
        int l = blockFirst;
        for (; l < last - 1; ++l) tpBlockLevelDown(sLevels[l], sLevels[l + 1], scratch);
        int upFrom;
        const bool coarsestFits = tpCells(sLevels[last]) <= kTPWarpSolveMaxCells;
        if (l == last - 1 && l >= 1 && coarsestFits && tpCells(sLevels[l]) <= kTPWarpSolveMaxCells) {
            tpStagedTwoLevelsDev(sLevels[l], sLevels[last], sStage[0], sStage[1], coarseSweeps);
            upFrom = l - 1;
        } else {
            if (l == last - 1) tpBlockLevelDown(sLevels[l], sLevels[last], scratch);
            if (coarsestFits) {
                tpStageLevel(sLevels[last], sStage[1], true);
                tpSolveStagedCoarsest(sStage[1], coarseSweeps);
                tpStagedWriteBack(sLevels[last], sStage[1]);
            } else {
                tpCoarsestGlobalDev(sLevels[last], coarseSweeps, scratch);
            }
            if (last == 0 && sumOut != nullptr) tpSumActiveXDev(sLevels[0], sumOut, scratch);
            upFrom = last - 1;
        }
        for (int u = upFrom; u >= blockFirst; --u) tpBlockLevelUp(sLevels[u], sLevels[u + 1], (u == 0) ? sumOut : nullptr, scratch);
    }
    if (Coop) {
        grid.sync();
        for (int l = blockFirst - 1; l >= first; --l) {
            const TPLevelDevice& L = sLevels[l];
            const TPLevelDevice& C = sLevels[l + 1];
            const int ps = passStart(L);
            tpColorPassDev<kTPPassProlongNbr>(L, &C, 1, ps, gStride, nullptr, scratch); grid.sync();
            tpColorPassDev<kTPPassProlongSelf>(L, &C, 0, ps, gStride, nullptr, scratch); grid.sync();
            tpColorPassDev<kTPPassPlain>(L, nullptr, 1, ps, gStride, nullptr, scratch); grid.sync();
            tpColorPassDev<kTPPassPlain>(L, nullptr, 0, ps, gStride, nullptr, scratch);
            if (l > first) grid.sync();
        }
    }
}

// --- CG kernels (double, over the active cells) ------------------------------
// Grid-stride kernels with a few cells per thread (tpCgGrid): the loop's
// scalars are read once per thread and the loads of the cells overlap.
__host__ __device__ inline unsigned int tpCgGrid(int n) {
    const unsigned int blocks = (unsigned int)((n + kThreads - 1) / kThreads);
    return (blocks + 3u) / 4u > 0u ? (blocks + 3u) / 4u : 1u;
}

// x = p on active cells (0 elsewhere) and the rhs sum of a sealed box.  The
// control block was zeroed by the host just before.
__global__ void tpInitXKernel(const float* p, const float* rhs, const uint8_t* active, double* x, int n,
                              TPPcgControl* ctrl, int sealed) {
    __shared__ double scratch[32];
    double local = 0.0;
    for (int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x); idx < n; idx += (int)(gridDim.x * blockDim.x)) {
        const bool act = active[idx] != 0;
        x[idx] = act ? (double)p[idx] : 0.0;
        if (sealed && act) local += (double)rhs[idx];
    }
    if (sealed) {
        const double s = tpBlockSumDev(local, scratch);
        if (threadIdx.x == 0) atomicAdd(&ctrl->rhsSum, s);
    }
}

// r = rhs - bMean - A x on active cells (bMean = rhsSum / count in a sealed
// box), max |r| -> rInf0; the last block applies the stopping rule to it.
__global__ void tpInitResidualKernel(TPLevelDevice L, const float* rhs, const double* x, double* r, int n, int activeCount,
                                     int sealed, TPPcgControl* ctrl, float tolRhs) {
    __shared__ float scratch[32];
    __shared__ bool amLast;
    const double bMean = (sealed && activeCount > 0) ? (ctrl->rhsSum / (double)activeCount) : 0.0;
    float local = 0.0f;
    for (int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x); idx < n; idx += (int)(gridDim.x * blockDim.x)) {
        if (!L.active[idx]) { r[idx] = 0.0; continue; }
        int i, j, k;
        decode3(idx, L.nx, L.ny, i, j, k);
        const double sum = tpRowSumDev(L, i, j, k, x);
        const double q = (L.diag[idx] * x[idx] - sum) * L.invDx2;
        const double rv = (double)rhs[idx] - bMean - q;
        r[idx] = rv;
        const double v = fabs(rv);
        local = fmaxf(local, ::isfinite(v) ? (float)v : 0.0f);
    }
    const float m = tpBlockMaxDev(local, scratch);
    if (threadIdx.x == 0) {
        atomicMax(reinterpret_cast<int*>(&ctrl->rInf), __float_as_int(m));
        __threadfence();
        const unsigned int t = atomicInc(&ctrl->ticket, gridDim.x - 1);   // back to 0 on the last block
        amLast = (t == gridDim.x - 1);
    }
    __syncthreads();
    if (amLast && threadIdx.x == 0) {
        __threadfence();
        const float rInf0 = __int_as_float(*reinterpret_cast<volatile int*>(&ctrl->rInf));
        ctrl->rInf0 = rInf0;
        ctrl->iters = 0;
        ctrl->done = (rInf0 > tolRhs && ::isfinite(rInf0)) ? 0 : 1;
    }
}

// done and iters in one load (the first two ints of the control block).
__device__ inline int2 tpCtrlHeader(const TPPcgControl* ctrl) {
    return *reinterpret_cast<const int2*>(&ctrl->done);
}

// deltaNew = r . (z - mean), the mean of the preconditioned residual removed
// in a sealed box (zSum comes from the last two passes of the V-cycle).
__global__ void tpDotRZKernel(const double* r, const double* z, const uint8_t* active, int n, int activeCount, int sealed,
                              TPPcgControl* ctrl) {
    __shared__ double scratch[32];
    const int2 hdr = tpCtrlHeader(ctrl);
    if (hdr.x) return;
    const double mean = (sealed && activeCount > 0) ? (ctrl->zSum / (double)activeCount) : 0.0;
    double local = 0.0;
    for (int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x); idx < n; idx += (int)(gridDim.x * blockDim.x)) {
        if (active[idx]) local += r[idx] * (z[idx] - mean);
    }
    const double s = tpBlockSumDev(local, scratch);
    if (threadIdx.x == 0) atomicAdd(&ctrl->delta[hdr.y & 1], s);
}

// d = (z - mean) + beta d; the first iteration takes d = z - mean.  Stops the
// loop when r . z is not positive (the preconditioner lost symmetry): the
// current iterate stands, like the CPU.
__global__ void tpDirectionKernel(double* d, const double* z, const uint8_t* active, int n, int activeCount, int sealed,
                                  TPPcgControl* ctrl) {
    const int2 hdr = tpCtrlHeader(ctrl);
    if (hdr.x) return;
    const int it = hdr.y;
    const double dn = ctrl->delta[it & 1];
    if (!::isfinite(dn) || !(dn > 0.0)) {
        if (blockIdx.x == 0 && threadIdx.x == 0) ctrl->done = 1;
        return;
    }
    const double mean = (sealed && activeCount > 0) ? (ctrl->zSum / (double)activeCount) : 0.0;
    double beta = 0.0;
    if (it > 0) {
        const double dold = ctrl->delta[(it + 1) & 1];
        if (dold > 0.0) {
            beta = dn / dold;
            if (!::isfinite(beta)) beta = 0.0;
        }
    }
    for (int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x); idx < n; idx += (int)(gridDim.x * blockDim.x)) {
        if (!active[idx]) { d[idx] = 0.0; continue; }
        const double zs = z[idx] - mean;
        d[idx] = (it == 0) ? zs : zs + beta * d[idx];
    }
}

// q = A d and d . q.
__global__ void tpApplyDotKernel(TPLevelDevice L, const double* d, double* q, int n, TPPcgControl* ctrl) {
    __shared__ double scratch[32];
    const int2 hdr = tpCtrlHeader(ctrl);
    if (hdr.x) return;
    double local = 0.0;
    for (int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x); idx < n; idx += (int)(gridDim.x * blockDim.x)) {
        if (!L.active[idx]) { q[idx] = 0.0; continue; }
        int i, j, k;
        decode3(idx, L.nx, L.ny, i, j, k);
        const double sum = tpRowSumDev(L, i, j, k, d);
        const double qv = (L.diag[idx] * d[idx] - sum) * L.invDx2;
        q[idx] = qv;
        local += d[idx] * qv;
    }
    const double s = tpBlockSumDev(local, scratch);
    if (threadIdx.x == 0) atomicAdd(&ctrl->dq, s);
}

// x += alpha d, r -= alpha q with alpha = deltaNew / dq, max |r|; the last
// block counts the iteration and applies the stopping rule (max |r| <= tolRhs
// or max |r| <= relTol rInf0).  A breakdown (d . A d not positive or finite)
// leaves x and r alone and stops, counting the iteration like the CPU.
__global__ void tpUpdateKernel(double* x, double* r, const double* d, const double* q, const uint8_t* active, int n,
                               TPPcgControl* ctrl, float tolRhs, float relTol) {
    __shared__ float scratch[32];
    __shared__ bool amLast;
    const int2 hdr = tpCtrlHeader(ctrl);
    if (hdr.x) return;
    const int it = hdr.y;
    const double dq = ctrl->dq;
    const double dn = ctrl->delta[it & 1];
    bool breakdown = !::isfinite(dq) || !(dq > 0.0) || !::isfinite(dn) || !(dn > 0.0);
    double alpha = 0.0;
    if (!breakdown) {
        alpha = dn / dq;
        if (!::isfinite(alpha)) breakdown = true;
    }
    float local = 0.0f;
    if (!breakdown) {
        for (int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x); idx < n; idx += (int)(gridDim.x * blockDim.x)) {
            if (!active[idx]) continue;
            x[idx] += alpha * d[idx];
            const double rv = r[idx] - alpha * q[idx];
            r[idx] = rv;
            const double v = fabs(rv);
            local = fmaxf(local, ::isfinite(v) ? (float)v : 0.0f);
        }
    }
    const float m = tpBlockMaxDev(local, scratch);
    if (threadIdx.x == 0) {
        atomicMax(reinterpret_cast<int*>(&ctrl->rInf), __float_as_int(m));
        __threadfence();
        const unsigned int t = atomicInc(&ctrl->ticket, gridDim.x - 1);
        amLast = (t == gridDim.x - 1);
    }
    __syncthreads();
    if (amLast && threadIdx.x == 0) {
        __threadfence();
        const float rInf = __int_as_float(*reinterpret_cast<volatile int*>(&ctrl->rInf));
        ctrl->iters = it + 1;
        const bool stop = breakdown || !::isfinite(rInf) || rInf <= tolRhs || rInf <= relTol * ctrl->rInf0;
        ctrl->done = stop ? 1 : 0;
    }
}

// Sum of x over the active cells (gauge of the sealed box, applied by the write-back).
__global__ void tpSumXKernel(const double* x, const uint8_t* active, int n, TPPcgControl* ctrl) {
    __shared__ double scratch[32];
    double local = 0.0;
    for (int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x); idx < n; idx += (int)(gridDim.x * blockDim.x)) {
        if (active[idx]) local += x[idx];
    }
    const double s = tpBlockSumDev(local, scratch);
    if (threadIdx.x == 0) atomicAdd(&ctrl->xSum, s);
}

// p = x - mean on active cells, 0 elsewhere.
__global__ void tpWriteBackKernel(const double* x, const uint8_t* active, float* p, int n, int activeCount, int sealed,
                                  const TPPcgControl* ctrl) {
    const double mean = (sealed && activeCount > 0) ? (ctrl->xSum / (double)activeCount) : 0.0;
    for (int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x); idx < n; idx += (int)(gridDim.x * blockDim.x)) {
        p[idx] = active[idx] ? (float)(x[idx] - mean) : 0.0f;
    }
}

}  // namespace
namespace {

// ---------------------------------------------------------------------------
// Two-phase reseeding: the liquid as in single phase on liquid-only counts,
// the air every step (MACWater3D::reseedAirParticles).
// ---------------------------------------------------------------------------
// Interior liquid cells: occupied by liquid and every face neighbour occupied,
// solid or outside.
__global__ void tpLiquidRegionKernel(const int* countL, const uint8_t* solid, uint8_t* region, int nx, int ny, int nz,
                                     const float* cellOpen) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int cellCount = nx * ny * nz;
    if (idx >= cellCount) return;
    if (solid[idx] || countL[idx] <= 0) { region[idx] = 0; return; }
    if (cellOpen != nullptr && cellOpen[idx] < 1.0f) { region[idx] = 0; return; }   // cut cells are not reseeded
    int i, j, k;
    decode3(idx, nx, ny, i, j, k);
    auto closed = [&](int ni, int nj, int nk) -> bool {
        if (ni < 0 || nj < 0 || nk < 0 || ni >= nx || nj >= ny || nk >= nz) return true;
        const int nid = idxCell3D(ni, nj, nk, nx, ny);
        // a cut neighbour closes the cell like a solid one (MACWater3D::buildReseedCounts)
        return solid[nid] != 0 || countL[nid] > 0 || (cellOpen != nullptr && cellOpen[nid] < 1.0f);
    };
    const bool interior =
        closed(i - 1, j, k) && closed(i + 1, j, k) &&
        closed(i, j - 1, k) && closed(i, j + 1, k) &&
        closed(i, j, k - 1) && closed(i, j, k + 1);
    region[idx] = interior ? 1 : 0;
}

// The donors of the reseeding plan (reseedPlanKernel), decided per cell before
// the sort: killL receives how many of the cell's liquid particles are dropped
// and the cell's liquid count is reduced accordingly; the sort drops the
// ranks [0, killL) and closes the gap (binScatterKernel, window at rank 0).
// Every cell receives a value.
__global__ void tpThinPlanKernel(int* countL, const int* plan, int cellCount, int* killL) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= cellCount) return;
    const int give = min(plan[idx] & 15, countL[idx]);
    if (give > 0) countL[idx] -= give;
    killL[idx] = give;
}

// Air cells above twice the target lose the excess (no budget), likewise
// applied by the sort.
__global__ void tpThinAirCellsKernel(int* countA, const uint8_t* solid, int cellCount, int highBand,
                                     int* killA, int* deadCounter) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= cellCount) return;
    int excess = 0;
    if (!solid[idx]) {
        const int count = countA[idx];
        if (count > highBand) {
            excess = count - highBand;
            countA[idx] = highBand;
            atomicAdd(deadCounter, excess);
        }
    }
    killA[idx] = excess;
}

// Upper bound of the particles the air refill can add this step.
__global__ void tpAirDemandKernel(const int* countL, const int* countA, const uint8_t* solid, int cellCount,
                                  int lowBand, int target, int* out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int need = 0;
    if (idx < cellCount && !solid[idx] && countL[idx] == 0 && countA[idx] < lowBand) need = target - countA[idx];
    for (int o = 16; o > 0; o >>= 1) need += __shfl_down_sync(0xffffffffu, need, o);
    if ((threadIdx.x & 31) == 0 && need) atomicAdd(out, need);
}

// Refill of cells with no liquid particle and too few air particles: a new
// particle is air where phi is positive (two attempts, nothing inside the
// +-r_s band) and, only with `refillLiquid` (Params::twoPhaseRefillLiquid),
// liquid where it is negative; it takes the velocity of its phase's field.
// New air is only placed where phi >= r_s + refillClearance, so it cannot
// move the interface (Params::twoPhaseRefillClearance).  Same seeds as the CPU (per cell and particle).  The new particles
// are appended with their sort keys (cell, rank in the cell's run of their
// phase) and the cell's counts are updated: the sort follows.
__global__ void tpAirRefillKernel(DevParticles P, int base, int limit, int* spawnCounter,
                                  const uint8_t* solid, int* countL, int* countA, const float* phi,
                                  const float* u, const float* v, const float* w,
                                  const float* uA, const float* vA, const float* wA,
                                  const float* fu, const float* fv, const float* fw, uint8_t* relaxMask,
                                  int nx, int ny, int nz, float dx, int target, int lowBand, float rs, int stepCounter,
                                  int* airSpawned, int* liquidSpawned, int* outCell, int* outRank, bool refillLiquid,
                                  float refillClearance, const float* cellOpen, const float* cu, const float* cv, const float* cw,
                                  const float* solidPhi) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int cellCount = nx * ny * nz;
    if (idx >= cellCount) return;
    if (solid[idx] || countL[idx] > 0) return;
    if (cutCellNextToLiquidDev(idx, countL, cellOpen, cu, cv, cw, nx, ny, nz)) return;   // SDF solids
    const int haveAir = countA[idx];
    if (haveAir >= lowBand) return;
    int i, j, k;
    decode3(idx, nx, ny, i, j, k);
    const int need = target - haveAir;
    int air = 0, liq = 0;
    bool full = false;
    for (int n = 0; n < need && !full; ++n) {
        unsigned int seed = (unsigned int)(i + 92821U * j + 68917U * k + 131U * (n + 1) + 17U * stepCounter + 7U);
        bool placed = false;
        for (int attempt = 0; attempt < 2 && !placed; ++attempt) {
            MACWater3D::Particle p;
            p.x = (i + 0.1f + 0.8f * rand01FromSeed(seed)) * dx;
            p.y = (j + 0.1f + 0.8f * rand01FromSeed(seed)) * dx;
            p.z = (k + 0.1f + 0.8f * rand01FromSeed(seed)) * dx;
            // SDF solids: never inside the solid (the push-out could carry it into the liquid)
            if (solidPhi != nullptr && solidPhiDev(solidPhi, p.x, p.y, p.z, nx, ny, nz, dx, nullptr, nullptr, nullptr) < kSdfParticleGap * dx) continue;
            const float ph = sampleCellCenteredDev(phi, p.x, p.y, p.z, dx, nx, ny, nz);
            if (fabsf(ph) < rs) continue;
            // Liquid is conserved particle by particle unless the paper's rule
            // is asked for (Params::twoPhaseRefillLiquid); no slot is taken.
            if (ph < 0.0f && !refillLiquid) continue;
            // New air keeps clear of the interface (Params::twoPhaseRefillClearance).
            if (ph >= 0.0f && ph < rs + refillClearance) continue;
            const int slot = atomicAdd(spawnCounter, 1);
            if (slot >= limit) { full = true; break; }
            int rank;
            if (ph < 0.0f) {
                p.phase = MACWater3D::kPhaseLiquid;
                velAtDev(p.x, p.y, p.z, u, v, w, fu, fv, fw, nx, ny, nz, dx, p.u, p.v, p.w);
                rank = liq++;                 // the cell had no liquid
            } else {
                p.phase = MACWater3D::kPhaseAir;
                velAtDev(p.x, p.y, p.z, uA, vA, wA, fu, fv, fw, nx, ny, nz, dx, p.u, p.v, p.w);
                rank = haveAir + air++;
            }
            p.age = 0.0f;
            p.c00 = p.c01 = p.c02 = 0.0f;
            p.c10 = p.c11 = p.c12 = 0.0f;
            p.c20 = p.c21 = p.c22 = 0.0f;
            devStoreParticle(P, base + slot, p);
            outCell[base + slot] = idx;
            outRank[base + slot] = rank;
            relaxMask[idx] = 1;
            placed = true;
        }
    }
    if (air) { countA[idx] = haveAir + air; atomicAdd(airSpawned, air); }
    if (liq) { countL[idx] = liq; atomicAdd(liquidSpawned, liq); }
}

}  // namespace
namespace {

// ---------------------------------------------------------------------------
// Closed air pockets (Params::twoPhasePocketVolume; the algorithm and the
// bookkeeping are in water3d_pockets.h, the CPU labelling is
// MACWater3D::labelAirPocketsCpu).  The air regions of phiProj are labelled
// by a union-find over the cells (tpPocketRep / tpPocketHook: every region
// ends with its smallest cell index as root, the same partition as the CPU's
// flood fill).  Per root: air cells, volume and flags (open, holds a
// cell of a last-step pocket); the regions the bookkeeping needs (closed ones
// of at least kRecordCells, and any that holds a last-step pocket's cell) are
// listed, the (region, old pocket) links go into a small hash set, and one
// copy brings both to the host, which runs water3d_pockets::advance and sends
// back the code of every listed region and the pockets' sources.
// ---------------------------------------------------------------------------
constexpr int kPocketMaxRegions = 4096;
constexpr int kPocketLinkSlots = 4096;      // power of two
constexpr int kPocketMaxInjections = 64;
struct TPPocketHeader { int count; int overflow; int linkOverflow; int pad; };
struct TPPocketRegion { double volume; int cells; int flags; int class2; int pad; };
constexpr std::size_t kPocketDownRegions = sizeof(TPPocketHeader);
constexpr std::size_t kPocketDownLinks = kPocketDownRegions + sizeof(TPPocketRegion) * kPocketMaxRegions;
constexpr std::size_t kPocketDownInjections = kPocketDownLinks + sizeof(unsigned long long) * kPocketLinkSlots;
constexpr std::size_t kPocketDownBytes = kPocketDownInjections + sizeof(int) * kPocketMaxInjections;
constexpr std::size_t kPocketUpCodes = 0;
constexpr std::size_t kPocketUpSources = sizeof(int) * kPocketMaxRegions;
constexpr std::size_t kPocketUpInjections = kPocketUpSources + sizeof(float) * kPocketMaxRegions;
constexpr std::size_t kPocketUpBytes = kPocketUpInjections + sizeof(int) * kPocketMaxInjections;
constexpr unsigned long long kPocketEmptyKey = ~0ull;

__device__ inline int tpPocketOfCodeDev(int code) { return code >= 0 ? code : (code <= -2 ? -2 - code : -1); }

// Union-find after Jaiganesh and Burtscher 2018 (ECL-CC).  A parent always
// has a smaller index than its child, so a cell is a root when its parent is
// not smaller.  The representative walk re-points every cell it passes to its
// grandparent (an ancestor, so concurrent hooks stay valid), which keeps the
// trees of the large atmosphere region shallow.
__device__ inline int tpPocketRep(int* label, int v) {
    volatile int* L = label;
    int curr = L[v];
    if (curr != v) {
        int prev = v, next;
        while (curr > (next = L[curr])) {
            L[prev] = next;
            prev = curr;
            curr = next;
        }
    }
    return curr;
}

// Joins the regions of a and b: the larger root is hooked under the smaller
// by a compare-and-swap that only succeeds while it is still a root; when
// another thread hooked it first the walk goes on from its new parent.
__device__ inline void tpPocketHook(int* label, int a, int b) {
    int ra = tpPocketRep(label, a), rb = tpPocketRep(label, b);
    while (ra != rb) {
        if (ra < rb) { const int t = ra; ra = rb; rb = t; }
        const int ret = atomicCAS(label + ra, ra, rb);
        if (ret == ra) return;
        ra = ret;
    }
}

__device__ inline bool tpPocketAirDev(const float* phiProj, const uint8_t* solid, int id) {
    return !solid[id] && phiProj[id] > 0.0f;
}

// Air cells (non-solid, phiProj > 0) start under their -x, -y or -z air
// neighbour (the first one through an open face), or as their own root; their
// per-root sums are cleared (only an air cell's slot can belong to a root).
__global__ void tpPocketInitKernel(const float* phiProj, const uint8_t* solid, const float* fu, const float* fv, const float* fw,
                                   int* label, int* rootCells, double* rootVolume, int* rootFlags, int* rootClass2,
                                   int nx, int ny, int nz) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = nx * ny * nz;
    if (idx >= n) return;
    if (!tpPocketAirDev(phiProj, solid, idx)) { label[idx] = -1; return; }
    int i, j, k;
    decode3(idx, nx, ny, i, j, k);
    int parent = idx;
    if (i > 0 && tpPocketAirDev(phiProj, solid, idx - 1) && faceWeightAt(fu, idxU3D(i, j, k, nx, ny)) > 0.0f) parent = idx - 1;
    else if (j > 0 && tpPocketAirDev(phiProj, solid, idx - nx) && faceWeightAt(fv, idxV3D(i, j, k, nx, ny)) > 0.0f) parent = idx - nx;
    else if (k > 0 && tpPocketAirDev(phiProj, solid, idx - nx * ny) && faceWeightAt(fw, idxW3D(i, j, k, nx, ny)) > 0.0f) parent = idx - nx * ny;
    label[idx] = parent;
    rootCells[idx] = 0;
    rootVolume[idx] = 0.0;
    rootFlags[idx] = 0;
    rootClass2[idx] = 0;
}

// Each air cell joins its -x, -y, -z air neighbours through faces that are not
// closed; the first of them is its parent since the init and needs no hook.
__global__ void tpPocketUniteKernel(int* label, const float* fu, const float* fv, const float* fw, int nx, int ny, int nz) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = nx * ny * nz;
    if (idx >= n || label[idx] < 0) return;
    int i, j, k;
    decode3(idx, nx, ny, i, j, k);
    const bool lx = i > 0 && label[idx - 1] >= 0 && faceWeightAt(fu, idxU3D(i, j, k, nx, ny)) > 0.0f;
    const bool ly = j > 0 && label[idx - nx] >= 0 && faceWeightAt(fv, idxV3D(i, j, k, nx, ny)) > 0.0f;
    const bool lz = k > 0 && label[idx - nx * ny] >= 0 && faceWeightAt(fw, idxW3D(i, j, k, nx, ny)) > 0.0f;
    if (ly && lx) tpPocketHook(label, idx, idx - nx);
    if (lz && (lx || ly)) tpPocketHook(label, idx, idx - nx * ny);
}

// Every air cell points at its region's root (the region's smallest cell index).
__global__ void tpPocketCompressKernel(int* label, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n || label[idx] < 0) return;
    label[idx] = tpPocketRep(label, idx);
}

// Per root: air cells, air volume (cells), all-air cells (no liquid face
// neighbour: the projection's class 2, so the host can count the free ones),
// flags 1 (a cell in the tank's top row: open) and 2 (a cell of a last-step
// pocket).  The cells of one region in a block (the bulk of the atmosphere or
// of a pocket) are summed in shared memory and added once; the others cell by
// cell.
__global__ void tpPocketAccumulateKernel(const int* label, const float* phiProj, const uint8_t* solid, const int* codePrev, int linkPrev,
                                         int* rootCells, double* rootVolume, int* rootFlags, int* rootClass2,
                                         int nx, int ny, int nz, int jOpen, float invDx) {
    __shared__ int sRoot, sCells, sFlags, sClass2;
    __shared__ float sVol;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = nx * ny * nz;
    int root = -1, flags = 0, class2 = 0;
    float frac = 0.0f;
    if (idx < n) {
        root = label[idx];
        if (root >= 0) {
            frac = clamp013D(0.5f + phiProj[idx] * invDx);
            int i, j, k;
            decode3(idx, nx, ny, i, j, k);
            if (j == jOpen) flags |= 1;
            if (linkPrev && tpPocketOfCodeDev(codePrev[idx]) >= 0) flags |= 2;
            auto liquidAt = [&](int a, int bb, int c) -> bool {
                if (a < 0 || bb < 0 || c < 0 || a >= nx || bb >= ny || c >= nz) return false;
                const int nid = idxCell3D(a, bb, c, nx, ny);
                return !solid[nid] && phiProj[nid] < 0.0f;
            };
            class2 = (liquidAt(i - 1, j, k) || liquidAt(i + 1, j, k) || liquidAt(i, j - 1, k) ||
                      liquidAt(i, j + 1, k) || liquidAt(i, j, k - 1) || liquidAt(i, j, k + 1)) ? 0 : 1;
        }
    }
    if (threadIdx.x == 0) { sRoot = -1; sCells = 0; sFlags = 0; sClass2 = 0; sVol = 0.0f; }
    __syncthreads();
    if (root >= 0 && sRoot < 0) atomicCAS(&sRoot, -1, root);
    __syncthreads();
    const int blockRoot = sRoot;
    const bool shared = (root >= 0 && root == blockRoot);
    float f = shared ? frac : 0.0f;
    int c = shared ? 1 : 0, fl = shared ? flags : 0, c2 = shared ? class2 : 0;
    for (int o = 16; o > 0; o >>= 1) {
        f += __shfl_down_sync(0xffffffffu, f, o);
        c += __shfl_down_sync(0xffffffffu, c, o);
        c2 += __shfl_down_sync(0xffffffffu, c2, o);
        fl |= __shfl_down_sync(0xffffffffu, fl, o);
    }
    if ((threadIdx.x & 31) == 0 && c > 0) {
        atomicAdd(&sVol, f);
        atomicAdd(&sCells, c);
        if (c2) atomicAdd(&sClass2, c2);
        if (fl) atomicOr(&sFlags, fl);
    }
    if (root >= 0 && !shared) {
        atomicAdd(rootVolume + root, (double)frac);
        atomicAdd(rootCells + root, 1);
        if (class2) atomicAdd(rootClass2 + root, 1);
        if (flags) atomicOr(rootFlags + root, flags);
    }
    __syncthreads();
    if (threadIdx.x == 0 && sCells > 0) {
        atomicAdd(rootVolume + blockRoot, (double)sVol);
        atomicAdd(rootCells + blockRoot, sCells);
        if (sClass2) atomicAdd(rootClass2 + blockRoot, sClass2);
        if (sFlags) atomicOr(rootFlags + blockRoot, sFlags);
    }
}

// Liquid cells that still hold air (-dx/2 < phiProj <= 0) give their air
// fraction to the first closed region next to them (-x, +x, -y, +y, -z, +z),
// as the CPU and the benchmark's probe.
__global__ void tpPocketPartialKernel(const int* label, const float* phiProj, const uint8_t* solid, const int* rootFlags,
                                      double* rootVolume, int nx, int ny, int nz, float invDx) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = nx * ny * nz;
    if (idx >= n || label[idx] >= 0 || solid[idx]) return;
    const float f = 0.5f + phiProj[idx] * invDx;
    if (!(f > 0.0f)) return;
    int i, j, k;
    decode3(idx, nx, ny, i, j, k);
    const int di[6] = {-1, 1, 0, 0, 0, 0}, dj[6] = {0, 0, -1, 1, 0, 0}, dk[6] = {0, 0, 0, 0, -1, 1};
    for (int q = 0; q < 6; ++q) {
        const int a = i + di[q], bb = j + dj[q], c = k + dk[q];
        if (a < 0 || bb < 0 || c < 0 || a >= nx || bb >= ny || c >= nz) continue;
        const int r = label[idxCell3D(a, bb, c, nx, ny)];
        if (r >= 0 && !(rootFlags[r] & 1)) {
            atomicAdd(rootVolume + r, (double)clamp013D(f));
            return;
        }
    }
}

// The regions the bookkeeping needs, listed in arrival order.
__global__ void tpPocketReportKernel(const int* label, const int* rootCells, const double* rootVolume, const int* rootFlags,
                                     const int* rootClass2, int* rootIndex, TPPocketHeader* header, TPPocketRegion* regions,
                                     double recordCells, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n || label[idx] != idx) return;
    const int flags = rootFlags[idx];
    const double vol = rootVolume[idx];
    int out = -1;
    if ((flags & 2) || (!(flags & 1) && vol >= recordCells)) {
        const int slot = atomicAdd(&header->count, 1);
        if (slot < kPocketMaxRegions) {
            TPPocketRegion r;
            r.volume = vol;
            r.cells = rootCells[idx];
            r.flags = flags;
            r.class2 = rootClass2[idx];
            r.pad = 0;
            regions[slot] = r;
            out = slot;
        } else {
            atomicExch(&header->overflow, 1);
        }
    }
    rootIndex[idx] = out;
}

// (region, last-step pocket) pairs of the cells that changed hands, in a hash set.
__global__ void tpPocketLinkKernel(const int* label, const int* rootIndex, const int* codePrev,
                                   unsigned long long* keys, TPPocketHeader* header, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long key = kPocketEmptyKey;
    if (idx < n) {
        const int root = label[idx];
        if (root >= 0) {
            const int o = tpPocketOfCodeDev(codePrev[idx]);
            const int r = (o >= 0) ? rootIndex[root] : -1;
            if (r >= 0) key = ((unsigned long long)(unsigned int)r << 32) | (unsigned long long)(unsigned int)o;
        }
    }
    // One insert per warp when all its cells carry the same pair (the bulk of a pocket).
    const unsigned long long first = __shfl_sync(0xffffffffu, key, 0);
    const bool uniform = __all_sync(0xffffffffu, key == first);
    if (key == kPocketEmptyKey || (uniform && (threadIdx.x & 31) != 0)) return;
    const unsigned int r = (unsigned int)(key >> 32), o = (unsigned int)(key & 0xffffffffu);
    unsigned int h = (r * 73856093u ^ o * 19349663u) & (unsigned int)(kPocketLinkSlots - 1);
    const volatile unsigned long long* vk = keys;
    for (int probe = 0; probe < kPocketLinkSlots; ++probe) {
        if (vk[h] == key) return;
        const unsigned long long prev = atomicCAS(keys + h, kPocketEmptyKey, key);
        if (prev == kPocketEmptyKey || prev == key) return;
        h = (h + 1u) & (unsigned int)(kPocketLinkSlots - 1);
    }
    atomicExch(&header->linkOverflow, 1);
}

// The listed region (or -1) of each injected sphere's centre cell.
__global__ void tpPocketInjectionKernel(const int* label, const int* rootIndex, const int* cells, int count, int* out) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count) return;
    const int cell = cells[t];
    int r = -1;
    if (cell >= 0) {
        const int root = label[cell];
        if (root >= 0) r = rootIndex[root];
    }
    out[t] = r;
}

// The pocket code of every cell from its region's code (water3d_pockets.h).
__global__ void tpPocketCodeKernel(const int* label, const int* rootIndex, const int* regionCode, int* code, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const int root = label[idx];
    int c = -1;
    if (root >= 0) {
        const int r = rootIndex[root];
        if (r >= 0) c = regionCode[r];
    }
    code[idx] = c;
}

void freePocketArrays(MACWater3DCudaBackend* b) {
    freeArray(b->d_pocketLabel); freeArray(b->d_pocketRootCells); freeArray(b->d_pocketRootVolume);
    freeArray(b->d_pocketRootFlags); freeArray(b->d_pocketRootIndex); freeArray(b->d_pocketRootClass2);
    freeArray(b->d_pocketCode); freeArray(b->d_pocketCodePrev);
    freeArray(b->d_pocketDown); freeArray(b->d_pocketUp);
    if (b->h_pocketDown) { (void)cudaFreeHost(b->h_pocketDown); b->h_pocketDown = nullptr; }
    if (b->h_pocketUp) { (void)cudaFreeHost(b->h_pocketUp); b->h_pocketUp = nullptr; }
    for (cudaEvent_t& ev : b->pocketEvents) { if (ev) { (void)cudaEventDestroy(ev); ev = nullptr; } }
    b->pocketAllocated = false;
    b->pocketPrevValid = false;
    b->pocketPending = false;
}

bool ensurePocketArrays(MACWater3DCudaBackend* b) {
    if (b->pocketAllocated) return true;
    const std::size_t n = (std::size_t)b->cellCount;
    bool ok = allocArray(b->d_pocketLabel, n, "pocket label") && allocArray(b->d_pocketRootCells, n, "pocket root cells") &&
              allocArray(b->d_pocketRootVolume, n, "pocket root volume") && allocArray(b->d_pocketRootFlags, n, "pocket root flags") &&
              allocArray(b->d_pocketRootIndex, n, "pocket root index") && allocArray(b->d_pocketRootClass2, n, "pocket root class 2") &&
              allocArray(b->d_pocketCode, n, "pocket code") &&
              allocArray(b->d_pocketCodePrev, n, "pocket code prev") && allocArray(b->d_pocketDown, kPocketDownBytes, "pocket download") &&
              allocArray(b->d_pocketUp, kPocketUpBytes, "pocket upload");
    if (ok) {
        void* host = nullptr;
        ok = !cudaFail(b, cudaHostAlloc(&host, kPocketDownBytes, cudaHostAllocDefault), "pocket download mirror");
        if (ok) b->h_pocketDown = static_cast<unsigned char*>(host);
    }
    if (ok) {
        void* host = nullptr;
        ok = !cudaFail(b, cudaHostAlloc(&host, kPocketUpBytes, cudaHostAllocDefault), "pocket upload mirror");
        if (ok) b->h_pocketUp = static_cast<unsigned char*>(host);
    }
    for (cudaEvent_t& ev : b->pocketEvents) {
        if (ok && !ev) ok = !cudaFail(b, cudaEventCreate(&ev), "pocket event");
    }
    if (ok) ok = !cudaFail(b, cudaMemset(b->d_pocketCode, 0xFF, n * sizeof(int)), "pocket code reset");
    if (!ok) { freePocketArrays(b); return false; }
    b->pocketAllocated = true;
    b->pocketPrevValid = false;
    return true;
}

}  // namespace
namespace {

// ---------------------------------------------------------------------------
// Host side: two-phase device state.
// ---------------------------------------------------------------------------
void destroyTwoPhaseLevels(MACWater3DCudaBackend* b) {
    for (TPLevelDevice& L : b->tpLevels) {
        freeArray(L.active); freeArray(L.wU); freeArray(L.wV); freeArray(L.wW);
        freeArray(L.dirichlet); freeArray(L.diag); freeArray(L.invDiag);
        if (L.ownsVectors) { freeArray(L.x); freeArray(L.b); freeArray(L.r); }
    }
    b->tpLevels.clear();
    b->tpFusedFirstLevel = -1;
    b->tpCoopGrid = 0;
    b->tpCoopLevel = -1;
    b->tpLevelPackValid = false;
}

void freeTwoPhaseArrays(MACWater3DCudaBackend* b) {
    destroyTwoPhaseLevels(b);
    freePocketArrays(b);
    freeArray(b->d_uA); freeArray(b->d_vA); freeArray(b->d_wA);
    freeArray(b->d_uWeightA); freeArray(b->d_vWeightA); freeArray(b->d_wWeightA);
    freeArray(b->d_uPrevA); freeArray(b->d_vPrevA); freeArray(b->d_wPrevA);
    freeArray(b->d_uDeltaA); freeArray(b->d_vDeltaA); freeArray(b->d_wDeltaA);
    freeArray(b->d_validUA); freeArray(b->d_validVA); freeArray(b->d_validWA);
    freeArray(b->d_phi); freeArray(b->d_phiProj); freeArray(b->d_kappa);
    freeArray(b->d_gradPhiX); freeArray(b->d_gradPhiY); freeArray(b->d_gradPhiZ);
    freeArray(b->d_lsA); freeArray(b->d_lsB); freeArray(b->d_lsC); freeArray(b->d_lsD);
    freeArray(b->d_lsE); freeArray(b->d_lsF); freeArray(b->d_lsG); freeArray(b->d_lsH);
    freeArray(b->d_lsState); freeArray(b->d_lsState2); freeArray(b->d_lsState3); freeArray(b->d_lsState4); freeArray(b->d_cellClass);
    freeArray(b->d_faceFracU); freeArray(b->d_faceFracV); freeArray(b->d_faceFracW);
    freeArray(b->d_faceThetaU); freeArray(b->d_faceThetaV); freeArray(b->d_faceThetaW);
    freeArray(b->d_faceWeightU); freeArray(b->d_faceWeightV); freeArray(b->d_faceWeightW);
    freeArray(b->d_tpX); freeArray(b->d_tpR); freeArray(b->d_tpZ); freeArray(b->d_tpD); freeArray(b->d_tpQ); freeArray(b->d_tpR0);
    freeArray(b->d_tpCounters); freeArray(b->d_tpScalars); freeArray(b->d_tpLevelPack); freeArray(b->d_tpCtrl);
    if (b->h_tpCtrl) { (void)cudaFreeHost(b->h_tpCtrl); b->h_tpCtrl = nullptr; }
    for (cudaEvent_t& ev : b->tpCtrlEvents) { if (ev) { (void)cudaEventDestroy(ev); ev = nullptr; } }
    freeArray(b->d_escaped); freeArray(b->d_escapedList);
    b->tpParticleCapacity = 0;
    b->twoPhaseAllocated = false;
}

// Multigrid hierarchy of the two-phase solve (same level sizes as the CPU).
bool buildTwoPhaseLevels(MACWater3DCudaBackend* b) {
    destroyTwoPhaseLevels(b);
    int lx = b->nx, ly = b->ny, lz = b->nz;
    for (int lev = 0; lev < kTPMaxLevels; ++lev) {
        TPLevelDevice L;
        L.nx = lx; L.ny = ly; L.nz = lz;
        L.invDx2 = (lev == 0) ? 1.0 / ((double)b->dx * (double)b->dx) : 0.25 * b->tpLevels.back().invDx2;
        L.dx2 = 1.0 / L.invDx2;
        const std::size_t n = (std::size_t)lx * ly * lz;
        bool ok = allocArray(L.active, n, "tp mg active") &&
                  allocArray(L.wU, (std::size_t)(lx + 1) * ly * lz, "tp mg wU") &&
                  allocArray(L.wV, (std::size_t)lx * (ly + 1) * lz, "tp mg wV") &&
                  allocArray(L.wW, (std::size_t)lx * ly * (lz + 1), "tp mg wW") &&
                  allocArray(L.dirichlet, n, "tp mg dirichlet") &&
                  allocArray(L.diag, n, "tp mg diag") && allocArray(L.invDiag, n, "tp mg invDiag");
        if (ok && lev == 0) {
            L.x = b->d_tpZ; L.b = b->d_tpR; L.r = b->d_tpR0;   // level 0 aliases the CG vectors
            L.ownsVectors = false;
        } else if (ok) {
            ok = allocArray(L.x, n, "tp mg x") && allocArray(L.b, n, "tp mg b") && allocArray(L.r, n, "tp mg r");
            L.ownsVectors = true;
        }
        if (!ok) {
            freeArray(L.active); freeArray(L.wU); freeArray(L.wV); freeArray(L.wW); freeArray(L.dirichlet); freeArray(L.diag); freeArray(L.invDiag);
            if (L.ownsVectors) { freeArray(L.x); freeArray(L.b); freeArray(L.r); }
            destroyTwoPhaseLevels(b);
            return false;
        }
        b->tpLevels.push_back(L);
        if (lx <= 4 || ly <= 4 || lz <= 4) break;
        const int cx = std::max(2, (lx + 1) / 2), cy = std::max(2, (ly + 1) / 2), cz = std::max(2, (lz + 1) / 2);
        if (cx == lx && cy == ly && cz == lz) break;
        lx = cx; ly = cy; lz = cz;
    }
    b->tpFusedFirstLevel = -1;
    for (std::size_t lev = 0; lev < b->tpLevels.size(); ++lev) {
        const TPLevelDevice& L = b->tpLevels[lev];
        if (L.nx * L.ny * L.nz <= kTPFusedMaxCells) { b->tpFusedFirstLevel = (int)lev; break; }
    }
    // Every level below the finest in one cooperative kernel: one block of
    // kTPCoopThreads per colour slot of level 1, within what stays resident.
    b->tpCoopGrid = 0;
    b->tpCoopLevel = -1;
    if (b->tpLevels.size() > 1 && tpCells(b->tpLevels[1]) > kTPBlockLevelMaxCells) {
        int dev = 0, coop = 0, sms = 0, perSM = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev) == cudaSuccess && coop != 0 &&
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSM, tpVCycleLevelsKernel<true>, kTPCoopThreads, 0) == cudaSuccess &&
            sms * perSM > 0) {
            const int want = (tpColorSlots(b->tpLevels[1]) + kTPCoopThreads - 1) / kTPCoopThreads;
            b->tpCoopGrid = std::max(1, std::min(want, sms * perSM));
            b->tpCoopLevel = 1;
        }
        (void)cudaGetLastError();
    }
    W3D_CUDA_TRY(b, cudaMemcpy(b->d_tpLevelPack, b->tpLevels.data(), b->tpLevels.size() * sizeof(TPLevelDevice), cudaMemcpyHostToDevice));
    b->tpLevelPackValid = true;
    return true;
}

bool ensureTwoPhaseArrays(MACWater3DCudaBackend* b) {
    if (!b->twoPhaseAllocated) {
        const std::size_t n = (std::size_t)b->cellCount;
        const std::size_t uc = (std::size_t)b->uCount, vc = (std::size_t)b->vCount, wc = (std::size_t)b->wCount;
        const std::size_t faces = uc + vc + wc;
        bool ok = true;
        ok = ok && allocArray(b->d_uA, uc, "air u") && allocArray(b->d_vA, vc, "air v") && allocArray(b->d_wA, wc, "air w");
        ok = ok && allocArray(b->d_uWeightA, uc, "air uWeight") && allocArray(b->d_vWeightA, vc, "air vWeight") && allocArray(b->d_wWeightA, wc, "air wWeight");
        ok = ok && allocArray(b->d_uPrevA, uc, "air uPrev") && allocArray(b->d_vPrevA, vc, "air vPrev") && allocArray(b->d_wPrevA, wc, "air wPrev");
        ok = ok && allocArray(b->d_uDeltaA, uc, "air uDelta") && allocArray(b->d_vDeltaA, vc, "air vDelta") && allocArray(b->d_wDeltaA, wc, "air wDelta");
        ok = ok && allocArray(b->d_validUA, uc, "air validU") && allocArray(b->d_validVA, vc, "air validV") && allocArray(b->d_validWA, wc, "air validW");
        ok = ok && allocArray(b->d_phi, n, "phi") && allocArray(b->d_phiProj, n, "phiProj") && allocArray(b->d_kappa, n, "kappa");
        ok = ok && allocArray(b->d_gradPhiX, n, "gradPhiX") && allocArray(b->d_gradPhiY, n, "gradPhiY") && allocArray(b->d_gradPhiZ, n, "gradPhiZ");
        ok = ok && allocArray(b->d_lsA, n, "level set scratch a") && allocArray(b->d_lsB, n, "level set scratch b");
        ok = ok && allocArray(b->d_lsC, n, "level set scratch c") && allocArray(b->d_lsD, n, "level set scratch d");
        ok = ok && allocArray(b->d_lsState, n, "level set state") && allocArray(b->d_cellClass, n, "cell class");
        ok = ok && allocArray(b->d_lsE, n, "level set scratch e") && allocArray(b->d_lsF, n, "level set scratch f");
        ok = ok && allocArray(b->d_lsG, n, "level set scratch g") && allocArray(b->d_lsH, n, "level set scratch h");
        ok = ok && allocArray(b->d_lsState2, n, "level set state 2") && allocArray(b->d_lsState3, n, "level set state 3");
        ok = ok && allocArray(b->d_lsState4, n, "level set state 4");
        ok = ok && allocArray(b->d_faceFracU, uc, "face frac u") && allocArray(b->d_faceFracV, vc, "face frac v") && allocArray(b->d_faceFracW, wc, "face frac w");
        ok = ok && allocArray(b->d_faceThetaU, uc, "face theta u") && allocArray(b->d_faceThetaV, vc, "face theta v") && allocArray(b->d_faceThetaW, wc, "face theta w");
        ok = ok && allocArray(b->d_faceWeightU, uc, "face weight u") && allocArray(b->d_faceWeightV, vc, "face weight v") && allocArray(b->d_faceWeightW, wc, "face weight w");
        ok = ok && allocArray(b->d_tpX, n, "tp x") && allocArray(b->d_tpR, n, "tp r") && allocArray(b->d_tpZ, n, "tp z");
        ok = ok && allocArray(b->d_tpD, n, "tp d") && allocArray(b->d_tpQ, n, "tp q") && allocArray(b->d_tpR0, n, "tp r0");
        ok = ok && allocArray(b->d_tpCounters, kNumTPCounters, "tp counters") && allocArray(b->d_tpScalars, 1, "tp scalars");
        ok = ok && allocArray(b->d_tpLevelPack, kTPMaxLevels, "tp level pack") && allocArray(b->d_tpCtrl, 1, "tp pcg control");
        (void)faces;
        if (ok && !b->h_tpCtrl) {
            void* host = nullptr;
            ok = !cudaFail(b, cudaHostAlloc(&host, 3 * sizeof(TPPcgControl), cudaHostAllocDefault), "tp pcg mirror");
            if (ok) { b->h_tpCtrl = static_cast<TPPcgControl*>(host); std::memset(host, 0, 3 * sizeof(TPPcgControl)); }
        }
        for (cudaEvent_t& ev : b->tpCtrlEvents) {
            if (ok && !ev) ok = !cudaFail(b, cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "tp pcg event");
        }
        if (!ok) { freeTwoPhaseArrays(b); return false; }
        if (cudaFail(b, cudaMemset(b->d_uA, 0, uc * sizeof(float)), "air reset") ||
            cudaFail(b, cudaMemset(b->d_vA, 0, vc * sizeof(float)), "air reset") ||
            cudaFail(b, cudaMemset(b->d_wA, 0, wc * sizeof(float)), "air reset") ||
            cudaFail(b, cudaMemset(b->d_phi, 0, n * sizeof(float)), "phi reset") ||
            cudaFail(b, cudaMemset(b->d_phiProj, 0, n * sizeof(float)), "phi reset") ||
            cudaFail(b, cudaMemset(b->d_kappa, 0, n * sizeof(float)), "kappa reset") ||
            cudaFail(b, cudaMemset(b->d_tpCounters, 0, kNumTPCounters * sizeof(int)), "tp counter reset")) {
            freeTwoPhaseArrays(b);
            return false;
        }
        if (!buildTwoPhaseLevels(b)) { freeTwoPhaseArrays(b); return false; }
        b->twoPhaseAllocated = true;
        b->tpVolumeReferenceMass = -1.0f;
    }
    // Particle-sized arrays follow the particle capacity.
    if (b->tpParticleCapacity < b->particleCapacity) {
        const std::size_t cap = (std::size_t)b->particleCapacity;
        if (!allocArray(b->d_escaped, cap, "escaped flags") ||
            !allocArray(b->d_escapedList, cap, "escaped list")) {
            freeArray(b->d_escaped); freeArray(b->d_escapedList);
            b->tpParticleCapacity = 0;
            return false;
        }
        b->tpParticleCapacity = b->particleCapacity;
    }
    return true;
}

// Initial air fill at rest (MACWater3D::seedAirPhase) on the bins' per-phase
// counts; the caller rebins.
bool seedAirOnDevice(MACWater3DCudaBackend* b, int& seeded) {
    seeded = 0;
    const int n = b->cellCount;
    const int ppc = std::max(1, b->params.particlesPerCell);
    W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_tpCounters + kTPCntSeedCells, 0, sizeof(int)));
    const float* cutOpen = b->sdf ? b->d_cellOpen : nullptr;
    tpSeedAirCountKernel<<<gridFor(n), kThreads>>>(b->d_binCountL, b->d_binCountA, b->d_solid, n, b->d_tpCounters + kTPCntSeedCells,
                                                   cutOpen, b->d_faceOpenU, b->d_faceOpenV, b->d_faceOpenW, b->nx, b->ny, b->nz);
    int cells = 0;
    W3D_CUDA_TRY(b, cudaMemcpy(&cells, b->d_tpCounters + kTPCntSeedCells, sizeof(int), cudaMemcpyDeviceToHost));
    if (cells <= 0) return true;
    const int hardCap = (b->params.maxParticles > 0) ? b->params.maxParticles : (INT_MAX / 4);
    long long want = (long long)cells * ppc;
    want = std::min<long long>(want, (long long)std::max(0, hardCap - b->particleCount));
    int limit = (int)std::max<long long>(0, want);
    if (limit <= 0) return true;
    if (!ensureParticleCapacity(b, b->particleCount + limit)) limit = std::max(0, b->particleCapacity - b->particleCount);
    if (limit <= 0) return true;
    if (!ensureTwoPhaseArrays(b)) return false;
    W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_tpCounters + kTPCntSpawn, 0, sizeof(int)));
    const int n1 = (int)std::ceil(std::cbrt((float)ppc));
    tpSeedAirKernel<<<gridFor(n), kThreads>>>(b->d_particles, b->particleCount, limit, b->d_tpCounters + kTPCntSpawn,
                                              b->d_binCountL, b->d_binCountA, b->d_solid, b->nx, b->ny, b->nz, b->dx, ppc, n1,
                                              cutOpen, b->d_faceOpenU, b->d_faceOpenV, b->d_faceOpenW,
                                              b->sdf ? b->d_solidPhi : nullptr);
    int spawned = 0;
    W3D_CUDA_TRY(b, cudaMemcpy(&spawned, b->d_tpCounters + kTPCntSpawn, sizeof(int), cudaMemcpyDeviceToHost));
    spawned = std::min(spawned, limit);
    b->particleCount += spawned;
    b->appendedSinceBin += spawned;
    seeded = spawned;
    return true;
}

// ---------------------------------------------------------------------------
// Level set driver (MACWater3D::buildLevelSet).
// ---------------------------------------------------------------------------
// One distance solve: the field (seeds in place), a scratch array of the
// same size for the Jacobi ping-pong, and the sweep states.
struct TPEikProblem {
    float* f;
    float* scratch;
    const uint8_t* state;
};

// kTPSweepIters passes over up to four independent problems, one launch per pass.
void runEikonalBatch(MACWater3DCudaBackend* b, const TPEikProblem* probs, int count) {
    const int n = b->cellCount;
    TPEikBatch B = {};
    B.count = count;
    B.blocksPer = (int)gridFor(n);
    float* cur[4] = {};
    float* nxt[4] = {};
    TPEikProblemDev* slots[4] = {&B.p0, &B.p1, &B.p2, &B.p3};
    for (int p = 0; p < count; ++p) { cur[p] = probs[p].f; nxt[p] = probs[p].scratch; slots[p]->state = probs[p].state; }
    for (int it = 0; it < kTPSweepIters; ++it) {
        for (int p = 0; p < count; ++p) { slots[p]->in = cur[p]; slots[p]->out = nxt[p]; }
        tpEikonalJacobiKernel<<<(unsigned int)(B.blocksPer * count), kThreads>>>(B, b->nx, b->ny, b->nz, b->dx);
        for (int p = 0; p < count; ++p) std::swap(cur[p], nxt[p]);
    }
    for (int p = 0; p < count; ++p) {
        if (cur[p] != probs[p].f) (void)cudaMemcpyAsync(probs[p].f, cur[p], (std::size_t)n * sizeof(float), cudaMemcpyDeviceToDevice);
    }
}

bool buildLevelSetDevice(MACWater3DCudaBackend* b) {
    const int n = b->cellCount;
    const float dx = b->dx;
    const float rs = std::max(0.05f, b->params.twoPhaseParticleRadius) * dx;
    const float cap = 4.0f * dx;
    const float searchMax = 1.5f * dx;
    const float insideMarker = -1.0e-3f * dx;
    float* rawL = b->d_lsA;
    float* rawA = b->d_lsB;
    float* workL = b->d_lsC;
    float* insideL = b->d_lsD;
    float* workA = b->d_lsE;
    float* insideA = b->d_lsF;

    tpNearestKernel<<<gridFor(n) * 32, kThreads>>>(b->d_particles.pos, b->d_cellOffsets, b->d_binCountL, b->d_binCountA, b->d_solid,
                                              rawL, rawA, b->nx, b->ny, b->nz, dx, rs, searchMax, insideMarker);
    W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_tpCounters + kTPCntHasL, 0, 2 * sizeof(int)));
    // 2. Signed distance per phase: the outside and the inside of both phases
    //    are four independent solves, swept as one batch.
    tpLsInitOutsideKernel<<<gridFor(n), kThreads>>>(rawL, b->d_solid, b->d_lsState, workL, n, b->d_tpCounters + kTPCntHasL);
    tpLsInitInsideKernel<<<gridFor(n), kThreads>>>(rawL, b->d_solid, b->d_lsState2, insideL, n);
    tpLsInitOutsideKernel<<<gridFor(n), kThreads>>>(rawA, b->d_solid, b->d_lsState3, workA, n, b->d_tpCounters + kTPCntHasA);
    tpLsInitInsideKernel<<<gridFor(n), kThreads>>>(rawA, b->d_solid, b->d_lsState4, insideA, n);
    {
        const TPEikProblem probs[4] = {{workL, b->d_gradPhiX, b->d_lsState}, {insideL, b->d_gradPhiY, b->d_lsState2},
                                       {workA, b->d_lsG, b->d_lsState3}, {insideA, b->d_lsH, b->d_lsState4}};
        runEikonalBatch(b, probs, 4);
    }
    tpLsFinalizePhaseKernel<<<gridFor(n), kThreads>>>(rawL, workL, insideL, b->d_solid, n, cap);
    tpLsFinalizePhaseKernel<<<gridFor(n), kThreads>>>(rawA, workA, insideA, b->d_solid, n, cap);
    tpLsMergeKernel<<<gridFor(n), kThreads>>>(rawL, rawA, b->d_solid, b->d_phi, n, b->d_tpCounters + kTPCntHasL, cap,
                                              b->params.twoPhaseLiquidInterface);
    tpLsFlipDetectKernel<<<gridFor(n), kThreads>>>(b->d_phi, b->d_solid, b->d_lsState, b->nx, b->ny, b->nz);
    tpLsFlipApplyKernel<<<gridFor(n), kThreads>>>(b->d_phi, b->d_lsState, n, dx);
    // 5. Redistancing from the face crossings: the negative and the positive
    //    side only read their own cells, so both solve as one batch.
    float* work = b->d_lsC;
    float* work2 = b->d_lsE;
    tpLsRedistInitKernel<<<gridFor(n), kThreads>>>(b->d_phi, b->d_solid, work, b->d_lsState, b->nx, b->ny, b->nz, dx);
    tpLsSideStatesKernel<<<gridFor(n), kThreads>>>(b->d_phi, work, b->d_solid, work2, b->d_lsState, b->d_lsState2, n);
    {
        const TPEikProblem probs[2] = {{work, b->d_lsD, b->d_lsState}, {work2, b->d_lsF, b->d_lsState2}};
        runEikonalBatch(b, probs, 2);
    }
    tpLsRedistFinalizeKernel<<<gridFor(n), kThreads>>>(b->d_phi, work, work2, b->d_solid, n, cap);
    for (int pass = 0; pass < 2; ++pass) {
        tpLsSolidFillComputeKernel<<<gridFor(n), kThreads>>>(b->d_phi, b->d_solid, work, b->nx, b->ny, b->nz);
        tpLsSolidFillApplyKernel<<<gridFor(n), kThreads>>>(b->d_phi, work, b->d_solid, n);
    }
    tpLsCapFarKernel<<<gridFor(n), kThreads>>>(b->d_phi, n, cap);
    if (b->sdf) {
        // 6b. SDF solids: mostly covered cut cells take their open neighbours' level set
        extendLevelSetCutKernel<<<gridFor(n), kThreads>>>(b->d_phi, work, b->d_solid, b->d_cellOpen,
                                                          b->d_faceOpenU, b->d_faceOpenV, b->d_faceOpenW, b->nx, b->ny, b->nz);
        W3D_CUDA_TRY(b, cudaMemcpyAsync(b->d_phi, work, (std::size_t)n * sizeof(float), cudaMemcpyDeviceToDevice));
        // 6c. ... and a cut cell without particles under the liquid is liquid: the
        //     single-phase rule for empty cut cells on the sign of the level set
        //     (d_liquid and d_region are scratch here; buildFaceFractionsDevice
        //     rebuilds the mask, the reseeding fills d_region itself)
        if (b->liquidExtend) {
            tpPhiSignMaskKernel<<<gridFor(n), kThreads>>>(b->d_phi, b->d_solid, b->d_liquid, n);
            launchExtendLiquidCut(b, b->d_binCountA);
            tpPhiFromLiquidRuleKernel<<<gridFor(n), kThreads>>>(b->d_phi, work, b->d_liquid, b->d_solid,
                                                                b->d_faceOpenU, b->d_faceOpenV, b->d_faceOpenW, b->nx, b->ny, b->nz, dx);
            W3D_CUDA_TRY(b, cudaMemcpyAsync(b->d_phi, work, (std::size_t)n * sizeof(float), cudaMemcpyDeviceToDevice));
        }
    }
    tpLsCurvatureKernel<<<gridFor(n), kThreads>>>(b->d_phi, b->d_solid, b->d_gradPhiX, b->d_gradPhiY, b->d_gradPhiZ, b->d_kappa,
                                                  b->nx, b->ny, b->nz, 1.0f / dx);
    W3D_CUDA_TRY(b, cudaMemcpyAsync(b->d_phiProj, b->d_phi, (std::size_t)n * sizeof(float), cudaMemcpyDeviceToDevice));
    return true;
}

void buildFaceFractionsDevice(MACWater3DCudaBackend* b) {
    tpFaceFractionsKernel<<<gridFor(faceTotal(b)), kThreads>>>(
        b->d_phiProj, b->d_solid, b->d_faceFracU, b->d_faceFracV, b->d_faceFracW,
        b->d_faceThetaU, b->d_faceThetaV, b->d_faceThetaW, b->nx, b->ny, b->nz, b->dx,
        b->params.twoPhaseLiquidFaces);
    tpLiquidMaskKernel<<<gridFor(b->cellCount), kThreads>>>(b->d_phiProj, b->d_solid, b->d_liquid, b->d_type0, b->cellCount);
}

// Bumping, the escaped list and the carved projection level set.
bool bumpAndCarveDevice(MACWater3DCudaBackend* b, int bt) {
    const int n = b->cellCount;
    const float dx = b->dx;
    const float rs = std::max(0.05f, b->params.twoPhaseParticleRadius) * dx;
    const float re = std::max(rs, b->params.twoPhaseEscapeRadius * dx);
    W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_tpCounters + kTPCntEscaped, 0, 2 * sizeof(int)));   // escaped, bumped
    if (b->particleCount > 0) {
        tpBumpKernel<<<gridFor(b->particleCount), kThreads>>>(
            b->d_particles.pos, b->particleCount, b->d_phi, b->d_kappa, b->d_gradPhiX, b->d_gradPhiY, b->d_gradPhiZ,
            b->d_solid, b->d_escaped, b->d_escapedList, b->d_tpCounters + kTPCntEscaped, b->d_tpCounters + kTPCntBumped,
            b->nx, b->ny, b->nz, dx, rs, re, b->params.twoPhaseBumping, bt, b->openTop,
            b->params.twoPhaseLiquidInterface, (b->sdf && b->bumpSolidGuard) ? b->d_solidPhi : nullptr);
    }
    W3D_CUDA_TRY(b, cudaMemcpyAsync(b->d_phiProj, b->d_phi, (std::size_t)n * sizeof(float), cudaMemcpyDeviceToDevice));
    if (b->particleCount > 0) {
        // Carved radius: Params::twoPhaseCarveRadius, or the escape radius.
        const float rc = (b->params.twoPhaseCarveRadius > 0.0f) ? b->params.twoPhaseCarveRadius * dx : re;
        const float reach = rc + 2.0f * dx;
        const int R = (int)std::ceil(reach / dx);
        // The escaped count stays on the device: threads beyond it return at once.
        tpCarveKernel<<<gridFor(b->particleCount), kThreads>>>(
            b->d_particles.pos, b->d_escapedList, b->d_tpCounters + kTPCntEscaped, b->d_solid, b->d_phiProj,
            b->nx, b->ny, b->nz, dx, rc, reach, R);
    }
    return true;
}

// ---------------------------------------------------------------------------
// Closed air pockets, host side (see the kernel section).  labelPocketsDevice
// enqueues the labelling on the carved level set and the copy to the host;
// the step goes on with the viscosity and gravity while the copy runs, and
// resolvePocketsDevice (in the projection) waits for it, follows the pockets
// (water3d_pockets::advance, on MACWater3D::airPockets) and sends back the
// region codes and sources; the per-cell codes follow on the device.
// ---------------------------------------------------------------------------
bool labelPocketsDevice(MACWater3DCudaBackend* b, MACWater3D& sim) {
    b->pocketPending = false;
    if (!b->params.twoPhasePocketVolume) {
        b->pocketPrevValid = false;
        return true;
    }
    if (!ensurePocketArrays(b)) {
        // Out of device memory: this step runs without the constraint.
        sim.resetAirPockets();
        return true;
    }
    const int n = b->cellCount;
    const int bt = borderThicknessFor(b);
    const int jOpen = b->openTop ? b->ny - 1 : b->ny - 1 - bt;
    std::swap(b->d_pocketCode, b->d_pocketCodePrev);   // the last step's codes
    const bool linkPrev = b->pocketPrevValid && !sim.airPocketsFresh && !sim.airPockets.empty();
    b->pocketLinkPrev = linkPrev;
    b->pocketPrevValid = false;   // until resolvePocketsDevice writes this step's codes
    // Air injected since the last step: the centre cells go up with this labelling.
    const int ninj = std::min((int)sim.airPocketInjections.size(), kPocketMaxInjections);
    b->pocketInjectionCount = ninj;
    b->pocketInjectionVolume.resize((std::size_t)ninj);
    int* upCells = reinterpret_cast<int*>(b->h_pocketUp + kPocketUpInjections);
    for (int q = 0; q < ninj; ++q) {
        upCells[q] = sim.airPocketInjections[(std::size_t)q].cell;
        b->pocketInjectionVolume[(std::size_t)q] = sim.airPocketInjections[(std::size_t)q].volume;
    }
    sim.airPocketInjections.clear();
    W3D_CUDA_TRY(b, cudaEventRecord(b->pocketEvents[0]));
    if (ninj > 0) {
        W3D_CUDA_TRY(b, cudaMemcpyAsync(b->d_pocketUp + kPocketUpInjections, b->h_pocketUp + kPocketUpInjections,
                                        (std::size_t)ninj * sizeof(int), cudaMemcpyHostToDevice));
    }
    TPPocketHeader* header = reinterpret_cast<TPPocketHeader*>(b->d_pocketDown);
    TPPocketRegion* regions = reinterpret_cast<TPPocketRegion*>(b->d_pocketDown + kPocketDownRegions);
    unsigned long long* keys = reinterpret_cast<unsigned long long*>(b->d_pocketDown + kPocketDownLinks);
    W3D_CUDA_TRY(b, cudaMemsetAsync(header, 0, sizeof(TPPocketHeader)));
    if (linkPrev) W3D_CUDA_TRY(b, cudaMemsetAsync(keys, 0xFF, sizeof(unsigned long long) * kPocketLinkSlots));
    const float invDx = 1.0f / std::max(1.0e-6f, b->dx);
    tpPocketInitKernel<<<gridFor(n), kThreads>>>(b->d_phiProj, b->d_solid, b->d_faceOpenU, b->d_faceOpenV, b->d_faceOpenW,
                                                 b->d_pocketLabel, b->d_pocketRootCells, b->d_pocketRootVolume,
                                                 b->d_pocketRootFlags, b->d_pocketRootClass2, b->nx, b->ny, b->nz);
    tpPocketUniteKernel<<<gridFor(n), kThreads>>>(b->d_pocketLabel, b->d_faceOpenU, b->d_faceOpenV, b->d_faceOpenW,
                                                  b->nx, b->ny, b->nz);
    tpPocketCompressKernel<<<gridFor(n), kThreads>>>(b->d_pocketLabel, n);
    tpPocketAccumulateKernel<<<gridFor(n), kThreads>>>(b->d_pocketLabel, b->d_phiProj, b->d_solid, b->d_pocketCodePrev,
                                                       linkPrev ? 1 : 0, b->d_pocketRootCells, b->d_pocketRootVolume,
                                                       b->d_pocketRootFlags, b->d_pocketRootClass2, b->nx, b->ny, b->nz, jOpen, invDx);
    tpPocketPartialKernel<<<gridFor(n), kThreads>>>(b->d_pocketLabel, b->d_phiProj, b->d_solid, b->d_pocketRootFlags,
                                                    b->d_pocketRootVolume, b->nx, b->ny, b->nz, invDx);
    tpPocketReportKernel<<<gridFor(n), kThreads>>>(b->d_pocketLabel, b->d_pocketRootCells, b->d_pocketRootVolume,
                                                   b->d_pocketRootFlags, b->d_pocketRootClass2, b->d_pocketRootIndex, header, regions,
                                                   water3d_pockets::kRecordCells, n);
    if (linkPrev) {
        tpPocketLinkKernel<<<gridFor(n), kThreads>>>(b->d_pocketLabel, b->d_pocketRootIndex, b->d_pocketCodePrev, keys, header, n);
    }
    if (ninj > 0) {
        tpPocketInjectionKernel<<<1, kPocketMaxInjections>>>(b->d_pocketLabel, b->d_pocketRootIndex,
                                                             reinterpret_cast<const int*>(b->d_pocketUp + kPocketUpInjections), ninj,
                                                             reinterpret_cast<int*>(b->d_pocketDown + kPocketDownInjections));
    }
    W3D_CUDA_TRY(b, cudaEventRecord(b->pocketEvents[1]));
    // The links are only needed when there were pockets to link to.
    const std::size_t bytes = linkPrev ? kPocketDownBytes : kPocketDownLinks;
    W3D_CUDA_TRY(b, cudaMemcpyAsync(b->h_pocketDown, b->d_pocketDown, bytes, cudaMemcpyDeviceToHost));
    if (!linkPrev && ninj > 0) {
        W3D_CUDA_TRY(b, cudaMemcpyAsync(b->h_pocketDown + kPocketDownInjections, b->d_pocketDown + kPocketDownInjections,
                                        (std::size_t)ninj * sizeof(int), cudaMemcpyDeviceToHost));
    }
    W3D_CUDA_TRY(b, cudaEventRecord(b->pocketEvents[2]));
    b->pocketPending = true;
    return true;
}

// `active`: the pocket codes are valid this step (the projection then passes
// d_pocketCode and the sources to its kernels); `heldAllAir`: all-air cells of
// the held pockets (the projection's free air is its class-2 count minus
// these).  Called after the projection's readback of its scalars, which
// drained the stream: the copy is complete and this adds no wait.
bool resolvePocketsDevice(MACWater3DCudaBackend* b, MACWater3D& sim, bool& active, long long& heldAllAir) {
    active = false;
    heldAllAir = 0;
    if (!b->pocketPending) {
        if (!b->params.twoPhasePocketVolume && (!sim.airPockets.empty() || !sim.airPocketInjections.empty())) sim.resetAirPockets();
        return true;
    }
    W3D_CUDA_TRY(b, cudaEventSynchronize(b->pocketEvents[2]));
    const auto t0 = std::chrono::high_resolution_clock::now();
    b->pocketPending = false;
    const TPPocketHeader* hdr = reinterpret_cast<const TPPocketHeader*>(b->h_pocketDown);
    const TPPocketRegion* reg = reinterpret_cast<const TPPocketRegion*>(b->h_pocketDown + kPocketDownRegions);
    const unsigned long long* keys = reinterpret_cast<const unsigned long long*>(b->h_pocketDown + kPocketDownLinks);
    const int* injRegion = reinterpret_cast<const int*>(b->h_pocketDown + kPocketDownInjections);
    const int count = std::max(0, std::min(hdr->count, kPocketMaxRegions));
    static bool warned = false;
    if ((hdr->overflow || hdr->linkOverflow) && !warned) {
        warned = true;
        std::fprintf(stderr, "[water3d CUDA] closed air pockets: more than %d regions or %d links in one step; "
                             "the rest are not followed\n", kPocketMaxRegions, kPocketLinkSlots);
    }
    std::vector<water3d_pockets::Region> regions((std::size_t)count);
    for (int r = 0; r < count; ++r) {
        regions[(std::size_t)r].volume = reg[r].volume;
        regions[(std::size_t)r].cells = reg[r].cells;
        regions[(std::size_t)r].open = (reg[r].flags & 1) != 0;
    }
    std::vector<std::pair<int, int>> links;
    if (b->pocketLinkPrev) {
        const int no = (int)sim.airPockets.size();
        for (int s = 0; s < kPocketLinkSlots; ++s) {
            const unsigned long long key = keys[s];
            if (key == kPocketEmptyKey) continue;
            const int r = (int)(key >> 32), o = (int)(key & 0xffffffffu);
            if (r >= 0 && r < count && o >= 0 && o < no) links.emplace_back(r, o);
        }
    }
    std::vector<std::pair<int, double>> injected;
    for (int q = 0; q < b->pocketInjectionCount; ++q) {
        const int r = injRegion[q];
        if (r >= 0 && r < count) injected.emplace_back(r, b->pocketInjectionVolume[(std::size_t)q]);
    }
    water3d_pockets::Settings settings;
    settings.minCells = (double)std::max(0.0f, b->params.twoPhasePocketMinCells);
    settings.tau = (double)std::max(b->params.twoPhasePocketRelaxTime, 2.0f * std::max(0.0f, b->dt));   // scaled with the box (takeParams)
    settings.dt = (double)b->dt;
    std::vector<int> pocketOf;
    std::vector<water3d_pockets::Pocket> next;
    const std::vector<water3d_pockets::Pocket> none;
    water3d_pockets::advance(b->pocketLinkPrev ? sim.airPockets : none, regions, links, injected, settings, pocketOf, next);
    sim.airPockets.swap(next);
    sim.airPocketsFresh = false;
    sim.airPocketCell.clear();   // the CPU's per-cell codes are not used on this backend
    int* codes = reinterpret_cast<int*>(b->h_pocketUp + kPocketUpCodes);
    float* src = reinterpret_cast<float*>(b->h_pocketUp + kPocketUpSources);
    for (int r = 0; r < count; ++r) {
        const int p = pocketOf[(std::size_t)r];
        codes[r] = (p >= 0) ? water3d_pockets::cellCode(sim.airPockets[(std::size_t)p], p) : -1;
        if (p >= 0 && sim.airPockets[(std::size_t)p].held) heldAllAir += reg[r].class2;
    }
    const int np = (int)sim.airPockets.size();
    for (int p = 0; p < np; ++p) src[p] = sim.airPockets[(std::size_t)p].source;
    if (count > 0) {
        W3D_CUDA_TRY(b, cudaMemcpyAsync(b->d_pocketUp + kPocketUpCodes, b->h_pocketUp + kPocketUpCodes,
                                        (std::size_t)count * sizeof(int), cudaMemcpyHostToDevice));
    }
    if (np > 0) {
        W3D_CUDA_TRY(b, cudaMemcpyAsync(b->d_pocketUp + kPocketUpSources, b->h_pocketUp + kPocketUpSources,
                                        (std::size_t)np * sizeof(float), cudaMemcpyHostToDevice));
    }
    tpPocketCodeKernel<<<gridFor(b->cellCount), kThreads>>>(b->d_pocketLabel, b->d_pocketRootIndex,
                                                            reinterpret_cast<const int*>(b->d_pocketUp + kPocketUpCodes),
                                                            b->d_pocketCode, b->cellCount);
    b->pocketPrevValid = true;
    b->pocketHostMs = std::chrono::duration<float, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
    active = true;
    return true;
}

// ---------------------------------------------------------------------------
// Both fields extrapolated (MACWater3D::extrapolateTwoPhaseFields).
// ---------------------------------------------------------------------------
void launchApplyBoundaryTo(MACWater3DCudaBackend* b, float* u, float* v, float* w) {
    applyBoundaryFusedKernel<<<gridFor(faceTotal(b)), kThreads>>>(u, v, w, b->d_faceHeld, b->uCount, b->vCount, b->wCount);
    launchEmitterFaces(b, u, v, w);   // emitter inflow faces (both fields)
}

void extrapolateTwoPhaseDevice(MACWater3DCudaBackend* b, bool afterProjection) {
    const int faces = faceTotal(b);
    const int iters = std::max(0, b->params.extrapolationIters);
    const int mode = afterProjection ? 1 : 0;
    tpAirCopyInsideLiquidKernel<<<gridFor(faces), kThreads>>>(b->d_u, b->d_v, b->d_w, b->d_uA, b->d_vA, b->d_wA, b->d_liquid, b->nx, b->ny, b->nz);
    auto extrap = [&](float*& fu, float*& fv, float*& fw, uint8_t*& vU, uint8_t*& vV, uint8_t*& vW,
                      const float* auxU, const float* auxV, const float* auxW, bool airField) {
        tpSeedValidKernel<<<gridFor(faces), kThreads>>>(fu, fv, fw, vU, vV, vW, b->d_faceHeld, auxU, auxV, auxW,
                                                        b->d_liquid, mode, airField, b->nx, b->ny, b->nz,
                                                        b->sdf ? b->d_faceOpenU : nullptr, b->sdf ? b->d_faceOpenV : nullptr,
                                                        b->sdf ? b->d_faceOpenW : nullptr);
        for (int it = 0; it < iters; ++it) {
            extrapolateFusedKernel<<<gridFor(faces), kThreads>>>(
                fu, fv, fw, b->d_uTmp, b->d_vTmp, b->d_wTmp, vU, vV, vW, b->d_validUTmp, b->d_validVTmp, b->d_validWTmp,
                b->d_faceHeld, b->nx, b->ny, b->nz);
            std::swap(fu, b->d_uTmp); std::swap(vU, b->d_validUTmp);
            std::swap(fv, b->d_vTmp); std::swap(vV, b->d_validVTmp);
            std::swap(fw, b->d_wTmp); std::swap(vW, b->d_validWTmp);
        }
    };
    extrap(b->d_u, b->d_v, b->d_w, b->d_validU, b->d_validV, b->d_validW,
           afterProjection ? b->d_faceFracU : b->d_uWeight, afterProjection ? b->d_faceFracV : b->d_vWeight,
           afterProjection ? b->d_faceFracW : b->d_wWeight, false);
    extrap(b->d_uA, b->d_vA, b->d_wA, b->d_validUA, b->d_validVA, b->d_validWA,
           afterProjection ? b->d_faceFracU : b->d_uWeightA, afterProjection ? b->d_faceFracV : b->d_vWeightA,
           afterProjection ? b->d_faceFracW : b->d_wWeightA, true);
    if (afterProjection) {
        (void)launchConstrainSolidFaces(b, b->d_u, b->d_v, b->d_w);
        (void)launchConstrainSolidFaces(b, b->d_uA, b->d_vA, b->d_wA);
    }
    launchApplyBoundaryTo(b, b->d_u, b->d_v, b->d_w);
    launchApplyBoundaryTo(b, b->d_uA, b->d_vA, b->d_wA);
}

// ---------------------------------------------------------------------------
// Double-precision MGPCG driver.
// ---------------------------------------------------------------------------
// Levels `lev` and coarser of one V-cycle (see the kernel section).
// `zeroScalars` and `sumOut` belong to level 0: the first pass zeroes the
// iteration's scalars, the last two passes accumulate the gauge sum.
bool tpVCycleFrom(MACWater3DCudaBackend* b, int lev, int coarseSweeps, int zeroScalars, double* sumOut) {
    const int levelCount = (int)b->tpLevels.size();
    TPPcgControl* ctrl = b->d_tpCtrl;
    if (b->tpCoopGrid > 0 && lev >= b->tpCoopLevel) {
        const TPLevelDevice* pack = b->d_tpLevelPack;
        void* args[] = {(void*)&pack, (void*)&lev, (void*)&levelCount, (void*)&coarseSweeps,
                        (void*)&ctrl, (void*)&zeroScalars, (void*)&sumOut};
        W3D_CUDA_TRY(b, cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(&tpVCycleLevelsKernel<true>),
                                                    dim3((unsigned int)b->tpCoopGrid), dim3(kTPCoopThreads), args, 0, nullptr));
        return true;
    }
    if (b->tpFusedFirstLevel >= 0 && lev >= b->tpFusedFirstLevel) {
        tpVCycleLevelsKernel<false><<<1, kTPFusedThreads>>>(b->d_tpLevelPack, lev, levelCount, coarseSweeps, ctrl, zeroScalars, sumOut);
        return true;
    }
    const TPLevelDevice& L = b->tpLevels[(std::size_t)lev];
    const unsigned int grid = gridFor(tpColorSlots(L));
    if (lev + 1 >= levelCount) {
        // A coarsest level too large for the fused kernel: launched sweeps.
        for (int s = 0; s < coarseSweeps; ++s) {
            if (s == 0) {
                tpColorPassKernel<kTPPassFirst><<<grid, kThreads>>>(L, L, 0, ctrl, nullptr, zeroScalars);
                tpColorPassKernel<kTPPassZeroSkipped><<<grid, kThreads>>>(L, L, 1, ctrl, nullptr, 0);
            } else {
                tpColorPassKernel<kTPPassPlain><<<grid, kThreads>>>(L, L, 0, ctrl, nullptr, 0);
                tpColorPassKernel<kTPPassPlain><<<grid, kThreads>>>(L, L, 1, ctrl, nullptr, 0);
            }
        }
        for (int s = 0; s < coarseSweeps; ++s) {
            double* so = (s + 1 == coarseSweeps) ? sumOut : nullptr;
            tpColorPassKernel<kTPPassPlain><<<grid, kThreads>>>(L, L, 1, ctrl, so, 0);
            tpColorPassKernel<kTPPassPlain><<<grid, kThreads>>>(L, L, 0, ctrl, so, 0);
        }
        return true;
    }
    const TPLevelDevice& C = b->tpLevels[(std::size_t)lev + 1];
    tpColorPassKernel<kTPPassFirst><<<grid, kThreads>>>(L, C, 0, ctrl, nullptr, zeroScalars);
    tpColorPassKernel<kTPPassZeroSkipped><<<grid, kThreads>>>(L, C, 1, ctrl, nullptr, 0);
    tpColorPassKernel<kTPPassPlain><<<grid, kThreads>>>(L, C, 0, ctrl, nullptr, 0);
    tpColorPassKernel<kTPPassPlain><<<grid, kThreads>>>(L, C, 1, ctrl, nullptr, 0);
    tpRestrictKernel<<<gridFor(8 * tpCells(C)), kThreads>>>(L, C, ctrl);
    if (!tpVCycleFrom(b, lev + 1, coarseSweeps, 0, nullptr)) return false;
    tpColorPassKernel<kTPPassProlongNbr><<<grid, kThreads>>>(L, C, 1, ctrl, nullptr, 0);
    tpColorPassKernel<kTPPassProlongSelf><<<grid, kThreads>>>(L, C, 0, ctrl, nullptr, 0);
    tpColorPassKernel<kTPPassPlain><<<grid, kThreads>>>(L, C, 1, ctrl, sumOut, 0);
    tpColorPassKernel<kTPPassPlain><<<grid, kThreads>>>(L, C, 0, ctrl, sumOut, 0);
    return true;
}

// Snapshot of the control block into pinned slot `slot` (read after its event).
bool tpSnapshot(MACWater3DCudaBackend* b, int slot) {
    W3D_CUDA_TRY(b, cudaMemcpyAsync(&b->h_tpCtrl[slot], b->d_tpCtrl, sizeof(TPPcgControl), cudaMemcpyDeviceToHost));
    W3D_CUDA_TRY(b, cudaEventRecord(b->tpCtrlEvents[slot]));
    return true;
}

// The whole solve is enqueued without a device sync: iterations go out two
// ahead of the device, the stopping rule runs on the device and the host
// reads the iteration count after the step's own sync (h_tpCtrl[2]).
bool solveTwoPhaseMGPCGDevice(MACWater3DCudaBackend* b, int activeCount) {
    const int n = b->cellCount;
    if (b->tpLevels.empty()) return false;
    TPLevelDevice& L0 = b->tpLevels[0];
    L0.invDx2 = 1.0 / ((double)b->dx * (double)b->dx);
    for (std::size_t lev = 1; lev < b->tpLevels.size(); ++lev) b->tpLevels[lev].invDx2 = 0.25 * b->tpLevels[lev - 1].invDx2;
    for (TPLevelDevice& L : b->tpLevels) L.dx2 = 1.0 / L.invDx2;
    W3D_CUDA_TRY(b, cudaMemcpyAsync(b->d_tpLevelPack, b->tpLevels.data(), b->tpLevels.size() * sizeof(TPLevelDevice), cudaMemcpyHostToDevice));

    // Hierarchy of the current weights.
    {
        const int maxCount = std::max({n, b->uCount, b->vCount, b->wCount});
        tpLevel0InitKernel<<<gridFor(maxCount), kThreads>>>(L0, b->d_solid, b->d_faceWeightU, b->d_faceWeightV, b->d_faceWeightW,
                                                             n, b->uCount, b->vCount, b->wCount);
        for (std::size_t lev = 1; lev < b->tpLevels.size(); ++lev) {
            const TPLevelDevice& F = b->tpLevels[lev - 1];
            const TPLevelDevice& C = b->tpLevels[lev];
            tpCoarsenCellsKernel<<<gridFor(C.nx * C.ny * C.nz), kThreads>>>(F, C);
            tpCoarsenFacesKernel<<<gridFor((C.nx + 1) * C.ny * C.nz), kThreads>>>(F, C, 0);
            tpCoarsenFacesKernel<<<gridFor(C.nx * (C.ny + 1) * C.nz), kThreads>>>(F, C, 1);
            tpCoarsenFacesKernel<<<gridFor(C.nx * C.ny * (C.nz + 1)), kThreads>>>(F, C, 2);
        }
        for (const TPLevelDevice& L : b->tpLevels) tpDiagKernel<<<gridFor(L.nx * L.ny * L.nz), kThreads>>>(L);
    }
    TPPcgControl* ctrl = b->d_tpCtrl;
    W3D_CUDA_TRY(b, cudaMemsetAsync(ctrl, 0, sizeof(TPPcgControl)));
    if (activeCount <= 0) {
        W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_pressure, 0, (std::size_t)n * sizeof(float)));
        return tpSnapshot(b, 2);
    }

    const int sealed = b->openTop ? 0 : 1;
    const uint8_t* active = L0.active;
    const float dtSafe = std::max(1.0e-8f, b->dt);
    const float tolRhs = std::max(0.0f, b->params.pressureTol) / dtSafe;   // scaled with the box (takeParams)
    const float relTol = 1.0e-6f;
    const int maxIters = std::max(1, b->params.twoPhasePCGIters);
    const int coarseSweeps = std::max(4, b->params.pressureMGCoarseIters / 2);
    double* zSum = devField<double>(ctrl, offsetof(TPPcgControl, zSum));

    tpInitXKernel<<<tpCgGrid(n), kThreads>>>(b->d_pressure, b->d_rhs, active, b->d_tpX, n, ctrl, sealed);
    tpInitResidualKernel<<<tpCgGrid(n), kThreads>>>(L0, b->d_rhs, b->d_tpX, b->d_tpR, n, activeCount, sealed, ctrl, tolRhs);
    if (!tpSnapshot(b, 2)) return false;
    for (int it = 0; it < maxIters; ++it) {
        if (it >= 1) {
            const int slot = (it == 1) ? 2 : (it & 1);
            W3D_CUDA_TRY(b, cudaEventSynchronize(b->tpCtrlEvents[slot]));
            if (b->h_tpCtrl[slot].done) break;
        }
        // z = V-cycle(r): level 0 reads b = r and writes x = z; the gauge sum of z rides along.
        if (!tpVCycleFrom(b, 0, coarseSweeps, 1, zSum)) return false;
        tpDotRZKernel<<<tpCgGrid(n), kThreads>>>(b->d_tpR, b->d_tpZ, active, n, activeCount, sealed, ctrl);
        tpDirectionKernel<<<tpCgGrid(n), kThreads>>>(b->d_tpD, b->d_tpZ, active, n, activeCount, sealed, ctrl);
        tpApplyDotKernel<<<tpCgGrid(n), kThreads>>>(L0, b->d_tpD, b->d_tpQ, n, ctrl);
        tpUpdateKernel<<<tpCgGrid(n), kThreads>>>(b->d_tpX, b->d_tpR, b->d_tpD, b->d_tpQ, active, n, ctrl, tolRhs, relTol);
        if (!tpSnapshot(b, it & 1)) return false;
    }
    if (sealed) tpSumXKernel<<<tpCgGrid(n), kThreads>>>(b->d_tpX, active, n, ctrl);
    tpWriteBackKernel<<<tpCgGrid(n), kThreads>>>(b->d_tpX, active, b->d_pressure, n, activeCount, sealed, ctrl);
    return tpSnapshot(b, 2);
}

// ---------------------------------------------------------------------------
// Combined projection driver (MACWater3D::projectTwoPhase).
// ---------------------------------------------------------------------------
bool projectTwoPhaseDevice(MACWater3DCudaBackend* b, MACWater3D& sim) {
    const int n = b->cellCount;
    const float dxSafe = std::max(1.0e-6f, b->dx);
    const float dtSafe = std::max(1.0e-8f, b->dt);
    const float invDx = 1.0f / dxSafe;
    const float invDt = 1.0f / dtSafe;
    const bool openTop = b->openTop;
    const float rhoL = std::max(1.0e-6f, b->params.liquidDensity);
    const float rhoA = std::max(1.0e-6f, b->params.airDensity);
    const float sigma = std::max(0.0f, b->params.surfaceTension) / rhoL;
    DeviceStats* st = b->d_stats;
    const int blocks = (int)std::min<long long>(1024, (long long)gridFor(n));

    TPFields F;
    F.u = b->d_u; F.v = b->d_v; F.w = b->d_w;
    F.uA = b->d_uA; F.vA = b->d_vA; F.wA = b->d_wA;
    F.fracU = b->d_faceFracU; F.fracV = b->d_faceFracV; F.fracW = b->d_faceFracW;
    F.fu = b->d_faceOpenU; F.fv = b->d_faceOpenV; F.fw = b->d_faceOpenW;

    tpMaxDivergenceKernel<<<gridFor(n), kThreads>>>(F, b->d_solid, nullptr, nullptr, b->nx, b->ny, b->nz, invDx, openTop,
                                                    0.0f, 0.0f, devField<float>(st, offsetof(DeviceStats, preDiv)), nullptr, nullptr);

    // Density projection of the liquid: counts at the current (bumped)
    // positions, liquid cells only (water3d_common.h).  The count goes to a
    // scratch array (the thinning windows are written later in the step): the
    // bins' own counts stay valid for the transfer.
    const bool densityOn = b->params.densityProjection && b->params.particlesPerCell > 0;
    if (densityOn) {
        int* liquidNow = b->d_binKillL;
        W3D_CUDA_TRY(b, cudaMemsetAsync(liquidNow, 0, (std::size_t)n * sizeof(int)));
        if (b->particleCount > 0) {
            tpCountLiquidKernel<<<gridFor(b->particleCount), kThreads>>>(b->d_particles.pos, b->particleCount, liquidNow, b->nx, b->ny, b->nz, b->dx);
        }
        const float invPpc = 1.0f / (float)std::max(1, b->params.particlesPerCell);
        densityFromCountsKernel<<<gridFor(n), kThreads>>>(liquidNow, b->d_liquid, b->d_solid, b->d_densA, b->nx, b->ny, b->nz, invPpc,
                                                          b->sdf ? b->d_cellOpen : nullptr);
        blurDensityAxisKernel<<<gridFor(n), kThreads>>>(b->d_densA, b->d_densB, b->d_solid, b->nx, b->ny, b->nz, 0);
        blurDensityAxisKernel<<<gridFor(n), kThreads>>>(b->d_densB, b->d_densA, b->d_solid, b->nx, b->ny, b->nz, 1);
        blurDensityAxisKernel<<<gridFor(n), kThreads>>>(b->d_densA, b->d_densB, b->d_solid, b->nx, b->ny, b->nz, 2);
        const float tau = std::max(b->params.densityRelaxTime, 4.0f * dtSafe);   // scaled with the box (takeParams)
        double* meanSum = devField<double>(st, offsetof(DeviceStats, densMeanSum));
        int* meanCount = devField<int>(st, offsetof(DeviceStats, densMeanCount));
        launchOpenDensityBlur(b);
        densityMeanKernel<<<blocks, kThreads>>>(b->d_densB, b->d_type0, b->nx, b->ny, b->nz, openTop, meanSum, meanCount,
                                                b->sdf ? b->d_openDens : nullptr);
        // The kernel also adds the target to a rhs; the two-phase rhs is built
        // below from d_densityTarget, so a scratch array takes that write.
        densityTargetKernel<<<gridFor(n), kThreads>>>(
            b->d_densB, b->d_type0, b->d_cgQ, b->d_densityTarget, b->nx, b->ny, b->nz,
            1.0f / tau, invDt, std::max(0.0f, b->params.densityDeadBand), std::max(0.0f, b->params.densityMaxError),
            meanSum, meanCount, openTop, devField<float>(st, offsetof(DeviceStats, maxDensityErr)),
            b->sdf ? b->d_cellOpen : nullptr, b->sdf ? b->d_openDens : nullptr,
            -1.0f, nullptr);   // the outlet is single phase only (Params::outletPlusX): the global term always
    } else {
        W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_densityTarget, 0, (std::size_t)n * sizeof(float)));
    }
    // Emitter inflow (MACWater3D::emitterBoundary): the volume the opening's
    // faces bring into the cells in front of them, liquid or air.
    const bool emitterSources = b->emSrcCount > 0;
    if (emitterSources) {
        emitterSourceKernel<<<gridFor(b->emSrcCount), kThreads>>>(b->d_emSrc, b->d_emSrcVal, b->emSrcCount, b->d_solid,
                                                                 nullptr, b->d_densityTarget, nullptr, invDt);
    }

    // Cell classes, level-set volume and the liquid target sum; one readback.
    W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_tpScalars, 0, sizeof(TPScalars)));
    tpCellClassKernel<<<gridFor(n), kThreads>>>(b->d_liquid, b->d_solid, b->d_phiProj, b->d_densityTarget, b->d_cellClass,
                                                b->nx, b->ny, b->nz, b->dx, b->d_tpScalars, emitterSources);
    TPScalars hs;
    W3D_CUDA_TRY(b, cudaMemcpy(&hs, b->d_tpScalars, sizeof(TPScalars), cudaMemcpyDeviceToHost));

    // Closed air pockets (Params::twoPhasePocketVolume): the labelling enqueued
    // after the carving is followed on the host here (its copy is long done);
    // the codes and sources go to the device for the kernels below.  The free
    // air (nAir, as on the CPU) is the all-air cells outside held pockets.
    bool pocketsActive = false;
    long long heldAllAir = 0;
    if (!resolvePocketsDevice(b, sim, pocketsActive, heldAllAir)) return false;
    const int* pocketCode = pocketsActive ? b->d_pocketCode : nullptr;
    const float* pocketSrc = pocketsActive ? reinterpret_cast<const float*>(b->d_pocketUp + kPocketUpSources) : nullptr;
    hs.nAir = (int)std::max(0LL, (long long)hs.nAir - heldAllAir);

    // Volume controller (paper 3.5), same reference rule as the CPU.
    const float dx3 = b->dx * b->dx * b->dx;
    const int ppc = std::max(1, b->params.particlesPerCell);
    b->tpLiquidVolumeLast = (float)(hs.liquidVolume * (double)dx3);   // liquidVolumeFromPhi: cell fractions times dx^3
    b->tpLiquidMomentYLast = hs.liquidMomentY * (double)b->dx * (double)dx3;
    if (sim.desiredMass >= 0.0f && b->tpVolumeReferenceMass < 0.0f) {
        b->tpVolumeReference = b->tpLiquidVolumeLast;
        b->tpVolumeReferenceMass = sim.desiredMass;
    }
    b->tpLiquidVolumeTargetLast = (b->tpVolumeReferenceMass >= 0.0f)
        ? b->tpVolumeReference + ((sim.desiredMass - b->tpVolumeReferenceMass) / (float)ppc) * dx3
        : b->tpLiquidVolumeLast;
    float liquidSrc = 0.0f, airSrc = 0.0f;
    if (b->params.twoPhaseVolumeControl && hs.nLiq > 0 && b->tpVolumeReferenceMass >= 0.0f) {
        // Gain and clamp per the reference time (Params::twoPhaseVolumeRefDt, scaled with
        // the box in takeParams), as the CPU.
        const float invDtRef = 1.0f / std::max(1.0f / invDt, b->params.twoPhaseVolumeRefDt);
        const float dV = (std::max(0.0f, b->params.twoPhaseVolumeGain) * invDtRef) * (b->tpLiquidVolumeTargetLast - b->tpLiquidVolumeLast);
        float src = dV / ((float)hs.nLiq * dx3);
        const float srcMax = 0.1f * invDtRef;
        src = clampf3D(src, -srcMax, srcMax);
        liquidSrc = src;
        if (hs.nAir > 0) airSrc = -src * (float)hs.nLiq / (float)hs.nAir;
    }
    if (!openTop && hs.nAir > 0) airSrc -= (float)(hs.liquidTargetSum / (double)hs.nAir);
    // A sealed box balances the held pockets' sources in the free air
    // (water3d_pockets::balanceSealedBox); with no free air they are made
    // zero-sum and go up again (the readback above drained the stream, so the
    // pinned buffer is free).
    if (pocketsActive && !openTop) {
        airSrc += water3d_pockets::balanceSealedBox(sim.airPockets, (long long)hs.nAir);
        const int np = (int)sim.airPockets.size();
        if (hs.nAir == 0 && np > 0) {
            float* src = reinterpret_cast<float*>(b->h_pocketUp + kPocketUpSources);
            for (int p = 0; p < np; ++p) src[p] = sim.airPockets[(std::size_t)p].source;
            W3D_CUDA_TRY(b, cudaMemcpyAsync(b->d_pocketUp + kPocketUpSources, b->h_pocketUp + kPocketUpSources,
                                            (std::size_t)np * sizeof(float), cudaMemcpyHostToDevice));
        }
    }

    const bool perPhase = b->params.twoPhasePhaseCoefficients;
    tpFaceWeightsKernel<<<gridFor(faceTotal(b)), kThreads>>>(
        b->d_solid, b->d_faceThetaU, b->d_faceThetaV, b->d_faceThetaW, b->d_faceFracU, b->d_faceFracV, b->d_faceFracW,
        b->d_faceOpenU, b->d_faceOpenV, b->d_faceOpenW,
        b->d_faceWeightU, b->d_faceWeightV, b->d_faceWeightW, b->nx, b->ny, b->nz, openTop, rhoL, rhoA, perPhase);
    tpRhsKernel<<<gridFor(n), kThreads>>>(
        F, b->d_solid, b->d_liquid, b->d_cellClass, b->d_densityTarget,
        b->d_faceThetaU, b->d_faceThetaV, b->d_faceThetaW, b->d_faceWeightU, b->d_faceWeightV, b->d_faceWeightW,
        b->d_phiProj, b->d_kappa, b->d_rhs, b->d_pressure, b->nx, b->ny, b->nz, invDx, invDt, openTop,
        liquidSrc, airSrc, sigma, pocketCode, pocketSrc);

    if (!solveTwoPhaseMGPCGDevice(b, hs.activeCount)) return false;

    const float scale = dtSafe / dxSafe;
    tpApplyPressureKernel<<<gridFor(faceTotal(b)), kThreads>>>(
        b->d_u, b->d_v, b->d_w, b->d_uA, b->d_vA, b->d_wA, b->d_pressure,
        b->d_faceWeightU, b->d_faceWeightV, b->d_faceWeightW, b->d_faceOpenU, b->d_faceOpenV, b->d_faceOpenW,
        b->d_faceFracU, b->d_faceFracV, b->d_faceFracW, b->d_faceThetaU, b->d_faceThetaV, b->d_faceThetaW,
        b->d_phiProj, b->d_kappa, b->nx, b->ny, b->nz, scale, sigma, openTop, rhoL, rhoA, perPhase);
    launchApplyBoundaryTo(b, b->d_u, b->d_v, b->d_w);
    launchApplyBoundaryTo(b, b->d_uA, b->d_vA, b->d_wA);

    tpMaxDivergenceKernel<<<gridFor(n), kThreads>>>(F, b->d_solid, b->d_cellClass, b->d_densityTarget, b->nx, b->ny, b->nz, invDx, openTop,
                                                    liquidSrc, airSrc, devField<float>(st, offsetof(DeviceStats, postDiv)),
                                                    pocketCode, pocketSrc);
    // Iterations, residual and the stage time are read after the step's sync
    // (runCudaStepTwoPhase): the solve no longer waits on the device.
    return true;
}

}  // namespace
namespace {

// ---------------------------------------------------------------------------
// Reseeding driver: liquid interior cells on the usual schedule (liquid-only
// counts, mass policy on the liquid count), air every step.  Runs between the
// transfer (which ranked every particle in its new cell) and the sort: the
// thinning is decided per cell and applied by the sort (the windows below),
// the new particles are appended with their sort keys.  Updates the per-phase
// live totals.  The dissipation of the liquid happens in the transfer.
// ---------------------------------------------------------------------------
struct TPSortWindows {
    const int* killL = nullptr;   // nullptr: no liquid thinned this step
    int highBandL = 0;
    const int* killA = nullptr;
    int highBandA = 0;
};

bool reseedTwoPhaseDevice(MACWater3DCudaBackend* b, MACWater3D& sim, int& liquidTotal, int& airTotal, TPSortWindows& win) {
    const int n = b->cellCount;
    const int ppc = std::max(1, b->params.particlesPerCell);
    const int lowBand = water3d_internal::reseedLowBand(ppc);
    const int hardCap = (b->params.maxParticles > 0) ? b->params.maxParticles : (INT_MAX / 4);
    const float rs = std::max(0.05f, b->params.twoPhaseParticleRadius) * b->dx;
    win = TPSortWindows{};
    sim.reseededLastStep = 0;
    sim.thinnedLastStep = 0;
    b->tpAirSeeded = 0;
    b->tpLiquidFromPhi = 0;

    // Liquid that left through the open top or dissipated reduces the injected mass.
    int c36[4] = {0, 0, 0, 0};   // counters 3..6: dissipated, -, -, left
    W3D_CUDA_TRY(b, cudaMemcpy(c36, b->d_counters + 3, 4 * sizeof(int), cudaMemcpyDeviceToHost));
    const int dissipated = c36[0];
    const int left = c36[3];
    if (left > 0) {
        sim.particlesLeftDomain += left;
        if (sim.desiredMass >= 0.0f) sim.desiredMass = std::max(0.0f, sim.desiredMass - (float)left);
    }
    if (dissipated > 0 && sim.desiredMass >= 0.0f) sim.desiredMass = std::max(0.0f, sim.desiredMass - (float)dissipated);

    const bool reseedThisStep = b->params.reseedInterval <= 1 ||
                                (sim.stepCounter % std::max(1, b->params.reseedInterval)) == 0;
    if (b->params.particlesPerCell > 0 && b->particleCount > 0 && reseedThisStep) {
        tpLiquidRegionKernel<<<gridFor(n), kThreads>>>(b->d_binCountL, b->d_solid, b->d_region, b->nx, b->ny, b->nz,
                                                      b->sdf ? b->d_cellOpen : nullptr);
        // Transfers between face-adjacent interior liquid cells (water3d_common.h,
        // reseedGiveMask): the liquid count is unchanged.
        W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_tpCounters + kTPCntDeficit, 0, sizeof(int)));
        reseedPlanKernel<<<gridFor(n), kThreads>>>(b->d_binCountL, b->d_region, b->d_reseedPlan, b->nx, b->ny, b->nz,
                                                  lowBand, ppc, b->d_tpCounters + kTPCntDeficit);
        int moves = 0;
        W3D_CUDA_TRY(b, cudaMemcpy(&moves, b->d_tpCounters + kTPCntDeficit, sizeof(int), cudaMemcpyDeviceToHost));
        if (moves > 0 && ensureParticleCapacity(b, b->particleCount + moves)) {
            if (!ensureTwoPhaseArrays(b)) return false;
            // the receivers first (they read the counts before the donors' are reduced; a cell is never both)
            W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_tpCounters + kTPCntSpawn, 0, sizeof(int)));
            spawnReseedKernel<<<gridFor(n), kThreads>>>(
                b->d_particles, b->particleCount, moves, b->d_tpCounters + kTPCntSpawn,
                b->d_region, b->d_solid, b->d_binCountL, b->d_u, b->d_v, b->d_w,
                nullptr, nullptr, nullptr, b->d_relaxMask,
                b->nx, b->ny, b->nz, b->dx, ppc, lowBand, sim.stepCounter, b->d_particleCell, b->d_particleRank, b->d_reseedPlan,
                nullptr, -1, nullptr,   // two-phase: no ink transfer (out of scope, plan step 9)
                nullptr, nullptr, nullptr, false);   // no Params::reseedAffine
            tpThinPlanKernel<<<gridFor(n), kThreads>>>(b->d_binCountL, b->d_reseedPlan, n, b->d_binKillL);
            win.killL = b->d_binKillL;
            win.highBandL = 0;
            b->particleCount += moves;
            b->appendedSinceBin += moves;
            sim.thinnedLastStep += moves;
            sim.reseededLastStep += moves;
            b->relaxPending = true;
        }
    }

    // Air: thinning above twice the target, refill of cells without liquid.
    if (b->params.particlesPerCell > 0 && b->particleCount > 0) {
        W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_tpCounters + kTPCntAirThinned, 0, sizeof(int)));
        tpThinAirCellsKernel<<<gridFor(n), kThreads>>>(b->d_binCountA, b->d_solid, n, 2 * ppc, b->d_binKillA,
                                                       b->d_tpCounters + kTPCntAirThinned);
        win.killA = b->d_binKillA;
        win.highBandA = 2 * ppc;
        W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_tpCounters + kTPCntAirDemand, 0, sizeof(int)));
        tpAirDemandKernel<<<gridFor(n), kThreads>>>(b->d_binCountL, b->d_binCountA, b->d_solid, n, lowBand, ppc,
                                                    b->d_tpCounters + kTPCntAirDemand);
        int airThinned = 0, demand = 0;
        W3D_CUDA_TRY(b, cudaMemcpy(&airThinned, b->d_tpCounters + kTPCntAirThinned, sizeof(int), cudaMemcpyDeviceToHost));
        W3D_CUDA_TRY(b, cudaMemcpy(&demand, b->d_tpCounters + kTPCntAirDemand, sizeof(int), cudaMemcpyDeviceToHost));
        sim.thinnedLastStep += airThinned;
        airTotal -= airThinned;
        if (demand > 0) {
            int limit = std::min(demand, std::max(0, hardCap - (liquidTotal + airTotal)));
            if (limit > 0 && !ensureParticleCapacity(b, b->particleCount + limit)) limit = std::max(0, b->particleCapacity - b->particleCount);
            if (limit > 0) {
                if (!ensureTwoPhaseArrays(b)) return false;
                W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_tpCounters + kTPCntSpawn, 0, 3 * sizeof(int)));   // spawn, liquid-from-phi, air
                tpAirRefillKernel<<<gridFor(n), kThreads>>>(
                    b->d_particles, b->particleCount, limit, b->d_tpCounters + kTPCntSpawn,
                    b->d_solid, b->d_binCountL, b->d_binCountA, b->d_phi,
                    b->d_u, b->d_v, b->d_w, b->d_uA, b->d_vA, b->d_wA,
                    nullptr, nullptr, nullptr, b->d_relaxMask,
                    b->nx, b->ny, b->nz, b->dx, ppc, lowBand, rs, sim.stepCounter,
                    b->d_tpCounters + kTPCntAirSpawned, b->d_tpCounters + kTPCntLiquidFromPhi,
                    b->d_particleCell, b->d_particleRank, b->params.twoPhaseRefillLiquid,
                    std::max(0.0f, b->params.twoPhaseRefillClearance) * b->dx,
                    b->sdf ? b->d_cellOpen : nullptr, b->d_faceOpenU, b->d_faceOpenV, b->d_faceOpenW,
                    b->sdf ? b->d_solidPhi : nullptr);
                int c[3] = {0, 0, 0};
                W3D_CUDA_TRY(b, cudaMemcpy(c, b->d_tpCounters + kTPCntSpawn, 3 * sizeof(int), cudaMemcpyDeviceToHost));
                const int spawned = std::min(c[0], limit);
                b->particleCount += spawned;
                b->appendedSinceBin += spawned;
                sim.reseededLastStep += spawned;
                b->tpLiquidFromPhi = c[1];
                b->tpAirSeeded = c[2];
                liquidTotal += c[1];
                airTotal += c[2];
                if (spawned > 0) b->relaxPending = true;
            }
        }
    }
    return true;
}

// Implicit viscosity on the liquid field (same solve as the single-phase step).
bool applyViscosityDevice(MACWater3DCudaBackend* b) {
    if (!(b->params.viscosity > 0.0f && b->params.diffuseIters > 0)) return true;
    const float alpha = (b->params.viscosity * b->dt) / (b->dx * b->dx);
    const int sweeps = MACWater3D::viscositySweepCount(b->params, alpha);   // Params::viscosityConverge
    if (alpha <= 1.0e-7f) return true;
    const int maxFaces = std::max({b->uCount, b->vCount, b->wCount});
    viscosityActiveKernel<<<gridFor(maxFaces), kThreads>>>(b->d_liquid, b->d_solid, b->d_viscU, b->d_viscV, b->d_viscW, b->nx, b->ny, b->nz);
    W3D_CUDA_TRY(b, cudaMemcpyAsync(b->d_uDelta, b->d_u, (std::size_t)b->uCount * sizeof(float), cudaMemcpyDeviceToDevice));
    W3D_CUDA_TRY(b, cudaMemcpyAsync(b->d_vDelta, b->d_v, (std::size_t)b->vCount * sizeof(float), cudaMemcpyDeviceToDevice));
    W3D_CUDA_TRY(b, cudaMemcpyAsync(b->d_wDelta, b->d_w, (std::size_t)b->wCount * sizeof(float), cudaMemcpyDeviceToDevice));
    launchEmitterViscosityRhs(b, alpha);
    const float omega = clampf3D(b->params.diffuseOmega, 0.1f, 1.0f);
    for (int it = 0; it < sweeps; ++it) {
        diffuseJacobiKernel<<<gridFor(b->uCount), kThreads>>>(b->d_u, b->d_uDelta, b->d_uTmp, b->d_solid, b->d_viscU, b->nx, b->ny, b->nz, alpha, omega, 0, b->openTop, b->params.viscosityWallOnFace, b->sdf ? b->d_faceOpenU : nullptr, b->params.viscositySlipWalls, ViscWallDev{});
        diffuseJacobiKernel<<<gridFor(b->vCount), kThreads>>>(b->d_v, b->d_vDelta, b->d_vTmp, b->d_solid, b->d_viscV, b->nx, b->ny, b->nz, alpha, omega, 1, b->openTop, b->params.viscosityWallOnFace, b->sdf ? b->d_faceOpenV : nullptr, b->params.viscositySlipWalls, ViscWallDev{});
        diffuseJacobiKernel<<<gridFor(b->wCount), kThreads>>>(b->d_w, b->d_wDelta, b->d_wTmp, b->d_solid, b->d_viscW, b->nx, b->ny, b->nz, alpha, omega, 2, b->openTop, b->params.viscosityWallOnFace, b->sdf ? b->d_faceOpenW : nullptr, b->params.viscositySlipWalls, ViscWallDev{});
        std::swap(b->d_u, b->d_uTmp);
        std::swap(b->d_v, b->d_vTmp);
        std::swap(b->d_w, b->d_wTmp);
    }
    launchApplyBoundaryTo(b, b->d_u, b->d_v, b->d_w);
    return true;
}

// ---------------------------------------------------------------------------
// Host <-> device transfers of the two-phase state and the toggles.
// ---------------------------------------------------------------------------
bool uploadTwoPhaseHostFields(MACWater3DCudaBackend* b, const MACWater3D& sim) {
    if (!sim.params.twoPhase) return true;
    if (!ensureTwoPhaseArrays(b)) return false;
    if ((int)sim.uA.size() == b->uCount && (int)sim.vA.size() == b->vCount && (int)sim.wA.size() == b->wCount) {
        W3D_CUDA_TRY(b, cudaMemcpy(b->d_uA, sim.uA.data(), (std::size_t)b->uCount * sizeof(float), cudaMemcpyHostToDevice));
        W3D_CUDA_TRY(b, cudaMemcpy(b->d_vA, sim.vA.data(), (std::size_t)b->vCount * sizeof(float), cudaMemcpyHostToDevice));
        W3D_CUDA_TRY(b, cudaMemcpy(b->d_wA, sim.wA.data(), (std::size_t)b->wCount * sizeof(float), cudaMemcpyHostToDevice));
    }
    b->tpVolumeReferenceMass = -1.0f;
    return true;
}

bool downloadTwoPhaseHostFields(MACWater3DCudaBackend* b, MACWater3D& sim) {
    if (!b->twoPhaseAllocated || !b->params.twoPhase) return true;
    const std::size_t n = (std::size_t)b->cellCount;
    if (sim.uA.size() != (std::size_t)b->uCount) sim.uA.resize((std::size_t)b->uCount);
    if (sim.vA.size() != (std::size_t)b->vCount) sim.vA.resize((std::size_t)b->vCount);
    if (sim.wA.size() != (std::size_t)b->wCount) sim.wA.resize((std::size_t)b->wCount);
    if (sim.phi.size() != n) sim.phi.resize(n);
    if (sim.phiProj.size() != n) sim.phiProj.resize(n);
    if (sim.kappa.size() != n) sim.kappa.resize(n);
    W3D_CUDA_TRY(b, cudaMemcpy(sim.uA.data(), b->d_uA, (std::size_t)b->uCount * sizeof(float), cudaMemcpyDeviceToHost));
    W3D_CUDA_TRY(b, cudaMemcpy(sim.vA.data(), b->d_vA, (std::size_t)b->vCount * sizeof(float), cudaMemcpyDeviceToHost));
    W3D_CUDA_TRY(b, cudaMemcpy(sim.wA.data(), b->d_wA, (std::size_t)b->wCount * sizeof(float), cudaMemcpyDeviceToHost));
    W3D_CUDA_TRY(b, cudaMemcpy(sim.phi.data(), b->d_phi, n * sizeof(float), cudaMemcpyDeviceToHost));
    W3D_CUDA_TRY(b, cudaMemcpy(sim.phiProj.data(), b->d_phiProj, n * sizeof(float), cudaMemcpyDeviceToHost));
    W3D_CUDA_TRY(b, cudaMemcpy(sim.kappa.data(), b->d_kappa, n * sizeof(float), cudaMemcpyDeviceToHost));
    return true;
}

// Two-phase toggled on (MACWater3D::seedAirPhase at setParams): every cell
// without liquid or air gets air particles at rest; the bins (and so the
// per-phase counts) must be current.
bool seedAirAtToggleDevice(MACWater3DCudaBackend* b, int& seeded) {
    seeded = 0;
    if (!ensureTwoPhaseArrays(b)) return false;
    if (!seedAirOnDevice(b, seeded)) return false;
    if (seeded > 0) {
        if (!binParticles(b)) return false;
        b->deadPending = 0;
    }
    return true;
}

// Two-phase toggled off: the air particles are dropped (the caller rebins).
bool removeAirOnDevice(MACWater3DCudaBackend* b) {
    if (!b->twoPhaseAllocated || b->particleCount <= 0) return true;
    if (!resetCounter(b, 1)) return false;
    tpKillAirKernel<<<gridFor(b->particleCount), kThreads>>>(b->d_particles, b->particleCount, b->d_counters + 1);
    int dead = 0;
    if (!readCounter(b, 1, dead)) return false;
    b->deadPending += dead;
    return true;
}

// Air particles in every cell that holds liquid at the current positions are
// dropped (MACWater3D::removeAirInLiquidCells, called after the brush and the
// direct injection, whether or not they added particles); the liquid recount
// uses d_binKillL as scratch.
bool removeAirInLiquidCellsDevice(MACWater3DCudaBackend* b) {
    if (!b->params.twoPhase || b->particleCount <= 0) return true;
    if (!ensureTwoPhaseArrays(b)) return false;
    int* liquidCounts = b->d_binKillL;
    W3D_CUDA_TRY(b, cudaMemsetAsync(liquidCounts, 0, (std::size_t)b->cellCount * sizeof(int)));
    tpCountLiquidKernel<<<gridFor(b->particleCount), kThreads>>>(b->d_particles.pos, b->particleCount, liquidCounts,
                                                                  b->nx, b->ny, b->nz, b->dx);
    if (!resetCounter(b, 1)) return false;
    tpKillAirInLiquidCellsKernel<<<gridFor(b->particleCount), kThreads>>>(b->d_particles, b->particleCount, liquidCounts,
                                                                          b->d_counters + 1, b->nx, b->ny, b->nz, b->dx,
                                                                          b->sdf ? b->d_cellOpen : nullptr, b->d_faceOpenU, b->d_faceOpenV, b->d_faceOpenW);
    int dead = 0;
    if (!readCounter(b, 1, dead)) return false;
    b->deadPending += dead;
    return true;
}

// ---------------------------------------------------------------------------
// One two-phase step (MACWater3D::stepCpuTwoPhase on the device).
// ---------------------------------------------------------------------------
bool runCudaStepTwoPhase(MACWater3DCudaBackend* b, MACWater3D& sim) {
    const int n = b->cellCount;
    const int bt = borderThicknessFor(b);
    const int faces = faceTotal(b);
    DeviceStats* st = b->d_stats;
    if (!ensureTwoPhaseArrays(b)) return false;

    W3D_CUDA_TRY(b, cudaEventRecord(b->events[0]));
    launchRebuildSolids(b);
    launchBuildFaceHeld(b);
    W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_counters, 0, kNumCounters * sizeof(int)));
    W3D_CUDA_TRY(b, cudaMemsetAsync(st, 0, sizeof(DeviceStats)));
    W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_tpCounters, 0, kNumTPCounters * sizeof(int)));

    // The sort at the end of the previous step holds every particle, the
    // reseeded ones included; only edits between steps (brush, injection,
    // toggles) leave particles outside the bins or dead ones inside them.
    if (b->deadPending > 0 || b->appendedSinceBin > 0) {
        if (!binParticles(b)) return false;
        b->deadPending = 0;
    }
    if (!relaxSeededParticles(b, bt)) return false;   // keeps every particle in its cell
    int liquidTotal = b->binLiquidTotal, airTotal = b->binAirTotal;
    // The air fills every cell without liquid the first time a scene runs two-phase.
    if (airTotal == 0 && liquidTotal > 0) {
        int seeded = 0;
        if (!seedAirOnDevice(b, seeded)) return false;
        if (seeded > 0) {
            if (!binParticles(b)) return false;
            liquidTotal = b->binLiquidTotal;
            airTotal = b->binAirTotal;
        }
    }
    b->tpLiquidAtG2P = liquidTotal;
    b->tpAirAtG2P = airTotal;
    b->tpLiquidCount = liquidTotal;
    b->tpAirCount = airTotal;
    b->tpBumped = 0;
    b->tpEscaped = 0;

    if (b->particleCount == 0) {
        W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_u, 0, (std::size_t)b->uCount * sizeof(float)));
        W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_v, 0, (std::size_t)b->vCount * sizeof(float)));
        W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_w, 0, (std::size_t)b->wCount * sizeof(float)));
        W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_uA, 0, (std::size_t)b->uCount * sizeof(float)));
        W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_vA, 0, (std::size_t)b->vCount * sizeof(float)));
        W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_wA, 0, (std::size_t)b->wCount * sizeof(float)));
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

    // 1. Level set from both particle sets; liquid mask and face fractions from it.
    if (!buildLevelSetDevice(b)) return false;
    buildFaceFractionsDevice(b);
    W3D_CUDA_TRY(b, cudaEventRecord(b->events[1]));

    // 2. Particle -> grid per phase, then each field extrapolated from the
    //    faces its particles touched (the air equals the liquid inside the liquid).
    W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_u, 0, (std::size_t)b->uCount * sizeof(float)));
    W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_v, 0, (std::size_t)b->vCount * sizeof(float)));
    W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_w, 0, (std::size_t)b->wCount * sizeof(float)));
    W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_uWeight, 0, (std::size_t)b->uCount * sizeof(float)));
    W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_vWeight, 0, (std::size_t)b->vCount * sizeof(float)));
    W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_wWeight, 0, (std::size_t)b->wCount * sizeof(float)));
    W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_uA, 0, (std::size_t)b->uCount * sizeof(float)));
    W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_vA, 0, (std::size_t)b->vCount * sizeof(float)));
    W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_wA, 0, (std::size_t)b->wCount * sizeof(float)));
    W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_uWeightA, 0, (std::size_t)b->uCount * sizeof(float)));
    W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_vWeightA, 0, (std::size_t)b->vCount * sizeof(float)));
    W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_wWeightA, 0, (std::size_t)b->wCount * sizeof(float)));
    // Both phases in one pass over the bins (the air fields receive the air).
    particleToGridCellKernel<<<p2gBlocksFor(b->nx, b->ny, b->nz), kP2GWarpsPerBlock * 32>>>(
        b->d_particles, b->d_cellOffsets, b->d_u, b->d_v, b->d_w, b->d_uWeight, b->d_vWeight, b->d_wWeight,
        b->d_uA, b->d_vA, b->d_wA, b->d_uWeightA, b->d_vWeightA, b->d_wWeightA,
        nullptr, nullptr, nullptr, b->nx, b->ny, b->nz, b->dx, b->params.useAPIC);   // transfers ignore cut-face fractions
    normalizeKernel<<<gridFor(b->uCount), kThreads>>>(b->d_u, b->d_uWeight, b->uCount);
    normalizeKernel<<<gridFor(b->vCount), kThreads>>>(b->d_v, b->d_vWeight, b->vCount);
    normalizeKernel<<<gridFor(b->wCount), kThreads>>>(b->d_w, b->d_wWeight, b->wCount);
    normalizeKernel<<<gridFor(b->uCount), kThreads>>>(b->d_uA, b->d_uWeightA, b->uCount);
    normalizeKernel<<<gridFor(b->vCount), kThreads>>>(b->d_vA, b->d_vWeightA, b->vCount);
    normalizeKernel<<<gridFor(b->wCount), kThreads>>>(b->d_wA, b->d_wWeightA, b->wCount);
    launchApplyBoundaryTo(b, b->d_u, b->d_v, b->d_w);
    launchApplyBoundaryTo(b, b->d_uA, b->d_vA, b->d_wA);
    W3D_CUDA_TRY(b, cudaEventRecord(b->events[2]));
    extrapolateTwoPhaseDevice(b, false);
    W3D_CUDA_TRY(b, cudaEventRecord(b->events[3]));

    // 3. Bumping and escaped particles; the projection sees the carved level set.
    //    The closed air pockets are labelled on it (the copy to the host runs
    //    while the viscosity and gravity kernels below do).
    if (!bumpAndCarveDevice(b, bt)) return false;
    buildFaceFractionsDevice(b);
    if (!labelPocketsDevice(b, sim)) return false;
    W3D_CUDA_TRY(b, cudaEventRecord(b->events[4]));

    // FLIP baselines of both fields.
    W3D_CUDA_TRY(b, cudaMemcpyAsync(b->d_uPrev, b->d_u, (std::size_t)b->uCount * sizeof(float), cudaMemcpyDeviceToDevice));
    W3D_CUDA_TRY(b, cudaMemcpyAsync(b->d_vPrev, b->d_v, (std::size_t)b->vCount * sizeof(float), cudaMemcpyDeviceToDevice));
    W3D_CUDA_TRY(b, cudaMemcpyAsync(b->d_wPrev, b->d_w, (std::size_t)b->wCount * sizeof(float), cudaMemcpyDeviceToDevice));
    W3D_CUDA_TRY(b, cudaMemcpyAsync(b->d_uPrevA, b->d_uA, (std::size_t)b->uCount * sizeof(float), cudaMemcpyDeviceToDevice));
    W3D_CUDA_TRY(b, cudaMemcpyAsync(b->d_vPrevA, b->d_vA, (std::size_t)b->vCount * sizeof(float), cudaMemcpyDeviceToDevice));
    W3D_CUDA_TRY(b, cudaMemcpyAsync(b->d_wPrevA, b->d_wA, (std::size_t)b->wCount * sizeof(float), cudaMemcpyDeviceToDevice));

    // 4. Viscosity on the liquid field, gravity on both.
    if (!applyViscosityDevice(b)) return false;
    launchApplyBoundaryTo(b, b->d_u, b->d_v, b->d_w);
    if (b->params.gravity != 0.0f) {
        applyGravityKernel<<<gridFor(b->vCount), kThreads>>>(b->d_v, b->d_liquid, b->d_solid, b->nx, b->ny, b->nz,
                                                              b->dt * b->params.gravity, b->openTop,
                                                              b->params.twoPhasePhaseCoefficients ? b->d_faceFracV : nullptr);
        tpAirGravityKernel<<<gridFor(b->vCount), kThreads>>>(b->d_vA, b->d_solid, b->nx, b->ny, b->nz,
                                                             b->dt * b->params.gravity, b->openTop);
    }
    if (b->params.velDamping > 0.0f) {
        const float damp = expf(-b->params.velDamping * b->dt);
        scaleKernel<<<gridFor(b->uCount), kThreads>>>(b->d_u, b->uCount, damp);
        scaleKernel<<<gridFor(b->vCount), kThreads>>>(b->d_v, b->vCount, damp);
        scaleKernel<<<gridFor(b->wCount), kThreads>>>(b->d_w, b->wCount, damp);
        scaleKernel<<<gridFor(b->uCount), kThreads>>>(b->d_uA, b->uCount, damp);
        scaleKernel<<<gridFor(b->vCount), kThreads>>>(b->d_vA, b->vCount, damp);
        scaleKernel<<<gridFor(b->wCount), kThreads>>>(b->d_wA, b->wCount, damp);
    }
    launchApplyBoundaryTo(b, b->d_u, b->d_v, b->d_w);
    launchApplyBoundaryTo(b, b->d_uA, b->d_vA, b->d_wA);
    W3D_CUDA_TRY(b, cudaEventRecord(b->events[5]));

    // 5. Combined projection.
    if (!projectTwoPhaseDevice(b, sim)) return false;
    W3D_CUDA_TRY(b, cudaEventRecord(b->events[6]));

    // 6. FLIP deltas; both fields extrapolated from the faces the projection defined.
    subtract3Kernel<<<gridFor(faces), kThreads>>>(b->d_u, b->d_v, b->d_w, b->d_uPrev, b->d_vPrev, b->d_wPrev,
                                                   b->d_uDelta, b->d_vDelta, b->d_wDelta, b->uCount, b->vCount, b->wCount);
    subtract3Kernel<<<gridFor(faces), kThreads>>>(b->d_uA, b->d_vA, b->d_wA, b->d_uPrevA, b->d_vPrevA, b->d_wPrevA,
                                                   b->d_uDeltaA, b->d_vDeltaA, b->d_wDeltaA, b->uCount, b->vCount, b->wCount);
    extrapolateTwoPhaseDevice(b, true);
    W3D_CUDA_TRY(b, cudaEventRecord(b->events[7]));

    // 7. Grid -> particle and advection through the own phase's field.  The
    //    pass ranks every particle in its new cell and phase (and applies the
    //    dissipation); the sort follows the reseeding, so the step sorts once.
    if (!resetBinCounts(b)) return false;
    const float keepProb = (b->params.waterDissipation < 0.999999f)
        ? powf(clamp013D(b->params.waterDissipation), b->dt / std::max(1e-6f, b->dissipationRefDt)) : 1.0f;
    gridToParticlesAdvectKernel<<<gridFor(b->particleCount), kThreads>>>(
        b->d_particles, b->particleCount, b->d_u, b->d_v, b->d_w, b->d_uDelta, b->d_vDelta, b->d_wDelta,
        nullptr, nullptr, nullptr,   // sampling ignores cut-face fractions (plan row 5)
        b->d_uA, b->d_vA, b->d_wA, b->d_uDeltaA, b->d_vDeltaA, b->d_wDeltaA,
        devField<double>(st, offsetof(DeviceStats, airSpeedSq)), true, (b->sdf && b->sdfPush) ? b->d_solidPhi : nullptr, b->sdfPath,
        b->d_solid, b->d_counters + 1, b->d_counters + 6, devField<double>(st, offsetof(DeviceStats, inkLeft)),
        b->nx, b->ny, b->nz, b->dx, b->dt, bt, b->openTop, false, flipBlendForStep(b), b->params.useAPIC,
        devField<double>(st, offsetof(DeviceStats, particleSpeedSq)),
        keepProb, (unsigned int)(sim.stepCounter * 9781 + 17), b->d_counters + 3,
        b->d_binCountL, b->d_binCountA, b->d_particleCell, b->d_particleRank,
        devField<double>(st, offsetof(DeviceStats, liquidYSum)), devField<double>(st, offsetof(DeviceStats, airYSum)),
        devField<float>(st, offsetof(DeviceStats, maxLiquidY)), nullptr,   // two-phase: no inflow side bits (MACWater3D::rebuildInflowSides)
        nullptr, nullptr, nullptr,   // no Params::pressureReflection / transferCompensation in two-phase
        nullptr, nullptr, nullptr);  // no Params::densityCorrectsPositions either
    // Live totals per phase after the transfer's kills (the reseeding policy).
    if (!launchBinTotals(b)) return false;
    {
        int totals[2] = {0, 0};
        W3D_CUDA_TRY(b, cudaMemcpy(totals, b->d_counters + 13, 2 * sizeof(int), cudaMemcpyDeviceToHost));
        liquidTotal = totals[0];
        airTotal = totals[1];
    }
    W3D_CUDA_TRY(b, cudaEventRecord(b->events[8]));

    // 8. Reseeding: liquid interior on the usual schedule, air every step.
    //    Thinning becomes per-cell windows the sort applies; new particles are
    //    appended with their sort keys.
    const int oldCount = b->particleCount;
    TPSortWindows win;
    if (!reseedTwoPhaseDevice(b, sim, liquidTotal, airTotal, win)) return false;
    W3D_CUDA_TRY(b, cudaEventRecord(b->events[9]));

    // 9. The step's one sort: scan and scatter into compact per-phase runs.
    if (!binParticlesCounted(b, oldCount, win.killL, win.highBandL, win.killA, win.highBandA)) return false;
    b->deadPending = 0;
    b->tpLiquidCount = std::max(0, b->binLiquidTotal);
    b->tpAirCount = std::max(0, b->binAirTotal);
    W3D_CUDA_TRY(b, cudaEventRecord(b->events[10]));

    // 10. Liquid mask (every occupied cell, as the CPU's buildLiquidMask, from
    //     the bins) and the liquid-only density raster.
    launchBuildLiquid(b, true, true);
    launchRasterize(b);
    W3D_CUDA_TRY(b, cudaEventRecord(b->events[11]));
    W3D_CUDA_TRY(b, cudaPeekAtLastError());
    W3D_CUDA_TRY(b, cudaDeviceSynchronize());

    int act[2] = {0, 0};
    W3D_CUDA_TRY(b, cudaMemcpy(act, b->d_tpCounters + kTPCntEscaped, 2 * sizeof(int), cudaMemcpyDeviceToHost));
    b->tpEscaped = act[0];
    b->tpBumped = act[1];
    // Closed air pockets: device time of the labelling plus the host's bookkeeping.
    sim.lastStats.airPocketMs = 0.0f;
    if (b->params.twoPhasePocketVolume && b->pocketAllocated && b->pocketPrevValid) {
        float labelMs = 0.0f;
        if (cudaEventElapsedTime(&labelMs, b->pocketEvents[0], b->pocketEvents[1]) == cudaSuccess) {
            sim.lastStats.airPocketMs = labelMs + b->pocketHostMs;
        }
        (void)cudaGetLastError();
    }

    float ms[kNumEvents] = {};
    for (int e = 1; e <= 11; ++e) {
        W3D_CUDA_TRY(b, cudaEventElapsedTime(&ms[e], b->events[e - 1], b->events[e]));
    }
    b->timings.reset();
    b->timings.liquidMaskMs = ms[1] + ms[4];
    b->timings.particleToGridMs = ms[2];
    b->timings.extrapolateMs = ms[3] + ms[7];
    b->timings.diffuseVelocityMs = ms[5];
    b->timings.projectMs = ms[6];
    // The projection stage on the device timeline is the solver time the
    // stats report (the host no longer syncs inside the solve); the final
    // snapshot of the control block carries the iteration count and residual.
    b->lastPressureMs = ms[6];
    b->lastPressureIters = b->h_tpCtrl[2].iters;
    b->lastPressureResidual = b->h_tpCtrl[2].rInf;
    b->timings.advectParticlesMs = ms[8] + ms[10];   // transfer + the sort
    b->timings.reseedMs = ms[9];
    b->timings.rasterizeMs = ms[11];
    return true;
}

}  // namespace
