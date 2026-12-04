// Dye field on the card (2026-11-27): MACWater3D's dye (Water3D/water3d_dye.h on the host) with the per-cell rules
// of water3d_dye_core.h.  Included once by water3d_cuda_backend.cu, after the two-phase part.  The state lives in
// W3DDyeDevice (allocated at the first dye step, freed with the backend's arrays): the field (2 floats per dye
// cell), the step's two scratch fields, the cell types, the inlet layout and a copy of the step's velocity as the
// projection left it (taken in runCudaStepInternal next to plan step 15's copy, the shut outlet faces and the
// inlet's faces set).  Per step: one boundary kernel, one plane-flux kernel (inlet and outlet bookkeeping), the
// forward and the correction kernels; nothing comes back to the host but the four bookkeeping sums.
// Since 2026-11-28 that is the comparison scheme (MACWater3D::dyeScheme 0); the default carries the dye as tracer
// particles (the "Tracer particles" part below) and the field is their count.

#include "water3d_dye_core.h"

struct W3DDyeDevice {
    water3d_dye::Grid g;
    long long cells = 0;
    float* c = nullptr;      // water3d_dye::kChannels per cell
    float* hat = nullptr;
    float* nw = nullptr;
    uint8_t* flags = nullptr;
    float* inlet = nullptr;  // kChannels per (j, k)
    float* u = nullptr;      // the step's velocity as the projection left it
    float* v = nullptr;
    float* w = nullptr;
    int uCount = 0, vCount = 0, wCount = 0;
    bool fieldTaken = false; // this step's velocity was copied
    double* sums = nullptr;  // per channel: put in [0..2], left [3..5], inside [6..8]
    unsigned int* range = nullptr;   // per channel lo [0..2], hi [3..5], then the largest sum [6], as float bits (values >= 0)
    float* image = nullptr;
    long long imageCap = 0;
    unsigned flagsVersion = 0xFFFFFFFFu, inletVersion = 0xFFFFFFFFu;
    cudaEvent_t ev[2] = {nullptr, nullptr};
    // Tracer particles (2026-11-28, MACWater3D::dyeScheme 1; the rules: water3d_dye_core.h).  tr: 4 floats per slot
    // (x, y, z, colour; colour < 0: free), trCount slots in use, the free ones among them listed in trFree (a tracer
    // that leaves gives its slot back, a new one takes a free slot first: no sorting, no compaction).  u0..: the
    // projected field of the step before; um..: the mean of that and this step's.  The dye grid `c` is then only a
    // count of the tracers, made when someone asks for it (gridStale).
    float* tr = nullptr;
    int* trFree = nullptr;
    int* trFreeCount = nullptr;      // 1 int on the card
    long long trCap = 0, trCount = 0, freeCount = 0;
    float* trNew = nullptr;
    long long trNewCap = 0;
    float *u0 = nullptr, *v0 = nullptr, *w0 = nullptr, *um = nullptr, *vm = nullptr, *wm = nullptr;
    int prevCount = 0;               // uCount the previous-field arrays were made for
    bool prevField = false;
    bool gridStale = false;
    int depositTent = -1;            // the count's kind `c` was made with
    // 2026-11-28: the water cells next to an SDF solid (water3d_dye::tracerVelocity), the dye cells whose count is
    // divided by less than a whole tent / cell with their two factors (MACWater3D::dyeNorm*), the display volume
    // (4 bytes per dye cell) and the OpenGL texture it is copied into.
    uint8_t* nearCells = nullptr;
    int* normCell = nullptr;
    float* normTent = nullptr;
    float* normOwn = nullptr;
    int normCount = 0;
    unsigned normVersion = 0xFFFFFFFFu;
    bool nearOn = false;
    unsigned char* rgba = nullptr;
    long long rgbaCells = 0;
    unsigned char* occ = nullptr;    // which blocks of the display volume hold dye (dyeOccupancyKernel)
    long long occCells = 0;
    // the tracers sorted by water cell every MACWater3D::dyeTracerSortInterval steps (dyeTracerSort)
    unsigned int* sortKey[2] = {nullptr, nullptr};
    unsigned int* sortVal[2] = {nullptr, nullptr};
    float* sortTr = nullptr;
    void* sortTemp = nullptr;
    std::size_t sortTempBytes = 0;
    long long sortCap = 0;
    int sortCountdown = 0;
    void* glRes = nullptr;           // cudaGraphicsResource*
    unsigned int glTex = 0;
    long long glCells = 0;
    double* lost = nullptr;          // 2026-11-29, MACWater3D::dyeFreeSurface: tracers that left the water this step, per channel
};

namespace {

void freeDyeDevice(MACWater3DCudaBackend* b) {
    W3DDyeDevice* d = b->dye;
    if (d == nullptr) return;
    freeArray(d->c); freeArray(d->hat); freeArray(d->nw); freeArray(d->flags); freeArray(d->inlet);
    freeArray(d->u); freeArray(d->v); freeArray(d->w); freeArray(d->sums); freeArray(d->range); freeArray(d->image);
    freeArray(d->tr); freeArray(d->trFree); freeArray(d->trFreeCount); freeArray(d->trNew);
    freeArray(d->u0); freeArray(d->v0); freeArray(d->w0); freeArray(d->um); freeArray(d->vm); freeArray(d->wm);
    freeArray(d->nearCells); freeArray(d->normCell); freeArray(d->normTent); freeArray(d->normOwn); freeArray(d->rgba); freeArray(d->occ);
    freeArray(d->sortKey[0]); freeArray(d->sortKey[1]); freeArray(d->sortVal[0]); freeArray(d->sortVal[1]); freeArray(d->sortTr);
    freeArray(d->lost);
    if (d->sortTemp != nullptr) { (void)cudaFree(d->sortTemp); d->sortTemp = nullptr; d->sortTempBytes = 0; }
    d->sortCap = 0;
#if W3D_HAVE_GL_INTEROP
    if (d->glRes != nullptr) { (void)cudaGraphicsUnregisterResource(static_cast<cudaGraphicsResource*>(d->glRes)); (void)cudaGetLastError(); d->glRes = nullptr; }
#endif
    for (cudaEvent_t& e : d->ev) if (e != nullptr) { (void)cudaEventDestroy(e); e = nullptr; }
    delete d;
    b->dye = nullptr;
}

// The step's velocity for the dye (called where plan step 15 keeps its copy: after the extrapolation, before the
// SDF solids' face constraint).
bool dyeCaptureField(MACWater3DCudaBackend* b) {
    if (b->dye == nullptr) b->dye = new W3DDyeDevice();
    W3DDyeDevice* d = b->dye;
    if (d->uCount != b->uCount || d->vCount != b->vCount || d->wCount != b->wCount || d->u == nullptr) {
        if (!allocArray(d->u, (std::size_t)b->uCount, "dye velocity u") || !allocArray(d->v, (std::size_t)b->vCount, "dye velocity v") ||
            !allocArray(d->w, (std::size_t)b->wCount, "dye velocity w")) { d->uCount = 0; return false; }
        d->uCount = b->uCount; d->vCount = b->vCount; d->wCount = b->wCount;
    }
    W3D_CUDA_TRY(b, cudaMemcpyAsync(d->u, b->d_u, (std::size_t)b->uCount * sizeof(float), cudaMemcpyDeviceToDevice));
    W3D_CUDA_TRY(b, cudaMemcpyAsync(d->v, b->d_v, (std::size_t)b->vCount * sizeof(float), cudaMemcpyDeviceToDevice));
    W3D_CUDA_TRY(b, cudaMemcpyAsync(d->w, b->d_w, (std::size_t)b->wCount * sizeof(float), cudaMemcpyDeviceToDevice));
    d->fieldTaken = true;
    return true;
}

// The shut outlet faces are walls in the dye's copy too (as in plan step 15's copy).
void dyeShutOutlet(MACWater3DCudaBackend* b) {
    if (b->dye == nullptr || b->dye->u == nullptr || b->d_outletClosed == nullptr) return;
    outletShutKernel<<<gridFor(b->ny * b->nz), kThreads>>>(b->dye->u, b->d_outletClosed, b->nx, b->ny, b->nz, borderThicknessFor(b));
}

__global__ void dyeBoundaryKernel(water3d_dye::Grid g, long long n, const uint8_t* flags, const float* inlet, int iFront, float* c) {
    const long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n) return;
    water3d_dye::boundaryCell(g, id, flags, inlet, iFront, c);
}

__global__ void dyeFluxKernel(water3d_dye::Grid g, const float* u, const float* c, const uint8_t* flags, const float* inlet,
                              int iIn, int iOut, float dt, double* sums) {
    const int jk = blockIdx.x * blockDim.x + threadIdx.x;
    if (jk >= g.fy * g.fz) return;
    double in[water3d_dye::kChannels], out[water3d_dye::kChannels];
    water3d_dye::planeFlux(g, jk, u, c, flags, inlet, iIn, iOut, dt, in, out);
    for (int ch = 0; ch < water3d_dye::kChannels; ++ch) {
        if (in[ch] != 0.0) atomicAdd(&sums[ch], in[ch]);
        if (out[ch] != 0.0) atomicAdd(&sums[water3d_dye::kChannels + ch], out[ch]);
    }
}

__global__ void dyeForwardKernel(water3d_dye::Grid g, long long n, const float* u, const float* v, const float* w,
                                 const float* c, const uint8_t* flags, float dt, float* hat) {
    const long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n) return;
    water3d_dye::forwardCell(g, id, u, v, w, c, flags, dt, hat);
}

__global__ void dyeCorrectKernel(water3d_dye::Grid g, long long n, const float* u, const float* v, const float* w,
                                 const float* c, const float* hat, const uint8_t* flags, float dt, int limited, float* out) {
    const long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n) return;
    water3d_dye::correctCell(g, id, u, v, w, c, hat, flags, dt, limited, out);
}

// Dye inside (value x cell volume over the open cells) and each colour's smallest and largest open value.
__global__ void dyeTotalsKernel(long long n, const float* c, const uint8_t* flags, double vol, double* sums, unsigned int* range) {
    const int K = water3d_dye::kChannels;
    __shared__ double sh[water3d_dye::kChannels][256];
    const long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    double a[water3d_dye::kChannels];
    for (int ch = 0; ch < K; ++ch) a[ch] = 0.0;
    if (id < n && flags[id] == water3d_dye::kFluid) {
        float sum = 0.0f;
        for (int ch = 0; ch < K; ++ch) {
            const float x = fmaxf(c[K * id + ch], 0.0f);
            a[ch] = (double)c[K * id + ch] * vol;
            atomicMin(&range[ch], __float_as_uint(x));
            atomicMax(&range[K + ch], __float_as_uint(x));
            sum += x;
        }
        atomicMax(&range[2 * K], __float_as_uint(sum));
    }
    for (int ch = 0; ch < K; ++ch) sh[ch][threadIdx.x] = a[ch];
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) for (int ch = 0; ch < K; ++ch) sh[ch][threadIdx.x] += sh[ch][threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) for (int ch = 0; ch < K; ++ch) atomicAdd(&sums[2 * K + ch], sh[ch][0]);
}

// Display: the mean over the open dye cells k0..k1 of each (i, j) per channel, and the open share: kChannels + 1
// floats per pixel.
__global__ void dyeSlabKernel(water3d_dye::Grid g, const float* c, const uint8_t* flags, int k0, int k1, float* out) {
    const int K = water3d_dye::kChannels;
    const int ij = blockIdx.x * blockDim.x + threadIdx.x;
    if (ij >= g.fx * g.fy) return;
    float s[water3d_dye::kChannels];
    for (int ch = 0; ch < K; ++ch) s[ch] = 0.0f;
    int open = 0, all = 0;
    for (int k = k0; k <= k1; ++k) {
        const long long id = (long long)ij + (long long)g.fx * g.fy * k;
        ++all;
        if (flags[id] != water3d_dye::kFluid) continue;
        for (int ch = 0; ch < K; ++ch) s[ch] += c[K * id + ch];
        ++open;
    }
    for (int ch = 0; ch < K; ++ch) out[(K + 1) * ij + ch] = open > 0 ? s[ch] / (float)open : 0.0f;
    out[(K + 1) * ij + K] = all > 0 ? (float)open / (float)all : 0.0f;
}

inline unsigned int dyeBlocks(long long n) { return (unsigned int)((std::max<long long>(n, 1) + kThreads - 1) / kThreads); }

// The device field for the host's dye grid; takes the host's field (or zeros) when it was (re)allocated or the
// host asks for it (cleared, CPU steps, factor changed).
bool dyeEnsureDevice(MACWater3DCudaBackend* b, MACWater3D& sim) {
    if (b->dye == nullptr) b->dye = new W3DDyeDevice();
    W3DDyeDevice* d = b->dye;
    water3d_dye::Grid g;
    g.nx = sim.nx; g.ny = sim.ny; g.nz = sim.nz; g.dx = sim.dx; g.f = sim.dyeFactorClamped();
    g.fx = g.nx * g.f; g.fy = g.ny * g.f; g.fz = g.nz * g.f; g.h = sim.dx / (float)g.f;
    const long long n = (long long)g.fx * g.fy * g.fz;
    bool reload = sim.dyeReloadDevice;
    if (d->cells != n || d->g.f != g.f || d->c == nullptr) {
        freeArray(d->hat); freeArray(d->nw);
        if (!allocArray(d->c, (std::size_t)(water3d_dye::kChannels * n), "dye") || !allocArray(d->flags, (std::size_t)n, "dye cell types") ||
            !allocArray(d->inlet, (std::size_t)(water3d_dye::kChannels * g.fy * g.fz), "dye inlet")) { d->cells = 0; return false; }
        d->cells = n;
        d->flagsVersion = d->inletVersion = 0xFFFFFFFFu;
        reload = true;
    }
    d->g = g;
    if (sim.dyeTracersOn()) { freeArray(d->hat); freeArray(d->nw); }   // the grid scheme's two scratch fields: not needed
    else if (d->hat == nullptr || d->nw == nullptr) {
        if (!allocArray(d->hat, (std::size_t)(water3d_dye::kChannels * n), "dye scratch") || !allocArray(d->nw, (std::size_t)(water3d_dye::kChannels * n), "dye scratch 2")) return false;
    }
    if (d->sums == nullptr && !allocArray(d->sums, 3 * water3d_dye::kChannels + 1, "dye sums")) return false;   // [3 K]: tracers pushed out of a solid
    if (d->range == nullptr && !allocArray(d->range, 2 * water3d_dye::kChannels + 1, "dye range")) return false;
    if (d->ev[0] == nullptr) {
        W3D_CUDA_TRY(b, cudaEventCreate(&d->ev[0]));
        W3D_CUDA_TRY(b, cudaEventCreate(&d->ev[1]));
    }
    if (reload) {
        if ((long long)sim.dyeC.size() == water3d_dye::kChannels * n) W3D_CUDA_TRY(b, cudaMemcpy(d->c, sim.dyeC.data(), (std::size_t)(water3d_dye::kChannels * n) * sizeof(float), cudaMemcpyHostToDevice));
        else W3D_CUDA_TRY(b, cudaMemset(d->c, 0, (std::size_t)(water3d_dye::kChannels * n) * sizeof(float)));
        sim.dyeReloadDevice = false;
    }
    if (d->flagsVersion != sim.dyeFlagsVersion && (long long)sim.dyeFlags.size() == n) {
        W3D_CUDA_TRY(b, cudaMemcpy(d->flags, sim.dyeFlags.data(), (std::size_t)n, cudaMemcpyHostToDevice));
        d->flagsVersion = sim.dyeFlagsVersion;
        d->gridStale = true;   // the count is made again on the new cells
    }
    if (d->normVersion != sim.dyeNormVersion) {   // the cells next to walls and solids (2026-11-28)
        const std::size_t m = std::min({sim.dyeNormCell.size(), sim.dyeNormTent.size(), sim.dyeNormOwn.size()});
        d->normCount = 0;
        if (m > 0) {
            if (!allocArray(d->normCell, m, "dye cell shares") || !allocArray(d->normTent, m, "dye cell shares") || !allocArray(d->normOwn, m, "dye cell shares")) return false;
            W3D_CUDA_TRY(b, cudaMemcpy(d->normCell, sim.dyeNormCell.data(), m * sizeof(int), cudaMemcpyHostToDevice));
            W3D_CUDA_TRY(b, cudaMemcpy(d->normTent, sim.dyeNormTent.data(), m * sizeof(float), cudaMemcpyHostToDevice));
            W3D_CUDA_TRY(b, cudaMemcpy(d->normOwn, sim.dyeNormOwn.data(), m * sizeof(float), cudaMemcpyHostToDevice));
            d->normCount = (int)m;
        }
        const std::size_t cells = (std::size_t)g.nx * g.ny * g.nz;
        d->nearOn = sim.dyeNear.size() == cells;
        if (d->nearOn) {
            if (!allocArray(d->nearCells, cells, "dye near cells")) { d->nearOn = false; return false; }
            W3D_CUDA_TRY(b, cudaMemcpy(d->nearCells, sim.dyeNear.data(), cells, cudaMemcpyHostToDevice));
        }
        d->normVersion = sim.dyeNormVersion;
        d->gridStale = true;
    }
    if (d->inletVersion != sim.dyeInletVersion && (long long)sim.dyeInlet.size() == (long long)water3d_dye::kChannels * g.fy * g.fz) {
        W3D_CUDA_TRY(b, cudaMemcpy(d->inlet, sim.dyeInlet.data(), sim.dyeInlet.size() * sizeof(float), cudaMemcpyHostToDevice));
        d->inletVersion = sim.dyeInletVersion;
    }
    return d->flagsVersion == sim.dyeFlagsVersion && d->inletVersion == sim.dyeInletVersion;
}


// ---- Tracer particles (2026-11-28) ----

// The tracers' copy of the velocity: the wall cells' faces take the mirror image of the water beside the wall
// (water3d_dye::mirroredFace), read from the unmirrored copy `src`.
__global__ void dyeWallMirrorKernel(water3d_dye::WallBox wb, const float* src, const float* open, float* dst, int axis, int sx, int sy, int sz) {
    const long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (long long)sx * sy * sz) return;
    const int i = (int)(id % sx), j = (int)((id / sx) % sy), k = (int)(id / ((long long)sx * sy));
    dst[id] = water3d_dye::mirroredFace(wb, src, open, axis, sx, sy, i, j, k);
}

__global__ void dyeMidFieldKernel(const float* a, const float* b, float* m, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) m[i] = 0.5f * (a[i] + b[i]);
}

__global__ void dyeTracerMoveKernel(water3d_dye::Grid g, water3d_dye::TracerBox box, long long n,
                                    const float* u0, const float* v0, const float* w0, const float* um, const float* vm, const float* wm,
                                    const uint8_t* flags, const float* phiN, const uint8_t* nearCells, float band, int df, float solidDepth, float dt,
                                    float* tr, int* freeList, int* freeCount, double* sums, const uint8_t* liquid, double* lost) {
    const long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n) return;
    float* p = tr + 4 * id;
    if (p[3] < 0.0f) return;
    const int r = water3d_dye::moveTracer(g, u0, v0, w0, um, vm, wm, flags, phiN, nearCells, band, df, solidDepth, box, dt, p, liquid);
    if (r == 1) {   // it left through the outlet
        atomicAdd(&sums[water3d_dye::kChannels + water3d_dye::tracerChannel(p[3])], 1.0);
        p[3] = -1.0f;
        freeList[atomicAdd(freeCount, 1)] = (int)id;
    } else if (r == 2) {   // pushed back out of a solid (counted)
        atomicAdd(&sums[3 * water3d_dye::kChannels], 1.0);
    } else if (r == 3) {   // left the water (MACWater3D::dyeFreeSurface; liquid and lost are set only then)
        atomicAdd(&lost[water3d_dye::tracerChannel(p[3])], 1.0);
        p[3] = -1.0f;
        freeList[atomicAdd(freeCount, 1)] = (int)id;
    }
}

// The step's new tracers into free slots first (the last `fromFree` entries of the free list), the rest after the
// last slot in use.
__global__ void dyeTracerInsertKernel(const float* nw, int count, int fromFree, const int* freeList, int freeBefore, long long tail, float* tr) {
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= count) return;
    const long long slot = q < fromFree ? (long long)freeList[freeBefore - 1 - q] : tail + (long long)(q - fromFree);
    for (int a = 0; a < 4; ++a) tr[4 * slot + a] = nw[4 * q + a];
}

// The dye grid from the tracers: each adds `wgt` (1 / tracers per full dye cell) x its shares (tracerShares) to
// its colour.
__global__ void dyeTracerDepositKernel(water3d_dye::Grid g, long long n, const float* tr, const uint8_t* flags, int tent, float wgt, float* c) {
    const long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n) return;
    const float* p = tr + 4 * id;
    if (p[3] < 0.0f) return;
    long long ids[8];
    float wts[8];
    const int count = water3d_dye::tracerShares(g, flags, p, tent, ids, wts);
    const int ch = water3d_dye::tracerChannel(p[3]);
    for (int q = 0; q < count; ++q)
        if (wts[q] > 0.0f) atomicAdd(&c[water3d_dye::kChannels * ids[q] + ch], wgt * wts[q]);
}

// The cells next to a wall or cut by a solid: the count over the share of the tent (or of the cell) that is water.
__global__ void dyeNormaliseKernel(const int* cell, const float* factor, int count, float* c) {
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= count) return;
    const long long id = cell[q];
    const float f = factor[q];
    for (int ch = 0; ch < water3d_dye::kChannels; ++ch) c[water3d_dye::kChannels * id + ch] *= f;
}

// Display: 4 bytes per dye cell: the three colours x 127.5 and 255 where the cell is water, all 0 where it is not
// (MACWater3D::dyeDisplayVolume).
__global__ void dyeDisplayKernel(long long n, const float* c, const uint8_t* flags, unsigned char* out) {
    const long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n) return;
    unsigned char r[4] = {0, 0, 0, 0};
    if (flags[id] == water3d_dye::kFluid) {
        for (int ch = 0; ch < 3; ++ch) {
            const float v = ch < water3d_dye::kChannels ? c[water3d_dye::kChannels * id + ch] * 127.5f : 0.0f;
            r[ch] = (unsigned char)(v <= 0.0f ? 0.0f : (v >= 255.0f ? 255.0f : v + 0.5f));
        }
        r[3] = 255;
    }
    for (int a = 0; a < 4; ++a) out[4 * id + a] = r[a];
}

// Display: which blocks of B^3 dye cells hold dye, one byte each (255 / 0).  A block counts as holding dye when a
// cell of it, or a cell within two cells of it, does: the picture's linear filter reads one cell beyond a point and
// its lighting one more.  The viewer's ray-march passes over the other blocks in one stride.
__global__ void dyeOccupancyKernel(const unsigned char* rgba, int fx, int fy, int fz, int B, int ox, int oy, int oz, unsigned char* occ) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= ox * oy * oz) return;
    const int bi = id % ox, bj = (id / ox) % oy, bk = id / (ox * oy);
    const int i0 = max(0, bi * B - 2), i1 = min(fx, (bi + 1) * B + 2);
    const int j0 = max(0, bj * B - 2), j1 = min(fy, (bj + 1) * B + 2);
    const int k0 = max(0, bk * B - 2), k1 = min(fz, (bk + 1) * B + 2);
    unsigned char any = 0;
    for (int k = k0; k < k1 && !any; ++k)
        for (int j = j0; j < j1 && !any; ++j) {
            const unsigned char* row = rgba + 4 * ((long long)i0 + (long long)fx * ((long long)j + (long long)fy * k));
            for (int i = i0; i < i1; ++i, row += 4)
                if (row[0] | row[1] | row[2]) { any = 255; break; }
        }
    occ[id] = any;
}

// Room for `need` tracer slots (grown in steps, never past `maxCap`); false when it cannot be had.
bool dyeTracerReserve(MACWater3DCudaBackend* b, W3DDyeDevice* d, long long need, long long maxCap) {
    if (need <= d->trCap && d->tr != nullptr) return true;
    if (need > maxCap) return false;
    const long long cap = std::min(maxCap, std::max<long long>({need, 2 * d->trCap, 1LL << 21}));
    float* nt = nullptr;
    int* nf = nullptr;
    if (!allocArray(nt, (std::size_t)(4 * cap), "dye tracers") || !allocArray(nf, (std::size_t)cap, "dye tracer free list")) {
        freeArray(nt); freeArray(nf);
        return false;
    }
    if (d->tr != nullptr && d->trCount > 0) W3D_CUDA_TRY(b, cudaMemcpy(nt, d->tr, (std::size_t)(4 * d->trCount) * sizeof(float), cudaMemcpyDeviceToDevice));
    if (d->trFree != nullptr && d->freeCount > 0) W3D_CUDA_TRY(b, cudaMemcpy(nf, d->trFree, (std::size_t)d->freeCount * sizeof(int), cudaMemcpyDeviceToDevice));
    freeArray(d->tr); freeArray(d->trFree);
    d->tr = nt; d->trFree = nf; d->trCap = cap;
    return true;
}

// The dye grid counted from the tracers, when they moved since the last count.
bool dyeTracerDeposit(MACWater3DCudaBackend* b, MACWater3D& sim) {
    W3DDyeDevice* d = b->dye;
    if (!sim.dyeTracersOn() || d->c == nullptr) return true;
    const int tent = sim.dyeDepositTent ? 1 : 0;
    if (!d->gridStale && d->depositTent == tent) return true;
    d->depositTent = tent;
    W3D_CUDA_TRY(b, cudaMemsetAsync(d->c, 0, (std::size_t)(water3d_dye::kChannels * d->cells) * sizeof(float)));
    const int m = sim.dyeTracersPerAxisClamped();
    if (d->trCount > 0 && d->tr != nullptr) {
        dyeTracerDepositKernel<<<dyeBlocks(d->trCount), kThreads>>>(d->g, d->trCount, d->tr, d->flags, tent, 1.0f / (float)(m * m * m), d->c);
        if (d->normCount > 0)
            dyeNormaliseKernel<<<gridFor(d->normCount), kThreads>>>(d->normCell, tent ? d->normTent : d->normOwn, d->normCount, d->c);
    }
    W3D_CUDA_TRY(b, cudaGetLastError());
    d->gridStale = false;
    return true;
}

// The tracers put in the order of the water cells they are in (x fastest, as the velocity arrays), the freed slots
// dropped: afterwards neighbouring tracers read neighbouring velocities and add to neighbouring dye cells, which is
// what the move and the count cost (20 million tracers in no order: 13.5 ms a move and 8 ms a count, 2026-11-28).
// Which slot a tracer has means nothing (water3d_dye_core.h): every tracer moves exactly as before.  False (and
// nothing changed) when the scratch memory cannot be had.
__global__ void dyeTracerSortKeyKernel(const float* tr, long long n, water3d_dye::Grid g, unsigned int* key, unsigned int* val) {
    const long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n) return;
    const float* p = tr + 4 * id;
    unsigned int k = 0xFFFFFFFFu;   // a free slot: to the end
    if (p[3] >= 0.0f) {
        const int i = water3d_dye::clampI((int)floorf(p[0] / g.dx), 0, g.nx - 1);
        const int j = water3d_dye::clampI((int)floorf(p[1] / g.dx), 0, g.ny - 1);
        const int kk = water3d_dye::clampI((int)floorf(p[2] / g.dx), 0, g.nz - 1);
        k = (unsigned int)(i + g.nx * (j + g.ny * kk));
    }
    key[id] = k;
    val[id] = (unsigned int)id;
}

__global__ void dyeTracerGatherKernel(const float* tr, const unsigned int* val, long long n, float* out) {
    const long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n) return;
    const float4 t = reinterpret_cast<const float4*>(tr)[val[id]];
    reinterpret_cast<float4*>(out)[id] = t;
}

bool dyeTracerSort(MACWater3DCudaBackend* b, W3DDyeDevice* d) {
    const long long n = d->trCount;
    if (n <= 0 || d->tr == nullptr || n >= 0x7FFFFFFFLL) return false;
    if (d->sortCap < d->trCap) {
        freeArray(d->sortKey[0]); freeArray(d->sortKey[1]); freeArray(d->sortVal[0]); freeArray(d->sortVal[1]); freeArray(d->sortTr);
        d->sortCap = 0;
        if (!allocArray(d->sortKey[0], (std::size_t)d->trCap, "dye sort keys") || !allocArray(d->sortKey[1], (std::size_t)d->trCap, "dye sort keys") ||
            !allocArray(d->sortVal[0], (std::size_t)d->trCap, "dye sort slots") || !allocArray(d->sortVal[1], (std::size_t)d->trCap, "dye sort slots") ||
            !allocArray(d->sortTr, (std::size_t)(4 * d->trCap), "dye sorted tracers")) {
            freeArray(d->sortKey[0]); freeArray(d->sortKey[1]); freeArray(d->sortVal[0]); freeArray(d->sortVal[1]); freeArray(d->sortTr);
            (void)cudaGetLastError();
            return false;
        }
        d->sortCap = d->trCap;
    }
    dyeTracerSortKeyKernel<<<dyeBlocks(n), kThreads>>>(d->tr, n, d->g, d->sortKey[0], d->sortVal[0]);
    cub::DoubleBuffer<unsigned int> keys(d->sortKey[0], d->sortKey[1]);
    cub::DoubleBuffer<unsigned int> vals(d->sortVal[0], d->sortVal[1]);
    std::size_t need = 0;
    if (cub::DeviceRadixSort::SortPairs(nullptr, need, keys, vals, (int)n) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    if (need > d->sortTempBytes) {
        if (d->sortTemp != nullptr) (void)cudaFree(d->sortTemp);
        d->sortTemp = nullptr; d->sortTempBytes = 0;
        if (cudaMalloc(&d->sortTemp, need) != cudaSuccess) { (void)cudaGetLastError(); d->sortTemp = nullptr; return false; }
        d->sortTempBytes = need;
    }
    if (cub::DeviceRadixSort::SortPairs(d->sortTemp, need, keys, vals, (int)n) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    dyeTracerGatherKernel<<<dyeBlocks(n), kThreads>>>(d->tr, vals.Current(), n, d->sortTr);
    // the live tracers are now the first trCount - freeCount slots; the sorted array becomes the store (same capacity)
    std::swap(d->tr, d->sortTr);
    d->trCount = n - d->freeCount;
    d->freeCount = 0;
    return true;
}

bool dyeTracerStepDevice(MACWater3DCudaBackend* b, MACWater3D& sim, float dt) {
    W3DDyeDevice* d = b->dye;
    const bool reload = sim.dyeReloadDevice || d->tr == nullptr;
    if (!dyeEnsureDevice(b, sim)) return false;
    d->fieldTaken = false;
    const water3d_dye::Grid g = d->g;
    if (d->u0 == nullptr || d->prevCount != d->uCount) {
        if (!allocArray(d->u0, (std::size_t)d->uCount, "dye field before") || !allocArray(d->v0, (std::size_t)d->vCount, "dye field before") ||
            !allocArray(d->w0, (std::size_t)d->wCount, "dye field before") || !allocArray(d->um, (std::size_t)d->uCount, "dye field mid") ||
            !allocArray(d->vm, (std::size_t)d->vCount, "dye field mid") || !allocArray(d->wm, (std::size_t)d->wCount, "dye field mid")) { d->prevCount = 0; return false; }
        d->prevCount = d->uCount;
        d->prevField = false;
    }
    if (d->trFreeCount == nullptr && !allocArray(d->trFreeCount, 1, "dye tracer free count")) return false;
    const long long maxCap = sim.dyeTracerCapacity();
    if (reload) {   // the host's tracers (none after a clear; all of them after CPU steps)
        const long long hostN = (long long)(sim.dyeTr.size() / 4);
        d->trCount = 0; d->freeCount = 0;
        if (!dyeTracerReserve(b, d, std::max<long long>(hostN, 1), std::max(maxCap, hostN))) return false;
        if (hostN > 0) W3D_CUDA_TRY(b, cudaMemcpy(d->tr, sim.dyeTr.data(), (std::size_t)(4 * hostN) * sizeof(float), cudaMemcpyHostToDevice));
        d->trCount = hostN;
        d->prevField = false;
        sim.dyeTr.clear();   // the card holds them now
        sim.dyeTr.shrink_to_fit();
    }
    W3D_CUDA_TRY(b, cudaEventRecord(d->ev[0]));
    // every dyeTracerSortInterval steps the tracers are put in cell order first (dyeTracerSort; a small store is not
    // worth it); inside the timed part, so the dye's step time includes it
    if (sim.dyeTracerSortInterval > 0 && ++d->sortCountdown >= sim.dyeTracerSortInterval) {
        d->sortCountdown = 0;
        if (d->trCount - d->freeCount > 200000) {
            (void)dyeTracerSort(b, d);
            W3D_CUDA_TRY(b, cudaGetLastError());
        }
    }
    launchEmitterFaces(b, d->u, d->v, d->w);   // the inlet's prescribed velocity (the solve sees them as a source)
    const int df = sim.dyeTracerInterp != 0 ? 1 : 0;
    const bool flux = sim.dyeFluxForm && b->sdf && b->d_faceOpenU != nullptr && b->d_faceOpenV != nullptr && b->d_faceOpenW != nullptr;
    if (df || flux) {   // the tracers' copy: velocity x open face fraction (the volume flux), and the wall cells' faces the
                        // mirror image of the water beside the wall (d->um.. are free until the mean below)
        water3d_dye::WallBox wb = sim.dyeWallBox();
        if (!df) for (int a = 0; a < 3; ++a) { wb.mirror[a][0] = wb.mirror[a][1] = 0; wb.inletLow = 0; wb.outletHigh = 0; }
        W3D_CUDA_TRY(b, cudaMemcpyAsync(d->um, d->u, (std::size_t)d->uCount * sizeof(float), cudaMemcpyDeviceToDevice));
        W3D_CUDA_TRY(b, cudaMemcpyAsync(d->vm, d->v, (std::size_t)d->vCount * sizeof(float), cudaMemcpyDeviceToDevice));
        W3D_CUDA_TRY(b, cudaMemcpyAsync(d->wm, d->w, (std::size_t)d->wCount * sizeof(float), cudaMemcpyDeviceToDevice));
        dyeWallMirrorKernel<<<gridFor(d->uCount), kThreads>>>(wb, d->um, flux ? b->d_faceOpenU : nullptr, d->u, 0, g.nx + 1, g.ny, g.nz);
        dyeWallMirrorKernel<<<gridFor(d->vCount), kThreads>>>(wb, d->vm, flux ? b->d_faceOpenV : nullptr, d->v, 1, g.nx, g.ny + 1, g.nz);
        dyeWallMirrorKernel<<<gridFor(d->wCount), kThreads>>>(wb, d->wm, flux ? b->d_faceOpenW : nullptr, d->w, 2, g.nx, g.ny, g.nz + 1);
    }
    if (!d->prevField || !sim.dyePrevField) {  // no field of the step just before: this step's stands in
        W3D_CUDA_TRY(b, cudaMemcpyAsync(d->u0, d->u, (std::size_t)d->uCount * sizeof(float), cudaMemcpyDeviceToDevice));
        W3D_CUDA_TRY(b, cudaMemcpyAsync(d->v0, d->v, (std::size_t)d->vCount * sizeof(float), cudaMemcpyDeviceToDevice));
        W3D_CUDA_TRY(b, cudaMemcpyAsync(d->w0, d->w, (std::size_t)d->wCount * sizeof(float), cudaMemcpyDeviceToDevice));
    }
    dyeMidFieldKernel<<<gridFor(d->uCount), kThreads>>>(d->u0, d->u, d->um, d->uCount);
    dyeMidFieldKernel<<<gridFor(d->vCount), kThreads>>>(d->v0, d->v, d->vm, d->vCount);
    dyeMidFieldKernel<<<gridFor(d->wCount), kThreads>>>(d->w0, d->w, d->wm, d->wCount);
    const int K = water3d_dye::kChannels;
    W3D_CUDA_TRY(b, cudaMemsetAsync(d->sums, 0, 2 * K * sizeof(double)));
    W3D_CUDA_TRY(b, cudaMemsetAsync(d->sums + 3 * K, 0, sizeof(double)));
    int fc = (int)d->freeCount;
    W3D_CUDA_TRY(b, cudaMemcpy(d->trFreeCount, &fc, sizeof(int), cudaMemcpyHostToDevice));
    water3d_dye::TracerBox box;
    sim.dyeTracerBox(box.lo, box.hi);
    box.legacy = sim.dyeWallsBefore ? 1 : 0;
    // dyeFreeSurface (2026-11-29): the step's liquid cells and the per-colour count of tracers that left the water
    const bool freeSurface = sim.dyeFreeSurface && b->d_liquid != nullptr;
    if (freeSurface) {
        if (d->lost == nullptr && !allocArray(d->lost, water3d_dye::kChannels, "dye tracers lost")) return false;
        W3D_CUDA_TRY(b, cudaMemsetAsync(d->lost, 0, K * sizeof(double)));
    }
    if (d->trCount > 0)
        dyeTracerMoveKernel<<<dyeBlocks(d->trCount), kThreads>>>(g, box, d->trCount, d->u0, d->v0, d->w0, d->um, d->vm, d->wm, d->flags,
                                                                 (b->sdf && b->d_solidPhi != nullptr) ? b->d_solidPhi : nullptr,
                                                                 d->nearOn ? d->nearCells : nullptr, std::max(0.0f, sim.dyeWallBandCells) * sim.dx, df,
                                                                 flux ? std::max(0.0f, sim.dyeSolidDepthCells) * sim.dx : 0.0f, dt,
                                                                 d->tr, d->trFree, d->trFreeCount, d->sums,
                                                                 freeSurface ? b->d_liquid : nullptr, freeSurface ? d->lost : nullptr);
    W3D_CUDA_TRY(b, cudaEventRecord(d->ev[1]));
    double s[3 * water3d_dye::kChannels + 1] = {};
    W3D_CUDA_TRY(b, cudaMemcpy(s, d->sums, (3 * K + 1) * sizeof(double), cudaMemcpyDeviceToHost));
    W3D_CUDA_TRY(b, cudaMemcpy(&fc, d->trFreeCount, sizeof(int), cudaMemcpyDeviceToHost));
    if (freeSurface) {
        double ls[water3d_dye::kChannels] = {};
        W3D_CUDA_TRY(b, cudaMemcpy(ls, d->lost, K * sizeof(double), cudaMemcpyDeviceToHost));
        for (int ch = 0; ch < K; ++ch) sim.dyeTracersLost[ch] += (long long)(ls[ch] + 0.5);
    }
    W3D_CUDA_TRY(b, cudaGetLastError());
    d->freeCount = fc;
    sim.dyeTracersPushed += (long long)(s[3 * K] + 0.5);
    std::swap(d->u, d->u0); std::swap(d->v, d->v0); std::swap(d->w, d->w0);   // this step's field is the next step's "before"
    d->prevField = true;
    float ms = 0.0f;
    if (cudaEventElapsedTime(&ms, d->ev[0], d->ev[1]) == cudaSuccess) sim.dyeLastStepMs = ms;
    long long gone[water3d_dye::kChannels];
    for (int ch = 0; ch < K; ++ch) gone[ch] = (long long)(s[K + ch] + 0.5);
    // the step's new tracers (MACWater3D::dyeSeedTracers made them on the host: a few ten thousand)
    long long born = (long long)(sim.dyeTrNew.size() / 4);
    if (born > 0) {
        const long long fromFree = std::min(born, d->freeCount);
        long long grow = born - fromFree;
        if (d->trCount + grow > d->trCap && !dyeTracerReserve(b, d, d->trCount + grow, maxCap)) {
            grow = std::max<long long>(0, d->trCap - d->trCount);   // the store is full: the rest is not born (counted)
            born = fromFree + grow;
        }
        if (born > 0) {
            if (d->trNewCap < born) {
                if (!allocArray(d->trNew, (std::size_t)(4 * born), "dye new tracers")) { d->trNewCap = 0; return false; }
                d->trNewCap = born;
            }
            W3D_CUDA_TRY(b, cudaMemcpy(d->trNew, sim.dyeTrNew.data(), (std::size_t)(4 * born) * sizeof(float), cudaMemcpyHostToDevice));
            dyeTracerInsertKernel<<<gridFor((int)born), kThreads>>>(d->trNew, (int)born, (int)fromFree, d->trFree, (int)d->freeCount, d->trCount, d->tr);
            W3D_CUDA_TRY(b, cudaGetLastError());
            d->freeCount -= fromFree;
            d->trCount += grow;
        }
    }
    sim.dyeTracersStepDone(born, gone, d->trCount, (double)d->trCap * 20.0 / (1024.0 * 1024.0));
    d->gridStale = true;
    return true;
}

bool dyeStepDevice(MACWater3DCudaBackend* b, MACWater3D& sim, float dt) {
    if (b->dye == nullptr || !b->dye->fieldTaken) return false;
    if (sim.dyeTracersOn()) return dyeTracerStepDevice(b, sim, dt);
    if (b->dye->tr != nullptr) {   // the grid scheme after the tracer scheme: the tracer store is not needed
        W3DDyeDevice* t = b->dye;
        freeArray(t->tr); freeArray(t->trFree); freeArray(t->trNew);
        t->trCap = t->trCount = t->freeCount = t->trNewCap = 0;
        t->prevField = false;
    }
    if (!dyeEnsureDevice(b, sim)) return false;
    W3DDyeDevice* d = b->dye;
    d->fieldTaken = false;
    const water3d_dye::Grid g = d->g;
    const long long n = d->cells;
    W3D_CUDA_TRY(b, cudaEventRecord(d->ev[0]));
    launchEmitterFaces(b, d->u, d->v, d->w);   // the inlet's prescribed velocity (the solve sees them as a source)
    const int iFront = sim.dyeOut > 0 ? sim.dyeOut * g.f - 1 : 0;
    dyeBoundaryKernel<<<dyeBlocks(n), kThreads>>>(g, n, d->flags, d->inlet, iFront, d->c);
    W3D_CUDA_TRY(b, cudaMemsetAsync(d->sums, 0, 2 * water3d_dye::kChannels * sizeof(double)));
    dyeFluxKernel<<<gridFor(g.fy * g.fz), kThreads>>>(g, d->u, d->c, d->flags, d->inlet, sim.dyeIn, sim.dyeOut, dt, d->sums);
    dyeForwardKernel<<<dyeBlocks(n), kThreads>>>(g, n, d->u, d->v, d->w, d->c, d->flags, dt, d->hat);
    if (sim.dyeMacCormack) {   // the comparison switch
        dyeCorrectKernel<<<dyeBlocks(n), kThreads>>>(g, n, d->u, d->v, d->w, d->c, d->hat, d->flags, dt, 1, d->nw);
        std::swap(d->c, d->nw);
    } else {
        std::swap(d->c, d->hat);   // plain semi-Lagrangian: the new field is hat
    }
    W3D_CUDA_TRY(b, cudaEventRecord(d->ev[1]));
    double s[2 * water3d_dye::kChannels] = {};
    W3D_CUDA_TRY(b, cudaMemcpy(s, d->sums, 2 * water3d_dye::kChannels * sizeof(double), cudaMemcpyDeviceToHost));
    W3D_CUDA_TRY(b, cudaGetLastError());
    float ms = 0.0f;
    if (cudaEventElapsedTime(&ms, d->ev[0], d->ev[1]) == cudaSuccess) sim.dyeLastStepMs = ms;
    for (int ch = 0; ch < water3d_dye::kChannels; ++ch) { sim.dyeEmitted[ch] += s[ch]; sim.dyeLeft[ch] += s[water3d_dye::kChannels + ch]; }
    return true;
}

}  // namespace

bool water3dCudaDyeStep(MACWater3DCudaBackend* b, MACWater3D& sim, float dt) {
    if (b == nullptr || !b->healthy || !b->allocated) return false;
    return dyeStepDevice(b, sim, dt);
}

bool water3dCudaDyeDownload(MACWater3DCudaBackend* b, MACWater3D& sim) {
    if (b == nullptr || !b->healthy || !b->allocated || b->dye == nullptr || b->dye->c == nullptr) return false;
    const long long n = b->dye->cells;
    if ((long long)sim.dyeC.size() != water3d_dye::kChannels * n) return false;
    if (!dyeTracerDeposit(b, sim)) return false;
    W3D_CUDA_TRY(b, cudaMemcpy(sim.dyeC.data(), b->dye->c, (std::size_t)(water3d_dye::kChannels * n) * sizeof(float), cudaMemcpyDeviceToHost));
    return true;
}

bool water3dCudaDyeTotals(MACWater3DCudaBackend* b, MACWater3D& sim, double inside[3], float lo[3], float hi[3], float* sumHi) {
    if (b == nullptr || !b->healthy || !b->allocated || b->dye == nullptr || b->dye->c == nullptr) return false;
    W3DDyeDevice* d = b->dye;
    if (d->flagsVersion != sim.dyeFlagsVersion) return false;
    if (!dyeTracerDeposit(b, sim)) return false;
    const int K = water3d_dye::kChannels;
    unsigned int init[2 * water3d_dye::kChannels + 1];
    for (int ch = 0; ch < K; ++ch) { init[ch] = 0x7F7FFFFFu; init[K + ch] = 0u; }
    init[2 * K] = 0u;
    W3D_CUDA_TRY(b, cudaMemset(d->sums + 2 * K, 0, K * sizeof(double)));
    W3D_CUDA_TRY(b, cudaMemcpy(d->range, init, sizeof(init), cudaMemcpyHostToDevice));
    const double vol = (double)d->g.h * d->g.h * d->g.h;
    dyeTotalsKernel<<<dyeBlocks(d->cells), kThreads>>>(d->cells, d->c, d->flags, vol, d->sums, d->range);
    double s[water3d_dye::kChannels] = {};
    unsigned int r[2 * water3d_dye::kChannels + 1] = {};
    W3D_CUDA_TRY(b, cudaMemcpy(s, d->sums + 2 * K, K * sizeof(double), cudaMemcpyDeviceToHost));
    W3D_CUDA_TRY(b, cudaMemcpy(r, d->range, sizeof(r), cudaMemcpyDeviceToHost));
    float f[2 * water3d_dye::kChannels + 1];
    std::memcpy(f, r, sizeof(f));
    if (sumHi != nullptr) *sumHi = f[2 * K];
    for (int ch = 0; ch < K; ++ch) {
        inside[ch] = s[ch];
        const bool any = f[K + ch] >= f[ch];
        lo[ch] = any ? f[ch] : 0.0f;
        hi[ch] = any ? f[K + ch] : 0.0f;
    }
    return true;
}

bool water3dCudaDyeSlab(MACWater3DCudaBackend* b, MACWater3D& sim, float zLo, float zHi, std::vector<float>& out) {
    (void)sim;
    if (b == nullptr || !b->healthy || !b->allocated || b->dye == nullptr || b->dye->c == nullptr) return false;
    W3DDyeDevice* d = b->dye;
    if (d->flagsVersion != sim.dyeFlagsVersion) return false;
    if (!dyeTracerDeposit(b, sim)) return false;
    const water3d_dye::Grid g = d->g;
    const long long px = (long long)g.fx * g.fy;
    const long long per = water3d_dye::kChannels + 1;   // floats per pixel
    if (d->imageCap < per * px) {
        if (!allocArray(d->image, (std::size_t)(per * px), "dye image")) { d->imageCap = 0; return false; }
        d->imageCap = per * px;
    }
    const int k0 = std::max(0, (int)std::ceil(zLo / g.h - 0.5f)), k1 = std::min(g.fz - 1, (int)std::floor(zHi / g.h - 0.5f));
    dyeSlabKernel<<<dyeBlocks(px), kThreads>>>(g, d->c, d->flags, k0, k1, d->image);
    out.resize((std::size_t)(per * px));
    W3D_CUDA_TRY(b, cudaMemcpy(out.data(), d->image, (std::size_t)(per * px) * sizeof(float), cudaMemcpyDeviceToHost));
    return true;
}

// The tracers to the host (MACWater3D::dyeTr, the free slots left out): when the backend changes or the host steps.
bool water3dCudaDyeTracersDownload(MACWater3DCudaBackend* b, MACWater3D& sim) {
    if (b == nullptr || !b->healthy || !b->allocated || b->dye == nullptr) return false;
    W3DDyeDevice* d = b->dye;
    sim.dyeTr.clear();
    if (d->tr == nullptr || d->trCount <= 0) return true;
    std::vector<float> all((std::size_t)(4 * d->trCount));
    W3D_CUDA_TRY(b, cudaMemcpy(all.data(), d->tr, all.size() * sizeof(float), cudaMemcpyDeviceToHost));
    sim.dyeTr.reserve(all.size());
    for (std::size_t q = 0; q + 3 < all.size(); q += 4)
        if (all[q + 3] >= 0.0f) sim.dyeTr.insert(sim.dyeTr.end(), all.begin() + (std::ptrdiff_t)q, all.begin() + (std::ptrdiff_t)q + 4);
    return true;
}

// Display (2026-11-28): the counted dye as 4 bytes per cell into an OpenGL 3D texture (RGBA8 of the dye grid's size),
// through CUDA-OpenGL interop: no host copy.  Called with the OpenGL context current, between two steps.
bool water3dCudaDyeBlitToGL(MACWater3DCudaBackend* b, MACWater3D& sim, unsigned int texture,
                            std::vector<unsigned char>* occupancy, int occBlock, int dims[3]) {
#if !W3D_HAVE_GL_INTEROP
    (void)b; (void)sim; (void)texture; (void)occupancy; (void)occBlock; (void)dims;
    return false;
#else
    if (b == nullptr || !b->healthy || !b->allocated || b->glInteropFailed || b->dye == nullptr || b->dye->c == nullptr || texture == 0) return false;
    W3DDyeDevice* d = b->dye;
    if (d->flagsVersion != sim.dyeFlagsVersion) return false;
    if (!dyeTracerDeposit(b, sim)) return false;
    const long long n = d->cells;
    auto fail = [&](const char* what, cudaError_t err) {
        (void)cudaGetLastError();
        std::fprintf(stderr, "[water3d CUDA] OpenGL interop %s failed for the dye (%s); the viewer uploads it from the host.\n", what, cudaGetErrorString(err));
        if (d->glRes != nullptr) { (void)cudaGraphicsUnregisterResource(static_cast<cudaGraphicsResource*>(d->glRes)); (void)cudaGetLastError(); d->glRes = nullptr; }
        d->glTex = 0; d->glCells = 0;
        b->glInteropFailed = true;
        return false;
    };
    if (d->glTex != texture || d->glCells != n || d->glRes == nullptr) {
        if (d->glRes != nullptr) { (void)cudaGraphicsUnregisterResource(static_cast<cudaGraphicsResource*>(d->glRes)); (void)cudaGetLastError(); d->glRes = nullptr; }
        cudaGraphicsResource* res = nullptr;
        const cudaError_t err = cudaGraphicsGLRegisterImage(&res, texture, GL_TEXTURE_3D, cudaGraphicsRegisterFlagsWriteDiscard);
        if (err != cudaSuccess) return fail("texture registration", err);
        d->glRes = res; d->glTex = texture; d->glCells = n;
    }
    if (d->rgbaCells != n || d->rgba == nullptr) {
        if (!allocArray(d->rgba, (std::size_t)(4 * n), "dye display volume")) { d->rgbaCells = 0; return false; }
        d->rgbaCells = n;
    }
    dyeDisplayKernel<<<dyeBlocks(n), kThreads>>>(n, d->c, d->flags, d->rgba);
    cudaGraphicsResource* res = static_cast<cudaGraphicsResource*>(d->glRes);
    cudaError_t err = cudaGraphicsMapResources(1, &res, 0);
    if (err != cudaSuccess) return fail("map", err);
    cudaArray_t arr = nullptr;
    err = cudaGraphicsSubResourceGetMappedArray(&arr, res, 0, 0);
    if (err == cudaSuccess) {
        cudaMemcpy3DParms p = {};
        p.srcPtr = make_cudaPitchedPtr(d->rgba, (std::size_t)d->g.fx * 4u, (std::size_t)d->g.fx * 4u, (std::size_t)d->g.fy);
        p.dstArray = arr;
        p.extent = make_cudaExtent((std::size_t)d->g.fx, (std::size_t)d->g.fy, (std::size_t)d->g.fz);
        p.kind = cudaMemcpyDeviceToDevice;
        err = cudaMemcpy3DAsync(&p, 0);
    }
    const cudaError_t unmapErr = cudaGraphicsUnmapResources(1, &res, 0);
    if (err != cudaSuccess) return fail("copy", err);
    if (unmapErr != cudaSuccess) return fail("unmap", unmapErr);
    if (occupancy != nullptr) {
        occupancy->clear();
        if (occBlock > 0 && dims != nullptr) {
            const int ox = (d->g.fx + occBlock - 1) / occBlock, oy = (d->g.fy + occBlock - 1) / occBlock, oz = (d->g.fz + occBlock - 1) / occBlock;
            const long long m = (long long)ox * oy * oz;
            if (d->occCells != m || d->occ == nullptr) {
                if (!allocArray(d->occ, (std::size_t)m, "dye occupancy")) { d->occCells = 0; return true; }   // the picture without it
                d->occCells = m;
            }
            dyeOccupancyKernel<<<gridFor((int)m), kThreads>>>(d->rgba, d->g.fx, d->g.fy, d->g.fz, occBlock, ox, oy, oz, d->occ);
            occupancy->resize((std::size_t)m);
            if (cudaMemcpy(occupancy->data(), d->occ, (std::size_t)m, cudaMemcpyDeviceToHost) != cudaSuccess) {
                (void)cudaGetLastError();
                occupancy->clear();
            } else {
                dims[0] = ox; dims[1] = oy; dims[2] = oz;
            }
        }
    }
    return true;
#endif
}
