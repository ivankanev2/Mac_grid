// -----------------------------------------------------------------------------
// Single-phase level set of the free surface (2026-12-02, plan step 30).
// Textually included by water3d_cuda_backend.cu after water3d_cuda_twophase.cuh (same translation unit, same anonymous
// namespace): it reuses the two-phase level set's redistancing (tpLsRedistInitKernel, tpLsSideStatesKernel,
// runEikonalBatch, tpLsRedistFinalizeKernel, the solid fill) and its curvature kernel (tpLsCurvatureKernel).
//
// What it is (MACWater3D::Params::levelSetGhost / levelSetMask; the snapshot water3dCudaLevelSetSnapshot):
//   phi, at the cell centres, negative in the water, |grad phi| = 1 within 4 cells of the surface, clamped at 4 cells.
//   Rebuilt every step from the liquid particles (not advected: the particles carry the water, so phi cannot drift
//   from them; a C2 kernel makes phi a smooth function of the particle positions, so a particle crossing a cell face
//   moves it smoothly).
//   1. Band: cells within 2 cells (Chebyshev) of a change of occupancy (a cell with particles next to one without).
//      Outside the band phi is -4 cells (cells with particles) or +4 cells (without).
//   2. In the band, Zhu & Bridson (2005, "Animating sand as a fluid", sec. 4.1), as the rig's surface export: over
//      the liquid particles closer than R to the cell centre x, with w = (1 - d^2 / R^2)^3,
//          x_bar = sum w_i x_i / sum w_i,   phi(x) = |x - x_bar| - r.
//      A flat surface of uniform particles has |x - x_bar| = 0.2461 R at the surface (the weighted centroid of a half
//      ball), so r = 0.2461 R puts it at its height (R = 4 particle spacings: r = 0.98 s; default r 1.0 s, as the
//      export's calibration on a jittered lattice).
//      Walls: a closed box wall and an SDF solid have no particles, so x_bar would move away from them and the surface
//      would dip at every wall.  Mirror images of the particles stand for the water behind them: across each closed
//      box wall within R, at the particles' own bound (half a cell off the wall, or the wall itself where the inflow
//      bits say so: an inlet face, Params::particlesToWalls), corners combined; and across the tangent plane of the
//      nearest SDF solid face (its distance and gradient at the cell centre), an image counted only where it lies inside
//      the solid (beyond a plate's edge the plane runs through open water).  A surface meets a wall level (no
//      meniscus: no surface tension, the contact angle is 90 degrees).
//   3. Redistancing from the zero crossings (first order: the crossing distances along the six neighbours combined
//      as 1 / sqrt(sum 1 / t^2), exact for a plane) and the Jacobi Eikonal passes of the two-phase level set; solid
//      cells take their open neighbours' value (two passes).
// NUMERICAL DEVICE throughout (the surface's position from particles); the smoothing length is R.
// -----------------------------------------------------------------------------

namespace {

constexpr float kLsCapCells = 4.0f;   // |phi| clamped at 4 cells (as the two-phase level set)
constexpr int kLsBandCells = 2;       // the band: cells within 2 cells of a change of occupancy

bool levelSetStepOn(const MACWater3DCudaBackend* b) {
    // Params::capillaryPressure (plan step 31) needs the level set's curvature, whatever levelSetGhost / levelSetMask say
    return (b->params.levelSetGhost || b->params.levelSetMask || b->params.capillaryPressure) && !b->params.twoPhase &&
           b->params.particlesPerCell > 0;
}

// 1a. A non-solid cell whose occupancy differs from a non-solid face neighbour's (the open top counts as empty).
__global__ void lsBoundaryKernel(const int* counts, const uint8_t* solid, uint8_t* flag, int nx, int ny, int nz, bool openTop) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny * nz) return;
    if (solid[idx]) { flag[idx] = 0; return; }
    int i, j, k;
    decode3(idx, nx, ny, i, j, k);
    const bool occ = counts[idx] > 0;
    bool edge = false;
    const int d[6][3] = {{-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}};
    for (int q = 0; q < 6 && !edge; ++q) {
        const int a = i + d[q][0], c = j + d[q][1], e = k + d[q][2];
        if (a < 0 || c < 0 || e < 0 || a >= nx || c >= ny || e >= nz) {
            if (openTop && c >= ny && occ) edge = true;
            continue;
        }
        const int nid = idxCell3D(a, c, e, nx, ny);
        if (solid[nid]) continue;
        if ((counts[nid] > 0) != occ) edge = true;
    }
    flag[idx] = edge ? 1 : 0;
}

// 1b. One axis of the band's dilation (Chebyshev radius `radius`).
__global__ void lsDilateAxisKernel(const uint8_t* in, uint8_t* out, int nx, int ny, int nz, int axis, int radius) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny * nz) return;
    int c[3];
    decode3(idx, nx, ny, c[0], c[1], c[2]);
    const int n[3] = {nx, ny, nz};
    uint8_t v = 0;
    for (int d = -radius; d <= radius && !v; ++d) {
        int q[3] = {c[0], c[1], c[2]};
        q[axis] += d;
        if (q[axis] < 0 || q[axis] >= n[axis]) continue;
        if (in[idxCell3D(q[0], q[1], q[2], nx, ny)]) v = 1;
    }
    out[idx] = v;
}

// The box-wall mirror planes of a cell: per axis the plane of the particles' bound at the closed box wall within R on
// the cell's side (enforceParticleBoundsDev: half a cell off the wall, kInflowFaceMargin of a cell where the inflow
// bits of the wall's first open cell say so).  A wall counts when its border cell beside the cell is solid (no plane at
// the open top, the outlet side or above the rim with Params::rimWallsOpen).
__device__ inline void lsBoxPlanesDev(int i, int j, int k, int nx, int ny, int nz, int bt, float dx, float R,
                                      const uint8_t* solid, const uint8_t* inflow, const float c[3], float plane[3], bool on[3]) {
    const int n[3] = {nx, ny, nz};
    const int cc[3] = {i, j, k};
    for (int a = 0; a < 3; ++a) {
        on[a] = false;
        plane[a] = 0.0f;
        if (bt < 1) continue;
        int open[3];
        for (int q = 0; q < 3; ++q) open[q] = min(max(cc[q], bt), n[q] - bt - 1);
        float best = R;
        {   // low wall
            int w[3] = {cc[0], cc[1], cc[2]};
            w[a] = bt - 1;
            if (solid[idxCell3D(w[0], w[1], w[2], nx, ny)]) {
                int o[3] = {open[0], open[1], open[2]};
                o[a] = bt;
                const unsigned bits = (inflow != nullptr) ? inflow[o[0] + nx * (o[1] + ny * o[2])] : 0u;
                const float g = (bits & (1u << (2 * a))) ? water3d_internal::kInflowFaceMargin : 0.5f;
                const float X = ((float)bt + g) * dx;
                const float dist = c[a] - X;
                if (dist > -0.5f * dx && dist < best) { best = dist; on[a] = true; plane[a] = X; }
            }
        }
        {   // high wall
            int w[3] = {cc[0], cc[1], cc[2]};
            w[a] = n[a] - bt;
            if (solid[idxCell3D(w[0], w[1], w[2], nx, ny)]) {
                int o[3] = {open[0], open[1], open[2]};
                o[a] = n[a] - bt - 1;
                const unsigned bits = (inflow != nullptr) ? inflow[o[0] + nx * (o[1] + ny * o[2])] : 0u;
                const float g = (bits & (1u << (2 * a + 1))) ? water3d_internal::kInflowFaceMargin : 0.5f;
                const float X = ((float)(n[a] - bt) - g) * dx;
                const float dist = X - c[a];
                if (dist > -0.5f * dx && dist < best) { best = dist; on[a] = true; plane[a] = X; }
            }
        }
    }
}

// 2. Zhu & Bridson at the band's cells, one warp per cell (the 2m+1 rows of cells along x of the neighbourhood are
//    contiguous runs of the sorted particles).  Outside the band -cap / +cap from the occupancy; solid cells kTPFar
//    (the redistancing excludes them).
__global__ void lsZhuBridsonKernel(const float4* pos, const int* cellOffsets, const int* counts, const uint8_t* solid,
                                   const uint8_t* band, const float* solidPhiN, const uint8_t* inflow, float* phi,
                                   int nx, int ny, int nz, float dx, int bt, float R, float r, float cap, int reach) {
    const int lane = (int)(threadIdx.x & 31);
    const int idx = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    if (idx >= nx * ny * nz) return;
    if (solid[idx]) { if (lane == 0) phi[idx] = kTPFar; return; }
    if (!band[idx]) { if (lane == 0) phi[idx] = (counts[idx] > 0) ? -cap : cap; return; }
    int i, j, k;
    decode3(idx, nx, ny, i, j, k);
    const float c[3] = {(i + 0.5f) * dx, (j + 0.5f) * dx, (k + 0.5f) * dx};
    float plane[3];
    bool on[3];
    lsBoxPlanesDev(i, j, k, nx, ny, nz, bt, dx, R, solid, inflow, c, plane, on);
    // the nearest SDF solid face's tangent plane: n . (y - x) = -phi_s(x)
    bool sdfOn = false;
    float sn[3] = {0.0f, 0.0f, 0.0f}, soff = 0.0f;
    if (solidPhiN != nullptr) {
        float gx = 0.0f, gy = 0.0f, gz = 0.0f;
        const float ps = solidPhiDev(solidPhiN, c[0], c[1], c[2], nx, ny, nz, dx, &gx, &gy, &gz);
        const float gl = sqrtf(gx * gx + gy * gy + gz * gz);
        if (ps > 0.0f && ps < R && gl > 0.5f) {
            sdfOn = true;
            sn[0] = gx / gl; sn[1] = gy / gl; sn[2] = gz / gl;
            soff = ps;
        }
    }
    const float R2 = R * R, invR2 = 1.0f / R2;
    float ws = 0.0f, mx = 0.0f, my = 0.0f, mz = 0.0f;   // sum w, sum w (x_i - x)
    auto add = [&](float ex, float ey, float ez) {
        const float d2 = ex * ex + ey * ey + ez * ez;
        if (d2 >= R2) return;
        const float s = 1.0f - d2 * invR2;
        const float w = s * s * s;
        ws += w; mx += w * ex; my += w * ey; mz += w * ez;
    };
    const bool anyPlane = on[0] || on[1] || on[2];
    const int i0 = max(i - reach, 0), i1 = min(i + reach, nx - 1);
    for (int kk = max(k - reach, 0); kk <= min(k + reach, nz - 1); ++kk) {
        for (int jj = max(j - reach, 0); jj <= min(j + reach, ny - 1); ++jj) {
            const int start = cellOffsets[idxCell3D(i0, jj, kk, nx, ny)];
            const int end = cellOffsets[idxCell3D(i1, jj, kk, nx, ny) + 1];
            for (int t = start + lane; t < end; t += 32) {
                const float4 q = pos[t];
                if (q.w < 0.0f || q.w > 0.5f) continue;   // dead or air
                float e[2][3] = {{q.x - c[0], q.y - c[1], q.z - c[2]}, {0.0f, 0.0f, 0.0f}};
                int bases = 1;
                if (sdfOn) {
                    const float t2 = e[0][0] * sn[0] + e[0][1] * sn[1] + e[0][2] * sn[2] + soff;   // distance from the plane
                    if (t2 >= 0.0f) {
                        for (int a = 0; a < 3; ++a) e[1][a] = e[0][a] - 2.0f * t2 * sn[a];
                        // only an image inside the solid stands for it: beyond a plate's edge or round a pin the plane runs on
                        // through open water, where an image would count real water twice (first version, 2026-12-02: the
                        // centroid moved sideways there, the cells at the plates' waterline flipped, water at rest crept)
                        if (solidPhiDev(solidPhiN, c[0] + e[1][0], c[1] + e[1][1], c[2] + e[1][2], nx, ny, nz, dx, nullptr, nullptr, nullptr) < 0.0f) bases = 2;
                    }
                }
                for (int bb = 0; bb < bases; ++bb) {
                    add(e[bb][0], e[bb][1], e[bb][2]);
                    if (!anyPlane) continue;
                    for (int mask = 1; mask < 8; ++mask) {
                        if (((mask & 1) && !on[0]) || ((mask & 2) && !on[1]) || ((mask & 4) && !on[2])) continue;
                        float m[3] = {e[bb][0], e[bb][1], e[bb][2]};
                        for (int a = 0; a < 3; ++a)
                            if (mask & (1 << a)) m[a] = 2.0f * (plane[a] - c[a]) - m[a];   // (2 X - x_i) - x
                        add(m[0], m[1], m[2]);
                    }
                }
            }
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        ws += __shfl_xor_sync(0xffffffffu, ws, o);
        mx += __shfl_xor_sync(0xffffffffu, mx, o);
        my += __shfl_xor_sync(0xffffffffu, my, o);
        mz += __shfl_xor_sync(0xffffffffu, mz, o);
    }
    if (lane != 0) return;
    if (ws <= 0.0f) { phi[idx] = cap; return; }
    const float d = sqrtf(mx * mx + my * my + mz * mz) / ws;
    phi[idx] = clampf3D(d - r, -cap, cap);
}

// 4. Params::levelSetMask: the liquid mask from the level set; in the splat's zone near SDF solids (a cut cell, whose centre
//    may lie inside the solid, where the level set is only extended, and its neighbours: lsSplatZoneKernel) the mass
//    splat's rule of liquidSurfaceByFraction.
//    - Whole cell with particles: inside the level set (phi < 0) it stays liquid.  Outside it, it is air when it touches air
//      (a non-solid face neighbour outside the level set without particles, or the open top) and touches a cell inside it
//      (resolved water), as liquidSurfaceByFraction; otherwise it keeps the occupancy rule (drops, sheets under a cell away
//      from resolved water).
//    - Whole cell without particles: liquid only at least half a cell inside the level set (phi <= -dx/2): a hole in the bulk
//      of the water, never the surface's own row.
//    - Zone cell: liquidSurfaceByFraction (rho, the splat's fraction over the cell's open volume): with particles but under
//      half full, it is air when it touches air and touches a cell at least half full; else the occupancy rule.
//    Reads `liquid` (the occupancy mask after the cut-cell extension), writes `out`.
//    (First version, 2026-12-02: every cell inside the level set liquid, cut cells and the surface row included, and the
//    fraction rule off: at rest the water at plate A's waterline crept at up to 0.19 m/s.  Second: cut cells on plain
//    occupancy: the step-45 surface jump came back at the plates' cut cells, 12-18 mm/s at rest.)
__global__ void lsMaskKernel(const uint8_t* liquid, const uint8_t* solid, const float* phi, const uint8_t* zone, const float* rho,
                             uint8_t* out, int nx, int ny, int nz, bool openTop, float dx) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny * nz) return;
    if (solid[idx]) { out[idx] = 0; return; }
    const bool cut = zone != nullptr && zone[idx];
    if (cut) {
        out[idx] = liquid[idx];
        if (!liquid[idx] || rho[idx] >= 0.5f) return;
    } else {
        if (!liquid[idx]) { out[idx] = (phi[idx] <= -0.5f * dx) ? 1 : 0; return; }
        if (phi[idx] < 0.0f) { out[idx] = 1; return; }
    }
    int i, j, k;
    decode3(idx, nx, ny, i, j, k);
    bool air = false, resolved = false;
    const int d[6][3] = {{-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}};
    for (int q = 0; q < 6; ++q) {
        const int a = i + d[q][0], c = j + d[q][1], e = k + d[q][2];
        if (a < 0 || c < 0 || e < 0 || a >= nx || c >= ny || e >= nz) {
            if (openTop && c >= ny) air = true;
            continue;
        }
        const int nid = idxCell3D(a, c, e, nx, ny);
        if (solid[nid]) continue;
        if (cut) {   // surfaceByFractionKernel's test
            if (!liquid[nid]) air = true;
            else if (rho[nid] >= 0.5f) resolved = true;
        } else {
            if (phi[nid] < 0.0f) resolved = true;
            else if (!liquid[nid]) air = true;
        }
    }
    out[idx] = (air && resolved) ? 0 : 1;
}

// The splat's zone near SDF solids: a cut cell (open < 1) or a cell with a cut cell among its 26 neighbours.  There the
// level-set mask keeps the splat's fraction rule and the solve's surface function is the splat's (0.5 - rho) dx, so the two
// surface definitions meet between whole cells one cell away from the solid (2026-12-02: meeting at the cut cells, water at
// rest beside plate C's oblique face burst to 40-80 mm/s after 8 s).
__global__ void lsSplatZoneKernel(const float* cellOpen, uint8_t* zone, int nx, int ny, int nz) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny * nz) return;
    int i, j, k;
    decode3(idx, nx, ny, i, j, k);
    uint8_t z = 0;
    for (int c = -1; c <= 1 && !z; ++c)
        for (int b = -1; b <= 1 && !z; ++b)
            for (int a = -1; a <= 1; ++a) {
                const int ii = i + a, jj = j + b, kk = k + c;
                if (ii < 0 || jj < 0 || kk < 0 || ii >= nx || jj >= ny || kk >= nz) continue;
                if (cellOpen[idxCell3D(ii, jj, kk, nx, ny)] < 1.0f) { z = 1; break; }
            }
    zone[idx] = z;
}

// Params::levelSetGhost: the pressure solve's surface function: the level set, and the mass splat's own (0.5 - rho) dx in
// the splat's zone near SDF solids (lsSplatZoneKernel; where the level-set mask keeps the splat's fraction rule).  With it the ghost-fluid theta
// between two cut cells is exactly the splat's ((rho_l - 0.5) / (rho_l - rho_a)), and a face between a whole and a cut cell
// blends the level set and the splat smoothly (ghostThetaLsDev).
__global__ void lsSolvePhiKernel(const float* phi, const uint8_t* zone, const float* rho, float dx, float* out, int cellCount) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= cellCount) return;
    out[idx] = (zone != nullptr && zone[idx]) ? (0.5f - rho[idx]) * dx : phi[idx];
}

// Statistics of the level set (diagnostics, the snapshot): volume under the zero level (per cell the share along a
// one-cell ramp, clamp(0.5 - phi / dx, 0, 1) x the open fraction), interface cells.
__global__ void lsVolumeKernel(const float* phi, const uint8_t* solid, const float* cellOpen, int cellCount, float dx, double* out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    double v = 0.0;
    if (idx < cellCount && !solid[idx]) {
        const float f = clampf3D(0.5f - phi[idx] / dx, 0.0f, 1.0f);
        v = (double)f * (cellOpen != nullptr ? (double)cellOpen[idx] : 1.0);
    }
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0 && v != 0.0) atomicAdd(out, v);
}

// Device arrays of the level set (lazily, freed with the grid).
bool ensureLevelSetArrays(MACWater3DCudaBackend* b, bool curvature) {
    const std::size_t n = (std::size_t)b->cellCount;
    if (b->d_lsPhi == nullptr) {
        if (!allocArray(b->d_lsPhi, n, "level set") || !allocArray(b->d_lsW1, n, "level set work") ||
            !allocArray(b->d_lsW2, n, "level set work") || !allocArray(b->d_lsW3, n, "level set work") ||
            !allocArray(b->d_lsW4, n, "level set work") || !allocArray(b->d_lsFlagA, n, "level set band") ||
            !allocArray(b->d_lsFlagB, n, "level set band") || !allocArray(b->d_lsFlagC, n, "level set band") ||
            !allocArray(b->d_lsSum, 4, "level set sums"))
            return false;
        b->memInfoCountdown = 0;
    }
    if (curvature && b->d_lsKappa == nullptr) {
        if (!allocArray(b->d_lsKappa, n, "level set curvature") || !allocArray(b->d_lsGx, n, "level set gradient") ||
            !allocArray(b->d_lsGy, n, "level set gradient") || !allocArray(b->d_lsGz, n, "level set gradient"))
            return false;
        b->memInfoCountdown = 0;
    }
    return true;
}

// The level set of the particles as the bins hold them (d_particles sorted, d_cellOffsets / d_cellCounts), into d_lsPhi.
// rawCopy (diagnostics): the Zhu-Bridson field before the redistancing is copied there.
bool buildSurfaceLevelSet(MACWater3DCudaBackend* b, float* rawCopy = nullptr) {
    if (!ensureLevelSetArrays(b, false)) return false;
    const int n = b->cellCount;
    const int nx = b->nx, ny = b->ny, nz = b->nz;
    const float dx = b->dx;
    const int ppc = std::max(1, b->params.particlesPerCell);
    const float spacing = dx / std::cbrt((float)ppc);
    const float R = std::max(1.0f, b->params.levelSetKernel) * spacing;
    const float r = std::max(0.0f, b->params.levelSetRadius) * spacing;
    const float cap = kLsCapCells * dx;
    const int reach = std::max(1, (int)std::ceil(R / dx - 1.0e-4f));
    const int bt = borderThicknessFor(b);
    // 1. band
    lsBoundaryKernel<<<gridFor(n), kThreads>>>(b->d_cellCounts, b->d_solid, b->d_lsFlagA, nx, ny, nz, b->openTop);
    lsDilateAxisKernel<<<gridFor(n), kThreads>>>(b->d_lsFlagA, b->d_lsFlagB, nx, ny, nz, 0, kLsBandCells);
    lsDilateAxisKernel<<<gridFor(n), kThreads>>>(b->d_lsFlagB, b->d_lsFlagA, nx, ny, nz, 1, kLsBandCells);
    lsDilateAxisKernel<<<gridFor(n), kThreads>>>(b->d_lsFlagA, b->d_lsFlagC, nx, ny, nz, 2, kLsBandCells);
    // 2. Zhu & Bridson in the band
    lsZhuBridsonKernel<<<gridFor(n) * 32, kThreads>>>(b->d_particles.pos, b->d_cellOffsets, b->d_cellCounts, b->d_solid, b->d_lsFlagC,
                                                    b->sdf ? b->d_solidPhi : nullptr, inflowFor(b), b->d_lsPhi,
                                                    nx, ny, nz, dx, bt, R, r, cap, reach);
    if (rawCopy != nullptr) W3D_CUDA_TRY(b, cudaMemcpyAsync(rawCopy, b->d_lsPhi, (std::size_t)n * sizeof(float), cudaMemcpyDeviceToDevice));
    // 3. redistancing from the zero crossings (the two-phase level set's kernels; states in the band flags' arrays)
    float* work = b->d_lsW1;
    float* work2 = b->d_lsW2;
    tpLsRedistInitKernel<<<gridFor(n), kThreads>>>(b->d_lsPhi, b->d_solid, work, b->d_lsFlagA, nx, ny, nz, dx);
    tpLsSideStatesKernel<<<gridFor(n), kThreads>>>(b->d_lsPhi, work, b->d_solid, work2, b->d_lsFlagA, b->d_lsFlagB, n);
    {
        const TPEikProblem probs[2] = {{work, b->d_lsW3, b->d_lsFlagA}, {work2, b->d_lsW4, b->d_lsFlagB}};
        runEikonalBatch(b, probs, 2);
    }
    tpLsRedistFinalizeKernel<<<gridFor(n), kThreads>>>(b->d_lsPhi, work, work2, b->d_solid, n, cap);
    for (int pass = 0; pass < 2; ++pass) {
        tpLsSolidFillComputeKernel<<<gridFor(n), kThreads>>>(b->d_lsPhi, b->d_solid, work, nx, ny, nz);
        tpLsSolidFillApplyKernel<<<gridFor(n), kThreads>>>(b->d_lsPhi, work, b->d_solid, n);
    }
    tpLsCapFarKernel<<<gridFor(n), kThreads>>>(b->d_lsPhi, n, cap);
    if (b->sdf) {
        // SDF solids: a mostly covered cut cell (open < 1/2: its centre is likely inside the solid, where the kernel's value
        // means nothing) takes the mean of its open neighbours through open faces (the two-phase level set's rule)
        extendLevelSetCutKernel<<<gridFor(n), kThreads>>>(b->d_lsPhi, work, b->d_solid, b->d_cellOpen,
                                                          b->d_faceOpenU, b->d_faceOpenV, b->d_faceOpenW, nx, ny, nz);
        W3D_CUDA_TRY(b, cudaMemcpyAsync(b->d_lsPhi, work, (std::size_t)n * sizeof(float), cudaMemcpyDeviceToDevice));
    }
    W3D_CUDA_TRY(b, cudaPeekAtLastError());
    return true;
}

// Params::capillaryPressure (plan step 31, 2026-12-02).  One [1 2 1]^3 pass over the open cells within `band` of the
// surface (|phi| <= band; the rest unchanged), over open neighbours within the band only: the device copy of the step-30
// test's smoothKappa (tools/water3d_levelset_tests.h).
__global__ void lsSmoothKappaKernel(const float* kin, const float* phi, const uint8_t* solid, float* kout, int nx, int ny, int nz,
                                    float band) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny * nz) return;
    if (solid[idx] || fabsf(phi[idx]) > band) { kout[idx] = kin[idx]; return; }
    int i, j, k;
    decode3(idx, nx, ny, i, j, k);
    float s = 0.0f, ws = 0.0f;
    for (int c = -1; c <= 1; ++c)
        for (int bb = -1; bb <= 1; ++bb)
            for (int a = -1; a <= 1; ++a) {
                const int ii = i + a, jj = j + bb, kk = k + c;
                if (ii < 0 || jj < 0 || kk < 0 || ii >= nx || jj >= ny || kk >= nz) continue;
                const int nid = idxCell3D(ii, jj, kk, nx, ny);
                if (solid[nid] || fabsf(phi[nid]) > band) continue;
                const float w = (a == 0 ? 2.0f : 1.0f) * (bb == 0 ? 2.0f : 1.0f) * (c == 0 ? 2.0f : 1.0f);
                s += w * kin[nid];
                ws += w;
            }
    kout[idx] = ws > 0.0f ? s / ws : kin[idx];
}

// sigma kappa / rho per cell (m^2/s^2): faded out between |kappa| dx = fade and 2 fade (unresolved curvature), 0 in the
// first `floorRows` open rows over the box floor (j < bt + floorRows) and in solid cells.
__global__ void capPressureKernel(const float* kappa, const uint8_t* solid, float* capP, int nx, int ny, int nz, float sigmaOverRho,
                                  float dx, float fade, int jFirstWith) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny * nz) return;
    int i, j, k;
    decode3(idx, nx, ny, i, j, k);
    (void)i; (void)k;
    if (solid[idx] || j < jFirstWith) { capP[idx] = 0.0f; return; }
    const float kap = kappa[idx];
    const float a = fabsf(kap) * dx;
    const float w = (fade > 0.0f) ? clampf3D((2.0f * fade - a) / fade, 0.0f, 1.0f) : 1.0f;
    capP[idx] = sigmaOverRho * kap * w;
}

// The step's capillary pressure field into d_capP, from the level set the step just built (d_lsPhi): the curvature
// (tpLsCurvatureKernel, |kappa| <= 1 / dx), Params::capillarySmoothPasses smoothing passes within 1.5 cells of the surface,
// then capPressureKernel.
bool buildCapillaryPressure(MACWater3DCudaBackend* b) {
    if (!ensureLevelSetArrays(b, true)) return false;
    const int n = b->cellCount;
    if (b->d_capP == nullptr) {
        if (!allocArray(b->d_capP, (std::size_t)n, "capillary pressure")) return false;
        b->memInfoCountdown = 0;
    }
    tpLsCurvatureKernel<<<gridFor(n), kThreads>>>(b->d_lsPhi, b->d_solid, b->d_lsGx, b->d_lsGy, b->d_lsGz, b->d_lsKappa,
                                                  b->nx, b->ny, b->nz, 1.0f / b->dx);
    float* cur = b->d_lsKappa;
    float* tmp = b->d_lsGx;   // the gradient is not needed here
    for (int pass = 0; pass < std::max(0, b->params.capillarySmoothPasses); ++pass) {
        lsSmoothKappaKernel<<<gridFor(n), kThreads>>>(cur, b->d_lsPhi, b->d_solid, tmp, b->nx, b->ny, b->nz, 1.5f * b->dx);
        std::swap(cur, tmp);
    }
    const float sigma = b->params.surfaceTension > 0.0f ? b->params.surfaceTension : 0.072f;
    const float rho = b->params.liquidDensity > 0.0f ? b->params.liquidDensity : 1000.0f;
    const int jFirst = borderThicknessFor(b) + std::max(0, b->params.capillaryFloorBand);
    capPressureKernel<<<gridFor(n), kThreads>>>(cur, b->d_solid, b->d_capP, b->nx, b->ny, b->nz, sigma / rho, b->dx,
                                                std::max(0.0f, b->params.capillaryKappaFade), jFirst);
    W3D_CUDA_TRY(b, cudaPeekAtLastError());
    return true;
}

}  // namespace

// The level set of the current particles, outside a step (plan step 30: tests, diagnostics, the surface export).  It
// reads the bins as the last step left them (the particles in their sorted order: nothing is re-sorted, so the host's
// copy of the particles keeps its order); particles appended since (the reseeding's, in interior cells) are not in the
// bins and not seen, killed ones are skipped.  Only when no particle is binned yet (particles added before the first
// step) are the bins built first (the first step's own binning then has nothing to do).  phi / kappa (cell centres,
// metres and 1 / m) and grad (3 per cell, x y z) are downloaded when given.  Card only; false on failure or in two-phase
// mode.
bool water3dCudaLevelSetSnapshot(MACWater3DCudaBackend* b, MACWater3D& sim, std::vector<float>* phi, std::vector<float>* kappa,
                                 std::vector<float>* grad, float* buildMs, double* volumeM3, std::vector<float>* rawPhi) {
    if (b == nullptr || !b->healthy || !b->allocated || sim.params.twoPhase) return false;
    b->dx = sim.dx;
    takeParams(b, sim);
    b->openTop = sim.params.openTop;
    if (!syncEmitterBoundary(b, sim)) return false;
    if (!syncInflowSides(b, sim)) return false;
    launchRebuildSolids(b);
    if (b->binLiquidTotal + b->binAirTotal == 0 && b->particleCount > 0) {   // nothing binned yet (before the first step)
        if (!binParticles(b)) return false;
        b->deadPending = 0;
    }
    const bool curv = kappa != nullptr || grad != nullptr;
    if (!ensureLevelSetArrays(b, curv)) return false;
    float* raw = nullptr;
    if (rawPhi != nullptr && !allocArray(raw, (std::size_t)b->cellCount, "level set raw copy")) return false;
    W3D_CUDA_TRY(b, cudaEventRecord(b->events[0]));
    if (!buildSurfaceLevelSet(b, raw)) { freeArray(raw); return false; }
    W3D_CUDA_TRY(b, cudaEventRecord(b->events[1]));
    const int n = b->cellCount;
    if (curv) {
        tpLsCurvatureKernel<<<gridFor(n), kThreads>>>(b->d_lsPhi, b->d_solid, b->d_lsGx, b->d_lsGy, b->d_lsGz, b->d_lsKappa,
                                                      b->nx, b->ny, b->nz, 1.0f / b->dx);
    }
    if (volumeM3 != nullptr) {
        W3D_CUDA_TRY(b, cudaMemsetAsync(b->d_lsSum, 0, sizeof(double)));
        lsVolumeKernel<<<gridFor(n), kThreads>>>(b->d_lsPhi, b->d_solid, b->sdf ? b->d_cellOpen : nullptr, n, b->dx, b->d_lsSum);
    }
    W3D_CUDA_TRY(b, cudaDeviceSynchronize());
    if (buildMs != nullptr) {
        float ms = 0.0f;
        W3D_CUDA_TRY(b, cudaEventElapsedTime(&ms, b->events[0], b->events[1]));
        *buildMs = ms;
    }
    if (volumeM3 != nullptr) {
        double v = 0.0;
        W3D_CUDA_TRY(b, cudaMemcpy(&v, b->d_lsSum, sizeof(double), cudaMemcpyDeviceToHost));
        *volumeM3 = v * (double)b->dx * b->dx * b->dx;
    }
    if (phi != nullptr) {
        phi->resize((std::size_t)n);
        W3D_CUDA_TRY(b, cudaMemcpy(phi->data(), b->d_lsPhi, (std::size_t)n * sizeof(float), cudaMemcpyDeviceToHost));
    }
    if (kappa != nullptr) {
        kappa->resize((std::size_t)n);
        W3D_CUDA_TRY(b, cudaMemcpy(kappa->data(), b->d_lsKappa, (std::size_t)n * sizeof(float), cudaMemcpyDeviceToHost));
    }
    if (rawPhi != nullptr) {
        rawPhi->resize((std::size_t)n);
        const cudaError_t e = cudaMemcpy(rawPhi->data(), raw, (std::size_t)n * sizeof(float), cudaMemcpyDeviceToHost);
        freeArray(raw);
        if (e != cudaSuccess) return false;
    }
    if (grad != nullptr) {
        std::vector<float> gx((std::size_t)n), gy((std::size_t)n), gz((std::size_t)n);
        W3D_CUDA_TRY(b, cudaMemcpy(gx.data(), b->d_lsGx, (std::size_t)n * sizeof(float), cudaMemcpyDeviceToHost));
        W3D_CUDA_TRY(b, cudaMemcpy(gy.data(), b->d_lsGy, (std::size_t)n * sizeof(float), cudaMemcpyDeviceToHost));
        W3D_CUDA_TRY(b, cudaMemcpy(gz.data(), b->d_lsGz, (std::size_t)n * sizeof(float), cudaMemcpyDeviceToHost));
        grad->resize((std::size_t)n * 3);
        for (int c = 0; c < n; ++c) { (*grad)[3 * c] = gx[c]; (*grad)[3 * c + 1] = gy[c]; (*grad)[3 * c + 2] = gz[c]; }
    }
    return true;
}
