#pragma once
// Subgrid turbulence model (2026-11-29): MACWater3D::Params::subgridModel, explicit, after the viscosity solve and
// before the projection.  Off by default: nothing in this file runs then.  Included by water3d_cuda_backend.cu after
// its helpers (idxU3D ..., decode3, allocArray, gridFor, DeviceStats).
//
//   nu_t = (C dx)^2 D(g),   g = grad u at the cell centre,   S = (g + g^T) / 2,
//   1 WALE (Nicoud & Ducros 1999; Ducros, Nicoud & Poinsot 1998, eqs. 3.1 and 5.2), C = 0.5:
//     D = (Sd:Sd)^(3/2) / ((S:S)^(5/2) + (Sd:Sd)^(5/4)),   Sd = (g g + (g g)^T) / 2 - tr(g g) I / 3;
//   2 sigma (Baya Toda et al. 2010, eq. 2.3; Nicoud et al. 2011), C = 1.5:
//     D = s3 (s1 - s2)(s2 - s3) / s1^2,   s1 >= s2 >= s3 the singular values of g (square roots of the eigenvalues of
//     g^T g, from the characteristic cubic in closed form, double precision);
// then u += dt div(2 nu_t S) on the MAC faces: the full stress tensor, normal stresses at the cell centres, shear
// stresses on the cell edges with the mean nu_t of the four cells around the edge (all three components from the same
// field).  nu_t is set in a cell only when the cell and its six neighbours are water (liquid, not solid) and its six
// faces are whole (no SDF solid cuts it); elsewhere it is 0 (next to walls and plates the grid's velocity mixes the
// walls' mirror values; a resolved wall layer gives about 0 there anyway: pure shear gives exactly 0 in both).  A face is changed
// only when both its cells are water and the face is whole.  nu_t dt / dx^2 is held at or below
// Params::subgridMaxCfl (explicit diffusion is stable below 1/6; counted in the statistics).

__device__ __forceinline__ bool sgsWater(const uint8_t* liquid, const uint8_t* solid, int c) { return liquid[c] != 0 && solid[c] == 0; }
__device__ __forceinline__ float sgsWarpSum(float v) { for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o); return v; }
__device__ __forceinline__ float sgsWarpMax(float v) { for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o)); return v; }

// nu_t per cell (m^2/s) and the step's statistics (largest value, sum and count over the cells where the model is on,
// cells held at the cap; one atomic per warp).
__global__ void subgridNuKernel(const float* u, const float* v, const float* w, const uint8_t* liquid, const uint8_t* solid,
                                const float* openU, const float* openV, const float* openW, int nx, int ny, int nz,
                                float dx, int model, float cm, float nuCap, float* nu, DeviceStats* st) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = nx * ny * nz;
    float nut = 0.0f, clamped = 0.0f, active = 0.0f;
    if (idx < n) {
        int i, j, k;
        decode3(idx, nx, ny, i, j, k);
        const int sy = nx, sz = nx * ny;
        bool on = i >= 1 && j >= 1 && k >= 1 && i < nx - 1 && j < ny - 1 && k < nz - 1;
        if (on) on = sgsWater(liquid, solid, idx) && sgsWater(liquid, solid, idx - 1) && sgsWater(liquid, solid, idx + 1) &&
                     sgsWater(liquid, solid, idx - sy) && sgsWater(liquid, solid, idx + sy) &&
                     sgsWater(liquid, solid, idx - sz) && sgsWater(liquid, solid, idx + sz);
        if (on && openU != nullptr)
            on = openU[idxU3D(i, j, k, nx, ny)] > 0.999f && openU[idxU3D(i + 1, j, k, nx, ny)] > 0.999f &&
                 openV[idxV3D(i, j, k, nx, ny)] > 0.999f && openV[idxV3D(i, j + 1, k, nx, ny)] > 0.999f &&
                 openW[idxW3D(i, j, k, nx, ny)] > 0.999f && openW[idxW3D(i, j, k + 1, nx, ny)] > 0.999f;
        if (on) {
            const float inv = 1.0f / dx, half = 0.5f * inv;
            auto Uc = [&](int a, int b, int c) { return 0.5f * (u[idxU3D(a, b, c, nx, ny)] + u[idxU3D(a + 1, b, c, nx, ny)]); };
            auto Vc = [&](int a, int b, int c) { return 0.5f * (v[idxV3D(a, b, c, nx, ny)] + v[idxV3D(a, b + 1, c, nx, ny)]); };
            auto Wc = [&](int a, int b, int c) { return 0.5f * (w[idxW3D(a, b, c, nx, ny)] + w[idxW3D(a, b, c + 1, nx, ny)]); };
            float g[3][3];   // g[a][b] = d u_a / d x_b at the cell centre
            g[0][0] = (u[idxU3D(i + 1, j, k, nx, ny)] - u[idxU3D(i, j, k, nx, ny)]) * inv;
            g[1][1] = (v[idxV3D(i, j + 1, k, nx, ny)] - v[idxV3D(i, j, k, nx, ny)]) * inv;
            g[2][2] = (w[idxW3D(i, j, k + 1, nx, ny)] - w[idxW3D(i, j, k, nx, ny)]) * inv;
            g[0][1] = (Uc(i, j + 1, k) - Uc(i, j - 1, k)) * half;
            g[0][2] = (Uc(i, j, k + 1) - Uc(i, j, k - 1)) * half;
            g[1][0] = (Vc(i + 1, j, k) - Vc(i - 1, j, k)) * half;
            g[1][2] = (Vc(i, j, k + 1) - Vc(i, j, k - 1)) * half;
            g[2][0] = (Wc(i + 1, j, k) - Wc(i - 1, j, k)) * half;
            g[2][1] = (Wc(i, j + 1, k) - Wc(i, j - 1, k)) * half;
            double D = 0.0;   // the model's operator, 1/s
            if (model == 1) {   // WALE
                float g2[3][3];
                for (int a = 0; a < 3; ++a)
                    for (int b = 0; b < 3; ++b) g2[a][b] = g[a][0] * g[0][b] + g[a][1] * g[1][b] + g[a][2] * g[2][b];
                const float tr3 = (g2[0][0] + g2[1][1] + g2[2][2]) * (1.0f / 3.0f);
                float ss = 0.0f, dd = 0.0f;
                for (int a = 0; a < 3; ++a)
                    for (int b = 0; b < 3; ++b) {
                        const float s = 0.5f * (g[a][b] + g[b][a]);
                        const float d = 0.5f * (g2[a][b] + g2[b][a]) - (a == b ? tr3 : 0.0f);
                        ss += s * s;
                        dd += d * d;
                    }
                const double num = (double)dd * sqrt((double)dd);                                              // (Sd:Sd)^(3/2)
                const double den = (double)ss * (double)ss * sqrt((double)ss) + (double)dd * sqrt(sqrt((double)dd));   // (S:S)^(5/2) + (Sd:Sd)^(5/4)
                D = den > 1.0e-300 ? num / den : 0.0;
            } else if (model == 2) {   // sigma: the eigenvalues of G = g^T g (symmetric, >= 0) in closed form
                double G[3][3];
                for (int a = 0; a < 3; ++a)
                    for (int b = 0; b < 3; ++b)
                        G[a][b] = (double)g[0][a] * g[0][b] + (double)g[1][a] * g[1][b] + (double)g[2][a] * g[2][b];
                const double q = (G[0][0] + G[1][1] + G[2][2]) / 3.0;
                const double p1 = G[0][1] * G[0][1] + G[0][2] * G[0][2] + G[1][2] * G[1][2];
                const double p2 = (G[0][0] - q) * (G[0][0] - q) + (G[1][1] - q) * (G[1][1] - q) + (G[2][2] - q) * (G[2][2] - q) + 2.0 * p1;
                double l1 = q, l2 = q, l3 = q;   // l1 >= l2 >= l3
                if (p2 > 1.0e-30 * (q * q + 1.0e-300)) {
                    const double p = sqrt(p2 / 6.0);
                    double B[3][3];
                    for (int a = 0; a < 3; ++a)
                        for (int b = 0; b < 3; ++b) B[a][b] = (G[a][b] - (a == b ? q : 0.0)) / p;
                    double r = 0.5 * (B[0][0] * (B[1][1] * B[2][2] - B[1][2] * B[2][1]) - B[0][1] * (B[1][0] * B[2][2] - B[1][2] * B[2][0]) +
                                      B[0][2] * (B[1][0] * B[2][1] - B[1][1] * B[2][0]));
                    r = r < -1.0 ? -1.0 : (r > 1.0 ? 1.0 : r);
                    const double phi = acos(r) / 3.0;
                    l1 = q + 2.0 * p * cos(phi);
                    l3 = q + 2.0 * p * cos(phi + 2.0943951023931957);   // + 2 pi / 3
                    l2 = 3.0 * q - l1 - l3;
                }
                const double s1 = sqrt(l1 > 0.0 ? l1 : 0.0), s2 = sqrt(l2 > 0.0 ? l2 : 0.0), s3 = sqrt(l3 > 0.0 ? l3 : 0.0);
                D = s1 > 1.0e-150 ? s3 * (s1 - s2) * (s2 - s3) / (s1 * s1) : 0.0;
                if (D < 0.0) D = 0.0;   // rounding when two singular values coincide
            }
            const double l = (double)cm * (double)dx;
            nut = (float)(l * l * D);
            if (nut > nuCap) { nut = nuCap; clamped = 1.0f; }
            active = 1.0f;
        }
        nu[idx] = nut;
    }
    const float sMax = sgsWarpMax(nut), sSum = sgsWarpSum(nut), sAct = sgsWarpSum(active), sCl = sgsWarpSum(clamped);
    if ((threadIdx.x & 31) == 0 && sAct > 0.0f) {
        atomicMax(reinterpret_cast<int*>(&st->sgsNuMax), __float_as_int(sMax));   // non-negative floats order as ints
        atomicAdd(&st->sgsNuSum, (double)sSum);
        atomicAdd(&st->sgsCells, (int)(sAct + 0.5f));
        if (sCl > 0.0f) atomicAdd(&st->sgsClamped, (int)(sCl + 0.5f));
    }
}

// x component of dt div(2 nu_t S) on the u faces (into du).
__global__ void subgridForceUKernel(const float* u, const float* v, const float* w, const float* nu, const uint8_t* liquid,
                                    const uint8_t* solid, const float* openU, int nx, int ny, int nz, float dx, float dt, float* du) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (nx + 1) * ny * nz) return;
    const int i = idx % (nx + 1), r = idx / (nx + 1), j = r % ny, k = r / ny;
    float f = 0.0f;
    if (i >= 1 && i <= nx - 1 && j >= 1 && j <= ny - 2 && k >= 1 && k <= nz - 2 &&
        sgsWater(liquid, solid, idxCell3D(i - 1, j, k, nx, ny)) && sgsWater(liquid, solid, idxCell3D(i, j, k, nx, ny)) &&
        (openU == nullptr || openU[idx] > 0.999f)) {
        const float inv = 1.0f / dx;
        auto N = [&](int a, int b, int c) { return nu[idxCell3D(a, b, c, nx, ny)]; };
        const float txxR = 2.0f * N(i, j, k) * (u[idxU3D(i + 1, j, k, nx, ny)] - u[idx]) * inv;
        const float txxL = 2.0f * N(i - 1, j, k) * (u[idx] - u[idxU3D(i - 1, j, k, nx, ny)]) * inv;
        auto txy = [&](int jj) {   // edge x = i dx, y = jj dx, z = (k + 1/2) dx
            const float ne = 0.25f * (N(i - 1, jj - 1, k) + N(i, jj - 1, k) + N(i - 1, jj, k) + N(i, jj, k));
            return ne == 0.0f ? 0.0f : ne * ((u[idxU3D(i, jj, k, nx, ny)] - u[idxU3D(i, jj - 1, k, nx, ny)]) +
                                             (v[idxV3D(i, jj, k, nx, ny)] - v[idxV3D(i - 1, jj, k, nx, ny)])) * inv;
        };
        auto txz = [&](int kk) {   // edge x = i dx, y = (j + 1/2) dx, z = kk dx
            const float ne = 0.25f * (N(i - 1, j, kk - 1) + N(i, j, kk - 1) + N(i - 1, j, kk) + N(i, j, kk));
            return ne == 0.0f ? 0.0f : ne * ((u[idxU3D(i, j, kk, nx, ny)] - u[idxU3D(i, j, kk - 1, nx, ny)]) +
                                             (w[idxW3D(i, j, kk, nx, ny)] - w[idxW3D(i - 1, j, kk, nx, ny)])) * inv;
        };
        f = ((txxR - txxL) + (txy(j + 1) - txy(j)) + (txz(k + 1) - txz(k))) * inv;
    }
    du[idx] = dt * f;
}

// y component on the v faces (into dv).
__global__ void subgridForceVKernel(const float* u, const float* v, const float* w, const float* nu, const uint8_t* liquid,
                                    const uint8_t* solid, const float* openV, int nx, int ny, int nz, float dx, float dt, float* dv) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * (ny + 1) * nz) return;
    const int i = idx % nx, r = idx / nx, j = r % (ny + 1), k = r / (ny + 1);
    float f = 0.0f;
    if (j >= 1 && j <= ny - 1 && i >= 1 && i <= nx - 2 && k >= 1 && k <= nz - 2 &&
        sgsWater(liquid, solid, idxCell3D(i, j - 1, k, nx, ny)) && sgsWater(liquid, solid, idxCell3D(i, j, k, nx, ny)) &&
        (openV == nullptr || openV[idx] > 0.999f)) {
        const float inv = 1.0f / dx;
        auto N = [&](int a, int b, int c) { return nu[idxCell3D(a, b, c, nx, ny)]; };
        const float tyyT = 2.0f * N(i, j, k) * (v[idxV3D(i, j + 1, k, nx, ny)] - v[idx]) * inv;
        const float tyyB = 2.0f * N(i, j - 1, k) * (v[idx] - v[idxV3D(i, j - 1, k, nx, ny)]) * inv;
        auto txy = [&](int ii) {   // edge x = ii dx, y = j dx, z = (k + 1/2) dx
            const float ne = 0.25f * (N(ii - 1, j - 1, k) + N(ii, j - 1, k) + N(ii - 1, j, k) + N(ii, j, k));
            return ne == 0.0f ? 0.0f : ne * ((u[idxU3D(ii, j, k, nx, ny)] - u[idxU3D(ii, j - 1, k, nx, ny)]) +
                                             (v[idxV3D(ii, j, k, nx, ny)] - v[idxV3D(ii - 1, j, k, nx, ny)])) * inv;
        };
        auto tyz = [&](int kk) {   // edge x = (i + 1/2) dx, y = j dx, z = kk dx
            const float ne = 0.25f * (N(i, j - 1, kk - 1) + N(i, j, kk - 1) + N(i, j - 1, kk) + N(i, j, kk));
            return ne == 0.0f ? 0.0f : ne * ((v[idxV3D(i, j, kk, nx, ny)] - v[idxV3D(i, j, kk - 1, nx, ny)]) +
                                             (w[idxW3D(i, j, kk, nx, ny)] - w[idxW3D(i, j - 1, kk, nx, ny)])) * inv;
        };
        f = ((tyyT - tyyB) + (txy(i + 1) - txy(i)) + (tyz(k + 1) - tyz(k))) * inv;
    }
    dv[idx] = dt * f;
}

// z component on the w faces (into dw).
__global__ void subgridForceWKernel(const float* u, const float* v, const float* w, const float* nu, const uint8_t* liquid,
                                    const uint8_t* solid, const float* openW, int nx, int ny, int nz, float dx, float dt, float* dw) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny * (nz + 1)) return;
    const int i = idx % nx, r = idx / nx, j = r % ny, k = r / ny;
    float f = 0.0f;
    if (k >= 1 && k <= nz - 1 && i >= 1 && i <= nx - 2 && j >= 1 && j <= ny - 2 &&
        sgsWater(liquid, solid, idxCell3D(i, j, k - 1, nx, ny)) && sgsWater(liquid, solid, idxCell3D(i, j, k, nx, ny)) &&
        (openW == nullptr || openW[idx] > 0.999f)) {
        const float inv = 1.0f / dx;
        auto N = [&](int a, int b, int c) { return nu[idxCell3D(a, b, c, nx, ny)]; };
        const float tzzF = 2.0f * N(i, j, k) * (w[idxW3D(i, j, k + 1, nx, ny)] - w[idx]) * inv;
        const float tzzB = 2.0f * N(i, j, k - 1) * (w[idx] - w[idxW3D(i, j, k - 1, nx, ny)]) * inv;
        auto txz = [&](int ii) {   // edge x = ii dx, y = (j + 1/2) dx, z = k dx
            const float ne = 0.25f * (N(ii - 1, j, k - 1) + N(ii, j, k - 1) + N(ii - 1, j, k) + N(ii, j, k));
            return ne == 0.0f ? 0.0f : ne * ((u[idxU3D(ii, j, k, nx, ny)] - u[idxU3D(ii, j, k - 1, nx, ny)]) +
                                             (w[idxW3D(ii, j, k, nx, ny)] - w[idxW3D(ii - 1, j, k, nx, ny)])) * inv;
        };
        auto tyz = [&](int jj) {   // edge x = (i + 1/2) dx, y = jj dx, z = k dx
            const float ne = 0.25f * (N(i, jj - 1, k - 1) + N(i, jj, k - 1) + N(i, jj - 1, k) + N(i, jj, k));
            return ne == 0.0f ? 0.0f : ne * ((v[idxV3D(i, jj, k, nx, ny)] - v[idxV3D(i, jj, k - 1, nx, ny)]) +
                                             (w[idxW3D(i, jj, k, nx, ny)] - w[idxW3D(i, jj - 1, k, nx, ny)])) * inv;
        };
        f = ((tzzF - tzzB) + (txz(i + 1) - txz(i)) + (tyz(j + 1) - tyz(j))) * inv;
    }
    dw[idx] = dt * f;
}

__global__ void subgridAddKernel(float* q, const float* dq, int count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) q[idx] += dq[idx];
}

// One application per step (single phase).  The statistics land in the step's DeviceStats (copied back with it).
bool water3dCudaSubgridStep(MACWater3DCudaBackend* b) {
    const int n = b->nx * b->ny * b->nz;
    if (b->d_sgsNu == nullptr || b->sgsCells != n) {
        if (!allocArray(b->d_sgsNu, (std::size_t)n, "subgrid nu") || !allocArray(b->d_sgsDU, (std::size_t)b->uCount, "subgrid du") ||
            !allocArray(b->d_sgsDV, (std::size_t)b->vCount, "subgrid dv") || !allocArray(b->d_sgsDW, (std::size_t)b->wCount, "subgrid dw"))
            return false;
        b->sgsCells = n;
    }
    const int model = b->params.subgridModel;
    const float cm = b->params.subgridConstant > 0.0f ? b->params.subgridConstant : (model == 2 ? 1.5f : 0.5f);   // published constants
    const float cap = b->params.subgridMaxCfl * b->dx * b->dx / std::max(b->dt, 1.0e-9f);
    const float* oU = b->sdf ? b->d_faceOpenU : nullptr;
    const float* oV = b->sdf ? b->d_faceOpenV : nullptr;
    const float* oW = b->sdf ? b->d_faceOpenW : nullptr;
    subgridNuKernel<<<gridFor(n), kThreads>>>(b->d_u, b->d_v, b->d_w, b->d_liquid, b->d_solid, oU, oV, oW, b->nx, b->ny, b->nz,
                                               b->dx, model, cm, cap, b->d_sgsNu, b->d_stats);
    subgridForceUKernel<<<gridFor(b->uCount), kThreads>>>(b->d_u, b->d_v, b->d_w, b->d_sgsNu, b->d_liquid, b->d_solid, oU,
                                                          b->nx, b->ny, b->nz, b->dx, b->dt, b->d_sgsDU);
    subgridForceVKernel<<<gridFor(b->vCount), kThreads>>>(b->d_u, b->d_v, b->d_w, b->d_sgsNu, b->d_liquid, b->d_solid, oV,
                                                          b->nx, b->ny, b->nz, b->dx, b->dt, b->d_sgsDV);
    subgridForceWKernel<<<gridFor(b->wCount), kThreads>>>(b->d_u, b->d_v, b->d_w, b->d_sgsNu, b->d_liquid, b->d_solid, oW,
                                                          b->nx, b->ny, b->nz, b->dx, b->dt, b->d_sgsDW);
    subgridAddKernel<<<gridFor(b->uCount), kThreads>>>(b->d_u, b->d_sgsDU, b->uCount);
    subgridAddKernel<<<gridFor(b->vCount), kThreads>>>(b->d_v, b->d_sgsDV, b->vCount);
    subgridAddKernel<<<gridFor(b->wCount), kThreads>>>(b->d_w, b->d_sgsDW, b->wCount);
    return true;   // launch errors surface at the step's own error check
}
