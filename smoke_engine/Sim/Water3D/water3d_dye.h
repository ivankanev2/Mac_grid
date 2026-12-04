#pragma once
// Dye field (2026-11-27): MACWater3D's dye members on the host (cell types, inlet layout, bookkeeping, the CPU
// step, the display image).  Included once by mac_water3d.cpp after the backend classes.  The scheme and the
// per-cell rules: water3d_dye_core.h (shared with the card, water3d_cuda_dye.cuh).  Since 2026-11-28 the default
// scheme carries the dye as tracer particles (dyeSeedTracers, stepDyeTracersCpu, dyeDepositHost below); the grid
// step (stepDyeCpu) is the comparison scheme.
#include "water3d_dye_core.h"

#include <atomic>
#include <chrono>
#include <cmath>

static_assert(water3d_dye::kChannels == MACWater3D::kDyeChannels, "the dye's channel count: water3d_dye_core.h and mac_water3d.h");

namespace water3d_dye_host {
constexpr int K = water3d_dye::kChannels;   // colour channels per dye cell
inline water3d_dye::Grid gridOf(const MACWater3D& s) {
    water3d_dye::Grid g;
    g.nx = s.nx; g.ny = s.ny; g.nz = s.nz; g.dx = s.dx;
    g.f = s.dyeFactorClamped();
    g.fx = s.nx * g.f; g.fy = s.ny * g.f; g.fz = s.nz * g.f;
    g.h = s.dx / (float)g.f;
    return g;
}
// Runs body(begin, end) over [0, n) in chunks on the solver's worker pool.
template <typename Body>
inline void parallelRange(long long n, Body&& body) {
    const int chunks = (int)std::min<long long>(256, std::max<long long>(1, n / 16384));
    const long long per = (n + chunks - 1) / chunks;
    auto run = [&](int b, int e) {
        for (int c = b; c < e; ++c) {
            const long long lo = (long long)c * per, hi = std::min(n, lo + per);
            if (lo < hi) body(lo, hi);
        }
    };
    if (sharedChunkWorkerPool().maxWorkers() > 1 && chunks > 1) sharedChunkWorkerPool().parallelFor(chunks, 1, run);
    else run(0, chunks);
}
}  // namespace water3d_dye_host

double MACWater3D::dyeMegabytes() const {
    const double cells = (double)dyeCellCount();
    const double faces = (double)(nx + 1) * ny * nz + (double)nx * (ny + 1) * nz + (double)nx * ny * (nz + 1);
    if (dyeTracersOn())   // the counted field, the cell types, three velocity fields, the inlet layout, the tracer store
        return (cells * (kDyeChannels * 4.0 + 1.0) + faces * 3.0 * 4.0 + (double)dyeNy() * dyeNz() * kDyeChannels * 4.0) / (1024.0 * 1024.0) + dyeTracerStoreMB;
    return (cells * (3.0 * kDyeChannels * 4.0 + 1.0) + faces * 4.0 + (double)dyeNy() * dyeNz() * kDyeChannels * 4.0) / (1024.0 * 1024.0);
}

void MACWater3D::clearDye() {
    std::fill(dyeC.begin(), dyeC.end(), 0.0f);
    for (int ch = 0; ch < kDyeChannels; ++ch) { dyeEmitted[ch] = dyeLeft[ch] = 0.0; dyeTracersIn[ch] = dyeTracersOut[ch] = dyeTracersLost[ch] = 0; }
    dyeSteps = 0;
    dyeHostStale = false;
    dyeReloadDevice = true;
    // the tracers too (the seeding's phases stay: they belong to the inflow, not to the dye)
    dyeTr.clear(); dyeTrNew.clear();
    dyeTracersDropped = 0;
    dyeTracersPushed = 0;
    dyeTracerSlots = 0;
    dyeGridStale = false;
    dyeTrHostStale = false;
}

long long MACWater3D::dyeTracerCapacity() const {
    const long long m = dyeTracersPerAxisClamped();
    return (long long)((double)dyeFluidCells * (double)(m * m * m) * 1.15) + 65536;
}

// The water's box in cells and which of its walls are closed, for the tracers' mirrored copy of the velocity
// (water3d_dye::mirroredFace): the inlet's wall and the outlet are not mirrored, nor an open top.
water3d_dye::WallBox MACWater3D::dyeWallBox() const {
    water3d_dye::WallBox b;
    const int bt = effectiveBorderThickness();
    b.lo[0] = b.lo[1] = b.lo[2] = bt;
    b.hi[0] = nx - bt; b.hi[1] = ny - bt; b.hi[2] = nz - bt;
    for (int a = 0; a < 3; ++a) b.mirror[a][0] = b.mirror[a][1] = 1;
    if (dyeIn > 0) { b.inletLow = 1; if (dyeWallsBefore) b.mirror[0][0] = 0; }   // closed part mirrored, inflow faces copied (2026-12-03)
    if (dyeOut > 0) { b.mirror[0][1] = 0; b.outletHigh = dyeWallsBefore ? 0 : 1; }
    if (params.openTop) { b.mirror[1][1] = 0; b.hi[1] = ny; }
    return b;
}

void MACWater3D::dyeTracerBox(float lo[3], float hi[3]) const {
    const float bt = (float)effectiveBorderThickness() * dx;
    lo[0] = lo[1] = lo[2] = bt;
    hi[0] = (float)nx * dx - bt; hi[1] = (float)ny * dx - bt; hi[2] = (float)nz * dx - bt;
    if (params.openTop) hi[1] = (float)ny * dx;
}

void MACWater3D::dyeTracersStepDone(long long born, const long long gone[3], long long slots, double storeMB) {
    const double vol = std::pow((double)dyeTracerSpacing(), 3.0);
    long long in[kDyeChannels] = {};
    for (long long q = 0; q < born && (std::size_t)(4 * q + 3) < dyeTrNew.size(); ++q) ++in[water3d_dye::tracerChannel(dyeTrNew[(std::size_t)(4 * q + 3)])];
    dyeTracersDropped += (long long)(dyeTrNew.size() / 4) - born;
    for (int ch = 0; ch < kDyeChannels; ++ch) {
        dyeTracersIn[ch] += in[ch]; dyeTracersOut[ch] += gone[ch];
        dyeEmitted[ch] += (double)in[ch] * vol; dyeLeft[ch] += (double)gone[ch] * vol;
    }
    dyeTracerSlots = slots;
    dyeTracerStoreMB = storeMB;
    dyePrevField = true;
    dyeTrNew.clear();
}

// The step's new tracers, on the host for both backends (a few ten thousand): a lattice of columns of the tracer
// spacing s over the inlet face; each column counts the water that has come in through its place (inlet face
// velocity x dt) and gives one tracer per s of it, where the layout has dye, placed where that water now is
// (x = inlet plane + what came in since) at a random place inside the column's s x s square (so no lattice shows in
// the counts).  The columns start out of step with each other (a random first phase).
void MACWater3D::dyeSeedTracers(float stepDt) {
    dyeTrNew.clear();
    // plan step 62 (2026-12-01): the dye sources inside the water (empty by default: nothing here runs), after the inlet's
    struct SourcesAfter {
        MACWater3D& w;
        float dt;
        ~SourcesAfter() {
            if (w.dyeSources.empty()) return;
            const float s = w.dyeTracerSpacing();
            const double perTracer = (double)s * s * s;
            for (DyeSource& d : w.dyeSources) {
                if (!d.enabled || !(d.rate > 0.0) || !d.openAt(w.dyeSeedTimeMid)) continue;
                d.carry += d.rate * (double)dt / perTracer;
                while (d.carry >= 1.0) {
                    d.carry -= 1.0;
                    const uint32_t sr = d.serial++;
                    for (int a = 0; a < 3; ++a)
                        w.dyeTrNew.push_back(d.lo[a] + (d.hi[a] - d.lo[a]) * water3d_dye::hash01(d.seed, 3u * sr + (uint32_t)a));
                    w.dyeTrNew.push_back((float)std::clamp(d.colour, 0, kDyeChannels - 1));
                }
            }
        }
    } sourcesAfter{*this, stepDt};
    if (dyeIn <= 0 || dyeInlet.empty()) return;
    const water3d_dye::Grid g = water3d_dye_host::gridOf(*this);
    const int m = dyeTracersPerAxisClamped();
    const float s = g.h / (float)m;
    const int cy = g.fy * m, cz = g.fz * m;
    if (dyeSeedPhase.size() != (std::size_t)cy * cz) {
        dyeSeedPhase.resize((std::size_t)cy * cz);
        dyeSeedSerial.assign((std::size_t)cy * cz, 0u);
        for (std::size_t c = 0; c < dyeSeedPhase.size(); ++c) dyeSeedPhase[c] = s * water3d_dye::hash01((uint32_t)c, 0x51ED270Bu);
    }
    dyeInletSpeed.assign((std::size_t)ny * nz, 0.0f);
    for (std::size_t q = 0; q < emitterBC.faceIndex.size() && q < emitterBC.faceAxis.size() && q < emitterBC.faceValue.size(); ++q) {
        if (emitterBC.faceAxis[q] != 0 || !(emitterBC.faceValue[q] > 0.0f)) continue;
        const int idx = emitterBC.faceIndex[q];
        if (idx % (nx + 1) != dyeIn) continue;
        const int r = idx / (nx + 1);
        if (r >= 0 && (std::size_t)r < dyeInletSpeed.size()) dyeInletSpeed[(std::size_t)r] = emitterBC.faceValue[q];
    }
    const float xIn = (float)dyeIn * dx;
    for (int kk = 0; kk < cz; ++kk)
        for (int jj = 0; jj < cy; ++jj) {
            const int j = jj / m, k = kk / m;
            const float uin = dyeInletSpeed[(std::size_t)(j / g.f) + (std::size_t)ny * (std::size_t)(k / g.f)];
            if (!(uin > 0.0f)) continue;
            const std::size_t col = (std::size_t)jj + (std::size_t)cy * kk;
            float ph = dyeSeedPhase[col] + uin * stepDt;
            const float* lay = &dyeInlet[(std::size_t)kDyeChannels * ((std::size_t)j + (std::size_t)g.fy * k)];
            int colour = -1;   // the layout's colour here (the strongest channel; none: no tracer)
            for (int ch = 0; ch < kDyeChannels; ++ch) if (lay[ch] > 0.0f && (colour < 0 || lay[ch] > lay[colour])) colour = ch;
            while (ph >= s) {
                ph -= s;
                const uint32_t serial = dyeSeedSerial[col]++;
                if (colour < 0) continue;
                dyeTrNew.push_back(xIn + ph);
                dyeTrNew.push_back(((float)jj + water3d_dye::hash01((uint32_t)col, 2u * serial + 1u)) * s);
                dyeTrNew.push_back(((float)kk + water3d_dye::hash01((uint32_t)col, 2u * serial + 2u)) * s);
                dyeTrNew.push_back((float)colour);
            }
            dyeSeedPhase[col] = ph;
        }
}

// The tracers' step on the host (the CPU backend, or when the card cannot take it).
void MACWater3D::stepDyeTracersCpu(float stepDt) {
    if (dyeU.size() != u.size() || dyeV.size() != v.size() || dyeW.size() != w.size() || dyeFlags.empty()) {
        // no field this step (e.g. the first step of an empty start: no water, no projection): the step's new tracers are
        // not born; counted as dropped so that the books close (born = in + dropped; plan step 62, 2026-12-01)
        dyeTracersDropped += (long long)(dyeTrNew.size() / 4);
        dyeTrNew.clear();
        return;
    }
    const auto wall0 = std::chrono::steady_clock::now();
    const water3d_dye::Grid g = water3d_dye_host::gridOf(*this);
    applyEmitterFaces(dyeU, dyeV, dyeW);   // the inlet's prescribed velocity (the solve sees them as a source)
    const int df = dyeTracerInterp != 0 ? 1 : 0;
    const bool flux = dyeFluxForm && sdfSolidsPresent && uFaceOpen.size() == u.size() && vFaceOpen.size() == v.size() && wFaceOpen.size() == w.size();
    if (df || flux) {   // the tracers' copy: velocity x open face fraction (the volume flux), and the wall cells'
                        // faces the mirror image of the water beside the wall (water3d_dye::mirroredFace)
        water3d_dye::WallBox wb = dyeWallBox();
        if (!df) for (int a = 0; a < 3; ++a) { wb.mirror[a][0] = wb.mirror[a][1] = 0; wb.inletLow = 0; wb.outletHigh = 0; }
        if (flux && (dyeOpenSdf != sdfVersion || dyeOpenU.size() != u.size())) {   // the solver's own coefficients (1 whole, 0 closed), once per solid change
            dyeOpenU.resize(u.size()); dyeOpenV.resize(v.size()); dyeOpenW.resize(w.size());
            for (std::size_t q = 0; q < u.size(); ++q) dyeOpenU[q] = water3d_internal::faceOpenCoeff(uFaceOpen[q]);
            for (std::size_t q = 0; q < v.size(); ++q) dyeOpenV[q] = water3d_internal::faceOpenCoeff(vFaceOpen[q]);
            for (std::size_t q = 0; q < w.size(); ++q) dyeOpenW[q] = water3d_internal::faceOpenCoeff(wFaceOpen[q]);
            dyeOpenSdf = sdfVersion;
        }
        const float *ou = flux ? dyeOpenU.data() : nullptr, *ov = flux ? dyeOpenV.data() : nullptr, *ow = flux ? dyeOpenW.data() : nullptr;
        dyeUm = dyeU; dyeVm = dyeV; dyeWm = dyeW;   // unmirrored copies to read from
        const float *su = dyeUm.data(), *sv = dyeVm.data(), *sw = dyeWm.data();
        float *du = dyeU.data(), *dv = dyeV.data(), *dw = dyeW.data();
        water3d_dye_host::parallelRange((long long)nz + 1, [&](long long k0, long long k1) {
            for (long long k = k0; k < k1; ++k) {
                if (k < nz)
                    for (int j = 0; j < ny; ++j)
                        for (int i = 0; i <= nx; ++i) du[idxU(i, j, (int)k)] = water3d_dye::mirroredFace(wb, su, ou, 0, nx + 1, ny, i, j, (int)k);
                if (k < nz)
                    for (int j = 0; j <= ny; ++j)
                        for (int i = 0; i < nx; ++i) dv[idxV(i, j, (int)k)] = water3d_dye::mirroredFace(wb, sv, ov, 1, nx, ny + 1, i, j, (int)k);
                for (int j = 0; j < ny; ++j)
                    for (int i = 0; i < nx; ++i) dw[idxW(i, j, (int)k)] = water3d_dye::mirroredFace(wb, sw, ow, 2, nx, ny, i, j, (int)k);
            }
        });
    }
    if (!dyePrevField || dyeU0.size() != dyeU.size() || dyeV0.size() != dyeV.size() || dyeW0.size() != dyeW.size()) { dyeU0 = dyeU; dyeV0 = dyeV; dyeW0 = dyeW; }
    dyeUm.resize(dyeU.size()); dyeVm.resize(dyeV.size()); dyeWm.resize(dyeW.size());
    for (std::size_t q = 0; q < dyeU.size(); ++q) dyeUm[q] = 0.5f * (dyeU0[q] + dyeU[q]);
    for (std::size_t q = 0; q < dyeV.size(); ++q) dyeVm[q] = 0.5f * (dyeV0[q] + dyeV[q]);
    for (std::size_t q = 0; q < dyeW.size(); ++q) dyeWm[q] = 0.5f * (dyeW0[q] + dyeW[q]);
    water3d_dye::TracerBox box;
    dyeTracerBox(box.lo, box.hi);
    box.legacy = dyeWallsBefore ? 1 : 0;
    const bool sdfOn = sdfSolidsPresent && solidPhiNode.size() == (std::size_t)(nx + 1) * (ny + 1) * (nz + 1);
    const float* phiN = sdfOn ? solidPhiNode.data() : nullptr;
    const long long n = (long long)(dyeTr.size() / 4);
    std::atomic<long long> goneAll[kDyeChannels];
    for (auto& a : goneAll) a = 0;
    std::atomic<long long> lostAll[kDyeChannels];   // dyeFreeSurface: tracers that left the water
    for (auto& a : lostAll) a = 0;
    const uint8_t* liquidMask = (dyeFreeSurface && liquid.size() == (std::size_t)nx * ny * nz) ? liquid.data() : nullptr;
    std::atomic<long long> pushedAll{0};
    float* tr = dyeTr.data();
    const uint8_t* fl = dyeFlags.data();
    const float *U0 = dyeU0.data(), *V0 = dyeV0.data(), *W0 = dyeW0.data(), *Um = dyeUm.data(), *Vm = dyeVm.data(), *Wm = dyeWm.data();
    const uint8_t* nearC = (sdfOn && dyeNear.size() == (std::size_t)nx * ny * nz) ? dyeNear.data() : nullptr;
    const float band = std::max(0.0f, dyeWallBandCells) * dx;
    const float depth = flux ? std::max(0.0f, dyeSolidDepthCells) * dx : 0.0f;
    water3d_dye_host::parallelRange(n, [&](long long a, long long b) {
        long long gl[kDyeChannels] = {}, ls[kDyeChannels] = {};
        long long pushed = 0;
        for (long long id = a; id < b; ++id) {
            float* p = tr + 4 * id;
            if (p[3] < 0.0f) continue;
            const int r = water3d_dye::moveTracer(g, U0, V0, W0, Um, Vm, Wm, fl, phiN, nearC, band, df, depth, box, stepDt, p, liquidMask);
            if (r == 1) { ++gl[water3d_dye::tracerChannel(p[3])]; p[3] = -1.0f; }
            else if (r == 2) ++pushed;
            else if (r == 3) { ++ls[water3d_dye::tracerChannel(p[3])]; p[3] = -1.0f; }
        }
        for (int ch = 0; ch < kDyeChannels; ++ch) { goneAll[ch] += gl[ch]; lostAll[ch] += ls[ch]; }
        pushedAll += pushed;
    });
    dyeTracersPushed += pushedAll.load();
    std::size_t keep = 0;   // the ones that left give their place up
    for (std::size_t q = 0; q + 3 < dyeTr.size(); q += 4) {
        if (dyeTr[q + 3] < 0.0f) continue;
        if (keep != q) { dyeTr[keep] = dyeTr[q]; dyeTr[keep + 1] = dyeTr[q + 1]; dyeTr[keep + 2] = dyeTr[q + 2]; dyeTr[keep + 3] = dyeTr[q + 3]; }
        keep += 4;
    }
    dyeTr.resize(keep);
    const long long room = dyeTracerCapacity() - (long long)(keep / 4);
    const long long born = std::max<long long>(0, std::min<long long>((long long)(dyeTrNew.size() / 4), room));
    dyeTr.insert(dyeTr.end(), dyeTrNew.begin(), dyeTrNew.begin() + (std::ptrdiff_t)(4 * born));
    dyeU0.swap(dyeU); dyeV0.swap(dyeV); dyeW0.swap(dyeW);   // this step's field is the next step's "before"
    long long gone[kDyeChannels];
    for (int ch = 0; ch < kDyeChannels; ++ch) { gone[ch] = goneAll[ch].load(); dyeTracersLost[ch] += lostAll[ch].load(); }
    dyeTracersStepDone(born, gone, (long long)(dyeTr.size() / 4), (double)dyeTr.capacity() * 4.0 / (1024.0 * 1024.0));
    dyeGridStale = true;
    dyeLastStepMs = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - wall0).count();
}

// The dye grid counted from the host's tracers (the CPU backend).
void MACWater3D::dyeDepositHost() {
    const water3d_dye::Grid g = water3d_dye_host::gridOf(*this);
    std::fill(dyeC.begin(), dyeC.end(), 0.0f);
    const int m = dyeTracersPerAxisClamped();
    const float wgt = 1.0f / (float)(m * m * m);
    const int tent = dyeDepositTent ? 1 : 0;
    for (std::size_t q = 0; q + 3 < dyeTr.size(); q += 4) {
        if (dyeTr[q + 3] < 0.0f) continue;
        long long ids[8];
        float wts[8];
        const int count = water3d_dye::tracerShares(g, dyeFlags.data(), &dyeTr[q], tent, ids, wts);
        const int ch = water3d_dye::tracerChannel(dyeTr[q + 3]);
        for (int a = 0; a < count; ++a)
            if (wts[a] > 0.0f && (std::size_t)(kDyeChannels * ids[a] + ch) < dyeC.size()) dyeC[(std::size_t)(kDyeChannels * ids[a] + ch)] += wgt * wts[a];
    }
    // cells next to a wall or cut by a solid: over the share of the tent (or of the cell) that is water
    const std::vector<float>& norm = tent ? dyeNormTent : dyeNormOwn;
    for (std::size_t q = 0; q < dyeNormCell.size() && q < norm.size(); ++q) {
        const std::size_t id = (std::size_t)dyeNormCell[q];
        for (int ch = 0; ch < kDyeChannels; ++ch)
            if (kDyeChannels * id + ch < dyeC.size()) dyeC[kDyeChannels * id + ch] *= norm[q];
    }
    dyeGridStale = false;
    dyeDepositTentNow = tent;
}

// Test (Water3DRun --dye-fill, 2026-11-28): every dye cell of the water gets its full share of tracers of one
// colour at once (tracers per axis ^ 3 on a jittered lattice, only where the point lies in the water), so the
// whole channel is dyed from the start.  Carried by a divergence-free velocity the count then has to stay 1
// everywhere: what builds up or thins out, and where, is the tracers' own transport error.
void MACWater3D::dyeFillTracers(int channel) {
    if (!dyeTracersOn()) return;
    dyeEnsureGeometry();
    if (dyeTrHostStale) (void)dyeTracers();
    const water3d_dye::Grid g = water3d_dye_host::gridOf(*this);
    const int m = dyeTracersPerAxisClamped();
    const float s = g.h / (float)m;
    water3d_dye::TracerBox box;
    dyeTracerBox(box.lo, box.hi);
    const bool sdfOn = sdfSolidsPresent && solidPhiNode.size() == (std::size_t)(nx + 1) * (ny + 1) * (nz + 1);
    const float colour = (float)std::min(kDyeChannels - 1, std::max(0, channel));
    dyeTr.clear();
    long long added[kDyeChannels] = {};
    for (int k = 0; k < g.fz * m; ++k)
        for (int j = 0; j < g.fy * m; ++j)
            for (int i = 0; i < g.fx * m; ++i) {
                const uint32_t key = (uint32_t)i + 7919u * ((uint32_t)j + 104729u * (uint32_t)k);
                const float x = ((float)i + water3d_dye::hash01(key, 11u)) * s, y = ((float)j + water3d_dye::hash01(key, 12u)) * s, z = ((float)k + water3d_dye::hash01(key, 13u)) * s;
                if (x <= box.lo[0] || x >= box.hi[0] || y <= box.lo[1] || y >= box.hi[1] || z <= box.lo[2] || z >= box.hi[2]) continue;
                const int ci = std::min(nx - 1, (int)(x / dx)), cj = std::min(ny - 1, (int)(y / dx)), ck = std::min(nz - 1, (int)(z / dx));
                if (staticSolidAt(ci, cj, ck)) continue;
                // outside the solids; with the volume flux also the layer inside their surface the tracers may sit in
                if (sdfOn && solidPhiAt(x, y, z, nullptr, nullptr, nullptr) < (dyeFluxForm ? -std::max(0.0f, dyeSolidDepthCells) * dx : 0.02f * dx)) continue;
                dyeTr.push_back(x); dyeTr.push_back(y); dyeTr.push_back(z); dyeTr.push_back(colour);
                ++added[(int)colour];
            }
    const double vol = std::pow((double)dyeTracerSpacing(), 3.0);
    for (int ch = 0; ch < kDyeChannels; ++ch) {
        dyeTracersIn[ch] = added[ch]; dyeTracersOut[ch] = 0; dyeTracersLost[ch] = 0;
        dyeEmitted[ch] = (double)added[ch] * vol; dyeLeft[ch] = 0.0;
    }
    dyeTracerSlots = (long long)(dyeTr.size() / 4);
    dyeTracersPushed = 0;
    dyeTrHostStale = false;
    dyeHostStale = false;
    dyeGridStale = true;
    dyeReloadDevice = true;   // the card takes the host's tracers at its next dye step
    dyePrevField = false;
}

// Display (the viewer's dye volume, 2026-11-28): the counted dye as 4 bytes per dye cell, index as dyeField():
// red, green, white x 127.5 (so 2 x the full value fits) and 255 where the cell is water, all 0 where it is not.
// A texture filter that divides the colours by the fourth byte then averages over the water cells only, so the dye
// is not dimmed next to a wall or a plate.  The host path (the CPU backend, or no OpenGL interop on the card).
void MACWater3D::dyeDisplayVolume(std::vector<uint8_t>& rgba) {
    rgba.clear();
    const std::vector<float>& c = dyeField();
    if (dyeFlags.empty() || c.size() != (std::size_t)kDyeChannels * dyeFlags.size()) return;
    rgba.assign(4 * dyeFlags.size(), 0);
    const float* cp = c.data();
    const uint8_t* fl = dyeFlags.data();
    uint8_t* out = rgba.data();
    water3d_dye_host::parallelRange((long long)dyeFlags.size(), [&](long long a, long long b) {
        for (long long id = a; id < b; ++id) {
            if (fl[id] != water3d_dye::kFluid) continue;
            for (int ch = 0; ch < 3; ++ch) {
                const float v = ch < kDyeChannels ? cp[kDyeChannels * id + ch] * 127.5f : 0.0f;
                out[4 * id + ch] = (uint8_t)(v <= 0.0f ? 0.0f : (v >= 255.0f ? 255.0f : v + 0.5f));
            }
            out[4 * id + 3] = 255;
        }
    });
}

void MACWater3D::dyeEnsureGeometry() {
    const water3d_dye::Grid g = water3d_dye_host::gridOf(*this);
    const long long n = (long long)g.fx * g.fy * g.fz;
    const bool realloc = dyeFactorNow != g.f || (long long)dyeC.size() != kDyeChannels * n || dyeSchemeNow != (dyeTracersOn() ? 1 : 0) ||
                         dyeTracersPerAxisNow != dyeTracersPerAxisClamped();
    if (realloc) {
        dyeSchemeNow = dyeTracersOn() ? 1 : 0;
        dyeTracersPerAxisNow = dyeTracersPerAxisClamped();
        dyeTr.clear(); dyeTrNew.clear(); dyeSeedPhase.clear(); dyeSeedSerial.clear();
        for (int ch = 0; ch < kDyeChannels; ++ch) dyeTracersIn[ch] = dyeTracersOut[ch] = dyeTracersLost[ch] = 0;
        dyeTracersDropped = 0; dyeTracerSlots = 0; dyeTracerStoreMB = 0.0;
        dyeGridStale = false; dyePrevField = false; dyeTrHostStale = false;
        dyeC.assign((std::size_t)(kDyeChannels * n), 0.0f);
        dyeHat.clear(); dyeNew.clear();
        dyeHat.shrink_to_fit(); dyeNew.shrink_to_fit();
        dyeFlags.clear();
        dyeInlet.assign((std::size_t)(kDyeChannels * g.fy * g.fz), 0.0f);
        ++dyeInletVersion;
        dyeFactorNow = g.f;
        dyeGeomSdf = 0xFFFFFFFFu;
        dyeInflowKey.clear();
        for (int ch = 0; ch < kDyeChannels; ++ch) dyeEmitted[ch] = dyeLeft[ch] = 0.0;
        dyeSteps = 0;
        dyeHostStale = false;
        dyeReloadDevice = true;
    }
    // The inlet: the x faces of the emitters on the low wall (i <= the wall thickness) with inflow.
    const int bt = effectiveBorderThickness();
    std::vector<int> key;
    int inPlane = 0;
    for (std::size_t q = 0; q < emitterBC.faceIndex.size() && q < emitterBC.faceAxis.size() && q < emitterBC.faceValue.size(); ++q) {
        if (emitterBC.faceAxis[q] != 0 || !(emitterBC.faceValue[q] > 0.0f)) continue;
        const int idx = emitterBC.faceIndex[q];
        const int i = idx % (nx + 1), r = idx / (nx + 1);
        if (i < 1 || i > bt) continue;
        key.push_back(r);   // j + ny k
        inPlane = i;
    }
    std::sort(key.begin(), key.end());
    key.erase(std::unique(key.begin(), key.end()), key.end());
    const int outPlane = params.outletPlusX ? nx - bt : 0;
    const int newIn = key.empty() ? 0 : inPlane;
    if (!realloc && !dyeFlags.empty() && key == dyeInflowKey && dyeGeomSdf == sdfVersion && outPlane == dyeOut && newIn == dyeIn &&
        dyeWallBandBuilt == dyeWallBandCells && dyeFluxFormBuilt == (dyeFluxForm ? 1 : 0)) return;
    dyeInflowKey = key;
    dyeGeomSdf = sdfVersion;
    dyeIn = newIn;
    dyeOut = outPlane;
    std::vector<uint8_t> inletColumn((std::size_t)ny * nz, 0);
    for (int r : key) if (r >= 0 && (std::size_t)r < inletColumn.size()) inletColumn[(std::size_t)r] = 1;
    dyeFlags.assign((std::size_t)n, water3d_dye::kSolid);
    const bool sdfOn = sdfSolidsPresent && solidPhiNode.size() == (std::size_t)(nx + 1) * (ny + 1) * (nz + 1);
    const bool tracers = dyeTracersOn();
    // Tracer scheme (2026-11-28): a dye cell is water when part of it is (not only when its centre is), and its
    // count is divided by the part of the cell, or of its tent, that lies in the water the tracers can be in: the
    // box between the inlet and the outlet planes, outside the voxel solids and the SDF solids.  Sampled 4 times
    // per dye cell and axis; only cells next to a wall or a solid need it (the rest are whole: 1).
    water3d_dye::TracerBox tbox;
    dyeTracerBox(tbox.lo, tbox.hi);
    // with the volume flux (dyeFluxForm) the tracers also fill the cut cells' part inside an SDF solid, at the same
    // density: the count of a cell a plate cuts is then whole and is not divided by its open share
    const bool porous = dyeFluxForm && sdfOn;
    auto waterAt = [&](float x, float y, float z) -> bool {
        if (x < tbox.lo[0] || x > tbox.hi[0] || y < tbox.lo[1] || y > tbox.hi[1] || z < tbox.lo[2] || z > tbox.hi[2]) return false;
        const int ci = std::min(nx - 1, std::max(0, (int)(x / dx))), cj = std::min(ny - 1, std::max(0, (int)(y / dx))), ck = std::min(nz - 1, std::max(0, (int)(z / dx)));
        if (staticSolidAt(ci, cj, ck)) return false;   // a voxel solid inside the box
        return porous || !(sdfOn && solidPhiAt(x, y, z, nullptr, nullptr, nullptr) < 0.0f);
    };
    // water cells with a wall, a voxel solid or the inlet / outlet plane within one cell: their dye cells are sampled
    std::vector<uint8_t> nearStatic((std::size_t)nx * ny * nz, 0);
    if (tracers) {
        water3d_dye_host::parallelRange((long long)nz, [&](long long k0, long long k1) {
            for (long long k = k0; k < k1; ++k)
                for (int j = 0; j < ny; ++j)
                    for (int i = 0; i < nx; ++i) {
                        bool near = false;
                        for (int c = -1; c <= 1 && !near; ++c)
                            for (int b = -1; b <= 1 && !near; ++b)
                                for (int a = -1; a <= 1 && !near; ++a) {
                                    const int ii = i + a, jj = j + b, kk = (int)k + c;
                                    near = ii < 0 || jj < 0 || kk < 0 || ii >= nx || jj >= ny || kk >= nz || staticSolidAt(ii, jj, kk) ||
                                           (dyeIn > 0 && ii < dyeIn) || (dyeOut > 0 && ii >= dyeOut);
                                }
                        nearStatic[(std::size_t)i + (std::size_t)nx * ((std::size_t)j + (std::size_t)ny * (std::size_t)k)] = near ? 1 : 0;
                    }
        });
    }
    std::vector<float> openTent, openOwn;   // per dye cell: the share of its tent / of the cell in the water (tracer scheme)
    if (tracers) { openTent.assign((std::size_t)n, 1.0f); openOwn.assign((std::size_t)n, 1.0f); }
    water3d_dye_host::parallelRange((long long)g.fz, [&](long long k0, long long k1) {
        for (long long k = k0; k < k1; ++k)
            for (int j = 0; j < g.fy; ++j)
                for (int i = 0; i < g.fx; ++i) {
                    const int ci = i / g.f, cj = j / g.f, ck = (int)k / g.f;
                    const std::size_t id = (std::size_t)i + (std::size_t)g.fx * ((std::size_t)j + (std::size_t)g.fy * (std::size_t)k);
                    const float cx = ((float)i + 0.5f) * g.h, cy = ((float)j + 0.5f) * g.h, cz = ((float)k + 0.5f) * g.h;
                    uint8_t t;
                    if (dyeIn > 0 && ci < dyeIn && inletColumn[(std::size_t)cj + (std::size_t)ny * ck]) t = water3d_dye::kInlet;
                    else if (dyeOut > 0 && ci >= dyeOut && cj >= bt && ck >= bt && ck < nz - bt && (params.openTop || cj < ny - bt)) t = water3d_dye::kOutlet;
                    else if (staticSolidAt(ci, cj, ck)) t = water3d_dye::kSolid;
                    else if (!tracers) {   // the grid scheme: by the cell's centre, as on 2026-11-27
                        t = (sdfOn && solidPhiAt(cx, cy, cz, nullptr, nullptr, nullptr) < 0.0f) ? water3d_dye::kSolid : water3d_dye::kFluid;
                    } else {
                        t = water3d_dye::kFluid;
                        const float phiC = sdfOn ? solidPhiAt(cx, cy, cz, nullptr, nullptr, nullptr) : 1.0e9f;
                        if (phiC < -2.0f * g.h) {
                            t = water3d_dye::kSolid;   // deep in a solid: no point of its tent is water
                            openTent[id] = openOwn[id] = 0.0f;
                        } else if (nearStatic[(std::size_t)ci + (std::size_t)nx * ((std::size_t)cj + (std::size_t)ny * (std::size_t)ck)] || (!porous && phiC < 2.0f * g.h)) {
                            // 8 x 8 x 8 points over the tent's support (two dye cells wide), the inner 4 x 4 x 4 the cell itself
                            double tent = 0.0;
                            int own = 0;
                            for (int c = 0; c < 8; ++c)
                                for (int b = 0; b < 8; ++b)
                                    for (int a = 0; a < 8; ++a) {
                                        const float sa = ((float)a + 0.5f) * 0.25f - 1.0f, sb = ((float)b + 0.5f) * 0.25f - 1.0f, sc = ((float)c + 0.5f) * 0.25f - 1.0f;
                                        if (!waterAt(cx + sa * g.h, cy + sb * g.h, cz + sc * g.h)) continue;
                                        tent += (double)((1.0f - std::fabs(sa)) * (1.0f - std::fabs(sb)) * (1.0f - std::fabs(sc)));
                                        if (a >= 2 && a < 6 && b >= 2 && b < 6 && c >= 2 && c < 6) ++own;
                                    }
                            const float shareTent = (float)(tent / 64.0), shareOwn = (float)own / 64.0f;
                            openTent[id] = shareTent; openOwn[id] = shareOwn;
                            // under an eighth of a tent, or no water in the cell itself: no value of its own (the dye
                            // there is counted through the tents of its neighbours)
                            if (own == 0 || shareTent < 0.125f) t = water3d_dye::kSolid;
                        }
                        if (porous && t == water3d_dye::kFluid && phiC < 0.87f * g.h) {
                            // a cell a solid may cut: water when one of 4 x 4 x 4 points of the cell is outside the solid
                            bool any = phiC >= 0.0f;
                            for (int c = 0; c < 4 && !any; ++c)
                                for (int b = 0; b < 4 && !any; ++b)
                                    for (int a = 0; a < 4 && !any; ++a)
                                        any = solidPhiAt(cx + (((float)a + 0.5f) * 0.25f - 0.5f) * g.h, cy + (((float)b + 0.5f) * 0.25f - 0.5f) * g.h,
                                                         cz + (((float)c + 0.5f) * 0.25f - 0.5f) * g.h, nullptr, nullptr, nullptr) >= 0.0f;
                            if (!any) { t = water3d_dye::kSolid; openTent[id] = openOwn[id] = 0.0f; }
                        }
                    }
                    dyeFlags[id] = t;
                }
    });
    ++dyeFlagsVersion;
    long long open = 0;
    for (const uint8_t t : dyeFlags) open += t == water3d_dye::kFluid ? 1 : 0;
    dyeFluidCells = open;
    // the cells whose count is divided by less than 1, and the water cells next to an SDF solid (tracerVelocity)
    dyeNormCell.clear(); dyeNormTent.clear(); dyeNormOwn.clear();
    dyeNear.clear();
    if (tracers) {
        for (std::size_t id = 0; id < (std::size_t)n; ++id) {
            if (dyeFlags[id] != water3d_dye::kFluid || (openTent[id] > 0.9995f && openOwn[id] > 0.9995f)) continue;
            dyeNormCell.push_back((int)id);
            dyeNormTent.push_back(1.0f / std::max(0.125f, openTent[id]));
            dyeNormOwn.push_back(1.0f / std::max(1.0f / 64.0f, openOwn[id]));
        }
        if (sdfOn) {
            const float band = std::max(0.0f, dyeWallBandCells) * dx;
            dyeNear.assign((std::size_t)nx * ny * nz, 0);
            const std::size_t sx = (std::size_t)nx + 1, sxy = sx * ((std::size_t)ny + 1);
            for (int k = 0; k < nz; ++k)
                for (int j = 0; j < ny; ++j)
                    for (int i = 0; i < nx; ++i) {
                        float lowest = 1.0e30f;
                        for (int c = 0; c < 8; ++c)
                            lowest = std::min(lowest, solidPhiNode[(std::size_t)(i + (c & 1)) + sx * (std::size_t)(j + ((c >> 1) & 1)) + sxy * (std::size_t)(k + ((c >> 2) & 1))]);
                        // a point of the cell is nearer than the band (or than the push-out's gap) only if a node is
                        dyeNear[(std::size_t)i + (std::size_t)nx * ((std::size_t)j + (std::size_t)ny * (std::size_t)k)] = lowest < std::max(band, 0.02f * dx) ? 1 : 0;
                    }
        }
    }
    dyeWallBandBuilt = dyeWallBandCells;
    dyeFluxFormBuilt = dyeFluxForm ? 1 : 0;
    ++dyeNormVersion;
    dyeGridStale = dyeGridStale || tracers;   // the count is made again with the new cells
}

void MACWater3D::dyeUpdateInlet(double t) {
    const water3d_dye::Grid g = water3d_dye_host::gridOf(*this);
    std::vector<float> next((std::size_t)(kDyeChannels * g.fy * g.fz), 0.0f);
    for (const InkPort& p : dyePorts) {
        if (!p.openAt(t)) continue;
        const int ch = p.colour < 0 ? 0 : (p.colour >= kDyeChannels ? kDyeChannels - 1 : p.colour);
        const int j0 = std::max(0, (int)std::floor(p.lo[1] / g.h - 0.5f)), j1 = std::min(g.fy - 1, (int)std::ceil(p.hi[1] / g.h));
        const int k0 = std::max(0, (int)std::floor(p.lo[2] / g.h - 0.5f)), k1 = std::min(g.fz - 1, (int)std::ceil(p.hi[2] / g.h));
        for (int k = k0; k <= k1; ++k)
            for (int j = j0; j <= j1; ++j) {
                const float y = ((float)j + 0.5f) * g.h, z = ((float)k + 0.5f) * g.h;
                if (p.covers(1, 2, y, z)) next[(std::size_t)(kDyeChannels * (j + g.fy * k) + ch)] = 1.0f;   // the rectangle, or the ellipse in it (round)
            }
    }
    if (next != dyeInlet) { dyeInlet.swap(next); ++dyeInletVersion; }
}

void MACWater3D::stepDyeCpu(float stepDt) {
    if (dyeU.size() != u.size() || dyeV.size() != v.size() || dyeW.size() != w.size() || dyeFlags.empty()) return;
    const auto wall0 = std::chrono::steady_clock::now();
    const water3d_dye::Grid g = water3d_dye_host::gridOf(*this);
    const long long n = (long long)g.fx * g.fy * g.fz;
    dyeHat.resize((std::size_t)(kDyeChannels * n));
    dyeNew.resize((std::size_t)(kDyeChannels * n));
    applyEmitterFaces(dyeU, dyeV, dyeW);   // the inlet's prescribed velocity (the solve sees them as a source)
    const int iFront = dyeOut > 0 ? dyeOut * g.f - 1 : 0;
    float* c = dyeC.data();
    float* hat = dyeHat.data();
    float* nw = dyeNew.data();
    const uint8_t* fl = dyeFlags.data();
    const float* in = dyeInlet.data();
    const float *U = dyeU.data(), *V = dyeV.data(), *W = dyeW.data();
    water3d_dye_host::parallelRange(n, [&](long long a, long long b) {
        for (long long id = a; id < b; ++id) water3d_dye::boundaryCell(g, id, fl, in, iFront, c);
    });
    double sin[kDyeChannels] = {}, sout[kDyeChannels] = {};
    for (int jk = 0; jk < g.fy * g.fz; ++jk) {
        double a[kDyeChannels], o[kDyeChannels];
        water3d_dye::planeFlux(g, jk, U, c, fl, in, dyeIn, dyeOut, stepDt, a, o);
        for (int ch = 0; ch < kDyeChannels; ++ch) { sin[ch] += a[ch]; sout[ch] += o[ch]; }
    }
    water3d_dye_host::parallelRange(n, [&](long long a, long long b) {
        for (long long id = a; id < b; ++id) water3d_dye::forwardCell(g, id, U, V, W, c, fl, stepDt, hat);
    });
    if (dyeMacCormack) {   // the comparison switch
        water3d_dye_host::parallelRange(n, [&](long long a, long long b) {
            for (long long id = a; id < b; ++id) water3d_dye::correctCell(g, id, U, V, W, c, hat, fl, stepDt, 1, nw);
        });
        dyeC.swap(dyeNew);
    } else {
        dyeC.swap(dyeHat);   // plain semi-Lagrangian: the new field is hat
    }
    for (int ch = 0; ch < kDyeChannels; ++ch) { dyeEmitted[ch] += sin[ch]; dyeLeft[ch] += sout[ch]; }
    dyeLastStepMs = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - wall0).count();
}

void MACWater3D::stepDye(double t0, double t1) {
    dyeEnsureGeometry();
    dyeUpdateInlet(0.5 * (t0 + t1));
    const float stepDt = (float)(t1 - t0);
    dyeSeedTimeMid = 0.5 * (t0 + t1);   // the sources' clock (plan step 62)
    if (dyeTracersOn()) dyeSeedTracers(stepDt);
    MACWater3DBackend* backend = activeBackend();
    if (backend == nullptr || !backend->dyeStep(*this, stepDt)) {
        if (dyeTracersOn() && dyeTrHostStale && backend != nullptr && backend->dyeTracersDownload(*this)) dyeTrHostStale = false;
        if (dyeHostStale) dyeField();
        if (dyeTracersOn()) stepDyeTracersCpu(stepDt);
        else stepDyeCpu(stepDt);
        dyeReloadDevice = true;   // the host holds the newer field now
    }
    ++dyeSteps;
}

const std::vector<float>& MACWater3D::dyeField() {
    if (dyeHostStale && isCudaEnabled()) {
        if (MACWater3DBackend* backend = activeBackend()) {
            if (backend->dyeDownload(*this)) dyeHostStale = false;
        }
    }
    // the host's own tracers (CPU backend): counted again when they moved or the kind of count changed (on the card
    // the count is made there: dyeGridStale is false and dyeDepositTentNow -1)
    if (dyeTracersOn() && !dyeHostStale && !dyeC.empty() && (dyeGridStale || (dyeDepositTentNow >= 0 && dyeDepositTentNow != (dyeDepositTent ? 1 : 0)))) dyeDepositHost();
    return dyeC;
}

void MACWater3D::dyeTotals(double inside[3], float lo[3], float hi[3], float* sumHi) {
    for (int ch = 0; ch < kDyeChannels; ++ch) { inside[ch] = 0.0; lo[ch] = hi[ch] = 0.0f; }
    float sumDummy = 0.0f;
    float& sh = sumHi != nullptr ? *sumHi : sumDummy;
    sh = 0.0f;
    if (dyeFlags.empty()) return;
    // tracers: the dye inside is the tracers inside x the water each stands for (exact; the counted field leaves
    // out the few in cut cells whose centre is in a plate)
    auto tracerInside = [&]() {
        if (!dyeTracersOn()) return;
        const double vol = std::pow((double)dyeTracerSpacing(), 3.0);
        for (int ch = 0; ch < kDyeChannels; ++ch) inside[ch] = (double)(dyeTracersIn[ch] - dyeTracersOut[ch] - dyeTracersLost[ch]) * vol;
    };
    if (dyeHostStale && isCudaEnabled()) {
        if (MACWater3DBackend* backend = activeBackend())
            if (backend->dyeTotals(*this, inside, lo, hi, &sh)) { tracerInside(); return; }
    }
    const std::vector<float>& c = dyeField();
    const water3d_dye::Grid g = water3d_dye_host::gridOf(*this);
    const double vol = (double)g.h * g.h * g.h;
    float mn[kDyeChannels], mx[kDyeChannels];
    for (int ch = 0; ch < kDyeChannels; ++ch) { mn[ch] = 1.0e30f; mx[ch] = -1.0e30f; }
    for (std::size_t id = 0; id < dyeFlags.size() && kDyeChannels * id + kDyeChannels - 1 < c.size(); ++id) {
        if (dyeFlags[id] != water3d_dye::kFluid) continue;
        float sum = 0.0f;
        for (int ch = 0; ch < kDyeChannels; ++ch) {
            const float a = c[kDyeChannels * id + ch];
            inside[ch] += (double)a * vol;
            mn[ch] = std::min(mn[ch], a);
            mx[ch] = std::max(mx[ch], a);
            sum += a;
        }
        sh = std::max(sh, sum);
    }
    for (int ch = 0; ch < kDyeChannels; ++ch) { lo[ch] = mn[ch] <= mx[ch] ? mn[ch] : 0.0f; hi[ch] = mn[ch] <= mx[ch] ? mx[ch] : 0.0f; }
    tracerInside();
}

void MACWater3D::dyeSlabImage(float zLo, float zHi, std::vector<float>& out) {
    out.clear();
    if (dyeFlags.empty()) return;
    if (dyeHostStale && isCudaEnabled()) {
        if (MACWater3DBackend* backend = activeBackend())
            if (backend->dyeSlab(*this, zLo, zHi, out)) return;
    }
    const std::vector<float>& c = dyeField();
    const water3d_dye::Grid g = water3d_dye_host::gridOf(*this);
    const std::size_t per = (std::size_t)kDyeChannels + 1;   // floats per pixel
    out.assign(per * g.fx * g.fy, 0.0f);
    const int k0 = std::max(0, (int)std::ceil(zLo / g.h - 0.5f)), k1 = std::min(g.fz - 1, (int)std::floor(zHi / g.h - 0.5f));
    for (int j = 0; j < g.fy; ++j)
        for (int i = 0; i < g.fx; ++i) {
            double s[kDyeChannels] = {};
            int open = 0, all = 0;
            for (int k = k0; k <= k1; ++k) {
                const std::size_t id = (std::size_t)i + (std::size_t)g.fx * ((std::size_t)j + (std::size_t)g.fy * k);
                ++all;
                if (dyeFlags[id] != water3d_dye::kFluid) continue;
                for (int ch = 0; ch < kDyeChannels; ++ch) s[ch] += c[kDyeChannels * id + ch];
                ++open;
            }
            float* o = &out[per * (i + (std::size_t)g.fx * j)];
            for (int ch = 0; ch < kDyeChannels; ++ch) o[ch] = open > 0 ? (float)(s[ch] / open) : 0.0f;
            o[kDyeChannels] = all > 0 ? (float)open / (float)all : 0.0f;
        }
}

// Tracer scheme: the tracers on the host, 4 floats each (x, y, z in grid metres, the colour channel 0 | 1 | 2), for
// writing them out.  On the card they are downloaded (16 bytes each); the card keeps its own.
const std::vector<float>& MACWater3D::dyeTracers() {
    if (dyeTracersOn() && dyeTrHostStale && isCudaEnabled())
        if (MACWater3DBackend* backend = activeBackend())
            if (backend->dyeTracersDownload(*this)) dyeTrHostStale = false;
    return dyeTr;
}
