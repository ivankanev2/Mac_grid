// Value files of the rig (plan step 15 for the rig, 2026-11-30) and the liquid surface field (plan step 47).
// Included once by tools/water3d_rig_run.h (itself included by tools/water3d_run.cpp after its options and helpers).
//
//   build/Water3DRun --scene rig ... --truth LIST [--truth-every N] [--surface-factor F --surface-radius S --surface-kernel S]
//
// LIST: faces,centres,pressure,flags,grid,params,surface (or all).  The files go to OUT/truth/ in the format of the
// channel's value files (tools/water3d_truth.h, reports/step15-ground-truth-2026-11-26.md): run.json, frames.jsonl,
// grid/ (once: sdf_node, sdf_cell, open_u/v/w, open_cell, solid_NN_name.obj), frames/NNNNNN/ (u, v, w, div_target, vel_cc,
// pressure, flags, surface).  ink / dye are not written in the rig path (refused).
//
// Nothing here changes the run: the writer reads the solver's arrays after a frame's steps (syncHostAll on the card) and
// the particles.  The only switch on the solver is MACWater3D::keepProjectedField (a copy of the projected faces per step,
// the step itself unchanged, plus the projection's cell types and target divergence since 2026-11-30), set for any grid part.
//
// The surface (frames/NNNNNN/surface.npy): the free surface of the frame's liquid particles as a signed distance-like
// field on a grid F times finer than the solver's (F = 2: 1 mm voxels at 2 mm cells), after Zhu & Bridson (2005,
// "Animating sand as a fluid", section 4.1): at a voxel centre x, over the liquid particles x_i closer than the kernel
// radius R, the weights w_i = (1 - |x - x_i|^2 / R^2)^3 give the weighted mean position x_bar, and
// phi(x) = |x - x_bar| - r (negative in the water).  r and R are in particle spacings s = dx / ppc^(1/3) (1 mm at 2 mm
// cells, 8 per cell).  Defaults R = 4 s, r = 1.0 s: a flat surface of a jittered particle lattice comes out within 0.05 mm
// of its true height (calibration in reports/rig-fill-2026-11-30.md; R = 2.5 s needs r = 0.65 s, R = 3 s r = 0.78 s).  The
// kernel R is the reconstruction's smoothing length: features finer than about R are averaged out (R = 2.5 s left a
// 1 mm crinkle of the particles' disorder on every surface).  It is built from the particles alone: no further smoothing,
// no solids (a renderer extends it into the walls; at rest the zero level ends about 0.6 mm short of a wall, where the
// particles stop); a single sparse layer of particles (gaps up to about R) gives one sheet about 2 r thick instead of
// beads.  Values clamped to +- 3 voxels (float16, metres).

#pragma once

#include "tools/water3d_secondary.h"   // the look-only bubbles, foam and drops (2026-11-30), written with the surface
#include "tools/water3d_secondary_full.h"   // their full form (2026-12-01): drops left out of the surface, secondary_full.npy

#include <thread>

namespace rigtruth {

using truth::J;

// Zhu & Bridson surface field over the voxels of a grid of fnx x fny x fnz voxels of size h (voxel (i, j, k) centred at
// ((i + 0.5) h, ...) in grid metres).  pos: x, y, z per particle (grid metres).  phi: [k][j][i], x fastest.
inline void buildSurface(const std::vector<float>& pos, int fnx, int fny, int fnz, double h, double R, double r, double band,
                         std::vector<float>& phi, int threads) {
    const std::size_t nv = (std::size_t)fnx * fny * fnz;
    const std::size_t np = pos.size() / 3;
    phi.assign(nv, (float)band);
    if (np == 0) return;
    // particles by voxel (counting sort)
    std::vector<uint32_t> start(nv + 1, 0), order(np);
    std::vector<uint32_t> cellOf(np);
    for (std::size_t q = 0; q < np; ++q) {
        const int i = std::clamp((int)std::floor(pos[3 * q] / h), 0, fnx - 1);
        const int j = std::clamp((int)std::floor(pos[3 * q + 1] / h), 0, fny - 1);
        const int k = std::clamp((int)std::floor(pos[3 * q + 2] / h), 0, fnz - 1);
        const std::size_t c = (std::size_t)i + (std::size_t)fnx * ((std::size_t)j + (std::size_t)fny * k);
        cellOf[q] = (uint32_t)c;
        ++start[c + 1];
    }
    for (std::size_t c = 0; c < nv; ++c) start[c + 1] += start[c];
    {
        std::vector<uint32_t> fill(start.begin(), start.end() - 1);
        for (std::size_t q = 0; q < np; ++q) order[fill[cellOf[q]]++] = (uint32_t)q;
    }
    const int m = (int)std::ceil(R / h);
    // voxels within m voxels (per axis) of an occupied one: separable dilation of the occupancy
    std::vector<uint8_t> near(nv, 0), tmp(nv, 0);
    for (std::size_t c = 0; c < nv; ++c) near[c] = start[c + 1] > start[c] ? 1 : 0;
    auto dilate = [&](int axis) {
        const int n = axis == 0 ? fnx : (axis == 1 ? fny : fnz);
        const std::size_t stride = axis == 0 ? 1 : (axis == 1 ? (std::size_t)fnx : (std::size_t)fnx * fny);
        std::fill(tmp.begin(), tmp.end(), 0);
        for (std::size_t c = 0; c < nv; ++c) {
            if (!near[c]) continue;
            const int a = axis == 0 ? (int)(c % fnx) : (axis == 1 ? (int)((c / fnx) % fny) : (int)(c / ((std::size_t)fnx * fny)));
            for (int d = std::max(0, a - m); d <= std::min(n - 1, a + m); ++d) tmp[c + (std::size_t)(d - a) * stride] = 1;
        }
        near.swap(tmp);
    };
    dilate(0); dilate(1); dilate(2);
    const double R2 = R * R;
    auto work = [&](int k0, int k1) {
        for (int k = k0; k < k1; ++k)
            for (int j = 0; j < fny; ++j)
                for (int i = 0; i < fnx; ++i) {
                    const std::size_t c = (std::size_t)i + (std::size_t)fnx * ((std::size_t)j + (std::size_t)fny * k);
                    if (!near[c]) continue;
                    const double x = (i + 0.5) * h, y = (j + 0.5) * h, z = (k + 0.5) * h;
                    double ws = 0.0, sx = 0.0, sy = 0.0, sz = 0.0;
                    for (int kk = std::max(0, k - m); kk <= std::min(fnz - 1, k + m); ++kk)
                        for (int jj = std::max(0, j - m); jj <= std::min(fny - 1, j + m); ++jj) {
                            const std::size_t row = (std::size_t)fnx * ((std::size_t)jj + (std::size_t)fny * kk);
                            const std::size_t a = start[row + std::max(0, i - m)], b = start[row + std::min(fnx - 1, i + m) + 1];
                            for (std::size_t t = a; t < b; ++t) {
                                const std::size_t q = order[t];
                                const double dx = pos[3 * q] - x, dy = pos[3 * q + 1] - y, dz = pos[3 * q + 2] - z;
                                const double d2 = dx * dx + dy * dy + dz * dz;
                                if (d2 >= R2) continue;
                                const double s = 1.0 - d2 / R2;
                                const double w = s * s * s;
                                ws += w; sx += w * pos[3 * q]; sy += w * pos[3 * q + 1]; sz += w * pos[3 * q + 2];
                            }
                        }
                    if (ws <= 0.0) continue;
                    const double ex = x - sx / ws, ey = y - sy / ws, ez = z - sz / ws;
                    phi[c] = (float)std::clamp(std::sqrt(ex * ex + ey * ey + ez * ez) - r, -band, band);
                }
    };
    const int nt = std::max(1, std::min(threads, fnz));
    std::vector<std::thread> pool;
    for (int t = 0; t < nt; ++t) pool.emplace_back(work, fnz * t / nt, fnz * (t + 1) / nt);
    for (std::thread& th : pool) th.join();
}

// --surface-ls 1 (2026-12-02, plan step 30): the surface field from the solver's own level set (MACWater3D::levelSetSnapshot,
// cell centres nx x ny x nz, spacing dx) on the voxels of a grid `factor` times finer (voxel centres ((i + 0.5) h, ...)),
// interpolated with a Catmull-Rom cubic (C1, exact at the cell centres: the same surface the solver's pressure sees on the
// segments between cell centres, smooth between them), clamped to +- band.  Then the water the level set does not resolve:
// a sphere of radius r around every given particle where the level set is positive (drops, sheets under a cell), as the
// solver keeps such water by its particles.  Returns the number of such particles.
inline long long surfaceFromLevelSet(const std::vector<float>& phiC, int nx, int ny, int nz, double dx, int factor, double band,
                                     const std::vector<float>& pos, double r, std::vector<float>& phi, int threads) {
    const int fnx = nx * factor, fny = ny * factor, fnz = nz * factor;
    const double h = dx / factor;
    phi.assign((std::size_t)fnx * fny * fnz, (float)band);
    auto C = [&](int i, int j, int k) {
        i = std::clamp(i, 0, nx - 1); j = std::clamp(j, 0, ny - 1); k = std::clamp(k, 0, nz - 1);
        return (double)phiC[(std::size_t)i + (std::size_t)nx * ((std::size_t)j + (std::size_t)ny * k)];
    };
    auto weights = [](double t, double w[4]) {
        const double t2 = t * t, t3 = t2 * t;
        w[0] = 0.5 * (-t3 + 2.0 * t2 - t);
        w[1] = 0.5 * (3.0 * t3 - 5.0 * t2 + 2.0);
        w[2] = 0.5 * (-3.0 * t3 + 4.0 * t2 + t);
        w[3] = 0.5 * (t3 - t2);
    };
    auto work = [&](int k0, int k1) {
        for (int fk = k0; fk < k1; ++fk) {
            const double uz = ((fk + 0.5) * h) / dx - 0.5;
            const int kb = (int)std::floor(uz);
            double wz[4];
            weights(uz - kb, wz);
            for (int fj = 0; fj < fny; ++fj) {
                const double uy = ((fj + 0.5) * h) / dx - 0.5;
                const int jb = (int)std::floor(uy);
                double wy[4];
                weights(uy - jb, wy);
                for (int fi = 0; fi < fnx; ++fi) {
                    const double ux = ((fi + 0.5) * h) / dx - 0.5;
                    const int ib = (int)std::floor(ux);
                    double wx[4];
                    weights(ux - ib, wx);
                    // only near the surface (any of the 8 nearest cell centres within 2.5 cells), else the nearest value
                    double near = 1.0e30;
                    for (int c = 0; c < 2; ++c) for (int b = 0; b < 2; ++b) for (int a = 0; a < 2; ++a) near = std::min(near, std::fabs(C(ib + a, jb + b, kb + c)));
                    double v;
                    if (near > 2.5 * dx) v = C(ib + (ux - ib > 0.5 ? 1 : 0), jb + (uy - jb > 0.5 ? 1 : 0), kb + (uz - kb > 0.5 ? 1 : 0));
                    else {
                        v = 0.0;
                        for (int c = 0; c < 4; ++c) {
                            double sy = 0.0;
                            for (int b = 0; b < 4; ++b) {
                                double sx = 0.0;
                                for (int a = 0; a < 4; ++a) sx += wx[a] * C(ib - 1 + a, jb - 1 + b, kb - 1 + c);
                                sy += wy[b] * sx;
                            }
                            v += wz[c] * sy;
                        }
                    }
                    phi[(std::size_t)fi + (std::size_t)fnx * ((std::size_t)fj + (std::size_t)fny * fk)] = (float)std::clamp(v, -band, band);
                }
            }
        }
    };
    const int nt = std::max(1, std::min(threads, fnz));
    std::vector<std::thread> pool;
    for (int t = 0; t < nt; ++t) pool.emplace_back(work, fnz * t / nt, fnz * (t + 1) / nt);
    for (std::thread& th : pool) th.join();
    // the water outside the level set: spheres of radius r (as Zhu & Bridson draws a lone particle)
    auto phiAt = [&](double x, double y, double z) {
        const double fx = x / dx - 0.5, fy = y / dx - 0.5, fz = z / dx - 0.5;
        const int i0 = (int)std::floor(fx), j0 = (int)std::floor(fy), k0 = (int)std::floor(fz);
        const double tx = fx - i0, ty = fy - j0, tz = fz - k0;
        double v = 0.0;
        for (int c = 0; c < 2; ++c) for (int b = 0; b < 2; ++b) for (int a = 0; a < 2; ++a)
            v += (a ? tx : 1.0 - tx) * (b ? ty : 1.0 - ty) * (c ? tz : 1.0 - tz) * C(i0 + a, j0 + b, k0 + c);
        return v;
    };
    long long unresolved = 0;
    const int m = (int)std::ceil(r / h) + 1;
    for (std::size_t q = 0; q + 2 < pos.size(); q += 3) {
        const double px = pos[q], py = pos[q + 1], pz = pos[q + 2];
        if (phiAt(px, py, pz) <= 0.0) continue;
        ++unresolved;
        const int ci = (int)std::floor(px / h), cj = (int)std::floor(py / h), ck = (int)std::floor(pz / h);
        for (int c = ck - m; c <= ck + m; ++c) {
            if (c < 0 || c >= fnz) continue;
            for (int b = cj - m; b <= cj + m; ++b) {
                if (b < 0 || b >= fny) continue;
                for (int a = ci - m; a <= ci + m; ++a) {
                    if (a < 0 || a >= fnx) continue;
                    const double ex = (a + 0.5) * h - px, ey = (b + 0.5) * h - py, ez = (c + 0.5) * h - pz;
                    float& f = phi[(std::size_t)a + (std::size_t)fnx * ((std::size_t)b + (std::size_t)fny * c)];
                    f = (float)std::min((double)f, std::sqrt(ex * ex + ey * ey + ez * ez) - r);
                }
            }
        }
    }
    return unresolved;
}

// The value-file writer of the rig path.
struct Writer {
    bool on = false, faces = false, centres = false, pressure = false, flags = false, grid = false, params = false, surface = false;
    bool dye = false;                  // --truth dye (plan step 62, 2026-12-01; not part of all): frames/NNNNNN/dye.npy
    int every = 1;
    int factor = 2;                    // surface voxels per solver cell along each axis
    double radiusS = 1.0, kernelS = 4.0;    // r and R in particle spacings (set from the options)
    bool wallFill = false;             // --surface-wall-fill 1 (2026-11-30): the surface reaches the walls where the solve has water
    bool surfaceLs = false;            // --surface-ls 1 (2026-12-02, plan step 30): the surface from the solver's level set
    long long lsUnresolvedLast = 0;    // ... the last frame's particles outside the level set (drawn as spheres)
    std::vector<float> cellSolidDist;  // the SDF solids' distance at the cell centres (for the wall fill; built once)
    double wallFillM3 = 0.0;           // the last frame's volume the fill added
    bool clipSolids = false;           // --surface-clip 1 (2026-12-04, bug scan D3): the water ends at the closed walls and the solids' surfaces
    double clippedM3 = 0.0;            // the last frame's volume the clip took out of the field
    const secondary::System* sec = nullptr;   // --secondary 1 (2026-11-30): written as frames/NNNNNN/secondary.npy with the surface
    // --secondary-full 1 (2026-12-01): written as frames/NNNNNN/secondary_full.npy with the surface; the liquid particles it
    // draws as drops (secfull::System::inDrop, aligned with w3.particles) are left out of the surface field (drawn once)
    const secfull::System* secFull = nullptr;
    double lastDropsM3 = 0.0;
    fs::path dir;
    long long framesWritten = 0, gridFrames = 0, bytesTotal = 0;
    long long surfaceFrames = 0, dyeFrames = 0;   // frames with a surface / a dye file (2026-12-04, bug scan D5; see "frames_by_kind")
    std::vector<std::pair<std::string, long long>> staticFiles, frameFiles;
    double msSurface = 0.0, msGrid = 0.0;
    J paramsStart;
    // checks (printed as RIG_TRUTH)
    double volErrParticlesMax = 0.0, volErrSurfaceMax = 0.0, volErrCellsMax = 0.0;
    double lastSurfaceM3 = 0.0, lastParticlesM3 = 0.0, lastCellsM3 = 0.0, lastDeliveredM3 = 0.0;
    long long particlesInSolidsMax = 0;

    // "ok" false: an error was printed (exit 2)
    bool setup(const Options& o, MACWater3D& w3, bool& ok) {
        ok = true;
        if (o.truth.empty()) return false;
        const bool all = listHas(o.truth, "all");
        faces = all || listHas(o.truth, "faces");
        centres = all || listHas(o.truth, "centres");
        pressure = all || listHas(o.truth, "pressure");
        flags = all || listHas(o.truth, "flags");
        grid = all || listHas(o.truth, "grid");
        params = all || listHas(o.truth, "params");
        surface = all || listHas(o.truth, "surface");
        dye = listHas(o.truth, "dye");
        for (std::size_t p = 0; p <= o.truth.size();) {
            const std::size_t q = std::min(o.truth.find(',', p), o.truth.size());
            const std::string item = o.truth.substr(p, q - p);
            if (!(item == "all" || item == "faces" || item == "centres" || item == "pressure" || item == "flags" || item == "grid" || item == "params" || item == "surface" || item == "dye")) {
                std::fprintf(stderr, "--truth (rig): unknown or unsupported part '%s' (faces,centres,pressure,flags,grid,params,surface,dye,all; ink is not written in the rig path)\n", item.c_str());
                ok = false;
                return false;
            }
            p = q + 1;
        }
        every = std::max(1, o.truthEvery);
        factor = std::clamp(o.surfaceFactor, 1, 4);
        radiusS = o.surfaceRadius;
        kernelS = o.surfaceKernel;
        wallFill = o.surfaceWallFill != 0;
        clipSolids = o.surfaceClip != 0;
        surfaceLs = o.surfaceLs != 0;
        if (!(radiusS > 0.0 && kernelS > radiusS)) { std::fprintf(stderr, "--surface-radius must be > 0 and below --surface-kernel\n"); ok = false; return false; }
        dir = fs::path(o.out) / "truth";
        std::error_code ec;
        fs::remove_all(dir, ec);
        fs::create_directories(dir / "frames", ec);
        if (grid) fs::create_directories(dir / "grid", ec);
        // a copy per step, the step itself unchanged (as the channel path); flags need it too since 2026-11-30 (bit 1 = the
        // solve's own fluid cells, MACWater3D::projectedCellType)
        if (faces || centres || pressure || flags || (surface && wallFill)) w3.keepProjectedField = true;
        paramsStart = truth::paramsJson(w3.params);
        on = true;
        return true;
    }

    double spacing(const MACWater3D& w3) const { return (double)w3.dx / std::cbrt((double)std::max(1, w3.params.particlesPerCell)); }

    long long writeArray(const fs::path& rel, const char* descr, const std::vector<std::size_t>& shape, const void* data, std::size_t bytes, bool perFrame, const char* name) {
        const long long b = truth::writeNpy(dir / rel, descr, shape, data, bytes);
        if (b <= 0) { std::fprintf(stderr, "cannot write %s\n", (dir / rel).string().c_str()); std::exit(1); }
        if (perFrame) {
            bool seen = false;
            for (auto& fb : frameFiles) if (fb.first == name) seen = true;
            if (!seen) frameFiles.emplace_back(name, b);
        } else {
            staticFiles.emplace_back(rel.string(), b);
        }
        bytesTotal += b;
        return b;
    }

    void writeStatic(MACWater3D& w3) {
        if (!grid) return;
        // The solids as the steps will use them (2026-12-03, bug scan D1): the recipe's switches (closed sliver cells,
        // closed surface faces) mark the solids for a rebuild that the first step would do; written before it, open_cell
        // and open_u/v/w were the geometry from before the sliver closing (about 7,500 cells differed).
        w3.refreshSolids();
        w3.syncHostAll();
        const Vec3 origin = w3.tankOrigin();
        const int nx = w3.nx, ny = w3.ny, nz = w3.nz;
        const std::size_t nC = (std::size_t)nx * ny * nz, nU = (std::size_t)(nx + 1) * ny * nz, nV = (std::size_t)nx * (ny + 1) * nz, nW = (std::size_t)nx * ny * (nz + 1);
        std::vector<float> node = w3.solidNodePhi();
        if (node.size() != (std::size_t)(nx + 1) * (ny + 1) * (nz + 1)) node.assign((std::size_t)(nx + 1) * (ny + 1) * (nz + 1), 1.0e9f);
        writeArray("grid/sdf_node.npy", "<f4", {(std::size_t)nz + 1, (std::size_t)ny + 1, (std::size_t)nx + 1}, node.data(), node.size() * 4, false, "sdf_node");
        std::vector<float> sdfc(nC, 1.0e9f);
        for (int k = 0; k < nz; ++k)
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i)
                    sdfc[(std::size_t)i + (std::size_t)nx * ((std::size_t)j + (std::size_t)ny * k)] =
                        w3.solidDistance(Vec3{(i + 0.5f) * w3.dx - origin.x, (j + 0.5f) * w3.dx - origin.y, (k + 0.5f) * w3.dx - origin.z});
        writeArray("grid/sdf_cell.npy", "<f4", {(std::size_t)nz, (std::size_t)ny, (std::size_t)nx}, sdfc.data(), sdfc.size() * 4, false, "sdf_cell");
        auto openOr1 = [&](const std::vector<float>& v, std::size_t n) { return v.size() == n ? v : std::vector<float>(n, 1.0f); };
        const std::vector<float> ou = openOr1(w3.faceOpenU(), nU), ov = openOr1(w3.faceOpenV(), nV), ow = openOr1(w3.faceOpenW(), nW), oc = openOr1(w3.cellOpenFractions(), nC);
        writeArray("grid/open_u.npy", "<f4", {(std::size_t)nz, (std::size_t)ny, (std::size_t)nx + 1}, ou.data(), ou.size() * 4, false, "open_u");
        writeArray("grid/open_v.npy", "<f4", {(std::size_t)nz, (std::size_t)ny + 1, (std::size_t)nx}, ov.data(), ov.size() * 4, false, "open_v");
        writeArray("grid/open_w.npy", "<f4", {(std::size_t)nz + 1, (std::size_t)ny, (std::size_t)nx}, ow.data(), ow.size() * 4, false, "open_w");
        writeArray("grid/open_cell.npy", "<f4", {(std::size_t)nz, (std::size_t)ny, (std::size_t)nx}, oc.data(), oc.size() * 4, false, "open_cell");
        for (int s = 0; s < w3.solidCount(); ++s) {
            std::string nm = w3.solidSpec(s).name;
            for (char& c : nm) if (!std::isalnum((unsigned char)c)) c = '_';
            char fn[128];
            std::snprintf(fn, sizeof(fn), "grid/solid_%02d_%s.obj", s, nm.empty() ? "solid" : nm.c_str());
            if (!w3.exportSolidObj(s, (dir / fn).string())) { std::fprintf(stderr, "cannot write %s\n", fn); std::exit(1); }
            std::error_code e2;
            staticFiles.emplace_back(fn, (long long)fs::file_size(dir / fn, e2));
        }
    }

    // One frame: grid fields (not at frame 0: no projection yet) every `every`-th frame, the surface every frame it is on;
    // frames.jsonl every frame.  Called after takeFrame's own work (host particles current).
    void frame(MACWater3D& w3, const Water3DSetup::FrameClock& clock, int k, double deliveredM3, double outM3, long long inSolids) {
        const int nx = w3.nx, ny = w3.ny, nz = w3.nz;
        const int bt = w3.effectiveBorderThickness();
        const std::size_t nC = (std::size_t)nx * ny * nz, nU = (std::size_t)(nx + 1) * ny * nz, nV = (std::size_t)nx * (ny + 1) * nz, nW = (std::size_t)nx * ny * (nz + 1);
        char fdir[32];
        std::snprintf(fdir, sizeof(fdir), "frames/%06d", k);
        const fs::path rel(fdir);
        long long bytes = 0;
        const bool gridNow = (faces || centres || pressure || flags) && k % every == 0 && clock.stepsTotal > 0;
        const bool surfNow = surface && k % every == 0;
        const bool dyeNow = dye && k % every == 0 && w3.dyeActive();   // plan step 62
        if (gridNow || surfNow || dyeNow) { std::error_code e2; fs::create_directories(dir / rel, e2); }
        if (surfNow) ++surfaceFrames;
        if (dyeNow) ++dyeFrames;
        if (dyeNow) {   // the dye field, float16, [colour][z][y][x] (dye cells), as the channel's run writes it (tools/water3d_run.cpp)
            const std::vector<float>& dc = w3.dyeField();
            const std::size_t nd = (std::size_t)w3.dyeCellCount(), K = (std::size_t)MACWater3D::kDyeChannels;
            std::vector<uint16_t> half(K * nd, (uint16_t)0);
            if (dc.size() == K * nd)
                for (std::size_t ch = 0; ch < K; ++ch)
                    for (std::size_t c = 0; c < nd; ++c) half[ch * nd + c] = truth::toHalf(dc[K * c + ch]);
            bytes += writeArray(rel / "dye.npy", "<f2", {K, (std::size_t)w3.dyeNz(), (std::size_t)w3.dyeNy(), (std::size_t)w3.dyeNx()}, half.data(), half.size() * 2, true, "dye");
        }
        long long liquidCells = 0;
        double liquidCellsOpenM3 = 0.0;
        auto t0 = std::chrono::steady_clock::now();
        if (gridNow) {
            w3.syncHostAll();
            const bool proj = w3.projectedU.size() == nU && w3.projectedV.size() == nV && w3.projectedW.size() == nW;
            std::vector<float> PU, PV, PW;
            if (proj) {   // the inflow faces carry the holes' prescribed velocity (as the channel path: see water3d_run.cpp)
                PU = w3.projectedU; PV = w3.projectedV; PW = w3.projectedW;
                const MACWater3D::EmitterBoundary& eb = w3.emitterBoundary();
                for (std::size_t q = 0; q < eb.faceIndex.size() && q < eb.faceAxis.size() && q < eb.faceValue.size(); ++q) {
                    std::vector<float>& f = eb.faceAxis[q] == 0 ? PU : (eb.faceAxis[q] == 1 ? PV : PW);
                    if (eb.faceIndex[q] >= 0 && (std::size_t)eb.faceIndex[q] < f.size()) f[(std::size_t)eb.faceIndex[q]] = eb.faceValue[q];
                }
            }
            const float* U0 = proj ? PU.data() : w3.u.data();
            const float* V0 = proj ? PV.data() : w3.v.data();
            const float* W0 = proj ? PW.data() : w3.w.data();
            auto uIdx = [&](int i, int j, int kk) { return (std::size_t)i + (std::size_t)(nx + 1) * ((std::size_t)j + (std::size_t)ny * kk); };
            auto vIdx = [&](int i, int j, int kk) { return (std::size_t)i + (std::size_t)nx * ((std::size_t)j + (std::size_t)(ny + 1) * kk); };
            auto wIdx = [&](int i, int j, int kk) { return (std::size_t)i + (std::size_t)nx * ((std::size_t)j + (std::size_t)ny * kk); };
            // the projection's own cell types and target (2026-11-30): bit 1 of flags and div_target come from the solve itself,
            // not from the mask rebuilt after the particle move
            const bool projTypes = w3.projectedCellType.size() == nC && w3.projectedDivTarget.size() == nC;
            if (faces) {
                bytes += writeArray(rel / "u.npy", "<f4", {(std::size_t)nz, (std::size_t)ny, (std::size_t)nx + 1}, U0, nU * 4, true, "u");
                bytes += writeArray(rel / "v.npy", "<f4", {(std::size_t)nz, (std::size_t)ny + 1, (std::size_t)nx}, V0, nV * 4, true, "v");
                bytes += writeArray(rel / "w.npy", "<f4", {(std::size_t)nz + 1, (std::size_t)ny, (std::size_t)nx}, W0, nW * 4, true, "w");
                std::vector<float> tg(nC, 0.0f);
                if (projTypes)
                    for (std::size_t c = 0; c < nC; ++c) tg[c] = w3.projectedCellType[c] == 1 ? w3.projectedDivTarget[c] : 0.0f;
                bytes += writeArray(rel / "div_target.npy", "<f4", {(std::size_t)nz, (std::size_t)ny, (std::size_t)nx}, tg.data(), nC * 4, true, "div_target");
            }
            if (centres) {
                std::vector<float> cc(nC * 3);
                for (int kk = 0; kk < nz; ++kk)
                    for (int j = 0; j < ny; ++j)
                        for (int i = 0; i < nx; ++i) {
                            float* d = &cc[3 * ((std::size_t)i + (std::size_t)nx * ((std::size_t)j + (std::size_t)ny * kk))];
                            d[0] = 0.5f * (U0[uIdx(i, j, kk)] + U0[uIdx(i + 1, j, kk)]);
                            d[1] = 0.5f * (V0[vIdx(i, j, kk)] + V0[vIdx(i, j + 1, kk)]);
                            d[2] = 0.5f * (W0[wIdx(i, j, kk)] + W0[wIdx(i, j, kk + 1)]);
                        }
                bytes += writeArray(rel / "vel_cc.npy", "<f4", {(std::size_t)nz, (std::size_t)ny, (std::size_t)nx, 3}, cc.data(), cc.size() * 4, true, "vel_cc");
            }
            if (pressure) {
                const float rho = w3.pressureToPascal();
                std::vector<float> p(nC);
                for (std::size_t c = 0; c < nC; ++c) p[c] = rho * w3.pressure[c];
                bytes += writeArray(rel / "pressure.npy", "<f4", {(std::size_t)nz, (std::size_t)ny, (std::size_t)nx}, p.data(), nC * 4, true, "pressure");
            }
            // flags (as the channel's, bit 1 changed 2026-11-30): 1 fluid cell of the solve, 2 grid solid, 4 covered by an SDF solid, 8 cut,
            // 16 outlet cell, 32 box wall layer, 64 liquid after the particle move, 128 outlet cell shut by the solve
            std::vector<uint8_t> fl(nC, 0);
            const std::vector<uint8_t>& sdfMask = w3.sdfSolidMask();
            const std::vector<float>& openC = w3.cellOpenFractions();
            for (int kk = 0; kk < nz; ++kk)
                for (int j = 0; j < ny; ++j)
                    for (int i = 0; i < nx; ++i) {
                        const std::size_t c = (std::size_t)i + (std::size_t)nx * ((std::size_t)j + (std::size_t)ny * kk);
                        uint8_t f = 0;
                        const bool moved = c < w3.liquid.size() && w3.liquid[c];   // the mask after the particle move
                        const bool fluid = projTypes ? w3.projectedCellType[c] == 1 : moved;   // the solve's own (2026-11-30)
                        if (fluid) { f |= 1; ++liquidCells; liquidCellsOpenM3 += (c < openC.size() ? (double)openC[c] : 1.0); }
                        if (moved) f |= 64;
                        if (projTypes && w3.projectedCellType[c] == 2 && !(c < w3.solid.size() && w3.solid[c])) f |= 128;
                        if (c < w3.solid.size() && w3.solid[c]) f |= 2;
                        if (c < sdfMask.size() && sdfMask[c]) f |= 4;
                        if (c < openC.size() && openC[c] > 0.0f && openC[c] < 1.0f) f |= 8;
                        if (w3.params.outletPlusX && i >= nx - bt && j >= bt && (w3.params.openTop ? true : j < ny - bt) && kk >= bt && kk < nz - bt) f |= 16;
                        if (i < bt || i >= nx - bt || j < bt || j >= ny - bt || kk < bt || kk >= nz - bt) f |= 32;
                        fl[c] = f;
                    }
            liquidCellsOpenM3 *= (double)w3.dx * w3.dx * w3.dx;
            if (flags) bytes += writeArray(rel / "flags.npy", "|u1", {(std::size_t)nz, (std::size_t)ny, (std::size_t)nx}, fl.data(), fl.size(), true, "flags");
            ++gridFrames;
        }
        auto t1 = std::chrono::steady_clock::now();
        msGrid += std::chrono::duration<double, std::milli>(t1 - t0).count();
        // the liquid particles (grid metres); with --secondary-full 1 those drawn as drops are left out of the surface
        std::vector<float> pos;
        pos.reserve(3 * w3.particles.size());
        const bool skipDrops = secFull != nullptr && secFull->on && secFull->inDrop.size() == w3.particles.size();
        long long liquidN = 0, dropN = 0;
        for (std::size_t q = 0; q < w3.particles.size(); ++q) {
            const MACWater3D::Particle& p = w3.particles[q];
            if (p.phase == MACWater3D::kPhaseAir || p.age < 0.0f) continue;
            ++liquidN;
            if (skipDrops && secFull->inDrop[q]) { ++dropN; continue; }
            pos.push_back(p.x); pos.push_back(p.y); pos.push_back(p.z);
        }
        const double Vp = w3.particleVolume();
        const double particlesM3 = (double)liquidN * Vp;
        lastDropsM3 = (double)dropN * Vp;
        double surfaceM3 = -1.0;
        if (surfNow) {
            const double h = (double)w3.dx / factor, s = spacing(w3);
            const int fnx = nx * factor, fny = ny * factor, fnz = nz * factor;
            std::vector<float> phi;
            if (surfaceLs) {   // --surface-ls 1 (plan step 30): the solver's own level set, plus spheres for the water outside it
                std::vector<float> phiC;
                if (!w3.levelSetSnapshot(&phiC) || phiC.size() != nC) { std::fprintf(stderr, "--surface-ls: no level set (the card backend is needed)\n"); std::exit(1); }
                lsUnresolvedLast = surfaceFromLevelSet(phiC, nx, ny, nz, (double)w3.dx, factor, 3.0 * h, pos, radiusS * s, phi,
                                                       (int)std::max(1u, std::thread::hardware_concurrency()));
            } else
            buildSurface(pos, fnx, fny, fnz, h, kernelS * s, radiusS * s, 3.0 * h, phi, (int)std::max(1u, std::thread::hardware_concurrency()));
            // --surface-wall-fill 1 (2026-11-30, the fixes' item 4): particles stay about half a cell off the box walls and the
            // solids, and where the flow pulls them away the particle surface shows a thin empty skin at the wall inside water the
            // solver itself counts as water (fluid in its pressure solve).  In a voxel closer than one cell to a box wall or a
            // solid, inside a cell the frame's solve counted fluid whose upper neighbour is not air (never at the waterline),
            // phi = min(phi, d - dx): the zero level reaches the wall there.  An EXPORT device (look and volume), the run unchanged.
            wallFillM3 = 0.0;
            // 2026-12-04 (bug scan D4): before the first projection (frame 0) no solve has typed the cells, and a filled start's
            // first surface stopped 0.6 mm short of the walls (33 mL less than frame 1's).  There the cells that hold liquid
            // particles stand in for the solve's fluid cells, and a cell that is neither such a cell nor solid for its air.
            const bool solveTypes = w3.projectedCellType.size() == nC;
            std::vector<uint8_t> occupied;
            if (wallFill && !solveTypes && w3.solid.size() == nC) {
                occupied.assign(nC, (uint8_t)0);
                const double inv = 1.0 / (double)w3.dx;
                for (std::size_t q = 0; q + 2 < pos.size(); q += 3) {
                    const int i = std::clamp((int)std::floor(pos[q] * inv), 0, nx - 1), j = std::clamp((int)std::floor(pos[q + 1] * inv), 0, ny - 1);
                    const int kk = std::clamp((int)std::floor(pos[q + 2] * inv), 0, nz - 1);
                    occupied[(std::size_t)i + (std::size_t)nx * ((std::size_t)j + (std::size_t)ny * kk)] = 1;
                }
            }
            auto fluidCell = [&](std::size_t c) { return solveTypes ? w3.projectedCellType[c] == 1 : (occupied[c] != 0 && w3.solid[c] == 0); };
            auto airCell = [&](std::size_t c) { return solveTypes ? w3.projectedCellType[c] == 0 : (occupied[c] == 0 && w3.solid[c] == 0); };
            auto buildCellSolidDist = [&]() {   // the SDF solids' distance at the cell centres (built once; tank metres)
                if (cellSolidDist.size() == nC) return;
                const double dxd = (double)w3.dx;
                const MACWater3D::Vec3 org = w3.tankOrigin();
                cellSolidDist.assign(nC, 1.0e9f);
                if (w3.hasSdfSolids())
                    for (int kk = 0; kk < nz; ++kk)
                        for (int j = 0; j < ny; ++j)
                            for (int i = 0; i < nx; ++i)
                                cellSolidDist[(std::size_t)i + (std::size_t)nx * ((std::size_t)j + (std::size_t)ny * kk)] =
                                    w3.solidDistance({(float)((i + 0.5) * dxd - org.x), (float)((j + 0.5) * dxd - org.y), (float)((kk + 0.5) * dxd - org.z)});
            };
            if (wallFill && (solveTypes || !occupied.empty())) {
                const int bt = w3.effectiveBorderThickness();
                const double dxd = (double)w3.dx;
                const MACWater3D::Vec3 org = w3.tankOrigin();
                buildCellSolidDist();
                const bool outletX = w3.params.outletPlusX;
                double added = 0.0;
                for (int fk = 0; fk < fnz; ++fk) {
                    const int kk = fk / factor;
                    const double z = (fk + 0.5) * h;
                    for (int fj = 0; fj < fny; ++fj) {
                        const int j = fj / factor;
                        const double y = (fj + 0.5) * h;
                        for (int fi = 0; fi < fnx; ++fi) {
                            const int i = fi / factor;
                            const std::size_t c = (std::size_t)i + (std::size_t)nx * ((std::size_t)j + (std::size_t)ny * kk);
                            if (!fluidCell(c)) continue;
                            if (j + 1 < ny && airCell(c + (std::size_t)nx)) continue;   // the waterline: left as it is
                            const double x = (fi + 0.5) * h;
                            double d = std::min({x - bt * dxd, y - bt * dxd, z - bt * dxd, (nz - bt) * dxd - z});
                            if (!outletX) d = std::min(d, (nx - bt) * dxd - x);
                            if (cellSolidDist[c] < 2.5 * dxd)
                                d = std::min(d, (double)w3.solidDistance({(float)(x - org.x), (float)(y - org.y), (float)(z - org.z)}));
                            if (d >= dxd) continue;
                            const std::size_t v = (std::size_t)fi + (std::size_t)fnx * ((std::size_t)fj + (std::size_t)fny * fk);
                            const float want = (float)(d - dxd);
                            if (want < phi[v]) {
                                added += std::clamp(0.5 - (double)want / h, 0.0, 1.0) - std::clamp(0.5 - (double)phi[v] / h, 0.0, 1.0);
                                phi[v] = want;
                            }
                        }
                    }
                }
                wallFillM3 = added * h * h * h;
            }
            // --surface-clip 1 (2026-12-04, bug scan D3; off by default): the water ends at the closed box walls and at the
            // solids' surfaces: phi = max(phi, -d), d the distance to the nearest of them (positive in the open room, negative
            // inside a wall or a solid).  Without it the field marks water up to a particle radius inside walls and solids (the
            // kernel's bulge) and a renderer or a reader has to mask it.  The open outlet face and an open top are not walls.
            clippedM3 = 0.0;
            if (clipSolids) {
                const int bt = w3.effectiveBorderThickness();
                const double dxd = (double)w3.dx;
                const MACWater3D::Vec3 org = w3.tankOrigin();
                buildCellSolidDist();
                const bool outletX = w3.params.outletPlusX, openTop = w3.params.openTop;
                double removed = 0.0;
                for (int fk = 0; fk < fnz; ++fk) {
                    const int kk = fk / factor;
                    const double z = (fk + 0.5) * h;
                    for (int fj = 0; fj < fny; ++fj) {
                        const int j = fj / factor;
                        const double y = (fj + 0.5) * h;
                        for (int fi = 0; fi < fnx; ++fi) {
                            const std::size_t v = (std::size_t)fi + (std::size_t)fnx * ((std::size_t)fj + (std::size_t)fny * fk);
                            if (!(phi[v] < 0.5f * (float)h)) continue;   // no water in this voxel: nothing to take out
                            const int i = fi / factor;
                            const std::size_t c = (std::size_t)i + (std::size_t)nx * ((std::size_t)j + (std::size_t)ny * kk);
                            const double x = (fi + 0.5) * h;
                            double d = std::min({x - bt * dxd, y - bt * dxd, z - bt * dxd, (nz - bt) * dxd - z});
                            if (!outletX) d = std::min(d, (nx - bt) * dxd - x);
                            if (!openTop) d = std::min(d, (ny - bt) * dxd - y);
                            if (cellSolidDist[c] < 2.5 * dxd)
                                d = std::min(d, (double)w3.solidDistance({(float)(x - org.x), (float)(y - org.y), (float)(z - org.z)}));
                            const float least = (float)(-d);
                            if (least > phi[v]) {
                                removed += std::clamp(0.5 - (double)phi[v] / h, 0.0, 1.0) - std::clamp(0.5 - (double)least / h, 0.0, 1.0);
                                phi[v] = least;
                            }
                        }
                    }
                }
                clippedM3 = removed * h * h * h;
            }
            // the water's volume in the field: per voxel the share under the zero level along a 1-voxel ramp
            double vol = 0.0;
            std::vector<uint16_t> half(phi.size());
            for (std::size_t c = 0; c < phi.size(); ++c) {
                vol += std::clamp(0.5 - (double)phi[c] / h, 0.0, 1.0);
                half[c] = truth::toHalf(phi[c]);
            }
            surfaceM3 = vol * h * h * h;
            bytes += writeArray(rel / "surface.npy", "<f2", {(std::size_t)fnz, (std::size_t)fny, (std::size_t)fnx}, half.data(), half.size() * 2, true, "surface");
            if (sec != nullptr && sec->on) {   // the small form of the secondary particles (look-only)
                const std::vector<float> sf = sec->smallForm();
                bytes += writeArray(rel / "secondary.npy", "<f4", {sf.size() / 5, (std::size_t)5}, sf.data(), sf.size() * 4, true, "secondary");
            }
            if (secFull != nullptr && secFull->on) {   // the full form (2026-12-01): a structured array, one row per particle
                const std::vector<secfull::System::Row> rr = secFull->rows(w3.simulatedTime());
                const long long b = secfull::System::writeRows(dir / rel / "secondary_full.npy", rr);
                if (b <= 0) { std::fprintf(stderr, "cannot write %s\n", (dir / rel / "secondary_full.npy").string().c_str()); std::exit(1); }
                bool seen = false;
                for (auto& fb : frameFiles) if (fb.first == "secondary_full") seen = true;
                if (!seen) frameFiles.emplace_back("secondary_full", b);
                bytesTotal += b;
                bytes += b;
            }
        }
        auto t2 = std::chrono::steady_clock::now();
        msSurface += std::chrono::duration<double, std::milli>(t2 - t1).count();
        // the checks: the liquid in the files against the inflow x time (delivered by the holes) minus the outflow
        const double expect = deliveredM3 - outM3;
        if (expect > 1.0e-6) {
            volErrParticlesMax = std::max(volErrParticlesMax, std::fabs(particlesM3 - expect) / expect);
            if (surfaceM3 >= 0.0 && expect > 1.0e-5) volErrSurfaceMax = std::max(volErrSurfaceMax, std::fabs(surfaceM3 - expect) / expect);
            if (gridNow && expect > 1.0e-5) volErrCellsMax = std::max(volErrCellsMax, std::fabs(liquidCellsOpenM3 - expect) / expect);
        }
        lastSurfaceM3 = surfaceM3; lastParticlesM3 = particlesM3; lastDeliveredM3 = deliveredM3;
        if (gridNow) lastCellsM3 = liquidCellsOpenM3;
        particlesInSolidsMax = std::max(particlesInSolidsMax, inSolids);
        J f = J::obj();
        f.set("frame", J::integer(k)).set("time_s", J::num(w3.simulatedTime())).set("frame_time_s", J::num(clock.frameTime(k)));
        f.set("steps_total", J::integer(clock.stepsTotal)).set("steps_in_frame", J::integer(clock.stepsThisFrame));
        // every liquid particle (2026-12-04, bug scan D5: with --secondary-full 1 this was the count without the drops while
        // liquid_m3 beside it counted them)
        f.set("particles", J::integer(liquidN)).set("liquid_m3", J::num(particlesM3));
        if (skipDrops) f.set("particles_in_surface", J::integer((long long)(pos.size() / 3)));
        f.set("delivered_m3", J::num(deliveredM3)).set("outflow_m3", J::num(outM3));
        if (surfNow) f.set("surface_inside_m3", J::num(surfaceM3));
        if (surfNow && wallFill) f.set("surface_wall_fill_m3", J::num(wallFillM3));
        if (surfNow && clipSolids) f.set("surface_clipped_m3", J::num(clippedM3));
        if (skipDrops) f.set("drops_left_out_of_surface_m3", J::num(lastDropsM3)).set("drops_left_out_of_surface_particles", J::integer(dropN));
        if (gridNow) f.set("liquid_cells", J::integer(liquidCells)).set("liquid_cells_open_m3", J::num(liquidCellsOpenM3));
        f.set("particles_in_solids", J::integer(inSolids));
        f.set("pressure_iters", J::integer(w3.stats().pressureIters)).set("pressure_residual", J::f32(w3.stats().pressureResidual));
        f.set("post_projection_max_divergence_1_s", J::f32(w3.stats().postProjectionMaxDivergence));
        f.set("grid_fields", J::boolean(gridNow)).set("surface", J::boolean(surfNow)).set("bytes_written", J::integer(bytes));
        const std::string line = truth::dumpLine(f) + "\n";
        FILE* fp = std::fopen((dir / "frames.jsonl").string().c_str(), k == 0 ? "wb" : "ab");
        if (!fp || std::fwrite(line.data(), 1, line.size(), fp) != line.size()) { std::fprintf(stderr, "cannot write frames.jsonl\n"); std::exit(1); }
        std::fclose(fp);
        ++framesWritten;
    }

    J arraysJson(const MACWater3D& w3) const {
        J a = J::obj();
        const std::size_t nx = (std::size_t)w3.nx, ny = (std::size_t)w3.ny, nz = (std::size_t)w3.nz;
        auto add = [&](const char* name, const char* dtype, const std::vector<std::size_t>& shape, const char* where, const char* units, const char* what) {
            J e = J::obj();
            e.set("dtype", J::str(dtype));
            J sh = J::arr(); for (std::size_t s : shape) sh.push(J::integer((long long)s));
            e.set("shape", sh).set("where", J::str(where)).set("units", J::str(units)).set("meaning", J::str(what));
            a.set(name, e);
        };
        add("frames/NNNNNN/u", "<f4", {nz, ny, nx + 1}, "x faces: [k][j][i] at grid x = i dx, y = (j + 0.5) dx, z = (k + 0.5) dx", "m/s",
            "the grid velocity along x as the projection left it (MACWater3D::keepProjectedField), the holes' inflow faces set; air cells (free surface) and "
            "faces inside solids hold the extrapolated velocity (ghost values for interpolation), not water.  Over the solve's fluid cells (flags & 1) the "
            "divergence equals div_target to the solve's tolerance when computed as the solver does: face weight = open_* (0 at or below 1e-3), a face next to "
            "a cell the solve counted solid (flags & 2 or flags & 128) counted 0 (the holes' inflow faces too: their flux is in div_target)");
        add("frames/NNNNNN/div_target", "<f4", {nz, ny, nx}, "cell centres", "1/s",
            "the divergence the pressure solve aimed for in each of its fluid cells (0 elsewhere): the density projection's correction (a numerical device that "
            "keeps the particles evenly spread; 0 with Params::densityCorrectsPositions) plus the holes' inflow per cell volume in the cells in front of them");
        add("frames/NNNNNN/v", "<f4", {nz, ny + 1, nx}, "y faces", "m/s", "as u, along y (up)");
        add("frames/NNNNNN/w", "<f4", {nz + 1, ny, nx}, "z faces", "m/s", "as u, along z (from the front wall)");
        add("frames/NNNNNN/vel_cc", "<f4", {nz, ny, nx, 3}, "cell centres [k][j][i][axis]", "m/s", "the faces averaged to the cell centre (not divergence-free)");
        add("frames/NNNNNN/pressure", "<f4", {nz, ny, nx}, "cell centres", "Pa",
            "the pressure solve's field x the liquid density, gravity included (hydrostatic at rest), 0 at the free surface (air = empty space at p = 0, ghost-fluid "
            "boundary); defined in the solve's fluid cells (flags & 1)");
        add("frames/NNNNNN/flags", "|u1", {nz, ny, nx}, "cell centres", "bits",
            "1 fluid cell of the frame's last pressure solve (where u, v, w, pressure and div_target belong), 2 solid cell of the grid, 4 covered by an SDF "
            "solid, 8 cut by an SDF solid, 16 outlet cell (p = 0, the catch chamber's far face), 32 box wall layer, 64 holds liquid particles after the "
            "step's particle move (the mask the next step starts from; matches the particles and the surface field), 128 outlet cell the solve shut "
            "(counted solid: no backflow); air for the solve = none of 1, 2, 128");
        add("frames/NNNNNN/surface", "<f2", {nz * factor, ny * factor, nx * factor}, "surface voxel centres [k][j][i] at ((i + 0.5) h, (j + 0.5) h, (k + 0.5) h), h = dx / surface.factor (grid metres)",
            "m", "the liquid particles' surface (surface section): negative in the water, clamped to +- 3 h");
        if (sec != nullptr && sec->on)
            add("frames/NNNNNN/secondary", "<f4", {0, 5}, "one row per particle (N varies per frame)", "m / 1",
                "LOOK-ONLY secondary particles (bubbles, foam, drops; tools/water3d_secondary.h, after Ihmsen et al. 2012): x, y, z (grid metres), "
                "radius (m), kind (0 bubble, 1 foam, 2 drop); made from the frame's liquid particles, one-way: the water does not feel them");
        if (secFull != nullptr && secFull->on)
            add("frames/NNNNNN/secondary_full", secfull::System::descr(), {0}, "one row per particle (N varies per frame), written with the surface", "see the fields",
                "LOOK-ONLY particles, the full form (tools/water3d_secondary_full.h; secondary_full section): id (persistent; a bubble keeps it when it pops), "
                "kind (0 bubble in the water, 1 surface bubble, 2 drop), nsim (a drop's simulator particles, capped 255), x y z (grid metres), "
                "u v w (m/s), radius (m), age (s since made). Drops are the simulator's own detached water (left out of surface.npy); bubbles and "
                "surface bubbles are air the solver does not have. One-way: the water does not feel them");
        add("grid/sdf_node", "<f4", {nz + 1, ny + 1, nx + 1}, "grid nodes", "m", "the SDF solids' signed distance the solver interpolates (negative inside; box walls not in it)");
        add("grid/sdf_cell", "<f4", {nz, ny, nx}, "cell centres", "m", "the exact combined SDF of the solids at the cell centre (MACWater3D::solidDistance)");
        add("grid/open_u", "<f4", {nz, ny, nx + 1}, "x faces", "1", "open area fraction of each face (cut cells)");
        add("grid/open_v", "<f4", {nz, ny + 1, nx}, "y faces", "1", "as open_u");
        add("grid/open_w", "<f4", {nz + 1, ny, nx}, "z faces", "1", "as open_u");
        add("grid/open_cell", "<f4", {nz, ny, nx}, "cell centres", "1", "open volume fraction of each cell");
        return a;
    }

    std::string stopReason;   // why the run stopped early ("stopped" in run.json; 2026-12-03, bug scan P2-R1)
    void writeRunJson(const Options& o, MACWater3D& w3, const UI::Settings& cfg, const std::map<std::string, std::string>& opts,
                      const Water3DSetup::FrameClock& clock, bool complete) {
        const J r = buildRunJson(o, w3, cfg, opts, clock, complete);
        std::string s;
        truth::dump(s, r, 0);
        s += '\n';
        if (!truth::writeText(dir / "run.json", s)) { std::fprintf(stderr, "cannot write run.json\n"); std::exit(1); }
    }
    // the record as it would be written now (split from writeRunJson on 2026-12-04: --rerun compares it with the file's)
    J buildRunJson(const Options& o, MACWater3D& w3, const UI::Settings& cfg, const std::map<std::string, std::string>& opts,
                   const Water3DSetup::FrameClock& clock, bool complete) {
        const Vec3 origin = w3.tankOrigin(), tank = w3.tankInterior();
        J r = J::obj();
        r.set("format", J::str("vizior-water3d-truth")).set("format_version", J::integer(1));
        r.set("written_by", J::str("Water3DRun --scene rig (smoke_engine/tools/water3d_rig_truth.h, plan steps 15 and 47 for the rig)"));
        r.set("complete", J::boolean(complete));
        if (!stopReason.empty()) r.set("stopped", J::str(stopReason));
        J cl = J::arr();
        for (const std::string& a : o.argvAll) cl.push(J::str(a));
        r.set("command_line", cl);
        r.set("git", gitRecord());
        J sc = J::obj();
        sc.set("name", J::str("rig"));
        J so = J::obj();
        for (const auto& kv : opts) so.set(kv.first, J::str(kv.second));
        sc.set("start_options", so);
        J rg = J::obj();
        rg.set("mode", J::str(cfg.water3DRigModeRunning == 1 ? "full" : (cfg.water3DRigModeRunning == 2 ? "filled" : "empty")));
        // 2026-12-04 (bug scan D5): what the trough starts with and the air above the rim (a 40 mm start read "empty" with the
        // height only in the command line)
        rg.set("start_fill_mm", J::f32(cfg.water3DRigFillMM)).set("air_above_rim_mm", J::f32(cfg.water3DRigAirMM));
        rg.set("start_note", J::str("mode empty: a dry trough, or water at rest up to start_fill_mm when that is above 0; filled: at rest up to the notch's sill "
                                    "(up to start_fill_mm when that is higher); full: a lid, full of water"));
        rg.set("inlet", J::str(Water3DSetup::rigInletName(cfg.water3DRigInlet))).set("set_lps", J::f32(cfg.water3DRigLps)).set("contraction", J::f32(cfg.water3DRigContraction));
        J hl = J::arr();
        for (const Water3DSetup::RigHoleMM& hh : Water3DSetup::rigHoles(cfg.water3DRigInlet, cfg.water3DRigHoleMM)) {
            J q = J::obj(); q.set("y_mm", J::f32(hh.y)).set("z_mm", J::f32(hh.z)).set("d_mm", J::f32(hh.d)); hl.push(q);
        }
        rg.set("holes", hl).set("holes_note", J::str("in the inlet (left) wall x = 0: centre height above the inner floor, distance from the front wall z = 0, hole diameter"));
        rg.set("trough_mm", J::f32(Water3DSetup::kRigTroughMM)).set("width_mm", J::f32(Water3DSetup::kRigWidthMM)).set("height_mm", J::f32(Water3DSetup::kRigHeightMM));
        rg.set("outlet_wall_mm", J::f32(Water3DSetup::kRigWeirThickMM)).set("chamber_mm", J::f32(Water3DSetup::kRigChamberMM));
        rg.set("sill_mm", J::f32(cfg.water3DRigSillMM)).set("notch_w_mm", J::f32(cfg.water3DRigNotchWMM)).set("notch_d_mm", J::f32(cfg.water3DRigNotchDMM));
        J pl = J::arr();
        for (const Water3DSetup::RigPlate& p : Water3DSetup::rigPlates(cfg, tank)) {
            J q = J::obj();
            q.set("name", J::str(p.name)).set("back_wall", J::boolean(p.backWall)).set("foot_tank_m", truth::vec3(p.foot)).set("dir", truth::vec3(p.dir)).set("normal", truth::vec3(p.normal));
            q.set("length_m", J::f32(p.length)).set("half_thickness_m", J::f32(p.halfThickness)).set("wall_overlap_m", J::f32(p.wallOverlap)).set("pin_radius_m", J::f32(cfg.water3DRigPins ? p.pinRadius : 0.0f));
            pl.push(q);
        }
        rg.set("plates", pl);
        rg.set("free_slip_walls", J::boolean(w3.params.freeSlipWalls));
        if (cfg.water3DRigStraightenerRunning) {   // plan step 61 (2026-12-01): the flow straightener; its boxes are in "solids" (names "straightener ...")
            J st = J::obj();   // from the settings the scene was built with (2026-12-03: also when switched on by --set RIG_STRAIGHTENER=1)
            st.set("baffle_x_mm", J::f32(cfg.water3DRigStraightBaffleXMM)).set("baffle_y_mm", J::arr().push(J::f32(cfg.water3DRigStraightBaffleLoMM)).push(J::f32(cfg.water3DRigStraightBaffleHiMM)));
            st.set("plate_x_mm", J::f32(cfg.water3DRigStraightPlateXMM)).set("hole_mm", J::f32(cfg.water3DRigStraightHoleMM)).set("bar_mm", J::f32(cfg.water3DRigStraightBarMM));
            st.set("thick_mm", J::f32(cfg.water3DRigStraightThickMM)).set("offset_mm", J::f32(cfg.water3DRigStraightOffsetMM));
            st.set("added", J::str(cfg.water3DRigStraightenerLate ? "after the water (test device: the order of before 2026-12-03)" : "before the water"));
            st.set("note", J::str("x = upstream faces from the inlet wall; baffle across the whole width from baffle_y_mm[0] to [1] over the floor; "
                                  "perforated plate across the whole width from the floor to the rim, square holes hole_mm with bars bar_mm, the pattern "
                                  "offset_mm from the front wall and the floor, first row of holes open at the floor; x = 0 means that part is absent; "
                                  "the exact boxes are the solids named 'straightener ...' (tank metres)"));
            rg.set("straightener", st);
        }
        sc.set("rig", rg);
        r.set("scene", sc);
        J g = J::obj();
        g.set("nx", J::integer(w3.nx)).set("ny", J::integer(w3.ny)).set("nz", J::integer(w3.nz)).set("dx_m", J::f32(w3.dx));
        g.set("border_cells", J::integer(w3.effectiveBorderThickness())).set("origin_m", truth::vec3(origin)).set("tank_interior_m", truth::vec3(tank));
        g.set("axis_order", J::str("arrays [k][j][i]: z slowest, x fastest; x along the trough (the flow goes to +x), y up (gravity along -y), z across from the front wall"));
        g.set("coordinates", J::str("grid metres: cell (i, j, k) spans [i dx, (i + 1) dx] x ...; tank metres (solids, holes) = grid metres - origin_m"));
        g.set("open_top", J::boolean(w3.params.openTop));
        r.set("grid", g);
        J ti = J::obj();
        ti.set("frame_interval_s", J::num(clock.frameInterval)).set("fps", J::num(1.0 / clock.frameInterval)).set("frames", J::integer(clock.totalFrames));
        ti.set("frames_taken", J::integer(clock.nextFrame));   // the frames this run reached (= frames when complete; 2026-12-03)
        ti.set("seconds", J::num(o.seconds)).set("frame_time_rule", J::str("frame k at exactly k x frame_interval_s of simulated time (Water3DSetup::FrameClock)"));
        ti.set("truth_every", J::integer(every));
        r.set("time", ti);
        J ph = J::obj();
        ph.set("viscosity_m2_s", J::f32(w3.params.viscosity)).set("liquid_density_kg_m3", J::f32(w3.params.liquidDensity));
        ph.set("gravity_solver_m_s2", J::f32(w3.params.gravity)).set("gravity_folded_into_pressure", J::boolean(cfg.water3DRigModeRunning == 1));
        ph.set("particle_volume_m3", J::num(w3.particleVolume())).set("particles_per_cell", J::integer(w3.params.particlesPerCell));
        ph.set("particle_spacing_m", J::num(spacing(w3)));
        ph.set("air", J::str(cfg.water3DRigModeRunning == 1 ? "none (full box)" : "empty space at p = 0 (single phase, free surface)"));
        r.set("physics", ph);
        auto v3 = [](const Vec3& v) { return truth::vec3(v); };
        J em = J::arr();
        for (int e = 0; e < w3.emitterCount(); ++e) {
            const MACWater3D::EmitterSpec& es = w3.emitterSpec(e);
            J j = J::obj();
            j.set("shape", J::integer((int)es.shape)).set("center_tank_m", v3(es.center)).set("direction", v3(es.direction)).set("width_axis", v3(es.widthAxis));
            j.set("diameter_m", J::f32(es.diameter)).set("flow_rate_m3_s", J::f32(es.flowRate)).set("ramp_time_s", J::f32(es.rampTime));
            j.set("delivered_m3", J::num(w3.emitterReport(e).delivered));
            em.push(j);
        }
        r.set("emitters", em);
        if (dye) {   // plan step 62 (2026-12-01): the dye in the form the Houdini bridge reads (run["dye"], as tools/water3d_run.cpp writes it for the channel)
            J dj = J::obj();
            dj.set("scheme_name", J::str(w3.dyeTracersOn() ? "tracers" : "grid_semi_lagrangian"));
            dj.set("physical_diffusion", J::str("none"));
            dj.set("free_surface_rule", J::boolean(w3.dyeFreeSurface));
            dj.set("colours", J::integer(MACWater3D::kDyeChannels));
            J chj = J::arr();
            for (int ch = 0; ch < MACWater3D::kDyeChannels; ++ch) {
                const Water3DSetup::DyeColour& col = Water3DSetup::dyeColour(ch);
                J cj = J::obj();
                J rgb = J::arr(); rgb.push(J::integer(col.r)).push(J::integer(col.g)).push(J::integer(col.b));
                cj.set("index", J::integer(ch)).set("name", J::str(col.name)).set("display_rgb", rgb);
                chj.push(cj);
            }
            dj.set("channels", chj);
            const float hD = w3.dyeCellSize();
            J hj = J::obj(), vj = J::obj();
            hj.set("tested_in_houdini", J::boolean(false));
            J dres = J::arr(); dres.push(J::integer(w3.dyeNx())).push(J::integer(w3.dyeNy())).push(J::integer(w3.dyeNz()));
            J bmin = J::arr(); bmin.push(J::f32(0.0f)).push(J::f32(0.0f)).push(J::f32(0.0f));
            J bmax = J::arr(); bmax.push(J::f32(hD * (float)w3.dyeNx())).push(J::f32(hD * (float)w3.dyeNy())).push(J::f32(hD * (float)w3.dyeNz()));
            vj.set("file", J::str("frames/NNNNNN/dye.npy")).set("dtype", J::str("float16 (little endian)")).set("array_axes", J::str("[channel][z][y][x]: C order, x runs fastest"));
            vj.set("resolution_xyz", dres).set("voxel_size_m", J::f32(hD)).set("bounds_min_m", bmin).set("bounds_max_m", bmax);
            vj.set("values", J::str("density 0..1 of dyed water per voxel (tracer count / tracers per dye cell); 0 in walls, solids and air"));
            hj.set("volume", vj);
            dj.set("houdini", hj);
            J sj = J::arr();
            const std::vector<Water3DSetup::RigPlateDyePort> portLabel = Water3DSetup::rigPlateDyePorts(cfg, w3);   // the same order as dyeSources
            std::size_t portIndex = 0;
            for (const MACWater3D::DyeSource& d : w3.dyeSources) {
                J q = J::obj();
                if (portIndex < portLabel.size())
                    q.set("plate", J::str(std::string(1, (char)('A' + portLabel[portIndex].plate)))).set("where", J::str(Water3DSetup::rigPlateDyeWhereName(portLabel[portIndex].where)));
                q.set("open", J::boolean(d.enabled));
                ++portIndex;
                J lo = J::arr(); lo.push(J::f32(d.lo[0])).push(J::f32(d.lo[1])).push(J::f32(d.lo[2]));
                J hi = J::arr(); hi.push(J::f32(d.hi[0])).push(J::f32(d.hi[1])).push(J::f32(d.hi[2]));
                q.set("box_lo_grid_m", lo).set("box_hi_grid_m", hi).set("colour", J::integer(d.colour)).set("rate_m3_s", J::num(d.rate)).set("rate_ml_min", J::num(d.rate * 6.0e7));
                q.set("start_s", J::f32(d.start)).set("on_s", J::f32(d.on)).set("off_s", J::f32(d.off));
                sj.push(q);
            }
            dj.set("plate_ports", sj);
            dj.set("plate_ports_note", J::str("plan step 62: tracers born at random places in each box (grid metres) at rate_m3_s of water dyed at full strength; "
                                              "passive (no water added); where: tip = just beyond the plate's free edge, up = on the upstream face 2 mm back from the edge, "
                                              "down = the same on the lee face; a port is open from start_s (pulsed on_s / off_s when off_s > 0), "
                                              "the whole run's switches below (stop, T:MASK for plates A B C)"));
            dj.set("plate_ports_stop_s", J::f32(o.plateDyeStop));
            J swj = J::arr();
            for (const std::string& ev : o.plateDyeAt) swj.push(J::str(ev));
            dj.set("plate_ports_switches", swj);
            J hp = J::arr();
            for (const MACWater3D::InkPort& pt : w3.dyePorts) {
                J q = J::obj(); q.set("emitter", J::integer(pt.emitter)).set("colour", J::integer(pt.colour)); hp.push(q);
            }
            dj.set("hole_ports_now", hp);
            r.set("dye", dj);
        }
        J sl = J::arr();
        for (int s = 0; s < w3.solidCount(); ++s) {
            const MACWater3D::SolidSpec& ss = w3.solidSpec(s);
            J j = J::obj();
            j.set("name", J::str(ss.name)).set("shape", J::str(MACWater3D::solidShapeName(ss.shape)));
            j.set("center_tank_m", v3(ss.center)).set("axis", v3(ss.axis)).set("width_axis", v3(ss.widthAxis));
            j.set("half_extents_m", v3(ss.halfExtents)).set("radius_m", J::f32(ss.radius)).set("length_m", J::f32(ss.length));
            j.set("wall_friction", J::boolean(ss.wallFriction));
            j.set("shape_note", J::str("box: half_extents along (width_axis, axis, width_axis x axis); cylinder: radius about axis, length along it"));
            sl.push(j);
        }
        r.set("solids", sl);
        J su = J::obj();
        su.set("written", J::boolean(surface)).set("file", J::str("frames/NNNNNN/surface.npy"));
        su.set("factor", J::integer(factor)).set("voxel_m", J::f32(w3.dx / (float)factor));
        J res = J::arr(); res.push(J::integer(w3.nx * factor)).push(J::integer(w3.ny * factor)).push(J::integer(w3.nz * factor));
        su.set("resolution_xyz", res);
        su.set("bounds_min_m", J::arr().push(J::num(0.0)).push(J::num(0.0)).push(J::num(0.0)));
        su.set("voxel_centre", J::str("voxel (i, j, k) along (x, y, z) at ((i + 0.5) h, (j + 0.5) h, (k + 0.5) h), grid metres; array [k][j][i], x fastest"));
        if (surfaceLs)
            su.set("method", J::str("--surface-ls 1 (plan step 30): the solver's own level set (MACWater3D::levelSetSnapshot: Zhu & Bridson at the cell centres with "
                                     "mirror images at the walls, redistanced; R = Params::levelSetKernel, r = Params::levelSetRadius spacings) interpolated "
                                     "to the voxels with a Catmull-Rom cubic, plus a sphere of radius_m around every particle where it is positive"));
        else
        su.set("method", J::str("Zhu & Bridson 2005 (sec. 4.1): x_bar = sum w_i x_i / sum w_i over the liquid particles within R, w_i = (1 - d^2 / R^2)^3, phi = |x - x_bar| - r"));
        su.set("radius_m", J::num(radiusS * spacing(w3))).set("kernel_m", J::num(kernelS * spacing(w3)));
        su.set("radius_spacings", J::num(radiusS)).set("kernel_spacings", J::num(kernelS));
        su.set("band_m", J::num(3.0 * w3.dx / factor));
        su.set("clipped_at_solids", J::boolean(clipSolids));
        if (clipSolids)
            su.set("clip_rule", J::str("--surface-clip 1: phi = max(phi, -d), d the distance to the nearest closed box wall or SDF solid surface (positive in "
                                       "the open room): the field holds no water inside walls and solids, its zero level ends on their surfaces; the open "
                                       "outlet face and an open top are not walls (the volume taken out per frame: frames.jsonl surface_clipped_m3)"));
        su.set("wall_fill", J::boolean(wallFill));
        if (wallFill)
            su.set("wall_fill_rule", J::str("--surface-wall-fill 1: in a voxel closer than one cell (d < dx) to a box wall or an SDF solid, inside a cell "
                                            "that the frame's pressure solve counted fluid and whose upper neighbour is not air, phi = min(phi, d - dx) "
                                            "(an export device: the particle-free skin at the walls inside the solver's water is water; the volume it "
                                            "adds per frame: frames.jsonl surface_wall_fill_m3)"));
        su.set("note", J::str("from the frame's liquid particles alone (the simulator's liquid state); no smoothing, no solids: at walls and plates the field ends "
                              "about half a particle spacing short of the solid (the particles' own distance from it); a renderer extends it into the solids"));
        r.set("surface", su);
        if (sec != nullptr && sec->on) {
            J sj = J::obj();
            sj.set("look_only", J::boolean(true)).set("file", J::str("frames/NNNNNN/secondary.npy"));
            sj.set("method", J::str("Ihmsen, Akinci, Akinci & Teschner 2012: trapped air, wave crest, kinetic energy potentials of the liquid particles; "
                                    "kind by the liquid mask and the liquid neighbour count; bubbles follow the water + rise speed, pop into foam at the "
                                    "surface; foam dissolves (tap water); drops ballistic with air drag, merge on landing.  One-way, look-only."));
            sj.set("h_m", J::num(sec->h)).set("kinetic_J_per_kg", J::arr().push(J::num(sec->kMin)).push(J::num(sec->kMax)));
            sj.set("trapped_air_range", J::arr().push(J::num(sec->taMin)).push(J::num(sec->taMax)));
            sj.set("wave_crest_range", J::arr().push(J::num(sec->wcMin)).push(J::num(sec->wcMax)));
            sj.set("rates_per_s", J::arr().push(J::num(sec->kTa)).push(J::num(sec->kWc)));
            sj.set("bubble_rise_m_s", J::num(sec->uRise)).set("foam_mean_life_s", J::num(sec->foamLife));
            r.set("secondary", sj);
        }
        if (secFull != nullptr && secFull->on) {   // the full form (2026-12-01): what the file holds and the model behind it
            const secfull::Settings& ss = secFull->s;
            J sj = J::obj();
            sj.set("look_only", J::boolean(true)).set("one_way", J::boolean(true)).set("file", J::str("frames/NNNNNN/secondary_full.npy"));
            sj.set("written_with", J::str("the surface (the frames that have surface.npy)"));
            sj.set("dtype", J::str(secfull::System::descr())).set("row_bytes", J::integer((long long)sizeof(secfull::System::Row)));
            sj.set("kinds", J::str("0 bubble (air in the water), 1 surface bubble (a popped bubble floating at the surface until it bursts), 2 drop (the simulator's own detached water)"));
            sj.set("coordinates", J::str("x y z grid metres (as the surface voxels and the particles), u v w m/s, radius m, age s since the particle was made"));
            sj.set("drops_and_surface", J::str("a drop's simulator particles are left out of surface.npy while it flies: every particle's water is drawn once "
                                               "(frames.jsonl drops_left_out_of_surface_m3); the drop's position = the group's centroid + the air drag's offset"));
            sj.set("bubble_source", J::str("per jet: air volume beta(V1) x the water the hole delivered, beta = c (V1 - Ve)^2 above the onset Ve, V1 = the "
                                           "median closing speed of the water at the jet's entry into the pool (Chanson, Aoki & Hoque 2004, Model 2: Ve 1.03 m/s, "
                                           "beta fitted to their Table 2); placed at the closing particles"));
            sj.set("onset_m_s", J::num(ss.onset)).set("beta_c_s2_m2", J::num(ss.betaC)).set("every_steps", J::integer(ss.every));
            sj.set("bubble_diameter", J::str("log-normal, median d50, sigma_ln, kept within [dmin, dmax] (a model choice)"));
            sj.set("d50_m", J::num(ss.d50)).set("sigma_ln", J::num(ss.sigmaLn)).set("dmin_m", J::num(ss.dMin)).set("dmax_m", J::num(ss.dMax));
            sj.set("rise", J::str("terminal speed of Tomiyama et al. 1998, contaminated system (tap water): C_D = max(24/Re (1 + 0.15 Re^0.687), 8/3 Eo/(Eo + 4)); "
                                  "response time C_A U_t / g, C_A 0.5; carried by the water's velocity"));
            sj.set("surface_bubble_life", J::str("Rayleigh, mean foam_life_s (Zheng, Klemas & Hsu 1983: tap water 2.24 s, mixed sizes)"));
            sj.set("foam_life_s", J::num(ss.foamLife)).set("drops", J::boolean(ss.drops != 0));
            sj.set("drop_rule", J::str("a group of liquid particles (linked within link_spacings particle spacings) in sparse cells with no particle of the body "
                                       "within attach_spacings (at most one cell), at most drop_max, every member farther than drop_clear_cells cells from a solid "
                                       "or wall; radius (3 n V_p / 4 pi)^(1/3); air drag C_D = 24/Re (1 + 0.15 Re^0.687)"));
            sj.set("link_spacings", J::num(ss.linkSpacings)).set("attach_spacings", J::num(ss.attachSpacings)).set("drop_max", J::integer(ss.dropMax)).set("drop_clear_cells", J::num(ss.dropClear));
            sj.set("drop_confirm_calls", J::integer(ss.dropConfirm)).set("drop_confirm_rule", J::str("a group is drawn as a drop (and left out of the surface) once it has stayed detached for this many calls in a row"));
            sj.set("pool_cells", J::integer(ss.pool));
            r.set("secondary_full", sj);
        }
        J parts = J::obj();
        parts.set("faces", J::boolean(faces)).set("centres", J::boolean(centres)).set("pressure", J::boolean(pressure)).set("flags", J::boolean(flags));
        parts.set("grid", J::boolean(grid)).set("params", J::boolean(params)).set("surface", J::boolean(surface));
        r.set("parts", parts);
        r.set("arrays", arraysJson(w3));
        if (params) r.set("params", paramsStart);
        J be = J::obj();
        be.set("name", J::str(w3.stats().backendName)).set("cuda", J::boolean(w3.stats().cudaEnabled));
        r.set("backend", be);
        if (complete) {
            J fl = J::obj();
            J st = J::arr();
            for (const auto& s : staticFiles) { J q = J::obj(); q.set("path", J::str(s.first)).set("bytes", J::integer(s.second)); st.push(q); }
            fl.set("static", st);
            J pf = J::arr();
            long long per = 0;
            for (const auto& s : frameFiles) { pf.push(J::str(s.first)); per += s.second; }
            fl.set("per_frame", pf).set("bytes_per_frame_max", J::integer(per)).set("frames_with_files", J::integer(gridFrames)).set("bytes_total", J::integer(bytesTotal));
            // 2026-12-04 (bug scan D5): frames_with_files counts the frames with grid files; frame 0 has none (no projection
            // before the first step) but has its surface and dye, so those counts are one higher
            J byKind = J::obj();
            byKind.set("grid", J::integer(gridFrames)).set("surface", J::integer(surfaceFrames)).set("dye", J::integer(dyeFrames)).set("frames_jsonl_lines", J::integer(framesWritten));
            fl.set("frames_by_kind", byKind);
            r.set("files", fl);
        }
        return r;
    }
};

}  // namespace rigtruth
