// Look-only secondary particles of the rig (2026-11-30, the fixes' item 5; plan steps 51, 35 and the small export of 36):
// bubbles, foam and drops made from the liquid particles once per frame, after Ihmsen, Akinci, Akinci & Teschner (2012,
// "Unified spray, foam and bubbles for particle-based fluids", The Visual Computer 28: 669-677).
//
//   build/Water3DRun --scene rig ... --secondary 1 [--truth surface,...]   (off by default; line RIG_SECONDARY)
//
// ONE-WAY and LOOK-ONLY: the module reads the solver's state after a frame's steps (the liquid particles, the grid
// velocity and the liquid mask) and never writes into it; the water does not feel the bubbles or the drops, and their
// mass is not taken from the water.  The single-phase solver has no air: these particles stand in, for the picture
// only, for the air a plunging jet carries under and the spray an impact throws up.
//
// Generation (per liquid particle i with neighbours j within h = 2 cells, weight W = 1 - r / h):
//   trapped air  I_ta = Phi(sum_j |v_ij| (1 - v_ij^ . x_ij^) W, ta_min, ta_max)   (water converging: impacts, plunges)
//   wave crest   I_wc = Phi(sum_j (1 - n_i^ . n_j^) W [x_ji^ . n_i^ < 0], wc_min, wc_max) if v_i^ . n_i^ >= 0.6, else 0
//                (n = the colour field's outward normal, only at the surface)
//   kinetic      I_k  = Phi(|v_i|^2 / 2, k_min, k_max)
//   new particles per frame n = I_k (k_ta I_ta + k_wc I_wc) dt, stochastic rounding; placed in a cylinder of radius
//   half a cell along the particle's path in the frame, with its velocity.
//   Phi(I, a, b) = (min(I, b) - min(I, a)) / (b - a).
// Kind (each substep): from the liquid mask and the liquid particles within h (q = count / the count of a full
// neighbourhood): a BUBBLE in a liquid cell under a liquid cell with q >= 0.3; FOAM at the surface (a liquid cell under
// air, or q between 0.05 and 0.3 in a liquid cell); a DROP in an air cell with q < 0.3.
// Motion (4 substeps per frame): bubble v -> u(x) + U_rise y^ with a 20 ms response (U_rise 0.20 m/s: millimetre bubbles
// in tap water, Clift, Grace & Weber 1978); it pops at the surface into foam; foam moves with the water and dissolves
// (tap water: mean life 0.3 s, exponential; no lasting froth); a drop flies ballistically with gravity and air drag
// (C_d 0.5, air 1.2 kg/m^3) and merges when it lands in water.  Radii: bubbles 0.4-1.2 mm, drops 0.4-1.0 mm, foam 0.3-0.6 mm.
// The thresholds and rates are set for the look (below, with the distributions they were set from in the report).

#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <random>
#include <thread>
#include <vector>

namespace secondary {

struct Particle {
    float x, y, z, u, v, w, r, life;   // life: age, s
    float ttl;                          // foam: time left, s
    uint8_t kind;                       // 0 bubble, 1 foam, 2 drop
};

struct System {
    bool on = false;
    // settings (look; see the header)
    double h = 0.004;                     // neighbourhood radius, m (2 cells)
    double kMin = 0.5 * 0.35 * 0.35, kMax = 0.5 * 1.2 * 1.2;   // kinetic energy per mass, J/kg (speeds 0.35-1.2 m/s)
    double taMin = 8.0, taMax = 40.0;     // trapped-air potential range (m/s, summed)
    double wcMin = 2.0, wcMax = 10.0;     // wave-crest potential range (summed)
    double kTa = 60.0, kWc = 30.0;        // particles per liquid particle per second at full potentials
    double uRise = 0.20, tauBubble = 0.020, foamLife = 0.3, maxBubbleLife = 8.0, maxDropLife = 3.0;
    int maxAlive = 300000;
    std::vector<Particle> ps;
    std::mt19937 rng{12345u};
    // statistics
    long long spawned[3] = {0, 0, 0}, popped = 0, merged = 0, dissolved = 0, left = 0, capped = 0;
    long long aliveMax[3] = {0, 0, 0};
    double msTotal = 0.0;
    long long frames = 0;
    // distributions of the potentials (for the report): fractions of moving particles over thresholds
    double taSeenMax = 0.0, wcSeenMax = 0.0;
    std::vector<float> taSample, wcSample;

    // ---- the liquid particles of the frame in a hash grid of cell size h
    int gx = 0, gy = 0, gz = 0;
    std::vector<int> cellStart, cellOf, order;
    std::vector<float> px, py, pz, pu, pv, pw;

    void setup(double dx) { h = 2.0 * dx; on = true; }

    int cellIndex(float x, float y, float z) const {
        const int i = std::clamp((int)(x / h), 0, gx - 1), j = std::clamp((int)(y / h), 0, gy - 1), k = std::clamp((int)(z / h), 0, gz - 1);
        return i + gx * (j + gy * k);
    }

    void buildHash(const MACWater3D& w3) {
        px.clear(); py.clear(); pz.clear(); pu.clear(); pv.clear(); pw.clear();
        for (const MACWater3D::Particle& p : w3.particles) {
            if (p.phase == MACWater3D::kPhaseAir || p.age < 0.0f) continue;
            px.push_back(p.x); py.push_back(p.y); pz.push_back(p.z); pu.push_back(p.u); pv.push_back(p.v); pw.push_back(p.w);
        }
        gx = std::max(1, (int)std::ceil(w3.nx * (double)w3.dx / h));
        gy = std::max(1, (int)std::ceil(w3.ny * (double)w3.dx / h));
        gz = std::max(1, (int)std::ceil(w3.nz * (double)w3.dx / h));
        const std::size_t n = px.size(), nc = (std::size_t)gx * gy * gz;
        cellStart.assign(nc + 1, 0);
        cellOf.resize(n);
        for (std::size_t q = 0; q < n; ++q) { cellOf[q] = cellIndex(px[q], py[q], pz[q]); ++cellStart[(std::size_t)cellOf[q] + 1]; }
        for (std::size_t c = 0; c < nc; ++c) cellStart[c + 1] += cellStart[c];
        order.resize(n);
        std::vector<int> fill(cellStart.begin(), cellStart.end() - 1);
        for (std::size_t q = 0; q < n; ++q) order[(std::size_t)fill[(std::size_t)cellOf[q]]++] = (int)q;
    }

    template <class F> void forNeighbours(float x, float y, float z, F&& f) const {
        const int ci = std::clamp((int)(x / h), 0, gx - 1), cj = std::clamp((int)(y / h), 0, gy - 1), ck = std::clamp((int)(z / h), 0, gz - 1);
        const float h2 = (float)(h * h);
        for (int k = std::max(0, ck - 1); k <= std::min(gz - 1, ck + 1); ++k)
            for (int j = std::max(0, cj - 1); j <= std::min(gy - 1, cj + 1); ++j)
                for (int i = std::max(0, ci - 1); i <= std::min(gx - 1, ci + 1); ++i) {
                    const int c = i + gx * (j + gy * k);
                    for (int s = cellStart[(std::size_t)c]; s < cellStart[(std::size_t)c + 1]; ++s) {
                        const int q = order[(std::size_t)s];
                        const float ex = x - px[(std::size_t)q], ey = y - py[(std::size_t)q], ez = z - pz[(std::size_t)q];
                        const float d2 = ex * ex + ey * ey + ez * ez;
                        if (d2 < h2) f(q, ex, ey, ez, std::sqrt(d2));
                    }
                }
    }

    static double phi(double I, double a, double b) { return (std::min(I, b) - std::min(I, a)) / (b - a); }

    // the grid velocity at x (MAC faces, trilinear) and the liquid mask
    static float faceSample(const std::vector<float>& f, int fx, int fy, int fz, double gxp, double gyp, double gzp) {
        const int i0 = std::clamp((int)std::floor(gxp), 0, fx - 2), j0 = std::clamp((int)std::floor(gyp), 0, fy - 2), k0 = std::clamp((int)std::floor(gzp), 0, fz - 2);
        const double tx = std::clamp(gxp - i0, 0.0, 1.0), ty = std::clamp(gyp - j0, 0.0, 1.0), tz = std::clamp(gzp - k0, 0.0, 1.0);
        auto at = [&](int i, int j, int k) { return (double)f[(std::size_t)i + (std::size_t)fx * ((std::size_t)j + (std::size_t)fy * k)]; };
        const double c00 = at(i0, j0, k0) * (1 - tx) + at(i0 + 1, j0, k0) * tx, c10 = at(i0, j0 + 1, k0) * (1 - tx) + at(i0 + 1, j0 + 1, k0) * tx;
        const double c01 = at(i0, j0, k0 + 1) * (1 - tx) + at(i0 + 1, j0, k0 + 1) * tx, c11 = at(i0, j0 + 1, k0 + 1) * (1 - tx) + at(i0 + 1, j0 + 1, k0 + 1) * tx;
        return (float)((c00 * (1 - ty) + c10 * ty) * (1 - tz) + (c01 * (1 - ty) + c11 * ty) * tz);
    }
    static void velocityAt(const MACWater3D& w3, float x, float y, float z, float& u, float& v, float& w) {
        const double d = w3.dx, X = x / d, Y = y / d, Z = z / d;
        u = faceSample(w3.u, w3.nx + 1, w3.ny, w3.nz, X, Y - 0.5, Z - 0.5);
        v = faceSample(w3.v, w3.nx, w3.ny + 1, w3.nz, X - 0.5, Y, Z - 0.5);
        w = faceSample(w3.w, w3.nx, w3.ny, w3.nz + 1, X - 0.5, Y - 0.5, Z);
    }
    static int cellState(const MACWater3D& w3, float x, float y, float z) {   // 0 air, 1 liquid under liquid (or solid), 2 liquid under air
        const int i = std::clamp((int)(x / w3.dx), 0, w3.nx - 1), j = std::clamp((int)(y / w3.dx), 0, w3.ny - 1), k = std::clamp((int)(z / w3.dx), 0, w3.nz - 1);
        const std::size_t c = (std::size_t)i + (std::size_t)w3.nx * ((std::size_t)j + (std::size_t)w3.ny * k);
        if (c >= w3.liquid.size() || !w3.liquid[c] || (c < w3.solid.size() && w3.solid[c])) return 0;
        if (j + 1 >= w3.ny) return 2;
        const std::size_t a = c + (std::size_t)w3.nx;
        return (w3.liquid[a] || (a < w3.solid.size() && w3.solid[a])) ? 1 : 2;
    }

    // One frame: generation from the frame's particles, then the motion of every secondary particle over the frame.
    // w3 must be synced (syncHostAll: u, v, w, liquid, solid; the host particles).
    void frame(const MACWater3D& w3, double frameDt, int ppc) {
        if (!on) return;
        const auto t0 = std::chrono::steady_clock::now();
        buildHash(w3);
        const double full = (double)std::max(1, ppc) * (4.0 / 3.0) * 3.14159265358979 * std::pow(h / w3.dx, 3.0);   // a full neighbourhood
        const std::size_t n = px.size();
        // 1. candidates: the moving particles (kinetic potential > 0)
        std::vector<int> cand;
        for (std::size_t q = 0; q < n; ++q) {
            const double e = 0.5 * ((double)pu[q] * pu[q] + (double)pv[q] * pv[q] + (double)pw[q] * pw[q]);
            if (e > kMin) cand.push_back((int)q);
        }
        // 2. normals (colour field, outward) of the candidates and of every particle near one: cells around candidates
        const std::size_t nc = (std::size_t)gx * gy * gz;
        std::vector<uint8_t> needN(nc, 0);
        for (int q : cand) {
            const int c = cellOf[(std::size_t)q], ci = c % gx, cj = (c / gx) % gy, ck = c / (gx * gy);
            for (int k = std::max(0, ck - 1); k <= std::min(gz - 1, ck + 1); ++k)
                for (int j = std::max(0, cj - 1); j <= std::min(gy - 1, cj + 1); ++j)
                    for (int i = std::max(0, ci - 1); i <= std::min(gx - 1, ci + 1); ++i) needN[(std::size_t)(i + gx * (j + gy * k))] = 1;
        }
        std::vector<int> nlist;
        for (std::size_t c = 0; c < nc; ++c)
            if (needN[c]) for (int s = cellStart[c]; s < cellStart[c + 1]; ++s) nlist.push_back(order[(std::size_t)s]);
        std::vector<float> nx_(n, 0.0f), ny_(n, 0.0f), nz_(n, 0.0f);
        std::vector<uint8_t> surf(n, 0);
        const unsigned threads = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
        auto parallel = [&](std::size_t count, auto&& body) {
            std::vector<std::thread> pool;
            for (unsigned t = 0; t < threads; ++t)
                pool.emplace_back([&, t]() { for (std::size_t a = t; a < count; a += threads) body(a); });
            for (auto& th : pool) th.join();
        };
        parallel(nlist.size(), [&](std::size_t a) {
            const int q = nlist[a];
            double gxs = 0, gys = 0, gzs = 0, ws = 0; int cnt = 0;
            forNeighbours(px[(std::size_t)q], py[(std::size_t)q], pz[(std::size_t)q], [&](int, float ex, float ey, float ez, float r) {
                const double W = 1.0 - r / h; gxs += ex * W; gys += ey * W; gzs += ez * W; ws += W; ++cnt; });
            const double len = std::sqrt(gxs * gxs + gys * gys + gzs * gzs);
            // a surface particle: the neighbourhood lopsided (|sum x_ij W| over h sum W) or thin
            if (ws > 0 && (len > 0.12 * h * ws || cnt < 0.6 * full)) {
                surf[(std::size_t)q] = 1;
                if (len > 1e-12) { nx_[(std::size_t)q] = (float)(gxs / len); ny_[(std::size_t)q] = (float)(gys / len); nz_[(std::size_t)q] = (float)(gzs / len); }
            }
        });
        // 3. the potentials of the candidates and the number to make
        std::vector<float> nNew(cand.size(), 0.0f), taV(cand.size(), 0.0f), wcV(cand.size(), 0.0f);
        parallel(cand.size(), [&](std::size_t a) {
            const int q = cand[a];
            const float x = px[(std::size_t)q], y = py[(std::size_t)q], z = pz[(std::size_t)q];
            const float u = pu[(std::size_t)q], v = pv[(std::size_t)q], w = pw[(std::size_t)q];
            double ta = 0.0, wc = 0.0;
            const bool sq = surf[(std::size_t)q] != 0;
            const float nqx = nx_[(std::size_t)q], nqy = ny_[(std::size_t)q], nqz = nz_[(std::size_t)q];
            forNeighbours(x, y, z, [&](int j, float ex, float ey, float ez, float r) {
                if (j == q || r < 1e-9f) return;
                const double W = 1.0 - r / h;
                const double du = u - pu[(std::size_t)j], dv = v - pv[(std::size_t)j], dw = w - pw[(std::size_t)j];
                const double dl = std::sqrt(du * du + dv * dv + dw * dw);
                if (dl > 1e-9) ta += dl * (1.0 - (du * ex + dv * ey + dw * ez) / (dl * r)) * W;
                if (sq && surf[(std::size_t)j]) {
                    // x_ji . n_i < 0: the neighbour lies behind the surface normal (a convex crest)
                    if (-(ex * nqx + ey * nqy + ez * nqz) < 0.0f)
                        wc += (1.0 - (nqx * nx_[(std::size_t)j] + nqy * ny_[(std::size_t)j] + nqz * nz_[(std::size_t)j])) * W;
                }
            });
            const double sp = std::sqrt((double)u * u + (double)v * v + (double)w * w);
            const double vn = sp > 1e-9 ? (u * nqx + v * nqy + w * nqz) / sp : 0.0;
            const double Ik = phi(0.5 * sp * sp, kMin, kMax);
            const double Ita = phi(ta, taMin, taMax);
            const double Iwc = (sq && vn >= 0.6) ? phi(wc, wcMin, wcMax) : 0.0;
            taV[a] = (float)ta; wcV[a] = (float)wc;
            nNew[a] = (float)(Ik * (kTa * Ita + kWc * Iwc) * frameDt);
        });
        for (std::size_t a = 0; a < cand.size(); ++a) { taSeenMax = std::max(taSeenMax, (double)taV[a]); wcSeenMax = std::max(wcSeenMax, (double)wcV[a]); }
        if (taSample.size() < 200000)
            for (std::size_t a = 0; a < cand.size() && taSample.size() < 200000; a += 7) { taSample.push_back(taV[a]); wcSample.push_back(wcV[a]); }
        // 4. make them (stochastic rounding), in a cylinder of radius half a cell along the particle's path over the frame
        std::uniform_real_distribution<float> U01(0.0f, 1.0f);
        std::exponential_distribution<float> foamDraw(1.0f / (float)std::max(1e-3, foamLife));
        for (std::size_t a = 0; a < cand.size(); ++a) {
            float want = nNew[a];
            int k = (int)want;
            if (U01(rng) < want - (float)k) ++k;
            if (k <= 0) continue;
            const int q = cand[a];
            const float x = px[(std::size_t)q], y = py[(std::size_t)q], z = pz[(std::size_t)q];
            const float u = pu[(std::size_t)q], v = pv[(std::size_t)q], w = pw[(std::size_t)q];
            const float sp = std::sqrt(u * u + v * v + w * w);
            // two unit vectors across the path
            float ax = 0, ay = 1, az = 0;
            if (std::fabs(v) > 0.9f * sp) { ax = 1; ay = 0; }
            float e1x = ay * w - az * v, e1y = az * u - ax * w, e1z = ax * v - ay * u;
            const float l1 = std::max(1e-9f, std::sqrt(e1x * e1x + e1y * e1y + e1z * e1z)); e1x /= l1; e1y /= l1; e1z /= l1;
            const float e2x = (v * e1z - w * e1y) / sp, e2y = (w * e1x - u * e1z) / sp, e2z = (u * e1y - v * e1x) / sp;
            for (int m = 0; m < k; ++m) {
                if ((int)ps.size() >= maxAlive) { ++capped; break; }
                const float rr = 0.5f * (float)w3.dx * std::sqrt(U01(rng)), th = 6.2831853f * U01(rng), hgt = U01(rng) * (float)std::min(h, (double)sp * frameDt);
                Particle s;
                s.x = x + rr * (std::cos(th) * e1x + std::sin(th) * e2x) - hgt * u / sp;
                s.y = y + rr * (std::cos(th) * e1y + std::sin(th) * e2y) - hgt * v / sp;
                s.z = z + rr * (std::cos(th) * e1z + std::sin(th) * e2z) - hgt * w / sp;
                s.u = u; s.v = v; s.w = w;
                const int st = cellState(w3, s.x, s.y, s.z);
                s.kind = st == 0 ? 2 : (st == 2 ? 1 : 0);
                s.r = s.kind == 0 ? 0.0004f + 0.0008f * U01(rng) * U01(rng) : (s.kind == 2 ? 0.0004f + 0.0006f * U01(rng) : 0.0003f + 0.0003f * U01(rng));
                s.life = 0.0f;
                s.ttl = s.kind == 1 ? foamDraw(rng) : 0.0f;
                ps.push_back(s);
                ++spawned[s.kind];
            }
        }
        // 5. motion over the frame (4 substeps)
        const int sub = 4;
        const float dt = (float)(frameDt / sub);
        const float g = w3.params.gravity;   // negative (y up)
        const float W = w3.nx * w3.dx, Hh = w3.ny * w3.dx, D = w3.nz * w3.dx;
        const float bt = (float)w3.effectiveBorderThickness() * w3.dx;
        for (int s = 0; s < sub; ++s) {
            std::vector<uint8_t> dead(ps.size(), 0);
            parallel(ps.size(), [&](std::size_t a) {
                Particle& p = ps[a];
                float fu, fv, fw;
                velocityAt(w3, p.x, p.y, p.z, fu, fv, fw);
                int cnt = 0;
                forNeighbours(p.x, p.y, p.z, [&](int, float, float, float, float) { ++cnt; });
                const double qf = cnt / full;
                const int st = cellState(w3, p.x, p.y, p.z);
                // transitions: a bubble out of the water's interior pops into foam; a drop that lands in water merges; foam
                // far from any water dissolves (it does not fly)
                if (p.kind == 0 && !(st == 1 && qf >= 0.3)) { p.kind = 1; p.ttl = -1.0f; }
                else if (p.kind == 2 && st != 0 && qf >= 0.15) { dead[a] = 2; return; }
                else if (p.kind == 1 && st == 0 && qf < 0.05) { dead[a] = 4; return; }
                if (p.kind == 0) {          // bubble: the water's velocity plus the rise speed, 20 ms response
                    const float a0 = 1.0f - std::exp(-dt / (float)tauBubble);
                    p.u += (fu - p.u) * a0; p.v += (fv + (float)uRise - p.v) * a0; p.w += (fw - p.w) * a0;
                } else if (p.kind == 1) {   // foam: with the water, along the surface
                    p.u = fu; p.v = std::min(fv, 0.05f); p.w = fw;
                } else {                    // drop: gravity and air drag (C_d 0.5, air / water density 1.2e-3)
                    const float sp = std::sqrt(p.u * p.u + p.v * p.v + p.w * p.w);
                    const float k = 0.375f * 0.5f * 1.2e-3f * sp / std::max(1e-4f, p.r);
                    p.u -= dt * k * p.u; p.v += dt * (g - k * p.v); p.w -= dt * k * p.w;
                }
                p.x += dt * p.u; p.y += dt * p.v; p.z += dt * p.w;
                // the box: walls stop the motion across them; the open top and the outlet side let them leave
                if (p.x < bt) { p.x = bt; p.u = 0.0f; }
                if (p.z < bt) { p.z = bt; p.w = 0.0f; }
                if (p.z > D - bt) { p.z = D - bt; p.w = 0.0f; }
                if (p.y < bt) { p.y = bt; p.v = 0.0f; }
                if (p.y > Hh || p.x > W - bt) { dead[a] = 3; return; }
                p.life += dt;
            });
            std::size_t keep = 0;
            for (std::size_t a = 0; a < ps.size(); ++a) {
                Particle& p = ps[a];
                if (dead[a] == 2) { ++merged; continue; }
                if (dead[a] == 3) { ++left; continue; }
                if (dead[a] == 4) { ++dissolved; continue; }
                if (p.kind == 1 && p.ttl < 0.0f) { ++popped; p.ttl = foamDraw(rng); }   // just popped: its foam life
                if (p.kind == 1) { p.ttl -= dt; if (p.ttl <= 0.0f) { ++dissolved; continue; } }
                if (p.kind == 0 && p.life > maxBubbleLife) { ++dissolved; continue; }
                if (p.kind == 2 && p.life > maxDropLife) { ++dissolved; continue; }
                ps[keep++] = p;
            }
            ps.resize(keep);
        }
        long long alive[3] = {0, 0, 0};
        for (const Particle& p : ps) ++alive[p.kind];
        for (int k = 0; k < 3; ++k) aliveMax[k] = std::max(aliveMax[k], alive[k]);
        ++frames;
        msTotal += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    // the small form for the renderer: per particle x, y, z (grid metres), radius (m), kind (0 bubble, 1 foam, 2 drop)
    std::vector<float> smallForm() const {
        std::vector<float> a;
        a.reserve(ps.size() * 5);
        for (const Particle& p : ps) { a.push_back(p.x); a.push_back(p.y); a.push_back(p.z); a.push_back(p.r); a.push_back((float)p.kind); }
        return a;
    }
};

}  // namespace secondary
