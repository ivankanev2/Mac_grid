// Plan step 30 (2026-12-02): accuracy of the single-phase level set (Sim/Water3D/water3d_cuda_levelset.cuh) and of the
// normals and the curvature taken from it.  Included by tools/water3d_benchmark.cpp (after its helpers).
//
//   build/Water3DBenchmark --ls-test [--ls-case sphere|sine|flat|all] [--ls-seed exact|lattice|jitter|all]
//                          [--ls-sizes 5,10,20] [--ls-kernel R] [--ls-radius r] [--ls-dump DIR]
//
// Cases, in cells of dx = 2 mm (the rig's; everything scales with dx):
//   sphere  a drop of radius a = size cells (centre off the lattice), no gravity, no step;
//   sine    a pool whose surface is y = y0 + A sin(2 pi x / lambda), lambda = size cells, steepness A k = 0.3, uniform in z;
//   flat    a pool at rest 10.37 cells deep (size ignored).
// Seeds: exact = the exact signed distance at the cell centres (no particles: the curvature stencil's own error); lattice =
// the simulator's 2 x 2 x 2 particles per cell kept where the PARTICLE is inside the shape (the surface staircased at the
// particle spacing, not the cell), held at the particles' bound half a cell off the box walls as a step would; jitter = the
// same with every particle placed at random in its sub-cell (the disorder of moving water).  Particle seeds go through
// MACWater3D::levelSetSnapshot (the build a step with --level-set runs: Zhu & Bridson with wall mirrors, redistancing,
// curvature on the card).
// Measured at every zero crossing on the segments between neighbouring open cell centres (linear interpolation of phi):
//   position: the crossing's distance from the reference surface (cells; sphere: the particles' volume radius; flat: the
//             particles' volume height; sine: the curve, shifted by the particles' volume excess), bias and rms;
//   normal:   angle between grad phi (interpolated to the crossing) and the exact normal at the nearest surface point;
//   kappa:    div(grad phi / |grad phi|) = 1/R1 + 1/R2 (sphere 2 / a), interpolated to the crossing as the two-phase
//             surface tension does (tpFaceKappaDev: weights |phi| of the other cell), against the exact value at the nearest
//             surface point; normalised by the reference curvature (sphere 2 / a, sine the crest's A k^2); raw and after one
//             [1 2 1]^3 smoothing over the cells within 1.5 cells of the surface (kappa_s);
//   volume:   the level set's volume under its zero level against the particles' (sphere, flat).
// Lines LS_TEST (one per case, size and seed); --ls-dump DIR writes the crossings per case as CSV.

#pragma once

// (needs <filesystem> and <random>: included at the top of water3d_benchmark.cpp; this file is included inside its namespace)

namespace lstest {

constexpr double kLsPi = 3.14159265358979323846;

struct G {
    int nx = 0, ny = 0, nz = 0, bt = 2;
    double dx = 0.002;
    std::size_t id(int i, int j, int k) const { return (std::size_t)i + (std::size_t)nx * ((std::size_t)j + (std::size_t)ny * k); }
    bool open(int i, int j, int k) const { return i >= bt && j >= bt && k >= bt && i < nx - bt && j < ny - bt && k < nz - bt; }
};

// The host copy of tpLsCurvatureKernel (central differences; |kappa| <= 1 / dx) and its gradient.
inline void curvatureHost(const std::vector<float>& phi, const G& g, std::vector<float>& kap, std::vector<float>& grad) {
    kap.assign(phi.size(), 0.0f);
    grad.assign(phi.size() * 3, 0.0f);
    const double inv = 1.0 / g.dx;
    auto at = [&](int i, int j, int k) {
        i = std::clamp(i, 0, g.nx - 1); j = std::clamp(j, 0, g.ny - 1); k = std::clamp(k, 0, g.nz - 1);
        return (double)phi[g.id(i, j, k)];
    };
    for (int k = 0; k < g.nz; ++k)
        for (int j = 0; j < g.ny; ++j)
            for (int i = 0; i < g.nx; ++i) {
                const double px = 0.5 * (at(i + 1, j, k) - at(i - 1, j, k)) * inv, py = 0.5 * (at(i, j + 1, k) - at(i, j - 1, k)) * inv;
                const double pz = 0.5 * (at(i, j, k + 1) - at(i, j, k - 1)) * inv;
                const std::size_t c = g.id(i, j, k);
                grad[3 * c] = (float)px; grad[3 * c + 1] = (float)py; grad[3 * c + 2] = (float)pz;
                const double ce = at(i, j, k);
                const double pxx = (at(i + 1, j, k) - 2.0 * ce + at(i - 1, j, k)) * inv * inv;
                const double pyy = (at(i, j + 1, k) - 2.0 * ce + at(i, j - 1, k)) * inv * inv;
                const double pzz = (at(i, j, k + 1) - 2.0 * ce + at(i, j, k - 1)) * inv * inv;
                const double pxy = 0.25 * (at(i + 1, j + 1, k) - at(i + 1, j - 1, k) - at(i - 1, j + 1, k) + at(i - 1, j - 1, k)) * inv * inv;
                const double pxz = 0.25 * (at(i + 1, j, k + 1) - at(i + 1, j, k - 1) - at(i - 1, j, k + 1) + at(i - 1, j, k - 1)) * inv * inv;
                const double pyz = 0.25 * (at(i, j + 1, k + 1) - at(i, j + 1, k - 1) - at(i, j - 1, k + 1) + at(i, j - 1, k - 1)) * inv * inv;
                const double g2 = px * px + py * py + pz * pz;
                double kk = 0.0;
                if (g2 > 1.0e-8) {
                    const double gl = std::sqrt(g2);
                    kk = (pxx * (py * py + pz * pz) + pyy * (px * px + pz * pz) + pzz * (px * px + py * py) - 2.0 * px * py * pxy -
                          2.0 * px * pz * pxz - 2.0 * py * pz * pyz) / (g2 * gl);
                }
                kap[c] = (float)std::clamp(kk, -inv, inv);
            }
}

// One [1 2 1]^3 pass over the open cells within 1.5 cells of the surface (the rest unchanged).
inline std::vector<float> smoothKappa(const std::vector<float>& kap, const std::vector<float>& phi, const G& g) {
    std::vector<float> out = kap;
    for (int k = 0; k < g.nz; ++k)
        for (int j = 0; j < g.ny; ++j)
            for (int i = 0; i < g.nx; ++i) {
                if (!g.open(i, j, k) || std::fabs(phi[g.id(i, j, k)]) > 1.5 * g.dx) continue;
                double s = 0.0, ws = 0.0;
                for (int c = -1; c <= 1; ++c)
                    for (int b = -1; b <= 1; ++b)
                        for (int a = -1; a <= 1; ++a) {
                            const int ii = i + a, jj = j + b, kk = k + c;
                            if (!g.open(ii, jj, kk) || std::fabs(phi[g.id(ii, jj, kk)]) > 1.5 * g.dx) continue;
                            const double w = (a == 0 ? 2.0 : 1.0) * (b == 0 ? 2.0 : 1.0) * (c == 0 ? 2.0 : 1.0);
                            s += w * kap[g.id(ii, jj, kk)]; ws += w;
                        }
                if (ws > 0.0) out[g.id(i, j, k)] = (float)(s / ws);
            }
    return out;
}

struct Crossing { double x, y, z, kap, kapS, n[3]; };

// The zero crossings on the segments between neighbouring open cell centres (keep(x, y, z) filters by place).
template <typename Keep>
std::vector<Crossing> crossings(const std::vector<float>& phi, const std::vector<float>& kap, const std::vector<float>& kapS,
                                const std::vector<float>& grad, const G& g, Keep keep) {
    std::vector<Crossing> out;
    for (int k = 0; k < g.nz; ++k)
        for (int j = 0; j < g.ny; ++j)
            for (int i = 0; i < g.nx; ++i) {
                if (!g.open(i, j, k)) continue;
                const int d[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
                for (int a = 0; a < 3; ++a) {
                    const int ii = i + d[a][0], jj = j + d[a][1], kk = k + d[a][2];
                    if (!g.open(ii, jj, kk)) continue;
                    const std::size_t ca = g.id(i, j, k), cb = g.id(ii, jj, kk);
                    const double pa = phi[ca], pb = phi[cb];
                    if ((pa < 0.0) == (pb < 0.0)) continue;
                    const double t = pa / (pa - pb);
                    Crossing c;
                    c.x = (i + 0.5 + t * d[a][0]) * g.dx; c.y = (j + 0.5 + t * d[a][1]) * g.dx; c.z = (k + 0.5 + t * d[a][2]) * g.dx;
                    if (!keep(c.x, c.y, c.z)) continue;
                    const double wa = std::fabs(pb), wb = std::fabs(pa), ws = std::max(1.0e-30, wa + wb);   // tpFaceKappaDev
                    c.kap = (wa * kap[ca] + wb * kap[cb]) / ws;
                    c.kapS = (wa * kapS[ca] + wb * kapS[cb]) / ws;
                    double n[3], nl = 0.0;
                    for (int q = 0; q < 3; ++q) { n[q] = (1.0 - t) * grad[3 * ca + q] + t * grad[3 * cb + q]; nl += n[q] * n[q]; }
                    nl = std::sqrt(std::max(1.0e-30, nl));
                    for (int q = 0; q < 3; ++q) c.n[q] = n[q] / nl;
                    out.push_back(c);
                }
            }
    return out;
}

struct Stats {
    double sum = 0.0, sum2 = 0.0, maxAbs = 0.0;
    std::vector<double> abs;
    long long n = 0;
    void add(double v) { sum += v; sum2 += v * v; maxAbs = std::max(maxAbs, std::fabs(v)); abs.push_back(std::fabs(v)); ++n; }
    double mean() const { return n ? sum / n : 0.0; }
    double rms() const { return n ? std::sqrt(sum2 / n) : 0.0; }
    double pct(double q) const {
        if (abs.empty()) return 0.0;
        std::vector<double> v = abs;
        std::sort(v.begin(), v.end());
        return v[(std::size_t)std::min(v.size() - 1, (std::size_t)(q * v.size()))];
    }
};

// The nearest point of the curve y = y0 + A sin(k x + ph) to (px, py): Newton on the squared distance from x = px.
inline double sineNearestX(double px, double py, double y0, double A, double kw, double ph) {
    double x = px;
    for (int it = 0; it < 30; ++it) {
        const double s = std::sin(kw * x + ph), c = std::cos(kw * x + ph);
        const double y = y0 + A * s, yp = A * kw * c, ypp = -A * kw * kw * s;
        const double f = (x - px) + (y - py) * yp;            // d/dx of half the squared distance
        const double fp = 1.0 + yp * yp + (y - py) * ypp;
        if (std::fabs(fp) < 1.0e-12) break;
        const double dxs = f / fp;
        x -= dxs;
        if (std::fabs(dxs) < 1.0e-13) break;
    }
    return x;
}

inline int runLevelSetTest(int argc, char** argv) {
    std::string cases = "all", seeds = "all", sizesText = "5,10,20", dump;
    stringArg(argc, argv, "--ls-case", cases);
    stringArg(argc, argv, "--ls-seed", seeds);
    stringArg(argc, argv, "--ls-sizes", sizesText);
    stringArg(argc, argv, "--ls-dump", dump);
    float kernelS = -1.0f, radiusS = -1.0f;
    { std::string t; if (stringArg(argc, argv, "--ls-kernel", t)) kernelS = std::strtof(t.c_str(), nullptr); }
    { std::string t; if (stringArg(argc, argv, "--ls-radius", t)) radiusS = std::strtof(t.c_str(), nullptr); }
    int smoothPasses = 1;   // --ls-smooth N: the [1 2 1]^3 passes of kappa_s
    { std::string t; if (stringArg(argc, argv, "--ls-smooth", t)) smoothPasses = std::max(0, std::atoi(t.c_str())); }
    std::vector<int> sizes;
    { std::stringstream ss(sizesText); std::string it; while (std::getline(ss, it, ',')) if (!it.empty()) sizes.push_back(std::atoi(it.c_str())); }
    auto want = [](const std::string& list, const char* item) { return list == "all" || list.find(item) != std::string::npos; };
    std::vector<std::string> caseList, seedList;
    for (const char* c : {"sphere", "sine", "flat"}) if (want(cases, c)) caseList.push_back(c);
    for (const char* s : {"exact", "lattice", "jitter"}) if (want(seeds, s)) seedList.push_back(s);
    if (!dump.empty()) { std::error_code ec; std::filesystem::create_directories(dump, ec); }
    int failures = 0;
    const double dx = 0.002;
    for (const std::string& cs : caseList) {
        const std::vector<int> sz = (cs == "flat") ? std::vector<int>{0} : sizes;
        for (int size : sz) {
            // the grid and the shape (cells)
            G g;
            g.dx = dx;
            const int bt = g.bt;
            double cx = 0, cy = 0, cz = 0, a = 0;                   // sphere
            double y0 = 0, A = 0, kw = 0, ph = 0.37;                // sine (metres)
            double H = 0;                                           // flat (metres)
            if (cs == "sphere") {
                const int n = 2 * size + 16;
                g.nx = g.ny = g.nz = n;
                cx = (0.5 * n + 0.31) * dx; cy = (0.5 * n + 0.17) * dx; cz = (0.5 * n + 0.43) * dx;
                a = size * dx;
            } else if (cs == "sine") {
                g.nx = std::max(4 * size, 40) + 2 * bt + 12;
                g.ny = bt + 12 + 10 + bt;
                g.nz = 16 + 2 * bt;
                kw = 2.0 * kLsPi / (size * dx);
                A = 0.3 / kw;
                y0 = (bt + 12.21) * dx;
            } else {
                g.nx = g.nz = 24 + 2 * bt;
                g.ny = bt + 10 + 10 + bt;
                H = (bt + 10.37) * dx;
            }
            auto inside = [&](double x, double y, double z) {
                if (cs == "sphere") return (x - cx) * (x - cx) + (y - cy) * (y - cy) + (z - cz) * (z - cz) < a * a;
                if (cs == "sine") return y < y0 + A * std::sin(kw * x + ph);
                return y < H;
            };
            auto exactPhi = [&](double x, double y, double z) {
                if (cs == "sphere") return std::sqrt((x - cx) * (x - cx) + (y - cy) * (y - cy) + (z - cz) * (z - cz)) - a;
                if (cs == "sine") {
                    const double xs = sineNearestX(x, y, y0, A, kw, ph);
                    const double ys = y0 + A * std::sin(kw * xs + ph);
                    const double d = std::sqrt((x - xs) * (x - xs) + (y - ys) * (y - ys));
                    return (y < y0 + A * std::sin(kw * x + ph)) ? -d : d;
                }
                return y - H;
            };
            for (const std::string& sd : seedList) {
                std::vector<float> phi, kap, grad, raw;
                double volLs = 0.0, volP = 0.0;
                float ms = 0.0f;
                long long particles = 0;
                double refShift = 0.0;   // the reference surface's shift from the particles' volume (sphere: radius; flat / sine: height)
                if (sd == "exact") {
                    phi.assign((std::size_t)g.nx * g.ny * g.nz, 0.0f);
                    for (int k = 0; k < g.nz; ++k)
                        for (int j = 0; j < g.ny; ++j)
                            for (int i = 0; i < g.nx; ++i)
                                phi[g.id(i, j, k)] = (float)exactPhi((i + 0.5) * dx, (j + 0.5) * dx, (k + 0.5) * dx);
                    curvatureHost(phi, g, kap, grad);
                } else {
                    auto simPtr = std::make_unique<MACWater3D>(g.nx, g.ny, g.nz, (float)dx, 0.002f);
                    MACWater3D& sim = *simPtr;
                    sim.setBackendPreference(MACWater3D::BackendPreference::CUDA);
                    MACWater3D::Params p = sim.params;
                    p.twoPhase = false;
                    p.borderThickness = bt;
                    p.particlesPerCell = 8;
                    if (kernelS > 0.0f) p.levelSetKernel = kernelS;
                    if (radiusS >= 0.0f) p.levelSetRadius = radiusS;
                    sim.setParams(p);
                    g.bt = sim.effectiveBorderThickness();
                    std::mt19937 rng(12345u + (unsigned)size * 7u + (sd == "jitter" ? 1000u : 0u));
                    std::uniform_real_distribution<double> U(0.0, 1.0);
                    std::vector<MACWater3D::Vec3> pos, vel;
                    const double lo[3] = {(g.bt + 0.5) * dx, (g.bt + 0.5) * dx, (g.bt + 0.5) * dx};
                    const double hi[3] = {(g.nx - g.bt - 0.5) * dx, (g.ny - g.bt - 0.5) * dx, (g.nz - g.bt - 0.5) * dx};
                    for (int k = g.bt; k < g.nz - g.bt; ++k)
                        for (int j = g.bt; j < g.ny - g.bt; ++j)
                            for (int i = g.bt; i < g.nx - g.bt; ++i)
                                for (int c = 0; c < 2; ++c)
                                    for (int b = 0; b < 2; ++b)
                                        for (int aa = 0; aa < 2; ++aa) {
                                            const double ox = sd == "jitter" ? U(rng) : 0.5, oy = sd == "jitter" ? U(rng) : 0.5, oz = sd == "jitter" ? U(rng) : 0.5;
                                            double x = (i + (aa + ox) * 0.5) * dx, y = (j + (b + oy) * 0.5) * dx, z = (k + (c + oz) * 0.5) * dx;
                                            if (!inside(x, y, z)) continue;
                                            x = std::clamp(x, lo[0], hi[0]); y = std::clamp(y, lo[1], hi[1]); z = std::clamp(z, lo[2], hi[2]);
                                            pos.push_back({(float)x, (float)y, (float)z});
                                            vel.push_back({0.0f, 0.0f, 0.0f});
                                        }
                    ensureParticleCapacity(sim, pos.size());
                    sim.addParticlesDirect(pos, vel);
                    particles = (long long)pos.size();
                    if (!sim.isCudaEnabled() || !sim.levelSetSnapshot(&phi, &kap, &grad, &ms, &volLs, &raw)) {
                        std::cout << "LS_TEST case=" << cs << " size=" << size << " seed=" << sd << " FAILED (no level set: the card is needed)\n";
                        ++failures;
                        continue;
                    }
                    const double Vp = dx * dx * dx / 8.0;
                    volP = (double)particles * Vp;
                    if (cs == "sphere") refShift = std::cbrt(3.0 * volP / (4.0 * kLsPi)) - a;
                    else {
                        const double area = (double)(g.nx - 2 * g.bt) * (g.nz - 2 * g.bt) * dx * dx;
                        // the shape's own volume over the open floor (sine: its mean height is y0, exactly over whole wavelengths
                        // only, so integrate it per column of particles)
                        double shapeV = 0.0;
                        if (cs == "flat") shapeV = area * (H - g.bt * dx);
                        else {
                            const int samples = 64;
                            for (int i = g.bt; i < g.nx - g.bt; ++i)
                                for (int s = 0; s < samples; ++s) {
                                    const double x = (i + (s + 0.5) / samples) * dx;
                                    shapeV += (y0 + A * std::sin(kw * x + ph) - g.bt * dx) * (dx / samples) * (g.nz - 2 * g.bt) * dx;
                                }
                        }
                        refShift = (volP - shapeV) / area;
                    }
                }
                // variants of the same particles: ls = the card's level set (redistanced) and its curvature; raw = the
                // Zhu-Bridson field before the redistancing, curvature on the host; rawn = raw / |grad raw| (the gradient by
                // central differences), curvature on the host
                std::vector<std::string> variants;
                if (sd == "exact") variants = {"exact"};
                else variants = {"ls", "raw", "rawn"};
                const std::vector<float> phiLs = phi, kapLs = kap, gradLs = grad;
                for (const std::string& vr : variants) {
                    if (vr == "raw" || vr == "rawn") {
                        phi = raw;
                        if (vr == "rawn") {
                            std::vector<float> k0, g0;
                            curvatureHost(raw, g, k0, g0);
                            for (std::size_t c = 0; c < phi.size(); ++c) {
                                const double gl = std::sqrt((double)g0[3 * c] * g0[3 * c] + (double)g0[3 * c + 1] * g0[3 * c + 1] + (double)g0[3 * c + 2] * g0[3 * c + 2]);
                                phi[c] = (float)(raw[c] / std::max(0.05, gl));
                            }
                        }
                        curvatureHost(phi, g, kap, grad);
                    } else if (vr == "ls") { phi = phiLs; kap = kapLs; grad = gradLs; }
                    std::vector<float> kapS = kap;
                    for (int sp = 0; sp < smoothPasses; ++sp) kapS = smoothKappa(kapS, phi, g);
                    // where to measure: sphere everywhere; sine away from the x walls (6 cells); flat: interior and wall columns apart
                    const double margin = (g.bt + 6) * dx;
                    auto keepAll = [&](double x, double, double z) {
                        if (cs == "sine") return x > margin && x < (g.nx * dx - margin) && z > (g.bt + 3) * dx && z < (g.nz - g.bt - 3) * dx;
                        if (cs == "flat") return x > (g.bt + 3) * dx && x < (g.nx - g.bt - 3) * dx && z > (g.bt + 3) * dx && z < (g.nz - g.bt - 3) * dx;
                        return true;
                    };
                    std::vector<Crossing> cr = crossings(phi, kap, kapS, grad, g, keepAll);
                    Stats pos, nrm, kr, ks;
                    double kRef = 0.0;
                    if (cs == "sphere") kRef = 2.0 / (a + refShift);
                    else if (cs == "sine") kRef = A * kw * kw;
                    std::ofstream dumpCsv;
                    if (!dump.empty()) {
                        dumpCsv.open(dump + "/ls_" + cs + "_" + std::to_string(size) + "_" + sd + "_" + vr + ".csv");
                        dumpCsv << "x_m,y_m,z_m,pos_err_cells,kappa,kappa_s,kappa_exact,normal_err_deg\n";
                    }
                    for (const Crossing& c : cr) {
                        double perr = 0.0, kex = 0.0, nex[3] = {0, 0, 0};
                        if (cs == "sphere") {
                            const double rx = c.x - cx, ry = c.y - cy, rz = c.z - cz, rr = std::sqrt(rx * rx + ry * ry + rz * rz);
                            perr = (rr - (a + refShift)) / dx;
                            kex = 2.0 / (a + refShift);
                            nex[0] = rx / rr; nex[1] = ry / rr; nex[2] = rz / rr;
                        } else if (cs == "sine") {
                            const double yy0 = y0 + refShift;
                            const double xs = sineNearestX(c.x, c.y, yy0, A, kw, ph);
                            const double ys = yy0 + A * std::sin(kw * xs + ph);
                            const double dd = std::sqrt((c.x - xs) * (c.x - xs) + (c.y - ys) * (c.y - ys));
                            perr = ((c.y < yy0 + A * std::sin(kw * c.x + ph)) ? -dd : dd) / dx;
                            const double yp = A * kw * std::cos(kw * xs + ph), ypp = -A * kw * kw * std::sin(kw * xs + ph);
                            kex = -ypp / std::pow(1.0 + yp * yp, 1.5);
                            const double nl = std::sqrt(1.0 + yp * yp);
                            nex[0] = -yp / nl; nex[1] = 1.0 / nl; nex[2] = 0.0;
                        } else {
                            perr = (c.y - (H + refShift)) / dx;
                            kex = 0.0;
                            nex[1] = 1.0;
                        }
                        pos.add(perr);
                        const double dot = std::clamp(c.n[0] * nex[0] + c.n[1] * nex[1] + c.n[2] * nex[2], -1.0, 1.0);
                        nrm.add(std::acos(dot) * 180.0 / kLsPi);
                        const double norm = (kRef > 0.0) ? kRef : 1.0 / dx;   // flat: in 1 / dx
                        kr.add((c.kap - kex) / norm);
                        ks.add((c.kapS - kex) / norm);
                        if (dumpCsv.is_open())
                            dumpCsv << c.x << "," << c.y << "," << c.z << "," << perr << "," << c.kap << "," << c.kapS << "," << kex << "," << std::acos(dot) * 180.0 / kLsPi << "\n";
                    }
                    // flat: the columns next to the x / z walls (the mirror images' test)
                    std::string wallText;
                    if (cs == "flat") {
                        auto keepWall = [&](double x, double, double z) {
                            const bool nearX = x < (g.bt + 1) * dx || x > (g.nx - g.bt - 1) * dx, nearZ = z < (g.bt + 1) * dx || z > (g.nz - g.bt - 1) * dx;
                            return nearX || nearZ;
                        };
                        Stats w;
                        for (const Crossing& c : crossings(phi, kap, kapS, grad, g, keepWall)) w.add((c.y - (H + refShift)) / dx);
                        std::ostringstream os;
                        os << " wall_pos_bias_cells=" << std::setprecision(4) << w.mean() << " wall_pos_rms_cells=" << w.rms() << " wall_crossings=" << w.n;
                        wallText = os.str();
                    }
                    std::cout << std::setprecision(5) << "LS_TEST case=" << cs << " size=" << size << " seed=" << sd << " variant=" << vr << " smooth_passes=" << smoothPasses << " particles=" << particles
                              << " grid=" << g.nx << "x" << g.ny << "x" << g.nz << " build_ms=" << ms
                              << " vol_ratio=" << (volP > 0.0 ? volLs / volP : 0.0) << " ref_shift_cells=" << refShift / dx
                              << " crossings=" << pos.n << " pos_bias_cells=" << pos.mean() << " pos_rms_cells=" << pos.rms() << " pos_p95_cells=" << pos.pct(0.95)
                              << " normal_deg_mean=" << nrm.mean() << " normal_deg_p95=" << nrm.pct(0.95) << " normal_deg_max=" << nrm.maxAbs
                              << " kappa_ref_per_m=" << kRef << " kappa_bias=" << kr.mean() << " kappa_rms=" << kr.rms() << " kappa_p95=" << kr.pct(0.95)
                              << " kappa_s_bias=" << ks.mean() << " kappa_s_rms=" << ks.rms() << " kappa_s_p95=" << ks.pct(0.95) << wallText
                              << (cs == "flat" ? " (kappa in 1/dx)" : " (kappa relative to the reference)") << std::endl;
                }
            }
        }
    }
    return failures > 0 ? 1 : 0;
}

// Plan step 31 (2026-12-02): a drop under surface tension (Params::capillaryPressure), no gravity.
//
//   build/Water3DBenchmark --cap-test --backend gpu [--cap-sizes 5,10] [--cap-eps 0.1] [--cap-periods 2.5] [--cap-time S]
//                          [--cap-dt-max 0.002] [--cap-frame-ms 4] [--cap-dump DIR]
//                          + the benchmark's --solver-fixes 1 / --fix-param NAME=VALUE (e.g. capillaryPressure=1)
//
// A drop of a = size cells (dx = 2 mm), its centre off the lattice, in a box of 2a + 16 cells, seeded 2 x 2 x 2 particles
// per cell at random in their sub-cells (fixed seed) inside an ellipsoid stretched by 1 + eps along x and 1 / sqrt(1 + eps)
// across (the volume of the sphere; eps = 0: the sphere).  Water: sigma (Params::surfaceTension, or 0.072 N/m), rho 1000,
// nu 1e-6 m^2/s, no gravity; step cap --cap-dt-max (the capillary limit joins it when the jump is on).
// Per frame (CAP_FRAME): the aspect ratio sqrt(Ixx / ((Iyy + Izz) / 2)) of the particles' second moments about their centroid
// (a/b of the ellipsoid), the fastest particle and the rms speed, the level set's volume over the particles' volume
// (MACWater3D::levelSetSnapshot), the spread of the level set's zero crossings' distance from the centroid (rms and max - min,
// cells), the particles farther than 2 a from the centroid.  Summary (CAP_TEST): eps > 0: the period from the crossings of
// aspect = 1 against Rayleigh's mode 2, T = 2 pi / sqrt(8 sigma / (rho R^3)) (R: the particles' volume radius), and the
// amplitude kept per period; always: the largest speed after the start, the shape spread and the volume at the end.
inline int runCapillaryTest(int argc, char** argv, const Options& optIn) {
    std::string sizesText = "5,10", dump;
    stringArg(argc, argv, "--cap-sizes", sizesText);
    stringArg(argc, argv, "--cap-dump", dump);
    double eps = 0.0, periods = 2.5, dtMaxReal = 0.002, frameMs = 4.0, tEndArg = -1.0;
    { std::string t; if (stringArg(argc, argv, "--cap-eps", t)) eps = std::atof(t.c_str()); }
    { std::string t; if (stringArg(argc, argv, "--cap-periods", t)) periods = std::atof(t.c_str()); }
    { std::string t; if (stringArg(argc, argv, "--cap-dt-max", t)) dtMaxReal = std::atof(t.c_str()); }
    { std::string t; if (stringArg(argc, argv, "--cap-frame-ms", t)) frameMs = std::max(0.1, std::atof(t.c_str())); }
    { std::string t; if (stringArg(argc, argv, "--cap-time", t)) tEndArg = std::atof(t.c_str()); }
    std::vector<int> sizes;
    { std::stringstream ss(sizesText); std::string it; while (std::getline(ss, it, ',')) if (!it.empty()) sizes.push_back(std::atoi(it.c_str())); }
    if (!dump.empty()) { std::error_code ec; std::filesystem::create_directories(dump, ec); }
    const double dx = 0.002;
    int failures = 0;
    for (int a : sizes) {
        const int n = 2 * a + 16;
        Options opt = optIn;
        opt.boxSize = (float)(n * dx);
        opt.dtCap = (float)(dtMaxReal / std::sqrt((double)opt.boxSize));   // openSession: dtMax = dtCap sqrt(box)
        RunSpec r;
        r.scene = "drop";
        r.nx = r.ny = r.nz = n;
        r.gpu = opt.backend != "cpu";
        Session s = openSession(r, opt);
        MACWater3D& sim = *s.sim;
        {
            MACWater3D::Params p = sim.params;
            p.gravity = 0.0f;
            p.viscosity = 1.0e-6f;
            sim.setParams(p);
        }
        const int bt = sim.effectiveBorderThickness();
        const double cx = (0.5 * n + 0.31) * dx, cy = (0.5 * n + 0.17) * dx, cz = (0.5 * n + 0.43) * dx;
        const double R0 = a * dx, ax = R0 * (1.0 + eps), ar = R0 / std::sqrt(1.0 + eps);
        std::vector<MACWater3D::Vec3> pos, vel;
        std::mt19937 rng(777u + (unsigned)a);
        std::uniform_real_distribution<double> U(0.0, 1.0);
        for (int k = bt; k < n - bt; ++k)
            for (int j = bt; j < n - bt; ++j)
                for (int i = bt; i < n - bt; ++i)
                    for (int c = 0; c < 2; ++c)
                        for (int b = 0; b < 2; ++b)
                            for (int q = 0; q < 2; ++q) {
                                const double x = (i + (q + U(rng)) * 0.5) * dx, y = (j + (b + U(rng)) * 0.5) * dx, z = (k + (c + U(rng)) * 0.5) * dx;
                                const double e = (x - cx) * (x - cx) / (ax * ax) + ((y - cy) * (y - cy) + (z - cz) * (z - cz)) / (ar * ar);
                                if (e >= 1.0) continue;
                                pos.push_back({(float)x, (float)y, (float)z});
                                vel.push_back({0.0f, 0.0f, 0.0f});
                            }
        seedSession(s, pos, vel, r);
        if (!sim.isCudaEnabled()) {
            std::cout << "CAP_TEST size=" << a << " FAILED (the card is needed)\n";
            ++failures;
            continue;
        }
        const double Vp = dx * dx * dx / (double)std::max(1, sim.params.particlesPerCell);
        const long long particles0 = (long long)pos.size();
        const double Rv = std::cbrt(3.0 * (double)particles0 * Vp / (4.0 * kLsPi));
        const double sigma = sim.params.surfaceTension > 0.0f ? (double)sim.params.surfaceTension : 0.072;
        const double rho = (double)sim.params.liquidDensity;
        const double tRay = 2.0 * kLsPi / std::sqrt(8.0 * sigma / (rho * Rv * Rv * Rv));
        const double tEnd = tEndArg > 0.0 ? tEndArg : periods * tRay;
        std::ofstream out;
        if (!dump.empty()) {
            out.open(dump + "/cap_drop_a" + std::to_string(a) + ".csv");
            out << "t_s,aspect,vmax_m_s,vrms_m_s,vol_ls_over_particles,r_rms_cells,r_span_cells,far,particles\n";
        }
        struct Frame { double t, aspect, vmax, vrms, volRatio, rRms, rSpan; long long far, count; };
        std::vector<Frame> frames;
        auto frame = [&]() {
            sim.syncHostParticles();
            double sx = 0, sy = 0, sz = 0;
            long long cnt = 0;
            for (const MACWater3D::Particle& p : sim.particles) { if (p.phase == MACWater3D::kPhaseAir) continue; sx += p.x; sy += p.y; sz += p.z; ++cnt; }
            Frame f{};
            f.t = s.health.simulated;
            f.count = cnt;
            if (cnt == 0) { frames.push_back(f); return; }
            const double mx = sx / cnt, my = sy / cnt, mz = sz / cnt;
            double ixx = 0, iyy = 0, izz = 0, v2 = 0, vmax = 0;
            long long far = 0;
            for (const MACWater3D::Particle& p : sim.particles) {
                if (p.phase == MACWater3D::kPhaseAir) continue;
                const double ddx = p.x - mx, ddy = p.y - my, ddz = p.z - mz;
                ixx += ddx * ddx; iyy += ddy * ddy; izz += ddz * ddz;
                const double sp2 = (double)p.u * p.u + (double)p.v * p.v + (double)p.w * p.w;
                v2 += sp2; vmax = std::max(vmax, std::sqrt(sp2));
                if (ddx * ddx + ddy * ddy + ddz * ddz > 4.0 * Rv * Rv) ++far;
            }
            f.aspect = std::sqrt(ixx / std::max(1e-30, 0.5 * (iyy + izz)));
            f.vmax = vmax;
            f.vrms = std::sqrt(v2 / cnt);
            f.far = far;
            std::vector<float> phi;
            float ms = 0.0f;
            double vol = 0.0;
            if (sim.levelSetSnapshot(&phi, nullptr, nullptr, &ms, &vol) && phi.size() == (std::size_t)n * n * n) {
                f.volRatio = vol / ((double)cnt * Vp);
                double sr = 0, sr2 = 0, rmin = 1e30, rmax = -1e30;
                long long nc = 0;
                auto id = [&](int i, int j, int k) { return (std::size_t)i + (std::size_t)n * ((std::size_t)j + (std::size_t)n * k); };
                for (int k = bt; k < n - bt; ++k)
                    for (int j = bt; j < n - bt; ++j)
                        for (int i = bt; i < n - bt; ++i) {
                            const double p0 = phi[id(i, j, k)];
                            const int nb[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
                            for (int d = 0; d < 3; ++d) {
                                const int ii = i + nb[d][0], jj = j + nb[d][1], kk = k + nb[d][2];
                                if (ii >= n - bt || jj >= n - bt || kk >= n - bt) continue;
                                const double p1 = phi[id(ii, jj, kk)];
                                if ((p0 < 0.0) == (p1 < 0.0)) continue;
                                const double t = p0 / (p0 - p1);
                                const double x = (i + 0.5 + t * nb[d][0]) * dx, y = (j + 0.5 + t * nb[d][1]) * dx, z = (k + 0.5 + t * nb[d][2]) * dx;
                                const double rr = std::sqrt((x - mx) * (x - mx) + (y - my) * (y - my) + (z - mz) * (z - mz)) / dx;
                                sr += rr; sr2 += rr * rr; rmin = std::min(rmin, rr); rmax = std::max(rmax, rr); ++nc;
                            }
                        }
                if (nc > 0) {
                    const double mean = sr / nc;
                    f.rRms = std::sqrt(std::max(0.0, sr2 / nc - mean * mean));
                    f.rSpan = rmax - rmin;
                }
            }
            frames.push_back(f);
            std::cout << std::setprecision(6) << "CAP_FRAME size=" << a << " t=" << f.t << " aspect=" << f.aspect << " vmax=" << f.vmax
                      << " vrms=" << f.vrms << " vol_ls_over_particles=" << f.volRatio << " r_rms_cells=" << f.rRms
                      << " r_span_cells=" << f.rSpan << " far=" << f.far << " particles=" << f.count << " dt=" << sim.dt << "\n";
            if (out.is_open())
                out << f.t << "," << f.aspect << "," << f.vmax << "," << f.vrms << "," << f.volRatio << "," << f.rRms << "," << f.rSpan
                    << "," << f.far << "," << f.count << "\n";
        };
        double nextFrame = 0.0;
        while (s.health.simulated < tEnd && s.health.finite && s.health.steps < 200000) {
            if (s.health.simulated >= nextFrame - 1.0e-9) { frame(); nextFrame += frameMs * 1.0e-3; }
            advance(s);
        }
        frame();
        // summary
        double period = std::nan(""), keep = std::nan("");
        if (eps > 0.0 && frames.size() > 4) {
            std::vector<double> cross;
            for (std::size_t i = 1; i < frames.size(); ++i) {
                const double d0 = frames[i - 1].aspect - 1.0, d1 = frames[i].aspect - 1.0;
                if ((d0 < 0.0) != (d1 < 0.0)) cross.push_back(frames[i - 1].t + (frames[i].t - frames[i - 1].t) * d0 / (d0 - d1));
            }
            if (cross.size() >= 3) period = 2.0 * (cross.back() - cross.front()) / (double)(cross.size() - 1);
            // the start's deformation, then the extreme of aspect - 1 in each half cycle between crossings (half a period
            // apart): the amplitude kept per period from the first to the last
            std::vector<double> ext{std::fabs(frames.front().aspect - 1.0)};
            for (std::size_t c = 0; c + 1 < cross.size(); ++c) {
                double best = 0.0;
                for (const Frame& f : frames)
                    if (f.t > cross[c] && f.t < cross[c + 1]) best = std::max(best, std::fabs(f.aspect - 1.0));
                ext.push_back(best);
            }
            if (ext.size() >= 3 && ext[0] > 0.0) keep = std::pow(ext.back() / ext[0], 2.0 / (double)(ext.size() - 1));
        }
        double vmaxLate = 0.0, vrmsLate = 0.0;
        for (const Frame& f : frames) if (f.t > 0.0) { vmaxLate = std::max(vmaxLate, f.vmax); vrmsLate = std::max(vrmsLate, f.vrms); }
        const Frame& f0 = frames.front();
        const Frame& f1 = frames.back();
        std::cout << std::setprecision(6) << "CAP_TEST size=" << a << " eps=" << eps << " capillary=" << (sim.params.capillaryPressure ? 1 : 0)
                  << " particles=" << particles0 << " volume_radius_cells=" << Rv / dx << " t_end=" << s.health.simulated << " steps=" << s.health.steps
                  << " rayleigh_period=" << tRay << " period=" << period << " period_error=" << (std::isfinite(period) ? period / tRay - 1.0 : std::nan(""))
                  << " amplitude_kept_per_period=" << keep << " vmax_max=" << vmaxLate << " vrms_max=" << vrmsLate
                  << " aspect_start=" << f0.aspect << " aspect_end=" << f1.aspect << " r_rms_start=" << f0.rRms << " r_rms_end=" << f1.rRms
                  << " r_span_start=" << f0.rSpan << " r_span_end=" << f1.rSpan << " vol_ratio_start=" << f0.volRatio << " vol_ratio_end=" << f1.volRatio
                  << " far_end=" << f1.far << " particles_end=" << f1.count << " finite=" << (s.health.finite ? 1 : 0) << "\n";
        closeSession(s);
    }
    return failures > 0 ? 1 : 0;
}

}  // namespace lstest
