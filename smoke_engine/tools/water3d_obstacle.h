#pragma once
// Flow around an obstacle (plan step 13, obstacle and vortex benchmarks, 2026-11-25): Water3DRun --scene cylinder |
// plate, and the force on the channel's --obstacle cylinder.  Included once by tools/water3d_run.cpp.  Measurement only:
// nothing here changes the solver.
//
// Scene (cylinder): the confined cylinder of Schaefer and Turek (1996, "Benchmark computations of laminar flow around a
// cylinder", test cases 2D-1 / 2D-2) scaled by D / 0.1 m: a plane channel H = 4.1 D high and 22 D long between two SDF
// slabs (the slot scene at 0 deg, the nozzle right at the mouth), the cylinder's centre 2 D behind the mouth and 2 D
// above the lower wall (0.15 m below, 0.16 m above it at D = 0.1 m), a parabolic inflow of mean speed Ubar (Um =
// 1.5 Ubar), the p = 0 outlet, free-slip front and back walls (a 2D flow, the cylinder spans the depth), Re = Ubar D /
// nu.  Scene (plate): the same channel with a flat plate of chord c (the reference length) at an angle to the flow,
// its centre 2 c behind the mouth at mid-height.
//
// Measures per frame (ObstacleMeter::frame; one row of obstacle.txt):
//   surface force (cylinder only): on N points of the exact circle, pressure extrapolated to the surface from 1 and 2
//     cells out along the normal (p_w = 2 p1 - p2) and the wall shear from the tangential speed there (u_t = a d + b
//     d^2 through u_t(0) = 0: du_t/dn = (4 u_t1 - u_t2) / (2 dx)); traction on the body -p n + nu du_t/dn t (n out of
//     the body, t = (-n_y, n_x)), integrated over the circle and averaged over the cell layers through the depth.
//   control-volume force (any body): the momentum balance of the fluid inside a rectangle around the body,
//     F = -dI/dt - loop integral [u (u.n) + p n - nu (grad u + grad u^T) n] + g A_fluid, I = integral of u over the
//     fluid inside it (dI/dt from the frames, central differences), per unit depth (kinematic: m^3/s^2).
//   pressure difference front - back (cylinder: on the surface at 180 and 0 deg), recirculation length (the first point
//   on the centre line behind the body where u turns from back-flow to forward flow), a v probe 3 D behind the body.
// Summary (OBSTACLE_* lines): means over the window, and for a periodic wake the shedding frequency from the lift's
// up-crossings (Strouhal St = f D / Ubar), the per-cycle maxima of the drag and the lift, the pressure difference half
// a period after each lift maximum (Schaefer-Turek's definition for 2D-2), the per-cycle amplitude and its growth rate.
#include "Sim/mac_water3d.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace obst {

constexpr double kPi = 3.14159265358979323846;

struct Body {
    bool cylinder = true;          // false: a flat plate (control-volume force only)
    bool present = true;           // false: no body (the zero-force check in an empty channel)
    double cx = 0.0, cy = 0.0;     // tank m, centre
    double R = 0.0;                // cylinder radius (m)
    double chord = 0.0, thick = 0.0, angleDeg = 0.0;   // plate
    double D = 0.0;                // reference length (m): the cylinder's diameter or the plate's chord
    double Ubar = 0.0;             // reference speed (m/s): the inflow's mean
    // the control volume (tank m) and the gravity it holds (m/s^2, along -y)
    double ax = 0.0, bx = 0.0, ay = 0.0, by = 0.0;
    double gravity = 0.0;          // m/s^2, the signed y component (Params::gravity: -9.81 points down)
};

// The cylinder or plate as a solid (tank metres), spanning the depth (through the front and back walls).
inline MACWater3D::SolidSpec solidOf(const Body& b, const MACWater3D::Vec3& tank, bool friction) {
    MACWater3D::SolidSpec s;
    s.thicken = false;
    s.wallFriction = friction;
    if (b.cylinder) {
        s.name = "benchmark cylinder";
        s.shape = MACWater3D::SolidShape::Cylinder;
        s.center = {(float)b.cx, (float)b.cy, 0.5f * tank.z};
        s.radius = (float)b.R;
        s.axis = {0.0f, 0.0f, 1.0f};
        s.widthAxis = {1.0f, 0.0f, 0.0f};
        s.length = tank.z + 0.016f;
    } else {
        s.name = "benchmark plate";
        s.shape = MACWater3D::SolidShape::Box;
        const double a = b.angleDeg * kPi / 180.0;
        s.center = {(float)b.cx, (float)b.cy, 0.5f * tank.z};
        s.widthAxis = {(float)std::cos(a), (float)(-std::sin(a)), 0.0f};   // along the chord: the leading edge up, facing the flow
        s.axis = {(float)std::sin(a), (float)std::cos(a), 0.0f};
        s.halfExtents = {(float)(0.5 * b.chord), (float)(0.5 * b.thick), 0.5f * tank.z + 0.01f};
    }
    return s;
}

// Trilinear samples of the MAC grid (grid coordinates, metres).  Pressure only from open liquid cells (weights
// renormalised; false when they hold under a quarter of the weight).
struct Sampler {
    const MACWater3D& w;
    int nx, ny, nz;
    double dx;
    explicit Sampler(const MACWater3D& sim) : w(sim), nx(sim.nx), ny(sim.ny), nz(sim.nz), dx(sim.dx) {}
    static double tri(const std::vector<float>& f, double fx, double fy, double fz, int sx, int sy, int sz) {
        auto split = [](double c, int n, int& i0, double& t) {
            i0 = (int)std::floor(c);
            if (i0 < 0) { i0 = 0; t = 0.0; return; }
            if (i0 > n - 2) { i0 = std::max(0, n - 2); t = 1.0; return; }
            t = c - i0;
        };
        int i0, j0, k0; double tx, ty, tz;
        split(fx, sx, i0, tx); split(fy, sy, j0, ty); split(fz, sz, k0, tz);
        double s = 0.0;
        for (int dk = 0; dk < 2; ++dk)
            for (int dj = 0; dj < 2; ++dj)
                for (int di = 0; di < 2; ++di) {
                    const double wgt = (di ? tx : 1.0 - tx) * (dj ? ty : 1.0 - ty) * (dk ? tz : 1.0 - tz);
                    const std::size_t id = (std::size_t)(i0 + di) + (std::size_t)sx * ((std::size_t)(j0 + dj) + (std::size_t)sy * (std::size_t)(k0 + dk));
                    if (id < f.size()) s += wgt * (double)f[id];
                }
        return s;
    }
    double u(double x, double y, double z) const { return tri(w.u, x / dx, y / dx - 0.5, z / dx - 0.5, nx + 1, ny, nz); }
    double v(double x, double y, double z) const { return tri(w.v, x / dx - 0.5, y / dx, z / dx - 0.5, nx, ny + 1, nz); }
    bool p(double x, double y, double z, double& out) const {
        const double fx = x / dx - 0.5, fy = y / dx - 0.5, fz = z / dx - 0.5;
        const int i0 = (int)std::floor(fx), j0 = (int)std::floor(fy), k0 = (int)std::floor(fz);
        const double tx = fx - i0, ty = fy - j0, tz = fz - k0;
        double s = 0.0, ws = 0.0;
        for (int dk = 0; dk < 2; ++dk)
            for (int dj = 0; dj < 2; ++dj)
                for (int di = 0; di < 2; ++di) {
                    const int i = i0 + di, j = j0 + dj, k = k0 + dk;
                    if (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz) continue;
                    const std::size_t id = (std::size_t)i + (std::size_t)nx * ((std::size_t)j + (std::size_t)ny * (std::size_t)k);
                    if (id >= w.pressure.size() || w.solid[id] || !w.liquid[id]) continue;
                    const double wgt = (di ? tx : 1.0 - tx) * (dj ? ty : 1.0 - ty) * (dk ? tz : 1.0 - tz);
                    s += wgt * (double)w.pressure[id]; ws += wgt;
                }
        if (ws < 0.25) return false;
        out = s / ws;
        return true;
    }
};

struct Row {
    double t = 0.0;
    double sfx = 0.0, sfy = 0.0, sfxp = 0.0, sfxv = 0.0, sfyp = 0.0, sfyv = 0.0;   // surface force (m^3/s^2 per m depth: kinematic)
    double sfx2 = 0.0;             // the drag with the two-sample stencil (comparison)
    double dp = 0.0;               // front - back surface pressure (m^2/s^2)
    double la = -1.0;              // recirculation length behind the body (m), -1: none
    double cvSx = 0.0, cvSy = 0.0, cvIx = 0.0, cvIy = 0.0, cvG = 0.0;   // control volume: loop integral, volume integral, gravity
    double cvPx = 0.0, cvVx = 0.0; // the loop integral's pressure and viscous parts along x (diagnosis)
    double probeV = 0.0;           // v 3 D behind the body on its centre line
    int badP = 0;                  // surface points without a pressure sample
};

struct Meter {
    Body b;
    double nu = 0.0;               // the set kinematic viscosity (m^2/s; the exact answers use the intended one)
    double from = 0.0;             // window start (s)
    int nTheta = 128;
    std::vector<Row> rows;

    // one frame (the host fields must be current: syncHostAll before)
    void frame(const MACWater3D& w3, const MACWater3D::Vec3& origin, double t, double nuSolver) {
        Sampler S(w3);
        const double dx = w3.dx;
        const int bt = w3.effectiveBorderThickness();
        const double ox = origin.x, oy = origin.y;
        Row r;
        r.t = t;
        int layers = 0;
        double pFront = 0.0, pBack = 0.0;
        for (int k = bt; k < w3.nz - bt; ++k) {
            const double z = (k + 0.5) * dx;
            ++layers;
            if (b.present && b.cylinder) {
                // samples 1, 2 and 3 cells out along the normal: the pressure extrapolated by the quadratic through them
                // (p_w = 3 p1 - 3 p2 + p3), the wall shear from the cubic through u_t(0) = 0 (du_t/dn = (18 u1 - 9 u2 +
                // 2 u3) / (6 dx)); stencil 2 (two samples, linear / quadratic) is kept for comparison (cD2 in the summary)
                auto surf = [&](double th, double& pw, double& dutdn, bool& okP, double& pw2, double& dutdn2) {
                    const double nxv = std::cos(th), nyv = std::sin(th), txv = -nyv, tyv = nxv;
                    double pv[3] = {0, 0, 0}, ut[3] = {0, 0, 0}; bool ok[3];
                    for (int m = 0; m < 3; ++m) {
                        const double d = (m + 1) * dx;
                        const double x = ox + b.cx + (b.R + d) * nxv, y = oy + b.cy + (b.R + d) * nyv;
                        ok[m] = S.p(x, y, z, pv[m]);
                        ut[m] = S.u(x, y, z) * txv + S.v(x, y, z) * tyv;
                    }
                    okP = ok[0] && ok[1] && ok[2];
                    pw = okP ? 3.0 * pv[0] - 3.0 * pv[1] + pv[2] : (ok[1] ? pv[1] : pv[2]);
                    pw2 = (ok[0] && ok[1]) ? 2.0 * pv[0] - pv[1] : pw;
                    dutdn = (18.0 * ut[0] - 9.0 * ut[1] + 2.0 * ut[2]) / (6.0 * dx);
                    dutdn2 = (4.0 * ut[0] - ut[1]) / (2.0 * dx);
                };
                const double dth = 2.0 * kPi / nTheta;
                for (int q = 0; q < nTheta; ++q) {
                    const double th = (q + 0.5) * dth;
                    double pw, g, pw2, g2; bool okP;
                    surf(th, pw, g, okP, pw2, g2);
                    if (!okP) ++r.badP;
                    const double nxv = std::cos(th), nyv = std::sin(th), ds = b.R * dth;
                    r.sfxp += -pw * nxv * ds; r.sfyp += -pw * nyv * ds;
                    r.sfxv += nuSolver * g * (-nyv) * ds; r.sfyv += nuSolver * g * nxv * ds;
                    r.sfx2 += (-pw2 * nxv + nuSolver * g2 * (-nyv)) * ds;
                }
                double g, pw2, g2; bool okP; double pw;
                surf(kPi, pw, g, okP, pw2, g2); pFront += pw;
                surf(0.0, pw, g, okP, pw2, g2); pBack += pw;
            }
            // control volume: midpoint rule along the four sides at spacing dx / 2, derivatives by central differences
            const double h = 0.5 * dx, e = dx;
            auto side = [&](double xa, double ya, double xb, double yb, double nxv, double nyv) {
                const double L = std::hypot(xb - xa, yb - ya);
                const int n = std::max(1, (int)std::lround(L / h));
                for (int q = 0; q < n; ++q) {
                    const double s = (q + 0.5) / n;
                    const double x = ox + xa + s * (xb - xa), y = oy + ya + s * (yb - ya), dl = L / n;
                    const double uu = S.u(x, y, z), vv = S.v(x, y, z);
                    double pp = 0.0; S.p(x, y, z, pp);
                    const double ux = (S.u(x + e, y, z) - S.u(x - e, y, z)) / (2 * e), uy = (S.u(x, y + e, z) - S.u(x, y - e, z)) / (2 * e);
                    const double vx = (S.v(x + e, y, z) - S.v(x - e, y, z)) / (2 * e), vy = (S.v(x, y + e, z) - S.v(x, y - e, z)) / (2 * e);
                    const double un = uu * nxv + vv * nyv;
                    const double txx = 2.0 * nuSolver * ux, txy = nuSolver * (uy + vx), tyy = 2.0 * nuSolver * vy;
                    r.cvSx += (uu * un + pp * nxv - (txx * nxv + txy * nyv)) * dl;
                    r.cvSy += (vv * un + pp * nyv - (txy * nxv + tyy * nyv)) * dl;
                    r.cvPx += pp * nxv * dl; r.cvVx += -(txx * nxv + txy * nyv) * dl;
                }
            };
            side(b.bx, b.ay, b.bx, b.by, 1.0, 0.0);
            side(b.ax, b.ay, b.ax, b.by, -1.0, 0.0);
            side(b.ax, b.by, b.bx, b.by, 0.0, 1.0);
            side(b.ax, b.ay, b.bx, b.ay, 0.0, -1.0);
            // the fluid's momentum and its area inside the rectangle (cell-sized squares, the body's interior left out)
            const int mx = std::max(1, (int)std::lround((b.bx - b.ax) / h)), my = std::max(1, (int)std::lround((b.by - b.ay) / h));
            const double ha = (b.bx - b.ax) / mx, hb = (b.by - b.ay) / my;
            double area = 0.0;
            for (int jy = 0; jy < my; ++jy)
                for (int ix = 0; ix < mx; ++ix) {
                    const double xt = b.ax + (ix + 0.5) * ha, yt = b.ay + (jy + 0.5) * hb;
                    if (b.present && w3.solidDistance({(float)xt, (float)yt, (float)(z - origin.z)}) < 0.0f) continue;
                    r.cvIx += S.u(ox + xt, oy + yt, z) * ha * hb; r.cvIy += S.v(ox + xt, oy + yt, z) * ha * hb;
                    area += ha * hb;
                }
            r.cvG += b.gravity * area;   // the fluid's weight along y (Params::gravity is the signed y component, -9.81)
        }
        const double inv = layers > 0 ? 1.0 / layers : 0.0;
        r.sfxp *= inv; r.sfyp *= inv; r.sfxv *= inv; r.sfyv *= inv;
        r.sfx = r.sfxp + r.sfxv; r.sfy = r.sfyp + r.sfyv; r.sfx2 *= inv;
        r.dp = (pFront - pBack) * inv;
        r.cvSx *= inv; r.cvSy *= inv; r.cvIx *= inv; r.cvIy *= inv; r.cvG *= inv; r.cvPx *= inv; r.cvVx *= inv;
        // recirculation length and the probe, mid-depth averaged over the layers
        if (b.present) {
            const double rear = b.cylinder ? b.cx + b.R : b.cx + 0.5 * b.chord * std::cos(b.angleDeg * kPi / 180.0) + 0.5 * b.thick * std::sin(b.angleDeg * kPi / 180.0);
            auto uLine = [&](double xt) {
                double s = 0.0; int c = 0;
                for (int k = bt; k < w3.nz - bt; ++k) { s += S.u(ox + xt, oy + b.cy, (k + 0.5) * dx); ++c; }
                return c ? s / c : 0.0;
            };
            const double step = 0.25 * dx;
            double xPrev = rear + 0.5 * dx, uPrev = uLine(xPrev);
            if (uPrev < 0.0) {
                for (double x = xPrev + step; x < rear + 8.0 * b.D; x += step) {
                    const double uu = uLine(x);
                    if (uu >= 0.0) { r.la = (xPrev + (x - xPrev) * (-uPrev) / std::max(1e-30, uu - uPrev)) - rear; break; }
                    xPrev = x; uPrev = uu;
                }
            } else {
                r.la = 0.0;
            }
            double s = 0.0; int c = 0;
            for (int k = bt; k < w3.nz - bt; ++k) { s += S.v(ox + b.cx + 3.0 * b.D, oy + b.cy, (k + 0.5) * dx); ++c; }
            r.probeV = c ? s / c : 0.0;
        }
        rows.push_back(r);
    }

    // control-volume force of row i (dI/dt by central differences, one-sided at the ends)
    void cvForce(std::size_t i, double& fx, double& fy) const {
        double dIx = 0.0, dIy = 0.0;
        if (rows.size() >= 2) {
            const std::size_t a = (i == 0) ? 0 : i - 1, c = (i + 1 < rows.size()) ? i + 1 : i;
            const double dt = rows[c].t - rows[a].t;
            if (dt > 0.0) { dIx = (rows[c].cvIx - rows[a].cvIx) / dt; dIy = (rows[c].cvIy - rows[a].cvIy) / dt; }
        }
        fx = -dIx - rows[i].cvSx;
        fy = -dIy - rows[i].cvSy + rows[i].cvG;
    }

    void write(const std::string& path) const {
        FILE* f = std::fopen(path.c_str(), "w");
        if (!f) return;
        const double q = 0.5 * b.Ubar * b.Ubar * b.D;   // the coefficients' dynamic pressure x length (kinematic)
        std::fprintf(f, "# t_s cD_surface cL_surface cD_pressure cD_viscous cD_cv cL_cv dp_over_Ubar2 La_over_D probe_v_over_Ubar bad_p\n");
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const Row& r = rows[i];
            double fx, fy; cvForce(i, fx, fy);
            std::fprintf(f, "%.5f %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.5f %.6f %d\n", r.t, q > 0 ? r.sfx / q : 0.0, q > 0 ? r.sfy / q : 0.0,
                         q > 0 ? r.sfxp / q : 0.0, q > 0 ? r.sfxv / q : 0.0, q > 0 ? fx / q : 0.0, q > 0 ? fy / q : 0.0,
                         b.Ubar > 0 ? r.dp / (b.Ubar * b.Ubar) : r.dp, b.D > 0 ? r.la / b.D : r.la, b.Ubar > 0 ? r.probeV / b.Ubar : r.probeV, r.badP);
        }
        std::fclose(f);
    }

    // up-crossings of y - mean (linear interpolation in time) with hysteresis: a crossing counts only after the signal
    // was below mean - band since the last one, band = `hyst` x its standard deviation (the pressure's frame-to-frame
    // noise must not make cycles)
    static std::vector<double> upCrossings(const std::vector<double>& t, const std::vector<double>& y, double mean, double hyst = 0.5) {
        std::vector<double> out;
        double s2 = 0.0; for (double v : y) s2 += (v - mean) * (v - mean);
        const double band = y.empty() ? 0.0 : hyst * std::sqrt(s2 / y.size());
        bool armed = false;
        for (std::size_t i = 1; i < y.size(); ++i) {
            if (y[i - 1] - mean < -band) armed = true;
            const double a = y[i - 1] - mean, c = y[i] - mean;
            if (armed && a < 0.0 && c >= 0.0) { out.push_back(t[i - 1] + (t[i] - t[i - 1]) * (-a) / std::max(1e-300, c - a)); armed = false; }
        }
        return out;
    }

    void summary(const char* label) const {
        const double q = 0.5 * b.Ubar * b.Ubar * b.D;
        std::vector<double> t, cd, cl, cdcv, clcv, dp, la, pv, cdp, cdv, cd2;
        int bad = 0;
        double fx0 = 0, fy0 = 0, cvPx = 0, cvVx = 0;
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const Row& r = rows[i];
            if (r.t < from - 1e-9) continue;
            double fx, fy; cvForce(i, fx, fy);
            t.push_back(r.t);
            cd.push_back(q > 0 ? r.sfx / q : 0.0); cl.push_back(q > 0 ? r.sfy / q : 0.0);
            cdp.push_back(q > 0 ? r.sfxp / q : 0.0); cdv.push_back(q > 0 ? r.sfxv / q : 0.0); cd2.push_back(q > 0 ? r.sfx2 / q : 0.0);
            cdcv.push_back(q > 0 ? fx / q : 0.0); clcv.push_back(q > 0 ? fy / q : 0.0);
            dp.push_back(b.Ubar > 0 ? r.dp / (b.Ubar * b.Ubar) : 0.0);
            la.push_back(r.la >= 0.0 && b.D > 0 ? r.la / b.D : -1.0);
            pv.push_back(b.Ubar > 0 ? r.probeV / b.Ubar : 0.0);
            bad = std::max(bad, r.badP);
            fx0 += fx; fy0 += fy; cvPx += r.cvPx; cvVx += r.cvVx;
        }
        const std::size_t m = t.size();
        if (m < 2) { std::printf("%s frames=%zu (too few: the window starts at %.2f s)\n", label, m, from); return; }
        auto mean = [](const std::vector<double>& v) { double s = 0; for (double x : v) s += x; return v.empty() ? 0.0 : s / v.size(); };
        auto sd = [&](const std::vector<double>& v) { const double mu = mean(v); double s = 0; for (double x : v) s += (x - mu) * (x - mu); return v.size() > 1 ? std::sqrt(s / (v.size() - 1)) : 0.0; };
        double laMean = 0; int laN = 0; for (double x : la) if (x >= 0) { laMean += x; ++laN; }
        laMean = laN ? laMean / laN : -1.0;
        // the lift that decides the period: the surface force for the cylinder, the control volume's for a plate
        const std::vector<double>& lift = b.cylinder ? cl : clcv;
        const std::vector<double>& drag = b.cylinder ? cd : cdcv;
        std::printf("%s frames=%zu window_s=%.3f,%.3f Re=%.3f D_mm=%.3f Ubar_m_s=%.5f cD=%.5f cD_sd=%.5f cL=%.5f cL_sd=%.5f cD_pressure=%.5f cD_viscous=%.5f"
                    " cD_cv=%.5f cL_cv=%.5f dp_over_Ubar2=%.5f La_over_D=%.4f la_frames=%d max_bad_p=%d cv_pressure_x=%.5f cv_viscous_x=%.5f cD_stencil2=%.5f cD_cv_sd=%.5f\n",
                    label, m, t.front(), t.back(), nu > 0 ? b.Ubar * b.D / nu : 0.0, 1000.0 * b.D, b.Ubar, mean(cd), sd(cd), mean(cl), sd(cl), mean(cdp), mean(cdv),
                    mean(cdcv), mean(clcv), mean(dp), laMean, laN, bad, q > 0 ? cvPx / m / q : 0.0, q > 0 ? cvVx / m / q : 0.0, mean(cd2), sd(cdcv));
        // periodic wake.  The pressure carries frame-to-frame noise (the density projection relaxing pile-ups at the
        // body), so: the frequency is the spectral peak (a fine scan of the window's Fourier power, mean removed) of the
        // lift and, separately, of the v probe; the force maxima come from the phase average of the window over that
        // period (24 bins); the per-cycle amplitude (growth, onset) from the v probe, a velocity, cycles cut at its
        // up-crossings (with hysteresis).
        auto peakFreq = [&](const std::vector<double>& y, double& share) {
            const double T = t.back() - t.front(), mu = mean(y);
            const double fmin = 1.5 / std::max(1e-9, T), fmax = 0.25 * (double)(m - 1) / std::max(1e-9, T);
            double best = 0.0, fb = 0.0, tot = 0.0;
            for (double f = fmin; f <= fmax; f += 0.02 / T) {
                double re = 0, im = 0;
                for (std::size_t i = 0; i < m; ++i) { const double ph = 2.0 * kPi * f * (t[i] - t.front()); re += (y[i] - mu) * std::cos(ph); im -= (y[i] - mu) * std::sin(ph); }
                const double P = re * re + im * im;
                tot += P;
                if (P > best) { best = P; fb = f; }
            }
            // share: the power within +-0.5 / T of the peak over the whole scan (a clean oscillation ~1, noise small)
            double near = 0.0;
            for (double f = fmin; f <= fmax; f += 0.02 / T) {
                if (std::fabs(f - fb) > 0.5 / T) continue;
                double re = 0, im = 0;
                for (std::size_t i = 0; i < m; ++i) { const double ph = 2.0 * kPi * f * (t[i] - t.front()); re += (y[i] - mu) * std::cos(ph); im -= (y[i] - mu) * std::sin(ph); }
                near += re * re + im * im;
            }
            share = tot > 0 ? near / tot : 0.0;
            return fb;
        };
        double shareL = 0.0, shareP = 0.0;
        const double fL = peakFreq(lift, shareL), fP = peakFreq(pv, shareP);
        // the probe's per-cycle amplitude
        const double mp = mean(pv);
        const std::vector<double> upP = upCrossings(t, pv, mp, 0.5);
        std::vector<double> ampC, midC;
        for (std::size_t c = 0; c + 1 < upP.size(); ++c) {
            double hi = -1e300, lo = 1e300;
            for (std::size_t i = 0; i < m; ++i) if (t[i] >= upP[c] && t[i] < upP[c + 1]) { hi = std::max(hi, pv[i]); lo = std::min(lo, pv[i]); }
            if (hi > lo) { ampC.push_back(0.5 * (hi - lo)); midC.push_back(0.5 * (upP[c] + upP[c + 1])); }
        }
        const double ampP = 0.5 * (*std::max_element(pv.begin(), pv.end()) - *std::min_element(pv.begin(), pv.end()));
        if (ampC.size() < 2 || !(fP > 0.0) || ampP < 1e-4) {
            std::printf("%s_PERIODIC cycles=0 probe_amplitude=%.6f lift_sd=%.6f (steady)\n", label, ampP, sd(lift));
            return;
        }
        double sg = 0.0;   // growth rate of the probe's amplitude: least squares of ln A against time
        {
            double st = 0, sy = 0, stt = 0, sty = 0; int n = 0;
            for (std::size_t c = 0; c < ampC.size(); ++c) if (ampC[c] > 0) { const double y = std::log(ampC[c]); st += midC[c]; sy += y; stt += midC[c] * midC[c]; sty += midC[c] * y; ++n; }
            const double d = n * stt - st * st;
            if (n >= 2 && d > 0) sg = (n * sty - st * sy) / d;
        }
        double Tsd = 0.0, Tm = 0.0;
        for (std::size_t c = 0; c + 1 < upP.size(); ++c) Tm += upP[c + 1] - upP[c];
        Tm /= std::max<std::size_t>(1, upP.size() - 1);
        for (std::size_t c = 0; c + 1 < upP.size(); ++c) Tsd += (upP[c + 1] - upP[c] - Tm) * (upP[c + 1] - upP[c] - Tm);
        Tsd = upP.size() > 2 ? std::sqrt(Tsd / (double)(upP.size() - 2)) : 0.0;
        // phase average over the lift's period (the probe's if the lift has no clear peak)
        const double f = (shareL > 0.3) ? fL : fP;
        const int NB = 24;
        std::vector<double> bl(NB, 0.0), bd(NB, 0.0), bp(NB, 0.0), bn(NB, 0.0);
        for (std::size_t i = 0; i < m; ++i) {
            double ph = (t[i] - t.front()) * f; ph -= std::floor(ph);
            const int k = std::min(NB - 1, (int)(ph * NB));
            bl[k] += lift[i]; bd[k] += drag[i]; bp[k] += dp[i]; bn[k] += 1.0;
        }
        int kmax = 0; double clMax = -1e300, clMin = 1e300, cdMax = -1e300;
        for (int k = 0; k < NB; ++k) {
            if (bn[k] <= 0) continue;
            bl[k] /= bn[k]; bd[k] /= bn[k]; bp[k] /= bn[k];
            if (bl[k] > clMax) { clMax = bl[k]; kmax = k; }
            clMin = std::min(clMin, bl[k]); cdMax = std::max(cdMax, bd[k]);
        }
        const int kHalf = (kmax + NB / 2) % NB;   // Schaefer-Turek 2D-2: dp half a period after the lift's maximum
        std::printf("%s_PERIODIC cycles=%zu f_hz=%.5f St=%.5f lift_peak_share=%.3f St_probe=%.5f probe_peak_share=%.3f probe_period_sd_over_period=%.4f"
                    " cD_max=%.5f cL_max=%.5f cL_min=%.5f dp_half_period=%.5f cD_mean=%.5f probe_amp_first=%.5f probe_amp_last=%.5f growth_per_s=%.5f growth_D_over_U=%.5f\n",
                    label, ampC.size(), f, b.D * f / b.Ubar, shareL, b.D * fP / b.Ubar, shareP, Tm > 0 ? Tsd / Tm : 0.0,
                    cdMax, clMax, clMin, bp[kHalf], mean(drag), ampC.front(), ampC.back(), sg, sg * b.D / std::max(1e-12, b.Ubar));
        for (std::size_t c = 0; c < ampC.size(); ++c)
            std::printf("%s_CYCLE n=%zu t_mid_s=%.4f probe_amplitude=%.6f\n", label, c, midC[c], ampC[c]);
    }
};

}  // namespace obst
