#pragma once
// Flow between two plates built as SDF solids (plan step 11, wall friction on SDF solids, 2026-11-24):
// Water3DRun --scene slot.  Included once by tools/water3d_run.cpp.
//
// The slot: two parallel plates (each the face of a thick SDF slab) a gap h apart, tilted --slot-angle degrees from
// the grid's x axis in the x-y plane, a slot --slot-len-mm long along its axis, as deep as the tank (a few cells).
// The flow comes in through a nozzle on the left wall in front of the slot's lower mouth (the step-4 emitter,
// exact rate, flat), goes through the slot and leaves through the p = 0 outlet on the right wall (Params::outletPlusX,
// as the channel).  The front and back walls are free slip, also in the viscosity solve (Params::viscositySlipWalls
// with solidTest.slipBoxWallsOnly: only the box walls; the plates keep the treatment they have in the channel), so
// the flow is two-dimensional and the slot's exact solution is known:
//   steady (--slot-start 0, the inlet ramped from rest): plane Poiseuille flow along the axis,
//       U(n) = 6 Um (n / h) (1 - n / h), Um = q / h, q = Q / depth (the flow rate per width), and the pressure
//       gradient along the axis G = 12 nu Um / h^2 (the force on a body force g = G would drive q = h^3 g / (12 nu)).
//   start-up (--slot-start 1): the water in the slot starts at Um along the axis, the plates hold it from t = 0
//       (Stokes' first problem at each plate); the flow rate stays q (the inlet), so the core speeds up as the wall
//       layers grow.  The exact solution is the 1D problem u_t = G(t) + nu u_nn, u = 0 at both plates, the integral
//       of u held at Um h, solved here on a fine 1D grid (Reference1D) in tau = nu t / h^2.
// Measured in the middle of the slot (the axis coordinate within +-h of the middle, far from both mouths): every
// u and v face whose centre lies in the gap against the exact value of its component at its own distance from the
// plates; the particles there by their distance from the nearest plate (what the particles carry next to the
// wall); the pressure gradient along the axis (the viscous force balance); particles inside the slabs.
#include "Sim/mac_water3d.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace slot {

constexpr double kPi = 3.14159265358979323846;

struct Geom {
    double theta = 0.0;            // rad, the axis against x
    double h = 0.02;               // gap (m)
    double len = 0.2;              // slot length along the axis (m)
    double tx = 1.0, ty = 0.0;     // axis
    double nx = 0.0, ny = 1.0;     // normal, from the lower plate into the gap
    double mx = 0.0, my = 0.0;     // middle of the centre line (tank m)
    double x0 = 0.0, x1 = 0.0;     // the slabs' x range (tank m); plenums outside it
    double mouthY = 0.0;           // centre line's y at x0 (the inlet nozzle sits there)
    double mouthH = 0.0;           // the gap's height on a vertical plane, h / cos(theta)
    // distance from the lower plate's surface along the normal (0 .. h in the gap)
    double n(double x, double y) const { return (x - mx) * nx + (y - my) * ny + 0.5 * h; }
    // along the axis from the middle
    double s(double x, double y) const { return (x - mx) * tx + (y - my) * ty; }
    bool inSlabRange(double x) const { return x > x0 && x < x1; }
};

// The tank (m) for a slot: the slab region (len cos(theta) long) with a plenum of `plenum` at each end, the band's
// height plus `margin` above and below.
inline void tankFor(double thetaDeg, double h, double len, double plenum, double margin, double depth,
                    double& X, double& Y, double& Z) {
    const double th = thetaDeg * kPi / 180.0;
    X = len * std::cos(th) + 2.0 * plenum;
    Y = len * std::sin(th) + h / std::cos(th) + 2.0 * margin;
    Z = depth;
}

// The geometry in the tank the grid made (sizes rounded to whole cells): the slot centred in the tank.
inline Geom geomFor(double thetaDeg, double h, double len, const MACWater3D::Vec3& tank) {
    Geom g;
    g.theta = thetaDeg * kPi / 180.0;
    g.h = h;
    g.len = len;
    g.tx = std::cos(g.theta); g.ty = std::sin(g.theta);
    g.nx = -g.ty; g.ny = g.tx;
    g.mx = 0.5 * tank.x; g.my = 0.5 * tank.y;
    g.x0 = g.mx - 0.5 * len * g.tx; g.x1 = g.mx + 0.5 * len * g.tx;
    g.mouthY = g.my - 0.5 * len * g.ty;
    g.mouthH = h / g.tx;
    return g;
}

// The solids: a slab under and a slab over the gap (boxes along the axis, far larger than the tank), then the two
// plenums carved out of both (so the slabs end on vertical planes at x0 and x1).
inline std::vector<MACWater3D::SolidSpec> solids(const Geom& g, const MACWater3D::Vec3& tank, bool friction) {
    std::vector<MACWater3D::SolidSpec> out;
    const float big = (float)(2.0 * std::max({(double)tank.x, (double)tank.y, g.len}));
    for (int side = 0; side < 2; ++side) {
        MACWater3D::SolidSpec s;
        s.name = side == 0 ? "slot lower slab" : "slot upper slab";
        s.shape = MACWater3D::SolidShape::Box;
        const double off = (side == 0 ? -1.0 : 1.0) * (0.5 * g.h + big);
        s.center = {(float)(g.mx + off * g.nx), (float)(g.my + off * g.ny), 0.5f * tank.z};
        s.widthAxis = {(float)g.tx, (float)g.ty, 0.0f};   // box x: along the axis
        s.axis = {(float)g.nx, (float)g.ny, 0.0f};        // box y: across the gap
        s.halfExtents = {big, big, 0.5f * tank.z + 0.01f};
        s.thicken = false;
        s.wallFriction = friction;
        out.push_back(s);
    }
    for (int side = 0; side < 2; ++side) {
        MACWater3D::SolidSpec c;
        c.name = side == 0 ? "slot inlet plenum" : "slot outlet plenum";
        c.shape = MACWater3D::SolidShape::Box;
        c.carve = true;
        const double xa = side == 0 ? -0.05 : g.x1, xb = side == 0 ? g.x0 : (double)tank.x + 0.05;
        c.center = {(float)(0.5 * (xa + xb)), 0.5f * tank.y, 0.5f * tank.z};
        c.widthAxis = {1.0f, 0.0f, 0.0f};
        c.axis = {0.0f, 1.0f, 0.0f};
        c.halfExtents = {(float)(0.5 * (xb - xa)), 0.5f * tank.y + 0.05f, 0.5f * tank.z + 0.05f};
        c.thicken = false;
        c.wallFriction = friction;
        out.push_back(c);
    }
    return out;
}

inline double poiseuille(double n, double h) {   // U(n) / Um
    const double r = n / h;
    return (r <= 0.0 || r >= 1.0) ? 0.0 : 6.0 * r * (1.0 - r);
}

// The start-up in the slot without the slot: u_tau = g(tau) + u_rr on r = n / h in [0, 1], u(0) = u(1) = 0,
// u(r, 0) = 1, the integral of u over r held at 1 (the inlet's flow rate), tau = nu t / h^2.  Implicit Euler on
// N intervals with steps growing by 0.2 % from tau = 1e-8 (the start is a jump at the walls); g from the
// constraint at every step (u = a + g b, a and b from two tridiagonal solves).  Snapshots every 10 steps.
struct Reference1D {
    int N = 0;
    std::vector<double> tau;
    std::vector<std::vector<float>> u;   // u[k][i] at r = i / N
    void build(double tauMax, int intervals = 2000) {
        N = intervals;
        const double dr = 1.0 / N;
        std::vector<double> cur(N + 1, 1.0), a(N + 1), b(N + 1), rhs(N + 1), cp(N + 1), dp(N + 1);
        cur[0] = cur[N] = 0.0;
        tau.clear(); u.clear();
        auto store = [&](double t) { tau.push_back(t); u.emplace_back(cur.begin(), cur.end()); };
        store(0.0);
        double t = 0.0, dt = 1.0e-8;
        int step = 0;
        auto solve = [&](const std::vector<double>& r, std::vector<double>& x, double lam) {
            // (1 + 2 lam) x_i - lam (x_{i-1} + x_{i+1}) = r_i, x_0 = x_N = 0 (Thomas)
            const double diag = 1.0 + 2.0 * lam, off = -lam;
            cp[1] = off / diag; dp[1] = r[1] / diag;
            for (int i = 2; i < N; ++i) {
                const double m = diag - off * cp[i - 1];
                cp[i] = off / m;
                dp[i] = (r[i] - off * dp[i - 1]) / m;
            }
            x[0] = x[N] = 0.0;
            x[N - 1] = dp[N - 1];
            for (int i = N - 2; i >= 1; --i) x[i] = dp[i] - cp[i] * x[i + 1];
        };
        auto integral = [&](const std::vector<double>& x) { double s = 0.0; for (int i = 1; i < N; ++i) s += x[i]; return s * dr; };
        while (t < tauMax) {
            const double lam = dt / (dr * dr);
            solve(cur, a, lam);
            for (int i = 0; i <= N; ++i) rhs[i] = dt;
            solve(rhs, b, lam);
            const double gval = (1.0 - integral(a)) / std::max(1e-300, integral(b));
            for (int i = 0; i <= N; ++i) cur[i] = a[i] + gval * b[i];
            t += dt;
            ++step;
            if (step % 10 == 0) store(t);
            dt *= 1.002;
        }
        store(t);
    }
    // u / Um at r = n / h, tau (linear in log tau between snapshots, linear in r)
    double at(double r, double tq) const {
        if (u.empty() || r <= 0.0 || r >= 1.0) return 0.0;
        std::size_t k = std::upper_bound(tau.begin(), tau.end(), tq) - tau.begin();
        if (k == 0) k = 1;
        if (k >= tau.size()) k = tau.size() - 1;
        const double ta = std::max(1e-300, tau[k - 1]), tb = tau[k];
        double w = (tq <= ta) ? 0.0 : (std::log(tq) - std::log(ta)) / std::max(1e-300, std::log(tb) - std::log(ta));
        w = std::clamp(w, 0.0, 1.0);
        const double x = r * N;
        const int i = std::min(N - 1, (int)x);
        const double f = x - i;
        const double ua = u[k - 1][i] + f * (u[k - 1][i + 1] - u[k - 1][i]);
        const double ub = u[k][i] + f * (u[k][i + 1] - u[k][i]);
        return ua + w * (ub - ua);
    }
};

// A face of the measurement window: index into its component, the component (0 u, 1 v), n and s (m).
struct WindowFace { int axis; std::size_t id; double n, s, tc; };

}  // namespace slot
