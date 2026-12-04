#pragma once

#include "water3d_common.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

// -----------------------------------------------------------------------------
// Nozzle emitters (plan row 4, 2026-11-12): a tap, bottle mouth or pipe end
// with an exact flow rate, an opening shape and a velocity profile, for both
// backends and both modes (MACWater3D::EmitterSpec).  Host code; the CUDA
// backend takes the boundary lists (MACWater3D::emitterBoundary) and the
// particles this file creates.
//
// Geometry (rebuildEmitterGeometry), in grid coordinates, with d the flow
// direction and (e1, e2) the opening's in-plane axes:
//   plug     the cells that lie entirely behind the opening plane (centre at
//            s = (x - c).d <= -h, h = half the cell's extent along d) within
//            bodyCells cells of it and whose footprint touches the opening
//            (4 x 4 x 4 sample points per cell).  With inflowBoundary the plug
//            is solid: the nozzle body.
//   pipe     (pipeLength > 0) one cell of wall around the stream, from the
//            plug to pipeLength ahead of the opening: cells whose footprint
//            misses the opening but touches it grown by one cell.
//   faces    every plug face that looks along d (sign of d_axis) into a
//            non-solid cell outside the plug.  The particles' flux through it
//            is the profile integrated over the face (16 x 16 sub-samples)
//            times |d_axis|, the face's area projected onto the opening
//            plane.  For a tilted nozzle these faces form a staircase whose
//            projection along d covers the opening once (the plug is a
//            discrete half-space: a line along d leaves it through one face),
//            so the sum is the flux through the opening; the fluxes are then
//            scaled to exactly Q (the scale is the sub-sampling's quadrature
//            error, reported).
// Boundary (prepareEmittersForStep, inflowBoundary on, emitter on): the face
// carries the stream's velocity along its axis, d_axis times the profile's
// mean over the part of the face the opening covers (applyBoundary, both
// fields in two-phase); the cell in front a divergence source |u_face| / dx
// (added to the density target: the four pressure solves compute the
// divergence with solid faces at zero, so the source is exactly what the
// prescribed face velocity brings); the face downstream of it, in the
// viscosity solve, sees the inflow value as its Dirichlet neighbour (not
// zero).  The grid counts a partly filled rim cell as full, as it does every
// liquid cell, so the face carries the velocity, not flux / dx^2: with the
// flux the rim cells read a deficit and the projection held a plug jet at
// 0.93-0.95 of its speed (2026-11-12).  The particles carry exactly Q.
// Emission (emitAfterStep), after the step: the emitter owes Q x (the part
// of the step it is on); whole particles of particleVolume() are created and
// the fraction carries over.  The particles are split over the faces by
// their fluxes (largest remainder, the total exact), placed on the face by
// its sub-sample table, given an emission time inside the step (stratified
// per face) and moved to where they are at the end of the step:
//   x = x_face + u d tau + g tau^2 / 2,   v = u d + g tau
// with u the profile's speed there and tau the time since emission; APIC
// C = d (grad u)^T.  A particle that would land in a solid or over the
// particle cap is not created and counts as blocked.
// Validation (2026-11-12 follow-up, MACWater3D::EmitterStatus): an opening
// under kEmitterMinCellsAcross cells across gets no body and no faces
// (TooSmall); a stream whose peak speed would cross more than kEmitterMaxCfl
// cells in the step (air: kEmitterMaxCflAir) is clamped for that step
// (stepScale: face velocities,
// sources, particle speeds and the volume owed all scaled), and the step rule
// (timeStepLimits, emitterStreamStepLimit) keeps that from happening unless a
// floor or a fixed step overrides it.  Whatever a status keeps back is
// counted as refused: requested = delivered + blocked + refused + carry.
// Solid changes (liquidForSolidChange / relocateForSolidChange): when a body
// is built, moved, resized or removed (and for setVoxelSolids) the liquid in
// the cells it takes moves to the nearest room outside it and the cells it
// leaves under the liquid are refilled from the liquid around them, before
// the backends' own pass (which drops what has no free cell within two
// cells and piles the rest on cell centres at rest).
// -----------------------------------------------------------------------------

namespace water3d_emitter {

constexpr double kPi = 3.14159265358979323846;

using Shape = MACWater3D::EmitterShape;
using Profile = MACWater3D::EmitterProfile;
using Vec3 = MACWater3D::Vec3;

// The opening in its own plane: radius (circle) or half width along e1 and
// half height along e2 (rectangle, slot).
struct Opening {
    Shape shape = Shape::Circle;
    Profile profile = Profile::Plug;
    double radius = 0.0, hw = 0.0, hh = 0.0;
    double ductCentre = 1.0;   // laminar rectangle: series value at the centre
};

// Laminar flow in a rectangular duct |y| <= ay, |z| <= az (White, Viscous
// Fluid Flow, eq. 3-48), up to a constant: the series runs along the shorter
// side; cosh(x)/cosh(X) is evaluated without overflow.
inline double ductSeries(double y, double z, double ay, double az) {
    double a = ay, b = az, yy = y, zz = z;
    if (a > b) { std::swap(a, b); std::swap(yy, zz); }
    if (!(a > 0.0)) return 0.0;
    double sum = 0.0;
    for (int n = 1; n <= 199; n += 2) {
        const double k = (double)n * kPi / (2.0 * a);
        const double X = k * b, x = k * std::fabs(zz);
        const double ratio = std::exp(x - X) * (1.0 + std::exp(-2.0 * x)) / (1.0 + std::exp(-2.0 * X));
        const double sgn = (((n - 1) / 2) % 2 == 0) ? 1.0 : -1.0;
        sum += sgn * (1.0 - ratio) * std::cos(k * yy) / ((double)n * n * n);
    }
    return sum;
}

inline Opening openingOf(const MACWater3D::EmitterSpec& s) {
    Opening o;
    o.shape = s.shape;
    o.profile = s.profile;
    o.radius = 0.5 * std::max(0.0, (double)s.diameter);
    o.hw = 0.5 * std::max(0.0, (double)s.width);
    o.hh = 0.5 * std::max(0.0, (double)s.height);
    if (o.shape == Shape::Rectangle && o.profile == Profile::Parabolic) o.ductCentre = ductSeries(0.0, 0.0, o.hw, o.hh);
    return o;
}

inline bool inside(const Opening& o, double a, double b) {
    if (o.shape == Shape::Circle) return a * a + b * b <= o.radius * o.radius;
    return std::fabs(a) <= o.hw && std::fabs(b) <= o.hh;
}

// Inside the opening grown by `grow` metres (the pipe wall test).
inline bool insideGrown(const Opening& o, double a, double b, double grow) {
    if (o.shape == Shape::Circle) { const double r = o.radius + grow; return a * a + b * b <= r * r; }
    return std::fabs(a) <= o.hw + grow && std::fabs(b) <= o.hh + grow;
}

// Shape of the velocity profile at in-plane offsets (a along e1, b along e2),
// 1 at the centre, 0 outside the opening.
inline double shapeValue(const Opening& o, double a, double b) {
    if (!inside(o, a, b)) return 0.0;
    if (o.profile == Profile::Plug) return 1.0;
    const double seventh = 1.0 / 7.0;
    if (o.shape == Shape::Circle) {
        if (!(o.radius > 0.0)) return 0.0;
        const double r2 = (a * a + b * b) / (o.radius * o.radius);
        if (o.profile == Profile::Parabolic) return std::max(0.0, 1.0 - r2);
        return std::pow(std::max(0.0, 1.0 - std::sqrt(r2)), seventh);
    }
    if (o.shape == Shape::Slot) {
        // Plane channel across the gap (height), uniform along the length.
        if (!(o.hh > 0.0)) return 0.0;
        const double eta = std::fabs(b) / o.hh;
        if (o.profile == Profile::Parabolic) return std::max(0.0, 1.0 - eta * eta);
        return std::pow(std::max(0.0, 1.0 - eta), seventh);
    }
    if (!(o.hw > 0.0) || !(o.hh > 0.0)) return 0.0;
    if (o.profile == Profile::Parabolic) return std::max(0.0, ductSeries(a, b, o.hw, o.hh) / o.ductCentre);
    return std::pow(std::max(0.0, (1.0 - std::fabs(a) / o.hw) * (1.0 - std::fabs(b) / o.hh)), seventh);
}

// Mean and mean square of shapeValue over the opening (exact where a closed
// form exists; the laminar rectangle by a 400 x 400 midpoint rule on a
// quarter, whose integrand is smooth: error ~1e-6).
struct Moments { double mean = 1.0, meanSq = 1.0; };
inline Moments profileMoments(const Opening& o) {
    Moments m;
    if (o.profile == Profile::Plug) return m;
    if (o.shape == Shape::Circle) {
        if (o.profile == Profile::Parabolic) { m.mean = 0.5; m.meanSq = 1.0 / 3.0; }
        else { m.mean = 98.0 / 120.0; m.meanSq = 98.0 / 144.0; }   // 2 / ((p + 1)(p + 2)) at p = 1/7 and 2/7
        return m;
    }
    if (o.shape == Shape::Slot) {
        if (o.profile == Profile::Parabolic) { m.mean = 2.0 / 3.0; m.meanSq = 8.0 / 15.0; }
        else { m.mean = 7.0 / 8.0; m.meanSq = 7.0 / 9.0; }
        return m;
    }
    if (o.profile == Profile::PowerLaw7) { m.mean = (7.0 / 8.0) * (7.0 / 8.0); m.meanSq = (7.0 / 9.0) * (7.0 / 9.0); return m; }
    const int n = 400;
    double s1 = 0.0, s2 = 0.0;
    for (int jb = 0; jb < n; ++jb) {
        const double b = (jb + 0.5) / n * o.hh;
        for (int ia = 0; ia < n; ++ia) {
            const double a = (ia + 0.5) / n * o.hw;
            const double f = shapeValue(o, a, b);
            s1 += f;
            s2 += f * f;
        }
    }
    m.mean = s1 / ((double)n * n);
    m.meanSq = s2 / ((double)n * n);
    return m;
}

inline double area(const MACWater3D::EmitterSpec& s) {
    if (s.shape == Shape::Circle) return 0.25 * kPi * (double)s.diameter * (double)s.diameter;
    return std::max(0.0, (double)s.width) * std::max(0.0, (double)s.height);
}

inline double hydraulicDiameter(const MACWater3D::EmitterSpec& s) {
    if (s.shape == Shape::Circle) return std::max(0.0, (double)s.diameter);
    const double w = std::max(0.0, (double)s.width), h = std::max(0.0, (double)s.height);
    return (w + h > 0.0) ? 2.0 * w * h / (w + h) : 0.0;   // 4 A / perimeter
}

inline double flowRate(const MACWater3D::EmitterSpec& s) {
    if (s.flowRate > 0.0f) return (double)s.flowRate;
    return std::max(0.0, (double)s.meanSpeed) * area(s);
}

// The opening's narrowest side (m): the diameter, or the smaller of width and
// height (MACWater3D::kEmitterMinCellsAcross applies to it).
inline double narrowestSide(const MACWater3D::EmitterSpec& s) {
    if (s.shape == Shape::Circle) return std::max(0.0, (double)s.diameter);
    return std::max(0.0, std::min((double)s.width, (double)s.height));
}

// The stream's peak speed (m/s) at the spec's flow rate: mean / profile mean.
inline double peakSpeedOf(const MACWater3D::EmitterSpec& s) {
    const double A = area(s);
    if (!(A > 0.0)) return 0.0;
    const double U = flowRate(s) / A;
    const Moments m = profileMoments(openingOf(s));
    return (m.mean > 0.0) ? U / m.mean : U;
}

// Flow-rate ramp (EmitterSpec::rampTime, plan step 8): the fraction of the
// full rate at time t rises from 0 at startTime to 1 at startTime + rampTime
// along a half cosine (no jump in the acceleration at either end), and its
// exact integral, so the bookkeeping owes Q times the ramp's integral over a
// step and the volume of the ramp is Q rampTime / 2.
inline double rampAt(const MACWater3D::EmitterSpec& s, double t) {
    const double T = (double)s.rampTime;
    if (!(T > 0.0)) return 1.0;
    const double x = (t - (double)s.startTime) / T;
    if (x <= 0.0) return 0.0;
    if (x >= 1.0) return 1.0;
    return 0.5 * (1.0 - std::cos(kPi * x));
}
inline double rampIntegral(const MACWater3D::EmitterSpec& s, double t) {   // integral of rampAt from startTime to t (s)
    const double T = (double)s.rampTime, x = t - (double)s.startTime;
    if (x <= 0.0) return 0.0;
    if (!(T > 0.0)) return x;
    if (x >= T) return 0.5 * T + (x - T);
    return 0.5 * x - T / (2.0 * kPi) * std::sin(kPi * x / T);
}
inline double rampMean(const MACWater3D::EmitterSpec& s, double ta, double tb) {   // mean of rampAt over [ta, tb]
    if (!(tb > ta)) return rampAt(s, ta);
    return (rampIntegral(s, tb) - rampIntegral(s, ta)) / (tb - ta);
}

inline const char* shapeName(Shape s) {
    return s == Shape::Circle ? "circle" : (s == Shape::Rectangle ? "rectangle" : "slot");
}
inline const char* profileName(Profile p) {
    return p == Profile::Plug ? "plug" : (p == Profile::Parabolic ? "parabolic" : "power_law_1/7");
}

inline Vec3 v3(double x, double y, double z) { return Vec3{(float)x, (float)y, (float)z}; }
inline double dot(const Vec3& a, const Vec3& b) { return (double)a.x * b.x + (double)a.y * b.y + (double)a.z * b.z; }
inline double comp(const Vec3& a, int axis) { return axis == 0 ? a.x : (axis == 1 ? a.y : a.z); }

// Orthonormal frame of a spec: d along the flow, e1 along the width axis
// projected onto the opening plane, e2 = d x e1.
inline void frameOf(const MACWater3D::EmitterSpec& s, Vec3& d, Vec3& e1, Vec3& e2) {
    double dx = s.direction.x, dy = s.direction.y, dz = s.direction.z;
    double n = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (!(n > 1.0e-12)) { dx = 0.0; dy = -1.0; dz = 0.0; n = 1.0; }
    dx /= n; dy /= n; dz /= n;
    double wx = s.widthAxis.x, wy = s.widthAxis.y, wz = s.widthAxis.z;
    double proj = wx * dx + wy * dy + wz * dz;
    wx -= proj * dx; wy -= proj * dy; wz -= proj * dz;
    double wn = std::sqrt(wx * wx + wy * wy + wz * wz);
    if (!(wn > 1.0e-4)) {
        // The axis least aligned with d.
        const double ax = std::fabs(dx), ay = std::fabs(dy), az = std::fabs(dz);
        wx = 0.0; wy = 0.0; wz = 0.0;
        if (ax <= ay && ax <= az) wx = 1.0; else if (ay <= az) wy = 1.0; else wz = 1.0;
        proj = wx * dx + wy * dy + wz * dz;
        wx -= proj * dx; wy -= proj * dy; wz -= proj * dz;
        wn = std::sqrt(wx * wx + wy * wy + wz * wz);
    }
    wx /= wn; wy /= wn; wz /= wn;
    d = v3(dx, dy, dz);
    e1 = v3(wx, wy, wz);
    e2 = v3(dy * wz - dz * wy, dz * wx - dx * wz, dx * wy - dy * wx);
}

}  // namespace water3d_emitter

// -----------------------------------------------------------------------------
// MACWater3D emitter members.
// -----------------------------------------------------------------------------

inline bool MACWater3D::staticSolidAt(int i, int j, int k) const {
    if (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz) return true;
    const int maxBt = std::max(1, (std::min({nx, ny, nz}) / 2) - 1);
    const int bt = water3d_internal::clampi(params.borderThickness, 1, maxBt);
    if (i < bt || i >= nx - bt || k < bt || k >= nz - bt || j < bt) return true;
    if (!params.openTop && j >= ny - bt) return true;
    const std::size_t id = (std::size_t)idxCell(i, j, k);
    return (id < solidUser.size() && solidUser[id] != 0) || (id < solidSdf.size() && solidSdf[id] != 0);
}

inline void MACWater3D::resetEmitterBookkeeping() {
    solidChange = SolidChangeReport{};
    for (EmitterRuntime& e : emitters) {
        e.owed = 0.0;
        e.requested = e.delivered = e.blocked = 0.0;
        e.refused = e.bodyDisplaced = e.bodyRemoved = 0.0;
        e.status = EmitterStatus::Off;
        e.stepScale = 1.0;
        e.appliedMeanSpeed = e.appliedFlowRate = 0.0;
        e.particlesTotal = 0;
        e.particlesLastStep = 0;
        e.activeLastStep = false;
        e.momentumFluxLastStep = 0.0;
        for (EmitterFace& f : e.faces) f.carry = 0.0;
    }
}

inline void MACWater3D::rebuildEmitterGeometry() {
    namespace em = water3d_emitter;
    emitterGeometryDirty = false;
    const int cellCount = nx * ny * nz;
    if (emitters.empty()) {
        if (!solidEmitter.empty()) {
            // The last body goes: its cells under the liquid are refilled.
            rebuildBorderSolids();
            const std::vector<uint8_t> before = solid;
            solidEmitter.clear();
            liquidForSolidChange(before, std::vector<int>());
            if (MACWater3DBackend* backend = activeBackend()) backend->solidsChanged(*this);
            else solidsChangedCpu();
        }
        return;
    }
    if (cellCount <= 0 || !(dx > 0.0f)) return;
    const Vec3 origin = tankOrigin();
    const double h = (double)dx;
    std::vector<uint8_t> body((std::size_t)cellCount, (uint8_t)0);
    bool anyBody = false;
    // Per emitter: its plug cells (also without a body: the faces need them).
    std::vector<std::vector<int>> plugs(emitters.size());
    for (std::size_t q = 0; q < emitters.size(); ++q) {
        EmitterRuntime& e = emitters[q];
        const EmitterSpec& s = e.spec;
        e.valid = false;
        e.faces.clear();
        e.bodyCells.clear();
        e.centreFrontCell = -1;
        em::frameOf(s, e.dir, e.e1, e.e2);
        e.centreGrid = Vec3{s.center.x + origin.x, s.center.y + origin.y, s.center.z + origin.z};
        const em::Opening o = em::openingOf(s);
        const em::Moments mo = em::profileMoments(o);
        e.area = em::area(s);
        e.flowRate = em::flowRate(s);
        e.meanSpeed = (e.area > 0.0) ? e.flowRate / e.area : 0.0;
        e.profileMean = mo.mean;
        e.centreToMean = (mo.mean > 0.0) ? 1.0 / mo.mean : 1.0;
        e.momentumFactor = (mo.mean > 0.0) ? mo.meanSq / (mo.mean * mo.mean) : 1.0;
        e.hydraulicDiameter = em::hydraulicDiameter(s);
        e.cellsAcross = em::narrowestSide(s) / h;
        e.specPeakSpeed = e.meanSpeed * e.centreToMean;
        e.geometryStatus = EmitterStatus::Ok;
        // Refused: an opening the grid cannot carry (EmitterStatus::TooSmall)
        // gets neither a body nor faces.
        if (!(e.area > 0.0) || e.cellsAcross < kEmitterMinCellsAcross - 1.0e-9) {
            e.geometryStatus = EmitterStatus::TooSmall;
            continue;
        }
        const double hd = 0.5 * h * (std::fabs((double)e.dir.x) + std::fabs((double)e.dir.y) + std::fabs((double)e.dir.z));
        const int depth = std::max(1, s.bodyCells);
        const double sMin = -hd - (double)depth * h + 1.0e-6 * h;
        const double sMaxPlug = -hd + 1.0e-6 * h;
        const double pipe = (s.inflowBoundary && s.pipeLength > 0.0f) ? (double)s.pipeLength : 0.0;
        const double extent = std::max(o.radius, std::sqrt(o.hw * o.hw + o.hh * o.hh)) + 2.0 * h;
        const double reach = extent + std::max(pipe, (double)depth * h + 2.0 * h);
        const int i0 = std::max(0, (int)std::floor((e.centreGrid.x - reach) / h)), i1 = std::min(nx - 1, (int)std::floor((e.centreGrid.x + reach) / h));
        const int j0 = std::max(0, (int)std::floor((e.centreGrid.y - reach) / h)), j1 = std::min(ny - 1, (int)std::floor((e.centreGrid.y + reach) / h));
        const int k0 = std::max(0, (int)std::floor((e.centreGrid.z - reach) / h)), k1 = std::min(nz - 1, (int)std::floor((e.centreGrid.z + reach) / h));
        for (int k = k0; k <= k1; ++k) {
            for (int j = j0; j <= j1; ++j) {
                for (int i = i0; i <= i1; ++i) {
                    // A plug cell may be a wall already (a nozzle flush with the
                    // tank wall or floor): it is not added to the body then.
                    const bool wall = staticSolidAt(i, j, k);
                    const double cx = (i + 0.5) * h - e.centreGrid.x, cy = (j + 0.5) * h - e.centreGrid.y, cz = (k + 0.5) * h - e.centreGrid.z;
                    const double sC = cx * e.dir.x + cy * e.dir.y + cz * e.dir.z;
                    if (sC < sMin) continue;
                    const bool plugRange = sC <= sMaxPlug;
                    if (!plugRange && !(pipe > 0.0 && sC <= pipe)) continue;
                    // Footprint of the cell on the opening plane: 4 x 4 x 4 samples.
                    bool touches = false, near = false;
                    for (int c = 0; c < 4 && !touches; ++c) {
                        for (int bq = 0; bq < 4 && !touches; ++bq) {
                            for (int aq = 0; aq < 4 && !touches; ++aq) {
                                const double px = cx + ((aq + 0.5) / 4.0 - 0.5) * h;
                                const double py = cy + ((bq + 0.5) / 4.0 - 0.5) * h;
                                const double pz = cz + ((c + 0.5) / 4.0 - 0.5) * h;
                                const double a = px * e.e1.x + py * e.e1.y + pz * e.e1.z;
                                const double b = px * e.e2.x + py * e.e2.y + pz * e.e2.z;
                                if (em::inside(o, a, b)) touches = true;
                                else if (!near && em::insideGrown(o, a, b, h)) near = true;
                            }
                        }
                    }
                    const int id = idxCell(i, j, k);
                    if (plugRange && touches) {
                        plugs[q].push_back(id);
                        if (s.inflowBoundary && !wall) { body[(std::size_t)id] = 1; e.bodyCells.push_back(id); anyBody = true; }
                    } else if (pipe > 0.0 && !touches && near && !wall) {
                        body[(std::size_t)id] = 1;
                        e.bodyCells.push_back(id);
                        anyBody = true;
                    }
                }
            }
        }
    }
    // Faces (needs every body): a plug face that looks along d into a cell
    // that is neither solid nor part of the same plug.
    const int S = kEmitterFaceSamples;
    const double sub = h / (double)S;
    std::vector<uint8_t> inPlug((std::size_t)cellCount, (uint8_t)0);
    for (std::size_t q = 0; q < emitters.size(); ++q) {
        EmitterRuntime& e = emitters[q];
        const EmitterSpec& s = e.spec;
        if (e.geometryStatus != EmitterStatus::Ok) continue;
        if (plugs[q].empty() || !(e.area > 0.0)) { e.geometryStatus = EmitterStatus::NoFaces; continue; }
        const em::Opening o = em::openingOf(s);
        for (int id : plugs[q]) inPlug[(std::size_t)id] = 1;
        const double toSpeed = (e.profileMean > 0.0) ? e.meanSpeed / e.profileMean : 0.0;
        const double peak = toSpeed;   // the profile is 1 at its peak
        const double gradCap = 2.0 * peak / h;
        double rawTotal = 0.0;
        std::vector<double> raw;
        for (int id : plugs[q]) {
            const int pi = id % nx, pj = (id / nx) % ny, pk = id / (nx * ny);
            for (int ax = 0; ax < 3; ++ax) {
                const double dAx = em::comp(e.dir, ax);
                if (std::fabs(dAx) < 1.0e-6) continue;
                const int sg = dAx > 0.0 ? 1 : -1;
                int ci = pi, cj = pj, ck = pk;
                if (ax == 0) ci += sg; else if (ax == 1) cj += sg; else ck += sg;
                if (ci < 0 || cj < 0 || ck < 0 || ci >= nx || cj >= ny || ck >= nz) continue;
                const int cid = idxCell(ci, cj, ck);
                if (staticSolidAt(ci, cj, ck) || body[(std::size_t)cid] || inPlug[(std::size_t)cid]) continue;
                EmitterFace f;
                f.axis = ax;
                f.sign = (float)sg;
                f.frontCell = cid;
                const int fi = (ax == 0) ? (sg > 0 ? pi + 1 : pi) : pi;
                const int fj = (ax == 1) ? (sg > 0 ? pj + 1 : pj) : pj;
                const int fk = (ax == 2) ? (sg > 0 ? pk + 1 : pk) : pk;
                f.faceIndex = (ax == 0) ? idxU(fi, fj, fk) : (ax == 1 ? idxV(fi, fj, fk) : idxW(fi, fj, fk));
                // The front cell's far face on the same axis (viscosity's downstream row).
                const int di = (ax == 0) ? (sg > 0 ? ci + 1 : ci) : ci;
                const int dj = (ax == 1) ? (sg > 0 ? cj + 1 : cj) : cj;
                const int dk = (ax == 2) ? (sg > 0 ? ck + 1 : ck) : ck;
                f.downstreamFace = (ax == 0) ? idxU(di, dj, dk) : (ax == 1 ? idxV(di, dj, dk) : idxW(di, dj, dk));
                f.corner[0] = (float)(fi * h);
                f.corner[1] = (float)(fj * h);
                f.corner[2] = (float)(fk * h);
                const int t1 = (ax == 0) ? 1 : 0;
                const int t2 = (ax == 2) ? 1 : 2;
                f.cdf.assign((std::size_t)S * S, 0.0f);
                f.speed.assign((std::size_t)S * S, 0.0f);
                f.gradA.assign((std::size_t)S * S, 0.0f);
                f.gradB.assign((std::size_t)S * S, 0.0f);
                double acc = 0.0, covered = 0.0, speedSum = 0.0;
                const double eps = 0.25 * sub;
                for (int n2 = 0; n2 < S; ++n2) {
                    for (int n1 = 0; n1 < S; ++n1) {
                        double p[3] = {(double)f.corner[0], (double)f.corner[1], (double)f.corner[2]};
                        p[t1] += (n1 + 0.5) * sub;
                        p[t2] += (n2 + 0.5) * sub;
                        const double rx = p[0] - e.centreGrid.x, ry = p[1] - e.centreGrid.y, rz = p[2] - e.centreGrid.z;
                        const double a = rx * e.e1.x + ry * e.e1.y + rz * e.e1.z;
                        const double b = rx * e.e2.x + ry * e.e2.y + rz * e.e2.z;
                        const double val = em::shapeValue(o, a, b);
                        const std::size_t si = (std::size_t)(n1 + S * n2);
                        acc += val * std::fabs(dAx) * sub * sub;
                        f.cdf[si] = (float)acc;
                        f.speed[si] = (float)(toSpeed * val);
                        if (em::inside(o, a, b)) { covered += 1.0; speedSum += toSpeed * val; }
                        if (val > 0.0 && o.profile != MACWater3D::EmitterProfile::Plug) {
                            double ga = toSpeed * (em::shapeValue(o, a + eps, b) - em::shapeValue(o, a - eps, b)) / (2.0 * eps);
                            double gb = toSpeed * (em::shapeValue(o, a, b + eps) - em::shapeValue(o, a, b - eps)) / (2.0 * eps);
                            const double gn = std::sqrt(ga * ga + gb * gb);
                            if (gn > gradCap) { ga *= gradCap / gn; gb *= gradCap / gn; }
                            f.gradA[si] = (float)ga;
                            f.gradB[si] = (float)gb;
                        }
                    }
                }
                if (!(acc > 0.0) || !(covered > 0.0)) continue;
                for (float& c : f.cdf) c = (float)((double)c / acc);
                f.cdf.back() = 1.0f;
                // The grid sees a liquid cell as full: the face carries the
                // stream's velocity (the profile's speed over the part of the
                // face the opening covers), not its flux over the whole face.
                // (Tried 2026-11-12 against the parabolic jet's compressed core,
                // see IMPLEMENTATION_STATUS.md "Emitters": the profile smoothed
                // with the transfer's B-spline, and as APIC's transfer lands it
                // on the face; 1.05 and 1.04 Q instead of 1.05 Q downstream,
                // momentum unchanged: not the cause.)
                f.velocity = (float)((double)sg * std::fabs(dAx) * speedSum / covered);
                // Plan row 5: the face's open fraction is the part the opening
                // covers; the rest is the nozzle's lip (a solid wall in the
                // plane of the opening), as an SDF solid's cut face.  The grid
                // then receives velocity x covered area: the flow rate, where
                // whole faces gave 1.19 Q (8 mm tap, 1 mm cells) to 1.55 Q.
                f.coverage = covered / (double)(S * S);
                raw.push_back(acc);
                rawTotal += acc;
                e.faces.push_back(std::move(f));
            }
        }
        for (int id : plugs[q]) inPlug[(std::size_t)id] = 0;
        if (e.faces.empty() || !(rawTotal > 0.0)) { e.faces.clear(); e.geometryStatus = EmitterStatus::NoFaces; continue; }
        // The particles' share of each face, scaled so the faces emit exactly
        // Q: the exact integral of the shape over the opening is mean x area.
        const double scale = (e.profileMean * e.area) / rawTotal;
        double total = 0.0, offset = 0.0, best = -1.0, gridFlux = 0.0, gridWhole = 0.0;
        for (std::size_t fq = 0; fq < e.faces.size(); ++fq) {
            EmitterFace& f = e.faces[fq];
            f.flux = raw[fq] * scale * toSpeed;
            total += f.flux;
            gridFlux += std::fabs((double)f.velocity) * f.coverage * h * h;
            gridWhole += std::fabs((double)f.velocity) * h * h;
            const int t1 = (f.axis == 0) ? 1 : 0, t2 = (f.axis == 2) ? 1 : 2;
            double c[3] = {(double)f.corner[0], (double)f.corner[1], (double)f.corner[2]};
            c[t1] += 0.5 * h;
            c[t2] += 0.5 * h;
            const double sF = (c[0] - e.centreGrid.x) * e.dir.x + (c[1] - e.centreGrid.y) * e.dir.y + (c[2] - e.centreGrid.z) * e.dir.z;
            offset += f.flux * (-sF);
            if (f.flux > best) { best = f.flux; e.centreFrontCell = f.frontCell; }
        }
        e.fluxTotal = total;
        // The sub-samples' quadrature of the covered part: scaled to the
        // particles' exact flux as theirs is (reported: gridScale).
        e.gridScale = (gridFlux > 0.0) ? total / gridFlux : 1.0;
        e.gridInflow = params.emitterCoveredInflow ? gridFlux * e.gridScale : gridWhole;
        e.gridInflowWholeFaces = gridWhole;
        e.openingOffset = (total > 0.0) ? offset / total : 0.0;
        e.quadratureScale = scale;
        e.valid = true;
    }
    // Faces more than one emitter leaves through (overlapping openings): the later emitter's velocity is the one the face
    // gets, the sources of both count.  Counted for the report only (EmitterReport::sharedFaces; 2026-12-04, bug scan P2-E1).
    {
        std::vector<long long> keys;
        for (const EmitterRuntime& e : emitters) {
            if (!e.valid) continue;
            for (const EmitterFace& f : e.faces) keys.push_back(((long long)f.axis << 40) | (long long)f.faceIndex);
        }
        std::sort(keys.begin(), keys.end());
        for (EmitterRuntime& e : emitters) {
            e.sharedFaces = 0;
            if (!e.valid) continue;
            for (const EmitterFace& f : e.faces) {
                const auto range = std::equal_range(keys.begin(), keys.end(), ((long long)f.axis << 40) | (long long)f.faceIndex);
                if (range.second - range.first > 1) ++e.sharedFaces;
            }
        }
    }
    // The bodies go into the solid mask when they changed; the liquid in the
    // cells a body takes moves out, the cells it leaves under the liquid are
    // refilled (relocateForSolidChange).
    std::vector<uint8_t> next;
    if (anyBody) next.swap(body);
    if (next != solidEmitter) {
        rebuildBorderSolids();
        const std::vector<uint8_t> before = solid;
        solidEmitter.swap(next);
        std::vector<int> owner;
        if (!solidEmitter.empty()) {
            owner.assign((std::size_t)cellCount, -1);
            for (std::size_t q = 0; q < emitters.size(); ++q) {
                for (int id : emitters[q].bodyCells) {
                    if (owner[(std::size_t)id] < 0) owner[(std::size_t)id] = (int)q;
                }
            }
        }
        liquidForSolidChange(before, owner);
        if (MACWater3DBackend* backend = activeBackend()) backend->solidsChanged(*this);
        else solidsChangedCpu();
    }
}

// timeStepLimits' emitter term: min(cfl, kEmitterMaxCfl) dx over the peak
// speed of every stream that is on within [now, now + dtCap) and not refused
// (infinite when there is none or cfl <= 0: a fixed step is the caller's,
// the per-step clamp then keeps the stream within one cell per step).
inline float MACWater3D::emitterStreamStepLimit(float cfl, float dtCap) const {
    namespace em = water3d_emitter;
    const float inf = std::numeric_limits<float>::infinity();
    if (emitters.empty() || !(cfl > 0.0f) || !(dx > 0.0f)) return inf;
    const double t0 = emitterClock, t1 = emitterClock + std::max(0.0, (double)dtCap);
    double peak = 0.0;
    for (const EmitterRuntime& e : emitters) {
        const EmitterSpec& s = e.spec;
        if (!s.enabled || (s.air && !params.twoPhase)) continue;
        if ((double)s.startTime >= t1 && (double)s.startTime > t0) continue;   // opens after the next cap
        if (s.stopTime >= 0.0f && (double)s.stopTime <= t0) continue;          // closed already
        if (em::narrowestSide(s) / (double)dx < kEmitterMinCellsAcross - 1.0e-9) continue;   // refused
        if (!emitterGeometryDirty && !e.valid) continue;
        peak = std::max(peak, e.specPeakSpeed * e.rateFactor);   // setEmitterRateFactor (x 1 by default)
    }
    if (!(peak > 0.0)) return inf;
    const double c = std::min((double)cfl, kEmitterMaxCfl);
    return (float)(c * (double)dx / peak);
}

// The boundary lists of this step: faces, sources and the viscous
// neighbours of every emitter that has an inflow boundary and is on during
// [t0, t1), scaled by the part of the step it is on.
inline void MACWater3D::prepareEmittersForStep(double t0, double t1) {
    if (emitterGeometryDirty) rebuildEmitterGeometry();
    EmitterBoundary next;
    next.version = emitterBC.version;
    const double stepLen = std::max(1.0e-12, t1 - t0);
    const double invDx3 = 1.0 / ((double)dx * dx * dx);
    std::vector<std::pair<int, double>> sources;
    for (EmitterRuntime& e : emitters) {
        const EmitterSpec& s = e.spec;
        // The step's speed clamp (EmitterStatus::SpeedLimited): the stream
        // may leave at most kEmitterMaxCfl cells in this step (air:
        // kEmitterMaxCflAir).
        e.stepScale = 1.0;
        e.speedLimit = (s.air ? kEmitterMaxCflAir : kEmitterMaxCfl) * (double)dx / stepLen;
        if (!e.valid || !s.enabled) continue;
        if (s.air && !params.twoPhase) continue;
        const double ta = std::max(t0, (double)s.startTime);
        const double tb = (s.stopTime >= 0.0f) ? std::min(t1, (double)s.stopTime) : t1;
        if (!(tb > ta)) continue;
        const double peak = e.meanSpeed * e.centreToMean * e.rateFactor;   // setEmitterRateFactor (x 1 by default)
        if (peak > e.speedLimit) e.stepScale = e.speedLimit / peak;
        if (!s.inflowBoundary) continue;
        // the part of the step the tap is open, the speed clamp and the ramp's mean over the step (EmitterSpec::rampTime)
        const double frac = std::min(1.0, (tb - ta) / stepLen) * e.stepScale * water3d_emitter::rampMean(s, ta, tb) * e.rateFactor;
        for (const EmitterFace& f : e.faces) {
            const float value = (float)((double)f.velocity * frac);
            next.faceAxis.push_back(f.axis);
            next.faceIndex.push_back(f.faceIndex);
            next.faceValue.push_back(value);
            // The divergence the face's velocity brings into the front cell
            // through the face's open (covered) part (plan row 5; whole faces
            // before, which over-stated the inflow at the rim).
            const double open = params.emitterCoveredInflow ? f.coverage * e.gridScale : 1.0;   // Params::emitterCoveredInflow
            sources.emplace_back(f.frontCell, std::fabs((double)f.velocity) * open * frac * (double)dx * dx * invDx3);
            if (f.downstreamFace >= 0) {
                next.viscAxis.push_back(f.axis);
                next.viscFace.push_back(f.downstreamFace);
                next.viscValue.push_back(value);
            }
        }
    }
    std::sort(sources.begin(), sources.end(), [](const std::pair<int, double>& a, const std::pair<int, double>& b) { return a.first < b.first; });
    for (std::size_t i = 0; i < sources.size();) {
        const int cell = sources[i].first;
        double sum = 0.0;
        for (; i < sources.size() && sources[i].first == cell; ++i) sum += sources[i].second;
        next.sourceCell.push_back(cell);
        next.sourceValue.push_back((float)sum);
    }
    const bool same = next.faceAxis == emitterBC.faceAxis && next.faceIndex == emitterBC.faceIndex &&
                      next.faceValue == emitterBC.faceValue && next.sourceCell == emitterBC.sourceCell &&
                      next.sourceValue == emitterBC.sourceValue && next.viscAxis == emitterBC.viscAxis &&
                      next.viscFace == emitterBC.viscFace && next.viscValue == emitterBC.viscValue;
    if (!same) {
        next.version = emitterBC.version + 1u;
        emitterBC = std::move(next);
    }
    rebuildInflowSides();
}

// Params::inflowParticlesToFace: the side bits of the cells in front of the
// inflow faces of this step that lie on the box border (water3d_common.h,
// inflowAxisBounds).  Faces inside the box (a nozzle body in the liquid) need
// none: no wall clamp acts there.  Rebuilt only when the face set or the
// switch changes, so the CUDA backend uploads it once per change.
inline void MACWater3D::rebuildInflowSides() {
    std::vector<int> key;
    // Params::particlesToWalls (fixes after plan step 14): the same side bits at every closed box wall
    const bool toWalls = params.particlesToWalls && !params.twoPhase;
    const bool inflowOn = params.inflowParticlesToFace && !params.twoPhase;   // two-phase is parked: unchanged
    const bool on = inflowOn || toWalls;
    if (on) {
        key.reserve(emitterBC.faceIndex.size() * 2u + 5u);
        // the grid's size, one entry each (2026-12-03, bug scan P2-U1: nx + 7919 (ny + 7919 nz) overflowed int on every
        // rig and channel grid, undefined behaviour that stopped each sanitizer run at step 1; the key is only compared)
        key.push_back(nx); key.push_back(ny); key.push_back(nz);
        if (toWalls) {
            key.push_back(-1 - (params.openTop ? 1 : 0) - (params.outletPlusX ? 2 : 0) - (inflowOn ? 4 : 0));
            key.push_back(effectiveBorderThickness());
        }
        if (inflowOn) {
            for (std::size_t i = 0; i < emitterBC.faceIndex.size(); ++i) {
                key.push_back(emitterBC.faceAxis[i]);
                key.push_back(emitterBC.faceIndex[i]);
            }
        }
    }
    if (key == inflowSideKey) return;
    inflowSideKey = key;
    ++inflowSideVersion;
    inflowSideMask.clear();
    inflowSideWalls = toWalls;
    if (!on) return;
    const int bt = effectiveBorderThickness();
    const int dims[3] = {nx, ny, nz};
    std::vector<uint8_t> mask;
    if (toWalls) {
        mask.assign((std::size_t)nx * ny * nz, (uint8_t)0);
        for (int k = bt; k < nz - bt; ++k)
            for (int j = bt; j < ny - bt; ++j)
                for (int i = bt; i < nx - bt; ++i) {
                    unsigned bits = 0;
                    if (i == bt) bits |= 1u;
                    if (i == nx - bt - 1 && !params.outletPlusX) bits |= 2u;
                    if (j == bt) bits |= 4u;
                    if (j == ny - bt - 1 && !params.openTop) bits |= 8u;
                    if (k == bt) bits |= 16u;
                    if (k == nz - bt - 1) bits |= 32u;
                    if (bits != 0) mask[(std::size_t)idxCell(i, j, k)] = (uint8_t)bits;
                }
    }
    if (!inflowOn) { inflowSideMask.swap(mask); return; }
    std::vector<long long> listedFaces(emitterBC.faceIndex.size());
    for (std::size_t i = 0; i < listedFaces.size(); ++i)
        listedFaces[i] = (long long)emitterBC.faceAxis[i] * 4294967296LL + (long long)emitterBC.faceIndex[i];
    std::sort(listedFaces.begin(), listedFaces.end());
    for (const EmitterRuntime& e : emitters) {
        for (const EmitterFace& f : e.faces) {
            if (f.frontCell < 0 || f.frontCell >= nx * ny * nz || f.axis < 0 || f.axis > 2) continue;
            // only faces that are on this step's list (emitter on, inflow boundary)
            if (!std::binary_search(listedFaces.begin(), listedFaces.end(), (long long)f.axis * 4294967296LL + (long long)f.faceIndex)) continue;
            const int ci = f.frontCell % nx, cj = (f.frontCell / nx) % ny, ck = f.frontCell / (nx * ny);
            const int c = (f.axis == 0) ? ci : (f.axis == 1 ? cj : ck);
            unsigned bit = 0;
            if (f.sign > 0.0f && c == bt) bit = 1u << (2 * f.axis);                               // face on the lower border plane
            else if (f.sign < 0.0f && c == dims[f.axis] - bt - 1) bit = 1u << (2 * f.axis + 1);   // upper border plane
            if (bit == 0) continue;
            if (mask.empty()) mask.assign((std::size_t)nx * ny * nz, (uint8_t)0);
            mask[(std::size_t)f.frontCell] |= (uint8_t)bit;
            // the cells behind the face along the stream (water3d_common.h, kInflowNearBit)
            const int stride = (f.axis == 0) ? 1 : (f.axis == 1 ? nx : nx * ny);
            const int dirSign = (f.sign > 0.0f) ? 1 : -1;
            for (int d = 0; d < water3d_internal::kInflowNearCells; ++d) {
                const int cc = c + dirSign * d;
                if (cc < bt || cc > dims[f.axis] - bt - 1) break;
                mask[(std::size_t)(f.frontCell + dirSign * d * stride)] |= (uint8_t)water3d_internal::kInflowNearBit;
            }
        }
    }
    inflowSideMask.swap(mask);
}

inline void MACWater3D::applyEmitterFaces(std::vector<float>& fu, std::vector<float>& fv, std::vector<float>& fw) const {
    const std::size_t n = emitterBC.faceIndex.size();
    for (std::size_t i = 0; i < n; ++i) {
        const int axis = emitterBC.faceAxis[i];
        std::vector<float>& f = (axis == 0) ? fu : (axis == 1 ? fv : fw);
        const int idx = emitterBC.faceIndex[i];
        if (idx >= 0 && (std::size_t)idx < f.size()) f[(std::size_t)idx] = emitterBC.faceValue[i];
    }
}

inline void MACWater3D::addEmitterSources(std::vector<float>& target) const {
    const std::size_t n = emitterBC.sourceCell.size();
    for (std::size_t i = 0; i < n; ++i) {
        const int c = emitterBC.sourceCell[i];
        if (c >= 0 && (std::size_t)c < target.size() && (std::size_t)c < solid.size() && !solid[(std::size_t)c]) {
            target[(std::size_t)c] += emitterBC.sourceValue[i];
        }
    }
}

inline double MACWater3D::emitterSourceWork(const std::vector<float>& p) const {
    double work = 0.0;
    const std::size_t n = emitterBC.sourceCell.size();
    for (std::size_t i = 0; i < n; ++i) {
        const int c = emitterBC.sourceCell[i];
        if (c >= 0 && (std::size_t)c < p.size() && !solid[(std::size_t)c]) work += (double)p[(std::size_t)c] * (double)emitterBC.sourceValue[i];
    }
    return work;
}

// Particles of this step for every emitter that is on during [t0, t1).
inline void MACWater3D::emitAfterStep(double t0, double t1) {
    namespace em = water3d_emitter;
    if (emitters.empty()) return;
    const double Vp = particleVolume();
    const int ppc = std::max(1, params.particlesPerCell);
    const double h = (double)dx;
    const int S = kEmitterFaceSamples;
    const double gy = (double)params.gravity;
    const double stepLen = std::max(1.0e-12, t1 - t0);
    long long headroom = std::numeric_limits<long long>::max() / 4;
    if (params.maxParticles > 0) {
        const long long have = isCudaEnabled() ? (long long)lastStats.particleCount : (long long)particles.size();
        headroom = std::max(0LL, (long long)params.maxParticles - have);
    }
    std::vector<Particle> liquidNew, airNew;
    for (std::size_t q = 0; q < emitters.size(); ++q) {
        EmitterRuntime& e = emitters[q];
        const EmitterSpec& s = e.spec;
        e.particlesLastStep = 0;
        e.activeLastStep = false;
        e.momentumFluxLastStep = 0.0;
        e.appliedMeanSpeed = e.appliedFlowRate = 0.0;
        e.status = EmitterStatus::Off;
        if (!s.enabled) continue;
        const double ta = std::max(t0, (double)s.startTime);
        const double tb = (s.stopTime >= 0.0f) ? std::min(t1, (double)s.stopTime) : t1;
        if (!(tb > ta)) continue;
        const double on = tb - ta;
        // Everything asked for while the tap is open is requested; what the
        // status keeps back is refused (requested = delivered + blocked +
        // refused + carry).  With a ramp (EmitterSpec::rampTime) the step owes
        // Q times the ramp's exact integral over the step.
        const double rm = em::rampMean(s, ta, tb);
        const double inc = e.flowRate * on * rm * e.rateFactor;   // setEmitterRateFactor (x 1 by default)
        e.requested += inc;
        if (s.air && !params.twoPhase) { e.status = EmitterStatus::Inactive; e.refused += inc; continue; }
        if (!e.valid) {
            e.status = (e.geometryStatus == EmitterStatus::Ok) ? EmitterStatus::NoFaces : e.geometryStatus;
            e.refused += inc;
            continue;
        }
        const double fs = std::max(0.0, std::min(1.0, e.stepScale));
        e.status = (fs < 1.0) ? EmitterStatus::SpeedLimited : EmitterStatus::Ok;
        e.refused += (1.0 - fs) * inc;
        e.appliedMeanSpeed = fs * rm * e.rateFactor * e.meanSpeed;
        e.appliedFlowRate = fs * rm * e.rateFactor * e.flowRate;
        e.activeLastStep = true;
        e.owed += fs * inc / Vp;
        const long long N = std::max(0LL, (long long)std::floor(e.owed + 1.0e-9));
        e.owed -= (double)N;
        // Split N over the faces by their fluxes (largest remainder).
        const std::size_t nf = e.faces.size();
        std::vector<long long> count(nf, 0);
        long long assigned = 0;
        for (std::size_t f = 0; f < nf; ++f) {
            e.faces[f].carry += e.faces[f].flux * fs * on * rm * e.rateFactor / Vp;
            count[f] = std::max(0LL, (long long)std::floor(e.faces[f].carry));
            assigned += count[f];
        }
        if (assigned != N) {
            std::vector<std::size_t> order(nf);
            std::iota(order.begin(), order.end(), (std::size_t)0);
            auto rem = [&](std::size_t f) { return e.faces[f].carry - (double)count[f]; };
            if (assigned < N) {
                std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return rem(a) > rem(b) || (rem(a) == rem(b) && a < b); });
                for (std::size_t r = 0; assigned < N; r = (r + 1) % nf) { ++count[order[r]]; ++assigned; }
            } else {
                std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return rem(a) < rem(b) || (rem(a) == rem(b) && a < b); });
                for (std::size_t r = 0; assigned > N; r = (r + 1) % nf) {
                    if (count[order[r]] > 0) { --count[order[r]]; --assigned; }
                }
            }
        }
        long long added = 0, blockedCount = 0;
        double momentum = 0.0;
        const double rho = s.air ? (double)params.airDensity : (double)params.liquidDensity;
        for (std::size_t f = 0; f < nf; ++f) {
            EmitterFace& face = e.faces[f];
            face.carry -= (double)count[f];
            const long long n = count[f];
            const int ax = face.axis;
            const int t1a = (ax == 0) ? 1 : 0, t2a = (ax == 2) ? 1 : 2;
            for (long long m = 0; m < n; ++m) {
                uint32_t seed = (uint32_t)stepCounter * 0x9E3779B1u ^ (uint32_t)(q + 1) * 0x85EBCA77u ^
                                (uint32_t)(f + 1) * 0xC2B2AE3Du ^ (uint32_t)(m + 1) * 0x27D4EB2Fu;
                const float x0 = water3d_internal::rand01(seed);
                const float x1 = water3d_internal::rand01(seed);
                const float x2 = water3d_internal::rand01(seed);
                const float x3 = water3d_internal::rand01(seed);
                const std::size_t si = (std::size_t)(std::upper_bound(face.cdf.begin(), face.cdf.end(), x0) - face.cdf.begin());
                const std::size_t idx = std::min(si, face.cdf.size() - 1);
                const int n1 = (int)(idx % (std::size_t)S), n2 = (int)(idx / (std::size_t)S);
                double p[3] = {(double)face.corner[0], (double)face.corner[1], (double)face.corner[2]};
                p[t1a] += ((double)n1 + (double)x1) / S * h;
                p[t2a] += ((double)n2 + (double)x2) / S * h;
                const double te = ta + on * ((double)m + (double)x3) / (double)n;
                const double tau = std::max(0.0, t1 - te);
                const double ramp = em::rampAt(s, te);   // EmitterSpec::rampTime (1 without a ramp)
                const double sp = fs * ramp * e.rateFactor * (double)face.speed[idx];
                double pos[3] = {p[0] + e.dir.x * sp * tau, p[1] + e.dir.y * sp * tau + 0.5 * gy * tau * tau, p[2] + e.dir.z * sp * tau};
                // Strictly in front of the face (a particle emitted at the end of the step).
                const double ahead = (pos[ax] - p[ax]) * (double)face.sign;
                if (ahead < 1.0e-3 * h) pos[ax] = p[ax] + (double)face.sign * 1.0e-3 * h;
                const int ci = (int)std::floor(pos[0] / h), cj = (int)std::floor(pos[1] / h), ck = (int)std::floor(pos[2] / h);
                bool ok = ci >= 0 && cj >= 0 && ck >= 0 && ci < nx && cj < ny && ck < nz;
                if (ok) {
                    const std::size_t cid = (std::size_t)idxCell(ci, cj, ck);
                    ok = !staticSolidAt(ci, cj, ck) && !(cid < solidEmitter.size() && solidEmitter[cid]);
                }
                if (!ok || added >= headroom) { ++blockedCount; continue; }
                Particle P;
                P.x = (float)pos[0]; P.y = (float)pos[1]; P.z = (float)pos[2];
                P.u = (float)(e.dir.x * sp);
                P.v = (float)(e.dir.y * sp + gy * tau);
                P.w = (float)(e.dir.z * sp);
                const double ga = fs * ramp * e.rateFactor * (double)face.gradA[idx], gb = fs * ramp * e.rateFactor * (double)face.gradB[idx];
                const double gx = ga * e.e1.x + gb * e.e2.x, gyv = ga * e.e1.y + gb * e.e2.y, gz = ga * e.e1.z + gb * e.e2.z;
                P.c00 = (float)(e.dir.x * gx); P.c01 = (float)(e.dir.x * gyv); P.c02 = (float)(e.dir.x * gz);
                P.c10 = (float)(e.dir.y * gx); P.c11 = (float)(e.dir.y * gyv); P.c12 = (float)(e.dir.y * gz);
                P.c20 = (float)(e.dir.z * gx); P.c21 = (float)(e.dir.z * gyv); P.c22 = (float)(e.dir.z * gz);
                P.phase = s.air ? kPhaseAir : kPhaseLiquid;
                if (inkEnabled && !s.air) {
                    // ink ports (plan step 9): the face point and the particle's own emission time
                    for (const InkPort& ip : inkPorts) {
                        if (ip.emitter != (int)q) continue;
                        if (p[t1a] < (double)ip.lo[t1a] || p[t1a] >= (double)ip.hi[t1a] ||
                            p[t2a] < (double)ip.lo[t2a] || p[t2a] >= (double)ip.hi[t2a] || !ip.openAt(te)) continue;
                        if (ip.round && !ip.covers(t1a, t2a, (float)p[t1a], (float)p[t2a])) continue;   // a round port (2026-11-28)
                        if (inkTestSkip && (added & 1)) break;
                        if (ip.colour == 1) P.ink1 = 1.0f; else P.ink0 = 1.0f;
                        inkEmitted[ip.colour == 1 ? 1 : 0] += 1.0;
                        break;
                    }
                }
                (s.air ? airNew : liquidNew).push_back(P);
                ++added;
                momentum += rho * Vp * sp;
            }
        }
        headroom -= added;
        e.particlesLastStep = (int)added;
        e.particlesTotal += added;
        e.delivered += (double)added * Vp;
        e.blocked += (double)blockedCount * Vp;
        e.momentumFluxLastStep = momentum / stepLen;
        if (s.air && added > 0 && params.twoPhasePocketVolume && e.centreFrontCell >= 0) {
            AirInjection a;
            a.cell = e.centreFrontCell;
            a.volume = (double)added / (double)ppc;
            airPocketInjections.push_back(a);
        }
    }
    MACWater3DBackend* backend = activeBackend();
    if (!liquidNew.empty()) { if (backend) backend->addParticlesRaw(*this, liquidNew, true); else addParticlesRawCpu(liquidNew, true); }
    if (!airNew.empty()) { if (backend) backend->addParticlesRaw(*this, airNew, false); else addParticlesRawCpu(airNew, false); }
    (void)em::kPi;
}

inline void MACWater3D::addParticlesRawCpu(const std::vector<Particle>& added, bool liquidPhase) {
    if (added.empty()) return;
    particles.reserve(particles.size() + added.size());
    for (const Particle& p : added) {
        particles.push_back(p);
        if (liquidPhase) {
            const int i = water3d_internal::clampi((int)std::floor(p.x / dx), 0, nx - 1);
            const int j = water3d_internal::clampi((int)std::floor(p.y / dx), 0, ny - 1);
            const int k = water3d_internal::clampi((int)std::floor(p.z / dx), 0, nz - 1);
            liquid[(std::size_t)idxCell(i, j, k)] = 1;
        }
    }
    if (liquidPhase) {
        if (desiredMass >= 0.0f) desiredMass += (float)added.size();
        if (params.twoPhase) removeAirInLiquidCells();
    }
    // The count "now" (liquidParticleCountNow: the records' water inside) includes what was just added, as the card's
    // does.  Before 2026-12-04 the CPU's count stayed at the last step's until the next step ended, so a CPU run's record
    // showed the last step's inflow as lost (the rig's start, 0.3 s at 2 mm: 80 particles of 4248 "lost", none missing).
    lastStats.particleCount = (int)particles.size();
    if (liquidPhase && lastStats.twoPhaseActive) lastStats.liquidParticleCount += (int)added.size();
    derivedFieldsDirty = true;
    clearCudaHostStateDirtyAll();
}

inline void MACWater3D::solidsChangedCpu() {
    topologyDirty = true;
    diffusionStencilDirty = true;
    rebuildBorderSolids();
    removeParticlesInSolids();
    enforceParticleBounds();
    buildLiquidMask();
    applyBoundary();
    rasterizeWaterField();
    clearCudaHostStateDirtyAll();
}

// The liquid of a solid-mask change (a nozzle body built, moved, resized or
// removed; setVoxelSolids): `before` is the combined mask before it, the new
// one is built here.  The CUDA backend's particles come to the host for the
// edit and go back as a whole (MACWater3DBackend::particlesEdited).
inline void MACWater3D::liquidForSolidChange(const std::vector<uint8_t>& before, const std::vector<int>& owner) {
    rebuildBorderSolids();
    MACWater3DBackend* backend = activeBackend();
    if (isCudaEnabled()) syncHostParticles();
    if (relocateForSolidChange(before, owner) && backend != nullptr) backend->particlesEdited(*this);
}

// Host particles; `solid` holds the new mask.
//  1. Every liquid particle in a cell that became solid moves to the nearest
//     cell with room: non-solid, under particlesPerCell, holding liquid,
//     touching liquid or just left by the solid (by cell distance, within 4
//     cells); failing that any non-solid cell under twice the count within 8;
//     failing that it is removed, with desiredMass, and reported.  A body
//     moved by a few cells therefore hands its liquid to the cells it left
//     (the liquid closes in behind it).  The particle keeps its velocity (the
//     liquid's, there), loses its APIC matrix and lands at a hashed point of
//     its new cell.  Air particles in the new solid cells are dropped.
//  2. Cells the solid left below the level of the liquid around them (per
//     6-connected group of left cells: the highest cell at least half full
//     of liquid among their 26 neighbours) are filled to particlesPerCell
//     with particles of liquid cells within 6 cells that keep 7/8 of the
//     count (then 3/4): the hole is spread thin over the liquid around it and
//     the density projection draws the rest from the surface, as it closes
//     every hole in the liquid.  Left as they were, such cells are a void:
//     zero pressure in a single-phase solve, so the liquid collapses into it
//     (3-11 m/s measured after moves of a 2-cell body), an air pocket that
//     keeps its volume in a two-phase one; filled to half only, cells of a
//     large hole could empty again (sporadic 1.4-2.6 m/s on the GPU).
//  3. Two-phase: air particles in cells that took liquid are dropped (as
//     removeAirInLiquidCells does for new liquid).
// Returns true when the particle set changed.
inline bool MACWater3D::relocateForSolidChange(const std::vector<uint8_t>& before, const std::vector<int>& owner) {
    namespace wi = water3d_internal;
    const int N = nx * ny * nz;
    SolidChangeReport& R = solidChange;
    R.cellsAdded = R.cellsFreed = 0;
    R.displaced = R.removed = R.filled = 0.0;
    R.unfilledCells = 0;
    R.airRemoved = 0;
    if (N <= 0 || (int)before.size() != N || (int)solid.size() != N) return false;
    std::vector<uint8_t> state((std::size_t)N, (uint8_t)0);   // 1: became solid, 2: left by the solid
    for (int c = 0; c < N; ++c) {
        const bool now = solid[(std::size_t)c] != 0, was = before[(std::size_t)c] != 0;
        if (now && !was) { state[(std::size_t)c] = 1; ++R.cellsAdded; }
        else if (!now && was) { state[(std::size_t)c] = 2; ++R.cellsFreed; }
    }
    if (R.cellsAdded == 0 && R.cellsFreed == 0) return false;
    ++R.changes;
    const std::size_t P = particles.size();
    if (P == 0) return false;
    const int ppc = std::max(1, params.particlesPerCell);
    const int half = std::max(1, ppc / 2);
    const int keepThin = std::max(half, ppc - std::max(1, ppc / 8));   // donors keep 7/8 ...
    const int keep = std::max(half, (3 * ppc + 3) / 4);                // ... then 3/4
    const double Vp = particleVolume();
    const double h = (double)dx;
    // Particles by cell (counting sort, stable).
    std::vector<int> start((std::size_t)N + 1, 0), cellOf(P), order(P);
    std::vector<int> liq((std::size_t)N, 0);
    for (std::size_t p = 0; p < P; ++p) {
        const Particle& q = particles[p];
        const int i = wi::clampi((int)std::floor(q.x / dx), 0, nx - 1);
        const int j = wi::clampi((int)std::floor(q.y / dx), 0, ny - 1);
        const int k = wi::clampi((int)std::floor(q.z / dx), 0, nz - 1);
        const int c = idxCell(i, j, k);
        cellOf[p] = c;
        ++start[(std::size_t)c + 1];
        if (q.phase != kPhaseAir) ++liq[(std::size_t)c];
    }
    for (int c = 0; c < N; ++c) start[(std::size_t)c + 1] += start[(std::size_t)c];
    {
        std::vector<int> fill(start.begin(), start.end() - 1);
        for (std::size_t p = 0; p < P; ++p) order[(std::size_t)fill[(std::size_t)cellOf[p]]++] = (int)p;
    }
    std::vector<uint8_t> drop(P, (uint8_t)0), moved(P, (uint8_t)0), touched((std::size_t)N, (uint8_t)0);
    auto openCell = [&](int i, int j, int k) {
        return i >= 0 && j >= 0 && k >= 0 && i < nx && j < ny && k < nz && solid[(std::size_t)idxCell(i, j, k)] == 0;
    };
    auto liquidSide = [&](int c) {
        if (liq[(std::size_t)c] > 0 || state[(std::size_t)c] == 2) return true;
        const int i = c % nx, j = (c / nx) % ny, k = c / (nx * ny);
        const int nb[6][3] = {{i - 1, j, k}, {i + 1, j, k}, {i, j - 1, k}, {i, j + 1, k}, {i, j, k - 1}, {i, j, k + 1}};
        for (const auto& n : nb) {
            if (openCell(n[0], n[1], n[2]) && liq[(std::size_t)idxCell(n[0], n[1], n[2])] > 0) return true;
        }
        return false;
    };
    // The nearest non-solid cell (by squared cell distance, first in scan
    // order on ties) under `cap` liquid particles within maxR cells.
    auto nearest = [&](int c0, int maxR, int cap, bool needSide) {
        const int i0 = c0 % nx, j0 = (c0 / nx) % ny, k0 = c0 / (nx * ny);
        int best = -1, bestD2 = std::numeric_limits<int>::max();
        for (int r = 1; r <= maxR && r * r < bestD2; ++r) {
            for (int dk = -r; dk <= r; ++dk) {
                for (int dj = -r; dj <= r; ++dj) {
                    for (int di = -r; di <= r; ++di) {
                        if (std::max({std::abs(di), std::abs(dj), std::abs(dk)}) != r) continue;
                        const int d2 = di * di + dj * dj + dk * dk;
                        if (d2 >= bestD2 || !openCell(i0 + di, j0 + dj, k0 + dk)) continue;
                        const int c = idxCell(i0 + di, j0 + dj, k0 + dk);
                        if (liq[(std::size_t)c] >= cap || (needSide && !liquidSide(c))) continue;
                        best = c;
                        bestD2 = d2;
                    }
                }
            }
        }
        return best;
    };
    auto place = [&](std::size_t p, int c, uint32_t salt) {
        Particle& q = particles[p];
        const int i = c % nx, j = (c / nx) % ny, k = c / (nx * ny);
        uint32_t seed = (uint32_t)(p + 1) * 0x9E3779B1u ^ (uint32_t)(c + 1) * 0x85EBCA77u ^ salt * 0xC2B2AE3Du ^
                        (uint32_t)R.changes * 0x27D4EB2Fu;
        q.x = (float)(((double)i + 0.05 + 0.9 * (double)wi::rand01(seed)) * h);
        q.y = (float)(((double)j + 0.05 + 0.9 * (double)wi::rand01(seed)) * h);
        q.z = (float)(((double)k + 0.05 + 0.9 * (double)wi::rand01(seed)) * h);
        q.c00 = q.c01 = q.c02 = 0.0f;
        q.c10 = q.c11 = q.c12 = 0.0f;
        q.c20 = q.c21 = q.c22 = 0.0f;
        moved[p] = 1;
        touched[(std::size_t)c] = 1;
        ++liq[(std::size_t)c];
    };
    // 1. The liquid in cells that became solid.
    std::vector<int> displaced;
    for (int c = 0; c < N; ++c) {
        if (state[(std::size_t)c] != 1) continue;
        for (int r = start[(std::size_t)c]; r < start[(std::size_t)c + 1]; ++r) {
            const std::size_t p = (std::size_t)order[(std::size_t)r];
            if (particles[p].phase == kPhaseAir) { drop[p] = 1; ++R.airRemoved; continue; }
            displaced.push_back((int)p);
        }
        liq[(std::size_t)c] = 0;
    }
    long long removedLiquid = 0, filledCount = 0;
    int cachedFrom = -1, cachedTo = -1;
    for (int pi : displaced) {
        const std::size_t p = (std::size_t)pi;
        const int c0 = cellOf[p];
        int to = (c0 == cachedFrom && cachedTo >= 0 && liq[(std::size_t)cachedTo] < ppc) ? cachedTo : -1;
        if (to < 0) to = nearest(c0, 4, ppc, true);
        if (to < 0) to = nearest(c0, 8, 2 * ppc, false);
        const int own = (owner.size() == (std::size_t)N) ? owner[(std::size_t)c0] : -1;
        if (own >= 0 && own < (int)emitters.size()) emitters[(std::size_t)own].bodyDisplaced += Vp;
        if (to < 0) {
            drop[p] = 1;
            ++removedLiquid;
            if (own >= 0 && own < (int)emitters.size()) emitters[(std::size_t)own].bodyRemoved += Vp;
            continue;
        }
        cachedFrom = c0;
        cachedTo = to;
        place(p, to, 1u);
    }
    // 2. Cells left by the solid below the surrounding liquid's level.
    std::vector<int> group((std::size_t)N, -1), level, stack;
    for (int c0 = 0; c0 < N; ++c0) {
        if (state[(std::size_t)c0] != 2 || group[(std::size_t)c0] >= 0) continue;
        const int g = (int)level.size();
        level.push_back(-1);
        group[(std::size_t)c0] = g;
        stack.assign(1, c0);
        while (!stack.empty()) {
            const int a = stack.back();
            stack.pop_back();
            const int ai = a % nx, aj = (a / nx) % ny, ak = a / (nx * ny);
            for (int dk = -1; dk <= 1; ++dk) {
                for (int dj = -1; dj <= 1; ++dj) {
                    for (int di = -1; di <= 1; ++di) {
                        if (di == 0 && dj == 0 && dk == 0) continue;
                        if (!openCell(ai + di, aj + dj, ak + dk)) continue;
                        const int n = idxCell(ai + di, aj + dj, ak + dk);
                        if (state[(std::size_t)n] == 2) {
                            if (group[(std::size_t)n] < 0 && std::abs(di) + std::abs(dj) + std::abs(dk) == 1) {
                                group[(std::size_t)n] = g;
                                stack.push_back(n);
                            }
                        } else if (liq[(std::size_t)n] >= half) {
                            level[(std::size_t)g] = std::max(level[(std::size_t)g], aj + dj);
                        }
                    }
                }
            }
        }
    }
    std::vector<std::pair<int, int>> donors;
    for (int c = 0; c < N; ++c) {
        if (state[(std::size_t)c] != 2) continue;
        const int g = group[(std::size_t)c];
        const int cj = (c / nx) % ny;
        if (g < 0 || level[(std::size_t)g] < 0 || cj > level[(std::size_t)g]) continue;   // above the liquid around it
        int need = ppc - liq[(std::size_t)c];
        const int ci = c % nx, ck = c / (nx * ny);
        for (int pass = 0; pass < 2 && need > 0; ++pass) {
            const int keepNow = (pass == 0) ? keepThin : keep;
            for (int r = 1; r <= 6 && need > 0; ++r) {
                donors.clear();
                for (int dk = -r; dk <= r; ++dk) {
                    for (int dj = -r; dj <= r; ++dj) {
                        for (int di = -r; di <= r; ++di) {
                            if (std::max({std::abs(di), std::abs(dj), std::abs(dk)}) != r) continue;
                            if (!openCell(ci + di, cj + dj, ck + dk)) continue;
                            const int d = idxCell(ci + di, cj + dj, ck + dk);
                            if (state[(std::size_t)d] == 2 || liq[(std::size_t)d] <= keepNow) continue;
                            donors.emplace_back(di * di + dj * dj + dk * dk, d);
                        }
                    }
                }
                std::sort(donors.begin(), donors.end());
                for (const auto& dn : donors) {
                    if (need <= 0) break;
                    const int d = dn.second;
                    for (int r2 = start[(std::size_t)d]; r2 < start[(std::size_t)d + 1] && need > 0 && liq[(std::size_t)d] > keepNow; ++r2) {
                        const std::size_t p = (std::size_t)order[(std::size_t)r2];
                        if (drop[p] || moved[p] || particles[p].phase == kPhaseAir) continue;
                        --liq[(std::size_t)d];
                        place(p, c, 2u);
                        --need;
                        ++filledCount;
                    }
                }
            }
        }
        if (liq[(std::size_t)c] < half) ++R.unfilledCells;
    }
    // 3. Two-phase: no air left in a cell that took liquid.
    if (params.twoPhase) {
        for (int c = 0; c < N; ++c) {
            if (!touched[(std::size_t)c]) continue;
            for (int r = start[(std::size_t)c]; r < start[(std::size_t)c + 1]; ++r) {
                const std::size_t p = (std::size_t)order[(std::size_t)r];
                if (!drop[p] && !moved[p] && particles[p].phase == kPhaseAir) { drop[p] = 1; ++R.airRemoved; }
            }
        }
    }
    bool anyDrop = false;
    for (std::size_t p = 0; p < P && !anyDrop; ++p) anyDrop = drop[p] != 0;
    if (anyDrop) {
        std::size_t write = 0;
        for (std::size_t p = 0; p < P; ++p) if (!drop[p]) particles[write++] = particles[p];
        particles.resize(write);
    }
    if (removedLiquid > 0 && desiredMass >= 0.0f) desiredMass = std::max(0.0f, desiredMass - (float)removedLiquid);
    R.displaced = (double)displaced.size() * Vp;
    R.removed = (double)removedLiquid * Vp;
    R.filled = (double)filledCount * Vp;
    R.displacedTotal += R.displaced;
    R.removedTotal += R.removed;
    R.filledTotal += R.filled;
    const bool changed = anyDrop || !displaced.empty() || filledCount > 0;
    if (changed) derivedFieldsDirty = true;
    return changed;
}

// The status a report shows: the geometry's verdict when it refused the
// opening (from the spec while the geometry waits for its rebuild), else the
// last step's.
inline MACWater3D::EmitterStatus MACWater3D::emitterStatusNow(std::size_t q) const {
    namespace em = water3d_emitter;
    const EmitterRuntime& e = emitters[q];
    if (!(em::area(e.spec) > 0.0) || !(dx > 0.0f) || em::narrowestSide(e.spec) / (double)dx < kEmitterMinCellsAcross - 1.0e-9) {
        return EmitterStatus::TooSmall;
    }
    if (!emitterGeometryDirty && e.geometryStatus == EmitterStatus::NoFaces) return EmitterStatus::NoFaces;
    return e.status;
}

inline std::string MACWater3D::emitterUnitsRecord() const {
    namespace em = water3d_emitter;
    std::ostringstream os;
    os << std::setprecision(7);
    const bool solidLines = solidChange.displacedTotal + solidChange.filledTotal + solidChange.removedTotal > 0.0;
    if (emitters.empty() && !solidLines) return std::string();
    if (emitters.empty()) {
        os << "solid_changes = " << solidChange.changes << "  # changes of the solid mask since the reset (setVoxelSolids, nozzle bodies)\n"
           << "solid_change_displaced = " << solidChange.displacedTotal * 1000.0 << " L  # liquid moved out of cells that became solid\n"
           << "solid_change_filled = " << solidChange.filledTotal * 1000.0 << " L  # liquid moved into cells a solid left below the liquid's level\n"
           << "solid_change_removed = " << solidChange.removedTotal * 1000.0 << " L  # liquid removed for want of room (0 unless the tank is full)\n";
        return os.str();
    }
    os << "emitters = " << emitters.size() << "  # nozzle emitters (plan row 4): exact flow rate by bookkeeping\n";
    const Vec3 origin = tankOrigin();
    const double nu = (double)params.viscosity, g = std::fabs((double)params.gravity);
    for (std::size_t q = 0; q < emitters.size(); ++q) {
        const EmitterRuntime& e = emitters[q];
        const EmitterSpec& s = e.spec;
        const std::string k = "emitter" + std::to_string(q) + "_";
        const double A = em::area(s), Q = em::flowRate(s), U = (A > 0.0) ? Q / A : 0.0;
        const em::Moments mo = em::profileMoments(em::openingOf(s));
        const double Dh = em::hydraulicDiameter(s);
        os << k << "phase = " << (s.air ? "air" : "liquid") << (s.air && !params.twoPhase ? "  # (inactive: single phase)" : "") << "\n"
           << k << "enabled = " << (s.enabled ? "on" : "off") << "\n"
           << k << "shape = " << em::shapeName(s.shape) << "\n";
        if (s.shape == EmitterShape::Circle) os << k << "diameter = " << s.diameter << " m  # " << 1000.0 * s.diameter << " mm\n";
        else os << k << "size = " << s.width << " x " << s.height << " m  # width (along width_axis) x " << (s.shape == EmitterShape::Slot ? "gap" : "height") << "\n";
        os << k << "area = " << A << " m^2  # opening, exact\n"
           << k << "flow_rate = " << Q * 1000.0 << " L/s = " << Q << " m^3/s  # physics" << (s.flowRate > 0.0f ? ", given" : ", from the mean speed") << "\n"
           << k << "mean_speed = " << U << " m/s  # flow rate / area" << (s.flowRate > 0.0f ? "" : ", given") << "\n"
           << k << "profile = " << em::profileName(s.profile) << "  # centre / mean " << (mo.mean > 0.0 ? 1.0 / mo.mean : 1.0)
           << ", momentum factor " << (mo.mean > 0.0 ? mo.meanSq / (mo.mean * mo.mean) : 1.0) << "\n"
           << k << "peak_speed = " << (mo.mean > 0.0 ? U / mo.mean : U) << " m/s\n"
           << k << "centre = " << s.center.x << " " << s.center.y << " " << s.center.z << " m  # tank coordinates (grid: +"
           << origin.x << " m)\n"
           << k << "direction = " << e.dir.x << " " << e.dir.y << " " << e.dir.z << "  # unit vector of the flow\n";
        if (s.shape != EmitterShape::Circle) os << k << "width_axis = " << e.e1.x << " " << e.e1.y << " " << e.e1.z << "\n";
        os << k << "start_time = " << s.startTime << " s\n"
           << k << "stop_time = ";
        if (s.stopTime >= 0.0f) os << s.stopTime << " s\n"; else os << "never\n";
        os << k << "inflow_boundary = " << (s.inflowBoundary ? "on" : "off")
           << "  # solid nozzle body + prescribed inflow faces + divergence source; off: particles only\n"
           << k << "body = " << e.bodyCells.size() << " cells  # " << std::max(1, s.bodyCells) << " cells deep"
           << (s.pipeLength > 0.0f ? ", with the pipe wall" : "") << "\n"
           << k << "pipe_length = " << s.pipeLength << " m\n"
           << k << "faces = " << e.faces.size() << "  # cell faces the stream leaves through (" << (e.valid ? "built" : "not built") << ")\n"
           << k << "face_flux = " << e.fluxTotal * 1000.0 << " L/s  # particles' flux over the faces (= flow rate); quadrature scale "
           << e.quadratureScale << "\n"
           << k << "grid_inflow = " << e.gridInflow * 1000.0 << " L/s  # face velocity x open (covered) face area, scaled by "
           << e.gridScale << " (sub-sample quadrature); whole faces would give " << (e.fluxTotal > 0.0 ? e.gridInflowWholeFaces / e.fluxTotal : 0.0)
           << " x the flow rate\n"
           << k << "opening_offset = " << e.openingOffset << " m  # the faces lie this far behind the given plane (grid)\n"
           << k << "cells_across = " << ((dx > 0.0f) ? Dh / (double)dx : 0.0) << "  # hydraulic diameter / cell size (resolution)\n"
           << k << "hydraulic_diameter = " << Dh << " m  # 4 A / perimeter\n";
        if (!s.air && nu > 0.0) os << k << "reynolds = " << U * Dh / nu << "  # physics, U D_h / nu\n";
        if (g > 0.0 && Dh > 0.0) os << k << "froude = " << U / std::sqrt(g * Dh) << "  # physics, U / sqrt(g D_h)\n";
        if (!s.air) {
            if (params.twoPhase && params.surfaceTension > 0.0f && Dh > 0.0)
                os << k << "weber = " << (double)params.liquidDensity * U * U * Dh / (double)params.surfaceTension << "  # physics, rho U^2 D_h / sigma\n";
            else os << k << "weber = n/a  # surface tension not modelled in this run\n";
        }
        os << k << "requested = " << e.requested * 1000.0 << " L  # flow rate x time on, since the reset\n"
           << k << "delivered = " << e.delivered * 1000.0 << " L  # particles created x particle volume\n"
           << k << "blocked = " << e.blocked * 1000.0 << " L  # would have landed in a solid / over the particle cap\n";
        const EmitterStatus st = emitterStatusNow(q);
        const char* why = "emitting as specified";
        if (st == EmitterStatus::Off) why = "tap closed or outside its start/stop times";
        else if (st == EmitterStatus::Inactive) why = "air nozzle in a single-phase run: idle";
        else if (st == EmitterStatus::TooSmall) why = "refused: the opening is narrower than the solver's minimum (no body, no faces)";
        else if (st == EmitterStatus::NoFaces) why = "refused: no open cell face in front of the opening";
        else if (st == EmitterStatus::SpeedLimited) why = "clamped: the peak speed would cross more than one cell in the step";
        os << k << "refused = " << e.refused * 1000.0 << " L  # kept back by the status (requested = delivered + blocked + refused + carry)\n"
           << k << "carry = " << e.owed * particleVolume() * 1000.0 << " L  # owed, not yet a whole particle\n"
           << k << "status = " << emitterStatusName(st) << "  # " << why << "\n"
           << k << "narrowest_cells = " << ((dx > 0.0f) ? em::narrowestSide(s) / (double)dx : 0.0)
           << "  # narrowest side / dx; the solver refuses an opening under " << kEmitterMinCellsAcross << " cells\n"
           << k << "speed_limit = " << e.speedLimit << " m/s  # peak speed the last step allowed: "
           << (s.air ? kEmitterMaxCflAir : kEmitterMaxCfl) << " cells per step x dx / dt; faster is clamped\n"
           << k << "applied_mean_speed = " << e.appliedMeanSpeed << " m/s  # last step, after the clamp\n"
           << k << "applied_flow_rate = " << e.appliedFlowRate * 1000.0 << " L/s  # last step, after the clamp\n"
           << k << "body_displaced = " << e.bodyDisplaced * 1000.0 << " L  # liquid moved out of the cells the body took (since the reset)\n"
           << k << "body_removed = " << e.bodyRemoved * 1000.0 << " L  # of that, removed for want of room\n";
    }
    os << "solid_changes = " << solidChange.changes << "  # changes of the solid mask since the reset (nozzle bodies, setVoxelSolids)\n"
       << "solid_change_displaced = " << solidChange.displacedTotal * 1000.0 << " L  # liquid moved out of cells that became solid\n"
       << "solid_change_filled = " << solidChange.filledTotal * 1000.0 << " L  # liquid moved into cells a solid left below the liquid's level\n"
       << "solid_change_removed = " << solidChange.removedTotal * 1000.0 << " L  # liquid removed for want of room (0 unless the tank is full)\n";
    return os.str();
}
