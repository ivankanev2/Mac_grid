#pragma once

// -----------------------------------------------------------------------------
// Solids from signed distance functions (plan row 5, 2026-11-18): analytic
// shapes and closed meshes (Water3D/water3d_sdf.h) on the MAC grid with
// cut-cell face fractions in the pressure solve.
//
//   node SDF      solidPhiNode, (nx+1)(ny+1)(nz+1) nodes at (i, j, k) dx in
//                 grid coordinates, metres, the union (min) of the solids,
//                 carved ones subtracted (max(phi, -phi_carve)).
//   face fraction the part of each cell face where the solid SDF is positive
//                 (open), 4 x 4 sub-squares with the exact SDF at their
//                 corners, linear along the edges: exact for a plane
//                 (water3d_sdf::squareFractionOpen).  Stored in uFaceOpen /
//                 vFaceOpen / wFaceOpen; the pressure matrix and the
//                 divergence weigh each face by it [Batty, Bertails, Bridson
//                 2007; Ng, Min, Gibou 2009] (faceOpenCoeff: the fraction,
//                 zero below kFaceClosedThreshold).
//   cell fraction cellOpenFrac: open volume of the cell, 4^3 sub-cubes with
//                 a linear ramp of the SDF across each (exact for an axis-
//                 aligned plane).  The particle density estimates (density
//                 projection, ghost-fluid surface) divide by it.
//   solidSdf      cells whose six faces are all closed: no pressure unknown,
//                 part of the solid mask like the voxel solids.  A cell the
//                 surface only cuts stays a fluid cell with smaller faces.
// Particles are pushed out along the SDF gradient to kSolidParticleGap dx
// and lose the velocity component into the wall (free slip); a closed face
// next to the liquid gets the extrapolated velocity minus its component along
// the SDF normal (Batty's constraint), so particles at the wall sample a
// tangential velocity.  The viscosity solve holds closed faces at zero.
// Wall friction (plan step 11, 2026-11-24; SolidSpec::wallFriction, single
// phase): the viscosity solve puts the no-slip wall at the true surface
// (Gibou, Fedkiw, Cheng, Kang 2002): a face whose stencil neighbour lies across
// the surface uses the wall's velocity at theta dx (theta from the exact SDF
// at the two face centres, at least Params::frictionThetaMin) with the weight
// 1 / theta; faces whose centre lies in the solid are no unknowns.  The closed
// faces in the solid then carry the velocity mirrored through the surface
// (zero at the surface, growing with the depth at the shear of the water
// beside it), not the extrapolated one, before the constraint takes out the
// normal part: the particles at the wall sample the wall layer.  An open
// face whose centre lies in the solid gets the mirrored tangential part too
// and keeps the projection's normal part (measured in the slot at 30 degrees,
// CPU: the particles in the first quarter cell moved 4.5 x the exact speed
// with the closed faces alone, 1.4 x with these).
// rebuildFrictionLinks, mirrorFrictionGhosts below; the CUDA backend uses the
// same arrays (uploaded with the face fractions).
// Walls thinner than kSolidMinWallCells cells grow outwards (inner surface
// kept): the simulation then sees what it can resolve; the export writes the
// simulated geometry.
// -----------------------------------------------------------------------------

#include "water3d_sdf.h"

// Included once, by mac_water3d.cpp: the member functions below are ordinary
// (not inline) definitions so the tools link against them.

#include <chrono>
#include <memory>
#include <sys/stat.h>

namespace water3d_solid {

constexpr double kSolidMinWallCells = 2.0;     // thinner walls grow outwards to this
constexpr float kSolidParticleGap = 0.01f;     // cells: particles kept this far outside
constexpr float kLiquidExtrapolateBelow = 0.5f;   // two-phase: open volume under which a cut cell takes its level set from its neighbours
constexpr float kLevelSetWetDepth = 0.25f;        // two-phase: level set (cells) of a cut cell counted liquid with no liquid cell to copy from
constexpr int kLiquidExtendPasses = 3;            // passes of extendLiquidIntoCutCells: a pair of empty cut cells needs two, an empty
                                                  // whole cell beside a cut cell that turns liquid in the second pass a third
constexpr int kEnclosedVoidCells = 4;          // single phase: an enclosed group of at most this many empty cells is liquid
constexpr int kFaceSub = 4;                    // sub-squares per face side
constexpr int kCellSub = 4;                    // sub-cubes per cell side

}  // namespace water3d_solid

struct MACWater3D::SolidRuntime {
    SolidSpec spec;
    water3d_sdf::SolidGeom geom;
    std::shared_ptr<water3d_sdf::TriMesh> mesh;
    std::shared_ptr<water3d_sdf::MeshSdf> meshSdf;
    std::string meshKey;        // path + size + mtime + grid spacing the mesh SDF was built for
    SolidReport report;
};

water3d_sdf::V3 water3dSdfV(const MACWater3D::Vec3& a) { return water3d_sdf::v3(a.x, a.y, a.z); }

const char* MACWater3D::solidStatusName(SolidStatus s) {
    switch (s) {
        case SolidStatus::Ok: return "ok";
        case SolidStatus::Thickened: return "thickened";
        case SolidStatus::Disabled: return "disabled";
        case SolidStatus::MeshError: return "mesh_error";
        case SolidStatus::OpenMesh: return "open_mesh";
        case SolidStatus::Outside: return "outside";
    }
    return "unknown";
}

const char* MACWater3D::solidShapeName(SolidShape s) {
    return water3d_sdf::shapeName((water3d_sdf::Shape)(int)s);
}

// ---- API ---------------------------------------------------------------------

int MACWater3D::addSolid(const SolidSpec& spec) {
    solidsRt.emplace_back(std::make_shared<SolidRuntime>());
    solidsRt.back()->spec = spec;
    sdfSolidsDirty = true;
    return (int)solidsRt.size() - 1;
}

bool MACWater3D::setSolid(int index, const SolidSpec& spec) {
    if (index < 0 || index >= (int)solidsRt.size()) return false;
    solidsRt[(std::size_t)index]->spec = spec;
    sdfSolidsDirty = true;
    return true;
}

void MACWater3D::removeSolid(int index) {
    if (index < 0 || index >= (int)solidsRt.size()) return;
    solidsRt.erase(solidsRt.begin() + index);
    sdfSolidsDirty = true;
}

void MACWater3D::clearSolids() {
    if (solidsRt.empty() && !sdfSolidsPresent) return;
    solidsRt.clear();
    sdfSolidsDirty = true;
}

const MACWater3D::SolidSpec& MACWater3D::solidSpec(int index) const {
    return solidsRt[(std::size_t)index]->spec;
}

MACWater3D::SolidReport MACWater3D::solidReport(int index) const {
    if (index < 0 || index >= (int)solidsRt.size()) return SolidReport{};
    return solidsRt[(std::size_t)index]->report;
}

void MACWater3D::refreshSolids() {
    if (sdfSolidsDirty) rebuildSdfSolids();
}

float MACWater3D::solidDistance(const Vec3& tankPosition) const {
    if (!sdfSolidsPresent) return 1e9f;
    return (float)sdfCombined(water3dSdfV(tankPosition));
}

bool MACWater3D::exportSolidObj(int index, const std::string& path, int segments) const {
    if (index < 0 || index >= (int)solidsRt.size()) return false;
    const SolidRuntime& rt = *solidsRt[(std::size_t)index];
    if (rt.report.status == SolidStatus::MeshError) return false;
    const water3d_sdf::TriMesh m = rt.geom.tessellate(segments);
    std::ostringstream c;
    c << "solid " << index << " '" << rt.spec.name << "' " << solidShapeName(rt.spec.shape)
      << " as simulated (walls under " << water3d_solid::kSolidMinWallCells << " cells thickened outwards)\n"
      << "units: metres, tank coordinates (origin at the tank's inner corner, y up)\n"
      << "cell size " << dx << " m; enclosed volume " << water3d_sdf::meshVolume(m) << " m^3"
      << (rt.spec.carve ? "; CARVED (removed from the solids before it)" : "");
    return water3d_sdf::writeObj(path, m, c.str());
}

// ---- geometry ------------------------------------------------------------------

// Combined SDF at a point in tank metres (exact shapes; meshes from their grid).
double MACWater3D::sdfCombined(const water3d_sdf::V3& p) const {
    double phi = 1e9;
    bool any = false;
    for (const auto& rtp : solidsRt) {
        const SolidRuntime& rt = *rtp;
        if (!rt.spec.enabled || rt.report.status == SolidStatus::MeshError || rt.report.status == SolidStatus::Disabled) continue;
        const double d = rt.geom.distance(p);
        if (rt.spec.carve) { if (any) phi = std::max(phi, -d); }
        else { phi = any ? std::min(phi, d) : d; any = true; }
    }
    return phi;
}

// Resolve one spec into simulated geometry (thickening, mesh SDF).
void MACWater3D::resolveSolidGeometry(SolidRuntime& rt) {
    namespace sd = water3d_sdf;
    const SolidSpec& s = rt.spec;
    SolidReport rep;
    rep.shape = s.shape;
    sd::SolidGeom g;
    g.shape = (sd::Shape)(int)s.shape;
    g.carve = s.carve;
    g.frame = sd::makeFrame(water3dSdfV(s.center), water3dSdfV(s.axis), water3dSdfV(s.widthAxis));
    const double minWall = water3d_solid::kSolidMinWallCells * (double)dx;
    bool thickened = false;
    auto grow = [&](double value, double minimum) {
        if (s.thicken && value < minimum) { thickened = true; return minimum; }
        return value;
    };
    g.hx = std::max(0.0, (double)s.halfExtents.x);
    g.hy = std::max(0.0, (double)s.halfExtents.y);
    g.hz = std::max(0.0, (double)s.halfExtents.z);
    g.radius = std::max(0.0, (double)s.radius);
    g.length = std::max(0.0, (double)s.length);
    g.wall = std::max(0.0, (double)s.wall);
    g.base = std::max(0.0, (double)s.base);
    switch (g.shape) {
        case sd::Shape::Box:
            g.hx = grow(2.0 * g.hx, minWall) * 0.5;
            g.hy = grow(2.0 * g.hy, minWall) * 0.5;
            g.hz = grow(2.0 * g.hz, minWall) * 0.5;
            break;
        case sd::Shape::Sphere:
        case sd::Shape::Cylinder:
            g.radius = grow(2.0 * g.radius, minWall) * 0.5;
            if (g.shape == sd::Shape::Cylinder) g.length = grow(g.length, minWall);
            break;
        case sd::Shape::Pipe:
            g.wall = grow(g.wall, minWall);
            break;
        case sd::Shape::Glass: {
            g.wall = grow(g.wall, minWall);
            const double base = grow(g.base, minWall);
            // the inner floor stays where it was: the outer bottom moves down
            if (base > g.base) {
                const double shift = base - g.base;
                g.frame.o = g.frame.o - g.frame.ey * shift;
                g.length += shift;
                g.base = base;
            }
            break;
        }
        default: break;
    }
    rep.simWall = g.wall;
    rep.simBase = g.base;
    rep.status = thickened ? SolidStatus::Thickened : SolidStatus::Ok;
    if (!s.enabled) rep.status = SolidStatus::Disabled;
    if (g.shape == sd::Shape::Mesh && s.enabled) {
        g.meshScale = (s.meshScale > 0.0f) ? (double)s.meshScale : 1.0;
        // the mesh SDF grid: at most dx / 2 in mesh units
        const double h = 0.5 * (double)dx / g.meshScale;
        struct stat st {};
        const bool exists = (::stat(s.meshPath.c_str(), &st) == 0);
        std::ostringstream key;
        key << s.meshPath << '|' << (exists ? (long long)st.st_size : -1) << '|' << (exists ? (long long)st.st_mtime : -1) << '|' << h;
        if (key.str() != rt.meshKey || !rt.mesh || !rt.meshSdf) {
            rt.meshKey = key.str();
            auto mesh = std::make_shared<sd::TriMesh>();
            std::string err;
            if (!sd::loadObj(s.meshPath, *mesh, err)) {
                rt.mesh.reset();
                rt.meshSdf.reset();
                rep.status = SolidStatus::MeshError;
                rep.message = err;
            } else {
                rt.mesh = mesh;
                rt.meshSdf = std::make_shared<sd::MeshSdf>(sd::meshToSdf(*mesh, h));
            }
        }
        if (rt.mesh && rt.meshSdf) {
            g.meshTris = rt.mesh.get();
            g.mesh = rt.meshSdf.get();
            rep.meshTriangles = rt.mesh->triangles();
            rep.meshOddRows = rt.meshSdf->crossingsOdd;
            if (rep.meshOddRows > 0 && rep.status == SolidStatus::Ok) {
                rep.status = SolidStatus::OpenMesh;
                rep.message = "rows with an odd number of crossings: the mesh is not closed, the sign may be wrong there";
            }
        } else if (rep.status != SolidStatus::MeshError) {
            rep.status = SolidStatus::MeshError;
        }
    }
    rep.volume = (rep.status == SolidStatus::MeshError) ? 0.0 : g.volume();
    rep.message = rep.message.empty() && thickened ? "a wall thinner than 2 cells was thickened outwards" : rep.message;
    rt.geom = g;
    rt.report = rep;
}

void MACWater3D::rebuildSdfSolids() {
    namespace sd = water3d_sdf;
    using clock = std::chrono::high_resolution_clock;
    const auto t0 = clock::now();
    sdfSolidsDirty = false;
    const int cellCount = nx * ny * nz;
    if (cellCount <= 0) return;

    bool anyActive = false;
    for (auto& rtp : solidsRt) {
        resolveSolidGeometry(*rtp);
        const SolidReport& r = rtp->report;
        if (rtp->spec.enabled && r.status != SolidStatus::MeshError && r.status != SolidStatus::Disabled && !rtp->spec.carve) anyActive = true;
    }

    std::vector<uint8_t> newMask((std::size_t)cellCount, (uint8_t)0);
    const bool wasPresent = sdfSolidsPresent;
    sdfSolidsPresent = anyActive;
    const sd::V3 origin = water3dSdfV(tankOrigin());
    auto phiGrid = [&](double gx, double gy, double gz) { return sdfCombined(sd::v3(gx, gy, gz) - origin); };

    const std::size_t uCount = (std::size_t)(nx + 1) * ny * nz, vCount = (std::size_t)nx * (ny + 1) * nz, wCount = (std::size_t)nx * ny * (nz + 1);
    if (!anyActive) {
        solidPhiNode.clear();
        cellOpenFrac.clear();
        if (wasPresent) {
            uFaceOpen.assign(uCount, 1.0f);
            vFaceOpen.assign(vCount, 1.0f);
            wFaceOpen.assign(wCount, 1.0f);
        }
    } else {
        const int sx = nx + 1, sy = ny + 1, sz = nz + 1;
        solidPhiNode.assign((std::size_t)sx * sy * sz, 0.0f);
        cellOpenFrac.assign((std::size_t)cellCount, 1.0f);
        uFaceOpen.assign(uCount, 1.0f);
        vFaceOpen.assign(vCount, 1.0f);
        wFaceOpen.assign(wCount, 1.0f);
        const double h = dx;
        auto& pool = sharedChunkWorkerPool();
        // nodes
        pool.parallelFor(sz, 1, [&](int b, int e) {
            for (int k = b; k < e; ++k)
                for (int j = 0; j < sy; ++j)
                    for (int i = 0; i < sx; ++i)
                        solidPhiNode[(std::size_t)i + (std::size_t)sx * ((std::size_t)j + (std::size_t)sy * k)] = (float)phiGrid(i * h, j * h, k * h);
        });
        auto nodePhi = [&](int i, int j, int k) { return (double)solidPhiNode[(std::size_t)i + (std::size_t)sx * ((std::size_t)j + (std::size_t)sy * k)]; };
        // A face / cell is decided by its centre when the surface is further
        // away than its half diagonal (the SDF is 1-Lipschitz); the solids'
        // own SDFs are exact or lower bounds inside, so "far inside" is safe
        // to declare closed only via the sub-samples: use the node values.
        const int fs = water3d_solid::kFaceSub;
        const bool surfaceClosed = params.solidSurfaceFacesClosed;   // 2026-12-01 (off: as before)
        const double surfaceTol = 1.0e-5 * h;
        auto faceFraction = [&](int axis, int i, int j, int k) -> float {
            // corners of the face in grid metres: the face at i (axis 0) spans j..j+1, k..k+1
            int c[4][3];
            if (axis == 0) { int q[4][3] = {{i, j, k}, {i, j + 1, k}, {i, j + 1, k + 1}, {i, j, k + 1}}; std::copy(&q[0][0], &q[0][0] + 12, &c[0][0]); }
            else if (axis == 1) { int q[4][3] = {{i, j, k}, {i + 1, j, k}, {i + 1, j, k + 1}, {i, j, k + 1}}; std::copy(&q[0][0], &q[0][0] + 12, &c[0][0]); }
            else { int q[4][3] = {{i, j, k}, {i + 1, j, k}, {i + 1, j + 1, k}, {i, j + 1, k}}; std::copy(&q[0][0], &q[0][0] + 12, &c[0][0]); }
            double mn = 1e30, mx = -1e30;
            for (int q = 0; q < 4; ++q) { const double p = nodePhi(c[q][0], c[q][1], c[q][2]); mn = std::min(mn, p); mx = std::max(mx, p); }
            const double half = 0.7072 * h;   // half the face diagonal
            const double ctr = phiGrid(0.25 * h * (c[0][0] + c[1][0] + c[2][0] + c[3][0]),
                                       0.25 * h * (c[0][1] + c[1][1] + c[2][1] + c[3][1]),
                                       0.25 * h * (c[0][2] + c[1][2] + c[2][2] + c[3][2]));
            if (ctr > half) return 1.0f;
            if (mx < 0.0 && ctr < -half) return 0.0f;
            (void)mn;
            // sub-squares with the exact SDF at their corners
            const double ax[3] = {(double)c[0][0], (double)c[0][1], (double)c[0][2]};
            const int da = (axis == 0) ? 1 : 0, db = (axis == 2) ? 1 : 2;   // in-plane axes
            std::vector<double> g((std::size_t)(fs + 1) * (fs + 1));
            for (int b = 0; b <= fs; ++b)
                for (int a = 0; a <= fs; ++a) {
                    double p[3] = {ax[0], ax[1], ax[2]};
                    p[da] += (double)a / fs;
                    p[db] += (double)b / fs;
                    double gv = phiGrid(p[0] * h, p[1] * h, p[2] * h);
                    // Params::solidSurfaceFacesClosed (2026-12-01): a sample on the solid's surface (within surfaceTol, the
                    // rounding of the solid's float placement) counts as inside, so a face lying in a solid's surface
                    // plane is closed instead of taking an open fraction from the signs of rounding errors
                    if (surfaceClosed && std::fabs(gv) <= surfaceTol) gv = -surfaceTol;
                    g[(std::size_t)a + (std::size_t)(fs + 1) * b] = gv;
                }
            double open = 0.0;
            for (int b = 0; b < fs; ++b)
                for (int a = 0; a < fs; ++a) {
                    auto G = [&](int aa, int bb) { return g[(std::size_t)aa + (std::size_t)(fs + 1) * bb]; };
                    open += sd::squareFractionOpen(G(a, b), G(a + 1, b), G(a + 1, b + 1), G(a, b + 1));
                }
            return (float)(open / (fs * fs));
        };
        pool.parallelFor(nz, 1, [&](int b, int e) {
            for (int k = b; k < e; ++k)
                for (int j = 0; j < ny; ++j)
                    for (int i = 0; i <= nx; ++i) uFaceOpen[(std::size_t)idxU(i, j, k)] = faceFraction(0, i, j, k);
        });
        pool.parallelFor(nz, 1, [&](int b, int e) {
            for (int k = b; k < e; ++k)
                for (int j = 0; j <= ny; ++j)
                    for (int i = 0; i < nx; ++i) vFaceOpen[(std::size_t)idxV(i, j, k)] = faceFraction(1, i, j, k);
        });
        pool.parallelFor(nz + 1, 1, [&](int b, int e) {
            for (int k = b; k < e; ++k)
                for (int j = 0; j < ny; ++j)
                    for (int i = 0; i < nx; ++i) wFaceOpen[(std::size_t)idxW(i, j, k)] = faceFraction(2, i, j, k);
        });
        // cells
        const int cs = water3d_solid::kCellSub;
        pool.parallelFor(nz, 1, [&](int b, int e) {
            for (int k = b; k < e; ++k)
                for (int j = 0; j < ny; ++j)
                    for (int i = 0; i < nx; ++i) {
                        const double ctr = phiGrid((i + 0.5) * h, (j + 0.5) * h, (k + 0.5) * h);
                        float frac;
                        if (ctr > 0.8661 * h) frac = 1.0f;
                        else if (ctr < -0.8661 * h) frac = 0.0f;
                        else {
                            const double hs = h / cs;
                            double sum = 0.0;
                            for (int c3 = 0; c3 < cs; ++c3)
                                for (int b3 = 0; b3 < cs; ++b3)
                                    for (int a3 = 0; a3 < cs; ++a3) {
                                        const double p = phiGrid(i * h + (a3 + 0.5) * hs, j * h + (b3 + 0.5) * hs, k * h + (c3 + 0.5) * hs);
                                        sum += std::min(1.0, std::max(0.0, 0.5 + p / hs));
                                    }
                            frac = (float)(sum / (cs * cs * cs));
                        }
                        cellOpenFrac[(std::size_t)idxCell(i, j, k)] = frac;
                    }
        });
        if (solidTest.unitFractions) {
            // test switch: a cut face weighs 1 (closed faces stay closed)
            for (float& f : uFaceOpen) if (f > water3d_internal::kFaceClosedThreshold) f = 1.0f;
            for (float& f : vFaceOpen) if (f > water3d_internal::kFaceClosedThreshold) f = 1.0f;
            for (float& f : wFaceOpen) if (f > water3d_internal::kFaceClosedThreshold) f = 1.0f;
        }
        if (solidTest.wholeCells) std::fill(cellOpenFrac.begin(), cellOpenFrac.end(), 1.0f);
        // Params::solidSliverCellsClosed (2026-12-02): a cut cell under one particle's share of open volume is closed, all six faces
        // (the next loop then covers it); also the cells of exactly zero volume that rounding left with an open face
        if (params.solidSliverCellsClosed) {
            const float below = 1.0f / (float)std::max(1, params.particlesPerCell);
            for (int k = 0; k < nz; ++k)
                for (int j = 0; j < ny; ++j)
                    for (int i = 0; i < nx; ++i) {
                        float& f = cellOpenFrac[(std::size_t)idxCell(i, j, k)];
                        if (!(f < below)) continue;
                        f = 0.0f;
                        uFaceOpen[(std::size_t)idxU(i, j, k)] = 0.0f; uFaceOpen[(std::size_t)idxU(i + 1, j, k)] = 0.0f;
                        vFaceOpen[(std::size_t)idxV(i, j, k)] = 0.0f; vFaceOpen[(std::size_t)idxV(i, j + 1, k)] = 0.0f;
                        wFaceOpen[(std::size_t)idxW(i, j, k)] = 0.0f; wFaceOpen[(std::size_t)idxW(i, j, k + 1)] = 0.0f;
                    }
        }
        // fully covered cells: every face closed
        for (int k = 0; k < nz; ++k)
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i) {
                    const bool closed =
                        water3d_internal::faceOpenCoeff(uFaceOpen[(std::size_t)idxU(i, j, k)]) <= 0.0f &&
                        water3d_internal::faceOpenCoeff(uFaceOpen[(std::size_t)idxU(i + 1, j, k)]) <= 0.0f &&
                        water3d_internal::faceOpenCoeff(vFaceOpen[(std::size_t)idxV(i, j, k)]) <= 0.0f &&
                        water3d_internal::faceOpenCoeff(vFaceOpen[(std::size_t)idxV(i, j + 1, k)]) <= 0.0f &&
                        water3d_internal::faceOpenCoeff(wFaceOpen[(std::size_t)idxW(i, j, k)]) <= 0.0f &&
                        water3d_internal::faceOpenCoeff(wFaceOpen[(std::size_t)idxW(i, j, k + 1)]) <= 0.0f;
                    if (closed) newMask[(std::size_t)idxCell(i, j, k)] = 1;
                }
    }
    refreshPartialFaceFlag();
    if (anyActive) partialFacesPresent = true;

    // per-solid grid numbers (inside the tank's interior cells)
    {
        const int bt = effectiveBorderThickness();
        for (auto& rtp : solidsRt) {
            SolidReport& r = rtp->report;
            r.cellsCovered = 0;
            r.cellsCut = 0;
            r.volumeOnGrid = 0.0;
            if (!anyActive || !rtp->spec.enabled || r.status == SolidStatus::MeshError || r.status == SolidStatus::Disabled) continue;
            const double h = dx;
            const double cellVol = h * h * h;
            const int cs = 4;
            for (int k = bt; k < nz - bt; ++k)
                for (int j = bt; j < (params.openTop ? ny : ny - bt); ++j)
                    for (int i = bt; i < nx - bt; ++i) {
                        const sd::V3 c = sd::v3((i + 0.5) * h, (j + 0.5) * h, (k + 0.5) * h) - origin;
                        const double ctr = rtp->geom.distance(c);
                        double inside;
                        if (ctr > 0.8661 * h) continue;
                        if (ctr < -0.8661 * h) inside = 1.0;
                        else {
                            const double hs = h / cs;
                            double sum = 0.0;
                            for (int c3 = 0; c3 < cs; ++c3)
                                for (int b3 = 0; b3 < cs; ++b3)
                                    for (int a3 = 0; a3 < cs; ++a3) {
                                        const double p = rtp->geom.distance(sd::v3(i * h + (a3 + 0.5) * hs, j * h + (b3 + 0.5) * hs, k * h + (c3 + 0.5) * hs) - origin);
                                        sum += std::min(1.0, std::max(0.0, 0.5 - p / hs));
                                    }
                            inside = sum / (cs * cs * cs);
                        }
                        r.volumeOnGrid += inside * cellVol;
                        if (inside >= 0.999999) ++r.cellsCovered; else if (inside > 0.0) ++r.cellsCut;
                    }
            if (r.cellsCovered == 0 && r.cellsCut == 0 && r.status == SolidStatus::Ok) {
                r.status = SolidStatus::Outside;
                r.message = "the solid lies outside the tank's interior";
            }
        }
    }
    // the mask change moves the liquid (as the nozzle bodies do), then the
    // particles in cut cells leave the solid part
    rebuildBorderSolids();
    const std::vector<uint8_t> before = solid;
    solidSdf.swap(newMask);
    ++solidChange.changes;
    MACWater3DBackend* backend = activeBackend();
    if (isCudaEnabled()) syncHostParticles();
    rebuildBorderSolids();
    bool edited = relocateForSolidChange(before, std::vector<int>());
    if (sdfSolidsPresent) edited = pushParticlesOutOfSolids() > 0 || edited;
    if (sdfSolidsPresent && params.twoPhase && !particles.empty()) {
        // air in cut cells that are liquid by extrapolation goes (as after an injection)
        const std::size_t before2 = particles.size();
        removeAirInLiquidCells();
        edited = edited || particles.size() != before2;
    }
    rebuildFrictionLinks();   // plan step 11 (before the backend uploads the face data)
    ++sdfVersion;
    diffusionStencilDirty = true;
    topologyDirty = true;
    emitterGeometryDirty = true;
    if (backend != nullptr) {
        backend->solidsChanged(*this);
        backend->faceOpenFractionsChanged(*this);
        if (edited) backend->particlesEdited(*this);
    } else {
        solidsChangedCpu();
    }
    sdfBuildMs = std::chrono::duration<float, std::milli>(clock::now() - t0).count();
}

// ---- per step ------------------------------------------------------------------

// Trilinear SDF (grid metres) and its gradient (not normalised).
float MACWater3D::solidPhiAt(float x, float y, float z, float* gx, float* gy, float* gz) const {
    const int sx = nx + 1, sy = ny + 1, sz = nz + 1;
    const float fx = water3d_internal::clampf(x / dx, 0.0f, (float)nx);
    const float fy = water3d_internal::clampf(y / dx, 0.0f, (float)ny);
    const float fz = water3d_internal::clampf(z / dx, 0.0f, (float)nz);
    const int i = std::min((int)fx, nx - 1), j = std::min((int)fy, ny - 1), k = std::min((int)fz, nz - 1);
    const float tx = fx - i, ty = fy - j, tz = fz - k;
    auto P = [&](int a, int b, int c) { return solidPhiNode[(std::size_t)(i + a) + (std::size_t)sx * ((std::size_t)(j + b) + (std::size_t)sy * (k + c))]; };
    (void)sz;
    const float p000 = P(0, 0, 0), p100 = P(1, 0, 0), p010 = P(0, 1, 0), p110 = P(1, 1, 0);
    const float p001 = P(0, 0, 1), p101 = P(1, 0, 1), p011 = P(0, 1, 1), p111 = P(1, 1, 1);
    const float c00 = p000 + (p100 - p000) * tx, c10 = p010 + (p110 - p010) * tx;
    const float c01 = p001 + (p101 - p001) * tx, c11 = p011 + (p111 - p011) * tx;
    const float c0 = c00 + (c10 - c00) * ty, c1 = c01 + (c11 - c01) * ty;
    if (gx != nullptr) {
        const float inv = 1.0f / dx;
        const float dx00 = p100 - p000, dx10 = p110 - p010, dx01 = p101 - p001, dx11 = p111 - p011;
        *gx = ((dx00 + (dx10 - dx00) * ty) * (1.0f - tz) + (dx01 + (dx11 - dx01) * ty) * tz) * inv;
        *gy = ((c10 - c00) * (1.0f - tz) + (c11 - c01) * tz) * inv;
        *gz = (c1 - c0) * inv;
    }
    return c0 + (c1 - c0) * tz;
}

// One particle out of the solid, free slip (the velocity component into the
// wall is removed); returns whether it moved.  `start`: its position before
// this step's advection (x, y, z), or null.  With it, a particle whose path
// entered the solid goes back out on the side it came from: the path is
// searched (every half cell, then by bisection) for its first point in the
// solid, and the particle moves along that surface's normal to as far outside
// as it went in (at least the gap, at most half a cell), keeping its motion
// along the surface; a particle that crossed a thin part of a solid within
// the step is caught the same way.  Without it (solids rebuilt, a particle
// that started inside) it moves along the gradient to the nearest surface,
// which for a particle past the middle of a wall is the far side: that let
// particles through the 2-cell wall of a glass being filled (one went 1.3
// cells deep in a step; the step rule allows 0.9 cells at the last step's top
// speed; 2026-11-19).
bool MACWater3D::pushParticleOutOfSolid(Particle& p, const float* start) const {
    const float gap = water3d_solid::kSolidParticleGap * dx;
    float gx, gy, gz;
    float phi = solidPhiAt(p.x, p.y, p.z, &gx, &gy, &gz);
    bool moved = false;
    if (start != nullptr) {
        const float x0 = start[0], y0 = start[1], z0 = start[2];
        const float sx = p.x - x0, sy = p.y - y0, sz = p.z - z0;
        const float len = std::sqrt(sx * sx + sy * sy + sz * sz);
        if (len > 0.0f && solidPhiAt(x0, y0, z0, nullptr, nullptr, nullptr) > 0.0f) {
            const int n = std::min(64, std::max(1, (int)std::ceil(len / (0.5f * dx))));
            float sOut = -1.0f, sIn = -1.0f;
            for (int q = 1; q <= n; ++q) {
                const float s = (float)q / (float)n;
                const float f = (q == n) ? phi : solidPhiAt(x0 + s * sx, y0 + s * sy, z0 + s * sz, nullptr, nullptr, nullptr);
                if (f < 0.0f) { sIn = s; sOut = (float)(q - 1) / (float)n; break; }
            }
            if (sIn > 0.0f) {
                for (int it = 0; it < 12; ++it) {
                    const float mid = 0.5f * (sOut + sIn);
                    if (solidPhiAt(x0 + mid * sx, y0 + mid * sy, z0 + mid * sz, nullptr, nullptr, nullptr) < 0.0f) sIn = mid;
                    else sOut = mid;
                }
                const float ex = x0 + sOut * sx, ey = y0 + sOut * sy, ez = z0 + sOut * sz;   // entry, just outside
                float nxv, nyv, nzv;
                solidPhiAt(ex, ey, ez, &nxv, &nyv, &nzv);
                const float gn = std::sqrt(nxv * nxv + nyv * nyv + nzv * nzv);
                if (gn > 1e-6f) {
                    nxv /= gn; nyv /= gn; nzv /= gn;
                    const float depth = (ex - p.x) * nxv + (ey - p.y) * nyv + (ez - p.z) * nzv;   // past the entry plane
                    if (depth > 0.0f) {
                        const float target = std::min(0.5f * dx, std::max(gap, depth));
                        float cx = p.x + nxv * (depth + target), cy = p.y + nyv * (depth + target), cz = p.z + nzv * (depth + target);
                        // The motion along the surface is kept only if the point is reached
                        // from the entry without going deep into the solid and lies nearer
                        // the entry side (a step of several cells along a curved wall leaves
                        // its tangent plane): else the particle stays at the entry.
                        bool keep = true;
                        const float lx = cx - ex, ly = cy - ey, lz = cz - ez;
                        const int m = std::min(64, std::max(1, (int)std::ceil(std::sqrt(lx * lx + ly * ly + lz * lz) / (0.5f * dx))));
                        for (int q = 1; q <= m && keep; ++q) {
                            const float s = (float)q / (float)m;
                            if (solidPhiAt(ex + s * lx, ey + s * ly, ez + s * lz, nullptr, nullptr, nullptr) < -0.5f * dx) keep = false;
                        }
                        if (keep) {
                            float hx, hy, hz;
                            if (solidPhiAt(cx, cy, cz, &hx, &hy, &hz) < gap && hx * nxv + hy * nyv + hz * nzv <= 0.0f) keep = false;
                        }
                        if (!keep) { cx = ex + nxv * target; cy = ey + nyv * target; cz = ez + nzv * target; }
                        p.x = cx; p.y = cy; p.z = cz;
                        const float vn = p.u * nxv + p.v * nyv + p.w * nzv;
                        if (vn < 0.0f) { p.u -= vn * nxv; p.v -= vn * nyv; p.w -= vn * nzv; }
                        phi = solidPhiAt(p.x, p.y, p.z, &gx, &gy, &gz);
                        moved = true;
                    }
                }
            }
        }
    }
    if (phi >= gap) return moved;
    // along the gradient (a curved wall or a corner after the step above):
    // reflected, as far outside as it was inside (at least the gap, at most
    // half a cell), so pushed particles do not pile up in a sheet
    const float target = std::min(0.5f * dx, std::max(gap, -phi));
    for (int it = 0; it < 3 && phi < gap; ++it) {
        const float gn = std::sqrt(gx * gx + gy * gy + gz * gz);
        if (gn < 1e-6f) break;
        const float nxv = gx / gn, nyv = gy / gn, nzv = gz / gn;
        const float step = (target - phi) / std::max(0.2f, gn);   // phi changes by gn per metre
        p.x += nxv * step; p.y += nyv * step; p.z += nzv * step;
        const float vn = p.u * nxv + p.v * nyv + p.w * nzv;
        if (vn < 0.0f) { p.u -= vn * nxv; p.v -= vn * nyv; p.w -= vn * nzv; }
        phi = solidPhiAt(p.x, p.y, p.z, &gx, &gy, &gz);
    }
    return true;
}

// Every particle out of the solid along the gradient (no path: after the
// solids changed).  The step pushes inside advectParticles, with the path.
// Returns how many moved.
int MACWater3D::pushParticlesOutOfSolids() {
    if (!sdfSolidsPresent || solidPhiNode.empty() || particles.empty() || solidTest.noPush) return 0;
    std::atomic<int> moved{0};
    auto range = [&](int b, int e) {
        int local = 0;
        for (int q = b; q < e; ++q)
            if (pushParticleOutOfSolid(particles[(std::size_t)q], nullptr)) ++local;
        moved.fetch_add(local, std::memory_order_relaxed);
    };
    if (sharedChunkWorkerPool().maxWorkers() > 1 && particles.size() >= 4096u) sharedChunkWorkerPool().parallelFor((int)particles.size(), 1024, range);
    else range(0, (int)particles.size());
    solidPushedLastStep = moved.load();
    return solidPushedLastStep;
}

// Closed faces (fraction under the threshold; never held at zero, also when
// they border a fully covered cell: holding them made a sticky wall for the
// particles beside it, a film on a 30 degree incline ran 6 % slow): the
// extrapolated value minus its component along the SDF normal, from copies of
// the three fields; zero deeper than 3 cells.
void MACWater3D::constrainSolidFaces(std::vector<float>& fu, std::vector<float>& fv, std::vector<float>& fw) {
    if (!sdfSolidsPresent || solidPhiNode.empty()) return;
    if (solidTest.noConstraint) {
        // test switch: closed faces held at zero (a sticky wall)
        for (std::size_t i = 0; i < fu.size(); ++i) if (water3d_internal::faceOpenCoeff(uFaceOpen[i]) <= 0.0f) fu[i] = 0.0f;
        for (std::size_t i = 0; i < fv.size(); ++i) if (water3d_internal::faceOpenCoeff(vFaceOpen[i]) <= 0.0f) fv[i] = 0.0f;
        for (std::size_t i = 0; i < fw.size(); ++i) if (water3d_internal::faceOpenCoeff(wFaceOpen[i]) <= 0.0f) fw[i] = 0.0f;
        return;
    }
    sdfScratchU = fu; sdfScratchV = fv; sdfScratchW = fw;
    // wall friction (plan step 11): the faces in a friction solid take the velocity mirrored through its surface
    const bool mirror = frictionOn() && !solidTest.frictionFreeMirror;
    const bool mirrorOpen = mirror && !solidTest.frictionMirrorClosedOnly;
    if (mirrorOpen) { frictionProjU = fu; frictionProjV = fv; frictionProjW = fw; }
    if (mirror) mirrorFrictionGhosts(sdfScratchU, sdfScratchV, sdfScratchW);
    const float band = 3.0f * dx;
    auto component = [&](int axis, std::vector<float>& f, const std::vector<float>& open) {
        const int sx = (axis == 0) ? nx + 1 : nx, sy = (axis == 1) ? ny + 1 : ny, sz = (axis == 2) ? nz + 1 : nz;
        for (int k = 0; k < sz; ++k)
            for (int j = 0; j < sy; ++j)
                for (int i = 0; i < sx; ++i) {
                    const int id = i + sx * (j + sy * k);
                    if (water3d_internal::faceOpenCoeff(open[(std::size_t)id]) > 0.0f) continue;
                    // Params::solidBoxFacesHeld: a closed face on a box wall's plane is that wall's face, held at zero and
                    // not constrained (as the card's kernel, which skips held faces; patch review F4, 2026-12-04)
                    if (boxPlaneFaceHeld(axis, i, j, k)) { f[(std::size_t)id] = 0.0f; continue; }
                    const float x = (i + (axis == 0 ? 0.0f : 0.5f)) * dx;
                    const float y = (j + (axis == 1 ? 0.0f : 0.5f)) * dx;
                    const float z = (k + (axis == 2 ? 0.0f : 0.5f)) * dx;
                    float gx, gy, gz;
                    const float phi = solidPhiAt(x, y, z, &gx, &gy, &gz);
                    if (phi < -band) { f[(std::size_t)id] = 0.0f; continue; }
                    const float gn = std::sqrt(gx * gx + gy * gy + gz * gz);
                    if (gn < 1e-6f) continue;
                    const float n[3] = {gx / gn, gy / gn, gz / gn};
                    const float vel[3] = {
                        axis == 0 ? sdfScratchU[(std::size_t)id] : sampleU(sdfScratchU, x, y, z),
                        axis == 1 ? sdfScratchV[(std::size_t)id] : sampleV(sdfScratchV, x, y, z),
                        axis == 2 ? sdfScratchW[(std::size_t)id] : sampleW(sdfScratchW, x, y, z)};
                    const float vn = vel[0] * n[0] + vel[1] * n[1] + vel[2] * n[2];
                    f[(std::size_t)id] = vel[axis] - vn * n[axis];
                }
    };
    component(0, fu, uFaceOpen);
    component(1, fv, vFaceOpen);
    component(2, fw, wFaceOpen);
    if (mirrorOpen) {
        // open faces whose centre lies in a friction solid: the mirrored tangential part, the projection's normal part
        for (int a = 0; a < 3; ++a) {
            std::vector<float>& f = (a == 0) ? fu : (a == 1 ? fv : fw);
            const std::vector<float>& open = (a == 0) ? uFaceOpen : (a == 1 ? vFaceOpen : wFaceOpen);
            const int sx = (a == 0) ? nx + 1 : nx, sy = (a == 1) ? ny + 1 : ny;
            for (const int id : friction[a].ghost) {
                if (water3d_internal::faceOpenCoeff(open[(std::size_t)id]) <= 0.0f) continue;
                const int i = id % sx, j = (id / sx) % sy, k = id / (sx * sy);
                const float x = (i + (a == 0 ? 0.0f : 0.5f)) * dx, y = (j + (a == 1 ? 0.0f : 0.5f)) * dx, z = (k + (a == 2 ? 0.0f : 0.5f)) * dx;
                float gx, gy, gz;
                (void)solidPhiAt(x, y, z, &gx, &gy, &gz);
                const float gn = std::sqrt(gx * gx + gy * gy + gz * gz);
                if (gn < 1e-6f) continue;
                const float n[3] = {gx / gn, gy / gn, gz / gn};
                const float vm[3] = {a == 0 ? sdfScratchU[(std::size_t)id] : sampleU(sdfScratchU, x, y, z),
                                     a == 1 ? sdfScratchV[(std::size_t)id] : sampleV(sdfScratchV, x, y, z),
                                     a == 2 ? sdfScratchW[(std::size_t)id] : sampleW(sdfScratchW, x, y, z)};
                const float vp[3] = {a == 0 ? frictionProjU[(std::size_t)id] : sampleU(frictionProjU, x, y, z),
                                     a == 1 ? frictionProjV[(std::size_t)id] : sampleV(frictionProjV, x, y, z),
                                     a == 2 ? frictionProjW[(std::size_t)id] : sampleW(frictionProjW, x, y, z)};
                const float vmn = vm[0] * n[0] + vm[1] * n[1] + vm[2] * n[2], vpn = vp[0] * n[0] + vp[1] * n[1] + vp[2] * n[2];
                f[(std::size_t)id] = vm[a] - vmn * n[a] + vpn * n[a];
            }
        }
    }
}

// ---- wall friction (plan step 11) ---------------------------------------------

// The exact SDF of the solids that hold the water (SolidSpec::wallFriction), carves applied as in sdfCombined.
double MACWater3D::sdfFrictionCombined(const water3d_sdf::V3& p) const {
    double phi = 1e9;
    bool any = false;
    for (const auto& rtp : solidsRt) {
        const SolidRuntime& rt = *rtp;
        if (!rt.spec.enabled || rt.report.status == SolidStatus::MeshError || rt.report.status == SolidStatus::Disabled) continue;
        if (rt.spec.carve) { if (any) phi = std::max(phi, -rt.geom.distance(p)); continue; }
        if (!(rt.spec.wallFriction || solidTest.frictionAllSolids)) continue;
        const double d = rt.geom.distance(p);
        phi = any ? std::min(phi, d) : d;
        any = true;
    }
    return any ? phi : 1e9;
}

// Per face lattice: the exact SDF of the friction solids at every face centre within 3.5 cells of a solid (the
// node SDF of all solids tells which: the friction solids' SDF is never below it), then the weights.
void MACWater3D::rebuildFrictionLinks() {
    namespace sd = water3d_sdf;
    frictionPresent = false;
    for (int a = 0; a < 3; ++a) friction[a] = FrictionLattice{};
    if (sdfSolidsPresent && !solidPhiNode.empty()) {
        for (const auto& rtp : solidsRt) {
            const SolidRuntime& rt = *rtp;
            if (rt.spec.enabled && !rt.spec.carve && (rt.spec.wallFriction || solidTest.frictionAllSolids) &&
                rt.report.status != SolidStatus::MeshError && rt.report.status != SolidStatus::Disabled) frictionPresent = true;
        }
    }
    if (!frictionPresent) { rebuildFrictionWeights(); return; }
    const sd::V3 origin = water3dSdfV(tankOrigin());
    const double h = dx;
    auto& pool = sharedChunkWorkerPool();
    for (int a = 0; a < 3; ++a) {
        const int sx = (a == 0) ? nx + 1 : nx, sy = (a == 1) ? ny + 1 : ny, sz = (a == 2) ? nz + 1 : nz;
        FrictionLattice& L = friction[a];
        L.phi.assign((std::size_t)sx * sy * sz, 1.0e9f);
        pool.parallelFor(sz, 1, [&](int b, int e) {
            for (int k = b; k < e; ++k)
                for (int j = 0; j < sy; ++j)
                    for (int i = 0; i < sx; ++i) {
                        const double x = (i + (a == 0 ? 0.0 : 0.5)) * h, y = (j + (a == 1 ? 0.0 : 0.5)) * h, z = (k + (a == 2 ? 0.0 : 0.5)) * h;
                        if (solidPhiAt((float)x, (float)y, (float)z, nullptr, nullptr, nullptr) > 3.5f * dx) continue;
                        L.phi[(std::size_t)i + (std::size_t)sx * ((std::size_t)j + (std::size_t)sy * k)] = (float)sdfFrictionCombined(sd::v3(x, y, z) - origin);
                    }
        });
    }
    rebuildFrictionWeights();
}

void MACWater3D::refreshFrictionWeights() {
    if (frictionPresent && (frictionThetaMinBuilt != params.frictionThetaMin || frictionStaircaseBuilt != solidTest.frictionStaircase ||
                            frictionMirrorClosedOnlyBuilt != solidTest.frictionMirrorClosedOnly))
        rebuildFrictionWeights();
}

// From the faces' SDF: per face its links (a neighbour of the same lattice across the surface: theta = phi_face /
// (phi_face - phi_neighbour), at least Params::frictionThetaMin, weight 1 / theta, wall term u_wall / theta at the
// crossing), the faces in the solid, and the ghost layers for mirrorFrictionGhosts.
void MACWater3D::rebuildFrictionWeights() {
    frictionThetaMinBuilt = params.frictionThetaMin;
    frictionStaircaseBuilt = solidTest.frictionStaircase;
    frictionMirrorClosedOnlyBuilt = solidTest.frictionMirrorClosedOnly;
    ++frictionVersion;
    if (!frictionPresent) return;
    const float thetaMin = std::clamp(params.frictionThetaMin, 1.0e-4f, 1.0f);
    const int off[6][3] = {{-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}};
    for (int a = 0; a < 3; ++a) {
        const int sx = (a == 0) ? nx + 1 : nx, sy = (a == 1) ? ny + 1 : ny, sz = (a == 2) ? nz + 1 : nz;
        const std::size_t n = (std::size_t)sx * sy * sz;
        FrictionLattice& L = friction[a];
        const std::vector<float>& open = (a == 0) ? uFaceOpen : (a == 1 ? vFaceOpen : wFaceOpen);
        L.mask.assign(n, (uint8_t)0);
        L.diag.assign(n, 0.0f);
        L.rhs.assign(n, 0.0f);
        L.links = L.inside = 0;
        auto at = [&](int i, int j, int k) { return (std::size_t)i + (std::size_t)sx * ((std::size_t)j + (std::size_t)sy * k); };
        for (int k = 0; k < sz; ++k)
            for (int j = 0; j < sy; ++j)
                for (int i = 0; i < sx; ++i) {
                    const std::size_t id = at(i, j, k);
                    const float pf = L.phi[id];
                    if (pf <= 0.0f) { L.mask[id] = 64u; ++L.inside; continue; }
                    if (pf > 1.5f * dx) continue;   // the SDF is 1-Lipschitz: no neighbour one cell away lies across
                    for (int t = 0; t < 6; ++t) {
                        const int ni = i + off[t][0], nj = j + off[t][1], nk = k + off[t][2];
                        if (ni < 0 || nj < 0 || nk < 0 || ni >= sx || nj >= sy || nk >= sz) continue;
                        const float pn = L.phi[at(ni, nj, nk)];
                        if (pn > 0.0f) continue;
                        float theta = solidTest.frictionStaircase ? 1.0f : pf / (pf - pn);
                        theta = std::clamp(theta, thetaMin, 1.0f);
                        const float cx = (i + (a == 0 ? 0.0f : 0.5f) + theta * off[t][0]) * dx;
                        const float cy = (j + (a == 1 ? 0.0f : 0.5f) + theta * off[t][1]) * dx;
                        const float cz = (k + (a == 2 ? 0.0f : 0.5f) + theta * off[t][2]) * dx;
                        L.mask[id] = (uint8_t)(L.mask[id] | (1u << t));
                        L.diag[id] += 1.0f / theta;
                        L.rhs[id] += frictionWallVelocity(a, cx, cy, cz) / theta;
                        ++L.links;
                    }
                }
        // ghosts: faces in the solid within 3 cells of the surface (closed ones; also the open ones, whose centre lies
        // in the solid, unless solidTest.frictionMirrorClosedOnly), layer 1 beside an open face outside it
        const float band = 3.0f * dx;
        std::vector<int> layer(n, 0);
        std::vector<int> cur, next;
        const bool mirrorOpen = !solidTest.frictionMirrorClosedOnly;
        auto isGhost = [&](std::size_t id) { return L.phi[id] <= 0.0f && L.phi[id] >= -band && (mirrorOpen || water3d_internal::faceOpenCoeff(open[id]) <= 0.0f); };
        auto isOutside = [&](std::size_t id) { return L.phi[id] > 0.0f && water3d_internal::faceOpenCoeff(open[id]) > 0.0f; };
        for (int k = 0; k < sz; ++k)
            for (int j = 0; j < sy; ++j)
                for (int i = 0; i < sx; ++i) {
                    const std::size_t id = at(i, j, k);
                    if (!isGhost(id)) continue;
                    for (int t = 0; t < 6; ++t) {
                        const int ni = i + off[t][0], nj = j + off[t][1], nk = k + off[t][2];
                        if (ni < 0 || nj < 0 || nk < 0 || ni >= sx || nj >= sy || nk >= sz) continue;
                        if (isOutside(at(ni, nj, nk))) { layer[id] = 1; cur.push_back((int)id); break; }
                    }
                }
        std::vector<int> ghostIndex(n, -1);
        L.ghost.clear();   // a rebuild (Params::frictionThetaMin changed) starts the lists afresh
        L.layerStart.clear();
        for (int lay = 1; !cur.empty() && lay <= 8; ++lay) {
            L.layerStart.push_back((int)L.ghost.size());
            for (int id : cur) { ghostIndex[(std::size_t)id] = (int)L.ghost.size(); L.ghost.push_back(id); }
            next.clear();
            for (int id : cur) {
                const int i = id % sx, j = (id / sx) % sy, k = id / (sx * sy);
                for (int t = 0; t < 6; ++t) {
                    const int ni = i + off[t][0], nj = j + off[t][1], nk = k + off[t][2];
                    if (ni < 0 || nj < 0 || nk < 0 || ni >= sx || nj >= sy || nk >= sz) continue;
                    const std::size_t nid = at(ni, nj, nk);
                    if (layer[nid] != 0 || !isGhost(nid)) continue;
                    layer[nid] = lay + 1;
                    next.push_back((int)nid);
                }
            }
            cur.swap(next);
        }
        L.layerStart.push_back((int)L.ghost.size());
        L.nbStart.assign(1, 0);
        L.nb.clear();
        L.nbPhiSum.assign(L.ghost.size(), 0.0f);
        for (std::size_t q = 0; q < L.ghost.size(); ++q) {
            const int id = L.ghost[q];
            const int i = id % sx, j = (id / sx) % sy, k = id / (sx * sy);
            const int lay = layer[(std::size_t)id];
            for (int t = 0; t < 6; ++t) {
                const int ni = i + off[t][0], nj = j + off[t][1], nk = k + off[t][2];
                if (ni < 0 || nj < 0 || nk < 0 || ni >= sx || nj >= sy || nk >= sz) continue;
                const std::size_t nid = at(ni, nj, nk);
                if (lay == 1) {
                    if (isOutside(nid)) { L.nb.push_back((int)nid); L.nbPhiSum[q] += L.phi[nid]; }
                } else if (layer[nid] == lay - 1) {
                    L.nb.push_back(ghostIndex[nid]);
                }
            }
            L.nbStart.push_back((int)L.nb.size());
        }
        L.s.assign(L.ghost.size(), 0.0f);
        L.cap.assign(L.ghost.size(), 0.0f);
    }
}

// The faces in a friction solid (ghosts) get the velocity mirrored through its surface: layer 1 the shear of its
// outside neighbours, s = sum (u - u_wall) / sum phi (exact for a velocity growing linearly from the wall), later
// layers the mean s of their neighbours in the layer before; the value u_wall + s phi (phi < 0: the opposite sign
// at the mirror depth), at most as large as the outside velocities it came from (a thin wall layer: the mirror
// of the water's speed, not a line through it).  On copies of the fields (constrainSolidFaces).
void MACWater3D::mirrorFrictionGhosts(std::vector<float>& su, std::vector<float>& sv, std::vector<float>& sw) {
    for (int a = 0; a < 3; ++a) {
        FrictionLattice& L = friction[a];
        if (L.ghost.empty()) continue;
        std::vector<float>& f = (a == 0) ? su : (a == 1 ? sv : sw);
        const int sx = (a == 0) ? nx + 1 : nx, sy = (a == 1) ? ny + 1 : ny;
        auto wallAt = [&](int id) {
            const int i = id % sx, j = (id / sx) % sy, k = id / (sx * sy);
            return frictionWallVelocity(a, (i + (a == 0 ? 0.0f : 0.5f)) * dx, (j + (a == 1 ? 0.0f : 0.5f)) * dx, (k + (a == 2 ? 0.0f : 0.5f)) * dx);
        };
        const int layers = (int)L.layerStart.size() - 1;
        for (int lay = 0; lay < layers; ++lay) {
            for (int q = L.layerStart[(std::size_t)lay]; q < L.layerStart[(std::size_t)lay + 1]; ++q) {
                const float uw = wallAt(L.ghost[(std::size_t)q]);
                float sum = 0.0f, cap = 0.0f;
                const int b = L.nbStart[(std::size_t)q], e = L.nbStart[(std::size_t)q + 1];
                if (lay == 0) {
                    for (int m = b; m < e; ++m) { const float d = f[(std::size_t)L.nb[(std::size_t)m]] - uw; sum += d; cap = std::max(cap, std::fabs(d)); }
                    L.s[(std::size_t)q] = L.nbPhiSum[(std::size_t)q] > 0.0f ? sum / L.nbPhiSum[(std::size_t)q] : 0.0f;
                } else {
                    for (int m = b; m < e; ++m) { const int g = L.nb[(std::size_t)m]; sum += L.s[(std::size_t)g]; cap = std::max(cap, L.cap[(std::size_t)g]); }
                    L.s[(std::size_t)q] = e > b ? sum / (float)(e - b) : 0.0f;
                }
                L.cap[(std::size_t)q] = cap;
            }
        }
        for (std::size_t q = 0; q < L.ghost.size(); ++q) {
            const int id = L.ghost[q];
            const float uw = wallAt(id);
            f[(std::size_t)id] = uw + std::clamp(L.s[q] * L.phi[(std::size_t)id], -L.cap[q], L.cap[q]);
        }
    }
}

// Liquid extrapolated into cut cells without particles (cut cells are not
// reseeded and hold few particles, so some are empty at any time).  An empty
// cut cell counts as liquid when a cell it is open to holds liquid and none
// of the cells it is open to is a dry WHOLE cell (air): what it touches is
// then liquid or other cut cells along the wall, it lies under the liquid.
// As an air cell it is a zero-pressure hole in the wall: under 13 cells of
// water in the viewer's glass the liquid ran into such holes at 2-6 m/s and
// threw particles 4-6 cells in a step (water in the glass never came to
// rest, and stood 6 % under the poured volume; audit of 2026-11-19).  Three
// passes, each on the result of the one before, so a group of empty cut cells
// along a wall fills from the liquid outwards and stops where air begins.
// Until that date one pass ran and a cell at least half open needed EVERY
// neighbour wet: it stayed air whenever a neighbour was an empty cut cell too
// (1.2 such holes per step under the water of that glass).
// Not liquid: an empty cut cell next to air.  Liquid beside or above it is
// then a film or a drop on the wall with its own free surface (tried: the
// film running down the outside of an overflowing glass, joined through
// empty "liquid" cells, reached 40-150 m/s), and liquid below it is the free
// surface at the wall (that lifted the surface by a cell: a 1-cell layer at
// rest around a glass moved at 13 mm/s).
void MACWater3D::extendLiquidIntoCutCells(const std::vector<uint8_t>* keepAir) {
    const bool cut = sdfSolidsPresent && !cellOpenFrac.empty();
    // Enclosed voids (single phase only; in two-phase an empty cell in the
    // liquid is air, a bubble): a group of at most kEnclosedVoidCells empty
    // cells, whole or cut, that touches nothing but liquid and solid is a gap
    // in the particle sampling, not a cavity.  As air it is a zero-pressure
    // hole the liquid falls into (at the viewer's 20 ms step a face of it
    // under 0.4 m of water takes 5 m/s and throws the particles beside it
    // several cells).  Reseeding tops up sparse interior cells but never an
    // empty one.  Measured in the viewer's tank after a pour: 0.1-0.6 such
    // cells per step, in a glass (most of them in the cell rows along its
    // wall and floor) and in a grid-aligned cup alike (audit of 2026-11-19).
    const bool fillWhole = !params.twoPhase;
    if ((!cut && !fillWhole) || solidTest.noLiquidExtend) return;
    const int cellCount = nx * ny * nz;
    // Params::liquidFillsBox (single phase): no air in the box, every open cell is liquid.
    if (fillWhole && params.liquidFillsBox && keepAir == nullptr) {
        if (cut) sdfLiquidOccupied.assign(liquid.begin(), liquid.end());
        for (int id = 0; id < cellCount; ++id) liquid[(std::size_t)id] = solid[(std::size_t)id] ? (uint8_t)0 : (uint8_t)1;
        return;
    }
    const int passes = cut ? water3d_solid::kLiquidExtendPasses : 1;
    if (cut) sdfLiquidOccupied.assign(liquid.begin(), liquid.end());
    // A sliver (it cannot hold one particle at the rest density) without
    // particles says nothing by being empty: the passes skip it like a solid
    // cell, and it takes its state from the cell across its most open face
    // at the end.
    const float sliverBelow = cut ? 1.0f / (float)std::max(1, params.particlesPerCell) : 0.0f;
    auto emptySliver = [&](int nid) { return cut && !sdfLiquidScratch[(std::size_t)nid] && cellOpenFrac[(std::size_t)nid] < sliverBelow; };
    for (int pass = 0; pass < passes; ++pass) {
        sdfLiquidScratch.assign(liquid.begin(), liquid.end());
        for (int k = 0; k < nz; ++k)
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i) {
                    const int id = idxCell(i, j, k);
                    if (solid[(std::size_t)id] || sdfLiquidScratch[(std::size_t)id]) continue;
                    if (keepAir != nullptr && (*keepAir)[(std::size_t)id]) continue;   // two-phase: the cell holds air particles
                    const float open = cut ? cellOpenFrac[(std::size_t)id] : 1.0f;
                    if ((open >= 1.0f && !fillWhole) || open < sliverBelow) continue;
                    int wetN = 0, dryN = 0, dryWhole = 0;
                    auto look = [&](int ni, int nj, int nk, float faceOpen) {
                        if (water3d_internal::faceOpenCoeff(faceOpen) <= 0.0f) return;
                        if (nj >= ny) { if (params.openTop) { ++dryN; ++dryWhole; } return; }   // the open top is air
                        if (ni < 0 || nj < 0 || nk < 0 || ni >= nx || nk >= nz) return;
                        const int nid = idxCell(ni, nj, nk);
                        if (solid[(std::size_t)nid] || emptySliver(nid)) return;
                        if (sdfLiquidScratch[(std::size_t)nid]) ++wetN;
                        else { ++dryN; if (!cut || cellOpenFrac[(std::size_t)nid] >= 1.0f) ++dryWhole; }
                    };
                    look(i - 1, j, k, cut ? uFaceOpen[(std::size_t)idxU(i, j, k)] : 1.0f); look(i + 1, j, k, cut ? uFaceOpen[(std::size_t)idxU(i + 1, j, k)] : 1.0f);
                    look(i, j - 1, k, cut ? vFaceOpen[(std::size_t)idxV(i, j, k)] : 1.0f); look(i, j + 1, k, cut ? vFaceOpen[(std::size_t)idxV(i, j + 1, k)] : 1.0f);
                    look(i, j, k - 1, cut ? wFaceOpen[(std::size_t)idxW(i, j, k)] : 1.0f); look(i, j, k + 1, cut ? wFaceOpen[(std::size_t)idxW(i, j, k + 1)] : 1.0f);
                    // a cut cell: liquid beside it and no air; any cell (single phase): part of a small enclosed void
                    bool wet = (open < 1.0f) && wetN > 0 && dryWhole == 0;
                    if (!wet && fillWhole && wetN > 0) {
                        int group[water3d_solid::kEnclosedVoidCells];
                        int count = 1;
                        group[0] = id;
                        bool enclosed = true;
                        for (int q = 0; q < count && enclosed; ++q) {
                            const int c = group[q];
                            const int ck = c / (nx * ny), cj = (c - ck * nx * ny) / nx, ci = c - nx * (cj + ny * ck);
                            auto visit = [&](int ni, int nj, int nk, float faceOpen) {
                                if (!enclosed || water3d_internal::faceOpenCoeff(faceOpen) <= 0.0f) return;
                                if (nj >= ny) { if (params.openTop) enclosed = false; return; }
                                if (ni < 0 || nj < 0 || nk < 0 || ni >= nx || nk >= nz) return;
                                const int nid = idxCell(ni, nj, nk);
                                if (solid[(std::size_t)nid] || sdfLiquidScratch[(std::size_t)nid] || emptySliver(nid)) return;
                                for (int g = 0; g < count; ++g) if (group[g] == nid) return;
                                if (count == water3d_solid::kEnclosedVoidCells) { enclosed = false; return; }
                                group[count++] = nid;
                            };
                            visit(ci - 1, cj, ck, cut ? uFaceOpen[(std::size_t)idxU(ci, cj, ck)] : 1.0f); visit(ci + 1, cj, ck, cut ? uFaceOpen[(std::size_t)idxU(ci + 1, cj, ck)] : 1.0f);
                            visit(ci, cj - 1, ck, cut ? vFaceOpen[(std::size_t)idxV(ci, cj, ck)] : 1.0f); visit(ci, cj + 1, ck, cut ? vFaceOpen[(std::size_t)idxV(ci, cj + 1, ck)] : 1.0f);
                            visit(ci, cj, ck - 1, cut ? wFaceOpen[(std::size_t)idxW(ci, cj, ck)] : 1.0f); visit(ci, cj, ck + 1, cut ? wFaceOpen[(std::size_t)idxW(ci, cj, ck + 1)] : 1.0f);
                        }
                        wet = enclosed;
                    }
                    if (wet) liquid[(std::size_t)id] = 1;
                }
    }
    // Retract passes: an empty cut cell counted liquid above that still has
    // air next to it (an empty cell of any kind that the passes left dry) is
    // air again, and then the cells this uncovers, unless it has liquid below
    // it and beside it.  Three cases, measured in the viewer's tank
    // (2026-11-19):
    //  - liquid only beside it: the foot of a wall beside a layer.  Counted
    //    liquid it holds a pressure, nothing flows into it and no rule
    //    refills a cell at a free surface: a layer up to a cell deep stood
    //    half a cell off the outside of a glass (first half cell at the wall
    //    0.00 of a 0.5-cell layer at rest).  Air again, the layer fills it.
    //  - liquid only below it: where the wall runs diagonally through the
    //    grid a column of such cells stood up to three cells above a layer
    //    and fell into it every step (layer at rest 6-13 mm/s; 0.5-1.3 now).
    //  - liquid below and beside it: the surface row at a wall above deeper
    //    water.  It stays liquid: as air it is a free-surface cell with the
    //    column's pressure under it, and the water of a glass ran 3 % less
    //    dense in the bulk with faces at rest at 0.4-0.9 of sqrt(2 g depth)
    //    (0.23 with it).
    if (cut) {
        for (int pass = 0; pass < passes; ++pass) {
            sdfLiquidScratch.assign(liquid.begin(), liquid.end());
            for (int k = 0; k < nz; ++k)
                for (int j = 0; j < ny; ++j)
                    for (int i = 0; i < nx; ++i) {
                        const int id = idxCell(i, j, k);
                        if (!sdfLiquidScratch[(std::size_t)id] || sdfLiquidOccupied[(std::size_t)id] || solid[(std::size_t)id]) continue;
                        if (cellOpenFrac[(std::size_t)id] >= 1.0f) continue;
                        bool air = false;
                        auto look = [&](int ni, int nj, int nk, float faceOpen) {
                            if (air || water3d_internal::faceOpenCoeff(faceOpen) <= 0.0f) return;
                            if (nj >= ny) { if (params.openTop) air = true; return; }
                            if (ni < 0 || nj < 0 || nk < 0 || ni >= nx || nk >= nz) return;
                            const int nid = idxCell(ni, nj, nk);
                            if (!solid[(std::size_t)nid] && !sdfLiquidScratch[(std::size_t)nid] && !emptySliver(nid)) air = true;
                        };
                        look(i - 1, j, k, uFaceOpen[(std::size_t)idxU(i, j, k)]); look(i + 1, j, k, uFaceOpen[(std::size_t)idxU(i + 1, j, k)]);
                        look(i, j - 1, k, vFaceOpen[(std::size_t)idxV(i, j, k)]); look(i, j + 1, k, vFaceOpen[(std::size_t)idxV(i, j + 1, k)]);
                        look(i, j, k - 1, wFaceOpen[(std::size_t)idxW(i, j, k)]); look(i, j, k + 1, wFaceOpen[(std::size_t)idxW(i, j, k + 1)]);
                        if (air) {
                            // liquid below it and beside it: the surface row at a wall stays liquid
                            auto wetAt = [&](int ni, int nj, int nk, float faceOpen) {
                                if (water3d_internal::faceOpenCoeff(faceOpen) <= 0.0f || ni < 0 || nj < 0 || nk < 0 || ni >= nx || nj >= ny || nk >= nz) return false;
                                const int nid = idxCell(ni, nj, nk);
                                return !solid[(std::size_t)nid] && sdfLiquidScratch[(std::size_t)nid] != 0;
                            };
                            const bool below = wetAt(i, j - 1, k, vFaceOpen[(std::size_t)idxV(i, j, k)]);
                            const bool beside = wetAt(i - 1, j, k, uFaceOpen[(std::size_t)idxU(i, j, k)]) || wetAt(i + 1, j, k, uFaceOpen[(std::size_t)idxU(i + 1, j, k)]) ||
                                                wetAt(i, j, k - 1, wFaceOpen[(std::size_t)idxW(i, j, k)]) || wetAt(i, j, k + 1, wFaceOpen[(std::size_t)idxW(i, j, k + 1)]);
                            if (below && beside) air = false;
                        }
                        if (air) liquid[(std::size_t)id] = 0;
                    }
        }
        // Slivers without particles: the state of the cell across the most
        // open face.  As air next to liquid a sliver is a zero-pressure cell
        // behind a face that may be fully open (a wall along the grid): the
        // particles beside it move at the face's speed whatever volume lies
        // behind it, and the sliver took 6-25 times its volume in particles
        // (1-cell layer at rest around a glass: first half cell at the wall
        // 3.2 cells deep).  With liquid of its own by the rule above, a
        // column of slivers stood above a thin layer (see the retract passes).
        sdfLiquidScratch.assign(liquid.begin(), liquid.end());
        for (int k = 0; k < nz; ++k)
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i) {
                    const int id = idxCell(i, j, k);
                    if (sdfLiquidScratch[(std::size_t)id] || solid[(std::size_t)id] || cellOpenFrac[(std::size_t)id] >= sliverBelow) continue;
                    float best = 0.0f;
                    int bestId = -1;
                    auto look = [&](int ni, int nj, int nk, float faceOpen) {
                        const float w = water3d_internal::faceOpenCoeff(faceOpen);
                        if (w <= best) return;
                        if (nj >= ny) { if (params.openTop) { best = w; bestId = -1; } return; }
                        if (ni < 0 || nj < 0 || nk < 0 || ni >= nx || nk >= nz) return;
                        const int nid = idxCell(ni, nj, nk);
                        if (solid[(std::size_t)nid]) return;
                        best = w;
                        bestId = nid;
                    };
                    look(i - 1, j, k, uFaceOpen[(std::size_t)idxU(i, j, k)]); look(i + 1, j, k, uFaceOpen[(std::size_t)idxU(i + 1, j, k)]);
                    look(i, j - 1, k, vFaceOpen[(std::size_t)idxV(i, j, k)]); look(i, j + 1, k, vFaceOpen[(std::size_t)idxV(i, j + 1, k)]);
                    look(i, j, k - 1, wFaceOpen[(std::size_t)idxW(i, j, k)]); look(i, j, k + 1, wFaceOpen[(std::size_t)idxW(i, j, k + 1)]);
                    if (bestId >= 0 && sdfLiquidScratch[(std::size_t)bestId]) liquid[(std::size_t)id] = 1;
                }
    }
    (void)cellCount;
}

// The sphere source next to solids.  Before 2026-11-19 it filled every cell
// whose centre lay in its sphere up to particlesPerCell, at random points of
// the whole cell: held against a pipe from above (the viewer puts the brush
// half way through the tank along the mouse ray, where the presets stand) it
// created water in the bore behind the 2-cell wall and in the wall itself,
// from where the particles were pushed to the nearest surface, inside or out;
// a cut cell received particlesPerCell particles whatever its open volume.
MACWater3D::Vec3 MACWater3D::brushReference(const Vec3& gridPoint) const {
    Vec3 r = gridPoint;
    if (!sdfSolidsPresent || solidPhiNode.empty()) return r;
    const float gap = water3d_solid::kSolidParticleGap * dx;
    float gx, gy, gz;
    float phi = solidPhiAt(r.x, r.y, r.z, &gx, &gy, &gz);
    for (int it = 0; it < 4 && phi < gap; ++it) {
        const float gn = std::sqrt(gx * gx + gy * gy + gz * gz);
        if (gn < 1e-6f) break;
        const float step = (gap - phi) / std::max(0.2f, gn);
        r.x += gx / gn * step; r.y += gy / gn * step; r.z += gz / gn * step;
        phi = solidPhiAt(r.x, r.y, r.z, &gx, &gy, &gz);
    }
    return r;
}

bool MACWater3D::brushSees(const Vec3& ref, float x, float y, float z) const {
    if (!sdfSolidsPresent || solidPhiNode.empty()) return true;
    if (solidPhiAt(x, y, z, nullptr, nullptr, nullptr) < water3d_solid::kSolidParticleGap * dx) return false;
    const float lx = x - ref.x, ly = y - ref.y, lz = z - ref.z;
    const int n = std::min(64, std::max(1, (int)std::ceil(std::sqrt(lx * lx + ly * ly + lz * lz) / (0.5f * dx))));
    for (int q = 1; q < n; ++q) {
        const float s = (float)q / (float)n;
        if (solidPhiAt(ref.x + s * lx, ref.y + s * ly, ref.z + s * lz, nullptr, nullptr, nullptr) < 0.0f) return false;
    }
    return true;
}

float MACWater3D::cellOpenAt(int id) const {
    return cellOpenFrac.empty() ? 1.0f : cellOpenFrac[(std::size_t)id];
}

// Whole-grid numbers for tests and the units record.
MACWater3D::SolidGridReport MACWater3D::solidGridReport() const {
    SolidGridReport r;
    r.solids = (int)solidsRt.size();
    r.present = sdfSolidsPresent;
    r.buildMs = sdfBuildMs;
    r.particlesPushedLastStep = solidPushedLastStep;
    if (!sdfSolidsPresent) return r;
    const double a = (double)dx * dx;
    auto scan = [&](const std::vector<float>& f) {
        for (float x : f) {
            const float c = water3d_internal::faceOpenCoeff(x);
            if (c <= 0.0f && x < 1.0f) ++r.facesClosed;
            else if (x < 0.999999f) ++r.facesCut;
            (void)a;
        }
    };
    scan(uFaceOpen); scan(vFaceOpen); scan(wFaceOpen);
    for (std::size_t id = 0; id < cellOpenFrac.size(); ++id) {
        const float f = cellOpenFrac[id];
        if (solidSdf.size() == cellOpenFrac.size() && solidSdf[id]) ++r.cellsCovered;
        else if (f < 0.999999f) ++r.cellsCut;
        r.solidVolume += (1.0 - (double)f) * a * dx;
    }
    return r;
}

float MACWater3D::solidNodeDistance(const Vec3& t) const {
    if (!sdfSolidsPresent || solidPhiNode.empty()) return 1e9f;
    const Vec3 o = tankOrigin();
    return solidPhiAt(t.x + o.x, t.y + o.y, t.z + o.z, nullptr, nullptr, nullptr);
}

// Two-phase: the level set of a cut cell with less than
// kLiquidExtrapolateBelow open volume is the mean over the cells it is open to
// that are at least half open (its centre lies in the solid: the particles'
// distance there says nothing about the liquid; liquid extrapolated into the
// solid as in extendLiquidIntoCutCells).
void MACWater3D::extendLevelSetIntoCutCells() {
    if (!sdfSolidsPresent || cellOpenFrac.empty() || (int)phi.size() != nx * ny * nz) return;
    sdfPhiScratch = phi;
    const float lim = water3d_solid::kLiquidExtrapolateBelow;
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                const int id = idxCell(i, j, k);
                if (solid[(std::size_t)id] || cellOpenFrac[(std::size_t)id] >= lim) continue;
                float sum = 0.0f;
                int count = 0;
                auto take = [&](int ni, int nj, int nk, float open) {
                    if (ni < 0 || nj < 0 || nk < 0 || ni >= nx || nj >= ny || nk >= nz) return;
                    if (water3d_internal::faceOpenCoeff(open) <= 0.0f) return;
                    const int nid = idxCell(ni, nj, nk);
                    if (solid[(std::size_t)nid] || cellOpenFrac[(std::size_t)nid] < lim) return;
                    sum += sdfPhiScratch[(std::size_t)nid];
                    ++count;
                };
                take(i - 1, j, k, uFaceOpen[(std::size_t)idxU(i, j, k)]); take(i + 1, j, k, uFaceOpen[(std::size_t)idxU(i + 1, j, k)]);
                take(i, j - 1, k, vFaceOpen[(std::size_t)idxV(i, j, k)]); take(i, j + 1, k, vFaceOpen[(std::size_t)idxV(i, j + 1, k)]);
                take(i, j, k - 1, wFaceOpen[(std::size_t)idxW(i, j, k)]); take(i, j, k + 1, wFaceOpen[(std::size_t)idxW(i, j, k + 1)]);
                if (count > 0) phi[(std::size_t)id] = sum / (float)count;
            }
}

// Two-phase: the cut-cell liquid rule of extendLiquidIntoCutCells on the level
// set (2026-11-19).  The level set at a cell centre is the distance to the
// nearest particles, so a cut cell that holds no liquid particle at this
// moment reads "air" under any depth of water; no air particle is ever
// seeded there (cutCellNextToLiquid), so it is air in name only.  As an air
// cell it weighs 1 / 833 of the liquid in the projection: a chain of such
// cells along a wall connects the bottom of a glass with its surface, the
// "air" in it takes 5-13 m/s (peaks of 30-100) from the hydrostatic pressure
// and the liquid beside it flows into a hole.  Measured in the viewer's tank
// with the glass (20 L poured in 4 s): 84 such cells per step under the
// water, half of all steps set by their air faces, 54 % more steps per
// simulated second than single phase.  The same holes single phase had as
// empty cut cells until the audit of the same day.
// Rule: the sign of the level set is the mask; a cut cell that is air by it
// and holds no air particle goes through the extend / retract / sliver passes
// exactly as an empty cut cell does in single phase; a cell the passes count
// liquid takes the mean level set of the liquid cells it is open to.  Cells
// with air particles (a bubble at the wall, the air above the surface) are
// never changed, and no liquid cell becomes air.
// Numerical device (the particles do not sample cut cells evenly); no
// contact angle (plan row 14).  Test switch: solidTest.noLiquidExtend.
void MACWater3D::extendLevelSetByLiquidRule() {
    if (!sdfSolidsPresent || cellOpenFrac.empty() || solidTest.noLiquidExtend) return;
    const int cellCount = nx * ny * nz;
    if ((int)phi.size() != cellCount) return;
    if ((int)liquid.size() != cellCount) liquid.assign((std::size_t)cellCount, (uint8_t)0);
    sdfAirHeld.assign((std::size_t)cellCount, (uint8_t)0);
    const float invDx = 1.0f / dx;
    for (const Particle& p : particles) {
        if (p.phase != kPhaseAir) continue;
        const int i = (int)(p.x * invDx), j = (int)(p.y * invDx), k = (int)(p.z * invDx);
        if (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz) continue;
        sdfAirHeld[(std::size_t)idxCell(i, j, k)] = 1;
    }
    for (int id = 0; id < cellCount; ++id) liquid[(std::size_t)id] = (!solid[(std::size_t)id] && phi[(std::size_t)id] < 0.0f) ? (uint8_t)1 : (uint8_t)0;
    extendLiquidIntoCutCells(&sdfAirHeld);
    sdfPhiScratch = phi;
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                const int id = idxCell(i, j, k);
                if (!liquid[(std::size_t)id] || solid[(std::size_t)id] || sdfPhiScratch[(std::size_t)id] < 0.0f) continue;
                float sum = 0.0f;
                int count = 0;
                auto take = [&](int ni, int nj, int nk, float open) {
                    if (ni < 0 || nj < 0 || nk < 0 || ni >= nx || nj >= ny || nk >= nz) return;
                    if (water3d_internal::faceOpenCoeff(open) <= 0.0f) return;
                    const int nid = idxCell(ni, nj, nk);
                    if (solid[(std::size_t)nid] || sdfPhiScratch[(std::size_t)nid] >= 0.0f) return;
                    sum += sdfPhiScratch[(std::size_t)nid];
                    ++count;
                };
                take(i - 1, j, k, uFaceOpen[(std::size_t)idxU(i, j, k)]); take(i + 1, j, k, uFaceOpen[(std::size_t)idxU(i + 1, j, k)]);
                take(i, j - 1, k, vFaceOpen[(std::size_t)idxV(i, j, k)]); take(i, j + 1, k, vFaceOpen[(std::size_t)idxV(i, j + 1, k)]);
                take(i, j, k - 1, wFaceOpen[(std::size_t)idxW(i, j, k)]); take(i, j, k + 1, wFaceOpen[(std::size_t)idxW(i, j, k + 1)]);
                const float value = (count > 0) ? sum / (float)count : -water3d_solid::kLevelSetWetDepth * dx;
                phi[(std::size_t)id] = std::min(value, -1.0e-3f * dx);
            }
}

// Two-phase: no air is seeded or refilled in a cut cell under half open (its
// level set comes from its neighbours) or open to a cell holding liquid
// particles (liquid by extrapolation); reseedCounts must be current.
bool MACWater3D::cutCellNextToLiquid(int i, int j, int k) const {
    if (cellOpenFrac.empty()) return false;
    const float open = cellOpenFrac[(std::size_t)idxCell(i, j, k)];
    if (open >= 1.0f) return false;
    if (open < water3d_solid::kLiquidExtrapolateBelow) return true;   // its level set comes from its neighbours
    if ((int)reseedCounts.size() != nx * ny * nz) return false;
    auto wet = [&](int ni, int nj, int nk, float open) {
        if (ni < 0 || nj < 0 || nk < 0 || ni >= nx || nj >= ny || nk >= nz) return false;
        return water3d_internal::faceOpenCoeff(open) > 0.0f && reseedCounts[(std::size_t)idxCell(ni, nj, nk)] > 0;
    };
    return wet(i - 1, j, k, uFaceOpen[(std::size_t)idxU(i, j, k)]) || wet(i + 1, j, k, uFaceOpen[(std::size_t)idxU(i + 1, j, k)]) ||
           wet(i, j - 1, k, vFaceOpen[(std::size_t)idxV(i, j, k)]) || wet(i, j + 1, k, vFaceOpen[(std::size_t)idxV(i, j + 1, k)]) ||
           wet(i, j, k - 1, wFaceOpen[(std::size_t)idxW(i, j, k)]) || wet(i, j, k + 1, wFaceOpen[(std::size_t)idxW(i, j, k + 1)]);
}

bool MACWater3D::sdfClosedFace(const std::vector<float>& open, int id) const {
    return sdfSolidsPresent && water3d_internal::faceOpenCoeff(open[(std::size_t)id]) <= 0.0f;
}

// Units record lines of the SDF solids (MACWater3D::unitsRecord).
std::string MACWater3D::solidUnitsRecord() const {
    std::ostringstream os;
    os << "solids = " << solidsRt.size() << "  # SDF solids (plan row 5): cut cells in the pressure solve\n";
    for (std::size_t q = 0; q < solidsRt.size(); ++q) {
        const SolidRuntime& rt = *solidsRt[q];
        const SolidSpec& s = rt.spec;
        const SolidReport& r = rt.report;
        const std::string k = "solid" + std::to_string(q) + "_";
        os << k << "shape = " << solidShapeName(s.shape) << (s.carve ? " (carved)" : "") << (s.enabled ? "" : " (off)")
           << "  # " << (s.name.empty() ? std::string("unnamed") : s.name) << "\n"
           << k << "status = " << solidStatusName(r.status) << (r.message.empty() ? "" : "  # " + r.message) << "\n"
           << k << "center = " << s.center.x << ", " << s.center.y << ", " << s.center.z << " m  # tank coordinates"
           << (s.shape == SolidShape::Glass ? " (outer bottom as given)" : "") << "\n"
           << k << "axis = " << s.axis.x << ", " << s.axis.y << ", " << s.axis.z << "\n";
        switch (s.shape) {
            case SolidShape::Box:
                os << k << "half_extents = " << s.halfExtents.x << ", " << s.halfExtents.y << ", " << s.halfExtents.z << " m\n";
                break;
            case SolidShape::Sphere: os << k << "radius = " << s.radius << " m\n"; break;
            case SolidShape::Cylinder: os << k << "radius = " << s.radius << " m\n" << k << "length = " << s.length << " m\n"; break;
            case SolidShape::Pipe:
            case SolidShape::Glass:
                os << k << "inner_radius = " << s.radius << " m\n" << k << "length = " << s.length << " m  # glass: total height\n"
                   << k << "wall = " << s.wall << " m as given, " << r.simWall << " m simulated  # walls under 2 cells grow outwards\n";
                if (s.shape == SolidShape::Glass) os << k << "base = " << s.base << " m as given, " << r.simBase << " m simulated\n";
                break;
            default:
                os << k << "mesh = " << s.meshPath << "  # scale " << s.meshScale << ", " << r.meshTriangles << " triangles\n";
                break;
        }
        os << k << "volume = " << r.volume << " m^3  # simulated shape; " << r.volumeOnGrid << " m^3 inside the tank interior\n"
           << k << "cells = " << r.cellsCovered << " covered, " << r.cellsCut << " cut\n";
    }
    if (sdfSolidsPresent) {
        const SolidGridReport g = solidGridReport();
        os << "solid_faces = " << g.facesCut << " cut, " << g.facesClosed << " closed  # face weight = open area fraction (closed at or below "
           << water3d_internal::kFaceClosedThreshold << ")\n"
           << "solid_volume_on_grid = " << g.solidVolume << " m^3  # sum of (1 - open volume fraction) over the cells\n"
           << "solid_build_ms = " << g.buildMs << " ms\n";
    }
    return os.str();
}

std::vector<MACWater3D::SolidSpec> MACWater3D::solidPreset(const std::string& name, const Vec3& t, float dx) {
    std::vector<SolidSpec> out;
    if (name == "glass") {
        SolidSpec s;
        s.name = "glass";
        s.shape = SolidShape::Glass;
        s.center = {0.5f * t.x, 0.0f, 0.5f * t.z};
        s.radius = 0.25f * std::min(t.x, t.z);
        s.wall = 0.0015f;
        s.base = 0.003f;
        s.length = 0.6f * t.y;
        out.push_back(s);
    } else if (name == "pipe") {
        const float ri = 0.12f * std::min(t.y, t.z);
        SolidSpec s;
        s.name = "pipe";
        s.shape = SolidShape::Pipe;
        s.center = {0.5f * t.x, 0.5f * t.y, 0.5f * t.z};
        s.axis = {1.0f, 0.0f, 0.0f};
        s.radius = ri;
        s.wall = 0.002f;
        s.length = 0.7f * t.x;
        out.push_back(s);
        SolidSpec cap;
        cap.name = "pipe cap";
        cap.shape = SolidShape::Cylinder;
        cap.axis = {1.0f, 0.0f, 0.0f};
        cap.center = {0.15f * t.x + 3.0f * dx, 0.5f * t.y, 0.5f * t.z};
        cap.radius = ri + std::max(s.wall, (float)water3d_solid::kSolidMinWallCells * dx);
        cap.length = 6.0f * dx;
        out.push_back(cap);
    } else if (name == "sphere") {
        SolidSpec s;
        s.name = "sphere";
        s.shape = SolidShape::Sphere;
        s.center = {0.5f * t.x, 0.45f * t.y, 0.5f * t.z};
        s.radius = 0.15f * std::min({t.x, t.y, t.z});
        out.push_back(s);
    } else if (name == "box") {
        SolidSpec s;
        s.name = "tilted box";
        s.shape = SolidShape::Box;
        s.center = {0.5f * t.x, 0.45f * t.y, 0.5f * t.z};
        s.axis = {-0.5f, 0.8660254f, 0.0f};
        s.widthAxis = {0.8660254f, 0.5f, 0.0f};
        s.halfExtents = {0.2f * t.x, 0.03f * t.y, 0.2f * t.z};
        out.push_back(s);
    }
    return out;
}
