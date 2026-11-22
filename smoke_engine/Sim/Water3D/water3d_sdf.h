#pragma once

// -----------------------------------------------------------------------------
// Signed distance functions of solids (plan row 5, 2026-11-18): geometry only,
// no solver state.  Negative inside the solid, metres, tank coordinates.
//
//   box       half extents along (widthAxis, axis, widthAxis x axis)
//   sphere    radius
//   cylinder  capped, radius, length along the axis, centred
//   pipe      hollow cylinder with open ends: inner radius, wall, length
//   glass     open cup standing on its base: inner radius, wall, base
//             thickness, total height; `center` is the middle of the OUTER
//             bottom, the axis points up through the opening
//   mesh      a closed triangle mesh (OBJ), converted to a distance grid
//             (Bridson's SDFGen: exact point-triangle distances in a narrow
//             band, fast sweeping beyond, sign by ray-crossing parity)
//
// The revolved shapes (cylinder, pipe, glass) are exact: the distance to a
// solid of revolution is the 2-D distance to its profile in the meridian
// half-plane (r >= 0, h along the axis).  A union of profile pieces (glass:
// base + wall) is exact outside and a lower bound of the depth inside.
// -----------------------------------------------------------------------------

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

namespace water3d_sdf {

constexpr double kPi = 3.14159265358979323846;

struct V3 {
    double x = 0.0, y = 0.0, z = 0.0;
};
inline V3 v3(double x, double y, double z) { V3 r; r.x = x; r.y = y; r.z = z; return r; }
inline V3 operator+(const V3& a, const V3& b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
inline V3 operator-(const V3& a, const V3& b) { return v3(a.x - b.x, a.y - b.y, a.z - b.z); }
inline V3 operator*(const V3& a, double s) { return v3(a.x * s, a.y * s, a.z * s); }
inline double dot(const V3& a, const V3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross(const V3& a, const V3& b) { return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
inline double norm(const V3& a) { return std::sqrt(dot(a, a)); }
inline V3 normalized(const V3& a, const V3& fallback) {
    const double n = norm(a);
    return (n > 1e-12) ? a * (1.0 / n) : fallback;
}

enum class Shape : int { Box = 0, Sphere = 1, Cylinder = 2, Pipe = 3, Glass = 4, Mesh = 5 };

inline const char* shapeName(Shape s) {
    switch (s) {
        case Shape::Box: return "box";
        case Shape::Sphere: return "sphere";
        case Shape::Cylinder: return "cylinder";
        case Shape::Pipe: return "pipe";
        case Shape::Glass: return "glass";
        default: return "mesh";
    }
}

// Orthonormal frame: ey = axis, ex = widthAxis made orthogonal to it (any
// perpendicular when parallel), ez = ex x ey.
struct Frame {
    V3 o, ex, ey, ez;
    V3 toLocal(const V3& p) const { const V3 d = p - o; return v3(dot(d, ex), dot(d, ey), dot(d, ez)); }
    V3 toWorld(const V3& l) const { return o + ex * l.x + ey * l.y + ez * l.z; }
};

inline Frame makeFrame(const V3& origin, const V3& axis, const V3& widthAxis) {
    Frame f;
    f.o = origin;
    f.ey = normalized(axis, v3(0, 1, 0));
    V3 w = widthAxis - f.ey * dot(widthAxis, f.ey);
    if (norm(w) < 1e-6) {
        const V3 ref = (std::fabs(f.ey.x) < 0.9) ? v3(1, 0, 0) : v3(0, 0, 1);
        w = ref - f.ey * dot(ref, f.ey);
    }
    f.ex = normalized(w, v3(1, 0, 0));
    f.ez = cross(f.ex, f.ey);
    return f;
}

// 2-D box [r0, r1] x [h0, h1] in the meridian plane: signed distance.
inline double box2(double r, double h, double r0, double r1, double h0, double h1) {
    const double cr = 0.5 * (r0 + r1), ch = 0.5 * (h0 + h1);
    const double qr = std::fabs(r - cr) - 0.5 * (r1 - r0);
    const double qh = std::fabs(h - ch) - 0.5 * (h1 - h0);
    const double ar = std::max(qr, 0.0), ah = std::max(qh, 0.0);
    return std::sqrt(ar * ar + ah * ah) + std::min(std::max(qr, qh), 0.0);
}

// ---- triangle meshes --------------------------------------------------------

struct TriMesh {
    std::vector<V3> v;
    std::vector<int> t;   // 3 per triangle
    int triangles() const { return (int)(t.size() / 3); }
};

// Closest distance from p to triangle (a, b, c) (Ericson, Real-Time Collision
// Detection 5.1.5).
inline double pointTriangleDistance(const V3& p, const V3& a, const V3& b, const V3& c) {
    const V3 ab = b - a, ac = c - a, ap = p - a;
    const double d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) return norm(ap);
    const V3 bp = p - b;
    const double d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) return norm(bp);
    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) { const double s = d1 / (d1 - d3); return norm(p - (a + ab * s)); }
    const V3 cp = p - c;
    const double d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) return norm(cp);
    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) { const double s = d2 / (d2 - d6); return norm(p - (a + ac * s)); }
    const double va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        const double s = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return norm(p - (b + (c - b) * s));
    }
    const double denom = 1.0 / (va + vb + vc);
    const double sv = vb * denom, sw = vc * denom;
    return norm(p - (a + ab * sv + ac * sw));
}

// Wavefront OBJ: `v x y z` and `f a b c ...` (a, a/b, a/b/c, a//c, negative
// indices); polygons become triangle fans.  False with a message on error.
inline bool loadObj(const std::string& path, TriMesh& mesh, std::string& error) {
    mesh.v.clear();
    mesh.t.clear();
    std::ifstream in(path);
    if (!in) { error = "cannot open " + path; return false; }
    std::string line;
    int lineNo = 0;
    while (std::getline(in, line)) {
        ++lineNo;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::istringstream ss(line);
        std::string tag;
        if (!(ss >> tag)) continue;
        if (tag == "v") {
            double x, y, z;
            if (!(ss >> x >> y >> z)) { error = "bad vertex at line " + std::to_string(lineNo); return false; }
            mesh.v.push_back(v3(x, y, z));
        } else if (tag == "f") {
            std::vector<int> poly;
            std::string tok;
            while (ss >> tok) {
                const std::size_t slash = tok.find('/');
                const std::string head = (slash == std::string::npos) ? tok : tok.substr(0, slash);
                int idx = 0;
                try { idx = std::stoi(head); } catch (...) { error = "bad face at line " + std::to_string(lineNo); return false; }
                if (idx < 0) idx = (int)mesh.v.size() + idx; else idx -= 1;
                if (idx < 0 || idx >= (int)mesh.v.size()) { error = "face index out of range at line " + std::to_string(lineNo); return false; }
                poly.push_back(idx);
            }
            for (std::size_t q = 2; q < poly.size(); ++q) {
                mesh.t.push_back(poly[0]);
                mesh.t.push_back(poly[q - 1]);
                mesh.t.push_back(poly[q]);
            }
        }
    }
    if (mesh.t.empty()) { error = "no faces in " + path; return false; }
    return true;
}

inline bool writeObj(const std::string& path, const TriMesh& mesh, const std::string& comment) {
    std::FILE* f = std::fopen(path.c_str(), "w");
    if (!f) return false;
    std::istringstream cs(comment);
    std::string cl;
    while (std::getline(cs, cl)) std::fprintf(f, "# %s\n", cl.c_str());
    for (const V3& p : mesh.v) std::fprintf(f, "v %.9g %.9g %.9g\n", p.x, p.y, p.z);
    for (std::size_t q = 0; q + 2 < mesh.t.size(); q += 3)
        std::fprintf(f, "f %d %d %d\n", mesh.t[q] + 1, mesh.t[q + 1] + 1, mesh.t[q + 2] + 1);
    const bool ok = std::ferror(f) == 0;
    std::fclose(f);
    return ok;
}

// Enclosed volume (divergence theorem) and surface area of a closed mesh.
inline double meshVolume(const TriMesh& m) {
    double vol = 0.0;
    for (std::size_t q = 0; q + 2 < m.t.size(); q += 3)
        vol += dot(m.v[(std::size_t)m.t[q]], cross(m.v[(std::size_t)m.t[q + 1]], m.v[(std::size_t)m.t[q + 2]]));
    return vol / 6.0;
}

// Distance grid of a closed mesh: nodes at lo + h (i, j, k).  Outside the
// grid: distance to the grid box plus the value at the nearest node.
struct MeshSdf {
    V3 lo;
    double h = 1.0;
    int ni = 0, nj = 0, nk = 0;
    std::vector<float> phi;
    int crossingsOdd = 0;      // rows with an odd crossing count (open mesh hint)
    bool valid() const { return !phi.empty(); }
    double at(int i, int j, int k) const { return phi[(std::size_t)i + (std::size_t)ni * ((std::size_t)j + (std::size_t)nj * (std::size_t)k)]; }
    double sample(const V3& p) const {
        const double fx = (p.x - lo.x) / h, fy = (p.y - lo.y) / h, fz = (p.z - lo.z) / h;
        const double cx = std::min(std::max(fx, 0.0), (double)(ni - 1));
        const double cy = std::min(std::max(fy, 0.0), (double)(nj - 1));
        const double cz = std::min(std::max(fz, 0.0), (double)(nk - 1));
        const double out = h * std::sqrt((fx - cx) * (fx - cx) + (fy - cy) * (fy - cy) + (fz - cz) * (fz - cz));
        int i = std::min((int)cx, ni - 2), j = std::min((int)cy, nj - 2), k = std::min((int)cz, nk - 2);
        i = std::max(i, 0); j = std::max(j, 0); k = std::max(k, 0);
        const double tx = cx - i, ty = cy - j, tz = cz - k;
        auto lerp = [](double a, double b, double t) { return a + (b - a) * t; };
        const double c00 = lerp(at(i, j, k), at(i + 1, j, k), tx);
        const double c10 = lerp(at(i, j + 1, k), at(i + 1, j + 1, k), tx);
        const double c01 = lerp(at(i, j, k + 1), at(i + 1, j, k + 1), tx);
        const double c11 = lerp(at(i, j + 1, k + 1), at(i + 1, j + 1, k + 1), tx);
        return lerp(lerp(c00, c10, ty), lerp(c01, c11, ty), tz) + out;
    }
};

namespace detail {
// 2-D orientation with a consistent tie-break (Bridson's SDFGen
// point_in_triangle_2d): returns the sign of the twice-signed area.
inline int orientation(double x1, double y1, double x2, double y2, double& twiceArea) {
    twiceArea = y1 * x2 - x1 * y2;
    if (twiceArea > 0.0) return 1;
    if (twiceArea < 0.0) return -1;
    if (y2 > y1) return 1;
    if (y2 < y1) return -1;
    if (x1 > x2) return 1;
    if (x1 < x2) return -1;
    return 0;
}
inline bool pointInTriangle2d(double x0, double y0, double x1, double y1, double x2, double y2, double x3, double y3,
                              double& a, double& b, double& c) {
    x1 -= x0; x2 -= x0; x3 -= x0;
    y1 -= y0; y2 -= y0; y3 -= y0;
    const int signa = orientation(x2, y2, x3, y3, a);
    if (signa == 0) return false;
    const int signb = orientation(x3, y3, x1, y1, b);
    if (signb != signa) return false;
    const int signc = orientation(x1, y1, x2, y2, c);
    if (signc != signa) return false;
    const double sum = a + b + c;
    if (sum == 0.0) return false;
    a /= sum; b /= sum; c /= sum;
    return true;
}
}  // namespace detail

// SDFGen: exactBand cells of exact distances around each triangle, then fast
// sweeping (each node tries its neighbours' closest triangles), then the
// sign from the parity of crossings along +x of each (j, k) row.
inline MeshSdf meshToSdf(const TriMesh& m, double h, int margin = 3, int exactBand = 2) {
    MeshSdf s;
    if (m.t.empty() || h <= 0.0) return s;
    V3 lo = m.v[0], hi = m.v[0];
    for (const V3& p : m.v) {
        lo = v3(std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z));
        hi = v3(std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z));
    }
    s.h = h;
    s.lo = lo - v3(margin * h, margin * h, margin * h);
    s.ni = (int)std::ceil((hi.x - lo.x) / h) + 2 * margin + 1;
    s.nj = (int)std::ceil((hi.y - lo.y) / h) + 2 * margin + 1;
    s.nk = (int)std::ceil((hi.z - lo.z) / h) + 2 * margin + 1;
    const int ni = s.ni, nj = s.nj, nk = s.nk;
    const std::size_t n = (std::size_t)ni * nj * nk;
    const double big = (ni + nj + nk) * h;
    std::vector<double> phi(n, big);
    std::vector<int> closest(n, -1);
    std::vector<int> crossings(n, 0);
    auto id = [&](int i, int j, int k) { return (std::size_t)i + (std::size_t)ni * ((std::size_t)j + (std::size_t)nj * (std::size_t)k); };
    auto node = [&](int i, int j, int k) { return s.lo + v3(i * h, j * h, k * h); };
    auto tri = [&](int t, V3& a, V3& b, V3& c) {
        a = m.v[(std::size_t)m.t[3 * (std::size_t)t]];
        b = m.v[(std::size_t)m.t[3 * (std::size_t)t + 1]];
        c = m.v[(std::size_t)m.t[3 * (std::size_t)t + 2]];
    };
    const int nt = m.triangles();
    for (int t = 0; t < nt; ++t) {
        V3 a, b, c;
        tri(t, a, b, c);
        // grid coordinates
        const double fax = (a.x - s.lo.x) / h, fay = (a.y - s.lo.y) / h, faz = (a.z - s.lo.z) / h;
        const double fbx = (b.x - s.lo.x) / h, fby = (b.y - s.lo.y) / h, fbz = (b.z - s.lo.z) / h;
        const double fcx = (c.x - s.lo.x) / h, fcy = (c.y - s.lo.y) / h, fcz = (c.z - s.lo.z) / h;
        const int i0 = std::max(0, std::min(ni - 1, (int)std::floor(std::min({fax, fbx, fcx})) - exactBand));
        const int i1 = std::max(0, std::min(ni - 1, (int)std::ceil(std::max({fax, fbx, fcx})) + exactBand));
        const int j0 = std::max(0, std::min(nj - 1, (int)std::floor(std::min({fay, fby, fcy})) - exactBand));
        const int j1 = std::max(0, std::min(nj - 1, (int)std::ceil(std::max({fay, fby, fcy})) + exactBand));
        const int k0 = std::max(0, std::min(nk - 1, (int)std::floor(std::min({faz, fbz, fcz})) - exactBand));
        const int k1 = std::max(0, std::min(nk - 1, (int)std::ceil(std::max({faz, fbz, fcz})) + exactBand));
        for (int k = k0; k <= k1; ++k)
            for (int j = j0; j <= j1; ++j)
                for (int i = i0; i <= i1; ++i) {
                    const double d = pointTriangleDistance(node(i, j, k), a, b, c);
                    const std::size_t q = id(i, j, k);
                    if (d < phi[q]) { phi[q] = d; closest[q] = t; }
                }
        // crossings: rows (j, k) whose (y, z) lies inside the triangle's projection
        const int jj0 = std::max(0, (int)std::ceil(std::min({fay, fby, fcy})));
        const int jj1 = std::min(nj - 1, (int)std::floor(std::max({fay, fby, fcy})));
        const int kk0 = std::max(0, (int)std::ceil(std::min({faz, fbz, fcz})));
        const int kk1 = std::min(nk - 1, (int)std::floor(std::max({faz, fbz, fcz})));
        for (int k = kk0; k <= kk1; ++k)
            for (int j = jj0; j <= jj1; ++j) {
                double wa, wb, wc;
                if (!detail::pointInTriangle2d((double)j, (double)k, fay, faz, fby, fbz, fcy, fcz, wa, wb, wc)) continue;
                const double fi = wa * fax + wb * fbx + wc * fcx;   // crossing in x
                const int ic = (int)std::ceil(fi);
                if (ic < 0) ++crossings[id(0, j, k)];
                else if (ic < ni) ++crossings[id(ic, j, k)];
            }
    }
    // fast sweeping: 8 directions, two passes
    auto tryNeighbour = [&](int i, int j, int k, int i1, int j1, int k1) {
        const int t = closest[id(i1, j1, k1)];
        if (t < 0) return;
        V3 a, b, c;
        tri(t, a, b, c);
        const double d = pointTriangleDistance(node(i, j, k), a, b, c);
        const std::size_t q = id(i, j, k);
        if (d < phi[q]) { phi[q] = d; closest[q] = t; }
    };
    auto sweep = [&](int di, int dj, int dk) {
        const int i0 = di > 0 ? 1 : ni - 2, i1 = di > 0 ? ni : -1;
        const int j0 = dj > 0 ? 1 : nj - 2, j1 = dj > 0 ? nj : -1;
        const int k0 = dk > 0 ? 1 : nk - 2, k1 = dk > 0 ? nk : -1;
        for (int k = k0; k != k1; k += dk)
            for (int j = j0; j != j1; j += dj)
                for (int i = i0; i != i1; i += di) {
                    tryNeighbour(i, j, k, i - di, j, k);
                    tryNeighbour(i, j, k, i, j - dj, k);
                    tryNeighbour(i, j, k, i - di, j - dj, k);
                    tryNeighbour(i, j, k, i, j, k - dk);
                    tryNeighbour(i, j, k, i - di, j, k - dk);
                    tryNeighbour(i, j, k, i, j - dj, k - dk);
                    tryNeighbour(i, j, k, i - di, j - dj, k - dk);
                }
    };
    for (int pass = 0; pass < 2; ++pass) {
        sweep(+1, +1, +1); sweep(-1, -1, -1); sweep(+1, +1, -1); sweep(-1, -1, +1);
        sweep(+1, -1, +1); sweep(-1, +1, -1); sweep(+1, -1, -1); sweep(-1, +1, +1);
    }
    // sign
    s.phi.assign(n, 0.0f);
    for (int k = 0; k < nk; ++k)
        for (int j = 0; j < nj; ++j) {
            int total = 0;
            for (int i = 0; i < ni; ++i) {
                total += crossings[id(i, j, k)];
                const double d = phi[id(i, j, k)];
                s.phi[id(i, j, k)] = (float)((total % 2 == 1) ? -d : d);
            }
            if (total % 2 == 1) ++s.crossingsOdd;
        }
    return s;
}

// ---- the solid description ------------------------------------------------

// A solid with its simulated dimensions (walls already thickened).
struct SolidGeom {
    Shape shape = Shape::Box;
    Frame frame;              // origin: centre (glass: outer bottom centre)
    double hx = 0.05, hy = 0.05, hz = 0.05;   // box half extents
    double radius = 0.05;     // sphere, cylinder: outer; pipe, glass: INNER radius
    double wall = 0.002;      // pipe, glass
    double base = 0.002;      // glass
    double length = 0.1;      // cylinder, pipe: along the axis; glass: total height
    bool carve = false;       // subtracted from the solids added before it
    const MeshSdf* mesh = nullptr;   // mesh: distance grid in mesh coordinates
    double meshScale = 1.0;
    const TriMesh* meshTris = nullptr;

    double distance(const V3& p) const {
        const V3 l = frame.toLocal(p);
        switch (shape) {
            case Shape::Box: {
                const double qx = std::fabs(l.x) - hx, qy = std::fabs(l.y) - hy, qz = std::fabs(l.z) - hz;
                const double ax = std::max(qx, 0.0), ay = std::max(qy, 0.0), az = std::max(qz, 0.0);
                return std::sqrt(ax * ax + ay * ay + az * az) + std::min(std::max(qx, std::max(qy, qz)), 0.0);
            }
            case Shape::Sphere: return norm(l) - radius;
            case Shape::Cylinder: {
                const double r = std::sqrt(l.x * l.x + l.z * l.z);
                return box2(r, l.y, -radius, radius, -0.5 * length, 0.5 * length);   // r >= 0: |r| - R
            }
            case Shape::Pipe: {
                const double r = std::sqrt(l.x * l.x + l.z * l.z);
                return box2(r, l.y, radius, radius + wall, -0.5 * length, 0.5 * length);
            }
            case Shape::Glass: {
                const double r = std::sqrt(l.x * l.x + l.z * l.z);
                const double ro = radius + wall;
                const double dBase = box2(r, l.y, -ro, ro, 0.0, base);
                const double dWall = box2(r, l.y, radius, ro, 0.0, length);
                return std::min(dBase, dWall);
            }
            default: {
                if (mesh == nullptr || !mesh->valid()) return 1e9;
                const double s = (meshScale > 0.0) ? meshScale : 1.0;
                return mesh->sample(l * (1.0 / s)) * s;
            }
        }
    }

    // Closed profile in the meridian plane (r, h), counter-clockwise seen
    // with r to the right and h up, for the revolved shapes.
    std::vector<std::pair<double, double>> profile() const {
        std::vector<std::pair<double, double>> p;
        const double H = 0.5 * length;
        if (shape == Shape::Cylinder) p = {{0.0, -H}, {radius, -H}, {radius, H}, {0.0, H}};
        else if (shape == Shape::Pipe) p = {{radius, -H}, {radius + wall, -H}, {radius + wall, H}, {radius, H}};
        else if (shape == Shape::Glass) p = {{0.0, 0.0}, {radius + wall, 0.0}, {radius + wall, length}, {radius, length}, {radius, base}, {0.0, base}};
        return p;
    }

    // Analytic volume of the simulated shape (m^3).
    double volume() const {
        switch (shape) {
            case Shape::Box: return 8.0 * hx * hy * hz;
            case Shape::Sphere: return 4.0 / 3.0 * kPi * radius * radius * radius;
            case Shape::Cylinder: return kPi * radius * radius * length;
            case Shape::Pipe: return kPi * ((radius + wall) * (radius + wall) - radius * radius) * length;
            case Shape::Glass: {
                const double ro = radius + wall;
                return kPi * ro * ro * base + kPi * (ro * ro - radius * radius) * (length - base);
            }
            default: return (meshTris != nullptr) ? std::fabs(meshVolume(*meshTris)) * meshScale * meshScale * meshScale : 0.0;
        }
    }

    // Triangle mesh of the shape in tank coordinates, outward normals.
    TriMesh tessellate(int segments = 128) const {
        TriMesh m;
        auto add = [&](const V3& p) { m.v.push_back(p); return (int)m.v.size() - 1; };
        auto triangle = [&](int a, int b, int c) { m.t.push_back(a); m.t.push_back(b); m.t.push_back(c); };
        if (shape == Shape::Box) {
            for (int c = 0; c < 8; ++c)
                add(frame.toWorld(v3((c & 1) ? hx : -hx, (c & 2) ? hy : -hy, (c & 4) ? hz : -hz)));
            const int f[6][4] = {{0, 4, 6, 2}, {1, 3, 7, 5}, {0, 1, 5, 4}, {2, 6, 7, 3}, {0, 2, 3, 1}, {4, 5, 7, 6}};
            for (const auto& q : f) { triangle(q[0], q[1], q[2]); triangle(q[0], q[2], q[3]); }
        } else if (shape == Shape::Sphere) {
            const int nLat = std::max(8, segments / 2), nLon = std::max(8, segments);
            const int top = add(frame.toWorld(v3(0, radius, 0)));
            std::vector<int> ring;
            for (int a = 1; a < nLat; ++a) {
                const double th = kPi * a / nLat;
                for (int b = 0; b < nLon; ++b) {
                    const double ph = 2.0 * kPi * b / nLon;
                    ring.push_back(add(frame.toWorld(v3(radius * std::sin(th) * std::cos(ph), radius * std::cos(th),
                                                        radius * std::sin(th) * std::sin(ph)))));
                }
            }
            const int bot = add(frame.toWorld(v3(0, -radius, 0)));
            auto R = [&](int a, int b) { return ring[(std::size_t)((a - 1) * nLon + ((b % nLon) + nLon) % nLon)]; };
            for (int b = 0; b < nLon; ++b) triangle(top, R(1, b + 1), R(1, b));
            for (int a = 1; a < nLat - 1; ++a)
                for (int b = 0; b < nLon; ++b) { triangle(R(a, b), R(a, b + 1), R(a + 1, b + 1)); triangle(R(a, b), R(a + 1, b + 1), R(a + 1, b)); }
            for (int b = 0; b < nLon; ++b) triangle(bot, R(nLat - 1, b), R(nLat - 1, b + 1));
        } else if (shape == Shape::Mesh) {
            if (meshTris != nullptr) {
                for (const V3& p : meshTris->v) add(frame.toWorld(p * meshScale));
                m.t = meshTris->t;
            }
        } else {
            const auto prof = profile();
            const int nSeg = std::max(8, segments);
            const std::size_t np = prof.size();
            for (std::size_t e = 0; e < np; ++e) {
                const auto p0 = prof[e], p1 = prof[(e + 1) % np];
                if (p0.first <= 0.0 && p1.first <= 0.0) continue;   // on the axis
                auto at = [&](const std::pair<double, double>& p, int b) {
                    const double ph = 2.0 * kPi * b / nSeg;
                    return frame.toWorld(v3(p.first * std::cos(ph), p.second, -p.first * std::sin(ph)));
                };
                for (int b = 0; b < nSeg; ++b) {
                    if (p0.first <= 0.0) {
                        const int a = add(at(p0, 0)), c = add(at(p1, b)), d = add(at(p1, b + 1));
                        triangle(a, d, c);
                    } else if (p1.first <= 0.0) {
                        const int a = add(at(p0, b)), c = add(at(p0, b + 1)), d = add(at(p1, 0));
                        triangle(a, c, d);
                    } else {
                        const int a = add(at(p0, b)), c = add(at(p0, b + 1)), d = add(at(p1, b + 1)), e2 = add(at(p1, b));
                        triangle(a, c, d);
                        triangle(a, d, e2);
                    }
                }
            }
            // weld duplicated vertices (exact copies) so the mesh is closed
            std::vector<int> remap(m.v.size());
            std::vector<V3> uniq;
            std::vector<std::pair<std::tuple<long long, long long, long long>, int>> keys;
            keys.reserve(m.v.size());
            const double q = 1e-9;
            for (std::size_t i = 0; i < m.v.size(); ++i)
                keys.push_back({std::make_tuple(std::llround(m.v[i].x / q), std::llround(m.v[i].y / q), std::llround(m.v[i].z / q)), (int)i});
            std::sort(keys.begin(), keys.end());
            for (std::size_t i = 0; i < keys.size(); ++i) {
                if (i == 0 || keys[i].first != keys[i - 1].first) uniq.push_back(m.v[(std::size_t)keys[i].second]);
                remap[(std::size_t)keys[i].second] = (int)uniq.size() - 1;
            }
            for (int& t : m.t) t = remap[(std::size_t)t];
            m.v.swap(uniq);
        }
        if (meshVolume(m) < 0.0)
            for (std::size_t q = 0; q + 2 < m.t.size(); q += 3) std::swap(m.t[q + 1], m.t[q + 2]);
        return m;
    }
};

// Area fraction of a square with corner values (counter-clockwise) above
// zero, linear along the edges (Bridson's fraction_inside on the two
// triangles of the square, inverted).  Exact for a plane.
inline double triangleFractionInside(double a, double b, double c) {
    // fraction of the triangle where the linear interpolant is negative
    const int neg = (a < 0.0) + (b < 0.0) + (c < 0.0);
    if (neg == 0) return 0.0;
    if (neg == 3) return 1.0;
    // rotate so that `a` is the odd one out
    if (neg == 1) {
        if (b < 0.0) { const double t = a; a = b; b = c; c = t; }
        else if (c < 0.0) { const double t = c; c = b; b = a; a = t; }
        // a < 0, b, c >= 0: small triangle at a
        return (a / (a - b)) * (a / (a - c));
    }
    // two negative: the positive one is odd
    if (b >= 0.0) { const double t = a; a = b; b = c; c = t; }
    else if (c >= 0.0) { const double t = c; c = b; b = a; a = t; }
    return 1.0 - (a / (a - b)) * (a / (a - c));
}

inline double squareFractionOpen(double p00, double p10, double p11, double p01) {
    const double centre = 0.25 * (p00 + p10 + p11 + p01);
    // four triangles around the centre value (symmetric, no diagonal bias)
    const double inside = 0.25 * (triangleFractionInside(p00, p10, centre) + triangleFractionInside(p10, p11, centre) +
                                  triangleFractionInside(p11, p01, centre) + triangleFractionInside(p01, p00, centre));
    return 1.0 - inside;
}

}  // namespace water3d_sdf
