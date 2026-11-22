#pragma once

#include "../mac_water3d.h"

#include <algorithm>
#include <cmath>
#include <vector>

// Two-phase test scenes shared by tools/water3d_backend_compare.cpp and the
// viewer (VIZIOR_WATER3D_SCENE=bubble|bottle).  Both need the air phase to
// behave: in single phase the bubble collapses at once and the bottle drains
// in a smooth stream.
namespace water3d_scenes {

// Regular lattice of particlesPerCell particles in every non-solid cell whose
// centre satisfies `inside(cx, cy, cz)`.
template <typename Inside>
inline void seedLattice(const MACWater3D& sim,
                        std::vector<MACWater3D::Vec3>& pos,
                        std::vector<MACWater3D::Vec3>& vel,
                        Inside inside) {
    const int ppc = std::max(1, sim.params.particlesPerCell);
    const int n1 = (int)std::ceil(std::cbrt((float)ppc));
    const MACWater3D::Vec3 still{0.0f, 0.0f, 0.0f};
    for (int k = 0; k < sim.nz; ++k) {
        for (int j = 0; j < sim.ny; ++j) {
            for (int i = 0; i < sim.nx; ++i) {
                const std::size_t id = (std::size_t)(i + sim.nx * (j + sim.ny * k));
                if (id < sim.solid.size() && sim.solid[id]) continue;
                const float cx = (i + 0.5f) * sim.dx;
                const float cy = (j + 0.5f) * sim.dx;
                const float cz = (k + 0.5f) * sim.dx;
                if (!inside(cx, cy, cz)) continue;
                for (int c = 0; c < n1; ++c)
                    for (int b = 0; b < n1; ++b)
                        for (int a = 0; a < n1; ++a) {
                            pos.push_back({(i + (a + 0.5f) / n1) * sim.dx,
                                           (j + (b + 0.5f) / n1) * sim.dx,
                                           (k + (c + 0.5f) / n1) * sim.dx});
                            vel.push_back(still);
                        }
            }
        }
    }
}

// Bubble: a pool of height poolHeight (fraction of the box height) with a
// spherical air pocket of radius bubbleRadius (fraction of the box width)
// centred at (0.5, bubbleHeight, 0.5) of the box.  With the air phase the
// pocket is a bubble that rises and bursts at the surface.
struct BubbleGeometry {
    float cx = 0.0f, cy = 0.0f, cz = 0.0f, radius = 0.0f, poolTop = 0.0f;
    // Shape: 1 = sphere.  Otherwise a spheroid of the same volume, flattened
    // along y: horizontal semi-axes stretch * radius, vertical radius / stretch^2.
    float stretch = 1.0f;
};

inline BubbleGeometry bubbleGeometry(const MACWater3D& sim, float poolHeight = 0.45f,
                                     float bubbleHeight = 0.18f, float bubbleRadius = 0.09f) {
    BubbleGeometry g;
    const float domX = sim.nx * sim.dx, domY = sim.ny * sim.dx, domZ = sim.nz * sim.dx;
    g.cx = 0.5f * domX;
    g.cy = bubbleHeight * domY;
    g.cz = 0.5f * domZ;
    g.radius = bubbleRadius * domX;
    g.poolTop = poolHeight * domY;
    return g;
}

inline bool insideBubble(const BubbleGeometry& g, float x, float y, float z) {
    // (Multiplying by exactly 1 leaves the sphere of the `bubble` scene as it was.)
    const float across = 1.0f / g.stretch, along = g.stretch * g.stretch;
    const float ex = (x - g.cx) * across, ey = (y - g.cy) * along, ez = (z - g.cz) * across;
    return ex * ex + ey * ey + ez * ez < g.radius * g.radius;
}

inline void seedBubble(const MACWater3D& sim,
                       std::vector<MACWater3D::Vec3>& pos,
                       std::vector<MACWater3D::Vec3>& vel,
                       const BubbleGeometry& g) {
    seedLattice(sim, pos, vel, [&](float x, float y, float z) {
        return y <= g.poolTop && !insideBubble(g, x, y, z);
    });
}

// Bottle: a vertical cylinder of voxel solids, closed at the top, open at
// the bottom, standing upside down above a pool with its mouth in the air
// and full of liquid.  The liquid can only leave as air enters through the
// same mouth: gulping.
struct BottleGeometry {
    float cx = 0.0f, cz = 0.0f;
    float outerRadius = 0.0f;   // outer wall radius
    float wall = 0.0f;          // wall thickness
    float mouthY = 0.0f;        // bottom (open) end
    float topY = 0.0f;          // top of the lid
    float poolTop = 0.0f;
};

inline BottleGeometry bottleGeometry(const MACWater3D& sim, float poolHeight = 0.30f) {
    BottleGeometry g;
    const float domX = sim.nx * sim.dx, domY = sim.ny * sim.dx, domZ = sim.nz * sim.dx;
    const int bt = std::max(1, sim.params.borderThickness);
    g.cx = 0.5f * domX;
    g.cz = 0.5f * domZ;
    g.outerRadius = 0.22f * std::min(domX, domZ);
    g.wall = 1.0f * sim.dx;
    g.mouthY = 0.50f * domY;
    g.topY = domY - (bt + 1.0f) * sim.dx;
    g.poolTop = poolHeight * domY;
    return g;
}

inline bool bottleSolidAt(const BottleGeometry& g, float x, float y, float z) {
    if (y < g.mouthY || y > g.topY) return false;
    const float ex = x - g.cx, ez = z - g.cz;
    const float r = std::sqrt(ex * ex + ez * ez);
    if (r > g.outerRadius) return false;
    if (r >= g.outerRadius - g.wall) return true;          // side wall
    return y > g.topY - g.wall;                            // lid
}

inline bool insideBottle(const BottleGeometry& g, float x, float y, float z) {
    if (y < g.mouthY || y > g.topY - g.wall) return false;
    const float ex = x - g.cx, ez = z - g.cz;
    return std::sqrt(ex * ex + ez * ez) < g.outerRadius - g.wall;
}

inline std::vector<uint8_t> bottleSolidMask(const MACWater3D& sim, const BottleGeometry& g) {
    std::vector<uint8_t> mask((std::size_t)sim.nx * sim.ny * sim.nz, (uint8_t)0);
    for (int k = 0; k < sim.nz; ++k)
        for (int j = 0; j < sim.ny; ++j)
            for (int i = 0; i < sim.nx; ++i) {
                const float cx = (i + 0.5f) * sim.dx, cy = (j + 0.5f) * sim.dx, cz = (k + 0.5f) * sim.dx;
                if (bottleSolidAt(g, cx, cy, cz)) mask[(std::size_t)(i + sim.nx * (j + sim.ny * k))] = 1;
            }
    return mask;
}

// Liquid inside the bottle plus the pool below it (call after setVoxelSolids).
inline void seedBottle(const MACWater3D& sim,
                       std::vector<MACWater3D::Vec3>& pos,
                       std::vector<MACWater3D::Vec3>& vel,
                       const BottleGeometry& g) {
    seedLattice(sim, pos, vel, [&](float x, float y, float z) {
        return y <= g.poolTop || insideBottle(g, x, y, z);
    });
}

// ---------------------------------------------------------------------------
// Benchmark scenes (tools/water3d_benchmark.cpp; the compare tool shows them
// as --scene slosh | column | bubbletank).
// ---------------------------------------------------------------------------

// Pool filling the lower `poolHeight` of the box (fraction of the box height)
// whose surface is tilted along x: at the outer x faces of the box it stands
// `tilt` (fraction of the box height) below / above the middle.  Particles
// are kept by their own height, so a fractional height leaves the top row
// partially filled.  tilt = 0 is the still pool of the hydrostatic test;
// tilt != 0 released from rest is the sloshing (decay) test.
inline void seedTiltedPool(const MACWater3D& sim,
                           std::vector<MACWater3D::Vec3>& pos,
                           std::vector<MACWater3D::Vec3>& vel,
                           float poolHeight, float tilt) {
    const float domainX = sim.nx * sim.dx;
    const float domainY = sim.ny * sim.dx;
    const MACWater3D::Vec3 still{0.0f, 0.0f, 0.0f};
    const int ppc = std::max(1, sim.params.particlesPerCell);
    const int n1 = (int)std::ceil(std::cbrt((float)ppc));
    const float top = poolHeight * domainY;
    const float tiltY = tilt * domainY;
    for (int k = 0; k < sim.nz; ++k) {
        for (int j = 0; j < sim.ny; ++j) {
            for (int i = 0; i < sim.nx; ++i) {
                // Solid (border) cells get no particles: the backends drop
                // them anyway, but the device applies the particle cap to the
                // raw request first, so a padded request can truncate the
                // real liquid when the cap is tight.
                const std::size_t cid = (std::size_t)(i + sim.nx * (j + sim.ny * k));
                if (cid < sim.solid.size() && sim.solid[cid]) continue;
                for (int c = 0; c < n1; ++c) {
                    for (int b = 0; b < n1; ++b) {
                        for (int a = 0; a < n1; ++a) {
                            const float py = (j + (b + 0.5f) / n1) * sim.dx;
                            const float px = (i + (a + 0.5f) / n1) * sim.dx;
                            if (py > top + tiltY * (2.0f * px / domainX - 1.0f)) continue;
                            pos.push_back({px, py, (k + (c + 0.5f) / n1) * sim.dx});
                            vel.push_back(still);
                        }
                    }
                }
            }
        }
    }
}

// Column: the dam break of Martin & Moyce (1952, Phil. Trans. R. Soc. Lond. A
// 244, 312-324): a block of liquid of width a along x and height n^2 a
// standing on the floor against the wall x = 0 of the tank, spanning the tank
// in z, released at t = 0.  The paper's "rectangular section, plane symmetry"
// is this half problem ("the emptying of a rectangular corner").  The tank is
// `tankLengthInA` column widths long (inner length, between the solid
// borders), so the grid decides a: a = inner cells in x / tankLengthInA,
// rounded to whole cells; the box must be at least n^2 a high inside.
struct ColumnGeometry {
    int aCells = 0;        // column width in cells
    int heightCells = 0;   // column height in cells (n^2 a)
    float a = 0.0f;        // column width (m)
    float height = 0.0f;   // column height (m)
    float wallX = 0.0f;    // inner face of the back wall (m)
    float floorY = 0.0f;   // top of the floor (m)
    float endX = 0.0f;     // inner face of the far wall (m)
};

inline ColumnGeometry columnGeometry(const MACWater3D& sim, float heightRatio = 2.0f,
                                     float tankLengthInA = 6.0f) {
    ColumnGeometry g;
    const int bt = std::max(1, sim.params.borderThickness);
    const int innerX = std::max(1, sim.nx - 2 * bt);
    const int innerY = std::max(1, sim.ny - 2 * bt);
    g.aCells = std::max(1, (int)std::lround((float)innerX / std::max(1.0f, tankLengthInA)));
    g.heightCells = std::min(innerY, std::max(1, (int)std::lround(heightRatio * (float)g.aCells)));
    g.a = (float)g.aCells * sim.dx;
    g.height = (float)g.heightCells * sim.dx;
    g.wallX = (float)bt * sim.dx;
    g.floorY = (float)bt * sim.dx;
    g.endX = (float)(sim.nx - bt) * sim.dx;
    return g;
}

inline void seedColumn(const MACWater3D& sim,
                       std::vector<MACWater3D::Vec3>& pos,
                       std::vector<MACWater3D::Vec3>& vel,
                       const ColumnGeometry& g) {
    const float maxX = g.wallX + g.a;
    const float maxY = g.floorY + g.height;
    seedLattice(sim, pos, vel, [&](float x, float y, float) {
        return x < maxX && y < maxY;
    });
}

// Bubble tank: one spherical air bubble of radius R released near the bottom
// of a tall tank of still liquid (two-phase mode), for the rise speed.  In
// units of R, inside the solid borders: tank 16 x 22 x 16 (eight bubble
// diameters wide, so the walls change the rise speed by a few per cent at
// most), bubble centre 3 above the floor on the axis, liquid surface at 20
// (eight diameters of liquid above the bubble), 2 of air under the lid.  The
// grid decides R: the largest radius for which the inner box holds those
// proportions (R = inner height / 22 for a grid of 16R+4 x 22R+4 x 16R+4).
inline BubbleGeometry bubbleTankGeometry(const MACWater3D& sim, float stretch = 1.0f) {
    BubbleGeometry g;
    g.stretch = stretch;
    const int bt = std::max(1, sim.params.borderThickness);
    const float innerX = (float)std::max(1, sim.nx - 2 * bt) * sim.dx;
    const float innerY = (float)std::max(1, sim.ny - 2 * bt) * sim.dx;
    const float innerZ = (float)std::max(1, sim.nz - 2 * bt) * sim.dx;
    const float floorY = (float)bt * sim.dx;
    g.radius = std::min({innerY / 22.0f, innerX / 16.0f, innerZ / 16.0f});
    g.cx = 0.5f * sim.nx * sim.dx;
    g.cz = 0.5f * sim.nz * sim.dx;
    g.cy = floorY + 3.0f * g.radius;
    g.poolTop = floorY + 20.0f * g.radius;
    return g;
}

}  // namespace water3d_scenes
