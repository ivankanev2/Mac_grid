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
    const float ex = x - g.cx, ey = y - g.cy, ez = z - g.cz;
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

}  // namespace water3d_scenes
