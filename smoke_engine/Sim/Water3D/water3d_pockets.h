#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <utility>
#include <vector>

// -----------------------------------------------------------------------------
// Closed air pockets keep their volume (Params::twoPhasePocketVolume,
// 2026-11-11; both backends).  In the spirit of Kim, Liu, Llamas, Jiao and
// Rossignac 2007, "Simulation of bubbles in foam with the volume control
// method" (ACM TOG 26(3), 98): every air region that is not connected to the
// atmosphere keeps a target volume, and a uniform divergence source in its
// air cells relaxes its level-set volume to that target.
//
// Why (measured, IMPLEMENTATION_STATUS.md "Closed air pockets"): the volume of
// a bubble is the hole the liquid particles leave in their union of spheres
// (shared with the air's spheres where they overlap).  The projection keeps
// the combined flux of the pocket's cells divergence-free, but nothing ties
// the sub-cell surface the particles define to that flux: while a bubble
// deforms (the rear jet of a bubble released from rest), the liquid particles
// next to it are carried into it, the air particles pushed into the liquid
// are bumped back to the surface, and the pocket shrinks (a bubble of 5 cells
// radius: 11 % in 0.1 s, all of it in the advection and bumping stages,
// none in the reseeding).  The liquid's own volume is held by its particle
// count and the density projection, but a pocket's 0.02 % of the pool lies
// far inside the density projection's dead band, and the air particles are
// markers that the refill and thinning create and delete freely.  The
// constraint adds the conservation law the discretisation lacks: a numerical
// device that enforces a physical fact (air trapped in water at these speeds
// is incompressible to better than 1 % per 10 cm of depth).
//
// One step (MACWater3D::labelAirPocketsCpu, or the device labelling of the
// CUDA backend, then advance() below on the host):
//  1. Air cells are the non-solid cells with phiProj > 0 (the level set the
//     projection uses); regions are their 6-connected sets (through faces that
//     are not closed).  A region is open when it holds an air cell in the top
//     row of the tank (the atmosphere of a sealed box, or the open top).
//  2. Volume of a region in cells: its cells' air fractions
//     clamp(1/2 + phiProj / dx, 0, 1) plus the air fraction of the liquid
//     cells next to it (-dx/2 < phiProj <= 0, given to the first closed
//     region found in the order -x, +x, -y, +y, -z, +z): the rule of
//     Water3DBenchmark's bubble probe and of liquidVolumeFromPhi.
//  3. Regions are matched to the last step's pockets through the air cells
//     they share (a pocket moves less than a cell per step).  Regions and old
//     pockets linked that way form a cluster:
//       - a cluster that holds an open region: its pockets reached the
//         atmosphere, their targets are dropped;
//       - otherwise the targets of the cluster's counted old pockets add up
//         (merging), plus the air injected into it since the last step
//         (MACWater3D::addAirSourceSphere, the nozzle), and are shared among
//         its regions of at least kSpeckCells by measured volume (splitting).
//         Smaller regions take no share: a speck that the level set cuts off
//         the wall of a moving bubble for a step or two (an escaped air
//         particle's sphere, a pinched film) would otherwise drain the
//         bubble's target, and on re-merging add its volume twice.  They are
//         followed but not counted;
//       - a cluster with no counted old pocket starts every region from its
//         measured volume (counted from kSpeckCells up).
//  4. A counted pocket whose target is at least Params::twoPhasePocketMinCells
//     is held: its air cells receive the divergence source s = q / cells
//     (1/s), q the volume rate of a critically damped PI controller,
//         q = e / tau + I,   I += e dt / (4 tau^2),   e = target - volume,
//     tau = max(Params::twoPhasePocketRelaxTime (scaled with the box), 2 dt),
//     e clamped to kMaxRelError of the volume and I to kMaxIntegral volumes
//     per tau.  The integral holds the pocket at its target against the
//     steady loss of a deforming bubble (P alone sat 3-5 % under it).
//     Merging adds the integrals, splitting shares them like the targets.
//     Smaller pockets are followed (a small bubble that merges into a large
//     one adds its air) but not held: the plan's sub-grid bubbles own them.
//  5. In a sealed box the sources must sum to zero: the free air (the
//     atmosphere's all-air cells, which already absorb the density
//     projection's balance) takes the opposite of the pockets' total; with no
//     free air the held pockets' sources are made zero-sum among themselves.
//
// A pocket bounded by solids (the air at the top of the inverted bottle) is a
// closed pocket like any other: its volume is held, and it grows only when
// bubbles that came in through the mouth merge with it, which is the physics
// of gulping with incompressible air (liquid leaves only as air enters).  Real
// trapped air expands a little as the liquid below it drains (the pressure
// falls); that compression is the plan's later row on compressible air
// pockets, which can reuse this region tracking.
//
// Per-cell pocket codes (the CPU's MACWater3D::airPocketCell, the device's
// d_pocketCode): -1 none (liquid, solid, open air, a region not followed),
// p >= 0 an air cell of held pocket p, -2 - p an air cell of pocket p that is
// followed but not held.
// -----------------------------------------------------------------------------

namespace water3d_pockets {

// The error the controller acts on is clamped to this fraction of the measured
// volume (a merge or split that the cell matching misreads cannot ask for
// more than a quarter of the pocket per relaxation time), the integral to
// this many volumes per relaxation time.
constexpr double kMaxRelError = 0.25;
constexpr double kMaxIntegral = 0.1;
// Regions holding less air than this (cells of volume) are not followed:
// isolated cells carved around escaped particles.
constexpr double kRecordCells = 1.0;
// Regions under this size (a sphere of about one cell radius) take no share of
// a cluster's target and are not counted (step 3 above).
constexpr double kSpeckCells = 4.0;

// One air region of this step's labelling.
struct Region {
    double volume = 0.0;   // cells of volume (step 2 above)
    int cells = 0;         // air cells (phiProj > 0)
    bool open = false;     // holds an air cell of the tank's top row
};

// One followed pocket; the index in the list is its id.
struct Pocket {
    double target = 0.0;     // cells of volume
    double volume = 0.0;     // cells, measured this step
    double integral = 0.0;   // cells/s, the controller's integral (held pockets)
    int cells = 0;           // air cells, which receive the source
    bool counted = false;    // its target is part of the conserved air (merges add it)
    bool held = false;       // counted and target >= the smallest held pocket: the source acts
    float source = 0.0f;     // 1/s, divergence added in each of its air cells
};

struct Settings {
    double minCells = 32.0;   // Params::twoPhasePocketMinCells
    double tau = 0.02;        // s, relaxation time of this step (>= 2 dt)
    double dt = 0.0;          // s, this step
};

inline int cellCode(const Pocket& p, int id) { return p.held ? id : (-2 - id); }
inline int pocketOfCode(int code) { return code >= 0 ? code : (code <= -2 ? -2 - code : -1); }

// Step 3 and 4 above.  `old`: the pockets of the last step (their ids are what
// `links` refers to); `regions`: this step's regions (the caller may leave out
// open regions that share no cell with an old pocket and closed regions under
// kRecordCells); `links`: (region, old pocket id) pairs, duplicates allowed;
// `injected`: (region, cells of air) injected since the last step.  Out: the
// pocket index of every region (-1: not followed) and the new pockets.
inline void advance(const std::vector<Pocket>& old, const std::vector<Region>& regions,
                    const std::vector<std::pair<int, int>>& links,
                    const std::vector<std::pair<int, double>>& injected,
                    const Settings& s, std::vector<int>& pocketOfRegion, std::vector<Pocket>& out) {
    const int nr = (int)regions.size();
    const int no = (int)old.size();
    std::vector<int> parent((std::size_t)(nr + no));
    std::iota(parent.begin(), parent.end(), 0);
    auto find = [&](int a) {
        while (parent[(std::size_t)a] != a) {
            parent[(std::size_t)a] = parent[(std::size_t)parent[(std::size_t)a]];
            a = parent[(std::size_t)a];
        }
        return a;
    };
    for (const auto& l : links) {
        if (l.first < 0 || l.first >= nr || l.second < 0 || l.second >= no) continue;
        const int a = find(l.first), b = find(nr + l.second);
        if (a != b) parent[(std::size_t)std::max(a, b)] = std::min(a, b);
    }
    struct Cluster {
        double target = 0.0, integral = 0.0, injected = 0.0, shareVolume = 0.0, anyVolume = 0.0;
        bool counted = false, open = false;
    };
    std::vector<Cluster> cl((std::size_t)(nr + no));
    for (int r = 0; r < nr; ++r) {
        const Region& reg = regions[(std::size_t)r];
        Cluster& c = cl[(std::size_t)find(r)];
        c.open = c.open || reg.open;
        c.anyVolume += reg.volume;
        if (reg.volume >= kSpeckCells) c.shareVolume += reg.volume;
    }
    for (int o = 0; o < no; ++o) {
        const Pocket& op = old[(std::size_t)o];
        if (!op.counted) continue;
        Cluster& c = cl[(std::size_t)find(nr + o)];
        c.target += op.target;
        c.integral += op.integral;
        c.counted = true;
    }
    for (const auto& inj : injected) {
        if (inj.first < 0 || inj.first >= nr) continue;
        cl[(std::size_t)find(inj.first)].injected += inj.second;
    }
    pocketOfRegion.assign((std::size_t)nr, -1);
    out.clear();
    const double tau = std::max(1.0e-6, s.tau);
    const double dt = std::max(0.0, s.dt);
    for (int r = 0; r < nr; ++r) {
        const Region& reg = regions[(std::size_t)r];
        const Cluster& c = cl[(std::size_t)find(r)];
        if (c.open || reg.open || reg.cells <= 0 || reg.volume <= 0.0) continue;
        Pocket p;
        p.volume = reg.volume;
        p.cells = reg.cells;
        if (c.counted) {
            // Merging and splitting: the cluster's counted air, shared by
            // volume among its regions of at least kSpeckCells (all of them
            // when none is that large).
            const bool shares = (c.shareVolume > 0.0) ? (reg.volume >= kSpeckCells) : true;
            const double base = (c.shareVolume > 0.0) ? c.shareVolume : c.anyVolume;
            if (shares) {
                const double f = reg.volume / base;
                p.target = (c.target + c.injected) * f;
                p.integral = c.integral * f;
                p.counted = true;
            } else {
                if (reg.volume < kRecordCells) continue;
                p.target = reg.volume;
            }
        } else {
            // A new region (or one linked only to specks): its own volume.
            if (reg.volume < kRecordCells) continue;
            p.target = reg.volume;
            p.counted = (reg.volume >= kSpeckCells);
        }
        p.held = p.counted && (p.target >= s.minCells);
        if (p.held) {
            const double lim = kMaxRelError * std::max(reg.volume, 1.0);
            const double err = std::min(lim, std::max(-lim, p.target - reg.volume));
            const double ilim = kMaxIntegral * std::max(reg.volume, 1.0) / tau;
            p.integral = std::min(ilim, std::max(-ilim, p.integral + err * dt / (4.0 * tau * tau)));
            p.source = (float)((err / tau + p.integral) / (double)reg.cells);
        } else {
            p.integral = 0.0;
        }
        pocketOfRegion[(std::size_t)r] = (int)out.size();
        out.push_back(p);
    }
}

// Step 5 above.  `freeAirCells`: all-air cells outside held pockets.  Returns
// the source (1/s) every free all-air cell receives; with no free air the held
// pockets' sources are shifted to sum to zero and 0 is returned.  An open top
// needs no balance (the caller skips this).
inline float balanceSealedBox(std::vector<Pocket>& pockets, long long freeAirCells) {
    double total = 0.0, heldCells = 0.0;
    for (const Pocket& p : pockets) {
        if (!p.held) continue;
        total += (double)p.source * (double)p.cells;
        heldCells += (double)p.cells;
    }
    if (total == 0.0) return 0.0f;
    if (freeAirCells > 0) return (float)(-total / (double)freeAirCells);
    if (heldCells > 0.0) {
        const float shift = (float)(total / heldCells);
        for (Pocket& p : pockets) if (p.held) p.source -= shift;
    }
    return 0.0f;
}

// Statistics of the held pockets (MACWater3D::Stats): count, measured volume
// and target (cells of volume), largest |volume - target| / target.
struct Summary { int held = 0; double volume = 0.0, target = 0.0, maxError = 0.0; };
inline Summary summarize(const std::vector<Pocket>& pockets) {
    Summary s;
    for (const Pocket& p : pockets) {
        if (!p.held) continue;
        ++s.held;
        s.volume += p.volume;
        s.target += p.target;
        if (p.target > 0.0) s.maxError = std::max(s.maxError, std::fabs(p.volume - p.target) / p.target);
    }
    return s;
}

}  // namespace water3d_pockets
