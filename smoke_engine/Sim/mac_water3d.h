#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "pressure_solver3d.h"
#include "sim_stage_timing.h"
#include "Water3D/water3d_pockets.h"

class MACWater3DBackend;

// -----------------------------------------------------------------------------
// 3D free-surface liquid solver on a staggered MAC grid with APIC/FLIP
// particles.  Two backends share one algorithm: the CPU path in
// Sim/Water3D/*.h and the CUDA path in Sim/Water3D/water3d_cuda_backend.cu.
//
// Per step (both backends, same order):
//   1. particle -> grid (quadratic B-spline, APIC affine term)
//   2. liquid mask from particles (+ optional dilation)
//   3. gravity, implicit viscosity restricted to liquid faces
//   4. MGPCG pressure projection with cut-cell face weights
//   5. velocity extrapolation into air
//   6. grid -> particle (APIC, or PIC/FLIP blend) and RK2 advection
//   7. interior-only reseeding, optional relaxation, density raster
// -----------------------------------------------------------------------------
namespace water3d_sdf { struct V3; }

struct MACWater3D {
    struct Vec3 {
        float x = 0.0f;
        float y = 0.0f;
        float z = 0.0f;
    };

    struct Particle {
        float x = 0.0f;
        float y = 0.0f;
        float z = 0.0f;
        float u = 0.0f;
        float v = 0.0f;
        float w = 0.0f;
        float age = 0.0f;

        // APIC affine velocity matrix rows (u, v, w) in world units.
        float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f;
        float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f;
        float c20 = 0.0f, c21 = 0.0f, c22 = 0.0f;

        // MultiFLIP phase (Params::twoPhase): kPhaseLiquid or kPhaseAir.
        // Single-phase runs only ever hold liquid.
        uint8_t phase = 0;
        uint8_t reserved0 = 0;
        uint16_t reserved1 = 0;
    };

    static constexpr uint8_t kPhaseLiquid = 0;
    static constexpr uint8_t kPhaseAir = 1;

    enum class SliceAxis : int {
        XY = 0,
        XZ = 1,
        YZ = 2,
    };

    enum class DebugField : int {
        Water = 0,
        Pressure = 1,
        Divergence = 2,
        Speed = 3,
        // Two-phase level set (negative in liquid).
        LevelSet = 4,
    };

    // Kept for source compatibility; the solver always runs MGPCG now.
    enum class PressureSolverMode : int {
        Multigrid = 0,
        RBGS = 1,
        Jacobi = 2,
    };

    enum class BackendPreference : int {
        Auto = 0,
        CPU = 1,
        CUDA = 2,
    };

    struct Params {
        // NUMERICAL DEVICE, not physics: liquid particles are deleted at
        // random, i.e. liquid mass is removed (real water does not vanish).
        // The value is the fraction of the liquid particles kept per 20 ms
        // (1 = off, the default); the 20 ms are for the reference box, see
        // referenceBoxSize.  It is applied per step as
        // waterDissipation^(dt / 20 ms), so the result does not depend on
        // the step size; as a rate: MACWater3D::dissipationRate() in 1/s.
        float waterDissipation = 1.0f;
        float gravity = -9.8f;     // m/s^2 along y (physics)
        // NUMERICAL DEVICE: velocity damping rate in 1/s, u *= exp(-rate dt)
        // per step (step-size independent), as set at every box size (0 =
        // off, the default).
        float velDamping = 0.0f;
        // Physical size (2026-11-11).  The box is as large as the caller
        // makes it: dx is the cell size in metres and MACWater3D::boxSize()
        // the length of the longest grid side, solid borders included.  The
        // physics is in SI units at every size (gravity, viscosity,
        // densities, surface tension, source speeds).  The numerical devices
        // are stated in cells, steps or ratios, except these, which carry
        // seconds or metres:
        //   densityRelaxTime, twoPhaseVolumeRefDt                    (s)
        //   the 20 ms that waterDissipation refers to                (s)
        //   flipBlendRefTime                                         (s)
        //   pressureTol                                              (1/s)
        //   the absolute tolerance of the CPU viscosity solve, 1e-6  (m/s)
        //   the coincidence guard of the particle push-apart, 1e-6   (m)
        //   the speed above which the partial-face diagnostics count
        //   a flux, 1e-4 (statistics only)                           (m/s)
        // Their numbers were tuned in a box whose longest side is
        // referenceBoxSize.  In a box L times that size each takes the value
        // that makes a scaled copy of a scene behave the same (dynamic
        // similarity with gravity fixed, i.e. equal Froude number: lengths
        // x L, times and speeds x sqrt(L), rates / sqrt(L)); see
        // MACWater3D::boxLengthScale() and the effective*() values.  In the
        // reference box nothing changes, on any grid.  0 = off: the numbers
        // are used as written at every size (the behaviour before that date).
        float referenceBoxSize = 1.0f;
        // Gravity limit of the time step (MACWater3D::timeStepLimits):
        // dt <= sqrt(gravityStepLimit * dx / |gravity|), so a liquid released
        // from rest falls at most gravityStepLimit / 2 cells in one step
        // (10.1 ms at 1 mm cells with the default 1).  0 = no such limit.
        float gravityStepLimit = 1.0f;
        // Kinematic viscosity in m^2/s (water: 1e-6).  Near-zero values make
        // the implicit solve exit immediately, so this is cheap when unused.
        float viscosity = 1.0e-6f;
        // Where the viscosity solve puts a no-slip wall (2026-11-11).  On
        // (default): the wall is on the cell face, half a cell from the
        // tangential velocity sample next to it, which sees its own mirror
        // image there (second order).  Off (the behaviour before that date):
        // the sample sees the value zero one whole cell away, so the no-slip
        // plane lies half a cell inside the wall and wall friction is
        // under-stated.  Measured with a sloshing wave at nu = 1e-3 m^2/s in
        // a tank 0.125 m wide (Water3DBenchmark --visc-wall-on-face 0|1; wall
        // layer 1.2 / 2.5 cells thick on the 64 / 128 grid): energy decay
        // 0.61-0.68 / 0.85 of the theory for no-slip walls when off,
        // 0.98-1.04 / 1.01-1.02 when on; period 0.934-0.937 / 0.959 of the
        // theory when off, 0.960-0.963 / 0.985-0.989 when on.  On also
        // doubles the small wall friction that water (1e-6) gets in the cell
        // layer next to a wall, which moves water results a little:
        // dam-break front speed by -0.4 to +0.2 %, sloshing loss in that tank
        // 4.6 -> 5.2 % per period on the 64 grid (real water there loses
        // 3.5 % per period at its walls alone, so the direction is physical).
        // Full scorecard of 2026-11-11: 109 of 148 rows pass with it on, 102
        // with it off; the seven rows that change are viscous decay rows.
        bool viscosityWallOnFace = true;
        // Convergence of the viscosity solve (2026-11-11).  On (default):
        // the CUDA backend's weighted Jacobi solve takes as many sweeps as
        // its error bound needs for the given alpha = viscosity dt / dx^2
        // (MACWater3D::viscositySweepCount: every Fourier mode's error at most
        // viscosityRelTol of the change viscosity makes to that mode in the
        // step, or viscosityAbsTol of the velocity, whichever is larger), and
        // never fewer than before; the CPU conjugate-gradient solve may run
        // to viscosityMaxIters iterations to reach its tolerance.  Both are
        // capped at viscosityMaxIters.  Off: both stop at diffuseIters (the
        // behaviour before that date), which under-damps on the GPU when
        // alpha is large (nu = 0.1 m^2/s at 48^3 in a 1 m box: RMS speed
        // 0.44 m/s on the GPU against 0.39 on the CPU) and caps the CPU solve
        // at millimetre cells.  For water (1e-6 m^2/s) the sweep count is
        // the old one: at 48^3 in 1 m (alpha 2e-5) 2 sweeps, at 1 mm cells
        // (alpha 0.01) 5.
        bool viscosityConverge = true;
        float viscosityRelTol = 1.0e-3f;   // of the step's viscous change, per mode
        float viscosityAbsTol = 1.0e-4f;   // of the velocity
        int viscosityMaxIters = 2000;
        // PIC/FLIP blend used only when useAPIC == false (1 = pure FLIP).
        // NUMERICAL DEVICE: the PIC part (1 - blend) pulls each particle's
        // velocity towards the grid's every step, a numerical damping of
        // sub-grid motion.  flipBlend is the fraction of that particle
        // velocity noise kept per flipBlendRefTime seconds; each step uses
        // flipBlend^(dt / flipBlendRefTime) (MACWater3D::flipBlendForStep),
        // so the damping does not depend on the step size.  The reference
        // time is for the reference box (referenceBoxSize) and scales with
        // the box like the other times; 0 = flipBlend per step whatever the
        // step (the behaviour before 2026-11-11).  0.01 s is the tools'
        // step cap: a step of exactly that size uses flipBlend as written.
        float flipBlend = 0.95f;
        float flipBlendRefTime = 0.01f;

        // Zhu & Bridson recommend 8 particles per cell (2x2x2) in 3D.
        int particlesPerCell = 8;
        int borderThickness = 2;
        int maxParticles = 4000000;

        int maskDilations = 0;
        int extrapolationIters = 6;        // layers of air velocity; CFL<1 + 1.5-cell stencil need < 4
        int pressureIters = 200;           // deprecated (no longer used)
        int pressureMGVCycles = 200;       // MGPCG iteration cap
        int pressureMGCoarseIters = 80;
        int diffuseIters = 20;
        int pressureSolverMode = (int)PressureSolverMode::Multigrid;  // deprecated
        // Push-apart iterations for newly seeded particles (one re-binning each).
        int reseedRelaxIters = 1;
        // Interior reseeding (thinning and spawning) runs every this many
        // steps: the density projection keeps the particle density, so the
        // count bands only need an occasional pass, and every pass costs a
        // particle re-sort on the GPU.
        int reseedInterval = 2;

        // Absolute stop criterion on the max residual divergence (1/s, in the
        // reference box, see referenceBoxSize): lets still liquid
        // (warm-started pressure) leave the solve at once.
        // Moving liquid is governed by pressureMGRelativeTol below.
        float pressureTol = 1e-3f;
        float pressureOmega = 1.7f;        // deprecated (no longer used)
        float pressureMGOmega = 1.0f;      // CPU MG smoother; 1.0 keeps the preconditioner symmetric
        // Two repairs of the CPU single-phase pressure solve (2026-11-11,
        // PressureSolver3D::setMGKeepSurface / setFlexibleCG; the CUDA solve
        // and the two-phase solves have their own multigrid and are not
        // affected).  Before them the solve stalled at its iteration cap in
        // some steps of splashing flows and left the step with a large
        // divergence (dam break 48^3: 3 of 90 steps, up to 15 1/s;
        // Martin-Moyce column 100x44x12: 14 of 77 steps, up to 40 1/s).
        //  - pressureMGKeepSurface: a coarse multigrid cell with an air child
        //    is air.  Off: it is fluid as soon as one child is, the air layer
        //    around a liquid region whose box has even dimensions vanishes on
        //    the coarse levels, and they become singular.
        //  - pressureFlexibleCG: the conjugate-gradient update that stays
        //    valid for the V-cycle, which is not a symmetric operator.  Off:
        //    the standard update, whose step length can decay to zero.
        bool pressureMGKeepSurface = true;
        bool pressureFlexibleCG = true;
        float pressureMGRelativeTol = 1.0e-5f;
        float diffuseOmega = 0.8f;
        float reseedRelaxStrength = 0.45f;

        // Open top = outflow: the top boundary is a free surface in the
        // pressure solve and particles that cross it leave the domain
        // (counted in Stats::particlesLeftDomain).  Closed = ceiling wall.
        bool openTop = false;
        bool useAPIC = true;
        // Free-slip walls: faces running along a solid wall carry the
        // extrapolated fluid velocity (see water3d_internal::classifyFace).
        // Off = the old one-cell no-slip layer (liquid sticks to walls).
        bool freeSlipWalls = true;
        // Ghost-fluid free surface: sub-cell surface position in the pressure
        // solve (water3d_common.h, ghostFluidTheta).  Off = p = 0 at the air
        // cell centre (first order; a settled pool keeps boiling).
        bool ghostFluidSurface = true;

        // Density projection (velocity form of the implicit density
        // projection, Kugelstadt et al. 2021): the particle number density per
        // cell is relaxed back to particlesPerCell through a divergence source
        // in the pressure solve.  Keeps the liquid volume equal to the
        // injected volume: PIC/FLIP particle clustering and sources inside
        // existing liquid raise the level instead of compressing the liquid.
        bool densityProjection = true;
        float densityRelaxTime = 0.08f;   // s in the reference box (referenceBoxSize); the error decays with this time constant (floored at 4 dt)
        float densityDeadBand = 0.10f;    // relative error ignored (particle count noise)
        float densityMaxError = 1.0f;     // clamp of the relative error fed to the solve

        // MultiFLIP two-phase mode (Boyd & Bridson 2012, Water3D/water3d_twophase.h):
        // the air is a second incompressible fluid with its own particles and
        // velocity field, the liquid surface is a level set built from both
        // particle sets and one pressure solve covers the whole box with a
        // ghost-fluid density jump at the interface.  Trapped air, bubbles,
        // gulping and buoyancy follow.  Both backends (the CUDA path in
        // Water3D/water3d_cuda_twophase.cuh).
        bool twoPhase = false;
        float liquidDensity = 1000.0f;        // kg/m^3
        float airDensity = 1.2f;              // kg/m^3 (paper: 1.2041)
        float surfaceTension = 0.0f;          // N/m, pressure jump sigma*kappa (water: 0.073)
        float twoPhaseParticleRadius = 0.36f; // r_s in cells: particle sphere radius of the level set and bump distance
        float twoPhaseEscapeRadius = 1.1f;    // r_e in cells: wrong-side particles beyond it become droplets / bubbles
        bool twoPhaseBumping = true;          // push particles out of the +-r_s band around the interface
        // Radius in cells of the sphere carved into the projection's level set
        // around an escaped particle (0 = the escape radius r_e, the rule
        // before 2026-11-05).  A particle stands for 1 / particlesPerCell of
        // a cell; a sphere of radius r_e = 1.1 cells holds 5.6 cells, 45
        // times that.  The air of a bubble a few cells across escapes almost
        // entirely (small features are not bumped), and the carved union
        // then made the bubble several times too large for the projection:
        // at 48^3 a bubble of 2.4 cells radius displaced 4.9 times its
        // volume (liquid level-set volume 0.7 % under its target) and its
        // rise put 3 J into the liquid against 1.5 J of buoyant energy.
        // With the particle radius r_s a dense cluster of escaped air is
        // carved to its own extent, like the liquid's surface around its
        // particles, and a lone particle hardly registers (0.2 cells).
        float twoPhaseCarveRadius = 0.36f;
        // Global liquid volume control (paper 3.5): the level-set volume is
        // relaxed to the injected volume through a uniform divergence source in
        // all-liquid cells (opposite sign in all-air cells); gain k_P * dt.
        // Off by default since 2026-11-05.  The liquid is conserved particle
        // by particle here and the density projection keeps its density, so
        // the controller has no drift left to remove (level-set volume within
        // 0.2 % over 4 s of sloshing at 64^3 without it); what it does react
        // to is the level set's representation of a bubble (escaped air is
        // carved as spheres of radius r_e), by inflating and deflating the
        // whole pool: three-run ensembles of the nozzle train at 64^3 peak at
        // 5.7-8.8 J of liquid kinetic energy with it and 2.1-3.4 J without
        // (the three bubbles release 4.6 J), and before the fixes of that
        // date it traded +46 / -52 W of pressure work with the density
        // projection in a 32^3 pool whose wave held 3 J.
        bool twoPhaseVolumeControl = false;
        float twoPhaseVolumeGain = 1.15f;
        // Reference time of the controller (s in the reference box, see
        // referenceBoxSize; 0 = the current step): gain and
        // the 10 %-per-step clamp apply per max(dt, twoPhaseVolumeRefDt).  The
        // paper's k_P = 2.3 / (2 dt) assumes a fixed step; when the CFL step
        // shrinks 50x at a bursting bubble the same rule asks for the whole
        // volume error within one tiny step, i.e. tens of m/s of heave, and
        // the carving around escaped particles (which lowers the level-set
        // volume) closes a loop that ended in 100-1000 m/s jets and a pinned
        // time step (nozzle and bubble scenes, 2026-11-04).  With the reference
        // time the correction per step scales with dt instead.
        float twoPhaseVolumeRefDt = 1.0f / 60.0f;
        // Air speed cap (m/s, 0 = off, experimental): the air field and the
        // air particles are clamped to it after the projection (CPU path only
        // so far).  Off by default: at the 90^3 bubble burst the liquid itself
        // reaches 1000 m/s with or without the cap (the time step pins at its
        // floor and the volume controller's 1/dt gain asks for a one-step
        // volume correction), and where the cap bites it leaves a large local
        // divergence that the next solve has to absorb.
        float twoPhaseAirMaxSpeed = 0.0f;
        // Liquid-defined interface (2026-11-05).  The paper places the interface
        // midway between the two particle sets, phi = (phi_L - phi_A) / 2.
        // The air particles next to the surface do not track it the way the
        // liquid's do (they are massless markers in a shearing flow: the gap
        // to the liquid opens over a falling surface and closes over a rising
        // one), and half of that error went into the interface position: a
        // sloshing wave gained energy at a relative rate of about 3.6 dx per
        // second (decay test: kinetic-energy envelope +7 % in 3 s at 64^3,
        // where single phase loses 9 %), with or without bumping, the
        // density projection, reseeding or the volume controller.  On: the
        // interface is the liquid's own particle surface, phi = phi_L (the
        // union of spheres of radius r_s around the liquid particles),
        // wherever the air's spheres do not reach into it: the air next to a
        // free surface is kept r_s outside by the bumping, so there the air
        // particles only say where the air is, and seeding or losing them
        // cannot move the surface.  Where the two sphere unions overlap (the
        // wall of a small bubble, mixed cells) the overlap is shared midway,
        // phi = phi_L - phi_A there, so a bubble a few cells across keeps its
        // volume and its air (the liquid alone would claim every mixed cell
        // and the bubble would dissolve into escaped particles).  The liquid
        // is bumped only when it is on the wrong side of that surface: it
        // sits r_s inside a surface it defines itself, and bumping it off
        // its own band would move the surface inwards every step.
        // Off: the paper's rule everywhere.
        bool twoPhaseLiquidInterface = true;
        // The liquid carries every face of its own cells (2026-11-05).  The
        // paper's divergence weighs the two velocity fields by the liquid
        // area fraction of the face (eq. 13/14).  For a face between a liquid
        // and an air cell centre that fraction is 0 whenever the interface
        // lies below the face, so the flux through the top face of the top
        // liquid cell was the air field's and the liquid field there was only
        // an extrapolation from below: the liquid field was not divergence-
        // free in its own top cells, the surface layer compacted (particle
        // density under the surface +20-30 % within seconds, level-set volume
        // -0.27 %/s in a sloshing 64^3 pool once the surface is the liquid's)
        // and the momentum of a face whose inertia rho_hat is almost all
        // liquid started from the velocity of massless air particles.  On:
        // every face that touches a liquid cell centre (theta > 0) is carried
        // by the liquid field, like the single-phase solver; the area
        // fraction stays on faces between two air cells (liquid slivers).
        // Off: the paper's fractions everywhere.  Meant to be used with
        // twoPhaseLiquidInterface (with the midway interface it made the
        // sloshing growth worse: +11 % in 3 s).
        bool twoPhaseLiquidFaces = true;
        // Projection coefficients per phase (2026-11-05).  The paper updates
        // both velocity fields of a face with the same gradient scaled by
        // 1 / rho_hat, where rho_hat follows the interface position on the
        // segment between the two pressure samples.  That is right on faces
        // the interface crosses (the normal velocity is continuous), but on a
        // face whose two cell centres both lie in the air while part of its
        // area is liquid (a face running along the interface on its air side)
        // rho_hat is the air density: the liquid part was accelerated 833
        // times too much by the air's tangential pressure gradient, and it
        // received no gravity because neither cell is liquid.  Liquid next
        // to a moving air pocket was dragged with the air and levitated: in
        // the nozzle scene at 48^3 the liquid gained about 9 J while a
        // bubble with 1.5 J of buoyant energy was still rising.  On: the
        // liquid part of such a face takes the liquid's own coefficient
        // (1 / rho_L) and gravity, the air part keeps 1 / rho_A, and the
        // solver weight is the area-weighted sum of the two, so the
        // combined flux stays consistent.  Off: the paper's rule.
        bool twoPhasePhaseCoefficients = true;
        // The air refill may create liquid particles from the sign of phi in
        // cells that hold no liquid particle (the paper's reseeding rule).
        // With the liquid count pinned to the injected mass every particle
        // created near the surface is paid for by one thinned in the
        // interior: mass moved upwards for free (10-30 W of potential energy
        // in a 48^3 pool, against a wave energy of 3 J), an interior left
        // rarefied, and the density projection and the volume controller
        // working against each other to repair it.  Off (default): the
        // refill creates air only; the liquid is conserved particle by
        // particle and holes in it close through the density projection.
        bool twoPhaseRefillLiquid = false;
        // Clearance of the air refill in cells beyond the +-r_s band (2026-11-05):
        // a new air particle is only placed where phi >= r_s + this many cells.
        // The interface sits midway between the nearest liquid and the nearest
        // air particle, so an air particle seeded at the edge of the band, in
        // a gap the existing air had left, moved the interface towards the
        // liquid, whose particles were then bumped inwards: the level-set
        // liquid volume drained at 0.7 %/s in a sloshing 32^3 pool (the
        // paper's symmetric refill hid this by creating liquid on the other
        // side, the volume controller by inflating the bulk).  With the
        // clearance the layer next to the interface is populated by advected
        // air only.  0 = the old rule.
        float twoPhaseRefillClearance = 1.0f;
        // Closed air pockets keep their volume (2026-11-11; Water3D/
        // water3d_pockets.h).  Every air region that is not connected to the
        // atmosphere keeps a target volume (merging adds targets, splitting
        // shares them by measured volume, air injected into a pocket adds to
        // it, reaching the atmosphere drops it), and a uniform divergence
        // source in its air cells relaxes its level-set volume to the target
        // (Kim, Liu, Llamas, Jiao and Rossignac 2007, the volume control
        // method).  A numerical device that enforces a physical fact: the
        // particle-defined surface carries the liquid into a deforming pocket
        // (a bubble of 5 cells radius lost 11 % of its volume in 0.1 s and
        // 35 % in 0.33 s before any piece separated) and nothing else holds a
        // pocket's volume.  Off: the behaviour before that date.
        //  - twoPhasePocketRelaxTime: s in the reference box (referenceBoxSize),
        //    floored at 2 dt: the time constant of the volume error.
        //  - twoPhasePocketMinCells: smallest pocket held, in cells of volume
        //    (32: a sphere of 2 cells radius); smaller ones are followed but
        //    left to the plan's sub-grid bubbles.
        bool twoPhasePocketVolume = true;
        float twoPhasePocketRelaxTime = 0.02f;
        float twoPhasePocketMinCells = 32.0f;
        // Nozzle emitters (plan row 5, 2026-11-18): the divergence source of
        // an inflow face counts only the part of the face the opening covers
        // (its open fraction; the rest is the nozzle's lip), so the grid
        // receives the flow rate (1.000 Q; whole faces: 1.19-1.55 Q at 8 and
        // 5 cells across).  Cost: the stream's rim cells move at the face
        // mean, exit speed 0.984-0.986 U (plug, 4-8 cells per radius; whole
        // faces 0.995-1.005).  Off: the whole faces of row 4.
        bool emitterCoveredInflow = true;
        // Pressure solver of the two-phase system, both in double precision
        // (float arithmetic cannot resolve the air rows, whose weights of
        // about 833 multiply nearly equal pressures).  true: multigrid-
        // preconditioned CG with Galerkin-coarsened face weights
        // (MACWater3D::solveTwoPhasePressureMG; the float MGPCG of the
        // single-phase path diverges on the 833:1 jump).  false: Jacobi-
        // preconditioned CG (solveTwoPhasePressureDouble).  twoPhasePCGIters
        // caps the CG iterations of either.
        bool twoPhaseUseMultigrid = true;
        int twoPhasePCGIters = 4000;
    };

    struct SliceData {
        int width = 0;
        int height = 0;
        std::vector<float> values;
        std::vector<uint8_t> solid;
    };

    struct Stats {
        bool cudaEnabled = false;
        bool backendReady = false;
        int nx = 0;
        int ny = 0;
        int nz = 0;
        int particleCount = 0;
        int liquidCells = 0;
        float maxSpeed = 0.0f;
        // Root-mean-square particle speed: the rest-state measure (maxSpeed is
        // dominated by a few droplets and extrapolated air faces).
        float rmsParticleSpeed = 0.0f;
        // RMS of the grid velocity on faces next to liquid: coherent motion.
        // Particle RMS far above it means sub-grid noise carried by particles.
        float rmsGridSpeed = 0.0f;
        float maxDivergence = 0.0f;
        float preProjectionMaxDivergence = 0.0f;
        float postProjectionMaxDivergence = 0.0f;
        // Largest relative particle-density excess (rho/rho0 - 1) over liquid
        // cells before the last pressure solve; the density projection drives
        // it towards the dead band.
        float maxDensityError = 0.0f;
        // Mean relative density error over interior liquid cells (signed):
        // positive = compressed, the level sits below the injected volume.
        float meanDensityError = 0.0f;
        // Particles that left through the open top since the last reset
        // (outflow); zero with a closed top.
        int particlesLeftDomain = 0;
        // Reseeding activity of the last step (interior cells only).
        int particlesReseeded = 0;
        int particlesThinned = 0;
        float dt = 0.0f;
        float lastStepMs = 0.0f;
        float pressureMs = 0.0f;
        int pressureIters = 0;
        float targetMass = 0.0f;
        float desiredMass = -1.0f;
        std::size_t bytesAllocated = 0;
        const char* backendName = "CPU MAC 3D";
        SimStageTimings timings;
        int nearClosedFaceFluxCount = 0;
        float maxNearClosedFaceFlux = 0.0f;
        int midOpenFaceFluxCount = 0;
        float maxMidOpenFaceFlux = 0.0f;
        int particlesNearWallCount = 0;
        int particlesInsideWallCount = 0;
        int pressureOpenFaceCount = 0;
        int pressureBlockedFaceCount = 0;
        int pressureWeightedFaceCount = 0;
        int pressureActiveCellCount = 0;
        int pressureComponentCount = 0;
        int pressureNeighborLinkCount = 0;
        int pressureDirichletFaceCount = 0;
        float minFaceOpen = 1.0f;
        int faceOpenCountLt099 = 0;
        int faceOpenCountLt050 = 0;
        int faceOpenCountClosed = 0;
        // Pressure residual (max |r|, in divergence/dt units) at the end of
        // the last solve, and the fraction of free device memory in use.
        float pressureResidual = 0.0f;
        float deviceMemoryFraction = 0.0f;
        // Two-phase mode (Params::twoPhase): particle counts per phase, the RMS
        // speed of the air particles (rmsParticleSpeed is liquid only), the
        // liquid volume implied by the level set against the injected volume,
        // and the bumping / escaped-particle activity of the last step.
        bool twoPhaseActive = false;
        int liquidParticleCount = 0;
        int airParticleCount = 0;
        float rmsAirSpeed = 0.0f;
        float liquidVolume = 0.0f;
        float liquidVolumeTarget = 0.0f;
        int particlesBumped = 0;
        int particlesEscaped = 0;
        int airParticlesSeeded = 0;
        // Liquid particles the air refill created from the sign of phi in
        // cells that held no liquid particle (two-phase reseeding).
        int liquidSpawnedFromPhi = 0;
        // Closed air pockets held this step (Params::twoPhasePocketVolume):
        // count, their level-set volume and target volume (m^3, from the
        // projection's level set, i.e. the start of the step) and the largest
        // relative error |volume - target| / target among them.
        int airPocketCount = 0;
        float airPocketVolume = 0.0f;
        float airPocketTarget = 0.0f;
        float airPocketMaxError = 0.0f;
        // Time of the pocket labelling and bookkeeping in the last step (ms;
        // on CUDA the labelling kernels' device time plus the host's part).
        float airPocketMs = 0.0f;
        // Mechanical energy of the particles in joules, both modes and both
        // backends: a particle carries density * dx^3 / particlesPerCell;
        // kinetic = sum m |v|^2 / 2, potential = sum m |g| y (height above
        // y = 0).  The air terms are zero in single phase.  On the CPU the
        // sums are taken at the end of the step; on CUDA in the transfer
        // pass (after the advection, before the step's reseeding).
        // maxLiquidHeight is the highest liquid particle (m).
        double kineticEnergyLiquid = 0.0;
        double potentialEnergyLiquid = 0.0;
        double kineticEnergyAir = 0.0;
        double potentialEnergyAir = 0.0;
        float maxLiquidHeight = 0.0f;
        // Two-phase: potential energy of the liquid from the level set
        // (liquidDensity |g| sum of cell fraction * y * dx^3 with the linear
        // cell fraction of the volume controller), independent of the
        // particle density; taken from the projection's level set, i.e. the
        // positions at the start of the step.
        double potentialEnergyLevelSet = 0.0;
        double mechanicalEnergy() const {
            return kineticEnergyLiquid + potentialEnergyLiquid + kineticEnergyAir + potentialEnergyAir;
        }
    };

    // Particle energy sums (J), see Stats.
    struct ParticleEnergy {
        double kineticLiquid = 0.0, potentialLiquid = 0.0;
        double kineticAir = 0.0, potentialAir = 0.0;
        float maxLiquidY = 0.0f;
        double liquid() const { return kineticLiquid + potentialLiquid; }
        double air() const { return kineticAir + potentialAir; }
        double total() const { return liquid() + air(); }
    };
    ParticleEnergy particleEnergy() const;

    // Energy audit of the CPU two-phase step (energyAuditEnabled; the
    // compare tool's --audit 1): the change of the particles' mechanical
    // energy across each stage that is not part of the transport itself,
    // in joules, accumulated until the caller clears it.
    //   relax       push-apart of freshly seeded particles (positions only)
    //   bump        bumping to the +-r_s isocontour (positions only)
    //   dynamics    transfer, forces, projection, transfer back, advection:
    //               the energy change of the step proper; it contains the
    //               two source terms below
    //   sourceVolume / sourceDensity   pressure work of the divergence
    //               sources (dt * sum p * source * dx^3): the global volume
    //               controller and the density projection (each with its
    //               compensation in the air cells of a sealed box)
    //   reseedLiquid   interior thinning and refill of the liquid
    //   reseedAir      air thinning and refill
    //   liquidFromPhi  liquid particles created by the air refill
    //   dissipation    particles removed by Params::waterDissipation
    struct EnergyAudit {
        double relax = 0.0, bump = 0.0, dynamics = 0.0;
        double sourceVolume = 0.0, sourceDensity = 0.0;
        double sourcePocket = 0.0;   // closed air pockets (Params::twoPhasePocketVolume) and their balance
        double sourceEmitter = 0.0;  // the emitters' inflow sources (taken out of sourceDensity)
        double reseedLiquid = 0.0, reseedAir = 0.0, liquidFromPhi = 0.0, dissipation = 0.0;
        // The liquid particles' share of the same stages (2026-11-19); `dynamics` split into the transfer
        // back to the particles (kinetic energy: forces, projection, transfer loss) and the advection with
        // the push out of solids (potential energy, and the kinetic energy the push removes).
        double relaxLiquid = 0.0, bumpLiquid = 0.0, g2pLiquid = 0.0, advectLiquid = 0.0, reseedLiquidLiquid = 0.0;
        int steps = 0;
    };
    bool energyAuditEnabled = false;
    EnergyAudit energyAudit;

    int nx = 0;
    int ny = 0;
    int nz = 0;
    float dx = 1.0f;
    float dt = 0.02f;

    Params params;
    Stats lastStats;

    PressureSolver3D pressurePoisson;

    std::vector<float> u;
    std::vector<float> v;
    std::vector<float> w;

    // Two-phase mode: the air velocity field (same lattices as u, v, w), the
    // level set at the cell centres (negative in liquid; phiProj is the copy
    // carved around escaped particles that the projection uses) and the
    // interface curvature.  Empty in single-phase runs.
    std::vector<float> uA;
    std::vector<float> vA;
    std::vector<float> wA;
    std::vector<float> phi;
    std::vector<float> phiProj;
    std::vector<float> kappa;

    // p / liquidDensity in m^2/s^2 (pressureToPascal() gives Pa).
    std::vector<float> pressure;
    std::vector<float> rhs;
    std::vector<float> water;
    std::vector<float> divergence;
    std::vector<float> speed;
    bool derivedFieldsDirty = true;

    std::vector<uint8_t> liquid;
    std::vector<uint8_t> solid;
    bool topologyDirty = true;
    float lastPressureSolveMs = 0.0f;
    int lastPressureIterations = 0;
    float lastPressureResidual = 0.0f;

    std::vector<Particle> particles;

    float targetMass = 0.0f;
    float desiredMass = -1.0f;
    int particlesLeftDomain = 0;   // outflow through the open top since the last reset
    int reseededLastStep = 0;      // particles spawned / deleted by the last reseeding pass
    int thinnedLastStep = 0;

    int stepCounter = 0;
    BackendPreference backendPreference = BackendPreference::Auto;

    // Closed air pockets (Params::twoPhasePocketVolume, Water3D/water3d_pockets.h),
    // kept on the host for both backends: the pockets followed at the last
    // step (index = id), the CPU path's per-cell pocket codes, and the air
    // injected since the last step (addAirSourceSphere: the cell of the
    // sphere's centre and the liquid volume it replaced, in cells), which the
    // next step adds to the target of the pocket it went into.
    struct AirInjection {
        int cell = -1;
        double volume = 0.0;
    };
    std::vector<water3d_pockets::Pocket> airPockets;
    std::vector<int> airPocketCell;
    std::vector<AirInjection> airPocketInjections;
    // Forget the followed pockets: the next step starts every pocket from its
    // measured volume (reset, backend switch, the switch turned on).
    void resetAirPockets() { airPockets.clear(); airPocketCell.clear(); airPocketInjections.clear(); airPocketsFresh = true; }
    bool airPocketsFresh = true;   // the per-cell codes of the last step are not valid

    MACWater3D(int NX, int NY, int NZ, float DX, float DT);
    ~MACWater3D();

    void reset();
    void reset(int NX, int NY, int NZ, float DX, float DT);
    void setDt(float newDt) { dt = newDt; lastStats.dt = dt; }

    // ---- Physical size (Params::referenceBoxSize) ----
    // Length in metres of the longest side of the grid, solid borders included.
    float boxSize() const { return dx * (float)std::max({nx, ny, nz, 1}); }
    // L = boxSize() / Params::referenceBoxSize, read to five significant
    // digits so that the float rounding of dx = box / cells does not leak
    // into the constants (a 1 m box is exactly the reference box on any
    // grid); 1 when the scaling is off.
    float boxLengthScale() const;
    // sqrt(L): the factor on the times and speeds of a scaled copy.
    float boxTimeScale() const { return std::sqrt(boxLengthScale()); }
    // The constants that carry units, as the solver uses them in this box.
    float effectiveDensityRelaxTime() const { return params.densityRelaxTime * boxTimeScale(); }        // s
    float effectiveVolumeRefDt() const { return params.twoPhaseVolumeRefDt * boxTimeScale(); }          // s
    float effectivePocketRelaxTime() const { return std::max(0.0f, params.twoPhasePocketRelaxTime) * boxTimeScale(); }  // s
    // Time constant of the closed-pocket constraint at the step `stepDt`:
    // the scaled relaxation time, at least two steps.
    float pocketRelaxTimeForStep(float stepDt) const { return std::max(effectivePocketRelaxTime(), 2.0f * std::max(0.0f, stepDt)); }
    float effectivePressureTol() const { return std::max(0.0f, params.pressureTol) / boxTimeScale(); }  // 1/s
    float effectiveViscosityTolerance() const { return 1.0e-6f * boxTimeScale(); }                      // m/s
    float effectiveDissipationRefTime() const { return 0.02f * boxTimeScale(); }                        // s
    float effectiveDiagnosticSpeed() const { return 1.0e-4f * boxTimeScale(); }                         // m/s
    float effectiveCoincidenceDistSq() const { const float L = boxLengthScale(); return 1.0e-12f * L * L; }  // m^2
    float effectiveFlipBlendRefTime() const { return std::max(0.0f, params.flipBlendRefTime) * boxTimeScale(); }  // s
    // The PIC/FLIP blend one step of length `stepDt` uses (Params::flipBlend).
    float flipBlendForStep(float stepDt) const;
    // Params::waterDissipation as a removal rate of liquid particles, 1/s
    // (0 = off): the fraction kept after t seconds is exp(-rate t).
    float dissipationRate() const;

    // ---- Units of the state (2026-11-11) ----
    // The pressure field (`pressure`, the slices, Stats::pressureResidual's
    // solve) holds p / liquidDensity in m^2/s^2 on both backends and in both
    // modes (the velocity update is u -= dt/dx * grad, the two-phase weights
    // are normalised by the liquid density).  Pressure in pascals = this
    // factor times the field; in two-phase runs of a sealed box the field
    // carries an arbitrary constant (the gauge), so only differences are
    // physical there.
    float pressureToPascal() const { return params.liquidDensity; }   // kg/m^3
    // Volume (m^3) and mass (kg) one liquid particle stands for.
    double particleVolume() const { return (double)dx * dx * dx / (double)std::max(1, params.particlesPerCell); }
    double particleMass() const { return (double)params.liquidDensity * particleVolume(); }
    // Liquid particles of the last step (Stats; liquid only in two-phase).
    int liquidParticleCountNow() const {
        return lastStats.twoPhaseActive ? lastStats.liquidParticleCount : lastStats.particleCount;
    }

    // ---- The tank in metres (2026-11-11) ----
    // The grid is the tank's interior plus the solid border on every side
    // (none on top when the top is open).  Tank coordinates are metres from
    // the inner corner of the walls; grid coordinates are metres from the
    // outer corner of the grid: grid = tank + tankOrigin().
    int effectiveBorderThickness() const;
    Vec3 tankOrigin() const;     // m, the inner wall corner in grid coordinates
    Vec3 tankInterior() const;   // m, width x height x depth inside the walls
    // The grid that holds a tank of the given inner size (m) at the given
    // cell size (m): cells = round(size / cellSize) plus the borders, so the
    // same tank run at two cell sizes has the same interior (to within the
    // rounding to whole cells, which `interior` reports).
    struct TankGrid {
        int nx = 0, ny = 0, nz = 0;
        float dx = 0.0f;
        Vec3 interior;
    };
    static TankGrid gridForTank(float width, float height, float depth, float cellSize,
                                int borderThickness, bool openTop);

    // ---- Viscosity solve (Params::viscosityConverge) ----
    // Weighted Jacobi sweeps the CUDA backend takes for alpha = nu dt / dx^2:
    // the bound of the error in every Fourier mode of the interior operator
    // (Jacobi factor 1 - omega (1 + alpha mu) / (1 + 6 alpha) for the mode
    // whose Laplacian eigenvalue is -mu / dx^2, mu in (0, 12]; initial error
    // alpha mu / (1 + alpha mu) of the mode's velocity), see Params.
    static int viscositySweepCount(const Params& p, float alpha);

    // ---- One units record (2026-11-11) ----
    // Every physical parameter of the run with its unit and value, the grid,
    // cell size, tank size, the time step rule and the effective values of
    // the scaled constants, as "key = value unit  # note" lines.  The tools
    // print it (--units-record; the benchmark in its header) and the offline
    // bake writes it as units.txt next to its frames, so a dataset frame can
    // be traced to its physical parameters.  The step fields are the
    // caller's (0 = not given).
    struct UnitsContext {
        float dtCap = 0.0f;     // s
        float cfl = 0.0f;       // cells per step
        float dtFloor = 0.0f;   // s
        float fixedDt = 0.0f;   // s, a caller that steps with a fixed dt (the bake)
        const char* caller = "";
    };
    std::string unitsRecord(const UnitsContext& ctx) const;
    std::string unitsRecord() const { return unitsRecord(UnitsContext{}); }

    // ---- The time step rule, in one place ----
    // Every caller that picks the step from the state of the flow (the
    // viewer, tools/water3d_backend_compare.cpp, tools/water3d_benchmark.cpp)
    // takes it from here, so a later limit (surface tension) has one home.
    //   cap           the caller's largest step (s)
    //   cellCrossing  cfl * dx / max speed: nothing crosses more than `cfl`
    //                 cells in a step; and min(cfl, kEmitterMaxCfl) dx / peak
    //                 speed of every nozzle stream on within the next cap
    //                 (the stream must leave its opening at most one cell per
    //                 step, see EmitterStatus; the speed the flow has reached
    //                 says nothing about a nozzle that has just been opened)
    //   gravity       sqrt(Params::gravityStepLimit * dx / |gravity|): what
    //                 gravity adds in one step stays within the same bound
    //                 while the liquid is still slow (a release from rest,
    //                 where the cell-crossing limit sees no speed yet)
    // dt is the smallest of the three and never below dtFloor (a caller's
    // device against a stalled run; it overrides the limits when it binds).
    enum class StepLimit : int { Cap = 0, CellCrossing = 1, Gravity = 2, Floor = 3, Emitter = 4 };
    struct TimeStepLimits {
        float dt = 0.0f;
        float cap = 0.0f;
        float cellCrossing = 0.0f;   // includes `emitter`
        float gravity = 0.0f;
        // min(cfl, kEmitterMaxCfl) dx / the fastest active nozzle stream's
        // peak speed (infinite: none, or cfl <= 0).  Part of cellCrossing, so
        // a caller that takes cellCrossing gets it; binding Emitter when it is
        // the limit that sets dt.
        float emitter = 0.0f;
        StepLimit binding = StepLimit::Cap;
    };
    TimeStepLimits timeStepLimits(float dtCap, float cfl, float maxSpeed, float dtFloor = 0.0f) const;
    static const char* stepLimitName(StepLimit limit);
    // The gravity limit for a given cell size (what TimeStepLimits::gravity
    // holds), for callers that have no solver of that size yet; infinite
    // when the limit is off or there is no gravity.
    static float gravityTimeStep(float cellSize, float gravity, float gravityStepLimit);
    void setParams(const Params& newParams);
    void setBackendPreference(BackendPreference newPreference);
    BackendPreference backendPreferenceMode() const { return backendPreference; }
    bool isCudaAvailable() const;
    void step();

    void addWaterSourceSphere(const Vec3& center, float radius, const Vec3& velocity);

    // Two-phase air injection (Params::twoPhase): the liquid particles inside
    // the sphere are dropped and every non-solid cell whose centre lies in the
    // sphere is topped up to particlesPerCell air particles moving with
    // `velocity`.  Inside the liquid this carves a bubble; a held brush or a
    // call every step is a nozzle.  No-op in single phase.
    void addAirSourceSphere(const Vec3& center, float radius, const Vec3& velocity);

    // Particle-direct injection: push N particles at exact (sub-cell) positions
    // with the given velocity, marking the containing cells as liquid.  Used by
    // the column emitter in pipe_fluid_engine.  Positions/velocities are in
    // world units; particles outside the grid or in solid cells are skipped.
    void addParticlesDirect(const std::vector<Vec3>& positions,
                            const std::vector<Vec3>& velocities);

    // ---- Nozzle emitters (plan row 4, 2026-11-12; Water3D/water3d_emitter.h) ----
    // A tap, bottle mouth or pipe end described in real units: the opening's
    // shape, size, centre and direction in tank coordinates (metres from the
    // inner wall corner, any direction), a flow rate in m^3/s (or a mean
    // speed), a velocity profile, a start and stop time, liquid or air.  Both
    // backends, single- and two-phase (air only in two-phase).
    //  - Exact flow rate (bookkeeping, not topping cells up): each step the
    //    emitter owes Q x (the part of the step it is on); that volume is
    //    turned into particles of particleVolume() and the fraction left over
    //    carries to the next step, so the delivered volume is Q t to within
    //    one particle at any step and cell size.
    //  - The particles are placed where the stream would be at the end of the
    //    step: the slab swept behind the opening, each with its own emission
    //    time inside the step (no pulses), speed and APIC gradient from the
    //    profile, gravity during the flight.
    //  - Inflow boundary (inflowBoundary): a solid nozzle body behind the
    //    opening whose front cell faces carry the stream's velocity (the
    //    profile's mean over the part of each face the opening covers: the
    //    grid counts a partly filled rim cell as full, like every liquid cell)
    //    and a matching divergence source in the cells in front, so the
    //    pressure solve sees the inflow and neither squashes nor speeds up the
    //    stream at the exit.  Optionally a short pipe wall around the stream.
    //    Limits (measured, IMPLEMENTATION_STATUS.md "Emitters"): a falling
    //    stream loses about one cell of fall at the exit (-0.8 % speed at 4
    //    cells per radius, -0.5 % at 8, Froude 3.5); a parabolic profile's core
    //    is compressed at the exit (+5 % momentum flux at 8 cells per radius).
    //  - Velocity profiles, all with the same flow rate: plug; parabolic
    //    (laminar: circle centre = 2 x mean, slot = plane Poiseuille 1.5 x mean,
    //    rectangle = the duct series solution); power law 1/7 (turbulent pipe:
    //    circle 1.22 x mean, slot 1.14).
    // Rules: blocked openings (a solid in front, the particle cap) deliver
    // nothing for the blocked part and report it (EmitterReport::blocked);
    // a submerged opening still delivers Q (the pump keeps pushing; the
    // divergence source makes room); in a sealed two-phase box the displaced
    // air leaves through the free air (the sealed balance acts as a vent).
    enum class EmitterShape : int { Circle = 0, Rectangle = 1, Slot = 2 };
    enum class EmitterProfile : int { Plug = 0, Parabolic = 1, PowerLaw7 = 2 };
    struct EmitterSpec {
        bool enabled = true;             // off: no flow (the nozzle body stays)
        bool air = false;                // true: an air nozzle (two-phase only)
        EmitterShape shape = EmitterShape::Circle;
        EmitterProfile profile = EmitterProfile::Plug;
        Vec3 center;                     // m, tank coordinates, centre of the opening
        Vec3 direction{0.0f, -1.0f, 0.0f};   // flow direction (normalised on use)
        Vec3 widthAxis{1.0f, 0.0f, 0.0f};    // in-plane direction of `width` (rectangle, slot)
        float diameter = 0.008f;         // m (circle)
        float width = 0.010f;            // m (rectangle, slot: the long side)
        float height = 0.002f;           // m (rectangle; slot: the gap)
        float flowRate = 5.0e-5f;        // m^3/s; <= 0: given by meanSpeed instead
        float meanSpeed = 0.0f;          // m/s, used when flowRate <= 0
        float startTime = 0.0f;          // s of simulated time since reset
        float stopTime = -1.0f;          // s; < 0: never stops
        bool inflowBoundary = true;      // nozzle body, prescribed inflow faces, divergence source
        float pipeLength = 0.0f;         // m of solid pipe wall around the stream ahead of the opening (0 = none)
        int bodyCells = 2;               // depth of the solid nozzle body behind the opening, cells
    };
    // What the solver does with a nozzle it cannot represent (2026-11-12,
    // measured, IMPLEMENTATION_STATUS.md "Emitters"); it never changes the
    // geometry it was given and says what it did in EmitterReport::status:
    //  - An opening under kEmitterMinCellsAcross cells across (its narrowest
    //    side: the diameter, or the smaller of width and height) is refused:
    //    no body, no faces, status TooSmall.  Measured under water at 1 and
    //    3 m/s: exit speed 0.91-0.92 U at 2 cells, 0.95 at 4, 0.98 at 8, but
    //    0.79-0.83 U at 1.5 cells, 0.73 at 1, 0.53 at 0.5; under about one cell
    //    an opening could also miss every cell face and emit nothing.
    //  - A liquid stream whose peak speed crosses more than kEmitterMaxCfl
    //    cells per step at the step's dt is clamped for that step (status
    //    SpeedLimited): it leaves at kEmitterMaxCfl dx / dt and the flow rate
    //    falls in proportion.  Measured at a fixed step: exit speed 1.005 U at
    //    0.5 cells per step, 0.989 U at 1, 0.28 U at 2 (the particles land up
    //    to 2 m ahead in one 20 ms step at 100 m/s).  An air stream is clamped
    //    above kEmitterMaxCflAir: the pocket constraint sets a bubble's volume
    //    (measured within 3 % up to 3.1 cells per step, 2.5-20 ms, 32 and 48
    //    cells), not its exit speed.  timeStepLimits() keeps every active
    //    stream at min(cfl, kEmitterMaxCfl) cells per step (part of the
    //    cell-crossing limit), so a clamp acts only when a floor or a fixed
    //    step overrides the rule.
    //  - An air nozzle in single phase is Inactive; a closed tap or a time
    //    outside [startTime, stopTime) is Off (nothing is requested then).
    //  - requested = delivered + blocked + refused + carry in every case: what
    //    the status kept back counts as refused.
    enum class EmitterStatus : int { Ok = 0, Off = 1, Inactive = 2, TooSmall = 3, NoFaces = 4, SpeedLimited = 5 };
    static constexpr double kEmitterMinCellsAcross = 2.0;
    static constexpr double kEmitterMaxCfl = 1.0;      // liquid streams
    static constexpr double kEmitterMaxCflAir = 3.0;   // air streams
    static const char* emitterStatusName(EmitterStatus status);
    // What an emitter did since the last reset (litres are m^3 x 1000).
    struct EmitterReport {
        bool valid = false;              // geometry built (false: no face could emit, see status)
        double area = 0.0;               // m^2, the opening (exact)
        double flowRate = 0.0;           // m^3/s
        double meanSpeed = 0.0;          // m/s = flowRate / area
        double centreToMean = 1.0;       // profile peak / mean (exact)
        double momentumFactor = 1.0;     // <u^2> / <u>^2 of the profile (exact)
        double hydraulicDiameter = 0.0;  // m (4 A / perimeter)
        double faceFluxTotal = 0.0;      // m^3/s the particles leave through the faces with (= flowRate)
        double gridInflow = 0.0;         // m^3/s the grid receives: face velocity x open (covered) face area (plan row 5)
        double gridInflowWholeFaces = 0.0;   // m^3/s with whole faces (row 4: rim cells counted full)
        double gridScale = 1.0;          // the covered-area quadrature's correction to the exact flow rate
        double openingOffset = 0.0;      // m: the emitting faces lie this far behind the requested plane (flux mean)
        int faces = 0;                   // cell faces the stream leaves through
        int bodyCellCount = 0;           // solid cells of the nozzle body (plug + pipe)
        bool activeLastStep = false;
        int particlesLastStep = 0;
        long long particlesTotal = 0;
        double requested = 0.0;          // m^3: flowRate x the time the emitter was on
        double delivered = 0.0;          // m^3: particles created x particleVolume()
        double blocked = 0.0;            // m^3: particles that would have landed in a solid / over the cap
        double carry = 0.0;              // m^3 owed, not yet a whole particle (requested = delivered + blocked + refused + carry)
        double momentumFluxLastStep = 0.0;   // N: sum of particle mass x speed along the direction / dt of the step
        // Validation (EmitterStatus) and the nozzle body's liquid bookkeeping.
        EmitterStatus status = EmitterStatus::Off;   // of the last step (geometry status before the first step)
        double cellsAcross = 0.0;        // the opening's narrowest side / dx
        double peakSpeed = 0.0;          // m/s, the profile's peak at the spec's flow rate
        double speedLimit = 0.0;         // m/s, the peak speed the last step allowed (kEmitterMaxCfl dx / dt; air: kEmitterMaxCflAir)
        double appliedMeanSpeed = 0.0;   // m/s, the last step's mean speed after the clamp (0 when not emitting)
        double appliedFlowRate = 0.0;    // m^3/s, the same for the flow rate
        double refused = 0.0;            // m^3 kept back by the status (too small, no faces, speed clamp, inactive)
        double bodyDisplaced = 0.0;      // m^3 of liquid moved out of the cells this nozzle's body took
        double bodyRemoved = 0.0;        // m^3 of that liquid that found no room (0 unless the tank is full)
    };
    int addEmitter(const EmitterSpec& spec);              // returns its index
    bool setEmitter(int index, const EmitterSpec& spec);  // keeps its bookkeeping
    void removeEmitter(int index);
    void clearEmitters();
    int emitterCount() const { return (int)emitters.size(); }
    const EmitterSpec& emitterSpec(int index) const { return emitters[(std::size_t)index].spec; }
    EmitterReport emitterReport(int index) const;
    // Builds the nozzle bodies now (they are otherwise built at the next step).
    void refreshEmitters();
    // Liquid moved by the last change of the solid mask (a nozzle body built,
    // moved, resized or removed, or setVoxelSolids; Water3D/water3d_emitter.h,
    // relocateForSolidChange): the liquid in cells that became solid moves to
    // the nearest room outside them (cells left by the solid first), and cells
    // the solid left below the surrounding liquid's level are refilled from
    // the liquid within 6 cells (each giving at most 1/8, then 1/4, of its
    // particles), so a change neither deletes liquid nor leaves a void that
    // collapses; the density projection settles the rest.
    // Particle count and desiredMass are unchanged unless `removed` > 0.
    struct SolidChangeReport {
        long long changes = 0;            // changes of the solid mask since the reset
        int cellsAdded = 0, cellsFreed = 0;   // last change
        double displaced = 0.0;           // m^3 of liquid moved out of new solid cells (last change)
        double removed = 0.0;             // m^3 of it removed for want of room (last change; 0 unless the tank is full)
        double filled = 0.0;              // m^3 moved into vacated cells under the liquid level (last change)
        int unfilledCells = 0;            // vacated cells under the liquid level left under half full (last change)
        int airRemoved = 0;               // air particles dropped from new solid cells (two-phase, last change)
        double displacedTotal = 0.0, removedTotal = 0.0, filledTotal = 0.0;   // m^3 since the reset
    };
    const SolidChangeReport& solidChangeReport() const { return solidChange; }
    // The emitter's flow rate (m^3/s) and opening area (m^2) for a spec.
    static double emitterArea(const EmitterSpec& spec);
    static double emitterFlowRate(const EmitterSpec& spec);
    // The profile's speed over the mean speed at in-plane offsets a (along
    // the width axis) and b (m) from the opening's centre, 0 outside.
    static double emitterProfileValue(const EmitterSpec& spec, double a, double b);
    // Simulated time since the last reset (s): the emitters' clock.
    double simulatedTime() const { return emitterClock; }
    // The emitters' boundary data of the current step (built by step()):
    // prescribed face velocities (m/s, signed along the face's axis; axis 0 u,
    // 1 v, 2 w), divergence sources of the cells in front of the openings
    // (1/s) and, for the viscosity solve, the Dirichlet value (m/s) the face
    // downstream of each inflow face sees.  Empty when no emitter is on.
    // `version` changes whenever the content does (the CUDA backend uploads
    // on change).
    struct EmitterBoundary {
        std::vector<int> faceAxis, faceIndex;
        std::vector<float> faceValue;
        std::vector<int> sourceCell;
        std::vector<float> sourceValue;
        std::vector<int> viscAxis, viscFace;
        std::vector<float> viscValue;
        unsigned version = 0;
        bool any() const { return !faceIndex.empty() || !sourceCell.empty(); }
    };
    const EmitterBoundary& emitterBoundary() const { return emitterBC; }
    // The solid mask the CUDA backend combines with its borders: the user's
    // solids plus the nozzle bodies.
    const std::vector<uint8_t>& deviceSolidMask() const;
    void setVoxelSolids(const std::vector<uint8_t>& mask);
    void setFaceOpenFractions(const std::vector<float>& uOpen,
                              const std::vector<float>& vOpen,
                              const std::vector<float>& wOpen);

    SliceData copyDebugSlice(SliceAxis axis, int index, DebugField field);
    const Stats& stats() const { return lastStats; }
    const std::vector<uint8_t>& userSolidMask() const { return solidUser; }
    const std::vector<float>& faceOpenU() const { return uFaceOpen; }
    const std::vector<float>& faceOpenV() const { return vFaceOpen; }
    const std::vector<float>& faceOpenW() const { return wFaceOpen; }
    bool hasPartialFaces() const { return partialFacesPresent; }

    // ---- Solids from signed distance functions (plan row 5, 2026-11-18;
    // Water3D/water3d_solid_sdf.h, geometry in water3d_sdf.h) ----
    // Analytic shapes and closed OBJ meshes as cut cells: the pressure solve
    // weighs every face by its open area fraction (Batty et al. 2007), the
    // particles are pushed out along the SDF gradient (free slip), closed
    // faces carry the extrapolated tangential velocity, the viscosity solve
    // holds them at zero.  Positions in metres, tank coordinates (origin at
    // the tank's inner corner, as EmitterSpec).  Applied at the next step
    // (or refreshSolids()); a change moves the liquid out of the cells the
    // solid takes (relocateForSolidChange) and out of the solid part of cut
    // cells.  With no solid every face weight is exactly 1 (results unchanged).
    enum class SolidShape : int { Box = 0, Sphere = 1, Cylinder = 2, Pipe = 3, Glass = 4, Mesh = 5 };
    struct SolidSpec {
        bool enabled = true;
        SolidShape shape = SolidShape::Box;
        std::string name;
        Vec3 center;                          // m; glass: centre of the OUTER bottom
        Vec3 axis{0.0f, 1.0f, 0.0f};          // box local y; cylinder / pipe / glass axis (glass: up through the opening)
        Vec3 widthAxis{1.0f, 0.0f, 0.0f};     // box local x (made perpendicular to axis); mesh x
        Vec3 halfExtents{0.01f, 0.01f, 0.01f};   // box, m (x, y, z in the box frame)
        float radius = 0.02f;                 // m; sphere, cylinder: outer; pipe, glass: INNER radius
        float wall = 0.002f;                  // m; pipe, glass wall thickness
        float base = 0.003f;                  // m; glass bottom thickness
        float length = 0.05f;                 // m; cylinder, pipe: length; glass: total height
        std::string meshPath;                 // mesh: OBJ file, closed, metres (times meshScale)
        float meshScale = 1.0f;
        bool carve = false;                   // removes its volume from the solids added before it
        bool thicken = true;                  // walls under 2 cells grow outwards (inner surface kept)
    };
    enum class SolidStatus : int { Ok = 0, Thickened = 1, Disabled = 2, MeshError = 3, OpenMesh = 4, Outside = 5 };
    struct SolidReport {
        SolidShape shape = SolidShape::Box;
        SolidStatus status = SolidStatus::Ok;
        std::string message;
        double simWall = 0.0, simBase = 0.0;  // m, as simulated (after thickening)
        double volume = 0.0;                  // m^3, analytic volume of the simulated shape (mesh: enclosed)
        double volumeOnGrid = 0.0;            // m^3 of it inside the tank interior, from sub-cell sampling
        int cellsCovered = 0, cellsCut = 0;   // interior cells fully / partly inside this solid
        int meshTriangles = 0, meshOddRows = 0;
    };
    struct SolidGridReport {
        int solids = 0;
        bool present = false;                 // an active SDF solid is on the grid
        int facesCut = 0, facesClosed = 0;    // faces with a fraction in (threshold, 1) / closed by the SDF
        int cellsCovered = 0, cellsCut = 0;
        double solidVolume = 0.0;             // m^3: sum of (1 - open volume fraction) over all cells
        float buildMs = 0.0f;
        int particlesPushedLastStep = 0;
    };
    int addSolid(const SolidSpec& spec);
    bool setSolid(int index, const SolidSpec& spec);
    void removeSolid(int index);
    void clearSolids();
    int solidCount() const { return (int)solidsRt.size(); }
    const SolidSpec& solidSpec(int index) const;
    SolidReport solidReport(int index) const;
    SolidGridReport solidGridReport() const;
    void refreshSolids();
    // Combined SDF at a tank position (m, negative inside; 1e9 without solids).
    float solidDistance(const Vec3& tankPosition) const;
    // Writes solid `index` as simulated (thickened walls) as a Wavefront OBJ:
    // metres, tank coordinates, outward normals.  False on error.
    bool exportSolidObj(int index, const std::string& path, int segments = 128) const;
    // Ready-made solids sized by the tank's interior (m), shared by the
    // viewer (Inspector > Scene > Solid) and Water3DBackendCompare's scenes:
    // "glass" (a glass on the floor: inner radius 0.25 x min(W, D), height
    // 0.6 H, wall 1.5 mm, base 3 mm), "pipe" (along x through the middle,
    // inner radius 0.12 x min(H, D), from 0.15 to 0.85 W, 2 mm wall, closed
    // at its left end by a cap of 6 cells), "sphere" (radius 0.15 x the
    // smallest side at 0.45 H) and "box" (a plate tilted 30 degrees about z
    // at 0.45 H).  Empty for an unknown name.
    static std::vector<SolidSpec> solidPreset(const std::string& name, const Vec3& tankInterior, float dx);
    static const char* solidStatusName(SolidStatus s);
    static const char* solidShapeName(SolidShape s);
    // Grid data (empty without SDF solids): node SDF (grid metres), open
    // volume fraction per cell, the fully covered cells.
    const std::vector<float>& solidNodePhi() const { return solidPhiNode; }
    const std::vector<float>& cellOpenFractions() const { return cellOpenFrac; }
    const std::vector<uint8_t>& sdfSolidMask() const { return solidSdf; }
    unsigned solidSdfVersion() const { return sdfVersion; }
    bool hasSdfSolids() const { return sdfSolidsPresent; }
    // The node SDF interpolated at a tank position (what the particles see).
    float solidNodeDistance(const Vec3& tankPosition) const;
    // Deliberate errors for Water3DBenchmark --solid-test --solid-break
    // (both backends; set before the solids are built or the step):
    struct SolidTestSwitches {
        bool unitFractions = false;   // cut faces weigh 1 (only closed faces count): a staircase
        bool noPush = false;          // particles are not pushed out of the solid part of cut cells
        bool noPath = false;          // pushed along the gradient only, not back along their path (before 2026-11-19)
        bool noConstraint = false;    // closed faces are held at zero instead of the tangential velocity
        bool wholeCells = false;      // density estimates treat cut cells as whole cells
        bool brushThroughWalls = false;   // the sphere source fills every cell of its sphere, also behind a wall (before 2026-11-19)
        bool noLiquidExtend = false;      // an empty cell is never counted liquid: empty cut cells and enclosed voids are zero-pressure holes
        bool plainDivergenceField = false;   // the divergence debug field ignores the cut faces' open areas and the air field (before 2026-11-19)
        bool bumpThroughWalls = false;    // two-phase: bumping tests the covered cells only, not the solid's surface (before 2026-11-19)
    } solidTest;
    // The sphere source (the viewer's brush) next to SDF solids (2026-11-19): it
    // wets only the open space its centre sees.  brushReference: the centre, or
    // the nearest point outside when the centre lies in a solid (grid metres);
    // brushSees: the point is outside every solid and the straight line to it
    // from the reference crosses none.
    Vec3 brushReference(const Vec3& gridPoint) const;
    bool brushSees(const Vec3& gridReference, float x, float y, float z) const;
    void refreshStats(float stepMs);
    void syncHostAll();
    void syncHostVolume();
    void syncHostParticles();
    // The host particle set (after syncHostParticles and an edit by the caller)
    // replaces the backend's; used by Water3DBenchmark --solid-audit to carry a
    // particle id in `age`.  Nothing on the CPU backend (the host set is the state).
    void hostParticlesEdited();
    void syncHostDebugField(DebugField field);
    // Viewer fast path: the CUDA backend writes the display raster (R16F)
    // and the solid mask (R8) into the given OpenGL 3D textures without a
    // host copy and returns the inclusive cell bounds holding water
    // ({minI, minJ, minK, maxI, maxJ, maxK}; maxI < minI = empty).  False
    // on the CPU backend or without interop; the caller then uses
    // syncHostVolume() and uploads `water` itself.
    bool blitVolumeToGL(unsigned int volumeTex, unsigned int solidTex, int bounds[6]);
    // Display only (nothing in the simulation reads it).  The liquid particles
    // the display raster does not show: the raster (`water` after the display
    // blur) is under `iso` at the particle, so the surface view draws nothing
    // there.  A sheet one cell thick needs 2.9 particles per cell to reach the
    // viewer's 0.12; water running off a solid falls at 0.3-1.  With `eye`
    // (grid metres) the particles behind drawn water, seen from there, are
    // left out.  `out` receives x, y, z (grid metres) of at most `cap` of
    // them; returns the number found (it can exceed cap).
    int sparseDisplayParticles(float iso, const float* eye, int cap, std::vector<float>& out);
    // Radius of the sphere that holds one particle's volume (the drop the
    // viewer draws for a sparse particle): dx (3 / (4 pi particlesPerCell))^(1/3).
    float particleDropRadius() const;

    bool isCudaEnabled() const;
    bool hasFeatureParityWith2D() const { return true; }

protected:
    std::vector<uint8_t> solidUser;

    // SDF solids (Water3D/water3d_solid_sdf.h).
    struct SolidRuntime;
    std::vector<std::shared_ptr<SolidRuntime>> solidsRt;
    std::vector<float> solidPhiNode;      // (nx+1)(ny+1)(nz+1), m, grid coordinates
    std::vector<float> cellOpenFrac;      // per cell, open volume fraction
    std::vector<uint8_t> solidSdf;        // cells every face of which the SDF closes
    std::vector<float> sdfScratchU, sdfScratchV, sdfScratchW;
    std::vector<uint8_t> sdfLiquidScratch;
    std::vector<uint8_t> sdfLiquidOccupied;   // the liquid mask from the particles alone (before extendLiquidIntoCutCells)
    bool sdfSolidsPresent = false;
    bool sdfSolidsDirty = false;
    unsigned sdfVersion = 0;
    float sdfBuildMs = 0.0f;
    int solidPushedLastStep = 0;
    void rebuildSdfSolids();
    void resolveSolidGeometry(SolidRuntime& rt);
    double sdfCombined(const water3d_sdf::V3& p) const;
    float solidPhiAt(float x, float y, float z, float* gx, float* gy, float* gz) const;
    bool pushParticleOutOfSolid(Particle& p, const float* start) const;
    int pushParticlesOutOfSolids();
    void constrainSolidFaces(std::vector<float>& fu, std::vector<float>& fv, std::vector<float>& fw);
    void extendLiquidIntoCutCells(const std::vector<uint8_t>* keepAir = nullptr);
    void extendLevelSetIntoCutCells();
    void extendLevelSetByLiquidRule();        // two-phase: cut cells without particles under the liquid are liquid
    std::vector<uint8_t> sdfAirHeld;          // cells holding air particles (extendLevelSetByLiquidRule)
    bool cutCellNextToLiquid(int i, int j, int k) const;
    bool sdfClosedFace(const std::vector<float>& open, int id) const;   // SDF solids: the face is closed
    std::vector<float> sdfPhiScratch;
    float cellOpenAt(int id) const;

    std::vector<float> uWeight;
    std::vector<float> vWeight;
    std::vector<float> wWeight;

    std::vector<float> uFaceOpen;
    std::vector<float> vFaceOpen;
    std::vector<float> wFaceOpen;
    bool partialFacesPresent = false;

    int nearClosedFaceFluxCount = 0;
    float maxNearClosedFaceFlux = 0.0f;
    int midOpenFaceFluxCount = 0;
    float maxMidOpenFaceFlux = 0.0f;
    int particlesNearWallCount = 0;
    int particlesInsideWallCount = 0;
    float preProjectionMaxDivergence = 0.0f;
    float postProjectionMaxDivergence = 0.0f;
    float maxDensityError = 0.0f;
    float meanDensityError = 0.0f;

    // Density projection scratch (CPU path): target divergence per cell and
    // the liquid-normalised blur of the particle number density.
    std::vector<float> densityTarget;
    std::vector<float> densityNum;
    std::vector<float> densityDen;
    std::vector<float> densityOpenAll;   // SDF solids: the open volume of every non-solid cell, blurred like densityDen
    std::vector<float> densityScratch;
    // Ghost-fluid free surface: liquid fraction per cell (0..1) from the
    // particle mass splat, for the pressure matrix and the velocity update.
    std::vector<float> ghostRho;
    int pressureOpenFaceCount = 0;
    int pressureBlockedFaceCount = 0;
    int pressureWeightedFaceCount = 0;
    int pressureActiveCellCount = 0;
    int pressureComponentCount = 0;
    int pressureNeighborLinkCount = 0;
    int pressureDirichletFaceCount = 0;

    std::vector<float> uPrev;
    std::vector<float> vPrev;
    std::vector<float> wPrev;

    std::vector<float> uDelta;
    std::vector<float> vDelta;
    std::vector<float> wDelta;

    std::vector<float> uTmp;
    std::vector<float> vTmp;
    std::vector<float> wTmp;
    std::vector<float> pressureTmp;

    std::vector<uint8_t> validU;
    std::vector<uint8_t> validV;
    std::vector<uint8_t> validW;
    std::vector<uint8_t> validUNext;
    std::vector<uint8_t> validVNext;
    std::vector<uint8_t> validWNext;
    std::vector<int> extrapFrontierU;
    std::vector<int> extrapFrontierV;
    std::vector<int> extrapFrontierW;
    std::vector<int> extrapNextFrontierU;
    std::vector<int> extrapNextFrontierV;
    std::vector<int> extrapNextFrontierW;

    std::vector<uint8_t> viscosityActiveU;
    std::vector<uint8_t> viscosityActiveV;
    std::vector<uint8_t> viscosityActiveW;

    struct PressureRegionScratch {
        int i0 = 0;
        int i1 = 0;
        int j0 = 0;
        int j1 = 0;
        int k0 = 0;
        int k1 = 0;
        bool previousBoxValid = false;
        int prevI0 = 0;
        int prevI1 = 0;
        int prevJ0 = 0;
        int prevJ1 = 0;
        int prevK0 = 0;
        int prevK1 = 0;
        std::vector<uint8_t> solid;
        std::vector<uint8_t> fluid;
        std::vector<float> rhs;
        std::vector<float> pressure;
        std::vector<float> tmp;
        std::vector<float> faceOpenU;
        std::vector<float> faceOpenV;
        std::vector<float> faceOpenW;
        std::vector<float> rho;   // liquid fraction per sub-box cell (ghost fluid)

        void ensureSize(std::size_t count) {
            if (solid.size() != count) solid.resize(count, (uint8_t)0);
            if (fluid.size() != count) fluid.resize(count, (uint8_t)0);
            if (rhs.size() != count) rhs.resize(count, 0.0f);
            if (pressure.size() != count) pressure.resize(count, 0.0f);
        }

        void ensureTmpSize(std::size_t count) {
            if (tmp.size() != count) tmp.resize(count, 0.0f);
        }

        void clear() {
            i0 = i1 = j0 = j1 = k0 = k1 = 0;
            previousBoxValid = false;
            prevI0 = prevI1 = prevJ0 = prevJ1 = prevK0 = prevK1 = 0;
            solid.clear();
            fluid.clear();
            rhs.clear();
            pressure.clear();
            tmp.clear();
            faceOpenU.clear();
            faceOpenV.clear();
            faceOpenW.clear();
        }
    };

    PressureRegionScratch pressureRegion;
    std::vector<int> pressureComponentLabel;
    std::vector<int> pressureComponentQueue;
    std::vector<int> pressureComponentCells;

    struct DiffusionStencilSet {
        std::vector<int> face;
        std::vector<int> xm;
        std::vector<int> xp;
        std::vector<int> ym;
        std::vector<int> yp;
        std::vector<int> zm;
        std::vector<int> zp;
        std::vector<uint8_t> neighborCount;
        // Wall area next to the face in its tangential directions, in halves
        // of a cell face: for every fixed neighbour across such a direction,
        // the number of solid cells that neighbour lies between (1 or 2).
        // Used when Params::viscosityWallOnFace is on.
        std::vector<uint8_t> wallHalves;

        void clear() {
            face.clear();
            xm.clear();
            xp.clear();
            ym.clear();
            yp.clear();
            zm.clear();
            zp.clear();
            neighborCount.clear();
            wallHalves.clear();
        }

        std::size_t size() const { return face.size(); }
    };

    struct DiffusionScratchSet {
        std::vector<float> r;
        std::vector<float> z;
        std::vector<float> p;
        std::vector<float> q;

        void ensureSize(std::size_t count) {
            if (r.size() != count) r.resize(count, 0.0f);
            if (z.size() != count) z.resize(count, 0.0f);
            if (p.size() != count) p.resize(count, 0.0f);
            if (q.size() != count) q.resize(count, 0.0f);
        }
    };

    DiffusionStencilSet uDiffusionStencil;
    DiffusionStencilSet vDiffusionStencil;
    DiffusionStencilSet wDiffusionStencil;
    DiffusionScratchSet uDiffusionScratch;
    DiffusionScratchSet vDiffusionScratch;
    DiffusionScratchSet wDiffusionScratch;
    bool diffusionStencilDirty = true;

    std::vector<int> reseedCounts;
    std::vector<uint8_t> reseedOccupied;
    std::vector<uint8_t> reseedRegion;
    std::vector<uint8_t> reseedPlan;   // per cell: particles to give (low 4 bits) / to receive (high 4 bits)
    std::vector<int> relaxBucketCounts;
    std::vector<int> relaxBucketOffsets;
    std::vector<int> relaxBucketCursor;
    std::vector<int> relaxBucketParticles;
    // Push-apart of seeded particles: cells flagged by the seeding passes are
    // relaxed at the start of the next step (relaxParticles), as on the GPU.
    std::vector<uint8_t> relaxMask;
    std::vector<uint8_t> relaxMaskDilated;
    std::vector<float> relaxMove;
    bool relaxPending = false;

    // Two-phase scratch (Water3D/water3d_twophase.h).
    std::vector<float> uWeightA, vWeightA, wWeightA;
    std::vector<float> uPrevA, vPrevA, wPrevA;
    std::vector<float> uDeltaA, vDeltaA, wDeltaA;
    std::vector<uint8_t> validUA, validVA, validWA;
    std::vector<float> gradPhiX, gradPhiY, gradPhiZ;
    std::vector<float> phiScratchA, phiScratchB, phiScratchC;
    std::vector<uint8_t> phiState;
    std::vector<float> faceFracU, faceFracV, faceFracW;       // liquid area fraction per face (divergence)
    std::vector<float> faceThetaU, faceThetaV, faceThetaW;    // liquid fraction of the centre-to-centre segment (rho_hat)
    std::vector<float> faceWeightU, faceWeightV, faceWeightW; // solver weights: open fraction * rho_L / rho_hat
    std::vector<int> binOffsets, binParticles, particleCellIndex;
    std::vector<int> binCountL, binCountA;
    std::vector<int> reseedCountsAir;
    std::vector<uint8_t> particleEscaped;
    std::vector<int> escapedList;
    int binLiquidTotal = 0;
    int binAirTotal = 0;
    int bumpedLastStep = 0;
    int escapedLastStep = 0;
    int airSpawnedLastStep = 0;
    int liquidSpawnedFromPhiLastStep = 0;
    float liquidVolumeLast = 0.0f;
    float liquidVolumeTargetLast = 0.0f;
    double liquidMomentYLast = 0.0;      // sum of cell fraction * y * dx^3 (level-set potential energy)
    float volumeReference = 0.0f;        // level-set volume when the controller started
    float volumeReferenceMass = -1.0f;   // desiredMass at that time (-1: not started)
    std::vector<double> pcgX, pcgR, pcgZ, pcgD, pcgQ, pcgDiag, pcgDiagInv;   // double-precision PCG scratch

    // Double-precision multigrid hierarchy of the two-phase pressure solve
    // (Water3D/water3d_twophase.h, solveTwoPhasePressureMG): 7-point stencil
    // per level with Galerkin-coarsened face weights, Dirichlet couplings
    // that fall inside a coarse cell summed into `dirichlet`.
    struct TwoPhaseMGLevel {
        int nx = 0, ny = 0, nz = 0;
        double invDx2 = 0.0;
        std::vector<uint8_t> active;
        std::vector<double> wU, wV, wW, dirichlet, diag, x, b, r;
        int cellIndex(int i, int j, int k) const { return i + nx * (j + ny * k); }
        int uIndex(int i, int j, int k) const { return i + (nx + 1) * (j + ny * k); }
        int vIndex(int i, int j, int k) const { return i + nx * (j + (ny + 1) * k); }
        int wIndex(int i, int j, int k) const { return i + nx * (j + ny * k); }
    };
    std::vector<TwoPhaseMGLevel> twoPhaseMG;
    void buildTwoPhaseMGLevels();
    void twoPhaseMGApply(int lev, const std::vector<double>& in, std::vector<double>& out);
    void twoPhaseMGSmooth(int lev, int sweeps, bool reverse);
    void twoPhaseMGVCycle(int lev);
    int solveTwoPhasePressureMG(std::vector<float>& p, const std::vector<float>& rhs,
                                int maxIters, float tolRhs, float relTol, bool removeMean);

    inline int idxCell(int i, int j, int k) const {
        return i + nx * (j + ny * k);
    }

    inline int idxU(int i, int j, int k) const {
        return i + (nx + 1) * (j + ny * k);
    }

    inline int idxV(int i, int j, int k) const {
        return i + nx * (j + (ny + 1) * k);
    }

    inline int idxW(int i, int j, int k) const {
        return i + nx * (j + ny * k);
    }

    inline bool isSolidCell(int i, int j, int k) const {
        return solid[(std::size_t)idxCell(i, j, k)] != 0;
    }

    void rebuildBorderSolids();
    void applyBoundary();
    void removeParticlesInSolids();
    void enforceParticleBounds();
    bool nearWallFaceCheckNeeded() const;
    void refreshPartialFaceFlag();

    float sampleCellCentered(const std::vector<float>& field, float x, float y, float z) const;
    float sampleU(const std::vector<float>& field, float x, float y, float z) const;
    float sampleV(const std::vector<float>& field, float x, float y, float z) const;
    float sampleW(const std::vector<float>& field, float x, float y, float z) const;
    void velAt(float x, float y, float z,
               const std::vector<float>& fu,
               const std::vector<float>& fv,
               const std::vector<float>& fw,
               float& outU, float& outV, float& outW) const;

    void particleToGrid();
    void buildLiquidMask(bool applyDilations = true);
    void rebuildDiffusionStencils();
    void buildViscosityActiveFaces();
    void applyExternalForces();
    void diffuseVelocityImplicit();
    void buildDensityTarget();
    void splatParticleMass(std::vector<float>& mass);
    void buildGhostFluidDensity();
    void projectLiquid();
    void extrapolateVelocity();
    // Generic layer-by-layer extrapolation of one MAC field from the faces
    // `seedValid(axis, i, j, k, faceId)` marks valid (Water3D/water3d_grid.h).
    template <typename SeedValid>
    void extrapolateMacField(std::vector<float>& fu, std::vector<float>& fv, std::vector<float>& fw,
                             std::vector<uint8_t>& validUx, std::vector<uint8_t>& validVx, std::vector<uint8_t>& validWx,
                             std::vector<uint8_t>& nextU, std::vector<uint8_t>& nextV, std::vector<uint8_t>& nextW,
                             std::vector<int>& frontierU, std::vector<int>& frontierV, std::vector<int>& frontierW,
                             std::vector<int>& nextFrontierU, std::vector<int>& nextFrontierV, std::vector<int>& nextFrontierW,
                             int iters, SeedValid seedValid);
    void gridToParticles();

    void advectParticles();
    void applyDissipation();
    void buildReseedCounts();
    void reseedParticles();
    void relaxParticles(int iters, float strength);

    void rasterizeWaterField();
    void rasterizeDebugFields();
    void ensureDerivedDebugFields();
    void updateStats(float stepMs);

    void setParamsCpu();
    void stepCpu();
    void stepCpuTwoPhase();

    // Two-phase stages (Water3D/water3d_twophase.h).
    int countParticlesOfPhase(uint8_t phase) const;
    void applyBoundaryTo(std::vector<float>& fu, std::vector<float>& fv, std::vector<float>& fw);
    void buildParticleBins();
    void buildLevelSet();
    void bumpParticles();
    void carveEscapedParticles();
    void buildFaceFractions();
    float liquidVolumeFromPhi(double* momentY = nullptr) const;
    void extrapolateTwoPhaseFields(bool afterProjection);
    void projectTwoPhase();
    int solveTwoPhasePressureDouble(std::vector<float>& p, const std::vector<float>& rhs,
                                    int maxIters, float tolRhs, float relTol, bool removeMean);
    void seedAirPhase();
    void removeAirParticles();
    void removeAirInLiquidCells();
    void reseedAirParticles();
    // Closed air pockets on the CPU (Water3D/water3d_twophase.h): labels the
    // air regions of phiProj, follows them (water3d_pockets::advance) and
    // writes airPocketCell / airPockets for the projection.
    void labelAirPocketsCpu();
    std::vector<int> airPocketLabel;   // scratch: region per cell
    std::vector<int> airPocketStack;

    void addWaterSourceSphereCpu(const Vec3& center, float radius, const Vec3& velocity);
    void addAirSourceSphereCpu(const Vec3& center, float radius, const Vec3& velocity);
    void addParticlesDirectCpu(const std::vector<Vec3>& positions,
                               const std::vector<Vec3>& velocities);

    // Emitters (Water3D/water3d_emitter.h).
    static constexpr int kEmitterFaceSamples = 16;   // sub-samples per face side (flux table, positions)
    struct EmitterFace {
        int axis = 0;             // 0 u, 1 v, 2 w
        int faceIndex = -1;       // into u / v / w
        int frontCell = -1;       // the non-solid cell the stream enters
        int downstreamFace = -1;  // the front cell's opposite face on the same axis (-1: none)
        float sign = 1.0f;        // +1: the stream leaves along +axis
        float corner[3] = {0.0f, 0.0f, 0.0f};   // m, grid coordinates of the face's lower corner
        double flux = 0.0;        // m^3/s at the spec's flow rate
        float velocity = 0.0f;    // m/s, signed along the axis
        double coverage = 1.0;    // open fraction of the face: the part the opening covers (the rest is the nozzle's lip)
        std::vector<float> cdf;   // cumulative sub-sample weights (normalised to 1)
        std::vector<float> speed; // m/s of the profile at each sub-sample midpoint
        std::vector<float> gradA, gradB;   // 1/s, d speed / d a and d speed / d b there
        double carry = 0.0;       // particles owed to this face
    };
    struct EmitterRuntime {
        EmitterSpec spec;
        bool valid = false;
        Vec3 dir, e1, e2, centreGrid;
        std::vector<EmitterFace> faces;
        std::vector<int> bodyCells;
        double area = 0.0, flowRate = 0.0, meanSpeed = 0.0, profileMean = 1.0;
        double centreToMean = 1.0, momentumFactor = 1.0, hydraulicDiameter = 0.0;
        double openingOffset = 0.0, fluxTotal = 0.0, quadratureScale = 1.0, gridInflow = 0.0;
        double gridInflowWholeFaces = 0.0, gridScale = 1.0;   // plan row 5: before the coverage weighting; the sources' quadrature scale
        int centreFrontCell = -1;
        // Validation (EmitterStatus): the geometry's verdict, the last step's.
        EmitterStatus geometryStatus = EmitterStatus::Ok;
        EmitterStatus status = EmitterStatus::Off;
        double cellsAcross = 0.0;       // narrowest side / dx
        double specPeakSpeed = 0.0;     // m/s, from the spec (kept current by add/setEmitter for timeStepLimits)
        double stepScale = 1.0;         // speed clamp of the current step (1: none)
        double speedLimit = 0.0, appliedMeanSpeed = 0.0, appliedFlowRate = 0.0;
        double refused = 0.0, bodyDisplaced = 0.0, bodyRemoved = 0.0;   // m^3 since the reset
        // Bookkeeping since the last reset.
        double owed = 0.0;        // particles owed (fraction of one)
        double requested = 0.0, delivered = 0.0, blocked = 0.0;   // m^3
        long long particlesTotal = 0;
        int particlesLastStep = 0;
        bool activeLastStep = false;
        double momentumFluxLastStep = 0.0;
    };
    std::vector<EmitterRuntime> emitters;
    EmitterBoundary emitterBC;
    std::vector<uint8_t> solidEmitter;          // nozzle bodies (empty: none)
    mutable std::vector<uint8_t> solidCombined; // solidUser | solidEmitter for the device
    double emitterClock = 0.0;                  // simulated time since reset (s)
    bool emitterGeometryDirty = true;
    bool staticSolidAt(int i, int j, int k) const;   // border or user solid
    void rebuildEmitterGeometry();
    float emitterStreamStepLimit(float cfl, float dtCap) const;   // timeStepLimits' emitter term
    // Solid-mask changes (Water3D/water3d_emitter.h): `before` is the
    // combined mask before the change, `solid` holds the new one; owner[c] is
    // the emitter whose body took cell c (empty: not an emitter change).
    bool relocateForSolidChange(const std::vector<uint8_t>& before, const std::vector<int>& owner);
    void liquidForSolidChange(const std::vector<uint8_t>& before, const std::vector<int>& owner);
    EmitterStatus emitterStatusNow(std::size_t q) const;
    SolidChangeReport solidChange;
    void prepareEmittersForStep(double t0, double t1);
    void emitAfterStep(double t0, double t1);
    void resetEmitterBookkeeping();
    void applyEmitterFaces(std::vector<float>& fu, std::vector<float>& fv, std::vector<float>& fw) const;
    void addEmitterSources(std::vector<float>& target) const;
    void addEmitterViscousRhs(std::vector<float>& bu, std::vector<float>& bv, std::vector<float>& bw) const;
    double emitterSourceWork(const std::vector<float>& p) const;   // sum p s over the source cells (m^2/s^3)
    std::string emitterUnitsRecord() const;
    std::string solidUnitsRecord() const;   // Water3D/water3d_solid_sdf.h
    void addParticlesRawCpu(const std::vector<Particle>& added, bool liquid);
    void solidsChangedCpu();
    void setVoxelSolidsCpu(const std::vector<uint8_t>& mask);
    MACWater3DBackend* activeBackend() const;

    std::unique_ptr<MACWater3DBackend> cpuBackendImpl;
    std::unique_ptr<MACWater3DBackend> cudaBackendImpl;

    bool cudaHostVelocityDirty = false;
    bool cudaHostPressureDirty = false;
    bool cudaHostVolumeDirty = false;
    bool cudaHostDerivedDirty = false;
    bool cudaHostParticlesDirty = false;

    void markCudaHostStateDirtyAll();
    void clearCudaHostStateDirtyAll();

    friend class Water3DBackendCpu;
    friend class Water3DBackendCuda;

public:
    // Used by the CUDA backend to reuse host-side helpers.
    void relaxParticlesForCuda(int iters, float strength) { relaxParticles(iters, strength); }
    void projectLiquidForCudaBridge() { projectLiquid(); }
};
