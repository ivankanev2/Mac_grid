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
namespace water3d_dye { struct WallBox; }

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

        // Ink (plan step 9): two colours, each 0..1, carried with the particle.
        // The solver never reads them (the flow is the same with and without
        // ink); they are copied when the particle is sorted or moved
        // (Params::inkMoved) and set by the ink ports of the emitters.
        float ink0 = 0.0f;
        float ink1 = 0.0f;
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

    // What stopped the simulation (see fault() below; 2026-12-03).
    enum class Fault : int { None = 0, NonFinite = 1, DeviceFailed = 2, OutOfMemory = 3, BackendUnavailable = 4, Diverged = 5 };
    // Fault::Diverged (2026-12-04): a particle was moved more than this many cells in one step.  The step rule keeps a
    // move near one cell; twenty means the solution has blown up while its numbers are still finite (seen: a run that
    // ended with exit 0 and particles at 8.5e6 m/s).  Not a physics limit: no water in these tanks moves 20 cells a step.
    static constexpr float kDivergedCellsPerStep = 20.0f;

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
        // The viscosity solve holds every wall no-slip (a tangential neighbour
        // in a wall is a zero velocity), whatever freeSlipWalls says: "free
        // slip" walls are free slip for the transport and the pressure only.
        // On: the viscosity solve treats every wall as free slip too (zero
        // shear stress), so a wall has no friction at all (plan step 10: the
        // Taylor-Green box, whose exact decay needs walls without friction).
        // Default off: unchanged.
        bool viscositySlipWalls = false;
        // Wall friction of SDF solids with SolidSpec::wallFriction (plan step 11, 2026-11-24; single phase only):
        // the viscosity solve puts the no-slip wall at the solid's true surface (Gibou, Fedkiw, Cheng, Kang 2002,
        // J. Comput. Phys. 176): a velocity sample whose stencil neighbour lies across the surface takes, instead of
        // that neighbour, the wall's velocity at the distance theta dx (theta from the exact SDF at the two samples)
        // with the weight 1 / theta.  NUMERICAL DEVICE: theta is held at least frictionThetaMin, so a sample very
        // close to the surface does not get a weight of thousands; the wall of such a sample sits at most that far
        // (in cells) further out.  Chosen by measurement (plan step 11 report).
        float frictionThetaMin = 0.1f;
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
        // Test (plan step 11): the CUDA backend also solves the viscosity with this many sweeps from the same start
        // and records the largest difference to its own result (MACWater3D::viscosityCheckError).  0: off.
        int viscosityCheckSweeps = 0;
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
        // The solver's own damping (fixes after plan step 14, 2026-11-25; single phase with APIC only).
        // Measured in the Taylor-Green box it has two parts:
        //  (a) the pressure step after the transport: the particles carry their velocity along a straight
        //      step and the projection then removes the part the turn made non-solenoidal.  First order in
        //      time, an energy loss of dt/2 <|(u.grad)u|^2> per second (viscosity dt U^2 / 8 in the box).
        //      pressureReflection r > 0 hands the particles u + r (u - u_before_projection): with r = 1 half of
        //      the pressure push acts before the move and half after it (a leapfrog; advection-reflection,
        //      Zehnder et al. 2018, Narain et al. 2019), second order in time.  The change handed on is gravity's
        //      and the pressure's together (u before gravity is the reference), so the grid adds dt g / (1 + r)
        //      and projects with dt / (1 + r): the pressure field stays the physical one and a particle at rest
        //      carries no velocity.  The particle velocities stored between steps lead the grid's by r / (1 + r)
        //      of a step's push.
        //  (b) the transfer itself: APIC's grid -> particle -> grid round trip T filters the velocity every
        //      step (about 0.02 (k dx)^4 per axis for a wave number k), so the loss per second grows as the
        //      step shrinks and is large for anything a few cells wide (wall layers, shear layers).
        //      transferCompensation c > 0 lets the particles read u + c (u - T u) instead of u: one extra
        //      round trip at the particles' places measures what the transfer will lose and adds it back
        //      (XPIC(2), Hammerquist & Nairn 2017, at c = 1; the loss becomes its square).  Only on faces the
        //      projection defined.  Below 1 a share (1 - c) of the loss stays as a margin against the noise
        //      the correction itself scatters.
        // NUMERICAL DEVICES both (time integration, transfer); 0 / 0 = the solver before 2026-11-25 to the bit.
        float pressureReflection = 0.0f;
        float transferCompensation = 0.0f;
        // pressureReflectionGravityMove (2026-11-30, plan step 45): the reflection at a FREE SURFACE.  The projection
        // holds 1 / (1 + r) of the step's gravity (projectionDt) and the particles' velocity gets the rest through the
        // reflected change, but their MOVE goes through the projected field, which then has only 1 / (1 + r) of
        // gravity's pressure response: the surface (the particles) lags its own velocity, and a surface wave gains
        // energy like an oscillator whose position update lags (first slosh mode at 2 mm, r 0.9, 5 ms steps: +12 %
        // energy per period; the gain is proportional to the step).  On: a second pressure solve of the gravity push
        // alone, P(g dt / (1 + r)), warm-started from its own last solution, and the particles MOVE through
        // u + r P(g dt / (1 + r)) = P(u_ref) + P(g dt): divergence-free, with gravity's full response; the velocity
        // they carry is unchanged.  Needs gravity, the reflection and APIC, single phase.  CUDA backend only (the
        // CPU step ignores it).  Off by default: the step as before, to the bit.  NUMERICAL DEVICE (time integration).
        bool pressureReflectionGravityMove = false;
        // pressureReflectionSmoothLimit B (2026-12-03; the speed kicks of the rig bug scan, finding P2-S5): the reflection
        // hands a pressure push on only where that push is SMOOTH in time.  The reflection is a second-order time step:
        // it assumes the pressure changes the velocity by a small share of the local speed per step.  At an impact
        // (water meeting a wall, the floor or other water) the push is an impulse, about as large as the velocity itself
        // whatever the step.  Handing r of it on makes the impact a rebound with restitution r, which water does not do
        // (pressure-impulse theory, Cooker & Peregrine 1995: an impact is ONE plain projection, with an energy loss),
        // and the push then changes sign from step to step and fades only as r^n (the ringing of a midpoint rule on a
        // stiff constraint).  Measured in the rig at 0.2 L/s and 2 mm: fastest particle 2.80 m/s against an energy
        // bound of 1.22 m/s, 30-42 steps over the bound in 4 s; with r = 0 never over it.
        //   per liquid cell: push  = RMS over its six faces of (u - u_before_projection) (no cancelling in a cell squeezed
        //                            from both sides),
        //                    speed = the fastest cell speed among the cell and its 26 neighbours, before or after the
        //                            projection (the flow's speed there: at a wall or a stagnation point the cell's own
        //                            speed is no measure),
        //                    x     = push / (B speed + G g0 dt / (1 + r)),   g0 = gravity, at least 9.80665 m/s^2,
        //                    share = 1 for x <= 1, 2 - x up to x = 2, 0 beyond;
        //   a face hands on r share (u - u_before), with the smaller share of its two liquid cells.
        // B is the largest velocity change per step, as a share of the local speed, that still counts as smooth (a turn
        // of about B radians per step).  G g0 dt / (1 + r) keeps every acceleration up to G times gravity smooth
        // whatever the speed (free fall, G = 1, must be handed on in full: it is what makes a falling particle exact;
        // water starting from rest under a pressure gradient, as in the channel's inlet ramp, is smooth as well).
        // 0 = off: every push is handed on, the step as before to the bit.  NUMERICAL DEVICE (time integration): where
        // it acts the step is the plain first-order projection, which is the physical model of an impact.
        float pressureReflectionSmoothLimit = 0.0f;
        float pressureReflectionSmoothGravity = 2.0f;
        // Round trips of the compensation: f_0 = u, f_(n+1) = f_n + c (u - T f_n); 1 = XPIC(2), 2 = XPIC(3), ...
        // (the loss left is about the (n+1)-th power of the transfer's own at c = 1).  Each costs one transfer
        // to the particles and back.
        int transferCompensationIters = 1;
        // After each round trip the faces inside SDF solids (the wall-friction mirror values the particles next to
        // a plate read) are rebuilt from the corrected field; off, they keep the uncorrected field's values.
        // Measured 2026-11-25 and left OFF: the steady profile at tilted plates improves (2.9 -> 1.6 %), but the
        // wall layer's start-up gets worse (60 deg 1.4 -> 2.0 x water at 20 ms, 5 x at 5 ms; 0 deg 0.8 x, below water).
        bool transferCompensationGhosts = false;
        // The share of the compensation that faces touching a cell an SDF solid cuts take (0 = they keep the plain
        // field, 1 = like every other face).  Measured 2026-11-25 at tilted plates (2 mm, water, 20 ms), share 0 / 1:
        // steady profile between the plates 1.4 % / 3.0 % off (with 1 the effective wall sits about 0.1 cell in the
        // water; at 5 ms 2.9 % / 6.0 %, at 4 mm cells 3.9 % / 9.3 %), the wall layer's start-up 2.0 / 1.4 x water,
        // the dataset piece's fields against 1 mm within 3-9 % of each other.  0 is the default: the wall stays where
        // the wall-friction links put it (reports/fixes-after-step14-2026-11-25.md).
        float transferCompensationCutCells = 0.0f;
        // transferCompensationSurfaceBand N (2026-11-30, the rig's impact rebound): no compensation on faces within N cells
        // (26-neighbourhood) of an air cell.  The round trip T measures the transfer's filtering only where the kernel's
        // particles surround the face; at a free surface, in a thin sheet or where a jet meets the water the support is
        // one-sided, T f - f is a sampling artefact, and c (f - T f) sharpens it into overshoots: with the pressure
        // reflection the jets' impact threw particles at up to 2 m/s (bound about 1.05) and on its own it let a loose
        // film run ahead on a dry floor.  0 = off (compensation on every face the projection defined, as before).
        // NUMERICAL DEVICE (transfer).
        int transferCompensationSurfaceBand = 0;
        // transferCompensationThinOnly (2026-11-30): the band only where water is thin, i.e. a cell within the band of air
        // AND within the band of a solid (a sheet on the floor, the waterline at a wall); a deep pool's surface keeps the
        // compensation.  Needs transferCompensationSurfaceBand > 0.  Off: the band near all air.
        bool transferCompensationThinOnly = false;
        // transferCompensationMaxShare L (2026-11-30, the rig's impact rebound): each round trip's correction on a face is
        // bounded to L times the local speed (the target field's three components at the face; one round trip: its own
        // component).  The compensation exists to restore the transfer's filtering of a resolved field, about
        // 0.02 (k dx)^4 per axis per step; a correction as large as the velocity itself (a jet meeting the floor or the
        // pool, a sheet thinner than a cell) is sharpening, not compensation, and fed the impact rebound.  The grid's
        // projected motion is not touched.  0 = no bound (as before).  NUMERICAL DEVICE (transfer).
        float transferCompensationMaxShare = 0.0f;
        // Particles are held half a cell off every box wall (a particle on the plane loses its speed towards
        // the wall each step, the first half cell stays empty and the transfer there is one-sided: in the
        // Taylor-Green box that band was the whole remaining loss per step once the two devices above were on).
        // particlesToWalls: the bound at a closed box wall is the wall itself (0.01 cell off it, as in front of
        // an inflow face since step 13).  NUMERICAL DEVICE (where the particle sampling ends).  Off = before.
        bool particlesToWalls = false;
        // liquidSurfaceByFraction (2026-11-30, plan step 45: the loss at a free surface).  The liquid mask marks every
        // cell that holds a particle, but the ghost-fluid surface (ghostFluidTheta) puts the surface where the mass
        // splat's liquid fraction crosses 0.5.  A surface cell under half full is then a liquid cell with theta
        // clamped to its minimum: the surface the pressure sees jumps half a cell up when the first particle enters
        // the cell above and stays there until that cell is half full.  On: a cell under half full that touches
        // air and touches a cell at least half full is air in the step (pressure, gravity, viscosity, the
        // extrapolation that its particles read), so the mask and theta agree on one surface, the splat's 0.5
        // level.  Sparse water away from resolved water (drops, films) keeps the old rule.  Single phase, needs
        // ghostFluidSurface.  NUMERICAL DEVICE (where the free surface is).  Off = before, to the bit.
        bool liquidSurfaceByFraction = false;
        // wallGhostMirror (2026-11-30, plan step 45: why particlesToWalls blew up in the rig).  A particle on a box wall
        // reads (quadratic kernel) the first layer of velocity faces inside the wall with weight up to 0.5 per axis.
        // Those faces hold the extrapolated value, or 0 where they are "deep" (the edge where two walls meet, held at
        // zero even with free-slip walls).  A particle at a dry floor-side-wall edge then saw a one-sided field, its
        // APIC gradient grew (du/dz -1,100 1/s), its own transfer pushed larger values onto the open faces and it
        // sped up every step (1.7 -> 4.2 m/s in 8 steps; with the pressure reflection the gain was larger: 4,000 m/s).
        // On: before the particles read the field, the first ghost layer behind every closed box wall is the mirror
        // image of the open side: the tangential components even (free-slip walls) or odd (no-slip walls), the wall-
        // normal component odd about the wall face (2 u_wall - u_mirror, so an inflow face keeps its value).  Corners
        // combine the mirrors.  The open top and the outlet side (Params::openTop, outletPlusX) have no ghosts.
        // Single phase.  NUMERICAL DEVICE (the wall's ghost values, i.e. where a particle's sampling ends); meant with
        // particlesToWalls.  Off = before, to the bit.
        bool wallGhostMirror = false;
        // Water thinner than half a cell on the floor (2026-11-30, plan step 46; plan row 17 "film pressure").  At 2 mm
        // cells the sheet the jets throw on the dry floor is 0.1-1 mm deep.  The pressure solve counts its cells as liquid
        // whose surface (ghost theta) sits at the clamp 0.05 of a cell: every rim and dry hole of such a sheet is pushed
        // at about g, whatever its depth (shallow water: g h / dx), so the sheet runs ahead and never rests; and a
        // one-cell no-slip floor (freeSlipWalls off) brakes the 2-4 mm body as hard as the sheet (the rig's body front
        // ran at ~0.2 m/s; a real fed front at this flow runs 0.4-0.7 m/s).
        // filmFloorPressure: a cell of the first open row over the box floor whose column holds less than half a cell
        // of water (counted from the particles: depth h = N V_p / dx^2 up the column to the first empty cell) is air in
        // the pressure solve; the faces between such cells (or a dry cell) get the shallow-water push -g dh/dx instead.
        // filmFloorFriction: the floor's friction on the first row of faces over the box floor from a laminar film,
        // tau = 3 mu u / h (the half-parabola of a fully developed film of depth h; Nusselt), applied implicitly to that
        // row as a force on min(h, dx) of water: u /= 1 + 3 nu dt / (h min(h, dx)).  A 0.3 mm sheet is braked at 33 1/s,
        // a 3 mm layer at 0.3 1/s.  Meant with free-slip box walls (the model is the floor's friction).
        // Single phase, CUDA backend only (Water3DRun refuses them on the CPU).  PHYSICS (shallow water, laminar film
        // friction) applied with a NUMERICAL DEVICE (the depth from the particle count; fully developed profile assumed:
        // a film younger than h^2 / nu has more friction than this).  No surface tension or contact line: a sheet
        // thinner than a puddle (2 l_c sin(theta / 2), ~3 mm on glass) still spreads, slowly.  Off = before, to the bit.
        bool filmFloorPressure = false;
        bool filmFloorFriction = false;
        // filmWallsAsSet (2026-12-04, bug scan S1 / review E2): with the film model the box walls keep the condition that
        // was set (freeSlipWalls, viscositySlipWalls), in every stage.  Before, the recipe made the box walls free slip
        // for the transport whenever the film model was on (so the film's own friction was not doubled by the no-slip
        // ghost row), while the viscosity solve kept its no-slip walls: the glass was no-slip in one stage and free slip
        // in the other, the floor got the viscosity's wall term AND the film's friction (+67 % where the sheet is one
        // cell deep), and the records said "free slip".  On:
        //  - transport: the floor's ghost row is the even (free-slip) image only in film columns (both columns of the
        //    face under half a cell deep: the first face row there carries the film's depth-mean velocity, and an odd
        //    image would make the particles in a 0.3 mm film read a sixth of it); everywhere else, and on the glass, the
        //    walls' own condition;
        //  - film friction: only what the viscosity solve does not already apply: the rate 3 nu / (h min(h, dx)) less
        //    the solve's own first-row wall term (2 nu / dx^2 with the wall on the face, nu / dx^2 otherwise, 0 with
        //    free-slip viscosity walls), not below 0.  At one cell of depth the two together give 3 nu / dx^2, the
        //    Nusselt film's rate; from 1.5 cells on the film adds nothing.
        // Card only (as the film model).  Off = before, to the bit.
        // FAILED ITS TEST on 2026-12-04 (round 16b, video-1 set at 2 mm, three fills): one fill blew up to 8.5e6 m/s,
        // one ended in non-finite values at 0.35 s, the third ran with the front at 154 mm after 1 s against 246 mm
        // (fed front without plates: 131 against 232 mm); with free-slip walls set it changes nothing, as it should.
        // The ghost row that switches between the even and the odd image as a column's depth crosses half a cell is the
        // likely cause (not located).  WITHDRAWN from the options, the settings and the Inspector; left here as a parked
        // experiment (Water3DRun --param filmWallsAsSet=1 --param freeSlipWalls=0 with --film 1).  What bug scan S1 asked
        // for and has: the line RIG_WALLS says what each surface is in each stage.  What stays as it was: with the film
        // model the box walls are free slip in the transport and hold the water through the viscosity solve.
        bool filmWallsAsSet = false;
        // filmContactAngleDeg (2026-11-30, plan step 46; with filmFloorPressure): the smallest contact-line rule.  At a
        // film's dry edge the push is the spreading force per unit length, rho g h^2 / 2 - sigma (1 - cos theta), on the
        // edge's water (theta: the advancing contact angle; sigma: Params::surfaceTension, or 0.072 N/m if that is 0), and
        // never backwards (the line is pinned, not pulled back): a sheet thinner than the puddle depth
        // 2 l_c sin(theta / 2) does not spread by its own weight.  0 = no capillary term (the plain shallow-water push).
        // PHYSICS (the puddle balance; de Gennes, Brochard-Wyart & Quere 2004, ch. 2) with an ASSUMED angle (not measured).
        float filmContactAngleDeg = 0.0f;
        // rimSpillHeight (2026-11-30, plan step 60: open air above the rig's rim): the box's -x and both z walls are the
        // trough's glass only up to this height above the box's inner floor (m); above it the grid goes on as open air.
        // A liquid particle above that height that reaches half a cell from one of those walls has gone over the glass:
        // it is removed and counted in particlesSpilledRim (not in particlesLeftDomain); one that leaves through the open
        // top is counted in particlesLeftTop.  The +x side is the outlet (Params::outletPlusX) as before.  Single phase, CUDA
        // backend only.
        // MODEL CHOICE (the spilled water is not followed outside the trough).  0 = off (as before).
        float rimSpillHeight = 0.0f;
        // rimWallsOpen (2026-12-01, with rimSpillHeight): above the rim the border cells of the -x and both z walls are
        // open cells (air at p = 0 in the pressure solve, like the outlet) instead of solid.  Without it the glass went on
        // above the rim as a solid wall for the pressure while the particles that reached it were deleted: the solve held
        // water against a wall that is not there, the density projection saw the deleted particles as a deficit, and
        // both pulled water into the wall (single particles at 3.0-3.4 m/s along the glass at the rim, bound ~2.3).  The
        // mirrored ghost faces (wallGhostMirror) stop at the rim too; the glass's top face stays a solid face.  Single
        // phase, CUDA backend only.  MODEL (where the glass ends).  Off = as before.
        bool rimWallsOpen = false;
        // solidSurfaceFacesClosed (2026-12-01, the step-60 blow-up): an SDF solid's face that lies exactly in a plane of
        // cell faces (the rig's plates, pins and outlet-wall posts end at the rim, 100 mm = 50 cells; the outlet wall's
        // faces at x 500 / 506 mm and the notch's sides) has its solid distance zero there up to the rounding of the
        // solid's float placement (~1e-9 m), and the face's open fraction came from the signs of those rounding errors:
        // a face on a plate's top could be open over a cell that is 0 % open, a cut cell of no volume beside the water.
        // On: a face sample within 1e-5 of a cell of the surface counts as inside, so such a face is closed (the cell
        // under it is then covered, i.e. solid).  The solids are rebuilt when it changes.  NUMERICAL DEVICE (a rule for
        // the degenerate case of the cut-cell geometry).  Off = before, to the bit.
        bool solidSurfaceFacesClosed = false;
        // solidSliverCellsClosed (2026-12-02, rig leftovers item 1: the 1 mm blow-ups at walls on cell-face planes): an SDF cut
        // cell whose open volume is under one particle's share at the rest density (1 / particlesPerCell, the sliver rule of the
        // liquid mask) is closed: all six of its faces shut, so the cell is covered (solid).  Without it such a cell keeps every
        // face the geometry gives it: a wall 0.01 mm past a plane of cell faces (or exactly on it, where rounding decides) left a
        // cell of 0-1 % volume whose face toward the water was 88-100 % open, a pressure face into a cell no particle can fill;
        // the faces there grew 13-17 % a step whatever the step (7 of 7 such runs blew up).  Covers solidSurfaceFacesClosed's
        // exact-plane case too.  The solid then reaches up to 1/8 cell further at such a place.  The solids are rebuilt when it
        // changes.  NUMERICAL DEVICE (cut-cell geometry).  Off = before, to the bit.
        bool solidSliverCellsClosed = false;
        // solidBoxFacesHeld (2026-12-03, review E3): where an SDF solid stands on the floor or against a wall (plate feet,
        // pins, the outlet wall, the straightener's bars), the faces of the box's own closed wall plane that lie inside
        // the solid are held at zero like the rest of that plane.  Before, a face an SDF solid closes was never held:
        // under a vertical plate the floor's faces kept the vertical velocity the extrapolation brought from the water
        // beside the plate; the particles at the plate's foot read it (kernel weights up to 0.4) and so did the wall's
        // ghost mirror.  The floor is the floor under a plate too (no flow through it).  Both backends.  Off = before,
        // to the bit.
        bool solidBoxFacesHeld = false;
        // transferEdgeTruePositions (2026-12-01, THE CAUSE of the step-60 blow-up): the quadratic stencil of a particle
        // within 1.5 cells of the grid's edge reaches nodes outside the arrays.  The particle-to-grid scatter drops them
        // on the card (the CPU folded them onto the edge node); the grid-to-particle gather (and the compensation's round
        // trip) read the edge node's value instead, which is a constant extension, but took the APIC moment from the
        // CLAMPED node position: the edge row counted twice at the same height, so sum w (x_node - x_p) != 0 and the
        // particle's affine matrix got a term proportional to its own velocity (du/dy ~ -u / dx).  Its next scatter
        // then pushed larger values onto the faces below, and it sped up every step.  With a closed box the edge is
        // two solid border rows away from any particle, so it never showed; an open top (Params::openTop, the rig's
        // --rig-air-mm) has no border row above, and splashes reach it (0.8 L/s: 4.2 -> 7.3 m/s faces in 5 steps at the
        // grid's top row, then the time step collapsed).  On: the gather uses every node's true position (value: the
        // edge node's, a constant extension) and the CPU scatter drops nodes outside the grid as the card does.
        // NUMERICAL DEVICE fix (where the transfer ends).  Off = before, to the bit.
        bool transferEdgeTruePositions = false;
        // Single-phase level set (2026-12-02, plan step 30: a smoother water surface, and the curvature surface tension
        // (step 31) needs).  phi, a signed distance of the free surface at the cell centres (negative in the water,
        // |grad phi| = 1 within 4 cells), rebuilt every step from the liquid particles on the card
        // (Water3D/water3d_cuda_levelset.cuh): near the surface, after Zhu & Bridson (2005, sec. 4.1), x_bar = the
        // weighted mean of the particles within R (w = (1 - d^2 / R^2)^3) and phi = |x - x_bar| - r; mirror images of
        // the particles behind the closed box walls and the nearest SDF solid face stand for the wall (the surface meets
        // a wall level); then redistanced from the zero crossings.  Built, not advected: the particles carry the water,
        // so phi cannot drift from them, and the C2 kernel makes it a smooth function of their positions.
        // levelSetGhost: the ghost-fluid surface (ghostFluidSurface, needed) at the level set's zero crossing on a
        // liquid-air face whose liquid cell is inside the level set and whose air cell is outside it; every other face
        // keeps the mass splat's theta.  levelSetMask: the liquid mask follows the level set: a cell inside it is liquid
        // (also a hole without particles inside the water), a cell with particles outside it that touches air and
        // touches a cell inside it is air (it replaces liquidSurfaceByFraction); water the level set does not resolve
        // (drops, sheets under a cell away from resolved water) keeps the occupancy rule.  levelSetKernel R and
        // levelSetRadius r in particle spacings (dx / ppc^(1/3)): a flat surface of uniform particles sits at
        // |x - x_bar| = 0.246 R, so r = 1.0 at R = 4 keeps it at its height.  R is the surface's smoothing length.
        // Single phase, CUDA backend only (Water3DRun refuses them on the CPU).  NUMERICAL DEVICE (where the free surface
        // is).  Off = before, to the bit.
        bool levelSetGhost = false;
        bool levelSetMask = false;
        float levelSetKernel = 4.0f;
        float levelSetRadius = 1.0f;
        // capillaryPressure (2026-12-02, plan step 31): surface tension as a pressure jump.  At every liquid-air face of
        // the projection's pressure solve the air side's pressure is sigma kappa / rho (Laplace; ghost fluid as Kang,
        // Fedkiw & Liu 2000) instead of 0, placed at the mass splat's crossing (the same theta as the solve), with
        // kappa = div(grad phi / |grad phi|) of the level set above (built every step while this is on, whatever
        // levelSetGhost / levelSetMask say), smoothed by capillarySmoothPasses [1 2 1]^3 passes over the cells within 1.5
        // cells of the surface and interpolated to the crossing.  sigma: Params::surfaceTension, or 0.072 N/m if that is
        // 0; liquidDensity.  Only the projection carries it (not the density correction or gravity's move solve).
        // Resolution: the jump fades out between |kappa| dx = capillaryKappaFade and twice that (a radius of curvature
        // the level set does not resolve gets no tension), and is 0 in the capillaryFloorBand cell rows over the box
        // floor (thin water and its contact line, the film model's region; the level set meets the floor at 90 degrees).
        // At the box walls and SDF solids the level set's mirror images give a 90-degree contact angle with a free
        // contact line.  The explicit step limit capillaryStepFactor x sqrt(rho dx^3 / (4 pi sigma)) (Brackbill, Kothe &
        // Zemach 1992, free surface: 2.97 ms at 2 mm) joins the cap in timeStepLimits.  The factor is measured (plan step
        // 31): at 2 mm a drop of 10 cells at rest broke up within 6 s at 2 and 1 ms and stayed at rest at 0.7 ms (0.235:
        // 0.70 ms); the ghost-fluid theta floor 0.05 makes the stiffest capillary mode about 1 / sqrt(0.05) faster than
        // sqrt(sigma k^3 / rho), i.e. (4 sqrt(0.05) / pi) = 0.285 of Brackbill's limit.  Drops of 5 cells broke up at every
        // step tried (curvature noise).  Single phase, CUDA backend only.  PHYSICS (the
        // Laplace pressure) where the curvature is resolved (radius >= ~2.5 cells: ripples of 20 mm and up at 2 mm,
        // drops of 5 cells and up); NUMERICAL DEVICE: the smoothing and the fade.  Off = before, to the bit.
        bool capillaryPressure = false;
        int capillarySmoothPasses = 2;
        float capillaryKappaFade = 0.5f;
        int capillaryFloorBand = 2;
        float capillaryStepFactor = 0.235f;
        // filmEdgeBrake (2026-12-02, plan step 31; with filmFloorPressure and filmContactAngleDeg > 0): the film's dry
        // edge rule also BRAKES an advancing edge.  The edge's force per unit length, rho g h^2 / 2 - sigma (1 - cos
        // theta_d), acts whatever its sign, with the dynamic angle of Cox-Voinov, theta_d^3 = theta^3 + 9 Ca ln(L /
        // lambda), Ca = mu U / sigma (U: the edge's speed toward the dry side; mu = viscosity x liquidDensity, or 1 mPa s
        // when viscosity is 0), solved implicitly for the new speed; it can stop (pin) the edge but never pulls it back (a
        // receding line stays pinned, the step-46 rule).  filmCoxVoinovLog = ln(L / lambda) (assumed 14: L ~ 1 mm,
        // lambda ~ 1 nm); 0 = the static angle alone.  PHYSICS (the contact line's force; Voinov 1976, Cox 1986) with an
        // ASSUMED angle and log factor, on half a cell of the edge's water (NUMERICAL DEVICE: where the force acts).
        // Card only, as the film.  Off = before, to the bit.
        bool filmEdgeBrake = false;
        float filmCoxVoinovLog = 14.0f;
        // Reseeding moves a particle from a crowded interior cell to a sparse neighbour; the created particle
        // took the trilinear grid velocity and a zero affine matrix: a PIC-like reset of that particle, a small
        // damping wherever particles are moved (0.07 x water in the Taylor-Green box once the rest was fixed).
        // reseedAffine: it reads its velocity and its affine matrix from the field every other particle read
        // this step, with the transfer's own kernel.  NUMERICAL DEVICE.  Single phase with APIC.  Off = before.
        bool reseedAffine = false;
        // The viscosity is solved before the pressure, so a no-slip wall the viscosity holds at rest ends
        // the step with a slip of (the step's pressure push along the wall): 1.4 % of the gap speed at the
        // channel's plates, 7.4 % in the worst places (step 12).  viscosityPressurePredictor: the last
        // step's pressure push (scaled to this step's dt) is added before the viscosity solve and taken out
        // again after it, so the viscosity holds the wall for the field the projection is about to make;
        // the slip left is the change of the push from one step to the next (incremental pressure
        // correction, Goda 1979 / van Kan 1986, written so the pressure solve itself is untouched).
        // NUMERICAL DEVICE (time splitting).  Single phase.  Off = before.
        bool viscosityPressurePredictor = false;
        // stepSpeedWaterFaces (2026-12-02, rig leftovers item 2): the step rule's cell-crossing speed is the fastest face that
        // carries water - a face of a liquid cell or of a cell next to one (26 neighbours: every face a liquid particle's
        // quadratic stencil can read) - instead of the fastest face anywhere.  Off, ghost faces deep in solids and faces
        // extrapolated into the air two or more cells from the water set the step too (plan step 55: a spike there shortened
        // the step to nanoseconds).  Stats::maxWaterFaceSpeed holds that speed (the card always fills it; the CPU when on).
        // Single phase.  NUMERICAL DEVICE (the step rule).  Off = before, to the bit.
        bool stepSpeedWaterFaces = false;
        // isolatedDropsBallistic (2026-12-02, rig leftovers item 4: lone particles speeding up beside the no-slip plates at high
        // flow): a liquid particle in a cell that holds liquid particles while none of its 26 neighbours does (a drop smaller
        // than a cell, alone in the air) moves ballistically for the step: its velocity gains gravity, its affine matrix is
        // zero, it moves with the mean of its old and new velocity; it does not read the grid.  The grid cannot resolve such a
        // drop (no pressure, viscous or wall field of its own): read through the transfer, the wall-friction mirror and the
        // extrapolation it fed its own affine term and sped up 19-30 % a step beside plates A and B (2 runs at 0.8 L/s; one
        // test particle 1.3 mm from plate B went from 9 to 4,000 m/s in 11 ms).  It rejoins the grid when it comes next to
        // water.  The solid push-out and the box bounds apply as before.  Single phase, CUDA backend only.  MODEL (a detached
        // sub-cell drop is ballistic; air drag ignored).  Off = before, to the bit.
        bool isolatedDropsBallistic = false;
        // isolatedDropsPinned (2026-12-03, bug scan S2): a ballistic drop that touches the floor, a wall or an SDF solid is
        // held by its contact line.  Before, such a drop was "alone in the air": the wall took its speed towards the wall
        // and nothing took its speed along it, so a drop put on the dry floor at 0.5 m/s slid at 0.5 m/s for good.  A real
        // drop of this size is stopped by contact-angle hysteresis: the retention force F = sigma w (cos theta_R -
        // cos theta_A) (Furmidge 1962), w = the contact width of a spherical cap of the drop's volume at the advancing
        // angle; the drop's speed along the surface falls by F / m per second until it rests, and a drop at rest stays
        // while gravity along the surface is smaller than F / m.  One particle at 2 mm cells (1 mm^3): 23 m/s^2, so it
        // stops within 22 ms from 0.5 m/s and stays put on a vertical wall; a cell's 8 particles (8 mm^3): 5.7 m/s^2, it
        // runs down a wall and stops on a floor.  theta_A = dropAdvancingAngleDeg, theta_R = dropRecedingAngleDeg (30 and
        // 10 degrees: ASSUMPTIONS for glass that is not perfectly clean, like the film's angle; to be confirmed for the
        // real rig).  sigma: Params::surfaceTension, or 0.072 N/m if that is 0.  Touching = within the radius of a sphere
        // of the drop's volume from a closed box wall or an SDF solid's surface, at the step's start.  Needs
        // isolatedDropsBallistic; CUDA backend only.  PHYSICAL MODEL with assumed angles; the viscous drag inside the drop
        // is left out (about 20 times smaller at 0.5 m/s).  Off = before, to the bit.
        bool isolatedDropsPinned = false;
        float dropAdvancingAngleDeg = 30.0f;
        float dropRecedingAngleDeg = 10.0f;
        // densitySurfaceDepth (2026-12-02, rig leftovers item 3: small waves damped more on finer grids): metres; > 0: the
        // liquid cells within this depth of air (26 neighbours, rounded to whole cells) count as surface cells for the density
        // projection (only an over-compression beyond the 0.3 band is corrected there, at a quarter of the rate).  Without it
        // that zone is what the density blur reaches, 3 cells: 6 mm at 2 mm, 3.75 mm at 1.25 mm, 3 mm at 1 mm, so on a finer
        // grid a 4 mm wave moved through cells the projection treated as deep water and corrected (the thin-slice slosh: 4 mm
        // wave 1.94 / 4.96 / 5.68 % a period at 2 / 1.25 / 1 mm; with the projection off at 1.25 mm 2.95 %).  6 mm keeps the
        // validated 2 mm behaviour in millimetres.  Single phase, CUDA backend only.  NUMERICAL DEVICE.  0 = off, as before.
        float densitySurfaceDepth = 0.0f;
        // densityNoMeanTerm (2026-12-02, rig leftovers item 3, a test): the density projection without its mean term (the
        // interior cells' mean error, added to every interior cell).  Off = before, to the bit.  CUDA backend only.
        bool densityNoMeanTerm = false;
        // Subgrid turbulence model (2026-11-29; 0 = off, the default: the solver before, to the bit).  An eddy
        // viscosity nu_t = (C dx)^2 D(g), g = grad u, added as the stress 2 nu_t S, S = (g + g^T) / 2 (full tensor,
        // explicit) after the viscosity solve, before the projection.  A PHYSICAL MODEL of the eddies smaller than a
        // cell (the effect of motion the grid cannot hold), not resolved physics.  Single phase, card only (the CPU
        // step ignores it).  No model in a cell next to a wall, a plate or a cut cell (the grid's velocity there mixes
        // the walls' mirror values; both operators below go to zero at a resolved wall anyway).
        //   1 = WALE (Nicoud & Ducros 1999, Flow Turbul. Combust. 62:183-200; written as in Ducros, Nicoud &
        //       Poinsot 1998, eqs. 3.1 and 5.2): D = (Sd:Sd)^(3/2) / ((S:S)^(5/2) + (Sd:Sd)^(5/4)),
        //       Sd = (g g + (g g)^T) / 2 - tr(g g) I / 3; C = 0.5.  Zero for pure shear, NOT zero for solid-body
        //       rotation (about 0.9 x the rotation rate: Baya Toda et al. 2010, table 1), so it damps laminar vortices.
        //   2 = sigma model (Baya Toda, Cabrit, Balarac, Bose, Lee, Choi & Nicoud 2010, CTR Summer Program, eq. 2.3;
        //       Nicoud et al. 2011, Phys. Fluids 23:085106): D = s3 (s1 - s2)(s2 - s3) / s1^2 with s1 >= s2 >= s3 the
        //       singular values of g; C = 1.5.  Zero for any two-dimensional flow, pure shear, solid-body rotation and
        //       axisymmetric or isotropic expansion; cubic in the wall distance.
        int subgridModel = 0;
        float subgridConstant = 0.0f;    // the model's C; 0 = the published one (WALE 0.5, sigma 1.5)
        float subgridMaxCfl = 0.1f;      // NUMERICAL DEVICE: nu_t dt / dx^2 is held at or below this (explicit step; counted)

        // Zhu & Bridson recommend 8 particles per cell (2x2x2) in 3D.
        int particlesPerCell = 8;
        int borderThickness = 2;
        int maxParticles = 4000000;

        int maskDilations = 0;
        int extrapolationIters = 6;        // layers of air velocity; CFL<1 + 1.5-cell stencil need < 4
        int pressureIters = 200;           // deprecated (no longer used)
        int pressureMGVCycles = 200;       // MGPCG iteration cap
        int pressureMGCoarseIters = 80;
        // 2026-12-04 (speed work): the coarsest level's sweeps on the card when the water has a free surface
        // (!liquidFillsBox); 0 = pressureMGCoarseIters.  Measured with 6 against the default: the same iterations per
        // step in the rig (2 mm 11.2 -> 10.8, 4 mm 19.0 -> 18.5, 1.25 mm 5.31 -> 5.31), the tap and the glass, a step
        // 3-13 % cheaper; in a full box the coarse solve matters (channel 26.1 -> 29.9 iterations with 8, Taylor-Green
        // 7.6 -> 9.4), so the full box keeps pressureMGCoarseIters.  The solve ends at the same tolerance either way.
        int pressureMGCoarseItersFreeSurface = 6;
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
        // The liquid fills the box (single phase): a closed box completely
        // full of water, or a closed conduit with an inlet and an outlet.
        // Every open cell is liquid, also one that holds no particle: with
        // no air in the box such a cell is a gap in the particle sampling,
        // not a cavity.  Off, a gap of more than kEnclosedVoidCells cells is
        // an air cell, p = 0 inside the water: a strained full box opened
        // slabs of empty cells through its depth (lattice seeding, 2026-11-23)
        // and the liquid around them ran at 1-4 m/s (step 7 channel).
        // solidTest.noLiquidExtend switches it off too.
        bool liquidFillsBox = false;
        // Outlet on the +x side of the box (single phase; plan step 8,
        // 2026-11-23): the wall cells at x max inside the box's cross-section
        // are open cells at fixed pressure (p = 0, air cells in the solve) and
        // a particle that reaches them leaves (counted in
        // Stats::particlesLeftDomain, like the open top).  With
        // ghostFluidSurface on, the p = 0 plane follows the particle count of
        // the last cell (theta); off, it sits at the outlet cells' centres.
        // Gravity is not balanced there (p = 0 at every height): a conduit
        // with an outlet runs with gravity folded into the pressure (gravity
        // 0, uniform water, no free surface).
        bool outletPlusX = false;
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
        // Inlets and the density projection (plan step 13, 2026-11-25; step
        // 12 found the device moving the flow along a conduit: 0.93 Q behind
        // the inlet rising to 1.015 Q at the outlet).  Both on by default;
        // both off = the behaviour before, to the bit.
        // inflowParticlesToFace: in front of an emitter's inflow face on the
        // box border, particles may sit between the face and the half cell
        // the walls otherwise keep them from (water3d_common.h,
        // inflowAxisBounds), so the inlet's first cell fills.
        bool inflowParticlesToFace = true;
        // The density projection as a second solve whose push moves the PARTICLES only (fixes after plan
        // step 14, 2026-11-25; the position form of Kugelstadt et al. 2021).  Off: the target divergence is
        // part of the one pressure solve, so the grid velocity carries the correction: it is not
        // divergence-free, the flow through a conduit's sections changes along it (pipe scene 0.972 Q, slot
        // with a plenum +3.7 %), the pressure carries the correction's noise, and the particles' velocities
        // take the push too.  On: the pressure solve is the plain projection (the velocity field is
        // divergence-free to its tolerance), a second solve on the same matrix gives the correction field
        // from the density target alone, and the particles' positions are moved through velocity +
        // correction while their velocities are read from the velocity only.  Costs one more solve per step.
        // NUMERICAL DEVICE.  Single phase.
        bool densityCorrectsPositions = false;
        // 2026-12-04 (speed work; an experiment switch, 0 = off = the projection's pressureMGRelativeTol): the relative
        // tolerance of the density-correction solve alone (card).  The correction is a soft push repeated every step
        // (relaxed over at least 4 steps), so an inexact answer is corrected again by the next step; whether a looser
        // tolerance is free is a measurement (volume, density error, flow through sections), not a default.
        float densityCorrectionRelativeTol = 0.0f;
        // densityMeanWithOutlet: the global mean-error term of the density
        // target (densityTargetDivergence: meanErr) in full also when the box
        // has an outlet (Params::outletPlusX).  Off (the default): with an
        // outlet only the part of the mean error beyond +-densityMeanOutletBand
        // acts.  A uniform expansion at the noise level (the duct: |mean| under
        // 5e-5) only pushes water out of the outlet and put its pressure (about
        // 0.2 Pa over 0.5 m, 10 x the laminar drop at water) into the field;
        // a real offset (the slot with a plenum: one-sided corrections at the
        // cut cells drift the mean to -0.5 %) is still taken back.
        bool densityMeanWithOutlet = false;
        float densityMeanOutletBand = 5.0e-4f;   // relative; the dead band of the global term with an outlet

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

    // Params::pressureReflectionSmoothLimit, summed over the steps since reset() (2026-12-03): how often and how widely
    // the limit acted.  A smooth flow must show limitedSteps = 0 (the limit is for impacts only).
    struct ReflectionLimitTotals {
        long long steps = 0;          // steps taken with the reflection on
        long long limitedSteps = 0;   // ... in which at least one cell was limited
        double limitedCells = 0.0;    // sum over the steps of Stats::reflectionLimitedCells
        double stoppedCells = 0.0;    // ... of Stats::reflectionStoppedCells
        double liquidCells = 0.0;     // ... of Stats::liquidCells
        int maxLimitedCells = 0;      // the largest count in one step
    };

    // How the pressure solves ended, summed over the steps since reset() (2026-12-03, review B9).
    struct PressureSolveTotals {
        long long steps = 0, solves = 0, iterations = 0, capHits = 0, breakdowns = 0;
        long long stepsWithCapHit = 0;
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
        // The fastest face that carries water (Params::stepSpeedWaterFaces; 2026-12-02): faces of liquid cells and of
        // their 26 neighbours.  Card: every step; CPU: only with the switch on (else maxSpeed).
        float maxWaterFaceSpeed = 0.0f;
        // Root-mean-square particle speed: the rest-state measure (maxSpeed is
        // dominated by a few droplets and extrapolated air faces).
        float rmsParticleSpeed = 0.0f;
        // The fastest liquid particle after the step (2026-12-03): the measure for "no water faster than physics allows"
        // (the bug scan's speed kicks were found by downloading every particle; this is kept by the step itself).
        float maxParticleSpeed = 0.0f;
        // The fastest MOVE of a liquid particle in the step (2026-12-03): the velocity its position was advanced with
        // (the projected field, through the gravity move where that is on; without the density correction's relocation).
        // With the pressure reflection the velocity a particle CARRIES between steps (maxParticleSpeed) leads the grid's
        // by r / (1 + r) of a step's push by design; this is how fast the water really went.
        float maxParticleMoveSpeed = 0.0f;
        // Params::pressureReflectionSmoothLimit (2026-12-03): the liquid cells whose pressure push was handed on only in
        // part this step, and those of them handed on nothing (an impact).
        int reflectionLimitedCells = 0;
        int reflectionStoppedCells = 0;
        // How the step's pressure solves ended (2026-12-03, review B9: a solve that stopped at the iteration cap or broke
        // down gave no signal).  All solves of a single-phase step count: the projection (and its outlet re-solves), the
        // density correction, gravity's move (the two-phase step reports none).  CPU: one per connected liquid region
        // and solve; there a cap hit is a solve that ENDED at the cap (it may have just reached the tolerance) and
        // breakdowns are not counted.
        int pressureSolves = 0;          // solves this step
        int pressureIterationsAll = 0;   // their iterations together (pressureIterations is the projection's alone)
        int pressureCapHits = 0;         // solves that stopped at Params::pressureMGVCycles without reaching a tolerance
        int pressureBreakdowns = 0;      // solves that stopped early on a vanishing search direction, tolerance not reached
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

    // Plan step 15 (ground truth, Water3DRun --truth): keep a copy of the face velocity as the projection left it
    // (boundary values set, extrapolated into the faces no liquid cell defines), taken just before the SDF solids'
    // face constraint writes into u, v, w the closed faces' tangential velocity and, with wall friction, the
    // velocity mirrored through the solid's surface on open faces whose centre lies in the solid (constrainSolidFaces:
    // the field the particles read there, not the divergence-free one).  Single-phase steps of both backends; the
    // card's copy comes to the host with syncHostAll.  Off by default: nothing is kept, the step is unchanged.
    // Empty until a step ran with the switch on.
    bool keepProjectedField = false;
    std::vector<float> projectedU, projectedV, projectedW;
    // With keepProjectedField (2026-11-30, value files): the projection's own cell types (0 air, 1 fluid, 2 solid or an
    // outlet cell shut for that solve) and its target divergence [1/s] (density projection + emitter sources; 0 without
    // them), taken right after the projection's last solve.  The divergence the solver reports
    // (Stats::postProjectionMaxDivergence) is |div - target| over these fluid cells, faces next to a type-2 cell counted 0.
    std::vector<uint8_t> projectedCellType;
    std::vector<float> projectedDivTarget;

    float targetMass = 0.0f;
    float desiredMass = -1.0f;
    int particlesLeftDomain = 0;   // outflow through the open top since the last reset
    int particlesSpilledRim = 0;   // Params::rimSpillHeight: liquid particles removed over the rim (a side or the inlet wall)
    int particlesLeftTop = 0;      // Params::rimSpillHeight: liquid particles that left through the open top (2026-12-01)
    int reseededLastStep = 0;      // particles spawned / deleted by the last reseeding pass
    int thinnedLastStep = 0;

    // Ink (plan step 9).  A port is a rectangle on an emitter's face: a
    // particle that emitter creates with its face point inside the rectangle,
    // at an emission time when the port is open, gets ink 1 of the port's
    // colour.  The time is the particle's own emission time inside the step,
    // so a pulse edge falls between two particles, not on a step boundary
    // (the step itself is never split: the flow stays what it is without ink).
    struct InkPort {
        int emitter = 0;          // index into the emitters
        float lo[3] = {0, 0, 0};  // grid metres; only the two axes in the face are tested
        float hi[3] = {0, 0, 0};
        int colour = 0;           // 0 or 1 (ink); 0, 1 or 2 for the dye's ports (its channel)
        float start = 0.0f;       // s (simulated, emitter clock)
        float on = 0.0f, off = 0.0f;   // s; off <= 0: continuous from start
        // Round (2026-11-28): the port is the ellipse inside the rectangle lo..hi (a circle when it is square)
        // instead of the whole rectangle: the dye's "jets" layout.  The ink's ports honour it too.
        bool round = false;
        // The point (a, b) of the face (the two axes of the face, grid metres) lies in the port.
        bool covers(int axisA, int axisB, float a, float b) const {
            if (a < lo[axisA] || a >= hi[axisA] || b < lo[axisB] || b >= hi[axisB]) return false;
            if (!round) return true;
            const float ra = 0.5f * (hi[axisA] - lo[axisA]), rb = 0.5f * (hi[axisB] - lo[axisB]);
            if (!(ra > 0.0f) || !(rb > 0.0f)) return false;
            const float da = (a - 0.5f * (lo[axisA] + hi[axisA])) / ra, db = (b - 0.5f * (lo[axisB] + hi[axisB])) / rb;
            return da * da + db * db <= 1.0f;
        }
        bool openAt(double t) const {
            if (t < (double)start) return false;
            if (!(off > 0.0f)) return true;
            const double period = (double)on + (double)off;
            return std::fmod(t - (double)start, period) < (double)on;
        }
    };
    std::vector<InkPort> inkPorts;
    // How a particle the reseeding moves gets its ink (the deleted particle
    // sits one cell away from the new one): keep = the deleted particle's ink
    // (exact bookkeeping, the ink jumps up to one cell); nearest = the ink of
    // the nearest particle already in the new cell (sharp edges, not exact;
    // the deleted one's when the cell is empty).  Deliberate errors for the
    // gate: zero = the moved particle loses its ink; blend = the mean of the
    // two (mixes colours).  Default nearest (2026-11-24): in the channel the
    // reseeding moves every particle about 3 times in 30 s, inked ones as
    // often as the rest, and keep then spreads the ink by a cell per move
    // (14 % more inked cells after 30 s); nearest misses the bookkeeping by
    // 1.2-1.8 % of the ink put in over 30 s.
    enum class InkMoved : int { Keep = 0, Nearest = 1, Zero = 2, Blend = 3 };
    InkMoved inkMoved = InkMoved::Nearest;
    bool inkEnabled = false;       // ink work on (ports set): reseeding passes ink, the counters run
    bool inkTestUnsorted = false;  // deliberate error (CUDA): the sort leaves the ink where it was
    bool inkTestSkip = false;      // deliberate error: a port inks only every other particle it creates (holes)
    // Bookkeeping since the last reset, per colour (particles x ink): put in
    // by the ports, left through the outlet or the open top, and the
    // reseeding's moves (all, and those whose deleted particle held ink).
    double inkEmitted[2] = {0.0, 0.0};
    double inkLeft[2] = {0.0, 0.0};
    long long reseedMovesTotal = 0, reseedMovesInked = 0;
    // Params::subgridModel (2026-11-29): the eddy viscosity since the caller last cleared these (card steps): the
    // largest value, the sum over the cells where the model is on and their count, the cells held at subgridMaxCfl.
    double subgridNuMax = 0.0, subgridNuSum = 0.0;
    long long subgridCells = 0, subgridClamped = 0, subgridSteps = 0;
    void resetSubgridCounters() { subgridNuMax = subgridNuSum = 0.0; subgridCells = subgridClamped = subgridSteps = 0; }
    void resetInkCounters() {
        inkEmitted[0] = inkEmitted[1] = inkLeft[0] = inkLeft[1] = 0.0;
        reseedMovesTotal = reseedMovesInked = 0;
    }

    // Dye (2026-11-27; Water3D/water3d_dye_core.h has the scheme): a smooth passive concentration, two colour
    // channels each 0..1, on a regular grid dyeFactor times finer than the water grid, carried every step by the
    // water's velocity as the projection left it (the field plan step 15 stores, inlet faces set) with a plain
    // semi-Lagrangian step (dyeMacCormack: the MacCormack correction instead, a comparison switch).  The inlet's wall cells hold the layout of dyePorts (the ink's port records: a dye cell
    // behind the inlet face takes colour c where a port of colour c open at the step's middle time covers its
    // centre, in the two axes of the face; emitter 0's x face), the outlet's wall cells let it leave, solids hold
    // none.  The flow never reads it.  Single phase only (dyeActive).  Off by default: nothing is allocated and
    // the step is unchanged.  CUDA: the field lives on the card (syncHostDye / dyeField copy it back).
    bool dyeEnabled = false;
    // Colour channels per dye cell (2026-11-28; 2 before): 0, 1, 2, shown as red, green, white.  A dye port's
    // `colour` is its channel; a layout uses the first two or all three.  Every per-colour array below has 3 entries.
    static constexpr int kDyeChannels = 3;
    int dyeFactor = 2;                // dye cells per water cell per axis, 1 or 2 (a change clears the dye)
    // false (default): the plain semi-Lagrangian step: each new value is a weighted mean of old values (bounded with no
    // limiter, blurs).  true: the MacCormack correction with the revert rule (half the blur, but in sparse dye the rule
    // only ever stops values below 0, so it creates dye: +23 % of the dye put in after 12 s with one line, 2026-11-27).
    bool dyeMacCormack = false;
    // Scheme (2026-11-28).  1 (default): tracer particles: the dye is carried by particles of its own (not the water's
    // FLIP particles; the reseeding never touches them), born at the inlet where the layout has dye, moved every step
    // through the projected velocity (RK2, the field's mean over the step at the half-way point), removed past the
    // outlet.  (The field after the solids' face constraint, the one the water's particles are moved with, was tried
    // on 2026-11-28: it is not divergence-free in the cut cells and piled 4 x more tracers onto the plates.)  Nothing is ever averaged with a neighbour, so there is no numerical diffusion; the dye grid's value
    // is the count of tracers in the dye cell / dyeTracersPerAxis^3 (sampling noise instead of blur; can pass 1).
    // 0: the grid scheme of 2026-11-27 (semi-Lagrangian; blurs an edge to 5.7 mm in 80 mm), kept for comparison.
    // A change clears the dye.  No physical diffusion in either (real dye: about 4e-10 m^2/s, below the dye cell).
    int dyeScheme = 1;
    int dyeTracersPerAxis = 2;        // tracers per dye cell along each axis where the water comes in dyed (1..3; 2 = 8 per dye cell)
    // How the tracers are counted into the dye grid (water3d_dye::tracerShares).  true (default): each tracer is
    // shared between the 8 nearest dye cells (tent weights; edges 1.1 dye cells wide, about half the grain).  false:
    // each counts in its own dye cell (edges 0.8 cells wide, more grain).  The tracers themselves are the same.
    bool dyeDepositTent = true;
    // The tracers next to SDF solids (2026-11-28, water3d_dye::tracerVelocity): within this many water cells of a
    // solid's surface the part of the tracer's velocity along the surface's normal is rebuilt (zero on the surface,
    // linear up to the value at the band's edge), so the interpolated field carries no tracer into a plate.
    // NUMERICAL DEVICE of the interpolation; the flow is not touched.  0 (default): off.  Measured 2026-11-28 with
    // all water dyed (Water3DRun --dye-fill, 10 s): 2 cells of band made the build-up at the plates worse (cells
    // within 2 mm of a plate read 1.37 on average, 27 % of them above 1.5; without it 1.00, 11 % above 1.5, 16 %
    // under 0.5): the straight-line normal velocity does not fit the slow water the solver holds next to a plate.
    // Kept as an experiment switch only; dyeFluxForm is what removes the build-up.  Takes effect at the next step.
    float dyeWallBandCells = 0.0f;
    // Tracers the push-out put back on a solid's surface since the last clear (with the band: hardly any).
    long long dyeTracersPushed = 0;
    // How the tracers read the velocity (2026-11-28, water3d_dye_core.h).  1 (default): the divergence-free
    // interpolation (a quadratic B-spline along each component's own axis, linear across it; the wall cells of the
    // tracers' copy hold the mirror image of the water beside the wall): the field the tracers move with is
    // divergence-free at every point where the grid's is, so they neither bunch nor thin out.  0: trilinear with
    // the wall cells as the water's particles read them (the scheme of 2026-11-27: tracers clustered in the wakes
    // and in the dye cell at a wall the water moves towards), kept for comparison.  Takes effect at the next step.
    int dyeTracerInterp = 1;
    // On the graphics card the tracers are put in the order of the water cells they are in every this many steps
    // (0: never).  Speed only: a tracer's slot means nothing, each tracer moves exactly as without it (2026-11-28).
    int dyeTracerSortInterval = 16;
    // The volume flux (2026-11-28, water3d_dye::mirroredFace): the tracers read velocity x open face fraction, the
    // quantity the pressure solve makes divergence-free in the cells an SDF solid cuts, so the dye neither piles up
    // on a plate nor thins out in front of it.  The cut cells then act as a layer the water seeps through: within a
    // cell of a plate the dye moves slower than the solver's velocity, and tracers may sit up to dyeSolidDepthCells
    // inside the plate's surface (not drawn, not exported; they count in the tracer totals).  false: the plain
    // velocity, tracers pushed back onto the surface (before).  Takes effect at the next step.
    bool dyeFluxForm = true;
    // The tracers at the inlet's wall and at the open outlet (2026-12-03, bug scan P2-T1; water3d_dye::WallBox):
    // false (default): the closed part of the inlet's wall is a mirror like every closed wall (only the faces behind an
    // inflow face take its value), the floor's and side walls' mirrors go on through the outlet's column, and a tracer
    // whose step ends past the outlet's plane has left wherever its y and z ended.  true: the rules before 2026-12-03
    // (tracers collected in a sheet on the inlet wall and stayed for ever at the floor's edge of the outlet), kept for
    // one release.  Takes effect at the next step.
    bool dyeWallsBefore = false;
    float dyeSolidDepthCells = 1.5f;   // how far inside an SDF solid's surface a tracer may sit with the volume flux, water cells
    bool dyeTracersOn() const { return dyeScheme != 0; }
    int dyeTracersPerAxisClamped() const { return dyeTracersPerAxis < 1 ? 1 : (dyeTracersPerAxis > 3 ? 3 : dyeTracersPerAxis); }
    float dyeTracerSpacing() const { return dyeCellSize() / (float)dyeTracersPerAxisClamped(); }   // m; each tracer stands for spacing^3 of dyed water
    // Tracers born at the inlet / gone through the outlet since the last clear, per colour; births refused because
    // the store was full (its size: the open dye cells x tracers per cell x 1.15); slots in use; the store, MB.
    long long dyeTracersIn[3] = {0, 0, 0}, dyeTracersOut[3] = {0, 0, 0};
    long long dyeTracersDropped = 0;
    long long dyeTracerSlots = 0;
    double dyeTracerStoreMB = 0.0;
    // Dye with a free surface (2026-11-29, plan row 48 as far as the rig's start-empty mode needs it; off by default):
    // the tracers ride the velocity the projection left, which is extrapolated into the air next to the water, so a
    // tracer can end a step outside the water (above a splash, beside a thin jet).  On: a tracer whose water cell is not
    // liquid and has no liquid cell among its 26 neighbours after its step has left the water; it is removed and
    // counted per colour in dyeTracersLost (the bookkeeping stays exact: in = inside + out + lost).  Off (default): no
    // such rule (the full channel: every open cell is water); the step is unchanged.  NUMERICAL DEVICE (it keeps the
    // dye where the water is; real dye cannot leave the water either).
    bool dyeFreeSurface = false;
    long long dyeTracersLost[3] = {0, 0, 0};
    long long dyeTracersAlive() const { return dyeTracersIn[0] + dyeTracersIn[1] + dyeTracersIn[2] - dyeTracersOut[0] - dyeTracersOut[1] - dyeTracersOut[2]
                                               - dyeTracersLost[0] - dyeTracersLost[1] - dyeTracersLost[2]; }
    // The tracers themselves for writing them out (the tracer scheme): 4 floats each, x, y, z in grid metres and the
    // colour channel (0 | 1 | 2).  On the card they are downloaded first (16 bytes each).
    const std::vector<float>& dyeTracers();
    std::vector<InkPort> dyePorts;
    // Dye sources inside the water (2026-12-01, plan step 62: dye ports on the rig's plates; empty by default, and then the
    // dye step is exactly as before).  Tracer scheme only.  While a source is enabled and open (start / on / off as InkPort,
    // the step's middle time), tracers of its colour are born inside its box (grid metres, all three axes) at `rate` m^3/s
    // of dyed water (one tracer per tracer spacing^3), at random places in the box.  PASSIVE: no water is added or moved
    // (a model: the marking of the water that passes the port; a real port adds a tiny flow, left out).  A box above the
    // water gives tracers the free-surface rule removes (dyeFreeSurface, counted in dyeTracersLost).
    struct DyeSource {
        bool enabled = true;
        float lo[3] = {0, 0, 0}, hi[3] = {0, 0, 0};
        int colour = 0;
        double rate = 0.0;           // m^3/s of water dyed at concentration 1
        float start = 0.0f, on = 0.0f, off = 0.0f;
        uint32_t seed = 0;           // its own random stream
        double carry = 0.0;          // tracers owed (fraction)
        uint32_t serial = 0;         // tracers born so far
        bool openAt(double t) const {
            if (t < (double)start) return false;
            if (!(off > 0.0f)) return true;
            const double period = (double)on + (double)off;
            return std::fmod(t - (double)start, period) < (double)on;
        }
    };
    std::vector<DyeSource> dyeSources;
    // Bookkeeping since the last clear, per colour, in m^3 of dye at concentration 1: put in through the inlet
    // plane, left through the outlet plane (face velocity x area x dt x value, per step).
    double dyeEmitted[3] = {0.0, 0.0, 0.0};
    double dyeLeft[3] = {0.0, 0.0, 0.0};
    float dyeLastStepMs = 0.0f;       // the last dye step (card: kernel time; CPU: wall time), ms
    long long dyeSteps = 0;
    bool dyeActive() const { return dyeEnabled && !params.twoPhase; }
    // The dye grid of the current setting (cells along x, y, z; cell size in m; cells in all).
    int dyeNx() const { return nx * dyeFactorClamped(); }
    int dyeNy() const { return ny * dyeFactorClamped(); }
    int dyeNz() const { return nz * dyeFactorClamped(); }
    float dyeCellSize() const { return dx / (float)dyeFactorClamped(); }
    long long dyeCellCount() const { return (long long)dyeNx() * dyeNy() * dyeNz(); }
    // Memory the dye takes on the backend that runs it (three 2-channel float fields, the cell types, the
    // velocity copy, the inlet layout), MB.
    double dyeMegabytes() const;
    // Concentration 0 everywhere, counters 0 (the flow is not touched).
    void clearDye();
    // The host copy of the dye, kDyeChannels floats per dye cell (colour 0, 1, 2), index i + dyeNx() (j + dyeNy() k);
    // empty before the first dye step.  On the card it is downloaded first (about 47 MB at factor 2).
    const std::vector<float>& dyeField();
    // Dye cell types (water3d_dye::kFluid / kSolid / kInlet / kOutlet), same index; empty before the first step.
    const std::vector<uint8_t>& dyeCellTypes() const { return dyeFlags; }
    // Dye inside (m^3 at concentration 1: the sum over the open dye cells of value x cell volume) and the
    // smallest and largest value of any open dye cell, per colour; sumHi: the largest sum of the colours of a cell
    // (at most 1 where the water came in dyed).  On the card reduced there (nothing copied).
    void dyeTotals(double inside[3], float lo[3], float hi[3], float* sumHi = nullptr);
    // Display only: per (i, j) of the dye grid (i fastest) the mean over the open dye cells whose centre lies in
    // zLo <= z <= zHi (grid metres) of colour 0, 1, 2 and the share of open cells in that range (0 = all solid):
    // kDyeChannels + 1 = 4 floats per pixel, dyeNx() x dyeNy().  On the card computed there; only the image is copied.
    void dyeSlabImage(float zLo, float zHi, std::vector<float>& out);
    // Display only (the viewer's dye volume, 2026-11-28): the counted dye as 4 bytes per dye cell (red, green, white
    // x 127.5; 255 where the cell is water, else all 0), index as dyeField().  dyeBlitToGL: the CUDA backend writes
    // it straight into the given OpenGL 3D texture (RGBA8, dyeNx() x dyeNy() x dyeNz(); no host copy; the OpenGL
    // context must be current); false on the CPU backend or without interop: the caller then takes
    // dyeDisplayVolume (the host copy; on the card the field is downloaded first) and uploads it itself.
    // occupancy (optional, with occBlock > 0): which blocks of occBlock^3 dye cells hold dye or lie within two cells
    // of dye (255, else 0; occDims[3] the block counts, x fastest), for the viewer's march to pass over clear water.
    bool dyeBlitToGL(unsigned int texture, std::vector<unsigned char>* occupancy = nullptr, int occBlock = 0, int occDims[3] = nullptr);
    void dyeDisplayVolume(std::vector<uint8_t>& rgba);
    // Test (Water3DRun --dye-fill): the whole channel dyed at once with tracers of one colour (see water3d_dye.h).
    void dyeFillTracers(int channel);

    int stepCounter = 0;
    BackendPreference backendPreference = BackendPreference::Auto;
    Fault faultCode = Fault::None;     // see fault(): what stopped the simulation
    std::string faultText;
    bool cudaSteppedOnce = false;      // a step ran on the card (a card missing later is DeviceFailed)
    ReflectionLimitTotals reflectionTotals;   // see reflectionLimitTotals()
    PressureSolveTotals solveTotals;          // see pressureSolveTotals()
    int stepPressureSolves = 0, stepPressureIters = 0, stepPressureCapHits = 0, stepPressureBreakdowns = 0;   // this step's (notePressureSolve)
    float stepMaxMoveSq = 0.0f;   // CPU: Stats::maxParticleMoveSpeed of this step, squared (advectParticles)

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
    // Params::pressureReflection / transferCompensation in use (single phase with APIC), else 0.
    float pressureReflectionInUse() const { return (params.useAPIC && !params.twoPhase) ? std::max(0.0f, std::min(1.0f, params.pressureReflection)) : 0.0f; }
    float transferCompensationInUse() const { return (params.useAPIC && !params.twoPhase) ? std::max(0.0f, std::min(1.0f, params.transferCompensation)) : 0.0f; }
    // The projection's time step: with the reflection the grid applies 1 / (1 + r) of the pressure push (the
    // particles carry the rest), so the pressure field stays the physical one.
    float projectionDt() const { const float r = pressureReflectionInUse(); return r > 0.0f ? dt / (1.0f + r) : dt; }
    // Whether anything in a single-phase run uses the surface tension (2026-12-03, bug scan P2-R3: the record said
    // "unused" while the film's dry edge, its brake and the capillary jump used 0.072 N/m).
    bool surfaceTensionUsedSinglePhase() const {
        const bool film = (params.filmFloorPressure || params.filmFloorFriction);
        return (film && params.filmContactAngleDeg > 0.0f) || params.filmEdgeBrake || params.capillaryPressure ||
               (params.isolatedDropsBallistic && params.isolatedDropsPinned);
    }
    // Params::pressureReflectionSmoothLimit in use (needs the reflection), else 0.
    float reflectionSmoothLimitInUse() const { return pressureReflectionInUse() > 0.0f ? std::max(0.0f, params.pressureReflectionSmoothLimit) : 0.0f; }
    // ... and the push that is smooth whatever the speed: G g0 dt / (1 + r), m/s.  g0 is the scene's gravity, but not
    // less than standard gravity (9.80665 m/s^2): the scale must not vanish in a scene without gravity (the full
    // channel), where the first steps of the inlet's ramp, water starting from rest, would otherwise count as impulses
    // (measured 2026-12-03: 17 % of the channel's cells limited over the first 30 steps with g0 = 0).
    float reflectionSmoothAllowance() const {
        const float g0 = std::max(std::fabs(params.gravity), 9.80665f);
        return std::max(0.0f, params.pressureReflectionSmoothGravity) * g0 * dt / (1.0f + pressureReflectionInUse());
    }
    bool pressurePredictorOn() const { return params.viscosityPressurePredictor && !params.twoPhase; }
    // Params::densityCorrectsPositions in use.
    bool densitySeparateOn() const { return params.densityProjection && params.densityCorrectsPositions && !params.twoPhase && params.particlesPerCell > 0; }
    // The transfer back to the particles reads the combined field (uDelta) instead of u.
    bool transferFixOn() const { return pressureReflectionInUse() > 0.0f || transferCompensationInUse() > 0.0f; }
    // A particle's velocity and affine matrix from face fields with the transfer's kernel (as gridToParticles).
    void sampleApic(Particle& p, const std::vector<float>& fu, const std::vector<float>& fv, const std::vector<float>& fw) const;
    // Params::transferCompensation: uDelta += c (target - T uDelta) on the faces the projection defined, `iters`
    // times (stepCpu); the target is uDelta on entry.
    void compensateTransfer(float c, int iters);
    // The faces the projection defined (as the extrapolation's seed): next to a liquid cell and not closed by an SDF solid.
    bool faceDefinedByProjection(int axis, int i, int j, int k) const;
    bool faceTouchesCutCell(int axis, int i, int j, int k) const;   // Params::transferCompensationCutCells
    void extrapolateReflectedChange();   // Params::pressureReflection: uDelta into the faces behind walls
    void limitReflectedChange();         // Params::pressureReflectionSmoothLimit: uDelta keeps the smooth share of the push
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
        // Params::capillaryPressure (2026-12-02, plan step 31): the explicit capillary limit, folded into the cap (binding
        // Cap when it sets dt); infinite when off
        float capillary = 0.0f;
    };
    TimeStepLimits timeStepLimits(float dtCap, float cfl, float maxSpeed, float dtFloor = 0.0f) const;
    static const char* stepLimitName(StepLimit limit);
    // The gravity limit for a given cell size (what TimeStepLimits::gravity
    // holds), for callers that have no solver of that size yet; infinite
    // when the limit is off or there is no gravity.
    static float gravityTimeStep(float cellSize, float gravity, float gravityStepLimit);
    // Params::capillaryPressure (plan step 31): sqrt(rho dx^3 / (4 pi sigma)) (Brackbill et al. 1992 with the air's
    // density 0); infinite when the jump is off or in two-phase mode
    float capillaryTimeStep() const;
    void setParams(const Params& newParams);
    void setBackendPreference(BackendPreference newPreference);
    BackendPreference backendPreferenceMode() const { return backendPreference; }
    bool isCudaAvailable() const;
    void step();

    // A fault stops the simulation (2026-12-03, bug scan P2-N3 / P2-B1 / P2-M1).  Raised when a non-finite value
    // (NaN, infinity) appears in the particles, the grid or a pressure solve, when the graphics card fails or runs
    // out of memory in a step, or when the card was asked for (strictBackend) and is not there.  While a fault is
    // set step() does nothing; reset() and clearFault() clear it.  Before, one NaN spread over the card's whole
    // velocity field within a frame with no message (the statistics skip NaN), and a failed card was replaced by
    // the CPU solver without a word: silent failures.  The first fault is kept; it prints one line to stderr.
    Fault fault() const { return faultCode; }
    const char* faultMessage() const { return faultText.c_str(); }
    static const char* faultName(Fault f);
    void raiseFault(Fault f, const std::string& message);
    void clearFault() { faultCode = Fault::None; faultText.clear(); }
    const ReflectionLimitTotals& reflectionLimitTotals() const { return reflectionTotals; }
    const PressureSolveTotals& pressureSolveTotals() const { return solveTotals; }
    // One pressure solve ended (both backends call it): its iterations and how it stopped.
    void notePressureSolve(int iterations, bool capHit, bool breakdown) {
        ++stepPressureSolves;
        stepPressureIters += iterations;
        if (capHit) ++stepPressureCapHits;
        if (breakdown) ++stepPressureBreakdowns;
    }
    // strictBackend: with the CUDA backend asked for (BackendPreference::CUDA) a card that is not usable is a
    // fault (BackendUnavailable at the first step, DeviceFailed later) instead of a silent run on the CPU solver,
    // which lacks the card-only physics.  The tools set it; the viewer's Auto mode never faults for this.
    bool strictBackend = false;
    // Test device (Water3DRun --break nan_face): at this step number (1 = the first step) one velocity face in the
    // middle of the grid is set to NaN after the particle-to-grid transfer, on either backend.  The step must then
    // end in a NonFinite fault.  0 = off.
    int faultTestNaNStep = 0;
    // Test device (Water3DRun --break nan_particle): at the first step from this number on that has a particle, the
    // first particle's velocity is set to NaN before the transfer to the grid (what the bug scan's P2-N3 did by
    // hand).  The run must end in a NonFinite fault.  0 = off.
    int faultTestNaNParticleStep = 0;
    // Test device (Water3DRun --break corr_inflow): the CPU's density-correction field with the emitters' inflow velocity on
    // the inflow faces, as before 2026-12-04 (a defect: see applyBoundary).  CPU step only; the card never did this.
    bool correctionKeepsInflowFaces = false;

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
        float rampTime = 0.0f;           // s; > 0: the flow rate rises from 0 at startTime to flowRate along a half cosine (plan step 8)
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
        double openShare = 1.0;          // the share of the opening's flow integral its faces cover (1 / the faces' quadrature scale).
                                         // Under 1 a part of the opening lies in a wall, in a solid or outside the grid and the open
                                         // part carries the whole flow rate (reported since 2026-12-04, bug scan P2-E1)
        int sharedFaces = 0;             // faces another emitter leaves through as well (overlapping openings)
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
    // Live flow-rate factor of an emitter (2026-11-29, the viewer's live inflow control of the channel and the rig):
    // the emitter delivers factor x its spec's flow rate, with the same exact bookkeeping (each step owes flowRate x
    // factor x the step's open time x the ramp's mean), the faces' velocity, the particles' speed and the time step's
    // stream limit scaled alike; the geometry is not rebuilt.  The caller sets it before a step (Water3DSetup ramps it
    // over a second so the solver is not kicked).  1 (default): exactly the behaviour before (x 1.0 is exact).
    void setEmitterRateFactor(int index, double factor);
    double emitterRateFactor(int index) const;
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
    // Params::inflowParticlesToFace: per-cell inflow side bits (empty: none)
    // and a counter that changes with them (the CUDA backend uploads on change).
    const std::vector<uint8_t>& inflowSides() const { return inflowSideMask; }
    unsigned inflowSidesVersion() const { return inflowSideVersion; }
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
        // Wall friction (plan step 11, 2026-11-24): the water sticks to the true surface (no-slip in the viscosity
        // solve at the SDF distance, Gibou et al. 2002; MACWater3D::rebuildFrictionLinks).  Off (default): as before
        // step 11 (the viscosity solve holds the closed faces at zero, the particles see free slip).
        bool wallFriction = false;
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
    // Is this point (grid metres) inside an SDF solid?  (Export: the dye's tracers may sit a little inside a plate.)
    bool pointInSdfSolid(float x, float y, float z) const {
        float gx = 0.0f, gy = 0.0f, gz = 0.0f;
        return sdfSolidsPresent && solidPhiAt(x, y, z, &gx, &gy, &gz) < 0.0f;
    }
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
        bool outletBackflow = false;      // Params::outletPlusX: every outlet face stays at p = 0, also one that draws water in (before 2026-11-23)
        // Test set-up, not an error (plan step 11, Water3DRun --scene slot): Params::viscositySlipWalls frees the
        // box walls only; a face an SDF solid closes stays a no-slip neighbour of the viscosity solve, as it is
        // without viscositySlipWalls.  Lets a slot between SDF plates run as a 2D flow (free-slip front and back
        // walls) with the plates treated as in the channel.
        bool slipBoxWallsOnly = false;
        // Wall friction (plan step 11), deliberate errors for the gate and one measuring switch:
        bool frictionStaircase = false;   // theta = 1 for every link: the wall at the neighbour sample (a staircase)
        bool frictionFreeMirror = false;  // the faces in a friction solid get the free-slip value (as without friction) for the transfer back
        bool frictionAllSolids = false;   // every solid holds the water, also one with wallFriction off (breaks "off = as before")
        bool frictionInsideToWall = false;   // measuring: an open face whose centre lies in a friction solid takes the wall velocity before the projection
        bool frictionMirrorClosedOnly = false;   // measuring: only the closed faces in a friction solid get the mirrored velocity (the first rule tried; the open ones keep the projection's)
    } solidTest;
    // Wall friction of SDF solids (plan step 11, Water3D/water3d_solid_sdf.h): per face lattice (u, v, w) the links of
    // the viscosity stencil to the true surface and the faces in the solid that carry the mirrored velocity.
    struct FrictionLattice {
        std::vector<float> phi;        // per face: exact SDF of the friction solids at the face centre (m); 1e9 far from them
        std::vector<uint8_t> mask;     // per face: bit t (0..5 = -x +x -y +y -z +z) the neighbour is a link; bit 6 the face lies in a friction solid
        std::vector<float> diag;       // per face: sum over its links of 1 / theta
        std::vector<float> rhs;        // per face: sum over its links of u_wall / theta (0: the solids do not move)
        // Ghost faces: closed faces in a friction solid within 3 cells of its surface, layer by layer from the
        // surface (layer 1: a neighbour is an open face outside the solid).
        std::vector<int> ghost;        // face ids, layer 1 first
        std::vector<int> layerStart;   // offsets into ghost, one per layer, then the end
        std::vector<int> nbStart, nb;  // per ghost (CSR): layer 1 its outside neighbours' face ids, later layers its neighbours' ghost indices in the layer before
        std::vector<float> nbPhiSum;   // per ghost of layer 1: the sum of its outside neighbours' phi (m)
        std::vector<float> s, cap;     // per ghost, every step: velocity per metre from the wall, the largest |u| it was taken from
        int links = 0, inside = 0;
    };
    bool frictionOn() const { return frictionPresent && !params.twoPhase; }
    // Params::viscosityCheckSweeps: the largest |difference| (m/s) between the viscosity solve and the one with
    // that many sweeps, and the largest |velocity| of the latter, over the steps since they were zeroed.
    float viscosityCheckError = 0.0f, viscosityCheckSpeed = 0.0f;
    const FrictionLattice& frictionLattice(int axis) const { return friction[axis]; }
    unsigned frictionLinksVersion() const { return frictionVersion; }
    // Rebuilds the links when Params::frictionThetaMin or the staircase switch changed since they were built.
    void refreshFrictionWeights();
    // The faces in a friction solid get the velocity mirrored through its surface (zero at the surface; used by
    // constrainSolidFaces on copies of the fields before the normal part is taken out).
    void mirrorFrictionGhosts(std::vector<float>& su, std::vector<float>& sv, std::vector<float>& sw);
    // The sphere source (the viewer's brush) next to SDF solids (2026-11-19): it
    // wets only the open space its centre sees.  brushReference: the centre, or
    // the nearest point outside when the centre lies in a solid (grid metres);
    // brushSees: the point is outside every solid and the straight line to it
    // from the reference crosses none.
    Vec3 brushReference(const Vec3& gridPoint) const;
    bool brushSees(const Vec3& gridReference, float x, float y, float z) const;
    void refreshStats(float stepMs);
    void syncHostAll();
    // Plan step 30 (2026-12-02, Water3D/water3d_cuda_levelset.cuh): the single-phase level set of the current particles,
    // built as a step with Params::levelSetGhost / levelSetMask builds it (the bins are refreshed first if needed): phi at
    // the cell centres (m, negative in the water, |grad phi| = 1 within 4 cells), its mean curvature kappa = div(grad
    // phi / |grad phi|) (1/m, central differences, clamped to 1/dx), the gradient (3 per cell), the build time on the
    // card and the volume under the zero level (m^3); rawPhi: the Zhu-Bridson field before the redistancing (diagnostics).
    // Any pointer may be null.  CUDA backend only: false on the CPU.
    bool levelSetSnapshot(std::vector<float>* phi, std::vector<float>* kappa = nullptr, std::vector<float>* grad = nullptr,
                          float* buildMs = nullptr, double* volumeM3 = nullptr, std::vector<float>* rawPhi = nullptr);
    void syncHostVolume();
    void syncHostParticles();
    // Rig leftovers item 6 (2026-12-02): what the one-way look-only module (tools/water3d_secondary_full.h) reads, and only
    // that: the card's u, v, w and solid mask copied into the host arrays u / v / w / solid (the host state's dirty flags are
    // left as they are, so a later syncHostAll still downloads everything), and every live particle's x y z phase u v w age
    // (8 floats, in the order syncHostParticles keeps) into posVel.  The CPU backend fills posVel from the host particles.
    // Output only: the state is not changed.  False if the card failed (the caller then uses syncHostAll).
    bool lookOnlyState(std::vector<float>& posVel);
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

    // Cooperative waits (the viewer's frame loop, 2026-11-28).  With a hook set, a step on the graphics card calls
    // it while it waits for the card instead of sitting in the driver, so the caller can hand the thread's turn to
    // something else there (the viewer draws a frame and lets the step go on afterwards).  The step is the same
    // kernels in the same order: its results do not depend on the hook.  While a step is suspended inside the hook
    // the solver must not be changed or asked for fields.  Null (the default, the tools): plain blocking waits.
    using WaitHook = void (*)(void* user);
    void setWaitHook(WaitHook hook, void* user) { waitHook = hook; waitHookUser = user; }
    WaitHook waitHook = nullptr;
    void* waitHookUser = nullptr;
    // Display only (nothing in the simulation reads it).  The liquid particles
    // the display raster does not show: the raster (`water` after the display
    // blur) is under `iso` at the particle, so the surface view draws nothing
    // there.  A sheet one cell thick needs 2.9 particles per cell to reach the
    // viewer's 0.12; water running off a solid falls at 0.3-1.  With `eye`
    // (grid metres) the particles behind drawn water, seen from there, are
    // left out.  `out` receives x, y, z (grid metres) of at most `cap` of
    // them; returns the number found (it can exceed cap).
    int sparseDisplayParticles(float iso, const float* eye, int cap, std::vector<float>& out);
    // Display only (the viewer's ink, 2026-11-27): the live liquid particles holding ink (ink0 or ink1 above 0.5)
    // with zLo <= z <= zHi (grid metres).  `out` receives x, y, z (grid metres) and the colour (1 when ink1 is the
    // larger, else 0) of at most `cap` of them, in no particular order; returns the number found (it can exceed
    // cap).  On the CUDA backend the card picks them out and only they are copied (16 bytes each), not the whole
    // particle set.  Reads the particles, changes nothing.
    int inkDisplayParticles(float zLo, float zHi, int cap, std::vector<float>& out);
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
    // Params::solidBoxFacesHeld: the face lies on one of the box's closed wall planes (not the outlet, not an open top).
    bool boxPlaneFaceHeld(int axis, int i, int j, int k) const {
        if (!params.solidBoxFacesHeld || params.twoPhase) return false;   // single phase only (the two-phase step keeps its own rule)
        const int bt = effectiveBorderThickness();
        if (axis == 0) return i == bt || (i == nx - bt && !(params.outletPlusX && !params.twoPhase));
        if (axis == 1) return j == bt || (j == ny - bt && !params.openTop);
        return k == bt || k == nz - bt;
    }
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

    // Params::pressureReflection: the field before the projection.
    std::vector<float> uRef, vRef, wRef;
    // Params::pressureReflectionSmoothLimit: scratch per cell (the share handed on; the cell speeds, squared).
    std::vector<float> reflectShare, reflectSpeedSq;
    // Params::densityCorrectsPositions: the correction field of this step (faces), its potential (cells, the
    // warm start of the next solve) and the switches projectLiquid reads during the two solves.
    std::vector<float> corrU, corrV, corrW, densityPsi;
    bool densityTargetSuppressed = false;   // the pressure solve: no density target
    bool projectionDensityOnly = false;     // the correction solve: no emitter sources
    bool densityCorrectionReady = false;    // corrU.. hold this step's correction (advectParticles)
    void solveDensityCorrection();
    // Params::viscosityPressurePredictor: the last step's pressure push (u after - u before the projection) and its dt.
    std::vector<float> uInc, vInc, wInc;
    float incDt = 0.0f;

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
        // Wall friction (plan step 11): the row's friction links, sum of 1 / theta and of u_wall / theta; empty
        // without friction.
        std::vector<float> wallDiag;
        std::vector<float> wallRhs;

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
            wallDiag.clear();
            wallRhs.clear();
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
    bool diffusionStencilSlip = false;   // Params::viscositySlipWalls the stencils were built with
    bool diffusionStencilSlipSdf = false;   // ... and whether it freed the SDF solids' closed faces (solidTest.slipBoxWallsOnly off)
    bool diffusionStencilFriction = false;    // ... with the friction links (frictionOn())
    unsigned diffusionStencilFrictionVersion = 0;   // ... of this frictionVersion
    // Wall friction of SDF solids (plan step 11, Water3D/water3d_solid_sdf.h).
    bool frictionPresent = false;        // an active solid holds the water (SolidSpec::wallFriction)
    FrictionLattice friction[3];
    unsigned frictionVersion = 0;
    float frictionThetaMinBuilt = -1.0f;
    bool frictionStaircaseBuilt = false;
    bool frictionMirrorClosedOnlyBuilt = false;
    std::vector<float> frictionProjU, frictionProjV, frictionProjW;   // the projected field, for the normal part of open faces in the solid
    void rebuildFrictionLinks();         // the faces' exact SDF of the friction solids, then the weights (when the solids change)
    void rebuildFrictionWeights();       // links, 1 / theta, wall terms and ghost layers from the faces' SDF
    double sdfFrictionCombined(const water3d_sdf::V3& p) const;
    // The wall's velocity at a point of a friction solid's surface, component `axis` (grid metres): 0, the solids
    // do not move (moving solids: plan step 19; the stencil and the mirror already carry it as a value).
    float frictionWallVelocity(int axis, float x, float y, float z) const { (void)axis; (void)x; (void)y; (void)z; return 0.0f; }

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
        int sharedFaces = 0;            // faces another emitter leaves through as well (rebuildEmitterGeometry; EmitterReport::sharedFaces)
        // Validation (EmitterStatus): the geometry's verdict, the last step's.
        EmitterStatus geometryStatus = EmitterStatus::Ok;
        EmitterStatus status = EmitterStatus::Off;
        double cellsAcross = 0.0;       // narrowest side / dx
        double specPeakSpeed = 0.0;     // m/s, from the spec (kept current by add/setEmitter for timeStepLimits)
        double stepScale = 1.0;         // speed clamp of the current step (1: none)
        double rateFactor = 1.0;        // setEmitterRateFactor (2026-11-29): live flow-rate factor (1: as the spec)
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
    // Params::inflowParticlesToFace: side bits (water3d_common.h,
    // inflowAxisBounds) of the cells in front of inflow faces on the box
    // border; empty when there is none or the switch is off.  Rebuilt by
    // prepareEmittersForStep when the face set changes (version counts it).
    std::vector<uint8_t> inflowSideMask;
    std::vector<int> inflowSideKey;             // the face set the mask was built for
    unsigned inflowSideVersion = 0;
    bool inflowSideWalls = false;               // the mask carries Params::particlesToWalls' wall bits
    void rebuildInflowSides();
    std::vector<uint8_t> solidEmitter;          // nozzle bodies (empty: none)
    mutable std::vector<uint8_t> solidCombined; // solidUser | solidEmitter for the device
    double emitterClock = 0.0;                  // simulated time since reset (s)
    bool emitterGeometryDirty = true;
    bool staticSolidAt(int i, int j, int k) const;   // border or user solid

    // Dye (Water3D/water3d_dye.h).  dyeC is the state on the CPU backend and the host copy on the card
    // (dyeHostStale: the card's is newer); dyeHat / dyeNew the CPU step's scratch; dyeU/V/W the step's velocity
    // as the projection left it (CPU; the card keeps its own copy); dyeInlet 2 floats per (j, k) of the dye grid.
public:
    int dyeFactorClamped() const { return dyeFactor >= 2 ? 2 : 1; }
    int dyeFactorNow = 0;                        // factor of the allocated field (0: none)
    std::vector<float> dyeC, dyeHat, dyeNew;
    std::vector<uint8_t> dyeFlags;
    std::vector<float> dyeInlet;
    std::vector<float> dyeU, dyeV, dyeW;
    bool dyeCaptureThisStep = false;             // this step keeps the projected field for the dye
    bool dyeHostStale = false;                   // CUDA: the card holds a newer dye than dyeC
    bool dyeReloadDevice = true;                 // the card must take dyeC (cleared, reallocated, CPU steps)
    unsigned dyeFlagsVersion = 0;                // changes when dyeFlags change (the card uploads)
    unsigned dyeInletVersion = 0;                // changes when dyeInlet changes
    unsigned dyeGeomSdf = 0xFFFFFFFFu;           // sdfVersion the flags were built for
    std::vector<int> dyeInflowKey;               // the inlet columns the flags were built for
    int dyeIn = 0, dyeOut = 0;                   // the inlet / outlet planes (water face index along x; 0 = none)
    void dyeEnsureGeometry();                    // allocate, cell types, inlet / outlet planes
    void dyeUpdateInlet(double t);               // the inlet layout at time t (version bumped on change)
    void stepDye(double t0, double t1);          // one dye step on the active backend
    void stepDyeCpu(float stepDt);
    // Tracer scheme (2026-11-28).  dyeTr: the tracers on the host, 4 floats each (x, y, z grid metres, colour 0 | 1):
    // the state on the CPU backend, empty while the card holds them.  dyeTrNew: this step's new ones.  dyeSeedPhase /
    // dyeSeedSerial: per seeding column, the water that came in since its last tracer (m) and its count of tracers.
    // dyeU0..: the projected field of the step before (CPU); dyeUm..: scratch (the mean of the two).
    int dyeSchemeNow = -1, dyeTracersPerAxisNow = 0;
    std::vector<float> dyeTr, dyeTrNew;
    std::vector<float> dyeSeedPhase;
    std::vector<uint32_t> dyeSeedSerial;
    std::vector<float> dyeInletSpeed;
    std::vector<float> dyeU0, dyeV0, dyeW0, dyeUm, dyeVm, dyeWm;
    bool dyePrevField = false;                   // the kept field is the one of the step just before
    bool dyeGridStale = false;                   // CPU: the tracers moved since dyeC was counted
    bool dyeTrHostStale = false;                 // CUDA: the card holds newer tracers than dyeTr (its own flag: the field's copy and the tracers' are fetched apart)
    int dyeDepositTentNow = -1;                  // CPU: the count's kind dyeC was made with
    long long dyeFluidCells = 0;                 // open dye cells
    // 2026-11-28 (the tracer scheme next to walls and solids; built by dyeEnsureGeometry).  dyeNormCell: the dye
    // cells whose count is divided by less than a whole tent / cell (next to a wall, cut by a solid), with the
    // factors 1 / share for the tent count and for the own-cell count.  dyeNear: per water cell, 1 where an SDF
    // solid's surface is nearer than the wall band (tracerVelocity tests only there).  dyeNormVersion changes with
    // them (the card uploads).
    std::vector<int> dyeNormCell;
    std::vector<float> dyeNormTent, dyeNormOwn;
    std::vector<uint8_t> dyeNear;
    unsigned dyeNormVersion = 0;
    float dyeWallBandBuilt = -1.0f;              // dyeWallBandCells the near cells were made for
    int dyeFluxFormBuilt = -1;                   // dyeFluxForm the cell types and shares were made for
    std::vector<float> dyeOpenU, dyeOpenV, dyeOpenW;   // CPU: the faces' open coefficients for the volume flux
    unsigned dyeOpenSdf = 0xFFFFFFFFu;           // sdfVersion they were made for
    long long dyeTracerCapacity() const;         // the most tracer slots the store may grow to
    void dyeTracerBox(float lo[3], float hi[3]) const;   // the water's box (the tracers stay inside), grid metres
    water3d_dye::WallBox dyeWallBox() const;     // its walls for the tracers' mirrored copy of the velocity
    void dyeSeedTracers(float stepDt);           // dyeTrNew: the step's new tracers
    double dyeSeedTimeMid = 0.0;                 // the dye step's middle time (the sources' clock, plan step 62)
    void dyeTracersStepDone(long long born, const long long gone[3], long long slots, double storeMB);   // counters after a step
    void stepDyeTracersCpu(float stepDt);
    void dyeDepositHost();                       // dyeC counted from dyeTr
protected:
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
