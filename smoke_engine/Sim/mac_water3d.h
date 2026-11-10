#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "pressure_solver3d.h"
#include "sim_stage_timing.h"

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
        float waterDissipation = 1.0f;
        float gravity = -9.8f;
        float velDamping = 0.0f;
        // Kinematic viscosity in m^2/s (water: 1e-6).  Near-zero values make
        // the implicit solve exit immediately, so this is cheap when unused.
        float viscosity = 1.0e-6f;
        // PIC/FLIP blend used only when useAPIC == false (1 = pure FLIP).
        float flipBlend = 0.95f;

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

        // Absolute stop criterion on the max residual divergence (1/s): lets
        // still liquid (warm-started pressure) leave the solve at once.
        // Moving liquid is governed by pressureMGRelativeTol below.
        float pressureTol = 1e-3f;
        float pressureOmega = 1.7f;        // deprecated (no longer used)
        float pressureMGOmega = 1.0f;      // CPU MG smoother; 1.0 keeps the preconditioner symmetric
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
        float densityRelaxTime = 0.08f;   // s; the error decays with this time constant (floored at 4 dt)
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
        // Reference time of the controller (s, 0 = the current step): gain and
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
        double reseedLiquid = 0.0, reseedAir = 0.0, liquidFromPhi = 0.0, dissipation = 0.0;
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

    MACWater3D(int NX, int NY, int NZ, float DX, float DT);
    ~MACWater3D();

    void reset();
    void reset(int NX, int NY, int NZ, float DX, float DT);
    void setDt(float newDt) { dt = newDt; lastStats.dt = dt; }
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
    void refreshStats(float stepMs);
    void syncHostAll();
    void syncHostVolume();
    void syncHostParticles();
    void syncHostDebugField(DebugField field);
    // Viewer fast path: the CUDA backend writes the display raster (R16F)
    // and the solid mask (R8) into the given OpenGL 3D textures without a
    // host copy and returns the inclusive cell bounds holding water
    // ({minI, minJ, minK, maxI, maxJ, maxK}; maxI < minI = empty).  False
    // on the CPU backend or without interop; the caller then uses
    // syncHostVolume() and uploads `water` itself.
    bool blitVolumeToGL(unsigned int volumeTex, unsigned int solidTex, int bounds[6]);

    bool isCudaEnabled() const;
    bool hasFeatureParityWith2D() const { return true; }

protected:
    std::vector<uint8_t> solidUser;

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

        void clear() {
            face.clear();
            xm.clear();
            xp.clear();
            ym.clear();
            yp.clear();
            zm.clear();
            zp.clear();
            neighborCount.clear();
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

    void addWaterSourceSphereCpu(const Vec3& center, float radius, const Vec3& velocity);
    void addAirSourceSphereCpu(const Vec3& center, float radius, const Vec3& velocity);
    void addParticlesDirectCpu(const std::vector<Vec3>& positions,
                               const std::vector<Vec3>& velocities);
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
