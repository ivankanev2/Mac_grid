// Benchmark scorecard of the 3D water solver (MACWater3D).
//
//   Water3DBenchmark [--benchmark all|dam|slosh|bubble] [--quick]
//                    [--backend default|gpu|cpu] [--box-size METRES]
//                    [--only TEXT] [--dump DIR] [--verbose] [--list]
//                    [--bubble-stretch F] [--self-test] [--ppc N] [--dt-cap S] [--cfl C]
//                    [--visc-wall-on-face 0|1]
//                    [--reference-box METRES] [--tau S] [--ptol X] [--gravity-limit C]
//                    [--units-test [--units-break NAME]] [--units-record]
//                    [--emitter-test [--emitter-break NAME]]
//                    [--solid-test [--solid-break NAME]]
//                    [--thin-test [--thin-break NAME]] [--thin-explore ...]
//                    [--pocket-volume 0|1] [--pocket-tau S] [--pocket-min-cells N]
//
// Three test cases with published references, each run on the solver as the
// application configures it (MACWater3D::Params defaults; the solver's time
// step rule MACWater3D::timeStepLimits with a cap of 0.01 s and 0.9 cells per
// step, as in tools/water3d_backend_compare.cpp),
// and one table at the end: case, grid, single or two-phase, backend,
// measured value, reference value, error, tolerance, PASS or FAIL, followed
// by the same rows as machine-readable "BENCH key=value ..." lines.  Every
// compared quantity is dimensionless.  The tool only measures: it changes no
// solver parameter except the two the cases are about (two-phase on or off,
// and the viscosity of the viscous sloshing run).
//
//   dam     Martin & Moyce dam break: front position and column height.
//   slosh   first sloshing mode of a tank: period, numerical decay, viscous decay.
//   bubble  rise speed of a large air bubble (two-phase only).
//
// --quick        one grid per case on the GPU (a regression check, half a minute).
// --backend      default = everything on the GPU plus the smallest grid of each
//                case on the CPU; gpu / cpu = that backend only.
// --box-size S   edge length in metres of the longest box side (default 1, the
//                solver's box).  The cases are set up in dynamic similarity: lengths
//                scale with S, times and the time step cap with sqrt(S), viscosities
//                with S^1.5 (gravity is not changed), so every row must come out the
//                same at any S.  The solver scales its own constants that carry
//                units with the box (Params::referenceBoxSize, since 2026-11-11);
//                a row that still moves with S points at one that was missed.
//                With S a power of 4 the scaling is exact in binary floating
//                point (lengths x 4^k, times x 2^k), so a run that repeats bit
//                for bit at 1 m must repeat bit for bit at 0.25 m and 4 m too.
// --reference-box M   Params::referenceBoxSize instead of its default of 1 m;
//                0 = no scaling of those constants (the solver before that date).
// --tau S, --ptol X   Params::densityRelaxTime and Params::pressureTol as
//                written (before the scaling), to tell their effects apart.
// --gravity-limit C   Params::gravityStepLimit (0 = no gravity limit on the step).
// --pocket-volume 0|1, --pocket-tau S, --pocket-min-cells N   closed air pockets
//                keep their volume (Params::twoPhasePocketVolume, on by default since
//                2026-11-11), its relaxation time and smallest held pocket.
// --only TEXT    run only the runs whose label contains TEXT (see --list).
// --dump DIR     write the time series of every run as CSV into DIR.
// --bubble-stretch F   shape of the released bubble: 1 = sphere (default); F > 1
//                an oblate spheroid of the same volume, F times wider and F^2
//                times lower (1.26 gives 2:1).
//
// The tolerances are PROVISIONAL (set on 2026-11-11 from the spread of the
// references and the first results); see kTol below.  Exit code: 0 all rows
// pass, 1 at least one row fails, 2 a run could not be carried out.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "Sim/mac_water3d.h"
#include "Sim/Water3D/water3d_params_list.h"   // --fix-param: any Params field by name (2026-12-03)
#include "Sim/Water3D/water3d_test_scenes.h"

namespace {

constexpr double kPi = 3.14159265358979323846;
const double kNaN = std::numeric_limits<double>::quiet_NaN();

// ===========================================================================
// Reference data.  Every number is traceable to the source named beside it.
// ===========================================================================

struct RefPoint {
    double x;
    double y;
};

// ---------------------------------------------------------------------------
// Case 1, dam break.
//
// Martin, J. C. and Moyce, W. J. (1952), "Part IV. An experimental study of
// the collapse of liquid columns on a rigid horizontal plane", Philosophical
// Transactions of the Royal Society of London A 244 (882), 312-324.
// The numbers below were read on 2026-11-11 from the page images of the
// paper itself (the JSTOR scan, stable/91519), tables 1, 2 and 6, not from a
// secondary source.
//
// Notation of the paper (p. 313): a = base width of the column (the
// "semi-base length" of the plane-symmetric problem, which the experiment
// realises as a column against a wall: "the emptying of a rectangular
// corner"), n^2 a = original height, z = distance of the surge front from the
// wall, eta = height of the residual column, and
//     Z = z / a,   H = eta / (a n^2),   T = n t sqrt(g / a),   tau = t sqrt(g / a).
//
// Tables 1 and 2 list T at fixed Z for several records of each scale; the
// values here are the column "mean" of the series named beside each array
// (thickness of the section 2 1/4 in in all of them).  Table 6 lists tau at
// fixed H (column "mean" of the a = 2 1/4 in runs).
//
// What the experiment does not fix, from the paper:
//  - The time origin.  "It was not found possible ... to record the exact time
//    of beginning of motion"; in tables 1-3 "the times have been normalized so
//    as to give, for any given record in a series, the same time reading at a
//    finite extent of spread" (p. 314): T = 0.80 (n^2 = 1) and 1.19 (n^2 = 2) at
//    Z = 1.44.  In table 6 tau = 0 is "the time when heater current was
//    applied" and "motion began at or before tau = 0.2" (n^2 = 1) and 0.16
//    (n^2 = 2).  The paper's own comparison with theory assumes that motion
//    began at T = 0.10 (n^2 = 1).  A simulation released at t = 0 is therefore
//    expected to run ahead of the tables by up to about 0.1-0.2 in tau.
//  - Scatter.  The single records of table 2 lie within about +-0.07 to +-0.14
//    in T of the mean (2.38 to 2.66 at Z = 3.00), and the a = 1 1/8 in series
//    reads 3.26 against 3.33 at Z = 4.11.
//  - Scale.  The experiment is not free of real-liquid effects.  For n^2 = 1
//    the paper ran two scales and the front of the smaller column is slower:
//    between Z = 2.56 and 4.56 table 1 gives dZ/dT of about 1.4 for a = 2 1/4 in
//    (column 57 mm high) against 1.7 for a = 4 1/2 in (114 mm high, as high as
//    the n^2 = 2 column of a = 2 1/4 in); for n^2 = 2 the a = 1 1/8 in series
//    is about 3 % slower than the a = 2 1/4 in one.  A thin tongue on a real
//    floor is held back by friction and by surface tension at its tip, and
//    the solver has neither.  The front is therefore scored against the
//    largest scale of each shape (n^2 = 2: a = 2 1/4 in; n^2 = 1: a = 4 1/2 in)
//    and the comparison with the smaller series is printed beside it.
// For these reasons the scorecard reports, next to the times read against the
// tables, two quantities that do not depend on the time origin: the mean front
// speed dZ/dT and the mean rate of fall of the column -dH/dtau, each obtained
// by the same least-squares line through the simulated and the tabulated
// points.  (The paper's "maximum U" of 1.62-1.71 is reached at Z = 7 to 10,
// beyond the tank used here.)
// Known caveat: the experiment has a real floor and a diaphragm that is torn
// away; a simulation with a free-slip floor and an instantaneous release
// usually runs slightly ahead of it.
// ---------------------------------------------------------------------------

// Table 2, rectangular section, n^2 = 2, a = 2 1/4 in, column "mean": (Z, T).
const std::vector<RefPoint> kMartinMoyceFrontN2 = {
    {1.11, 0.41}, {1.22, 0.84}, {1.44, 1.19}, {1.67, 1.43}, {1.89, 1.63},
    {2.11, 1.83}, {2.33, 1.98}, {2.56, 2.20}, {2.78, 2.32}, {3.00, 2.51},
    {3.22, 2.65}, {3.44, 2.83}, {3.67, 2.97}, {3.89, 3.11}, {4.11, 3.33},
};
// Table 2, n^2 = 2, a = 1 1/8 in, column "mean": (Z, T).  The smaller scale.
const std::vector<RefPoint> kMartinMoyceFrontN2Small = {
    {1.22, 0.82}, {1.44, 1.19}, {1.89, 1.58}, {2.33, 1.91}, {2.78, 2.23},
    {3.22, 2.58}, {3.67, 2.91}, {4.11, 3.26},
};
// Table 1, rectangular section, n^2 = 1, a = 4 1/2 in, column "mean": (Z, T).
// The larger scale.  The entry at Z = 5.0 is left out: the table prints a mean
// of 3.19 for the records 3.04, 3.07 and 3.17.
const std::vector<RefPoint> kMartinMoyceFrontN1Large = {
    {1.22, 0.58}, {1.44, 0.80}, {1.89, 1.19}, {2.56, 1.66}, {3.00, 1.94},
    {3.44, 2.17}, {3.89, 2.38}, {4.56, 2.85},
};
// Table 1, n^2 = 1, a = 2 1/4 in, column "mean": (Z, T).  The smaller scale.
const std::vector<RefPoint> kMartinMoyceFrontN1 = {
    {1.11, 0.43}, {1.22, 0.62}, {1.44, 0.80}, {1.67, 0.97}, {1.89, 1.14},
    {2.11, 1.29}, {2.33, 1.45}, {2.56, 1.62}, {2.78, 1.76}, {3.00, 1.93},
    {3.22, 2.07}, {3.44, 2.24}, {3.67, 2.40}, {3.89, 2.54}, {4.11, 2.71},
    {4.33, 2.87}, {4.56, 3.04},
};
// Table 6, motion of the top of the column, column "mean": (H, tau).
const std::vector<RefPoint> kMartinMoyceHeightN2 = {   // n^2 = 2, a = 2 1/4 in
    {0.94, 0.56}, {0.89, 0.77}, {0.83, 0.93}, {0.78, 1.08}, {0.72, 1.28}, {0.67, 1.46},
    {0.61, 1.66}, {0.56, 1.84}, {0.50, 2.00}, {0.44, 2.21}, {0.39, 2.45}, {0.33, 2.70},
};
const std::vector<RefPoint> kMartinMoyceHeightN1 = {   // n^2 = 1, a = 2 1/4 in
    {0.89, 0.80}, {0.78, 1.29}, {0.67, 1.74}, {0.56, 2.15}, {0.44, 2.57}, {0.33, 3.08},
};

// What is scored for each column shape.
struct DamReference {
    const char* caseName;
    const std::vector<RefPoint>* front;        // scored series (largest scale of the shape)
    const char* frontName;
    double frontZMin, frontZMax;               // times: from the Z at which the paper normalised T
    double speedZMin;                          // speed: the part after the first acceleration
    const std::vector<RefPoint>* frontSmall;   // smaller scale, printed only
    const char* frontSmallName;
    const std::vector<RefPoint>* height;
    double heightMax, heightMin;               // times
    double rateHeightMax;                      // rate of fall: the steep middle part of H(tau)
    double runUntilT;                          // length of the run in T
};
const DamReference kDamN2 = {"dam n2=2", &kMartinMoyceFrontN2, "a = 2 1/4 in", 1.44, 4.11, 2.11,
                             &kMartinMoyceFrontN2Small, "a = 1 1/8 in", &kMartinMoyceHeightN2, 0.94, 0.44, 0.83, 3.6};
const DamReference kDamN1 = {"dam n2=1", &kMartinMoyceFrontN1Large, "a = 4 1/2 in", 1.44, 4.56, 1.89,
                             &kMartinMoyceFrontN1, "a = 2 1/4 in", &kMartinMoyceHeightN1, 0.94, 0.44, 0.83, 3.2};

// ---------------------------------------------------------------------------
// Case 2, sloshing.
//
// Period.  Linear standing gravity wave in a rectangular tank of length L and
// mean depth h with vertical walls: phi = A cosh(k (y + h)) cos(k x) cos(w t)
// meets the wall conditions for k = m pi / L, and the linearised free-surface
// condition phi_tt + g phi_y = 0 gives
//     w^2 = g k tanh(k h),   first mode k = pi / L
// (the dispersion relation of water waves of finite depth; Lamb, Hydrodynamics,
// 6th ed. 1932, ch. IX).  L is the inner length between the solid borders and
// h the liquid volume over the inner floor area.  In two-phase mode the air
// above the liquid (depth h2 up to the lid, density rho2) lowers the frequency
// a little; the same derivation with a second layer gives
//     w^2 = g k (rho1 - rho2) / (rho1 coth(k h) + rho2 coth(k h2)),
// 0.1-0.2 % below the one-layer value for air over water.  The reference of a
// two-phase row is this two-layer value.
//
// Viscous decay.  For the same irrotational mode the bulk dissipation is
// D = 2 mu Int e_ij e_ij dV with e_ij = d2phi / dx_i dx_j.  Per unit width,
// averaged over a period (derived for this file, any depth):
//     D = mu k^3 A^2 L sinh(2 k h) / 2,     E = rho k A^2 L sinh(2 k h) / 8,
// so the wave energy decays as exp(-4 nu k^2 t) and the amplitude as
// exp(-2 nu k^2 t), provided the walls are free of shear stress (the mode
// satisfies du_t/dn = 0 on a flat free-slip wall exactly, so no wall layer
// forms).  The deep-water form of this result is Lamb's (Hydrodynamics,
// Art. 348 by the dissipation integral, Art. 349 from the linearised
// Navier-Stokes equations), quoted as "the classical law for viscous decay of
// waves of amplitude alpha, namely alpha ~ exp(-2 nu k^2 t)" by Dias, Dyachenko
// and Zakharov, Physics Letters A 372 (2008) 1297, arXiv:0704.3352.  The
// leading-order rate is a little high: an expansion of the deep-water
// dispersion relation made for this file (not checked against a source) lowers
// it by the factor 1 - sqrt(theta / 2), theta = nu k^2 / w, about 3 % for
// nu = 1e-3 m^2/s in the 1 m box.
//
// With no-slip walls an oscillating boundary layer (Stokes layer) forms on
// every wall and dissipates (1/2) rho sqrt(nu w / 2) |u_wall|^2 per unit area
// (Landau & Lifshitz, Fluid Mechanics, par. 24).  Integrated over the mode
// (derived for this file), the energy decay rate gains
//     sqrt(2 nu w) G,   G = 1 / W + k / sinh(2 k h) + (1 - 2 k h / sinh(2 k h)) / L
// (side walls a distance W apart, floor, end walls).  The layers also slow the
// wave: to first order the frequency drops by half that rate.  Both follow
// from w^2 = w0^2 [1 - (1 - i) delta G] with delta = sqrt(2 nu / w) taken at
// the complex frequency w of the decaying wave, which noSlipTheory() solves
// (for the side walls with the exact factor tanh(m) / m, m = (1 + i) W / (2
// delta), of which (1 - i) delta / W is the thin-layer limit).  --self-test
// checks it on the side walls: the same wave between two no-slip walls,
// integrated across the gap on a fine grid and analysed like a run, has the
// theory's period within 0.5 % and its decay rate within 2 %.  (Until
// 2026-11-11 delta was taken at the real part of w, which made the reference
// period 0.8 % long and the reference decay 3.7 % low in the thin tank; that
// self-test found it.)
//
// THE VISCOUS ROWS ARE SCORED AGAINST THE NO-SLIP THEORY (since 2026-11-11).
// The solver's viscosity solve holds every wall face at zero velocity whatever
// Params::freeSlipWalls says (rebuildDiffusionStencils / diffuseJacobiKernel):
// free slip there concerns the projection and the extrapolation, i.e. it keeps
// an inviscid liquid from sticking to a wall one cell thick, while viscous
// stress sees a no-slip wall, which is what a real wall is.  The first version
// of this scorecard compared with the free-slip rate 4 nu k^2 and reported a
// decay 5 to 30 times too fast; that was the wrong reference for this solver,
// not a solver error.  The free-slip ratio is still printed with each run.
//
// Until 2026-11-11 the viscosity solve was first-order at a wall: the velocity
// sample next to a wall saw the value zero one whole cell away, which puts the
// no-slip plane half a cell inside the wall.  With the Stokes layer 1.2 and
// 2.5 cells thick (64 and 128 grids) that alone gives 0.78 and 0.90 of the
// theory's decay and 0.95 and 0.97 of its period (--self-test prints these,
// from the same one-dimensional problem with the solver's stencil and time
// step), and that is what the runs showed.  Params::viscosityWallOnFace (on by
// default since that date; --visc-wall-on-face 0 here gives the old wall)
// puts the wall on the cell face: 1.08 and 1.02 of the decay and 0.98 and 1.00
// of the period in the one-dimensional problem, and the runs follow.  The
// rows are scored against the theory, with the solver's defaults.
//
// The numerical loss in the viscous run.  The decay of the viscous run has the
// numerical loss of the matching run with the default viscosity removed.  That
// loss is a constant power, not a constant rate (the inviscid rows: the same
// power at tilt 0.02 and 0.05), so on the shrinking wave of the viscous run
// its rate is higher than in the inviscid run, by the ratio of the two runs'
// mean 1 / q^2.  The row subtracts that; the plain difference of the two rates
// is printed with each run.  In the cube, where single-phase numerical loss is
// a quarter of the decay, the plain difference read 0.89 of the theory in
// single phase against 0.73 in two-phase mode for one and the same viscosity
// solve; as a power the two modes agree: 0.73 and 0.71.
//
// How the wave is measured: q(t) = mean over the liquid particles of
// u sin(k (x - x_wall)), the velocity of the first mode (other modes are
// orthogonal to it to first order).  Period = twice the spacing of the zero
// crossings of q (least-squares line through the crossing times).  Energy
// decay rate beta = minus the slope of ln(mean of q^2 over a half cycle)
// against time.  Both use the half cycles in which the wave still has a tenth
// of its starting energy (kSloshSignalFloor).
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Case 3, bubble rise.
//
// Davies, R. M. and Taylor, G. I. (1950), "The mechanics of large bubbles
// rising through extended liquids and through liquids in tubes", Proc. R. Soc.
// Lond. A 200, 375-390: a large bubble takes the shape of a spherical cap and
// rises at U = (2/3) sqrt(g R_c), R_c the radius of curvature of the cap, when
// viscosity and surface tension are negligible.  Checked on 2026-11-11 against
// Joseph, D. D. (2003), "Rise velocity of a spherical cap bubble", J. Fluid
// Mech. 488, 213-223 (abstract: U / sqrt(g D) = sqrt(2) / 3 with D = 2 R_c
// "when s and nu vanish") and Legendre, D. and Zenit, R. (2025), "Gas bubble
// dynamics", arXiv:2501.02988, eqs. 50-51: u = (2/3) sqrt(g a), with the front
// radius a = 1.14 d_b at large Reynolds number (cap half-angle about 50
// degrees, after Clift, Grace & Weber 1978), i.e. u = 0.707 sqrt(g d_b) with
// d_b the volume-equivalent diameter.  (2/3) sqrt(1.14) = 0.712; the
// literature quotes 0.707 to 0.711.  The scorecard uses 0.711.
//
// Walls: Krishna, R., Urseanu, M. I., van Baten, J. M. and Ellenberger, J.
// (1999), "Wall effects on the rise of single gas bubbles in liquids", Int.
// Commun. Heat Mass Transfer 26, 781-790 (abstract): for a ratio of bubble
// diameter to column diameter below 0.125 "the influence of the column
// diameter on the rise velocity is negligible".  The tank is 8 bubble
// diameters wide (ratio 0.125; the cap blocks about 4 % of the square cross
// section), so no wall correction is applied and the walls are expected to
// slow the bubble by a few per cent at most.
//
// Caveat: a sphere of air released from rest need not settle into a cap.
// Bonometti, T. and Magnaudet, J. (2006), "Transition from spherical cap to
// toroidal bubbles", Phys. Fluids 18, 052102 (abstract): at large Archimedes
// number "the front of the bubble is pierced by an upward jet coming from the
// rear", and "initially oblate bubbles may result in stable spherical cap
// bubbles" well beyond the values at which initially spherical ones undergo
// that transition.  The scorecard therefore reports how much of the bubble is
// left next to its speed, and --bubble-stretch releases an oblate bubble of
// the same volume.
// ---------------------------------------------------------------------------
constexpr double kDaviesTaylorFroude = 0.711;   // U / sqrt(g d_e)

// ---------------------------------------------------------------------------
// PROVISIONAL tolerances (2026-11-11).  They state how close to the reference
// a row must be to PASS; they were not tuned to make today's solver pass and
// the solver must never be tuned to meet them.
// ---------------------------------------------------------------------------
struct Tolerances {
    // Dam break, times read against the tables.  The time origin of the
    // experiment is uncertain by up to about 0.2 in tau (0.2-0.3 in T, some
    // 12 % of the mean T of the scored range) and its records scatter by
    // +-5 % in T.
    double damFrontTimePct = 15.0;
    double damColumnTimePct = 15.0;
    // Dam break, front speed.  The speeds of the single records scatter by
    // +-8 % (nine records, n^2 = 2) and +-3 % (three records, n^2 = 1,
    // a = 4 1/2 in): about twice the standard error of the mean.
    double damFrontSpeedPct = 6.0;
    // Dam break, time from the normalisation point Z = 1.44 on.  The records
    // scatter by +-7 % in it and the way the diaphragm came away still shows
    // (the experiment reaches Z = 1.44 late and then gains on a clean release).
    double damFrontAnchoredPct = 10.0;
    // Dam break, rate of fall of the column (two records per shape).
    double damColumnRatePct = 10.0;
    // Sloshing period.  Linear theory is exact for small waves; the
    // finite-amplitude correction is of second order: (k a)^2 is 0.016 at
    // tilt 0.05 and 0.003 at tilt 0.02, times a coefficient of order 0.1.
    double sloshPeriodPct = 1.0;
    // Sloshing, numerical loss: per cent of the wave energy lost per period
    // with (almost) no viscosity; an ideal liquid loses none.  Real water in
    // a 1 m tank with no-slip walls loses about 0.9 % per period (the
    // Stokes-layer rate above with nu = 1e-6 m^2/s), so a numerical loss
    // above 2 % visibly over-damps.
    double sloshNumericalLossAbs = 2.0;
    // Sloshing with viscosity, against the theory of a tank with no-slip walls.
    // The theory is exact for the side walls (--self-test: 0.2 %) and a
    // thin-layer estimate for the floor and the end walls (an eighth of the
    // wall effect in the thin tank, half of it in the cube); removing the
    // numerical loss leaves a few per cent of uncertainty.  A second-order
    // wall is 8 % high with the layer 1.2 cells thick (the 1-D problem).
    double sloshViscousPct = 15.0;
    double sloshViscousPeriodPct = 5.0;
    // Bubble: the coefficient is 0.707-0.711 in the literature and the walls
    // cost a few per cent.
    double bubbleFroudePct = 10.0;
    // Bubble: an incompressible bubble keeps its volume.
    double bubbleVolumePct = 10.0;
};
const Tolerances kTol{};

// ===========================================================================
// Small tools
// ===========================================================================

struct Options {
    std::string benchmark = "all";
    bool quick = false;
    std::string backend = "default";
    float boxSize = 1.0f;
    std::string only;
    std::string dumpDir;
    bool verbose = false;
    bool list = false;
    bool selfTest = false;
    // Sensitivity studies (not part of the scorecard): particles per cell
    // (0 = the solver default), time step cap in the 1 m box, CFL number.
    int particlesPerCell = 0;
    float dtCap = 0.01f;
    float cfl = 0.9f;
    // Params::viscosityWallOnFace (-1 = the solver default), for the rows
    // before and after that switch.
    int viscWallOnFace = -1;
    // Box-size studies (-1 = the solver default): Params::referenceBoxSize
    // (0 = the constants that carry units are not scaled with the box),
    // densityRelaxTime and pressureTol as written, gravityStepLimit.
    float referenceBox = -1.0f;
    float densityRelaxTime = -1.0f;
    float pressureTol = -1.0f;
    float gravityStepLimit = -1.0f;
    // Closed air pockets (-1 = the solver default): Params::twoPhasePocketVolume,
    // twoPhasePocketRelaxTime (s, reference box), twoPhasePocketMinCells.
    int pocketVolume = -1;
    int solverFixes = -1;   // --solver-fixes 1 (2026-11-30): the fixes after plan step 14 in every solver the tool builds
    float pocketTau = -1.0f;
    float pocketMinCells = -1.0f;
    // Plan row 3 (2026-11-11): --units-test runs the units tests instead of
    // the scorecard; --units-record prints the solver's units record
    // (MACWater3D::unitsRecord) before every run (the header always holds
    // the one of the first run).
    bool unitsTest = false;
    bool unitsRecord = false;
    // Plan row 4 (2026-11-12): --emitter-test runs the emitter tests.
    bool emitterTest = false;
    // Plan row 5 (2026-11-18): --solid-test runs the SDF solid tests;
    // --emitter-covered 0|1 sets Params::emitterCoveredInflow (-1 = default).
    bool solidTest = false;
    int emitterCovered = -1;
};

bool hasFlag(int argc, char** argv, const char* name) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], name) == 0) return true;
    }
    return false;
}

bool stringArg(int argc, char** argv, const char* name, std::string& out) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], name) == 0) {
            out = argv[i + 1];
            return true;
        }
    }
    return false;
}

struct LineFit {
    bool ok = false;
    int n = 0;
    double slope = 0.0;
    double intercept = 0.0;
    double slopeError = 0.0;   // standard error of the slope
};

LineFit fitLine(const std::vector<double>& x, const std::vector<double>& y) {
    LineFit f;
    f.n = (int)std::min(x.size(), y.size());
    if (f.n < 2) return f;
    double mx = 0.0, my = 0.0;
    for (int i = 0; i < f.n; ++i) { mx += x[(std::size_t)i]; my += y[(std::size_t)i]; }
    mx /= f.n;
    my /= f.n;
    double sxx = 0.0, sxy = 0.0, syy = 0.0;
    for (int i = 0; i < f.n; ++i) {
        const double ex = x[(std::size_t)i] - mx;
        const double ey = y[(std::size_t)i] - my;
        sxx += ex * ex;
        sxy += ex * ey;
        syy += ey * ey;
    }
    if (!(sxx > 0.0)) return f;
    f.slope = sxy / sxx;
    f.intercept = my - f.slope * mx;
    if (f.n > 2) f.slopeError = std::sqrt(std::max(0.0, syy - f.slope * sxy) / (double)(f.n - 2) / sxx);
    f.ok = std::isfinite(f.slope);
    return f;
}

double medianOf(std::vector<double> v) {
    if (v.empty()) return kNaN;
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    return (n % 2u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

// The k-th largest value (k = 1: the largest); the smallest one when the
// vector holds fewer than k values.  Reorders the vector.
float kthLargest(std::vector<float>& v, int k) {
    const std::size_t idx = std::min(v.size() - 1u, (std::size_t)std::max(0, k - 1));
    std::nth_element(v.begin(), v.begin() + (std::ptrdiff_t)idx, v.end(), [](float a, float b) { return a > b; });
    return v[idx];
}

// First time the series y(t) rises to `level` (rising = true) or falls to it,
// linearly interpolated between samples; NaN when it never does.
double firstCrossing(const std::vector<double>& t, const std::vector<double>& y, double level, bool rising) {
    for (std::size_t i = 0; i < t.size() && i < y.size(); ++i) {
        const bool reached = rising ? (y[i] >= level) : (y[i] <= level);
        if (!reached) continue;
        if (i == 0) return t[0];
        const double dy = y[i] - y[i - 1];
        if (dy == 0.0) return t[i];
        const double s = std::clamp((level - y[i - 1]) / dy, 0.0, 1.0);
        return t[i - 1] + s * (t[i] - t[i - 1]);
    }
    return kNaN;
}

std::string fmt(double v, int precision) {
    if (!std::isfinite(v)) return "n/a";
    std::ostringstream os;
    os << std::fixed << std::setprecision(precision) << v;
    return os.str();
}

// ===========================================================================
// Running the solver
// ===========================================================================

struct RunSpec {
    std::string scene;            // column | slosh | bubbletank
    int nx = 0, ny = 0, nz = 0;
    bool twoPhase = false;
    bool gpu = true;
    std::string tag;              // thin | 3D | "" : part of the grid label of the row
    float columnRatio = 2.0f;     // column: n^2
    float poolHeight = 0.40f;     // slosh: pool height, fraction of the box height
    float tilt = 0.02f;           // slosh: surface tilt, fraction of the box height at the x faces
    double viscosity = -1.0;      // m^2/s in the 1 m box (< 0: the solver default)
    float bubbleStretch = 1.0f;   // bubbletank: shape of the released bubble (BubbleGeometry::stretch)

    std::string grid() const {
        std::ostringstream os;
        os << nx << "x" << ny << "x" << nz;
        if (!tag.empty()) os << " " << tag;
        return os.str();
    }
    std::string phase() const { return twoPhase ? "two" : "single"; }
    std::string backend() const { return gpu ? "gpu" : "cpu"; }
    std::string label() const {
        std::ostringstream os;
        os << scene;
        if (scene == "column") os << "_n2-" << columnRatio;
        if (scene == "slosh") os << "_tilt" << tilt << (viscosity >= 0.0 ? "_visc" : "");
        if (scene == "bubbletank" && bubbleStretch != 1.0f) os << "_stretch" << bubbleStretch;
        os << "_" << nx << "x" << ny << "x" << nz << (tag.empty() ? "" : "_") << tag
           << "_" << phase() << "_" << backend();
        return os.str();
    }
};

struct Health {
    bool ran = false;
    bool finite = true;
    bool cudaActive = false;
    std::string backendName;
    int steps = 0;
    double simulated = 0.0;
    double wallSeconds = 0.0;
    double sumIters = 0.0;
    int maxIters = 0;
    int capHits = 0;                 // steps in which the pressure solve stopped at its iteration cap
    double capHitDivergence = 0.0;   // largest divergence (1/s) left by such a step
    double maxPostDivergence = 0.0;
    int particlesStart = 0;
    int liquidStart = 0;
    int liquidEnd = 0;
    int limitSteps[5] = {0, 0, 0, 0, 0};   // steps set by the cap, cell crossing, gravity, the floor, a nozzle stream (MACWater3D::StepLimit)
    std::string problem;   // empty when the run is usable
};

// The particle cap must hold the seeded liquid plus room for reseeding, and
// in two-phase mode the air of the whole box as well (the rule of
// tools/water3d_backend_compare.cpp, ensureParticleCapacity).
void ensureParticleCapacity(MACWater3D& sim, std::size_t needed) {
    long long want = (long long)needed + std::max<long long>(65536, (long long)needed / 8);
    if (sim.params.twoPhase) {
        const long long cells = (long long)sim.nx * sim.ny * sim.nz;
        const long long airFill = cells * (long long)std::max(1, sim.params.particlesPerCell);
        want = std::max(want, airFill * 5 / 4 + 65536);
        want = std::max(want, airFill + (long long)needed + 65536);
    }
    if ((long long)sim.params.maxParticles >= want) return;
    MACWater3D::Params p = sim.params;
    p.maxParticles = (int)std::min<long long>(want, 2000000000LL);
    sim.setParams(p);
}

// --units-break visc_sweeps: Params::viscosityConverge off in openSession.
bool g_viscousSweepsOff = false;
// Sensitivity studies of 2026-11-19 (which rows the reseeding and the enclosed-void rule move), every solver the
// tool builds: --reseed-interval N sets Params::reseedInterval (a very large N switches the reseeding off);
// --no-liquid-extend 1 sets MACWater3D::solidTest.noLiquidExtend (an empty cell is never counted liquid).
int g_reseedInterval = -1;
bool g_noLiquidExtend = false;
std::vector<std::pair<std::string, std::string>> g_fixParams;   // --fix-param NAME=VALUE (2026-11-30)

struct Session {
    std::unique_ptr<MACWater3D> sim;
    float dtMax = 0.01f;
    float cfl = 0.9f;
    Health health;
    std::chrono::high_resolution_clock::time_point started;
};

// Builds the solver the way the compare tool does (construct, backend,
// parameters) and leaves the scene to the caller.
Session openSession(const RunSpec& r, const Options& opt) {
    Session s;
    const int maxDim = std::max({r.nx, r.ny, r.nz, 1});
    const float dx = opt.boxSize / static_cast<float>(maxDim);
    s.dtMax = opt.dtCap * std::sqrt(opt.boxSize);
    s.cfl = opt.cfl;
    s.sim = std::make_unique<MACWater3D>(r.nx, r.ny, r.nz, dx, s.dtMax);
    MACWater3D& sim = *s.sim;
    sim.setBackendPreference(r.gpu ? MACWater3D::BackendPreference::CUDA : MACWater3D::BackendPreference::CPU);
    MACWater3D::Params p = sim.params;
    if (opt.particlesPerCell > 0) p.particlesPerCell = opt.particlesPerCell;
    if (opt.viscWallOnFace >= 0) p.viscosityWallOnFace = (opt.viscWallOnFace != 0);
    if (r.viscosity >= 0.0) p.viscosity = (float)r.viscosity;
    if (opt.boxSize != 1.0f) p.viscosity *= std::pow(opt.boxSize, 1.5f);   // same Reynolds number at every box size
    if (opt.referenceBox >= 0.0f) p.referenceBoxSize = opt.referenceBox;
    if (opt.densityRelaxTime >= 0.0f) p.densityRelaxTime = opt.densityRelaxTime;
    if (opt.pressureTol >= 0.0f) p.pressureTol = opt.pressureTol;
    if (opt.gravityStepLimit >= 0.0f) p.gravityStepLimit = opt.gravityStepLimit;
    if (opt.pocketVolume >= 0) p.twoPhasePocketVolume = (opt.pocketVolume != 0);
    if (opt.pocketTau >= 0.0f) p.twoPhasePocketRelaxTime = opt.pocketTau;
    if (opt.pocketMinCells >= 0.0f) p.twoPhasePocketMinCells = opt.pocketMinCells;
    if (g_viscousSweepsOff) p.viscosityConverge = false;
    if (g_reseedInterval > 0) p.reseedInterval = g_reseedInterval;
    if (opt.solverFixes == 1 && !r.twoPhase) {
        // the eight settings of Water3DSetup::applySolverFixes (src/water3d_setup.cpp, not linked into this tool)
        p.pressureReflection = 0.9f;
        p.transferCompensation = 0.8f;
        p.transferCompensationIters = 2;
        p.transferCompensationCutCells = 0.0f;
        p.particlesToWalls = true;
        p.viscosityPressurePredictor = true;
        p.densityCorrectsPositions = true;
        p.reseedAffine = true;
    }
    for (const auto& kv : g_fixParams) {   // --fix-param NAME=VALUE (2026-11-30): one of them by name, after --solver-fixes
        const float x = std::strtof(kv.second.c_str(), nullptr);
        if (kv.first == "pressureReflection") p.pressureReflection = x;
        else if (kv.first == "transferCompensation") p.transferCompensation = x;
        else if (kv.first == "transferCompensationIters") p.transferCompensationIters = (int)x;
        else if (kv.first == "particlesToWalls") p.particlesToWalls = x != 0.0f;
        else if (kv.first == "viscosityPressurePredictor") p.viscosityPressurePredictor = x != 0.0f;
        else if (kv.first == "densityCorrectsPositions") p.densityCorrectsPositions = x != 0.0f;
        else if (kv.first == "reseedAffine") p.reseedAffine = x != 0.0f;
        else if (kv.first == "pressureReflectionGravityMove") p.pressureReflectionGravityMove = x != 0.0f;
        else if (kv.first == "transferCompensationSurfaceBand") p.transferCompensationSurfaceBand = (int)x;
        else if (kv.first == "transferCompensationMaxShare") p.transferCompensationMaxShare = x;
        else if (kv.first == "transferCompensationThinOnly") p.transferCompensationThinOnly = x != 0.0f;
        else if (kv.first == "densityProjection") p.densityProjection = x != 0.0f;
        else if (kv.first == "useAPIC") p.useAPIC = x != 0.0f;
        else if (kv.first == "liquidSurfaceByFraction") p.liquidSurfaceByFraction = x != 0.0f;   // 2026-11-30, plan step 45
        else if (kv.first == "wallGhostMirror") p.wallGhostMirror = x != 0.0f;                   // 2026-11-30, plan step 45
        else if (kv.first == "filmFloorPressure") p.filmFloorPressure = x != 0.0f;               // 2026-11-30, plan step 46
        else if (kv.first == "filmFloorFriction") p.filmFloorFriction = x != 0.0f;               // 2026-11-30, plan step 46
        else if (kv.first == "freeSlipWalls") p.freeSlipWalls = x != 0.0f;
        else if (kv.first == "filmContactAngleDeg") p.filmContactAngleDeg = x;
        else if (kv.first == "ghostFluidSurface") p.ghostFluidSurface = x != 0.0f;
        else if (kv.first == "extrapolationIters") p.extrapolationIters = (int)x;
        else if (kv.first == "densityDeadBand") p.densityDeadBand = x;
        else if (kv.first == "flipBlend") p.flipBlend = x;
        else if (kv.first == "levelSetGhost") p.levelSetGhost = x != 0.0f;     // 2026-12-02, plan step 30 (card only)
        else if (kv.first == "levelSetMask") p.levelSetMask = x != 0.0f;       // 2026-12-02, plan step 30 (card only)
        else if (kv.first == "levelSetKernel") p.levelSetKernel = x;           // 2026-12-02, plan step 30
        else if (kv.first == "levelSetRadius") p.levelSetRadius = x;           // 2026-12-02, plan step 30
        else if (kv.first == "capillaryPressure") p.capillaryPressure = x != 0.0f;            // 2026-12-02, plan step 31 (card only)
        else if (kv.first == "capillarySmoothPasses") p.capillarySmoothPasses = (int)x;       // 2026-12-02, plan step 31
        else if (kv.first == "capillaryKappaFade") p.capillaryKappaFade = x;                  // 2026-12-02, plan step 31
        else if (kv.first == "capillaryFloorBand") p.capillaryFloorBand = (int)x;             // 2026-12-02, plan step 31
        else if (kv.first == "capillaryStepFactor") p.capillaryStepFactor = x;                // 2026-12-02, plan step 31
        else if (kv.first == "surfaceTension") p.surfaceTension = x;
        else if (kv.first == "reseedInterval") p.reseedInterval = (int)x;                    // 2026-12-02, rig leftovers item 3
        else if (kv.first == "reseedRelaxIters") p.reseedRelaxIters = (int)x;                // 2026-12-02, rig leftovers item 3
        else if (kv.first == "viscosity") p.viscosity = x;                                   // 2026-12-02, rig leftovers item 3
        else if (kv.first == "densityRelaxTime") p.densityRelaxTime = x;                     // 2026-12-02, rig leftovers item 3
        else if (kv.first == "transferCompensationCutCells") p.transferCompensationCutCells = x;   // 2026-12-02, item 3
        else if (kv.first == "maskDilations") p.maskDilations = (int)x;                      // 2026-12-02, rig leftovers item 3
        else if (kv.first == "stepSpeedWaterFaces") p.stepSpeedWaterFaces = x != 0.0f;       // 2026-12-02, rig leftovers item 2
        else if (kv.first == "solidSliverCellsClosed") p.solidSliverCellsClosed = x != 0.0f; // 2026-12-02, rig leftovers item 1
        else if (kv.first == "isolatedDropsBallistic") p.isolatedDropsBallistic = x != 0.0f; // 2026-12-02, rig leftovers item 4
        else if (kv.first == "densitySurfaceDepth") p.densitySurfaceDepth = x;            // 2026-12-02, rig leftovers item 3 (metres)
        else if (kv.first == "densityNoMeanTerm") p.densityNoMeanTerm = x != 0.0f;        // 2026-12-02, rig leftovers item 3 (test)
        else if (kv.first == "solidSurfaceFacesClosed") p.solidSurfaceFacesClosed = x != 0.0f; // 2026-12-02
        else {   // any other Params field by its name, read strictly (the shared list, Sim/Water3D/water3d_params_list.h; 2026-12-03)
            std::string err;
            if (!water3d_params::setByName(p, kv.first, kv.second, &err)) {
                std::fprintf(stderr, "--fix-param %s=%s: %s\n", kv.first.c_str(), kv.second.c_str(), err.c_str());
                std::exit(2);
            }
        }
        if ((p.levelSetGhost || p.levelSetMask || p.capillaryPressure) && !r.gpu) {
            // the level set runs on the card only: refused for a CPU run; the CPU probe that prints the units record (never
            // stepped) just leaves it off
            if (opt.backend == "cpu") {
                std::fprintf(stderr, "--fix-param levelSetGhost / levelSetMask / capillaryPressure: the level set runs on the card only (--backend gpu)\n");
                std::exit(2);
            }
            p.levelSetGhost = false;
            p.levelSetMask = false;
            p.capillaryPressure = false;
        }
    }
    sim.solidTest.noLiquidExtend = g_noLiquidExtend;
    if (r.twoPhase) {
        // The air fills the box when the mode turns on: the cap must already
        // hold a full box (as in the compare tool).
        const long long cells = (long long)sim.nx * sim.ny * sim.nz;
        const long long want = cells * (long long)std::max(1, p.particlesPerCell) * 5 / 4 + 65536;
        if ((long long)p.maxParticles < want) p.maxParticles = (int)std::min<long long>(want, 2000000000LL);
    }
    p.twoPhase = r.twoPhase;
    sim.setParams(p);
    s.started = std::chrono::high_resolution_clock::now();
    return s;
}

int countLiquid(const MACWater3D& sim) {
    int n = 0;
    for (const MACWater3D::Particle& p : sim.particles) {
        if (p.phase != MACWater3D::kPhaseAir) ++n;
    }
    return n;
}

void seedSession(Session& s, const std::vector<MACWater3D::Vec3>& pos, const std::vector<MACWater3D::Vec3>& vel,
                 const RunSpec& r) {
    MACWater3D& sim = *s.sim;
    ensureParticleCapacity(sim, pos.size());
    sim.addParticlesDirect(pos, vel);
    sim.syncHostAll();
    s.health.particlesStart = (int)sim.particles.size();
    s.health.liquidStart = countLiquid(sim);
    s.health.cudaActive = sim.isCudaEnabled();
    s.health.backendName = sim.stats().backendName;
    if (r.gpu && !s.health.cudaActive) s.health.problem = "CUDA backend unavailable (the run used the CPU path)";
    if (s.health.liquidStart != (int)pos.size()) {
        std::ostringstream os;
        os << "seeding truncated: " << s.health.liquidStart << " of " << pos.size() << " liquid particles";
        s.health.problem = os.str();
    }
}

// One step with the solver's time step rule (cap, cell crossing, gravity)
// and the tools' floor of 2 % of the cap.
void advance(Session& s) {
    MACWater3D& sim = *s.sim;
    const MACWater3D::TimeStepLimits limits = sim.timeStepLimits(s.dtMax, s.cfl, sim.stats().maxSpeed, s.dtMax * 0.02f);
    sim.setDt(limits.dt);
    sim.step();
    Health& h = s.health;
    ++h.limitSteps[std::clamp((int)limits.binding, 0, 4)];
    h.simulated += sim.dt;
    ++h.steps;
    const MACWater3D::Stats& st = sim.stats();
    h.sumIters += st.pressureIters;
    h.maxIters = std::max(h.maxIters, st.pressureIters);
    h.maxPostDivergence = std::max(h.maxPostDivergence, (double)st.postProjectionMaxDivergence);
    const int cap = sim.params.twoPhase ? sim.params.twoPhasePCGIters : sim.params.pressureMGVCycles;
    if (cap > 0 && st.pressureIters >= cap) {
        ++h.capHits;
        h.capHitDivergence = std::max(h.capHitDivergence, (double)st.postProjectionMaxDivergence);
    }
    if (!std::isfinite(st.maxSpeed) || !std::isfinite(st.kineticEnergyLiquid)) h.finite = false;
}

void closeSession(Session& s) {
    MACWater3D& sim = *s.sim;
    Health& h = s.health;
    sim.syncHostParticles();
    h.liquidEnd = countLiquid(sim);
    h.ran = true;
    h.wallSeconds = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - s.started).count();
    if (!h.finite && h.problem.empty()) h.problem = "non-finite velocities";
    s.sim.reset();
}

// Runs in which the pressure solve hit its iteration cap (listed after the table).
std::vector<std::string> g_unconverged;

void printHealth(const RunSpec& r, const Health& h) {
    std::cout << "  run " << r.label() << ": steps=" << h.steps << " simulated_s=" << fmt(h.simulated, 4)
              << " wall_s=" << fmt(h.wallSeconds, 1)
              << " iters_mean=" << fmt(h.steps > 0 ? h.sumIters / h.steps : 0.0, 1) << " iters_max=" << h.maxIters
              << " post_div_max=" << fmt(h.maxPostDivergence, 5)
              << " liquid_particles=" << h.liquidStart << "->" << h.liquidEnd
              << " dt_set_by=cap:" << h.limitSteps[0] << ",cell:" << h.limitSteps[1]
              << ",gravity:" << h.limitSteps[2] << ",floor:" << h.limitSteps[3]
              << (h.limitSteps[4] > 0 ? ",nozzle_stream:" + std::to_string(h.limitSteps[4]) : std::string())
              << " backend=\"" << h.backendName << "\"";
    if (h.capHits > 0) {
        std::cout << " PRESSURE_NOT_CONVERGED_STEPS=" << h.capHits << " (divergence left up to " << fmt(h.capHitDivergence, 3) << " 1/s)";
        std::ostringstream os;
        os << r.label() << ": " << h.capHits << " of " << h.steps << " steps, divergence left up to "
           << fmt(h.capHitDivergence, 3) << " 1/s";
        g_unconverged.push_back(os.str());
    }
    if (!h.problem.empty()) std::cout << " PROBLEM=\"" << h.problem << "\"";
    std::cout << std::endl;
}

std::ofstream openDump(const Options& opt, const RunSpec& r) {
    std::ofstream f;
    if (opt.dumpDir.empty()) return f;
    f.open(opt.dumpDir + "/" + r.label() + ".csv");
    f << std::setprecision(9);
    return f;
}

// ===========================================================================
// Case 1: dam break
// ===========================================================================

struct ColumnResult {
    Health health;
    water3d_scenes::ColumnGeometry geom;
    double n2 = 0.0;              // column height over width as seeded
    std::vector<double> T;        // n t sqrt(g / a), one sample per step
    std::vector<double> tau;      // t sqrt(g / a)
    std::vector<double> Z, H;     // front position and column height (definitions below)
    std::vector<double> Zbulk, Hbulk;   // cross-check definitions
};

// Front and column height from the liquid particles.
//
// Front z: the liquid particles of the lowest cell row (within one cell of
// the floor) are sorted into the cell columns across the tank width; in each
// column the third-largest distance from the back wall is taken (the two
// leading particles are ignored), and z is the median of that over the
// columns, plus half the particle seeding spacing so that the untouched column
// reads Z = 1.  Stray droplets ahead of the front (a few particles, or a
// minority of the columns) do not move it.
//
// Column height eta: the same statistic taken upwards in the strip next to
// the back wall (width a / 8, at least one cell): third-highest liquid
// particle per column across the width, median over the columns, plus half the
// seeding spacing (H = 1 for the untouched column).
//
// Cross-checks (printed with --verbose and in the dump): Zbulk is the distance
// beyond which less than half a cell row of floor liquid lies (all columns
// together); Hbulk is the liquid volume in the strip over its floor area.
struct ColumnProbe {
    double Z = kNaN, H = kNaN, Zbulk = kNaN, Hbulk = kNaN;
};

ColumnProbe probeColumn(MACWater3D& sim, const water3d_scenes::ColumnGeometry& g,
                        std::vector<std::vector<float>>& front, std::vector<std::vector<float>>& top,
                        std::vector<float>& floorAll) {
    ColumnProbe out;
    sim.syncHostParticles();
    const int bt = std::max(1, sim.params.borderThickness);
    const int kLo = bt;
    const int kHi = std::max(kLo + 1, sim.nz - bt);
    const int cols = kHi - kLo;
    const float dx = sim.dx;
    const int ppc = std::max(1, sim.params.particlesPerCell);
    const int n1 = (int)std::ceil(std::cbrt((float)ppc));
    const double halfSpacing = 0.5 * (double)dx / (double)n1;
    const float floorTop = g.floorY + dx;
    const int stripCells = std::max(1, (int)std::lround(0.125 * (double)g.aCells));
    const float stripMax = g.wallX + (float)stripCells * dx;

    front.resize((std::size_t)cols);
    top.resize((std::size_t)cols);
    for (auto& v : front) v.clear();
    for (auto& v : top) v.clear();
    floorAll.clear();
    long long stripCount = 0;
    for (const MACWater3D::Particle& p : sim.particles) {
        if (p.phase == MACWater3D::kPhaseAir) continue;
        const int k = std::clamp((int)std::floor(p.z / dx), kLo, kHi - 1) - kLo;
        if (p.y < floorTop) {
            front[(std::size_t)k].push_back(p.x);
            floorAll.push_back(p.x);
        }
        if (p.x < stripMax) {
            top[(std::size_t)k].push_back(p.y);
            ++stripCount;
        }
    }
    std::vector<double> perColumn;
    for (auto& v : front) {
        if (!v.empty()) perColumn.push_back((double)kthLargest(v, 3));
    }
    if (!perColumn.empty()) out.Z = (medianOf(perColumn) - (double)g.wallX + halfSpacing) / (double)g.a;
    perColumn.clear();
    for (auto& v : top) {
        if (!v.empty()) perColumn.push_back((double)kthLargest(v, 3));
    }
    if (!perColumn.empty()) out.H = (medianOf(perColumn) - (double)g.floorY + halfSpacing) / (double)g.height;

    if (!floorAll.empty()) {
        const int tail = std::max(1, (int)std::lround(0.5 * (double)ppc * (double)cols));
        out.Zbulk = ((double)kthLargest(floorAll, tail) + 0.5 * (double)dx - (double)g.wallX) / (double)g.a;
    }
    out.Hbulk = (double)stripCount / ((double)ppc * (double)stripCells * (double)cols) * (double)dx / (double)g.height;
    return out;
}

ColumnResult runColumn(const RunSpec& r, const Options& opt) {
    ColumnResult out;
    Session s = openSession(r, opt);
    MACWater3D& sim = *s.sim;
    out.geom = water3d_scenes::columnGeometry(sim, r.columnRatio);
    const water3d_scenes::ColumnGeometry& g = out.geom;
    {
        std::vector<MACWater3D::Vec3> pos, vel;
        water3d_scenes::seedColumn(sim, pos, vel, g);
        seedSession(s, pos, vel, r);
    }
    out.n2 = (double)g.heightCells / (double)g.aCells;
    const double n = std::sqrt(out.n2);
    const double gravity = std::fabs((double)sim.params.gravity);
    const double tauPerSecond = std::sqrt(gravity / (double)g.a);
    // Long enough for the scored ranges of both tables with a margin of 0.3-0.6
    // in tau, and stopped before the front meets the far wall.
    const double tEnd = ((out.n2 > 1.5) ? kDamN2 : kDamN1).runUntilT;   // in T
    const double zStop = (double)(g.endX - g.wallX) / (double)g.a - 0.25;

    std::ofstream dump = openDump(opt, r);
    if (dump.is_open()) dump << "t_s,T,tau,Z,H,Zbulk,Hbulk\n";
    std::vector<std::vector<float>> front, top;
    std::vector<float> floorAll;
    while (s.health.steps < 200000 && s.health.finite) {
        advance(s);
        const ColumnProbe p = probeColumn(sim, g, front, top, floorAll);
        const double tau = s.health.simulated * tauPerSecond;
        out.tau.push_back(tau);
        out.T.push_back(n * tau);
        out.Z.push_back(p.Z);
        out.H.push_back(p.H);
        out.Zbulk.push_back(p.Zbulk);
        out.Hbulk.push_back(p.Hbulk);
        if (dump.is_open()) {
            dump << s.health.simulated << "," << n * tau << "," << tau << "," << p.Z << "," << p.H << ","
                 << p.Zbulk << "," << p.Hbulk << "\n";
        }
        if (n * tau >= tEnd || p.Z >= zStop) break;
    }
    closeSession(s);
    out.health = s.health;
    return out;
}

// ===========================================================================
// Case 2: sloshing
// ===========================================================================

struct SloshResult {
    Health health;
    // Geometry and theory.
    double length = 0.0, width = 0.0, depth = 0.0, airDepth = 0.0;
    double k = 0.0;
    double omegaLinear = 0.0, periodLinear = 0.0;
    double viscosity = 0.0;       // m^2/s as run
    double gravity = 0.0, liquidDensity = 0.0;
    // Series.
    std::vector<double> t, q, a1, ke;
    // Analysis.
    bool analysed = false;
    int crossings = 0, halfCycles = 0;
    double period = kNaN, periodError = kNaN;
    double beta = kNaN, betaError = kNaN;   // energy decay rate, 1/s
    double betaKinetic = kNaN;              // the same from the maxima of the kinetic energy
    double meanInverseSquare = kNaN;        // mean of 1 / (mean q^2) over the half cycles used, s^2/m^2
    double amplitude = kNaN;                // first-mode surface amplitude at the start, m
};

// A half cycle whose mean q^2 has fallen below this fraction of the first
// one's (amplitude below about a third) ends the analysis.  Past that point a
// strongly damped wave is a fraction of a cell high and no longer measures the
// viscosity: its zero crossings wander (128 grid, nu = 1e-3: half periods of
// 0.63 0.64 0.64 0.64 s, then 0.62 0.57 0.54 0.62 0.72 s) and the numerical
// loss, a constant power, takes a growing share of the decay.  Until
// 2026-11-11 the floor was 0.0025, which made the viscous period read 2.4 %
// short on the 64 grid and 7.7 % short on the 128 grid when the clean part of
// the same records is 7 % and 4 % short, and the decay 0.88 and 1.11 of the
// theory when that part gives 0.72 and 0.90.  Runs with the default viscosity
// never reach the floor (they lose at most a quarter of their energy per
// period, over five periods).
constexpr double kSloshSignalFloor = 0.10;

void analyseSlosh(SloshResult& s) {
    const std::size_t n = s.t.size();
    if (n < 8 || !(s.periodLinear > 0.0)) return;
    // Zero crossings of q; half cycles shorter than a quarter of the linear
    // period are noise around a crossing.
    const double minGap = 0.25 * s.periodLinear;
    std::vector<double> cross;
    for (std::size_t i = 1; i < n; ++i) {
        const double a = s.q[i - 1], b = s.q[i];
        if (a == 0.0 || (a < 0.0) == (b < 0.0)) continue;
        const double tc = s.t[i - 1] + (s.t[i] - s.t[i - 1]) * a / (a - b);
        if (tc < minGap) continue;
        if (!cross.empty() && tc - cross.back() < minGap) continue;
        cross.push_back(tc);
    }
    // Mean of q^2 and maximum of the kinetic energy over every complete half
    // cycle (the first one runs from the release to the first crossing), as
    // long as the wave stands above the signal floor.
    std::vector<double> edges;
    edges.push_back(0.0);
    edges.insert(edges.end(), cross.begin(), cross.end());
    std::vector<double> mid, logMeanSquare, logKinetic;
    double firstMeanSquare = 0.0, sumInverseSquare = 0.0;
    std::size_t usedCrossings = 0;
    for (std::size_t e = 0; e + 1 < edges.size(); ++e) {
        const double t0 = edges[e], t1 = edges[e + 1];
        double integral = 0.0, prevT = t0, prevQ2 = 0.0, keMax = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            if (s.t[i] <= t0) continue;
            if (s.t[i] >= t1) break;
            const double q2 = s.q[i] * s.q[i];
            integral += 0.5 * (q2 + prevQ2) * (s.t[i] - prevT);
            prevT = s.t[i];
            prevQ2 = q2;
            keMax = std::max(keMax, s.ke[i]);
        }
        integral += 0.5 * prevQ2 * (t1 - prevT);
        const double meanSquare = integral / (t1 - t0);
        if (e == 0) firstMeanSquare = meanSquare;
        if (!(meanSquare > kSloshSignalFloor * firstMeanSquare) || !(meanSquare > 0.0)) break;
        mid.push_back(0.5 * (t0 + t1));
        logMeanSquare.push_back(std::log(meanSquare));
        logKinetic.push_back(keMax > 0.0 ? std::log(keMax) : 0.0);
        sumInverseSquare += 1.0 / meanSquare;
        usedCrossings = e + 1;   // the crossing that closes this half cycle
    }
    s.crossings = (int)usedCrossings;
    s.halfCycles = (int)mid.size();
    if (!mid.empty()) s.meanInverseSquare = sumInverseSquare / (double)mid.size();
    if (usedCrossings >= 3) {
        std::vector<double> idx, tc;
        for (std::size_t i = 0; i < usedCrossings; ++i) {
            idx.push_back((double)i);
            tc.push_back(cross[i]);
        }
        const LineFit f = fitLine(idx, tc);
        if (f.ok) {
            s.period = 2.0 * f.slope;
            s.periodError = 2.0 * f.slopeError;
        }
    }
    if (mid.size() >= 3) {
        const LineFit f = fitLine(mid, logMeanSquare);
        if (f.ok) {
            s.beta = -f.slope;
            s.betaError = f.slopeError;
        }
        const LineFit fk = fitLine(mid, logKinetic);
        if (fk.ok) s.betaKinetic = -fk.slope;
    }
    s.analysed = std::isfinite(s.period) && std::isfinite(s.beta);
}

// First-mode projections of the liquid particles: q, the mean of
// u sin(k (x - x_wall)) (m/s), and a1, the amplitude of the surface
// elevation a1 cos(k (x - x_wall)) (m; the liquid volume weighted by the
// mode shape).  For a small standing wave of amplitude a and frequency w in
// depth h, linear theory gives |q| = a w / (2 k h) at the moment of full flow.
void sloshProjection(const MACWater3D& sim, double k, double wallX, double length, double width,
                     double& q, double& a1) {
    const double dx = (double)sim.dx;
    const double particleVolume = dx * dx * dx / (double)std::max(1, sim.params.particlesPerCell);
    double sumQ = 0.0, sumCos = 0.0;
    long long count = 0;
    for (const MACWater3D::Particle& p : sim.particles) {
        if (p.phase == MACWater3D::kPhaseAir) continue;
        const double arg = k * ((double)p.x - wallX);
        sumQ += (double)p.u * std::sin(arg);
        sumCos += std::cos(arg);
        ++count;
    }
    q = count > 0 ? sumQ / (double)count : 0.0;
    a1 = 2.0 * particleVolume * sumCos / (length * width);
}

SloshResult runSlosh(const RunSpec& r, const Options& opt) {
    SloshResult out;
    Session s = openSession(r, opt);
    MACWater3D& sim = *s.sim;
    {
        std::vector<MACWater3D::Vec3> pos, vel;
        water3d_scenes::seedTiltedPool(sim, pos, vel, r.poolHeight, r.tilt);
        seedSession(s, pos, vel, r);
    }
    const int bt = std::max(1, sim.params.borderThickness);
    const int ppc = std::max(1, sim.params.particlesPerCell);
    const double dx = (double)sim.dx;
    const double wallX = (double)bt * dx;
    out.length = (double)(sim.nx - 2 * bt) * dx;
    out.width = (double)(sim.nz - 2 * bt) * dx;
    const double innerHeight = (double)(sim.ny - 2 * bt) * dx;
    const double particleVolume = dx * dx * dx / (double)ppc;
    out.depth = (double)s.health.liquidStart * particleVolume / (out.length * out.width);
    out.airDepth = innerHeight - out.depth;
    out.k = kPi / out.length;
    out.viscosity = (double)sim.params.viscosity;
    const double gravity = std::fabs((double)sim.params.gravity);
    out.gravity = gravity;
    out.liquidDensity = (double)sim.params.liquidDensity;
    double omega2 = gravity * out.k * std::tanh(out.k * out.depth);
    if (sim.params.capillaryPressure && !r.twoPhase) {
        // Params::capillaryPressure (2026-12-02, plan step 31): capillary-gravity waves, (g k + sigma k^3 / rho) tanh(k h)
        const double sigma = sim.params.surfaceTension > 0.0f ? (double)sim.params.surfaceTension : 0.072;
        omega2 = (gravity * out.k + sigma * out.k * out.k * out.k / (double)sim.params.liquidDensity) * std::tanh(out.k * out.depth);
    }
    if (r.twoPhase && out.airDepth > 0.0) {
        const double rho1 = (double)sim.params.liquidDensity, rho2 = (double)sim.params.airDensity;
        omega2 = gravity * out.k * (rho1 - rho2) /
                 (rho1 / std::tanh(out.k * out.depth) + rho2 / std::tanh(out.k * out.airDepth));
    }
    out.omegaLinear = std::sqrt(omega2);
    out.periodLinear = 2.0 * kPi / out.omegaLinear;

    const double tEnd = 5.2 * out.periodLinear;                 // ten half cycles
    const double sampleEvery = 0.0199 * std::sqrt((double)opt.boxSize);   // every second step at dt = 0.01
    double lastSample = -1.0;
    std::ofstream dump = openDump(opt, r);
    if (dump.is_open()) dump << "t_s,q_m_per_s,a1_m,ke_J\n";
    while (s.health.steps < 200000 && s.health.finite && s.health.simulated < tEnd) {
        advance(s);
        if (lastSample >= 0.0 && s.health.simulated - lastSample < sampleEvery) continue;
        lastSample = s.health.simulated;
        sim.syncHostParticles();
        double q = 0.0, a1 = 0.0;
        sloshProjection(sim, out.k, wallX, out.length, out.width, q, a1);
        out.t.push_back(s.health.simulated);
        out.q.push_back(q);
        out.a1.push_back(a1);
        out.ke.push_back(sim.stats().kineticEnergyLiquid);
        if (dump.is_open()) dump << s.health.simulated << "," << q << "," << a1 << "," << sim.stats().kineticEnergyLiquid << "\n";
    }
    closeSession(s);
    out.health = s.health;
    if (!out.a1.empty()) out.amplitude = std::fabs(out.a1.front());
    analyseSlosh(out);
    return out;
}

// The first mode in a tank whose walls are all no-slip (see the comment at the
// top): energy decay rate and period.  The Stokes layers both damp the wave
// and slow it: w^2 = w0^2 [1 - (1 - i) delta G] with delta = sqrt(2 nu / w)
// at the complex w and G the wall geometry factor, solved by iteration (to
// first order w = w0 - (1 - i) gamma with the wall rate
// 2 gamma = sqrt(2 nu w0) G); the bulk rate 4 nu k^2 is added.
struct NoSlipTheory {
    double decayRate = kNaN;   // of the energy, 1/s
    double period = kNaN;      // s
};

// width: distance between the side walls (m); geometryRest: the wall factor of
// the floor and the end walls (1/m); bulkRate: 4 nu k^2 (1/s).
NoSlipTheory noSlipTheory(double omegaLinear, double viscosity, double width, double geometryRest, double bulkRate) {
    NoSlipTheory out;
    std::complex<double> w(omegaLinear, 0.0);
    for (int it = 0; it < 200; ++it) {
        if (!(w.real() > 0.0)) return out;
        const std::complex<double> lambda = std::sqrt(std::complex<double>(0.0, 1.0) * w / viscosity);   // (1 + i) / delta
        const std::complex<double> half = 0.5 * lambda * width;
        const std::complex<double> side = std::tanh(half) / half;          // two side walls, exact
        const std::complex<double> rest = 2.0 * geometryRest / lambda;     // thin layers: (1 - i) delta G
        w = omegaLinear * std::sqrt(1.0 - side - rest);
    }
    if (!(w.real() > 0.0) || !std::isfinite(w.imag())) return out;
    out.decayRate = 2.0 * w.imag() + bulkRate;
    out.period = 2.0 * kPi / w.real();
    return out;
}

NoSlipTheory noSlipTheory(const SloshResult& s) {
    const double kh2 = 2.0 * s.k * s.depth;
    const double geometryRest = s.k / std::sinh(kh2) + (1.0 - kh2 / std::sinh(kh2)) / s.length;
    return noSlipTheory(s.omegaLinear, s.viscosity, s.width, geometryRest, 4.0 * s.viscosity * s.k * s.k);
}

// The first mode between two no-slip side walls, as a one-dimensional problem
// across the gap (z from wall to wall, `cells` samples at the cell centres):
//     du/dt = -w0 eta + nu d2u/dz2,  u = 0 on the walls,   d eta/dt = w0 mean(u),
// released from rest with eta = 1.  Without viscosity it is the oscillator of
// frequency w0; with it the Stokes layers on the two walls damp and slow the
// wave, the side-wall part of noSlipTheory().  q = mean(u) is analysed like a
// run.
//   wallOnFace = true:  the wall lies on the cell face (the sample next to it
//                       sees its own mirror image), second order.
//   wallOnFace = false: the sample next to the wall sees the value zero one
//                       whole cell away, which is what the solver's viscosity
//                       solve does with Params::viscosityWallOnFace off
//                       (rebuildDiffusionStencils, diffuseJacobiKernel).
//   implicitness 1 = backward Euler (the solver), 0.5 = Crank-Nicolson.
SloshResult wallLayerWave(double periodLinear, double viscosity, double width, int cells, bool wallOnFace,
                          double dt, double implicitness, int sampleEvery) {
    SloshResult s;
    s.periodLinear = periodLinear;
    s.omegaLinear = 2.0 * kPi / periodLinear;
    s.viscosity = viscosity;
    s.width = width;
    const double w0 = s.omegaLinear;
    const double a = viscosity * (double)cells * (double)cells / (width * width);   // nu / dz^2
    const double wallDiagonal = wallOnFace ? 3.0 : 2.0;
    const std::size_t n = (std::size_t)cells;
    std::vector<double> u(n, 0.0), rhs(n), diag(n), work(n);
    auto laplacian = [&](const std::vector<double>& x, std::size_t j) {
        const double below = j > 0 ? x[j - 1] : 0.0, above = j + 1 < n ? x[j + 1] : 0.0;
        const double centre = (j == 0 || j + 1 == n) ? wallDiagonal : 2.0;
        return a * (below + above - centre * x[j]);
    };
    double eta = 1.0, time = 0.0;
    const double tEnd = 5.2 * periodLinear;
    const double lower = -implicitness * dt * a;   // off-diagonal of I - theta dt L
    for (int step = 1; time < tEnd; ++step) {
        for (std::size_t j = 0; j < n; ++j) u[j] -= dt * w0 * eta;
        for (std::size_t j = 0; j < n; ++j) rhs[j] = u[j] + (1.0 - implicitness) * dt * laplacian(u, j);
        // Thomas algorithm.
        for (std::size_t j = 0; j < n; ++j) {
            const double centre = (j == 0 || j + 1 == n) ? wallDiagonal : 2.0;
            diag[j] = 1.0 + implicitness * dt * a * centre;
        }
        work[0] = rhs[0];
        for (std::size_t j = 1; j < n; ++j) {
            const double m = lower / diag[j - 1];
            diag[j] -= m * lower;
            work[j] = rhs[j] - m * work[j - 1];
        }
        u[n - 1] = work[n - 1] / diag[n - 1];
        for (std::size_t j = n - 1; j-- > 0;) u[j] = (work[j] - lower * u[j + 1]) / diag[j];
        double mean = 0.0;
        for (double value : u) mean += value;
        mean /= (double)n;
        eta += dt * w0 * mean;
        time += dt;
        if (step % sampleEvery != 0) continue;
        s.t.push_back(time);
        s.q.push_back(mean);
        s.a1.push_back(eta);
        s.ke.push_back(mean * mean);
    }
    analyseSlosh(s);
    return s;
}

// ===========================================================================
// Case 3: bubble rise
// ===========================================================================

struct BubbleSample {
    double t = 0.0;
    double y = kNaN, x = kNaN, z = kNaN;   // centroid of the main bubble, m
    double top = kNaN;                     // its highest point, m
    double volumeMain = 0.0;               // m^3
    double volumeSubmerged = 0.0;          // all air below the pool surface, m^3
    int pieces = 0;                        // submerged air regions above 2 % of the seeded volume
};

struct BubbleResult {
    Health health;
    water3d_scenes::BubbleGeometry geom;
    double seededVolume = 0.0;      // m^3 (cells whose centre lies in the sphere)
    double equivalentDiameter = 0.0;
    double cellsPerRadius = 0.0;
    std::vector<BubbleSample> samples;
    // Analysis (rises are heights of the centroid above the release point, in d_e).
    double startVolume = kNaN;      // main bubble at the first sample, m^3 (level set)
    double riseNotWhole = kNaN;     // rise at which the bubble stopped being whole (NaN: it stayed whole)
    double riseGone = kNaN;         // rise at which less than a tenth of it was left (NaN: never)
    double volumeKept = kNaN;       // main volume over the starting one after a rise of 2 d_e (or when gone)
    double airKept = kNaN;          // all submerged air over the starting volume at the same sample (not scored:
                                    // tells volume loss from break-up into pieces)
    double froudeEarly = kNaN;      // mean speed over the rise from 0.5 to 2 d_e, over sqrt(g d_e)
    double earlyT0 = kNaN, earlyT1 = kNaN;
    bool steady = false;            // a steady window exists
    std::string steadyNote;
    double t0 = kNaN, t1 = kNaN, y0 = kNaN, y1 = kNaN;   // steady window (s, m)
    double speed = kNaN, speedError = kNaN;              // centroid, m/s
    double speedFirstHalf = kNaN, speedSecondHalf = kNaN;
    double speedTop = kNaN;                              // highest point, m/s
    double volumeRatio = kNaN;                           // mean main volume over the seeded one in the window
    double froude = kNaN;
};

// The air below the pool surface, from the level set the projection uses
// (phiProj, air fraction of a cell = clamp(1/2 + phi / dx, 0, 1), the solver's
// own rule in liquidVolumeFromPhi).  Air cells connected to the top row of the
// tank are the atmosphere; every other connected air region is submerged air.
// The main bubble is the largest of them: its volume, centroid and highest
// point are returned.
BubbleSample probeBubble(MACWater3D& sim, double minPieceVolumeCells,
                         std::vector<int>& label, std::vector<int>& stack) {
    BubbleSample out;
    if (sim.isCudaEnabled()) sim.syncHostDebugField(MACWater3D::DebugField::LevelSet);
    const int nx = sim.nx, ny = sim.ny, nz = sim.nz;
    const std::size_t cells = (std::size_t)nx * ny * nz;
    const std::vector<float>& phi = sim.phiProj;
    if (phi.size() != cells || sim.solid.size() != cells) return out;
    const int bt = std::max(1, sim.params.borderThickness);
    const float dx = sim.dx;
    auto index = [&](int i, int j, int k) { return i + nx * (j + ny * k); };
    auto isAir = [&](int id) { return sim.solid[(std::size_t)id] == 0 && phi[(std::size_t)id] > 0.0f; };
    auto fraction = [&](int id) { return (double)std::clamp(0.5f + phi[(std::size_t)id] / dx, 0.0f, 1.0f); };

    label.assign(cells, 0);   // 0 none, -1 atmosphere, >= 1 submerged region
    stack.clear();
    struct Region {
        double volume = 0.0, mx = 0.0, my = 0.0, mz = 0.0, top = 0.0;
    };
    std::vector<Region> regions(1);   // regions[0] unused
    const int offsets[6][3] = {{-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}};
    auto flood = [&](int mark) {
        while (!stack.empty()) {
            const int id = stack.back();
            stack.pop_back();
            const int i = id % nx, j = (id / nx) % ny, k = id / (nx * ny);
            if (mark > 0) {
                Region& reg = regions[(std::size_t)mark];
                const double f = fraction(id);
                reg.volume += f;
                reg.mx += f * ((double)i + 0.5);
                reg.my += f * ((double)j + 0.5);
                reg.mz += f * ((double)k + 0.5);
                double topHere = (double)j + 1.0;
                if (j + 1 < ny) {
                    const int up = index(i, j + 1, k);
                    if (sim.solid[(std::size_t)up] == 0 && phi[(std::size_t)up] <= 0.0f) {
                        const double a = (double)phi[(std::size_t)id], b = (double)phi[(std::size_t)up];
                        topHere = (double)j + 0.5 + a / (a - b);
                    }
                }
                reg.top = std::max(reg.top, topHere);
            }
            for (const auto& o : offsets) {
                const int ni = i + o[0], nj = j + o[1], nk = k + o[2];
                if (ni < bt || nj < bt || nk < bt || ni >= nx - bt || nj >= ny - bt || nk >= nz - bt) continue;
                const int nid = index(ni, nj, nk);
                if (label[(std::size_t)nid] != 0 || !isAir(nid)) continue;
                label[(std::size_t)nid] = mark;
                stack.push_back(nid);
            }
        }
    };
    const int jTop = ny - bt - 1;
    for (int k = bt; k < nz - bt; ++k) {
        for (int i = bt; i < nx - bt; ++i) {
            const int id = index(i, jTop, k);
            if (label[(std::size_t)id] == 0 && isAir(id)) {
                label[(std::size_t)id] = -1;
                stack.push_back(id);
            }
        }
    }
    flood(-1);
    for (int k = bt; k < nz - bt; ++k) {
        for (int j = bt; j < ny - bt; ++j) {
            for (int i = bt; i < nx - bt; ++i) {
                const int id = index(i, j, k);
                if (label[(std::size_t)id] != 0 || !isAir(id)) continue;
                regions.emplace_back();
                const int mark = (int)regions.size() - 1;
                label[(std::size_t)id] = mark;
                stack.push_back(id);
                flood(mark);
            }
        }
    }
    // Cells on the liquid side of the interface that still hold a fraction of
    // air (-dx/2 < phi <= 0) belong to the region they touch.
    for (int k = bt; k < nz - bt; ++k) {
        for (int j = bt; j < ny - bt; ++j) {
            for (int i = bt; i < nx - bt; ++i) {
                const int id = index(i, j, k);
                if (label[(std::size_t)id] != 0 || sim.solid[(std::size_t)id] != 0) continue;
                const double f = fraction(id);
                if (f <= 0.0) continue;
                int mark = 0;
                for (const auto& o : offsets) {
                    const int ni = i + o[0], nj = j + o[1], nk = k + o[2];
                    if (ni < bt || nj < bt || nk < bt || ni >= nx - bt || nj >= ny - bt || nk >= nz - bt) continue;
                    const int m = label[(std::size_t)index(ni, nj, nk)];
                    if (m > 0) { mark = m; break; }
                }
                if (mark <= 0) continue;
                Region& reg = regions[(std::size_t)mark];
                reg.volume += f;
                reg.mx += f * ((double)i + 0.5);
                reg.my += f * ((double)j + 0.5);
                reg.mz += f * ((double)k + 0.5);
            }
        }
    }
    int best = 0;
    double total = 0.0;
    for (std::size_t m = 1; m < regions.size(); ++m) {
        total += regions[m].volume;
        if (regions[m].volume >= minPieceVolumeCells) ++out.pieces;
        if (best == 0 || regions[m].volume > regions[(std::size_t)best].volume) best = (int)m;
    }
    const double cellVolume = (double)dx * dx * dx;
    out.volumeSubmerged = total * cellVolume;
    if (best > 0 && regions[(std::size_t)best].volume > 0.0) {
        const Region& reg = regions[(std::size_t)best];
        out.volumeMain = reg.volume * cellVolume;
        out.x = reg.mx / reg.volume * dx;
        out.y = reg.my / reg.volume * dx;
        out.z = reg.mz / reg.volume * dx;
        out.top = reg.top * dx;
    }
    return out;
}

// How the rise is judged, in bubble diameters d_e (volume-equivalent diameter
// of the seeded bubble; rises are heights of the centroid of the main bubble
// above the release point).
//  - Whole: the main bubble holds at least kBubbleWholeFraction of its
//    starting volume and of all the air below the pool surface.  Gone: less
//    than kBubbleGoneFraction of its starting volume is left (the run stops).
//  - Volume kept: main volume over the starting one after a rise of
//    kBubbleEarlyTo (or at the moment the bubble is gone, if that comes first).
//  - Early speed: mean speed over the rise from kBubbleEarlyFrom to
//    kBubbleEarlyTo.  The bubble is still changing shape there; the number
//    exists whenever the bubble does, but the row passes only for a bubble
//    that is still whole at the end of that rise.
//  - Steady speed: least-squares slope of the centroid height from a rise of
//    kBubbleWindowStart until the highest point of the bubble is
//    kBubbleWindowSurfaceGap below the pool surface, as long as the bubble
//    is whole; the window must span kBubbleWindowMin.
constexpr double kBubbleWholeFraction = 0.85;
constexpr double kBubbleGoneFraction = 0.10;
constexpr double kBubbleEarlyFrom = 0.5;
constexpr double kBubbleEarlyTo = 2.0;
constexpr double kBubbleWindowStart = 2.5;
constexpr double kBubbleWindowSurfaceGap = 1.5;
constexpr double kBubbleWindowMin = 1.0;

void analyseBubble(BubbleResult& b, double gravity) {
    const double de = b.equivalentDiameter;
    if (!(de > 0.0) || b.samples.empty()) return;
    const double release = (double)b.geom.cy;
    b.startVolume = b.samples.front().volumeMain;
    if (!(b.startVolume > 0.0)) return;
    const double scale = std::sqrt(gravity * de);
    auto whole = [&](const BubbleSample& s) {
        return s.volumeMain >= kBubbleWholeFraction * b.startVolume &&
               s.volumeMain >= kBubbleWholeFraction * s.volumeSubmerged;
    };
    // The samples while a main bubble exists.
    std::vector<double> t, y;
    std::size_t alive = 0;
    double lastRise = 0.0;
    for (; alive < b.samples.size(); ++alive) {
        const BubbleSample& s = b.samples[alive];
        if (s.volumeMain < kBubbleGoneFraction * b.startVolume || !std::isfinite(s.y)) {
            b.riseGone = lastRise;
            break;
        }
        lastRise = (s.y - release) / de;
        if (!std::isfinite(b.riseNotWhole) && !whole(s)) b.riseNotWhole = lastRise;
        t.push_back(s.t);
        y.push_back(s.y);
    }
    // Early speed and the volume kept.
    b.earlyT0 = firstCrossing(t, y, release + kBubbleEarlyFrom * de, true);
    b.earlyT1 = firstCrossing(t, y, release + kBubbleEarlyTo * de, true);
    if (std::isfinite(b.earlyT0) && std::isfinite(b.earlyT1) && b.earlyT1 > b.earlyT0) {
        b.froudeEarly = (kBubbleEarlyTo - kBubbleEarlyFrom) * de / (b.earlyT1 - b.earlyT0) / scale;
        for (std::size_t i = 0; i < alive; ++i) {
            if (b.samples[i].t >= b.earlyT1) {
                b.volumeKept = b.samples[i].volumeMain / b.startVolume;
                b.airKept = b.samples[i].volumeSubmerged / b.startVolume;
                break;
            }
        }
    } else if (std::isfinite(b.riseGone) && alive < b.samples.size()) {
        b.volumeKept = b.samples[alive].volumeMain / b.startVolume;
        b.airKept = b.samples[alive].volumeSubmerged / b.startVolume;
    }
    // Steady window.
    const double yStart = release + kBubbleWindowStart * de;
    const double topLimit = (double)b.geom.poolTop - kBubbleWindowSurfaceGap * de;
    std::vector<double> wt, wy, wtop, wvol;
    for (std::size_t i = 0; i < alive; ++i) {
        const BubbleSample& s = b.samples[i];
        if (!whole(s)) break;
        if (s.y < yStart) continue;
        if (s.top > topLimit) break;
        wt.push_back(s.t);
        wy.push_back(s.y);
        wtop.push_back(s.top);
        wvol.push_back(s.volumeMain);
    }
    if (wt.size() < 4 || wy.back() - wy.front() < kBubbleWindowMin * de) {
        std::ostringstream os;
        os << "no steady window";
        if (std::isfinite(b.riseNotWhole)) os << ": bubble no longer whole after a rise of " << fmt(b.riseNotWhole, 1) << " d_e";
        if (std::isfinite(b.riseGone)) os << ", gone after " << fmt(b.riseGone, 1) << " d_e";
        b.steadyNote = os.str();
        return;
    }
    const LineFit f = fitLine(wt, wy);
    if (!f.ok) { b.steadyNote = "no steady window"; return; }
    b.t0 = wt.front(); b.t1 = wt.back();
    b.y0 = wy.front(); b.y1 = wy.back();
    b.speed = f.slope;
    b.speedError = f.slopeError;
    const std::ptrdiff_t half = (std::ptrdiff_t)(wt.size() / 2u);
    const LineFit f1 = fitLine(std::vector<double>(wt.begin(), wt.begin() + half), std::vector<double>(wy.begin(), wy.begin() + half));
    const LineFit f2 = fitLine(std::vector<double>(wt.begin() + half, wt.end()), std::vector<double>(wy.begin() + half, wy.end()));
    if (f1.ok) b.speedFirstHalf = f1.slope;
    if (f2.ok) b.speedSecondHalf = f2.slope;
    const LineFit ft = fitLine(wt, wtop);
    if (ft.ok) b.speedTop = ft.slope;
    double sum = 0.0;
    for (double v : wvol) sum += v;
    b.volumeRatio = sum / (double)wvol.size() / b.seededVolume;
    b.froude = b.speed / scale;
    b.steady = true;
}

BubbleResult runBubble(const RunSpec& r, const Options& opt) {
    BubbleResult out;
    Session s = openSession(r, opt);
    MACWater3D& sim = *s.sim;
    out.geom = water3d_scenes::bubbleTankGeometry(sim, r.bubbleStretch);
    const water3d_scenes::BubbleGeometry& g = out.geom;
    {
        std::vector<MACWater3D::Vec3> pos, vel;
        water3d_scenes::seedBubble(sim, pos, vel, g);
        seedSession(s, pos, vel, r);
    }
    // Seeded bubble: the cells below the pool surface that received no liquid.
    long long bubbleCells = 0;
    for (int k = 0; k < sim.nz; ++k) {
        for (int j = 0; j < sim.ny; ++j) {
            for (int i = 0; i < sim.nx; ++i) {
                const std::size_t id = (std::size_t)(i + sim.nx * (j + sim.ny * k));
                if (id < sim.solid.size() && sim.solid[id]) continue;
                const float cx = (i + 0.5f) * sim.dx, cy = (j + 0.5f) * sim.dx, cz = (k + 0.5f) * sim.dx;
                if (cy <= g.poolTop && water3d_scenes::insideBubble(g, cx, cy, cz)) ++bubbleCells;
            }
        }
    }
    const double cellVolume = (double)sim.dx * sim.dx * sim.dx;
    out.seededVolume = (double)bubbleCells * cellVolume;
    out.equivalentDiameter = std::cbrt(6.0 * out.seededVolume / kPi);
    out.cellsPerRadius = (double)g.radius / (double)sim.dx;
    const double gravity = std::fabs((double)sim.params.gravity);
    const double de = out.equivalentDiameter;
    // Time for the Davies-Taylor bubble to cover the liquid above it twice
    // over: a slow bubble still reaches the end of the window.
    const double tEnd = 2.0 * (double)(g.poolTop - g.cy) / (kDaviesTaylorFroude * std::sqrt(gravity * de));
    const double sampleEvery = 0.0099 * std::sqrt((double)opt.boxSize);
    double lastSample = -1.0;
    std::ofstream dump = openDump(opt, r);
    if (dump.is_open()) dump << "t_s,y_m,x_m,z_m,top_m,volume_main_m3,volume_submerged_m3,pieces,pockets_held,pocket_volume_m3,pocket_target_m3\n";
    std::vector<int> label, stack;
    while (s.health.steps < 200000 && s.health.finite && s.health.simulated < tEnd) {
        advance(s);
        if (lastSample >= 0.0 && s.health.simulated - lastSample < sampleEvery) continue;
        lastSample = s.health.simulated;
        BubbleSample b = probeBubble(sim, 0.02 * (double)bubbleCells, label, stack);
        b.t = s.health.simulated;
        out.samples.push_back(b);
        if (dump.is_open()) {
            const MACWater3D::Stats& st = sim.stats();
            dump << b.t << "," << b.y << "," << b.x << "," << b.z << "," << b.top << "," << b.volumeMain << ","
                 << b.volumeSubmerged << "," << b.pieces << "," << st.airPocketCount << "," << st.airPocketVolume << ","
                 << st.airPocketTarget << "\n";
        }
        // Done once the bubble is gone or has left the window.
        if (b.volumeMain < kBubbleGoneFraction * out.samples.front().volumeMain) break;
        if (std::isfinite(b.top) && b.top > (double)g.poolTop - 0.5 * de) break;
    }
    closeSession(s);
    out.health = s.health;
    analyseBubble(out, gravity);
    return out;
}

// ===========================================================================
// Scorecard
// ===========================================================================

struct Row {
    std::string caseName;   // table column "case"
    std::string id;         // machine name of the quantity
    std::string quantity;   // what is compared
    std::string grid, phase, backend;
    double measured = kNaN;
    double reference = kNaN;
    bool absolute = false;  // error and tolerance in the unit of the value instead of per cent
    double tolerance = 0.0;
    std::string note;
    bool invalid = false;   // the value is shown but cannot pass (see the note)

    double error() const {
        if (!std::isfinite(measured) || !std::isfinite(reference)) return kNaN;
        if (absolute) return measured - reference;
        return reference != 0.0 ? 100.0 * (measured / reference - 1.0) : kNaN;
    }
    bool pass() const {
        const double e = error();
        return !invalid && std::isfinite(e) && std::fabs(e) <= tolerance;
    }
};

std::vector<Row> g_rows;
bool g_runFailed = false;

void addRow(const RunSpec& r, const Health& h, const std::string& caseName, const std::string& id,
            const std::string& quantity, double measured, double reference, double tolerance,
            bool absolute = false, std::string note = std::string(), bool invalid = false) {
    Row row;
    row.caseName = caseName;
    row.id = id;
    row.quantity = quantity;
    row.grid = r.grid();
    row.phase = r.phase();
    row.backend = r.backend();
    row.measured = h.problem.empty() ? measured : kNaN;
    row.reference = reference;
    row.absolute = absolute;
    row.tolerance = tolerance;
    row.note = h.problem.empty() ? note : h.problem;
    row.invalid = invalid;
    g_rows.push_back(row);
}

// --- dam break rows --------------------------------------------------------

struct TableComparison {
    int points = 0, reached = 0;
    double meanRatio = kNaN;        // mean of simulated / tabulated time over the points
    double meanDifference = kNaN;   // mean of simulated - tabulated time
    double slopeSim = kNaN, slopeRef = kNaN;   // d(level) / d(time) through the points
    // (Sum over the points after the first of the time since the first point,
    // simulated) / (the same, tabulated): the comparison the paper's own
    // normalisation of its records at Z = 1.44 calls for.
    double anchoredRatio = kNaN;
};

// Compares the times at which the simulated series reaches the tabulated
// levels with the tabulated times, over levels within [lo, hi]; the slopes are
// least-squares lines of level against time over levels within [slopeLo, slopeHi].
TableComparison compareWithTable(const std::vector<RefPoint>& table, const std::vector<double>& time,
                                 const std::vector<double>& series, bool rising,
                                 double lo, double hi, double slopeLo, double slopeHi) {
    TableComparison c;
    std::vector<double> tSim, tRef, level;
    double sumRatio = 0.0, sumDiff = 0.0, sumAnchoredSim = 0.0, sumAnchoredRef = 0.0;
    double firstSim = kNaN, firstRef = kNaN;
    for (const RefPoint& p : table) {
        if (p.x < lo - 1.0e-9 || p.x > hi + 1.0e-9) continue;
        ++c.points;
        const double ts = firstCrossing(time, series, p.x, rising);
        if (!std::isfinite(ts)) continue;
        ++c.reached;
        sumRatio += ts / p.y;
        sumDiff += ts - p.y;
        if (c.points == 1) {
            firstSim = ts;
            firstRef = p.y;
        } else if (std::isfinite(firstSim)) {
            sumAnchoredSim += ts - firstSim;
            sumAnchoredRef += p.y - firstRef;
        }
        if (p.x >= slopeLo - 1.0e-9 && p.x <= slopeHi + 1.0e-9) {
            tSim.push_back(ts);
            tRef.push_back(p.y);
            level.push_back(p.x);
        }
    }
    if (c.points > 0 && c.reached == c.points) {
        c.meanRatio = sumRatio / c.points;
        c.meanDifference = sumDiff / c.points;
        if (sumAnchoredRef != 0.0) c.anchoredRatio = sumAnchoredSim / sumAnchoredRef;
        const LineFit fs = fitLine(tSim, level);
        const LineFit fr = fitLine(tRef, level);
        if (fs.ok) c.slopeSim = fs.slope;
        if (fr.ok) c.slopeRef = fr.slope;
    }
    return c;
}

std::string rangeText(double lo, double hi) {
    return fmt(lo, 2) + ".." + fmt(hi, 2);
}

void scoreColumn(const RunSpec& r, const ColumnResult& res, const Options& opt) {
    const DamReference& ref = (res.n2 > 1.5) ? kDamN2 : kDamN1;
    const std::string caseName = ref.caseName;
    const TableComparison f = compareWithTable(*ref.front, res.T, res.Z, true, ref.frontZMin, ref.frontZMax,
                                               ref.speedZMin, ref.frontZMax);
    const TableComparison c = compareWithTable(*ref.height, res.tau, res.H, false, ref.heightMin, ref.heightMax,
                                               ref.heightMin, ref.rateHeightMax);
    // Cross-check definitions of front and height against the same tables.
    const TableComparison fb = compareWithTable(*ref.front, res.T, res.Zbulk, true, ref.frontZMin, ref.frontZMax,
                                                ref.speedZMin, ref.frontZMax);
    const TableComparison cb = compareWithTable(*ref.height, res.tau, res.Hbulk, false, ref.heightMin, ref.heightMax,
                                                ref.heightMin, ref.rateHeightMax);
    // The smaller scale of the same shape (not scored).
    const TableComparison fs = compareWithTable(*ref.frontSmall, res.T, res.Z, true, ref.frontZMin, ref.frontZMax,
                                                ref.speedZMin, ref.frontZMax);
    const std::string missF = (f.reached < f.points) ? "front did not reach every tabulated Z" : "";
    const std::string missC = (c.reached < c.points) ? "column did not fall to every tabulated H" : "";
    const std::string zTimes = rangeText(ref.frontZMin, ref.frontZMax);
    const std::string zSpeed = rangeText(ref.speedZMin, ref.frontZMax);
    const std::string hTimes = rangeText(ref.heightMax, ref.heightMin);
    const std::string hRate = rangeText(ref.rateHeightMax, ref.heightMin);
    addRow(r, res.health, caseName, "dam_front_time_ratio", "front: T_sim/T_ref at Z " + zTimes,
           f.meanRatio, 1.0, kTol.damFrontTimePct, false, missF);
    addRow(r, res.health, caseName, "dam_front_time_since_anchor",
           "front: time from Z " + fmt(ref.frontZMin, 2) + " to the later Z, sim/ref",
           f.anchoredRatio, 1.0, kTol.damFrontAnchoredPct, false, missF);
    addRow(r, res.health, caseName, "dam_front_speed", "front: speed dZ/dT, Z " + zSpeed,
           f.slopeSim, f.slopeRef, kTol.damFrontSpeedPct, false, missF);
    addRow(r, res.health, caseName, "dam_column_time_ratio", "column: tau_sim/tau_ref at H " + hTimes,
           c.meanRatio, 1.0, kTol.damColumnTimePct, false, missC);
    addRow(r, res.health, caseName, "dam_column_fall_rate", "column: fall rate -dH/dtau, H " + hRate,
           -c.slopeSim, -c.slopeRef, kTol.damColumnRatePct, false, missC);
    std::cout << "    " << caseName << " " << r.grid() << " " << r.phase() << " " << r.backend()
              << ": a_cells=" << res.geom.aCells << " n2=" << fmt(res.n2, 3)
              << " front vs " << ref.frontName << ": T_sim-T_ref mean=" << fmt(f.meanDifference, 3)
              << " ratio=" << fmt(f.meanRatio, 4) << " since_anchor=" << fmt(f.anchoredRatio, 4)
              << " speed=" << fmt(f.slopeSim, 4) << " (ref " << fmt(f.slopeRef, 4) << ")"
              << " | front vs " << ref.frontSmallName << " (smaller scale, not scored): ratio=" << fmt(fs.meanRatio, 4)
              << " speed " << fmt(fs.slopeSim, 4) << " vs " << fmt(fs.slopeRef, 4)
              << " (" << fmt(100.0 * (fs.slopeSim / fs.slopeRef - 1.0), 1) << " %)"
              << " | column: tau_sim-tau_ref mean=" << fmt(c.meanDifference, 3) << " ratio=" << fmt(c.meanRatio, 4)
              << " fall_rate=" << fmt(-c.slopeSim, 4) << " (ref " << fmt(-c.slopeRef, 4) << ")"
              << " | cross-check definitions: front ratio=" << fmt(fb.meanRatio, 4) << " speed=" << fmt(fb.slopeSim, 4)
              << " column ratio=" << fmt(cb.meanRatio, 4) << " fall_rate=" << fmt(-cb.slopeSim, 4) << std::endl;
    if (opt.verbose) {
        const std::vector<RefPoint>& front = *ref.front;
        const std::vector<RefPoint>& height = *ref.height;
        std::cout << "      Z      T_ref  T_sim   | H      tau_ref tau_sim\n";
        const std::size_t rowsN = std::max(front.size(), height.size());
        for (std::size_t i = 0; i < rowsN; ++i) {
            std::cout << "      ";
            if (i < front.size()) {
                std::cout << fmt(front[i].x, 2) << "   " << fmt(front[i].y, 2) << "   "
                          << fmt(firstCrossing(res.T, res.Z, front[i].x, true), 3);
            } else {
                std::cout << "                     ";
            }
            if (i < height.size()) {
                std::cout << "   | " << fmt(height[i].x, 2) << "   " << fmt(height[i].y, 2) << "    "
                          << fmt(firstCrossing(res.tau, res.H, height[i].x, false), 3);
            }
            std::cout << "\n";
        }
    }
}

// --- sloshing rows ---------------------------------------------------------

struct SloshKey {
    int nx, ny, nz, tiltPerMille;
    bool twoPhase, gpu;
    bool operator<(const SloshKey& o) const {
        return std::tie(nx, ny, nz, tiltPerMille, twoPhase, gpu) <
               std::tie(o.nx, o.ny, o.nz, o.tiltPerMille, o.twoPhase, o.gpu);
    }
};
SloshKey sloshKey(const RunSpec& r) {
    return SloshKey{r.nx, r.ny, r.nz, (int)std::lround(1000.0 * (double)r.tilt), r.twoPhase, r.gpu};
}
// Numerical decay rate (1/s) of the run with the default viscosity, by grid,
// tilt, mode and backend: subtracted from the viscous run of the same kind.
// meanInverseSquare records how large the wave was while it was measured.
struct NumericalLoss {
    double rate = kNaN, meanInverseSquare = kNaN;
};
std::map<SloshKey, NumericalLoss> g_numericalRate;

std::string tiltText(const RunSpec& r) {
    return "tilt " + fmt((double)r.tilt, 2);
}

void describeSlosh(const RunSpec& r, const SloshResult& s) {
    std::cout << "    slosh " << r.grid() << " " << r.phase() << " " << r.backend() << " " << tiltText(r)
              << " nu=" << s.viscosity << ": L=" << fmt(s.length, 5) << " h=" << fmt(s.depth, 5)
              << " kh=" << fmt(s.k * s.depth, 4) << " a1_start=" << fmt(s.amplitude, 5)
              << " (" << fmt(s.amplitude / (s.length / (double)(r.nx - 4)), 2) << " cells)"
              << " T_linear=" << fmt(s.periodLinear, 5) << " T=" << fmt(s.period, 5) << "+-" << fmt(s.periodError, 5)
              << " (" << s.crossings << " zero crossings)"
              << " beta=" << fmt(s.beta, 5) << "+-" << fmt(s.betaError, 5) << " 1/s (" << s.halfCycles
              << " half cycles; from kinetic-energy maxima " << fmt(s.betaKinetic, 5) << ")";
}

void scoreSlosh(const RunSpec& r, const SloshResult& s) {
    const bool viscous = r.viscosity >= 0.0;
    const double bulk = 4.0 * s.viscosity * s.k * s.k;
    describeSlosh(r, s);
    if (!viscous) {
        const double lossPct = 100.0 * (1.0 - std::exp(-s.beta * s.periodLinear));
        const double equivalentNu = s.beta / (4.0 * s.k * s.k);
        // Energy of the first mode at the start, rho g a^2 L W / 4, and the power the decay takes from it.
        const double waveEnergy = 0.25 * s.liquidDensity * s.gravity * s.amplitude * s.amplitude * s.length * s.width;
        // The energy lost per period as the height of a ripple of the same
        // potential energy, in cells: rho g A ripple^2 / 2 = beta E T.
        const double cellSize = s.length / (double)(r.nx - 4);
        const double ripple = std::sqrt(2.0 * s.beta * waveEnergy * s.periodLinear /
                                        (s.liquidDensity * s.gravity * s.length * s.width)) / cellSize;
        std::cout << " loss_per_period=" << fmt(lossPct, 3) << "% equivalent_viscosity=" << equivalentNu
                  << " m2/s wave_energy_J=" << fmt(waveEnergy, 4) << " loss_power_W=" << fmt(s.beta * waveEnergy, 5)
                  << " loss_per_period_as_ripple_cells=" << fmt(ripple, 3) << std::endl;
        const std::string suffix = "_tilt" + fmt(1000.0 * (double)r.tilt, 0);
        addRow(r, s.health, "slosh", "slosh_period_ratio" + suffix, "period T/T_linear, " + tiltText(r),
               s.period / s.periodLinear, 1.0, kTol.sloshPeriodPct);
        addRow(r, s.health, "slosh", "slosh_numerical_loss_pct" + suffix,
               "numerical energy loss per period (%), " + tiltText(r), lossPct, 0.0, kTol.sloshNumericalLossAbs, true);
        if (s.health.problem.empty() && std::isfinite(s.beta)) {
            g_numericalRate[sloshKey(r)] = NumericalLoss{s.beta, s.meanInverseSquare};
        }
        return;
    }
    const auto it = g_numericalRate.find(sloshKey(r));
    const double numerical = (it != g_numericalRate.end()) ? it->second.rate : kNaN;
    // The numerical loss is a constant power (see the comment at the top), so
    // its rate grows as the viscous wave shrinks: the rate to subtract is
    // larger than the inviscid run's by the ratio of the two runs' mean
    // 1 / q^2.
    const double numericalAsPower =
        (it != g_numericalRate.end()) ? numerical * s.meanInverseSquare / it->second.meanInverseSquare : kNaN;
    const NoSlipTheory walls = noSlipTheory(s);
    std::cout << " | no-slip theory: beta=" << fmt(walls.decayRate, 5) << " 1/s, T=" << fmt(walls.period, 5)
              << " s; numerical rate of the inviscid run " << fmt(numerical, 5) << " 1/s, as the same power on this run's wave "
              << fmt(numericalAsPower, 5) << " 1/s; net/no-slip=" << fmt((s.beta - numericalAsPower) / walls.decayRate, 3)
              << " (" << fmt((s.beta - numerical) / walls.decayRate, 3)
              << " with the inviscid run's rate as it is), T/T_no-slip=" << fmt(s.period / walls.period, 4)
              << " | for comparison, a tank with free-slip walls: bulk 4 nu k^2=" << fmt(bulk, 5)
              << " 1/s, measured/bulk raw=" << fmt(s.beta / bulk, 2) << " net=" << fmt((s.beta - numerical) / bulk, 2)
              << std::endl;
    const std::string missing = std::isfinite(numerical) ? "" : "no inviscid run of the same kind to subtract";
    addRow(r, s.health, "slosh", "slosh_viscous_decay_ratio_noslip",
           "viscous decay rate / no-slip wall theory, numerical part removed",
           (s.beta - numericalAsPower) / walls.decayRate, 1.0, kTol.sloshViscousPct, false, missing);
    addRow(r, s.health, "slosh", "slosh_viscous_period_ratio", "viscous period / no-slip wall theory",
           s.period / walls.period, 1.0, kTol.sloshViscousPeriodPct);
}

// --- bubble rows -----------------------------------------------------------

void scoreBubble(const RunSpec& r, const BubbleResult& b, double gravity) {
    const double de = b.equivalentDiameter;
    const double scale = std::sqrt(gravity * de);
    std::cout << "    bubble " << r.grid() << " " << r.backend() << ": cells_per_radius=" << fmt(b.cellsPerRadius, 2)
              << " d_e=" << fmt(de, 5) << " m, reference U=" << fmt(kDaviesTaylorFroude * scale, 4) << " m/s"
              << "; level-set volume at the start / seeded=" << fmt(b.startVolume / b.seededVolume, 3)
              << "; no longer whole after a rise of " << fmt(b.riseNotWhole, 2) << " d_e, gone after "
              << fmt(b.riseGone, 2) << " d_e (n/a = never)"
              << "; rise 0.5..2 d_e: t=" << fmt(b.earlyT0, 3) << ".." << fmt(b.earlyT1, 3) << " s, U="
              << fmt(b.froudeEarly * scale, 4) << " m/s, Fr=" << fmt(b.froudeEarly, 4)
              << ", volume kept=" << fmt(b.volumeKept, 3) << " (all submerged air " << fmt(b.airKept, 3) << ")";
    if (b.steady) {
        std::cout << "; steady window t=" << fmt(b.t0, 3) << ".." << fmt(b.t1, 3) << " s, rise "
                  << fmt((b.y0 - (double)b.geom.cy) / de, 2) << ".." << fmt((b.y1 - (double)b.geom.cy) / de, 2)
                  << " d_e: U=" << fmt(b.speed, 4) << "+-" << fmt(b.speedError, 4) << " m/s"
                  << " (first half " << fmt(b.speedFirstHalf, 4) << ", second half " << fmt(b.speedSecondHalf, 4)
                  << ", highest point " << fmt(b.speedTop, 4) << ") Fr=" << fmt(b.froude, 4)
                  << " main_volume/seeded=" << fmt(b.volumeRatio, 3);
    } else {
        std::cout << "; " << b.steadyNote;
    }
    std::cout << std::endl;
    const std::string radius = ", R = " + fmt(b.cellsPerRadius, 0) + " cells";
    std::string goneNote;
    if (std::isfinite(b.riseGone) && !(b.riseGone >= kBubbleEarlyTo)) goneNote = "bubble gone after a rise of " + fmt(b.riseGone, 1) + " d_e";
    addRow(r, b.health, "bubble", "bubble_volume_kept", "volume kept after a rise of 2 d_e" + radius,
           b.volumeKept, 1.0, kTol.bubbleVolumePct, false, goneNote);
    // The speed of what is left of a bubble is not the speed of the bubble.
    std::string earlyNote = goneNote;
    const bool notWhole = std::isfinite(b.froudeEarly) && !(b.volumeKept >= kBubbleWholeFraction);
    if (notWhole) earlyNote = "bubble not whole: " + fmt(100.0 * b.volumeKept, 0) + " % of its volume left";
    addRow(r, b.health, "bubble", "bubble_froude_early", "rise speed over the first 2 d_e, U/sqrt(g d_e)" + radius,
           b.froudeEarly, kDaviesTaylorFroude, kTol.bubbleFroudePct, false, earlyNote, notWhole);
    addRow(r, b.health, "bubble", "bubble_froude_steady", "steady rise speed U/sqrt(g d_e)" + radius,
           b.froude, kDaviesTaylorFroude, kTol.bubbleFroudePct, false, b.steady ? "" : b.steadyNote);
}

// --- run lists -------------------------------------------------------------

// plan step 50 (2026-12-01, off by default): --slosh-tilt A[,B...] runs the slosh at these tilts only (no viscous run),
// --slosh-n N one grid of N cells along x and y, --slosh-nz N its width in cells (default n / 8 + 4), --column-a N the dam
// break at a = N cells only (default 8, 16, 32).
std::vector<float> g_sloshTilts;
int g_sloshN = 0, g_sloshNz = 0, g_columnA = 0;

RunSpec columnSpec(int aCells, float ratio, bool twoPhase, bool gpu, bool wide) {
    RunSpec r;
    r.scene = "column";
    r.columnRatio = ratio;
    r.nx = 6 * aCells + 4;                 // tank 6 a long
    r.ny = (5 * aCells) / 2 + 4;           // 2.5 a high
    r.nz = (wide ? 2 * aCells : aCells / 2) + 4;   // a / 2 wide (thin) or 2 a (3D)
    r.tag = wide ? "3D" : "thin";
    r.twoPhase = twoPhase;
    r.gpu = gpu;
    return r;
}

RunSpec sloshSpec(int n, float tilt, bool viscous, bool twoPhase, bool gpu, bool cube) {
    RunSpec r;
    r.scene = "slosh";
    r.nx = n;
    r.ny = n;
    r.nz = cube ? n : n / 8 + 4;           // 1/8 of the box wide (thin) or the cube
    if (!cube && g_sloshNz > 0) r.nz = g_sloshNz;   // --slosh-nz (plan step 50)
    r.tag = cube ? "3D" : "thin";
    r.tilt = tilt;
    r.viscosity = viscous ? 1.0e-3 : -1.0;
    r.twoPhase = twoPhase;
    r.gpu = gpu;
    return r;
}

// --bubble-stretch: shape of the released bubble (1 = sphere).
float g_bubbleStretch = 1.0f;

RunSpec bubbleSpec(int radiusCells, bool gpu) {
    RunSpec r;
    r.scene = "bubbletank";
    r.bubbleStretch = g_bubbleStretch;
    r.nx = 16 * radiusCells + 4;
    r.ny = 22 * radiusCells + 4;
    r.nz = 16 * radiusCells + 4;
    r.twoPhase = true;
    r.gpu = gpu;
    return r;
}

std::vector<RunSpec> buildRuns(const Options& opt) {
    std::vector<RunSpec> runs;
    const bool all = (opt.benchmark == "all");
    const bool wantGpu = (opt.backend != "cpu");
    const bool wantCpu = (opt.backend != "gpu");
    const bool cpuOnly = (opt.backend == "cpu");
    const bool phases[2] = {false, true};

    if (all || opt.benchmark == "dam") {
        if (opt.quick) {
            for (float ratio : {2.0f, 1.0f}) {
                for (bool tp : phases) runs.push_back(columnSpec(16, ratio, tp, !cpuOnly, false));
            }
        } else {
            for (float ratio : {2.0f, 1.0f}) {
                const std::vector<int> aList = g_columnA > 0 ? std::vector<int>{g_columnA} : std::vector<int>{8, 16, 32};   // --column-a (step 50)
                for (int a : aList) {
                    for (bool tp : phases) {
                        if (wantGpu) runs.push_back(columnSpec(a, ratio, tp, true, false));
                        if (wantCpu && (cpuOnly ? true : (a == 8 && ratio > 1.5f))) runs.push_back(columnSpec(a, ratio, tp, false, false));
                    }
                }
            }
            for (bool tp : phases) runs.push_back(columnSpec(16, 2.0f, tp, !cpuOnly, true));
        }
    }
    if (all || opt.benchmark == "slosh") {
        // Three runs per kind: small wave (tilt 0.02) and the scene's default
        // (0.05) with the default viscosity, then the viscous run at 0.05,
        // which needs the numerical rate of the inviscid 0.05 run before it.
        auto addKind = [&](int n, bool tp, bool gpu, bool cube, bool smallWave) {
            if (!g_sloshTilts.empty()) {   // --slosh-tilt (plan step 50): these tilts only, no viscous run
                for (float tl : g_sloshTilts) runs.push_back(sloshSpec(n, tl, false, tp, gpu, cube));
                return;
            }
            if (smallWave) runs.push_back(sloshSpec(n, 0.02f, false, tp, gpu, cube));
            runs.push_back(sloshSpec(n, 0.05f, false, tp, gpu, cube));
            runs.push_back(sloshSpec(n, 0.05f, true, tp, gpu, cube));
        };
        if (opt.quick) {
            for (bool tp : phases) addKind(64, tp, !cpuOnly, false, true);
        } else {
            const std::vector<int> nList = g_sloshN > 0 ? std::vector<int>{g_sloshN} : std::vector<int>{32, 64, 128};   // --slosh-n (step 50)
            for (int n : nList) {
                for (bool tp : phases) {
                    if (wantGpu) addKind(n, tp, true, false, true);
                    if (wantCpu && (cpuOnly || n == 32)) addKind(n, tp, false, false, true);
                }
            }
            for (bool tp : phases) addKind(64, tp, !cpuOnly, true, false);
        }
    }
    if (all || opt.benchmark == "bubble") {
        if (opt.quick) {
            runs.push_back(bubbleSpec(5, !cpuOnly));
        } else {
            for (int radius : {3, 5, 8}) {
                if (wantGpu) runs.push_back(bubbleSpec(radius, true));
                if (wantCpu && (cpuOnly ? radius <= 5 : radius == 3)) runs.push_back(bubbleSpec(radius, false));
            }
        }
    }
    if (!opt.only.empty()) {
        std::vector<RunSpec> kept;
        for (const RunSpec& r : runs) {
            if (r.label().find(opt.only) != std::string::npos) kept.push_back(r);
        }
        runs.swap(kept);
    }
    return runs;
}

// ===========================================================================
// Self-test (--self-test): every probe and analysis on an input whose answer
// is known, so that a failing row can be blamed on the solver and not on the
// measurement.  No solver step is taken.
// ===========================================================================

struct SelfTest {
    int checks = 0, failed = 0;
    void check(const std::string& what, double got, double want, double tolerance) {
        ++checks;
        const bool ok = std::isfinite(got) && std::fabs(got - want) <= tolerance;
        if (!ok) ++failed;
        std::cout << "  " << (ok ? "ok  " : "FAIL") << " " << what << ": " << fmt(got, 5) << " (expected "
                  << fmt(want, 5) << " +- " << fmt(tolerance, 5) << ")\n";
    }
};

// Particles on the seeding lattice wherever inside(x, y, z) holds, with the
// velocity velocity(x, y, z, u, v, w) writes.
template <typename Inside, typename Velocity>
void fillParticles(MACWater3D& sim, Inside inside, Velocity velocity) {
    const int ppc = std::max(1, sim.params.particlesPerCell);
    const int n1 = (int)std::ceil(std::cbrt((float)ppc));
    sim.particles.clear();
    for (int k = 0; k < sim.nz; ++k) {
        for (int j = 0; j < sim.ny; ++j) {
            for (int i = 0; i < sim.nx; ++i) {
                const std::size_t id = (std::size_t)(i + sim.nx * (j + sim.ny * k));
                if (id < sim.solid.size() && sim.solid[id]) continue;
                for (int c = 0; c < n1; ++c) {
                    for (int b = 0; b < n1; ++b) {
                        for (int a = 0; a < n1; ++a) {
                            MACWater3D::Particle p;
                            p.x = (i + (a + 0.5f) / n1) * sim.dx;
                            p.y = (j + (b + 0.5f) / n1) * sim.dx;
                            p.z = (k + (c + 0.5f) / n1) * sim.dx;
                            if (!inside(p.x, p.y, p.z)) continue;
                            velocity(p.x, p.y, p.z, p.u, p.v, p.w);
                            sim.particles.push_back(p);
                        }
                    }
                }
            }
        }
    }
}

void selfTestColumn(SelfTest& t, const Options& opt) {
    std::cout << "dam break: probes on a block whose front moves at dZ/dT = 1.3 and whose top falls at -dH/dtau = 0.3,\n"
              << "  with stray particles ahead of the front and above the top\n";
    const RunSpec r = columnSpec(16, 2.0f, false, false, false);
    Session s = openSession(r, opt);
    MACWater3D& sim = *s.sim;
    const water3d_scenes::ColumnGeometry g = water3d_scenes::columnGeometry(sim, 2.0f);
    const double n = std::sqrt(2.0);
    const int bt = std::max(1, sim.params.borderThickness);
    std::vector<std::vector<float>> front, top;
    std::vector<float> floorAll;
    std::vector<double> T, tau, Z, H;
    double worstZ = 0.0, worstH = 0.0;
    for (int step = 0; step <= 52; ++step) {
        const double tNow = 0.05 * step;
        const double tauNow = tNow / n;
        const double zTrue = 1.0 + 1.3 * tNow;
        const double hTrue = 1.0 - 0.3 * tauNow;
        const float xEnd = g.wallX + (float)zTrue * g.a;
        const float yEnd = g.floorY + (float)hTrue * g.height;
        fillParticles(sim, [&](float x, float y, float) { return x < xEnd && y < yEnd; },
                      [](float, float, float, float& u, float& v, float& w) { u = v = w = 0.0f; });
        // Strays: five particles on the floor ahead of the front in one cell
        // column across the width, two high above the top in two columns.
        for (int m = 0; m < 5; ++m) {
            MACWater3D::Particle p;
            p.x = xEnd + (0.3f + 0.05f * m) * g.a;
            p.y = g.floorY + 0.6f * sim.dx;
            p.z = ((float)bt + 0.5f) * sim.dx;
            sim.particles.push_back(p);
        }
        for (int m = 0; m < 4; ++m) {
            MACWater3D::Particle p;
            p.x = g.wallX + 0.6f * sim.dx;
            p.y = yEnd + (0.2f + 0.02f * m) * g.height;
            p.z = ((float)bt + 0.5f + (float)(m / 2)) * sim.dx;
            sim.particles.push_back(p);
        }
        const ColumnProbe p = probeColumn(sim, g, front, top, floorAll);
        worstZ = std::max(worstZ, std::fabs(p.Z - zTrue));
        worstH = std::max(worstH, std::fabs(p.H - hTrue));
        T.push_back(tNow);
        tau.push_back(tauNow);
        Z.push_back(p.Z);
        H.push_back(p.H);
    }
    t.check("front position Z, largest error over 53 positions", worstZ, 0.0, 0.5 / (double)g.aCells);
    t.check("column height H, largest error over 53 positions", worstH, 0.0, 0.5 / (double)g.heightCells);
    t.check("front speed dZ/dT from the probe", fitLine(T, Z).slope, 1.3, 0.013);
    t.check("fall rate -dH/dtau from the probe", -fitLine(tau, H).slope, 0.3, 0.006);
    s.sim.reset();

    // A front and a column that follow tables 2 and 6 exactly, 0.25 late.
    auto follow = [](const std::vector<RefPoint>& table, double start, double shift, std::vector<double>& time,
                     std::vector<double>& level) {
        double t0 = 0.0, l0 = start;
        for (const RefPoint& point : table) {
            for (int m = 1; m <= 20; ++m) {
                const double f = (double)m / 20.0;
                time.push_back(t0 + f * (point.y - t0) + shift);
                level.push_back(l0 + f * (point.x - l0));
            }
            t0 = point.y;
            l0 = point.x;
        }
    };
    std::vector<double> time, level;
    follow(kMartinMoyceFrontN2, 1.0, 0.25, time, level);
    const TableComparison f = compareWithTable(kMartinMoyceFrontN2, time, level, true, kDamN2.frontZMin,
                                               kDamN2.frontZMax, kDamN2.speedZMin, kDamN2.frontZMax);
    t.check("table 2 followed 0.25 late: mean T_sim - T_ref", f.meanDifference, 0.25, 1.0e-6);
    t.check("table 2 followed 0.25 late: front speed against the table's own", f.slopeSim, f.slopeRef, 1.0e-6);
    t.check("table 2 followed 0.25 late: time since Z = 1.44 over the table's", f.anchoredRatio, 1.0, 1.0e-6);
    time.clear();
    level.clear();
    follow(kMartinMoyceHeightN2, 1.0, 0.25, time, level);
    const TableComparison c = compareWithTable(kMartinMoyceHeightN2, time, level, false, kDamN2.heightMin,
                                               kDamN2.heightMax, kDamN2.heightMin, kDamN2.rateHeightMax);
    t.check("table 6 followed 0.25 late: mean tau_sim - tau_ref", c.meanDifference, 0.25, 1.0e-6);
    t.check("table 6 followed 0.25 late: fall rate against the table's own", c.slopeSim, c.slopeRef, 1.0e-6);
}

void selfTestSlosh(SelfTest& t, const Options& opt) {
    std::cout << "sloshing: analysis of q(t) = exp(-gamma t) sin(2 pi t / 1.2) sampled every 0.02 s\n";
    for (double gamma : {0.0, 0.02, 0.5}) {
        SloshResult s;
        s.periodLinear = 1.2;
        const double w = 2.0 * kPi / 1.2;
        for (int i = 1; i <= 312; ++i) {
            const double time = 0.02 * i;
            const double q = std::exp(-gamma * time) * std::sin(w * time);
            s.t.push_back(time);
            s.q.push_back(q);
            s.a1.push_back(0.0);
            s.ke.push_back(q * q);
        }
        analyseSlosh(s);
        t.check("period, gamma = " + fmt(gamma, 2), s.period, 1.2, 0.0006);
        t.check("energy decay rate beta = 2 gamma, gamma = " + fmt(gamma, 2), s.beta, 2.0 * gamma,
                std::max(0.001, 0.02 * 2.0 * gamma));
    }
    // The no-slip theory and the analysis together, on the side walls of the
    // thin tank (0.125 m apart, nu = 1e-3 m^2/s, period 1.21 s).
    std::cout << "sloshing: the first mode between two no-slip walls 0.125 m apart, nu = 1e-3 m2/s, released from rest\n"
              << "  (one-dimensional across the gap, 128 cells, wall on the cell face, Crank-Nicolson, dt = 0.5 ms)\n";
    const double channelPeriod = 1.21, channelNu = 1.0e-3, channelWidth = 0.125;
    const NoSlipTheory sideWalls = noSlipTheory(2.0 * kPi / channelPeriod, channelNu, channelWidth, 0.0, 0.0);
    {
        const SloshResult fine = wallLayerWave(channelPeriod, channelNu, channelWidth, 128, true, 0.0005, 0.5, 40);
        t.check("period over noSlipTheory()", fine.period / sideWalls.period, 1.0, 0.005);
        t.check("energy decay rate over noSlipTheory()", fine.beta / sideWalls.decayRate, 1.0, 0.02);
    }
    std::cout << "  for information, the same wave with the solver's time step (backward Euler, dt = 0.01 s) and\n"
              << "  (a) the viscosity solve's old wall, zero one cell from the first sample (Params::viscosityWallOnFace\n"
              << "  off), (b) the wall on the cell face (on, the default):\n";
    for (int cells : {4, 8, 16}) {
        const SloshResult asSolver = wallLayerWave(channelPeriod, channelNu, channelWidth, cells, false, 0.01, 1.0, 2);
        const SloshResult onFace = wallLayerWave(channelPeriod, channelNu, channelWidth, cells, true, 0.01, 1.0, 2);
        std::cout << "    " << cells << " cells across (" << (cells == 4 ? "32" : cells == 8 ? "64" : "128")
                  << " grid): (a) decay " << fmt(asSolver.beta / sideWalls.decayRate, 2) << ", period "
                  << fmt(asSolver.period / sideWalls.period, 3) << " of the theory; (b) decay "
                  << fmt(onFace.beta / sideWalls.decayRate, 2) << ", period " << fmt(onFace.period / sideWalls.period, 3)
                  << "\n";
    }
    std::cout << "sloshing: projections of particles seeded as the linear first mode (amplitude 0.02 m)\n";
    const RunSpec r = sloshSpec(64, 0.02f, false, false, false, false);
    Session s = openSession(r, opt);
    MACWater3D& sim = *s.sim;
    const int bt = std::max(1, sim.params.borderThickness);
    const double dx = (double)sim.dx;
    const double wallX = (double)bt * dx, floorY = (double)bt * dx;
    const double length = (double)(sim.nx - 2 * bt) * dx, width = (double)(sim.nz - 2 * bt) * dx;
    const double k = kPi / length;
    const double depth = 0.37, amplitude = 0.02;
    const double gravity = std::fabs((double)sim.params.gravity);
    const double w = std::sqrt(gravity * k * std::tanh(k * depth));
    fillParticles(sim,
                  [&](float x, float y, float) {
                      return (double)y < floorY + depth + amplitude * std::cos(k * ((double)x - wallX));
                  },
                  [&](float x, float y, float, float& u, float& v, float& wz) {
                      const double kx = k * ((double)x - wallX), ky = k * ((double)y - floorY);
                      u = (float)(-amplitude * w * std::cosh(ky) / std::sinh(k * depth) * std::sin(kx));
                      v = (float)(amplitude * w * std::sinh(ky) / std::sinh(k * depth) * std::cos(kx));
                      wz = 0.0f;
                  });
    const double particleVolume = dx * dx * dx / (double)std::max(1, sim.params.particlesPerCell);
    const double depthSeeded = (double)sim.particles.size() * particleVolume / (length * width);
    double q = 0.0, a1 = 0.0;
    sloshProjection(sim, k, wallX, length, width, q, a1);
    t.check("surface amplitude a1 (m)", a1, amplitude, 0.03 * amplitude);
    t.check("mode velocity |q| against a w / (2 k h) (m/s)", std::fabs(q), amplitude * w / (2.0 * k * depthSeeded),
            0.02 * amplitude * w / (2.0 * k * depthSeeded));
}

void selfTestBubble(SelfTest& t, const Options& opt) {
    std::cout << "bubble: probe and analysis on a rigid sphere of air (radius 4 cells) moving up at 0.5 m/s\n";
    RunSpec r = bubbleSpec(4, false);
    r.twoPhase = false;   // only the level set is needed, written by hand below
    Session s = openSession(r, opt);
    MACWater3D& sim = *s.sim;
    BubbleResult b;
    b.geom = water3d_scenes::bubbleTankGeometry(sim);
    const water3d_scenes::BubbleGeometry& g = b.geom;
    const double radius = (double)g.radius, speed = 0.5;
    const double gravity = std::fabs((double)sim.params.gravity);
    b.seededVolume = 4.0 / 3.0 * kPi * radius * radius * radius;
    b.equivalentDiameter = 2.0 * radius;
    b.cellsPerRadius = radius / (double)sim.dx;
    sim.phiProj.assign((std::size_t)sim.nx * sim.ny * sim.nz, 0.0f);
    std::vector<int> label, stack;
    double worstTop = 0.0, worstVolume = 0.0;
    for (int step = 0; step < 400; ++step) {
        const double time = 0.01 * step;
        const double cy = (double)g.cy + speed * time;
        if (cy + radius > (double)g.poolTop - 0.5 * b.equivalentDiameter) break;
        for (int k = 0; k < sim.nz; ++k) {
            for (int j = 0; j < sim.ny; ++j) {
                for (int i = 0; i < sim.nx; ++i) {
                    const double x = (i + 0.5) * sim.dx - (double)g.cx, y = (j + 0.5) * sim.dx, z = (k + 0.5) * sim.dx - (double)g.cz;
                    const double inBubble = radius - std::sqrt(x * x + (y - cy) * (y - cy) + z * z);
                    sim.phiProj[(std::size_t)(i + sim.nx * (j + sim.ny * k))] = (float)std::max(inBubble, y - (double)g.poolTop);
                }
            }
        }
        BubbleSample sample = probeBubble(sim, 0.02 * b.seededVolume / std::pow((double)sim.dx, 3.0), label, stack);
        sample.t = time;
        b.samples.push_back(sample);
        worstTop = std::max(worstTop, std::fabs(sample.top - (cy + radius)) / (double)sim.dx);
        worstVolume = std::max(worstVolume, std::fabs(sample.volumeMain / b.seededVolume - 1.0));
    }
    analyseBubble(b, gravity);
    const double froude = speed / std::sqrt(gravity * b.equivalentDiameter);
    t.check("volume of the main bubble over the sphere's, largest error", worstVolume, 0.0, 0.03);
    t.check("highest point, largest error in cells", worstTop, 0.0, 0.25);
    t.check("volume kept after a rise of 2 d_e", b.volumeKept, 1.0, 0.02);
    t.check("early speed U/sqrt(g d_e)", b.froudeEarly, froude, 0.01 * froude);
    t.check("a steady window is found (1 = yes)", b.steady ? 1.0 : 0.0, 1.0, 0.0);
    t.check("steady speed U/sqrt(g d_e)", b.froude, froude, 0.005 * froude);
}

// The CPU pressure solver and a warm start that no longer fits (2026-12-04, bug scan P2-N1).  A pool with an open top:
// first a right-hand side with a known answer is solved (the warm start then holds that pressure); then the right-hand
// side is zero, whose answer is zero pressure.  Before the fix both solvers returned the stale warm start unchecked
// (largest value about 1 instead of 0): in a run that is last step's density correction, or last step's pressure, applied
// again.  A warm start that IS the answer must be kept (third check).
void selfTestPressureWarmStart(SelfTest& t) {
    const int nx = 12, ny = 10, nz = 6;
    const float dx = 0.01f, dt = 0.01f, tol = 1.0e-4f;
    const std::size_t n = (std::size_t)nx * ny * nz;
    std::vector<uint8_t> solid(n, 0), fluid(n, 0);
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                const std::size_t c = (std::size_t)i + (std::size_t)nx * ((std::size_t)j + (std::size_t)ny * k);
                const bool wall = i == 0 || k == 0 || j == 0 || i == nx - 1 || k == nz - 1;
                solid[c] = wall ? 1 : 0;
                fluid[c] = (!wall && j < ny - 3) ? 1 : 0;   // water under three rows of air
            }
    for (int mg = 0; mg < 2; ++mg) {
        PressureSolver3D solver;
        solver.configure(nx, ny, nz, dx, true, solid, fluid, false);
        std::vector<float> rhs(n, 0.0f), p(n, 0.0f);
        for (std::size_t c = 0; c < n; ++c) if (fluid[c]) rhs[c] = 50.0f * std::sin(0.7f * (float)(c % 97));
        auto solve = [&]() { if (mg) solver.solveMG(p, rhs, 200, tol, dt); else (void)solver.solvePCG(p, rhs, 2000, tol, dt); };
        solve();
        float first = 0.0f;
        for (float v : p) first = std::max(first, std::fabs(v));
        const std::vector<float> answer = p;
        std::fill(rhs.begin(), rhs.end(), 0.0f);
        solve();   // the warm start is the pressure of the first solve; the answer is zero
        float stale = 0.0f;
        for (float v : p) stale = std::max(stale, std::fabs(v));
        const char* name = mg ? "multigrid CG" : "plain CG";
        t.check(std::string("pressure solver (") + name + "): the first solve gives a pressure, largest value over 0.001 (1 = yes)", first > 1.0e-3f ? 1.0 : 0.0, 1.0, 0.0);
        t.check(std::string("pressure solver (") + name + "): zero right-hand side after it, largest pressure over the first solve's", (double)(stale / std::max(1.0e-30f, first)), 0.0, 1.0e-6);
        // a warm start that solves the system is kept: the first right-hand side again, started from its own answer
        for (std::size_t c = 0; c < n; ++c) if (fluid[c]) rhs[c] = 50.0f * std::sin(0.7f * (float)(c % 97));
        p = answer;
        solve();
        float moved = 0.0f;
        for (std::size_t c = 0; c < n; ++c) moved = std::max(moved, std::fabs(p[c] - answer[c]));
        t.check(std::string("pressure solver (") + name + "): started from its own answer, change over the answer's size", (double)(moved / std::max(1.0e-30f, first)), 0.0, 1.0e-3);
    }
}

int runSelfTest(const Options& opt) {
    std::cout << "Water3DBenchmark self-test: probes and analyses on inputs with known answers (no solver step).\n";
    SelfTest t;
    selfTestColumn(t, opt);
    selfTestSlosh(t, opt);
    selfTestBubble(t, opt);
    selfTestPressureWarmStart(t);
    std::cout << "self_test checks=" << t.checks << " failed=" << t.failed << "\n";
    return t.failed == 0 ? 0 : 1;
}

// ===========================================================================
// Units tests (--units-test, plan row 3 "real units for every parameter",
// 2026-11-11).  Each test sets a scene up in SI units, runs the solver and
// compares a measured physical quantity with what physics says it must be,
// printing "UNITS id=... measured=... expected=... tolerance=... PASS|FAIL".
// --units-break NAME injects one deliberate unit error (the wrong unit
// factor in the input or in the read-out) to show that the test catches it:
//   freefall_gravity   gravity entered in box lengths per s^2 (g x box)
//   pressure_no_rho    the pressure field read as pascals without x rho
//   visc_scaled        the viscosity scaled with the box once more (as if
//                      it were a reference-box constant)
//   visc_sweeps        Params::viscosityConverge off (the fixed 20 sweeps)
//   source_cell_volume a particle counted as a whole cell of liquid
//   tank_box_fraction  the second tank laid out as the same fractions of a
//                      box sized by its cell count (the path before row 3)
//   scale_unscaled     Params::referenceBoxSize = 0 (constants not scaled)
//   dissipation_per_step  waterDissipation applied per step
//   flip_per_step      Params::flipBlendRefTime = 0 (blend per step)
// ===========================================================================

struct UnitRow {
    std::string id, what, unit, note;
    double measured = kNaN, expected = kNaN, tolerance = 0.0;
    bool relative = true;   // tolerance in per cent of the expected value; else in the unit
    std::string knownFail;  // non-empty: a known failure of the solver, explained here (not counted)
    bool info = false;      // reported, not scored (the emitter test's INFO rows)
    double error() const {
        if (!std::isfinite(measured) || !std::isfinite(expected)) return kNaN;
        if (!relative) return measured - expected;
        return expected != 0.0 ? 100.0 * (measured / expected - 1.0) : kNaN;
    }
    bool pass() const { const double e = error(); return std::isfinite(e) && std::fabs(e) <= tolerance; }
};
std::vector<UnitRow> g_unitRows;
std::string g_unitsBreak;

void addUnitRow(const std::string& id, const std::string& what, double measured, double expected,
                double tolerance, bool relative, const std::string& unit, const std::string& note = std::string(),
                const std::string& knownFail = std::string()) {
    UnitRow r;
    r.id = id; r.what = what; r.measured = measured; r.expected = expected;
    r.tolerance = tolerance; r.relative = relative; r.unit = unit; r.note = note;
    r.knownFail = r.pass() ? std::string() : knownFail;
    g_unitRows.push_back(r);
    std::cout << "UNITS id=" << id << " measured=" << std::setprecision(7) << measured << " expected=" << expected
              << " unit=" << unit << " error=" << fmt(r.error(), 4) << (relative ? "%" : (" " + unit))
              << " tolerance=" << tolerance << (relative ? "%" : (" " + unit)) << " "
              << (r.pass() ? "PASS" : (r.knownFail.empty() ? "FAIL" : "KNOWN_FAIL(" + r.knownFail + ")"))
              << "  # " << what << (note.empty() ? "" : "; " + note) << std::setprecision(6) << std::endl;
}

bool unitsBreak(const char* name) { return g_unitsBreak == name; }

// One info row: printed and listed, never counted as a failure.
void addInfoRow(const std::string& id, const std::string& what, double measured, double expected,
                const std::string& unit, const std::string& note = std::string()) {
    UnitRow r;
    r.id = id; r.what = what; r.measured = measured; r.expected = expected;
    r.tolerance = 0.0; r.relative = true; r.unit = unit; r.note = note; r.info = true;
    g_unitRows.push_back(r);
    std::cout << "UNITS id=" << id << " measured=" << std::setprecision(7) << measured << " expected=" << expected
              << " unit=" << unit << " error=" << fmt(r.error(), 4) << "% INFO  # " << what << (note.empty() ? "" : "; " + note)
              << std::setprecision(6) << std::endl;
}

// A solver for one units test: grid, cell size (m), backend, parameters.
std::unique_ptr<MACWater3D> unitsSim(int nx, int ny, int nz, float dx, bool gpu, float dt,
                                     const std::function<void(MACWater3D::Params&)>& tweak) {
    auto sim = std::make_unique<MACWater3D>(nx, ny, nz, dx, dt);
    sim->setBackendPreference(gpu ? MACWater3D::BackendPreference::CUDA : MACWater3D::BackendPreference::CPU);
    MACWater3D::Params p = sim->params;
    p.twoPhase = false;
    if (g_reseedInterval > 0) p.reseedInterval = g_reseedInterval;
    sim->solidTest.noLiquidExtend = g_noLiquidExtend;
    if (tweak) tweak(p);
    sim->setParams(p);
    return sim;
}

void unitsSeed(MACWater3D& sim, const std::vector<MACWater3D::Vec3>& pos, const std::vector<MACWater3D::Vec3>& vel) {
    ensureParticleCapacity(sim, pos.size());
    sim.addParticlesDirect(pos, vel);
    sim.syncHostAll();
}

// One step with the solver's rule (cap, cell crossing, gravity), or a fixed
// step when cfl <= 0 (then dt = the cap unless the gravity limit is lower).
float unitsStep(MACWater3D& sim, float dtCap, float cfl) {
    const MACWater3D::TimeStepLimits lim = sim.timeStepLimits(dtCap, cfl, sim.stats().maxSpeed, cfl > 0.0f ? 0.02f * dtCap : 0.0f);
    sim.setDt(lim.dt);
    sim.step();
    return lim.dt;
}

int liquidCount(MACWater3D& sim) {
    sim.syncHostParticles();
    return countLiquid(sim);
}

// Lattice particles (as the scenes seed them) wherever inside(x, y, z) holds
// for the cell centre, with velocity vel.
template <typename Inside>
void unitsLattice(const MACWater3D& sim, std::vector<MACWater3D::Vec3>& pos, std::vector<MACWater3D::Vec3>& vel,
                  Inside inside, MACWater3D::Vec3 velocity = MACWater3D::Vec3{}) {
    std::vector<MACWater3D::Vec3> v0;
    water3d_scenes::seedLattice(sim, pos, v0, inside);
    vel.assign(pos.size(), velocity);
}

// --- 1. free fall -----------------------------------------------------------
// A ball of liquid (radius 3 cells) released from rest falls through air with
// no pressure acting: its lowest particle must reach a level h below its
// start after sqrt(2 h / g).  The level is 1.5 cells above the floor, where
// the floor's face first enters the particle's interpolation stencil.
void unitsFreeFall(const Options& opt, float box) {
    const bool gpu = opt.backend != "cpu";
    const int n = 32;
    const float dx = box / (float)n;
    const float dtCap = 0.002f * std::sqrt(box);   // first-order time stepping: error about dt / (2 T) = 0.3 %
    const float g = 9.8f;
    auto sim = unitsSim(n, n, n, dx, gpu, dtCap, [&](MACWater3D::Params& p) {
        p.gravity = unitsBreak("freefall_gravity") ? -g * box : -g;
    });
    const float cx = 0.5f * n * dx, cy = 0.62f * n * dx, cz = 0.5f * n * dx, r = 3.0f * dx;
    std::vector<MACWater3D::Vec3> pos, vel;
    unitsLattice(*sim, pos, vel, [&](float x, float y, float z) {
        return (x - cx) * (x - cx) + (y - cy) * (y - cy) + (z - cz) * (z - cz) < r * r;
    });
    float y0 = 1.0e9f;
    for (const auto& q : pos) y0 = std::min(y0, q.y);
    unitsSeed(*sim, pos, vel);
    const int bt = sim->effectiveBorderThickness();
    const float level = ((float)bt + 1.5f) * dx;
    const double h = (double)(y0 - level);
    const double expected = std::sqrt(2.0 * h / (double)g);
    double t = 0.0, prevT = 0.0, prevY = y0, measured = kNaN;
    for (int step = 0; step < 20000 && t < 3.0 * expected; ++step) {
        t += unitsStep(*sim, dtCap, 0.9f);
        sim->syncHostParticles();
        float yLow = 1.0e9f;
        for (const auto& q : sim->particles) if (q.phase != MACWater3D::kPhaseAir) yLow = std::min(yLow, q.y);
        if (yLow <= level) {
            measured = prevT + (t - prevT) * (double)(prevY - level) / std::max(1.0e-12, (double)(prevY - yLow));
            break;
        }
        prevT = t;
        prevY = yLow;
    }
    std::ostringstream id, what;
    id << "freefall_time_box" << box;
    what << "free fall of " << fmt(h, 4) << " m in a " << box << " m box (" << n << "^3, " << (gpu ? "gpu" : "cpu")
         << "), time to fall h: sqrt(2 h / g)";
    addUnitRow(id.str(), what.str(), measured, expected, 1.0, true, "s",
               "tolerance: first-order time stepping (dt/2T ~ 0.3 %) and the sampling");
}

// --- 2. hydrostatic floor pressure -----------------------------------------
// A pool at rest: the pressure on the floor is rho g h in pascals, with h the
// depth that the liquid volume (particles x dx^3 / ppc) gives over the floor
// area.  The floor value is the lowest liquid cell centre's pressure
// extrapolated half a cell down (linear, from the two lowest cells), averaged
// over the columns away from the side walls.
double floorPressurePa(MACWater3D& sim, bool pascal) {
    sim.syncHostAll();
    sim.syncHostDebugField(MACWater3D::DebugField::Pressure);
    const int bt = sim.effectiveBorderThickness();
    double sum = 0.0;
    int count = 0;
    for (int k = bt + 1; k < sim.nz - bt - 1; ++k) {
        for (int i = bt + 1; i < sim.nx - bt - 1; ++i) {
            const float p0 = sim.pressure[(std::size_t)(i + sim.nx * (bt + sim.ny * k))];
            const float p1 = sim.pressure[(std::size_t)(i + sim.nx * ((bt + 1) + sim.ny * k))];
            sum += (double)p0 + 0.5 * ((double)p0 - (double)p1);
            ++count;
        }
    }
    const double field = count > 0 ? sum / count : kNaN;
    return pascal ? field * (double)sim.pressureToPascal() : field;
}

void unitsHydrostatic(const Options& opt, float box, int n) {
    const bool gpu = opt.backend != "cpu";
    const float dx = box / (float)n;
    const float dtCap = 0.01f * std::sqrt(box);
    auto sim = unitsSim(n, n, n, dx, gpu, dtCap, nullptr);
    std::vector<MACWater3D::Vec3> pos, vel;
    water3d_scenes::seedTiltedPool(*sim, pos, vel, 0.40f, 0.0f);
    unitsSeed(*sim, pos, vel);
    double t = 0.0;
    while (t < 0.3 * std::sqrt(box)) t += unitsStep(*sim, dtCap, 0.9f);
    const MACWater3D::Vec3 tank = sim->tankInterior();
    const double depth = (double)liquidCount(*sim) * sim->particleVolume() / ((double)tank.x * tank.z);
    const double rho = (double)sim->params.liquidDensity, g = std::fabs((double)sim->params.gravity);
    const double expected = rho * g * depth;
    const double measured = floorPressurePa(*sim, !unitsBreak("pressure_no_rho"));
    std::ostringstream id, what;
    id << "hydrostatic_floor_pa_box" << box << "_n" << n;
    what << "floor pressure of a pool " << fmt(depth, 5) << " m deep at rest (box " << box << " m, " << n << "^3, "
         << (gpu ? "gpu" : "cpu") << "), rho g h";
    const double tol = 100.0 * 0.5 * (double)dx / depth;
    addUnitRow(id.str(), what.str(), measured, expected, tol, true, "Pa",
               "tolerance: the free surface known to half a cell (0.5 dx / h)");
}

// --- 3. viscous decay ------------------------------------------------------
// The scorecard's viscous sloshing case (first mode of a thin tank, no-slip
// walls) at a box other than 1 m, the viscosity given in m^2/s: the decay
// rate with the numerical loss of the matching inviscid run removed, against
// the no-slip theory evaluated with that viscosity.
void unitsViscousDecay(const Options& baseOpt, float box, int nx, int ny, int nz, double nuSI, float dtCapSI,
                       const std::string& tag, double tolPct) {
    Options opt = baseOpt;
    opt.boxSize = box;
    if (dtCapSI > 0.0f) opt.dtCap = dtCapSI / std::sqrt(box);   // openSession multiplies by sqrt(box)
    RunSpec inviscid;
    inviscid.scene = "slosh";
    inviscid.nx = nx; inviscid.ny = ny; inviscid.nz = nz;
    inviscid.tilt = 0.05f;
    inviscid.gpu = baseOpt.backend != "cpu";
    RunSpec viscous = inviscid;
    // runSlosh scales RunSpec::viscosity by box^1.5 (the scorecard's
    // similarity); undo that so the solver gets nuSI in m^2/s.
    const double asRun = unitsBreak("visc_scaled") ? nuSI * std::pow((double)box, 1.5) : nuSI;
    viscous.viscosity = asRun / std::pow((double)box, 1.5);
    g_viscousSweepsOff = unitsBreak("visc_sweeps");
    const SloshResult a = runSlosh(inviscid, opt);
    SloshResult b = runSlosh(viscous, opt);
    g_viscousSweepsOff = false;
    b.viscosity = nuSI;   // the theory takes the viscosity as given
    const NoSlipTheory walls = noSlipTheory(b);
    const double numericalAsPower = a.beta * b.meanInverseSquare / a.meanInverseSquare;
    const double ratio = (b.beta - numericalAsPower) / walls.decayRate;
    std::ostringstream id, what, note;
    id << "viscous_decay_" << tag;
    what << "sloshing decay rate, nu = " << nuSI << " m^2/s, box " << box << " m (" << nx << "x" << ny << "x" << nz
         << ", cell " << fmt(1000.0 * box / std::max({nx, ny, nz}), 3) << " mm, " << (inviscid.gpu ? "gpu" : "cpu")
         << "), (measured - numerical) / no-slip theory";
    note << "beta=" << fmt(b.beta, 5) << " 1/s, numerical " << fmt(numericalAsPower, 5) << " 1/s, theory "
         << fmt(walls.decayRate, 5) << " 1/s; viscosity alpha at the cap " << fmt(nuSI * (opt.dtCap * std::sqrt(box)) /
         std::pow(box / std::max({nx, ny, nz}), 2.0), 3) << "; tolerance: the scorecard's (thin-layer theory of floor/end walls)";
    addUnitRow(id.str(), what.str(), ratio, 1.0, tolPct, true, "1", note.str());
    addUnitRow(id.str() + "_period", "period of the same run / no-slip theory", b.period / walls.period, 1.0,
               kTol.sloshViscousPeriodPct, true, "1");
}

// --- 4. source volume ------------------------------------------------------
// A source sphere (MACWater3D::addWaterSourceSphere, called every step) that
// sends liquid out at speed v, with gravity off so that nothing else moves
// it: in steady flow it adds v A per second, A = the cross-section of the
// sphere as seeded (its cells' centres inside the radius, projected along
// v).  Measured over a window after the first fill, in litres.
// The source is a numerical device as it stands: each call tops every cell
// of the sphere up to particlesPerCell and never trims a cell that holds
// more, so the particle-count noise of the cells the jet passes through is
// added on every call.  Measured 2026-11-11 (gpu and cpu alike, exit speed
// exactly v): +18 % at 10 ms steps, +25 % at 5 ms, +51 % at 2.5 ms over
// v A t, i.e. a fixed excess per call, not per second.  A source that emits
// v A dt per step is plan row 4 (flow-rate control); the rows below say so.
// What the source does get right in SI is its first fill: one call into an
// empty box adds the seeded sphere's volume, cells x dx^3.
void unitsSourceVolume(const Options& opt, float dtCap = 0.005f, bool scored = true) {
    const bool gpu = opt.backend != "cpu";
    const int nx = 64, ny = 32, nz = 32;
    const float box = 0.25f, dx = box / (float)nx;
    auto sim = unitsSim(nx, ny, nz, dx, gpu, dtCap, [&](MACWater3D::Params& p) { p.gravity = 0.0f; });
    const float r = 4.0f * dx, v = 0.5f;
    const MACWater3D::Vec3 c{12.5f * dx, 16.0f * dx, 16.0f * dx};
    // Seeded cross-section: columns (j, k) with a cell centre inside the sphere.
    long long columns = 0;
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            bool any = false;
            for (int i = 0; i < nx && !any; ++i) {
                const float x = (i + 0.5f) * dx - c.x, y = (j + 0.5f) * dx - c.y, z = (k + 0.5f) * dx - c.z;
                any = x * x + y * y + z * z <= r * r;
            }
            if (any) ++columns;
        }
    }
    const double area = (double)columns * dx * dx;
    const double perParticle = unitsBreak("source_cell_volume") ? (double)dx * dx * dx : sim->particleVolume();
    if (scored) {
        long long cells = 0;
        for (int k = 0; k < nz; ++k)
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i) {
                    const float x = (i + 0.5f) * dx - c.x, y = (j + 0.5f) * dx - c.y, z = (k + 0.5f) * dx - c.z;
                    if (x * x + y * y + z * z <= r * r) ++cells;
                }
        auto fresh = unitsSim(nx, ny, nz, dx, gpu, dtCap, [&](MACWater3D::Params& p) { p.gravity = 0.0f; });
        fresh->addWaterSourceSphere(c, r, MACWater3D::Vec3{v, 0.0f, 0.0f});
        const double per = unitsBreak("source_cell_volume") ? (double)dx * dx * dx : fresh->particleVolume();
        addUnitRow("source_fill_litres", "liquid one source call adds to an empty box (sphere of radius " + fmt(1000.0 * r, 3) +
                   " mm, " + std::to_string(cells) + " cells of " + fmt(1000.0 * dx, 3) + " mm), cells x dx^3",
                   1000.0 * liquidCount(*fresh) * per, 1000.0 * (double)cells * dx * dx * dx, 0.01, true, "L",
                   "exact: particlesPerCell particles of dx^3 / particlesPerCell each");
    }
    const double t0 = 0.05, t1 = 0.30;
    double t = 0.0, v0 = kNaN, v1 = kNaN, t0Actual = 0.0;
    while (t < t1) {
        sim->addWaterSourceSphere(c, r, MACWater3D::Vec3{v, 0.0f, 0.0f});
        if (!std::isfinite(v0) && t >= t0) { v0 = liquidCount(*sim) * perParticle; t0Actual = t; }
        t += unitsStep(*sim, dtCap, 0.9f);
    }
    v1 = liquidCount(*sim) * perParticle;
    // Last top-up at the end of the window, so both ends are counted the same way.
    sim->addWaterSourceSphere(c, r, MACWater3D::Vec3{v, 0.0f, 0.0f});
    v1 = liquidCount(*sim) * perParticle;
    const double span = t - t0Actual;
    const double expected = 1000.0 * v * area * span;
    const double measured = 1000.0 * (v1 - v0);
    std::ostringstream what, note;
    what << "liquid a source of " << v << " m/s through " << fmt(area * 1.0e4, 4) << " cm^2 adds in " << fmt(span, 4)
         << " s (box " << box << " m, cell " << fmt(1000.0 * dx, 3) << " mm, " << (gpu ? "gpu" : "cpu") << "), v A t";
    note << "seeded cross-section " << columns << " cells = " << fmt(100.0 * (area / (kPi * r * r) - 1.0), 2)
         << " % off pi r^2; tolerance: the cell count of the exit surface at both ends of the window";
    // Mean speed of the liquid in the slab of cells just downstream of the sphere.
    {
        sim->syncHostParticles();
        double su = 0.0; long long nu = 0;
        for (const auto& q : sim->particles) {
            if (q.x > c.x + r && q.x < c.x + r + 2.0f * dx) { su += q.u; ++nu; }
        }
        note << "; mean u just downstream " << fmt(nu ? su / nu : kNaN, 4) << " m/s; dt cap " << dtCap << " s";
    }
    std::ostringstream id;
    id << "source_sphere_volume_litres" << (scored ? "" : "_dt" + fmt(1000.0 * dtCap, 1) + "ms");
    // The sphere stays an interactive tool (brush, geyser); the measured
    // source is the nozzle emitter (unitsEmitterSourceVolume, plan row 4).
    addInfoRow(id.str(), what.str(), measured, expected, "L",
               note.str() + "; INFO: the sphere tops cells up per call (the brush, an interactive tool)");
}

// --- 5. the same tank on two grids -----------------------------------------
// A tank given in metres (inner 0.24 x 0.16 x 0.04 m, still depth 0.06 m,
// surface tilted by +-0.006 m at the end walls) built at 4 mm and 2 mm cells
// (MACWater3D::gridForTank): the interiors must be equal, and the sloshing
// period (the first mode) must agree between the grids and with linear
// theory within the scorecard's period tolerance (1 %).
struct TankSloshResult {
    MACWater3D::Vec3 interior;
    double depth = kNaN, period = kNaN, periodLinear = kNaN;
    int nx = 0, ny = 0, nz = 0;
};

TankSloshResult tankSlosh(const Options& opt, float cell, bool boxFraction) {
    const bool gpu = opt.backend != "cpu";
    const float W = 0.24f, H = 0.16f, D = 0.04f, depth = 0.06f, tilt = 0.006f;
    MACWater3D::TankGrid tg = MACWater3D::gridForTank(W, H, D, cell, MACWater3D::Params().borderThickness, false);
    if (boxFraction) {
        // The path before row 3: grid counts and a box size, everything else
        // fractions of the box.  A tank laid out for the coarse grid in a 1 m
        // box keeps its fractions on the fine grid, whose box is then sized
        // by its cell count (borders included): the interior shrinks.
        const MACWater3D::TankGrid coarse = MACWater3D::gridForTank(W, H, D, 0.004f, MACWater3D::Params().borderThickness, false);
        const int maxCoarse = std::max({coarse.nx, coarse.ny, coarse.nz});
        tg.dx = (float)maxCoarse * 0.004f / (float)std::max({tg.nx, tg.ny, tg.nz});
    }
    const float dtCap = 0.005f;
    auto sim = unitsSim(tg.nx, tg.ny, tg.nz, tg.dx, gpu, dtCap, nullptr);
    TankSloshResult out;
    out.nx = tg.nx; out.ny = tg.ny; out.nz = tg.nz;
    out.interior = sim->tankInterior();
    const MACWater3D::Vec3 o = sim->tankOrigin();
    const float Wt = out.interior.x;
    std::vector<MACWater3D::Vec3> pos, vel;
    const int ppc = std::max(1, sim->params.particlesPerCell);
    const int n1 = (int)std::ceil(std::cbrt((float)ppc));
    for (int k = 0; k < sim->nz; ++k)
        for (int j = 0; j < sim->ny; ++j)
            for (int i = 0; i < sim->nx; ++i) {
                if (sim->solid[(std::size_t)(i + sim->nx * (j + sim->ny * k))]) continue;
                for (int c = 0; c < n1; ++c)
                    for (int b = 0; b < n1; ++b)
                        for (int a = 0; a < n1; ++a) {
                            const float px = (i + (a + 0.5f) / n1) * sim->dx, py = (j + (b + 0.5f) / n1) * sim->dx;
                            const float pz = (k + (c + 0.5f) / n1) * sim->dx;
                            const float xt = px - o.x, yt = py - o.y;   // tank coordinates
                            if (yt > depth + tilt * (2.0f * xt / Wt - 1.0f)) continue;
                            pos.push_back({px, py, pz});
                            vel.push_back({0.0f, 0.0f, 0.0f});
                        }
            }
    unitsSeed(*sim, pos, vel);
    SloshResult s;
    s.length = out.interior.x;
    s.width = out.interior.z;
    s.depth = (double)liquidCount(*sim) * sim->particleVolume() / (s.length * s.width);
    s.k = kPi / s.length;
    s.omegaLinear = std::sqrt(9.8 * s.k * std::tanh(s.k * s.depth));
    s.periodLinear = 2.0 * kPi / s.omegaLinear;
    const double wallX = (double)o.x;
    double t = 0.0, lastSample = -1.0;
    while (t < 5.2 * s.periodLinear) {
        t += unitsStep(*sim, dtCap, 0.9f);
        if (lastSample >= 0.0 && t - lastSample < 0.0099) continue;
        lastSample = t;
        sim->syncHostParticles();
        double q = 0.0, a1 = 0.0;
        sloshProjection(*sim, s.k, wallX, s.length, s.width, q, a1);
        s.t.push_back(t); s.q.push_back(q); s.a1.push_back(a1); s.ke.push_back(sim->stats().kineticEnergyLiquid);
    }
    analyseSlosh(s);
    out.depth = s.depth;
    out.period = s.period;
    out.periodLinear = s.periodLinear;
    return out;
}

void unitsSameTank(const Options& opt) {
    const TankSloshResult a = tankSlosh(opt, 0.004f, false);
    const TankSloshResult b = tankSlosh(opt, 0.002f, unitsBreak("tank_box_fraction"));
    auto gridText = [](const TankSloshResult& r) {
        std::ostringstream os; os << r.nx << "x" << r.ny << "x" << r.nz; return os.str();
    };
    const double dW = std::max({std::fabs(a.interior.x - b.interior.x), std::fabs(a.interior.y - b.interior.y),
                                std::fabs(a.interior.z - b.interior.z)});
    addUnitRow("tank_interior_m", "largest difference of the tank interiors at 4 mm (" + gridText(a) + ") and 2 mm (" +
               gridText(b) + ") cells; tank 0.24 x 0.16 x 0.04 m", dW, 0.0, 1.0e-6, false, "m");
    addUnitRow("tank_depth_m", "still depth from the liquid volume, 2 mm grid against 4 mm grid", b.depth, a.depth, 1.0, true, "m",
               "tolerance: the seeded surface is tilted, its lattice rounding differs by up to half a cell");
    addUnitRow("tank_period_4mm", "sloshing period, 4 mm cells / linear theory", a.period / a.periodLinear, 1.0,
               kTol.sloshPeriodPct, true, "1");
    addUnitRow("tank_period_2mm", "sloshing period, 2 mm cells / linear theory", b.period / b.periodLinear, 1.0,
               kTol.sloshPeriodPct, true, "1");
    addUnitRow("tank_period_ratio", "sloshing period at 2 mm / at 4 mm cells (same tank in metres)", b.period / a.period, 1.0,
               kTol.sloshPeriodPct, true, "1", "tolerance: the scorecard's period tolerance; both grids are within it of theory");
}

// --- 6. scale test ---------------------------------------------------------
// Row 2's exact test: the Martin & Moyce dam break on the CPU (52x24x8) in a
// 1 m and a 0.25 m box set up in dynamic similarity (lengths x S, times x
// sqrt(S), viscosity x S^1.5): the dimensionless front Z(T) must be the same
// to the last bit (powers of 4 scale exactly in binary floating point).
void unitsScale(const Options& baseOpt) {
    Options a = baseOpt, b = baseOpt;
    a.boxSize = 1.0f;
    b.boxSize = 0.25f;
    if (unitsBreak("scale_unscaled")) { a.referenceBox = 0.0f; b.referenceBox = 0.0f; }
    const RunSpec r = columnSpec(8, 2.0f, false, false, false);
    const ColumnResult ra = runColumn(r, a);
    const ColumnResult rb = runColumn(r, b);
    double worst = (ra.Z.size() == rb.Z.size()) ? 0.0 : kNaN;
    for (std::size_t i = 0; i < ra.Z.size() && i < rb.Z.size(); ++i) {
        worst = std::max(worst, std::fabs(ra.Z[i] - rb.Z[i]));
        worst = std::max(worst, std::fabs(ra.T[i] - rb.T[i]));
    }
    addUnitRow("scale_dam_front_box0.25_vs_1", "dam break 52x24x8 cpu, largest |Z| or |T| difference between the 1 m and "
               "the 0.25 m box over " + std::to_string(ra.Z.size()) + " vs " + std::to_string(rb.Z.size()) + " steps",
               worst, 0.0, 0.0, false, "1", "exact similarity (row 2)");
}

// --- 7. step-size independence ---------------------------------------------
// The two settings that act per step and were made rates: the particle
// dissipation (fraction kept per 20 ms) and the PIC/FLIP blend (fraction of
// the particle velocity noise kept per Params::flipBlendRefTime).  Each is
// run with a fixed step of 2 ms and of 10 ms over the same simulated time.
void unitsDissipation(const Options& opt) {
    const bool gpu = opt.backend != "cpu";
    const float keepPer20ms = 0.9f, duration = 0.2f;
    double kept[2] = {kNaN, kNaN};
    const float dts[2] = {0.002f, 0.010f};
    for (int c = 0; c < 2; ++c) {
        const float dt = dts[c];
        auto sim = unitsSim(32, 32, 32, 1.0f / 32.0f, gpu, dt, [&](MACWater3D::Params& p) {
            // The break: the value treated as a fraction per step, i.e. the
            // solver is handed what makes keepPer20ms per step.
            p.waterDissipation = unitsBreak("dissipation_per_step") ? std::pow(keepPer20ms, 0.02f / dt) : keepPer20ms;
            p.gravityStepLimit = 0.0f;
        });
        std::vector<MACWater3D::Vec3> pos, vel;
        water3d_scenes::seedTiltedPool(*sim, pos, vel, 0.40f, 0.0f);
        unitsSeed(*sim, pos, vel);
        const int n0 = liquidCount(*sim);
        const int steps = (int)std::lround(duration / dt);
        for (int s = 0; s < steps; ++s) unitsStep(*sim, dt, 0.0f);
        kept[c] = (double)liquidCount(*sim) / (double)n0;
    }
    const double expected = std::pow((double)keepPer20ms, (double)duration / 0.02);
    addUnitRow("dissipation_kept_dt2ms", "liquid kept after 0.2 s, waterDissipation 0.9 per 20 ms, fixed dt 2 ms (pool 32^3)",
               kept[0], expected, 3.0, true, "1", "tolerance: random deletion (binomial, 4 sigma 0.4 %) and interior reseeding");
    addUnitRow("dissipation_kept_dt10ms", "the same with fixed dt 10 ms", kept[1], expected, 3.0, true, "1");
    addUnitRow("dissipation_dt_ratio", "kept at dt 10 ms / kept at dt 2 ms", kept[1] / kept[0], 1.0, 3.0, true, "1");
}

void unitsFlipBlend(const Options& opt) {
    const bool gpu = opt.backend != "cpu";
    const float duration = 0.04f;
    double rms[2] = {kNaN, kNaN};
    const float dts[2] = {0.002f, 0.010f};
    for (int c = 0; c < 2; ++c) {
        const float dt = dts[c];
        auto sim = unitsSim(32, 32, 32, 1.0f / 32.0f, gpu, dt, [&](MACWater3D::Params& p) {
            p.useAPIC = false;
            p.flipBlend = 0.5f;               // half of the particle noise kept per 10 ms
            p.flipBlendRefTime = unitsBreak("flip_per_step") ? 0.0f : 0.01f;
            p.gravityStepLimit = 0.0f;
            p.gravity = 0.0f;                 // a still pool; only the noise moves
        });
        std::vector<MACWater3D::Vec3> pos, vel;
        water3d_scenes::seedTiltedPool(*sim, pos, vel, 0.40f, 0.0f);
        uint32_t seed = 12345u;
        auto noise = [&]() { seed = seed * 1664525u + 1013904223u; return ((float)(seed >> 8) / 16777216.0f - 0.5f) * 0.2f; };
        for (auto& w : vel) { w.x = noise(); w.y = noise(); w.z = noise(); }
        unitsSeed(*sim, pos, vel);
        const int steps = (int)std::lround(duration / dt);
        for (int s = 0; s < steps; ++s) unitsStep(*sim, dt, 0.0f);
        rms[c] = (double)sim->stats().rmsParticleSpeed;
    }
    addUnitRow("flip_blend_rms_dt_ratio", "RMS particle speed after 0.04 s of particle noise, PIC/FLIP blend 0.5 per 10 ms, "
               "fixed dt 10 ms / 2 ms (pool 32^3, no gravity)", rms[1] / rms[0], 1.0, 15.0, true, "1",
               "rms at 2 ms " + fmt(rms[0], 5) + " m/s, at 10 ms " + fmt(rms[1], 5) + " m/s; tolerance: the grid's own share of the noise differs with the step count");
}

// --- 4b. source volume of the nozzle emitter (plan row 4) -------------------
// The same flow as the sphere source above (box 0.25 m, gravity off, 0.5 m/s
// along x through a circle of 4 cells radius) from a nozzle emitter
// (MACWater3D::EmitterSpec): the liquid in the box grows by v A t over the
// same window at the same steps, A the opening's exact area.
void unitsEmitterSourceVolume(const Options& opt, float dtCap, bool scored) {
    const bool gpu = opt.backend != "cpu";
    const int nx = 64, ny = 32, nz = 32;
    const float box = 0.25f, dx = box / (float)nx;
    auto sim = unitsSim(nx, ny, nz, dx, gpu, dtCap, [&](MACWater3D::Params& p) { p.gravity = 0.0f; });
    const float r = 4.0f * dx, v = 0.5f;
    MACWater3D::EmitterSpec e;
    const MACWater3D::Vec3 o = sim->tankOrigin();
    e.center = {12.5f * dx - o.x, 16.0f * dx - o.y, 16.0f * dx - o.z};
    e.direction = {1.0f, 0.0f, 0.0f};
    e.diameter = 2.0f * r;
    e.flowRate = 0.0f;
    e.meanSpeed = v;
    sim->addEmitter(e);
    const double area = MACWater3D::emitterArea(e);
    const double perParticle = unitsBreak("source_cell_volume") ? (double)dx * dx * dx : sim->particleVolume();
    const double t0 = 0.05, t1 = 0.30;
    double t = 0.0, v0 = kNaN, t0Actual = 0.0;
    while (t < t1) {
        if (!std::isfinite(v0) && t >= t0) { v0 = liquidCount(*sim) * perParticle; t0Actual = t; }
        t += unitsStep(*sim, dtCap, 0.9f);
    }
    const double v1 = liquidCount(*sim) * perParticle;
    const double span = t - t0Actual;
    std::ostringstream id, what;
    id << "source_volume_litres" << (scored ? "" : "_dt" + fmt(1000.0 * dtCap, 1) + "ms");
    what << "liquid a nozzle emitter of " << v << " m/s through " << fmt(area * 1.0e4, 4) << " cm^2 (circle, 4 cells radius) adds in "
         << fmt(span, 4) << " s (box " << box << " m, cell " << fmt(1000.0 * dx, 3) << " mm, dt cap " << dtCap << " s, "
         << (gpu ? "gpu" : "cpu") << "), v A t";
    addUnitRow(id.str(), what.str(), 1000.0 * (v1 - v0), 1000.0 * v * area * span, 2.0, true, "L",
               "plan row 4: flow-rate bookkeeping (Q dt per step, remainder carried); tolerance 2 %");
}

int runUnitsTest(const Options& opt) {
    std::cout << "Water3DBenchmark units test (plan row 3, 2026-11-11): physical quantities in SI against physics.\n"
              << "backend=" << (opt.backend == "cpu" ? "cpu" : "gpu") << (g_unitsBreak.empty() ? "" : " BREAK=" + g_unitsBreak)
              << " only=" << (opt.only.empty() ? "all" : opt.only) << "\n";
    auto want = [&](const char* name) { return opt.only.empty() || std::string(name).find(opt.only) != std::string::npos; };
    const auto started = std::chrono::high_resolution_clock::now();
    if (want("freefall")) { unitsFreeFall(opt, 1.0f); unitsFreeFall(opt, 0.25f); }
    if (want("hydrostatic")) {
        for (float box : {1.0f, 0.1f}) for (int n : {32, 48}) unitsHydrostatic(opt, box, n);
    }
    if (want("viscous")) {
        unitsViscousDecay(opt, 0.25f, 64, 64, 12, 1.0e-3 * std::pow(0.25, 1.5), 0.0f, "box0.25", kTol.sloshViscousPct);
        // 1 mm cells, viscosity alpha = nu dt / dx^2 = 2 at the 10 ms cap: the GPU's fixed 20 sweeps under-damp here.
        unitsViscousDecay(opt, 0.128f, 128, 64, 128, 2.0e-4, 0.01f, "1mm", kTol.sloshViscousPct);
    }
    if (want("source")) {
        unitsSourceVolume(opt); unitsSourceVolume(opt, 0.0025f, false); unitsSourceVolume(opt, 0.01f, false);
        unitsEmitterSourceVolume(opt, 0.005f, true); unitsEmitterSourceVolume(opt, 0.0025f, false); unitsEmitterSourceVolume(opt, 0.01f, false);
    }
    if (want("tank")) unitsSameTank(opt);
    if (want("scale")) unitsScale(opt);
    if (want("dissipation")) unitsDissipation(opt);
    if (want("flip")) unitsFlipBlend(opt);
    int failed = 0, known = 0, info = 0;
    std::cout << "\nunits test table: id | measured | expected | unit | error | tolerance | result\n";
    for (const UnitRow& r : g_unitRows) {
        if (r.info) ++info;
        else if (!r.pass()) ++(r.knownFail.empty() ? failed : known);
        std::cout << "  " << std::left << std::setw(34) << r.id << std::right << " " << std::setw(13) << fmt(r.measured, 6)
                  << " " << std::setw(13) << fmt(r.expected, 6) << " " << std::setw(4) << r.unit << " "
                  << std::setw(10) << (fmt(r.error(), 3) + (r.relative ? "%" : "")) << " "
                  << std::setw(10) << (fmt(r.tolerance, 3) + (r.relative ? "%" : "")) << "  "
                  << (r.info ? std::string("INFO") : (r.pass() ? "PASS" : (r.knownFail.empty() ? "FAIL" : "KNOWN FAIL (" + r.knownFail + ")"))) << "\n";
    }
    const double wall = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - started).count();
    std::cout << "units_test rows=" << g_unitRows.size() << " info=" << info << " failed=" << failed << " known_failures=" << known
              << " wall_s=" << fmt(wall, 1) << "\n";
    return failed == 0 ? 0 : 1;
}

// ===========================================================================
// Emitter tests (--emitter-test, plan row 4 "emitters with flow rate, nozzle
// shape and velocity profile", 2026-11-12).  The scenes are written for the
// 1 m reference box and set up at --box-size S in dynamic similarity like the
// scorecard (lengths x S, speeds and times x sqrt(S), flow rates x S^2.5,
// viscosity x S^1.5), except the target rows (a 10 cm tank with 1 mm cells,
// real water, SI as given).  Rows are printed like the units test ("UNITS
// id=..."); INFO rows are measurements that are reported, not scored.
// --emitter-break NAME injects one deliberate error to show that the test
// that must catch it fails:
//   old_source        the liquid comes from the sphere source topped up every
//                     step (MACWater3D::addWaterSourceSphere), not the emitter
//   cell_volume       a particle counted as a whole cell of liquid (read-out)
//   diameter_as_radius  the opening's radius entered as its diameter (input)
//   no_bc             the emitters' inflow boundary off (particles only)
//   no_gravity_theory the falling stream compared with v0 instead of
//                     sqrt(v0^2 + 2 g z) (read-out)
//   momentum_no_beta  the momentum flux compared with rho Q U, without the
//                     profile's momentum factor (read-out)
//   pulse             the emitter on every other step only, at twice the rate
//                     (same volume, delivered in pulses)
//   unscaled_flow     the flow rate not scaled with the box (S^2.5) in the
//                     box-scaling row
//   air_no_bc         the air nozzle without its inflow boundary
// Follow-up of 2026-11-12 (validation, nozzle bodies in liquid, limit jet):
//   small_accepted    the openings under 2 cells (E10) set at 2.5 cells,
//                     which the solver accepts (the rows expect a refusal)
//   old_step_rule     E11 steps by the flow's speed alone (the rule before
//                     the nozzle stream entered it): the first steps of an
//                     opened nozzle run at the cap
//   clamp_ignored     E11's clamped stream compared with the speed asked for
//   drop_delivered    E12's nozzle body moved with the tap open (its
//                     delivered liquid not subtracted)
//   limit_beyond      E13's tools case at twice the limit speed, compared
//                     with the speed asked for
// ===========================================================================

std::string g_emitterBreak;
bool emitterBreak(const char* name) { return g_emitterBreak == name; }

// Plan row 5 (2026-11-18, Params::emitterCoveredInflow): the grid's inflow
// counts the covered part of the rim faces (mass exact on the grid), and the
// rim cells, which the grid holds full, move at the face mean.  A known
// defect of sub-cell streams, owned by plan rows 17/22; whole faces
// (--emitter-covered 0) passed these rows but put 1.19-1.55 Q into the grid.
std::string coveredInflowKnownFail(const MACWater3D& sim) {
    return sim.params.emitterCoveredInflow
        ? "covered inflow (plan row 5): the stream's rim cells move at the face mean; --emitter-covered 0 restores row 4 (1.19-1.55 Q on the grid)"
        : std::string();
}


// A solver for an emitter test: grid with cells of box / max(nx, ny, nz),
// water viscosity scaled for similarity, optional two-phase and gravity.
std::unique_ptr<MACWater3D> emitterSim(const Options& opt, int nx, int ny, int nz, float box, bool gpu, float dt, bool twoPhase, bool gravity) {
    const float dx = box / (float)std::max({nx, ny, nz});
    auto sim = unitsSim(nx, ny, nz, dx, gpu, dt, [&](MACWater3D::Params& p) {
        p.viscosity *= std::pow(box, 1.5f);   // same Reynolds number at every box size
        if (!gravity) p.gravity = 0.0f;
        if (opt.pocketVolume >= 0) p.twoPhasePocketVolume = (opt.pocketVolume != 0);
        if (opt.emitterCovered >= 0) p.emitterCoveredInflow = (opt.emitterCovered != 0);
        if (opt.pocketTau >= 0.0f) p.twoPhasePocketRelaxTime = opt.pocketTau;
        if (opt.pocketMinCells >= 0.0f) p.twoPhasePocketMinCells = opt.pocketMinCells;
        if (twoPhase) {
            const long long cells = (long long)nx * ny * nz;
            const long long want = cells * (long long)std::max(1, p.particlesPerCell) * 3 / 2 + 262144;
            if ((long long)p.maxParticles < want) p.maxParticles = (int)std::min<long long>(want, 2000000000LL);
        }
    });
    if (twoPhase) {
        MACWater3D::Params p = sim->params;
        p.twoPhase = true;
        sim->setParams(p);
    }
    return sim;
}

// Unit vector of a spec's direction.
MACWater3D::Vec3 unitDir(const MACWater3D::EmitterSpec& s) {
    const double n = std::sqrt((double)s.direction.x * s.direction.x + (double)s.direction.y * s.direction.y + (double)s.direction.z * s.direction.z);
    return MACWater3D::Vec3{(float)(s.direction.x / n), (float)(s.direction.y / n), (float)(s.direction.z / n)};
}

// Liquid (or air) particles binned along the stream: slab k holds the
// particles at a distance s in [k, k + 1) x `slab` downstream of the emitting
// faces (the opening plane less the report's opening offset) and within
// `maxR` of the axis; per slab the count, the sums of the speed along the
// axis, its square, the squared distance from the axis, and the speed sum
// and count of the particles within `centreR` of the axis.
struct JetSlabs {
    std::vector<double> n, su, su2, sr2, cu, cn;
    explicit JetSlabs(int count = 0) : n(count, 0.0), su(count, 0.0), su2(count, 0.0), sr2(count, 0.0), cu(count, 0.0), cn(count, 0.0) {}
    void add(const JetSlabs& o) {
        for (std::size_t k = 0; k < n.size() && k < o.n.size(); ++k) {
            n[k] += o.n[k]; su[k] += o.su[k]; su2[k] += o.su2[k]; sr2[k] += o.sr2[k]; cu[k] += o.cu[k]; cn[k] += o.cn[k];
        }
    }
};

JetSlabs sampleJet(MACWater3D& sim, const MACWater3D::EmitterSpec& spec, double offset, double slab, int slabs,
                   double maxR, double centreR, bool air, std::size_t firstParticle = 0) {
    JetSlabs out(slabs);
    sim.syncHostParticles();
    const MACWater3D::Vec3 d = unitDir(spec);
    const MACWater3D::Vec3 o = sim.tankOrigin();
    const double cx = spec.center.x + o.x, cy = spec.center.y + o.y, cz = spec.center.z + o.z;
    for (std::size_t i = firstParticle; i < sim.particles.size(); ++i) {
        const MACWater3D::Particle& p = sim.particles[i];
        if ((p.phase == MACWater3D::kPhaseAir) != air) continue;
        const double rx = p.x - cx, ry = p.y - cy, rz = p.z - cz;
        const double s = rx * d.x + ry * d.y + rz * d.z + offset;
        if (s < 0.0) continue;
        const int k = (int)std::floor(s / slab);
        if (k >= slabs) continue;
        const double px = rx - (s - offset) * d.x, py = ry - (s - offset) * d.y, pz = rz - (s - offset) * d.z;
        const double r2 = px * px + py * py + pz * pz;
        if (r2 > maxR * maxR) continue;
        const double u = p.u * d.x + p.v * d.y + p.w * d.z;
        out.n[k] += 1.0; out.su[k] += u; out.su2[k] += u * u; out.sr2[k] += r2;
        if (r2 <= centreR * centreR) { out.cu[k] += u; out.cn[k] += 1.0; }
    }
    return out;
}

// Mean of the profile (speed / mean speed) over the disk r <= c R of a circle,
// area-weighted (weight 1) or flux-weighted (weight = the profile itself).
double centralProfileMean(const MACWater3D::EmitterSpec& spec, double c, bool fluxWeighted) {
    const double R = 0.5 * spec.diameter;
    double num = 0.0, den = 0.0;
    const int nr = 400, nt = 64;
    for (int ir = 0; ir < nr; ++ir) {
        const double r = (ir + 0.5) / nr * c * R;
        for (int it = 0; it < nt; ++it) {
            const double th = 2.0 * kPi * (it + 0.5) / nt;
            const double f = MACWater3D::emitterProfileValue(spec, r * std::cos(th), r * std::sin(th));
            const double w = r * (fluxWeighted ? f : 1.0);
            num += w * f;
            den += w;
        }
    }
    return den > 0.0 ? num / den : kNaN;
}

std::string shapeTag(MACWater3D::EmitterShape s) { return s == MACWater3D::EmitterShape::Circle ? "circle" : (s == MACWater3D::EmitterShape::Slot ? "slot" : "rect"); }
std::string profileTag(MACWater3D::EmitterProfile p) { return p == MACWater3D::EmitterProfile::Plug ? "plug" : (p == MACWater3D::EmitterProfile::Parabolic ? "parabolic" : "power7"); }

// --- E1. delivered volume ---------------------------------------------------
// Liquid: a horizontal jet (gravity off) leaves a nozzle at 1 m/s (x sqrt S)
// through a circle 1/6 of the box high or a slot (1/4 x 1/12 of the box);
// the liquid in the box grows by Q t over the window 0.1-0.4 s (x sqrt S),
// at a fixed step of 2.5, 5 or 10 ms (x sqrt S), on a 48- and a 96-cell grid.
void emitterVolumeLiquid(const Options& opt, MACWater3D::EmitterShape shape, float dtRef, int n) {
    const bool gpu = opt.backend != "cpu";
    const float S = opt.boxSize, ts = std::sqrt(S);
    const float dt = dtRef * ts;
    auto sim = emitterSim(opt, n, n / 2, n / 2, S, gpu, dt, false, false);
    const float h = sim->dx;
    MACWater3D::EmitterSpec e;
    const MACWater3D::Vec3 o = sim->tankOrigin();
    e.center = {0.10f * S - o.x, 0.25f * S - o.y, 0.25f * S - o.z};
    e.direction = {1.0f, 0.0f, 0.0f};
    e.shape = shape;
    e.widthAxis = {0.0f, 0.0f, 1.0f};
    e.diameter = (1.0f / 6.0f) * S;
    e.width = 0.25f * S;
    e.height = (1.0f / 12.0f) * S;
    const double U = 1.0 * ts;
    e.flowRate = (float)(U * MACWater3D::emitterArea(e));
    const double Q = MACWater3D::emitterFlowRate(e);
    const double perParticle = emitterBreak("cell_volume") ? (double)h * h * h : sim->particleVolume();
    const bool old = emitterBreak("old_source");
    if (!old) sim->addEmitter(e);
    const double t0 = 0.1 * ts, t1 = 0.4 * ts;
    double t = 0.0, v0 = kNaN, tStart = 0.0;
    const MACWater3D::Vec3 c{e.center.x + o.x, e.center.y + o.y, e.center.z + o.z};
    while (t < t1 - 0.5 * dt) {
        if (!std::isfinite(v0) && t >= t0 - 0.5 * dt) { v0 = liquidCount(*sim) * perParticle; tStart = t; }
        if (old) sim->addWaterSourceSphere(c, 0.5f * e.diameter, MACWater3D::Vec3{(float)U, 0.0f, 0.0f});
        sim->setDt(dt);
        sim->step();
        t += dt;
    }
    const double v1 = liquidCount(*sim) * perParticle;
    const double span = t - tStart;
    const MACWater3D::EmitterReport rep = old ? MACWater3D::EmitterReport{} : sim->emitterReport(0);
    std::ostringstream id, what, note;
    id << "emitter_volume_" << shapeTag(shape) << "_liquid_dt" << fmt(1000.0 * dtRef, 1) << "ms_n" << n;
    what << "liquid a " << shapeTag(shape) << " nozzle adds in " << fmt(span, 4) << " s at Q = " << fmt(1000.0 * Q, 5)
         << " L/s (U " << fmt(U, 3) << " m/s, fixed dt " << fmt(1000.0 * dt, 3) << " ms, cell " << fmt(1000.0 * h, 3)
         << " mm, " << (gpu ? "gpu" : "cpu") << "), Q t";
    note << "faces " << rep.faces << ", blocked " << fmt(1000.0 * rep.blocked, 3) << " L, requested/delivered "
         << fmt(rep.requested > 0.0 ? rep.delivered / rep.requested : kNaN, 7)
         << "; tolerance 2 % (the bookkeeping is exact to one particle per step and face set)";
    addUnitRow(id.str(), what.str(), 1000.0 * (v1 - v0), 1000.0 * Q * span, 2.0, true, "L", note.str());
}

// Air: an air nozzle on the floor of a pool (two-phase, the default closed
// box), pointing up, on for 0.1 s (x sqrt S); the air below the pool surface
// (level set, as the bubble benchmark measures it) right after it stops
// against Q t.
void emitterVolumeAir(const Options& opt, MACWater3D::EmitterShape shape, float dtRef, int n) {
    const bool gpu = opt.backend != "cpu";
    const float S = opt.boxSize, ts = std::sqrt(S);
    const float dt = dtRef * ts;
    auto sim = emitterSim(opt, n, n, n, S, gpu, dt, true, true);
    const float h = sim->dx;
    std::vector<MACWater3D::Vec3> pos, vel;
    water3d_scenes::seedTiltedPool(*sim, pos, vel, 0.6f, 0.0f);
    ensureParticleCapacity(*sim, pos.size());
    sim->addParticlesDirect(pos, vel);
    sim->syncHostAll();
    MACWater3D::EmitterSpec e;
    const MACWater3D::Vec3 o = sim->tankOrigin();
    e.air = true;
    e.center = {0.5f * S - o.x, 0.0f, 0.5f * S - o.z};   // on the tank floor
    e.direction = {0.0f, 1.0f, 0.0f};
    e.shape = shape;
    e.widthAxis = {1.0f, 0.0f, 0.0f};
    e.diameter = 0.125f * S;
    e.width = 0.25f * S;
    e.height = 0.0625f * S;
    e.bodyCells = 1;
    e.inflowBoundary = !emitterBreak("air_no_bc");
    const double Vtarget = 0.004 * S * S * S;   // m^3 of air in 0.1 s (x sqrt S)
    const double tOn = 0.1 * ts;
    e.flowRate = (float)(Vtarget / tOn);
    e.stopTime = (float)tOn;
    // The nozzle sits in the floor: the body replaces floor cells (inside the
    // border it is solid anyway) and the opening is the top of the floor.
    e.center.y = 0.0f;
    sim->addEmitter(e);
    // The bubble's level-set volume is averaged over the steps of the 0.03 s
    // (x sqrt S) after the nozzle stops (the projection's level set of a
    // step belongs to its start, so the window starts one step late): a
    // deforming bubble's volume scatters by a few per cent from step to step
    // around its pocket target.
    double t = 0.0, sumVol = 0.0, sumMain = 0.0;
    int nVol = 0, pieces = 0;
    std::vector<int> label, stack;
    const double tEnd = tOn + 0.03 * ts;
    while (t < tEnd) {
        sim->setDt(dt);
        sim->step();
        t += dt;
        if (t - dt < tOn + 0.5 * dt) continue;
        const BubbleSample b = probeBubble(*sim, 0.0, label, stack);
        sumVol += b.volumeSubmerged; sumMain += b.volumeMain; pieces = std::max(pieces, b.pieces); ++nVol;
    }
    BubbleSample b;
    b.volumeSubmerged = nVol > 0 ? sumVol / nVol : kNaN;
    b.volumeMain = nVol > 0 ? sumMain / nVol : kNaN;
    b.pieces = pieces;
    const MACWater3D::EmitterReport rep = sim->emitterReport(0);
    const double held = (double)sim->stats().airPocketTarget;   // m^3: the targets of the held pockets
    std::ostringstream id, what, note;
    id << "emitter_volume_" << shapeTag(shape) << "_air_dt" << fmt(1000.0 * dtRef, 1) << "ms_n" << n;
    what << "air an air " << shapeTag(shape) << " nozzle on the floor of a pool puts below the surface in "
         << fmt(tOn, 4) << " s at " << fmt(1000.0 * e.flowRate, 5) << " L/s (dt " << fmt(1000.0 * dt, 3) << " ms, cell "
         << fmt(1000.0 * h, 3) << " mm, two-phase, " << (gpu ? "gpu" : "cpu") << "), Q t";
    note << "level-set volume of all submerged air, mean of " << nVol << " steps after the stop, " << fmt(b.volumeSubmerged / (h * h * h), 4)
         << " cells, main " << fmt(b.volumeMain / (h * h * h), 4) << " cells, most pieces " << b.pieces << ", pockets "
         << (sim->params.twoPhasePocketVolume ? "held" : "free") << ", delivered/requested "
         << fmt(rep.requested > 0.0 ? rep.delivered / rep.requested : kNaN, 6) << "; tolerance 2 %";
    // Scored: the volume the solver holds for the bubble (the held pockets'
    // targets: the emitter's air injections) against Q t, 2 %; and the
    // bubble's level-set volume itself, with the hold band of the pocket
    // constraint measured on 2026-11-11 (a pocket stays within 2.5-8 % of its
    // target while it deforms: IMPLEMENTATION_STATUS.md, "Closed air pockets").
    const double perParticle = emitterBreak("cell_volume") ? (double)h * h * h : sim->particleVolume();
    const double tAir = std::min(tOn, t);
    addUnitRow(id.str(), "air an air " + shapeTag(shape) + " nozzle on the floor of a pool delivers in " + fmt(tAir, 4) + " s at " +
               fmt(1000.0 * e.flowRate, 5) + " L/s (dt " + fmt(1000.0 * dt, 3) + " ms, cell " + fmt(1000.0 * h, 3) +
               " mm, two-phase, " + (gpu ? "gpu" : "cpu") + "): air particles created x particle volume, Q t",
               1000.0 * (double)rep.particlesTotal * perParticle, 1000.0 * e.flowRate * tAir, 2.0, true, "L",
               "tolerance 2 % (bookkeeping exact to one particle per step)");
    if (sim->params.twoPhasePocketVolume) {
        addUnitRow(id.str() + "_level_set", what.str(), 1000.0 * b.volumeSubmerged, 1000.0 * rep.requested, 8.0, true, "L",
                   note.str() + "; tolerance 8 %: the pocket constraint's hold band of a deforming bubble (2026-11-11)");
        addInfoRow(id.str() + "_held_target", "air the pocket bookkeeping holds for the bubble (held pocket targets: the first measured "
                   "volume plus the emitter's injections), over Q t", 1000.0 * held, 1000.0 * rep.requested, "L");
    } else {
        addInfoRow(id.str() + "_level_set", what.str(), 1000.0 * b.volumeSubmerged, 1000.0 * rep.requested, "L",
                   note.str() + "; pockets free (--pocket-volume 0): the level set alone");
    }
}

// --- E2. exit speed, profile and momentum flux ------------------------------
// The horizontal jet of E1 (circle, gravity off) with a plug, parabolic or
// 1/7 power-law profile on the 48- and 96-cell grid (4 and 8 cells per
// radius), the solver's time step rule (cap 10 ms x sqrt S, 0.9 cells).
// Sampled every step over 0.25-0.4 s (x sqrt S):
//  - emitted: the particles created in the step (before any transfer):
//    their speed inside 0.3 R over the mean speed against the profile's
//    flux-weighted mean there (the emitter's profile and its normalisation)
//  - exit speed (plug): mean speed in the slab 1-3 cells downstream of the
//    emitting faces against U (an inflow boundary that squashes or speeds up
//    the stream shows here)
//  - momentum flux through the same slab, sum m u^2 / slab thickness, against
//    rho beta Q U (beta = the profile's momentum factor); the transfers
//    conserve momentum while they flatten a sheared profile
//  - INFO: centre-to-mean ratio in the first cell and 1-3 cells downstream.
void emitterExit(const Options& opt, MACWater3D::EmitterProfile profile, int n) {
    const bool gpu = opt.backend != "cpu";
    const float S = opt.boxSize, ts = std::sqrt(S);
    auto sim = emitterSim(opt, n, n / 2, n / 2, S, gpu, 0.01f * ts, false, false);
    const float h = sim->dx;
    MACWater3D::EmitterSpec e;
    const MACWater3D::Vec3 o = sim->tankOrigin();
    e.center = {0.10f * S - o.x, 0.25f * S - o.y, 0.25f * S - o.z};
    e.direction = {1.0f, 0.0f, 0.0f};
    e.profile = profile;
    const double D = (1.0 / 6.0) * S;
    e.diameter = emitterBreak("diameter_as_radius") ? (float)(0.5 * D) : (float)D;
    const double U = 1.0 * ts, A = 0.25 * kPi * D * D, Q = U * A;
    e.flowRate = (float)Q;
    sim->addEmitter(e);
    const double R = 0.5 * D;
    const double beta = sim->emitterReport(0).momentumFactor;
    const double tA = 0.25 * ts, tB = 0.6 * ts;
    double t = 0.0;
    JetSlabs emitted(1), slabs(3);
    double emittedCentre = 0.0, emittedCentreN = 0.0;
    int samples = 0;
    while (t < tB) {
        const float dtStep = unitsStep(*sim, 0.01f * ts, 0.9f);
        t += dtStep;
        if (t < tA) continue;
        const MACWater3D::EmitterReport rep = sim->emitterReport(0);
        sim->syncHostParticles();
        const std::size_t first = sim->particles.size() - (std::size_t)std::max(0, rep.particlesLastStep);
        const JetSlabs em = sampleJet(*sim, e, rep.openingOffset, 1.0e9, 1, 2.0 * R, 0.3 * R, false, first);
        emittedCentre += em.cu[0]; emittedCentreN += em.cn[0];
        emitted.add(em);
        slabs.add(sampleJet(*sim, e, rep.openingOffset, h, 3, 1.5 * R, 0.3 * R, false));
        ++samples;
    }
    const double rho = sim->params.liquidDensity, Vp = sim->particleVolume();
    const std::string tag = profileTag(profile) + "_n" + std::to_string(n);
    const std::string where = " (circle, " + fmt(R / h, 3) + " cells per radius, " + (gpu ? "gpu" : "cpu") + ")";
    // Emitted: centre speed over the mean speed.
    const double emittedRatio = (emittedCentreN > 0.0) ? (emittedCentre / emittedCentreN) / U : kNaN;
    const double emittedExpected = centralProfileMean(e, 0.3, true);
    addUnitRow("emitter_emitted_centre_ratio_" + tag, "speed of the emitted particles within 0.3 R over the mean speed" + where,
               emittedRatio, emittedExpected, 2.0, true, "1",
               "expected: the profile's flux-weighted mean over r < 0.3 R; tolerance: particle sampling (" +
               fmt(emittedCentreN, 6) + " particles)");
    // Downstream slabs 1-3 cells (index 1 and 2) and the first cell (0).
    double nS = 0.0, su = 0.0, su2 = 0.0, cu = 0.0, cn = 0.0;
    for (int k = 1; k < 3; ++k) { nS += slabs.n[k]; su += slabs.su[k]; su2 += slabs.su2[k]; cu += slabs.cu[k]; cn += slabs.cn[k]; }
    const double thick = 2.0 * h * samples;
    const double meanSpeed = nS > 0.0 ? su / nS : kNaN;
    const double momentum = rho * Vp * su2 / thick;
    if (profile == MACWater3D::EmitterProfile::Plug) {
        addUnitRow("emitter_exit_speed_" + tag, "mean speed of the stream 1-3 cells downstream of the opening over U" + where,
                   meanSpeed / U, 1.0, 1.0, true, "1", "tolerance 1 %: an inflow boundary that squashed the stream read 0.93-0.95",
                   coveredInflowKnownFail(*sim));
    } else {
        addInfoRow("emitter_exit_speed_" + tag, "mean speed of the stream 1-3 cells downstream over U" + where, meanSpeed / U,
                   1.0, "1", "a sheared profile flattens in the transfers (momentum kept, mean speed rises towards beta U)");
    }
    const double momExpected = emitterBreak("momentum_no_beta") ? rho * Q * U : rho * beta * Q * U;
    addUnitRow("emitter_momentum_flux_" + tag, "momentum flux 1-3 cells downstream, sum m u^2 / thickness, over rho beta Q U" + where,
               momentum / momExpected, 1.0, 3.0, true, "1",
               "beta " + fmt(beta, 5) + "; tolerance 3 %: particle count noise of the slab over " + std::to_string(samples) + " steps",
               (profile == MACWater3D::EmitterProfile::Parabolic && !emitterBreak("momentum_no_beta"))
                   ? (R / h > 6.0 ? std::string("parabolic profile at 8 cells per radius on the CPU (the GPU reads -0.9 %); the core's density at the exit, row 22")
                                  : std::string("parabolic profile at 4 cells per radius: the transfers flatten it within the first cells and the momentum flux reads "
                                                "3.5-3.9 % low (0.961 with the reseeding off, 0.987 at 8 cells per radius: resolution, row 22).  Until 2026-11-19 the "
                                                "row read +1.4 % (+5.5 % at 8 cells, the 'compressed core'): the grid-wide reseeding refilled the stream's sparse rim "
                                                "cells with particles taken elsewhere, which added 5-7 % of momentum flux and hid the loss"))
                   : std::string());
    addInfoRow("emitter_centre_ratio_first_cell_" + tag, "speed within 0.3 R over the mean in the first cell layer" + where,
               (slabs.cn[0] > 0.0 && slabs.n[0] > 0.0) ? (slabs.cu[0] / slabs.cn[0]) / U : kNaN, centralProfileMean(e, 0.3, false),
               "1", "expected: the profile's area mean over r < 0.3 R");
    addInfoRow("emitter_centre_ratio_downstream_" + tag, "speed within 0.3 R over the mean 1-3 cells downstream" + where,
               cn > 0.0 ? (cu / cn) / U : kNaN, centralProfileMean(e, 0.3, false), "1",
               "the quadratic B-spline transfers smooth a profile resolved by a few cells (resolution)");
}

// --- E3. a falling stream thins as physics says -----------------------------
// A tap pointing down (circle, plug) 0.85 box above the floor of a tall tank:
// the stream falls freely, its speed at a depth z below the opening is
// sqrt(v0^2 + 2 g z) and its cross-section Q / that.  Tap-like Froude number
// v0 / sqrt(g D) = 3.5 (D = box / 12, v0 = 3.5 sqrt(g D)); measured over
// 0.25-0.4 s (x sqrt S) in slabs 1/24 of the box thick at z = 0.2, 0.4 and
// 0.6 box: the speed; the area from the particle count (count x particle
// volume / slab thickness: mass conservation, so it tests the speed and the
// particle density) and from the particles' spread (2 pi r_rms^2 for a
// uniform disk: tests that the projection lets the stream contract).
// The opening holds the stream at v0 while gravity acts on the cells below:
// the first cell layer can only contract, not speed up, until the
// projection has turned the stretching into a lateral inflow, so the stream
// loses up to about one cell of fall, v^2 short by 2 g dx (numerical, of
// first order in the cell size).  The speed tolerance is 1 % plus that
// term, g dx / v^2.  INFO: the same at Froude number 0.78 (D = box / 6,
// v0 = 1 m/s), where a velocity-prescribed exit plane sets up a strong
// suction below it (a real nozzle exit would change its profile instead).
void emitterFallingStream(const Options& opt, int n, bool lowFroude) {
    const bool gpu = opt.backend != "cpu";
    const float S = opt.boxSize, ts = std::sqrt(S);
    auto sim = emitterSim(opt, n / 2, n, n / 2, S, gpu, 0.01f * ts, false, true);
    const float h = sim->dx;
    const double g = std::fabs((double)sim->params.gravity);
    MACWater3D::EmitterSpec e;
    const MACWater3D::Vec3 o = sim->tankOrigin();
    e.center = {0.25f * S - o.x, 0.85f * S - o.y, 0.25f * S - o.z};
    e.direction = {0.0f, -1.0f, 0.0f};
    const double D = lowFroude ? (1.0 / 6.0) * S : (1.0 / 12.0) * S;
    e.diameter = emitterBreak("diameter_as_radius") ? (float)(0.5 * D) : (float)D;
    const double v0 = lowFroude ? 1.0 * ts : 3.5 * std::sqrt(g * D);
    const double A0 = 0.25 * kPi * D * D, Q = v0 * A0;
    e.flowRate = (float)Q;
    sim->addEmitter(e);
    const double zs[3] = {0.2 * S, 0.4 * S, 0.6 * S};
    const double slab = S / 24.0;
    double cnt[3] = {0, 0, 0}, sv[3] = {0, 0, 0}, sr2[3] = {0, 0, 0};
    int samples = 0;
    const double tA = 0.25 * ts, tB = 0.4 * ts;
    double t = 0.0;
    while (t < tB) {
        t += unitsStep(*sim, 0.01f * ts, 0.9f);
        if (t < tA) continue;
        sim->syncHostParticles();
        const MACWater3D::EmitterReport rep = sim->emitterReport(0);
        // The emitting faces lie openingOffset behind the opening, i.e. above it.
        const double cx = e.center.x + o.x, cy = e.center.y + o.y + rep.openingOffset, cz = e.center.z + o.z;
        for (const MACWater3D::Particle& p : sim->particles) {
            const double z = cy - p.y;
            for (int q = 0; q < 3; ++q) {
                if (std::fabs(z - zs[q]) > 0.5 * slab) continue;
                const double rx = p.x - cx, rz = p.z - cz;
                if (rx * rx + rz * rz > D * D) continue;   // the stream, not a splash
                cnt[q] += 1.0; sv[q] += -p.v; sr2[q] += rx * rx + rz * rz;
            }
        }
        ++samples;
    }
    const double Vp = sim->particleVolume();
    const std::string where = " (circle " + fmt(0.5 * D / h, 3) + " cells per radius at the exit, Froude " +
                              fmt(v0 / std::sqrt(g * D), 3) + ", " + (gpu ? "gpu" : "cpu") + ")";
    for (int q = 0; q < 3; ++q) {
        const double vTheory = emitterBreak("no_gravity_theory") ? v0 : std::sqrt(v0 * v0 + 2.0 * g * zs[q]);
        const double aTheory = Q / vTheory;
        const double speed = cnt[q] > 0.0 ? sv[q] / cnt[q] : kNaN;
        const double aCount = cnt[q] * Vp / (slab * samples);
        const double aSpread = cnt[q] > 0.0 ? 2.0 * kPi * sr2[q] / cnt[q] : kNaN;
        const std::string zTag = std::string(lowFroude ? "lowfr_" : "") + "z" + fmt(zs[q] / S, 2) + "_n" + std::to_string(n);
        const double rCells = std::sqrt(aTheory / kPi) / h;
        const double exitTerm = 100.0 * g * h / (vTheory * vTheory);   // one cell of lost fall, in per cent of the speed
        if (lowFroude) {
            addInfoRow("emitter_fall_speed_" + zTag, "mean speed of the falling stream " + fmt(zs[q] / S, 2) + " box below the opening over sqrt(v0^2 + 2 g z)" + where,
                       speed / vTheory, 1.0, "1", "low Froude number: suction below a velocity-prescribed exit (see the source)");
            continue;
        }
        addUnitRow("emitter_fall_speed_" + zTag, "mean speed of the falling stream " + fmt(zs[q] / S, 2) + " box below the opening over sqrt(v0^2 + 2 g z)" + where,
                   speed / vTheory, 1.0, 1.0 + exitTerm, true, "1",
                   "tolerance 1 % + one cell of lost fall at the exit, g dx / v^2 = " + fmt(exitTerm, 3) + " %");
        addUnitRow("emitter_fall_area_count_" + zTag, "cross-section from the particle count over Q / sqrt(v0^2 + 2 g z)" + where,
                   aCount / aTheory, 1.0, 3.0 + exitTerm, true, "1",
                   "tolerance 3 % slab count noise over " + std::to_string(samples) + " steps + the exit term");
        const double tolSpread = 100.0 * 2.0 * 0.25 / std::max(1.0, rCells);
        addUnitRow("emitter_fall_area_spread_" + zTag, "cross-section from the particles' spread, 2 pi r_rms^2, over Q / sqrt(v0^2 + 2 g z)" + where,
                   aSpread / aTheory, 1.0, tolSpread, true, "1",
                   "radius there " + fmt(rCells, 3) + " cells; tolerance 2 x a quarter cell of the radius (" + fmt(tolSpread, 3) + " %)");
    }
}

// --- E4. submerged jet: the inflow boundary ---------------------------------
// The horizontal plug jet of E1 under the surface of a still pool (gravity
// on, single phase): the pump keeps pushing Q.  With the inflow boundary the
// source makes room and the jet leaves at U; without it (INFO) the new
// particles are packed into full cells and the projection holds the exit.
// Mean speed of the liquid within 0.7 R of the axis, 1-3 cells downstream,
// over 0.15-0.25 s (x sqrt S).
void emitterSubmerged(const Options& opt, int n, bool bc, bool scored) {
    const bool gpu = opt.backend != "cpu";
    const float S = opt.boxSize, ts = std::sqrt(S);
    auto sim = emitterSim(opt, n, n / 2, n / 2, S, gpu, 0.01f * ts, false, true);
    const float h = sim->dx;
    std::vector<MACWater3D::Vec3> pos, vel;
    water3d_scenes::seedTiltedPool(*sim, pos, vel, 0.8f, 0.0f);
    unitsSeed(*sim, pos, vel);
    MACWater3D::EmitterSpec e;
    const MACWater3D::Vec3 o = sim->tankOrigin();
    e.center = {0.10f * S - o.x, 0.2f * S - o.y, 0.25f * S - o.z};
    e.direction = {1.0f, 0.0f, 0.0f};
    const double D = (1.0 / 6.0) * S;
    e.diameter = (float)D;
    const double U = 1.0 * ts;
    e.flowRate = (float)(U * 0.25 * kPi * D * D);
    e.inflowBoundary = bc && !emitterBreak("no_bc");
    sim->addEmitter(e);
    const double R = 0.5 * D;
    double t = 0.0, su = 0.0, nS = 0.0;
    const double tA = 0.15 * ts, tB = 0.25 * ts;
    while (t < tB) {
        t += unitsStep(*sim, 0.01f * ts, 0.9f);
        if (t < tA) continue;
        const MACWater3D::EmitterReport rep = sim->emitterReport(0);
        const JetSlabs sl = sampleJet(*sim, e, rep.openingOffset, h, 3, 0.7 * R, 0.0, false);
        for (int k = 1; k < 3; ++k) { su += sl.su[k]; nS += sl.n[k]; }
    }
    const std::string id = std::string("emitter_submerged_exit_speed_") + (bc ? "bc" : "no_bc") + "_n" + std::to_string(n);
    const std::string what = std::string("mean speed of the liquid within 0.7 R, 1-3 cells downstream of a nozzle under water, over U, inflow boundary ") +
                             (bc ? "on" : "off") + " (" + fmt(R / h, 3) + " cells per radius, " + (gpu ? "gpu" : "cpu") + ")";
    const double ratio = nS > 0.0 ? (su / nS) / U : kNaN;
    if (scored) addUnitRow(id, what, ratio, 1.0, 5.0, true, "1", "tolerance 5 %: the jet mixes with the pool at its edge (0.7 R sample)");
    else addInfoRow(id, what, ratio, 1.0, "1", "without the inflow boundary the pool holds the stream back at the exit");
}

// --- E5. no pulsing -----------------------------------------------------------
// The falling stream of E3 with the solver's step rule (the step changes from
// step to step): the volume delivered per step is Q dt to within one
// particle (max |N - Q dt / V_p| over the steps, in particles), and INFO the
// spread of the volume flux through a plane 0.05 box below the opening.
void emitterPulsing(const Options& opt) {
    const bool gpu = opt.backend != "cpu";
    const float S = opt.boxSize, ts = std::sqrt(S);
    const int n = 48;
    auto sim = emitterSim(opt, n / 2, n, n / 2, S, gpu, 0.01f * ts, false, true);
    MACWater3D::EmitterSpec e;
    const MACWater3D::Vec3 o = sim->tankOrigin();
    e.center = {0.25f * S - o.x, 0.85f * S - o.y, 0.25f * S - o.z};
    e.direction = {0.0f, -1.0f, 0.0f};
    e.diameter = (float)((1.0 / 6.0) * S);
    const double Q = 1.0 * ts * MACWater3D::emitterArea(e);
    e.flowRate = (float)Q;
    sim->addEmitter(e);
    const double Vp = sim->particleVolume();
    double worst = 0.0, t = 0.0, dtMin = 1e30, dtMax = 0.0;
    int steps = 0;
    std::vector<double> flux;
    const double plane = 0.05 * S, thick = S / 48.0;
    while (t < 0.4 * ts) {
        const bool pulse = emitterBreak("pulse");
        if (pulse) {
            MACWater3D::EmitterSpec p = e;
            p.enabled = (steps % 2) == 0;
            p.flowRate = (float)(2.0 * Q);
            sim->setEmitter(0, p);
        }
        const float dtStep = unitsStep(*sim, 0.01f * ts, 0.9f);
        t += dtStep;
        ++steps;
        dtMin = std::min(dtMin, (double)dtStep);
        dtMax = std::max(dtMax, (double)dtStep);
        const MACWater3D::EmitterReport rep = sim->emitterReport(0);
        const double want = Q * dtStep / Vp;
        worst = std::max(worst, std::fabs((double)rep.particlesLastStep - want));
        if (t > 0.2 * ts) {
            sim->syncHostParticles();
            const double cy = e.center.y + o.y - rep.openingOffset;
            double f = 0.0;
            for (const MACWater3D::Particle& p : sim->particles) {
                if (std::fabs((cy - p.y) - plane) <= 0.5 * thick) f += -p.v * Vp / thick;
            }
            flux.push_back(f);
        }
    }
    double mean = 0.0, var = 0.0;
    for (double f : flux) mean += f;
    mean /= std::max<std::size_t>(1, flux.size());
    for (double f : flux) var += (f - mean) * (f - mean);
    var /= std::max<std::size_t>(1, flux.size());
    addUnitRow("emitter_step_volume_max_dev", "largest |particles emitted in a step - Q dt / particle volume| over " + std::to_string(steps) +
               " steps of " + fmt(1000.0 * dtMin, 3) + "-" + fmt(1000.0 * dtMax, 3) + " ms (" + (gpu ? "gpu" : "cpu") + ")",
               worst, 0.0, 1.0, false, "particles", "tolerance: the rounding of one particle");
    addInfoRow("emitter_plane_flux_spread", "std / mean of the volume flux through a plane 0.05 box below the opening, per step",
               mean > 0.0 ? std::sqrt(var) / mean : kNaN, 0.0, "1",
               "mean " + fmt(mean / Q, 4) + " Q over " + std::to_string(flux.size()) + " steps (particle-count noise of a one-cell slab)");
}

// --- E6. the poured volume, measured by the floor pressure ------------------
// A tap (0.2 box across, 2 m/s x sqrt S) pours into the empty tank of
// 32 x 48 x 32 cells for 1.5 s (x sqrt S).  The pool sloshes for a long time
// (water hardly damps it): one snapshot of the floor pressure swings by
// +-5-10 %, so the floor force is averaged over 3-6 s (x sqrt S), every step
// weighted by its length.  On average the floor carries the weight: the mean
// floor pressure x the floor area / (rho g) is the liquid's volume, up to
// the change of the pool's vertical momentum over the window, at most
// 2 m v_rms, i.e. a relative error of 2 v_rms / (g T) (the tolerance, with
// the largest RMS speed of the window).  Against Q t_on, and the particle
// count x particle volume against the same.
void emitterPoolVolume(const Options& opt) {
    const bool gpu = opt.backend != "cpu";
    const float S = opt.boxSize, ts = std::sqrt(S);
    auto sim = emitterSim(opt, 32, 48, 32, S, gpu, 0.01f * ts, false, true);
    const float h = sim->dx;
    MACWater3D::EmitterSpec e;
    const MACWater3D::Vec3 tank = sim->tankInterior();
    e.center = {0.5f * tank.x, 0.85f * tank.y, 0.5f * tank.z};
    e.direction = {0.0f, -1.0f, 0.0f};
    e.diameter = 0.2f * S;
    const double tOn = 1.5 * ts;
    e.flowRate = (float)(2.0 * ts * MACWater3D::emitterArea(e));
    e.stopTime = (float)tOn;
    sim->addEmitter(e);
    const double tA = 3.0 * ts, tB = 6.0 * ts;
    double t = 0.0, sumP = 0.0, sumT = 0.0, rmsMax = 0.0;
    while (t < tB) {
        const float dtStep = unitsStep(*sim, 0.01f * ts, 0.9f);
        t += dtStep;
        if (t < tA) continue;
        sumP += floorPressurePa(*sim, true) * dtStep;
        sumT += dtStep;
        rmsMax = std::max(rmsMax, (double)sim->stats().rmsParticleSpeed);
    }
    const double g = std::fabs((double)sim->params.gravity), rho = sim->params.liquidDensity;
    const double depth = (sumP / sumT) / (rho * g);
    const double volume = depth * (double)tank.x * (double)tank.z;
    const MACWater3D::EmitterReport rep = sim->emitterReport(0);
    const double perParticle = emitterBreak("cell_volume") ? (double)h * h * h : sim->particleVolume();
    const double countVolume = liquidCount(*sim) * perParticle;
    const double tol = 100.0 * 2.0 * rmsMax / (g * sumT);
    addUnitRow("emitter_pool_volume_floor_force", "liquid a tap poured in " + fmt(tOn, 4) + " s: mean floor pressure over " + fmt(sumT, 3) +
               " s x floor area / (rho g) (depth " + fmt(depth / h, 4) + " cells), over Q t (" + (gpu ? "gpu" : "cpu") + ")",
               volume, rep.requested, tol, true, "m^3",
               "tolerance: the pool's vertical momentum change over the window, 2 v_rms / (g T), v_rms at most " + fmt(rmsMax, 3) + " m/s");
    addUnitRow("emitter_pool_volume_count", "the same pool from the particle count x particle volume over Q t",
               countVolume, rep.requested, 2.0, true, "m^3", "tolerance 2 %");
}

// --- E7. the target: a tap of 8 mm in a 10 cm tank with 1 mm cells ----------
// Real water in SI, not scaled: tank 0.1 m inside, cells of 1 mm, a round tap
// of 8 mm at 0.05 L/s (U 0.995 m/s, Froude 3.6) 8 cm above the floor, plug
// profile.  Delivered volume over 0.06-0.12 s; the stream's speed and
// cross-section (count) 2 and 4 cm below the opening (tolerances as in E3).
// INFO, GPU only: the same tap with the 1/7 power law (Re ~8000 is a
// turbulent pipe): its sheared profile flattens in the transfers and, with
// its momentum kept, the stream leaves at up to beta U (beta 1.020): the
// speed lies between sqrt(U^2 + 2 g z) and sqrt((beta U)^2 + 2 g z).
void emitterTarget(const Options& opt, bool powerLaw) {
    const bool gpu = opt.backend != "cpu";
    const MACWater3D::TankGrid tg = MACWater3D::gridForTank(0.1f, 0.1f, 0.1f, 0.001f, MACWater3D::Params().borderThickness, false);
    auto sim = unitsSim(tg.nx, tg.ny, tg.nz, tg.dx, gpu, 0.01f, [&](MACWater3D::Params& p) {
        if (opt.emitterCovered >= 0) p.emitterCoveredInflow = (opt.emitterCovered != 0);
    });
    const float h = sim->dx;
    MACWater3D::EmitterSpec e;
    e.center = {0.05f, 0.08f, 0.05f};
    e.direction = {0.0f, -1.0f, 0.0f};
    e.profile = powerLaw ? MACWater3D::EmitterProfile::PowerLaw7 : MACWater3D::EmitterProfile::Plug;
    e.diameter = emitterBreak("diameter_as_radius") ? 0.004f : 0.008f;
    e.flowRate = 0.05e-3f;
    sim->addEmitter(e);
    const double Q = 0.05e-3, A = 0.25 * kPi * 0.008 * 0.008, v0 = Q / A, g = std::fabs((double)sim->params.gravity);
    const double beta = sim->emitterReport(0).momentumFactor;
    const MACWater3D::Vec3 o = sim->tankOrigin();
    double t = 0.0, n0 = kNaN, tStart = 0.0;
    const double zs[2] = {0.02, 0.04}, slab = 0.002;
    double cnt[2] = {0, 0}, sv[2] = {0, 0};
    int samples = 0;
    while (t < 0.12) {
        if (!std::isfinite(n0) && t >= 0.06) { n0 = (double)liquidCount(*sim); tStart = t; }
        t += unitsStep(*sim, 0.01f, 0.9f);
        if (t < 0.07) continue;
        sim->syncHostParticles();
        const double cy = e.center.y + o.y + sim->emitterReport(0).openingOffset;
        const double cx = e.center.x + o.x, cz = e.center.z + o.z;
        for (const MACWater3D::Particle& p : sim->particles) {
            const double z = cy - p.y;
            const double rx = p.x - cx, rz = p.z - cz;
            if (rx * rx + rz * rz > 0.008 * 0.008) continue;
            for (int q = 0; q < 2; ++q) if (std::fabs(z - zs[q]) <= 0.5 * slab) { cnt[q] += 1.0; sv[q] += -p.v; }
        }
        ++samples;
    }
    const double perParticle = emitterBreak("cell_volume") ? (double)h * h * h : sim->particleVolume();
    const double delivered = ((double)liquidCount(*sim) - n0) * perParticle;
    const MACWater3D::EmitterReport rep = sim->emitterReport(0);
    const std::string where = std::string(" (tank 0.1 m, cell 1 mm, tap 8 mm, 0.05 L/s, ") + (powerLaw ? "power law 1/7, " : "plug, ") +
                              (gpu ? "gpu" : "cpu") + ")";
    const std::string tag = powerLaw ? "_power7" : "";
    if (!powerLaw) {
        addUnitRow("emitter_target_volume", "liquid the tap adds in " + fmt(t - tStart, 4) + " s, over Q t" + where,
                   1000.0 * delivered, 1000.0 * Q * (t - tStart), 2.0, true, "L",
                   "Reynolds " + fmt(v0 * 0.008 / 1.0e-6, 5) + ", Froude " + fmt(v0 / std::sqrt(g * 0.008), 3) + ", " + fmt(0.008 / h, 3) +
                   " cells across, blocked " + fmt(1000.0 * rep.blocked, 3) + " L");
    }
    for (int q = 0; q < 2; ++q) {
        const double vTheory = emitterBreak("no_gravity_theory") ? v0 : std::sqrt(v0 * v0 + 2.0 * g * zs[q]);
        const double speed = cnt[q] > 0.0 ? sv[q] / cnt[q] : kNaN;
        const double area = cnt[q] * sim->particleVolume() / (slab * samples);
        const std::string zTag = fmt(100.0 * zs[q], 2) + "cm";
        const double exitTerm = 100.0 * g * h / (vTheory * vTheory);
        if (powerLaw) {
            const double vRelaxed = std::sqrt(beta * beta * v0 * v0 + 2.0 * g * zs[q]);
            addInfoRow("emitter_target_fall_speed" + tag + "_" + zTag, "mean speed " + zTag + " below the tap over sqrt(U^2 + 2 g z)" + where,
                       speed / vTheory, 1.0, "1", "a fully flattened profile (momentum kept) gives " + fmt(vRelaxed / vTheory, 4));
            continue;
        }
        addUnitRow("emitter_target_fall_speed_" + zTag, "mean speed of the stream " + zTag + " below the tap over sqrt(v0^2 + 2 g z)" + where,
                   speed / vTheory, 1.0, 1.0 + exitTerm, true, "1", "tolerance 1 % + one cell of lost fall, g dx / v^2 = " + fmt(exitTerm, 3) + " %",
                   coveredInflowKnownFail(*sim));
        addUnitRow("emitter_target_fall_area_" + zTag, "cross-section from the particle count " + zTag + " below the tap over Q / sqrt(v0^2 + 2 g z)" + where,
                   area / (Q / vTheory), 1.0, 3.0 + exitTerm, true, "1", "tolerance 3 % slab count noise over " + std::to_string(samples) + " steps + the exit term");
    }
}

// --- E8. exact box scaling (CPU) --------------------------------------------
// The jet of E1 (circle, parabolic) for 0.2 s on the CPU at the box of this
// run and at a quarter of it: in dynamic similarity every particle count and
// every scaled speed repeats to the last digit (S x 1/4 is exact in binary).
void emitterScale(const Options& opt) {
    double ratio[2] = {kNaN, kNaN}, speed[2] = {kNaN, kNaN};
    for (int c = 0; c < 2; ++c) {
        const float S = opt.boxSize * (c == 0 ? 1.0f : 0.25f), ts = std::sqrt(S);
        auto sim = emitterSim(opt, 32, 16, 16, S, false, 0.01f * ts, false, true);
        MACWater3D::EmitterSpec e;
        const MACWater3D::Vec3 o = sim->tankOrigin();
        e.center = {0.15f * S - o.x, 0.25f * S - o.y, 0.25f * S - o.z};
        e.direction = {1.0f, 0.0f, 0.0f};
        e.profile = MACWater3D::EmitterProfile::Parabolic;
        e.diameter = 0.1875f * S;
        const float flowScale = (emitterBreak("unscaled_flow") && c == 1) ? 1.0f : 1.0f;
        e.flowRate = (float)(1.0 * ts * MACWater3D::emitterArea(e)) * flowScale;
        if (emitterBreak("unscaled_flow") && c == 1) e.flowRate = (float)(1.0 * std::sqrt(opt.boxSize) * MACWater3D::emitterArea(e));
        sim->addEmitter(e);
        double t = 0.0;
        while (t < 0.2 * ts - 1.0e-9) t += unitsStep(*sim, 0.01f * ts, 0.9f);
        sim->syncHostParticles();
        double su = 0.0;
        for (const MACWater3D::Particle& p : sim->particles) su += p.u;
        ratio[c] = (double)sim->particles.size();
        speed[c] = su / std::max<std::size_t>(1, sim->particles.size()) / ts;
    }
    addUnitRow("emitter_scale_particles_box_vs_quarter", "particles after 0.2 s (x sqrt S), CPU, box " + fmt(opt.boxSize, 4) +
               " m vs a quarter of it: difference", ratio[0] - ratio[1], 0.0, 0.0, false, "particles", "exact similarity (row 2)");
    addUnitRow("emitter_scale_speed_box_vs_quarter", "mean particle speed along x over sqrt(S), the same two runs: difference",
               speed[0] - speed[1], 0.0, 0.0, false, "m/s", "exact similarity");
}

// --- E9. a tilted nozzle --------------------------------------------------------
// A plug jet along d = (0.48, 0.6, 0.64) (no axis is parallel to it), gravity
// off, a circle 1/8 of the box across from a quarter of the box's diagonal:
// it leaves through a staircase of cell faces.  Delivered volume against Q t
// over 0.1-0.3 s (x sqrt S); mean speed along d 2-4 cells downstream against
// U; the mean velocity's direction against d (1 - cos of the angle).
void emitterTilted(const Options& opt) {
    const bool gpu = opt.backend != "cpu";
    const float S = opt.boxSize, ts = std::sqrt(S);
    const int n = 64;
    auto sim = emitterSim(opt, n, n, n, S, gpu, 0.01f * ts, false, false);
    const float h = sim->dx;
    MACWater3D::EmitterSpec e;
    const MACWater3D::Vec3 o = sim->tankOrigin();
    e.center = {0.25f * S - o.x, 0.25f * S - o.y, 0.25f * S - o.z};
    e.direction = {0.48f, 0.6f, 0.64f};
    const double D = 0.125 * S;
    e.diameter = emitterBreak("diameter_as_radius") ? (float)(0.5 * D) : (float)D;
    const double U = 1.0 * ts, Q = U * 0.25 * kPi * D * D;
    e.flowRate = (float)Q;
    sim->addEmitter(e);
    const double perParticle = emitterBreak("cell_volume") ? (double)h * h * h : sim->particleVolume();
    double t = 0.0, v0 = kNaN, tStart = 0.0, su = 0.0, nS = 0.0;
    double mean[3] = {0.0, 0.0, 0.0};
    const MACWater3D::Vec3 d = unitDir(e);
    while (t < 0.3 * ts) {
        if (!std::isfinite(v0) && t >= 0.1 * ts) { v0 = liquidCount(*sim) * perParticle; tStart = t; }
        t += unitsStep(*sim, 0.01f * ts, 0.9f);
        if (t < 0.2 * ts) continue;
        const MACWater3D::EmitterReport rep = sim->emitterReport(0);
        const JetSlabs sl = sampleJet(*sim, e, rep.openingOffset, h, 5, 0.7 * 0.5 * D, 0.0, false);
        for (int k = 2; k < 5; ++k) { su += sl.su[k]; nS += sl.n[k]; }
        const MACWater3D::Vec3 oc{e.center.x + o.x, e.center.y + o.y, e.center.z + o.z};
        for (const MACWater3D::Particle& p : sim->particles) {
            const double rx = p.x - oc.x, ry = p.y - oc.y, rz = p.z - oc.z;
            const double s = rx * d.x + ry * d.y + rz * d.z + rep.openingOffset;
            if (s < 2.0 * h || s > 5.0 * h) continue;
            mean[0] += p.u; mean[1] += p.v; mean[2] += p.w;
        }
    }
    const double v1 = liquidCount(*sim) * perParticle;
    const MACWater3D::EmitterReport rep = sim->emitterReport(0);
    const double mn = std::sqrt(mean[0] * mean[0] + mean[1] * mean[1] + mean[2] * mean[2]);
    const double cosAngle = mn > 0.0 ? (mean[0] * d.x + mean[1] * d.y + mean[2] * d.z) / mn : kNaN;
    const std::string where = " (direction 0.48 0.6 0.64, " + std::to_string(rep.faces) + " staircase faces, " +
                              fmt(0.5 * D / h, 3) + " cells per radius, " + (gpu ? "gpu" : "cpu") + ")";
    addUnitRow("emitter_tilted_volume", "liquid a tilted nozzle adds in " + fmt(t - tStart, 4) + " s, over Q t" + where,
               v1 - v0, Q * (t - tStart), 2.0, true, "m^3",
               "blocked since the start " + fmt(100.0 * rep.blocked / std::max(1.0e-30, rep.requested), 4) +
               " % of the requested (particles that would land in the nozzle body); tolerance 2 %");
    addUnitRow("emitter_tilted_exit_speed", "mean speed along d of the stream within 0.7 R, 2-5 cells downstream, over U" + where,
               nS > 0.0 ? (su / nS) / U : kNaN, 1.0, 2.0, true, "1",
               "tolerance 2 %: the staircase leaves up to one cell behind the plane; the plug jet keeps its speed");
    addUnitRow("emitter_tilted_direction", "1 - cos(angle between the stream's mean velocity 2-5 cells downstream and d)" + where,
               1.0 - cosAngle, 0.0, 1.0e-3, false, "1", "tolerance 1e-3 (2.6 degrees)");
}

// --- E10. openings the grid cannot carry (2026-11-12 follow-up) -------------
// A horizontal jet (gravity off, empty 48-cell tank, mean speed 1 m/s x
// sqrt S) from round openings of 0.32 cells (the 5 mm tap at 64 cells per
// metre, which built no face at all before) and 1.5 cells: refused
// (EmitterStatus::TooSmall): no body, no face, no particle, everything
// requested (Q t) counted as refused, the units record says too_small.  At
// 2 cells (the minimum) the nozzle emits: delivered = Q t to one particle.
void emitterTooSmall(const Options& opt) {
    const bool gpu = opt.backend != "cpu";
    const float S = opt.boxSize, ts = std::sqrt(S);
    const int n = 48;
    const std::string where = std::string(" (") + (gpu ? "gpu" : "cpu") + ")";
    for (double cells : {0.32, 1.5, 2.0}) {
        auto sim = emitterSim(opt, n, n / 2, n / 2, S, gpu, 0.01f * ts, false, false);
        const float h = sim->dx;
        const double used = (emitterBreak("small_accepted") && cells < 2.0) ? 2.5 : cells;
        MACWater3D::EmitterSpec e;
        const MACWater3D::Vec3 o = sim->tankOrigin();
        e.center = {0.15f * S - o.x, 0.25f * S - o.y + 0.37f * h, 0.25f * S - o.z + 0.21f * h};
        e.direction = {1.0f, 0.0f, 0.0f};
        e.diameter = (float)(used * h * (1.0 + 1.0e-5));
        e.flowRate = 0.0f;
        e.meanSpeed = (float)(1.0 * ts);
        sim->addEmitter(e);
        double t = 0.0;
        const double tEnd = 0.2 * ts;
        while (t < tEnd - 1.0e-9) t += unitsStep(*sim, 0.01f * ts, 0.9f);
        const MACWater3D::EmitterReport r = sim->emitterReport(0);
        const double Q = MACWater3D::emitterFlowRate(e);
        const std::string tag = (cells < 1.0 ? std::string("0.32") : (cells < 2.0 ? std::string("1.5") : std::string("2"))) + "cells";
        const std::string opening = "round opening " + fmt(cells, 3) + " cells across";
        if (cells < 2.0) {
            const std::string record = sim->unitsRecord();
            addUnitRow("emitter_small_status_" + tag, "status too_small (1) of a " + opening + where,
                       r.status == MACWater3D::EmitterStatus::TooSmall ? 1.0 : 0.0, 1.0, 0.0, false, "1",
                       std::string("status ") + MACWater3D::emitterStatusName(r.status));
            addUnitRow("emitter_small_requested_" + tag, "requested / (Q t) of the refused " + opening + where,
                       r.requested / (Q * t), 1.0, 1.0e-4, true, "1", "what was asked for is still requested");
            addUnitRow("emitter_small_refused_" + tag, "refused / requested of the refused " + opening + where,
                       r.requested > 0.0 ? r.refused / r.requested : kNaN, 1.0, 1.0e-4, true, "1");
            addUnitRow("emitter_small_particles_" + tag, "particles created + body cells + faces of the refused " + opening + where,
                       (double)r.particlesTotal + r.bodyCellCount + r.faces, 0.0, 0.0, false, "1");
            addUnitRow("emitter_small_record_" + tag, "units record line emitter0_status = too_small (1)" + where,
                       record.find("emitter0_status = too_small") != std::string::npos ? 1.0 : 0.0, 1.0, 0.0, false, "1");
        } else {
            addUnitRow("emitter_small_status_" + tag, "status ok (1) of a " + opening + " (the minimum)" + where,
                       r.status == MACWater3D::EmitterStatus::Ok ? 1.0 : 0.0, 1.0, 0.0, false, "1",
                       std::string("status ") + MACWater3D::emitterStatusName(r.status));
            addUnitRow("emitter_small_delivered_" + tag, "delivered / (Q t) of a " + opening + where,
                       r.delivered / (Q * t), 1.0, 100.0 * sim->particleVolume() / (Q * t), true, "1", "tolerance one particle");
        }
    }
}

// --- E11. streams faster than a cell per step --------------------------------
// (a) The tools' step rule (cap 10 ms x sqrt S, cfl 0.9, floor 2 %): a
// horizontal plug jet of 4 m/s (x sqrt S) through 4 cells, empty 48-cell
// tank, gravity off: the nozzle's first step already keeps the stream at 0.9
// cells per step (timeStepLimits: binding "nozzle stream"; the flow has no
// speed yet), the exit speed (1-3 cells downstream) is U and delivered = Q t.
// (b) A fixed step (cfl 0) with a plug stream of 2 cells per step through 8
// cells: clamped to one cell per step (status speed_limited, applied mean
// speed dx / dt), the exit speed is the applied one, half the volume is
// refused, requested = delivered + blocked + refused + carry.
void emitterFast(const Options& opt) {
    const bool gpu = opt.backend != "cpu";
    const float S = opt.boxSize, ts = std::sqrt(S);
    const int n = 48;
    const std::string where = std::string(" (") + (gpu ? "gpu" : "cpu") + ")";
    {
        auto sim = emitterSim(opt, n, n / 2, n / 2, S, gpu, 0.01f * ts, false, false);
        const float h = sim->dx;
        MACWater3D::EmitterSpec e;
        const MACWater3D::Vec3 o = sim->tankOrigin();
        e.center = {0.1f * S - o.x, 0.25f * S - o.y + 0.37f * h, 0.25f * S - o.z + 0.21f * h};
        e.direction = {1.0f, 0.0f, 0.0f};
        e.diameter = 4.0f * h;
        const double U = 4.0 * ts;
        e.flowRate = 0.0f;
        e.meanSpeed = (float)U;
        sim->addEmitter(e);
        double t = 0.0, firstCells = -1.0, su = 0.0, nS = 0.0;
        int steps = 0, bound = 0;
        const double tA = 0.05 * ts, tB = 0.1 * ts;
        const float cap = 0.01f * ts;
        while (t < tB) {
            float dtStep = cap;
            if (emitterBreak("old_step_rule")) {
                const float ms = sim->stats().maxSpeed;
                dtStep = std::max(0.02f * cap, std::min(cap, 0.9f * h / std::max(ms, 1.0e-6f)));
            } else {
                const MACWater3D::TimeStepLimits lim = sim->timeStepLimits(cap, 0.9f, sim->stats().maxSpeed, 0.02f * cap);
                if (lim.binding == MACWater3D::StepLimit::Emitter) ++bound;
                dtStep = lim.dt;
            }
            sim->setDt(dtStep);
            sim->step();
            ++steps;
            if (firstCells < 0.0) firstCells = U * dtStep / h;   // plug: the peak is the mean
            t += dtStep;
            if (t < tA) continue;
            const MACWater3D::EmitterReport rep = sim->emitterReport(0);
            const JetSlabs sl = sampleJet(*sim, e, rep.openingOffset, h, 3, 1.4 * h, 0.0, false);
            for (int k = 1; k < 3; ++k) { su += sl.su[k]; nS += sl.n[k]; }
        }
        const MACWater3D::EmitterReport r = sim->emitterReport(0);
        addUnitRow("emitter_fast_first_step_cells", "cells a stream opened at t = 0 crosses in its first step (4 m/s, 4 cells, tools' rule)" + where,
                   firstCells, 0.9, 1.0e-3, false, "cells", "the step rule sees the nozzle before the flow has any speed (0.9 = cfl)");
        addUnitRow("emitter_fast_exit_speed", "mean speed 1-3 cells downstream of that stream over U" + where,
                   nS > 0.0 ? (su / nS) / U : kNaN, 1.0, 2.0, true, "1", "tolerance 2 %", coveredInflowKnownFail(*sim));
        addUnitRow("emitter_fast_delivered", "delivered / requested of that stream" + where,
                   r.requested > 0.0 ? r.delivered / r.requested : kNaN, 1.0, 100.0 * sim->particleVolume() / std::max(1.0e-30, r.requested), true, "1",
                   std::string("tolerance one particle; status ") + MACWater3D::emitterStatusName(r.status));
        addInfoRow("emitter_fast_steps_set_by_stream", "share of the steps the nozzle stream set (binding nozzle stream)" + where,
                   steps > 0 ? (double)bound / steps : kNaN, 1.0, "1");
    }
    {
        const float dt = 0.005f * ts;
        auto sim = emitterSim(opt, n, n / 2, n / 2, S, gpu, dt, false, false);
        const float h = sim->dx;
        MACWater3D::EmitterSpec e;
        const MACWater3D::Vec3 o = sim->tankOrigin();
        e.center = {0.1f * S - o.x, 0.25f * S - o.y + 0.37f * h, 0.25f * S - o.z + 0.21f * h};
        e.direction = {1.0f, 0.0f, 0.0f};
        e.diameter = 8.0f * h;
        const double U = 2.0 * (double)h / (double)dt;
        e.flowRate = 0.0f;
        e.meanSpeed = (float)U;
        sim->addEmitter(e);
        double t = 0.0, su = 0.0, nS = 0.0;
        const double tA = 0.06 * ts, tB = 0.12 * ts;
        while (t < tB) {
            t += unitsStep(*sim, dt, 0.0f);
            if (t < tA) continue;
            const MACWater3D::EmitterReport rep = sim->emitterReport(0);
            const JetSlabs sl = sampleJet(*sim, e, rep.openingOffset, h, 3, 0.7 * 4.0 * h, 0.0, false);
            for (int k = 1; k < 3; ++k) { su += sl.su[k]; nS += sl.n[k]; }
        }
        const MACWater3D::EmitterReport r = sim->emitterReport(0);
        const double limit = (double)h / (double)dt;
        const double ref = emitterBreak("clamp_ignored") ? U : r.appliedMeanSpeed;
        addUnitRow("emitter_fast_clamp_status", "status speed_limited (1) of a stream of 2 cells per step at a fixed step" + where,
                   r.status == MACWater3D::EmitterStatus::SpeedLimited ? 1.0 : 0.0, 1.0, 0.0, false, "1",
                   std::string("status ") + MACWater3D::emitterStatusName(r.status));
        addUnitRow("emitter_fast_clamp_applied_speed", "applied mean speed / (dx / dt)" + where, r.appliedMeanSpeed / limit, 1.0, 1.0e-3, true, "1");
        addUnitRow("emitter_fast_clamp_exit_speed", "mean speed 1-3 cells downstream / applied mean speed" + where,
                   nS > 0.0 && ref > 0.0 ? (su / nS) / ref : kNaN, 1.0, 3.0, true, "1", "tolerance 3 % (one cell per step: 0.99 U measured)");
        addUnitRow("emitter_fast_clamp_refused", "refused / requested (half the speed: half the volume)" + where,
                   r.requested > 0.0 ? r.refused / r.requested : kNaN, 0.5, 1.0e-3, true, "1");
        addUnitRow("emitter_fast_clamp_balance", "(delivered + blocked + refused + carry) / requested" + where,
                   r.requested > 0.0 ? (r.delivered + r.blocked + r.refused + r.carry) / r.requested : kNaN, 1.0, 1.0e-4, true, "1");
    }
}

// --- E12. a nozzle body moved through a pool ---------------------------------
// A pool half the height of a 48 x 48 x 32 tank, a closed nozzle (body only,
// 8 cells across, 2 deep) under water, moved 10 times by 1 cell and 10 times
// by 3 cells (one move every 50 ms x sqrt S, 5 ms steps), then removed; then a
// body 12 cells across and 6 deep placed in the pool and removed.  Single- and
// two-phase.  No liquid is lost (count before = after, desiredMass = count,
// nothing removed for want of room), and the moves do not start a collapse:
// the fastest particle stays under twice the body's mean speed for 1-cell
// moves (2 V, V = dx / 50 ms: a body moved through still water drives the
// flow around it at up to about 2 V), during the moves and after the removal.
// Before 2026-11-12 the cells a body left were voids under water (3-11 m/s
// after moves of such a body at 64^3) and a body more than 4 cells deep lost
// the liquid deeper than 2 cells inside it.
void emitterBodyMoves(const Options& opt, bool twoPhase) {
    const bool gpu = opt.backend != "cpu";
    const float S = opt.boxSize, ts = std::sqrt(S);
    const float dt = 0.005f * ts;
    auto sim = emitterSim(opt, 48, 48, 32, S, gpu, dt, false, true);
    const float h = sim->dx;
    std::vector<MACWater3D::Vec3> pos, vel;
    water3d_scenes::seedTiltedPool(*sim, pos, vel, 0.5f, 0.0f);
    unitsSeed(*sim, pos, vel);
    if (twoPhase) {
        MACWater3D::Params p = sim->params;
        p.twoPhase = true;
        const long long want = 48LL * 48 * 32 * std::max(1, p.particlesPerCell) * 3 / 2 + 262144;
        if ((long long)p.maxParticles < want) p.maxParticles = (int)want;
        sim->setParams(p);
    }
    for (int s = 0; s < 4; ++s) { sim->setDt(dt); sim->step(); }
    const int count0 = liquidCount(*sim);
    const std::string mode = twoPhase ? "two" : "single";
    const std::string where = std::string(" (") + mode + "-phase, " + (gpu ? "gpu" : "cpu") + ")";
    const MACWater3D::Vec3 tank = sim->tankInterior();
    MACWater3D::EmitterSpec e;
    e.center = {0.3f * tank.x, 0.25f * tank.y, 0.5f * tank.z};
    e.direction = {1.0f, 0.0f, 0.0f};
    e.diameter = 8.0f * h;
    e.flowRate = 0.0f;
    e.meanSpeed = 0.5f * ts;
    e.enabled = emitterBreak("drop_delivered");
    sim->addEmitter(e);
    double maxMoves = 0.0, maxRemoval = 0.0, maxThickIn = 0.0, maxThickOut = 0.0;
    auto run = [&](int steps, double& maxSpeed) {
        for (int s = 0; s < steps; ++s) { sim->setDt(dt); sim->step(); maxSpeed = std::max(maxSpeed, (double)sim->stats().maxSpeed); }
    };
    sim->refreshEmitters();
    run(10, maxMoves);
    for (int m = 0; m < 20; ++m) {
        e.center.x += (m < 10 ? 1.0f : -3.0f) * h;
        sim->setEmitter(0, e);
        sim->refreshEmitters();
        run(10, maxMoves);
    }
    sim->removeEmitter(0);
    sim->refreshEmitters();
    run(20, maxRemoval);
    const int count1 = liquidCount(*sim);
    MACWater3D::EmitterSpec thick = e;
    thick.enabled = false;
    thick.diameter = 12.0f * h;
    thick.bodyCells = 6;
    thick.center = {0.5f * tank.x, 0.25f * tank.y, 0.5f * tank.z};
    sim->addEmitter(thick);
    sim->refreshEmitters();
    const int thickCells = sim->emitterReport(0).bodyCellCount;
    const int count2 = liquidCount(*sim);
    run(10, maxThickIn);
    sim->clearEmitters();
    sim->refreshEmitters();
    run(20, maxThickOut);
    const double maxAfter = std::max({maxRemoval, maxThickIn, maxThickOut});
    const int count3 = liquidCount(*sim);
    const MACWater3D::SolidChangeReport& sc = sim->solidChangeReport();
    const double V = (double)h / (0.05 * ts);
    addUnitRow("emitter_body_liquid_change_" + mode, "liquid particles after 20 moves and the removal of a closed nozzle body in a pool, minus before" + where,
               (double)(count1 - count0), 0.0, 0.0, false, "particles");
    addUnitRow("emitter_body_thick_liquid_change_" + mode, "the same for a body 12 cells across and 6 deep (" + std::to_string(thickCells) + " cells) placed, then removed" + where,
               (double)(count3 - count1), 0.0, 0.0, false, "particles", "placed: " + std::to_string(count2 - count1) + " particles");
    addUnitRow("emitter_body_desired_mass_" + mode, "liquid particles minus desiredMass at the end" + where,
               (double)count3 - (double)sim->stats().desiredMass, 0.0, 0.5, false, "particles");
    addUnitRow("emitter_body_removed_" + mode, "liquid removed for want of room over all changes" + where,
               sc.removedTotal / sim->particleVolume(), 0.0, 0.0, false, "particles");
    addUnitRow("emitter_body_max_speed_moves_" + mode, "fastest flow while the body is moved / 2 V (V = 1 cell / 50 ms, pass at <= 1)" + where,
               maxMoves / (2.0 * V), 0.5, 0.5, false, "1", "one-sided bound written as 0.5 +- 0.5; 2 V = " + fmt(2.0 * V, 3) + " m/s");
    addUnitRow("emitter_body_max_speed_removal_" + mode, "fastest flow after the removal, the thick body's placement and its removal / 2 V (pass at <= 1)" + where,
               maxAfter / (2.0 * V), 0.5, 0.5, false, "1",
               "one-sided bound written as 0.5 +- 0.5; m/s: removal " + fmt(maxRemoval, 3) + ", thick placed " + fmt(maxThickIn, 3) +
               ", thick removed " + fmt(maxThickOut, 3) + " (grid's largest face speed)");
    addInfoRow("emitter_body_displaced_" + mode, "liquid moved out of new body cells over all changes (m^3)" + where, sc.displacedTotal, 0.0, "m^3");
    addInfoRow("emitter_body_filled_" + mode, "liquid moved into cells a body left under the liquid (m^3)" + where, sc.filledTotal, 0.0, "m^3");
    if (twoPhase) {
        addInfoRow("emitter_body_levelset_volume_two", "liquid level-set volume / particle volume at the end (no air pocket left behind)" + where,
                   (double)sim->stats().liquidVolume / ((double)count3 * sim->particleVolume()), 1.0, "1");
    }
}

// --- E13. the limit jet ------------------------------------------------------
// The fastest stream a step rule carries without the clamp, through the
// smallest opening the solver accepts (2 cells), falling 0.3 box onto a pool
// 0.4 box deep (48 x 48 x 32 cells) for 0.1 s (x sqrt S), single- and
// two-phase: the viewer's rule (cap 20 ms, cfl 0.9, no floor) at the viewer's
// largest mean speed, 20 m/s (x sqrt S), and the tools' rule (cap 10 ms, cfl
// 0.9, floor 2 % of the cap) at 0.999 x dx / floor (the peak crossing one cell
// per step at the floor: 104 m/s at 1 m).  The exit speed (1-3 cells below
// the opening) is U within 3 %, delivered = requested to one particle (no
// clamp acted), and no blow-up: the liquid's kinetic energy at the end stays
// under what the stream brought (1/2 rho Q U^2 t plus rho Q t g x fall), the
// fastest particle under 1.2 (U + sqrt(2 g fall)).
void emitterLimitJet(const Options& opt, bool tools, bool twoPhase) {
    const bool gpu = opt.backend != "cpu";
    const float S = opt.boxSize, ts = std::sqrt(S);
    const float cap = (tools ? 0.01f : 0.02f) * ts;
    const float floorDt = tools ? 0.02f * cap : 0.0f;
    auto sim = emitterSim(opt, 48, 48, 32, S, gpu, cap, false, true);
    const float h = sim->dx;
    std::vector<MACWater3D::Vec3> pos, vel;
    water3d_scenes::seedTiltedPool(*sim, pos, vel, 0.4f, 0.0f);
    unitsSeed(*sim, pos, vel);
    if (twoPhase) {
        MACWater3D::Params p = sim->params;
        p.twoPhase = true;
        const long long want = 48LL * 48 * 32 * std::max(1, p.particlesPerCell) * 3 / 2 + 2000000;
        if ((long long)p.maxParticles < want) p.maxParticles = (int)want;
        sim->setParams(p);
    }
    const MACWater3D::Vec3 tank = sim->tankInterior();
    MACWater3D::EmitterSpec e;
    e.center = {0.5f * tank.x + 0.37f * h, 0.7f * tank.y, 0.5f * tank.z + 0.21f * h};
    e.direction = {0.0f, -1.0f, 0.0f};
    e.diameter = (float)(2.0 * h * (1.0 + 1.0e-5));
    double U = tools ? 0.999 * (double)h / (double)floorDt : 20.0 * ts;
    if (tools && emitterBreak("limit_beyond")) U *= 2.0;
    e.flowRate = 0.0f;
    e.meanSpeed = (float)U;
    sim->addEmitter(e);
    const int count0 = liquidCount(*sim);
    double t = 0.0, su = 0.0, nS = 0.0, maxSpeed = 0.0, maxLiquid = 0.0;
    const double tEnd = 0.1 * ts, tA = 0.05 * ts;
    int steps = 0;
    auto liquidMax = [&]() {
        sim->syncHostParticles();
        for (const MACWater3D::Particle& p : sim->particles) {
            if (p.phase == MACWater3D::kPhaseAir) continue;
            maxLiquid = std::max(maxLiquid, std::sqrt((double)p.u * p.u + (double)p.v * p.v + (double)p.w * p.w));
        }
    };
    while (t < tEnd && steps < 200000) {
        const MACWater3D::TimeStepLimits lim = sim->timeStepLimits(cap, 0.9f, sim->stats().maxSpeed, floorDt);
        sim->setDt(lim.dt);
        sim->step();
        t += lim.dt;
        ++steps;
        maxSpeed = std::max(maxSpeed, (double)sim->stats().maxSpeed);
        if ((steps % 4) != 0) continue;
        liquidMax();
        if (t < tA) continue;
        const MACWater3D::EmitterReport rep = sim->emitterReport(0);
        const JetSlabs sl = sampleJet(*sim, e, rep.openingOffset, h, 3, 0.7 * h, 0.0, false);
        for (int k = 1; k < 3; ++k) { su += sl.su[k]; nS += sl.n[k]; }
    }
    const MACWater3D::EmitterReport r = sim->emitterReport(0);
    liquidMax();
    double ke = 0.0;
    for (const MACWater3D::Particle& p : sim->particles) {
        if (p.phase == MACWater3D::kPhaseAir) continue;
        ke += 0.5 * sim->particleMass() * ((double)p.u * p.u + (double)p.v * p.v + (double)p.w * p.w);
    }
    const double g = std::fabs((double)sim->params.gravity), rho = sim->params.liquidDensity;
    const double fall = 0.3 * (double)tank.y;
    const double brought = 0.5 * rho * r.delivered * U * U + rho * r.delivered * g * fall;
    const double vMax = U + std::sqrt(2.0 * g * fall);
    const std::string tag = std::string(tools ? "tools" : "viewer") + "_" + (twoPhase ? "two" : "single");
    const std::string where = std::string(" (") + (tools ? "tools' rule" : "viewer's rule") + ", " + (twoPhase ? "two" : "single") + "-phase, U " +
                              fmt(U, 4) + " m/s, " + (gpu ? "gpu" : "cpu") + ")";
    addUnitRow("emitter_limit_exit_speed_" + tag, "mean speed 1-3 cells below a 2-cell opening at the limit speed over U" + where,
               nS > 0.0 ? (su / nS) / U : kNaN, 1.0, 3.0, true, "1", "tolerance 3 %; status " + std::string(MACWater3D::emitterStatusName(r.status)),
               coveredInflowKnownFail(*sim));
    addUnitRow("emitter_limit_delivered_" + tag, "delivered / requested at the limit (no clamp acted)" + where,
               r.requested > 0.0 ? r.delivered / r.requested : kNaN, 1.0, 100.0 * sim->particleVolume() / std::max(1.0e-30, r.requested), true, "1",
               "tolerance one particle; liquid " + std::to_string(liquidCount(*sim) - count0) + " particles, delivered " + fmt(r.delivered / sim->particleVolume(), 6));
    addUnitRow("emitter_limit_energy_" + tag, "liquid kinetic energy at the end / energy the stream brought (pass at <= 1)" + where,
               brought > 0.0 ? ke / brought : kNaN, 0.5, 0.5, false, "1", "one-sided bound written as 0.5 +- 0.5");
    addUnitRow("emitter_limit_max_speed_" + tag, "fastest liquid particle (every 4th step) / (U + sqrt(2 g fall)) (pass at <= 1.2)" + where,
               maxLiquid / vMax, 0.6, 0.6, false, "1", "one-sided bound written as 0.6 +- 0.6; " + std::to_string(steps) + " steps");
    addInfoRow("emitter_limit_grid_max_speed_" + tag, "largest face speed of the grid (liquid and, two-phase, air field) / (U + sqrt(2 g fall))" + where,
               maxSpeed / vMax, 1.0, "1", "the air next to a fast jet is light: its field runs ahead of the liquid's");
}

int runEmitterTest(const Options& opt) {
    std::cout << "Water3DBenchmark emitter test (plan row 4, 2026-11-12): nozzle emitters against Q t and free-jet physics.\n"
              << "backend=" << (opt.backend == "cpu" ? "cpu" : "gpu") << " box_size_m=" << opt.boxSize
              << (g_emitterBreak.empty() ? "" : " BREAK=" + g_emitterBreak) << " only=" << (opt.only.empty() ? "all" : opt.only) << "\n";
    auto want = [&](const char* name) { return opt.only.empty() || std::string(name).find(opt.only) != std::string::npos; };
    const auto started = std::chrono::high_resolution_clock::now();
    if (want("volume_liquid")) {
        for (MACWater3D::EmitterShape shape : {MACWater3D::EmitterShape::Circle, MACWater3D::EmitterShape::Slot})
            for (int n : {48, 96}) for (float dtRef : {0.0025f, 0.005f, 0.01f}) emitterVolumeLiquid(opt, shape, dtRef, n);
    }
    if (want("volume_air")) {
        for (MACWater3D::EmitterShape shape : {MACWater3D::EmitterShape::Circle, MACWater3D::EmitterShape::Slot})
            for (int n : {32, 48}) for (float dtRef : {0.0025f, 0.005f, 0.01f}) emitterVolumeAir(opt, shape, dtRef, n);
    }
    if (want("exit")) {
        for (MACWater3D::EmitterProfile prof : {MACWater3D::EmitterProfile::Plug, MACWater3D::EmitterProfile::Parabolic, MACWater3D::EmitterProfile::PowerLaw7})
            for (int n : {48, 96}) emitterExit(opt, prof, n);
    }
    if (want("fall")) {
        emitterFallingStream(opt, 96, false);
        if (opt.backend != "cpu") emitterFallingStream(opt, 192, false);   // 1.8 M cells: GPU only
        emitterFallingStream(opt, 48, true);
    }
    if (want("submerged")) { emitterSubmerged(opt, 48, true, true); emitterSubmerged(opt, 48, false, false); }
    if (want("pulse")) emitterPulsing(opt);
    if (want("pool")) emitterPoolVolume(opt);
    if (want("target")) { emitterTarget(opt, false); if (opt.backend != "cpu") emitterTarget(opt, true); }
    if (want("scale")) emitterScale(opt);
    if (want("tilted")) emitterTilted(opt);
    if (want("small")) emitterTooSmall(opt);
    if (want("fast")) emitterFast(opt);
    if (want("body")) { emitterBodyMoves(opt, false); emitterBodyMoves(opt, true); }
    if (want("limit")) {
        for (bool tools : {false, true}) for (bool two : {false, true}) emitterLimitJet(opt, tools, two);
    }
    int failed = 0, info = 0, known = 0;
    std::cout << "\nemitter test table: id | measured | expected | unit | error | tolerance | result\n";
    for (const UnitRow& r : g_unitRows) {
        if (r.info) ++info;
        else if (!r.pass()) ++(r.knownFail.empty() ? failed : known);
        std::cout << "  " << std::left << std::setw(46) << r.id << std::right << " " << std::setw(13) << fmt(r.measured, 6)
                  << " " << std::setw(13) << fmt(r.expected, 6) << " " << std::setw(9) << r.unit << " "
                  << std::setw(10) << (fmt(r.error(), 3) + (r.relative ? "%" : "")) << " "
                  << std::setw(10) << (r.info ? std::string("-") : (fmt(r.tolerance, 3) + (r.relative ? "%" : ""))) << "  "
                  << (r.info ? "INFO" : (r.pass() ? "PASS" : (r.knownFail.empty() ? "FAIL" : "KNOWN_FAIL"))) << "\n";
    }
    const double wall = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - started).count();
    std::cout << "emitter_test rows=" << g_unitRows.size() << " scored=" << (g_unitRows.size() - (std::size_t)info)
              << " failed=" << failed << " known_failures=" << known << " info=" << info << " wall_s=" << fmt(wall, 1) << "\n";
    return failed == 0 ? 0 : 1;
}

#include "water3d_solid_tests.h"
#include "water3d_thin_tests.h"
#include "water3d_solid_audit.h"
#include "water3d_levelset_tests.h"   // plan step 30 (2026-12-02): --ls-test

// --- output ----------------------------------------------------------------

void printDefinitions(const Options& opt) {
    std::cout
        << "Water3DBenchmark: scorecard of the 3D water solver against published references.\n"
        << "Tolerances are PROVISIONAL (2026-11-11).  All compared quantities are dimensionless.\n"
        << "box_size_m=" << opt.boxSize << " (lengths x S, times and dt cap x sqrt(S), viscosities x S^1.5)"
        << " reference_box_m=" << (opt.referenceBox >= 0.0f ? opt.referenceBox : MACWater3D::Params().referenceBoxSize)
        << " (0 = solver constants with units not scaled with the box)\n"
        << "\n"
        << "dam: Martin & Moyce (1952, Phil. Trans. R. Soc. Lond. A 244, 312-324), tables 1, 2 and 6, columns 'mean'.\n"
        << "  Front against the largest scale of each shape (n2 = 2: a = 2 1/4 in; n2 = 1: a = 4 1/2 in; the smaller\n"
        << "    scales are slower, a real-liquid effect, and are printed beside each run); column height: a = 2 1/4 in.\n"
        << "  Column of width a and height n2*a against the back wall of a tank 6 a long, released at t = 0.\n"
        << "  Z = z/a, H = eta/(n2 a), T = n t sqrt(g/a), tau = t sqrt(g/a)  (the paper's variables).\n"
        << "  Front z: liquid particles within one cell of the floor, sorted into the cell columns across the tank\n"
        << "    width; per column the third-largest distance from the back wall (two leading particles ignored),\n"
        << "    then the median over the columns, plus half the particle seeding spacing (so Z = 1 at t = 0).\n"
        << "  Column height eta: third-highest liquid particle per column in the strip a/8 next to the back wall,\n"
        << "    median over the columns, plus half the seeding spacing (so H = 1 at t = 0).\n"
        << "  front T_sim/T_ref: mean over the tabulated Z of (time the front reaches Z) / (tabulated T).\n"
        << "  front time from Z 1.44: both clocks started when the front passes Z = 1.44, the point at which the\n"
        << "    paper normalised its records (its starred row); sum of the times to the later Z over the table's sum.\n"
        << "  speed dZ/dT and fall rate -dH/dtau: least-squares line through the same points, simulation and table\n"
        << "    alike; these do not depend on the time origin, which the experiment could not fix (motion began up\n"
        << "    to 0.16-0.2 in tau after its zero), so a release at t = 0 is expected to read early in the time rows.\n"
        << "slosh: first mode of the pool of the `slosh` scene (surface tilted, released from rest).\n"
        << "  Reference period 2 pi / sqrt(g k tanh(k h)), k = pi/L, L = inner length between the solid borders,\n"
        << "    h = liquid volume / inner floor area; two-phase rows use the two-layer value with the air above.\n"
        << "  q(t) = mean over liquid particles of u sin(k (x - x_wall)).  Period = 2 x mean spacing of the zero\n"
        << "    crossings of q.  Energy decay rate beta = -slope of ln(mean q^2 per half cycle) against time.\n"
        << "    Both over the half cycles in which the wave still has " << 100.0 * kSloshSignalFloor
        << " % of its starting energy.\n"
        << "  numerical loss: 100 (1 - exp(-beta T)) with the default viscosity (1e-6 m2/s: its own share is 0.005 %),\n"
        << "    for a small wave (tilt 0.02) and the scene's default (tilt 0.05).\n"
        << "  viscous decay and period: nu = 1e-3 m2/s (in the 1 m box), tilt 0.05, against the theory of a tank whose\n"
        << "    walls are all no-slip (bulk rate 4 nu k^2 plus the Stokes layers on floor, end and side walls, which\n"
        << "    also lengthen the period); the decay has the numerical loss of the matching inviscid run removed, as\n"
        << "    the same power on the smaller wave of the viscous run (the plain difference of the two rates is\n"
        << "    printed with each run).\n"
        << "    The solver's viscosity solve holds wall faces at zero velocity whatever Params::freeSlipWalls says,\n"
        << "    as a real wall does; the ratio to a free-slip tank is printed with each run, not scored.\n"
        << "    Params::viscosityWallOnFace (on by default) puts that wall on the cell face.  With --visc-wall-on-face 0\n"
        << "    the solve is first-order at a wall as before 2026-11-11 (no-slip plane half a cell inside it):\n"
        << "    --self-test prints what that alone gives at 4, 8 and 16 cells across the thin tank.\n"
        << "bubble: Davies & Taylor (1950, Proc. R. Soc. Lond. A 200, 375-390): U = 0.711 sqrt(g d_e) for a large\n"
        << "    spherical-cap bubble, d_e the volume-equivalent diameter of the seeded bubble.  Tank 8 d_e wide: no\n"
        << "    wall correction (walls are expected to cost a few per cent at most).\n"
        << "  Main bubble: the largest connected air region below the pool surface, from the projection's level set;\n"
        << "    rises are heights of its centroid above the release point.\n"
        << "  volume kept: volume of the main bubble over its starting volume after a rise of " << kBubbleEarlyTo << " d_e.\n"
        << "  rise speed over the first 2 d_e: mean speed between rises of " << kBubbleEarlyFrom << " and " << kBubbleEarlyTo
        << " d_e (the bubble is still changing shape).\n"
        << "  steady rise speed: slope of the centroid height from a rise of " << kBubbleWindowStart << " d_e until the highest point is "
        << kBubbleWindowSurfaceGap << " d_e below\n"
        << "    the pool surface, while the bubble holds " << 100.0 * kBubbleWholeFraction << " % of its starting volume and of the submerged air.\n"
        << std::endl;
}

void printTable() {
    std::vector<std::string> head = {"case", "quantity", "grid", "phase", "backend", "measured", "reference", "error", "tolerance", "result"};
    std::vector<std::vector<std::string>> cells;
    for (const Row& row : g_rows) {
        const double e = row.error();
        std::string err = std::isfinite(e) ? ((e >= 0.0 ? "+" : "") + fmt(e, 2) + (row.absolute ? "" : " %")) : "n/a";
        std::string tol = fmt(row.tolerance, 1) + (row.absolute ? "" : " %");
        std::string result = row.pass() ? "PASS" : "FAIL";
        if (!row.note.empty()) result += " (" + row.note + ")";
        cells.push_back({row.caseName, row.quantity, row.grid, row.phase, row.backend, fmt(row.measured, 4),
                         fmt(row.reference, 4), err, tol, result});
    }
    std::vector<std::size_t> width(head.size(), 0);
    for (std::size_t c = 0; c < head.size(); ++c) width[c] = head[c].size();
    for (const auto& line : cells) {
        for (std::size_t c = 0; c + 1 < line.size(); ++c) width[c] = std::max(width[c], line[c].size());
    }
    auto printLine = [&](const std::vector<std::string>& line) {
        for (std::size_t c = 0; c < line.size(); ++c) {
            std::cout << (c ? "  " : "") << line[c];
            if (c + 1 < line.size()) std::cout << std::string(width[c] - std::min(width[c], line[c].size()), ' ');
        }
        std::cout << "\n";
    };
    std::cout << "\nSCORECARD (tolerances provisional)\n";
    printLine(head);
    for (const auto& line : cells) printLine(line);
    int passed = 0;
    for (const Row& row : g_rows) passed += row.pass() ? 1 : 0;
    std::cout << "rows=" << g_rows.size() << " pass=" << passed << " fail=" << (g_rows.size() - (std::size_t)passed) << "\n";
    if (!g_unconverged.empty()) {
        std::cout << "\nWARNING: the pressure solve stopped at its iteration cap in these runs (not part of the scores):\n";
        for (const std::string& line : g_unconverged) std::cout << "  " << line << "\n";
    }
    std::cout << "\n";
    for (const Row& row : g_rows) {
        const double e = row.error();
        std::cout << "BENCH case=\"" << row.caseName << "\" id=" << row.id << " grid=\"" << row.grid << "\" phase=" << row.phase
                  << " backend=" << row.backend << " measured=" << fmt(row.measured, 6) << " reference=" << fmt(row.reference, 6)
                  << " error=" << fmt(e, 4) << " error_unit=" << (row.absolute ? "absolute" : "percent")
                  << " tolerance=" << fmt(row.tolerance, 2) << " status=" << (row.pass() ? "PASS" : "FAIL");
        if (!row.note.empty()) std::cout << " note=\"" << row.note << "\"";
        std::cout << "\n";
    }
}

void printUsage(const char* argv0) {
    std::cout
        << "Usage: " << argv0 << " [--benchmark all|dam|slosh|bubble] [--quick] [--backend default|gpu|cpu]\n"
        << "       [--box-size METRES] [--only TEXT] [--dump DIR] [--verbose] [--list] [--bubble-stretch F]\n"
        << "       [--self-test] [--ppc N] [--dt-cap S] [--cfl C] [--visc-wall-on-face 0|1]\n"
        << "       [--reference-box METRES] [--tau S] [--ptol X] [--gravity-limit C]\n"
        << "       [--units-test [--units-break NAME]] [--units-record]\n"
        << "       [--emitter-test [--emitter-break NAME]]\n"
        << "       [--solid-test [--solid-break NAME]]\n"
        << "       [--thin-test [--thin-break NAME]] [--thin-explore --thin-case default|2mm|1mm --thin-depth CELLS ...]\n"
        << "       [--ls-test [--ls-case sphere|sine|flat|all] [--ls-seed exact|lattice|jitter|all] [--ls-sizes 5,10,20]\n"
        << "                  [--ls-kernel R] [--ls-radius r] [--ls-dump DIR]]  (plan step 30: the level set's position, normals and\n"
        << "                  curvature on a drop, a sine wave and a flat pool; tools/water3d_levelset_tests.h; card only)\n"
        << "       [--cap-test [--cap-sizes 5,10] [--cap-eps E] [--cap-periods N] [--cap-time S] [--cap-dt-max S] [--cap-frame-ms MS]\n"
        << "                  [--cap-dump DIR]] (plan step 31: a drop under surface tension, no gravity, with --fix-param\n"
        << "                  capillaryPressure=1; shape, volume, speeds, the mode-2 period against Rayleigh; card only)\n"
        << "       [--pocket-volume 0|1] [--pocket-tau S] [--pocket-min-cells N] [--solver-fixes 0|1] [--fix-param NAME=VALUE]\n"
        << "  Scorecard of the 3D water solver: dam break (Martin & Moyce 1952), sloshing period and decay\n"
        << "  (linear theory), bubble rise speed (Davies & Taylor 1950).  One table at the end plus BENCH lines.\n"
        << "  --quick     one grid per case on the GPU (regression check, half a minute).\n"
        << "  --backend   default: GPU for every run and the CPU as well on the smallest grid of each case.\n"
        << "  --box-size  longest box edge in metres (default 1).  Lengths scale with it, times with its square\n"
        << "              root, viscosities with its power 1.5: every row should be the same at any size.\n"
        << "              A power of 4 (0.25, 4) scales exactly in binary floating point.\n"
        << "  --reference-box M  Params::referenceBoxSize (default 1 m): the box in which the solver's constants\n"
        << "              that carry units are as written; 0 = never scaled (the solver before 2026-11-11).\n"
        << "  --tau S, --ptol X  Params::densityRelaxTime (s) and Params::pressureTol (1/s) as written.\n"
        << "  --gravity-limit C  Params::gravityStepLimit: dt <= sqrt(C dx / g) (default 1, 0 = no such limit).\n"
        << "  --pocket-volume 0|1  Params::twoPhasePocketVolume: closed air pockets keep their volume (default 1;\n"
        << "              0 = the solver before 2026-11-11 evening); --pocket-tau S its relaxation time in the 1 m box\n"
        << "              (default 0.02), --pocket-min-cells N the smallest pocket held (cells of volume, default 32).\n"
        << "  --solver-fixes 1  the fixes after plan step 14 (Water3DSetup::applySolverFixes: pressure reflection 0.9,\n"
        << "              transfer compensation 0.8 x 2, particles to the walls, viscosity pressure predictor, density\n"
        << "              correction on the positions, affine reseeding) in every single-phase solver; default off (2026-11-30).\n"
        << "              --fix-param NAME=VALUE changes one of them (or densityProjection, useAPIC) after that.\n"
        << "  --only      run only the runs whose label contains TEXT; --list prints the labels.\n"
        << "  --slosh-tilt A[,B]  --slosh-n N  --slosh-nz N  --column-a N  (plan step 50, 2026-12-01): the slosh runs at these\n"
        << "              tilts only (no viscous run), on one grid of N x N cells and N z cells wide; the dam break at a = N cells only.\n"
        << "  --dump      directory (must exist) that receives the time series of every run as CSV.\n"
        << "  --verbose   per-point comparison with the Martin & Moyce tables.\n"
        << "  --self-test run every probe and analysis on an input with a known answer (no solver step) and exit.\n"
        << "  --ppc N, --dt-cap S, --cfl C  sensitivity studies: particles per cell, time step cap (default 0.01 s\n"
        << "              in the 1 m box), CFL number (default 0.9).  The scorecard proper uses the defaults.\n"
        << "  --visc-wall-on-face 0|1  Params::viscosityWallOnFace instead of its default, which is on (0 = the\n"
        << "              viscosity solve's wall as it was before 2026-11-11, half a cell inside the solid).\n"
        << "  --bubble-stretch F  release an oblate bubble of the same volume instead of a sphere (F times wider,\n"
        << "              F^2 times lower; 1.26 gives 2:1).  Default 1.\n"
        << "  --units-test  the units tests of plan row 3 instead of the scorecard (free fall, hydrostatic floor\n"
        << "              pressure in Pa, viscous decay at another box and at 1 mm cells, source volume in litres, one tank\n"
        << "              in metres on two grids, exact box scaling, step-size independence of dissipation and FLIP blend);\n"
        << "              --only TEXT picks tests by name, --backend cpu runs them on the CPU (default: GPU).\n"
        << "  --units-break NAME  one deliberate unit error, to show the test that must catch it fails (see the source).\n"
        << "  --units-record  print the solver's units record before every run (the header always has the first one).\n"
        << "  --emitter-test  the nozzle emitter tests of plan row 4 (MACWater3D::EmitterSpec): delivered volume of liquid\n"
        << "              and air at three steps and two cells, exit speed, profile and momentum flux, a falling stream's\n"
        << "              speed and cross-section, a jet under water with and without the inflow boundary, no pulsing,\n"
        << "              a poured pool's volume from the floor force, a 10 cm tank with 1 mm cells, exact box scaling,\n"
        << "              a tilted nozzle; openings under 2 cells refused, streams faster than a cell per step clamped and\n"
        << "              the step rule seeing them, a nozzle body moved through a pool without loss, the limit jet;\n"
        << "              --only TEXT, --backend cpu, --box-size S as for --units-test.\n"
        << "  --emitter-break NAME  one deliberate error that the emitter test must catch (see the source).\n"
        << "  --solid-test  the SDF solid tests of plan row 5 (MACWater3D::SolidSpec): SDF and mesh SDF accuracy, volume and\n"
        << "              open area from the cut-cell fractions, water at rest in a glass and around a tilted box, a glass\n"
        << "              filled by a nozzle, the flux through a pipe, a film on a frictionless incline at three box sizes,\n"
        << "              the OBJ export, the nozzle's grid inflow, a closed glass shaken (nothing through a wall); --only TEXT\n"
        << "              (sdf frac rest fill sealed pipe tilt film export nozzle staircase), --backend cpu.\n"
        << "  --solid-break NAME  one deliberate error that the solid test must catch (tools/water3d_solid_tests.h).\n"
        << "  --thin-test   water in small amounts on the tank floor (2026-11-19): flat layers of 0.25-4 cells at rest and\n"
        << "              drawn, the solver residual during a pour, first standing waves, a film spread from a disc, a poured\n"
        << "              4 mm layer settling; --only TEXT (rest residual glass wave film settle), --backend cpu, --thin-break NAME\n"
        << "              (iso_high residual_all rest_kick).  --thin-explore prints one case as a time series (THIN lines;\n"
        << "              options in tools/water3d_thin_tests.h).\n"
        << "  Exit code: 0 all rows pass, 1 a row fails, 2 a run could not be carried out.\n";
}

}  // namespace

int main(int argc, char** argv) {
    if (hasFlag(argc, argv, "--help") || hasFlag(argc, argv, "-h")) {
        printUsage(argv[0]);
        return 0;
    }
    Options opt;
    stringArg(argc, argv, "--benchmark", opt.benchmark);
    stringArg(argc, argv, "--backend", opt.backend);
    stringArg(argc, argv, "--only", opt.only);
    stringArg(argc, argv, "--dump", opt.dumpDir);
    opt.quick = hasFlag(argc, argv, "--quick");
    opt.verbose = hasFlag(argc, argv, "--verbose");
    opt.list = hasFlag(argc, argv, "--list");
    opt.selfTest = hasFlag(argc, argv, "--self-test");
    opt.unitsTest = hasFlag(argc, argv, "--units-test");
    opt.unitsRecord = hasFlag(argc, argv, "--units-record");
    stringArg(argc, argv, "--units-break", g_unitsBreak);
    opt.emitterTest = hasFlag(argc, argv, "--emitter-test");
    stringArg(argc, argv, "--emitter-break", g_emitterBreak);
    opt.solidTest = hasFlag(argc, argv, "--solid-test");
    stringArg(argc, argv, "--solid-break", g_solidBreak);
    { std::string text; if (stringArg(argc, argv, "--reseed-interval", text)) g_reseedInterval = std::atoi(text.c_str()); }
    { std::string text; if (stringArg(argc, argv, "--no-liquid-extend", text)) g_noLiquidExtend = std::atoi(text.c_str()) != 0; }
    {
        std::string text;
        if (stringArg(argc, argv, "--box-size", text)) opt.boxSize = std::strtof(text.c_str(), nullptr);
        if (stringArg(argc, argv, "--bubble-stretch", text)) g_bubbleStretch = std::strtof(text.c_str(), nullptr);
        if (stringArg(argc, argv, "--slosh-tilt", text)) {   // plan step 50 (2026-12-01)
            std::stringstream ss(text);
            std::string item;
            while (std::getline(ss, item, ',')) if (!item.empty()) g_sloshTilts.push_back(std::strtof(item.c_str(), nullptr));
        }
        if (stringArg(argc, argv, "--slosh-n", text)) g_sloshN = std::max(0, std::atoi(text.c_str()));
        if (stringArg(argc, argv, "--slosh-nz", text)) g_sloshNz = std::max(0, std::atoi(text.c_str()));
        if (stringArg(argc, argv, "--column-a", text)) g_columnA = std::max(0, std::atoi(text.c_str()));
        if (stringArg(argc, argv, "--ppc", text)) opt.particlesPerCell = std::atoi(text.c_str());
        if (stringArg(argc, argv, "--dt-cap", text)) opt.dtCap = std::strtof(text.c_str(), nullptr);
        if (stringArg(argc, argv, "--cfl", text)) opt.cfl = std::strtof(text.c_str(), nullptr);
        if (stringArg(argc, argv, "--visc-wall-on-face", text)) opt.viscWallOnFace = std::atoi(text.c_str()) != 0 ? 1 : 0;
        if (stringArg(argc, argv, "--reference-box", text)) opt.referenceBox = std::max(0.0f, std::strtof(text.c_str(), nullptr));
        if (stringArg(argc, argv, "--tau", text)) opt.densityRelaxTime = std::max(0.0f, std::strtof(text.c_str(), nullptr));
        if (stringArg(argc, argv, "--ptol", text)) opt.pressureTol = std::max(0.0f, std::strtof(text.c_str(), nullptr));
        if (stringArg(argc, argv, "--gravity-limit", text)) opt.gravityStepLimit = std::max(0.0f, std::strtof(text.c_str(), nullptr));
        if (stringArg(argc, argv, "--pocket-volume", text)) opt.pocketVolume = std::atoi(text.c_str()) != 0 ? 1 : 0;
        if (stringArg(argc, argv, "--solver-fixes", text)) opt.solverFixes = std::atoi(text.c_str()) != 0 ? 1 : 0;
        for (int i = 1; i + 1 < argc; ++i)
            if (std::string(argv[i]) == "--fix-param") {
                const std::string kv = argv[i + 1];
                const std::size_t eq = kv.find('=');
                if (eq == std::string::npos) { std::fprintf(stderr, "--fix-param wants NAME=VALUE\n"); return 2; }
                g_fixParams.push_back({kv.substr(0, eq), kv.substr(eq + 1)});
            }
        if (stringArg(argc, argv, "--emitter-covered", text)) opt.emitterCovered = std::atoi(text.c_str()) != 0 ? 1 : 0;
        if (stringArg(argc, argv, "--pocket-tau", text)) opt.pocketTau = std::max(0.0f, std::strtof(text.c_str(), nullptr));
        if (stringArg(argc, argv, "--pocket-min-cells", text)) opt.pocketMinCells = std::max(0.0f, std::strtof(text.c_str(), nullptr));
    }
    const bool knownBenchmark = opt.benchmark == "all" || opt.benchmark == "dam" || opt.benchmark == "slosh" || opt.benchmark == "bubble";
    const bool knownBackend = opt.backend == "default" || opt.backend == "gpu" || opt.backend == "cpu";
    if (!knownBenchmark || !knownBackend || !(opt.boxSize > 0.0f) || !(g_bubbleStretch > 0.0f) ||
        !(opt.dtCap > 0.0f) || !(opt.cfl > 0.0f) || opt.particlesPerCell < 0) {
        printUsage(argv[0]);
        return 2;
    }
    if (opt.selfTest) {
        std::cout << std::setprecision(6);
        return runSelfTest(opt);
    }
    if (opt.unitsTest) {
        std::cout << std::setprecision(6);
        return runUnitsTest(opt);
    }
    if (opt.emitterTest) {
        std::cout << std::setprecision(6);
        return runEmitterTest(opt);
    }
    if (opt.solidTest) {
        std::cout << std::setprecision(6);
        return runSolidTest(opt);
    }
    if (hasFlag(argc, argv, "--thin-explore")) return runThinExploreFromArgs(argc, argv, opt);
    if (hasFlag(argc, argv, "--solid-audit")) return runSolidAuditFromArgs(argc, argv, opt);
    if (hasFlag(argc, argv, "--ls-test")) return lstest::runLevelSetTest(argc, argv);   // plan step 30 (2026-12-02)
    if (hasFlag(argc, argv, "--cap-test")) return lstest::runCapillaryTest(argc, argv, opt);   // plan step 31 (2026-12-02)
    if (hasFlag(argc, argv, "--thin-test")) {
        stringArg(argc, argv, "--thin-break", g_thinBreak);
        std::cout << std::setprecision(6);
        return runThinTest(opt);
    }

    const std::vector<RunSpec> runs = buildRuns(opt);
    if (opt.list) {
        for (const RunSpec& r : runs) std::cout << r.label() << "\n";
        return 0;
    }
    std::cout << std::setprecision(6);
    printDefinitions(opt);
    // The solver's units record for a run (MACWater3D::unitsRecord), built on
    // the CPU without stepping; the header holds the first run's.
    auto printUnitsRecord = [&](const RunSpec& run, const char* title) {
        RunSpec cpuRun = run;
        cpuRun.gpu = false;
        Session probe = openSession(cpuRun, opt);
        MACWater3D::UnitsContext ctx;
        ctx.dtCap = probe.dtMax;
        ctx.cfl = probe.cfl;
        ctx.dtFloor = 0.02f * probe.dtMax;
        ctx.caller = "Water3DBenchmark";
        std::cout << "units_record_begin " << title << " " << run.label() << "\n" << probe.sim->unitsRecord(ctx)
                  << "units_record_end\n";
    };
    if (!runs.empty()) printUnitsRecord(runs.front(), "(first run; every run line names its grid; viscosity as set per case)");
    const auto started = std::chrono::high_resolution_clock::now();
    const double gravity = std::fabs((double)MACWater3D::Params().gravity);
    for (std::size_t i = 0; i < runs.size(); ++i) {
        const RunSpec& r = runs[i];
        std::cout << "[" << (i + 1) << "/" << runs.size() << "] " << r.label() << std::endl;
        if (opt.unitsRecord && i > 0) printUnitsRecord(r, "");
        if (r.scene == "column") {
            const ColumnResult res = runColumn(r, opt);
            printHealth(r, res.health);
            if (!res.health.problem.empty()) g_runFailed = true;
            scoreColumn(r, res, opt);
        } else if (r.scene == "slosh") {
            const SloshResult res = runSlosh(r, opt);
            printHealth(r, res.health);
            if (!res.health.problem.empty()) g_runFailed = true;
            scoreSlosh(r, res);
        } else {
            const BubbleResult res = runBubble(r, opt);
            printHealth(r, res.health);
            if (!res.health.problem.empty()) g_runFailed = true;
            scoreBubble(r, res, gravity);
        }
    }
    printTable();
    const double wall = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - started).count();
    std::cout << "total_wall_s=" << fmt(wall, 1) << " runs=" << runs.size() << "\n";
    if (g_runFailed) return 2;
    for (const Row& row : g_rows) {
        if (!row.pass()) return 1;
    }
    return 0;
}
