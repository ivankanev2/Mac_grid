// Every MACWater3D::Params field by name and kind (2026-12-03; the list lived in tools/water3d_truth.h since plan step 15).
// One list for the records (run.json "params", tools/water3d_truth.h) and for setting a field by its name
// (Water3DRun --param NAME=VALUE, the viewer's start option PARAM): a field that is in the struct is in the records and
// can be set by name, with a strict reading of the value.
//
// The list must follow the struct (Sim/mac_water3d.h) field by field; ParamsMirror below fails to compile when a
// field was added or removed without this list (a bool added into existing padding would slip through: check the
// list when the struct changes).  Kinds: f float, i int, b bool.
#pragma once

#include "mac_water3d.h"

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <string>

#define W3D_PARAMS_LIST(X) \
    X(f, waterDissipation) X(f, gravity) X(f, velDamping) X(f, referenceBoxSize) X(f, gravityStepLimit) X(f, viscosity) \
    X(b, viscosityWallOnFace) X(b, viscositySlipWalls) X(f, frictionThetaMin) X(b, viscosityConverge) X(f, viscosityRelTol) \
    X(f, viscosityAbsTol) X(i, viscosityMaxIters) X(i, viscosityCheckSweeps) X(f, flipBlend) X(f, flipBlendRefTime) \
    X(f, pressureReflection) X(f, transferCompensation) X(b, pressureReflectionGravityMove) X(f, pressureReflectionSmoothLimit) X(f, pressureReflectionSmoothGravity) X(i, transferCompensationIters) X(b, transferCompensationGhosts) \
    X(f, transferCompensationCutCells) X(i, transferCompensationSurfaceBand) X(b, transferCompensationThinOnly) X(f, transferCompensationMaxShare) X(b, particlesToWalls) X(b, liquidSurfaceByFraction) X(b, wallGhostMirror) X(b, filmFloorPressure) X(b, filmFloorFriction) X(b, filmWallsAsSet) X(f, filmContactAngleDeg) X(f, rimSpillHeight) X(b, rimWallsOpen) X(b, solidSurfaceFacesClosed) X(b, solidSliverCellsClosed) X(b, solidBoxFacesHeld) X(b, transferEdgeTruePositions) X(b, levelSetGhost) X(b, levelSetMask) X(f, levelSetKernel) X(f, levelSetRadius) X(b, capillaryPressure) X(i, capillarySmoothPasses) X(f, capillaryKappaFade) X(i, capillaryFloorBand) X(f, capillaryStepFactor) X(b, filmEdgeBrake) X(f, filmCoxVoinovLog) X(b, reseedAffine) X(b, viscosityPressurePredictor) X(b, stepSpeedWaterFaces) X(b, isolatedDropsBallistic) X(b, isolatedDropsPinned) X(f, dropAdvancingAngleDeg) X(f, dropRecedingAngleDeg) X(f, densitySurfaceDepth) X(b, densityNoMeanTerm) \
    X(i, subgridModel) X(f, subgridConstant) X(f, subgridMaxCfl) \
    X(i, particlesPerCell) X(i, borderThickness) X(i, maxParticles) X(i, maskDilations) X(i, extrapolationIters) \
    X(i, pressureIters) X(i, pressureMGVCycles) X(i, pressureMGCoarseIters) X(i, pressureMGCoarseItersFreeSurface) X(i, diffuseIters) X(i, pressureSolverMode) \
    X(i, reseedRelaxIters) X(i, reseedInterval) X(f, pressureTol) X(f, pressureOmega) X(f, pressureMGOmega) \
    X(b, pressureMGKeepSurface) X(b, pressureFlexibleCG) X(f, pressureMGRelativeTol) X(f, diffuseOmega) \
    X(f, reseedRelaxStrength) X(b, openTop) X(b, liquidFillsBox) X(b, outletPlusX) X(b, useAPIC) X(b, freeSlipWalls) \
    X(b, ghostFluidSurface) X(b, densityProjection) X(f, densityRelaxTime) X(f, densityDeadBand) X(f, densityMaxError) \
    X(b, inflowParticlesToFace) X(b, densityCorrectsPositions) X(f, densityCorrectionRelativeTol) X(b, densityMeanWithOutlet) X(f, densityMeanOutletBand) \
    X(b, twoPhase) X(f, liquidDensity) X(f, airDensity) X(f, surfaceTension) X(f, twoPhaseParticleRadius) \
    X(f, twoPhaseEscapeRadius) X(b, twoPhaseBumping) X(f, twoPhaseCarveRadius) X(b, twoPhaseVolumeControl) \
    X(f, twoPhaseVolumeGain) X(f, twoPhaseVolumeRefDt) X(f, twoPhaseAirMaxSpeed) X(b, twoPhaseLiquidInterface) \
    X(b, twoPhaseLiquidFaces) X(b, twoPhasePhaseCoefficients) X(b, twoPhaseRefillLiquid) X(f, twoPhaseRefillClearance) \
    X(b, twoPhasePocketVolume) X(f, twoPhasePocketRelaxTime) X(f, twoPhasePocketMinCells) X(b, emitterCoveredInflow) \
    X(b, twoPhaseUseMultigrid) X(i, twoPhasePCGIters)

namespace water3d_params {

struct ParamsMirror {
#define W3D_PARAMS_MIRROR(t, n) decltype(MACWater3D::Params::n) n;
    W3D_PARAMS_LIST(W3D_PARAMS_MIRROR)
#undef W3D_PARAMS_MIRROR
};
static_assert(sizeof(ParamsMirror) == sizeof(MACWater3D::Params), "MACWater3D::Params changed: update W3D_PARAMS_LIST in Sim/Water3D/water3d_params_list.h");

// A number read strictly: the whole text must be one finite number ("abc", "1x", "" and "nan" are refused; before
// 2026-12-03 std::atof turned them into 0 without a word, bug scan P2-O3).
inline bool readNumber(const std::string& text, double& out) {
    if (text.empty()) return false;
    errno = 0;
    char* end = nullptr;
    const double v = std::strtod(text.c_str(), &end);
    if (end == text.c_str() || *end != '\0' || errno == ERANGE || !std::isfinite(v)) return false;
    out = v;
    return true;
}
inline bool readWhole(const std::string& text, long long& out) {
    double v = 0.0;
    if (!readNumber(text, v) || v != std::floor(v) || std::fabs(v) > 2.0e9) return false;
    out = (long long)v;
    return true;
}
// 0 | 1 | false | true | off | on
inline bool readSwitch(const std::string& text, bool& out) {
    if (text == "1" || text == "true" || text == "on") { out = true; return true; }
    if (text == "0" || text == "false" || text == "off") { out = false; return true; }
    return false;
}

inline bool known(const std::string& name) {
#define W3D_PARAMS_KNOWN(t, n) if (name == #n) return true;
    W3D_PARAMS_LIST(W3D_PARAMS_KNOWN)
#undef W3D_PARAMS_KNOWN
    return false;
}

// Sets one field by its name from text.  false and a reason in *error for an unknown name or a value that is not a
// finite number (float), a whole number (int) or a switch (bool: 0 | 1 | false | true | off | on).
inline bool setByName(MACWater3D::Params& p, const std::string& name, const std::string& value, std::string* error = nullptr) {
    auto fail = [&](const char* why) { if (error != nullptr) *error = why; return false; };
#define W3D_PARAMS_SET_f(n) if (name == #n) { double v = 0.0; if (!readNumber(value, v) || !std::isfinite((float)v)) return fail("wants a number (finite in single precision)"); p.n = (float)v; return true; }
#define W3D_PARAMS_SET_i(n) if (name == #n) { long long v = 0; if (!readWhole(value, v)) return fail("wants a whole number"); p.n = (int)v; return true; }
#define W3D_PARAMS_SET_b(n) if (name == #n) { bool v = false; if (!readSwitch(value, v)) return fail("wants 0 or 1"); p.n = v; return true; }
#define W3D_PARAMS_SET(t, n) W3D_PARAMS_SET_##t(n)
    W3D_PARAMS_LIST(W3D_PARAMS_SET)
#undef W3D_PARAMS_SET
#undef W3D_PARAMS_SET_f
#undef W3D_PARAMS_SET_i
#undef W3D_PARAMS_SET_b
    return fail("not a solver setting (MACWater3D::Params)");
}

// Whether two parameter sets hold the same values, field by field (no padding bytes compared).
inline bool sameValues(const MACWater3D::Params& a, const MACWater3D::Params& b) {
#define W3D_PARAMS_SAME(t, n) if (!(a.n == b.n)) return false;
    W3D_PARAMS_LIST(W3D_PARAMS_SAME)
#undef W3D_PARAMS_SAME
    return true;
}

}  // namespace water3d_params
