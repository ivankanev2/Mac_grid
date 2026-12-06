// Inspector: the settings of the ACTIVE workspace, in the same five tabs for every workspace:
//   Scene | Fluid | Sources | View | Advanced
// A new control goes into the tab of the workspace it belongs to, drawn with the Row* / Check helpers of
// ui_widgets.cpp and followed by Help(kind, field, text).  Shared settings (gravity of the water solvers, brush
// radius, smoke dissipation ...) keep ONE variable and appear under each workspace that uses them.

#include "ui_internal.h"
#include "src/water3d_setup.h"   // the rig (2026-11-29): its holes, plates and read-outs

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace UI {

namespace {

using K = Kind;

const Settings& Defaults() {
    static const Settings d;
    return d;
}

// ------------------------------------------------------------------------------------------------------------
// Shared pieces
// ------------------------------------------------------------------------------------------------------------

// The 2D grid is shared by Smoke 2D, Water 2D and Coupled.
void Grid2DGroup(Frame& f) {
    Settings& ui = f.ui;
    Group("Grid (applied on restart)");
    RowInputInt("Grid width (cells)", &ui.sim2DNX, 16, 64);
    Help(K::Setup, "ui.sim2DNX -> reinit2DGrid", "Cells across the 2D domain, 32 to 1024. Shared by Smoke 2D, Water 2D and Coupled; the domain is 1 unit wide.");
    RowInputInt("Grid height (cells)", &ui.sim2DNY, 16, 64);
    Help(K::Setup, "ui.sim2DNY -> reinit2DGrid", "Cells up the 2D domain, 32 to 1024.");
    ui.sim2DNX = std::clamp(ui.sim2DNX, 32, 1024);
    ui.sim2DNY = std::clamp(ui.sim2DNY, 32, 1024);
    const bool pending = (f.NX != ui.sim2DNX) || (f.NY != ui.sim2DNY);
    KeyValue("Running now", "%d x %d cells", f.NX, f.NY);
    PendingNote(pending, "Not applied yet: the grid above differs from the running one.");
    if (ApplyButton("Apply and restart##grid2d", pending)) f.actions.applyGrid2DRequested = true;
    Help(K::Setup, "Actions::applyGrid2DRequested", "Rebuilds the three 2D solvers at this grid and restarts the workspace. The simulation state is lost.");
}

void ViewZoomRow(Settings& ui) {
    RowSliderFloat("View zoom (x)", &ui.viewScale, 0.5f, 4.0f);
    Help(K::Display, "ui.viewScale", "Size of the picture inside the viewport panel. Shared by all workspaces.");
}

void SmokeColourGroup(Settings& ui) {
    Group("Smoke colour");
    Check("Colour by temperature and age", &ui.useColorSmoke);
    Help(K::Display, "SmokeRenderSettings::useColor", "Off: grey smoke. On: hot smoke glows, old smoke turns grey and dark.");
    RowSliderFloat("Opacity gamma (1)", &ui.smokeAlphaGamma, 0.10f, 2.00f);
    Help(K::Display, "SmokeRenderSettings::alphaGamma", "Exponent of the density-to-opacity curve: below 1 shows thin smoke more strongly.");
    RowSliderFloat("Opacity scale (x)", &ui.smokeAlphaScale, 0.0f, 2.0f);
    Help(K::Display, "SmokeRenderSettings::alphaScale", "Multiplies the opacity of the smoke.");
    ImGui::BeginDisabled(!ui.useColorSmoke);
    RowSliderFloat("Temperature tint (1)", &ui.tempColorStrength, 0.0f, 1.0f);
    Help(K::Display, "SmokeRenderSettings::tempStrength", "How strongly temperature colours the smoke. Needs colour on.");
    RowSliderFloat("Age greying (1)", &ui.ageGrayStrength, 0.0f, 1.0f);
    Help(K::Display, "SmokeRenderSettings::ageGray", "How strongly old smoke loses its colour. Needs colour on.");
    RowSliderFloat("Age darkening (1)", &ui.ageDarkenStrength, 0.0f, 1.0f);
    Help(K::Display, "SmokeRenderSettings::ageDarken", "How strongly old smoke darkens. Needs colour on.");
    RowSliderFloat("Core darkening (1)", &ui.coreDarkStrength, 0.0f, 1.0f);
    Help(K::Display, "SmokeRenderSettings::coreDark", "How strongly dense cores darken. Needs colour on.");
    ImGui::EndDisabled();
}

void ResetSmokeColour(Settings& ui) {
    const Settings& d = Defaults();
    ui.useColorSmoke = d.useColorSmoke;
    ui.smokeAlphaGamma = d.smokeAlphaGamma;
    ui.smokeAlphaScale = d.smokeAlphaScale;
    ui.tempColorStrength = d.tempColorStrength;
    ui.ageGrayStrength = d.ageGrayStrength;
    ui.ageDarkenStrength = d.ageDarkenStrength;
    ui.coreDarkStrength = d.coreDarkStrength;
}

void SmokeDissipationRows(Settings& ui) {
    RowSliderFloat("Smoke kept per step (1)", &ui.smokeDissipation, 0.980f, 1.000f);
    Help(K::Device, "smokeDissipation (Smoke 2D, Smoke 3D, Coupled)", "Fraction of the smoke density kept each step: 1 keeps all of it. Per step, so the fade depends on the step size.");
    RowSliderFloat("Heat kept per step (1)", &ui.tempDissipation, 0.900f, 1.000f);
    Help(K::Device, "tempDissipation (Smoke 2D, Smoke 3D, Coupled)", "Fraction of the temperature kept each step: 1 keeps all of it.");
}

void WaterBodyForceRows(Settings& ui, bool water3D) {
    RowSliderFloat("Gravity (m/s^2)", &ui.waterGravity, -20.0f, 20.0f);
    Help(K::Physics, water3D ? "MACWater3D::Params::gravity" : "waterGravity",
         "Vertical acceleration, negative is down (Earth: -9.81; the viewer starts at -9.8). One value shared by Water 2D, Water 3D and Coupled. "
         "In Water 3D it also sets the gravity limit of the time step.");
}

void WaterDampingRows(Settings& ui, bool water3D) {
    RowSliderFloat("Velocity damping (1/s)", &ui.waterVelDamping, 0.0f, 5.0f);
    Help(K::Device, water3D ? "MACWater3D::Params::velDamping" : "velDamping",
         "Removes velocity at this rate; 0 = off (the physical value). One value shared by Water 2D, Water 3D and Coupled. Not scaled with the box size.");
    RowSliderFloat("Liquid kept per ref. time (1)", &ui.waterDissipation, 0.980f, 1.000f);
    Help(K::Device, water3D ? "MACWater3D::Params::waterDissipation" : "waterDissipation",
         "Below 1 the solver deletes liquid: 1 keeps all of it (the physical value). One value shared by Water 2D, Water 3D and Coupled.");
}

void SolidBrushRows(Settings& ui) {
    Check("Round brush", &ui.circleMode);
    Help(K::Tool, "ui.circleMode", "On: a disc of the brush radius. Off: a square of the half-size below.");
    RowSliderFloat("Brush radius (domain fraction)", &ui.brushRadius, 0.01f, 0.20f);
    Help(K::Tool, "ui.brushRadius", "Radius of the brush as a fraction of the domain. One value shared by every workspace's brush.");
    RowSliderFloat("Square half-size (fraction)", &ui.rectHalfSize, 0.01f, 0.30f);
    Help(K::Tool, "ui.rectHalfSize", "Half the side of the square brush, as a fraction of the domain. Used with the round brush off.");
}

void Multigrid2DRows(Settings& ui) {
    RowSliderInt("Multigrid V-cycles", &ui.smoke2DPressureMGVCycles, 2, 64);
    Help(K::Device, "pressureMGVCycles (Smoke 2D, Coupled)", "Largest number of V-cycles of the 2D pressure solve per step.");
    RowSliderInt("Coarse-grid sweeps", &ui.smoke2DPressureMGCoarseIters, 8, 256);
    Help(K::Device, "pressureMGCoarseIters (Smoke 2D, Coupled)", "Relaxation sweeps on the coarsest multigrid level.");
}

// ------------------------------------------------------------------------------------------------------------
// Water 3D
// ------------------------------------------------------------------------------------------------------------

// The solver's recipe (2026-12-04; Scene tab, shown for EVERY scene: Water3DSetup::applyRecipe applies it to whatever scene
// starts.  It stood in the rig's group first, so a dam break started after a rig session inherited the rig's solver fixes,
// film model and settings by name with no control or note on screen: patch review F5).
static void Water3DRecipeGroup(Frame& f) {
    Settings& ui = f.ui;
    Anchor("water3d-recipe");
    Group("Solver recipe (every scene; applied on restart)");
    // The solver's recipe (2026-12-03, bug scan P2-V1): the settings behind Water3DRun's --solver-fixes, --film, --film-until,
    // --rig-air-mm, --rig-fill-mm and --param.  Water3DSetup::applyRecipe turns them into solver settings at every start, for
    // the live view, a bake and Water3DRun alike; before, only Water3DRun had them.
    static const char* const fixesItems[] = { "The mode's default", "Off", "On" };
    int fixes = std::clamp(ui.water3DSolverFixes, -1, 1) + 1;
    if (RowCombo("Solver fixes##w3drig", &fixes, fixesItems, 3)) ui.water3DSolverFixes = fixes - 1;
    Help(K::Device, "Settings::water3DSolverFixes (VIZIOR_WATER3D_FIXES=0|1; Water3DRun --solver-fixes 0|1)",
         "The fixes of the solver's own damping (plan step 14 and later): pressure reflection, transfer compensation, the gravity move, the "
         "free surface placed by the liquid fraction, closed sliver cells, the step rule from the water's faces, ballistic lone drops. "
         "The mode's default: on when the trough starts full (as the channel), off when it starts empty or filled. On is the set the "
         "benchmarks and the videos of 2026-12 ran with at a free surface; it needs the graphics card there. Off when full is refused "
         "(a full box needs them). Applied on restart.");
    Check("Floor film model##w3drig", &ui.water3DFilm);
    Help(K::Physics, "Settings::water3DFilm (VIZIOR_WATER3D_FILM=1; Water3DRun --film 1)",
         "Water thinner than half a cell on the floor (the sheet the jets throw ahead on a dry floor) is carried as a film: no pressure cell, "
         "a shallow-water push, laminar film friction, a dry edge with a contact angle. Box walls are free slip in the transport while it is "
         "on. Graphics card only. Meant for filling from empty; in a filled trough it has nothing to do. Applied on restart.");
    if (ui.water3DFilm) {
        RowSliderFloat("Film contact angle (deg)##w3drig", &ui.water3DFilmAngleDeg, 0.0f, 90.0f, ui.water3DFilmAngleDeg <= 0.0f ? "%.0f (no edge force)" : "%.0f");
        ui.water3DFilmAngleDeg = std::clamp(ui.water3DFilmAngleDeg, 0.0f, 120.0f);
        Help(K::Physics, "Settings::water3DFilmAngleDeg (VIZIOR_WATER3D_FILM_ANGLE; Water3DRun --film-angle)",
             "The advancing contact angle of water on the floor at the film's dry edge (30 degrees: an assumption for glass that is not "
             "perfectly clean; confirm it for the real floor). 0 = no edge force.");
        Check("Film edge brake##w3drig", &ui.water3DFilmEdgeBrake);
        Help(K::Physics, "Settings::water3DFilmEdgeBrake (VIZIOR_WATER3D_FILM_BRAKE=1; Water3DRun --param filmEdgeBrake=1)",
             "The dry edge also brakes an advancing film (Cox-Voinov law for a moving contact line). Recommended with the film model "
             "(plan step 31: the film's area on the dry floor 27 % smaller).");
        RowSliderFloat("Film until (s)##w3drig", &ui.water3DFilmUntilS, -1.0f, 60.0f, ui.water3DFilmUntilS <= 0.0f ? "the whole run" : "%.1f");
        Help(K::Device, "Settings::water3DFilmUntilS (VIZIOR_WATER3D_FILM_UNTIL; Water3DRun --film-until S)",
             "From this simulated time on the film model is switched off and the box walls hold the water (no-slip), in the transport and in "
             "the viscosity alike: for a fill whose floor is covered by then. -1 or 0: the film model stays on for the whole run.");
    }
    static const char* const surfaceItems[] = { "The recipe's (with the fixes: calm layer + surface tension)", "None (as before 2026-12-04)",
                                                "Calm top layer (8.5 mm)", "Calm top layer + surface tension", "Surface tension alone" };
    int surfaceSet = std::clamp(ui.water3DSurfaceSet, -1, 3) + 1;   // the list starts at -1
    if (RowCombo("Pool surface##w3drig", &surfaceSet, surfaceItems, 5)) ui.water3DSurfaceSet = surfaceSet - 1;
    Help(K::Device, "Settings::water3DSurfaceSet (VIZIOR_WATER3D_SURFACE=0|1|2|3, not given = the recipe's; Water3DRun --surface-set)",
         "The recipe's: with the solver fixes at a free surface, the calm top layer and surface tension together (the default since "
         "2026-12-04); without the fixes, nothing. "
         "The creased pool surface around the jets has two measured causes: the transfer compensation acting at the surface of a deep pool, "
         "and no surface tension in the run. Calm top layer: no compensation in the top 8.5 mm of water at all air (a numerical device; a "
         "slosh then loses 1.19 instead of 0.83 % of its energy per period, real water in the tank 4 %). With surface tension: the pressure "
         "jump sigma x curvature at the surface (physics where the curvature is resolved; graphics card only). Share of the pool top steeper "
         "than 30 degrees, near the jets / away: as before 47 / 38 at 2 mm, 50 / 58 at 1.25 mm; calm layer 29 / 14 and 35 / 29; with "
         "surface tension 22 / 0.5 and 21 / 5; surface tension alone (no device) 33 / 14-28 at 2 mm in two single runs. Needs the solver "
         "fixes at a free surface. Applied on restart.");
    if (ui.water3DSurfaceSet >= 2 || (ui.water3DSurfaceSet < 0 && ui.water3DSolverFixes == 1)) {
        RowSliderFloat("Surface tension step factor##w3drig", &ui.water3DSurfaceTensionStep, 0.0f, 1.0f, ui.water3DSurfaceTensionStep <= 0.0f ? "%.2f (0.94 at 2 mm and up, else 0.235)" : "%.2f");
        ui.water3DSurfaceTensionStep = (ui.water3DSurfaceTensionStep <= 0.0f) ? 0.0f : std::clamp(ui.water3DSurfaceTensionStep, 0.05f, 1.0f);
        Help(K::Device, "Settings::water3DSurfaceTensionStep (VIZIOR_WATER3D_SURFACE_STEP; Water3DRun --surface-step; Params::capillaryStepFactor)",
             "Surface tension as an explicit force limits the time step to this factor times sqrt(rho dx^3 / (4 pi sigma)): 0.235 gives 0.69 ms "
             "at 2 mm (2.4 times the steps) and 0.34 ms at 1.25 mm (2.7 times). Measured: at 2 mm 0.94 costs no extra steps and the pool is as "
             "smooth (22 / 3); at 1.25 mm the pool away from the jets gets rougher as the factor grows (5 % steeper than 30 degrees at 0.235, "
             "17 % at 0.47, 28 % at 0.94). Left at 0 the factor is therefore 0.94 at cells of 2 mm and coarser and 0.235 at finer cells "
             "(since 2026-12-04; set 0.235 here for the steps before). Known limit at 0.94: a large drop at rest (10 cells across) breaks up; "
             "the rig has none.");
    }
    RowInputText("Solver settings by name##w3drig", ui.water3DParamOverrides, sizeof(ui.water3DParamOverrides));
    Help(K::Device, "Settings::water3DParamOverrides (VIZIOR_WATER3D_PARAM=\"name=value;name=value\"; Water3DRun --param NAME=VALUE)",
         "Any solver setting by its name in MACWater3D::Params, applied last, after everything above; separate several with ';'. A name or "
         "value that cannot be read, or a setting the scene was built with (cell count, border, two-phase), refuses the start with a "
         "message below. Applied on restart.");
    if (ui.water3DRecipeRefused[0] != '\0') KeyValueWarn(true, "Last start refused", "%s", ui.water3DRecipeRefused);
    KeyValue("Takes effect", "%s", "at the next restart of the scene");
}

// The rig's set-up (2026-11-29, Scene tab, shown while the start scene is the rig; applied on restart; Water3DSetup::seedRig).
// Every dimension the CAD drawing does not give is an estimate (reports/rig-scene-2026-11-29.md lists them).
static void Water3DRigSceneGroup(Frame& f) {
    Settings& ui = f.ui;
    Anchor("water3d-rig");
    Group("Rig (applied on restart)");
    static const char* const modeItems[] = { "Start empty (open trough, fills up)", "Start full (lid, full of water)",
                                             "Start filled (open trough, at rest to the notch)" };
    ui.water3DRigMode = std::clamp(ui.water3DRigMode, 0, 2);
    RowCombo("Start mode##w3drig", &ui.water3DRigMode, modeItems, 3);
    Help(K::Physics, "Settings::water3DRigMode (Water3DSetup::seedRig; VIZIOR_WATER3D_RIG_MODE=empty|full)",
         "Start empty: the open trough of the drawing. The holes' jets fall onto the dry floor, the trough fills, and once the water reaches the "
         "notch in the right wall it runs out through it: a flow with a free surface and gravity, on the solver path of the tank scenes (air is empty "
         "space at zero pressure: no bubbles, no foam, no surface tension). The accuracy work of plan steps 8-14 does not cover it. "
         "Start full: the same trough with a lid, completely full of water; the water leaves through the notch (its opening under the lid). "
         "That is the channel's tested full-box solver (wall friction, the fixes after step 14): the trustworthy reference of this geometry. "
         "The real open rig behaves like Start empty unless it gets a lid and is run full. Start filled: Start empty with the water already "
         "up to the notch's sill, at rest (skips the 20 s of filling; the first seconds then show the jets starting in still water).");
    static const char* const inletItems[] = { "One large hole (25 mm)", "Four holes in a row (12 mm)", "Five holes, 3 over 2 (12 mm)", "Eight holes, 4 over 4 (10 mm)" };
    ui.water3DRigInlet = std::clamp(ui.water3DRigInlet, 0, Water3DSetup::kRigInletCount - 1);
    RowCombo("Inlet plate##w3drig", &ui.water3DRigInlet, inletItems, Water3DSetup::kRigInletCount);
    Help(K::Setup, "Settings::water3DRigInlet (Water3DSetup::rigHoles; VIZIOR_WATER3D_RIG_INLET=1|4|5|8)",
         "The swappable plate in the left wall, as drawn: one large hole; four in a row (the plate built into the drawing); five, three over two; "
         "eight, four over four. The rest of the wall is solid. The drawing gives no dimensions: diameters and positions are estimates from its "
         "proportions (one hole 25 mm, its centre 44 mm up; the row 12 mm holes 44 mm up, 22 mm apart; the two-row plates 60 and 26 mm up). "
         "Correct them with the real numbers (the hole diameter below; positions in Water3DSetup::rigHoles).");
    RowSliderFloat("Hole diameter (mm)##w3drig", &ui.water3DRigHoleMM, 0.0f, 40.0f, ui.water3DRigHoleMM <= 0.0f ? "%.1f (the plate's own)" : "%.1f");
    ui.water3DRigHoleMM = std::clamp(ui.water3DRigHoleMM, 0.0f, 60.0f);
    Help(K::Setup, "Settings::water3DRigHoleMM (VIZIOR_WATER3D_RIG_HOLE_MM)",
         "Every hole's diameter; 0 = the plate's own (25, 12, 12 or 10 mm). At 2 mm cells a 10 mm hole is 5 cells across: the jet's core is "
         "resolved, its shear layer is not (the report's table gives the trustworthy flow range per plate).");
    RowSliderFloat("Jet contraction##w3drig", &ui.water3DRigContraction, 0.3f, 1.0f, "%.2f");
    ui.water3DRigContraction = std::clamp(ui.water3DRigContraction, 0.3f, 1.0f);
    Help(K::Physics, "Settings::water3DRigContraction (VIZIOR_WATER3D_RIG_CC)",
         "The jet's area over the hole's. 1: the jet fills the hole (rounded or thick-walled holes). A sharp-edged hole in a thin plate contracts "
         "to about 0.62 of its area (vena contracta) and its jet is 1.6 x faster for the same flow. The chamber behind the plate is not simulated: "
         "the jets leave the wall with the set flow, shared between the holes by area, uniform over each jet.");
    RowSliderFloat("Outlet notch width (mm)##w3drig", &ui.water3DRigNotchWMM, 10.0f, 100.0f, "%.1f");
    ui.water3DRigNotchWMM = std::clamp(ui.water3DRigNotchWMM, 4.0f, Water3DSetup::kRigWidthMM);
    Help(K::Setup, "Settings::water3DRigNotchWMM (VIZIOR_WATER3D_RIG_NOTCH_W_MM)",
         "The right wall stands to the full height; the water leaves only through a rectangular notch cut into its top edge, centred (the user's "
         "drawing of 2026-11-29: 80 mm wide, 25 mm deep). Its width here.");
    RowSliderFloat("Outlet notch depth (mm)##w3drig", &ui.water3DRigNotchDMM, 5.0f, 60.0f, "%.1f");
    ui.water3DRigNotchDMM = std::clamp(ui.water3DRigNotchDMM, 2.0f, Water3DSetup::kRigHeightMM);
    Help(K::Setup, "Settings::water3DRigNotchDMM (VIZIOR_WATER3D_RIG_NOTCH_D_MM)",
         "How deep the notch is cut into the wall's top edge (25 mm). The wall's top is the sill + this depth (100 mm, the side walls' height, "
         "with the defaults).");
    RowSliderFloat("Notch sill height (mm)##w3drig", &ui.water3DRigSillMM, 40.0f, 98.0f, "%.1f");
    ui.water3DRigSillMM = std::clamp(ui.water3DRigSillMM, 4.0f, Water3DSetup::kRigHeightMM - 2.0f);
    Help(K::Setup, "Settings::water3DRigSillMM (VIZIOR_WATER3D_RIG_SILL_MM)",
         "The notch's lower edge above the inner floor: 75 mm, an estimate (in the drawing the notch is 0.235 of an outer wall about 105 mm high; "
         "with a floor about 5 mm thick its sill is 75 mm above the inside floor; confirm it). Start empty: the level settles at the sill plus the "
         "head the flow needs through the notch (about 11-12 mm at 0.2 L/s); the notch's top edge is the rim, so above about 0.5 L/s the real "
         "rig would overflow the whole wall. Start full: the notch's opening under the lid is the outlet.");
    static const char* const plateNames[3] = { "A (front wall)", "B (back wall)", "C (front wall)" };
    for (int q = 0; q < 3; ++q) {
        char label[96];
        std::snprintf(label, sizeof(label), "Plate %s at (mm)##w3drigx%d", plateNames[q], q);
        RowSliderFloat(label, &ui.water3DRigPlateXMM[q], 10.0f, 490.0f, "%.0f");
        ui.water3DRigPlateXMM[q] = std::clamp(ui.water3DRigPlateXMM[q], 0.0f, Water3DSetup::kRigTroughMM);
        Help(K::Setup, "Settings::water3DRigPlateXMM (VIZIOR_WATER3D_RIG_PLATE_X=XA,XB,XC)",
             "Where the plate's pin stands, in mm from the inlet wall: 135, 215, 235 by default (the step-6 channel's plates, turned with the "
             "channel; the drawing's pins measure 138, 215, 239 mm). A and C stand on the front wall (z = 0, nearest the starting camera), B on "
             "the back wall. Each plate: 52 mm from the pin to its tip, 8 mm thick, from the floor to the top.");
        std::snprintf(label, sizeof(label), "Plate %s angle (deg)##w3driga%d", plateNames[q], q);
        RowSliderFloat(label, &ui.water3DRigPlateDeg[q], 0.0f, 180.0f, "%.0f");
        ui.water3DRigPlateDeg[q] = std::clamp(ui.water3DRigPlateDeg[q], 0.0f, 180.0f);
        Help(K::Setup, "Settings::water3DRigPlateDeg (VIZIOR_WATER3D_RIG_PLATE_DEG=A,B,C)",
             "The plate's angle from the downstream direction, as the pin is turned: 90 = straight across, below 90 the tip points downstream, "
             "above 90 upstream. Default 120, 120, 60: 60 degrees from the wall, A and B pointing upstream, C downstream, as drawn. Applied on "
             "restart (the pin is turned between runs, not while the water flows).");
    }
    Check("Pins##w3drig", &ui.water3DRigPins);
    Help(K::Setup, "Settings::water3DRigPins (VIZIOR_WATER3D_RIG_PINS)", "The round pins at the plates' feet as solids (10 mm, their axes in the wall's surface; estimate).");
    static const char* const frictionItems[] = { "The mode's default", "Free slip", "No-slip (wall friction)" };
    int friction = std::clamp(ui.water3DRigFriction, -1, 1) + 1;
    if (RowCombo("Walls##w3drig", &friction, frictionItems, 3)) ui.water3DRigFriction = friction - 1;
    Help(K::Physics, "Settings::water3DRigFriction (VIZIOR_WATER3D_RIG_FRICTION=0|1)",
         "Whether the walls, the plates and the outlet wall hold the water at their surface (no-slip, real water) or let it slide (free slip, a "
         "simplification). Default: no-slip when full (as the channel, plan step 11), free slip when empty (as every free-surface scene so far; "
         "wall friction at a free surface is not tested yet).");
    RowSliderFloat("Air above the rim (mm)##w3drig", &ui.water3DRigAirMM, 0.0f, 60.0f, ui.water3DRigAirMM <= 0.0f ? "%.0f (a lid at the rim)" : "%.0f");
    ui.water3DRigAirMM = std::clamp(ui.water3DRigAirMM, 0.0f, 200.0f);
    Help(K::Setup, "Settings::water3DRigAirMM (VIZIOR_WATER3D_RIG_AIR_MM; Water3DRun --rig-air-mm H)",
         "0: the grid ends at the trough's rim (a lid there: water that reaches it is held back, which a real open trough does not do). Above "
         "0: that much open air above the rim; water that goes over the side or inlet walls, or out of the top, is removed and counted as "
         "spilled. Graphics card only; start empty or filled. Applied on restart.");
    RowSliderFloat("Fill height at the start (mm)##w3drig", &ui.water3DRigFillMM, 0.0f, 100.0f, ui.water3DRigFillMM <= 0.0f ? "%.0f (the mode's own)" : "%.0f");
    ui.water3DRigFillMM = std::clamp(ui.water3DRigFillMM, 0.0f, Water3DSetup::kRigHeightMM);
    Help(K::Setup, "Settings::water3DRigFillMM (VIZIOR_WATER3D_RIG_FILL_MM; Water3DRun --rig-fill-mm H)",
         "Above 0: the trough starts at rest filled to this height above the floor (start empty or filled; not start full). 0: the mode's "
         "own start (empty: dry; filled: up to the notch's sill).");
    // The flow straightener (plan step 61; viewer switch 2026-12-03): Water3DSetup::rigStraightenerSpecs, the same builder and
    // defaults as Water3DRun --rig-straightener 1 --straight-*; built before the water is put in (Water3DSetup::seedRig).
    Anchor("water3d-rig-straightener");
    Check("Flow straightener##w3drig", &ui.water3DRigStraightener);
    Help(K::Setup, "Settings::water3DRigStraightener (Water3DSetup::addRigStraightener; VIZIOR_WATER3D_RIG_STRAIGHTENER=1; Water3DRun --rig-straightener 1)",
         "Adds two solids behind the inlet wall that calm the flow before it reaches the plates: a solid baffle across the trough that the holes' jets "
         "hit, then a plate full of square holes from the floor to the top. Not part of the user's CAD: an addition of plan step 61, which measured "
         "the turbulence before plate A 4-5 times lower at 0.2 L/s and clean vortex shedding at 0.1 L/s with no-slip walls. It holds the water back a "
         "little (about 1 mm higher at the inlet end at 0.2 L/s), so above about 0.3 L/s the inlet end of a real open trough would overflow. Applied "
         "on restart. It stands in the trough before the water is put in (since 2026-12-03; before, a filled or full start put the water first "
         "and the straightener pushed about 31 mL of it aside at the first step, so the start was not at rest).");
    if (ui.water3DRigStraightener) {
        RowSliderFloat("Baffle at (mm)##w3drigsbx", &ui.water3DRigStraightBaffleXMM, 0.0f, 120.0f, ui.water3DRigStraightBaffleXMM <= 0.0f ? "%.0f (no baffle)" : "%.0f");
        ui.water3DRigStraightBaffleXMM = std::clamp(ui.water3DRigStraightBaffleXMM, 0.0f, Water3DSetup::kRigTroughMM);
        Help(K::Setup, "Settings::water3DRigStraightBaffleXMM (Water3DRun --straight-baffle-x)",
             "The baffle's upstream face, in mm from the inlet wall (21). 0 = no baffle. Keep it upstream of the plate with holes and of plate A.");
        RowSliderFloat("Baffle bottom (mm)##w3drigsblo", &ui.water3DRigStraightBaffleLoMM, 0.0f, 100.0f, "%.0f");
        RowSliderFloat("Baffle top (mm)##w3drigsbhi", &ui.water3DRigStraightBaffleHiMM, 0.0f, 100.0f, "%.0f");
        ui.water3DRigStraightBaffleLoMM = std::clamp(ui.water3DRigStraightBaffleLoMM, 0.0f, Water3DSetup::kRigHeightMM);
        ui.water3DRigStraightBaffleHiMM = std::clamp(ui.water3DRigStraightBaffleHiMM, ui.water3DRigStraightBaffleLoMM, Water3DSetup::kRigHeightMM);
        Help(K::Setup, "Settings::water3DRigStraightBaffleLoMM / HiMM (Water3DRun --straight-baffle-y LO,HI)",
             "The baffle's lower and upper edge above the floor (21 and 67 mm): it covers the holes' height, the water passes under it along the "
             "floor and over it.");
        RowSliderFloat("Plate with holes at (mm)##w3drigspx", &ui.water3DRigStraightPlateXMM, 0.0f, 120.0f, ui.water3DRigStraightPlateXMM <= 0.0f ? "%.0f (no plate)" : "%.0f");
        ui.water3DRigStraightPlateXMM = std::clamp(ui.water3DRigStraightPlateXMM, 0.0f, Water3DSetup::kRigTroughMM);
        Help(K::Setup, "Settings::water3DRigStraightPlateXMM (Water3DRun --straight-plate-x)",
             "The plate with holes, its upstream face in mm from the inlet wall (57). 0 = no plate. It stands across the whole width, from the floor "
             "to the top.");
        RowSliderFloat("Hole size (mm)##w3drigsh", &ui.water3DRigStraightHoleMM, 4.0f, 30.0f, "%.1f");
        ui.water3DRigStraightHoleMM = std::clamp(ui.water3DRigStraightHoleMM, 1.0f, Water3DSetup::kRigWidthMM);
        Help(K::Setup, "Settings::water3DRigStraightHoleMM (Water3DRun --straight-hole-mm)",
             "The plate's square holes (12 mm, 6 cells at 2 mm). Smaller holes are not resolved by the grid: below about 3 cells the plate acts as "
             "a wall with leaks, not as a screen.");
        RowSliderFloat("Bar width (mm)##w3drigsb", &ui.water3DRigStraightBarMM, 2.0f, 20.0f, "%.1f");
        ui.water3DRigStraightBarMM = std::clamp(ui.water3DRigStraightBarMM, 0.5f, Water3DSetup::kRigWidthMM);
        Help(K::Setup, "Settings::water3DRigStraightBarMM (Water3DRun --straight-bar-mm)", "The bars between the holes (4 mm, 2 cells).");
        RowSliderFloat("Thickness (mm)##w3drigst", &ui.water3DRigStraightThickMM, 2.0f, 20.0f, "%.1f");
        ui.water3DRigStraightThickMM = std::clamp(ui.water3DRigStraightThickMM, 0.5f, 50.0f);
        Help(K::Setup, "Settings::water3DRigStraightThickMM (Water3DRun --straight-thick-mm)", "The baffle's and the plate's thickness along the flow (4 mm, 2 cells).");
        RowSliderFloat("Hole pattern shift (mm)##w3drigso", &ui.water3DRigStraightOffsetMM, 0.0f, 10.0f, "%.1f");
        ui.water3DRigStraightOffsetMM = std::clamp(ui.water3DRigStraightOffsetMM, 0.0f, 20.0f);
        Help(K::Device, "Settings::water3DRigStraightOffsetMM (Water3DRun --straight-offset-mm)",
             "Where the hole pattern starts, from the front wall and the floor (1 mm). At 2 mm cells 1 mm puts every face of the plate in the middle "
             "of a cell, so no face lies on a cell boundary, where rounding would decide whether a row of faces is open.");
    }
    KeyValue("Straightener running", "%s", ui.water3DRigStraightenerRunning ? "yes" : "no");
    float sig[kWater3DRigSigLen];
    Water3DSetup::rigSignature(ui, sig);
    bool pending = ui.water3DSceneRunning != kWater3DSceneRig;
    for (int k = 0; k < kWater3DRigSigLen && !pending; ++k) pending = sig[k] != ui.water3DRigRunningSig[k];
    PendingNote(pending, pending ? "Not applied yet: Apply and restart." : "Applied: the running rig is set up like this.");
    if (ApplyButton("Apply and restart##w3drig", pending)) f.actions.applyWater3DGridRequested = true;
    Help(K::Setup, "Actions::applyWater3DGridRequested", "Rebuilds the rig with the settings above and restarts it; the water in the tank is lost.");
    KeyValue("Trough inside", "%.0f x %.0f x %.0f mm", Water3DSetup::kRigTroughMM, Water3DSetup::kRigHeightMM, Water3DSetup::kRigWidthMM);
    KeyValue("Outlet wall", "%.0f mm thick, chamber %.0f mm behind it", Water3DSetup::kRigWeirThickMM, Water3DSetup::kRigChamberMM);
    Readout("The chamber behind the outlet wall is a numerical part: the real water falls outside the trough; here it falls into the "
            "chamber and leaves through its far face.");
}

void Water3DSceneTab(Frame& f) {
    Settings& ui = f.ui;
    const MACWater3D& w = f.water3D;
    Anchor("water3d");

    Group("Running now");
    {
        const int n = w.liquidParticleCountNow();
        const MACWater3D::Vec3 tank = w.tankInterior();
        KeyValue("Tank inside, W x H x D", "%.4g x %.4g x %.4g m", tank.x, tank.y, tank.z);
        KeyValue("Grid", "%d x %d x %d cells", w.nx, w.ny, w.nz);
        KeyValue("Cell size", "%.4g mm", 1000.0f * w.dx);
        KeyValue("Liquid volume", "%.5f L", LiveNum(1000.0 * (double)n * w.particleVolume(), 1.0e-6, 1000.0));
        KeyValue("Liquid mass", "%.5f kg", LiveNum((double)n * w.particleMass(), 1.0e-6, 1000.0));
        KeyValue("Liquid particles", "%d", LiveInt(n));
        if (g_readoutWrapForTest) {   // negative control of the read-out test: the wrapping line of before 2026-11-12
            KeyValue("Liquid (old style)", "%.4g L, %.4g kg (%d particles)", LiveNum(1000.0 * (double)n * w.particleVolume(), 1.0e-6, 1000.0),
                     LiveNum((double)n * w.particleMass(), 1.0e-6, 1000.0), LiveInt(n));
        }
    }

    Group("Start scene (applied on restart)");
    {
        static const char* const sceneItems[] = { "Empty tank", "Dam break", "Pool", "Bubble in a pool (two-phase)", "Bottle over a pool (two-phase)",
                                                  "Channel with inlet and ink (500 x 100 x 100 mm)",
                                                  "Rig: trough, holes in the left wall, low right wall (500 x 100 x 100 mm)" };
        ui.water3DScene = std::clamp(ui.water3DScene, 0, kWater3DSceneCount - 1);
        const int sceneBefore = ui.water3DScene;
        RowCombo("Start scene", &ui.water3DScene, sceneItems, kWater3DSceneCount);
        if (ui.water3DScene == kWater3DSceneChannel && sceneBefore != kWater3DSceneChannel) ApplyChannelTank(ui);   // the channel has its own tank
        if (ui.water3DScene == kWater3DSceneRig && sceneBefore != kWater3DSceneRig) { ApplyRigTank(ui); SetWater3DRigCamera(ui, 0); }   // so has the rig (2026-11-29), seen from above
        Help(K::Setup, "ui.water3DScene (VIZIOR_WATER3D_SCENE)",
             "What is in the tank after a restart. Empty tank: fill it with the nozzle emitter or the brush. Dam break: a column in one corner. "
             "Pool: water to 40 % of the height. Bubble and Bottle are two-phase test scenes: turn on two-phase air (Fluid tab) first. "
             "These are fractions of the grid, so they fit any tank. Channel: the dataset channel (plan steps 6-9, the same set-up as Water3DRun "
             "--scene channel --inlet 1 --ink 1): picking it sets the tank to 500 x 100 x 100 mm at 2 mm cells; full of water, three plates, "
             "inlet 0.2 L/s on the left face (ramped over 1 s; Sources tab > Inlet changes it while it runs), outlet on the right, gravity folded "
             "into the pressure; ink in the Sources tab. About 2.9 million particles: it runs at about a fifth of real time on the graphics card. "
             "Rig: the trough of the CAD drawing (the channel turned 90 degrees): water comes in through holes in the left wall, three plates stand "
             "on vertical pins at the side walls, the water leaves through a notch in the right wall; it starts empty and fills (or full, with a "
             "lid): its own settings below. Picking it sets the tank to 526 x 100 x 100 mm (the trough, the outlet wall and a catch chamber behind it) "
             "and turns the camera to look from above.");
        static const char* const solidItems[] = { "None", "Glass on the floor", "Pipe along x", "Sphere", "Tilted box" };
        ui.water3DSolid = std::clamp(ui.water3DSolid, 0, 4);
        RowCombo("Solid", &ui.water3DSolid, solidItems, 5);
        Help(K::Setup, "ui.water3DSolid (VIZIOR_WATER3D_SOLID, MACWater3D::solidPreset)",
             "A solid in the tank, sized by it: a glass on the floor (inner radius a quarter of the width, 0.6 of the height), a pipe along x "
             "through the middle closed at its left end (put the nozzle inside it in the Sources tab), a sphere or a plate tilted 30 degrees "
             "under the tap. Solids are signed distance fields with cut cells: the pressure solve weighs every cell face by its open area, so "
             "curved and tilted walls are not staircases. Walls thinner than 2 cells are thickened outwards (they would leak). "
             "Water3DBackendCompare --solid-export writes the solid as an OBJ for Houdini.");
        KeyValue("Solids in the tank", "%d", LiveInt(w.solidCount()));
    }

    Water3DRecipeGroup(f);
    if (ui.water3DScene == kWater3DSceneRig) Water3DRigSceneGroup(f);

    Group("Tank and grid (applied on restart)");
    RowChoice("Size given as", &ui.water3DTankMode, "Tank in metres", true, "Grid cells");
    Help(K::Setup, "ui.water3DTankMode (MACWater3D::gridForTank)",
         "Tank in metres: give the tank's inner size (inside the solid walls) and a cell size; the grid counts follow with the walls added outside, "
         "so the same tank can be run at two cell sizes and keeps its interior. Grid cells: give the cell counts and the length of the longest side, "
         "solid borders included.");
    Water3DTankToGrid(ui, w);
    if (ui.water3DTankMode) {
        float tank[3] = {ui.water3DTankWidth, ui.water3DTankHeight, ui.water3DTankDepth};
        if (RowInputFloat3("Tank W x H x D (m)", tank, "%.4f")) {
            ui.water3DTankWidth = std::max(1.0e-4f, tank[0]);
            ui.water3DTankHeight = std::max(1.0e-4f, tank[1]);
            ui.water3DTankDepth = std::max(1.0e-4f, tank[2]);
        }
        Help(K::Setup, "ui.water3DTankWidth / Height / Depth", "Inner size of the tank in metres: width (x), height (y), depth (z), measured inside the solid walls.");
        RowInputFloat("Cell size (mm)", &ui.water3DCellSizeMM, 0.1f, 1.0f, "%.4g");
        Help(K::Setup, "ui.water3DCellSizeMM", "Side of one grid cell in millimetres. The pour and pipe experiments use about 1 mm; memory and time grow with 1 / size^3.");
        Water3DTankToGrid(ui, w);
    } else {
        RowInputInt("Grid nx (cells)", &ui.water3DNX, 8, 32);
        Help(K::Setup, "ui.water3DNX", "Cells along x (width), the 2 wall cells on each side included.");
        RowInputInt("Grid ny (cells)", &ui.water3DNY, 8, 32);
        Help(K::Setup, "ui.water3DNY", "Cells along y (height), wall cells included.");
        RowInputInt("Grid nz (cells)", &ui.water3DNZ, 8, 32);
        Help(K::Setup, "ui.water3DNZ", "Cells along z (depth), wall cells included.");
        ui.water3DNX = std::max(1, ui.water3DNX);
        ui.water3DNY = std::max(1, ui.water3DNY);
        ui.water3DNZ = std::max(1, ui.water3DNZ);
        RowInputFloat("Box size (m)", &ui.water3DBoxSize, 0.01f, 0.1f, "%.4f");
        Help(K::Setup, "ui.water3DBoxSize (VIZIOR_WATER3D_BOX_SIZE)",
             "Length of the longest side of the grid in metres, solid borders included, 0.01 to 100; cell size = box size / longest grid side. "
             "Gravity, viscosity, densities, surface tension and source speeds stay in SI units at every size; the brush and the start scenes are fractions of the box.");
    }
    ui.water3DBoxSize = Water3DPendingBoxSize(ui);
    {
        const float dx = Water3DPendingCellSize(ui);
        const long long cells = (long long)ui.water3DNX * (long long)ui.water3DNY * (long long)ui.water3DNZ;
        KeyValue("Grid", "%d x %d x %d cells", ui.water3DNX, ui.water3DNY, ui.water3DNZ);
        KeyValue("Total cells", "%.4f million", 1.0e-6 * (double)cells);
        KeyValue("Cell size", "%.4g mm", 1000.0f * dx);
        KeyValue("Box, walls included", "%.4g x %.4g x %.4g m", ui.water3DNX * dx, ui.water3DNY * dx, ui.water3DNZ * dx);
        KeyValue("Tank inside, W x H x D", "%.4g x %.4g x %.4g m", (ui.water3DNX - 4) * dx,
                 (ui.water3DNY - (ui.water3DOpenTop ? 2 : 4)) * dx, (ui.water3DNZ - 4) * dx);
        if (ui.water3DTankMode) {
            Readout(ui.water3DOpenTop ? "The grid has walls of 2 cells outside the tank, none on the open top."
                                      : "The grid has walls of 2 cells outside the tank.");
        }
        const bool running = w.nx > 1 && w.ny > 1 && w.nz > 1;
        const bool sizeApplied = running && w.nx == ui.water3DNX && w.ny == ui.water3DNY && w.nz == ui.water3DNZ &&
                                 std::fabs(w.dx - dx) <= 1.0e-5f * dx;
        bool rigPending = false;   // the rig's set-up (2026-11-29): what it was started with against the settings
        if (ui.water3DScene == kWater3DSceneRig && ui.water3DSceneRunning == kWater3DSceneRig) {
            float sig[kWater3DRigSigLen];
            Water3DSetup::rigSignature(ui, sig);
            for (int k = 0; k < kWater3DRigSigLen; ++k) rigPending = rigPending || sig[k] != ui.water3DRigRunningSig[k];
        }
        const bool pending = (running && !sizeApplied) || (ui.water3DScene != ui.water3DSceneRunning) || (ui.water3DSolid != ui.water3DSolidRunning) || rigPending;
        if (pending) {
            char line[256];
            std::snprintf(line, sizeof(line), "Not applied yet. Running now: %d x %d x %d cells of %.4g mm, box %.4g x %.4g x %.4g m%s.",
                          w.nx, w.ny, w.nz, 1000.0f * w.dx, w.nx * w.dx, w.ny * w.dx, w.nz * w.dx,
                          (ui.water3DScene != ui.water3DSceneRunning) ? ", another start scene"
                          : (ui.water3DSolid != ui.water3DSolidRunning) ? ", another solid" : rigPending ? ", the rig set up otherwise" : "");
            PendingNote(true, line);
        }
        if (ApplyButton("Apply and restart##w3d", pending)) f.actions.applyWater3DGridRequested = true;
        Help(K::Setup, "Actions::applyWater3DGridRequested",
             "Rebuilds the tank with the size and start scene above and restarts the simulation; the liquid in the tank is lost. "
             "\"Reset workspace\" in the Vizior Hub does the same.");
    }

    Group("Top of the tank (takes effect at once)");
    Check("Open top (outflow)", &ui.water3DOpenTop);
    Help(K::Physics, "MACWater3D::Params::openTop",
         "Open: the top is a free surface and liquid that crosses it leaves the box. Closed: the top is a wall, nothing is lost. "
         "With the tank in metres an open top has no wall cells, so the grid changes by 2 cells on the next restart.");
    KeyValue("Left through the top", "%d particles", LiveInt(w.stats().particlesLeftDomain));

    Group("Particles");
    RowSliderInt("Particles per cell", &ui.water3DParticlesPerCell, 1, 16);
    Help(K::Setup, "MACWater3D::Params::particlesPerCell", "Liquid particles seeded per cell (8 = 2 x 2 x 2). More particles: smoother surface, more memory and time.");
    RowInputInt("Max particles", &ui.water3DMaxParticles, 100000, 1000000);
    ui.water3DMaxParticles = std::clamp(ui.water3DMaxParticles, 10000, 50000000);
    Help(K::Setup, "MACWater3D::Params::maxParticles",
         "Particle budget, 10 000 to 50 million. Two-phase air fills every cell with air particles, so the viewer raises this by itself when two-phase is turned on or a scene needs more.");
    KeyValue("Particles in the tank", "%d", LiveInt(w.stats().particleCount));
    KeyValue("Liquid cells", "%d", LiveInt(w.stats().liquidCells));
    if (w.stats().cudaEnabled) KeyValue("GPU memory in use", "%.1f %%", LiveNum(100.0f * w.stats().deviceMemoryFraction, 0.0, 100.0));

    if (DefaultsButton("Water 3D scene")) {
        const Settings& d = Defaults();
        ui.water3DScene = d.water3DScene;
        ui.water3DSolid = d.water3DSolid;
        ui.water3DTankMode = d.water3DTankMode;
        ui.water3DTankWidth = d.water3DTankWidth;
        ui.water3DTankHeight = d.water3DTankHeight;
        ui.water3DTankDepth = d.water3DTankDepth;
        ui.water3DCellSizeMM = d.water3DCellSizeMM;
        ui.water3DNX = d.water3DNX;
        ui.water3DNY = d.water3DNY;
        ui.water3DNZ = d.water3DNZ;
        ui.water3DBoxSize = d.water3DBoxSize;
        ui.water3DOpenTop = d.water3DOpenTop;
        ui.water3DParticlesPerCell = d.water3DParticlesPerCell;
        ui.water3DMaxParticles = d.water3DMaxParticles;
    }
}

void Water3DFluidTab(Frame& f) {
    Settings& ui = f.ui;
    const MACWater3D& w = f.water3D;

    Group("Liquid");
    WaterBodyForceRows(ui, true);
    if (ui.water3DSceneRunning == kWater3DSceneChannel) {
        Readout("Channel: the solver runs with gravity 0. In a closed conduit full of water gravity only adds the hydrostatic pressure, which moves "
                "nothing, and the outlet at p = 0 could not hold it; the setting above is kept for the other scenes.");
    }
    if (ui.water3DSceneRunning == kWater3DSceneRig) {   // 2026-11-29
        Readout(ui.water3DRigModeRunning == 1
                ? "Rig, started full: gravity 0 in the solver, folded into the pressure as in the channel (closed and full of water)."
                : "Rig, started empty: the solver runs with the gravity above; the water has a free surface (air = empty space at zero pressure).");
    }
    RowSliderFloat("Viscosity (m^2/s)", &ui.water3DViscosity, 0.0f, 1.0e-3f, "%.2e", ImGuiSliderFlags_Logarithmic);
    Help(K::Physics, "MACWater3D::Params::viscosity", "Kinematic viscosity: water 1e-6, glycerol about 1e-3 m^2/s. Ctrl+click to type a value.");
    KeyValue("Density", "%.0f kg/m^3 (fixed in the solver)", w.pressureToPascal());

    Anchor("water3d-twophase");
    Group("Air");
    Check("Two-phase air (MultiFLIP)", &ui.water3DTwoPhase);
    Help(K::Physics, "MACWater3D::Params::twoPhase",
         "Boyd & Bridson 2012: the air is a second incompressible fluid with its own particles and velocity field, so trapped air, bubbles, "
         "gulping and buoyancy appear. Off: the air is empty space at zero pressure. Runs on the CPU and the CUDA backend; about ten times the cost.");
    if (ui.water3DTwoPhase) {
        RowSliderFloat("Air density (kg/m^3)", &ui.water3DAirDensity, 0.1f, 200.0f, "%.2f", ImGuiSliderFlags_Logarithmic);
        Help(K::Physics, "MACWater3D::Params::airDensity", "Density of the air: 1.2 kg/m^3 at room conditions. A heavier \"air\" (10 to 100) is easier for the pressure solve but is no longer air.");
        RowSliderFloat("Surface tension (N/m)", &ui.water3DSurfaceTension, 0.0f, 0.2f, "%.3f");
        Help(K::Physics, "MACWater3D::Params::surfaceTension", "Pressure jump sigma x curvature at the interface (water: 0.073 N/m). Needs small time steps.");
        Check("Closed air pockets keep their volume", &ui.water3DPocketVolume);
        Help(K::Device, "MACWater3D::Params::twoPhasePocketVolume",
             "Numerical device that enforces a physical fact: air trapped under water is nearly incompressible. Every air region that is not connected "
             "to the air above the pool keeps a target volume (merging adds, splitting shares, injected air adds, reaching the surface drops it) and a "
             "divergence source in its cells holds it. Off: a moving bubble shrinks (11 percent in 0.1 s at 5 cells radius). Its time constant and "
             "smallest pocket are in Advanced > Two-phase numerics.");
        if (ui.water3DPocketVolume) {
            const MACWater3D::Stats& ps = w.stats();
            KeyValue("Pockets held", "%d", LiveInt(ps.airPocketCount, 0, 99999));
            KeyValue("Pocket volume", "%.5f L", LiveNum(1000.0 * (double)ps.airPocketVolume, 1.0e-6, 1000.0));
            KeyValue("Pocket target", "%.5f L", LiveNum(1000.0 * (double)ps.airPocketTarget, 1.0e-6, 1000.0));
            KeyValue("Worst pocket error", "%.2f %%", LiveNum(100.0 * (double)ps.airPocketMaxError, 0.0, 999.99));
        }
        const MACWater3D::Stats& st = w.stats();
        KeyValue("Liquid particles", "%d", LiveInt(st.liquidParticleCount));
        KeyValue("Air particles", "%d", LiveInt(st.airParticleCount));
    } else {
        Readout("Single phase. Air density, surface tension, bubbles, the air brush, the air nozzle and the geyser need two-phase air.");
    }

    if (DefaultsButton("Water 3D fluid")) {
        const Settings& d = Defaults();
        ui.waterGravity = d.waterGravity;
        ui.water3DViscosity = d.water3DViscosity;
        ui.water3DTwoPhase = d.water3DTwoPhase;
        ui.water3DAirDensity = d.water3DAirDensity;
        ui.water3DSurfaceTension = d.water3DSurfaceTension;
        ui.water3DPocketVolume = d.water3DPocketVolume;
    }
}

// The inlet's flow rate of the channel and the rig (2026-11-29), live: Water3DSetup::applyInflowControl ramps a changed rate
// in over 1 s (MACWater3D::setEmitterRateFactor, exact bookkeeping).  One row set for both scenes (rows that do not apply
// read 0), so nothing appears or disappears while it runs.
void Water3DInletGroup(Frame& f) {
    Settings& ui = f.ui;
    const MACWater3D& w = f.water3D;
    Anchor("water3d-inlet");
    Group("Inlet flow (channel and rig; takes effect at once)");
    const bool channel = ui.water3DSceneRunning == kWater3DSceneChannel, rig = ui.water3DSceneRunning == kWater3DSceneRig;
    if (!channel && !rig) Readout("The channel and the rig have an inlet with a flow rate of their own (Scene tab > Start scene); the other scenes use the nozzle emitter below.");
    ImGui::BeginDisabled(!channel && !rig);
    float* q = rig ? &ui.water3DRigLps : &ui.water3DChannelLps;
    RowSliderFloat("Flow rate (L/s)##w3din", q, 0.01f, 1.0f, "%.3f", ImGuiSliderFlags_Logarithmic);
    *q = std::clamp(*q, 0.001f, 2.0f);
    Help(K::Physics, "Settings::water3DChannelLps / water3DRigLps (Water3DSetup::applyInflowControl, MACWater3D::setEmitterRateFactor)",
         "The flow rate through the inlet: the channel's whole left face, or the sum over the rig's holes (shared by area). A change while the "
         "scene runs is ramped in along a half cosine over 1 s, so the water is not kicked; the solver owes exactly the ramp's volume, step by step. "
         "The channel's tested rate is 0.2 L/s (2 cm/s, Reynolds number 2000); up to 0.4 L/s its error bars grow by about a point, above that "
         "the 2 mm grid no longer resolves the wakes (reports/flow-look-2026-11-29.md). The rig's range: its report. Ctrl+click to type, or the row below. "
         "Water3DRun: --inlet-lps (channel), --rig-lps and --rate-at T:Q (rig).");
    RowInputFloat("Flow rate typed (L/s)##w3din", q, 0.01f, 0.1f, "%.4f");
    *q = std::clamp(*q, 0.001f, 2.0f);
    Help(K::Physics, "Settings::water3DChannelLps / water3DRigLps", "The same flow rate as a number (0.001 to 2 L/s).");
    const double applied = Water3DSetup::inflowAppliedLps(w, ui);
    const double nu = std::max(1.0e-12, (double)w.params.viscosity);
    const MACWater3D::Vec3 tank = w.tankInterior();
    double area = 0.0, d = 0.0, delivered = 0.0;
    const int openings = channel ? std::min(1, w.emitterCount()) : (rig ? w.emitterCount() : 0);
    double openMin = 1.0;   // the least open share of the openings (2026-12-04, bug scan P2-E1)
    for (int e = 0; e < openings; ++e) {
        const MACWater3D::EmitterReport r = w.emitterReport(e);
        area += r.area; delivered += r.delivered; d = r.hydraulicDiameter;
        if (r.valid) openMin = std::min(openMin, r.openShare);
    }
    const double setQ = 0.001 * (double)*q;
    const double speed = area > 0.0 ? setQ / area : 0.0;
    KeyValue("Flow now", "%.5f L/s", LiveNum(applied, 0.0, 99.0));
    KeyValue("Openings", "%d", LiveInt(openings, 0, 99));
    KeyValue("Mean speed at the set rate", "%.4f m/s", LiveNum(speed, 0.0, 999.0));
    KeyValue("Reynolds number", "%.0f", LiveNum(speed * d / nu, 0.0, 1.0e8));
    Help(K::Physics, "U x D / nu", "Channel: the mean speed over the face and the duct's hydraulic diameter (100 mm). Rig: a hole's jet speed and the jet's diameter.");
    KeyValueWarn(rig && d / std::max(1.0e-9, (double)w.dx) < 6.0, "Cells across an opening", "%.2f", LiveNum(d / std::max(1.0e-9, (double)w.dx), 0.0, 9999.0));
    Help(K::Limit, "diameter / cell size", "How many cells a hole's jet spans. Under about 6 the jet's shear layer is not resolved (warning colour): smaller cells or larger holes fix it.");
    KeyValueWarn(openMin < Water3DSetup::kOpeningOpenShareWarn, "Open part of an opening (least)", "%.1f %%", LiveNum(100.0 * std::min(1.0, openMin), 0.0, 100.0));
    Help(K::Limit, "MACWater3D::EmitterReport::openShare", "The share of an opening that emits. Under 98 % (warning colour) a part of the opening lies in a wall, "
         "in a solid or outside the tank: the open part then carries the opening's whole flow rate. Move the opening or make it smaller.");
    KeyValue("Delivered", "%.5f L", LiveNum(1000.0 * delivered, 0.0, 1.0e4));
    const double outL = 1000.0 * (double)w.stats().particlesLeftDomain * w.particleVolume();
    KeyValue("Left through the outlet", "%.5f L", LiveNum(outL, 0.0, 1.0e4));
    const double inside = 1000.0 * (double)w.liquidParticleCountNow() * w.particleVolume();
    KeyValue("Water in the tank", "%.5f L", LiveNum(inside, 0.0, 1.0e4));
    const double level = rig ? 0.001 * inside / Water3DSetup::rigFloorAreaM2(ui) : 0.0;
    const double crest = rig ? 0.001 * (double)ui.water3DRigSillMM : 0.0;
    if (rig) KeyValue("Mean level (rig, from the volume)", "%.2f mm", LiveNum(1000.0 * level, 0.0, 999.0));
    else KeyValue("Mean level (rig, from the volume)", "%s", "rig only");
    Help(K::Tool, "water in the tank / floor area", "The water in the tank over the trough's floor area (the plates and pins left out): the mean level. "
         "Start empty: it rises at the flow rate over the floor area until the water reaches the notch's sill. Start full: the trough's height.");
    if (rig) KeyValue("Notch sill (rig)", "%.2f mm", LiveNum(1000.0 * crest, 0.0, 999.0));
    else KeyValue("Notch sill (rig)", "%s", "rig only");
    (void)tank;
    ImGui::EndDisabled();
}

void Water3DEmitterGroup(Frame& f) {
    Settings& ui = f.ui;
    const MACWater3D& w = f.water3D;
    // The main loop turns these settings into the solver's emitter 0 (src/main.cpp), through the nozzle guards
    // (GuardEmitter, panels.h) and, for the geometry, when the control is released.
    Anchor("water3d-emitter");
    Group("Nozzle emitter (tap, bottle mouth, pipe end)");
    const bool channelScene = (ui.water3DSceneRunning == kWater3DSceneChannel) || (ui.water3DSceneRunning == kWater3DSceneRig);
    if (ui.water3DSceneRunning == kWater3DSceneChannel) {   // 2026-11-29: the inlet's real rate (Inlet flow above)
        char line[160];
        std::snprintf(line, sizeof(line), "Not used in the channel: its inlet (the whole left face, %.3f L/s) is the scene's own emitter.", ui.water3DChannelLps);
        WarningText(line);
    } else if (channelScene) {
        WarningText("Not used in the rig: its holes in the left wall are the scene's own emitters (Inlet flow above).");
    }
    ImGui::BeginDisabled(channelScene);
    Check("Nozzle emitter##w3dem", &ui.water3DEmitterOn);
    ImGui::EndDisabled();
    Help(K::Physics, "MACWater3D::EmitterSpec (emitter 0)",
         "A nozzle with an exact flow rate: every step it owes flow rate x step time, turned into particles with the remainder carried over, "
         "placed where the stream is at the end of the step. Its solid body sits behind the opening. This is the measured source: use it for runs "
         "whose flow rate is a label.");
    if (!ui.water3DEmitterOn || channelScene) return;

    Check("Tap open##w3dem", &ui.water3DEmitterFlowing);
    Help(K::Physics, "EmitterSpec::enabled", "Off: no flow, the nozzle body stays in the tank.");
    if (ui.water3DTwoPhase) {
        ImGui::SameLine();
        Check("Air nozzle##w3dem", &ui.water3DEmitterAir);
        Help(K::Physics, "EmitterSpec::air", "An air nozzle: bubbles at the given litres per second (two-phase only).");
    } else if (ui.water3DEmitterAir) {
        WarningText("Air nozzle needs two-phase air: it is idle in single phase.");
    }

    const MACWater3D::Vec3 tank = w.tankInterior();
    // An untouched nozzle takes its size and flow from this tank (also done by the main loop).
    AutoEmitterDefaults(ui, w.dx, w.boxSize());
    const EmitterGuard guard = GuardEmitter(ui, w.dx);
    bool editing = false;   // a geometry control is being dragged: applied on release
    bool touched = false;   // the user set a size or a flow: it is kept from now on

    static const char* const shapes[] = { "Circle", "Rectangle", "Slot" };
    ui.water3DEmitterShape = std::clamp(ui.water3DEmitterShape, 0, 2);
    RowCombo("Opening shape##w3dem", &ui.water3DEmitterShape, shapes, 3);
    Help(K::Physics, "EmitterSpec::shape", "Circle: a diameter. Rectangle: width x height. Slot: a width and a narrow gap (two parallel plates).");
    static const char* const profiles[] = { "Plug (uniform)", "Parabolic (laminar)", "Power law 1/7 (turbulent)" };
    ui.water3DEmitterProfile = std::clamp(ui.water3DEmitterProfile, 0, 2);
    RowCombo("Velocity profile##w3dem", &ui.water3DEmitterProfile, profiles, 3);
    Help(K::Physics, "EmitterSpec::profile",
         "All three carry the same flow rate. Plug: uniform. Parabolic: laminar pipe (centre 2 x mean; slot 1.5 x). Power law 1/7: turbulent pipe "
         "(centre 1.22 x mean). Known issue: with the inflow boundary a parabolic jet's core is compressed at the exit (+5 % momentum flux at 8 cells "
         "per radius); sheared profiles also flatten within a few cells.");

    // Size sliders follow the grid: from the smallest opening the viewer applies (kEmitterMinCellsAcross cells)
    // to the width of the tank.
    const float sizeLo = std::max(0.01f, 1000.0f * kEmitterMinCellsAcross * w.dx);
    const float sizeHi = std::max(1.01f * sizeLo, 1000.0f * std::max(tank.x, tank.z));
    if (ui.water3DEmitterShape == 0) {
        touched = RowSliderFloat("Diameter (mm)##w3dem", &ui.water3DEmitterDiameterMM, sizeLo, sizeHi, "%.2f", ImGuiSliderFlags_Logarithmic) || touched;
        editing = editing || ImGui::IsItemActive();
        Help(K::Physics, "EmitterSpec::diameter (through GuardEmitter)", "Inner diameter of the round opening. The slider runs from 2 cells (the smallest opening the viewer applies) to the tank width; aim for 4 cells or more across.");
    } else {
        touched = RowSliderFloat("Width (mm)##w3dem", &ui.water3DEmitterWidthMM, sizeLo, sizeHi, "%.2f", ImGuiSliderFlags_Logarithmic) || touched;
        editing = editing || ImGui::IsItemActive();
        Help(K::Physics, "EmitterSpec::width (through GuardEmitter)", "Along x, or along z when the stream runs along x. At least 2 cells.");
        touched = RowSliderFloat(ui.water3DEmitterShape == 2 ? "Gap (mm)##w3dem" : "Height (mm)##w3dem", &ui.water3DEmitterHeightMM,
                                 sizeLo, sizeHi, "%.2f", ImGuiSliderFlags_Logarithmic) || touched;
        editing = editing || ImGui::IsItemActive();
        Help(K::Physics, "EmitterSpec::height (through GuardEmitter)", "Rectangle: its second side. Slot: the gap between the plates. At least 2 cells.");
    }
    {
        // What is applied, in cells: always one row, warning colour under 4 cells or when the 2-cell limit acts.
        const bool warn = guard.sizeLimited || guard.cellsAcross < kEmitterWarnCellsAcross;
        if (ui.water3DEmitterShape == 0) {
            KeyValueWarn(warn, "Applied opening", "%.2f mm = %.2f cells%s", guard.diameterMM, guard.cellsAcross, guard.sizeLimited ? " (limit)" : "");
        } else {
            KeyValueWarn(warn, "Applied opening", "%.2f x %.2f mm, %.2f cells%s", guard.widthMM, guard.heightMM, guard.cellsAcross, guard.sizeLimited ? " (limit)" : "");
        }
        Help(K::Device, "GuardEmitter: kEmitterMinCellsAcross = 2, kEmitterWarnCellsAcross = 4",
             "The opening that is sent to the solver, and its narrowest side in grid cells. Under 4 cells the stream is coarse (shown in the warning "
             "colour). An opening under 2 cells across is not applied: the viewer applies 2 cells instead and marks it \"(limit)\". A jet narrower than "
             "the grid can resolve reaches very high speeds for its flow rate and breaks the simulation. Use smaller cells for a thinner stream.");
    }

    RowChoice("Flow given as##w3dem", &ui.water3DEmitterUseFlowRate, "Flow rate", true, "Mean speed");
    Help(K::Physics, "EmitterSpec::flowRate or meanSpeed", "Flow rate: litres per second, the mean speed follows from the area. Mean speed: metres per second, the flow rate follows.");
    if (ui.water3DEmitterUseFlowRate) {
        touched = RowSliderFloat("Flow rate (L/s)##w3dem", &ui.water3DEmitterFlowLps, 0.001f, 50.0f, "%.4f", ImGuiSliderFlags_Logarithmic) || touched;
        Help(K::Physics, "EmitterSpec::flowRate (through GuardEmitter)", "Volume per second through the opening. A kitchen tap: 0.05 to 0.2 L/s. Ctrl+click to type a value.");
    } else {
        touched = RowSliderFloat("Mean speed (m/s)##w3dem", &ui.water3DEmitterSpeed, 0.01f, kEmitterMaxMeanSpeed, "%.3f", ImGuiSliderFlags_Logarithmic) || touched;
        Help(K::Physics, "EmitterSpec::meanSpeed (through GuardEmitter)", "Flow rate / opening area, up to 20 m/s.");
    }
    {
        const double appliedLps = 1000.0 * (double)guard.meanSpeed * (double)guard.areaM2;
        KeyValueWarn(guard.flowLimited, "Applied flow", "%.5f L/s at %.3f m/s%s", appliedLps, guard.meanSpeed, guard.flowLimited ? " (limit)" : "");
        Help(K::Device, "GuardEmitter: kEmitterMaxMeanSpeed = 20 m/s",
             "The flow rate and mean speed that are sent to the solver. The mean speed is limited to 20 m/s: when the flow rate set above would need "
             "more through this opening, the flow is limited to 20 m/s x opening area and marked \"(limit)\". Without the limit, shrinking the opening "
             "at a fixed flow rate makes a jet of 100 m/s and more, which the simulation cannot follow.");
        KeyValueWarn(guard.flowLimited, "Mean speed as set", "%.3f m/s", (double)guard.wantedMeanSpeed);
        Help(K::Device, "flow rate / area of the opening as set", "What the settings above ask for before the limits: flow rate / area of the opening as set.");
    }
    if (touched) ui.water3DEmitterAuto = false;
    {
        // Where the size and the flow come from: one fixed row and a button to go back to the tank's default.
        KeyValue("Size and flow", "%s", ui.water3DEmitterAuto ? "follow the tank (default)" : "as set above");
        Help(K::Setup, "ui.water3DEmitterAuto (AutoEmitterDefaults: kEmitterAutoCellsAcross = 5, kEmitterAutoSpeed = 1 m/s)",
             "Until you set a size or a flow, the nozzle follows the tank: an opening of about 5 cells across (a tidy number of millimetres) and the "
             "flow rate that gives a mean speed of 1 m/s x sqrt(box size / 1 m), so a new nozzle is resolved by the grid and pours at a comparable "
             "rate in every tank. Moving a size or flow slider, or giving VIZIOR_WATER3D_EMITTER_MM, _LPS or _SPEED, keeps your values.");
        ImGui::BeginDisabled(ui.water3DEmitterAuto);
        if (ActionButton("Use the tank's default size and flow##w3dem")) ui.water3DEmitterAuto = true;
        ImGui::EndDisabled();
        Help(K::Setup, "ui.water3DEmitterAuto = true", "Back to the default for this tank: about 5 cells across at 1 m/s x sqrt(box size / 1 m).");
    }

    for (int a = 0; a < 3; ++a) {
        if (ui.water3DEmitterPos[a] < 0.0f) {
            const float full = a == 0 ? tank.x : (a == 1 ? tank.y : tank.z);
            ui.water3DEmitterPos[a] = (a == 1) ? ((ui.water3DEmitterAir && ui.water3DTwoPhase) ? 0.0f : 0.85f * full) : 0.5f * full;
        }
    }
    RowSliderFloat("Position x (m)##w3dem", &ui.water3DEmitterPos[0], 0.0f, std::max(1.0e-3f, tank.x), "%.4f");
    editing = editing || ImGui::IsItemActive();
    Help(K::Physics, "EmitterSpec::center.x", "Centre of the opening in tank coordinates: metres from the inner corner of the walls, along the width.");
    RowSliderFloat("Position y (m)##w3dem", &ui.water3DEmitterPos[1], 0.0f, std::max(1.0e-3f, tank.y), "%.4f");
    editing = editing || ImGui::IsItemActive();
    Help(K::Physics, "EmitterSpec::center.y", "Height of the opening above the tank floor, in metres. Keep it above the liquid: a nozzle body that is moved into liquid displaces it, and the solver removes that liquid.");
    RowSliderFloat("Position z (m)##w3dem", &ui.water3DEmitterPos[2], 0.0f, std::max(1.0e-3f, tank.z), "%.4f");
    editing = editing || ImGui::IsItemActive();
    Help(K::Physics, "EmitterSpec::center.z", "Centre of the opening in tank coordinates, along the depth.");
    static const char* const dirs[] = { "Down", "Up", "+x", "-x", "+z", "-z", "Custom" };
    ui.water3DEmitterDirection = std::clamp(ui.water3DEmitterDirection, 0, 6);
    RowCombo("Direction##w3dem", &ui.water3DEmitterDirection, dirs, 7);
    Help(K::Physics, "EmitterSpec::direction", "Where the stream leaves to. Custom: any direction, given below.");
    if (ui.water3DEmitterDirection == 6) {
        RowSliderFloat3("Direction x y z##w3dem", ui.water3DEmitterDir, -1.0f, 1.0f, "%.3f");
        editing = editing || ImGui::IsItemActive();
        Help(K::Physics, "EmitterSpec::direction", "Any direction (normalised by the solver); a tilted opening leaves through a staircase of cell faces.");
    }
    Check("Inflow boundary##w3dem", &ui.water3DEmitterBC);
    Help(K::Device, "EmitterSpec::inflowBoundary",
         "On (default): a solid nozzle body, and the opening's faces carry the profile's velocity with a matching divergence source, so the pressure "
         "solve neither squashes nor speeds up the stream at the exit (a jet under water stalls without it). Off: particles only.");
    RowSliderFloat("Pipe wall ahead (mm)##w3dem", &ui.water3DEmitterPipeMM, 0.0f, 200.0f, "%.1f");
    editing = editing || ImGui::IsItemActive();
    Help(K::Physics, "EmitterSpec::pipeLength", "Length of a solid pipe wall that continues ahead of the opening; 0 = none.");

    ui.water3DEmitterEditing = editing || UiTestNozzleEditHeld();
    editing = ui.water3DEmitterEditing;
    {
        // One fixed row for what happened to the last change of the nozzle's geometry.  Each change rebuilds
        // the nozzle body; liquid inside the new body is removed by the solver, so the loss is measured here
        // (liquid just before the change minus the lowest value in the 60 frames after it) and shown.
        static double s_prevLitres = -1.0;
        static double s_baseLitres = -1.0;
        static double s_removedLitres = 0.0;
        static int s_watchFrames = 0;
        static float s_geometry[12] = {};
        static bool s_haveGeometry = false;
        const double litres = 1000.0 * (double)w.liquidParticleCountNow() * w.particleVolume();
        if (w.emitterCount() > 0) {
            const MACWater3D::EmitterSpec& e = w.emitterSpec(0);
            const float now[12] = { e.center.x, e.center.y, e.center.z, e.direction.x, e.direction.y, e.direction.z, e.diameter, e.width,
                                    e.height, (float)(int)e.shape, e.inflowBoundary ? 1.0f : 0.0f, e.pipeLength };
            bool changed = !s_haveGeometry;
            for (int k = 0; k < 12; ++k) changed = changed || (now[k] != s_geometry[k]);
            if (changed) {
                for (int k = 0; k < 12; ++k) s_geometry[k] = now[k];
                s_baseLitres = (s_prevLitres >= 0.0 && s_haveGeometry) ? s_prevLitres : litres;
                s_removedLitres = 0.0;
                s_watchFrames = 60;
                s_haveGeometry = true;
            }
        } else {
            s_haveGeometry = false;
            s_watchFrames = 0;
            s_removedLitres = 0.0;
        }
        if (s_watchFrames > 0) {
            s_removedLitres = std::max(s_removedLitres, s_baseLitres - litres);
            --s_watchFrames;
        }
        s_prevLitres = litres;
        const bool removed = s_removedLitres > 4.0 * 1000.0 * w.particleVolume();
        if (editing) {
            KeyValueWarn(false, "Nozzle change", "applies when the slider is released");
        } else if (removed) {
            KeyValueWarn(true, "Nozzle change", "removed %.5f L of liquid", LiveNum(s_removedLitres, 1.0e-6, 1000.0));
        } else {
            KeyValueWarn(false, "Nozzle change", "applied");
        }
        Help(K::Limit, "MACWater3D::setEmitter (nozzle body)",
             "Size, position, direction and pipe length are sent to the solver when the slider is released, not while it is dragged: every change "
             "rebuilds the solid nozzle body, and the solver removes the liquid that is inside the new body. When a change removed liquid, this row "
             "says how much (the nozzle body was moved into liquid). Flow rate, mean speed and \"Tap open\" act at once.");
    }

    if (w.emitterCount() > 0) {
        const MACWater3D::EmitterReport r = w.emitterReport(0);
        const double nu = std::max(1.0e-12, (double)w.params.viscosity);
        const double g = std::fabs((double)w.params.gravity);
        const double cells = r.hydraulicDiameter / std::max(1.0e-9, (double)w.dx);
        // The nozzle as the solver has it.  One value per row, fixed formats: several change every step.
        KeyValue("Opening area", "%.2f mm^2", LiveNum(1.0e6 * r.area, 0.01, 999999.99));
        KeyValueWarn(cells < kEmitterWarnCellsAcross, "Cells across", "%.2f", LiveNum(cells, 0.01, 999.99));
        KeyValue("Flow rate", "%.5f L/s", LiveNum(1000.0 * r.flowRate, 1.0e-5, 99999.99999));
        KeyValue("Mean speed", "%.4f m/s", LiveNum(r.meanSpeed, 0.0001, 9999.9999));
        KeyValue("Peak speed", "%.4f m/s (x %.3f)", LiveNum(r.meanSpeed * r.centreToMean, 0.0001, 9999.9999), r.centreToMean);
        KeyValue("Reynolds number", "%.0f", LiveNum(r.meanSpeed * r.hydraulicDiameter / nu, 0.0, 99999999.0));
        KeyValue("Froude number", "%.3f", LiveNum((g > 0.0 && r.hydraulicDiameter > 0.0) ? r.meanSpeed / std::sqrt(g * r.hydraulicDiameter) : 0.0, 0.0, 9999.999));
        KeyValue("Emitting faces", "%d", LiveInt(r.faces, 0, 999999));
        KeyValue("Body cells", "%d", LiveInt(r.bodyCellCount, 0, 9999999));
        KeyValue("Faces behind the plane", "%.2f mm", LiveNum(1000.0 * r.openingOffset, 0.0, 999.99));
        KeyValue("Delivered", "%.5f L", LiveNum(1000.0 * r.delivered, 1.0e-6, 1000.0));
        KeyValue("Requested", "%.5f L", LiveNum(1000.0 * r.requested, 1.0e-6, 1000.0));
        KeyValue("Blocked", "%.5f L", LiveNum(1000.0 * r.blocked, 0.0, 1000.0));
        KeyValue("Last step", "%s, %d particles", r.activeLastStep ? "flowing" : "closed", LiveInt(r.particlesLastStep, 0, 9999999));
        if (g_readoutWrapForTest) {   // negative control of the read-out test: the wrapping line of before 2026-11-12
            KeyValue("Delivered (old style)", "%.5g L of %.5g L requested (blocked %.3g L)", LiveNum(1000.0 * r.delivered, 1.0e-6, 1000.0),
                     LiveNum(1000.0 * r.requested, 1.0e-6, 1000.0), LiveNum(1000.0 * r.blocked, 0.0, 1000.0));
        }
        if (!r.valid) WarningText("No cell face can emit: the opening is inside a solid or outside the tank.");
    }
}

// Ink (2026-11-27): the solver's ink ports of plan step 9 on the channel's inlet (Water3DSetup::syncInk turns these
// switches into MACWater3D::inkPorts every frame; "Clear ink" is Actions::clearWater3DInkRequested).
void Water3DInkGroup(Frame& f) {
    Settings& ui = f.ui;
    const MACWater3D& w = f.water3D;
    Anchor("water3d-ink");
    Group("Ink (coloured streaks, sheets or stripes from the inlet)");
    const bool channelScene = (ui.water3DSceneRunning == kWater3DSceneChannel);
    const char* why = !channelScene ? "Needs a scene with an inlet: Scene tab > Start scene > Channel, then Apply and restart."
                    : ui.water3DTwoPhase ? "Needs single phase: two-phase air is parked for the channel (Fluid tab)." : nullptr;
    if (why != nullptr) WarningText(why);
    ImGui::BeginDisabled(why != nullptr);
    Check("Ink##w3dink", &ui.water3DInkOn);
    Help(K::Tool, "MACWater3D::inkPorts (Water3DSetup::syncInk; VIZIOR_WATER3D_INK)",
         "Four ports on the inlet face, 4 x 4 mm at 20, 40, 60 and 80 mm height, mid depth, give the particles the inlet creates there "
         "ink of their colour (red, green, red, green). Off: the ports stop; the ink already in the water stays and leaves through the outlet. "
         "Ink is a colour carried by the particles: the solver never reads it, so the flow is the same with it on or off. A particle the reseeding "
         "moves takes the ink of the nearest particle in its new cell (a numerical device: about 1-3 % of the ink is lost or gained in 30 s).");
    static const char* const kindItems[] = { "Streaks (4 x 4 mm)", "Sheets (full depth, 8 mm tall)", "Stripes (the whole inlet, layers)" };
    ui.water3DInkPortKind = std::clamp(ui.water3DInkPortKind, 0, 2);
    RowCombo("Ports##w3dink", &ui.water3DInkPortKind, kindItems, 3);
    Help(K::Tool, "Settings::water3DInkPortKind (Water3DSetup::channelInkPorts; VIZIOR_WATER3D_INK_KIND)",
         "Streaks: four 4 x 4 mm ports at mid depth, thin lines. Sheets: the same four heights and colours, each port the whole depth "
         "of the channel and 8 mm tall, so every depth carries ink (look at it in a slab, View tab). Stripes: the whole inlet face in "
         "full-depth layers of the stripe height below, red and green in turn from the floor up, so all water that comes in is coloured "
         "and vortices wind the layers into spirals. Takes effect at once; the ink already in the water stays. "
         "Water3DRun: --ink-ports streaks|sheets|stripes, --ink-stripe-mm.");
    ImGui::BeginDisabled(ui.water3DInkPortKind != 2);
    RowSliderFloat("Stripe height (mm)##w3dink", &ui.water3DInkStripeMM, 2.0f, 50.0f, "%.0f");
    ui.water3DInkStripeMM = std::max(2.0f, ui.water3DInkStripeMM);
    Help(K::Tool, "Settings::water3DInkStripeMM (VIZIOR_WATER3D_INK_STRIPE_MM)",
         "Height of one stripe layer: 10 mm gives 10 layers over the 100 mm inlet. At least 2 mm (one cell). Stripes only.");
    ImGui::EndDisabled();
    static const char* const portNames[4] = { "20 mm##w3dink0", "40 mm##w3dink1", "60 mm##w3dink2", "80 mm##w3dink3" };
    ImGui::BeginDisabled(!ui.water3DInkOn || ui.water3DInkPortKind == 2);   // stripes: every layer, no single ports
    for (int q = 0; q < 4; ++q) {
        if (q > 0) ImGui::SameLine();
        Check(portNames[q], &ui.water3DInkPortOn[q]);
        Help(K::Tool, "Settings::water3DInkPortOn", (q % 2 == 0)
             ? "This port on its own (its height above the floor; red ink). 20 and 60 mm are red, 40 and 80 mm green."
             : "This port on its own (its height above the floor; green ink). 20 and 60 mm are red, 40 and 80 mm green.");
    }
    ImGui::EndDisabled();
    if (ActionButton("Clear ink##w3dink")) f.actions.clearWater3DInkRequested = true;
    Help(K::Tool, "Water3DSetup::clearInk", "Takes the ink off every particle and sets the ink counters to 0. The water and its motion are not touched.");
    KeyValue("Ports emitting", "%d", LiveInt((int)w.inkPorts.size(), 0, 64));
    KeyValue("Ink put in, red", "%.0f particles", LiveNum(w.inkEmitted[0], 0.0, 1.0e8));
    KeyValue("Ink put in, green", "%.0f particles", LiveNum(w.inkEmitted[1], 0.0, 1.0e8));
    KeyValue("Ink left, red", "%.0f particles", LiveNum(w.inkLeft[0], 0.0, 1.0e8));
    KeyValue("Ink left, green", "%.0f particles", LiveNum(w.inkLeft[1], 0.0, 1.0e8));
    ImGui::EndDisabled();
    Readout("Show or hide the streaks in the View tab (\"Show ink\").");
}

// Dye (2026-11-27): the solver's dye field (MACWater3D::dyeEnabled; Water3DSetup::syncDye turns these settings into
// the solver's every frame, "Clear dye" is Actions::clearWater3DDyeRequested), and how it is drawn (ui_viewports.cpp):
// one group for all of it, next to the Ink.
void Water3DDyeGroup(Frame& f) {
    Settings& ui = f.ui;
    MACWater3D& w = f.water3D;
    Anchor("water3d-dye");
    Group("Dye (colour carried from the inlet)");
    const bool rigScene = (ui.water3DSceneRunning == kWater3DSceneRig);   // 2026-11-29: the rig's holes paint the dye too
    const bool channelScene = (ui.water3DSceneRunning == kWater3DSceneChannel) || rigScene;
    const char* why = !channelScene ? "Needs a scene with an inlet: Scene tab > Start scene > Channel or Rig, then Apply and restart."
                    : ui.water3DTwoPhase ? "Needs single phase: two-phase air is parked for the channel (Fluid tab)." : nullptr;
    if (why != nullptr) WarningText(why);
    ImGui::BeginDisabled(why != nullptr);
    Check("Dye##w3ddye", &ui.water3DDyeOn);
    Help(K::Tool, "MACWater3D::dyeEnabled (Water3DSetup::syncDye; VIZIOR_WATER3D_DYE)",
         "A dye in up to three colours (red, green, white) that the inlet face paints in the layout below and the water carries: every step by the water's "
         "velocity as the pressure solve left it. It shows how the water moves. The flow never reads it, so the water moves the same with it on "
         "or off. No physical diffusion (real dye would spread about 0.4 mm over the channel's length, below the dye cell). "
         "Off: the dye stops moving and is not drawn (Clear dye empties it). Water3DRun: --dye 1.");
    // 2026-11-29: left out on purpose (reports/flow-look-2026-11-29.md); text only
    Readout("Dye diffusion: none, on purpose. The tracers carry the dye exactly; real dye spreads only about 0.2 mm in 30 s, "
            "less than one dye cell, so a diffusion setting would only blur it.");
    // The rig (2026-11-29): one switch and one colour per hole, live; the holes are the layout
    {
        const int holes = rigScene ? std::min(f.water3D.emitterCount(), Water3DSetup::kRigMaxHoles) : 0;
        ImGui::BeginDisabled(!rigScene);
        if (!rigScene) Readout("Rig only: one dye switch and colour per hole.");
        static const char* const colourNames[] = { "Red", "Green", "White" };
        for (int q = 0; q < holes; ++q) {
            char label[64];
            std::snprintf(label, sizeof(label), "Hole %d dye##w3drigd%d", q + 1, q);
            Check(label, &ui.water3DRigDyeHole[q]);
            Help(K::Tool, "Settings::water3DRigDyeHole (Water3DSetup::syncRigDye; VIZIOR_WATER3D_RIG_DYE=MASK)",
                 "This hole's jet carries dye while ticked (with Dye above on); unticked, the hole goes on pouring clear water and the dye already in "
                 "the water stays. Holes are counted from the front wall, the top row first.");
            std::snprintf(label, sizeof(label), "Hole %d colour##w3drigc%d", q + 1, q);
            ui.water3DRigDyeColour[q] = std::clamp(ui.water3DRigDyeColour[q], 0, 2);
            ImGui::BeginDisabled(ui.water3DRigDyeOneColour);
            RowCombo(label, &ui.water3DRigDyeColour[q], colourNames, 3);
            ImGui::EndDisabled();
            Help(K::Tool, "Settings::water3DRigDyeColour (VIZIOR_WATER3D_RIG_DYE_COLOURS=C,C,...)",
                 "The colour of this hole's dye: red, green or white (the dye's three channels; display colours only, the water carries each alike).");
        }
        Check("One colour for every hole##w3drigd", &ui.water3DRigDyeOneColour);
        Help(K::Tool, "Settings::water3DRigDyeOneColour (VIZIOR_WATER3D_RIG_DYE_COLOUR=C)",
             "Every dyed hole gets the colour below instead of its own. One colour is enough to see the flow; the water moves the same either way.");
        ui.water3DRigDyeColourAll = std::clamp(ui.water3DRigDyeColourAll, 0, 2);
        ImGui::BeginDisabled(!ui.water3DRigDyeOneColour);
        RowCombo("Colour of every hole##w3drigd", &ui.water3DRigDyeColourAll, colourNames, 3);
        Help(K::Tool, "Settings::water3DRigDyeColourAll", "The one colour: red, green or white.");
        ImGui::EndDisabled();
        if (ActionButton("All holes on##w3drigd")) for (int q = 0; q < Water3DSetup::kRigMaxHoles; ++q) ui.water3DRigDyeHole[q] = true;
        Help(K::Tool, "Settings::water3DRigDyeHole", "Every hole's dye on.");
        ImGui::SameLine();
        if (ActionButton("All holes off##w3drigd")) for (int q = 0; q < Water3DSetup::kRigMaxHoles; ++q) ui.water3DRigDyeHole[q] = false;
        Help(K::Tool, "Settings::water3DRigDyeHole", "Every hole's dye off (the holes keep pouring water).");
        if (rigScene)
            Readout("Rig: the Dye switch above starts and stops the holes' dye while the water runs (off at the start, so the trough fills "
                    "with clear water); only water that comes in after it is switched on is dyed, and the dye already in the trough keeps "
                    "moving after it is switched off (Clear dye removes it).");
        if (rigScene && ui.water3DRigModeRunning != 1)
            Readout("Open trough: the dye rides the water's velocity, which is continued into the air next to the water; a tracer that "
                    "ends a step more than one cell away from the water is removed and counted (\"Dye lost at the surface\" below).");
        ImGui::EndDisabled();
    }
    ImGui::BeginDisabled(rigScene);   // the channel's layouts (the rig's layout is its holes)
    static const char* const kindItems[] = { "Lines (full depth, 8 mm tall)", "Stripes (the whole inlet, layers)", "Jets (round ports in rows)" };
    int kindIndex = ui.water3DDyePortKind == 2 ? 1 : (ui.water3DDyePortKind == 3 ? 2 : 0);
    if (RowCombo("Layout##w3ddye", &kindIndex, kindItems, 3)) ui.water3DDyePortKind = kindIndex == 1 ? 2 : (kindIndex == 2 ? 3 : 1);
    Help(K::Tool, "Settings::water3DDyePortKind (Water3DSetup::channelDyeLines / channelInkPorts / channelDyeJets; VIZIOR_WATER3D_DYE_KIND=lines|stripes|jets)",
         "Where the inlet paints the dye. Lines: 1 to 4 full-depth sheets, 8 mm tall, evenly spaced over the height (their colours: see "
         "Colours). Stripes: the whole inlet face in layers of the stripe height. Jets: round ports in rows, several across the depth, "
         "so the dye is not the same through the depth and its motion shows in all three directions (rows: Lines; ports per row and "
         "their diameter below). Takes effect at once; the dye already in the water stays. "
         "Water3DRun: --dye-lines N, --dye-ports stripes|jets, --dye-stripe-mm, --dye-jets-across, --dye-jet-mm.");
    static const char* const colourItems[] = { "2 (green, red)", "3 (white, green, red)" };
    int colourIndex = ui.water3DDyeColours >= 3 ? 1 : 0;
    if (RowCombo("Colours##w3ddye", &colourIndex, colourItems, 2)) ui.water3DDyeColours = colourIndex == 1 ? 3 : 2;
    Help(K::Tool, "Settings::water3DDyeColours (Water3DSetup::dyePortChannel; VIZIOR_WATER3D_DYE_COLOURS=2|3)",
         "How many colours the lines or stripes take, in turn from the top down: 3 = white, green, red; 2 = green, red. The colours are "
         "only how the three dye channels are drawn; the water carries each the same way. Takes effect at once; the dye already in the "
         "water keeps its colour. Water3DRun: --dye-colours 2|3 (2 there, for the Houdini data).");
    ImGui::BeginDisabled(ui.water3DDyePortKind == 2);
    RowSliderInt("Lines##w3ddye", &ui.water3DDyeLines, 1, 4);
    ui.water3DDyeLines = std::clamp(ui.water3DDyeLines, 1, 4);
    Help(K::Tool, "Settings::water3DDyeLines (VIZIOR_WATER3D_DYE_LINES)",
         "How many lines (or rows of jets): 1 at mid height, 2 at 1/3 and 2/3, 3 at 1/4, 1/2, 3/4, 4 at 20/40/60/80 mm. Fewer lines leave "
         "more clear water between them, so they stay apart further behind the plates. Lines and jets.");
    ImGui::EndDisabled();
    ImGui::BeginDisabled(ui.water3DDyePortKind != 3);
    RowSliderInt("Jets across the depth##w3ddye", &ui.water3DDyeJetsAcross, 1, 4);
    ui.water3DDyeJetsAcross = std::clamp(ui.water3DDyeJetsAcross, 1, 4);
    Help(K::Tool, "Settings::water3DDyeJetsAcross (Water3DSetup::channelDyeJets; VIZIOR_WATER3D_DYE_JETS=ROWS,ACROSS)",
         "Round ports per row, evenly spaced across the depth of the channel: 1 at mid depth, 2 at 1/3 and 2/3, 3 at 1/4, 1/2, 3/4, "
         "4 at 20/40/60/80 mm from the front wall. Every port of a row has the row's colour. Jets only.");
    RowSliderFloat("Jet diameter (mm)##w3ddye", &ui.water3DDyeJetMM, 2.0f, 40.0f, "%.0f");
    ui.water3DDyeJetMM = std::clamp(ui.water3DDyeJetMM, 2.0f, 40.0f);
    Help(K::Tool, "Settings::water3DDyeJetMM (VIZIOR_WATER3D_DYE_JET_MM)",
         "Diameter of each jet's round port on the inlet face. 8 mm is as tall as a line; at least 2 mm (two dye cells). Jets only.");
    ImGui::EndDisabled();
    ImGui::BeginDisabled(ui.water3DDyePortKind != 2);
    RowSliderFloat("Stripe height (mm)##w3ddye", &ui.water3DDyeStripeMM, 2.0f, 50.0f, "%.0f");
    ui.water3DDyeStripeMM = std::max(2.0f, ui.water3DDyeStripeMM);
    Help(K::Tool, "Settings::water3DDyeStripeMM (VIZIOR_WATER3D_DYE_STRIPE_MM)",
         "Height of one stripe layer of the dye: 10 mm gives 10 layers over the 100 mm inlet. Stripes only.");
    ImGui::EndDisabled();
    ImGui::EndDisabled();   // the channel's layouts
    Check("Pulsed##w3ddye", &ui.water3DDyePulsed);
    Help(K::Tool, "MACWater3D::InkPort::on / off of dyePorts (Water3DSetup::syncDye; VIZIOR_WATER3D_DYE_PULSE=ON,OFF)",
         "The inlet paints the dye in pulses: on for the first time below, off for the second, repeating. Steady bands stop showing motion once "
         "the flow has settled; pulses keep showing where and how fast the water moves. The water itself comes in steadily either way. "
         "Off: steady dye. Takes effect at once. Water3DRun: --dye-pulse ON,OFF.");
    ImGui::BeginDisabled(!ui.water3DDyePulsed);
    RowSliderFloat("Pulse on (s)##w3ddye", &ui.water3DDyePulseOn, 0.1f, 5.0f, "%.2f");
    ui.water3DDyePulseOn = std::clamp(ui.water3DDyePulseOn, 0.02f, 60.0f);
    Help(K::Tool, "Settings::water3DDyePulseOn", "How long the inlet paints dye in each pulse, in simulated seconds. At 2 cm/s, 0.5 s is a band about 10 mm long.");
    RowSliderFloat("Pulse off (s)##w3ddye", &ui.water3DDyePulseOff, 0.1f, 5.0f, "%.2f");
    ui.water3DDyePulseOff = std::clamp(ui.water3DDyePulseOff, 0.02f, 60.0f);
    Help(K::Tool, "Settings::water3DDyePulseOff", "How long the inlet paints nothing between two pulses, in simulated seconds.");
    ImGui::EndDisabled();
    static const char* const schemeItems[] = { "Tracer particles (sharp)", "Grid field (older, blurs)" };
    int schemeIndex = ui.water3DDyeScheme != 0 ? 0 : 1;
    if (RowCombo("Scheme##w3ddye", &schemeIndex, schemeItems, 2)) ui.water3DDyeScheme = schemeIndex == 0 ? 1 : 0;
    Help(K::Device, "MACWater3D::dyeScheme (VIZIOR_WATER3D_DYE_SCHEME=tracers|grid)",
         "How the dye is carried. Tracer particles: the dye rides on particles of its own (not the water's particles), moved through the "
         "water's velocity and never averaged, so nothing blurs it; the picture is the count of tracers per dye cell and shows a fine grain "
         "(sampling noise) instead of blur. Grid field: the scheme of 2026-11-27, a value per dye cell re-interpolated every step; smooth but it "
         "blurs an edge to about 6 mm within 80 mm, about 2000 times real dye's spreading. A change empties the dye. Water3DRun: --dye-scheme.");
    static const char* const tracerItems[] = { "1", "8", "27" };
    int tracerIndex = std::clamp(ui.water3DDyeTracers, 1, 3) - 1;
    ImGui::BeginDisabled(ui.water3DDyeScheme == 0);
    if (RowCombo("Tracers per dye cell##w3ddye", &tracerIndex, tracerItems, 3)) ui.water3DDyeTracers = tracerIndex + 1;
    Help(K::Device, "MACWater3D::dyeTracersPerAxis (VIZIOR_WATER3D_DYE_TRACERS=1|2|3)",
         "Tracers in a dye cell of fully dyed water (1, 2 or 3 along each axis). More tracers give a finer grain and cost memory and time in "
         "proportion: with stripes at grid factor 2 the full channel holds about 40 million tracers at 8 per cell (0.8 GB on the card). "
         "A change empties the dye. Tracer scheme only. Water3DRun: --dye-tracers.");
    ImGui::EndDisabled();
    static const char* const factorItems[] = { "1 (2 mm, as the water grid)", "2 (1 mm cells, 8 x the cells)" };
    int factorIndex = ui.water3DDyeFactor >= 2 ? 1 : 0;
    if (RowCombo("Grid factor##w3ddye", &factorIndex, factorItems, 2)) ui.water3DDyeFactor = factorIndex + 1;
    Help(K::Device, "MACWater3D::dyeFactor (VIZIOR_WATER3D_DYE_FACTOR)",
         "Dye cells per water cell along each axis: the grid the picture and the dye file are made on. 2: 1 mm dye cells in the channel. "
         "1: 2 mm cells (with tracers: 8 x fewer of them). The velocity stays the 2 mm water field (interpolated). A change empties the dye.");
    if (ActionButton("Clear dye##w3ddye")) f.actions.clearWater3DDyeRequested = true;
    Help(K::Tool, "MACWater3D::clearDye", "Sets the dye to 0 everywhere and its counters to 0. The water and its motion are not touched.");
    Check("Show dye##w3ddye", &ui.water3DDyeShow);
    Help(K::Display, "ui.water3DDyeShow (VIZIOR_WATER3D_DYE_SHOW)",
         "Draws the dye in the 3D image (volume and surface views, not the slice view): red, green and a warm white where the dye is, "
         "see-through where there is none. The dye is drawn as what it is, a field in three dimensions: each pixel looks through the tank, "
         "the dye it meets adds its colour and hides what is behind it, and a plate hides the dye behind it. So it looks right from the side, "
         "from above and at an angle. Nothing is drawn where the solver's dye field is empty. Display only.");
    ImGui::BeginDisabled(!ui.water3DDyeShow);
    RowChoice("Dye shown##w3ddye", &ui.water3DDyeSlab, "Slab", true, "Whole depth");
    Help(K::Display, "ui.water3DDyeSlab (VIZIOR_WATER3D_DYE_SLAB)",
         "Whole depth: all the dye in the tank, as a volume. Slab: only the part of the tank between two planes of constant depth is drawn, "
         "the plates cut at its faces: a slice, like a light sheet through the water. The slab gives the sharpest picture from the side; "
         "from above it is a thin strip, because that is what it is.");
    ImGui::BeginDisabled(!ui.water3DDyeSlab);
    RowSliderFloat("Slab thickness (mm)##w3ddye", &ui.water3DDyeSlabMM, 1.0f, 100.0f, "%.0f");
    Help(K::Display, "ui.water3DDyeSlabMM (VIZIOR_WATER3D_DYE_SLAB_MM)", "Thickness of the slab along the depth (10 dye cells at 10 mm and grid factor 2).");
    RowSliderFloat("Slab centre (depth fraction)##w3ddye", &ui.water3DDyeSlabCentre, 0.0f, 1.0f, "%.2f");
    Help(K::Display, "ui.water3DDyeSlabCentre", "Where the slab sits: 0 = the wall at z = 0 (nearest the starting camera), 0.5 = mid depth, 1 = the far wall.");
    RowSliderFloat("Dye opacity##w3ddye", &ui.water3DDyeOpacity, 0.1f, 0.99f, "%.2f");
    Help(K::Display, "ui.water3DDyeOpacity", "Slab: how strongly a slab full of dye covers what is behind it (dye 0 is always see-through).");
    ImGui::EndDisabled();
    ImGui::BeginDisabled(ui.water3DDyeSlab);
    RowSliderFloat("Dye density (per 10 mm)##w3ddye", &ui.water3DDyeVolumeOpacity, 0.05f, 0.99f, "%.2f");
    Help(K::Display, "ui.water3DDyeVolumeOpacity (VIZIOR_WATER3D_DYE_DENSITY)",
         "Whole depth: how much 10 mm of full dye along the line of sight covers what is behind it. 0.7: a sheet seen edge-on through the "
         "whole channel is solid colour, seen from above (8 mm of dye) it is about half see-through. Lower it to look into the wakes.");
    Check("Light the dye##w3ddye", &ui.water3DDyeShade);
    Help(K::Display, "ui.water3DDyeShade",
         "Whole depth: the dye's own surface is lit from above and a little darker where it faces away, which shows its shape. "
         "Off: flat colour. A display choice; the dye's values are not changed.");
    ImGui::EndDisabled();
    ImGui::EndDisabled();
    const int fxD = w.dyeNx(), fyD = w.dyeNy(), fzD = w.dyeNz();
    KeyValue("Dye grid", "%d x %d x %d", LiveInt(fxD, 0, 9999), LiveInt(fyD, 0, 9999), LiveInt(fzD, 0, 9999));
    KeyValue("Dye cell", "%.2f mm", LiveNum(1000.0 * w.dyeCellSize(), 0.0, 999.0));
    KeyValue("Dye memory", "%.0f MB", LiveNum(w.dyeMegabytes(), 0.0, 99999.0));
    KeyValue("Dye step", "%.3f ms", LiveNum(w.dyeLastStepMs, 0.0, 99999.0));
    KeyValue("Dye tracers", "%d", LiveInt((int)std::min<long long>(w.dyeTracersOn() ? w.dyeTracersAlive() : 0, 2000000000LL), 0, 99999999));
    KeyValue("Dye put in, red", "%.3f mL", LiveNum(1.0e6 * w.dyeEmitted[0], 0.0, 1.0e7));
    KeyValue("Dye put in, green", "%.3f mL", LiveNum(1.0e6 * w.dyeEmitted[1], 0.0, 1.0e7));
    KeyValue("Dye put in, white", "%.3f mL", LiveNum(1.0e6 * w.dyeEmitted[2], 0.0, 1.0e7));
    KeyValue("Dye left, red", "%.3f mL", LiveNum(1.0e6 * w.dyeLeft[0], 0.0, 1.0e7));
    KeyValue("Dye left, green", "%.3f mL", LiveNum(1.0e6 * w.dyeLeft[1], 0.0, 1.0e7));
    KeyValue("Dye left, white", "%.3f mL", LiveNum(1.0e6 * w.dyeLeft[2], 0.0, 1.0e7));
    KeyValue("Dye picture", "%.2f ms", LiveNum(ui.water3DDyeFetchMs, 0.0, 10000.0));
    KeyValue("Dye drawing", "%.2f ms", LiveNum(ui.water3DDyeRenderMs, 0.0, 10000.0));
    KeyValue("Dye pushed off plates", "%d", LiveInt((int)std::min<long long>(w.dyeTracersPushed, 2000000000LL), 0, 99999999));
    KeyValue("Dye lost at the surface", "%d", LiveInt((int)std::min<long long>(w.dyeTracersLost[0] + w.dyeTracersLost[1] + w.dyeTracersLost[2], 2000000000LL), 0, 99999999));
    ImGui::EndDisabled();
    Readout("mL of dye at full strength (concentration 1). Tracer particles: nothing blurs the dye; the grain is sampling noise. Grid field: the spreading is numerical blur, far larger than real dye's.");
}

// The plates' dye ports (plan step 62, 2026-12-01): a switch of its own, next to the holes' Dye, so the two can be used
// together or alone.  Water3DSetup::syncRigDye -> syncRigPlateDye turns these settings into MACWater3D::dyeSources every
// step (live); the dye is drawn with the holes' dye (Show dye above).
void Water3DRigPlateDyeGroup(Frame& f) {
    Settings& ui = f.ui;
    const MACWater3D& w = f.water3D;
    Anchor("water3d-plate-dye");
    Group("Plate dye (ports at the plates' edges: marks each plate's vortices)");
    const bool rigScene = (ui.water3DSceneRunning == kWater3DSceneRig);
    const char* why = !rigScene ? "Rig only: Scene tab > Start scene > Rig, then Apply and restart."
                    : ui.water3DTwoPhase ? "Needs single phase (Fluid tab)." : nullptr;
    if (why != nullptr) WarningText(why);
    ImGui::BeginDisabled(why != nullptr);
    Check("Plate dye##w3dpd", &ui.water3DRigPlateDyeOn);
    Help(K::Tool, "Settings::water3DRigPlateDyeOn (Water3DSetup::syncRigPlateDye; VIZIOR_WATER3D_RIG_PLATE_DYE=MASK; Water3DRun --plate-dye MASK)",
         "Dye that comes out of small ports at the plates' free edges and marks the vortices each plate sheds. Its own switch: "
         "the holes' Dye above can stay off (clear water from the inlet) or be on as well. Passive: the dye is born in the water "
         "that passes the port at the rate below, no water is added, so the water moves the same with it on or off. A port above "
         "the water gives no dye (it starts when the level reaches it). Off: the ports stop; the dye already in the water keeps moving.");
    static const char* const plateNames[3] = { "Plate A##w3dpdp0", "Plate B##w3dpdp1", "Plate C##w3dpdp2" };
    for (int q = 0; q < 3; ++q) {
        if (q > 0) ImGui::SameLine();
        Check(plateNames[q], &ui.water3DRigPlateDyePlate[q]);
        Help(K::Tool, "Settings::water3DRigPlateDyePlate", "This plate's port open (with Plate dye on). A is nearest the inlet, then B, then C.");
    }
    static const char* const whereItems[] = { "Free edge (tip)", "Upstream face, 2 mm from the edge", "Lee face, 2 mm from the edge" };
    int whereIndex = (ui.water3DRigPlateDyeWhere & 1) ? 0 : ((ui.water3DRigPlateDyeWhere & 2) ? 1 : 2);
    if (RowCombo("Port place##w3dpd", &whereIndex, whereItems, 3)) ui.water3DRigPlateDyeWhere = 1 << whereIndex;
    Help(K::Tool, "Settings::water3DRigPlateDyeWhere (VIZIOR_WATER3D_RIG_PLATE_DYE_WHERE=tip|up|down; Water3DRun --plate-dye-where)",
         "Where the port sits. Free edge: holes in the plate's edge face, the dye goes straight into the layer that rolls up into "
         "vortices (measured best, plan step 62). Upstream face: about the same. Lee face: the dye also fills the still water behind "
         "the plate (shows the recirculation, hazes the vortices).");
    RowSliderFloat("Port from (mm over the floor)##w3dpd", &ui.water3DRigPlateDyeYLoMM, 0.0f, 98.0f, "%.0f");
    Help(K::Tool, "Settings::water3DRigPlateDyeYLoMM (VIZIOR_WATER3D_RIG_PLATE_DYE_Y=LO,HI)",
         "The lowest hole of the port's row, mm over the inner floor.");
    RowSliderFloat("Port to (mm over the floor)##w3dpd", &ui.water3DRigPlateDyeYHiMM, 1.0f, 100.0f, "%.0f");
    Help(K::Tool, "Settings::water3DRigPlateDyeYHiMM (VIZIOR_WATER3D_RIG_PLATE_DYE_Y=LO,HI)",
         "The highest hole. 6 to 80 mm: a row of holes over the whole wetted depth (the water stands about 80 mm deep). "
         "Set both 2 mm apart for a single hole at one height.");
    if (ui.water3DRigPlateDyeYHiMM < ui.water3DRigPlateDyeYLoMM + 1.0f) ui.water3DRigPlateDyeYHiMM = ui.water3DRigPlateDyeYLoMM + 1.0f;
    RowSliderFloat("Bleed rate (mL/min per mm of port)##w3dpd", &ui.water3DRigPlateDyeRate, 0.05f, 5.0f, "%.2f");
    Help(K::Tool, "Settings::water3DRigPlateDyeRate (VIZIOR_WATER3D_RIG_PLATE_DYE_RATE; Water3DRun --plate-dye-rate)",
         "mL of water dyed at full strength per minute and per mm of the port's height. 0.5 = 1 mL/min from each 1 mm hole at 2 mm "
         "pitch: a hole's exit speed is then about 2 cm/s, the speed of the water passing the edge at 0.1 L/s.");
    RowSliderFloat("Port size across (mm)##w3dpd", &ui.water3DRigPlateDyeSizeMM, 0.5f, 6.0f, "%.1f");
    Help(K::Tool, "Settings::water3DRigPlateDyeSizeMM (Water3DRun --plate-dye-mm)", "The size of the box in which the dye is born, across the flow.");
    static const char* const colourNames[] = { "Red", "Green", "White" };
    static const char* const colourLabels[3] = { "Plate A colour##w3dpdc0", "Plate B colour##w3dpdc1", "Plate C colour##w3dpdc2" };
    for (int q = 0; q < 3; ++q) {
        ui.water3DRigPlateDyeColour[q] = std::clamp(ui.water3DRigPlateDyeColour[q], 0, 2);
        RowCombo(colourLabels[q], &ui.water3DRigPlateDyeColour[q], colourNames, 3);
        Help(K::Tool, "Settings::water3DRigPlateDyeColour (VIZIOR_WATER3D_RIG_PLATE_DYE_COLOURS=a,b,c)",
             "The colour of this plate's dye: one colour per plate shows whose vortex is whose (display colours only).");
    }
    const double perPortMlMin = (double)ui.water3DRigPlateDyeRate * (double)std::max(0.1f, ui.water3DRigPlateDyeYHiMM - ui.water3DRigPlateDyeYLoMM);
    KeyValue("Bleed per plate", "%.1f mL/min", perPortMlMin);
    int open = 0;
    unsigned long long born = 0;
    for (const MACWater3D::DyeSource& d : w.dyeSources) { open += d.enabled ? 1 : 0; born += d.serial; }
    KeyValue("Ports open", "%d", LiveInt(open, 0, 9));
    KeyValue("Dye born at the plates", "%.3f mL", LiveNum((double)born * std::pow((double)w.dyeTracerSpacing(), 3.0) * 1.0e6, 0.0, 1.0e6));
    Readout("A real rig: a row of 1 mm holes in the plate's edge, fed from a bottle through a channel drilled down the edge. "
            "The pictures show the dye seen through the water; Show dye and the slab settings are above.");
    ImGui::EndDisabled();
}

void Water3DSourcesTab(Frame& f) {
    Settings& ui = f.ui;
    const MACWater3D& w = f.water3D;

    Water3DInletGroup(f);   // 2026-11-29: the channel's and the rig's live flow rate
    Water3DEmitterGroup(f);
    Water3DInkGroup(f);
    Water3DDyeGroup(f);
    Water3DRigPlateDyeGroup(f);   // plan step 62: the plates' dye ports, a switch of their own

    Group("Brush (left mouse button in the view)");
    {
        const float side = (float)std::min({w.nx, w.ny, w.nz}) * w.dx;
        RowSliderFloat("Brush radius (box fraction)", &ui.brushRadius, 0.01f, 0.20f);
        Help(K::Tool, "ui.brushRadius x smallest box side",
             "Radius of the brush sphere as a fraction of the smallest side of the box (at least one cell). One value shared by every workspace's brush.");
        KeyValue("Sphere in this box", "radius %.3g mm", 1000.0f * std::max(w.dx, ui.brushRadius * side));
    }
    RowSliderFloat("Brush velocity x (m/s)##w3d", &ui.water3DSourceVelX, -5.0f, 5.0f);
    Help(K::Tool, "addWaterSourceSphere / addAirSourceSphere velocity", "Velocity given to what the brush adds, along x.");
    RowSliderFloat("Brush velocity y (m/s)##w3d", &ui.water3DSourceVelY, -5.0f, 5.0f);
    Help(K::Tool, "addWaterSourceSphere / addAirSourceSphere velocity", "Velocity given to what the brush adds, upwards.");
    RowSliderFloat("Brush velocity z (m/s)##w3d", &ui.water3DSourceVelZ, -5.0f, 5.0f);
    Help(K::Tool, "addWaterSourceSphere / addAirSourceSphere velocity", "Velocity given to what the brush adds, along z.");
    RowSliderFloat("Brush depth (ray fraction)##w3d", &ui.water3DSourceDepth, 0.0f, 1.0f);
    Help(K::Tool, "ui.water3DSourceDepth", "Where along the line of sight through the box the brush sphere sits: 0 = front face, 1 = back face. Not used in the slice view (the slice is the depth).");
    if (ui.water3DTwoPhase) {
        Check("Brush injects air", &ui.water3DBrushAir);
        Help(K::Tool, "ui.water3DBrushAir (key B)",
             "The left button replaces the liquid inside the brush sphere with air particles: a bubble per click, a bubble train while held. Uses the brush velocity and radius.");
        if (ui.water3DBrushAir) {
            RowSliderFloat("Air brush rate (1/s)##w3d", &ui.water3DAirBrushRate, 0.0f, 10.0f, "%.1f");
            Help(K::Tool, "ui.water3DAirBrushRate",
                 "Bubbles per second while the button is held. 0 = top the sphere up every frame (a continuous column, which erupts like a chimney); keep it below about 3 so the bubbles stay apart.");
        }
    }
    Readout("The brush tops its cells up every frame: what it adds per second depends on the step. It is a tool for trying things; the nozzle emitter holds a flow rate.");

    Anchor("water3d-geyser");
    Group("Geyser (air from the floor)");
    if (!ui.water3DTwoPhase) {
        Readout("Needs two-phase air (Fluid tab).");
    } else {
        const bool geyserOn = ui.water3DGeyserTimeLeft > 0.0f;
        if (ActionButton(geyserOn ? "Stop geyser###geyser" : "Start geyser###geyser")) {
            ui.water3DGeyserTimeLeft = geyserOn ? 0.0f : ui.water3DGeyserDuration;
        }
        Help(K::Tool, "ui.water3DGeyserTimeLeft (key G)",
             "An air sphere at the bottom centre of the tank is topped up for the duration, moving up at the geyser speed. The liquid inside it is "
             "swapped for air, so nothing is compressed. The air flow is about pi x radius^2 x speed: 0.5 m/s through a 4 cm sphere is about 2.5 L/s, "
             "4 m/s through 5 cm about 30 L/s, an air lance that throws the water at the lid. Runs while the simulation plays; open the top to let the fountain out.");
        if (geyserOn) {
            ImGui::SameLine();
            ImGui::TextDisabled("%.2f s left", LiveNum(ui.water3DGeyserTimeLeft, 0.0, 3.0));
        }
        RowSliderFloat("Bubble rate (1/s)##w3dgey", &ui.water3DGeyserRate, 0.0f, 10.0f, "%.1f");
        Help(K::Tool, "ui.water3DGeyserRate",
             "Separate bubbles rise and burst one at a time. 0 = a continuous column topped up every step: an unlimited air supply that becomes a chimney "
             "in an incompressible model and throws the water up. Above about 3 per second the bubbles merge into a column as well.");
        RowSliderFloat("Speed (m/s)##w3dgey", &ui.water3DGeyserSpeed, 0.0f, 20.0f, "%.1f");
        Help(K::Tool, "ui.water3DGeyserSpeed", "Upward speed given to the injected air.");
        RowSliderFloat("Radius (m)##w3dgey", &ui.water3DGeyserRadiusM, 0.001f, 0.2f, "%.4f", ImGuiSliderFlags_Logarithmic);
        Help(K::Tool, "ui.water3DGeyserRadiusM", "Radius of the air sphere in metres (at least one cell).");
        {
            const float radius = std::max(w.dx, ui.water3DGeyserRadiusM);
            KeyValue("Sphere radius", "%.2f mm (%.2f cells)", 1000.0f * radius, radius / std::max(1.0e-9f, w.dx));
            KeyValue("Air flow, about", "%.3f L/s", 1000.0f * 3.14159265f * radius * radius * ui.water3DGeyserSpeed);
            Readout("The sphere sits one radius above the floor at the tank centre.");
        }
        RowSliderFloat("Duration (s)##w3dgey", &ui.water3DGeyserDuration, 0.05f, 3.0f, "%.2f");
        Help(K::Tool, "ui.water3DGeyserDuration", "Simulated seconds the geyser runs per start.");
    }

    if (DefaultsButton("Water 3D sources")) {
        const Settings& d = Defaults();
        ui.water3DEmitterOn = d.water3DEmitterOn;
        ui.water3DEmitterAuto = d.water3DEmitterAuto;
        ui.water3DEmitterFlowing = d.water3DEmitterFlowing;
        ui.water3DEmitterAir = d.water3DEmitterAir;
        ui.water3DEmitterShape = d.water3DEmitterShape;
        ui.water3DEmitterProfile = d.water3DEmitterProfile;
        ui.water3DEmitterDiameterMM = d.water3DEmitterDiameterMM;
        ui.water3DEmitterWidthMM = d.water3DEmitterWidthMM;
        ui.water3DEmitterHeightMM = d.water3DEmitterHeightMM;
        ui.water3DEmitterUseFlowRate = d.water3DEmitterUseFlowRate;
        ui.water3DEmitterFlowLps = d.water3DEmitterFlowLps;
        ui.water3DEmitterSpeed = d.water3DEmitterSpeed;
        for (int a = 0; a < 3; ++a) {
            ui.water3DEmitterPos[a] = d.water3DEmitterPos[a];
            ui.water3DEmitterDir[a] = d.water3DEmitterDir[a];
        }
        ui.water3DEmitterDirection = d.water3DEmitterDirection;
        ui.water3DEmitterBC = d.water3DEmitterBC;
        ui.water3DEmitterPipeMM = d.water3DEmitterPipeMM;
        ui.brushRadius = d.brushRadius;
        ui.water3DSourceVelX = d.water3DSourceVelX;
        ui.water3DSourceVelY = d.water3DSourceVelY;
        ui.water3DDyeOn = d.water3DDyeOn;
        ui.water3DRigPlateDyeOn = d.water3DRigPlateDyeOn;   // plan step 62
        for (int q = 0; q < 3; ++q) { ui.water3DRigPlateDyePlate[q] = d.water3DRigPlateDyePlate[q]; ui.water3DRigPlateDyeColour[q] = d.water3DRigPlateDyeColour[q]; }
        ui.water3DRigPlateDyeWhere = d.water3DRigPlateDyeWhere;
        ui.water3DRigPlateDyeYLoMM = d.water3DRigPlateDyeYLoMM;
        ui.water3DRigPlateDyeYHiMM = d.water3DRigPlateDyeYHiMM;
        ui.water3DRigPlateDyeSizeMM = d.water3DRigPlateDyeSizeMM;
        ui.water3DRigPlateDyeRate = d.water3DRigPlateDyeRate;
        ui.water3DDyePortKind = d.water3DDyePortKind;
        ui.water3DDyeLines = d.water3DDyeLines;
        ui.water3DDyeStripeMM = d.water3DDyeStripeMM;
        ui.water3DDyeJetsAcross = d.water3DDyeJetsAcross;
        ui.water3DDyeJetMM = d.water3DDyeJetMM;
        ui.water3DDyeVolumeOpacity = d.water3DDyeVolumeOpacity;
        ui.water3DDyeShade = d.water3DDyeShade;
        ui.water3DDyeFactor = d.water3DDyeFactor;
        ui.water3DDyeScheme = d.water3DDyeScheme;
        ui.water3DDyeTracers = d.water3DDyeTracers;
        ui.water3DDyePulsed = d.water3DDyePulsed;
        ui.water3DDyePulseOn = d.water3DDyePulseOn;
        ui.water3DDyePulseOff = d.water3DDyePulseOff;
        ui.water3DDyeColours = d.water3DDyeColours;
        ui.water3DDyeShow = d.water3DDyeShow;
        ui.water3DDyeSlab = d.water3DDyeSlab;
        ui.water3DDyeSlabMM = d.water3DDyeSlabMM;
        ui.water3DDyeSlabCentre = d.water3DDyeSlabCentre;
        ui.water3DDyeOpacity = d.water3DDyeOpacity;
        ui.water3DSourceVelZ = d.water3DSourceVelZ;
        ui.water3DSourceDepth = d.water3DSourceDepth;
        ui.water3DBrushAir = d.water3DBrushAir;
        ui.water3DAirBrushRate = d.water3DAirBrushRate;
        ui.water3DGeyserRate = d.water3DGeyserRate;
        ui.water3DGeyserSpeed = d.water3DGeyserSpeed;
        ui.water3DGeyserRadiusM = d.water3DGeyserRadiusM;
        ui.water3DGeyserDuration = d.water3DGeyserDuration;
        ui.water3DInkOn = d.water3DInkOn;
        ui.water3DInkPortKind = d.water3DInkPortKind;
        ui.water3DInkStripeMM = d.water3DInkStripeMM;
        for (int q = 0; q < 4; ++q) ui.water3DInkPortOn[q] = d.water3DInkPortOn[q];
    }
}

void Water3DViewTab(Frame& f) {
    Settings& ui = f.ui;
    const MACWater3D& w = f.water3D;
    Anchor("water3d-view");

    Group("What is drawn");
    static const char* const viewItems[] = { "Volume", "Slice", "Surface" };
    ui.water3DViewMode = std::clamp(ui.water3DViewMode, 0, 2);
    RowCombo("View mode", &ui.water3DViewMode, viewItems, 3);
    Help(K::Display, "ui.water3DViewMode (key V)", "Surface: a lit surface of the liquid, the water look. Volume: a fog of the liquid fraction. Slice: one plane of cells with a field in colour.");
    static const char* const displayItems[] = { "Image only", "Particles only", "Image + particles" };
    ui.water3DDisplayMode = std::clamp(ui.water3DDisplayMode, 0, 2);
    RowCombo("Show", &ui.water3DDisplayMode, displayItems, 3);
    Help(K::Display, "ui.water3DDisplayMode (key P)", "The rendered image (surface, volume or slice), the particles as dots (water yellow, air white), or both.");
    if (ui.water3DTwoPhase) {
        Check("Water particles", &ui.water3DShowLiquidParticles);
        Help(K::Display, "ui.water3DShowLiquidParticles (key W)", "Draw the water particles (yellow) when particles are shown.");
        ImGui::SameLine();
        Check("Air particles", &ui.water3DShowAirParticles);
        Help(K::Display, "ui.water3DShowAirParticles (key A)", "Draw the air particles (white) when particles are shown. Air alone reveals bubbles and the geyser plume inside the pool.");
        Check("Air only under water (bubbles)", &ui.water3DAirSubmergedOnly);
        Help(K::Display, "ui.water3DAirSubmergedOnly (key U)", "Hides the air above the pool and draws only air particles that have water above them, so bubbles and plumes show through the surface.");
    }
    RowSliderInt("Particles drawn", &ui.water3DParticleDrawCount, 2000, 100000);
    Help(K::Display, "ui.water3DParticleDrawCount", "Largest number of particles drawn per frame; they are sampled evenly from all of them.");
    Check("Show ink", &ui.water3DInkShow);
    Help(K::Display, "ui.water3DInkShow (VIZIOR_WATER3D_INK_SHOW)",
         "The channel's ink (Sources tab): every inked particle drawn as a point over the image, red and green (at most 150 000; above that an "
         "even sample), in the volume and surface views, not in the slice view. The solver picks the inked particles out (on the graphics card only "
         "they are copied), refreshed 10 times a second. Display only: the simulation is the same with it off.");
    ImGui::BeginDisabled(!ui.water3DInkShow);
    RowChoice("Ink shown", &ui.water3DInkSlab, "Slab", true, "Whole depth");
    Help(K::Display, "ui.water3DInkSlab (VIZIOR_WATER3D_INK_SLAB)",
         "Slab: only the ink between two planes of constant depth (z), so ink from other depths does not cover the motion in that plane; "
         "the channel's plates hide the ink behind them. Whole depth: all of it.");
    ImGui::BeginDisabled(!ui.water3DInkSlab);
    RowSliderFloat("Slab thickness (mm)", &ui.water3DInkSlabMM, 2.0f, 100.0f, "%.0f");
    Help(K::Display, "ui.water3DInkSlabMM (VIZIOR_WATER3D_INK_SLAB_MM)", "Thickness of the slab along the depth (5 cells at 10 mm).");
    RowSliderFloat("Slab centre (depth fraction)", &ui.water3DInkSlabCentre, 0.0f, 1.0f, "%.2f");
    Help(K::Display, "ui.water3DInkSlabCentre", "Where the slab sits: 0 = the wall at z = 0 (nearest the starting camera), 0.5 = mid depth, 1 = the far wall.");
    ImGui::EndDisabled();
    RowSliderFloat("Ink point size (px)", &ui.water3DInkPointPx, 1.0f, 6.0f, "%.1f");
    Help(K::Display, "ui.water3DInkPointPx", "Radius of an ink point on the screen (1.5 px: the particles of a 10 mm slab just touch at the full view; zoom in for detail). From 2.2 px a dark rim is added.");
    ImGui::EndDisabled();
    KeyValue("Ink particles drawn", "%d", LiveInt(ui.water3DInkShown));
    KeyValue("Ink particles found", "%d", LiveInt(ui.water3DInkFound));
    KeyValue("Ink fetch", "%.2f ms", LiveNum(ui.water3DInkSyncMs, 0.0, 10000.0));

    const bool slice = (ui.water3DViewMode == 1);
    if (slice) {
        Group("Slice");
        static const char* const axisItems[] = { "XY", "XZ", "YZ" };
        ui.water3DSliceAxis = std::clamp(ui.water3DSliceAxis, 0, 2);
        RowCombo("Slice plane", &ui.water3DSliceAxis, axisItems, 3);
        Help(K::Display, "ui.water3DSliceAxis", "XY: a vertical plane seen from the front. XZ: a horizontal plane seen from above. YZ: a vertical plane seen from the side.");
        const int maxSlice = (ui.water3DSliceAxis == 0) ? std::max(0, w.nz - 1)
                           : (ui.water3DSliceAxis == 1) ? std::max(0, w.ny - 1) : std::max(0, w.nx - 1);
        ui.water3DSliceIndex = std::clamp(ui.water3DSliceIndex, 0, maxSlice);
        static const char* const fieldItems[] = { "Water", "Pressure", "Divergence", "Speed", "Level set" };
        ui.water3DDebugField = std::clamp(ui.water3DDebugField, 0, 4);
        RowCombo("Field", &ui.water3DDebugField, fieldItems, 5);
        Help(K::Display, "ui.water3DDebugField (MACWater3D::DebugField)", "Water: liquid fraction. Pressure: in Pa in the probe. Divergence in 1/s, speed in m/s, level set (two-phase) in m.");
        RowSliderInt("Slice index (cells)##w3d", &ui.water3DSliceIndex, 0, std::max(0, maxSlice));
        Help(K::Display, "ui.water3DSliceIndex (keys [ and ])", "Which plane of cells, counted from the wall.");
        {
            const float at = ((float)std::clamp(ui.water3DSliceIndex, 0, maxSlice) + 0.5f) * w.dx - w.tankOrigin().x;
            static const char* const kAxisNames[] = { "z", "y", "x" };
            static const char* const kFieldUnits[] = { "liquid fraction (1)", "pressure (Pa in the probe)", "divergence (1/s)", "speed (m/s)", "level set (m)" };
            KeyValue("Slice at (tank coord.)", "%s = %.5f m", kAxisNames[std::clamp(ui.water3DSliceAxis, 0, 2)], at);
            KeyValue("Shown", "%s", kFieldUnits[std::clamp(ui.water3DDebugField, 0, 4)]);
            Readout("Colours are scaled with the box size so a scaled copy of a scene looks the same; hover the slice for the value in SI units.");
        }
    } else {
        Group("Camera");
        RowSliderFloat("Yaw (deg)##w3d", &ui.water3DViewYawDeg, -180.0f, 180.0f);
        Help(K::Display, "ui.water3DViewYawDeg", "Turn around the vertical axis. In the view: drag with the right or middle button, or Alt + left button.");
        RowSliderFloat("Pitch (deg)##w3d", &ui.water3DViewPitchDeg, -89.0f, 89.0f);
        Help(K::Display, "ui.water3DViewPitchDeg", "Tilt up or down.");
        RowSliderFloat("Zoom (x)##w3d", &ui.water3DViewZoom, 0.35f, 3.5f);
        Help(K::Display, "ui.water3DViewZoom", "In the view: the mouse wheel, or Alt + right button drag.");
        if (ActionButton("Reset view##w3d")) {
            ui.water3DViewYawDeg = 35.0f;
            ui.water3DViewPitchDeg = 20.0f;
            ui.water3DViewZoom = 1.15f;
        }
        Help(K::Display, "yaw 35, pitch 20, zoom 1.15", "Back to the starting camera. In the view: double-click the middle button.");
        // 2026-11-29: the rig's two filming directions (the rig starts with the view from above)
        if (ActionButton("From above##w3dcam")) SetWater3DRigCamera(ui, 0);
        Help(K::Display, "UI::SetWater3DRigCamera(ui, 0)",
             "Looks straight down, the inlet on the left. The rig's default view: its plates stand vertically, so their eddies turn about "
             "vertical axes and show from above, the way the rig will be filmed.");
        ImGui::SameLine();
        if (ActionButton("From the side##w3dcam")) SetWater3DRigCamera(ui, 1);
        Help(K::Display, "UI::SetWater3DRigCamera(ui, 1)", "Looks through the front wall (z = 0), the inlet on the left: the level, the jets and the low wall show from here.");
    }

    Group("Look");
    ImGui::BeginDisabled(slice);
    RowSliderFloat("Density scale (x)##w3d", &ui.water3DVolumeDensity, 0.2f, 8.0f);
    Help(K::Display, "ui.water3DVolumeDensity", "Opacity of the liquid in the volume view. Not used in the slice view.");
    RowSliderFloat("Surface threshold (fraction)##w3d", &ui.water3DSurfaceThreshold, 0.01f, 0.75f);
    Help(K::Display, "ui.water3DSurfaceThreshold", "Liquid fraction at which the surface view draws the surface. Lower shows thin streams and sheets, higher hides spray. Not used in the slice view.");
    Check("Sparse water as drops", &ui.water3DSparseDrops);
    Help(K::Display, "ui.water3DSparseDrops", "Surface view: water too sparse for the surface (a sheet running off an object, spray) is drawn as drops, one per particle with the particle's volume. Display only: the simulation is the same with it off.");
    ImGui::EndDisabled();
    RowSliderFloat("Water opacity (1)", &ui.waterAlpha, 0.0f, 1.0f);
    Help(K::Display, "WaterRenderSettings::alpha", "Opacity of the rendered water. One value shared by Water 2D, Water 3D and Coupled.");

    Group("Speed of the display");
    Check("Smooth display (60 fps)", &ui.water3DSmoothDisplay);
    Help(K::Display, "ui.water3DSmoothDisplay (VIZIOR_SIM_SLICES=0 turns it off)", "On (default): on the graphics card the simulation step runs in time slices between the frames, so the window is drawn 60 times a second and the camera stays smooth however long a step takes; the picture of the water and the dye changes when a step is finished. Only states the simulation produced are shown, none in between. Display only: the step and its results are the same with it off. Off: one whole step per frame, as before. Not used with the slice view, the particle views, the CPU backend or during a bake.");
    Check("Real-time preview (coarse cells)", &ui.water3DPreview);
    Help(K::Display, "ui.water3DPreview (VIZIOR_WATER3D_PREVIEW=1)", "Off (default): the simulation runs on the set cell size, however long that takes (the channel at 2 mm: about a third of real time on the RTX 4070 SUPER). On: at the next restart the tank is built with cells twice the set size (the channel: 4 mm, an eighth of the cells and particles), which keeps up with the clock: one simulated second per second. A preview only and not for data: the flow is the coarser grid's and differs from the fine one (thinner features are lost, more numerical damping). A bake of the workspace as set up ignores this switch and uses the set cell size; a bake of the live simulation is refused while the preview runs; the status bar says PREVIEW. Tank given in metres only. Applied on restart.");
    if (ui.water3DPreview) {
        Check("Preview: steps of up to two cells", &ui.water3DPreviewTwoCellSteps);
        Help(K::Display, "ui.water3DPreviewTwoCellSteps (VIZIOR_WATER3D_PREVIEW_STEPS=1 switches it off)", "On (default since 2026-12-04): while the preview runs, the fastest water may cross twice the set cells per step (CFL x 2, at most 2 cells), which takes about 1.7 times fewer steps. A numerical setting (time integration), preview only: bakes and Water3DRun never use it. Measured in the rig at 4 mm cells and 0.2 L/s against steps of one cell: filling 0.64 -> 1.05 times real time and filled 0.45 -> 0.73 (solver alone); level, volume, front, wakes, pool roughness and speed kicks within the run-to-run scatter; the jets land 1.2 mm shorter and the front's tip reaches the outlet wall about 0.1 s early. At 0.4 and 0.8 L/s (10-14 s, filling and filled) it ran as sound as with steps of one cell: no water lost, no speed kicks, the level within 2 mm; at 0.8 L/s the jets land 7 mm shorter. In the viewer on the RTX 4070 SUPER: 1.0 times real time while the trough fills and 0.8 once it is full and spilling (0.9 and 0.45 with steps of one cell); started full 0.68 (0.43). Not measured beyond 24 s or with dye. A stress test (a glass thrown at its wall) ran clean up to 3 cells per step and blew up in 1 run of 4 at 4 cells, so 2 is inside the range with room. Off: steps of one cell, the preview as before. Takes effect at once.");
    }
    Check("Limit the render rate", &ui.water3DThrottleRendering);
    Help(K::Display, "ui.water3DThrottleRendering", "On: the image is refreshed at most at the rate below while the simulation runs, the steps in between are not drawn. Off (default): every frame; a frame costs about half a millisecond on the GPU path.");
    ImGui::BeginDisabled(!ui.water3DThrottleRendering);
    RowSliderFloat("Render rate (fps)##w3d", &ui.water3DRenderFPS, 4.0f, 60.0f, "%.0f fps");
    Help(K::Display, "ui.water3DRenderFPS", "Refreshes of the image per second with the limit on.");
    ImGui::EndDisabled();
    RowSliderFloat("3D render scale (x)", &ui.volumeRenderScale, 0.50f, 1.50f);
    Help(K::Display, "ui.volumeRenderScale", "Resolution of the 3D image relative to the viewport. Shared with Smoke 3D.");
    ViewZoomRow(ui);

    Readout("Keys with the mouse over the view: V view mode, P image / particles, [ and ] slice%s. All of them: Help > Keyboard and mouse.",
            ui.water3DTwoPhase ? ", W A U particles, B brush, G geyser" : "");

    if (DefaultsButton("Water 3D view")) {
        const Settings& d = Defaults();
        ui.water3DViewMode = d.water3DViewMode;
        ui.water3DDisplayMode = d.water3DDisplayMode;
        ui.water3DShowLiquidParticles = d.water3DShowLiquidParticles;
        ui.water3DShowAirParticles = d.water3DShowAirParticles;
        ui.water3DAirSubmergedOnly = d.water3DAirSubmergedOnly;
        ui.water3DParticleDrawCount = d.water3DParticleDrawCount;
        ui.water3DInkShow = d.water3DInkShow;
        ui.water3DInkSlab = d.water3DInkSlab;
        ui.water3DInkSlabMM = d.water3DInkSlabMM;
        ui.water3DInkSlabCentre = d.water3DInkSlabCentre;
        ui.water3DInkPointPx = d.water3DInkPointPx;
        ui.water3DSliceAxis = d.water3DSliceAxis;
        ui.water3DSliceIndex = d.water3DSliceIndex;
        ui.water3DDebugField = d.water3DDebugField;
        ui.water3DViewYawDeg = d.water3DViewYawDeg;
        ui.water3DViewPitchDeg = d.water3DViewPitchDeg;
        ui.water3DViewZoom = d.water3DViewZoom;
        ui.water3DVolumeDensity = d.water3DVolumeDensity;
        ui.water3DSurfaceThreshold = d.water3DSurfaceThreshold;
        ui.water3DSparseDrops = d.water3DSparseDrops;
        ui.waterAlpha = d.waterAlpha;
        ui.water3DSmoothDisplay = d.water3DSmoothDisplay;
        ui.water3DPreview = d.water3DPreview;
        ui.water3DPreviewTwoCellSteps = d.water3DPreviewTwoCellSteps;
        ui.water3DThrottleRendering = d.water3DThrottleRendering;
        ui.water3DRenderFPS = d.water3DRenderFPS;
        ui.volumeRenderScale = d.volumeRenderScale;
        ui.viewScale = d.viewScale;
    }
}

void Water3DAdvancedTab(Frame& f) {
    Settings& ui = f.ui;
    const MACWater3D& w = f.water3D;
    const MACWater3D::Stats& st = w.stats();

    Readout("Solver switches and numerical devices. The defaults are the tested set; change them to study the solver, not to set up a run.");

    ui.water3DPressureSolverMode = 0;  // MGPCG is the only 3D water solver
    if (AdvancedHeader("Pressure solve", "water3d-pressure")) {
        Readout("MGPCG: conjugate gradients preconditioned with multigrid. The pressure field is p / rho in m^2/s^2; the slice probe shows it in Pa.");
        KeyValue("Last solve", "%.3f ms", LiveNum(st.pressureMs, 0.01, 999.0));
        KeyValue("Iterations", "%d", LiveInt(st.pressureIters, 0, 9999));
        KeyValue("Residual", "%.2e 1/s^2", LiveNum(st.pressureResidual, 1.0e-12, 9.99e12));
        KeyValue("Divergence left", "%.2e 1/s", LiveNum(st.postProjectionMaxDivergence, 1.0e-12, 9.99e12));
        if (g_readoutWrapForTest) {   // negative control of the read-out test: the wrapping line of before 2026-11-12
            KeyValue("Last solve (old style)", "%.2f ms, %d iterations, residual %.2e 1/s^2", LiveNum(st.pressureMs, 0.01, 999.0),
                     LiveInt(st.pressureIters, 0, 9999), LiveNum(st.pressureResidual, 1.0e-12, 9.99e12));
        }
        RowSliderInt("Max iterations##w3d", &ui.water3DPressureMGVCycles, 2, 200);
        Help(K::Device, "MACWater3D::Params::pressureMGVCycles", "Iteration cap of the pressure solve (one multigrid V-cycle per iteration). The solve stops earlier when the residual is small enough.");
        RowSliderInt("Coarse-grid sweeps##w3d", &ui.water3DPressureMGCoarseIters, 8, 320);
        Help(K::Device, "MACWater3D::Params::pressureMGCoarseIters", "Relaxation sweeps on the coarsest multigrid level.");
        RowSliderFloat("Smoother omega, CPU (1)##w3d", &ui.water3DPressureMGOmega, 0.1f, 1.95f);
        Help(K::Device, "MACWater3D::Params::pressureMGOmega", "Relaxation factor of the multigrid smoother on the CPU backend.");
        Check("Multigrid keeps the surface (CPU)", &ui.water3DMGKeepSurface);
        Help(K::Device, "MACWater3D::Params::pressureMGKeepSurface",
             "On by default since 2026-11-11: a coarse multigrid cell with an air child is air. Off: the CPU single-phase solve could stall at its "
             "iteration cap in splashing flows and leave divergence (dam break 48^3: up to 15 1/s).");
        Check("Flexible conjugate gradients (CPU)", &ui.water3DFlexibleCG);
        Help(K::Device, "MACWater3D::Params::pressureFlexibleCG", "On by default: the conjugate-gradient update that stays valid for the non-symmetric V-cycle. Off: the standard update, which can stall.");
    }

    if (AdvancedHeader("Particle-grid transfer", "water3d-transfer")) {
        Check("APIC transfer", &ui.water3DUseAPIC);
        Help(K::Device, "MACWater3D::Params::useAPIC", "On (default): affine particle-in-cell, which keeps rotation without noise. Off: a FLIP / PIC blend with the two settings below.");
        ImGui::BeginDisabled(ui.water3DUseAPIC);
        RowSliderFloat("FLIP share per ref. time (1)##w3d", &ui.water3DFlipBlend, 0.0f, 1.0f);
        Help(K::Device, "MACWater3D::Params::flipBlend",
             "PIC damping, used only with APIC off: the fraction of the particles' velocity noise kept per reference time; each step uses "
             "blend^(dt / reference time), so the damping does not depend on the step size. 1 = pure FLIP.");
        RowSliderFloat("FLIP reference time (s)##w3d", &ui.water3DFlipBlendRefTime, 0.0f, 0.1f, "%.4f");
        Help(K::Device, "MACWater3D::Params::flipBlendRefTime", "Stated for a 1 m box, scaled with sqrt(box size / 1 m). 0 = the blend per step (the damping then depends on the step size).");
        KeyValue("This step", "%.3f ms", LiveNum(1000.0f * w.dt, 0.01, 999.0));
        KeyValue("Blend this step", "%.4f", LiveNum(w.flipBlendForStep(w.dt), 0.0, 1.0));
        ImGui::EndDisabled();
    }

    if (AdvancedHeader("Density projection", "water3d-density")) {
        Check("Density projection", &ui.water3DDensityProjection);
        Help(K::Device, "MACWater3D::Params::densityProjection", "Relaxes the particle density back to particles per cell through the pressure solve, so poured water raises the level instead of compressing the liquid.");
        RowSliderFloat("Relax time (s)##w3d", &ui.water3DDensityRelaxTime, 0.02f, 0.50f);
        Help(K::Device, "MACWater3D::Params::densityRelaxTime", "Stated for a 1 m box. In a box of another size the solver uses this value times sqrt(box size / 1 m), so a scaled copy of a scene behaves the same.");
        if (w.boxLengthScale() != 1.0f) KeyValue("In this box", "%.3f ms", 1000.0f * w.effectiveDensityRelaxTime());
        KeyValue("Max density excess", "%.1f %%", LiveNum(100.0f * st.maxDensityError, 0.0, 9999.9));
    }

    if (AdvancedHeader("Viscosity solve", "water3d-viscosity")) {
        Check("Wall on the cell face", &ui.water3DViscWallOnFace);
        Help(K::Device, "MACWater3D::Params::viscosityWallOnFace",
             "On by default since 2026-11-11: the no-slip wall of the viscosity solve lies on the cell face (second order). Off: half a cell inside the "
             "wall, wall friction under-stated (viscous decay 0.61-0.68 of the no-slip theory at 64 cells).");
        Check("Converge the viscosity solve", &ui.water3DViscConverge);
        Help(K::Device, "MACWater3D::Params::viscosityConverge",
             "On by default since 2026-11-11: the GPU takes as many Jacobi sweeps as nu dt / dx^2 needs and the CPU solve may iterate past 20, so the "
             "viscosity means its value at every cell size. Off: at most 20 sweeps (under-damps at large nu dt / dx^2, e.g. 1 mm cells).");
        {
            const float alpha = (w.dx > 0.0f) ? ui.water3DViscosity * w.dt / (w.dx * w.dx) : 0.0f;
            MACWater3D::Params vp = w.params;
            vp.viscosityConverge = ui.water3DViscConverge;
            KeyValue("nu dt / dx^2", "%.3e", LiveNum(alpha, 0.0, 99.0));
            KeyValue("GPU Jacobi sweeps", "%d", LiveInt(alpha > 1.0e-7f ? MACWater3D::viscositySweepCount(vp, alpha) : 0, 0, 2000));
        }
        // Params::subgridModel (2026-11-29): off by default; shown here, switched only before start (text only, no control)
        KeyValue("Subgrid model", "%s", w.params.subgridModel == 2 ? "sigma" : (w.params.subgridModel == 1 ? "WALE" : "off"));
        Readout("Subgrid model: off, not needed. Tested 2026-11-29 up to 0.8 L/s at 2 mm cells: it did not bring the flow closer to a "
                "1 mm run (changes below run-to-run noise). To try it: start with VIZIOR_WATER3D_SUBGRID=sigma (channel, graphics card).");
    }

    if (AdvancedHeader("Reseeding", "water3d-reseed")) {
        RowSliderInt("Relax passes##w3d", &ui.water3DRelaxIters, 0, 8);
        Help(K::Device, "MACWater3D::Params::reseedRelaxIters", "Passes that push freshly seeded particles apart.");
        RowSliderFloat("Relax strength (1)##w3d", &ui.water3DRelaxStrength, 0.0f, 1.0f);
        Help(K::Device, "MACWater3D::Params::reseedRelaxStrength", "Push-apart of freshly seeded particles, as a fraction of their overlap.");
    }

    if (AdvancedHeader("Damping and dissipation", "water3d-damping")) {
        WaterDampingRows(ui, true);
        // 2026-11-29: left out on purpose (reports/flow-look-2026-11-29.md); text only
        Readout("Vorticity confinement: not used. The solver damps a resolved vortex only 1.12 x as much as water's own viscosity "
                "(Taylor-Green test, 2 mm cells), so confinement would only add swirl that is not physics.");
        const float rate = w.dissipationRate();
        if (rate > 0.0f) {
            KeyValue("Liquid removal now", "%.4f 1/s (kept per %.2f ms)", rate, 1000.0f * w.effectiveDissipationRefTime());
        } else {
            KeyValue("Liquid removal now", "off");
        }
    }

    if (AdvancedHeader("Two-phase numerics", "water3d-twophase-numerics")) {
        if (!ui.water3DTwoPhase) Readout("These act only with two-phase air on (Fluid tab).");
        ImGui::BeginDisabled(!ui.water3DTwoPhase);
        Check("Volume control", &ui.water3DVolumeControl);
        Help(K::Device, "MACWater3D::Params::twoPhaseVolumeControl",
             "Holds the level-set liquid volume at the injected volume (paper section 3.5) by inflating or deflating the whole pool. Off by default: the "
             "particles conserve the liquid and the density projection keeps its density; the controller mostly reacted to how bubbles are represented "
             "and heaved the pool at every burst.");
        Check("Liquid-defined surface", &ui.water3DLiquidInterface);
        Help(K::Device, "MACWater3D::Params::twoPhaseLiquidInterface + twoPhaseLiquidFaces",
             "On: the surface is the water particles' own surface (shared with the air only inside bubble walls) and the water carries every face of its "
             "cells. Off: the paper's surface midway between water and air particles, which let a sloshing wave gain energy (about 2 percent per period at 64^3).");
        Check("Per-phase projection", &ui.water3DPhaseCoefficients);
        Help(K::Device, "MACWater3D::Params::twoPhasePhaseCoefficients",
             "On: water on a face that lies just on the air side of the surface is accelerated with the water's density and falls under gravity. Off: the "
             "paper's single coefficient per face, which accelerated that water 833 times too much and threw it at the lid when bubbles burst.");
        Check("Air refill creates water", &ui.water3DRefillLiquid);
        Help(K::Device, "MACWater3D::Params::twoPhaseRefillLiquid",
             "Off: the air refill only creates air, the water is conserved particle by particle. On: the paper's rule; water appears near the surface and "
             "is thinned at depth to hold the count, which lifts mass for free.");
        RowSliderFloat("Air speed cap (m/s)##w3d", &ui.water3DAirMaxSpeed, 0.0f, 100.0f, "%.1f");
        Help(K::Device, "MACWater3D::Params::twoPhaseAirMaxSpeed",
             "Clamps the air velocity after the projection (0 = off). Incompressible air reacts about 833 times faster than water to the same pressure "
             "difference, so bursting films and closing gaps would otherwise drive air jets of hundreds of m/s and stall the time step. Experimental; not scaled with the box size.");
        ImGui::BeginDisabled(!ui.water3DPocketVolume);
        float relaxMs = 1000.0f * ui.water3DPocketRelaxTime;
        if (RowSliderFloat("Pocket time constant (ms)##w3d", &relaxMs, 2.0f, 200.0f, "%.0f", ImGuiSliderFlags_Logarithmic)) {
            ui.water3DPocketRelaxTime = 0.001f * relaxMs;
        }
        Help(K::Device, "MACWater3D::Params::twoPhasePocketRelaxTime",
             "Time constant with which a closed air pocket's volume error is removed, in the 1 m reference box (scaled with the square root of the box "
             "size), at least two steps. Needs \"Closed air pockets keep their volume\" (Fluid tab).");
        RowSliderFloat("Smallest pocket held (cells)##w3d", &ui.water3DPocketMinCells, 1.0f, 512.0f, "%.0f", ImGuiSliderFlags_Logarithmic);
        Help(K::Limit, "MACWater3D::Params::twoPhasePocketMinCells", "Smaller pockets are followed but not held (a sphere of 2 cells radius holds 33 cells); they belong to the planned sub-grid bubbles.");
        ImGui::EndDisabled();
        ImGui::EndDisabled();
        if (ui.water3DTwoPhase) {
            const double cellVolume = (double)w.dx * (double)w.dx * (double)w.dx;
            KeyValue("Liquid particles", "%d", LiveInt(st.liquidParticleCount));
            KeyValue("Air particles", "%d", LiveInt(st.airParticleCount));
            KeyValue("Level-set volume", "%.5f L", LiveNum(1000.0f * st.liquidVolume, 1.0e-6, 1000.0));
            KeyValue("Volume target", "%.5f L", LiveNum(1000.0f * st.liquidVolumeTarget, 1.0e-6, 1000.0));
            KeyValue("Escaped particles", "%d", LiveInt(st.particlesEscaped));
            KeyValue("Bumped particles", "%d", LiveInt(st.particlesBumped));
            if (ui.water3DPocketVolume) {
                KeyValue("Pockets held", "%d", LiveInt(st.airPocketCount, 0, 99999));
                KeyValue("Smallest pocket held", "%.4f cm^3", 1.0e6 * (double)ui.water3DPocketMinCells * cellVolume);
                KeyValue("Pocket labelling", "%.3f ms", LiveNum((double)st.airPocketMs, 0.01, 999.0));
            }
        }
    }

    if (DefaultsButton("Water 3D advanced")) {
        const Settings& d = Defaults();
        ui.water3DPressureMGVCycles = d.water3DPressureMGVCycles;
        ui.water3DPressureMGCoarseIters = d.water3DPressureMGCoarseIters;
        ui.water3DPressureMGOmega = d.water3DPressureMGOmega;
        ui.water3DMGKeepSurface = d.water3DMGKeepSurface;
        ui.water3DFlexibleCG = d.water3DFlexibleCG;
        ui.water3DUseAPIC = d.water3DUseAPIC;
        ui.water3DFlipBlend = d.water3DFlipBlend;
        ui.water3DFlipBlendRefTime = d.water3DFlipBlendRefTime;
        ui.water3DDensityProjection = d.water3DDensityProjection;
        ui.water3DDensityRelaxTime = d.water3DDensityRelaxTime;
        ui.water3DViscWallOnFace = d.water3DViscWallOnFace;
        ui.water3DViscConverge = d.water3DViscConverge;
        ui.water3DRelaxIters = d.water3DRelaxIters;
        ui.water3DRelaxStrength = d.water3DRelaxStrength;
        ui.waterVelDamping = d.waterVelDamping;
        ui.waterDissipation = d.waterDissipation;
        ui.water3DVolumeControl = d.water3DVolumeControl;
        ui.water3DLiquidInterface = d.water3DLiquidInterface;
        ui.water3DPhaseCoefficients = d.water3DPhaseCoefficients;
        ui.water3DRefillLiquid = d.water3DRefillLiquid;
        ui.water3DAirMaxSpeed = d.water3DAirMaxSpeed;
        ui.water3DPocketRelaxTime = d.water3DPocketRelaxTime;
        ui.water3DPocketMinCells = d.water3DPocketMinCells;
    }
}

// ------------------------------------------------------------------------------------------------------------
// Smoke 3D
// ------------------------------------------------------------------------------------------------------------

void Smoke3DSceneTab(Frame& f) {
    Settings& ui = f.ui;
    const MACSmoke3D& s = f.smoke3D;

    Group("Running now");
    KeyValue("Grid", "%d x %d x %d cells", s.nx, s.ny, s.nz);
    KeyValue("Box", "1 m along the longest side");
    KeyValue("Backend", "%s", s.stats().backendName);
    KeyValue("Active cells", "%d", LiveInt(s.stats().activeCells));
    KeyValue("Max speed", "%.4f m/s", LiveNum(s.stats().maxSpeed, 0.0, 999.9999));

    Group("Grid (applied on restart)");
    RowInputInt("Grid nx (cells)##s3d", &ui.smoke3DNX, 8, 32);
    Help(K::Setup, "ui.smoke3DNX", "Cells along x. The box is 1 m along its longest side.");
    RowInputInt("Grid ny (cells)##s3d", &ui.smoke3DNY, 8, 32);
    Help(K::Setup, "ui.smoke3DNY", "Cells along y (height).");
    RowInputInt("Grid nz (cells)##s3d", &ui.smoke3DNZ, 8, 32);
    Help(K::Setup, "ui.smoke3DNZ", "Cells along z (depth).");
    ui.smoke3DNX = std::max(1, ui.smoke3DNX);
    ui.smoke3DNY = std::max(1, ui.smoke3DNY);
    ui.smoke3DNZ = std::max(1, ui.smoke3DNZ);
    KeyValue("Total cells", "%lld", (long long)ui.smoke3DNX * (long long)ui.smoke3DNY * (long long)ui.smoke3DNZ);
    const bool pending = s.nx != ui.smoke3DNX || s.ny != ui.smoke3DNY || s.nz != ui.smoke3DNZ;
    PendingNote(pending, "Not applied yet: the grid above differs from the running one.");
    if (ApplyButton("Apply and restart##s3d", pending)) f.actions.applySmoke3DGridRequested = true;
    Help(K::Setup, "Actions::applySmoke3DGridRequested", "Rebuilds the box at this grid and restarts the simulation; the smoke in it is lost. \"Reset workspace\" in the Vizior Hub does the same.");

    Group("Top of the box (takes effect at once)");
    Check("Open top (outflow)##s3d", &ui.smoke3DOpenTop);
    Help(K::Physics, "MACSmoke3D::Params::openTop", "Open: smoke leaves through the top. Closed: the top is a wall.");

    if (DefaultsButton("Smoke 3D scene")) {
        const Settings& d = Defaults();
        ui.smoke3DNX = d.smoke3DNX;
        ui.smoke3DNY = d.smoke3DNY;
        ui.smoke3DNZ = d.smoke3DNZ;
        ui.smoke3DOpenTop = d.smoke3DOpenTop;
    }
}

void Smoke3DFluidTab(Frame& f) {
    Settings& ui = f.ui;
    Group("Forces");
    RowSliderFloat("Buoyancy scale (x)", &ui.smoke3DBuoyancyScale, 0.0f, 5.0f);
    Help(K::Device, "MACSmoke3D::Params::buoyancyScale", "Multiplies the lift of hot smoke; 1 is the physical Boussinesq value.");
    RowSliderFloat("Gravity (m/s^2)##s3d", &ui.smoke3DGravity, 0.0f, 20.0f);
    Help(K::Physics, "MACSmoke3D::Params::gravity", "Magnitude of gravity, which drives the buoyancy.");
    RowSliderFloat("Velocity damping (1/s)##s3d", &ui.smoke3DVelDamping, 0.0f, 5.0f);
    Help(K::Device, "MACSmoke3D::Params::velDamping", "Removes velocity at this rate; 0 = off.");
    Group("Diffusion");
    RowSliderFloat("Viscosity (m^2/s)##s3d", &ui.smoke3DViscosity, 0.0f, 0.01f, "%.5f");
    Help(K::Physics, "MACSmoke3D::Params::viscosity", "Kinematic viscosity of the gas (air: 1.5e-5 m^2/s).");
    RowSliderFloat("Smoke diffusivity (m^2/s)", &ui.smoke3DSmokeDiffusivity, 0.0f, 0.01f, "%.5f");
    Help(K::Physics, "MACSmoke3D::Params::smokeDiffusivity", "How fast the smoke density spreads by diffusion.");
    RowSliderFloat("Heat diffusivity (m^2/s)", &ui.smoke3DTempDiffusivity, 0.0f, 0.01f, "%.5f");
    Help(K::Physics, "MACSmoke3D::Params::tempDiffusivity", "How fast the temperature spreads by diffusion.");
    Group("Fading");
    SmokeDissipationRows(ui);

    if (DefaultsButton("Smoke 3D fluid")) {
        const Settings& d = Defaults();
        ui.smoke3DBuoyancyScale = d.smoke3DBuoyancyScale;
        ui.smoke3DGravity = d.smoke3DGravity;
        ui.smoke3DVelDamping = d.smoke3DVelDamping;
        ui.smoke3DViscosity = d.smoke3DViscosity;
        ui.smoke3DSmokeDiffusivity = d.smoke3DSmokeDiffusivity;
        ui.smoke3DTempDiffusivity = d.smoke3DTempDiffusivity;
        ui.smokeDissipation = d.smokeDissipation;
        ui.tempDissipation = d.tempDissipation;
    }
}

void Smoke3DSourcesTab(Frame& f) {
    Settings& ui = f.ui;
    Group("Brush (left mouse button in the view)");
    Check("Brush adds smoke and heat", &ui.paintSmoke3D);
    Help(K::Tool, "ui.paintSmoke3D", "On: holding the left button in the view adds smoke and heat in the brush sphere. Off: the left button does nothing.");
    RowSliderFloat("Brush radius (box fraction)##s3d", &ui.brushRadius, 0.01f, 0.20f);
    Help(K::Tool, "ui.brushRadius x smallest box side", "Radius of the brush sphere as a fraction of the smallest side of the box. One value shared by every workspace's brush.");
    RowSliderFloat("Smoke amount (1)", &ui.smoke3DSourceAmount, 0.0f, 1.0f);
    Help(K::Tool, "addSmokeSourceSphere amount", "Smoke density added by the brush per frame.");
    RowSliderFloat("Heat amount (1)", &ui.smoke3DHeatAmount, 0.0f, 1.0f);
    Help(K::Tool, "addHeatSourceSphere amount", "Temperature added by the brush per frame.");
    RowSliderFloat("Brush velocity x (m/s)##s3d", &ui.smoke3DSourceVelX, -5.0f, 5.0f);
    Help(K::Tool, "addSmokeSourceSphere velocity", "Velocity given to the smoke the brush adds, along x.");
    RowSliderFloat("Brush velocity y (m/s)##s3d", &ui.smoke3DSourceVelY, -5.0f, 5.0f);
    Help(K::Tool, "addSmokeSourceSphere velocity", "Velocity given to the smoke the brush adds, upwards.");
    RowSliderFloat("Brush velocity z (m/s)##s3d", &ui.smoke3DSourceVelZ, -5.0f, 5.0f);
    Help(K::Tool, "addSmokeSourceSphere velocity", "Velocity given to the smoke the brush adds, along z.");
    RowSliderFloat("Brush depth (ray fraction)##s3d", &ui.smoke3DSourceDepth, 0.0f, 1.0f);
    Help(K::Tool, "ui.smoke3DSourceDepth", "Where along the line of sight through the box the brush sphere sits: 0 = front face, 1 = back face. Not used in the slice view.");

    if (DefaultsButton("Smoke 3D sources")) {
        const Settings& d = Defaults();
        ui.paintSmoke3D = d.paintSmoke3D;
        ui.brushRadius = d.brushRadius;
        ui.smoke3DSourceAmount = d.smoke3DSourceAmount;
        ui.smoke3DHeatAmount = d.smoke3DHeatAmount;
        ui.smoke3DSourceVelX = d.smoke3DSourceVelX;
        ui.smoke3DSourceVelY = d.smoke3DSourceVelY;
        ui.smoke3DSourceVelZ = d.smoke3DSourceVelZ;
        ui.smoke3DSourceDepth = d.smoke3DSourceDepth;
    }
}

void Smoke3DViewTab(Frame& f) {
    Settings& ui = f.ui;
    const MACSmoke3D& s = f.smoke3D;

    Group("What is drawn");
    static const char* const viewItems[] = { "Volume", "Slice" };
    ui.smoke3DViewMode = std::clamp(ui.smoke3DViewMode, 0, 1);
    RowCombo("View mode##s3d", &ui.smoke3DViewMode, viewItems, 2);
    Help(K::Display, "ui.smoke3DViewMode", "Volume: the smoke as a fog. Slice: one plane of cells with a field in colour.");
    const bool slice = (ui.smoke3DViewMode == 1);
    if (slice) {
        Group("Slice");
        static const char* const axisItems[] = { "XY", "XZ", "YZ" };
        ui.smoke3DSliceAxis = std::clamp(ui.smoke3DSliceAxis, 0, 2);
        RowCombo("Slice plane##s3d", &ui.smoke3DSliceAxis, axisItems, 3);
        Help(K::Display, "ui.smoke3DSliceAxis", "XY: a vertical plane seen from the front. XZ: a horizontal plane seen from above. YZ: a vertical plane seen from the side.");
        const int maxSlice = (ui.smoke3DSliceAxis == 0) ? std::max(0, s.nz - 1)
                           : (ui.smoke3DSliceAxis == 1) ? std::max(0, s.ny - 1) : std::max(0, s.nx - 1);
        ui.smoke3DSliceIndex = std::clamp(ui.smoke3DSliceIndex, 0, maxSlice);
        static const char* const fieldItems[] = { "Smoke", "Temperature", "Pressure", "Divergence", "Speed" };
        ui.smoke3DDebugField = std::clamp(ui.smoke3DDebugField, 0, 4);
        RowCombo("Field##s3d", &ui.smoke3DDebugField, fieldItems, 5);
        Help(K::Display, "ui.smoke3DDebugField (MACSmoke3D::DebugField)", "The quantity shown in colour on the slice.");
        RowSliderInt("Slice index (cells)##s3d", &ui.smoke3DSliceIndex, 0, std::max(0, maxSlice));
        Help(K::Display, "ui.smoke3DSliceIndex", "Which plane of cells, counted from the wall.");
    } else {
        Group("Camera");
        RowSliderFloat("Yaw (deg)##s3d", &ui.smoke3DViewYawDeg, -180.0f, 180.0f);
        Help(K::Display, "ui.smoke3DViewYawDeg", "Turn around the vertical axis. In the view: drag with the right or middle button, or Alt + left button.");
        RowSliderFloat("Pitch (deg)##s3d", &ui.smoke3DViewPitchDeg, -89.0f, 89.0f);
        Help(K::Display, "ui.smoke3DViewPitchDeg", "Tilt up or down.");
        RowSliderFloat("Zoom (x)##s3d", &ui.smoke3DViewZoom, 0.35f, 3.5f);
        Help(K::Display, "ui.smoke3DViewZoom", "In the view: the mouse wheel, or Alt + right button drag.");
        if (ActionButton("Reset view##s3d")) {
            ui.smoke3DViewYawDeg = 35.0f;
            ui.smoke3DViewPitchDeg = 18.0f;
            ui.smoke3DViewZoom = 1.15f;
        }
        Help(K::Display, "yaw 35, pitch 18, zoom 1.15", "Back to the starting camera. In the view: double-click the middle button.");
    }

    Group("Look");
    ImGui::BeginDisabled(slice);
    RowSliderFloat("Density scale (x)##s3d", &ui.smoke3DVolumeDensity, 0.2f, 8.0f);
    Help(K::Display, "ui.smoke3DVolumeDensity", "Opacity of the smoke in the volume view. Not used in the slice view.");
    ImGui::EndDisabled();
    SmokeColourGroup(ui);

    Group("Speed of the display");
    Check("Limit the render rate##s3d", &ui.smoke3DThrottleRendering);
    Help(K::Display, "ui.smoke3DThrottleRendering", "On (default): the image is refreshed at most at the rate below while the simulation runs; the last image is reused in between so the simulation keeps stepping at full speed.");
    ImGui::BeginDisabled(!ui.smoke3DThrottleRendering);
    RowSliderFloat("Render rate (fps)##s3d", &ui.smoke3DRenderFPS, 4.0f, 60.0f, "%.0f fps");
    Help(K::Display, "ui.smoke3DRenderFPS", "Refreshes of the image per second with the limit on.");
    ImGui::EndDisabled();
    RowSliderFloat("3D render scale (x)##s3d", &ui.volumeRenderScale, 0.50f, 1.50f);
    Help(K::Display, "ui.volumeRenderScale", "Resolution of the 3D image relative to the viewport. Shared with Water 3D.");
    ViewZoomRow(ui);

    if (DefaultsButton("Smoke 3D view")) {
        const Settings& d = Defaults();
        ui.smoke3DViewMode = d.smoke3DViewMode;
        ui.smoke3DSliceAxis = d.smoke3DSliceAxis;
        ui.smoke3DSliceIndex = d.smoke3DSliceIndex;
        ui.smoke3DDebugField = d.smoke3DDebugField;
        ui.smoke3DViewYawDeg = d.smoke3DViewYawDeg;
        ui.smoke3DViewPitchDeg = d.smoke3DViewPitchDeg;
        ui.smoke3DViewZoom = d.smoke3DViewZoom;
        ui.smoke3DVolumeDensity = d.smoke3DVolumeDensity;
        ui.smoke3DThrottleRendering = d.smoke3DThrottleRendering;
        ui.smoke3DRenderFPS = d.smoke3DRenderFPS;
        ui.volumeRenderScale = d.volumeRenderScale;
        ui.viewScale = d.viewScale;
        ResetSmokeColour(ui);
    }
}

void Smoke3DAdvancedTab(Frame& f) {
    Settings& ui = f.ui;
    Group("Pressure solve");
    static const char* const solverItems[] = { "Multigrid", "RBGS", "Jacobi" };
    ui.smoke3DPressureSolverMode = std::clamp(ui.smoke3DPressureSolverMode, 0, 2);
    RowCombo("Pressure solver##s3d", &ui.smoke3DPressureSolverMode, solverItems, 3);
    Help(K::Device, "MACSmoke3D::Params::pressureSolverMode", "Multigrid (default, fastest), red-black Gauss-Seidel or Jacobi.");
    if (ui.smoke3DPressureSolverMode == 0) {
        RowSliderInt("Multigrid V-cycles##s3d", &ui.smoke3DPressureMGVCycles, 2, 128);
        Help(K::Device, "MACSmoke3D::Params::pressureMGVCycles", "Largest number of V-cycles per step.");
        RowSliderInt("Coarse-grid sweeps##s3d", &ui.smoke3DPressureMGCoarseIters, 8, 256);
        Help(K::Device, "MACSmoke3D::Params::pressureMGCoarseIters", "Relaxation sweeps on the coarsest multigrid level.");
        RowSliderFloat("Smoother omega (1)##s3d", &ui.smoke3DPressureMGOmega, 0.1f, 1.95f);
        Help(K::Device, "MACSmoke3D::Params::pressureMGOmega", "Relaxation factor of the multigrid smoother.");
    } else {
        RowSliderInt("Iterations##s3d", &ui.smoke3DPressureIters, 20, 1200);
        Help(K::Device, "MACSmoke3D::Params::pressureIters", "Sweeps of the RBGS or Jacobi solve per step.");
        RowSliderFloat("Omega (1)##s3d", &ui.smoke3DPressureOmega, 0.1f, 1.95f);
        Help(K::Device, "MACSmoke3D::Params::pressureOmega", "Over-relaxation factor of the RBGS or Jacobi solve.");
    }

    if (DefaultsButton("Smoke 3D advanced")) {
        const Settings& d = Defaults();
        ui.smoke3DPressureSolverMode = d.smoke3DPressureSolverMode;
        ui.smoke3DPressureMGVCycles = d.smoke3DPressureMGVCycles;
        ui.smoke3DPressureMGCoarseIters = d.smoke3DPressureMGCoarseIters;
        ui.smoke3DPressureMGOmega = d.smoke3DPressureMGOmega;
        ui.smoke3DPressureIters = d.smoke3DPressureIters;
        ui.smoke3DPressureOmega = d.smoke3DPressureOmega;
    }
}

// ------------------------------------------------------------------------------------------------------------
// Smoke 2D
// ------------------------------------------------------------------------------------------------------------

void Smoke2DSceneTab(Frame& f) {
    Settings& ui = f.ui;
    MAC2D& sim = f.sim;
    Grid2DGroup(f);

    Group("Top of the domain (takes effect at once)");
    bool ot = sim.getOpenTop();
    if (Check("Open top (outflow)##s2d", &ot)) sim.setOpenTop(ot);
    Help(K::Physics, "MAC2D::setOpenTop", "Open: smoke leaves through the top. Closed: the top is a wall.");

    Group("Solids (left mouse button in the view)");
    Readout("The left button paints solid cells; with \"Erase\" on it removes them.");
    Check("Erase instead of paint", &ui.eraseSolid);
    Help(K::Tool, "ui.eraseSolid", "On: the brush removes solid cells (and the smoke in them). Turning it on turns the water brush off.");
    SolidBrushRows(ui);

    Group("Pipe");
    Check("Pipe mode (click to place points)", &g_pipeMode);
    Help(K::Tool, "g_pipeMode", "On: each click in the view adds a point of the pipe's centre line and the solids are rebuilt around it; painting solids is off meanwhile. Shared with the Coupled workspace.");
    RowSliderFloat("Pipe radius (fraction)", &sim.pipe.radius, 0.01f, 0.25f);
    Help(K::Setup, "MAC2D::pipe.radius", "Inner radius of the pipe as a fraction of the domain. Takes effect when the solids are rebuilt.");
    RowSliderFloat("Pipe wall (fraction)", &sim.pipe.wall, 0.005f, 0.10f);
    Help(K::Setup, "MAC2D::pipe.wall", "Wall thickness of the pipe as a fraction of the domain. Takes effect when the solids are rebuilt.");
    if (ActionButton("Clear pipe##s2d")) {
        sim.clearPipe();
        sim.rebuildSolidsFromPipe(false);
        sim.enforceBoundaries();
    }
    Help(K::Tool, "MAC2D::clearPipe", "Removes the pipe points and rebuilds the solids without it.");
    ImGui::SameLine();
    if (ActionButton("Rebuild solids##s2d")) {
        sim.rebuildSolidsFromPipe(false);
        sim.enforceBoundaries();
    }
    Help(K::Tool, "MAC2D::rebuildSolidsFromPipe", "Rebuilds the solid cells from the pipe with the radius and wall above.");

    if (DefaultsButton("Smoke 2D scene")) {
        const Settings& d = Defaults();
        ui.sim2DNX = d.sim2DNX;
        ui.sim2DNY = d.sim2DNY;
        ui.eraseSolid = d.eraseSolid;
        ui.circleMode = d.circleMode;
        ui.brushRadius = d.brushRadius;
        ui.rectHalfSize = d.rectHalfSize;
    }
}

void Smoke2DFluidTab(Frame& f) {
    Settings& ui = f.ui;
    Group("Fading");
    SmokeDissipationRows(ui);
    Group("Turbulence");
    RowSliderFloat("Vorticity confinement (1)", &ui.vortEps, 0.0f, 8.0f);
    Help(K::Device, "MAC2D::step(vortEps)", "Strength of the force that puts back the swirl the grid smears out. 0 = off. Shared with Coupled.");

    if (DefaultsButton("Smoke 2D fluid")) {
        const Settings& d = Defaults();
        ui.smokeDissipation = d.smokeDissipation;
        ui.tempDissipation = d.tempDissipation;
        ui.vortEps = d.vortEps;
    }
}

void Smoke2DSourcesTab(Frame& f) {
    MAC2D& sim = f.sim;
    Group("Inlet");
    bool open = sim.isValveOpen();
    if (Check("Valve open##s2d", &open)) sim.setValveOpen(open);
    Help(K::Physics, "MAC2D::setValveOpen", "Opens or closes the inlet of the 2D smoke domain.");
    ImGui::SameLine();
    ImGui::TextDisabled("%s", sim.isValveOpen() ? "OPEN" : "CLOSED");
    RowSliderFloat("Inlet speed (1/s)", &sim.inletSpeed, -3.0f, 3.0f);
    Help(K::Physics, "MAC2D::inletSpeed", "Speed of the inflow in domain widths per second; negative blows the other way.");
    RowSliderFloat("Inlet smoke (1)", &sim.inletSmoke, 0.0f, 1.0f);
    Help(K::Physics, "MAC2D::inletSmoke", "Smoke density of the inflow.");
    RowSliderFloat("Inlet temperature (1)", &sim.inletTemp, 0.0f, 1.0f);
    Help(K::Physics, "MAC2D::inletTemp", "Temperature of the inflow above ambient, in the solver's units.");
}

void Smoke2DViewTab(Frame& f) {
    Settings& ui = f.ui;
    Group("Overlays");
    Check("Divergence heatmap", &ui.showDivOverlay);
    Help(K::Display, "OverlaySettings::showDiv", "Colours each cell by the divergence left after the pressure solve.");
    ImGui::BeginDisabled(!ui.showDivOverlay);
    RowSliderFloat("Divergence scale (x)", &ui.divScale, 0.1f, 50.0f);
    Help(K::Display, "OverlaySettings::divScale", "Gain of the divergence colours.");
    RowSliderFloat("Divergence opacity (1)", &ui.divAlpha, 0.0f, 1.0f);
    Help(K::Display, "OverlaySettings::divAlpha", "Opacity of the divergence heatmap.");
    ImGui::EndDisabled();
    Check("Velocity arrows", &ui.showVelOverlay);
    Help(K::Display, "ui.showVelOverlay", "Draws an arrow of the velocity every few cells.");
    ImGui::BeginDisabled(!ui.showVelOverlay);
    RowSliderInt("Arrow spacing (cells)", &ui.velStride, 2, 16);
    Help(K::Display, "ui.velStride", "One arrow every this many cells.");
    RowSliderFloat("Arrow length (x)", &ui.velScale, 0.05f, 2.0f);
    Help(K::Display, "ui.velScale", "Length of the arrows per unit of speed.");
    ImGui::EndDisabled();
    Check("Vorticity heatmap", &ui.showVortOverlay);
    Help(K::Display, "OverlaySettings::showVort", "Colours each cell by the local rotation of the flow.");
    ImGui::BeginDisabled(!ui.showVortOverlay);
    RowSliderFloat("Vorticity scale (x)", &ui.vortScale, 0.1f, 50.0f);
    Help(K::Display, "OverlaySettings::vortScale", "Gain of the vorticity colours.");
    RowSliderFloat("Vorticity opacity (1)", &ui.vortAlpha, 0.0f, 1.0f);
    Help(K::Display, "OverlaySettings::vortAlpha", "Opacity of the vorticity heatmap.");
    ImGui::EndDisabled();

    SmokeColourGroup(ui);

    Group("Picture");
    ViewZoomRow(ui);

    if (DefaultsButton("Smoke 2D view")) {
        const Settings& d = Defaults();
        ui.showDivOverlay = d.showDivOverlay;
        ui.divScale = d.divScale;
        ui.divAlpha = d.divAlpha;
        ui.showVelOverlay = d.showVelOverlay;
        ui.velStride = d.velStride;
        ui.velScale = d.velScale;
        ui.showVortOverlay = d.showVortOverlay;
        ui.vortScale = d.vortScale;
        ui.vortAlpha = d.vortAlpha;
        ui.viewScale = d.viewScale;
        ResetSmokeColour(ui);
    }
}

void Smoke2DAdvancedTab(Frame& f) {
    Settings& ui = f.ui;
    MAC2D& sim = f.sim;
    Group("Pressure solve");
    Multigrid2DRows(ui);
    Group("Advection");
    Check("MacCormack advection", &sim.useMacCormack);
    Help(K::Device, "MAC2D::useMacCormack", "On: second-order MacCormack advection (sharper smoke). Off: first-order semi-Lagrangian. The Coupled workspace follows this switch.");
    Group("Diagnostics");
    if (ActionButton("Compare advection schemes")) {
        ui.lastAdvectL2 = sim.compareAdvectors(0.995f);
    }
    Help(K::Tool, "MAC2D::compareAdvectors(0.995)", "Advects the current smoke once with MacCormack and once with semi-Lagrangian and reports the L2 difference. Does not change the simulation.");
    KeyValue("Last difference (L2)", "%.6e", LiveNum(ui.lastAdvectL2, 0.0, 9.999999e12));
    if (ActionButton("Add a test swirl")) {
        sim.addVelocityImpulse(0.5f, 0.5f, 0.12f, 3.0f);
    }
    Help(K::Tool, "MAC2D::addVelocityImpulse(0.5, 0.5, 0.12, 3)", "Adds a rotating velocity impulse at the centre of the domain.");

    if (DefaultsButton("Smoke 2D advanced")) {
        const Settings& d = Defaults();
        ui.smoke2DPressureMGVCycles = d.smoke2DPressureMGVCycles;
        ui.smoke2DPressureMGCoarseIters = d.smoke2DPressureMGCoarseIters;
    }
}

// ------------------------------------------------------------------------------------------------------------
// Water 2D
// ------------------------------------------------------------------------------------------------------------

void Water2DSceneTab(Frame& f) {
    Settings& ui = f.ui;
    Grid2DGroup(f);

    Group("Top of the domain (takes effect at once)");
    Check("Open top (outflow)##w2d", &ui.waterOpenTop);
    Help(K::Physics, "MACWater::openTop", "Open: the top is a free surface and water that crosses it leaves. Closed: the top is a wall.");

    Group("Start scene");
    if (ActionButton("Release the text")) f.actions.dropWaterTextRequested = true;
    Help(K::Tool, "Actions::dropWaterTextRequested -> MACWater::waterHeld = false", "The workspace starts with the letters MBZUAI made of water, held in place. This lets them fall.");
    ImGui::SameLine();
    ImGui::TextColored(f.water.waterHeld ? ImVec4(0.2f, 0.8f, 0.2f, 1.0f) : ImVec4(0.8f, 0.2f, 0.2f, 1.0f),
                       f.water.waterHeld ? "(Held)" : "(Falling)");

    if (DefaultsButton("Water 2D scene")) {
        const Settings& d = Defaults();
        ui.sim2DNX = d.sim2DNX;
        ui.sim2DNY = d.sim2DNY;
        ui.waterOpenTop = d.waterOpenTop;
    }
}

void Water2DFluidTab(Frame& f) {
    Settings& ui = f.ui;
    Group("Liquid");
    WaterBodyForceRows(ui, false);
    Group("Numerical devices");
    WaterDampingRows(ui, false);

    if (DefaultsButton("Water 2D fluid")) {
        const Settings& d = Defaults();
        ui.waterGravity = d.waterGravity;
        ui.waterVelDamping = d.waterVelDamping;
        ui.waterDissipation = d.waterDissipation;
    }
}

void WaterBrush2DGroup(Settings& ui) {
    Group("Water brush (left mouse button in the view)");
    if (Check("Brush adds water", &ui.paintWater)) {
        if (ui.paintWater) ui.eraseSolid = false;
    }
    Help(K::Tool, "ui.paintWater", "On: holding the left button in the view adds water. Turning it on turns \"Erase\" off.");
    RowSliderFloat("Water amount (1)", &ui.waterAmount, 0.01f, 1.00f);
    Help(K::Tool, "addWaterSource amount", "How much water the brush adds per frame.");
}

void Water2DSourcesTab(Frame& f) {
    Settings& ui = f.ui;
    WaterBrush2DGroup(ui);
    SolidBrushRows(ui);

    if (DefaultsButton("Water 2D sources")) {
        const Settings& d = Defaults();
        ui.paintWater = d.paintWater;
        ui.waterAmount = d.waterAmount;
        ui.circleMode = d.circleMode;
        ui.brushRadius = d.brushRadius;
        ui.rectHalfSize = d.rectHalfSize;
    }
}

void Water2DViewTab(Frame& f) {
    Settings& ui = f.ui;
    Group("What is drawn");
    Check("Show particles", &ui.showWaterParticles);
    Help(K::Display, "ui.showWaterParticles", "Draws up to 8000 of the water particles as dots.");
    RowSliderFloat("Water opacity (1)##w2d", &ui.waterAlpha, 0.0f, 1.0f);
    Help(K::Display, "WaterRenderSettings::alpha", "Opacity of the rendered water. One value shared by Water 2D, Water 3D and Coupled.");
    ViewZoomRow(ui);
    KeyValue("Particles", "%d", LiveInt((int)f.water.particles.size()));
    KeyValue("Max particle speed", "%.4f", LiveNum(f.water.maxParticleSpeed(), 0.0, 999.9999));

    if (DefaultsButton("Water 2D view")) {
        const Settings& d = Defaults();
        ui.showWaterParticles = d.showWaterParticles;
        ui.waterAlpha = d.waterAlpha;
        ui.viewScale = d.viewScale;
    }
}

// ------------------------------------------------------------------------------------------------------------
// Coupled
// ------------------------------------------------------------------------------------------------------------

void CoupledSceneTab(Frame& f) {
    Settings& ui = f.ui;
    MACCoupledSim& coupled = f.coupled;
    Grid2DGroup(f);
    Readout("The top of the coupled domain is closed.");

    Group("Solids (left mouse button in the view)");
    Check("Brush paints solids", &ui.paintSolid);
    Help(K::Tool, "ui.paintSolid", "On: holding the left button in the view paints solid cells (or removes them with \"Erase\" on). Off: the left button leaves the solids alone.");
    Check("Erase instead of paint##cpl", &ui.eraseSolid);
    Help(K::Tool, "ui.eraseSolid", "On: the brush removes solid cells (and the smoke in them). Turning it on turns the water brush off.");
    SolidBrushRows(ui);

    Group("Pipe");
    Check("Pipe mode (click to place points)##cpl", &g_pipeMode);
    Help(K::Tool, "g_pipeMode", "On: each click in the view adds a point of the pipe's centre line and the solids are rebuilt around it; painting solids is off meanwhile. Shared with the Smoke 2D workspace.");
    RowSliderFloat("Pipe radius (fraction)##cpl", &coupled.pipe.radius, 0.01f, 0.25f);
    Help(K::Setup, "MACCoupledSim::pipe.radius", "Inner radius of the pipe as a fraction of the domain. Takes effect when the solids are rebuilt.");
    RowSliderFloat("Pipe wall (fraction)##cpl", &coupled.pipe.wall, 0.005f, 0.10f);
    Help(K::Setup, "MACCoupledSim::pipe.wall", "Wall thickness of the pipe as a fraction of the domain. Takes effect when the solids are rebuilt.");
    if (ActionButton("Clear pipe##cpl")) {
        coupled.clearPipe();
        coupled.rebuildSolidsFromPipe(false);
        coupled.enforceBoundaries();
    }
    Help(K::Tool, "MACCoupledSim::clearPipe", "Removes the pipe points and rebuilds the solids without it.");
    ImGui::SameLine();
    if (ActionButton("Rebuild solids##cpl")) {
        coupled.rebuildSolidsFromPipe(false);
        coupled.enforceBoundaries();
    }
    Help(K::Tool, "MACCoupledSim::rebuildSolidsFromPipe", "Rebuilds the solid cells from the pipe with the radius and wall above.");

    if (DefaultsButton("Coupled scene")) {
        const Settings& d = Defaults();
        ui.sim2DNX = d.sim2DNX;
        ui.sim2DNY = d.sim2DNY;
        ui.paintSolid = d.paintSolid;
        ui.eraseSolid = d.eraseSolid;
        ui.circleMode = d.circleMode;
        ui.brushRadius = d.brushRadius;
        ui.rectHalfSize = d.rectHalfSize;
    }
}

void CoupledFluidTab(Frame& f) {
    Settings& ui = f.ui;
    Group("Water");
    WaterBodyForceRows(ui, false);
    WaterDampingRows(ui, false);
    Group("Smoke");
    SmokeDissipationRows(ui);
    RowSliderFloat("Vorticity confinement (1)##cpl", &ui.vortEps, 0.0f, 8.0f);
    Help(K::Device, "MACCoupledSim::stepCoupled(vortEps)", "Strength of the force that puts back the swirl the grid smears out. 0 = off. Shared with Smoke 2D.");

    if (DefaultsButton("Coupled fluid")) {
        const Settings& d = Defaults();
        ui.waterGravity = d.waterGravity;
        ui.waterVelDamping = d.waterVelDamping;
        ui.waterDissipation = d.waterDissipation;
        ui.smokeDissipation = d.smokeDissipation;
        ui.tempDissipation = d.tempDissipation;
        ui.vortEps = d.vortEps;
    }
}

void CoupledSourcesTab(Frame& f) {
    Settings& ui = f.ui;
    MACCoupledSim& coupled = f.coupled;
    Group("Inlet");
    bool copen = coupled.isValveOpen();
    if (Check("Valve open##cpl", &copen)) coupled.setValveOpen(copen);
    Help(K::Physics, "MACCoupledSim::setValveOpen", "Opens or closes the inlet of the coupled domain.");
    ImGui::SameLine();
    ImGui::TextDisabled("%s", coupled.isValveOpen() ? "OPEN" : "CLOSED");
    RowSliderFloat("Inlet speed (1/s)##cpl", &coupled.inletSpeed, -3.0f, 3.0f);
    Help(K::Physics, "MACCoupledSim::inletSpeed", "Speed of the inflow in domain widths per second; negative blows the other way.");
    RowSliderFloat("Inlet smoke (1)##cpl", &coupled.inletSmoke, 0.0f, 1.0f);
    Help(K::Physics, "MACCoupledSim::inletSmoke", "Smoke density of the inflow.");
    RowSliderFloat("Inlet temperature (1)##cpl", &coupled.inletTemp, 0.0f, 1.0f);
    Help(K::Physics, "MACCoupledSim::inletTemp", "Temperature of the inflow above ambient, in the solver's units.");

    WaterBrush2DGroup(ui);
    Readout("The brush shape and radius are in the Scene tab (shared with the solids brush).");

    if (DefaultsButton("Coupled sources")) {
        const Settings& d = Defaults();
        ui.paintWater = d.paintWater;
        ui.waterAmount = d.waterAmount;
    }
}

void CoupledViewTab(Frame& f) {
    Settings& ui = f.ui;
    Group("Water");
    RowSliderFloat("Water layer opacity (1)", &ui.combinedWaterAlpha, 0.0f, 1.0f);
    Help(K::Display, "ui.combinedWaterAlpha", "Opacity of the water layer drawn over the smoke.");
    RowSliderFloat("Water opacity (1)##cpl", &ui.waterAlpha, 0.0f, 1.0f);
    Help(K::Display, "WaterRenderSettings::alpha", "Opacity of the rendered water itself. One value shared by Water 2D, Water 3D and Coupled.");
    Check("Show particles##cpl", &ui.combinedShowParticles);
    Help(K::Display, "ui.combinedShowParticles", "Draws up to 8000 of the water particles as dots.");
    SmokeColourGroup(ui);
    Group("Picture");
    ViewZoomRow(ui);

    if (DefaultsButton("Coupled view")) {
        const Settings& d = Defaults();
        ui.combinedWaterAlpha = d.combinedWaterAlpha;
        ui.waterAlpha = d.waterAlpha;
        ui.combinedShowParticles = d.combinedShowParticles;
        ui.viewScale = d.viewScale;
        ResetSmokeColour(ui);
    }
}

void CoupledAdvancedTab(Frame& f) {
    Settings& ui = f.ui;
    Group("Pressure solve");
    Multigrid2DRows(ui);
    Group("Advection");
    Check("MacCormack advection##cpl", &f.sim.useMacCormack);
    Help(K::Device, "MAC2D::useMacCormack -> MACCoupledSim::useMacCormack", "On: second-order MacCormack advection (sharper smoke). Off: first-order semi-Lagrangian. The same switch as in Smoke 2D.");

    if (DefaultsButton("Coupled advanced")) {
        const Settings& d = Defaults();
        ui.smoke2DPressureMGVCycles = d.smoke2DPressureMGVCycles;
        ui.smoke2DPressureMGCoarseIters = d.smoke2DPressureMGCoarseIters;
    }
}

// ------------------------------------------------------------------------------------------------------------

typedef void (*TabFn)(Frame&);

void DrawTabs(Frame& f, const char* workspaceName, TabFn scene, TabFn fluid, TabFn sources, TabFn view, TabFn advanced) {
    const TabFn tabs[kTabCount] = { scene, fluid, sources, view, advanced };
    if (!ImGui::BeginTabBar("##InspectorTabs")) return;
    for (int t = 0; t < kTabCount; ++t) {
        if (tabs[t] == nullptr) continue;
        if (BeginInspectorTab(t)) {
            SetControlContext("Inspector", workspaceName, InspectorTabLabel(t));
            tabs[t](f);
            EndInspectorTab();
        }
    }
    ImGui::EndTabBar();
}

} // namespace

// VIZIOR_INSPECTOR_SECTION (old names kept) and VIZIOR_UI_TAB bring a tab of the Inspector in front for the
// first 2.5 s, VIZIOR_UI_OPEN=all opens every header of the Advanced tab (headless frame grabs).
//   water3d -> Scene | water3d-twophase -> Fluid, at "Air" | water3d-emitter -> Sources, at the nozzle |
//   water3d-geyser -> Sources, at the geyser | water3d-ink, water3d-dye -> Sources, at the Ink / Dye group (2026-11-27) |
//   water3d-plate-dye -> Sources, at the plates' dye ports (plan step 62) |
//   water3d-inlet -> Sources, at the inlet's flow; water3d-rig -> Scene, at the rig's set-up (2026-11-29) |
//   water3d-rig-straightener -> Scene, at the rig's flow straightener (2026-12-03) |
//   water3d-view -> View | water3d-pressure, water3d-density ->
//   Advanced with that header open.  VIZIOR_SETTINGS=grid -> Scene (the grid lives there now).
void RequestInspectorFromEnv() {
    struct EnvRequest {
        bool any = false;
        int tab = -1;
        const char* anchor = nullptr;
        bool openAll = false;
    };
    static const EnvRequest request = [] {
        EnvRequest r;
        if (const char* v = std::getenv("VIZIOR_INSPECTOR_SECTION")) {
            r.any = true;
            r.anchor = v;
            if (std::strcmp(v, "water3d") == 0 || std::strcmp(v, "water3d-rig") == 0 || std::strcmp(v, "water3d-rig-straightener") == 0) r.tab = kTabScene;
            else if (std::strcmp(v, "water3d-twophase") == 0) r.tab = kTabFluid;
            else if (std::strcmp(v, "water3d-emitter") == 0 || std::strcmp(v, "water3d-geyser") == 0 ||
                     std::strcmp(v, "water3d-ink") == 0 || std::strcmp(v, "water3d-dye") == 0 || std::strcmp(v, "water3d-inlet") == 0 ||
                     std::strcmp(v, "water3d-plate-dye") == 0) r.tab = kTabSources;
            else if (std::strcmp(v, "water3d-view") == 0) r.tab = kTabView;
            else if (std::strncmp(v, "water3d-", 8) == 0) r.tab = kTabAdvanced;
        }
        if (const char* v = std::getenv("VIZIOR_SETTINGS")) {
            if (std::strcmp(v, "bake") != 0 && std::strcmp(v, "bakedt") != 0 && std::strcmp(v, "bakestatus") != 0 &&
                std::strcmp(v, "app") != 0) {
                r.any = true;
                r.tab = kTabScene;
                r.anchor = "water3d";
            }
        }
        if (const char* v = std::getenv("VIZIOR_UI_TAB")) {
            static const char* const names[kTabCount] = { "scene", "fluid", "sources", "view", "advanced" };
            for (int t = 0; t < kTabCount; ++t) {
                if (std::strcmp(v, names[t]) == 0) { r.any = true; r.tab = t; }
            }
        }
        if (const char* v = std::getenv("VIZIOR_UI_OPEN")) {
            if (std::strcmp(v, "all") == 0) { r.any = true; r.openAll = true; }
        }
        return r;
    }();
    if (!request.any || UiTestActive() || ImGui::GetTime() >= 2.5) return;
    g_reveal.inspectorTab = request.tab;
    g_reveal.anchor = request.anchor;
    g_reveal.openAll = request.openAll;
    g_reveal.scrollPage = -1;
    g_reveal.frames = std::max(g_reveal.frames, 2);
    if (request.tab >= 0) g_focusWindowRequest = kWinInspector;
}

void DrawInspector(Frame& f) {
    Settings& ui = f.ui;
    ui.water3DEmitterEditing = UiTestNozzleEditHeld();   // else set by the nozzle section while a geometry slider is held
    // The solids brush and the water brush exclude each other (kept from the old "Painting & solids" section;
    // every frame, also while the Inspector is a hidden tab).
    if (ui.eraseSolid) ui.paintWater = false;

    ImGui::SetNextWindowDockID(dock_id, ImGuiCond_FirstUseEver);
    if (!ImGui::Begin(kWinInspector)) {
        ImGui::End();
        return;
    }

    const int workspace = std::clamp(ui.activeWorkspace, (int)kWorkspaceSmoke2D, (int)kWorkspaceCoupled);
    const char* name = ActiveWorkspaceLabel(workspace);
    ImGui::TextUnformatted(name);
    ImGui::SameLine();
    ImGui::TextDisabled("settings");
    ImGui::PushID(workspace);
    switch (workspace) {
        case kWorkspaceWater3D:
            DrawTabs(f, name, Water3DSceneTab, Water3DFluidTab, Water3DSourcesTab, Water3DViewTab, Water3DAdvancedTab);
            break;
        case kWorkspaceSmoke3D:
            DrawTabs(f, name, Smoke3DSceneTab, Smoke3DFluidTab, Smoke3DSourcesTab, Smoke3DViewTab, Smoke3DAdvancedTab);
            break;
        case kWorkspaceWater2D:
            DrawTabs(f, name, Water2DSceneTab, Water2DFluidTab, Water2DSourcesTab, Water2DViewTab, nullptr);
            break;
        case kWorkspaceCoupled:
            DrawTabs(f, name, CoupledSceneTab, CoupledFluidTab, CoupledSourcesTab, CoupledViewTab, CoupledAdvancedTab);
            break;
        case kWorkspaceSmoke2D:
        default:
            DrawTabs(f, name, Smoke2DSceneTab, Smoke2DFluidTab, Smoke2DSourcesTab, Smoke2DViewTab, Smoke2DAdvancedTab);
            break;
    }
    ImGui::PopID();
    ImGui::End();
}

} // namespace UI
