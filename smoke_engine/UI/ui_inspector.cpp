// Inspector: the settings of the ACTIVE workspace, in the same five tabs for every workspace:
//   Scene | Fluid | Sources | View | Advanced
// A new control goes into the tab of the workspace it belongs to, drawn with the Row* / Check helpers of
// ui_widgets.cpp and followed by Help(kind, field, text).  Shared settings (gravity of the water solvers, brush
// radius, smoke dissipation ...) keep ONE variable and appear under each workspace that uses them.

#include "ui_internal.h"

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
        static const char* const sceneItems[] = { "Empty tank", "Dam break", "Pool", "Bubble in a pool (two-phase)", "Bottle over a pool (two-phase)" };
        ui.water3DScene = std::clamp(ui.water3DScene, 0, 4);
        RowCombo("Start scene", &ui.water3DScene, sceneItems, 5);
        Help(K::Setup, "ui.water3DScene (VIZIOR_WATER3D_SCENE)",
             "What is in the tank after a restart. Empty tank: fill it with the nozzle emitter or the brush. Dam break: a column in one corner. "
             "Pool: water to 40 % of the height. Bubble and Bottle are two-phase test scenes: turn on two-phase air (Fluid tab) first. "
             "Scenes are fractions of the grid, so they fit any tank.");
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
        const bool pending = (running && !sizeApplied) || (ui.water3DScene != ui.water3DSceneRunning) || (ui.water3DSolid != ui.water3DSolidRunning);
        if (pending) {
            char line[256];
            std::snprintf(line, sizeof(line), "Not applied yet. Running now: %d x %d x %d cells of %.4g mm, box %.4g x %.4g x %.4g m%s.",
                          w.nx, w.ny, w.nz, 1000.0f * w.dx, w.nx * w.dx, w.ny * w.dx, w.nz * w.dx,
                          (ui.water3DScene != ui.water3DSceneRunning) ? ", another start scene"
                          : (ui.water3DSolid != ui.water3DSolidRunning) ? ", another solid" : "");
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

void Water3DEmitterGroup(Frame& f) {
    Settings& ui = f.ui;
    const MACWater3D& w = f.water3D;
    // The main loop turns these settings into the solver's emitter 0 (src/main.cpp), through the nozzle guards
    // (GuardEmitter, panels.h) and, for the geometry, when the control is released.
    Anchor("water3d-emitter");
    Group("Nozzle emitter (tap, bottle mouth, pipe end)");
    Check("Nozzle emitter##w3dem", &ui.water3DEmitterOn);
    Help(K::Physics, "MACWater3D::EmitterSpec (emitter 0)",
         "A nozzle with an exact flow rate: every step it owes flow rate x step time, turned into particles with the remainder carried over, "
         "placed where the stream is at the end of the step. Its solid body sits behind the opening. This is the measured source: use it for runs "
         "whose flow rate is a label.");
    if (!ui.water3DEmitterOn) return;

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

void Water3DSourcesTab(Frame& f) {
    Settings& ui = f.ui;
    const MACWater3D& w = f.water3D;

    Water3DEmitterGroup(f);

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
        ui.water3DSourceVelZ = d.water3DSourceVelZ;
        ui.water3DSourceDepth = d.water3DSourceDepth;
        ui.water3DBrushAir = d.water3DBrushAir;
        ui.water3DAirBrushRate = d.water3DAirBrushRate;
        ui.water3DGeyserRate = d.water3DGeyserRate;
        ui.water3DGeyserSpeed = d.water3DGeyserSpeed;
        ui.water3DGeyserRadiusM = d.water3DGeyserRadiusM;
        ui.water3DGeyserDuration = d.water3DGeyserDuration;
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
    }

    if (AdvancedHeader("Reseeding", "water3d-reseed")) {
        RowSliderInt("Relax passes##w3d", &ui.water3DRelaxIters, 0, 8);
        Help(K::Device, "MACWater3D::Params::reseedRelaxIters", "Passes that push freshly seeded particles apart.");
        RowSliderFloat("Relax strength (1)##w3d", &ui.water3DRelaxStrength, 0.0f, 1.0f);
        Help(K::Device, "MACWater3D::Params::reseedRelaxStrength", "Push-apart of freshly seeded particles, as a fraction of their overlap.");
    }

    if (AdvancedHeader("Damping and dissipation", "water3d-damping")) {
        WaterDampingRows(ui, true);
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
//   water3d-geyser -> Sources, at the geyser | water3d-view -> View | water3d-pressure, water3d-density ->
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
            if (std::strcmp(v, "water3d") == 0) r.tab = kTabScene;
            else if (std::strcmp(v, "water3d-twophase") == 0) r.tab = kTabFluid;
            else if (std::strcmp(v, "water3d-emitter") == 0 || std::strcmp(v, "water3d-geyser") == 0) r.tab = kTabSources;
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
