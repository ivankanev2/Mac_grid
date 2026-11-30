// Water 3D settings helpers that need no ImGui (moved out of panels.cpp on 2026-11-22, plan step 7): the names of
// the start scenes and solids, the nozzle guards and the default nozzle.  Compiled into the viewer (SmokeEngine)
// and into the command-line run (build/Water3DRun, via src/water3d_setup.cpp), so both read the settings alike.
// Declarations: UI/panels.h.

#include "UI/panels.h"
#include "Sim/mac_water3d.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace UI {

// Start scenes of the Water 3D tank (Settings::water3DScene) and their VIZIOR_WATER3D_SCENE names.
const char* Water3DSceneName(int scene) {
    switch (scene) {
        case 1: return "dambreak";
        case 2: return "pool";
        case 3: return "bubble";
        case 4: return "bottle";
        case 5: return "channel";
        case 6: return "rig";
        default: return "";
    }
}

int Water3DSceneFromName(const char* name) {
    if (name == nullptr) return 0;
    for (int scene = 1; scene < kWater3DSceneCount; ++scene) {
        if (std::strcmp(name, Water3DSceneName(scene)) == 0) return scene;
    }
    return 0;
}

void ApplyChannelTank(Settings& ui) {
    float w = 0.0f, h = 0.0f, d = 0.0f;
    std::sscanf(kChannelTankText, "%f,%f,%f", &w, &h, &d);
    ui.water3DTankMode = true;
    ui.water3DTankWidth = w;
    ui.water3DTankHeight = h;
    ui.water3DTankDepth = d;
    ui.water3DCellSizeMM = (float)std::atof(kChannelCellMMText);
    ui.water3DOpenTop = false;
    ui.water3DSolid = 0;
}

void ApplyRigTank(Settings& ui) {
    float w = 0.0f, h = 0.0f, d = 0.0f;
    std::sscanf(kRigTankText, "%f,%f,%f", &w, &h, &d);
    ui.water3DTankMode = true;
    ui.water3DTankWidth = w;
    ui.water3DTankHeight = h;
    ui.water3DTankDepth = d;
    ui.water3DCellSizeMM = (float)std::atof(kRigCellMMText);
    ui.water3DOpenTop = false;   // the lid sits at the side walls' height: no water reaches it while the level stays under the rim
    ui.water3DSolid = 0;
}

void SetWater3DRigCamera(Settings& ui, int view) {
    if (view == 0) { ui.water3DViewYawDeg = 0.0f; ui.water3DViewPitchDeg = -89.0f; ui.water3DViewZoom = 1.8f; }         // from above
    else if (view == 1) { ui.water3DViewYawDeg = 0.0f; ui.water3DViewPitchDeg = 0.0f; ui.water3DViewZoom = 1.8f; }     // from the side (front wall)
    else { ui.water3DViewYawDeg = 35.0f; ui.water3DViewPitchDeg = 20.0f; ui.water3DViewZoom = 1.15f; }                 // the viewer's 3/4 view
}

// Solids of the Water 3D tank (Settings::water3DSolid) and their VIZIOR_WATER3D_SOLID / solidPreset names.
const char* Water3DSolidName(int solid) {
    switch (solid) {
        case 1: return "glass";
        case 2: return "pipe";
        case 3: return "sphere";
        case 4: return "box";
        default: return "";
    }
}

int Water3DSolidFromName(const char* name) {
    if (name == nullptr) return 0;
    for (int solid = 1; solid <= 4; ++solid) {
        if (std::strcmp(name, Water3DSolidName(solid)) == 0) return solid;
    }
    return 0;
}

// Nozzle guards: see panels.h (kEmitterMinCellsAcross, kEmitterMaxMeanSpeed).
EmitterGuard GuardEmitter(const Settings& ui, float cellSize)
{
    EmitterGuard g;
    const int shape = std::clamp(ui.water3DEmitterShape, 0, 2);
    const float minMM = 1000.0f * kEmitterMinCellsAcross * std::max(0.0f, cellSize);
    g.diameterMM = ui.water3DEmitterDiameterMM;
    g.widthMM = ui.water3DEmitterWidthMM;
    g.heightMM = ui.water3DEmitterHeightMM;
    const float wantedNarrow = (shape == 0) ? g.diameterMM : std::min(g.widthMM, g.heightMM);
    if (shape == 0) {
        if (g.diameterMM < minMM) { g.diameterMM = minMM; g.sizeLimited = true; }
    } else {
        if (g.widthMM < minMM) { g.widthMM = minMM; g.sizeLimited = true; }
        if (g.heightMM < minMM) { g.heightMM = minMM; g.sizeLimited = true; }
    }
    const float narrow = (shape == 0) ? g.diameterMM : std::min(g.widthMM, g.heightMM);
    g.cellsAcross = (cellSize > 0.0f) ? 0.001f * narrow / cellSize : 0.0f;
    g.wantedCellsAcross = (cellSize > 0.0f) ? 0.001f * wantedNarrow / cellSize : 0.0f;

    // Areas with the solver's own formula.
    MACWater3D::EmitterSpec applied;
    applied.shape = (MACWater3D::EmitterShape)shape;
    applied.diameter = 0.001f * std::max(0.01f, g.diameterMM);
    applied.width = 0.001f * std::max(0.01f, g.widthMM);
    applied.height = 0.001f * std::max(0.01f, g.heightMM);
    MACWater3D::EmitterSpec wanted = applied;
    wanted.diameter = 0.001f * std::max(0.01f, ui.water3DEmitterDiameterMM);
    wanted.width = 0.001f * std::max(0.01f, ui.water3DEmitterWidthMM);
    wanted.height = 0.001f * std::max(0.01f, ui.water3DEmitterHeightMM);
    g.areaM2 = (float)MACWater3D::emitterArea(applied);
    const float wantedArea = (float)MACWater3D::emitterArea(wanted);

    g.flowLps = ui.water3DEmitterFlowLps;
    g.speed = ui.water3DEmitterSpeed;
    if (ui.water3DEmitterUseFlowRate) {
        const float flow = std::max(0.0f, ui.water3DEmitterFlowLps);
        g.wantedMeanSpeed = (wantedArea > 0.0f) ? 0.001f * flow / wantedArea : 0.0f;
        const float limitLps = 1000.0f * kEmitterMaxMeanSpeed * g.areaM2;
        if (g.flowLps > limitLps) { g.flowLps = limitLps; g.flowLimited = true; }
        g.meanSpeed = (g.areaM2 > 0.0f) ? 0.001f * std::max(0.0f, g.flowLps) / g.areaM2 : 0.0f;
    } else {
        g.wantedMeanSpeed = std::max(0.0f, ui.water3DEmitterSpeed);
        if (g.speed > kEmitterMaxMeanSpeed) { g.speed = kEmitterMaxMeanSpeed; g.flowLimited = true; }
        g.meanSpeed = std::max(0.0f, g.speed);
    }
    return g;
}

// Default nozzle for the active tank: see panels.h (kEmitterAutoCellsAcross, kEmitterAutoSpeed).
void AutoEmitterDefaults(Settings& ui, float cellSize, float boxSize)
{
    if (!ui.water3DEmitterAuto || !(cellSize > 0.0f) || !(boxSize > 0.0f)) return;
    // Tidy: the nearest half step of the leading decade (78.1 -> 80, 10 -> 10, 5 -> 5.0, 3.9 -> 4.0).
    auto tidy = [](float x) {
        if (!(x > 0.0f)) return x;
        const float q = 0.5f * std::pow(10.0f, std::floor(std::log10(x)));
        return std::max(q, std::round(x / q) * q);
    };
    // Two significant digits.
    auto twoDigits = [](float x) {
        if (!(x > 0.0f)) return x;
        const float q = std::pow(10.0f, std::floor(std::log10(x)) - 1.0f);
        return std::round(x / q) * q;
    };
    const float d = tidy(1000.0f * kEmitterAutoCellsAcross * cellSize);
    ui.water3DEmitterDiameterMM = d;
    ui.water3DEmitterWidthMM = 2.0f * d;
    ui.water3DEmitterHeightMM = d;
    const float speed = kEmitterAutoSpeed * std::sqrt(boxSize);
    MACWater3D::EmitterSpec e;
    e.shape = (MACWater3D::EmitterShape)std::clamp(ui.water3DEmitterShape, 0, 2);
    e.diameter = 0.001f * d;
    e.width = 0.001f * ui.water3DEmitterWidthMM;
    e.height = 0.001f * ui.water3DEmitterHeightMM;
    ui.water3DEmitterFlowLps = twoDigits(1000.0f * speed * (float)MACWater3D::emitterArea(e));
    ui.water3DEmitterSpeed = twoDigits(speed);
}

}  // namespace UI
