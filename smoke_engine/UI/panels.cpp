// Viewer panels: theme, editor root (menu bar, dockspace, status bar), Vizior Hub, Settings, Help and DrawAll.
// The other panels live in their own files, see ui_internal.h for the map.
//
// One job per panel (2026-11-12):
//   Vizior Hub  run: workspace, play / pause, reset, backend, time step, what is running now
//   Inspector   settings of the active workspace (ui_inspector.cpp)
//   Bake        offline bake / export (ui_bake.cpp)
//   Settings    the application: window, theme, scale, layout
//   Telemetry   read-outs only (ui_telemetry.cpp)

#include "ui_internal.h"

#include "imgui_internal.h"
#include <cmath>
#include <algorithm>
#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace UI {

bool    g_pipeMode = false;
ImGuiID dock_id = 0;

bool g_requestSaveLayout   = false;
bool g_requestResetLayout  = false;
bool g_showSettingsWindow  = false;
bool g_focusSettingsWindow = false;
bool g_showBakeWindow      = false;
bool g_focusBakeWindow     = false;
bool g_showHelpWindow      = false;
const char* g_focusWindowRequest = nullptr;

static bool g_builtDefaultLayout = false;

static int g_themeMode = kThemeDark;

ImVec4 kVizBg0;
ImVec4 kVizBg1;
ImVec4 kVizBg2;
ImVec4 kVizBg3;
ImVec4 kVizBorder;
ImVec4 kVizText;
ImVec4 kVizTextDim;
ImVec4 kVizAccent;
ImVec4 kVizAccent2;
ImVec4 kVizWhite;
ImVec4 kVizCard;
ImVec4 kVizChrome;
const ImVec4 kVizWarning = ImVec4(0.95f, 0.62f, 0.18f, 1.0f);

static constexpr ImVec4 kVizLogoRed      = ImVec4(232.0f / 255.0f, 29.0f / 255.0f, 47.0f / 255.0f, 1.0f);
static constexpr ImVec4 kVizLogoLightBg  = ImVec4(250.0f / 255.0f, 250.0f / 255.0f, 249.0f / 255.0f, 1.0f);
static constexpr ImVec4 kVizLogoDarkBg   = ImVec4( 23.0f / 255.0f,  27.0f / 255.0f,  31.0f / 255.0f, 1.0f);

ImVec4 WithAlpha(ImVec4 c, float a) {
    c.w = a;
    return c;
}

bool IsDarkTheme() {
    return g_themeMode == kThemeDark;
}

static void SetPaletteDark() {
    kVizBg0     = ImVec4(0.055f, 0.066f, 0.078f, 1.0f);
    kVizBg1     = ImVec4(0.073f, 0.086f, 0.102f, 1.0f);
    kVizBg2     = ImVec4(0.094f, 0.110f, 0.129f, 1.0f);
    kVizBg3     = ImVec4(0.128f, 0.149f, 0.176f, 1.0f);
    kVizBorder  = ImVec4(0.185f, 0.222f, 0.258f, 1.0f);
    kVizText    = ImVec4(0.960f, 0.964f, 0.968f, 1.0f);
    kVizTextDim = ImVec4(0.620f, 0.665f, 0.720f, 1.0f);
    kVizAccent  = kVizLogoRed;
    kVizAccent2 = ImVec4(1.0f, 0.320f, 0.400f, 1.0f);
    kVizWhite   = ImVec4(0.985f, 0.988f, 0.992f, 1.0f);
    kVizCard    = ImVec4(0.090f, 0.106f, 0.122f, 0.98f);
    kVizChrome  = ImVec4(0.065f, 0.074f, 0.086f, 0.94f);
}

static void SetPaletteLight() {
    kVizBg0     = ImVec4(0.948f, 0.944f, 0.937f, 1.0f);
    kVizBg1     = ImVec4(0.980f, 0.980f, 0.976f, 1.0f);
    kVizBg2     = ImVec4(0.992f, 0.992f, 0.988f, 1.0f);
    kVizBg3     = ImVec4(0.905f, 0.912f, 0.922f, 1.0f);
    kVizBorder  = ImVec4(0.825f, 0.845f, 0.870f, 1.0f);
    kVizText    = ImVec4(0.090f, 0.106f, 0.122f, 1.0f);
    kVizTextDim = ImVec4(0.420f, 0.470f, 0.525f, 1.0f);
    kVizAccent  = kVizLogoRed;
    kVizAccent2 = ImVec4(1.0f, 0.280f, 0.360f, 1.0f);
    kVizWhite   = ImVec4(1.0f, 1.0f, 1.0f, 1.0f);
    kVizCard    = ImVec4(1.0f, 1.0f, 1.0f, 0.98f);
    kVizChrome  = ImVec4(0.988f, 0.988f, 0.982f, 0.96f);
}


ImU32 VizColorU32(const ImVec4& c, float alphaMul) {
    return ImGui::GetColorU32(ImVec4(c.x, c.y, c.z, c.w * alphaMul));
}

const char* PressureSolverLabel3D(int mode) {
    // The 3D water path always uses MGPCG now; the smoke path keeps its modes.
    switch (mode) {
        case 0: return "Multigrid";
        case 1: return "RBGS";
        case 2: return "Jacobi";
        default: return "Unknown";
    }
}

const char* WaterPressureSolverLabel3D() { return "MGPCG"; }

const char* ActiveWorkspaceLabel(int workspace) {
    switch (workspace) {
        case kWorkspaceSmoke2D: return "Smoke 2D";
        case kWorkspaceWater2D: return "Water 2D";
        case kWorkspaceSmoke3D: return "Smoke 3D";
        case kWorkspaceWater3D: return "Water 3D";
        case kWorkspaceCoupled: return "Coupled";
        default: return "Unknown";
    }
}

void ApplyViziorTheme(int themeMode)
{
    g_themeMode = (themeMode == kThemeLight) ? kThemeLight : kThemeDark;
    if (IsDarkTheme()) SetPaletteDark();
    else SetPaletteLight();

    ImGuiStyle& style = ImGui::GetStyle();
    style = ImGuiStyle{};
    style.WindowPadding = ImVec2(14.0f, 12.0f);
    style.FramePadding = ImVec2(12.0f, 8.0f);
    style.CellPadding = ImVec2(8.0f, 7.0f);
    style.ItemSpacing = ImVec2(10.0f, 10.0f);
    style.ItemInnerSpacing = ImVec2(7.0f, 6.0f);
    style.TouchExtraPadding = ImVec2(0.0f, 0.0f);
    style.IndentSpacing = 20.0f;
    style.ScrollbarSize = 14.0f;
    style.GrabMinSize = 12.0f;
    style.WindowRounding = 12.0f;
    style.ChildRounding = 12.0f;
    style.FrameRounding = 9.0f;
    style.PopupRounding = 10.0f;
    style.ScrollbarRounding = 10.0f;
    style.GrabRounding = 9.0f;
    style.TabRounding = 9.0f;
    style.WindowBorderSize = 1.0f;
    style.ChildBorderSize = 1.0f;
    style.PopupBorderSize = 1.0f;
    style.FrameBorderSize = 0.0f;
    style.TabBorderSize = 0.0f;
    style.DisabledAlpha = 0.70f;
    style.WindowMenuButtonPosition = ImGuiDir_None;
    style.ColorButtonPosition = ImGuiDir_Right;
    style.AntiAliasedFill = true;
    style.AntiAliasedLines = true;
    style.AntiAliasedLinesUseTex = true;
    style.CurveTessellationTol = 1.10f;
    style.CircleTessellationMaxError = 0.18f;

    ImVec4* colors = style.Colors;
    colors[ImGuiCol_Text]                 = kVizText;
    colors[ImGuiCol_TextDisabled]         = kVizTextDim;
    colors[ImGuiCol_WindowBg]             = kVizBg0;
    colors[ImGuiCol_ChildBg]              = kVizBg1;
    colors[ImGuiCol_PopupBg]              = WithAlpha(kVizBg1, 0.98f);
    colors[ImGuiCol_Border]               = WithAlpha(kVizBorder, 0.88f);
    colors[ImGuiCol_BorderShadow]         = ImVec4(0.0f, 0.0f, 0.0f, 0.0f);
    colors[ImGuiCol_FrameBg]              = IsDarkTheme() ? WithAlpha(kVizBg2, 0.92f) : WithAlpha(kVizBg3, 0.42f);
    colors[ImGuiCol_FrameBgHovered]       = WithAlpha(kVizAccent, IsDarkTheme() ? 0.16f : 0.14f);
    colors[ImGuiCol_FrameBgActive]        = WithAlpha(kVizAccent, IsDarkTheme() ? 0.24f : 0.18f);
    colors[ImGuiCol_TitleBg]              = kVizBg0;
    colors[ImGuiCol_TitleBgActive]        = kVizBg1;
    colors[ImGuiCol_TitleBgCollapsed]     = kVizBg0;
    colors[ImGuiCol_MenuBarBg]            = IsDarkTheme() ? ImVec4(0.060f, 0.070f, 0.082f, 1.0f)
                                                           : ImVec4(0.975f, 0.975f, 0.970f, 1.0f);
    colors[ImGuiCol_ScrollbarBg]          = WithAlpha(kVizBg0, 0.92f);
    colors[ImGuiCol_ScrollbarGrab]        = IsDarkTheme() ? kVizBg3 : ImVec4(0.810f, 0.830f, 0.850f, 1.0f);
    colors[ImGuiCol_ScrollbarGrabHovered] = WithAlpha(kVizAccent, 0.50f);
    colors[ImGuiCol_ScrollbarGrabActive]  = kVizAccent;
    colors[ImGuiCol_CheckMark]            = kVizAccent;
    colors[ImGuiCol_SliderGrab]           = kVizAccent;
    colors[ImGuiCol_SliderGrabActive]     = kVizAccent2;
    colors[ImGuiCol_Button]               = WithAlpha(kVizAccent, IsDarkTheme() ? 0.18f : 0.12f);
    colors[ImGuiCol_ButtonHovered]        = WithAlpha(kVizAccent, IsDarkTheme() ? 0.30f : 0.22f);
    colors[ImGuiCol_ButtonActive]         = WithAlpha(kVizAccent2, IsDarkTheme() ? 0.38f : 0.28f);
    colors[ImGuiCol_Header]               = WithAlpha(kVizAccent, IsDarkTheme() ? 0.14f : 0.12f);
    colors[ImGuiCol_HeaderHovered]        = WithAlpha(kVizAccent, IsDarkTheme() ? 0.24f : 0.18f);
    colors[ImGuiCol_HeaderActive]         = WithAlpha(kVizAccent2, IsDarkTheme() ? 0.32f : 0.22f);
    colors[ImGuiCol_Separator]            = WithAlpha(kVizBorder, 0.90f);
    colors[ImGuiCol_SeparatorHovered]     = WithAlpha(kVizAccent, 0.38f);
    colors[ImGuiCol_SeparatorActive]      = kVizAccent;
    colors[ImGuiCol_ResizeGrip]           = WithAlpha(kVizAccent, 0.14f);
    colors[ImGuiCol_ResizeGripHovered]    = WithAlpha(kVizAccent, 0.30f);
    colors[ImGuiCol_ResizeGripActive]     = WithAlpha(kVizAccent2, 0.42f);
    colors[ImGuiCol_Tab]                  = IsDarkTheme() ? kVizBg1 : WithAlpha(kVizBg3, 0.35f);
    colors[ImGuiCol_TabHovered]           = WithAlpha(kVizAccent, 0.22f);
    colors[ImGuiCol_TabSelected]          = WithAlpha(kVizAccent, IsDarkTheme() ? 0.24f : 0.18f);
    colors[ImGuiCol_TabDimmed]            = kVizBg0;
    colors[ImGuiCol_TabDimmedSelected]    = IsDarkTheme() ? kVizBg2 : kVizBg3;
    colors[ImGuiCol_DockingPreview]       = WithAlpha(kVizAccent, 0.70f);
    colors[ImGuiCol_DockingEmptyBg]       = kVizBg0;
    colors[ImGuiCol_PlotLines]            = kVizAccent;
    colors[ImGuiCol_PlotLinesHovered]     = kVizAccent2;
    colors[ImGuiCol_PlotHistogram]        = kVizAccent;
    colors[ImGuiCol_PlotHistogramHovered] = kVizAccent2;
    colors[ImGuiCol_TableHeaderBg]        = IsDarkTheme() ? kVizBg2 : kVizBg3;
    colors[ImGuiCol_TableBorderStrong]    = kVizBorder;
    colors[ImGuiCol_TableBorderLight]     = WithAlpha(kVizBorder, 0.50f);
    colors[ImGuiCol_TableRowBg]           = WithAlpha(kVizBg1, 0.18f);
    colors[ImGuiCol_TableRowBgAlt]        = WithAlpha(kVizBg2, 0.16f);
    colors[ImGuiCol_TextSelectedBg]       = WithAlpha(kVizAccent, 0.20f);
    colors[ImGuiCol_DragDropTarget]       = kVizAccent2;
    colors[ImGuiCol_NavHighlight]         = kVizAccent;
}

bool ConsumeSaveLayoutRequest() {
    bool v = g_requestSaveLayout;
    g_requestSaveLayout = false;
    return v;
}

bool ConsumeResetLayoutRequest() {
    bool v = g_requestResetLayout;
    g_requestResetLayout = false;
    return v;
}


const char* ViewportWindowName(int workspace) {
    switch (workspace) {
        case kWorkspaceSmoke2D: return kWinSmoke2D;
        case kWorkspaceWater2D: return kWinWater2D;
        case kWorkspaceSmoke3D: return kWinSmoke3D;
        case kWorkspaceWater3D: return kWinWater3D;
        case kWorkspaceCoupled: return kWinCombined;
        default: return kWinSmoke2D;
    }
}

// Water3DSceneName / Water3DSolidName and their FromName: UI/water3d_settings.cpp (no ImGui; shared with
// build/Water3DRun).

bool DrawSegmentedToggle(const char* label, bool active) {
    const ImVec4 fg = active ? (IsDarkTheme() ? kVizWhite : kVizWhite) : kVizText;
    ImGui::PushStyleColor(ImGuiCol_Button, active ? WithAlpha(kVizAccent, IsDarkTheme() ? 0.86f : 0.82f)
                                                  : (IsDarkTheme() ? kVizBg2 : WithAlpha(kVizBg3, 0.65f)));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, active ? kVizAccent2 : WithAlpha(kVizAccent, 0.18f));
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, active ? kVizAccent2 : WithAlpha(kVizAccent2, 0.24f));
    ImGui::PushStyleColor(ImGuiCol_Text, fg);
    const bool clicked = ImGui::Button(label);
    ImGui::PopStyleColor(4);
    return clicked;
}

void DrawViziorMark(ImDrawList* dl,
                           ImVec2 center,
                           float size,
                           float alphaMul)
{
    const float radius = size * 0.48f;
    const ImU32 circleFill = VizColorU32(IsDarkTheme() ? kVizLogoDarkBg : kVizLogoLightBg, alphaMul);
    const ImU32 circleBorder = VizColorU32(IsDarkTheme() ? WithAlpha(kVizLogoDarkBg, 0.98f)
                                                         : kVizLogoRed, alphaMul);
    const ImU32 accent = VizColorU32(kVizLogoRed, alphaMul);
    const ImU32 innerCut = VizColorU32(IsDarkTheme() ? kVizLogoDarkBg : kVizLogoLightBg, alphaMul);

    dl->AddCircleFilled(center, radius, circleFill, 112);
    if (IsDarkTheme()) {
        dl->AddCircle(center, radius, VizColorU32(WithAlpha(kVizWhite, 0.05f), alphaMul), 112, std::max(1.0f, size * 0.014f));
    } else {
        dl->AddCircle(center, radius, circleBorder, 112, std::max(1.5f, size * 0.028f));
    }

    auto map = [&](float x, float y) {
        return ImVec2(center.x + x * size, center.y + y * size);
    };
    auto stroke = [&](const ImVec2* pts, int count, ImU32 col, float thickness) {
        dl->PathClear();
        for (int i = 0; i < count; ++i) dl->PathLineTo(pts[i]);
        dl->PathStroke(col, 0, thickness);
    };

    const ImVec2 serifL[3] = { map(-0.30f, -0.18f), map(-0.18f, -0.18f), map(-0.13f, -0.13f) };
    const ImVec2 serifR[3] = { map( 0.30f, -0.18f), map( 0.18f, -0.18f), map( 0.13f, -0.13f) };
    const ImVec2 outerPath[3] = { map(-0.20f, -0.15f), map(0.00f, 0.26f), map(0.20f, -0.15f) };
    const ImVec2 innerCutPath[3] = { map(-0.12f, -0.11f), map(0.00f, 0.15f), map(0.12f, -0.11f) };
    const ImVec2 innerCorePath[3] = { map(-0.06f, -0.08f), map(0.00f, 0.04f), map(0.06f, -0.08f) };

    const float outerW = std::max(2.0f, size * 0.140f);
    const float cutW = std::max(1.0f, size * 0.090f);
    const float coreW = std::max(1.0f, size * 0.040f);

    stroke(serifL, 3, accent, std::max(1.0f, size * 0.080f));
    stroke(serifR, 3, accent, std::max(1.0f, size * 0.080f));
    stroke(outerPath, 3, accent, outerW);

    stroke(serifL, 3, innerCut, std::max(1.0f, size * 0.045f));
    stroke(serifR, 3, innerCut, std::max(1.0f, size * 0.045f));
    stroke(innerCutPath, 3, innerCut, cutW);

    stroke(innerCorePath, 3, accent, coreW);
}

void DrawInlineTag(const char* label,
                          const ImVec4& bg,
                          const ImVec4* fgOverride)
{
    const ImVec4 fg = fgOverride ? *fgOverride : (IsDarkTheme() ? kVizWhite : kVizText);
    const ImVec2 pos = ImGui::GetCursorScreenPos();
    const ImVec2 textSize = ImGui::CalcTextSize(label);
    const ImVec2 size(textSize.x + 18.0f, textSize.y + 8.0f);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(pos, ImVec2(pos.x + size.x, pos.y + size.y), VizColorU32(bg), 7.0f);
    dl->AddRect(pos, ImVec2(pos.x + size.x, pos.y + size.y), VizColorU32(WithAlpha(kVizBorder, 0.65f)), 7.0f);
    dl->AddText(ImVec2(pos.x + 9.0f, pos.y + 4.0f), VizColorU32(fg), label);
    ImGui::Dummy(size);
}

// Default arrangement (only when the layout file does not exist, or after "Reset layout"):
// left column = Vizior Hub (short) over Inspector / Bake / Settings (tabs); right = viewport (Help opens as a
// tab beside it) over Telemetry.
static void BuildDefaultDockLayout(const ImGuiViewport* vp, const ImVec2& size)
{
    (void)vp;
    ImGui::DockBuilderRemoveNode(dock_id);
    ImGui::DockBuilderAddNode(dock_id, ImGuiDockNodeFlags_DockSpace);
    ImGui::DockBuilderSetNodeSize(dock_id, size);

    ImGuiID dock_left = 0;
    ImGuiID dock_main = dock_id;
    ImGui::DockBuilderSplitNode(dock_main, ImGuiDir_Left, 0.27f, &dock_left, &dock_main);

    ImGuiID dock_hub = 0;
    ImGuiID dock_inspector = 0;
    ImGui::DockBuilderSplitNode(dock_left, ImGuiDir_Up, 0.33f, &dock_hub, &dock_inspector);

    ImGuiID dock_telemetry = 0;
    ImGui::DockBuilderSplitNode(dock_main, ImGuiDir_Down, 0.24f, &dock_telemetry, &dock_main);

    ImGui::DockBuilderDockWindow(kWinHub, dock_hub);
    ImGui::DockBuilderDockWindow(kWinInspector, dock_inspector);
    ImGui::DockBuilderDockWindow(kWinBake, dock_inspector);
    ImGui::DockBuilderDockWindow(kWinSettings, dock_inspector);
    ImGui::DockBuilderDockWindow(kWinTelemetry, dock_telemetry);

    ImGui::DockBuilderDockWindow(kWinSmoke2D, dock_main);
    ImGui::DockBuilderDockWindow(kWinWater2D, dock_main);
    ImGui::DockBuilderDockWindow(kWinSmoke3D, dock_main);
    ImGui::DockBuilderDockWindow(kWinWater3D, dock_main);
    ImGui::DockBuilderDockWindow(kWinCombined, dock_main);
    ImGui::DockBuilderDockWindow(kWinHelp, dock_main);

    ImGui::DockBuilderFinish(dock_id);
}

// ------------------------------------------------------------
// Water 3D sizes as the controls are set now
// ------------------------------------------------------------

// Physical size of the Water 3D box as the controls are set now ("Box size
// (m)" is the longest grid side, solid borders included).
float Water3DPendingBoxSize(const Settings& ui)
{
    return (ui.water3DBoxSize > 0.0f) ? std::clamp(ui.water3DBoxSize, kWater3DBoxSizeMin, kWater3DBoxSizeMax) : 1.0f;
}

float Water3DPendingCellSize(const Settings& ui)
{
    if (ui.water3DTankMode && ui.water3DCellSizeMM > 0.0f) return 0.001f * ui.water3DCellSizeMM;   // exact in tank mode
    return Water3DPendingBoxSize(ui) / (float)std::max({ui.water3DNX, ui.water3DNY, ui.water3DNZ, 1});
}

// "Tank in metres" (Settings::water3DTankMode): the grid counts and the box
// size follow from the inner tank size and the cell size, every frame, so the
// read-outs and the Apply path (main.cpp, applyWater3DTankToGrid) agree.
void Water3DTankToGrid(Settings& ui, const MACWater3D& water3D)
{
    if (!ui.water3DTankMode) return;
    if (!(ui.water3DCellSizeMM > 0.0f) || !(ui.water3DTankWidth > 0.0f) || !(ui.water3DTankHeight > 0.0f) ||
        !(ui.water3DTankDepth > 0.0f)) {
        // First use: start from the running grid's interior and cell size.
        const bool running = water3D.nx > 4 && water3D.ny > 4 && water3D.nz > 4;
        const float cell = running ? water3D.dx : Water3DPendingCellSize(ui);
        const MACWater3D::Vec3 in = running ? water3D.tankInterior()
                                            : MACWater3D::Vec3{(ui.water3DNX - 4) * cell, (ui.water3DNY - 4) * cell, (ui.water3DNZ - 4) * cell};
        ui.water3DCellSizeMM = 1000.0f * cell;
        ui.water3DTankWidth = std::max(cell, in.x);
        ui.water3DTankHeight = std::max(cell, in.y);
        ui.water3DTankDepth = std::max(cell, in.z);
    }
    ui.water3DCellSizeMM = std::clamp(ui.water3DCellSizeMM, 0.05f, 1000.0f);
    const float cell = 0.001f * ui.water3DCellSizeMM;
    const MACWater3D::TankGrid tg = MACWater3D::gridForTank(std::max(cell, ui.water3DTankWidth), std::max(cell, ui.water3DTankHeight),
                                                            std::max(cell, ui.water3DTankDepth), cell,
                                                            MACWater3D::Params().borderThickness, ui.water3DOpenTop);
    ui.water3DNX = tg.nx;
    ui.water3DNY = tg.ny;
    ui.water3DNZ = tg.nz;
    ui.water3DBoxSize = std::clamp(cell * (float)std::max({tg.nx, tg.ny, tg.nz}), kWater3DBoxSizeMin, kWater3DBoxSizeMax);
}

// GuardEmitter and AutoEmitterDefaults: UI/water3d_settings.cpp (no ImGui; shared with build/Water3DRun).

// What the old Inspector did every frame whatever was on screen; kept so the settings the main loop reads are
// the same whichever tab is in front.
static void NormalizeSettings(Settings& ui, const MACWater3D& water3D)
{
    ui.water3DBackendMode = std::clamp(ui.water3DBackendMode, 0, 2);
    Water3DTankToGrid(ui, water3D);
    ui.water3DBoxSize = Water3DPendingBoxSize(ui);
    ui.water3DPressureSolverMode = 0;  // MGPCG is the only 3D water solver
    ui.water3DMaxParticles = std::clamp(ui.water3DMaxParticles, 10000, 50000000);
    ui.water3DViewMode = std::clamp(ui.water3DViewMode, 0, 2);
    ui.water3DDisplayMode = std::clamp(ui.water3DDisplayMode, 0, 2);
    ui.smoke3DPressureSolverMode = std::clamp(ui.smoke3DPressureSolverMode, 0, 2);
    ui.smoke3DViewMode = std::clamp(ui.smoke3DViewMode, 0, 1);
    ui.water3DScene = std::clamp(ui.water3DScene, 0, kWater3DSceneCount - 1);
    // The bake's workspace follows the workspace in front until one is picked in the Bake window.
    if (ui.offlineBakeWorkspaceAuto && !ui.offlineBakeRunning) {
        ui.offlineBakeWorkspace = std::clamp(ui.activeWorkspace, (int)kWorkspaceSmoke2D, (int)kWorkspaceCoupled);
    }
}

EmitterGuard Water3DPendingEmitterGuard(const Settings& ui)
{
    Settings pending = ui;
    const float cell = Water3DPendingCellSize(ui);
    AutoEmitterDefaults(pending, cell, Water3DPendingBoxSize(ui));
    return GuardEmitter(pending, cell);
}

// ------------------------------------------------------------
// Status of the active workspace (status bar)
// ------------------------------------------------------------
struct RunStatus {
    char grid[64] = "";
    char cell[48] = "";
    char backend[96] = "";
    const char* setBy = "";
    double time = 0.0;         // s
    double realTime = -1.0;    // simulated seconds per wall second, < 0: unknown
    double stepMs = 0.0;       // last time step, ms
    int count = -1;            // particles or active cells, -1: none
    const char* countName = "particles";
    double liquidL = -1.0;     // litres, < 0: none
    double costMs = -1.0;      // wall time of a step, ms, < 0: unknown
    double pressureMs = 0.0;
    int iters = 0;
};

static const char* StepSetBy2D(float dt, const Settings& ui)
{
    if (dt >= 0.999f * ui.dtMax) return "largest step";
    if (dt <= 1.001f * ui.dtMin) return "smallest step";
    return "cell crossing";
}

static RunStatus BuildRunStatus(Frame& f)
{
    RunStatus s;
    const Settings& ui = f.ui;
    s.time = ui.simTime;
    s.realTime = (ui.playing && !ui.offlineBakeRunning) ? (double)ui.simRealTimeRatio : -1.0;
    switch (std::clamp(ui.activeWorkspace, (int)kWorkspaceSmoke2D, (int)kWorkspaceCoupled)) {
        case kWorkspaceWater3D: {
            const MACWater3D& w = f.water3D;
            const MACWater3D::Stats& st = w.stats();
            const MACWater3D::TimeStepLimits lim = w.timeStepLimits(ui.dtMax, ui.water3DStepCells(), st.maxSpeed);
            s.time = w.simulatedTime();
            std::snprintf(s.grid, sizeof(s.grid), "%d x %d x %d", w.nx, w.ny, w.nz);
            std::snprintf(s.cell, sizeof(s.cell), "%.4g mm", 1000.0f * w.dx);
            std::snprintf(s.backend, sizeof(s.backend), "%s", st.backendName);
            s.stepMs = 1000.0 * w.dt;
            s.setBy = MACWater3D::stepLimitName(lim.binding);
            s.count = st.particleCount;
            s.liquidL = 1000.0 * (double)w.liquidParticleCountNow() * w.particleVolume();
            s.costMs = st.lastStepMs;
            s.pressureMs = st.pressureMs;
            s.iters = st.pressureIters;
            break;
        }
        case kWorkspaceSmoke3D: {
            const MACSmoke3D& sm = f.smoke3D;
            const auto& st = sm.stats();
            std::snprintf(s.grid, sizeof(s.grid), "%d x %d x %d", sm.nx, sm.ny, sm.nz);
            std::snprintf(s.cell, sizeof(s.cell), "%.4g mm", 1000.0f * sm.dx);
            std::snprintf(s.backend, sizeof(s.backend), "%s, %s", st.backendName, PressureSolverLabel3D(ui.smoke3DPressureSolverMode));
            s.stepMs = 1000.0 * sm.dt;
            s.setBy = StepSetBy2D(sm.dt, ui);
            s.count = st.activeCells;
            s.countName = "active cells";
            s.costMs = st.lastStepMs;
            s.pressureMs = st.pressureMs;
            s.iters = st.pressureIters;
            break;
        }
        case kWorkspaceWater2D: {
            const MACWater& w = f.water;
            std::snprintf(s.grid, sizeof(s.grid), "%d x %d", w.nx, w.ny);
            std::snprintf(s.cell, sizeof(s.cell), "%.4g (domain = 1)", w.dx);
            std::snprintf(s.backend, sizeof(s.backend), "CPU, particles + grid");
            s.stepMs = 1000.0 * w.dt;
            s.setBy = StepSetBy2D(w.dt, ui);
            s.count = (int)w.particles.size();
            break;
        }
        case kWorkspaceCoupled: {
            const MACCoupledSim& c = f.coupled;
            std::snprintf(s.grid, sizeof(s.grid), "%d x %d", c.nx, c.ny);
            std::snprintf(s.cell, sizeof(s.cell), "%.4g (domain = 1)", c.dx);
            std::snprintf(s.backend, sizeof(s.backend), "CPU, smoke + water");
            s.stepMs = 1000.0 * c.dt;
            s.setBy = StepSetBy2D(c.dt, ui);
            s.count = (int)c.particles.size();
            break;
        }
        case kWorkspaceSmoke2D:
        default: {
            const MAC2D& sim = f.sim;
            const auto& st = sim.getStats();
            std::snprintf(s.grid, sizeof(s.grid), "%d x %d", sim.nx, sim.ny);
            std::snprintf(s.cell, sizeof(s.cell), "%.4g (domain = 1)", sim.dx);
            std::snprintf(s.backend, sizeof(s.backend), "CPU, multigrid");
            s.stepMs = 1000.0 * sim.dt;
            s.setBy = StepSetBy2D(sim.dt, ui);
            s.costMs = st.stepMs;
            s.pressureMs = st.pressureMs;
            s.iters = st.pressureIters;
            break;
        }
    }
    return s;
}

static const char* RunStateLabel(const Settings& ui)
{
    if (ui.offlineBakeRunning) return "BAKING";
    return ui.playing ? "SIM LIVE" : "SIM PAUSED";
}

// ------------------------------------------------------------
// Menu bar
// ------------------------------------------------------------
static bool MenuEntry(const char* label, bool selected = false, bool enabled = true)
{
    const bool pressed = ImGui::MenuItem(label, nullptr, selected, enabled);
    if (g_collectControls) {
        ControlRecord r;
        r.where = "Menu bar";
        r.label = label;
        r.type = 'a';
        r.hasHelp = true;
        bool known = false;
        for (const ControlRecord& k : ControlRecords()) known = known || (k.where == r.where && k.label == r.label);
        if (!known) ControlRecords().push_back(r);
    }
    return pressed;
}

static void DrawMenuBar(Frame& f)
{
    Settings& ui = f.ui;
    if (!ImGui::BeginMenuBar()) return;

    const ImVec2 logoPos = ImGui::GetCursorScreenPos();
    DrawViziorMark(ImGui::GetWindowDrawList(), ImVec2(logoPos.x + 11.0f, logoPos.y + 10.0f), 20.0f);
    ImGui::Dummy(ImVec2(24.0f, 20.0f));
    ImGui::SameLine(0.0f, 8.0f);
    ImGui::TextUnformatted("Vizior");
    ImGui::SameLine(0.0f, 14.0f);

    // VIZIOR_UI_MENU=workspace|view|help keeps that menu open for the first 2.5 s (headless frame grabs);
    // the test tour opens them the same way.
    static const char* const envMenu = std::getenv("VIZIOR_UI_MENU");
    const char* forced = UiTestMenuToOpen();
    if (forced == nullptr && envMenu != nullptr && ImGui::GetTime() < 2.5) forced = envMenu;
    auto menu = [&](const char* label, const char* key) {
        if (forced != nullptr && std::strcmp(forced, key) == 0) ImGui::OpenPopup(label);
        return ImGui::BeginMenu(label);
    };

    if (menu("Workspace", "workspace")) {
        static const int order[] = { kWorkspaceSmoke2D, kWorkspaceWater2D, kWorkspaceCoupled, kWorkspaceSmoke3D, kWorkspaceWater3D };
        for (int workspace : order) {
            if (MenuEntry(ActiveWorkspaceLabel(workspace), ui.activeWorkspace == workspace)) ui.activeWorkspace = workspace;
        }
        ImGui::Separator();
        if (MenuEntry(ui.playing ? "Pause simulation" : "Run simulation")) ui.playing = !ui.playing;
        if (MenuEntry("Reset workspace")) f.actions.resetRequested = true;
        ImGui::Separator();
        ImGui::TextDisabled("Only the selected workspace is stepped and drawn.");
        ImGui::TextDisabled("Switching starts the new one from a clean state.");
        ImGui::EndMenu();
    }

    if (menu("View", "view")) {
        ImGui::TextDisabled("Panels (drag a tab to dock it anywhere)");
        if (MenuEntry(kWinHub)) g_focusWindowRequest = kWinHub;
        if (MenuEntry(kWinInspector)) g_focusWindowRequest = kWinInspector;
        if (MenuEntry(kWinBake, g_showBakeWindow)) {
            g_showBakeWindow = true;
            g_focusBakeWindow = true;
        }
        if (MenuEntry(kWinSettings, g_showSettingsWindow)) { g_showSettingsWindow = true; g_focusSettingsWindow = true; }
        if (MenuEntry(kWinTelemetry)) g_focusWindowRequest = kWinTelemetry;
        if (MenuEntry(ViewportWindowName(ui.activeWorkspace))) g_focusWindowRequest = ViewportWindowName(ui.activeWorkspace);
        ImGui::Separator();
        if (MenuEntry("Viewport headers", ui.showViewportHeaders)) ui.showViewportHeaders = !ui.showViewportHeaders;
        if (MenuEntry("Viewport hints", ui.showViewportHints)) ui.showViewportHints = !ui.showViewportHints;
        ImGui::Separator();
        if (MenuEntry("Dark theme", ui.themeMode == kThemeDark)) ui.themeMode = kThemeDark;
        if (MenuEntry("Light theme", ui.themeMode == kThemeLight)) ui.themeMode = kThemeLight;
        ImGui::Separator();
        if (MenuEntry("Save layout")) g_requestSaveLayout = true;
        if (MenuEntry("Reset layout")) g_requestResetLayout = true;
        ImGui::EndMenu();
    }

    if (menu("Help", "help")) {
        if (MenuEntry("Keyboard and mouse", g_showHelpWindow)) { g_showHelpWindow = true; g_focusWindowRequest = kWinHelp; }
        ImGui::Separator();
        ImGui::TextDisabled("Vizior | Fluid Research Engine");
        ImGui::TextDisabled("Hover a label or a control for what it does,");
        ImGui::TextDisabled("its kind (physics, numerical device ...) and");
        ImGui::TextDisabled("the solver field it drives.");
        ImGui::EndMenu();
    }

    char tag[64];
    std::snprintf(tag, sizeof(tag),
        "%.0f FPS  |  Fluid Research Engine  |  %s",
        ImGui::GetIO().Framerate,
        IsDarkTheme() ? "Dark" : "Light");
    const float tagW = ImGui::CalcTextSize(tag).x;
    const float availW = ImGui::GetContentRegionAvail().x;
    if (availW > tagW + 8.0f) {
        ImGui::SameLine(ImGui::GetCursorPosX() + availW - tagW);
    } else {
        ImGui::SameLine();
    }
    ImGui::TextDisabled("%s", tag);
    ImGui::EndMenuBar();
}

// One line at the bottom of the window that is always visible: play state, workspace, backend, grid, cell
// size, simulated time, time step and what sets it, particles, liquid, cost of a step.  Every cell has the
// width of the longest text it can hold (FixedCell), so a growing number never pushes the cells after it.
static void DrawStatusBar(Frame& f)
{
    const Settings& ui = f.ui;
    const RunStatus s = BuildRunStatus(f);
    ImGui::AlignTextToFramePadding();
    const bool live = ui.playing && !ui.offlineBakeRunning;
    const ImVec2 lineStart = ImGui::GetCursorScreenPos();
    char cell[160];
    ImGui::PushStyleColor(ImGuiCol_Text, live ? kVizAccent2 : kVizTextDim);
    FixedCell(RunStateLabel(ui), "SIM PAUSED");
    ImGui::PopStyleColor();
    if (ui.activeWorkspace == kWorkspaceWater3D && ui.water3DFaultText[0] != '\0') {
        // the simulation stopped on a fault (MACWater3D::fault): said first, in the warning colour; Restart clears it
        ImGui::PushStyleColor(ImGuiCol_Text, kVizWarning);
        char stopped[400];
        std::snprintf(stopped, sizeof(stopped), "STOPPED: %s (restart to clear)", ui.water3DFaultText);
        FixedCell(stopped, stopped);
        ImGui::PopStyleColor();
    }
    FixedCell(ActiveWorkspaceLabel(ui.activeWorkspace), "Smoke 3D");
    FixedCell(s.backend, s.backend);
    std::snprintf(cell, sizeof(cell), "grid %s", s.grid);
    FixedCell(cell, cell);
    std::snprintf(cell, sizeof(cell), "cell %s", s.cell);
    FixedCell(cell, cell);
    if (ui.activeWorkspace == kWorkspaceWater3D && ui.water3DPreviewRunning) {
        // the real-time preview's coarse cells (ui.water3DPreview): said where the run's numbers are read
        ImGui::PushStyleColor(ImGuiCol_Text, kVizWarning);
        // 2026-12-04: the label names the cells that run and the set size they stand in for (the real-time mode is the
        // preview, the user's decision of that day; the set size keeps its accuracy rules)
        std::snprintf(cell, sizeof(cell), "PREVIEW: %s cells instead of %.4g mm%s (not for data)", s.cell, (double)ui.water3DCellSizeMM,
                      ui.water3DPreviewTwoCellSteps ? ", steps of up to 2 cells" : "");
        FixedCell(cell, cell);
        ImGui::PopStyleColor();
    }
    std::snprintf(cell, sizeof(cell), "t %.3f s", LiveNum(s.time, 0.0, 3600.0));
    FixedCell(cell, "t 3600.000 s");
    if (s.realTime >= 0.0) {
        // slow motion is said, not left to be guessed from the frame rate
        const bool slow = s.realTime < 0.9;
        std::snprintf(cell, sizeof(cell), "x%.2f real time", LiveNum(s.realTime, 0.0, 99.99));
        if (slow) ImGui::PushStyleColor(ImGuiCol_Text, kVizWarning);
        FixedCell(cell, "x99.99 real time");
        if (slow) ImGui::PopStyleColor();
    }
    std::snprintf(cell, sizeof(cell), "dt %.3f ms (%s)", LiveNum(s.stepMs, 0.01, 999.0), s.setBy);
    FixedCell(cell, "dt 999.000 ms (cell crossing)");
    if (s.count >= 0) {
        std::snprintf(cell, sizeof(cell), "%d %s", LiveInt(s.count), s.countName);
        FixedCell(cell, "12000000 active cells");
    }
    if (s.liquidL >= 0.0) {
        std::snprintf(cell, sizeof(cell), "liquid %.3f L", LiveNum(s.liquidL, 1.0e-6, 1000.0));
        FixedCell(cell, "liquid 1000.000 L");
    }
    if (s.costMs >= 0.0) {
        std::snprintf(cell, sizeof(cell), "%.3f ms/step", LiveNum(s.costMs, 0.01, 999.0));
        FixedCell(cell, "999.000 ms/step");
        std::snprintf(cell, sizeof(cell), "pressure %.3f ms, %d it.", LiveNum(s.pressureMs, 0.01, 999.0), LiveInt(s.iters, 0, 9999));
        FixedCell(cell, "pressure 999.000 ms, 9999 it.");
    }
    ImGui::NewLine();
    const ImVec2 lineEnd(lineStart.x + ImGui::GetContentRegionAvail().x, lineStart.y + ImGui::GetFrameHeight());
    if (ImGui::IsMouseHoveringRect(lineStart, lineEnd) && ImGui::IsWindowHovered()) {
        ImGui::SetTooltip("The active workspace: solver, grid, cell size, simulated time since the last restart,\n"
                          "simulated seconds per second of wall time (x1 = real time; under x1 the picture is slow\n"
                          "motion: a frame has 14 ms for steps, so a step that costs more than half of that runs\n"
                          "once per frame and advances one time step),\n"
                          "the last time step and the limit that set it, what is in the tank, wall time of a step\n"
                          "and of its pressure solve (it. = iterations).\n"
                          "Time step limits and the backend: Vizior Hub > Backend and time step.");
    }
}

// ------------------------------------------------------------
// Dockspace root
// ------------------------------------------------------------
static void BeginDockspaceRoot(Frame& f)
{
    ImGuiWindowFlags flags =
        ImGuiWindowFlags_NoDocking |
        ImGuiWindowFlags_NoTitleBar |
        ImGuiWindowFlags_NoCollapse |
        ImGuiWindowFlags_NoResize |
        ImGuiWindowFlags_NoMove |
        ImGuiWindowFlags_NoBringToFrontOnFocus |
        ImGuiWindowFlags_NoNavFocus |
        ImGuiWindowFlags_MenuBar;

    const ImGuiViewport* vp = ImGui::GetMainViewport();

    ImGui::SetNextWindowPos(vp->WorkPos);
    ImGui::SetNextWindowSize(vp->WorkSize);
    ImGui::SetNextWindowViewport(vp->ID);

    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    ImGui::Begin("##EditorRoot", nullptr, flags);
    ImGui::PopStyleVar(2);

    dock_id = ImGui::GetID("ViziorDockspace");

    if (g_requestResetLayout) {
        g_requestResetLayout = false;
        const char* ini = ImGui::GetIO().IniFilename;
        if (ini) std::remove(ini);
        ImGui::DockBuilderRemoveNode(dock_id);
        g_builtDefaultLayout = false;
    }

    DrawMenuBar(f);

    // The dockspace leaves one line at the bottom for the status bar.
    const float statusH = ImGui::GetFrameHeight();
    const ImVec2 dockSize(0.0f, -(statusH + ImGui::GetStyle().ItemSpacing.y));
    const ImVec2 dockPixels(ImGui::GetContentRegionAvail().x,
                            std::max(64.0f, ImGui::GetContentRegionAvail().y - statusH - ImGui::GetStyle().ItemSpacing.y));
    ImGui::DockSpace(dock_id, dockSize, ImGuiDockNodeFlags_None);

    if (!g_builtDefaultLayout) {
        g_builtDefaultLayout = true;
        bool iniExists = false;
        if (const char* ini = ImGui::GetIO().IniFilename) {
            if (FILE* fp = std::fopen(ini, "r")) {
                iniExists = true;
                std::fclose(fp);
            }
        }
        if (!iniExists) {
            BuildDefaultDockLayout(vp, dockPixels);
        }
    }

    DrawStatusBar(f);

    ImGui::End();
}

// ------------------------------------------------------------
// Vizior Hub: run control and what is running now
// ------------------------------------------------------------
static void DrawViziorHub(Frame& f)
{
    Settings& ui = f.ui;
    ImGui::SetNextWindowDockID(dock_id, ImGuiCond_FirstUseEver);
    if (!ImGui::Begin(kWinHub)) {
        ImGui::End();
        return;
    }
    SetControlContext("Vizior Hub", "", "");

    // Brand strip.
    {
        const ImVec2 p0 = ImGui::GetCursorScreenPos();
        const float w = std::max(160.0f, ImGui::GetContentRegionAvail().x);
        const float h = 2.6f * ImGui::GetFontSize();
        const ImVec2 p1(p0.x + w, p0.y + h);
        ImDrawList* dl = ImGui::GetWindowDrawList();
        dl->AddRectFilled(p0, p1, VizColorU32(kVizCard), 8.0f);
        dl->AddRect(p0, p1, VizColorU32(ImVec4(kVizAccent.x, kVizAccent.y, kVizAccent.z, 0.35f)), 8.0f);
        dl->AddRectFilled(p0, ImVec2(p0.x + 4.0f, p1.y), VizColorU32(kVizAccent2), 8.0f);
        DrawViziorMark(dl, ImVec2(p0.x + 0.5f * h + 6.0f, p0.y + 0.5f * h), 0.80f * h);
        dl->PushClipRect(p0, p1, true);
        dl->AddText(ImGui::GetFont(), ImGui::GetFontSize() * 1.25f, ImVec2(p0.x + h + 14.0f, p0.y + 0.14f * h), VizColorU32(kVizText), "VIZIOR");
        dl->AddText(ImGui::GetFont(), ImGui::GetFontSize() * 0.90f, ImVec2(p0.x + h + 14.0f, p0.y + 0.58f * h), VizColorU32(kVizTextDim),
                    "Fluid Research Engine");
        dl->PopClipRect();
        ImGui::Dummy(ImVec2(w, h + 2.0f));
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
            ImGui::SetTooltip("Research workspace for smoke, water and 3D pressure experiments.");
        }
    }

    DrawInlineTag(RunStateLabel(ui),
                  (ui.playing && !ui.offlineBakeRunning) ? ImVec4(kVizAccent.x, kVizAccent.y, kVizAccent.z, 0.28f)
                                                         : ImVec4(kVizBg3.x, kVizBg3.y, kVizBg3.z, 1.0f));
    ImGui::SameLine(0.0f, 6.0f);
    DrawInlineTag(ActiveWorkspaceLabel(ui.activeWorkspace),
                  ImVec4(kVizAccent.x, kVizAccent.y, kVizAccent.z, 0.20f));
    if (ui.activeWorkspace == kWorkspaceWater3D) {
        ImGui::SameLine(0.0f, 6.0f);
        DrawInlineTag(f.water3D.stats().backendName,
                      ImVec4(kVizBg2.x, kVizBg2.y, kVizBg2.z, 1.0f));
    }

    if (ActionButton(ui.playing ? "Pause###hubplay" : "Run###hubplay")) {
        ui.playing = !ui.playing;
    }
    Help(Kind::App, "ui.playing (VIZIOR_PLAY)", "Runs or pauses the simulation of the active workspace. Settings can be changed while it is paused.");
    ImGui::SameLine();
    if (ActionButton("Reset workspace")) {
        f.actions.resetRequested = true;
    }
    Help(Kind::App, "Actions::resetRequested", "Restarts the active workspace from its start scene with the grid and tank as they are set (the same as \"Apply and restart\" in the Inspector's Scene tab). The current state is lost.");
    ImGui::SameLine();
    if (ActionButton("Bake...")) {
        g_showBakeWindow = true;
        g_focusBakeWindow = true;
    }
    Help(Kind::App, "Bake window", "Opens the Bake panel: run a fixed-step job and save numbered frames, a units record and optionally a video.");

    // Workspace switch: one button per workspace on two rows, so it stays reachable in a narrow panel.
    ui.activeWorkspace = std::clamp(ui.activeWorkspace, (int)kWorkspaceSmoke2D, (int)kWorkspaceCoupled);
    ImGui::TextDisabled("Workspace");
    {
        const int rowA[] = { kWorkspaceSmoke2D, kWorkspaceWater2D, kWorkspaceCoupled };
        const int rowB[] = { kWorkspaceSmoke3D, kWorkspaceWater3D };
        auto drawRow = [&](const int* row, int count) {
            for (int n = 0; n < count; ++n) {
                const int workspace = row[n];
                const bool selected = (ui.activeWorkspace == workspace);
                if (n > 0) ImGui::SameLine(0.0f, 6.0f);
                if (selected) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(kVizAccent.x, kVizAccent.y, kVizAccent.z, 0.45f));
                if (ActionButton(ActiveWorkspaceLabel(workspace))) {
                    ui.activeWorkspace = workspace;
                }
                if (selected) ImGui::PopStyleColor();
                Help(Kind::App, "ui.activeWorkspace (VIZIOR_START_WORKSPACE)",
                     "Only the selected workspace is stepped and drawn, so hidden solvers cost nothing. Switching discards the previous simulation and starts the new workspace from a clean state.");
            }
        };
        drawRow(rowA, 3);
        drawRow(rowB, 2);
    }

    if (AdvancedHeader("Backend and time step", "hub-run")) {
        if (ui.activeWorkspace == kWorkspaceWater3D) {
            const MACWater3D& w = f.water3D;
            static const char* const waterBackendItems[] = { "Auto", "CPU", "CUDA" };
            ui.water3DBackendMode = std::clamp(ui.water3DBackendMode, 0, 2);
            RowCombo("Backend", &ui.water3DBackendMode, waterBackendItems, 3);
            Help(Kind::Setup, "MACWater3D::setBackendPreference",
                 "Auto: the graphics card (CUDA) when there is one, else the CPU. CPU: the reference implementation, slow. CUDA: the graphics card. Changing it keeps the simulation state.");
            KeyValue("Running on", "%s", w.stats().backendName);
            KeyValue("CUDA", "available: %s, active: %s", w.isCudaAvailable() ? "yes" : "no", w.isCudaEnabled() ? "yes" : "no");
            if (w.stats().cudaEnabled) KeyValue("GPU memory in use", "%.1f %%", LiveNum(100.0f * w.stats().deviceMemoryFraction, 0.0, 100.0));
        }
        RowSliderFloat("CFL (1)", &ui.cfl, 0.1f, 1.5f);
        Help(Kind::Device, "ui.cfl (time step rule)", "Cells the fastest part of the flow may cross in one step. The step is CFL x cell size / max speed, never above the largest step.");
        RowSliderFloat("Largest step (s)", &ui.dtMax, 0.001f, 0.05f);
        Help(Kind::Device, "ui.dtMax (the cap of the time step rule)", "Upper limit of the time step in seconds.");
        RowSliderFloat("Smallest step (s)", &ui.dtMin, 0.0001f, 0.01f);
        Help(Kind::Device, "ui.dtMin", "The step is raised to this value when the cell-crossing limit allows it; it never overrides that limit.");
        if (ui.activeWorkspace == kWorkspaceWater3D) {
            // The step the solver's rule gives now, and which limit sets it
            // (cap = largest step; cell crossing = CFL x cell / max speed;
            // gravity = sqrt(cell / g), about 10 ms at 1 mm cells).
            const MACWater3D::TimeStepLimits lim = f.water3D.timeStepLimits(ui.dtMax, ui.water3DStepCells(), f.water3D.stats().maxSpeed);
            char crossing[32];
            if (lim.cellCrossing < 10.0f) std::snprintf(crossing, sizeof(crossing), "%.3f ms", LiveNum(1000.0f * lim.cellCrossing, 0.01, 999.0));
            else std::snprintf(crossing, sizeof(crossing), "none (at rest)");
            char gravityText[32];
            if (std::isfinite(lim.gravity)) std::snprintf(gravityText, sizeof(gravityText), "%.3f ms", 1000.0f * lim.gravity);
            else std::snprintf(gravityText, sizeof(gravityText), "off");
            KeyValue("Limit: largest step", "%.3f ms", 1000.0f * lim.cap);
            KeyValue("Limit: cell crossing", "%s", crossing);
            KeyValue("Limit: gravity", "%s", gravityText);
            KeyValue("Step set by", "%s", MACWater3D::stepLimitName(lim.binding));
        }
    }

    MarkArea("hub");
    ImGui::End();
}

// ------------------------------------------------------------
// Settings: the application (window, appearance, layout)
// ------------------------------------------------------------
static void DrawSettingsWindow(Frame& f)
{
    Settings& ui = f.ui;
    // VIZIOR_SETTINGS=app opens this window at start-up.  The old values moved with their content:
    // grid -> Inspector, Scene tab; bake, bakedt, bakestatus -> Bake window.
    static const bool s_envOpen = [] {
        const char* v = std::getenv("VIZIOR_SETTINGS");
        return v != nullptr && std::strcmp(v, "app") == 0;
    }();
    static bool s_envOpened = false;
    if (s_envOpen && !s_envOpened) {
        s_envOpened = true;
        g_showSettingsWindow = true;
        g_focusSettingsWindow = true;
    }
    if (s_envOpen && ImGui::GetTime() < 2.5) g_focusSettingsWindow = true;   // keeps its tab in front while the layout settles

    if (!g_showSettingsWindow) return;

    ImGui::SetNextWindowDockID(dock_id, ImGuiCond_FirstUseEver);
    if (g_focusSettingsWindow) {
        ImGui::SetNextWindowFocus();
        g_focusSettingsWindow = false;
    }

    if (!ImGui::Begin(kWinSettings, &g_showSettingsWindow)) {
        ImGui::End();
        return;
    }
    SetControlContext("Settings", "", "");
    ApplyScrollPage("settings");

    Group("Window");
    KeyValue("Current size", "%d x %d px", f.windowWidth, f.windowHeight);

    struct WindowPreset {
        const char* label;
        int width;
        int height;
    };
    static const WindowPreset kWindowPresets[] = {
        {"1280 x 720 (HD)", 1280, 720},
        {"1366 x 768", 1366, 768},
        {"1480 x 920 (Default)", 1480, 920},
        {"1600 x 900", 1600, 900},
        {"1920 x 1080 (Full HD)", 1920, 1080},
        {"2560 x 1440 (QHD)", 2560, 1440},
    };
    const int presetCount = (int)(sizeof(kWindowPresets) / sizeof(kWindowPresets[0]));
    static const char* const presetItems[] = {
        kWindowPresets[0].label, kWindowPresets[1].label, kWindowPresets[2].label,
        kWindowPresets[3].label, kWindowPresets[4].label, kWindowPresets[5].label, "Custom"
    };
    int presetIdx = presetCount;
    for (int i = 0; i < presetCount; ++i) {
        if (ui.windowWidth == kWindowPresets[i].width && ui.windowHeight == kWindowPresets[i].height) {
            presetIdx = i;
            break;
        }
    }
    if (RowCombo("Window preset", &presetIdx, presetItems, presetCount + 1) && presetIdx < presetCount) {
        ui.windowWidth = kWindowPresets[presetIdx].width;
        ui.windowHeight = kWindowPresets[presetIdx].height;
    }
    Help(Kind::App, "ui.windowWidth / windowHeight", "Common window sizes. Takes effect with \"Apply window size\".");
    RowInputInt("Window width (px)", &ui.windowWidth, 16, 128);
    Help(Kind::App, "ui.windowWidth", "960 to 7680 pixels.");
    RowInputInt("Window height (px)", &ui.windowHeight, 16, 128);
    Help(Kind::App, "ui.windowHeight", "540 to 4320 pixels.");
    ui.windowWidth = std::clamp(ui.windowWidth, 960, 7680);
    ui.windowHeight = std::clamp(ui.windowHeight, 540, 4320);

    const bool windowSizeIsCurrent = (ui.windowWidth == f.windowWidth && ui.windowHeight == f.windowHeight);
    PendingNote(!windowSizeIsCurrent, "Not applied yet: the size above differs from the window.");
    ImGui::BeginDisabled(windowSizeIsCurrent);
    if (ApplyButton("Apply window size", !windowSizeIsCurrent)) {
        f.actions.applyWindowResolutionRequested = true;
    }
    ImGui::EndDisabled();
    Help(Kind::App, "Actions::applyWindowResolutionRequested", "Resizes the application window. Greyed out while the size above is the current one.");
    RowInputInt("Frame rate cap (fps)", &ui.fpsCap, 1, 10);
    ui.fpsCap = (ui.fpsCap <= 0) ? 0 : std::clamp(ui.fpsCap, 10, 1000);
    Help(Kind::App, "ui.fpsCap (VIZIOR_FPS_CAP)", "Largest number of frames the viewer draws per second, 10 to 1000; 0 = no cap. The default is 144. It only paces the drawing: the simulation follows the wall clock either way, and with vertical sync on the display's refresh rate is the lower limit anyway.");

    Group("Appearance");
    bool light = (ui.themeMode == kThemeLight);
    if (RowChoice("Theme", &light, "Dark", false, "Light")) ui.themeMode = light ? kThemeLight : kThemeDark;
    Help(Kind::App, "ui.themeMode", "Dark or light colours of the panels and the viewport background.");
    RowSliderFloat("UI scale (x)##uiscale", &ui.uiScale, 0.50f, 1.20f, "%.2f");
    Help(Kind::App, "ui.uiScale", "Scales all panels, widgets and text. Takes effect immediately.");
    Check("Viewport headers", &ui.showViewportHeaders);
    Help(Kind::App, "ui.showViewportHeaders", "The title strip at the top of each viewport.");
    Check("Viewport hints", &ui.showViewportHints);
    Help(Kind::App, "ui.showViewportHints", "The grey lines under each viewport that name its mouse and key actions. The full list: Help > Keyboard and mouse.");

    Group("Layout");
    if (ActionButton("Save layout")) g_requestSaveLayout = true;
    Help(Kind::App, "ImGui::SaveIniSettingsToDisk", "Writes the arrangement of the panels to the layout file now (it is also saved by itself a few seconds after a change).");
    ImGui::SameLine();
    if (ActionButton("Reset layout")) g_requestResetLayout = true;
    Help(Kind::App, "deletes the layout file", "Back to the default arrangement: Vizior Hub over the Inspector on the left, the viewport over Telemetry on the right.");
    if (const char* ini = ImGui::GetIO().IniFilename) KeyValue("Layout file", "%s", ini);

    MarkArea("settings");
    ImGui::End();
}

// ------------------------------------------------------------
// Help: everything that has no widget
// ------------------------------------------------------------
static void DrawHelpWindow()
{
    if (!g_showHelpWindow) return;
    ImGui::SetNextWindowDockID(dock_id, ImGuiCond_FirstUseEver);
    if (!ImGui::Begin(kWinHelp, &g_showHelpWindow)) {
        ImGui::End();
        return;
    }
    ApplyScrollPage("help");
    struct Line { const char* keys; const char* what; };
    auto table = [](const char* id, const Line* lines, int count) {
        if (!ImGui::BeginTable(id, 2, ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV)) return;
        ImGui::TableSetupColumn("keys", ImGuiTableColumnFlags_WidthStretch, 0.34f);
        ImGui::TableSetupColumn("what", ImGuiTableColumnFlags_WidthStretch, 0.66f);
        for (int i = 0; i < count; ++i) {
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::TextWrapped("%s", lines[i].keys);
            ImGui::TableSetColumnIndex(1);
            ImGui::TextWrapped("%s", lines[i].what);
        }
        ImGui::EndTable();
    };

    ImGui::TextDisabled("Keys act while the mouse is over the view.");
    ImGui::SeparatorText("Water 3D view");
    static const Line water3D[] = {
        {"Left button", "Brush: adds liquid in the brush sphere (air with \"Brush injects air\"). In the slice view it paints in the slice."},
        {"Right or middle button, Alt + left button", "Orbit the camera. Shift: faster."},
        {"Wheel, Alt + right button, Ctrl + middle button", "Zoom."},
        {"Double-click middle button, Alt + double-click left", "Reset the camera."},
        {"V", "View mode: surface, slice, volume."},
        {"P", "Show: image, particles, both."},
        {"[ and ]", "Slice index down / up (slice view)."},
        {"W, A, U", "Two-phase: water particles, air particles, air only under water."},
        {"B", "Two-phase: brush adds water / air."},
        {"G", "Two-phase: start / stop the geyser."},
        {"Hover (slice view)", "Probe: the cell under the mouse and its value in SI units, under the view."},
    };
    table("help_w3d", water3D, (int)(sizeof(water3D) / sizeof(water3D[0])));

    ImGui::SeparatorText("Smoke 3D view");
    static const Line smoke3D[] = {
        {"Left button", "Brush: adds smoke and heat (with \"Brush adds smoke and heat\" on)."},
        {"Right or middle button, Alt + left button", "Orbit the camera. Shift: faster."},
        {"Wheel, Alt + right button, Ctrl + middle button", "Zoom."},
        {"Double-click middle button, Alt + double-click left", "Reset the camera."},
    };
    table("help_s3d", smoke3D, (int)(sizeof(smoke3D) / sizeof(smoke3D[0])));

    ImGui::SeparatorText("2D views");
    static const Line views2D[] = {
        {"Smoke 2D: left button", "Paints solids, or removes them with \"Erase instead of paint\". In pipe mode each click places a pipe point."},
        {"Smoke 2D: hover", "Probe: the cell under the mouse (Telemetry > Probe)."},
        {"Water 2D: left button", "Adds water, with \"Brush adds water\" on."},
        {"Coupled: left button", "Paints or erases solids (\"Brush paints solids\"), adds water (\"Brush adds water\"), or places pipe points in pipe mode."},
    };
    table("help_2d", views2D, (int)(sizeof(views2D) / sizeof(views2D[0])));

    ImGui::SeparatorText("Panels");
    static const Line panels[] = {
        {"Hover a label or control", "Tooltip: what it does, its kind and the solver field it drives."},
        {"Ctrl + click a slider", "Type a value."},
        {"Drag a panel's tab", "Dock the panel somewhere else; View > Reset layout undoes it."},
        {"Bake: drag the camera box", "Sets the camera angle of a 3D bake. Shift: faster."},
    };
    table("help_panels", panels, (int)(sizeof(panels) / sizeof(panels[0])));
    ImGui::End();
}

// ---------- public ----------
void BuildRenderSettings(const Settings& ui,
                         SmokeRenderSettings& outSmoke,
                         OverlaySettings& outOverlay)
{
    outSmoke.useColor     = ui.useColorSmoke;
    outSmoke.alphaGamma   = ui.smokeAlphaGamma;
    outSmoke.alphaScale   = ui.smokeAlphaScale;
    outSmoke.tempStrength = ui.tempColorStrength;
    outSmoke.ageGray      = ui.ageGrayStrength;
    outSmoke.ageDarken    = ui.ageDarkenStrength;
    outSmoke.coreDark     = ui.coreDarkStrength;
    outSmoke.themeMode    = ui.themeMode;

    outOverlay.showDiv   = ui.showDivOverlay;
    outOverlay.showVort  = ui.showVortOverlay;
    outOverlay.divScale  = ui.divScale;
    outOverlay.divAlpha  = ui.divAlpha;
    outOverlay.vortScale = ui.vortScale;
    outOverlay.vortAlpha = ui.vortAlpha;
}

void BuildWaterRenderSettings(const Settings& ui,
                              WaterRenderSettings& outWater)
{
    outWater.alpha = ui.waterAlpha;
    outWater.themeMode = ui.themeMode;
}

// UI test hooks (ui_selftest.cpp fills them; main.cpp consumes them after the frame is rendered).
static std::string g_screenshotRequest;
static bool g_quitRequest = false;

void RequestScreenshot(const std::string& path) { g_screenshotRequest = path; }
void RequestQuit() { g_quitRequest = true; }

const char* ConsumeScreenshotRequest() {
    static std::string taken;
    if (g_screenshotRequest.empty()) return nullptr;
    taken = g_screenshotRequest;
    g_screenshotRequest.clear();
    return taken.c_str();
}

namespace { std::function<void()> g_simIdleHook; }
void SetSimIdleHook(std::function<void()> hook) { g_simIdleHook = std::move(hook); }
void RequestSimIdle() { if (g_simIdleHook) g_simIdleHook(); }

bool ConsumeQuitRequest() {
    const bool v = g_quitRequest;
    g_quitRequest = false;
    return v;
}

Actions DrawAll(MAC2D& sim,
                MACWater& water,
                MACWater3D& water3D,
                MACSmoke3D& smoke3D,
                MACCoupledSim& coupled,
                SmokeRenderer& renderer,
                SmokeRenderer& water3DRenderer,
                SmokeRenderer& smoke3DRenderer,
                SmokeRenderer& coupledRenderer,
                Settings& ui,
                Probe& probe,
                int NX, int NY,
                int windowWidth, int windowHeight)
{
    Actions a;
    Frame f{sim, water, water3D, smoke3D, coupled, renderer, water3DRenderer, smoke3DRenderer, coupledRenderer,
            ui, probe, a, NX, NY, windowWidth, windowHeight};

    UiTestBeginFrame(f);
    RequestInspectorFromEnv();
    if (g_focusWindowRequest != nullptr) {
        ImGui::SetWindowFocus(g_focusWindowRequest);
        g_focusWindowRequest = nullptr;
    }

    ui.activeWorkspace = std::clamp(ui.activeWorkspace, (int)kWorkspaceSmoke2D, (int)kWorkspaceCoupled);
    NormalizeSettings(ui, water3D);

    // Dockspace root must be drawn BEFORE your windows
    BeginDockspaceRoot(f);

    ui.activeWorkspace = std::clamp(ui.activeWorkspace, (int)kWorkspaceSmoke2D, (int)kWorkspaceCoupled);
    ui.showWaterView = (ui.activeWorkspace == kWorkspaceWater2D);
    ui.showSmoke3DView = (ui.activeWorkspace == kWorkspaceSmoke3D);
    ui.showWater3DView = (ui.activeWorkspace == kWorkspaceWater3D);
    ui.showCombinedView = (ui.activeWorkspace == kWorkspaceCoupled);
    ui.useSmoke3D = (ui.activeWorkspace == kWorkspaceSmoke3D);
    ui.useWater3D = (ui.activeWorkspace == kWorkspaceWater3D);

    // --- feed stat history once per frame ---
    FeedTelemetryHistory(sim);

    DrawViziorHub(f);
    DrawInspector(f);
    DrawBakeWindow(f);
    DrawSettingsWindow(f);
    DrawHelpWindow();

    ui.activeWorkspace = std::clamp(ui.activeWorkspace, (int)kWorkspaceSmoke2D, (int)kWorkspaceCoupled);
    ui.showWaterView = (ui.activeWorkspace == kWorkspaceWater2D);
    ui.showSmoke3DView = (ui.activeWorkspace == kWorkspaceSmoke3D);
    ui.showWater3DView = (ui.activeWorkspace == kWorkspaceWater3D);
    ui.showCombinedView = (ui.activeWorkspace == kWorkspaceCoupled);
    ui.useSmoke3D = (ui.activeWorkspace == kWorkspaceSmoke3D);
    ui.useWater3D = (ui.activeWorkspace == kWorkspaceWater3D);

    DrawTelemetry(f);
    switch (std::clamp(ui.activeWorkspace, (int)kWorkspaceSmoke2D, (int)kWorkspaceCoupled)) {
        case kWorkspaceSmoke2D:
            drawSmokeViewAndInteract(sim, renderer, ui, probe, NX, NY);
            break;
        case kWorkspaceWater2D:
            drawWaterViewAndInteract(water, renderer, ui);
            break;
        case kWorkspaceSmoke3D:
            drawSmoke3DViewAndInteract(smoke3D, smoke3DRenderer, ui);
            break;
        case kWorkspaceWater3D:
            drawWater3DViewAndInteract(water3D, water3DRenderer, ui);
            break;
        case kWorkspaceCoupled:
            drawCombinedView(coupled, coupledRenderer, dock_id, ui, NX, NY);
            break;
        default:
            drawSmokeViewAndInteract(sim, renderer, ui, probe, NX, NY);
            break;
    }

    UiTestEndFrame(f);
    if (g_reveal.frames > 0) --g_reveal.frames;
    return a;
}

} // namespace UI
