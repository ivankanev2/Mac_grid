#pragma once
// Shared by the files in UI/ only.  The viewer's public interface is panels.h.
//
// Where things are (2026-11-12 menu reorganisation):
//   panels.cpp        theme, editor root (menu bar, dockspace, status bar), Vizior Hub, Settings, Help, DrawAll
//   ui_widgets.cpp    labelled rows, tooltips, read-outs, tabs and anchors (use these for every new control)
//   ui_inspector.cpp  Inspector: the settings of the active workspace, tabs Scene | Fluid | Sources | View | Advanced
//   ui_bake.cpp       Bake window (offline bake / export)
//   ui_telemetry.cpp  Telemetry window (read-outs only)
//   ui_viewports.cpp  the five viewport windows and their mouse / keyboard handling
//   ui_selftest.cpp   test tour and self-test (VIZIOR_UI_TOUR, VIZIOR_UI_SELFTEST), off by default

#include "panels.h"

#include "imgui.h"

#include <string>
#include <vector>

#include "../Sim/mac_smoke_sim.h"
#include "../Sim/mac_water_sim.h"
#include "../Sim/mac_water3d.h"
#include "../Sim/mac_smoke3d.h"
#include "../Renderer/smoke_renderer.h"
#include "../Sim/mac_coupled_sim.h"

namespace UI {

// Everything a panel may need in one frame.
struct Frame {
    MAC2D& sim;
    MACWater& water;
    MACWater3D& water3D;
    MACSmoke3D& smoke3D;
    MACCoupledSim& coupled;
    SmokeRenderer& renderer;
    SmokeRenderer& water3DRenderer;
    SmokeRenderer& smoke3DRenderer;
    SmokeRenderer& coupledRenderer;
    Settings& ui;
    Probe& probe;
    Actions& actions;
    int NX;
    int NY;
    int windowWidth;
    int windowHeight;
};

// ---- Windows ----
inline constexpr const char* kWinHub       = "Vizior Hub";
inline constexpr const char* kWinInspector = "Inspector";
inline constexpr const char* kWinTelemetry = "Telemetry";
inline constexpr const char* kWinSmoke2D   = "Smoke 2D Viewport";
inline constexpr const char* kWinWater2D   = "Water 2D Viewport";
inline constexpr const char* kWinSmoke3D   = "Smoke 3D Viewport";
inline constexpr const char* kWinWater3D   = "Water 3D Viewport";
inline constexpr const char* kWinCombined  = "Coupled Viewport";
inline constexpr const char* kWinSettings  = "Settings";
inline constexpr const char* kWinBake      = "Bake";
inline constexpr const char* kWinHelp      = "Keyboard and mouse";

const char* ViewportWindowName(int workspace);

// ---- Shared state (panels.cpp) ----
extern bool    g_pipeMode;            // "Pipe mode" of the Smoke 2D and Coupled views
extern ImGuiID dock_id;
extern bool    g_requestSaveLayout;
extern bool    g_requestResetLayout;
extern bool    g_showSettingsWindow;
extern bool    g_focusSettingsWindow;
extern bool    g_showBakeWindow;
extern bool    g_focusBakeWindow;
extern bool    g_showHelpWindow;
extern const char* g_focusWindowRequest;   // name of a window to bring to the front next frame

// ---- Theme (panels.cpp) ----
inline constexpr int kThemeDark = 0;
inline constexpr int kThemeLight = 1;
extern ImVec4 kVizBg0, kVizBg1, kVizBg2, kVizBg3, kVizBorder, kVizText, kVizTextDim;
extern ImVec4 kVizAccent, kVizAccent2, kVizWhite, kVizCard, kVizChrome;
extern const ImVec4 kVizWarning;
bool   IsDarkTheme();
ImVec4 WithAlpha(ImVec4 c, float a);
ImU32  VizColorU32(const ImVec4& c, float alphaMul = 1.0f);
void   DrawViziorMark(ImDrawList* dl, ImVec2 center, float size, float alphaMul = 1.0f);
void   DrawInlineTag(const char* label, const ImVec4& bg, const ImVec4* fgOverride = nullptr);
bool   DrawSegmentedToggle(const char* label, bool active);
const char* PressureSolverLabel3D(int mode);
const char* WaterPressureSolverLabel3D();

// ---- Widgets (ui_widgets.cpp) ----
// What a control is, shown in its tooltip.
enum class Kind {
    Physics,   // a physical quantity or a law of the model
    Device,    // a numerical device: not physics, tuned so the numbers behave
    Limit,     // a limit of the model or of the resolution
    Setup,     // set-up of the run (grid, sizes, particle budget)
    Tool,      // an interactive tool (brush, geyser, painting)
    Display,   // changes only what is drawn
    App        // the application itself
};

// Labelled rows: the label sits in a column on the left (shortened with "..." when it does not fit, the tooltip
// has it in full), the control fills the rest.  `label` may end in "##id" like any ImGui label.
bool RowSliderFloat(const char* label, float* v, float lo, float hi, const char* fmt = "%.3f", ImGuiSliderFlags flags = 0);
bool RowSliderInt(const char* label, int* v, int lo, int hi, const char* fmt = "%d", ImGuiSliderFlags flags = 0);
bool RowSliderFloat3(const char* label, float v[3], float lo, float hi, const char* fmt = "%.3f");
bool RowInputInt(const char* label, int* v, int step = 1, int stepFast = 100);
bool RowInputFloat(const char* label, float* v, float step = 0.0f, float stepFast = 0.0f, const char* fmt = "%.3f");
bool RowInputFloat3(const char* label, float v[3], const char* fmt = "%.3f");
bool RowInputText(const char* label, char* buf, std::size_t bufSize);
bool RowCombo(const char* label, int* v, const char* const items[], int count);
// Two-way choice drawn as two buttons (a bool setting whose two states both deserve a name): `first` is the
// left button and stands for *v == firstValue, `second` for the other state.
bool RowChoice(const char* label, bool* v, const char* first, bool firstValue, const char* second);
// Checkbox with its label on the right, shortened when it does not fit.
bool Check(const char* label, bool* v);
// A button that is registered with the test tour like the rows are.
bool ActionButton(const char* label, const ImVec2& size = ImVec2(0.0f, 0.0f));
// "Apply and restart": accent colour while `pending`.
bool ApplyButton(const char* label, bool pending);

// Tooltip of the row / checkbox / button drawn just before (hover the label or the control).
// `field` names what the control drives (a Params field, a function); `text` explains it.
void Help(Kind kind, const char* field, const char* text);

void Group(const char* title);                       // titled separator inside a tab
// Read-outs.  Rule (2026-11-12, after "numbers glitch the UI when they get to another line"): a number that
// changes while the simulation runs is drawn with KeyValue, ONE value per row, in a fixed format (fixed
// decimals, one unit).  KeyValue never wraps: a value that does not fit is cut with "..." and shown in full
// in the tooltip, so the rows below never move.  Readout wraps and is for fixed explanations only.
void Readout(const char* fmt, ...) IM_FMTARGS(1);    // wrapped text in the dim colour: NO live numbers in it
void KeyValue(const char* key, const char* fmt, ...) IM_FMTARGS(2);   // one-line read-out aligned with the rows
// The same row with its value in the warning colour while `warning` is true (a limit is acting, a value is
// outside the tested range).  Help() may follow either of them.
void KeyValueWarn(bool warning, const char* key, const char* fmt, ...) IM_FMTARGS(3);
// One cell of a status line: `text` cut to the width of `widest` (the longest text the cell can hold), the next
// cell starts at a fixed distance, so a growing number does not push its neighbours.
void FixedCell(const char* text, const char* widest, bool dim = false);
// Text that may change (a status message) in a box of a fixed number of lines; the tooltip has all of it.
void FixedLines(const char* id, const char* text, int lines, bool warning = false);
// Live numbers pass through these on their way into a read-out, so the read-out test (VIZIOR_UI_READOUT_TEST,
// ui_selftest.cpp) can replace each by its smallest and its largest plausible value and check that no panel
// changes height.  lo / hi are those plausible bounds.
extern int g_readoutStress;        // 0 live values, 1 smallest, 2 largest
extern bool g_readoutWrapForTest;  // negative control of the read-out test: KeyValue wraps like it did before
int    LiveInt(int v, int lo = 0, int hi = 12000000);
double LiveNum(double v, double lo, double hi);
// Marks the end of an area's content (its height is what the read-out test compares).
void MarkArea(const char* name);
extern bool g_measureAreas;
float AreaExtent(const char* name);   // last MarkArea value, -1 when the area was not drawn
void  ClearAreaExtents();
void WarningText(const char* text);                  // wrapped line in the warning colour
void PendingNote(bool pending, const char* text);    // the "needs Apply" line (yellow while pending)
bool DefaultsButton(const char* what);               // "Defaults" at the bottom of a tab

// A request to bring a part of the UI in front (start-up switches, menus, the test tour).
struct Reveal {
    int inspectorTab = -1;         // InspectorTab to select
    const char* anchor = nullptr;  // Anchor() to scroll to; an Advanced header of that name opens
    int telemetryTab = -1;
    int scrollPage = -1;           // test tour: scroll `scrollArea` to this page
    const char* scrollArea = nullptr;   // "inspector", "bake", "settings", "help", "telemetry"
    bool openAll = false;          // open every collapsing header
    int frames = 0;                // frames the request stays active
};
extern Reveal g_reveal;
extern float  g_lastScrollMaxY;    // of the scrolling area that honoured scrollPage last frame
extern float  g_lastScrollPageH;
enum InspectorTab { kTabScene = 0, kTabFluid, kTabSources, kTabView, kTabAdvanced, kTabCount };
const char* InspectorTabLabel(int tab);

bool BeginInspectorTab(int tab);   // tab item + its scrolling child; false: not selected
void EndInspectorTab();
void Anchor(const char* name);     // scrolls here while g_reveal.anchor == name
bool AdvancedHeader(const char* label, const char* anchorName);   // collapsing header, closed by default
void ApplyScrollPage(const char* area);   // inside a scrolling window: honours g_reveal.scrollPage for that area

// Where the controls being drawn are ("Inspector / Water 3D / Fluid"), for the test tour's control list.
void SetControlContext(const char* panel, const char* workspace, const char* tab);

// Test tour: every control drawn while it runs.
struct ControlRecord {
    std::string where;
    std::string group;
    std::string label;
    char type = '?';              // f float, i int, b bool, 3 float[3], t text, c combo, a action
    const void* target = nullptr;
    bool hasHelp = false;
    std::string helpField;
};
extern bool g_collectControls;
std::vector<ControlRecord>& ControlRecords();

// ---- Water 3D sizes (panels.cpp) ----
float Water3DPendingBoxSize(const Settings& ui);
float Water3DPendingCellSize(const Settings& ui);
// The nozzle as a Water 3D start with the settings as they are now would apply it (tank and grid as set, also
// when not applied yet; a default nozzle follows THAT tank): what a bake of the workspace as set up runs.
EmitterGuard Water3DPendingEmitterGuard(const Settings& ui);
void  Water3DTankToGrid(Settings& ui, const MACWater3D& water3D);

// ---- Panels ----
void DrawInspector(Frame& f);                 // ui_inspector.cpp
void RequestInspectorFromEnv();
void DrawBakeWindow(Frame& f);                // ui_bake.cpp
void DrawTelemetry(Frame& f);                 // ui_telemetry.cpp
void FeedTelemetryHistory(const MAC2D& sim);

// ---- Viewports (ui_viewports.cpp) ----
void drawSmokeViewAndInteract(MAC2D& sim, SmokeRenderer& renderer, Settings& ui, Probe& probe, int NX, int NY);
void drawWaterViewAndInteract(MACWater& water, SmokeRenderer& renderer, Settings& ui);
void drawSmoke3DViewAndInteract(MACSmoke3D& smoke3D, SmokeRenderer& renderer, Settings& ui);
void drawWater3DViewAndInteract(MACWater3D& water3D, SmokeRenderer& renderer, Settings& ui);
void drawCombinedView(MACCoupledSim& coupled, SmokeRenderer& coupledRenderer, ImGuiID dock_id, Settings& ui, int NX, int NY);
float uAtCellCenter(const MAC2D& sim, int i, int j);
float vAtCellCenter(const MAC2D& sim, int i, int j);

// ---- Test tour and self-test (ui_selftest.cpp) ----
void UiTestBeginFrame(Frame& f);   // before the panels are drawn
void UiTestEndFrame(Frame& f);     // after them
bool UiTestActive();
const char* UiTestMenuToOpen();    // name of a menu the tour wants open, or nullptr
bool UiTestNozzleEditHeld();       // self-test: behave as if a nozzle geometry slider were being dragged
void RequestScreenshot(const std::string& path);
void RequestQuit();

} // namespace UI
