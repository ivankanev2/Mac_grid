// Widgets of the panels: labelled rows, tooltips, read-outs, tabs and anchors.
//
// Rules for a new control (see also ui_internal.h):
//   - draw it with a Row* function (label on the left, unit in brackets, sentence case) or Check();
//   - follow it with Help(kind, "what it drives", "plain explanation") so the tooltip says whether it is
//     physics, a numerical device, a model limit, set-up, a tool or display only;
//   - put read-outs next to it with KeyValue() / Readout(), never TextDisabled (that is cut at the panel edge).

#include "ui_internal.h"

#include <algorithm>
#include <cfloat>
#include <cstdarg>
#include <cstdio>
#include <cstring>

namespace UI {

Reveal g_reveal;
float  g_lastScrollMaxY = 0.0f;
float  g_lastScrollPageH = 0.0f;
bool   g_collectControls = false;

std::vector<ControlRecord>& ControlRecords() {
    static std::vector<ControlRecord> records;
    return records;
}

namespace {

struct RowState {
    std::string fullLabel;
    bool hovered = false;
    int record = -1;
};
RowState g_row;
std::string g_ctxWhere;
std::string g_ctxGroup;

const ImGuiHoveredFlags kTipHover = ImGuiHoveredFlags_ForTooltip | ImGuiHoveredFlags_AllowWhenDisabled;

const char* LabelEnd(const char* label) {
    const char* p = std::strstr(label, "##");
    return p ? p : label + std::strlen(label);
}

// Shortens `text` with "..." until it fits `room` pixels.  Labels are ASCII.
bool FitText(std::string& text, float room) {
    if (ImGui::CalcTextSize(text.c_str()).x <= room) return false;
    while (text.size() > 1 && ImGui::CalcTextSize((text + "...").c_str()).x > room) text.pop_back();
    text += "...";
    return true;
}

float LabelColumnWidth() {
    const float avail = ImGui::GetContentRegionAvail().x;
    const float em = ImGui::GetFontSize();
    return std::clamp(0.45f * avail, std::min(6.0f * em, 0.5f * avail), 15.0f * em);
}

int RegisterControl(const std::string& label, char type, const void* target) {
    if (!g_collectControls) return -1;
    std::vector<ControlRecord>& records = ControlRecords();
    for (std::size_t i = 0; i < records.size(); ++i) {
        if (records[i].label == label && records[i].group == g_ctxGroup && records[i].where == g_ctxWhere) return (int)i;
    }
    ControlRecord r;
    r.where = g_ctxWhere;
    r.group = g_ctxGroup;
    r.label = label;
    r.type = type;
    r.target = target;
    records.push_back(r);
    return (int)records.size() - 1;
}

// Draws the label column and leaves the cursor where the control goes; returns the control's hidden id.
std::string BeginRow(const char* label, char type, const void* target) {
    const std::string full(label, LabelEnd(label));
    const float startX = ImGui::GetCursorPosX();
    const float labelW = LabelColumnWidth();
    std::string shown = full;
    const bool shortened = FitText(shown, labelW - ImGui::GetStyle().ItemInnerSpacing.x);
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(shown.c_str());
    g_row.fullLabel = full;
    g_row.hovered = ImGui::IsItemHovered(kTipHover);
    g_row.record = RegisterControl(full, type, target);
    if (shortened && g_row.hovered) ImGui::SetTooltip("%s", full.c_str());
    ImGui::SameLine(startX + labelW, 0.0f);
    ImGui::SetNextItemWidth(-FLT_MIN);
    return std::string("##") + label;
}

void EndRow() {
    g_row.hovered = g_row.hovered || ImGui::IsItemHovered(kTipHover);
}

const char* KindName(Kind kind) {
    switch (kind) {
        case Kind::Physics: return "Physics";
        case Kind::Device:  return "Numerical device";
        case Kind::Limit:   return "Model limit";
        case Kind::Setup:   return "Set-up";
        case Kind::Tool:    return "Interactive tool";
        case Kind::Display: return "Display only";
        case Kind::App:     return "Application";
    }
    return "";
}

bool RevealActive() { return g_reveal.frames > 0; }

} // namespace

void SetControlContext(const char* panel, const char* workspace, const char* tab) {
    g_ctxWhere = panel ? panel : "";
    if (workspace && workspace[0]) { g_ctxWhere += " / "; g_ctxWhere += workspace; }
    if (tab && tab[0]) { g_ctxWhere += " / "; g_ctxWhere += tab; }
    g_ctxGroup.clear();
}

bool RowSliderFloat(const char* label, float* v, float lo, float hi, const char* fmt, ImGuiSliderFlags flags) {
    const std::string id = BeginRow(label, 'f', v);
    const bool changed = ImGui::SliderFloat(id.c_str(), v, lo, hi, fmt, flags);
    EndRow();
    return changed;
}

bool RowSliderInt(const char* label, int* v, int lo, int hi, const char* fmt, ImGuiSliderFlags flags) {
    const std::string id = BeginRow(label, 'i', v);
    const bool changed = ImGui::SliderInt(id.c_str(), v, lo, hi, fmt, flags);
    EndRow();
    return changed;
}

bool RowSliderFloat3(const char* label, float v[3], float lo, float hi, const char* fmt) {
    const std::string id = BeginRow(label, '3', v);
    const bool changed = ImGui::SliderFloat3(id.c_str(), v, lo, hi, fmt);
    EndRow();
    return changed;
}

bool RowInputInt(const char* label, int* v, int step, int stepFast) {
    const std::string id = BeginRow(label, 'i', v);
    const bool changed = ImGui::InputInt(id.c_str(), v, step, stepFast);
    EndRow();
    return changed;
}

bool RowInputFloat(const char* label, float* v, float step, float stepFast, const char* fmt) {
    const std::string id = BeginRow(label, 'f', v);
    const bool changed = ImGui::InputFloat(id.c_str(), v, step, stepFast, fmt);
    EndRow();
    return changed;
}

bool RowInputFloat3(const char* label, float v[3], const char* fmt) {
    const std::string id = BeginRow(label, '3', v);
    const bool changed = ImGui::InputFloat3(id.c_str(), v, fmt);
    EndRow();
    return changed;
}

bool RowInputText(const char* label, char* buf, std::size_t bufSize) {
    const std::string id = BeginRow(label, 't', buf);
    const bool changed = ImGui::InputText(id.c_str(), buf, bufSize);
    EndRow();
    return changed;
}

bool RowCombo(const char* label, int* v, const char* const items[], int count) {
    const std::string id = BeginRow(label, 'c', v);
    const bool changed = ImGui::Combo(id.c_str(), v, items, count);
    EndRow();
    return changed;
}

bool RowChoice(const char* label, bool* v, const char* first, bool firstValue, const char* second) {
    const std::string id = BeginRow(label, 'b', v);
    // The two buttons share the row in proportion to their texts, with a narrow padding, so both names fit
    // in a 400 px panel.
    const ImGuiStyle& style = ImGui::GetStyle();
    const float spacing = style.ItemInnerSpacing.x;
    const float padX = std::max(3.0f, 0.4f * style.FramePadding.x);
    const float avail = std::max(40.0f, ImGui::GetContentRegionAvail().x - spacing);
    const float need0 = ImGui::CalcTextSize(first).x + 2.0f * padX;
    const float need1 = ImGui::CalcTextSize(second).x + 2.0f * padX;
    const float w0 = std::clamp(avail * need0 / std::max(1.0f, need0 + need1), 0.25f * avail, 0.75f * avail);
    const float widths[2] = { w0, avail - w0 };
    bool changed = false;
    bool hovered = false;
    ImGui::PushID(id.c_str());
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(padX, style.FramePadding.y));
    for (int side = 0; side < 2; ++side) {
        const bool value = (side == 0) ? firstValue : !firstValue;
        const bool active = (*v == value);
        std::string text = (side == 0) ? first : second;
        FitText(text, widths[side] - 2.0f * padX);
        ImGui::PushStyleColor(ImGuiCol_Button, active ? WithAlpha(kVizAccent, IsDarkTheme() ? 0.86f : 0.82f)
                                                      : (IsDarkTheme() ? kVizBg2 : WithAlpha(kVizBg3, 0.65f)));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, active ? kVizAccent2 : WithAlpha(kVizAccent, 0.18f));
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, active ? kVizAccent2 : WithAlpha(kVizAccent2, 0.24f));
        ImGui::PushStyleColor(ImGuiCol_Text, active ? kVizWhite : kVizText);
        ImGui::PushID(side);
        if (ImGui::Button(text.c_str(), ImVec2(widths[side], 0.0f)) && !active) {
            *v = value;
            changed = true;
        }
        ImGui::PopID();
        ImGui::PopStyleColor(4);
        hovered = hovered || ImGui::IsItemHovered(kTipHover);
        if (side == 0) ImGui::SameLine(0.0f, spacing);
    }
    ImGui::PopStyleVar();
    ImGui::PopID();
    g_row.hovered = g_row.hovered || hovered;
    return changed;
}

bool Check(const char* label, bool* v) {
    const std::string full(label, LabelEnd(label));
    std::string shown = full;
    const float room = ImGui::GetContentRegionAvail().x - ImGui::GetFrameHeight() - ImGui::GetStyle().ItemInnerSpacing.x;
    const bool shortened = FitText(shown, std::max(20.0f, room));
    const std::string id = shown + "##" + label;
    const bool changed = ImGui::Checkbox(id.c_str(), v);
    g_row.fullLabel = full;
    g_row.hovered = ImGui::IsItemHovered(kTipHover);
    g_row.record = RegisterControl(full, 'b', v);
    if (shortened && g_row.hovered) ImGui::SetTooltip("%s", full.c_str());
    return changed;
}

bool ActionButton(const char* label, const ImVec2& size) {
    const bool pressed = ImGui::Button(label, size);
    g_row.fullLabel.assign(label, LabelEnd(label));
    g_row.hovered = ImGui::IsItemHovered(kTipHover);
    g_row.record = RegisterControl(g_row.fullLabel, 'a', nullptr);
    return pressed;
}

bool ApplyButton(const char* label, bool pending) {
    if (pending) {
        ImGui::PushStyleColor(ImGuiCol_Button, WithAlpha(kVizAccent, 0.80f));
        ImGui::PushStyleColor(ImGuiCol_Text, kVizWhite);
    }
    const bool pressed = ActionButton(label);
    if (pending) ImGui::PopStyleColor(2);
    return pressed;
}

void Help(Kind kind, const char* field, const char* text) {
    if (g_row.record >= 0 && g_row.record < (int)ControlRecords().size()) {
        ControlRecord& r = ControlRecords()[(std::size_t)g_row.record];
        r.hasHelp = true;
        r.helpField = std::string(KindName(kind)) + (field && field[0] ? std::string(": ") + field : std::string());
    }
    if (!g_row.hovered) return;
    if (ImGui::BeginTooltip()) {
        ImGui::PushTextWrapPos(ImGui::GetFontSize() * 28.0f);
        ImGui::TextUnformatted(g_row.fullLabel.c_str());
        ImGui::Separator();
        if (text && text[0]) ImGui::TextUnformatted(text);
        if (field && field[0]) ImGui::TextDisabled("%s  |  %s", KindName(kind), field);
        else ImGui::TextDisabled("%s", KindName(kind));
        ImGui::PopTextWrapPos();
        ImGui::EndTooltip();
    }
}

void Group(const char* title) {
    ImGui::SeparatorText(title);
    g_ctxGroup = title;
}

void Readout(const char* fmt, ...) {
    va_list args;
    va_start(args, fmt);
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextDisabledV(fmt, args);
    ImGui::PopTextWrapPos();
    va_end(args);
}

namespace {
void KeyValueText(bool warning, const char* key, const char* buf) {
    const float startX = ImGui::GetCursorPosX();
    const float labelW = LabelColumnWidth();
    std::string shownKey(key);
    bool cut = FitText(shownKey, labelW - ImGui::GetStyle().ItemInnerSpacing.x);
    ImGui::TextDisabled("%s", shownKey.c_str());
    bool hovered = ImGui::IsItemHovered(kTipHover);
    ImGui::SameLine(startX + labelW, 0.0f);
    if (warning) ImGui::PushStyleColor(ImGuiCol_Text, kVizWarning);
    if (g_readoutWrapForTest) {   // negative control only: the wrapping read-out of before 2026-11-12
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextUnformatted(buf);
        ImGui::PopTextWrapPos();
    } else {
        // One line, never wrapped: a longer value is cut and the tooltip has all of it.
        std::string shown(buf);
        cut = FitText(shown, std::max(8.0f, ImGui::GetContentRegionAvail().x)) || cut;
        ImGui::TextUnformatted(shown.c_str());
    }
    if (warning) ImGui::PopStyleColor();
    hovered = hovered || ImGui::IsItemHovered(kTipHover);
    if (cut && hovered) ImGui::SetTooltip("%s: %s", key, buf);
    // Help() may follow: its tooltip (which starts with the key) replaces the one above.
    g_row.fullLabel = std::string(key) + ": " + buf;
    g_row.hovered = hovered;
    g_row.record = -1;
}
} // namespace

void KeyValue(const char* key, const char* fmt, ...) {
    char buf[512];
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    KeyValueText(false, key, buf);
}

void KeyValueWarn(bool warning, const char* key, const char* fmt, ...) {
    char buf[512];
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    KeyValueText(warning, key, buf);
}

void FixedCell(const char* text, const char* widest, bool dim) {
    const float startX = ImGui::GetCursorPosX();
    const float w = std::max(ImGui::CalcTextSize(widest).x, 4.0f);
    std::string shown(text);
    FitText(shown, w);
    if (dim) ImGui::TextDisabled("%s", shown.c_str());
    else ImGui::TextUnformatted(shown.c_str());
    ImGui::SameLine(startX + w, 0.0f);
    ImGui::TextDisabled("  |  ");
    ImGui::SameLine(0.0f, 0.0f);
}

void FixedLines(const char* id, const char* text, int lines, bool warning) {
    const float h = (float)std::max(1, lines) * ImGui::GetTextLineHeightWithSpacing();
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.0f, 0.0f, 0.0f, 0.0f));
    ImGui::BeginChild(id, ImVec2(0.0f, h), ImGuiChildFlags_None, ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
    ImGui::PopStyleColor();
    if (warning) ImGui::PushStyleColor(ImGuiCol_Text, kVizWarning);
    ImGui::TextWrapped("%s", text);
    if (warning) ImGui::PopStyleColor();
    ImGui::EndChild();
    if (text[0] != '\0' && ImGui::IsItemHovered(kTipHover)) {
        if (ImGui::BeginTooltip()) {
            ImGui::PushTextWrapPos(ImGui::GetFontSize() * 30.0f);
            ImGui::TextUnformatted(text);
            ImGui::PopTextWrapPos();
            ImGui::EndTooltip();
        }
    }
}

int g_readoutStress = 0;
bool g_measureAreas = false;
bool g_readoutWrapForTest = false;

int LiveInt(int v, int lo, int hi) {
    return g_readoutStress == 1 ? lo : (g_readoutStress == 2 ? hi : v);
}

double LiveNum(double v, double lo, double hi) {
    return g_readoutStress == 1 ? lo : (g_readoutStress == 2 ? hi : v);
}

namespace {
struct AreaExtentRecord { std::string name; float extent; };
std::vector<AreaExtentRecord>& AreaExtents() {
    static std::vector<AreaExtentRecord> v;
    return v;
}
} // namespace

void MarkArea(const char* name) {
    if (!g_measureAreas) return;
    const float extent = ImGui::GetCursorPosY();
    for (AreaExtentRecord& r : AreaExtents()) {
        if (r.name == name) { r.extent = extent; return; }
    }
    AreaExtents().push_back({name, extent});
}

float AreaExtent(const char* name) {
    for (const AreaExtentRecord& r : AreaExtents()) {
        if (r.name == name) return r.extent;
    }
    return -1.0f;
}

void ClearAreaExtents() { AreaExtents().clear(); }

void WarningText(const char* text) {
    ImGui::PushStyleColor(ImGuiCol_Text, kVizWarning);
    ImGui::TextWrapped("%s", text);
    ImGui::PopStyleColor();
}

void PendingNote(bool pending, const char* text) {
    if (!pending) return;
    WarningText(text);
}

bool DefaultsButton(const char* what) {
    ImGui::Spacing();
    ImGui::Separator();
    const std::string label = std::string("Defaults##") + what;
    const bool pressed = ImGui::SmallButton(label.c_str());
    g_row.fullLabel = "Defaults";
    g_row.hovered = ImGui::IsItemHovered(kTipHover);
    g_row.record = RegisterControl(std::string("Defaults (") + what + ")", 'a', nullptr);
    Help(Kind::App, nullptr, "Sets the settings of this tab back to the values the viewer starts with. "
                             "Settings marked \"applied on restart\" still need Apply and restart.");
    return pressed;
}

const char* InspectorTabLabel(int tab) {
    switch (tab) {
        case kTabScene:    return "Scene";
        case kTabFluid:    return "Fluid";
        case kTabSources:  return "Sources";
        case kTabView:     return "View";
        case kTabAdvanced: return "Advanced";
        default:           return "?";
    }
}

void ApplyScrollPage(const char* area) {
    if (!RevealActive() || g_reveal.scrollArea == nullptr || std::strcmp(g_reveal.scrollArea, area) != 0) return;
    g_lastScrollMaxY = ImGui::GetScrollMaxY();
    g_lastScrollPageH = 0.85f * ImGui::GetWindowHeight();
    if (g_reveal.scrollPage >= 0) {
        ImGui::SetScrollY(std::min(g_lastScrollMaxY, (float)g_reveal.scrollPage * g_lastScrollPageH));
    }
}

bool BeginInspectorTab(int tab) {
    ImGuiTabItemFlags flags = ImGuiTabItemFlags_None;
    if (RevealActive() && g_reveal.inspectorTab == tab) flags |= ImGuiTabItemFlags_SetSelected;
    if (!ImGui::BeginTabItem(InspectorTabLabel(tab), nullptr, flags)) return false;
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.0f, 0.0f, 0.0f, 0.0f));
    ImGui::BeginChild("##tabbody", ImVec2(0.0f, 0.0f), ImGuiChildFlags_None);
    ImGui::PopStyleColor();
    ApplyScrollPage("inspector");
    return true;
}

void EndInspectorTab() {
    MarkArea("inspector");
    ImGui::EndChild();
    ImGui::EndTabItem();
}

void Anchor(const char* name) {
    if (RevealActive() && g_reveal.scrollPage < 0 && g_reveal.anchor != nullptr && name != nullptr &&
        std::strcmp(g_reveal.anchor, name) == 0) {
        ImGui::SetScrollHereY(0.0f);
    }
}

bool AdvancedHeader(const char* label, const char* anchorName) {
    const bool wanted = RevealActive() && (g_reveal.openAll || (g_reveal.anchor != nullptr && anchorName != nullptr &&
                                                                std::strcmp(g_reveal.anchor, anchorName) == 0));
    if (wanted) ImGui::SetNextItemOpen(true);
    Anchor(anchorName);
    const bool open = ImGui::CollapsingHeader(label);
    if (open) g_ctxGroup.assign(label, LabelEnd(label));
    return open;
}

} // namespace UI
