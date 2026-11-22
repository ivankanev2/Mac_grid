// The five viewport windows and everything the mouse and the keyboard do in them.
// Moved out of panels.cpp unchanged on 2026-11-12 (the menu reorganisation did not touch the views).
// The shortcuts and mouse actions are listed for the user in Help > Keyboard and mouse (panels.cpp):
// keep that list in step with this file.

#include "ui_internal.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <chrono>
#include <limits>
#include <vector>

namespace UI {

static void DrawViewportHeader(const Settings& ui,
                               const char* title,
                               const char* subtitle,
                               const char* stateTag)
{
    if (!ui.showViewportHeaders) return;

    const ImVec2 p0 = ImGui::GetCursorScreenPos();
    const float width = std::max(160.0f, ImGui::GetContentRegionAvail().x);
    const float height = 42.0f;
    const ImVec2 p1(p0.x + width, p0.y + height);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(p0, p1, VizColorU32(kVizChrome), 10.0f);
    dl->AddRect(p0, p1, VizColorU32(WithAlpha(kVizBorder, 0.85f)), 10.0f);
    dl->AddRectFilled(ImVec2(p0.x, p0.y), ImVec2(p0.x + 4.0f, p1.y), VizColorU32(kVizAccent), 10.0f);
    DrawViziorMark(dl, ImVec2(p0.x + 23.0f, p0.y + height * 0.5f), 22.0f);

    dl->AddText(ImGui::GetFont(), ImGui::GetFontSize() * 1.03f,
                ImVec2(p0.x + 42.0f, p0.y + 7.0f),
                VizColorU32(kVizText), title);
    if (subtitle && subtitle[0]) {
        dl->AddText(ImGui::GetFont(), ImGui::GetFontSize() * 0.92f,
                    ImVec2(p0.x + 42.0f, p0.y + 23.0f),
                    VizColorU32(kVizTextDim), subtitle);
    }

    if (stateTag && stateTag[0]) {
        const ImVec2 tagSize = ImGui::CalcTextSize(stateTag);
        const ImVec2 tMin(p1.x - tagSize.x - 24.0f, p0.y + 9.0f);
        const ImVec2 tMax(p1.x - 10.0f, p0.y + 9.0f + tagSize.y + 6.0f);
        dl->AddRectFilled(tMin, tMax, VizColorU32(WithAlpha(kVizAccent, IsDarkTheme() ? 0.18f : 0.14f)), 7.0f);
        dl->AddRect(tMin, tMax, VizColorU32(WithAlpha(kVizAccent, 0.35f)), 7.0f);
        dl->AddText(ImVec2(tMin.x + 8.0f, tMin.y + 3.0f), VizColorU32(IsDarkTheme() ? kVizWhite : kVizText), stateTag);
    }

    ImGui::Dummy(ImVec2(width, height + 6.0f));
}

static void DrawViewportCanvasBackdrop(const ImVec2& p0, const ImVec2& size)
{
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 p1(p0.x + size.x, p0.y + size.y);
    const ImVec4 bg = IsDarkTheme() ? ImVec4(0.045f, 0.052f, 0.061f, 1.0f)
                                    : ImVec4(0.975f, 0.974f, 0.968f, 1.0f);
    dl->AddRectFilled(p0, p1, VizColorU32(bg), 12.0f);
    dl->AddRect(p0, p1, VizColorU32(WithAlpha(kVizBorder, 0.85f)), 12.0f, 0, 1.0f);
    dl->AddLine(ImVec2(p0.x + 10.0f, p0.y + 10.0f), ImVec2(p0.x + 54.0f, p0.y + 10.0f), VizColorU32(WithAlpha(kVizAccent, 0.85f)), 2.0f);
}

static ImVec2 FitViewportImageSize(float sourceW, float sourceH, float zoom)
{
    const ImVec2 avail = ImGui::GetContentRegionAvail();
    const float safeW = std::max(96.0f, avail.x);
    const float safeH = std::max(96.0f, avail.y);
    const float baseW = std::max(1.0f, sourceW);
    const float baseH = std::max(1.0f, sourceH);

    // Keep sub-256 2D grids visually smaller instead of stretching them to fill
    // the whole viewport. This makes resolution changes feel like a real lower-
    // resolution workspace instead of a blown-up pixel preview.
    const float nominalW = std::max(256.0f, baseW);
    const float nominalH = std::max(256.0f, baseH);
    const float fitScale = std::min((safeW - 4.0f) / nominalW, (safeH - 4.0f) / nominalH);
    const float scale = std::max(0.05f, fitScale * std::max(0.25f, zoom));
    return ImVec2(baseW * scale, baseH * scale);
}

static void CenterViewportImageHorizontally(const ImVec2& size)
{
    const float availW = ImGui::GetContentRegionAvail().x;
    if (availW > size.x) {
        ImGui::SetCursorPosX(ImGui::GetCursorPosX() + 0.5f * (availW - size.x));
    }
}


// ---------- helpers ----------
static void drawArrow(ImDrawList* dl, ImVec2 a, ImVec2 b, ImU32 col) {
    dl->AddLine(a, b, col, 1.0f);

    ImVec2 d(b.x - a.x, b.y - a.y);
    float len = std::sqrt(d.x*d.x + d.y*d.y);
    if (len < 1e-5f) return;
    d.x /= len; d.y /= len;

    float head = 6.0f;
    ImVec2 left(-d.y, d.x);

    ImVec2 p1(b.x - d.x*head + left.x*head*0.5f, b.y - d.y*head + left.y*head*0.5f);
    ImVec2 p2(b.x - d.x*head - left.x*head*0.5f, b.y - d.y*head - left.y*head*0.5f);

    dl->AddLine(b, p1, col, 1.0f);
    dl->AddLine(b, p2, col, 1.0f);
}


float uAtCellCenter(const MAC2D& sim, int i, int j) {
    int i0 = std::max(0, std::min(i, sim.nx - 1));
    int j0 = std::max(0, std::min(j, sim.ny - 1));
    float uL = sim.u[i0 + (sim.nx + 1) * j0];
    float uR = sim.u[(i0 + 1) + (sim.nx + 1) * j0];
    return 0.5f * (uL + uR);
}

float vAtCellCenter(const MAC2D& sim, int i, int j) {
    int i0 = std::max(0, std::min(i, sim.nx - 1));
    int j0 = std::max(0, std::min(j, sim.ny - 1));
    float vB = sim.v[i0 + sim.nx * j0];
    float vT = sim.v[i0 + sim.nx * (j0 + 1)];
    return 0.5f * (vB + vT);
}


void drawSmokeViewAndInteract(MAC2D& sim,
                                     SmokeRenderer& renderer,
                                     Settings& ui,
                                     Probe& probe,
                                     int NX, int NY)
{
    ImGui::SetNextWindowDockID(dock_id, ImGuiCond_FirstUseEver);
    ImGui::Begin(kWinSmoke2D);

    DrawViewportHeader(ui, "Smoke 2D", "MAC grid | multigrid | solids", ui.playing ? "LIVE" : "PAUSED");

    const ImVec2 imageSize = FitViewportImageSize((float)NX, (float)NY, ui.viewScale);
    CenterViewportImageHorizontally(imageSize);

    const ImVec2 imagePos = ImGui::GetCursorScreenPos();
    DrawViewportCanvasBackdrop(imagePos, imageSize);
    ImGui::Image((ImTextureID)(intptr_t)renderer.smokeTex(), imageSize);

    ImVec2 p0 = ImGui::GetItemRectMin();
    ImVec2 p1 = ImGui::GetItemRectMax();
    ImDrawList* dl = ImGui::GetWindowDrawList();

    // ---- pipe polyline overlay ----
    if (sim.pipe.x.size() >= 2) {
        for (size_t k = 0; k + 1 < sim.pipe.x.size(); ++k) {
            ImVec2 a(p0.x + sim.pipe.x[k]   * (p1.x - p0.x),
                     p0.y + (1.0f - sim.pipe.y[k])   * (p1.y - p0.y));
            ImVec2 b(p0.x + sim.pipe.x[k+1] * (p1.x - p0.x),
                     p0.y + (1.0f - sim.pipe.y[k+1]) * (p1.y - p0.y));
            dl->AddLine(a, b, IM_COL32(225, 64, 72, 220), 2.0f);
        }
    }

    if (ui.showDivOverlay)
        dl->AddImage((ImTextureID)(intptr_t)renderer.divTex(), p0, p1);
    if (ui.showVortOverlay)
        dl->AddImage((ImTextureID)(intptr_t)renderer.vortTex(), p0, p1);

    // Velocity arrows overlay
    if (ui.showVelOverlay) {
        float W = (p1.x - p0.x);
        float H = (p1.y - p0.y);
        float cellW = W / sim.nx;
        float cellH = H / sim.ny;

        for (int j = 0; j < sim.ny; j += ui.velStride) {
            int simJ = (sim.ny - 1 - j);
            for (int i = 0; i < sim.nx; i += ui.velStride) {
                int idx = sim.idxP(i, simJ);
                if (sim.solid[idx]) continue;

                float uc = uAtCellCenter(sim, i, simJ);
                float vc = vAtCellCenter(sim, i, simJ);

                float cx = p0.x + (i + 0.5f) * cellW;
                float cy = p0.y + (j + 0.5f) * cellH;

                float dx =  uc * ui.velScale * cellW;
                float dy = -vc * ui.velScale * cellH;

                drawArrow(dl, ImVec2(cx, cy), ImVec2(cx + dx, cy + dy),
                          IM_COL32(0, 255, 0, 180));
            }
        }
    }

    bool hovered = ImGui::IsItemHovered();

    // PROBE (hover)
    probe.has = false;
    if (hovered) {
        ImVec2 m = ImGui::GetMousePos();
        float uu = (m.x - p0.x) / (p1.x - p0.x);
        float vv = (m.y - p0.y) / (p1.y - p0.y);

        float sx = uu;
        float sy = vv;

        if (sx >= 0 && sx <= 1 && sy >= 0 && sy <= 1) {
            probe.i = std::max(0, std::min((int)(sx * sim.nx), sim.nx - 1));
            probe.j = std::max(0, std::min((int)(sy * sim.ny), sim.ny - 1));
            int idx = sim.idxP(probe.i, probe.j);

            probe.smoke = sim.smoke[idx];
            probe.div   = sim.div[idx];
            probe.u     = uAtCellCenter(sim, probe.i, probe.j);
            probe.v     = vAtCellCenter(sim, probe.i, probe.j);
            probe.speed = std::sqrt(probe.u*probe.u + probe.v*probe.v);
            probe.has = true;
        }
    }

    // PIPE EDIT: click to add points
    if (!ui.offlineBakeRunning && hovered && g_pipeMode && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
        ImVec2 m = ImGui::GetMousePos();
        float u = (m.x - p0.x) / (p1.x - p0.x);
        float v = (m.y - p0.y) / (p1.y - p0.y);

        float sx = u;
        float sy = 1.0f - v; // sim coordinates

        if (sx >= 0 && sx <= 1 && sy >= 0 && sy <= 1) {
            sim.pipe.x.push_back(sx);
            sim.pipe.y.push_back(sy);
            sim.rebuildSolidsFromPipe(false);
            sim.enforceBoundaries();

            // // propagate pipe/solids to coupled sim
            // coupled.rebuildSolidsFromPipe(false);
            // coupled.enforceBoundaries();
            // coupled.invalidatePressureMatrix();
        }
    }

    // PAINT / ERASE solids (disabled when pipe mode is on)
    if (!g_pipeMode) {
        if (!ui.offlineBakeRunning && hovered && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            ImVec2 m = ImGui::GetMousePos();
            float u = (m.x - p0.x) / (p1.x - p0.x);
            float v = (m.y - p0.y) / (p1.y - p0.y);

            float sx = u;
            float sy = 1.0f - v; // sim coordinates

            if (sx >= 0 && sx <= 1 && sy >= 0 && sy <= 1) {
                if (!ui.eraseSolid) {
                    if (ui.circleMode) {
                        sim.addSolidCircle(sx, sy, ui.brushRadius);
                    } else {
                        float hs = ui.rectHalfSize;
                        for (float yy = sy-hs; yy <= sy+hs; yy += sim.dx) {
                            for (float xx = sx-hs; xx <= sx+hs; xx += sim.dx) {
                                sim.addSolidCircle(xx, yy, sim.dx*0.75f);
                            }
                        }
                    }
                } else {
                    int ci = (int)(sx * sim.nx);
                    int cj = (int)(sy * sim.ny);
                    int rad = std::max(1, (int)(ui.brushRadius / sim.dx));

                    for (int y = cj-rad; y <= cj+rad; ++y) {
                        for (int x = ci-rad; x <= ci+rad; ++x) {
                            if (x <= 0 || x >= sim.nx-1 || y <= 0 || y >= sim.ny-1) continue;
                            float dx = (x + 0.5f) / sim.nx - sx;
                            float dy = (y + 0.5f) / sim.ny - sy;
                            if (dx*dx + dy*dy <= ui.brushRadius*ui.brushRadius) {
                                const int id = sim.idxP(x,y);
                                sim.solid[id] = 0;
                                sim.smoke[id] = 0.0f;
                                sim.temp[id]  = 0.0f;
                                sim.age[id]   = 0.0f;
                            }
                        }
                    }
                    sim.invalidatePressureMatrix();
                    sim.enforceBoundaries();

                    // // keep coupled sim solids & pressure config in sync
                    // coupled.syncSolidsFrom(sim);
                    // coupled.invalidatePressureMatrix();
                    // coupled.enforceBoundaries();
                }
            }
        }
    }

    if (ui.showViewportHints) {
        ImGui::TextDisabled("LMB paint solids or erase | Pipe mode uses click placement in-view.");
    }

    ImGui::End();
}


struct Water3DViewVec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

struct Water3DPanelBox {
    float hx = 0.5f;
    float hy = 0.5f;
    float hz = 0.5f;
    float camDist = 2.10f;
    float fovScale = 0.82f;
    float imageAspect = 1.0f;
};

static Water3DViewVec3 operator+(Water3DViewVec3 a, Water3DViewVec3 b) {
    return Water3DViewVec3{a.x + b.x, a.y + b.y, a.z + b.z};
}

static Water3DViewVec3 operator-(Water3DViewVec3 a, Water3DViewVec3 b) {
    return Water3DViewVec3{a.x - b.x, a.y - b.y, a.z - b.z};
}

static Water3DViewVec3 operator*(Water3DViewVec3 a, float s) {
    return Water3DViewVec3{a.x * s, a.y * s, a.z * s};
}

static float dotWater3DView(Water3DViewVec3 a, Water3DViewVec3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

static float lengthWater3DView(Water3DViewVec3 v) {
    return std::sqrt(dotWater3DView(v, v));
}

static Water3DViewVec3 normalizeWater3DView(Water3DViewVec3 v) {
    const float len = lengthWater3DView(v);
    if (len <= 1e-8f) return Water3DViewVec3{0.0f, 0.0f, 1.0f};
    const float invLen = 1.0f / len;
    return Water3DViewVec3{v.x * invLen, v.y * invLen, v.z * invLen};
}

static Water3DViewVec3 rotateYawPitchWater3DView(Water3DViewVec3 v, float yawRad, float pitchRad) {
    const float cy = std::cos(yawRad);
    const float sy = std::sin(yawRad);
    const float cp = std::cos(pitchRad);
    const float sp = std::sin(pitchRad);
    return Water3DViewVec3{
        cy * v.x + sy * v.z,
        cp * v.y - sp * (-sy * v.x + cy * v.z),
        sp * v.y + cp * (-sy * v.x + cy * v.z)
    };
}

static Water3DViewVec3 rotateInvYawPitchWater3DView(Water3DViewVec3 v, float yawRad, float pitchRad) {
    const float cy = std::cos(yawRad);
    const float sy = std::sin(yawRad);
    const float cp = std::cos(pitchRad);
    const float sp = std::sin(pitchRad);
    return Water3DViewVec3{
        cy * v.x + sy * sp * v.y - sy * cp * v.z,
        cp * v.y + sp * v.z,
        sy * v.x - cy * sp * v.y + cy * cp * v.z
    };
}

static Water3DPanelBox makeWater3DPanelBox(int nx, int ny, int nz, float imageAspect) {
    const int maxDim = std::max({nx, ny, nz, 1});
    Water3DPanelBox box;
    box.hx = 0.5f * (float)nx / (float)maxDim;
    box.hy = 0.5f * (float)ny / (float)maxDim;
    box.hz = 0.5f * (float)nz / (float)maxDim;
    box.imageAspect = std::max(1e-6f, imageAspect);
    return box;
}

static bool intersectWater3DPanelBox(const Water3DViewVec3& o,
                                     const Water3DViewVec3& d,
                                     const Water3DPanelBox& box,
                                     float& tminOut,
                                     float& tmaxOut) {
    float tmin = 0.0f;
    float tmax = 1.0e30f;

    auto updateAxis = [&](float oAxis, float dAxis, float halfExtent) -> bool {
        const float lo = -halfExtent;
        const float hi = halfExtent;
        if (std::fabs(dAxis) < 1e-8f) {
            return (oAxis >= lo && oAxis <= hi);
        }
        float t0 = (lo - oAxis) / dAxis;
        float t1 = (hi - oAxis) / dAxis;
        if (t0 > t1) std::swap(t0, t1);
        tmin = std::max(tmin, t0);
        tmax = std::min(tmax, t1);
        return tmax >= tmin;
    };

    if (!updateAxis(o.x, d.x, box.hx)) return false;
    if (!updateAxis(o.y, d.y, box.hy)) return false;
    if (!updateAxis(o.z, d.z, box.hz)) return false;

    tminOut = tmin;
    tmaxOut = tmax;
    return tmaxOut > tminOut;
}

static Water3DViewVec3 unitToWater3DPanelLocal(float ux, float uy, float uz, const Water3DPanelBox& box) {
    return Water3DViewVec3{
        (ux - 0.5f) * (2.0f * box.hx),
        (uy - 0.5f) * (2.0f * box.hy),
        (uz - 0.5f) * (2.0f * box.hz)
    };
}

static Water3DViewVec3 water3DPanelLocalToUnit(Water3DViewVec3 p, const Water3DPanelBox& box) {
    return Water3DViewVec3{
        (p.x + box.hx) / std::max(1e-6f, 2.0f * box.hx),
        (p.y + box.hy) / std::max(1e-6f, 2.0f * box.hy),
        (p.z + box.hz) / std::max(1e-6f, 2.0f * box.hz)
    };
}

static ImVec2 projectWater3DPanelPoint(Water3DViewVec3 local,
                                       const Water3DPanelBox& box,
                                       float yawDeg,
                                       float pitchDeg,
                                       float zoom,
                                       const ImVec2& p0,
                                       const ImVec2& p1,
                                       float* depthOut = nullptr) {
    const float yaw = yawDeg * 3.14159265358979323846f / 180.0f;
    const float pitch = pitchDeg * 3.14159265358979323846f / 180.0f;
    const float zoomClamped = std::clamp(zoom, 0.35f, 3.5f);

    const Water3DViewVec3 camP = rotateYawPitchWater3DView(local, yaw, pitch);
    const float camZ = camP.z + box.camDist / zoomClamped;
    if (depthOut) *depthOut = camZ;
    if (camZ <= 1e-4f) {
        return ImVec2(-10000.0f, -10000.0f);
    }

    const float pxAspect = camP.x * box.camDist / std::max(1e-6f, camZ * box.fovScale);
    const float py = camP.y * box.camDist / std::max(1e-6f, camZ * box.fovScale);
    const float ndcX = pxAspect / box.imageAspect;
    const float ndcY = py;

    const float sx = p0.x + (ndcX * 0.5f + 0.5f) * (p1.x - p0.x);
    const float sy = p0.y + (1.0f - (ndcY * 0.5f + 0.5f)) * (p1.y - p0.y);
    return ImVec2(sx, sy);
}

static bool makeWater3DPanelRay(const ImVec2& mouse,
                                const ImVec2& p0,
                                const ImVec2& p1,
                                const Water3DPanelBox& box,
                                float yawDeg,
                                float pitchDeg,
                                float zoom,
                                Water3DViewVec3& originOut,
                                Water3DViewVec3& dirOut) {
    const float w = std::max(1e-6f, p1.x - p0.x);
    const float h = std::max(1e-6f, p1.y - p0.y);
    const float u = std::clamp((mouse.x - p0.x) / w, 0.0f, 1.0f);
    const float v = std::clamp((mouse.y - p0.y) / h, 0.0f, 1.0f);
    const float yaw = yawDeg * 3.14159265358979323846f / 180.0f;
    const float pitch = pitchDeg * 3.14159265358979323846f / 180.0f;
    const float zoomClamped = std::clamp(zoom, 0.35f, 3.5f);

    const float px = (2.0f * u - 1.0f) * box.imageAspect;
    const float py = 1.0f - 2.0f * v;
    const Water3DViewVec3 rayOriginWorld{0.0f, 0.0f, -box.camDist / zoomClamped};
    const Water3DViewVec3 rayDirWorld = normalizeWater3DView(Water3DViewVec3{px * box.fovScale, py * box.fovScale, box.camDist});

    originOut = rotateInvYawPitchWater3DView(rayOriginWorld, yaw, pitch);
    dirOut = normalizeWater3DView(rotateInvYawPitchWater3DView(rayDirWorld, yaw, pitch));
    return true;
}

static void Handle3DNavigation(bool hovered,
                               float& yawDeg,
                               float& pitchDeg,
                               float& zoom,
                               float resetYaw,
                               float resetPitch,
                               float resetZoom)
{
    if (!hovered) return;

    ImGuiIO& io = ImGui::GetIO();
    const bool alt = io.KeyAlt;
    const bool zoomDrag = (alt && ImGui::IsMouseDown(ImGuiMouseButton_Right)) ||
                          (io.KeyCtrl && ImGui::IsMouseDown(ImGuiMouseButton_Middle));
    const bool orbitDrag = ImGui::IsMouseDown(ImGuiMouseButton_Right) ||
                           ImGui::IsMouseDown(ImGuiMouseButton_Middle) ||
                           (alt && ImGui::IsMouseDown(ImGuiMouseButton_Left));

    if (zoomDrag) {
        zoom = std::clamp(zoom * std::pow(1.014f, -io.MouseDelta.y), 0.35f, 3.5f);
        ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeNS);
    } else if (orbitDrag) {
        const float speed = io.KeyShift ? 0.68f : 0.36f;
        yawDeg += io.MouseDelta.x * speed;
        pitchDeg = std::clamp(pitchDeg - io.MouseDelta.y * speed, -89.0f, 89.0f);
        if (yawDeg > 180.0f) yawDeg -= 360.0f;
        if (yawDeg < -180.0f) yawDeg += 360.0f;
        ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    }

    if (std::fabs(io.MouseWheel) > 1e-6f) {
        zoom = std::clamp(zoom * std::pow(1.12f, io.MouseWheel), 0.35f, 3.5f);
    }

    if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Middle) ||
        (alt && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left))) {
        yawDeg = resetYaw;
        pitchDeg = resetPitch;
        zoom = resetZoom;
    }
}

void drawWaterViewAndInteract(MACWater& water,
                                     SmokeRenderer& renderer,
                                     Settings& ui)
{
    if (!ui.showWaterView) return;

    ImGui::SetNextWindowDockID(dock_id, ImGuiCond_FirstUseEver);
    ImGui::Begin(kWinWater2D);

    DrawViewportHeader(ui, "Water 2D", "Particle / grid liquid", ui.paintWater ? "SOURCE" : "VIEW");

    const int texW = std::max(1, renderer.width());
    const int texH = std::max(1, renderer.height());
    const ImVec2 imageSize = FitViewportImageSize((float)texW, (float)texH, ui.viewScale);
    CenterViewportImageHorizontally(imageSize);
    const float scale = imageSize.x / (float)texW;
    const ImVec2 imagePos = ImGui::GetCursorScreenPos();
    DrawViewportCanvasBackdrop(imagePos, imageSize);
    ImGui::Image((ImTextureID)(intptr_t)renderer.waterTex(), imageSize);

    const ImVec2 p0 = ImGui::GetItemRectMin();
    const ImVec2 p1 = ImGui::GetItemRectMax();
    const bool hovered = ImGui::IsItemHovered();

    if (ui.showWaterParticles && !water.particles.empty()) {
        ImDrawList* dl = ImGui::GetWindowDrawList();
        const float w = p1.x - p0.x;
        const float h = p1.y - p0.y;
        const float domainX = std::max(1e-6f, water.nx * water.dx);
        const float domainY = std::max(1e-6f, water.ny * water.dx);

        const size_t maxDraw = 8000;
        const size_t n = water.particles.size();
        const size_t stride = std::max<size_t>(1, n / maxDraw);
        const float radiusPx = std::max(2.0f, 0.35f * scale);
        const ImU32 col = IM_COL32(255, 245, 120, 230);

        dl->PushClipRect(p0, p1, true);
        for (size_t k = 0; k < n; k += stride) {
            const auto& p = water.particles[k];
            const float px = p.x / domainX;
            const float py = p.y / domainY;
            if (px < 0.0f || px > 1.0f || py < 0.0f || py > 1.0f) continue;

            const float sx = p0.x + px * w;
            const float sy = p1.y - py * h;
            dl->AddCircleFilled(ImVec2(sx, sy), radiusPx, col, 8);
        }
        dl->PopClipRect();
    }

    if (!ui.offlineBakeRunning && hovered && ui.paintWater && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
        const ImVec2 m = ImGui::GetMousePos();
        const float u = (m.x - p0.x) / std::max(1e-6f, (p1.x - p0.x));
        const float v = (m.y - p0.y) / std::max(1e-6f, (p1.y - p0.y));

        const float domainX = water.nx * water.dx;
        const float domainY = water.ny * water.dx;
        const float scale2D = std::min(domainX, domainY);

        const float sx = u * domainX;
        const float sy = (1.0f - v) * domainY;
        const float radius = ui.brushRadius * scale2D;
        const float rectHalf = ui.rectHalfSize * scale2D;

        if (sx >= 0.0f && sx <= domainX && sy >= 0.0f && sy <= domainY) {
            if (ui.circleMode) {
                water.addWaterSource(sx, sy, radius, ui.waterAmount);
            } else {
                const float hs = rectHalf;
                for (float yy = sy - hs; yy <= sy + hs; yy += water.dx) {
                    for (float xx = sx - hs; xx <= sx + hs; xx += water.dx) {
                        water.addWaterSource(xx, yy, water.dx * 0.75f, ui.waterAmount);
                    }
                }
            }
        }
    }

    if (ui.showViewportHints) {
        ImGui::TextDisabled("LMB inject water source directly into the 2D liquid domain.");
    }

    ImGui::End();
}

void drawSmoke3DViewAndInteract(MACSmoke3D& smoke3D,
                                       SmokeRenderer& renderer,
                                       Settings& ui)
{
    if (!ui.showSmoke3DView) return;

    ImGui::SetNextWindowDockID(dock_id, ImGuiCond_FirstUseEver);
    ImGui::Begin(kWinSmoke3D);

    DrawViewportHeader(ui, "Smoke 3D", PressureSolverLabel3D(ui.smoke3DPressureSolverMode), ui.useSmoke3D ? "ACTIVE" : "IDLE");
    {
        const ImVec2 avail = ImGui::GetContentRegionAvail();
        ui.smoke3DViewportWidth = std::max(160.0f, avail.x);
        ui.smoke3DViewportHeight = std::max(160.0f, avail.y);
    }
    const int texW = std::max(1, renderer.width());
    const int texH = std::max(1, renderer.height());
    const ImVec2 imageSize = FitViewportImageSize((float)texW, (float)texH, ui.viewScale);
    CenterViewportImageHorizontally(imageSize);
    const ImVec2 imagePos = ImGui::GetCursorScreenPos();
    DrawViewportCanvasBackdrop(imagePos, imageSize);
    ImGui::Image((ImTextureID)(intptr_t)renderer.smokeTex(), imageSize);

    const ImVec2 p0 = ImGui::GetItemRectMin();
    const ImVec2 p1 = ImGui::GetItemRectMax();
    const bool hovered = ImGui::IsItemHovered();

    const int viewMode = std::clamp(ui.smoke3DViewMode, 0, 1);
    const bool sliceMode = (viewMode == 1);
    const float domainX = std::max(1e-6f, smoke3D.nx * smoke3D.dx);
    const float domainY = std::max(1e-6f, smoke3D.ny * smoke3D.dx);
    const float domainZ = std::max(1e-6f, smoke3D.nz * smoke3D.dx);
    const bool canPaintVolume = !ui.offlineBakeRunning && hovered && ui.paintSmoke3D && ImGui::IsMouseDown(ImGuiMouseButton_Left)
                             && !ImGui::GetIO().KeyAlt
                             && !ImGui::IsMouseDown(ImGuiMouseButton_Right)
                             && !ImGui::IsMouseDown(ImGuiMouseButton_Middle);
    const bool canPaintSlice = !ui.offlineBakeRunning && hovered && ui.paintSmoke3D && ImGui::IsMouseDown(ImGuiMouseButton_Left)
                            && !ImGui::GetIO().KeyAlt;

    if (!sliceMode) {
        Handle3DNavigation(hovered,
                           ui.smoke3DViewYawDeg,
                           ui.smoke3DViewPitchDeg,
                           ui.smoke3DViewZoom,
                           35.0f, 18.0f, 1.15f);

        if (ui.showViewportHints) {
            ImGui::TextDisabled("MMB/RMB/Alt+LMB orbit | wheel or Alt+RMB zoom | double-click MMB reset | LMB paint.");
        }

        const Water3DPanelBox box = makeWater3DPanelBox(
            smoke3D.nx,
            smoke3D.ny,
            smoke3D.nz,
            std::max(1e-6f, (p1.x - p0.x) / std::max(1e-6f, p1.y - p0.y)));

        ImDrawList* dl = ImGui::GetWindowDrawList();
        dl->PushClipRect(p0, p1, true);

        const Water3DViewVec3 corners[8] = {
            Water3DViewVec3{-box.hx, -box.hy, -box.hz},
            Water3DViewVec3{ box.hx, -box.hy, -box.hz},
            Water3DViewVec3{ box.hx,  box.hy, -box.hz},
            Water3DViewVec3{-box.hx,  box.hy, -box.hz},
            Water3DViewVec3{-box.hx, -box.hy,  box.hz},
            Water3DViewVec3{ box.hx, -box.hy,  box.hz},
            Water3DViewVec3{ box.hx,  box.hy,  box.hz},
            Water3DViewVec3{-box.hx,  box.hy,  box.hz}
        };
        const int edges[12][2] = {
            {0,1},{1,2},{2,3},{3,0},
            {4,5},{5,6},{6,7},{7,4},
            {0,4},{1,5},{2,6},{3,7}
        };
        ImVec2 proj[8];
        for (int i = 0; i < 8; ++i) {
            proj[i] = projectWater3DPanelPoint(corners[i], box,
                                               ui.smoke3DViewYawDeg,
                                               ui.smoke3DViewPitchDeg,
                                               ui.smoke3DViewZoom,
                                               p0, p1, nullptr);
        }
        const ImU32 edgeCol = IsDarkTheme() ? IM_COL32(240, 242, 248, 200)
                                            : IM_COL32(92, 102, 114, 182);
        for (int e = 0; e < 12; ++e) {
            dl->AddLine(proj[edges[e][0]], proj[edges[e][1]], edgeCol, 1.2f);
        }
        dl->PopClipRect();

        if (canPaintVolume) {
            Water3DViewVec3 rayOrigin{};
            Water3DViewVec3 rayDir{};
            if (makeWater3DPanelRay(ImGui::GetMousePos(), p0, p1, box,
                                    ui.smoke3DViewYawDeg,
                                    ui.smoke3DViewPitchDeg,
                                    ui.smoke3DViewZoom,
                                    rayOrigin, rayDir)) {
                float tmin = 0.0f;
                float tmax = 0.0f;
                if (intersectWater3DPanelBox(rayOrigin, rayDir, box, tmin, tmax)) {
                    const float depth01 = std::clamp(ui.smoke3DSourceDepth, 0.0f, 1.0f);
                    const float t = std::max(0.0f, tmin) + depth01 * std::max(0.0f, tmax - std::max(0.0f, tmin));
                    const Water3DViewVec3 hitLocal = rayOrigin + rayDir * t;
                    const Water3DViewVec3 hitUnit = water3DPanelLocalToUnit(hitLocal, box);

                    MACSmoke3D::Vec3 center{};
                    center.x = std::clamp(hitUnit.x, 0.0f, 1.0f) * domainX;
                    center.y = std::clamp(hitUnit.y, 0.0f, 1.0f) * domainY;
                    center.z = std::clamp(hitUnit.z, 0.0f, 1.0f) * domainZ;

                    const float sourceScale = std::min({domainX, domainY, domainZ});
                    const float radius = std::max(smoke3D.dx, ui.brushRadius * sourceScale);
                    const MACSmoke3D::Vec3 velocity{ui.smoke3DSourceVelX, ui.smoke3DSourceVelY, ui.smoke3DSourceVelZ};
                    smoke3D.addSmokeSourceSphere(center, radius, ui.smoke3DSourceAmount, velocity);
                    smoke3D.addHeatSourceSphere(center, radius, ui.smoke3DHeatAmount);
                }
            }
        }
    } else {
        if (canPaintSlice) {
            const ImVec2 m = ImGui::GetMousePos();
            const float u = (m.x - p0.x) / std::max(1e-6f, (p1.x - p0.x));
            const float v = (m.y - p0.y) / std::max(1e-6f, (p1.y - p0.y));
            const float nu = std::clamp(u, 0.0f, 1.0f);
            const float nv = std::clamp(1.0f - v, 0.0f, 1.0f);

            const int axis = std::clamp(ui.smoke3DSliceAxis, 0, 2);
            const int maxSlice = (axis == 0)
                ? std::max(0, smoke3D.nz - 1)
                : (axis == 1)
                    ? std::max(0, smoke3D.ny - 1)
                    : std::max(0, smoke3D.nx - 1);
            const int sliceIndex = std::clamp(ui.smoke3DSliceIndex, 0, maxSlice);
            const float sliceCoord = (sliceIndex + 0.5f) * smoke3D.dx;

            MACSmoke3D::Vec3 center{};
            if (axis == 0) {
                center.x = nu * domainX;
                center.y = nv * domainY;
                center.z = sliceCoord;
            } else if (axis == 1) {
                center.x = nu * domainX;
                center.y = sliceCoord;
                center.z = nv * domainZ;
            } else {
                center.x = sliceCoord;
                center.y = nu * domainY;
                center.z = nv * domainZ;
            }

            const float sourceScale = std::min({domainX, domainY, domainZ});
            const float radius = std::max(smoke3D.dx, ui.brushRadius * sourceScale);
            const MACSmoke3D::Vec3 velocity{ui.smoke3DSourceVelX, ui.smoke3DSourceVelY, ui.smoke3DSourceVelZ};
            smoke3D.addSmokeSourceSphere(center, radius, ui.smoke3DSourceAmount, velocity);
            smoke3D.addHeatSourceSphere(center, radius, ui.smoke3DHeatAmount);
        }
    }

    if (sliceMode && ui.showViewportHints) {
        ImGui::TextDisabled("Slice paint: LMB inject smoke and heat | switch axis/index in Inspector.");
    }

    ImGui::End();
}

void drawWater3DViewAndInteract(MACWater3D& water3D,
                                       SmokeRenderer& renderer,
                                       Settings& ui)
{
    if (!ui.showWater3DView) return;

    ImGui::SetNextWindowDockID(dock_id, ImGuiCond_FirstUseEver);
    ImGui::Begin(kWinWater3D);

    DrawViewportHeader(ui, "Water 3D", WaterPressureSolverLabel3D(), ui.useWater3D ? "ACTIVE" : "IDLE");
    {
        const ImVec2 avail = ImGui::GetContentRegionAvail();
        ui.water3DViewportWidth = std::max(160.0f, avail.x);
        ui.water3DViewportHeight = std::max(160.0f, avail.y);
    }
    const int viewMode = std::clamp(ui.water3DViewMode, 0, 2);
    const int displayMode = std::clamp(ui.water3DDisplayMode, 0, 2);
    const bool sliceMode = (viewMode == 1);
    const bool showWaterOverlay = (displayMode != 1);
    const bool showParticleOverlay = (displayMode != 0);

    // Highest cell holding water in each (i, k) column, rebuilt with the
    // particle sync: an air particle below it is under water (a bubble).
    static std::vector<int> s_topWater;

    if (showParticleOverlay) {
        static int s_lastParticleSyncStepCounter = std::numeric_limits<int>::min();
        static int s_lastParticleSyncDisplayMode = -1;
        static double s_lastParticleSyncTime = -1.0;

        const double now = ImGui::GetTime();
        const bool displayModeChanged = (s_lastParticleSyncDisplayMode != displayMode);
        const bool simAdvanced = (s_lastParticleSyncStepCounter != water3D.stepCounter);
        const bool firstSync = (s_lastParticleSyncTime < 0.0);
        const double minSyncInterval = water3D.lastStats.cudaEnabled ? (1.0 / 8.0) : 0.0;
        const bool intervalElapsed = firstSync || (now - s_lastParticleSyncTime) >= minSyncInterval;

        if (displayModeChanged || (simAdvanced && intervalElapsed) || firstSync) {
            water3D.syncHostParticles();
            if (ui.water3DTwoPhase && ui.water3DShowAirParticles && ui.water3DAirSubmergedOnly) {
                water3D.syncHostVolume();
                const int tnx = water3D.nx, tny = water3D.ny, tnz = water3D.nz;
                s_topWater.assign((size_t)tnx * (size_t)tnz, -1);
                if ((long long)water3D.water.size() == (long long)tnx * tny * tnz) {
                    for (int kk = 0; kk < tnz; ++kk) {
                        for (int ii = 0; ii < tnx; ++ii) {
                            for (int jj = tny - 1; jj >= 0; --jj) {
                                if (water3D.water[(size_t)(ii + tnx * (jj + tny * kk))] > 0.5f) {
                                    s_topWater[(size_t)(ii + tnx * kk)] = jj;
                                    break;
                                }
                            }
                        }
                    }
                }
            } else {
                s_topWater.clear();
            }
            s_lastParticleSyncStepCounter = water3D.stepCounter;
            s_lastParticleSyncDisplayMode = displayMode;
            s_lastParticleSyncTime = now;
        }
    }

    int sourceW = std::max(1, renderer.width());
    int sourceH = std::max(1, renderer.height());
    if (!showWaterOverlay) {
        if (sliceMode) {
            const int axis = std::clamp(ui.water3DSliceAxis, 0, 2);
            sourceW = (axis == 2) ? std::max(1, water3D.ny) : std::max(1, water3D.nx);
            sourceH = (axis == 0) ? std::max(1, water3D.ny) : std::max(1, water3D.nz);
            // Particle-only slices have no texture behind them: draw them
            // about 800 px across instead of one pixel per cell.
            const int up = std::max(1, 800 / std::max(sourceW, sourceH));
            sourceW *= up;
            sourceH *= up;
        } else {
            sourceW = std::max(1, (int)std::round(ui.water3DViewportWidth));
            sourceH = std::max(1, (int)std::round(ui.water3DViewportHeight));
        }
    }

    const ImVec2 imageSize = FitViewportImageSize((float)sourceW, (float)sourceH, ui.viewScale);
    CenterViewportImageHorizontally(imageSize);
    const ImVec2 imagePos = ImGui::GetCursorScreenPos();
    DrawViewportCanvasBackdrop(imagePos, imageSize);
    ImGui::InvisibleButton("##Water3DCanvas", imageSize);

    const ImVec2 p0 = ImGui::GetItemRectMin();
    const ImVec2 p1 = ImGui::GetItemRectMax();
    if (showWaterOverlay) {
        ImGui::GetWindowDrawList()->AddImage((ImTextureID)(intptr_t)renderer.waterTex(), p0, p1);
    }
    const bool hovered = ImGui::IsItemHovered();
    // Viewport shortcuts (mouse over the view): the display controls sit far
    // down the inspector, these keep them one key away.
    if (hovered && !ImGui::GetIO().WantTextInput) {
        if (ImGui::IsKeyPressed(ImGuiKey_P, false)) ui.water3DDisplayMode = (std::clamp(ui.water3DDisplayMode, 0, 2) + 1) % 3;
        if (ImGui::IsKeyPressed(ImGuiKey_V, false)) {
            // surface -> slice -> volume; a slice still at index 0 starts in the middle.
            ui.water3DViewMode = (ui.water3DViewMode == 2) ? 1 : (ui.water3DViewMode == 1) ? 0 : 2;
            if (ui.water3DViewMode == 1 && ui.water3DSliceIndex == 0) {
                const int axisNow = std::clamp(ui.water3DSliceAxis, 0, 2);
                ui.water3DSliceIndex = ((axisNow == 0) ? water3D.nz : (axisNow == 1) ? water3D.ny : water3D.nx) / 2;
            }
        }
        if (ui.water3DViewMode == 1) {
            if (ImGui::IsKeyPressed(ImGuiKey_LeftBracket, true)) ui.water3DSliceIndex = std::max(0, ui.water3DSliceIndex - 1);
            if (ImGui::IsKeyPressed(ImGuiKey_RightBracket, true)) ui.water3DSliceIndex = ui.water3DSliceIndex + 1;   // clamped where it is used
        }
        if (ui.water3DTwoPhase) {
            if (ImGui::IsKeyPressed(ImGuiKey_W, false)) ui.water3DShowLiquidParticles = !ui.water3DShowLiquidParticles;
            if (ImGui::IsKeyPressed(ImGuiKey_A, false)) ui.water3DShowAirParticles = !ui.water3DShowAirParticles;
            if (ImGui::IsKeyPressed(ImGuiKey_U, false)) ui.water3DAirSubmergedOnly = !ui.water3DAirSubmergedOnly;
            if (ImGui::IsKeyPressed(ImGuiKey_B, false)) ui.water3DBrushAir = !ui.water3DBrushAir;
            if (ImGui::IsKeyPressed(ImGuiKey_G, false)) {
                ui.water3DGeyserTimeLeft = (ui.water3DGeyserTimeLeft > 0.0f) ? 0.0f : ui.water3DGeyserDuration;
            }
        }
    }

    const float domainX = std::max(1e-6f, water3D.nx * water3D.dx);
    const float domainY = std::max(1e-6f, water3D.ny * water3D.dx);
    const float domainZ = std::max(1e-6f, water3D.nz * water3D.dx);

    if (!sliceMode) {
        Handle3DNavigation(hovered,
                           ui.water3DViewYawDeg,
                           ui.water3DViewPitchDeg,
                           ui.water3DViewZoom,
                           35.0f,
                           20.0f,
                           1.15f);
    }

    // In the Water 3D view the left button always injects water: there is no
    // other LMB tool here, and the "Paint water source" toggle (default off)
    // silently swallowed clicks before.
    const bool canPaintVolume = !ui.offlineBakeRunning && hovered && ImGui::IsMouseDown(ImGuiMouseButton_Left) &&
                                !ImGui::GetIO().KeyAlt &&
                                !ImGui::IsMouseDown(ImGuiMouseButton_Right) &&
                                !ImGui::IsMouseDown(ImGuiMouseButton_Middle);
    const bool canPaintSlice = !ui.offlineBakeRunning && hovered && ImGui::IsMouseDown(ImGuiMouseButton_Left) &&
                               !ImGui::GetIO().KeyAlt;

    if (!sliceMode) {
        const Water3DPanelBox box = makeWater3DPanelBox(
            water3D.nx,
            water3D.ny,
            water3D.nz,
            std::max(1e-6f, (p1.x - p0.x) / std::max(1e-6f, p1.y - p0.y)));

        ImDrawList* dl = ImGui::GetWindowDrawList();
        dl->PushClipRect(p0, p1, true);

        const Water3DViewVec3 corners[8] = {
            Water3DViewVec3{-box.hx, -box.hy, -box.hz},
            Water3DViewVec3{ box.hx, -box.hy, -box.hz},
            Water3DViewVec3{ box.hx,  box.hy, -box.hz},
            Water3DViewVec3{-box.hx,  box.hy, -box.hz},
            Water3DViewVec3{-box.hx, -box.hy,  box.hz},
            Water3DViewVec3{ box.hx, -box.hy,  box.hz},
            Water3DViewVec3{ box.hx,  box.hy,  box.hz},
            Water3DViewVec3{-box.hx,  box.hy,  box.hz}
        };
        const int edges[12][2] = {
            {0,1},{1,2},{2,3},{3,0},
            {4,5},{5,6},{6,7},{7,4},
            {0,4},{1,5},{2,6},{3,7}
        };
        ImVec2 proj[8];
        for (int i = 0; i < 8; ++i) {
            proj[i] = projectWater3DPanelPoint(corners[i], box,
                                               ui.water3DViewYawDeg,
                                               ui.water3DViewPitchDeg,
                                               ui.water3DViewZoom,
                                               p0, p1, nullptr);
        }
        const ImU32 edgeCol = IsDarkTheme() ? IM_COL32(242, 244, 248, 208)
                                            : IM_COL32(92, 102, 114, 185);
        for (int e = 0; e < 12; ++e) {
            dl->AddLine(proj[edges[e][0]], proj[edges[e][1]], edgeCol, 1.35f);
        }

        // Water too sparse for the surface (display only, nothing in the
        // simulation reads it).  The surface view draws the display raster at
        // ui.water3DSurfaceThreshold (0.12): a sheet one cell thick needs 2.9
        // particles per cell to reach it, and the water running off a solid
        // falls at 0.3-1.  Each liquid particle the raster does not show, and
        // that no drawn water hides from the camera, is drawn as a drop: a
        // disc with the radius of the sphere holding one particle's volume
        // (0.31 cells at 8 particles per cell), never smaller than a pixel
        // (then fainter by the area ratio).  Nothing is drawn where no
        // particle is, and water the surface shows is left alone.
        ui.water3DSparseDropsShown = 0;
        ui.water3DSparseDropsFound = 0;
        ui.water3DSparseDropsMs = 0.0f;
        if (showWaterOverlay && ui.water3DSparseDrops && viewMode == 2) {
            const auto dropsStart = std::chrono::steady_clock::now();
            static std::vector<float> s_drops;
            const int kWater3DSparseDropCap = 60000;
            const float yawR = ui.water3DViewYawDeg * 3.14159265358979323846f / 180.0f;
            const float pitchR = ui.water3DViewPitchDeg * 3.14159265358979323846f / 180.0f;
            const float zoomC = std::clamp(ui.water3DViewZoom, 0.35f, 3.5f);
            const Water3DViewVec3 eyeUnit = water3DPanelLocalToUnit(
                rotateInvYawPitchWater3DView(Water3DViewVec3{0.0f, 0.0f, -box.camDist / zoomC}, yawR, pitchR), box);
            const float eye[3] = {eyeUnit.x * domainX, eyeUnit.y * domainY, eyeUnit.z * domainZ};
            ui.water3DSparseDropsFound = water3D.sparseDisplayParticles(ui.water3DSurfaceThreshold, eye, kWater3DSparseDropCap, s_drops);
            const float rLocal = water3D.particleDropRadius() / domainY * (2.0f * box.hy);
            const bool darkDrops = IsDarkTheme();
            const size_t nDrops = s_drops.size() / 3;
            for (size_t q = 0; q < nDrops; ++q) {
                const float ux = s_drops[3 * q] / domainX, uy = s_drops[3 * q + 1] / domainY, uz = s_drops[3 * q + 2] / domainZ;
                if (ux < 0.0f || ux > 1.0f || uy < 0.0f || uy > 1.0f || uz < 0.0f || uz > 1.0f) continue;
                float depth = 0.0f;
                const ImVec2 sp = projectWater3DPanelPoint(unitToWater3DPanelLocal(ux, uy, uz, box), box,
                                                           ui.water3DViewYawDeg, ui.water3DViewPitchDeg, ui.water3DViewZoom, p0, p1, &depth);
                if (depth <= 0.0f || sp.x < p0.x || sp.x > p1.x || sp.y < p0.y || sp.y > p1.y) continue;
                float rpx = rLocal * box.camDist / std::max(1e-6f, depth * box.fovScale) * 0.5f * (p1.y - p0.y);
                float alpha = 235.0f;
                if (rpx < 1.0f) { alpha *= rpx * rpx; rpx = 1.0f; }
                const ImU32 body = darkDrops ? IM_COL32(46, 115, 189, (int)alpha) : IM_COL32(117, 163, 212, (int)alpha);
                dl->AddCircleFilled(sp, rpx, body, rpx > 4.0f ? 12 : 8);
                if (rpx >= 2.5f) {
                    const ImU32 light = darkDrops ? IM_COL32(115, 173, 242, (int)(0.8f * alpha)) : IM_COL32(204, 230, 255, (int)(0.8f * alpha));
                    dl->AddCircleFilled(ImVec2(sp.x - 0.30f * rpx, sp.y - 0.30f * rpx), 0.35f * rpx, light, 8);
                }
                ++ui.water3DSparseDropsShown;
            }
            ui.water3DSparseDropsMs = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - dropsStart).count();
        }

        if (showParticleOverlay && !water3D.particles.empty()) {
            const size_t maxDraw = (size_t)std::clamp(ui.water3DParticleDrawCount, 2000, 100000);
            const size_t n = water3D.particles.size();
            // Two-phase: each phase is sampled by its own count, so a few
            // thousand bubble particles among millions of others still show.
            const bool twoPhaseDraw = ui.water3DTwoPhase;
            const bool drawLiquid = !twoPhaseDraw || ui.water3DShowLiquidParticles;
            const bool drawAir = twoPhaseDraw && ui.water3DShowAirParticles;
            const bool submergedOnly = twoPhaseDraw && ui.water3DAirSubmergedOnly
                                     && (long long)s_topWater.size() == (long long)water3D.nx * water3D.nz;
            const auto& stp = water3D.stats();
            const size_t liquidCount = twoPhaseDraw ? (size_t)std::max(0, stp.liquidParticleCount) : n;
            const size_t airCount = twoPhaseDraw ? (size_t)std::max(0, stp.airParticleCount) : 0;
            const float invDxP = 1.0f / std::max(1.0e-6f, water3D.dx);

            auto drawOne = [&](const MACWater3D::Particle& p, bool isAir, bool bubble) -> bool {
                const float ux = p.x / domainX;
                const float uy = p.y / domainY;
                const float uz = p.z / domainZ;
                if (ux < 0.0f || ux > 1.0f || uy < 0.0f || uy > 1.0f || uz < 0.0f || uz > 1.0f) return false;

                float depth = 0.0f;
                const ImVec2 sp = projectWater3DPanelPoint(
                    unitToWater3DPanelLocal(ux, uy, uz, box),
                    box,
                    ui.water3DViewYawDeg,
                    ui.water3DViewPitchDeg,
                    ui.water3DViewZoom,
                    p0, p1,
                    &depth);
                if (depth <= 0.0f) return false;
                if (sp.x < p0.x || sp.x > p1.x || sp.y < p0.y || sp.y > p1.y) return false;

                const float radiusPx = std::clamp(3.0f / (0.35f + depth), 1.2f, 3.0f);
                const float alpha = std::clamp(255.0f * (1.2f / (0.4f + depth)), 60.0f, 210.0f);
                // Liquid yellow, air white; bubbles (air under water) larger and opaque.
                const ImU32 col = isAir
                    ? (bubble ? IM_COL32(255, 255, 255, 235) : IM_COL32(240, 244, 255, (int)alpha))
                    : IM_COL32(255, 245, 120, (int)alpha);
                const float r = isAir ? (bubble ? 1.25f * radiusPx : 0.85f * radiusPx) : radiusPx;
                dl->AddCircleFilled(sp, r, col, 8);
                return true;
            };

            // Jittered stride: the particles arrive sorted by cell, so a fixed
            // stride samples a regular sub-lattice and draws moire stripes.
            // The step is pseudo-random with the same mean and depends only on
            // the index, so the sample stays put from frame to frame.
            auto nextStep = [](size_t k, size_t stride) -> size_t {
                if (stride <= 1) return 1;
                uint32_t h = (uint32_t)k * 2654435761u;
                h ^= h >> 15; h *= 2246822519u; h ^= h >> 13;
                return 1 + (size_t)(h % (uint32_t)(2 * stride - 1));
            };

            if (drawLiquid && liquidCount > 0) {
                const size_t stride = std::max<size_t>(1, liquidCount / maxDraw);
                for (size_t k = 0; k < n; k += nextStep(k, stride)) {
                    const auto& p = water3D.particles[k];
                    if (p.phase == MACWater3D::kPhaseAir) continue;
                    drawOne(p, false, false);
                }
            }
            if (drawAir && airCount > 0) {
                // Under-water filter: look at up to ~400 k air particles and draw
                // at most maxDraw of those that have water above them.
                const size_t stride = submergedOnly ? std::max<size_t>(1, airCount / 400000)
                                                    : std::max<size_t>(1, airCount / maxDraw);
                size_t drawn = 0;
                for (size_t k = 0; k < n && drawn < maxDraw; k += nextStep(k, stride)) {
                    const auto& p = water3D.particles[k];
                    if (p.phase != MACWater3D::kPhaseAir) continue;
                    if (submergedOnly) {
                        const int ci = std::clamp((int)(p.x * invDxP), 0, water3D.nx - 1);
                        const int ck = std::clamp((int)(p.z * invDxP), 0, water3D.nz - 1);
                        if ((int)(p.y * invDxP) >= s_topWater[(size_t)(ci + water3D.nx * ck)]) continue;
                    }
                    if (drawOne(p, true, submergedOnly)) ++drawn;
                }
            }
        }

        dl->PopClipRect();

        if (canPaintVolume) {
            Water3DViewVec3 rayOrigin{};
            Water3DViewVec3 rayDir{};
            if (makeWater3DPanelRay(ImGui::GetMousePos(), p0, p1, box,
                                    ui.water3DViewYawDeg,
                                    ui.water3DViewPitchDeg,
                                    ui.water3DViewZoom,
                                    rayOrigin, rayDir)) {
                float tmin = 0.0f;
                float tmax = 0.0f;
                if (intersectWater3DPanelBox(rayOrigin, rayDir, box, tmin, tmax)) {
                    const float depth01 = std::clamp(ui.water3DSourceDepth, 0.0f, 1.0f);
                    const float t = std::max(0.0f, tmin) + depth01 * std::max(0.0f, tmax - std::max(0.0f, tmin));
                    const Water3DViewVec3 hitLocal = rayOrigin + rayDir * t;
                    const Water3DViewVec3 hitUnit = water3DPanelLocalToUnit(hitLocal, box);

                    MACWater3D::Vec3 center{};
                    center.x = std::clamp(hitUnit.x, 0.0f, 1.0f) * domainX;
                    center.y = std::clamp(hitUnit.y, 0.0f, 1.0f) * domainY;
                    center.z = std::clamp(hitUnit.z, 0.0f, 1.0f) * domainZ;

                    const float sourceScale = std::min({domainX, domainY, domainZ});
                    const float radius = std::max(water3D.dx, ui.brushRadius * sourceScale);
                    const MACWater3D::Vec3 velocity{ui.water3DSourceVelX, ui.water3DSourceVelY, ui.water3DSourceVelZ};
                    if (ui.water3DBrushAir && ui.water3DTwoPhase) {
                        if (ui.water3DAirBrushRate <= 0.0f || ui.water3DAirBrushTimer <= 0.0f) {
                            water3D.addAirSourceSphere(center, radius, velocity);
                            ui.water3DAirBrushTimer = (ui.water3DAirBrushRate > 0.0f) ? 1.0f / ui.water3DAirBrushRate : 0.0f;
                        }
                    } else {
                        water3D.addWaterSourceSphere(center, radius, velocity);
                    }
                }
            }
        }
    } else {
        if (showParticleOverlay && !water3D.particles.empty()) {
            ImDrawList* dl = ImGui::GetWindowDrawList();
            dl->PushClipRect(p0, p1, true);
            const float w = p1.x - p0.x;
            const float h = p1.y - p0.y;
            const int axis = std::clamp(ui.water3DSliceAxis, 0, 2);
            const int maxSlice = (axis == 0)
                ? std::max(0, water3D.nz - 1)
                : (axis == 1)
                    ? std::max(0, water3D.ny - 1)
                    : std::max(0, water3D.nx - 1);
            const int sliceIndex = std::clamp(ui.water3DSliceIndex, 0, maxSlice);
            const float sliceCoord = (sliceIndex + 0.5f) * water3D.dx;
            const float sliceHalfThickness = 0.75f * water3D.dx;
            const size_t maxDraw = (size_t)std::clamp(ui.water3DParticleDrawCount, 2000, 100000);
            const size_t n = water3D.particles.size();
            const bool twoPhaseDraw = ui.water3DTwoPhase;
            const bool drawLiquid = !twoPhaseDraw || ui.water3DShowLiquidParticles;
            const bool drawAir = twoPhaseDraw && ui.water3DShowAirParticles;
            // The cross-section shows all the selected air (the under-water
            // filter is for the 3D views, where the air above hides the pool).
            // The slice holds about 1.5 cells of the box: scan up to ~2 M
            // particles and draw those that fall into it.
            const size_t stride = std::max<size_t>(1, n / 2000000);
            const float radiusPx = std::max(1.5f, 0.30f * ui.viewScale);
            size_t drawn = 0;
            // Particles expected in the slice; above the draw budget they are
            // thinned evenly by a hash of the index (a hard stop cut the rows
            // that come last in the cell order).
            const float depthSpan = (axis == 0) ? domainZ : (axis == 1) ? domainY : domainX;
            const double expectedInSlice = ((double)n / (double)stride) * (2.0 * sliceHalfThickness / std::max(1e-6f, depthSpan));
            const uint32_t keep16 = (expectedInSlice > (double)maxDraw)
                ? (uint32_t)(65536.0 * (double)maxDraw / expectedInSlice) : 65536u;

            for (size_t k = 0; k < n && drawn < 3 * maxDraw; k += stride) {
                const auto& p = water3D.particles[k];
                const bool isAir = (p.phase == MACWater3D::kPhaseAir);
                if (isAir ? !drawAir : !drawLiquid) continue;
                float px = 0.0f;
                float py = 0.0f;
                float sliceDist = 0.0f;
                if (axis == 0) {
                    px = p.x / domainX;
                    py = p.y / domainY;
                    sliceDist = std::fabs(p.z - sliceCoord);
                } else if (axis == 1) {
                    px = p.x / domainX;
                    py = p.z / domainZ;
                    sliceDist = std::fabs(p.y - sliceCoord);
                } else {
                    px = p.y / domainY;
                    py = p.z / domainZ;
                    sliceDist = std::fabs(p.x - sliceCoord);
                }
                if (sliceDist > sliceHalfThickness) continue;
                if (px < 0.0f || px > 1.0f || py < 0.0f || py > 1.0f) continue;
                if (keep16 < 65536u) {
                    uint32_t h = (uint32_t)k * 2654435761u;
                    h ^= h >> 15; h *= 2246822519u; h ^= h >> 13;
                    if ((h & 0xFFFFu) >= keep16) continue;
                }

                const float sx = p0.x + px * w;
                const float sy = p1.y - py * h;
                const float alpha = std::clamp(255.0f * (1.0f - sliceDist / std::max(1e-6f, sliceHalfThickness)), 40.0f, 220.0f);
                const ImU32 col = isAir
                    ? IM_COL32(240, 244, 255, (int)alpha)
                    : IM_COL32(255, 245, 120, (int)alpha);
                dl->AddCircleFilled(ImVec2(sx, sy), isAir ? 0.85f * radiusPx : radiusPx, col, 8);
                ++drawn;
            }
            dl->PopClipRect();
        }

        if (canPaintSlice) {
            const ImVec2 m = ImGui::GetMousePos();
            const float u = (m.x - p0.x) / std::max(1e-6f, (p1.x - p0.x));
            const float v = (m.y - p0.y) / std::max(1e-6f, (p1.y - p0.y));
            const float nu = std::clamp(u, 0.0f, 1.0f);
            const float nv = std::clamp(1.0f - v, 0.0f, 1.0f);

            const int axis = std::clamp(ui.water3DSliceAxis, 0, 2);
            const int maxSlice = (axis == 0)
                ? std::max(0, water3D.nz - 1)
                : (axis == 1)
                    ? std::max(0, water3D.ny - 1)
                    : std::max(0, water3D.nx - 1);
            const int sliceIndex = std::clamp(ui.water3DSliceIndex, 0, maxSlice);
            const float sliceCoord = (sliceIndex + 0.5f) * water3D.dx;

            MACWater3D::Vec3 center{};
            if (axis == 0) {
                center.x = nu * domainX;
                center.y = nv * domainY;
                center.z = sliceCoord;
            } else if (axis == 1) {
                center.x = nu * domainX;
                center.y = sliceCoord;
                center.z = nv * domainZ;
            } else {
                center.x = sliceCoord;
                center.y = nu * domainY;
                center.z = nv * domainZ;
            }

            const float sourceScale = std::min({domainX, domainY, domainZ});
            const float radius = std::max(water3D.dx, ui.brushRadius * sourceScale);
            const MACWater3D::Vec3 velocity{ui.water3DSourceVelX, ui.water3DSourceVelY, ui.water3DSourceVelZ};
            if (ui.water3DBrushAir && ui.water3DTwoPhase) {
                if (ui.water3DAirBrushRate <= 0.0f || ui.water3DAirBrushTimer <= 0.0f) {
                    water3D.addAirSourceSphere(center, radius, velocity);
                    ui.water3DAirBrushTimer = (ui.water3DAirBrushRate > 0.0f) ? 1.0f / ui.water3DAirBrushRate : 0.0f;
                }
            } else {
                water3D.addWaterSourceSphere(center, radius, velocity);
            }
        }
    }

    // Slice probe (plan row 3): the field under the mouse in SI units, read
    // from the host copy the slice view synced this frame.
    if (sliceMode && hovered) {
        const ImVec2 m = ImGui::GetMousePos();
        const float pu = std::clamp((m.x - p0.x) / std::max(1e-6f, (p1.x - p0.x)), 0.0f, 0.9999f);
        const float pv = std::clamp(1.0f - (m.y - p0.y) / std::max(1e-6f, (p1.y - p0.y)), 0.0f, 0.9999f);
        const int axis = std::clamp(ui.water3DSliceAxis, 0, 2);
        const int maxSlice = (axis == 0) ? water3D.nz - 1 : (axis == 1) ? water3D.ny - 1 : water3D.nx - 1;
        const int sl = std::clamp(ui.water3DSliceIndex, 0, std::max(0, maxSlice));
        int ci = 0, cj = 0, ck = 0;
        if (axis == 0) { ci = (int)(pu * water3D.nx); cj = (int)(pv * water3D.ny); ck = sl; }
        else if (axis == 1) { ci = (int)(pu * water3D.nx); cj = sl; ck = (int)(pv * water3D.nz); }
        else { ci = sl; cj = (int)(pu * water3D.ny); ck = (int)(pv * water3D.nz); }
        const std::size_t cells = (std::size_t)water3D.nx * water3D.ny * water3D.nz;
        const std::size_t id = (std::size_t)ci + (std::size_t)water3D.nx * ((std::size_t)cj + (std::size_t)water3D.ny * (std::size_t)ck);
        const MACWater3D::Vec3 o = water3D.tankOrigin();
        const float x = (ci + 0.5f) * water3D.dx - o.x, y = (cj + 0.5f) * water3D.dx - o.y, z = (ck + 0.5f) * water3D.dx - o.z;
        const std::vector<float>* field = nullptr;
        const char* unit = "";
        const char* name = "";
        float scale = 1.0f;
        switch (std::clamp(ui.water3DDebugField, 0, 4)) {
            case 0: field = &water3D.water; name = "liquid fraction"; unit = ""; break;
            case 1: field = &water3D.pressure; name = "pressure"; unit = " Pa"; scale = water3D.pressureToPascal(); break;
            case 2: field = &water3D.divergence; name = "divergence"; unit = " 1/s"; break;
            case 3: field = &water3D.speed; name = "speed"; unit = " m/s"; break;
            default: field = &water3D.phi; name = "level set"; unit = " m"; break;
        }
        const bool inSolid = id < water3D.solid.size() && water3D.solid[id] != 0;
        if (field != nullptr && field->size() == cells && id < cells) {
            ImGui::TextDisabled("Probe cell (%d, %d, %d) at (%.4g, %.4g, %.4g) m (tank coordinates): %s %.5g%s%s",
                                ci, cj, ck, x, y, z, name, scale * (*field)[id], unit, inSolid ? " (solid)" : "");
        } else {
            ImGui::TextDisabled("Probe cell (%d, %d, %d) at (%.4g, %.4g, %.4g) m (tank coordinates): no host copy of the field yet",
                                ci, cj, ck, x, y, z);
        }
    }

    if (ui.showViewportHints) {
        if (sliceMode) {
            ImGui::TextDisabled("Slice paint: LMB inject | switch slice axis/index in Inspector.");
        } else {
            ImGui::TextDisabled("MMB/RMB/Alt+LMB orbit | wheel or Alt+RMB zoom | double-click MMB reset | LMB inject.");
        }
        static const char* kDisplayNames[] = { "surface", "particles", "surface + particles" };
        static const char* kViewNames[] = { "volume", "slice", "surface" };
        const char* displayName = kDisplayNames[std::clamp(ui.water3DDisplayMode, 0, 2)];
        ImGui::TextDisabled("Keys (mouse over the view): V view [%s]%s", kViewNames[std::clamp(ui.water3DViewMode, 0, 2)],
                            sliceMode ? " | [ and ] move the slice" : "");
        if (ui.water3DTwoPhase) {
            ImGui::TextDisabled("P display [%s] | W water particles [%s] | A air particles [%s] | "
                                "U air under water only [%s] | B brush [%s] | G geyser",
                                displayName,
                                ui.water3DShowLiquidParticles ? "on" : "off",
                                ui.water3DShowAirParticles ? "on" : "off",
                                ui.water3DAirSubmergedOnly ? "on" : "off",
                                ui.water3DBrushAir ? "air" : "water");
        } else {
            ImGui::TextDisabled("P display [%s]", displayName);
        }
    }

    ImGui::End();
}

// Combined view now shows the real coupled sim (smoke + water)
void drawCombinedView(MACCoupledSim& coupled,
                             SmokeRenderer& coupledRenderer,
                             ImGuiID dock_id,
                             Settings& ui,
                             int NX, int NY)
{
    if (!ui.showCombinedView) return;

    ImGui::SetNextWindowDockID(dock_id, ImGuiCond_FirstUseEver);
    ImGui::Begin(kWinCombined);

    DrawViewportHeader(ui, "Coupled", "Smoke + water composite workspace", g_pipeMode ? "PIPE" : "LIVE");

    const ImVec2 size = FitViewportImageSize((float)NX, (float)NY, ui.viewScale);
    CenterViewportImageHorizontally(size);
    const float scale = size.x / std::max(1.0f, float(NX));
    const ImVec2 imagePos = ImGui::GetCursorScreenPos();
    DrawViewportCanvasBackdrop(imagePos, size);

    // Draw smoke from coupled sim
    ImGui::Image((ImTextureID)(intptr_t)coupledRenderer.smokeTex(), size);

    // Remember rect for overlays
    ImVec2 p0 = ImGui::GetItemRectMin();
    ImVec2 p1 = ImGui::GetItemRectMax();

    // Overlay water from coupled sim with alpha
    ImGui::SetCursorScreenPos(p0);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    ImU32 tint = ImGui::GetColorU32(ImVec4(1.0f, 1.0f, 1.0f, ui.combinedWaterAlpha));
    dl->AddImage((ImTextureID)(intptr_t)coupledRenderer.waterTex(),
                p0, p1,
                ImVec2(0.0f, 0.0f), ImVec2(1.0f, 1.0f),
                tint);

    // Optional overlay of particles from coupled sim:
    if (ui.combinedShowParticles && !coupled.particles.empty()) {
        const float w = p1.x - p0.x;
        const float h = p1.y - p0.y;
        const float domainX = std::max(1e-6f, coupled.nx * coupled.dx);
        const float domainY = std::max(1e-6f, coupled.ny * coupled.dx);

        const size_t maxDraw = 8000;
        const size_t n = coupled.particles.size();
        const size_t stride = std::max<size_t>(1, n / maxDraw);

        const float radiusPx = std::max(2.0f, 0.35f * scale);
        const ImU32 col = IM_COL32(255, 245, 120, 230);

        dl->PushClipRect(p0, p1, true);
        for (size_t k = 0; k < n; k += stride) {
            const auto& p = coupled.particles[k];
            const float px = p.x / domainX;
            const float py = p.y / domainY;
            if (px < 0.0f || px > 1.0f || py < 0.0f || py > 1.0f) continue;

            const float sx = p0.x + px * w;
            const float sy = p1.y - py * h;
            dl->AddCircleFilled(ImVec2(sx, sy), radiusPx, col, 8);
        }
        dl->PopClipRect();
    }

    const bool hovered = ImGui::IsItemHovered();

    // Pipe polyline overlay
    if (coupled.pipe.x.size() >= 2) {
        for (size_t k = 0; k + 1 < coupled.pipe.x.size(); ++k) {
            ImVec2 a(p0.x + coupled.pipe.x[k]   * (p1.x - p0.x),
                    p0.y + (1.0f - coupled.pipe.y[k])   * (p1.y - p0.y));
            ImVec2 b(p0.x + coupled.pipe.x[k+1] * (p1.x - p0.x),
                    p0.y + (1.0f - coupled.pipe.y[k+1]) * (p1.y - p0.y));
            dl->AddLine(a, b, IM_COL32(225, 64, 72, 220), 2.0f);
        }
    }

    // PIPE EDIT
    if (!ui.offlineBakeRunning && hovered && g_pipeMode && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
        ImVec2 m = ImGui::GetMousePos();
        float u = (m.x - p0.x) / (p1.x - p0.x);
        float v = (m.y - p0.y) / (p1.y - p0.y);
        float sx = u;
        float sy = 1.0f - v;
        if (sx >= 0 && sx <= 1 && sy >= 0 && sy <= 1) {
            coupled.pipe.x.push_back(sx);
            coupled.pipe.y.push_back(sy);
            coupled.rebuildSolidsFromPipe(false);
            coupled.invalidatePressureMatrix();
            coupled.enforceBoundaries();
        }
    }

    // SOLID PAINT/ERASE (Combined)
    if (!g_pipeMode) {
        if (!ui.offlineBakeRunning && hovered && ui.paintSolid && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            ImVec2 m = ImGui::GetMousePos();
            float u = (m.x - p0.x) / (p1.x - p0.x);
            float v = (m.y - p0.y) / (p1.y - p0.y);
            float sx = u;
            float sy = 1.0f - v;

            if (sx >= 0 && sx <= 1 && sy >= 0 && sy <= 1) {
                if (!ui.eraseSolid) {
                    if (ui.circleMode) {
                        coupled.addSolidCircle(sx, sy, ui.brushRadius);
                    } else {
                        float hs = ui.rectHalfSize;
                        for (float yy = sy-hs; yy <= sy+hs; yy += coupled.dx) {
                            for (float xx = sx-hs; xx <= sx+hs; xx += coupled.dx) {
                                coupled.addSolidCircle(xx, yy, coupled.dx*0.75f);
                            }
                        }
                    }
                } else {
                    coupled.eraseSolidCircle(sx, sy, ui.brushRadius);

                    // also clear coupled scalars in the erased region
                    int ci = (int)(sx * coupled.nx);
                    int cj = (int)(sy * coupled.ny);
                    int rad = std::max(1, (int)(ui.brushRadius / coupled.dx));
                    for (int y = cj-rad; y <= cj+rad; ++y) {
                        for (int x = ci-rad; x <= ci+rad; ++x) {
                            if (x < 0 || x >= coupled.nx || y < 0 || y >= coupled.ny) continue;
                            float dx = (x + 0.5f) / coupled.nx - sx;
                            float dy = (y + 0.5f) / coupled.ny - sy;
                            if (dx*dx + dy*dy <= ui.brushRadius*ui.brushRadius) {
                                const int id = coupled.idxP(x,y);
                                coupled.smoke[(size_t)id] = 0.0f;
                                coupled.temp [(size_t)id] = 0.0f;
                                coupled.age  [(size_t)id] = 0.0f;
                            }
                        }
                    }
                }

                coupled.enforceBoundaries();
            }
        }
    }

    // WATER PAINT (Combined)
    if (!ui.offlineBakeRunning && hovered && ui.paintWater && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
        ImVec2 m = ImGui::GetMousePos();
        float u = (m.x - p0.x) / (p1.x - p0.x);
        float v = (m.y - p0.y) / (p1.y - p0.y);

        const float domainX = coupled.nx * coupled.dx;
        const float domainY = coupled.ny * coupled.dx;
        const float scaleW  = std::min(domainX, domainY);

        float sx = u * domainX;
        float sy = (1.0f - v) * domainY;
        float radius  = ui.brushRadius * scaleW;
        float rectHalf = ui.rectHalfSize * scaleW;

        if (sx >= 0.0f && sx <= domainX && sy >= 0.0f && sy <= domainY) {
            if (ui.circleMode) {
                coupled.addWaterSource(sx, sy, radius, ui.waterAmount);
            } else {
                float hs = rectHalf;
                for (float yy = sy - hs; yy <= sy + hs; yy += coupled.dx) {
                    for (float xx = sx - hs; xx <= sx + hs; xx += coupled.dx) {
                        coupled.addWaterSource(xx, yy, coupled.dx*0.75f, ui.waterAmount);
                    }
                }
            }
        }
    }

    if (ui.showViewportHints) {
        ImGui::TextDisabled(g_pipeMode
            ? "Pipe edit: LMB place points on the coupled viewport."
            : "LMB paint solids or water depending on active tool. Use Inspector to switch modes.");
    }

    ImGui::End();
}

} // namespace UI
