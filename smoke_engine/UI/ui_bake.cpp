// Bake window: the offline bake (a fixed-step job that saves numbered frames, a units record for Water 3D and
// optionally a video).  It lived at the bottom of the Settings window until 2026-11-12.

#include "ui_internal.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace UI {

namespace {

static void DrawCameraAnglePreview(float& yawDeg,
                                   float& pitchDeg,
                                   float sourceX01,
                                   float sourceY01,
                                   float sourceZ01,
                                   float sourceRadius01,
                                   const char* label,
                                   float size = 140.0f) {
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    const ImVec2 end(origin.x + size, origin.y + size);
    const ImVec2 center(origin.x + size * 0.5f, origin.y + size * 0.5f);

    ImGui::InvisibleButton("##camAnglePreview", ImVec2(size, size));
    const bool hovered = ImGui::IsItemHovered();
    const bool dragging = ImGui::IsItemActive() && ImGui::IsMouseDragging(ImGuiMouseButton_Left, 0.0f);

    if (dragging) {
        const ImVec2 d = ImGui::GetIO().MouseDelta;
        const float speed = ImGui::GetIO().KeyShift ? 0.68f : 0.36f;
        yawDeg   += d.x * speed;
        pitchDeg  = std::clamp(pitchDeg - d.y * speed, -89.0f, 89.0f);
        if (yawDeg > 180.0f)  yawDeg -= 360.0f;
        if (yawDeg < -180.0f) yawDeg += 360.0f;
        ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    } else if (hovered) {
        ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    }

    dl->AddRectFilled(origin, end, ImGui::GetColorU32(ImGuiCol_FrameBg), 4.0f);
    dl->AddRect(origin, end,
                hovered ? ImGui::GetColorU32(ImGuiCol_BorderShadow) : ImGui::GetColorU32(ImGuiCol_Border),
                4.0f);

    const float yaw   = yawDeg   * 3.14159265f / 180.0f;
    const float pitch = pitchDeg * 3.14159265f / 180.0f;
    const float cY = std::cos(yaw),   sY = std::sin(yaw);
    const float cP = std::cos(pitch), sP = std::sin(pitch);
    const float scale = size * 0.26f;

    auto project = [&](float x, float y, float z, ImVec2& p, float& depth) {
        const float x1 =  cY * x + sY * z;
        const float z1 = -sY * x + cY * z;
        const float ry =  cP * y - sP * z1;
        const float rz =  sP * y + cP * z1;
        p = ImVec2(center.x + x1 * scale, center.y - ry * scale);
        depth = rz;
    };

    static const float V[8][3] = {
        {-1,-1,-1}, {+1,-1,-1}, {+1,+1,-1}, {-1,+1,-1},
        {-1,-1,+1}, {+1,-1,+1}, {+1,+1,+1}, {-1,+1,+1},
    };
    ImVec2 P[8];
    float  Z[8];
    for (int i = 0; i < 8; ++i) project(V[i][0], V[i][1], V[i][2], P[i], Z[i]);

    dl->AddQuadFilled(P[0], P[1], P[5], P[4], IM_COL32(120, 150, 200, 40));

    static const int E[12][2] = {
        {0,1},{1,2},{2,3},{3,0},
        {4,5},{5,6},{6,7},{7,4},
        {0,4},{1,5},{2,6},{3,7},
    };
    const ImU32 edgeNear = IM_COL32(230, 210, 120, 255);
    const ImU32 edgeFar  = IM_COL32(130, 130, 150, 110);
    for (int i = 0; i < 12; ++i) {
        const int a = E[i][0], b = E[i][1];
        const bool isNear = 0.5f * (Z[a] + Z[b]) >= 0.0f;
        dl->AddLine(P[a], P[b], isNear ? edgeNear : edgeFar, isNear ? 2.0f : 1.0f);
    }

    const float sx = std::clamp(sourceX01, 0.0f, 1.0f) * 2.0f - 1.0f;
    const float sy = std::clamp(sourceY01, 0.0f, 1.0f) * 2.0f - 1.0f;
    const float sz = std::clamp(sourceZ01, 0.0f, 1.0f) * 2.0f - 1.0f;
    ImVec2 sp; float sDepth;
    project(sx, sy, sz, sp, sDepth);
    const float r = std::max(2.0f, std::clamp(sourceRadius01, 0.001f, 0.5f) * 2.0f * scale);
    const ImU32 srcFillCol = (sDepth >= 0.0f)
        ? IM_COL32(90, 220, 140, 180)
        : IM_COL32(90, 220, 140, 80);
    const ImU32 srcRingCol = (sDepth >= 0.0f)
        ? IM_COL32(40, 255, 160, 255)
        : IM_COL32(40, 255, 160, 140);
    dl->AddCircleFilled(sp, r, srcFillCol, 24);
    dl->AddCircle(sp, r, srcRingCol, 24, 1.5f);
    dl->AddCircleFilled(sp, 2.5f, srcRingCol);

    const float camDist = 2.2f;
    const float camWx = sY * cP * camDist;
    const float camWy = -sP * camDist;
    const float camWz = cY * cP * camDist;
    ImVec2 camP; float camZ;
    project(camWx, camWy, camWz, camP, camZ);
    dl->AddLine(camP, center, IM_COL32(230, 90, 90, 180), 1.5f);
    dl->AddCircleFilled(camP, 4.0f, IM_COL32(230, 90, 90, 255));

    char buf[96];
    std::snprintf(buf, sizeof(buf), "%s  yaw %.0f  pitch %.0f", label ? label : "", yawDeg, pitchDeg);
    dl->AddText(ImVec2(origin.x + 6.0f, origin.y + size - ImGui::GetTextLineHeight() - 4.0f),
                ImGui::GetColorU32(ImGuiCol_Text), buf);
}

} // namespace

void DrawBakeWindow(Frame& f)
{
    Settings& ui = f.ui;
    Actions& actions = f.actions;
    const MACWater3D& water3D = f.water3D;

    // VIZIOR_SETTINGS=bake|bakedt|bakestatus opens this window at start-up, at the top, scrolled to the
    // fixed step or to the status line (headless frame grabs; the names are from the time the bake was a
    // part of the Settings window).
    static const int s_envSection = [] {
        const char* v = std::getenv("VIZIOR_SETTINGS");
        if (v == nullptr) return 0;
        if (std::strcmp(v, "bake") == 0) return 2;
        if (std::strcmp(v, "bakedt") == 0) return 3;
        if (std::strcmp(v, "bakestatus") == 0) return 4;
        return 0;
    }();
    static bool s_envOpened = false;
    if (s_envSection != 0 && !s_envOpened) {
        s_envOpened = true;
        g_showBakeWindow = true;
        g_focusBakeWindow = true;
    }
    const bool envScroll = (s_envSection != 0) && !UiTestActive() && ImGui::GetTime() < 2.5;
    if (envScroll) g_focusBakeWindow = true;   // keeps its tab in front while the layout settles

    if (!g_showBakeWindow) return;

    ImGui::SetNextWindowDockID(dock_id, ImGuiCond_FirstUseEver);
    if (g_focusBakeWindow) {
        ImGui::SetNextWindowFocus();
        g_focusBakeWindow = false;
    }
    if (!ImGui::Begin(kWinBake, &g_showBakeWindow)) {
        ImGui::End();
        return;
    }
    SetControlContext("Bake", "", "");
    ApplyScrollPage("bake");

    if (envScroll && s_envSection == 2) ImGui::SetScrollHereY(0.0f);
    Readout("Runs a job without the live view, saves numbered frames and, for Water 3D, units.txt with every parameter in SI units.");

    Group("What to bake");
    // Three ways to start; "the workspace as set up" exists for Water 3D.
    //   ui.offlineBakeUseCurrentState           -> the live simulation as it is now (the active workspace)
    //   else ui.offlineBakeAsSetUp and Water 3D  -> a second solver started from the Inspector's settings
    //   else                                     -> the procedural test scene (sphere source, fixed step)
    static const char* const offlineWorkspaceItems[] = { "Smoke 2D", "Water 2D", "Smoke 3D", "Water 3D", "Coupled" };
    ui.offlineBakeWorkspace = std::clamp(ui.offlineBakeWorkspace, (int)kWorkspaceSmoke2D, (int)kWorkspaceCoupled);
    ImGui::BeginDisabled(ui.offlineBakeRunning || ui.offlineBakeUseCurrentState);
    {
        int shownWs = ui.offlineBakeUseCurrentState ? std::clamp(ui.activeWorkspace, (int)kWorkspaceSmoke2D, (int)kWorkspaceCoupled) : ui.offlineBakeWorkspace;
        if (RowCombo("Workspace##bake", &shownWs, offlineWorkspaceItems, 5) && !ui.offlineBakeUseCurrentState) {
            ui.offlineBakeWorkspace = shownWs;
            ui.offlineBakeWorkspaceAuto = false;   // picked here: kept until the tick below is set again
        }
    }
    ImGui::EndDisabled();
    Help(Kind::Setup, "ui.offlineBakeWorkspace", "The solver that is baked, with that workspace's settings from the Inspector. It is the active workspace until another one is picked here. With \"The live simulation\" below it is always the active workspace.");
    ImGui::BeginDisabled(ui.offlineBakeRunning || ui.offlineBakeUseCurrentState);
    Check("Follow the active workspace", &ui.offlineBakeWorkspaceAuto);
    ImGui::EndDisabled();
    Help(Kind::Setup, "ui.offlineBakeWorkspaceAuto", "On (default): the bake is of the workspace that is in front, also when it is switched while this window is open. Picking a workspace in the list above takes the tick off and keeps that choice; set the tick to go back.");
    const int bakeWs = ui.offlineBakeUseCurrentState
        ? std::clamp(ui.activeWorkspace, (int)kWorkspaceSmoke2D, (int)kWorkspaceCoupled)
        : std::clamp(ui.offlineBakeWorkspace, (int)kWorkspaceSmoke2D, (int)kWorkspaceCoupled);
    const bool canSetUp = (ui.offlineBakeWorkspace == kWorkspaceWater3D);
    {
        static const char* const startItems3[] = { "The workspace as set up", "A procedural test scene", "The live simulation as it is now" };
        static const char* const startItems2[] = { "A procedural test scene", "The live simulation as it is now" };
        ImGui::BeginDisabled(ui.offlineBakeRunning);
        if (canSetUp || ui.offlineBakeUseCurrentState) {
            // Water 3D (or live, whose workspace is the active one): all three.
            int start = ui.offlineBakeUseCurrentState ? 2 : (ui.offlineBakeAsSetUp && canSetUp ? 0 : 1);
            if (RowCombo("Start from##bake", &start, startItems3, 3)) {
                ui.offlineBakeUseCurrentState = (start == 2);
                if (start != 2) ui.offlineBakeAsSetUp = (start == 0);
            }
        } else {
            int start = 0;
            if (RowCombo("Start from##bake", &start, startItems2, 2)) ui.offlineBakeUseCurrentState = (start == 1);
        }
        ImGui::EndDisabled();
        Help(Kind::Setup, "ui.offlineBakeAsSetUp, ui.offlineBakeUseCurrentState (VIZIOR_BAKE_MODE=setup|hidden|live)",
             "The workspace as set up (Water 3D): a second solver is started from the Inspector's settings exactly like the live one: start scene, tank "
             "and grid, fluid, two-phase air, open or closed top, the nozzle emitter, a running geyser. It advances with the solver's own time step rule "
             "(Vizior Hub: CFL, largest step) and a frame is taken at exact multiples of the time per frame. The live simulation is paused and not touched. "
             "A procedural test scene: the older bake: an empty closed box with a sphere source that is topped up every step, a fixed step. "
             "The live simulation as it is now: the bake continues the live solver from its current state with a fixed step.");
    }
    const bool asSetUp = !ui.offlineBakeUseCurrentState && ui.offlineBakeAsSetUp && bakeWs == kWorkspaceWater3D;
    if (bakeWs == kWorkspaceSmoke3D) {
        KeyValue("Bake grid", "%d x %d x %d cells", ui.smoke3DNX, ui.smoke3DNY, ui.smoke3DNZ);
        Readout("The grid of Smoke 3D; change it in the Inspector, Scene tab.");
    } else if (bakeWs == kWorkspaceWater3D) {
        if (ui.offlineBakeUseCurrentState) {
            KeyValue("Bake grid", "%d x %d x %d cells", water3D.nx, water3D.ny, water3D.nz);
            KeyValue("Cell size", "%.4g mm", 1000.0f * water3D.dx);
            Readout("The running Water 3D simulation.");
        } else {
            KeyValue("Bake grid", "%d x %d x %d cells", ui.water3DNX, ui.water3DNY, ui.water3DNZ);
            KeyValue("Cell size", "%.4g mm", 1000.0f * Water3DPendingCellSize(ui));
            KeyValue("Box size", "%.4g m", Water3DPendingBoxSize(ui));
            if (asSetUp) {
                static const char* const sceneNames[] = { "empty tank", "dam break", "pool", "bubble in a pool", "bottle over a pool", "channel with inlet" };
                KeyValue("Start scene", "%s", sceneNames[std::clamp(ui.water3DScene, 0, kWater3DSceneCount - 1)]);
                KeyValue("Air, top", "%s, %s top", ui.water3DTwoPhase ? "two-phase" : "single phase", ui.water3DOpenTop ? "open" : "closed");
                if (ui.water3DEmitterOn) {
                    // With the tank as the bake will build it (a pending grid, a default nozzle that follows it).
                    const EmitterGuard guard = Water3DPendingEmitterGuard(ui);
                    KeyValue("Nozzle", "%s, %.5f L/s at %.3f m/s", (ui.water3DEmitterAir && ui.water3DTwoPhase) ? "air" : "liquid",
                             1000.0 * (double)guard.meanSpeed * (double)guard.areaM2, guard.meanSpeed);
                } else {
                    KeyValue("Nozzle", "off");
                }
                Readout("Everything from the Inspector's Water 3D tabs as set (pending grid and start scene included). The live simulation is paused and left as it is.");
            } else {
                Readout("The grid of Water 3D; change it in the Inspector, Scene tab.");
            }
        }
    }

    ImGui::BeginDisabled(ui.offlineBakeRunning);
    Group("Output");
    RowInputText("Output folder", ui.offlineBakeOutputDir, IM_ARRAYSIZE(ui.offlineBakeOutputDir));
    Help(Kind::App, "ui.offlineBakeOutputDir (VIZIOR_BAKE_DIR)", "Folder of the job, relative to where the viewer was started. Frames go to its \"frames\" sub-folder (emptied at the start of a bake), job.txt and units.txt next to it.");
    RowInputText("Frame name", ui.offlineBakeFramePrefix, IM_ARRAYSIZE(ui.offlineBakeFramePrefix));
    Help(Kind::App, "ui.offlineBakeFramePrefix", "Frames are written as <name>_000000.tga, <name>_000001.tga ...");
    RowInputText("Video file", ui.offlineBakeVideoFile, IM_ARRAYSIZE(ui.offlineBakeVideoFile));
    Help(Kind::App, "ui.offlineBakeVideoFile", "Name of the video inside the output folder (.mp4 is added when missing).");
    RowInputInt("Frame width (px)", &ui.offlineBakeWidth, 32, 256);
    Help(Kind::App, "ui.offlineBakeWidth", "64 to 8192 pixels; made even when a video is encoded.");
    RowInputInt("Frame height (px)", &ui.offlineBakeHeight, 32, 256);
    Help(Kind::App, "ui.offlineBakeHeight", "64 to 8192 pixels; made even when a video is encoded.");
    RowInputInt("Frames", &ui.offlineBakeFrameCount, 1, 24);
    Help(Kind::Setup, "ui.offlineBakeFrameCount (VIZIOR_BAKE_FRAMES)", "Number of frames to write, 1 to 20 000.");
    RowInputInt("Video rate (frames/s)", &ui.offlineBakeVideoFPS, 1, 10);
    Help(Kind::App, "ui.offlineBakeVideoFPS", "Playback rate of the video, 1 to 240. It does not change the simulation.");
    Check("Encode an MP4 with ffmpeg", &ui.offlineBakeAutoEncodeVideo);
    Help(Kind::App, "ui.offlineBakeAutoEncodeVideo", "Runs ffmpeg on the frames when the bake has finished. Needs ffmpeg on the machine.");
    Check("Keep the image sequence", &ui.offlineBakeKeepImageSequence);
    Help(Kind::App, "ui.offlineBakeKeepImageSequence", "Off: the frames are deleted once the video has been encoded.");
    Check("Draw particles (2D water, coupled)", &ui.offlineBakeIncludeParticles);
    Help(Kind::Display, "ui.offlineBakeIncludeParticles", "Draws the particles into Water 2D and Coupled frames when that workspace shows its particles.");

    Group("Time");
    ui.offlineBakeWidth = std::clamp(ui.offlineBakeWidth, 64, 8192);
    ui.offlineBakeHeight = std::clamp(ui.offlineBakeHeight, 64, 8192);
    ui.offlineBakeFrameCount = std::clamp(ui.offlineBakeFrameCount, 1, 20000);
    ui.offlineBakeVideoFPS = std::clamp(ui.offlineBakeVideoFPS, 1, 240);
    if (asSetUp) {
        if (envScroll && s_envSection == 3) ImGui::SetScrollHereY(0.0f);
        RowInputFloat("Time per frame (ms)", &ui.offlineBakeFrameMs, 1.0f, 10.0f, "%.3f");
        ui.offlineBakeFrameMs = std::clamp(ui.offlineBakeFrameMs, 0.01f, 60000.0f);
        Help(Kind::Setup, "ui.offlineBakeFrameMs (VIZIOR_BAKE_FRAME_MS)",
             "Simulated time between two frames. 33.333 ms at 30 frames per second plays back in real time; less is slow motion. The solver takes as "
             "many steps as its time step rule asks for in between (Vizior Hub: CFL, largest step) and the last one is shortened so each frame is "
             "taken at exactly its time.");
        KeyValue("Simulated in all", "%.3f s", 0.001f * ui.offlineBakeFrameMs * (float)std::max(0, ui.offlineBakeFrameCount - 1));
        KeyValue("Playback speed", "x %.3f of real time", 0.001f * ui.offlineBakeFrameMs * (float)ui.offlineBakeVideoFPS);
        Readout("Steps follow the solver's time step rule, as in the live view; job.txt and units.txt record how many were taken and what set them.");
    } else {
    RowInputInt("Steps per frame", &ui.offlineBakeSimStepsPerFrame, 1, 4);
    Help(Kind::Setup, "ui.offlineBakeSimStepsPerFrame", "Simulation steps between two frames, 1 to 128. Simulated time per frame = steps x fixed step.");
    if (envScroll && s_envSection == 3) ImGui::SetScrollHereY(0.0f);
    RowInputFloat("Fixed step (s)", &ui.offlineBakeFixedDt, 0.0005f, 0.005f, "%.5f");
    Help(Kind::Setup, "ui.offlineBakeFixedDt (VIZIOR_BAKE_DT)", "Every step of the bake has this length, 0.0001 to 0.1 s; the live view's time step rule is not used, so the lines below say when it is too long. (Water 3D: \"The workspace as set up\" uses the rule instead.)");
    ui.offlineBakeSimStepsPerFrame = std::clamp(ui.offlineBakeSimStepsPerFrame, 1, 128);
    ui.offlineBakeFixedDt = std::clamp(ui.offlineBakeFixedDt, 1.0e-4f, 0.1f);
    KeyValue("Simulated per frame", "%.3f ms", 1000.0f * ui.offlineBakeFixedDt * (float)ui.offlineBakeSimStepsPerFrame);
    KeyValue("Simulated in all", "%.3f s", ui.offlineBakeFixedDt * (float)ui.offlineBakeSimStepsPerFrame * (float)ui.offlineBakeFrameCount);
    }
    if (bakeWs == kWorkspaceWater3D && !asSetUp) {
        // A Water 3D bake takes fixed steps (sub-stepping is not built): say
        // before it starts when the step is outside the solver's time step
        // rule for the cell size it will run at.
        const bool live = ui.offlineBakeUseCurrentState;
        const float cell = live ? water3D.dx : Water3DPendingCellSize(ui);
        const float gravity = live ? water3D.params.gravity : ui.waterGravity;
        const float limitC = water3D.params.gravityStepLimit;
        const float gravityDt = MACWater3D::gravityTimeStep(cell, gravity, limitC);
        const float fixedDt = ui.offlineBakeFixedDt;
        if (std::isfinite(gravityDt)) {
            KeyValue("Gravity limit of the step", "%.3f ms", 1000.0f * gravityDt);
        }
        char line[512];
        if (fixedDt > gravityDt) {
            const float ratio = fixedDt / gravityDt;
            std::snprintf(line, sizeof(line),
                          "The fixed step is %.1f times the gravity limit: water released from rest would fall %.1f cells in "
                          "one step and the bake will be unstable. Lower the fixed step to %.3g ms or less and raise the "
                          "steps per frame (sub-stepping is not built yet).",
                          ratio, 0.5f * limitC * ratio * ratio, 1000.0f * gravityDt);
            WarningText(line);
        }
        if (!live && ui.offlineBakeInjectSource && cell > 0.0f) {
            const float speed = std::sqrt(ui.offlineBakeSourceVelX * ui.offlineBakeSourceVelX +
                                          ui.offlineBakeSourceVelY * ui.offlineBakeSourceVelY +
                                          ui.offlineBakeSourceVelZ * ui.offlineBakeSourceVelZ);
            const float cells = speed * fixedDt / cell;
            if (cells > ui.cfl) {
                std::snprintf(line, sizeof(line),
                              "The source speed of %.3g m/s crosses %.1f cells per step (the time step rule allows %.2g): "
                              "lower the fixed step to %.3g ms or the source speed.",
                              speed, cells, ui.cfl, 1000.0f * ui.cfl * cell / speed);
                WarningText(line);
            }
        }
    }

    {
        const bool isSmoke3D = (bakeWs == kWorkspaceSmoke3D);
        const bool isWater3D = (bakeWs == kWorkspaceWater3D);
        if (isSmoke3D || isWater3D) {
            Group("Camera");
            ImGui::TextDisabled("Drag the box to turn the camera (the same angles as the live view).");
            float& yawRef = isSmoke3D ? ui.smoke3DViewYawDeg   : ui.water3DViewYawDeg;
            float& pitRef = isSmoke3D ? ui.smoke3DViewPitchDeg : ui.water3DViewPitchDeg;
            DrawCameraAnglePreview(yawRef, pitRef,
                                   ui.offlineBakeSourcePosX,
                                   ui.offlineBakeSourcePosY,
                                   ui.offlineBakeSourcePosZ,
                                   ui.offlineBakeSourceRadius,
                                   isSmoke3D ? "Smoke 3D" : "Water 3D");
        }
    }

    if (!ui.offlineBakeUseCurrentState && !asSetUp) {
        Group("Procedural test scene");
        Readout("The source is placed as a fraction of the domain: 0 to 1 along each side, y = 0 is the bottom.");
        RowInputInt("Warm-up steps", &ui.offlineBakeWarmupSteps, 1, 16);
        ui.offlineBakeWarmupSteps = std::clamp(ui.offlineBakeWarmupSteps, 0, 200000);
        Help(Kind::Setup, "ui.offlineBakeWarmupSteps", "Steps taken before the first frame is written, with the source on.");

        Check("Source in the scene", &ui.offlineBakeInjectSource);
        Help(Kind::Tool, "ui.offlineBakeInjectSource", "A sphere that is topped up every step: smoke and heat, or water. Like the brush it holds no flow rate.");
        if (ui.offlineBakeInjectSource) {
            RowInputInt("Source on for (frames)", &ui.offlineBakeSourceDurationFrames, 1, 16);
            ui.offlineBakeSourceDurationFrames = std::max(0, ui.offlineBakeSourceDurationFrames);
            Help(Kind::Tool, "ui.offlineBakeSourceDurationFrames", "The source is on for this many frames, then off.");

            RowSliderFloat("Source x (fraction)", &ui.offlineBakeSourcePosX, 0.0f, 1.0f, "%.2f");
            Help(Kind::Tool, "ui.offlineBakeSourcePosX", "Centre of the source along the width of the domain.");
            RowSliderFloat("Source y (fraction)", &ui.offlineBakeSourcePosY, 0.0f, 1.0f, "%.2f");
            Help(Kind::Tool, "ui.offlineBakeSourcePosY", "Centre of the source along the height of the domain.");
            const bool workspaceIs3D = (ui.offlineBakeWorkspace == kWorkspaceSmoke3D || ui.offlineBakeWorkspace == kWorkspaceWater3D);
            if (workspaceIs3D) {
                RowSliderFloat("Source z (fraction)", &ui.offlineBakeSourcePosZ, 0.0f, 1.0f, "%.2f");
                Help(Kind::Tool, "ui.offlineBakeSourcePosZ", "Centre of the source along the depth of the domain.");
            }
            RowSliderFloat("Source radius (fraction)", &ui.offlineBakeSourceRadius, 0.01f, 0.50f, "%.2f");
            Help(Kind::Tool, "ui.offlineBakeSourceRadius", "Radius as a fraction of the smallest side of the domain.");
            if (ui.offlineBakeWorkspace == kWorkspaceWater3D) {
                // The source stays a fraction of the grid; in metres for the grid the bake will use.
                const float cell = Water3DPendingCellSize(ui);
                const float gx = ui.water3DNX * cell, gy = ui.water3DNY * cell, gz = ui.water3DNZ * cell;
                const float wall = 2.0f * cell;
                KeyValue("Centre, tank coord. (m)", "%.4f, %.4f, %.4f", ui.offlineBakeSourcePosX * gx - wall,
                         ui.offlineBakeSourcePosY * gy - wall, ui.offlineBakeSourcePosZ * gz - wall);
                KeyValue("Radius", "%.4f m", std::max(cell, ui.offlineBakeSourceRadius * std::min({gx, gy, gz})));
            }

            if (ui.offlineBakeWorkspace == kWorkspaceSmoke2D ||
                ui.offlineBakeWorkspace == kWorkspaceSmoke3D ||
                ui.offlineBakeWorkspace == kWorkspaceCoupled) {
                RowSliderFloat("Smoke amount (1)##bake", &ui.offlineBakeSmokeAmount, 0.0f, 1.0f, "%.2f");
                Help(Kind::Tool, "ui.offlineBakeSmokeAmount", "Smoke density added per step.");
                RowSliderFloat("Heat amount (1)##bake", &ui.offlineBakeHeatAmount, 0.0f, 2.0f, "%.2f");
                Help(Kind::Tool, "ui.offlineBakeHeatAmount", "Temperature added per step.");
            }
            if (ui.offlineBakeWorkspace == kWorkspaceWater2D ||
                ui.offlineBakeWorkspace == kWorkspaceCoupled) {
                RowSliderFloat("Water amount (1)##bake", &ui.offlineBakeWaterAmount, 0.0f, 1.0f, "%.2f");
                Help(Kind::Tool, "ui.offlineBakeWaterAmount", "Water added per step.");
            }
            RowSliderFloat("Source velocity x (m/s)", &ui.offlineBakeSourceVelX, -5.0f, 5.0f, "%.2f");
            Help(Kind::Tool, "ui.offlineBakeSourceVelX", "Velocity of what the source adds, along x (used by the 3D workspaces).");
            RowSliderFloat("Source velocity y (m/s)", &ui.offlineBakeSourceVelY, -5.0f, 5.0f, "%.2f");
            Help(Kind::Tool, "ui.offlineBakeSourceVelY", "Velocity of what the source adds, upwards (used by the 3D workspaces).");
            if (workspaceIs3D) {
                RowSliderFloat("Source velocity z (m/s)", &ui.offlineBakeSourceVelZ, -5.0f, 5.0f, "%.2f");
                Help(Kind::Tool, "ui.offlineBakeSourceVelZ", "Velocity of what the source adds, along z.");
            }

            ui.offlineBakeSourceRadius = std::clamp(ui.offlineBakeSourceRadius, 0.001f, 0.50f);
            ui.offlineBakeSmokeAmount = std::clamp(ui.offlineBakeSmokeAmount, 0.0f, 1.0f);
            ui.offlineBakeHeatAmount = std::clamp(ui.offlineBakeHeatAmount, 0.0f, 10.0f);
            ui.offlineBakeWaterAmount = std::clamp(ui.offlineBakeWaterAmount, 0.0f, 1.0f);
            ui.offlineBakeSourcePosX = std::clamp(ui.offlineBakeSourcePosX, 0.0f, 1.0f);
            ui.offlineBakeSourcePosY = std::clamp(ui.offlineBakeSourcePosY, 0.0f, 1.0f);
            ui.offlineBakeSourcePosZ = std::clamp(ui.offlineBakeSourcePosZ, 0.0f, 1.0f);
        }
        Readout("The hidden scene uses the workspace's settings from the Inspector; it does not use the live view's state, start scene or nozzle emitter.");
    }
    ImGui::EndDisabled();

    Group("Run");
    {
        // What "Start bake" will run, in one row: nothing here depends on the simulation.
        const char* startName = ui.offlineBakeUseCurrentState ? "the live simulation as it is now"
                              : asSetUp ? "the workspace as set up" : "a procedural test scene";
        KeyValue("Start bakes", "%s: %s", offlineWorkspaceItems[bakeWs], startName);
        KeyValue("Workspace", "%s", ui.offlineBakeUseCurrentState ? "the active one (live simulation)"
                                  : ui.offlineBakeWorkspaceAuto ? "follows the active workspace" : "picked in this window");
    }
    const float progress = (ui.offlineBakeFrameCount > 0)
        ? std::clamp((float)ui.offlineBakeCurrentFrame / (float)ui.offlineBakeFrameCount, 0.0f, 1.0f)
        : 0.0f;
    if (envScroll && s_envSection == 4) ImGui::SetScrollHereY(0.0f);
    ImGui::ProgressBar(progress, ImVec2(-1.0f, 0.0f));
    {
        // The status text changes while a bake runs (and has a path in it): two lines are reserved for it, the
        // tooltip has all of it, and the time step warning sits below the buttons, so nothing moves.
        char status[600];
        std::snprintf(status, sizeof(status), "Status: %s", ui.offlineBakeStatus);
        FixedLines("##bakestatus", status, 2);
    }

    if (!ui.offlineBakeRunning) {
        if (ActionButton("Start bake###bakego")) {
            actions.startOfflineBakeRequested = true;
        }
        Help(Kind::App, "Actions::startOfflineBakeRequested", "Starts the job. The live simulation is paused while it runs; the panels stay usable and the bake can be cancelled.");
    } else {
        if (ActionButton("Cancel bake###bakego")) {
            actions.cancelOfflineBakeRequested = true;
        }
        Help(Kind::App, "Actions::cancelOfflineBakeRequested", "Stops after the current batch of frames; the frames written so far are kept.");
    }
    ImGui::SameLine();
    ImGui::TextDisabled("Frame %d / %d", LiveInt(ui.offlineBakeCurrentFrame, 0, 20000), ui.offlineBakeFrameCount);

    Readout("Baked: the simulation image only. Velocity arrows, pipe overlays and 3D particle dots of the live view are not baked.");
    if (ui.offlineBakeDtWarning[0] != '\0') {
        WarningText(ui.offlineBakeDtWarning);   // last item of the panel: nothing below it to push
    }

    MarkArea("bake");
    ImGui::End();
}

} // namespace UI
