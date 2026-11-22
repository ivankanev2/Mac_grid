// Telemetry: read-outs only.  Settings that used to sit between the read-outs here (overlays, time step,
// vorticity, smoke colours, MacCormack) are in the Inspector and the Vizior Hub now.
//   Stats     numbers of the active workspace
//   Timeline  history of the Smoke 2D pressure solve
//   Probe     the cell under the mouse in the Smoke 2D view
//   Notes     how the grid and the projection work

#include "ui_internal.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace UI {

namespace {

struct Ring {
    std::vector<float> v;
    int head = 0;
    bool filled = false;

    Ring(int cap=240) : v(cap, 0.0f) {}

    void push(float x) {
        v[head] = x;
        head = (head + 1) % (int)v.size();
        if (head == 0) filled = true;
    }

    int size() const { return filled ? (int)v.size() : head; }

    // Copy in chronological order into out (for plotting)
    void toChrono(std::vector<float>& out) const {
        int n = size();
        out.resize(n);
        if (!filled) {
            for (int i=0;i<n;i++) out[i] = v[i];
            return;
        }
        // oldest is head, newest is head-1
        for (int i=0;i<n;i++) out[i] = v[(head + i) % (int)v.size()];
    }
};

enum StatID {
    STAT_DT,
    STAT_MAXDIV_BEFORE,
    STAT_MAXDIV_AFTER,
    STAT_MAXSPEED_BEFORE,
    STAT_MAXSPEED_AFTER,
    STAT_PRES_ITERS,
    STAT_PRES_MS,


    STAT_OP_CHECK_PASS,       // 0/1 if op check passed
    STAT_OP_DIFF_MAX,         // max |A_mg - A_pcg|
    STAT_MG_RESIDUAL_INCR,    // 0/1 if MG residual increased during v-cycles
    STAT_RHS_MAX_PREDDIV,     // bInf * dt
    STAT_PREDDIV_INITIAL,     // initial rInf * dt (before solve)
    STAT_PREDDIV_FINAL,       // final rInf * dt (after solve)
    STAT_PRESSURE_STOP_REASON,// enum value (int)
    STAT_PRESSURE_SOLVER,     // enum value: SOLVER_MG / SOLVER_PCG

    STAT_COUNT

};

static const char* kStatNames[STAT_COUNT] = {
    "dt",
    "max|div| (before)",
    "max|div| (after)",
    "max face speed (before)",
    "max face speed (after)",
    "pressure iters",
    "pressure ms",

    "op check pass",
    "op diff max",
    "mg residual incr",
    "rhs max predDiv",
    "predDiv initial",
    "predDiv final",
    "pressure stop reason",
    "pressure solver"
};

static Ring g_hist[STAT_COUNT] = {
    Ring(360), Ring(360), Ring(360), Ring(360), Ring(360), Ring(360), Ring(360),
    Ring(360), Ring(360), Ring(360), Ring(360), Ring(360), Ring(360), Ring(360), Ring(360)
};

static int  g_selectedStat = STAT_PRES_MS;
static bool g_recordStats  = true;
static std::vector<float> g_plotScratch;

// Stage timings.  A stage is listed once it has been non-zero and then stays listed (with 0.000 when it is
// idle), in a fixed format: the list used to drop every line below 0.0005 ms, so lines came and went while
// the simulation ran and everything under them jumped.
struct StageSeen {
    bool v[17] = {};
};

void DrawTimingLine(const char* label, float ms, float totalMs, bool& seen) {
    if (ms > 0.0005f) seen = true;
    if (!seen) return;
    const float pct = (totalMs > 0.0f) ? (100.0f * ms / totalMs) : 0.0f;
    ImGui::BulletText("%s: %.3f ms (%.1f%%)", label, ms, pct);
}

void DrawStageTimings(const SimStageTimings& timings, StageSeen& seen) {
    const float totalMs = timings.totalMs;
    int n = 0;
    DrawTimingLine("setup / housekeeping", timings.setupMs, totalMs, seen.v[n++]);
    DrawTimingLine("advect velocity", timings.advectVelocityMs, totalMs, seen.v[n++]);
    DrawTimingLine("forces", timings.forcesMs, totalMs, seen.v[n++]);
    DrawTimingLine("diffuse velocity", timings.diffuseVelocityMs, totalMs, seen.v[n++]);
    DrawTimingLine("vorticity", timings.vorticityMs, totalMs, seen.v[n++]);
    DrawTimingLine("project", timings.projectMs, totalMs, seen.v[n++]);
    DrawTimingLine("advect scalars", timings.advectScalarsMs, totalMs, seen.v[n++]);
    DrawTimingLine("diffuse scalars", timings.diffuseScalarsMs, totalMs, seen.v[n++]);
    DrawTimingLine("particle to grid", timings.particleToGridMs, totalMs, seen.v[n++]);
    DrawTimingLine("liquid mask", timings.liquidMaskMs, totalMs, seen.v[n++]);
    DrawTimingLine("extrapolate", timings.extrapolateMs, totalMs, seen.v[n++]);
    DrawTimingLine("grid to particles", timings.gridToParticlesMs, totalMs, seen.v[n++]);
    DrawTimingLine("advect particles", timings.advectParticlesMs, totalMs, seen.v[n++]);
    DrawTimingLine("reseed / relax", timings.reseedMs, totalMs, seen.v[n++]);
    DrawTimingLine("rasterize", timings.rasterizeMs, totalMs, seen.v[n++]);
    DrawTimingLine("boundary", timings.boundaryMs, totalMs, seen.v[n++]);
    DrawTimingLine("stats", timings.statsMs, totalMs, seen.v[n++]);
}

static void computeStats(const MAC2D& sim, float& outMaxDiv, float& outAvgAbsDiv, float& outMaxSpeed) {
    outMaxDiv = 0.0f;
    outAvgAbsDiv = 0.0f;
    outMaxSpeed = 0.0f;

    const int N = sim.nx * sim.ny;
    for (int j = 0; j < sim.ny; ++j) {
        for (int i = 0; i < sim.nx; ++i) {
            int idx = sim.idxP(i,j);

            float d = sim.div[idx];
            float ad = std::fabs(d);
            outMaxDiv = std::max(outMaxDiv, ad);
            outAvgAbsDiv += ad;

            float uc = uAtCellCenter(sim, i, j);
            float vc = vAtCellCenter(sim, i, j);
            float sp = std::sqrt(uc*uc + vc*vc);
            outMaxSpeed = std::max(outMaxSpeed, sp);
        }
    }
    outAvgAbsDiv /= (float)N;
}

struct WaterStats {
    float sumWater = 0.0f;
    float maxWater = 0.0f;
    size_t particles = 0;
    int particlesInSolid = 0;
    int liquidCount = 0;
    int interiorLiquidCount = 0;
    float maxAbsDiv = 0.0f;
    float avgAbsDiv = 0.0f;
    float maxAbsDivInterior = 0.0f;
    float avgAbsDivInterior = 0.0f;
    int nearLeft = 0;
    int nearRight = 0;
    int nearBottom = 0;
    int nearTop = 0;
    float particleMassProxy = 0.0f;
};

static void computeWaterStats(const MACWater& water, WaterStats& out) {
    out = WaterStats{};
    out.particles = water.particles.size();
    out.particleMassProxy = (float)water.particles.size();
    

    // Field totals.
    double sum = 0.0;
    float maxV = 0.0f;
    const auto& wf = water.waterField();
    for (float v : wf) {
        const float vv = std::max(0.0f, v);
        sum += (double)vv;
        maxV = std::max(maxV, vv);
    }
    out.sumWater = (float)sum;
    out.maxWater = maxV;

    if (!water.particles.empty()) {
        // Border proximity checks mirror enforceParticleBounds().
        const int bt = std::max(1, water.borderThickness);
        const float minX = (bt + 0.5f) * water.dx;
        const float maxX = (water.nx - bt - 0.5f) * water.dx;
        const float minY = (bt + 0.5f) * water.dx;
        const float maxY = water.openTop
            ? (water.ny - 0.5f) * water.dx
            : (water.ny - bt - 0.5f) * water.dx;
        const float eps = 0.25f * water.dx;

        for (const auto& p : water.particles) {
            if (p.x <= minX + eps) out.nearLeft++;
            if (p.x >= maxX - eps) out.nearRight++;
            if (p.y <= minY + eps) out.nearBottom++;
            if (p.y >= maxY - eps) out.nearTop++;

            int i, j;
            water.worldToCell(p.x, p.y, i, j);
            const int id = water.idxP(i, j);
            if (id >= 0 && id < (int)water.solid.size() && water.solid[(size_t)id]) {
                out.particlesInSolid++;
            }
        }
    }

    // Divergence stats (water-only).
    auto isSolidCell = [&](int i, int j) {
        if (i < 0 || i >= water.nx || j < 0) return true;

        // For open-top water, outside above the top is AIR, not SOLID.
        if (j >= water.ny) return water.openTop ? false : true;

        return water.solid[(size_t)water.idxP(i, j)] != 0;
    };
    auto isLiquidCell = [&](int i, int j) {
        if (i < 0 || i >= water.nx || j < 0 || j >= water.ny) return false;
        const int id = water.idxP(i, j);
        return !water.solid[(size_t)id] && water.liquid[(size_t)id];
    };

    double sumAbsDiv = 0.0;
    double sumAbsDivInterior = 0.0;

    for (int j = 0; j < water.ny; ++j) {
        for (int i = 0; i < water.nx; ++i) {
            const int id = water.idxP(i, j);
            if (water.solid[(size_t)id] || !water.liquid[(size_t)id]) continue;

            float uL = water.u[(size_t)water.idxU(i, j)];
            float uR = water.u[(size_t)water.idxU(i + 1, j)];
            float vB = water.v[(size_t)water.idxV(i, j)];
            float vT = water.v[(size_t)water.idxV(i, j + 1)];

            if (isSolidCell(i - 1, j)) uL = 0.0f;
            if (isSolidCell(i + 1, j)) uR = 0.0f;
            if (isSolidCell(i, j - 1)) vB = 0.0f;
            if (isSolidCell(i, j + 1)) vT = 0.0f;

            const float div = (uR - uL + vT - vB) / water.dx;
            const float ad = std::fabs(div);

            out.liquidCount += 1;
            sumAbsDiv += (double)ad;
            out.maxAbsDiv = std::max(out.maxAbsDiv, ad);

            const bool interior =
                isLiquidCell(i - 1, j) &&
                isLiquidCell(i + 1, j) &&
                isLiquidCell(i, j - 1) &&
                isLiquidCell(i, j + 1);

            if (interior) {
                out.interiorLiquidCount += 1;
                sumAbsDivInterior += (double)ad;
                out.maxAbsDivInterior = std::max(out.maxAbsDivInterior, ad);
            }
        }
    }

    if (out.liquidCount > 0) {
        out.avgAbsDiv = (float)(sumAbsDiv / (double)out.liquidCount);
    }
    if (out.interiorLiquidCount > 0) {
        out.avgAbsDivInterior = (float)(sumAbsDivInterior / (double)out.interiorLiquidCount);
    }
}

} // namespace

void FeedTelemetryHistory(const MAC2D& sim) {
    if (!g_recordStats) return;
    const auto& st = sim.getStats();
    g_hist[STAT_DT].push(st.dt);
    g_hist[STAT_MAXDIV_BEFORE].push(st.maxDivBefore);
    g_hist[STAT_MAXDIV_AFTER].push(st.maxDivAfter);
    g_hist[STAT_MAXSPEED_BEFORE].push(st.maxFaceSpeedBefore);
    g_hist[STAT_MAXSPEED_AFTER].push(st.maxFaceSpeedAfter);
    g_hist[STAT_PRES_ITERS].push((float)st.pressureIters);
    g_hist[STAT_PRES_MS].push(st.pressureMs);

    g_hist[STAT_OP_CHECK_PASS].push((float)st.opCheckPass);
    g_hist[STAT_OP_DIFF_MAX].push(st.opDiffMax);
    g_hist[STAT_MG_RESIDUAL_INCR].push((float)st.mgResidualIncrease);
    g_hist[STAT_RHS_MAX_PREDDIV].push(st.rhsMaxPredDiv);
    g_hist[STAT_PREDDIV_INITIAL].push(st.predDivInitial);
    g_hist[STAT_PREDDIV_FINAL].push(st.predDivFinal);
    g_hist[STAT_PRESSURE_STOP_REASON].push((float)st.pressureStopReason);
    g_hist[STAT_PRESSURE_SOLVER].push((float)st.pressureSolver);
}

void DrawTelemetry(Frame& f) {
    MAC2D& sim = f.sim;
    MACWater& water = f.water;
    MACWater3D& water3D = f.water3D;
    MACSmoke3D& smoke3D = f.smoke3D;
    Settings& ui = f.ui;
    Probe& probe = f.probe;

    ImGui::SetNextWindowDockID(dock_id, ImGuiCond_FirstUseEver);
    if (!ImGui::Begin(kWinTelemetry)) {
        ImGui::End();
        return;
    }
    SetControlContext("Telemetry", "", "");

    // VIZIOR_TELEMETRY_TAB=stats|timeline|probe|notes selects a tab for the first 2.5 s (headless frame grabs).
    static const int envTab = [] {
        const char* v = std::getenv("VIZIOR_TELEMETRY_TAB");
        if (v == nullptr) return -1;
        static const char* const names[] = { "stats", "timeline", "probe", "notes" };
        for (int i = 0; i < 4; ++i) if (std::strcmp(v, names[i]) == 0) return i;
        return -1;
    }();
    int wantTab = (g_reveal.frames > 0) ? g_reveal.telemetryTab : -1;
    if (wantTab < 0 && envTab >= 0 && !UiTestActive() && ImGui::GetTime() < 2.5) wantTab = envTab;
    auto tabFlags = [&](int tab) { return (wantTab == tab) ? ImGuiTabItemFlags_SetSelected : ImGuiTabItemFlags_None; };

    const int workspace = std::clamp(ui.activeWorkspace, (int)kWorkspaceSmoke2D, (int)kWorkspaceCoupled);

    if (ImGui::BeginTabBar("DebugTabs")) {

        if (ImGui::BeginTabItem("Stats", nullptr, tabFlags(0))) {
            ImGui::BeginChild("##statsbody");
            ApplyScrollPage("telemetry");
            // Wide panel (docked under the viewport): two columns, the second starts at nextColumn().
            const int statColumns = (ImGui::GetContentRegionAvail().x > 46.0f * ImGui::GetFontSize()) ? 2 : 1;
            const bool statTable = ImGui::BeginTable("##stats", statColumns, ImGuiTableFlags_SizingStretchSame);
            auto nextColumn = [&]() { if (statTable) ImGui::TableNextColumn(); };
            nextColumn();
            ImGui::TextDisabled("%s", ActiveWorkspaceLabel(workspace));

            if (workspace == kWorkspaceSmoke2D) {
                float maxDiv=0, avgAbsDiv=0, maxSpeed=0;
                computeStats(sim, maxDiv, avgAbsDiv, maxSpeed);
                ImGui::Text("Grid: %d x %d", sim.nx, sim.ny);
                ImGui::Text("dx: %.6f   dt: %.6f", sim.dx, sim.dt);
                ImGui::Text("max |div|: %.6e", maxDiv);
                ImGui::Text("avg |div|: %.6e", avgAbsDiv);
                ImGui::Text("max speed: %.6f", maxSpeed);
                nextColumn();
                const auto& smoke2DStats = sim.getStats();
                ImGui::Text("step ms: %.3f   pressure ms: %.3f", smoke2DStats.stepMs, smoke2DStats.pressureMs);
                ImGui::Text("pressure cycles: %d", smoke2DStats.pressureIters);
                if (ImGui::TreeNode("2D smoke stage timings")) {
                    static StageSeen seen;
                    DrawStageTimings(smoke2DStats.timings, seen);
                    ImGui::TreePop();
                }
                ImGui::Text("Adaptive dt (CFL)");
                ImGui::Text("current dt: %.6f", sim.dt);
                ImGui::Text("max face speed: %.6f", sim.maxFaceSpeed());
            }

            if (workspace == kWorkspaceWater2D) {
                WaterStats wst;
                computeWaterStats(water, wst);
                ImGui::TextUnformatted("Water (2D)");
                ImGui::Text("grid: %d x %d   dt: %.6f", water.nx, water.ny, water.dt);
                ImGui::Text("openTop: %s   borderThickness: %d", water.openTop ? "true" : "false", water.borderThickness);
                ImGui::Text("particles: %zu   inSolid: %d", wst.particles, wst.particlesInSolid);
                ImGui::Text("sum(water): %.6f   targetMass: %.6f", wst.sumWater, water.targetMass);
                ImGui::Text("max(water): %.6f", wst.maxWater);
                nextColumn();
                ImGui::Text("liquid cells: %d   interior: %d", wst.liquidCount, wst.interiorLiquidCount);
                ImGui::Text("particle mass proxy: %.0f", wst.particleMassProxy);
                ImGui::Text("div (all) max/avg: %.3e / %.3e", wst.maxAbsDiv, wst.avgAbsDiv);
                ImGui::Text("div (int) max/avg: %.3e / %.3e", wst.maxAbsDivInterior, wst.avgAbsDivInterior);
                ImGui::Text("near borders L/R/B/T: %d / %d / %d / %d", wst.nearLeft, wst.nearRight, wst.nearBottom, wst.nearTop);
            }

            if (workspace == kWorkspaceCoupled) {
                const MACCoupledSim& c = f.coupled;
                ImGui::TextUnformatted("Coupled (smoke + water, 2D)");
                ImGui::Text("grid: %d x %d   dt: %.6f", c.nx, c.ny, c.dt);
                ImGui::Text("particles: %zu", c.particles.size());
                ImGui::Text("max face speed: %.6f   max particle speed: %.6f", c.maxFaceSpeed(), c.maxParticleSpeed());
            }

            if (workspace == kWorkspaceWater3D) {
                const auto& st3 = water3D.stats();
                ImGui::TextUnformatted("Water (3D)");
                ImGui::Text("grid: %d x %d x %d   dt: %.6f", water3D.nx, water3D.ny, water3D.nz, water3D.dt);
                ImGui::Text("cell: %.4g mm   box: %.4g x %.4g x %.4g m", 1000.0f * water3D.dx,
                            water3D.nx * water3D.dx, water3D.ny * water3D.dx, water3D.nz * water3D.dx);
                ImGui::Text("backend: %s", st3.backendName);
                ImGui::Text("particles: %d   liquid cells: %d", st3.particleCount, st3.liquidCells);
                nextColumn();
                ImGui::Text("max speed: %.6f m/s", st3.maxSpeed);
                // The solver's own residual: largest |div u - target| over the liquid cells the
                // pressure solve worked on (target = the density projection's divergence).  The
                // divergence of the stored field over every open cell (st3.maxDivergence) also
                // covers cells wetted during the step and air cells holding extrapolated
                // velocity: in a shallow layer it reads ~|u|/dx (10-250 1/s, 2026-11-19) while
                // the solve converged to ~1e-3 1/s, so it is shown apart, not as "the" divergence.
                ImGui::Text("max |div| after solve: %.3e 1/s", st3.postProjectionMaxDivergence);
                ImGui::SetItemTooltip("Largest |div u - target| over the liquid cells the pressure solve worked on\n"
                                      "(the solver's residual; target = the density projection's divergence).");
                ImGui::TextDisabled("stored field, every open cell: %.3e 1/s", st3.maxDivergence);
                ImGui::SetItemTooltip("Divergence of the velocity kept after the step, over every open cell: it includes\n"
                                      "cells that particles entered during the step and air cells that hold extrapolated\n"
                                      "velocity, which no solve constrains.  About |u| / dx; not a convergence measure.");
                ImGui::Text("step ms: %.3f   pressure ms: %.3f", st3.lastStepMs, st3.pressureMs);
                ImGui::Text("pressure cycles: %d", st3.pressureIters);
                ImGui::Text("cuda enabled: %s", st3.cudaEnabled ? "true" : "false");
                if (ImGui::TreeNode("Water 3D stage timings")) {
                    static StageSeen seen;
                    DrawStageTimings(st3.timings, seen);
                    ImGui::TreePop();
                }
                ImGui::Text("feature parity with 2D: %s", water3D.hasFeatureParityWith2D() ? "true" : "false");
            }

            if (workspace == kWorkspaceSmoke3D) {
                const auto& s3 = smoke3D.stats();
                ImGui::TextUnformatted("Smoke (3D)");
                ImGui::Text("grid: %d x %d x %d   dt: %.6f", smoke3D.nx, smoke3D.ny, smoke3D.nz, smoke3D.dt);
                ImGui::Text("backend: %s", s3.backendName);
                ImGui::Text("active cells: %d", s3.activeCells);
                nextColumn();
                ImGui::Text("max speed: %.6f   max |div|: %.6e", s3.maxSpeed, s3.maxDivergence);
                ImGui::Text("step ms: %.3f   pressure ms: %.3f", s3.lastStepMs, s3.pressureMs);
                ImGui::Text("pressure cycles: %d", s3.pressureIters);
                ImGui::Text("bytes: %zu", s3.bytesAllocated);
                if (ImGui::TreeNode("Smoke 3D stage timings")) {
                    static StageSeen seen;
                    DrawStageTimings(s3.timings, seen);
                    ImGui::TreePop();
                }
            }

            if (statTable) ImGui::EndTable();
            MarkArea("telemetry");
            ImGui::EndChild();
            ImGui::EndTabItem();
        }

        if (ImGui::BeginTabItem("Timeline", nullptr, tabFlags(1))) {
            const auto& st = sim.getStats();
            if (workspace != kWorkspaceSmoke2D) {
                ImGui::TextDisabled("History of the Smoke 2D pressure solve; it only moves in the Smoke 2D workspace.");
            }

            if (ActionButton(g_recordStats ? "Pause recording###rec" : "Resume recording###rec"))
                g_recordStats = !g_recordStats;
            Help(Kind::Display, "g_recordStats", "Stops or resumes adding to the history below; the simulation is not affected.");

            ImGui::SameLine();
            const bool clearHistory = ActionButton("Clear history");
            Help(Kind::Display, "g_hist", "Empties the history of every quantity in the list.");
            if (clearHistory) {
                for (int i=0;i<STAT_COUNT;i++) {
                    g_hist[i] = Ring(360);
                }
            }

            ImGui::Separator();

            // Left: selectable list of stats
            ImGui::BeginChild("stat_list", ImVec2(220, 0), true);
            for (int i = 0; i < STAT_COUNT; ++i) {
                if (ImGui::Selectable(kStatNames[i], g_selectedStat == i))
                    g_selectedStat = i;
            }
            ImGui::EndChild();

            ImGui::SameLine();

            // Right: current value + history plot
            ImGui::BeginChild("stat_view", ImVec2(0, 0), true);

            auto currentValue = [&](int id)->float {
                switch (id) {
                    case STAT_DT:             return st.dt;
                    case STAT_MAXDIV_BEFORE:  return st.maxDivBefore;
                    case STAT_MAXDIV_AFTER:   return st.maxDivAfter;
                    case STAT_MAXSPEED_BEFORE:return st.maxFaceSpeedBefore;
                    case STAT_MAXSPEED_AFTER: return st.maxFaceSpeedAfter;
                    case STAT_PRES_ITERS:     return (float)st.pressureIters;
                    case STAT_PRES_MS:        return st.pressureMs;

                    case STAT_OP_CHECK_PASS:      return (float)st.opCheckPass;
                    case STAT_OP_DIFF_MAX:        return st.opDiffMax;
                    case STAT_MG_RESIDUAL_INCR:   return (float)st.mgResidualIncrease;
                    case STAT_RHS_MAX_PREDDIV:    return st.rhsMaxPredDiv;
                    case STAT_PREDDIV_INITIAL:    return st.predDivInitial;
                    case STAT_PREDDIV_FINAL:      return st.predDivFinal;
                    case STAT_PRESSURE_STOP_REASON: return (float)st.pressureStopReason;
                    case STAT_PRESSURE_SOLVER:    return (float)st.pressureSolver;

                    default: return 0.0f;
                }
            };

            float cur = currentValue(g_selectedStat);
            ImGui::Text("Selected: %s", kStatNames[g_selectedStat]);

            // human readable for two enum-like stats
            if (g_selectedStat == STAT_PRESSURE_STOP_REASON) {
                const int code = (int)cur;
                const char* names[] = {
                    "STOP_NONE", "STOP_ABS_TOL", "STOP_REL_TOL", "STOP_MAX_ITERS", "STOP_NONFINITE", "STOP_RESIDUAL_INCREASE"
                };
                const char* s = (code >= 0 && code < (int)(sizeof(names)/sizeof(names[0]))) ? names[code] : "UNKNOWN";
                ImGui::Text("Current: %d (%s)", code, s);
            } else if (g_selectedStat == STAT_PRESSURE_SOLVER) {
                const int code = (int)cur;
                const char* s = (code == 0) ? "PCG" : (code == 1) ? "MG" : "UNKNOWN";
                ImGui::Text("Current: %d (%s)", code, s);
            } else {
                ImGui::Text("Current: %.6f", cur);
            }

            ImGui::Separator();

            g_hist[g_selectedStat].toChrono(g_plotScratch);
            if (!g_plotScratch.empty()) {
                ImGui::PlotLines("##History", g_plotScratch.data(), (int)g_plotScratch.size(),
                                0, nullptr, FLT_MAX, FLT_MAX,
                                ImVec2(-FLT_MIN, std::max(48.0f, std::min(180.0f, ImGui::GetContentRegionAvail().y - 4.0f))));
            } else {
                ImGui::TextDisabled("No data yet.");
            }

            ImGui::EndChild();

            ImGui::EndTabItem();
        }

        if (ImGui::BeginTabItem("Probe", nullptr, tabFlags(2))) {
            if (!probe.has) {
                ImGui::TextWrapped("Hover the Smoke 2D view to inspect a cell. (The Water 3D slice view shows its probe under the view.)");
            } else {
                ImGui::Text("Cell (i,j): (%d, %d)", probe.i, probe.j);
                ImGui::Text("smoke: %.4f", probe.smoke);
                ImGui::Text("div:   %.6e", probe.div);
                ImGui::Text("u_c:   %.6f", probe.u);
                ImGui::Text("v_c:   %.6f", probe.v);
                ImGui::Text("|v|:   %.6f", probe.speed);
            }
            ImGui::EndTabItem();
        }

        if (ImGui::BeginTabItem("Notes", nullptr, tabFlags(3))) {
            ImGui::TextWrapped("MAC grid (staggered): u on vertical faces, v on horizontal faces, smoke/pressure at cell centers.");
            ImGui::Separator();
            ImGui::Text("Divergence (cell center):");
            ImGui::BulletText("div(i,j) = ( u(i+1,j) - u(i,j) + v(i,j+1) - v(i,j) ) / dx");
            ImGui::Text("Pressure solve (Poisson):");
            ImGui::BulletText("Laplace(p) = div / dt (solved iteratively)");
            ImGui::Text("Projection (incompressible):");
            ImGui::BulletText("u -= dt * dp/dx,  v -= dt * dp/dy");
            ImGui::EndTabItem();
        }

        ImGui::EndTabBar();
    }

    ImGui::End();
}

} // namespace UI
