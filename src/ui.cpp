#include "ui.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>

namespace nbody {
namespace {

constexpr ImVec4 kAccent{0.35f, 0.78f, 1.0f, 1.0f};
constexpr ImVec4 kAmber{1.0f, 0.72f, 0.28f, 1.0f};
constexpr ImVec4 kGood{0.45f, 0.95f, 0.6f, 1.0f};
constexpr ImVec4 kBad{1.0f, 0.42f, 0.38f, 1.0f};
constexpr ImVec4 kDim{0.62f, 0.66f, 0.74f, 1.0f};
constexpr int kHistory = 300;

ImU32 col32(ImVec4 c, float a = 1.0f) { return ImGui::ColorConvertFloat4ToU32(ImVec4(c.x, c.y, c.z, c.w * a)); }

std::string fmtNum(float v, const char* f = "%.3g") {
    if (!std::isfinite(v)) return "∞";
    char buf[48];
    std::snprintf(buf, sizeof(buf), f, static_cast<double>(v));
    return buf;
}

std::string fmtTime(double t) {
    char buf[48];
    if (t < 1000.0) std::snprintf(buf, sizeof(buf), "%.2f", t);
    else std::snprintf(buf, sizeof(buf), "%.3gk", t / 1000.0);
    return buf;
}

void help(const char* text) {
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
        ImGui::BeginTooltip();
        ImGui::PushTextWrapPos(ImGui::GetFontSize() * 24.0f);
        ImGui::TextUnformatted(text);
        ImGui::PopTextWrapPos();
        ImGui::EndTooltip();
    }
}

void row(const char* label, const std::string& value, ImVec4 c = ImVec4(0.92f, 0.94f, 0.98f, 1.0f)) {
    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex(0);
    ImGui::TextColored(kDim, "%s", label);
    ImGui::TableSetColumnIndex(1);
    ImGui::TextColored(c, "%s", value.c_str());
}

bool toggleButton(const char* label, bool active, ImVec2 size = ImVec2(0, 0)) {
    if (active) {
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.20f, 0.45f, 0.65f, 0.95f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.25f, 0.55f, 0.78f, 1.0f));
    }
    const bool r = ImGui::Button(label, size);
    if (active) ImGui::PopStyleColor(2);
    return r;
}

void kindDefaults(SpawnConfig& s) {
    s.color = kindColor(s.kind);
    switch (s.kind) {
    case Kind::Star: s.mass = 18.0f; s.radius = 1.1f; s.color = blackbodyColor(starTemperature(18.0f)); break;
    case Kind::BlackHole: s.mass = 80.0f; s.radius = 1.4f; break;
    case Kind::Debris: s.mass = 0.05f; s.radius = 0.12f; break;
    case Kind::Planet:
    default: s.mass = 1.0f; s.radius = 0.35f; break;
    }
}

// ─────────────────────────── panels ───────────────────────────

void statusBar(UiState& ui, Simulation& sim, const UiFonts& fonts) {
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(ImVec2(vp->WorkPos.x + vp->WorkSize.x * 0.5f, vp->WorkPos.y + 10.0f), ImGuiCond_Always,
                            ImVec2(0.5f, 0.0f));
    ImGui::SetNextWindowBgAlpha(0.72f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 14.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(16, 7));
    ImGui::Begin("##status", nullptr,
                 ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings |
                     ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoMove);
    const StepStats& st = sim.stats();
    SimParams& p = sim.params;

    if (fonts.mono) ImGui::PushFont(fonts.mono);
    if (toggleButton(p.paused ? " > " : " || ", !p.paused)) p.paused = !p.paused;
    help("Play / pause (Space)");
    ImGui::SameLine();
    if (ImGui::Button(">|")) ui.requestStep = true;
    help("Single step (N)");
    ImGui::SameLine();
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(kDim, "t");
    ImGui::SameLine(0, 4);
    ImGui::Text("%-8s", fmtTime(sim.time).c_str());
    ImGui::SameLine();
    ImGui::TextColored(kDim, "speed");
    ImGui::SameLine(0, 4);
    ImGui::TextColored(st.lagging ? kBad : kAccent, "%sx", fmtNum(p.timeScale, "%.2g").c_str());
    if (st.lagging) help("The simulation can't keep up with the requested speed: it is running in slow motion.");
    ImGui::SameLine();
    ImGui::TextColored(kDim, "|");
    ImGui::SameLine();
    ImGui::Text("%d bodies", static_cast<int>(sim.bodies.size()));
    ImGui::SameLine();
    ImGui::TextColored(kDim, "|");
    ImGui::SameLine();
    ImGui::TextColored(ui.fps >= 55 ? kGood : (ui.fps >= 30 ? kAmber : kBad), "%3.0f fps", ui.fps);
    ImGui::SameLine();
    ImGui::TextColored(kDim, "%s · %s · %d st", st.usingTree ? "Barnes-Hut" : "direct",
                       p.integrator == Integrator::RK4 ? "RK4" : (p.integrator == Integrator::Yoshida4 ? "Yoshida4" : "Verlet"),
                       st.steps);
    if (p.grCorrection) {
        ImGui::SameLine();
        ImGui::TextColored(kAmber, "GR");
    }
    if (fonts.mono) ImGui::PopFont();
    ImGui::End();
    ImGui::PopStyleVar(2);
}

void scenesTab(UiState& ui) {
    const float w = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x) * 0.5f;
    for (int i = 0; i < kPresetCount; ++i) {
        if (i % 2) ImGui::SameLine();
        char label[64];
        std::snprintf(label, sizeof(label), "%d  %s", (i + 1) % 10, kPresets[i].name);
        if (toggleButton(label, ui.currentPreset == i + 1, ImVec2(w, 34))) ui.pendingPreset = i + 1;
        help(kPresets[i].blurb);
    }
    ImGui::Spacing();
    if (ui.currentPreset >= 1 && ui.currentPreset <= kPresetCount) {
        ImGui::PushTextWrapPos(0);
        ImGui::TextColored(kDim, "%s", kPresets[ui.currentPreset - 1].blurb);
        if (!ui.presetNote.empty()) ImGui::TextColored(kAmber, "%s", ui.presetNote.c_str());
        ImGui::PopTextWrapPos();
    }
    ImGui::Spacing();
    if (ImGui::Button("Reload  (R)", ImVec2(w, 0))) ui.pendingPreset = ui.currentPreset;
    ImGui::SameLine();
    if (ImGui::Button("Clear all  (C)", ImVec2(w, 0))) ui.requestClear = true;
}

void simTab(Simulation& sim) {
    SimParams& p = sim.params;
    ImGui::SeparatorText("Time");
    ImGui::SliderFloat("Speed", &p.timeScale, 0.02f, 50.0f, "%.2fx", ImGuiSliderFlags_Logarithmic);
    help("Simulated time per real second  ( , / . to change)");
    float hz = 1.0f / p.dt;
    if (ImGui::SliderFloat("Step rate", &hz, 30.0f, 4000.0f, "%.0f Hz", ImGuiSliderFlags_Logarithmic))
        p.dt = 1.0f / hz;
    help("Nominal integration step = 1 / rate. Higher = more accurate, more CPU.");
    ImGui::SliderInt("Max steps/frame", &p.maxStepsPerFrame, 1, 512);
    ImGui::Checkbox("Adaptive step", &p.adaptiveDt);
    help("Shrinks the step during close encounters: h = eta * sqrt(L / |a|).");
    if (p.adaptiveDt) {
        ImGui::SameLine();
        ImGui::SetNextItemWidth(-1);
        ImGui::SliderFloat("##eta", &p.adaptiveEta, 0.005f, 0.3f, "eta %.3f", ImGuiSliderFlags_Logarithmic);
    }
    const char* ints[] = {"Velocity Verlet (2nd, symplectic)", "Yoshida (4th, symplectic)", "Runge-Kutta 4"};
    int integ = static_cast<int>(p.integrator);
    if (ImGui::Combo("Integrator", &integ, ints, 3)) p.integrator = static_cast<Integrator>(integ);
    help("Symplectic integrators keep energy bounded over long times; RK4 drifts slowly but is accurate per step.");

    ImGui::SeparatorText("Gravity");
    ImGui::SliderFloat("G", &p.G, 0.05f, 12.0f, "%.3f", ImGuiSliderFlags_Logarithmic);
    ImGui::SliderFloat("Softening", &p.softening, 0.001f, 2.0f, "%.3f", ImGuiSliderFlags_Logarithmic);
    help("Plummer softening: F = G m1 m2 r / (r^2 + eps^2)^(3/2). Prevents singular forces.");
    const char* solvers[] = {"Auto", "Direct O(N^2)", "Barnes-Hut O(N log N)"};
    int sol = static_cast<int>(p.solver);
    if (ImGui::Combo("Solver", &sol, solvers, 3)) p.solver = static_cast<Solver>(sol);
    if (p.solver != Solver::Direct) {
        ImGui::SliderFloat("Opening angle", &p.theta, 0.2f, 1.2f, "theta %.2f");
        help("Barnes-Hut accuracy: smaller = more accurate, slower.");
    }
    if (p.solver == Solver::Auto) ImGui::SliderInt("Tree above N", &p.autoTreeThreshold, 64, 4000);

    ImGui::SeparatorText("Relativity");
    ImGui::SliderFloat("Speed of light", &p.lightSpeed, 4.0f, 200.0f, "c = %.1f", ImGuiSliderFlags_Logarithmic);
    help("Sets Schwarzschild radii r_s = 2GM/c^2 (horizons, lensing, ISCO) and the strength of the GR term.");
    ImGui::Checkbox("1PN precession near black holes", &p.grCorrection);
    help("Adds the Schwarzschild correction a *= 1 + 3h^2/(c^2 r^2), giving the GR perihelion advance "
         "6 pi G M / (c^2 a (1-e^2)) per orbit.");

    ImGui::SeparatorText("Collisions");
    const char* modes[] = {"Merge (perfectly inelastic)", "Bounce", "Pass through"};
    int cm = static_cast<int>(p.collisions);
    if (ImGui::Combo("Mode", &cm, modes, 3)) p.collisions = static_cast<CollisionMode>(cm);
    help("Black holes always swallow. Stars absorb planets unless collisions are off.");
    if (p.collisions == CollisionMode::Bounce) ImGui::SliderFloat("Restitution", &p.restitution, 0.0f, 1.0f, "%.2f");
    ImGui::SliderFloat("Contact scale", &p.collisionSensitivity, 0.2f, 2.5f, "%.2f");
    ImGui::Checkbox("Tidal disruption (Roche limit)", &p.tidalDisruption);
    help("Bodies closer than the Roche limit d = k R (M/m)^(1/3) to a much heavier body are torn apart "
         "(k = 2.44 for fluid stars & gas giants, 1.26 for rigid rocky planets).");
}

void spawnTab(SpawnConfig& spawn) {
    const char* kinds[] = {"Planet", "Star", "Black hole", "Debris"};
    int k = static_cast<int>(spawn.kind);
    if (ImGui::Combo("Kind", &k, kinds, 4)) {
        spawn.kind = static_cast<Kind>(k);
        kindDefaults(spawn);
    }
    ImGui::SliderFloat("Mass", &spawn.mass, 0.001f, 400.0f, "%.3g", ImGuiSliderFlags_Logarithmic);
    ImGui::SliderFloat("Radius", &spawn.radius, 0.04f, 4.0f, "%.2f", ImGuiSliderFlags_Logarithmic);
    if (spawn.kind == Kind::Star) {
        if (ImGui::Button("Colour from mass (blackbody)")) spawn.color = blackbodyColor(starTemperature(spawn.mass));
        ImGui::SameLine();
        ImGui::TextColored(kDim, "%.0f K", static_cast<double>(starTemperature(spawn.mass)));
    }
    ImGui::ColorEdit3("Colour", &spawn.color.x, ImGuiColorEditFlags_NoInputs);
    ImGui::Checkbox("Auto circular orbit  (hold Shift)", &spawn.autoOrbit);
    help("Spawned bodies get the circular orbit velocity v = sqrt(G (M+m) / r) around the dominant attractor.");
    ImGui::Spacing();
    ImGui::PushTextWrapPos(0);
    ImGui::TextColored(kDim, "Left-drag on empty space: spawn. Drag length sets velocity. Left-click a body: select it.");
    ImGui::PopTextWrapPos();
}

void viewTab(OverlayFlags& o, Camera& cam) {
    ImGui::SeparatorText("Overlays");
    if (ImGui::BeginTable("ov", 2)) {
        auto cb = [](const char* l, bool* v) {
            ImGui::TableNextColumn();
            ImGui::Checkbox(l, v);
        };
        cb("Trails", &o.orbitTraces);
        cb("Kepler orbit", &o.osculatingOrbit);
        cb("Predicted paths", &o.predictedOrbits);
        cb("Potential grid", &o.potentialGrid);
        cb("Velocity", &o.velocityVectors);
        cb("Acceleration", &o.forceVectors);
        cb("Labels", &o.labels);
        cb("Floor", &o.showGridFloor);
        ImGui::EndTable();
    }
    if (o.orbitTraces) {
        ImGui::SliderInt("Trail length", &o.trailLength, 16, kTrailLength);
        ImGui::SliderFloat("Trail opacity", &o.trailFade, 0.1f, 1.5f, "%.2f");
    }
    ImGui::SeparatorText("Effects");
    if (ImGui::BeginTable("fx", 2)) {
        auto cb = [](const char* l, bool* v) {
            ImGui::TableNextColumn();
            ImGui::Checkbox(l, v);
        };
        cb("Bloom", &o.bloom);
        cb("Lensing", &o.lensing);
        cb("Accretion disks", &o.accretionDisks);
        cb("Starfield", &o.starfield);
        cb("Particles", &o.particles);
        ImGui::EndTable();
    }
    if (o.bloom) ImGui::SliderFloat("Bloom", &o.bloomStrength, 0.0f, 3.0f, "%.2f");
    if (o.lensing) ImGui::SliderFloat("Lens strength", &o.lensingStrength, 0.0f, 2.0f, "%.2f");
    ImGui::SliderFloat("Exposure", &o.exposure, 0.1f, 6.0f, "%.2f", ImGuiSliderFlags_Logarithmic);
    ImGui::SeparatorText("Camera");
    ImGui::SliderFloat("FOV", &cam.fovDeg, 20.0f, 100.0f, "%.0f deg");
    ImGui::SliderFloat("Auto-rotate", &cam.autoRotate, -0.5f, 0.5f, "%.2f rad/s");
}

void controlPanel(UiState& ui, Simulation& sim, OverlayFlags& overlay, SpawnConfig& spawn, Camera& cam,
                  const UiFonts& fonts) {
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(ImVec2(vp->WorkPos.x + 12, vp->WorkPos.y + 12), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(380, 640), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowBgAlpha(0.82f);
    if (!ImGui::Begin("N-Body Gravity")) {
        ImGui::End();
        return;
    }
    if (fonts.title) ImGui::PushFont(fonts.title);
    ImGui::TextColored(kAccent, "N-BODY");
    ImGui::SameLine();
    ImGui::TextUnformatted("GRAVITY");
    if (fonts.title) ImGui::PopFont();
    ImGui::SameLine(ImGui::GetContentRegionAvail().x - 40);
    if (ImGui::SmallButton("?")) ui.showHelp = !ui.showHelp;
    help("Keyboard & mouse reference (F1)");

    if (ImGui::BeginTabBar("tabs")) {
        if (ImGui::BeginTabItem("Scenes")) { scenesTab(ui); ImGui::EndTabItem(); }
        if (ImGui::BeginTabItem("Physics")) { simTab(sim); ImGui::EndTabItem(); }
        if (ImGui::BeginTabItem("Spawn")) { spawnTab(spawn); ImGui::EndTabItem(); }
        if (ImGui::BeginTabItem("View")) { viewTab(overlay, cam); ImGui::EndTabItem(); }
        ImGui::EndTabBar();
    }
    ImGui::End();
}

void diagnosticsPanel(UiState& ui, Simulation& sim, const RenderStats& rs, const UiFonts& fonts) {
    if (!ui.showDiagnostics) return;
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(ImVec2(vp->WorkPos.x + vp->WorkSize.x - 12, vp->WorkPos.y + vp->WorkSize.y - 12),
                            ImGuiCond_FirstUseEver, ImVec2(1, 1));
    ImGui::SetNextWindowSize(ImVec2(340, 0), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowBgAlpha(0.78f);
    if (!ImGui::Begin("Diagnostics", &ui.showDiagnostics, ImGuiWindowFlags_AlwaysAutoResize)) {
        ImGui::End();
        return;
    }
    const Diagnostics& d = ui.diag;
    const double drift = std::abs(d.energyDrift);
    const ImVec4 dc = drift < 1e-4 ? kGood : (drift < 1e-2 ? kAmber : kBad);

    if (fonts.mono) ImGui::PushFont(fonts.mono);
    if (ImGui::BeginTable("energy", 2, ImGuiTableFlags_SizingStretchProp)) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%+.3e", d.energyDrift);
        row("dE/E0", buf, dc);
        std::snprintf(buf, sizeof(buf), "%.5g", d.energy);
        row("Energy", buf);
        std::snprintf(buf, sizeof(buf), "%.4g  /  %.4g", d.kinetic, d.potential);
        row("K / U", buf);
        std::snprintf(buf, sizeof(buf), "%.3f", d.virialRatio);
        row("2K/|U|", buf, std::abs(d.virialRatio - 1.0) < 0.2 ? kGood : kDim);
        std::snprintf(buf, sizeof(buf), "%.3e", glm::length(d.momentum));
        row("|P|", buf);
        std::snprintf(buf, sizeof(buf), "%.5g", glm::length(d.angularMomentum));
        row("|L|", buf);
        std::snprintf(buf, sizeof(buf), "%.4g", d.totalMass);
        row("Total mass", buf);
        ImGui::EndTable();
    }
    if (fonts.mono) ImGui::PopFont();

    if (!ui.driftHistory.empty()) {
        float lo = 0, hi = 0;
        for (float v : ui.driftHistory) { lo = std::min(lo, v); hi = std::max(hi, v); }
        const float pad = std::max((hi - lo) * 0.1f, 1e-9f);
        ImGui::PushStyleColor(ImGuiCol_PlotLines, dc);
        ImGui::PlotLines("##drift", ui.driftHistory.data(), static_cast<int>(ui.driftHistory.size()), 0,
                         "energy drift", lo - pad, hi + pad, ImVec2(-1, 56));
        ImGui::PopStyleColor();
        ImGui::PushStyleColor(ImGuiCol_PlotLines, kAccent);
        ImGui::PlotLines("##kin", ui.kinHistory.data(), static_cast<int>(ui.kinHistory.size()), 0, "kinetic",
                         FLT_MAX, FLT_MAX, ImVec2(-1, 36));
        ImGui::PopStyleColor();
    }

    if (ImGui::CollapsingHeader("Performance")) {
        const StepStats& st = sim.stats();
        if (fonts.mono) ImGui::PushFont(fonts.mono);
        if (ImGui::BeginTable("perf", 2, ImGuiTableFlags_SizingStretchProp)) {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.2f ms  (%.1f fps)", ui.frameMs, ui.fps);
            row("Frame", buf);
            std::snprintf(buf, sizeof(buf), "%.2f ms  x%d = %.2f ms", st.stepMs, st.steps, st.frameMs);
            row("Physics", buf, st.lagging ? kBad : kGood);
            std::snprintf(buf, sizeof(buf), "%.2f ms", rs.gpuMs);
            row("GPU", buf);
            std::snprintf(buf, sizeof(buf), "%.3g", st.lastH);
            row("Step h", buf);
            row("Solver", st.usingTree ? "Barnes-Hut (" + std::to_string(st.treeNodes) + " nodes)" : "direct");
            row("Particles", std::to_string(rs.particles));
            row("Line verts", std::to_string(rs.lineVerts));
            row("MSAA", std::to_string(rs.msaa) + "x");
            ImGui::EndTable();
        }
        if (fonts.mono) ImGui::PopFont();
        ImGui::Checkbox("VSync", &ui.vsync);
    }
    ImGui::End();
}

void inspector(UiState& ui, Simulation& sim, const OrbitInfo& orbit, const UiFonts& fonts) {
    BodyStore& b = sim.bodies;
    const int i = ui.selectedId ? b.indexOf(ui.selectedId) : -1;
    if (i < 0) {
        ui.selectedId = 0;
        ui.follow = false;
        return;
    }
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(ImVec2(vp->WorkPos.x + vp->WorkSize.x - 12, vp->WorkPos.y + 60), ImGuiCond_FirstUseEver,
                            ImVec2(1, 0));
    ImGui::SetNextWindowSize(ImVec2(330, 0), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowBgAlpha(0.8f);
    bool open = true;
    if (!ImGui::Begin("Inspector", &open, ImGuiWindowFlags_AlwaysAutoResize)) {
        ImGui::End();
        return;
    }
    if (!open) {
        ui.selectedId = 0;
        ui.follow = false;
        ImGui::End();
        return;
    }
    const glm::vec3 c = BodyStore::unpackColor(b.color[i]);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 cp = ImGui::GetCursorScreenPos();
    dl->AddCircleFilled(ImVec2(cp.x + 9, cp.y + 11), 8, ImGui::ColorConvertFloat4ToU32(ImVec4(c.r, c.g, c.b, 1)));
    ImGui::Dummy(ImVec2(22, 22));
    ImGui::SameLine();
    if (fonts.title) ImGui::PushFont(fonts.title);
    ImGui::TextUnformatted(b.name[i].c_str());
    if (fonts.title) ImGui::PopFont();
    ImGui::TextColored(kDim, "%s  ·  id %u", kindName(b.kind[i]), b.id[i]);

    if (toggleButton("Follow (F)", ui.follow)) ui.follow = !ui.follow;
    ImGui::SameLine();
    if (ImGui::Button("Focus")) ui.requestFocus = true;
    ImGui::SameLine();
    if (ImGui::Button("Delete")) {
        b.alive[static_cast<std::size_t>(i)] = 0;
        b.compact();
        sim.invalidate();
        ui.selectedId = 0;
        ui.follow = false;
        ImGui::End();
        return;
    }

    if (fonts.mono) ImGui::PushFont(fonts.mono);
    if (ImGui::BeginTable("body", 2, ImGuiTableFlags_SizingStretchProp)) {
        row("Mass", fmtNum(b.mass[i], "%.4g"));
        row("Radius", fmtNum(b.radius[i], "%.3g"));
        if (b.kind[i] == Kind::BlackHole) {
            row("r_s = 2GM/c^2", fmtNum(schwarzschildRadius(b.mass[i], sim.params.G, sim.params.lightSpeed), "%.3g"));
            row("ISCO (3 r_s)", fmtNum(3.0f * schwarzschildRadius(b.mass[i], sim.params.G, sim.params.lightSpeed), "%.3g"));
        }
        if (b.kind[i] == Kind::Star) row("T_eff", fmtNum(starTemperature(b.mass[i]), "%.0f K"));
        row("Speed", fmtNum(glm::length(b.vel(i)), "%.4g"));
        row("|a|", fmtNum(glm::length(b.acc(i)), "%.4g"));
        const glm::vec3 p = b.pos(i);
        char buf[96];
        std::snprintf(buf, sizeof(buf), "%.2f, %.2f, %.2f", static_cast<double>(p.x), static_cast<double>(p.y),
                      static_cast<double>(p.z));
        row("Position", buf);
        ImGui::EndTable();
    }
    if (orbit.valid) {
        ImGui::SeparatorText("Osculating orbit");
        if (ImGui::BeginTable("orbit", 2, ImGuiTableFlags_SizingStretchProp)) {
            row("Around", b.name[static_cast<std::size_t>(orbit.primary)], kAccent);
            const bool bound = orbit.specificEnergy < 0 && orbit.eccentricity < 1;
            row("State", bound ? (orbit.eccentricity < 0.05f ? "bound · near-circular" : "bound · elliptic")
                               : "unbound · escaping",
                bound ? kGood : kAmber);
            row("Distance", fmtNum(orbit.distance, "%.4g"));
            row("a (semi-major)", fmtNum(orbit.semiMajor, "%.4g"));
            row("e", fmtNum(orbit.eccentricity, "%.4f"));
            row("i", fmtNum(orbit.inclinationDeg, "%.2f deg"));
            row("Periapsis", fmtNum(orbit.periapsis, "%.4g"), ImVec4(1.0f, 0.65f, 0.35f, 1));
            row("Apoapsis", fmtNum(orbit.apoapsis, "%.4g"), ImVec4(0.55f, 0.75f, 1.0f, 1));
            row("Period", fmtNum(orbit.period, "%.4g"));
            row("v / v_circ", fmtNum(orbit.relSpeed / std::max(orbit.circularSpeed, 1e-6f), "%.3f"));
            row("v_escape", fmtNum(orbit.escapeSpeed, "%.4g"));
            if (bound) row("Hill radius", fmtNum(orbit.hillRadius, "%.3g"));
            const Kind pk = b.kind[static_cast<std::size_t>(orbit.primary)];
            if (pk == Kind::BlackHole && bound) {
                const float a = orbit.semiMajor, e = orbit.eccentricity;
                const float rs = schwarzschildRadius(b.mass[static_cast<std::size_t>(orbit.primary)], sim.params.G,
                                                     sim.params.lightSpeed);
                // Δφ = 3π r_s / (a (1 − e²))  per orbit
                row("GR advance/orbit", fmtNum(glm::degrees(3.0f * 3.14159265f * rs / (a * (1 - e * e))), "%.3g deg"),
                    kAmber);
            }
            ImGui::EndTable();
        }
        if (fonts.mono) ImGui::PopFont();
        ImGui::Spacing();
        const int j = orbit.primary;
        if (ImGui::Button("Circularize")) {
            // Keep position; set velocity to the circular speed in the current orbital plane.
            const glm::vec3 r = b.pos(i) - b.pos(j);
            glm::vec3 hN = glm::length(orbit.hVec) > 1e-6f ? glm::normalize(orbit.hVec) : glm::vec3(0, 1, 0);
            const glm::vec3 t = glm::normalize(glm::cross(hN, r));
            b.setVel(i, b.vel(j) + t * orbit.circularSpeed);
            sim.invalidate();
        }
        help("Set velocity to v_circ = sqrt(G (M+m) / r) in the current orbital plane.");
        ImGui::SameLine();
        if (ImGui::Button("Prograde +10%")) {
            b.setVel(i, b.vel(j) + (b.vel(i) - b.vel(j)) * 1.1f);
            sim.invalidate();
        }
        ImGui::SameLine();
        if (ImGui::Button("Retro -10%")) {
            b.setVel(i, b.vel(j) + (b.vel(i) - b.vel(j)) * 0.9f);
            sim.invalidate();
        }
    } else if (fonts.mono) {
        ImGui::PopFont();
    }
    if (ImGui::Button("Clear trail")) b.resetTrail(static_cast<std::size_t>(i));
    ImGui::End();
}

void labels(UiState& ui, const Simulation& sim, const OverlayFlags& ov, const Camera& cam, const OrbitInfo& orbit) {
    const BodyStore& b = sim.bodies;
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    const float W = vp->Size.x, H = vp->Size.y;
    ImDrawList* dl = ImGui::GetBackgroundDrawList();
    const int sel = ui.selectedId ? b.indexOf(ui.selectedId) : -1;

    auto label = [&](int i, bool strong) {
        glm::vec2 s;
        float depth = 0;
        if (!cam.project(b.pos(i), W, H, s, &depth)) return;
        float r = b.radius[i];
        if (b.kind[i] == Kind::BlackHole) r = std::max(r, eventHorizon(b.mass[i], sim.params.G, sim.params.lightSpeed));
        const float pr = std::max(r * cam.pixelsPerUnitAt(depth, H), 3.0f);
        const ImVec2 anchor(s.x + pr * 0.72f, s.y - pr * 0.72f);
        const ImVec2 tip(anchor.x + 10, anchor.y - 10);
        const float a = strong ? 1.0f : 0.6f;
        dl->AddLine(anchor, tip, col32(kDim, 0.6f * a));
        const char* name = b.name[static_cast<std::size_t>(i)].c_str();
        dl->AddText(ImVec2(tip.x + 3, tip.y - ImGui::GetFontSize() * 0.6f), col32(ImVec4(0.9f, 0.93f, 1.0f, 1.0f), a), name);
    };

    if (ov.labels && !b.px.empty()) {
        const int n = static_cast<int>(b.size());
        if (n <= 40) {
            for (int i = 0; i < n; ++i)
                if (b.kind[i] != Kind::Debris && i != sel) label(i, false);
        } else {
            // Label the 10 heaviest bodies.
            std::vector<int> idx(static_cast<std::size_t>(n));
            for (int i = 0; i < n; ++i) idx[static_cast<std::size_t>(i)] = i;
            const int k = std::min(n, 10);
            std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                              [&](int x, int y) { return b.mass[x] > b.mass[y]; });
            // ...but only those that stand out (skip swarms of equal-mass stars).
            const float cut = k < n ? b.mass[idx[static_cast<std::size_t>(k)]] * 2.0f : 0.0f;
            for (int q = 0; q < k; ++q) {
                const int i = idx[static_cast<std::size_t>(q)];
                if (i != sel && b.mass[i] > cut) label(i, false);
            }
        }
    }

    if (sel >= 0) {
        glm::vec2 s;
        float depth = 0;
        if (cam.project(b.pos(sel), W, H, s, &depth)) {
            float r = b.radius[sel];
            if (b.kind[sel] == Kind::BlackHole) r = std::max(r, eventHorizon(b.mass[sel], sim.params.G, sim.params.lightSpeed));
            const float pr = std::max(r * cam.pixelsPerUnitAt(depth, H) + 6.0f, 10.0f);
            const float t = static_cast<float>(ImGui::GetTime());
            // Rotating bracket ring.
            for (int q = 0; q < 4; ++q) {
                const float a0 = t * 0.8f + static_cast<float>(q) * 1.5708f;
                dl->PathArcTo(ImVec2(s.x, s.y), pr, a0, a0 + 0.9f, 12);
                dl->PathStroke(col32(kAccent, 0.9f), 0, 2.0f);
            }
            label(sel, true);
        }
        if (orbit.valid && ov.osculatingOrbit) {
            const glm::vec3 c = b.pos(orbit.primary);
            const float e = orbit.eccentricity;
            if (e > 1e-3f) {
                const glm::vec3 P = orbit.eccVec / e;
                const float hl = glm::length(orbit.hVec);
                const float pRect = hl * hl / std::max(orbit.mu, 1e-6f);
                glm::vec2 sp;
                if (cam.project(c + P * (pRect / (1 + e)), W, H, sp))
                    dl->AddText(ImVec2(sp.x + 6, sp.y - 6), col32(ImVec4(1.0f, 0.65f, 0.35f, 1)), "Pe");
                if (e < 1 && cam.project(c - P * (pRect / (1 - e)), W, H, sp))
                    dl->AddText(ImVec2(sp.x + 6, sp.y - 6), col32(ImVec4(0.55f, 0.75f, 1.0f, 1)), "Ap");
            }
        }
    }
}

void toasts(UiState& ui, float dt) {
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    ImDrawList* dl = ImGui::GetForegroundDrawList();
    float y = vp->WorkPos.y + 64.0f;
    const float x = vp->WorkPos.x + vp->WorkSize.x * 0.5f;
    for (auto it = ui.toasts.begin(); it != ui.toasts.end();) {
        it->age += dt;
        if (it->age > 4.5f) {
            it = ui.toasts.erase(it);
            continue;
        }
        const float a = std::min({1.0f, it->age * 5.0f, (4.5f - it->age) * 1.5f});
        const ImVec2 ts = ImGui::CalcTextSize(it->text.c_str());
        const ImVec2 p0(x - ts.x * 0.5f - 14, y), p1(x + ts.x * 0.5f + 14, y + ts.y + 10);
        dl->AddRectFilled(p0, p1, IM_COL32(12, 16, 24, static_cast<int>(200 * a)), 10.0f);
        dl->AddRectFilled(p0, ImVec2(p0.x + 4, p1.y), col32(it->color, a), 10.0f, ImDrawFlags_RoundCornersLeft);
        dl->AddText(ImVec2(p0.x + 14, p0.y + 5), col32(ImVec4(0.95f, 0.96f, 1.0f, 1.0f), a), it->text.c_str());
        y += ts.y + 16;
        ++it;
    }
}

void helpOverlay(UiState& ui, const UiFonts& fonts) {
    if (!ui.showHelp) return;
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(ImVec2(vp->WorkPos.x + vp->WorkSize.x * 0.5f, vp->WorkPos.y + vp->WorkSize.y * 0.5f),
                            ImGuiCond_Always, ImVec2(0.5f, 0.5f));
    ImGui::SetNextWindowBgAlpha(0.92f);
    ImGui::Begin("Controls", &ui.showHelp,
                 ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoSavedSettings);
    const char* keys[][2] = {
        {"Left drag (empty)", "Spawn body; drag sets velocity"},
        {"Shift + left click", "Spawn on a circular orbit"},
        {"Left click (body)", "Select body"},
        {"Double click", "Select + follow"},
        {"Right drag", "Orbit camera"},
        {"Middle drag", "Pan"},
        {"Wheel", "Zoom"},
        {"W A S D / Q E", "Move camera target"},
        {"Space / N", "Pause / single step"},
        {", .", "Slower / faster time"},
        {"1 – 9, 0", "Load scene"},
        {"R / C", "Reload scene / clear"},
        {"F / Home", "Follow selection / reset camera"},
        {"Delete", "Remove selected body"},
        {"Tab / H", "Next body / hide HUD"},
        {"T / P / G", "Toggle trails / predictions / grid"},
        {"F12", "Save screenshot (PNG)"},
        {"F1", "This help"},
        {"Esc", "Deselect, then quit"},
    };
    if (ImGui::BeginTable("keys", 2, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingFixedFit)) {
        for (auto& k : keys) {
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            if (fonts.mono) ImGui::PushFont(fonts.mono);
            ImGui::TextColored(kAccent, "%s", k[0]);
            if (fonts.mono) ImGui::PopFont();
            ImGui::TableSetColumnIndex(1);
            ImGui::TextUnformatted(k[1]);
        }
        ImGui::EndTable();
    }
    ImGui::End();
}

} // namespace

void applyTheme(UiFonts& fonts, float dpiScale) {
    ImGuiIO& io = ImGui::GetIO();
    io.Fonts->Clear();
    const float s = std::max(dpiScale, 1.0f);
    ImFontConfig cfg;
    cfg.OversampleH = 2;
    cfg.OversampleV = 2;
    static const ImWchar ranges[] = {0x0020, 0x00FF, 0x0370, 0x03FF, 0x2000, 0x22FF, 0};
#ifdef NBODY_FONT_DIR
    const std::string dir = NBODY_FONT_DIR;
    fonts.regular = io.Fonts->AddFontFromFileTTF((dir + "/Roboto-Medium.ttf").c_str(), 16.0f * s, &cfg, ranges);
    fonts.mono = io.Fonts->AddFontFromFileTTF((dir + "/Cousine-Regular.ttf").c_str(), 15.0f * s, &cfg, ranges);
    fonts.title = io.Fonts->AddFontFromFileTTF((dir + "/Roboto-Medium.ttf").c_str(), 22.0f * s, &cfg, ranges);
#endif
    if (!fonts.regular) {
        fonts.regular = io.Fonts->AddFontDefault();
        fonts.mono = nullptr;
        fonts.title = nullptr;
    }

    ImGuiStyle& st = ImGui::GetStyle();
    st = ImGuiStyle();
    ImGui::StyleColorsDark(&st);
    st.WindowRounding = 10.0f;
    st.ChildRounding = 8.0f;
    st.FrameRounding = 6.0f;
    st.PopupRounding = 8.0f;
    st.GrabRounding = 6.0f;
    st.TabRounding = 6.0f;
    st.ScrollbarRounding = 8.0f;
    st.WindowBorderSize = 1.0f;
    st.FrameBorderSize = 0.0f;
    st.WindowPadding = ImVec2(14, 12);
    st.FramePadding = ImVec2(9, 5);
    st.ItemSpacing = ImVec2(8, 7);
    st.ItemInnerSpacing = ImVec2(6, 5);
    st.GrabMinSize = 10.0f;
    st.ScrollbarSize = 12.0f;
    st.WindowTitleAlign = ImVec2(0.02f, 0.5f);
    st.SeparatorTextBorderSize = 1.0f;
    st.SeparatorTextPadding = ImVec2(4, 4);

    ImVec4* c = st.Colors;
    const ImVec4 bg(0.045f, 0.055f, 0.08f, 1.0f);
    c[ImGuiCol_WindowBg] = bg;
    c[ImGuiCol_PopupBg] = ImVec4(0.06f, 0.07f, 0.1f, 0.97f);
    c[ImGuiCol_Border] = ImVec4(0.35f, 0.55f, 0.8f, 0.18f);
    c[ImGuiCol_TitleBg] = ImVec4(0.05f, 0.06f, 0.09f, 1.0f);
    c[ImGuiCol_TitleBgActive] = ImVec4(0.07f, 0.10f, 0.16f, 1.0f);
    c[ImGuiCol_TitleBgCollapsed] = bg;
    c[ImGuiCol_FrameBg] = ImVec4(0.11f, 0.14f, 0.20f, 0.9f);
    c[ImGuiCol_FrameBgHovered] = ImVec4(0.16f, 0.22f, 0.32f, 1.0f);
    c[ImGuiCol_FrameBgActive] = ImVec4(0.18f, 0.28f, 0.42f, 1.0f);
    c[ImGuiCol_Button] = ImVec4(0.13f, 0.17f, 0.25f, 0.95f);
    c[ImGuiCol_ButtonHovered] = ImVec4(0.20f, 0.32f, 0.48f, 1.0f);
    c[ImGuiCol_ButtonActive] = ImVec4(0.25f, 0.45f, 0.65f, 1.0f);
    c[ImGuiCol_Header] = ImVec4(0.15f, 0.22f, 0.33f, 0.8f);
    c[ImGuiCol_HeaderHovered] = ImVec4(0.20f, 0.32f, 0.48f, 0.9f);
    c[ImGuiCol_HeaderActive] = ImVec4(0.25f, 0.42f, 0.62f, 1.0f);
    c[ImGuiCol_SliderGrab] = kAccent;
    c[ImGuiCol_SliderGrabActive] = ImVec4(0.6f, 0.9f, 1.0f, 1.0f);
    c[ImGuiCol_CheckMark] = kAccent;
    c[ImGuiCol_Tab] = ImVec4(0.10f, 0.13f, 0.19f, 1.0f);
    c[ImGuiCol_TabHovered] = ImVec4(0.22f, 0.36f, 0.54f, 1.0f);
    c[ImGuiCol_TabSelected] = ImVec4(0.18f, 0.32f, 0.50f, 1.0f);
    c[ImGuiCol_TabSelectedOverline] = kAccent;
    c[ImGuiCol_Separator] = ImVec4(0.35f, 0.55f, 0.8f, 0.22f);
    c[ImGuiCol_Text] = ImVec4(0.90f, 0.93f, 0.98f, 1.0f);
    c[ImGuiCol_TextDisabled] = kDim;
    c[ImGuiCol_PlotLines] = kAccent;
    c[ImGuiCol_PlotHistogram] = kAmber;
    c[ImGuiCol_TableRowBg] = ImVec4(0, 0, 0, 0);
    c[ImGuiCol_TableRowBgAlt] = ImVec4(1, 1, 1, 0.03f);
    c[ImGuiCol_TableBorderLight] = ImVec4(1, 1, 1, 0.05f);
    c[ImGuiCol_ResizeGrip] = ImVec4(0.35f, 0.78f, 1.0f, 0.15f);
    st.ScaleAllSizes(s);
}

void pushHistory(UiState& ui) {
    auto push = [](std::vector<float>& v, float x) {
        v.push_back(x);
        if (v.size() > static_cast<std::size_t>(kHistory)) v.erase(v.begin());
    };
    push(ui.driftHistory, static_cast<float>(ui.diag.energyDrift));
    push(ui.energyHistory, static_cast<float>(ui.diag.energy));
    push(ui.kinHistory, static_cast<float>(ui.diag.kinetic));
    push(ui.potHistory, static_cast<float>(ui.diag.potential));
}

void addToasts(UiState& ui, const std::vector<SimEvent>& events, const BodyStore& bodies) {
    const bool small = bodies.size() < 200;
    for (const SimEvent& e : events) {
        std::string text;
        ImVec4 col = kAccent;
        switch (e.type) {
        case SimEvent::Type::Swallow:
            if (!small) continue;
            text = e.a + " swallowed " + e.b;
            col = kAmber;
            break;
        case SimEvent::Type::Merge:
            // Only narrate merges of named bodies (skip "Planet #12", fragments, asteroids).
            if (!small || e.b.find('#') != std::string::npos || e.b.find("fragment") != std::string::npos ||
                e.b.rfind("Asteroid", 0) == 0)
                continue;
            text = e.a + " merged with " + e.b;
            break;
        case SimEvent::Type::Disrupt:
            if (!small) continue;
            text = e.b + " torn apart by " + e.a + " (Roche limit)";
            col = kBad;
            break;
        case SimEvent::Type::Ignition:
            text = e.a + " ignited into a star!";
            col = ImVec4(1.0f, 0.9f, 0.5f, 1.0f);
            break;
        case SimEvent::Type::Collapse:
            text = e.a + " collapsed into a black hole!";
            col = ImVec4(0.7f, 0.6f, 1.0f, 1.0f);
            break;
        case SimEvent::Type::Bounce:
            continue;
        }
        ui.toasts.push_back({text, col, 0.0f});
        while (ui.toasts.size() > 5) ui.toasts.pop_front();
    }
}

void drawHud(UiState& ui, Simulation& sim, OverlayFlags& overlay, SpawnConfig& spawn, Camera& cam,
             const RenderStats& rstats, const OrbitInfo& orbit, const UiFonts& fonts, float dt) {
    if (ui.showHud) labels(ui, sim, overlay, cam, orbit);
    toasts(ui, dt);
    if (ui.spawning) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%s  m=%.3g  v=%.3g", kindName(spawn.kind), static_cast<double>(spawn.mass),
                      static_cast<double>(ui.spawnSpeed));
        ImGui::GetForegroundDrawList()->AddText(ImVec2(ui.spawnCursor.x + 16, ui.spawnCursor.y + 12),
                                                col32(kAmber), buf);
    }
    if (!ui.showHud) return;
    statusBar(ui, sim, fonts);
    controlPanel(ui, sim, overlay, spawn, cam, fonts);
    inspector(ui, sim, orbit, fonts);
    diagnosticsPanel(ui, sim, rstats, fonts);
    helpOverlay(ui, fonts);
}

} // namespace nbody
