#pragma once

#include "bodies.hpp"
#include "imgui.h"
#include "physics.hpp"
#include "presets.hpp"

#include <string>

namespace nbody {

inline bool drawUi(BodyStore& bodies, SimParams& params, OverlayFlags& overlay, SpawnConfig& spawn,
                   Diagnostics& diag, float fps, int& pendingPreset) {
    bool resetCamera = false;
    ImGui::SetNextWindowPos(ImVec2(14, 14), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(360, 640), ImGuiCond_FirstUseEver);
    ImGui::Begin("N-Body Control");

    ImGui::Text("FPS  %.0f    bodies  %d", fps, bodies.countAlive());
    ImGui::Text("E_kin %.3f  E_pot %.3f  E %.3f", diag.kinetic, diag.potential,
                diag.kinetic + diag.potential);
    ImGui::Text("|P| %.3f   COM (%.2f, %.2f, %.2f)", glm::length(diag.momentum), diag.com.x, diag.com.y,
                diag.com.z);
    ImGui::Separator();

    if (ImGui::Button(params.paused ? "Resume" : "Pause")) params.paused = !params.paused;
    ImGui::SameLine();
    if (ImGui::Button("Clear")) bodies.clear();
    ImGui::SameLine();
    if (ImGui::Button("Reset camera")) resetCamera = true;

    ImGui::SeparatorText("Presets");
    if (ImGui::Button("Earth + Black Hole", ImVec2(-1, 0))) pendingPreset = 1;
    if (ImGui::Button("Binary Star System", ImVec2(-1, 0))) pendingPreset = 2;
    if (ImGui::Button("Solar System", ImVec2(-1, 0))) pendingPreset = 3;
    if (ImGui::Button("Dense Cluster", ImVec2(-1, 0))) pendingPreset = 4;
    if (ImGui::Button("Figure-8 3-Body", ImVec2(-1, 0))) pendingPreset = 5;

    ImGui::SeparatorText("Physics");
    ImGui::SliderFloat("Sim speed dt", &params.dt, 0.0005f, 0.05f, "%.4f");
    ImGui::SliderInt("Substeps", &params.substeps, 1, 12);
    ImGui::SliderFloat("G", &params.G, 0.05f, 12.0f, "%.3f");
    ImGui::SliderFloat("Softening", &params.softening, 0.01f, 3.0f, "%.3f");
    ImGui::SliderFloat("Collision sense", &params.collisionSensitivity, 0.1f, 2.5f, "%.2f");
    ImGui::SliderFloat("Restitution", &params.restitution, 0.0f, 1.0f, "%.2f");
    ImGui::TextUnformatted(params.restitution < 0.5f ? "inelastic collisions" : "elastic collisions");
    const char* ints[] = {"Velocity Verlet", "RK4"};
    int integ = static_cast<int>(params.integrator);
    if (ImGui::Combo("Integrator", &integ, ints, 2))
        params.integrator = static_cast<Integrator>(integ);

    ImGui::SeparatorText("Overlays");
    ImGui::Checkbox("Velocity vectors", &overlay.velocityVectors);
    ImGui::Checkbox("Force vectors", &overlay.forceVectors);
    ImGui::Checkbox("Orbit traces", &overlay.orbitTraces);
    ImGui::Checkbox("Predicted orbits", &overlay.predictedOrbits);
    ImGui::Checkbox("Potential warp grid", &overlay.potentialGrid);
    ImGui::Checkbox("Accretion disks", &overlay.accretionDisks);
    ImGui::Checkbox("Reference floor", &overlay.showGridFloor);

    ImGui::SeparatorText("Spawn (LMB drag for velocity)");
    const char* kinds[] = {"Planet", "Star", "Black hole"};
    int k = static_cast<int>(spawn.kind);
    if (ImGui::Combo("Kind", &k, kinds, 3)) {
        spawn.kind = static_cast<Kind>(k);
        spawn.color = kindColor(spawn.kind);
        if (spawn.kind == Kind::Star) {
            spawn.mass = 18.0f;
            spawn.radius = 1.1f;
        } else if (spawn.kind == Kind::BlackHole) {
            spawn.mass = 80.0f;
            spawn.radius = 1.5f;
        } else {
            spawn.mass = 1.0f;
            spawn.radius = 0.35f;
        }
    }
    ImGui::SliderFloat("Mass", &spawn.mass, 0.05f, 200.0f, "%.2f");
    ImGui::SliderFloat("Radius", &spawn.radius, 0.08f, 4.0f, "%.2f");
    ImGui::ColorEdit3("Color", &spawn.color.x);

    ImGui::Separator();
    ImGui::TextWrapped("LMB drag spawn  |  RMB orbit  |  MMB pan  |  wheel zoom  |  WASD/QE move target  |  Space pause");
    ImGui::End();
    return resetCamera;
}

} // namespace nbody
