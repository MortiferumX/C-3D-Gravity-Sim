#pragma once

#include "camera.hpp"
#include "physics.hpp"
#include "presets.hpp"
#include "renderer.hpp"

#include "imgui.h"

#include <cstdint>
#include <deque>
#include <string>
#include <vector>

namespace nbody {

struct UiFonts {
    ImFont* regular = nullptr;
    ImFont* mono = nullptr;
    ImFont* title = nullptr;
};

struct Toast {
    std::string text;
    ImVec4 color;
    float age = 0;
};

struct UiState {
    // Selection / camera.
    std::uint32_t selectedId = 0;
    bool follow = false;

    // Panels.
    bool showHud = true;
    bool showHelp = false;
    bool showDiagnostics = true;
    bool vsync = true;
    int currentPreset = 3;
    std::string presetNote;

    // Requests raised by the UI, consumed by main.
    int pendingPreset = 0;
    bool requestResetCamera = false;
    bool requestClear = false;
    bool requestStep = false;
    bool requestFocus = false;

    // Telemetry.
    float fps = 0;
    float frameMs = 0;
    Diagnostics diag{};
    std::vector<float> driftHistory, energyHistory, kinHistory, potHistory;
    std::deque<Toast> toasts;

    // Spawn drag feedback.
    bool spawning = false;
    float spawnSpeed = 0;
    ImVec2 spawnCursor{};
};

void applyTheme(UiFonts& fonts, float dpiScale);
void pushHistory(UiState& ui);
void addToasts(UiState& ui, const std::vector<SimEvent>& events, const BodyStore& bodies);

void drawHud(UiState& ui, Simulation& sim, OverlayFlags& overlay, SpawnConfig& spawn, Camera& cam,
             const RenderStats& rstats, const OrbitInfo& orbit, const UiFonts& fonts, float dt);

} // namespace nbody
