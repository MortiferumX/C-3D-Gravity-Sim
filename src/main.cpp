#include "camera.hpp"
#include "imgui_sfml.hpp"
#include "physics.hpp"
#include "presets.hpp"
#include "renderer.hpp"
#include "screenshot.hpp"
#include "ui.hpp"

#include "imgui.h"
#include "imgui_impl_opengl3.h"

#include <GL/glew.h>
#include <SFML/Window.hpp>

#ifdef NBODY_HAS_OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstring>
#include <ctime>
#include <iostream>
#include <string>
#include <stdexcept>

namespace {

using namespace nbody;

struct App {
    Simulation sim;
    OverlayFlags overlay;
    SpawnConfig spawn;
    Camera cam;
    UiState ui;
    SpawnPreview preview;
    Renderer renderer;
    std::vector<std::vector<glm::vec3>> predicted;
    OrbitInfo orbit;
    glm::vec3 followLast{0};
    bool followPrimed = false;
};

void loadScene(App& app, int id) {
    if (id < 1 || id > kPresetCount) return;
    const PresetHints h = loadPreset(id, app.sim.bodies, app.sim.params.G);
    SimParams& p = app.sim.params;
    p.softening = h.softening;
    p.dt = h.dt;
    p.timeScale = h.timeScale;
    p.integrator = h.integrator;
    p.grCorrection = h.grCorrection;
    p.collisions = h.collisions;
    p.lightSpeed = h.lightSpeed;
    app.overlay.orbitTraces = h.trails;
    app.overlay.potentialGrid = h.potentialGrid;
    app.overlay.accretionDisks = h.accretionDisks;
    app.cam.goalTarget = glm::vec3(0);
    app.cam.goalDistance = h.cameraDistance;
    app.cam.goalPitch = h.cameraPitch;
    app.sim.resetClock();
    app.sim.events.clear();
    app.renderer.clearParticles();
    app.predicted.clear();
    app.ui.selectedId = 0;
    app.ui.follow = false;
    app.ui.currentPreset = id;
    app.ui.presetNote = h.description;
    app.ui.driftHistory.clear();
    app.ui.kinHistory.clear();
    app.ui.potHistory.clear();
    app.ui.energyHistory.clear();
    app.ui.toasts.clear();
}

int pickBody(const App& app, const Camera::Ray& ray, float h) {
    const BodyStore& b = app.sim.bodies;
    int best = -1;
    float bestT = 1e30f;
    for (std::size_t i = 0; i < b.size(); ++i) {
        const glm::vec3 c = b.pos(static_cast<int>(i));
        const float dist = glm::length(c - ray.origin);
        float r = b.radius[i];
        if (b.kind[i] == Kind::BlackHole)
            r = std::max(r, eventHorizon(b.mass[i], app.sim.params.G, app.sim.params.lightSpeed));
        // Generous pick radius: at least 9 px on screen.
        r = std::max(r, 9.0f / app.cam.pixelsPerUnitAt(dist, h));
        float t;
        if (Camera::intersectSphere(ray, c, r, t) && t < bestT) {
            bestT = t;
            best = static_cast<int>(i);
        }
    }
    return best;
}

void moveTarget(App& app, float dt) {
    using sf::Keyboard::Key;
    Camera& cam = app.cam;
    glm::vec3 forward = cam.target - cam.position();
    forward.y = 0;
    forward = glm::length(forward) > 1e-4f ? glm::normalize(forward) : glm::vec3(0, 0, -1);
    const glm::vec3 right = glm::normalize(glm::cross(forward, glm::vec3(0, 1, 0)));
    const float s = cam.goalDistance * 0.6f * dt;
    glm::vec3 d(0);
    if (sf::Keyboard::isKeyPressed(Key::W)) d += forward;
    if (sf::Keyboard::isKeyPressed(Key::S)) d -= forward;
    if (sf::Keyboard::isKeyPressed(Key::A)) d -= right;
    if (sf::Keyboard::isKeyPressed(Key::D)) d += right;
    if (sf::Keyboard::isKeyPressed(Key::E)) d.y += 1;
    if (sf::Keyboard::isKeyPressed(Key::Q)) d.y -= 1;
    if (glm::dot(d, d) > 0) {
        cam.goalTarget += d * s;
        app.ui.follow = false;
    }
}

void cycleSelection(App& app, int dir) {
    const BodyStore& b = app.sim.bodies;
    std::vector<int> idx;
    for (std::size_t i = 0; i < b.size(); ++i)
        if (b.kind[i] != Kind::Debris) idx.push_back(static_cast<int>(i));
    if (idx.empty()) return;
    std::sort(idx.begin(), idx.end(), [&](int x, int y) { return b.mass[x] > b.mass[y]; });
    if (idx.size() > 64) idx.resize(64);
    const int cur = app.ui.selectedId ? b.indexOf(app.ui.selectedId) : -1;
    auto it = std::find(idx.begin(), idx.end(), cur);
    int k = it == idx.end() ? 0 : static_cast<int>(it - idx.begin()) + dir;
    k = (k % static_cast<int>(idx.size()) + static_cast<int>(idx.size())) % static_cast<int>(idx.size());
    app.ui.selectedId = b.id[static_cast<std::size_t>(idx[static_cast<std::size_t>(k)])];
}

void spawnBody(App& app, glm::vec3 pos, glm::vec3 vel, bool circular) {
    const SpawnConfig& s = app.spawn;
    if (circular) vel = app.sim.circularOrbitVelocity(pos, s.mass);
    app.sim.bodies.add(pos, vel, s.mass, s.radius, s.kind, s.color);
    app.sim.invalidate();
}

} // namespace

struct Args {
    int preset = 3;
    int frames = 0;          // >0: exit after N frames (with --screenshot)
    std::string screenshot;
    std::string select;      // select (and follow) a body by name
    float distance = -1, pitch = -100, yaw = -100;
    bool hideHud = false;
    bool noVsync = false;
    bool help = false;
};

Args parseArgs(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : ""; };
        if (!std::strcmp(argv[i], "--preset")) a.preset = std::atoi(next());
        else if (!std::strcmp(argv[i], "--frames")) a.frames = std::atoi(next());
        else if (!std::strcmp(argv[i], "--screenshot")) a.screenshot = next();
        else if (!std::strcmp(argv[i], "--select")) a.select = next();
        else if (!std::strcmp(argv[i], "--distance")) a.distance = static_cast<float>(std::atof(next()));
        else if (!std::strcmp(argv[i], "--pitch")) a.pitch = static_cast<float>(std::atof(next()));
        else if (!std::strcmp(argv[i], "--yaw")) a.yaw = static_cast<float>(std::atof(next()));
        else if (!std::strcmp(argv[i], "--no-hud")) a.hideHud = true;
        else if (!std::strcmp(argv[i], "--no-vsync")) a.noVsync = true;
        else if (!std::strcmp(argv[i], "--help") || !std::strcmp(argv[i], "-h")) a.help = true;
    }
    return a;
}

int main(int argc, char** argv) {
    const Args args = parseArgs(argc, argv);
    if (args.help) {
        std::cout << "usage: nbody-gravity [--preset 1-10] [--select NAME] [--distance D] [--pitch P] [--yaw Y]\n"
                     "                     [--no-hud] [--no-vsync] [--frames N --screenshot out.png]\n";
        return 0;
    }
    try {
#ifdef NBODY_HAS_OPENMP
        // Let the runtime use fewer threads when the machine is busy: oversubscribed
        // OpenMP barriers are far slower than running a little narrower.
        omp_set_dynamic(1);
#endif
        sf::ContextSettings settings;
        settings.depthBits = 24;
        settings.stencilBits = 8;
        settings.antiAliasingLevel = 0; // MSAA happens in our HDR framebuffer
        settings.majorVersion = 3;
        settings.minorVersion = 3;
        settings.attributeFlags = sf::ContextSettings::Core;

        sf::Window window(sf::VideoMode({1600u, 900u}), "N-Body Gravity", sf::Style::Default, sf::State::Windowed,
                          settings);
        window.setVerticalSyncEnabled(true);
        if (!window.setActive(true)) throw std::runtime_error("Failed to activate OpenGL context");

        glewExperimental = GL_TRUE;
        if (glewInit() != GLEW_OK) throw std::runtime_error("glewInit failed");
        glGetError();

        ImGuiSFML_Init(window);
        ImGui::GetIO().IniFilename = "nbody-gravity.ini";
        UiFonts fonts;
        applyTheme(fonts, window.getSize().y > 1500 ? 1.5f : 1.0f);
        ImGui_ImplOpenGL3_Init("#version 330");

        auto appPtr = std::make_unique<App>();
        App& app = *appPtr;
        app.renderer.init();
        app.renderer.resize(static_cast<int>(window.getSize().x), static_cast<int>(window.getSize().y));
        loadScene(app, std::clamp(args.preset, 1, kPresetCount));
        if (args.distance > 0) app.cam.goalDistance = args.distance;
        if (args.pitch > -99) app.cam.goalPitch = args.pitch;
        if (args.yaw > -99) app.cam.goalYaw = args.yaw;
        app.cam.target = app.cam.goalTarget;
        app.cam.distance = app.cam.goalDistance;
        app.cam.pitch = app.cam.goalPitch;
        app.cam.yaw = app.cam.goalYaw;
        app.ui.showHud = !args.hideHud;
        if (!args.select.empty()) {
            for (std::size_t i = 0; i < app.sim.bodies.size(); ++i)
                if (app.sim.bodies.name[i] == args.select) {
                    app.ui.selectedId = app.sim.bodies.id[i];
                    app.ui.follow = true;
                }
        }
        bool screenshotRequested = false;
        app.ui.vsync = !args.noVsync;

        bool orbiting = false, panning = false, spawning = false;
        sf::Vector2i prevMouse = sf::Mouse::getPosition(window);
        std::uint32_t lastClickId = 0;
        float lastClickTime = -10.0f;
        bool vsync = true;
        double frameSum = 0;
        int frameCount = 0;
        int frame = 0;

        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        auto last = start;
        float fpsAccum = 0;
        int fpsFrames = 0;

        while (window.isOpen()) {
            const auto now = Clock::now();
            const float dt = std::min(std::chrono::duration<float>(now - last).count(), 0.25f);
            const float realTime = std::chrono::duration<float>(now - start).count();
            last = now;
            fpsAccum += dt;
            ++fpsFrames;
            if (fpsAccum >= 0.25f) {
                app.ui.fps = static_cast<float>(fpsFrames) / fpsAccum;
                app.ui.frameMs = 1000.0f * fpsAccum / static_cast<float>(fpsFrames);
                fpsAccum = 0;
                fpsFrames = 0;
            }
            const auto size = window.getSize();
            const float W = static_cast<float>(size.x), H = static_cast<float>(size.y);

            // ───────── input ─────────
            while (const std::optional event = window.pollEvent()) {
                ImGuiSFML_ProcessEvent(*event);
                const ImGuiIO& io = ImGui::GetIO();
                if (event->is<sf::Event::Closed>()) window.close();
                if (const auto* e = event->getIf<sf::Event::Resized>())
                    app.renderer.resize(static_cast<int>(e->size.x), static_cast<int>(e->size.y));
                if (const auto* e = event->getIf<sf::Event::MouseWheelScrolled>()) {
                    if (!io.WantCaptureMouse && e->wheel == sf::Mouse::Wheel::Vertical) app.cam.zoom(e->delta);
                }
                if (const auto* e = event->getIf<sf::Event::MouseButtonPressed>()) {
                    if (io.WantCaptureMouse) continue;
                    prevMouse = e->position;
                    if (e->button == sf::Mouse::Button::Right) orbiting = true;
                    if (e->button == sf::Mouse::Button::Middle) panning = true;
                    if (e->button == sf::Mouse::Button::Left) {
                        const auto ray = app.cam.pickRay(static_cast<float>(e->position.x),
                                                         static_cast<float>(e->position.y), W, H);
                        const int hit = pickBody(app, ray, H);
                        const bool shift = sf::Keyboard::isKeyPressed(sf::Keyboard::Key::LShift) ||
                                           sf::Keyboard::isKeyPressed(sf::Keyboard::Key::RShift);
                        if (hit >= 0 && !shift) {
                            const std::uint32_t id = app.sim.bodies.id[static_cast<std::size_t>(hit)];
                            if (id == lastClickId && realTime - lastClickTime < 0.35f) {
                                app.ui.follow = true;
                                app.ui.requestFocus = true;
                            }
                            app.ui.selectedId = id;
                            lastClickId = id;
                            lastClickTime = realTime;
                        } else {
                            glm::vec3 p;
                            if (Camera::intersectPlane(ray, app.cam.target, {0, 1, 0}, p)) {
                                if (shift || app.spawn.autoOrbit) {
                                    spawnBody(app, p, glm::vec3(0), true);
                                } else {
                                    spawning = true;
                                    app.preview.active = true;
                                    app.preview.origin = p;
                                    app.preview.velocity = glm::vec3(0);
                                    app.preview.cfg = app.spawn;
                                }
                            }
                        }
                    }
                }
                if (const auto* e = event->getIf<sf::Event::MouseButtonReleased>()) {
                    if (e->button == sf::Mouse::Button::Right) orbiting = false;
                    if (e->button == sf::Mouse::Button::Middle) panning = false;
                    if (e->button == sf::Mouse::Button::Left && spawning) {
                        spawnBody(app, app.preview.origin, app.preview.velocity, false);
                        spawning = false;
                        app.preview.active = false;
                    }
                }
                if (const auto* e = event->getIf<sf::Event::MouseMoved>()) {
                    const sf::Vector2i delta = e->position - prevMouse;
                    prevMouse = e->position;
                    if (orbiting) app.cam.orbit(static_cast<float>(delta.x) * 0.005f, -static_cast<float>(delta.y) * 0.005f);
                    if (panning) {
                        app.cam.pan(static_cast<float>(delta.x), static_cast<float>(delta.y));
                        app.ui.follow = false;
                    }
                    if (spawning) {
                        const auto ray = app.cam.pickRay(static_cast<float>(e->position.x),
                                                         static_cast<float>(e->position.y), W, H);
                        glm::vec3 hit{};
                        if (Camera::intersectPlane(ray, app.preview.origin, {0, 1, 0}, hit))
                            app.preview.velocity = (hit - app.preview.origin) * 1.35f;
                    }
                }
                if (const auto* e = event->getIf<sf::Event::KeyPressed>()) {
                    if (io.WantCaptureKeyboard) continue;
                    using K = sf::Keyboard::Key;
                    SimParams& p = app.sim.params;
                    switch (e->code) {
                    case K::Space: p.paused = !p.paused; break;
                    case K::N: app.ui.requestStep = true; break;
                    case K::Comma: p.timeScale = std::max(p.timeScale / 1.5f, 0.02f); break;
                    case K::Period: p.timeScale = std::min(p.timeScale * 1.5f, 50.0f); break;
                    case K::C: app.ui.requestClear = true; break;
                    case K::R: app.ui.pendingPreset = app.ui.currentPreset; break;
                    case K::F: if (app.ui.selectedId) app.ui.follow = !app.ui.follow; break;
                    case K::Home: app.ui.requestResetCamera = true; break;
                    case K::Tab: cycleSelection(app, e->shift ? -1 : 1); break;
                    case K::H: app.ui.showHud = !app.ui.showHud; break;
                    case K::F1: app.ui.showHelp = !app.ui.showHelp; break;
                    case K::F12: screenshotRequested = true; break;
                    case K::T: app.overlay.orbitTraces = !app.overlay.orbitTraces; break;
                    case K::P: app.overlay.predictedOrbits = !app.overlay.predictedOrbits; break;
                    case K::G: app.overlay.potentialGrid = !app.overlay.potentialGrid; break;
                    case K::Delete: {
                        const int i = app.ui.selectedId ? app.sim.bodies.indexOf(app.ui.selectedId) : -1;
                        if (i >= 0) {
                            app.sim.bodies.alive[static_cast<std::size_t>(i)] = 0;
                            app.sim.bodies.compact();
                            app.sim.invalidate();
                            app.ui.selectedId = 0;
                            app.ui.follow = false;
                        }
                        break;
                    }
                    case K::Escape:
                        if (app.ui.showHelp) app.ui.showHelp = false;
                        else if (app.ui.selectedId) { app.ui.selectedId = 0; app.ui.follow = false; }
                        else window.close();
                        break;
                    default:
                        if (e->code >= K::Num1 && e->code <= K::Num9)
                            app.ui.pendingPreset = static_cast<int>(e->code) - static_cast<int>(K::Num1) + 1;
                        else if (e->code == K::Num0)
                            app.ui.pendingPreset = 10;
                        break;
                    }
                }
            }
            if (!window.isOpen()) break;

            // ───────── simulation ─────────
            moveTarget(app, dt);
            app.sim.advance(dt, app.overlay.orbitTraces);
            if (app.ui.requestStep) {
                app.ui.requestStep = false;
                if (!app.sim.bodies.px.empty()) {
                    app.sim.step(app.sim.params.dt);
                    if (app.overlay.orbitTraces)
                        for (std::size_t i = 0; i < app.sim.bodies.size(); ++i) app.sim.bodies.recordTrail(i);
                }
            }
            if (!app.sim.events.empty()) {
                if (app.overlay.particles) app.renderer.emit(app.sim.events, app.cam.distance);
                addToasts(app.ui, app.sim.events, app.sim.bodies);
                app.sim.events.clear();
            }
            const bool frozen = app.sim.params.paused;
            app.renderer.updateParticles(dt * std::clamp(app.sim.params.timeScale, 0.25f, 3.0f), frozen);

            int sel = app.ui.selectedId ? app.sim.bodies.indexOf(app.ui.selectedId) : -1;
            if (sel < 0) {
                app.ui.selectedId = 0;
                app.ui.follow = false;
            }
            // Follow: move the camera rigidly with the body, then ease toward centring it.
            if (app.ui.follow && sel >= 0) {
                const glm::vec3 p = app.sim.bodies.pos(sel);
                if (app.followPrimed) {
                    const glm::vec3 d = p - app.followLast;
                    app.cam.target += d;
                    app.cam.goalTarget += d;
                }
                app.cam.goalTarget = glm::mix(app.cam.goalTarget, p, 0.2f);
                app.followLast = p;
                app.followPrimed = true;
            } else {
                app.followPrimed = false;
            }
            if (app.ui.requestFocus && sel >= 0) {
                app.cam.goalTarget = app.sim.bodies.pos(sel);
                app.cam.goalDistance = std::max(app.sim.bodies.radius[static_cast<std::size_t>(sel)] * 14.0f, 3.0f);
            }
            app.ui.requestFocus = false;
            app.cam.update(dt);

            const int n = static_cast<int>(app.sim.bodies.size());
            const int diagEvery = n < 1000 ? 4 : (n < 4000 ? 15 : 45);
            if (frame % diagEvery == 0) {
                app.ui.diag = app.sim.computeDiagnostics();
                pushHistory(app.ui);
            }
            if (app.overlay.predictedOrbits) {
                if (frame % 5 == 0) app.sim.predict(360, app.sim.params.dt * 6.0f, 160, app.predicted);
            } else {
                app.predicted.clear();
            }
            app.orbit = sel >= 0 ? app.sim.orbitOf(sel) : OrbitInfo{};
            if (app.overlay.potentialGrid) app.sim.prepareFieldSampler(96);

            // ───────── UI ─────────
            ImGuiSFML_NewFrame(window, dt);
            ImGui_ImplOpenGL3_NewFrame();
            ImGui::NewFrame();
            app.ui.spawning = spawning;
            if (spawning) {
                app.ui.spawnSpeed = glm::length(app.preview.velocity);
                app.ui.spawnCursor = ImVec2(static_cast<float>(prevMouse.x), static_cast<float>(prevMouse.y));
            }
            drawHud(app.ui, app.sim, app.overlay, app.spawn, app.cam, app.renderer.stats(), app.orbit, fonts, dt);

            if (app.ui.requestResetCamera) {
                app.ui.requestResetCamera = false;
                const float d = app.cam.goalDistance;
                app.cam.goalTarget = glm::vec3(0);
                app.cam.goalYaw = 0.55f;
                app.cam.goalPitch = 0.42f;
                app.cam.goalDistance = std::max(d, 30.0f);
                app.ui.follow = false;
            }
            if (app.ui.requestClear) {
                app.ui.requestClear = false;
                app.sim.bodies.clear();
                app.sim.resetClock();
                app.renderer.clearParticles();
                app.ui.selectedId = 0;
                app.ui.follow = false;
            }
            if (app.ui.pendingPreset) {
                loadScene(app, app.ui.pendingPreset);
                app.ui.pendingPreset = 0;
            }
            if (app.ui.vsync != vsync) {
                vsync = app.ui.vsync;
                window.setVerticalSyncEnabled(vsync);
            }

            // ───────── render ─────────
            sel = app.ui.selectedId ? app.sim.bodies.indexOf(app.ui.selectedId) : -1;
            RenderInput in;
            in.sim = &app.sim;
            in.cam = &app.cam;
            in.overlay = &app.overlay;
            in.spawn = &app.preview;
            in.predicted = &app.predicted;
            in.selected = sel;
            in.orbit = &app.orbit;
            in.realTime = realTime;
            app.renderer.draw(in);

            ImGui::Render();
            ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
            const bool autoShot = args.frames > 0 && frame + 1 == args.frames;
            if (screenshotRequested || autoShot) {
                std::string path = args.screenshot;
                if (path.empty() || !autoShot) {
                    char buf[64];
                    const std::time_t tt = std::time(nullptr);
                    std::strftime(buf, sizeof(buf), "nbody-%Y%m%d-%H%M%S.png", std::localtime(&tt));
                    path = buf;
                }
                const bool ok = saveScreenshot(path, static_cast<int>(size.x), static_cast<int>(size.y));
                app.ui.toasts.push_back({ok ? "Saved " + path : "Screenshot failed", ImVec4(0.45f, 0.95f, 0.6f, 1.0f), 0.0f});
                screenshotRequested = false;
            }
            window.display();
            ++frame;
            if (frame > 30) {
                frameSum += dt;
                ++frameCount;
            }
            if (args.frames > 0 && frame >= args.frames) window.close();
        }

        if (args.frames > 0 && frameCount > 0)
            std::cout << "avg frame " << 1000.0 * frameSum / frameCount << " ms (" << frameCount / frameSum
                      << " fps), physics " << app.sim.stats().frameMs << " ms, gpu " << app.renderer.stats().gpuMs
                      << " ms, bodies " << app.sim.bodies.size() << "\n";
        app.renderer.shutdown();
        ImGui_ImplOpenGL3_Shutdown();
        ImGuiSFML_Shutdown();
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "fatal: " << ex.what() << '\n';
        return 1;
    }
}
