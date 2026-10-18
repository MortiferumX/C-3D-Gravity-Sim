#include "camera.hpp"
#include "imgui_sfml.hpp"
#include "physics.hpp"
#include "presets.hpp"
#include "renderer.hpp"
#include "ui.hpp"

#include "imgui.h"
#include "imgui_impl_opengl3.h"

#include <GL/glew.h>
#include <SFML/Window.hpp>

#include <chrono>
#include <iostream>
#include <stdexcept>

namespace {

void applyPreset(int id, nbody::BodyStore& bodies, const nbody::SimParams& params) {
    switch (id) {
    case 1: nbody::loadEarthBlackHole(bodies, params.G); break;
    case 2: nbody::loadBinaryStars(bodies, params.G); break;
    case 3: nbody::loadSolarSystem(bodies, params.G); break;
    case 4: nbody::loadCluster(bodies, params.G); break;
    case 5: nbody::loadFigureEight(bodies, params.G); break;
    default: break;
    }
}

void moveTarget(nbody::Camera& cam, float dt) {
    using sf::Keyboard::Key;
    glm::vec3 forward = glm::normalize(cam.target - cam.position());
    forward.y = 0;
    if (glm::length(forward) > 1e-4f) forward = glm::normalize(forward);
    glm::vec3 right = glm::normalize(glm::cross(forward, glm::vec3(0, 1, 0)));
    const float s = cam.distance * 0.35f * dt;
    if (sf::Keyboard::isKeyPressed(Key::W)) cam.target += forward * s;
    if (sf::Keyboard::isKeyPressed(Key::S)) cam.target -= forward * s;
    if (sf::Keyboard::isKeyPressed(Key::A)) cam.target -= right * s;
    if (sf::Keyboard::isKeyPressed(Key::D)) cam.target += right * s;
    if (sf::Keyboard::isKeyPressed(Key::E)) cam.target.y += s;
    if (sf::Keyboard::isKeyPressed(Key::Q)) cam.target.y -= s;
}

} // namespace

int main() {
    try {
        sf::ContextSettings settings;
        settings.depthBits = 24;
        settings.stencilBits = 8;
        settings.antiAliasingLevel = 4;
        settings.majorVersion = 3;
        settings.minorVersion = 3;
        settings.attributeFlags = sf::ContextSettings::Core;

        sf::Window window(sf::VideoMode({1600u, 900u}), "3D N-Body Gravity Engine", sf::Style::Default,
                          sf::State::Windowed, settings);
        window.setVerticalSyncEnabled(false);
        window.setFramerateLimit(0);
        if (!window.setActive(true))
            throw std::runtime_error("Failed to activate OpenGL context");

        glewExperimental = GL_TRUE;
        if (glewInit() != GLEW_OK)
            throw std::runtime_error("glewInit failed");
        glGetError();

        nbody::ImGuiSFML_Init(window);
        ImGui::StyleColorsDark();
        ImGui_ImplOpenGL3_Init("#version 330");

        nbody::Renderer renderer;
        renderer.init();
        renderer.resize(static_cast<int>(window.getSize().x), static_cast<int>(window.getSize().y));

        nbody::BodyStore bodies;
        nbody::SimParams params;
        nbody::OverlayFlags overlay;
        nbody::SpawnConfig spawn;
        nbody::Camera camera;
        nbody::SpawnPreview preview;
        nbody::Diagnostics diag{};
        std::vector<std::vector<glm::vec3>> predicted;

        applyPreset(3, bodies, params);

        bool orbiting = false, panning = false, spawning = false;
        glm::vec3 spawnHit{0};
        int pendingPreset = 0;
        int frame = 0;

        using Clock = std::chrono::steady_clock;
        auto last = Clock::now();
        float fps = 0, fpsAccum = 0;
        int fpsFrames = 0;

        while (window.isOpen()) {
            const auto now = Clock::now();
            const float dt = std::chrono::duration<float>(now - last).count();
            last = now;
            fpsAccum += dt;
            ++fpsFrames;
            if (fpsAccum >= 0.25f) {
                fps = static_cast<float>(fpsFrames) / fpsAccum;
                fpsAccum = 0;
                fpsFrames = 0;
            }

            while (const std::optional event = window.pollEvent()) {
                nbody::ImGuiSFML_ProcessEvent(*event);
                if (event->is<sf::Event::Closed>())
                    window.close();
                if (const auto* e = event->getIf<sf::Event::Resized>()) {
                    renderer.resize(static_cast<int>(e->size.x), static_cast<int>(e->size.y));
                }
                if (const auto* e = event->getIf<sf::Event::MouseWheelScrolled>()) {
                    if (!ImGui::GetIO().WantCaptureMouse && e->wheel == sf::Mouse::Wheel::Vertical)
                        camera.zoom(e->delta);
                }
                if (const auto* e = event->getIf<sf::Event::MouseButtonPressed>()) {
                    if (ImGui::GetIO().WantCaptureMouse) continue;
                    if (e->button == sf::Mouse::Button::Right) orbiting = true;
                    if (e->button == sf::Mouse::Button::Middle) panning = true;
                    if (e->button == sf::Mouse::Button::Left) {
                        const auto size = window.getSize();
                        const auto ray = camera.pickRay(static_cast<float>(e->position.x),
                                                        static_cast<float>(e->position.y),
                                                        static_cast<float>(size.x),
                                                        static_cast<float>(size.y));
                        if (nbody::Camera::intersectPlane(ray, camera.target, {0, 1, 0}, spawnHit)) {
                            spawning = true;
                            preview.active = true;
                            preview.origin = spawnHit;
                            preview.velocity = {0, 0, 0};
                            preview.cfg = spawn;
                        }
                    }
                }
                if (const auto* e = event->getIf<sf::Event::MouseButtonReleased>()) {
                    if (e->button == sf::Mouse::Button::Right) orbiting = false;
                    if (e->button == sf::Mouse::Button::Middle) panning = false;
                    if (e->button == sf::Mouse::Button::Left && spawning) {
                        bodies.add(preview.origin, preview.velocity, spawn.mass, spawn.radius, spawn.kind,
                                   spawn.color);
                        spawning = false;
                        preview.active = false;
                    }
                }
                if (const auto* e = event->getIf<sf::Event::MouseMoved>()) {
                    static sf::Vector2i prev = e->position;
                    const sf::Vector2i delta = e->position - prev;
                    prev = e->position;
                    if (orbiting) camera.orbit(delta.x * 0.005f, -delta.y * 0.005f);
                    if (panning) camera.pan(static_cast<float>(delta.x), static_cast<float>(delta.y));
                    if (spawning) {
                        const auto size = window.getSize();
                        const auto ray = camera.pickRay(static_cast<float>(e->position.x),
                                                        static_cast<float>(e->position.y),
                                                        static_cast<float>(size.x),
                                                        static_cast<float>(size.y));
                        glm::vec3 hit{};
                        if (nbody::Camera::intersectPlane(ray, camera.target, {0, 1, 0}, hit))
                            preview.velocity = (hit - preview.origin) * 1.35f;
                    }
                }
                if (const auto* e = event->getIf<sf::Event::KeyPressed>()) {
                    if (ImGui::GetIO().WantCaptureKeyboard) continue;
                    if (e->code == sf::Keyboard::Key::Space) params.paused = !params.paused;
                    if (e->code == sf::Keyboard::Key::C) bodies.clear();
                    if (e->code == sf::Keyboard::Key::R) applyPreset(3, bodies, params);
                    if (e->code == sf::Keyboard::Key::Num1) pendingPreset = 1;
                    if (e->code == sf::Keyboard::Key::Num2) pendingPreset = 2;
                    if (e->code == sf::Keyboard::Key::Num3) pendingPreset = 3;
                    if (e->code == sf::Keyboard::Key::Num4) pendingPreset = 4;
                    if (e->code == sf::Keyboard::Key::Num5) pendingPreset = 5;
                    if (e->code == sf::Keyboard::Key::Escape) window.close();
                }
            }

            moveTarget(camera, dt);

            nbody::ImGuiSFML_NewFrame(window, dt);
            ImGui_ImplOpenGL3_NewFrame();
            ImGui::NewFrame();

            const bool resetCam = nbody::drawUi(bodies, params, overlay, spawn, diag, fps, pendingPreset);
            if (resetCam) camera = nbody::Camera{};
            if (pendingPreset) {
                applyPreset(pendingPreset, bodies, params);
                pendingPreset = 0;
            }

            if (!params.paused && !bodies.px.empty()) {
                const int sub = std::max(1, params.substeps);
                const float h = params.dt / static_cast<float>(sub);
                for (int s = 0; s < sub; ++s)
                    nbody::stepSimulation(bodies, params, h, overlay.orbitTraces && s == sub - 1);
            }

            if (frame % 8 == 0)
                diag = nbody::computeDiagnostics(bodies, params);
            if (overlay.predictedOrbits && frame % 4 == 0)
                nbody::predictOrbits(bodies, params, 90, params.dt * 2.0f, predicted);
            else if (!overlay.predictedOrbits)
                predicted.clear();

            renderer.draw(bodies, camera, params, overlay, preview, predicted);

            ImGui::Render();
            ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
            window.display();
            ++frame;
        }

        renderer.shutdown();
        ImGui_ImplOpenGL3_Shutdown();
        nbody::ImGuiSFML_Shutdown();
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "fatal: " << ex.what() << '\n';
        return 1;
    }
}
