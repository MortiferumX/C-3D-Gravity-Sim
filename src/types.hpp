#pragma once

#include <cmath>
#include <cstdint>
#include <glm/glm.hpp>

namespace nbody {

enum class Kind : std::uint8_t { Planet = 0, Star = 1, BlackHole = 2 };

enum class Integrator : int { Verlet = 0, RK4 = 1 };

struct SimParams {
    float G = 2.8f;
    float dt = 1.0f / 120.0f;
    int   substeps = 4;
    float softening = 0.45f;
    float collisionSensitivity = 1.0f;
    float restitution = 0.28f;
    float lightSpeed = 18.0f; // used only for a Schwarzschild-like horizon scale
    bool  paused = false;
    Integrator integrator = Integrator::Verlet;
};

struct OverlayFlags {
    bool forceVectors = false;
    bool velocityVectors = true;
    bool orbitTraces = true;
    bool predictedOrbits = false;
    bool potentialGrid = true;
    bool accretionDisks = true;
    bool showGridFloor = true;
};

struct SpawnConfig {
    Kind  kind = Kind::Planet;
    float mass = 1.0f;
    float radius = 0.35f;
    glm::vec3 color{0.45f, 0.72f, 1.0f};
};

inline glm::vec3 kindColor(Kind k) {
    switch (k) {
    case Kind::Star:      return {1.00f, 0.86f, 0.42f};
    case Kind::BlackHole: return {0.08f, 0.08f, 0.10f};
    case Kind::Planet:
    default:              return {0.42f, 0.70f, 1.00f};
    }
}

inline float eventHorizon(float mass, float G, float c) {
    const float rs = 2.0f * G * mass / (c * c);
    return glm::max(rs, 0.12f * std::cbrt(mass));
}

} // namespace nbody
