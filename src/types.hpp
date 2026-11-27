#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <glm/glm.hpp>

namespace nbody {

enum class Kind : std::uint8_t { Planet = 0, Star = 1, BlackHole = 2, Debris = 3 };

enum class Integrator : int { Verlet = 0, Yoshida4 = 1, RK4 = 2 };

enum class Solver : int { Auto = 0, Direct = 1, BarnesHut = 2 };

enum class CollisionMode : int { Merge = 0, Bounce = 1, None = 2 };

struct SimParams {
    // Physical constants (simulation units).
    float G = 2.8f;
    float lightSpeed = 18.0f;   // finite c: sets Schwarzschild radii, lensing and the 1PN term
    float softening = 0.15f;    // Plummer softening length

    // Time stepping.
    float dt = 1.0f / 480.0f;   // nominal integration step
    float timeScale = 1.0f;     // simulated time per real second
    int   maxStepsPerFrame = 64;
    bool  adaptiveDt = true;    // shrink step during close encounters
    float adaptiveEta = 0.05f;  // h <= eta * sqrt(L / |a|)
    bool  paused = false;
    Integrator integrator = Integrator::Verlet;

    // Gravity solver.
    Solver solver = Solver::Auto;
    float  theta = 0.6f;        // Barnes–Hut opening angle
    int    autoTreeThreshold = 3000;

    // Extra physics.
    bool  grCorrection = false; // Schwarzschild 1PN precession term near black holes
    bool  tidalDisruption = true;
    CollisionMode collisions = CollisionMode::Merge;
    float collisionSensitivity = 1.0f;
    float restitution = 0.35f;
};

struct OverlayFlags {
    bool forceVectors = false;
    bool velocityVectors = false;
    bool orbitTraces = true;
    bool predictedOrbits = false;
    bool osculatingOrbit = true;
    bool potentialGrid = true;
    bool accretionDisks = true;
    bool showGridFloor = false;
    bool starfield = true;
    bool bloom = true;
    bool lensing = true;
    bool particles = true;
    bool labels = true;
    float bloomStrength = 0.85f;
    float exposure = 1.0f;
    float lensingStrength = 1.0f;
    float trailFade = 1.0f;
    int   trailLength = 256;
};

struct SpawnConfig {
    Kind  kind = Kind::Planet;
    float mass = 1.0f;
    float radius = 0.35f;
    glm::vec3 color{0.45f, 0.72f, 1.0f};
    bool  autoOrbit = false; // spawn on a circular orbit around the dominant attractor
};

inline glm::vec3 kindColor(Kind k) {
    switch (k) {
    case Kind::Star:      return {1.00f, 0.86f, 0.42f};
    case Kind::BlackHole: return {0.08f, 0.08f, 0.10f};
    case Kind::Debris:    return {0.55f, 0.50f, 0.46f};
    case Kind::Planet:
    default:              return {0.42f, 0.70f, 1.00f};
    }
}

inline const char* kindName(Kind k) {
    switch (k) {
    case Kind::Star:      return "Star";
    case Kind::BlackHole: return "Black hole";
    case Kind::Debris:    return "Debris";
    case Kind::Planet:
    default:              return "Planet";
    }
}

// Schwarzschild radius r_s = 2GM/c².
inline float schwarzschildRadius(float mass, float G, float c) {
    return 2.0f * G * mass / (c * c);
}

// Effective capture radius used for collisions/rendering: the horizon, but never
// smaller than a minimum so tiny black holes stay visible and catchable.
inline float eventHorizon(float mass, float G, float c) {
    return std::max(schwarzschildRadius(mass, G, c), 0.12f * std::cbrt(mass));
}

// Main-sequence style mass→temperature mapping (T ∝ M^0.55, solar≈5800K at m=20).
inline float starTemperature(float mass) {
    return std::clamp(5800.0f * std::pow(std::max(mass, 0.01f) / 20.0f, 0.55f), 2400.0f, 40000.0f);
}

// Approximate blackbody colour (Tanner Helland fit), linear RGB in [0,1].
inline glm::vec3 blackbodyColor(float kelvin) {
    const float t = std::clamp(kelvin, 1000.0f, 40000.0f) / 100.0f;
    float r, g, b;
    if (t <= 66.0f) {
        r = 255.0f;
        g = 99.4708025861f * std::log(t) - 161.1195681661f;
    } else {
        r = 329.698727446f * std::pow(t - 60.0f, -0.1332047592f);
        g = 288.1221695283f * std::pow(t - 60.0f, -0.0755148492f);
    }
    if (t >= 66.0f)
        b = 255.0f;
    else if (t <= 19.0f)
        b = 0.0f;
    else
        b = 138.5177312231f * std::log(t - 10.0f) - 305.0447927307f;
    const auto n = [](float v) {
        const float s = std::clamp(v, 0.0f, 255.0f) / 255.0f;
        return s * s; // approximate sRGB → linear
    };
    return {n(r), n(g), n(b)};
}

} // namespace nbody
