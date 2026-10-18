#pragma once

#include "bodies.hpp"

#include <cmath>
#include <random>

namespace nbody {

inline glm::vec3 orbitalVelocity(glm::vec3 rel, float parentMass, float G) {
    const float r = glm::length(rel);
    if (r < 1e-5f) return {0, 0, 0};
    const float speed = std::sqrt(G * parentMass / r);
    glm::vec3 tangent = glm::cross(glm::normalize(rel), glm::vec3(0, 1, 0));
    if (glm::length(tangent) < 1e-4f)
        tangent = glm::cross(glm::normalize(rel), glm::vec3(1, 0, 0));
    return glm::normalize(tangent) * speed;
}

inline void recenter(BodyStore& b) {
    glm::vec3 p{0}, v{0};
    float m = 0;
    for (std::size_t i = 0; i < b.size(); ++i) {
        m += b.mass[i];
        p += b.mass[i] * b.pos(static_cast<int>(i));
        v += b.mass[i] * b.vel(static_cast<int>(i));
    }
    if (m <= 0) return;
    p /= m;
    v /= m;
    for (std::size_t i = 0; i < b.size(); ++i) {
        b.px[i] -= p.x; b.py[i] -= p.y; b.pz[i] -= p.z;
        b.vx[i] -= v.x; b.vy[i] -= v.y; b.vz[i] -= v.z;
    }
}

inline void loadEarthBlackHole(BodyStore& b, float G) {
    b.clear();
    b.add({0, 0, 0}, {0, 0, 0}, 120.0f, 1.6f, Kind::BlackHole, kindColor(Kind::BlackHole));
    const glm::vec3 p{14.0f, 0.4f, 0.0f};
    b.add(p, orbitalVelocity(p, 120.0f, G) * 0.92f, 1.0f, 0.38f, Kind::Planet, {0.35f, 0.55f, 1.0f});
}

inline void loadBinaryStars(BodyStore& b, float G) {
    b.clear();
    const float m = 40.0f;
    const float sep = 8.0f;
    const float v = 0.5f * std::sqrt(G * (m + m) / sep);
    b.add({-sep * 0.5f, 0, 0}, {0, 0, v}, m, 1.4f, Kind::Star, {1.0f, 0.78f, 0.35f});
    b.add({sep * 0.5f, 0, 0}, {0, 0, -v}, m, 1.2f, Kind::Star, {1.0f, 0.55f, 0.28f});
    const glm::vec3 p{0, 0, 16.0f};
    b.add(p, orbitalVelocity(p, m * 2, G) + glm::vec3(0, 0.4f, 0), 0.8f, 0.32f, Kind::Planet,
          {0.6f, 0.85f, 1.0f});
    recenter(b);
}

inline void loadSolarSystem(BodyStore& b, float G) {
    b.clear();
    const float sunM = 220.0f;
    b.add({0, 0, 0}, {0, 0, 0}, sunM, 2.2f, Kind::Star, {1.0f, 0.88f, 0.45f});
    struct P { float r, m, rad, inc; glm::vec3 c; };
    const P planets[] = {
        {6.5f,  0.4f, 0.22f, 0.04f, {0.7f, 0.7f, 0.72f}},
        {9.0f,  0.7f, 0.28f, 0.02f, {0.95f, 0.8f, 0.45f}},
        {12.5f, 1.0f, 0.32f, 0.00f, {0.3f, 0.55f, 1.0f}},
        {16.0f, 0.5f, 0.26f, 0.03f, {0.9f, 0.4f, 0.25f}},
        {22.0f, 8.0f, 0.85f, 0.02f, {0.85f, 0.7f, 0.5f}},
        {28.0f, 5.0f, 0.72f, 0.04f, {0.9f, 0.82f, 0.55f}},
        {34.0f, 3.0f, 0.50f, 0.01f, {0.5f, 0.8f, 0.9f}},
        {40.0f, 3.0f, 0.48f, 0.03f, {0.35f, 0.45f, 1.0f}},
    };
    int k = 0;
    for (const auto& pl : planets) {
        const float ang = 0.7f * static_cast<float>(k++);
        const glm::vec3 p{pl.r * std::cos(ang), pl.r * std::sin(pl.inc), pl.r * std::sin(ang)};
        glm::vec3 vel = orbitalVelocity(p, sunM, G);
        if (k % 2 == 0) vel = -vel;
        b.add(p, vel, pl.m, pl.rad, Kind::Planet, pl.c);
    }
}

inline void loadCluster(BodyStore& b, float G) {
    b.clear();
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const float coreM = 90.0f;
    b.add({0, 0, 0}, {0, 0, 0}, coreM, 1.3f, Kind::BlackHole, kindColor(Kind::BlackHole));
    for (int i = 0; i < 48; ++i) {
        glm::vec3 p{dist(rng) * 22.0f, dist(rng) * 4.0f, dist(rng) * 22.0f};
        if (glm::length(p) < 4.0f) p += glm::vec3(6, 0, 0);
        const bool star = (i % 9 == 0);
        const float m = star ? 6.0f : 0.35f + 0.5f * std::abs(dist(rng));
        glm::vec3 v = orbitalVelocity(p, coreM, G) * (0.85f + 0.2f * dist(rng));
        v.y += dist(rng) * 0.3f;
        b.add(p, v, m, star ? 0.7f : 0.22f, star ? Kind::Star : Kind::Planet,
              star ? glm::vec3(1.0f, 0.7f, 0.3f)
                   : glm::vec3(0.4f + 0.4f * std::abs(dist(rng)), 0.55f, 0.9f));
    }
    recenter(b);
}

inline void loadFigureEight(BodyStore& b, float /*G*/) {
    // Chenciner–Montgomery 3-body choreography, scaled into the scene.
    b.clear();
    const float m = 12.0f;
    const glm::vec3 p1{-0.97000436f, 0.24308753f, 0.0f};
    const glm::vec3 v3{0.93240737f, 0.86473146f, 0.0f};
    const glm::vec3 v1 = -0.5f * v3;
    const float s = 8.0f;
    const float vs = 2.15f;
    b.add(p1 * s, v1 * vs, m, 0.7f, Kind::Star, {1.0f, 0.45f, 0.35f});
    b.add(-p1 * s, v1 * vs, m, 0.7f, Kind::Star, {0.45f, 0.85f, 1.0f});
    b.add({0, 0, 0}, v3 * vs, m, 0.7f, Kind::Star, {0.7f, 1.0f, 0.45f});
}

} // namespace nbody
