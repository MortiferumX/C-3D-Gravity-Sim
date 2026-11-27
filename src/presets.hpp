#pragma once

#include "bodies.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <vector>

namespace nbody {

// Suggested settings that come with a preset.
struct PresetHints {
    float softening = 0.15f;
    float dt = 1.0f / 480.0f;
    float timeScale = 1.0f;
    float cameraDistance = 48.0f;
    float cameraPitch = 0.42f;
    bool trails = true;
    bool grCorrection = false;
    bool potentialGrid = true;
    bool accretionDisks = true;
    float lightSpeed = 18.0f;
    CollisionMode collisions = CollisionMode::Merge;
    Integrator integrator = Integrator::Verlet;
    std::string description;
};

struct PresetInfo {
    const char* name;
    const char* blurb;
};

inline constexpr PresetInfo kPresets[] = {
    {"Earth + Black Hole", "A planet on a slightly eccentric orbit around a black hole."},
    {"Binary Star", "Two stars in a circular binary with a circumbinary planet."},
    {"Solar System", "Eight planets, a moon and an asteroid belt."},
    {"Dense Cluster", "A black hole core inside a cloud of stars and planets."},
    {"Figure-8", "Chenciner–Montgomery periodic 3-body choreography."},
    {"Spiral Galaxy", "2 500 stars in a self-gravitating exponential disk."},
    {"Galaxy Collision", "Two disk galaxies on a close parabolic encounter."},
    {"Trojan Asteroids", "Sun–Jupiter system with asteroids librating at L4/L5."},
    {"Pythagorean 3-Body", "Burrau's problem: masses 3:4:5 released at rest. Chaotic: the outcome is exquisitely sensitive to step size and integrator."},
    {"GR Precession", "Eccentric orbit around a black hole with the 1PN term on."},
};
inline constexpr int kPresetCount = static_cast<int>(sizeof(kPresets) / sizeof(kPresets[0]));

namespace detail {

inline glm::vec3 tangentOf(glm::vec3 rel, glm::vec3 up = {0, 1, 0}) {
    // Prograde: counter-clockwise about `up` (angular momentum along +up).
    glm::vec3 t = glm::cross(up, glm::normalize(rel));
    if (glm::length(t) < 1e-4f) t = glm::cross(glm::vec3(1, 0, 0), glm::normalize(rel));
    return glm::normalize(t);
}

// Circular orbit speed v = sqrt(G (M + m) / r) — two-body, not test-particle.
inline glm::vec3 orbitalVelocity(glm::vec3 rel, float parentMass, float G, float selfMass = 0.0f,
                                 glm::vec3 up = {0, 1, 0}) {
    const float r = glm::length(rel);
    if (r < 1e-5f) return {0, 0, 0};
    return tangentOf(rel, up) * std::sqrt(G * (parentMass + selfMass) / r);
}

inline void recenter(BodyStore& b) {
    glm::dvec3 p{0}, v{0};
    double m = 0;
    for (std::size_t i = 0; i < b.size(); ++i) {
        m += b.mass[i];
        p += static_cast<double>(b.mass[i]) * glm::dvec3(b.pos(static_cast<int>(i)));
        v += static_cast<double>(b.mass[i]) * glm::dvec3(b.vel(static_cast<int>(i)));
    }
    if (m <= 0) return;
    const glm::vec3 pc(p / m), vc(v / m);
    for (std::size_t i = 0; i < b.size(); ++i) {
        b.px[i] -= pc.x; b.py[i] -= pc.y; b.pz[i] -= pc.z;
        b.vx[i] -= vc.x; b.vy[i] -= vc.y; b.vz[i] -= vc.z;
        b.resetTrail(i);
    }
}

// Rotation that maps +Y onto n.
inline glm::mat3 basisFor(glm::vec3 n) {
    n = glm::normalize(n);
    glm::vec3 t = std::abs(n.y) < 0.99f ? glm::normalize(glm::cross(glm::vec3(0, 1, 0), n)) : glm::vec3(1, 0, 0);
    glm::vec3 b = glm::cross(n, t);
    return glm::mat3(t, n, b);
}

// Exponential disk of stars around a central black hole. Velocities from the enclosed mass.
inline void addDiskGalaxy(BodyStore& b, float G, glm::vec3 center, glm::vec3 vel, glm::vec3 normal, int nStars,
                          float scaleR, float diskMass, float bhMass, glm::vec3 tintInner, glm::vec3 tintOuter,
                          std::uint32_t seed, const std::string& label) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> U(0.0f, 1.0f);
    std::normal_distribution<float> N(0.0f, 1.0f);
    const glm::mat3 R = basisFor(normal);

    b.add(center, vel, bhMass, 0.33f * std::cbrt(bhMass), Kind::BlackHole, kindColor(Kind::BlackHole),
          label + " core");

    std::vector<float> radii(static_cast<std::size_t>(nStars));
    for (auto& r : radii) {
        float rr;
        do {
            rr = -scaleR * std::log(1.0f - 0.995f * U(rng));
        } while (rr > 5.0f * scaleR);
        r = 2.5f + rr;
    }
    std::sort(radii.begin(), radii.end());
    const float m = diskMass / static_cast<float>(nStars);
    for (int k = 0; k < nStars; ++k) {
        const float r = radii[static_cast<std::size_t>(k)];
        const float ang = U(rng) * 6.2831853f;
        const float h = N(rng) * 0.08f * scaleR * std::exp(-r / (4.0f * scaleR)) * 2.0f;
        const glm::vec3 local(r * std::cos(ang), h, r * std::sin(ang));
        const float enclosed = bhMass + m * static_cast<float>(k);
        const float vc = std::sqrt(G * enclosed / r);
        glm::vec3 lv = detail::tangentOf(local) * vc;
        lv += glm::vec3(N(rng), N(rng) * 0.4f, N(rng)) * (0.06f * vc);
        const float t = std::clamp((r - 2.5f) / (3.5f * scaleR), 0.0f, 1.0f);
        glm::vec3 col = glm::mix(tintInner, tintOuter, t) * (0.75f + 0.35f * U(rng));
        b.add(center + R * local, vel + R * lv, m, 0.07f, Kind::Star, glm::clamp(col, glm::vec3(0), glm::vec3(1)),
              label + " star " + std::to_string(k));
    }
}

} // namespace detail

inline PresetHints loadEarthBlackHole(BodyStore& b, float G) {
    b.clear();
    b.add({0, 0, 0}, {0, 0, 0}, 120.0f, 1.6f, Kind::BlackHole, kindColor(Kind::BlackHole), "Gargantua");
    const glm::vec3 p{24.0f, 0.4f, 0.0f};
    b.add(p, detail::orbitalVelocity(p, 120.0f, G, 1.0f) * 0.92f, 1.0f, 0.38f, Kind::Planet, {0.35f, 0.55f, 1.0f},
          "Earth");
    detail::recenter(b);
    PresetHints h;
    h.cameraDistance = 70.0f;
    h.cameraPitch = 0.25f;
    return h;
}

inline PresetHints loadBinaryStars(BodyStore& b, float G) {
    b.clear();
    const float m = 40.0f;
    const float sep = 8.0f;
    const float v = std::sqrt(G * m / (2.0f * sep)); // each star: v² / (sep/2) = G m / sep²
    b.add({-sep * 0.5f, 0, 0}, {0, 0, v}, m, 1.4f, Kind::Star, blackbodyColor(starTemperature(m)), "Alpha");
    b.add({sep * 0.5f, 0, 0}, {0, 0, -v}, m, 1.2f, Kind::Star, blackbodyColor(starTemperature(m) * 0.8f), "Beta");
    const glm::vec3 p{0, 0, 22.0f};
    b.add(p, detail::orbitalVelocity(p, m * 2, G, 0.8f), 0.8f, 0.32f, Kind::Planet, {0.6f, 0.85f, 1.0f}, "Tatooine");
    detail::recenter(b);
    PresetHints h;
    h.cameraDistance = 55.0f;
    return h;
}

inline PresetHints loadSolarSystem(BodyStore& b, float G) {
    b.clear();
    const float sunM = 220.0f;
    b.add({0, 0, 0}, {0, 0, 0}, sunM, 2.2f, Kind::Star, {1.0f, 0.88f, 0.55f}, "Sun");
    struct P { const char* name; float r, m, rad, incDeg; glm::vec3 c; };
    const P planets[] = {
        // Spacing ≥ ~4 mutual Hill radii keeps the system dynamically stable.
        {"Mercury", 6.0f,  0.08f, 0.22f, 7.0f, {0.7f, 0.68f, 0.66f}},
        {"Venus",   9.0f,  0.35f, 0.28f, 3.4f, {0.95f, 0.8f, 0.5f}},
        {"Earth",   12.5f, 0.40f, 0.32f, 0.0f, {0.3f, 0.55f, 1.0f}},
        {"Mars",    16.5f, 0.10f, 0.26f, 1.9f, {0.9f, 0.42f, 0.25f}},
        {"Jupiter", 27.0f, 2.50f, 0.85f, 1.3f, {0.85f, 0.7f, 0.52f}},
        {"Saturn",  36.0f, 1.20f, 0.72f, 2.5f, {0.92f, 0.83f, 0.58f}},
        {"Uranus",  45.0f, 0.45f, 0.50f, 0.8f, {0.55f, 0.85f, 0.92f}},
        {"Neptune", 54.0f, 0.50f, 0.48f, 1.8f, {0.35f, 0.48f, 1.0f}},
    };
    int k = 0;
    for (const auto& pl : planets) {
        const float ang = 0.9f * static_cast<float>(k++);
        const float inc = glm::radians(pl.incDeg);
        // Rotate a circular orbit about the line of nodes (x axis) by the inclination.
        const glm::vec3 up(0.0f, std::cos(inc), std::sin(inc));
        const glm::vec3 flat(std::cos(ang), 0.0f, std::sin(ang));
        const glm::vec3 p = pl.r * glm::normalize(flat - up * glm::dot(flat, up));
        const glm::vec3 vel = detail::orbitalVelocity(p, sunM, G, pl.m, up);
        const int id = b.add(p, vel, pl.m, pl.rad, Kind::Planet, pl.c, pl.name);
        if (std::string(pl.name) == "Earth") {
            const glm::vec3 mp = p + glm::vec3(0.0f, 0.0f, 0.6f);
            b.add(mp, vel + detail::orbitalVelocity(mp - p, pl.m, G, 0.005f, up), 0.005f, 0.09f, Kind::Planet,
                  {0.75f, 0.75f, 0.72f}, "Moon");
        }
        (void)id;
    }
    // Asteroid belt between Mars and Jupiter.
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> U(0.0f, 1.0f);
    for (int i = 0; i < 260; ++i) {
        const float r = 19.5f + 3.5f * U(rng);
        const float a = U(rng) * 6.2831853f;
        const glm::vec3 p(r * std::cos(a), (U(rng) - 0.5f) * 0.8f, r * std::sin(a));
        const float shade = 0.4f + 0.25f * U(rng);
        b.add(p, detail::orbitalVelocity(p, sunM, G) * (0.995f + 0.01f * U(rng)), 0.0008f, 0.045f, Kind::Debris,
              {shade, shade * 0.93f, shade * 0.86f}, "Asteroid " + std::to_string(i + 1));
    }
    detail::recenter(b);
    PresetHints h;
    h.cameraDistance = 80.0f;
    return h;
}

inline PresetHints loadCluster(BodyStore& b, float G) {
    b.clear();
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const float coreM = 90.0f;
    b.add({0, 0, 0}, {0, 0, 0}, coreM, 1.3f, Kind::BlackHole, kindColor(Kind::BlackHole), "Core");
    for (int i = 0; i < 120; ++i) {
        glm::vec3 p{dist(rng) * 24.0f, dist(rng) * 4.0f, dist(rng) * 24.0f};
        if (glm::length(p) < 5.0f) p += glm::normalize(p + glm::vec3(0.1f)) * 5.0f;
        const bool star = (i % 9 == 0);
        const float m = star ? 6.0f : 0.35f + 0.5f * std::abs(dist(rng));
        glm::vec3 v = detail::orbitalVelocity(p, coreM, G, m) * (0.85f + 0.2f * dist(rng));
        v.y += dist(rng) * 0.3f;
        b.add(p, v, m, star ? 0.7f : 0.22f, star ? Kind::Star : Kind::Planet,
              star ? blackbodyColor(starTemperature(m) * (0.8f + 0.6f * std::abs(dist(rng))))
                   : glm::vec3(0.4f + 0.4f * std::abs(dist(rng)), 0.55f, 0.9f));
    }
    detail::recenter(b);
    PresetHints h;
    h.cameraDistance = 60.0f;
    h.lightSpeed = 30.0f;
    return h;
}

inline PresetHints loadFigureEight(BodyStore& b, float G) {
    // Chenciner–Montgomery 3-body choreography (G = m = 1), rescaled:
    // positions × s, velocities × sqrt(G m / s) keeps the solution exact.
    b.clear();
    const float m = 12.0f;
    const glm::vec3 p1{-0.97000436f, 0.24308753f, 0.0f};
    const glm::vec3 v3{0.93240737f, 0.86473146f, 0.0f};
    const glm::vec3 v1 = -0.5f * v3;
    const float s = 8.0f;
    const float vs = std::sqrt(G * m / s);
    auto toXZ = [](glm::vec3 v) { return glm::vec3(v.x, 0.0f, v.y); };
    b.add(toXZ(p1) * s, toXZ(v1) * vs, m, 0.7f, Kind::Star, {1.0f, 0.45f, 0.35f}, "Red");
    b.add(toXZ(-p1) * s, toXZ(v1) * vs, m, 0.7f, Kind::Star, {0.45f, 0.85f, 1.0f}, "Blue");
    b.add({0, 0, 0}, toXZ(v3) * vs, m, 0.7f, Kind::Star, {0.7f, 1.0f, 0.45f}, "Green");
    PresetHints h;
    h.softening = 0.01f;
    h.integrator = Integrator::Yoshida4;
    h.cameraDistance = 30.0f;
    h.cameraPitch = 1.1f;
    return h;
}

inline PresetHints loadGalaxy(BodyStore& b, float G) {
    b.clear();
    detail::addDiskGalaxy(b, G, {0, 0, 0}, {0, 0, 0}, {0, 1, 0}, 2500, 6.0f, 70.0f, 60.0f,
                          {1.0f, 0.82f, 0.55f}, {0.55f, 0.7f, 1.0f}, 99, "Milky");
    detail::recenter(b);
    PresetHints h;
    h.softening = 0.35f;
    h.dt = 1.0f / 75.0f;
    h.trails = false;
    h.potentialGrid = false;
    h.collisions = CollisionMode::None; // stellar collisions are negligible in galaxies
    h.accretionDisks = false;
    h.lightSpeed = 70.0f;
    h.cameraDistance = 80.0f;
    h.cameraPitch = 0.75f;
    return h;
}

inline PresetHints loadGalaxyCollision(BodyStore& b, float G) {
    b.clear();
    const float M = 35.0f + 30.0f;
    const glm::vec3 offset(30.0f, 0.0f, 10.0f);
    const float d = glm::length(2.0f * offset);
    const float vpar = std::sqrt(2.0f * G * (2.0f * M) / d) * 0.5f; // parabolic, split between both
    const glm::vec3 dir = glm::normalize(glm::vec3(-offset.z, 0.0f, offset.x));
    const glm::vec3 approach = -glm::normalize(offset);
    const glm::vec3 v = glm::normalize(approach * 0.8f + dir * 0.6f) * vpar;
    detail::addDiskGalaxy(b, G, -offset, -v, {0.2f, 1.0f, 0.1f}, 1300, 4.0f, 35.0f, 30.0f,
                          {1.0f, 0.8f, 0.5f}, {0.5f, 0.65f, 1.0f}, 3, "Andromeda");
    detail::addDiskGalaxy(b, G, offset, v, {-0.4f, 1.0f, 0.5f}, 1300, 4.0f, 35.0f, 30.0f,
                          {1.0f, 0.65f, 0.45f}, {0.85f, 0.55f, 1.0f}, 5, "Triangulum");
    detail::recenter(b);
    PresetHints h;
    h.softening = 0.35f;
    h.dt = 1.0f / 75.0f;
    h.trails = false;
    h.potentialGrid = false;
    h.collisions = CollisionMode::None; // stellar collisions are negligible in galaxies
    h.accretionDisks = false;
    h.lightSpeed = 70.0f;
    h.cameraDistance = 110.0f;
    h.cameraPitch = 0.9f;
    return h;
}

inline PresetHints loadTrojans(BodyStore& b, float G) {
    b.clear();
    // Mass ratio μ = 4/224 ≈ 0.018, safely below Routh's L4/L5 stability limit μ < 0.0385.
    const float sunM = 220.0f, jupM = 4.0f, a = 26.0f;
    // Place both on their circular two-body orbit about the barycentre.
    const float total = sunM + jupM;
    const float omega = std::sqrt(G * total / (a * a * a));
    const glm::vec3 jp(a * sunM / total, 0, 0), sp(-a * jupM / total, 0, 0);
    // Rigid rotation about the barycentre with Ω along +y (prograde).
    auto rotVel = [&](glm::vec3 p) { return glm::cross(glm::vec3(0, omega, 0), p); };
    b.add(sp, rotVel(sp), sunM, 2.2f, Kind::Star, {1.0f, 0.88f, 0.55f}, "Sun");
    b.add(jp, rotVel(jp), jupM, 0.85f, Kind::Planet, {0.85f, 0.7f, 0.52f}, "Jupiter");
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> U(-1.0f, 1.0f);
    int n = 0;
    for (float lag : {glm::radians(60.0f), glm::radians(-60.0f)}) {
        for (int i = 0; i < 30; ++i) {
            const float ang = lag + U(rng) * 0.15f;
            const float r = a * (1.0f + U(rng) * 0.02f);
            // L4/L5 sit at the Sun–Jupiter equilateral points; rotate Jupiter's position about the barycentre.
            glm::vec3 p(sp.x + r * std::cos(ang), U(rng) * 0.2f, r * std::sin(ang));
            b.add(p, rotVel(p), 0.0005f, 0.06f, Kind::Debris, {0.7f, 0.65f, 0.55f},
                  std::string(lag > 0 ? "Greek " : "Trojan ") + std::to_string(++n));
        }
    }
    detail::recenter(b);
    PresetHints h;
    h.cameraDistance = 70.0f;
    h.cameraPitch = 1.2f;
    h.collisions = CollisionMode::None;
    return h;
}

inline PresetHints loadPythagorean(BodyStore& b, float G) {
    // Burrau's problem (G = 1): masses 3,4,5 at (1,3), (-2,-1), (1,-1), at rest.
    // Rescaled to G_sim: keep positions × s, masses × (s / G) so the dynamics are identical up to time units.
    b.clear();
    const float s = 3.0f;
    const float mk = 4.0f * s / G;
    auto P = [&](float x, float y) { return glm::vec3(x * s, 0.0f, y * s); };
    b.add(P(1, 3), {0, 0, 0}, 3 * mk, 0.14f, Kind::Star, {1.0f, 0.5f, 0.35f}, "Three");
    b.add(P(-2, -1), {0, 0, 0}, 4 * mk, 0.16f, Kind::Star, {0.5f, 0.85f, 1.0f}, "Four");
    b.add(P(1, -1), {0, 0, 0}, 5 * mk, 0.18f, Kind::Star, {0.95f, 0.95f, 0.55f}, "Five");
    detail::recenter(b);
    PresetHints h;
    h.softening = 0.005f;
    h.dt = 1.0f / 960.0f;
    h.integrator = Integrator::Yoshida4;
    h.collisions = CollisionMode::None; // point masses: encounters get extremely close
    h.cameraDistance = 34.0f;
    h.cameraPitch = 1.2f;
    return h;
}

inline PresetHints loadPrecession(BodyStore& b, float G) {
    b.clear();
    const float M = 100.0f;
    b.add({0, 0, 0}, {0, 0, 0}, M, 1.2f, Kind::BlackHole, kindColor(Kind::BlackHole), "Sgr A*");
    // Start at apoapsis of an a=30, e=0.5 orbit: r_a = a(1+e), v_a = sqrt(GM/a · (1−e)/(1+e)).
    // Angular momentum stays well above the GR plunge limit sqrt(12)·GM/c.
    const float a = 30.0f, e = 0.5f;
    const glm::vec3 p(a * (1 + e), 0, 0);
    const float v = std::sqrt(G * (M + 0.2f) / a * (1 - e) / (1 + e));
    b.add(p, glm::vec3(0, 0, -v), 0.2f, 0.25f, Kind::Planet, {0.55f, 0.9f, 1.0f}, "S2");
    detail::recenter(b);
    PresetHints h;
    h.grCorrection = true;
    h.softening = 0.01f;
    h.integrator = Integrator::Yoshida4;
    h.cameraDistance = 95.0f;
    h.cameraPitch = 1.3f;
    h.timeScale = 4.0f;
    h.description = "Weak-field advance per orbit: 6πGM / (c²a(1−e²)) ≈ 41°; at this strong field the orbit precesses ≈ 62°. Raise c to approach the weak-field limit.";
    return h;
}

inline PresetHints loadPreset(int id, BodyStore& b, float G) {
    switch (id) {
    case 1: return loadEarthBlackHole(b, G);
    case 2: return loadBinaryStars(b, G);
    case 3: return loadSolarSystem(b, G);
    case 4: return loadCluster(b, G);
    case 5: return loadFigureEight(b, G);
    case 6: return loadGalaxy(b, G);
    case 7: return loadGalaxyCollision(b, G);
    case 8: return loadTrojans(b, G);
    case 9: return loadPythagorean(b, G);
    case 10: return loadPrecession(b, G);
    default: return {};
    }
}

} // namespace nbody
