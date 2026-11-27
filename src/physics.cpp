#include "physics.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <utility>

#ifdef NBODY_HAS_OPENMP
#include <omp.h>
#define NBODY_PRAGMA(x) _Pragma(#x)
#else
#define NBODY_PRAGMA(x)
#endif

namespace nbody {
namespace {

constexpr float kStarIgnitionMass = 12.0f;   // merged planets ignite into a star
constexpr float kCollapseMass = 350.0f;      // merged stars collapse into a black hole
constexpr int kMaxBodies = 12000;

inline float starRadius(float m) { return 0.37f * std::cbrt(m); }
inline float holeRadius(float m) { return 0.33f * std::cbrt(m); }

// Yoshida (1990) 4th-order symplectic coefficients.
const double kW1 = 1.0 / (2.0 - std::cbrt(2.0));
const double kW0 = -std::cbrt(2.0) / (2.0 - std::cbrt(2.0));
const float kC[4] = {static_cast<float>(kW1 * 0.5), static_cast<float>((kW0 + kW1) * 0.5),
                     static_cast<float>((kW0 + kW1) * 0.5), static_cast<float>(kW1 * 0.5)};
const float kD[3] = {static_cast<float>(kW1), static_cast<float>(kW0), static_cast<float>(kW1)};

} // namespace

bool Simulation::useTree(int n) const {
    switch (params.solver) {
    case Solver::Direct: return false;
    case Solver::BarnesHut: return n > 16;
    case Solver::Auto:
    default: return n >= params.autoTreeThreshold;
    }
}

void Simulation::computeAccel(int n, const float* x, const float* y, const float* z, const float* vx,
                              const float* vy, const float* vz, const float* m, float* ax, float* ay,
                              float* az) {
    const float eps2 = std::max(params.softening * params.softening, 1e-6f);
    const float G = params.G;

    if (useTree(n)) {
        tree_.build(x, y, z, m, n);
        stats_.usingTree = true;
        stats_.treeNodes = tree_.nodeCount();
        tree_.accelAll(G, eps2, params.theta, ax, ay, az);
    } else {
        stats_.usingTree = false;
        stats_.treeNodes = 0;
        // Branch-free inner loop: self-interaction contributes 0 because dx=dy=dz=0.
        // Parallelise only when the O(N²) work dwarfs thread wake-up/barrier cost.
        NBODY_PRAGMA(omp parallel for schedule(static) if (n >= 384))
        for (int i = 0; i < n; ++i) {
            const float ix = x[i], iy = y[i], iz = z[i];
            float sx = 0, sy = 0, sz = 0;
            NBODY_PRAGMA(omp simd reduction(+ : sx, sy, sz))
            for (int j = 0; j < n; ++j) {
                const float dx = x[j] - ix;
                const float dy = y[j] - iy;
                const float dz = z[j] - iz;
                const float d2 = dx * dx + dy * dy + dz * dz + eps2;
                const float inv = 1.0f / std::sqrt(d2);
                const float s = m[j] * inv * inv * inv;
                sx += dx * s;
                sy += dy * s;
                sz += dz * s;
            }
            ax[i] = G * sx;
            ay[i] = G * sy;
            az[i] = G * sz;
        }
    }

    // First post-Newtonian (Schwarzschild) correction for orbits around black holes:
    //   a = -GM r̂ / r² · (1 + 3 h² / (c² r²)),  h = |r × v|
    // Reproduces the GR perihelion advance Δφ = 6πGM / (c² a (1 − e²)) per orbit.
    if (params.grCorrection && static_cast<std::size_t>(n) == bodies.size()) {
        bhIdx_.clear();
        for (int j = 0; j < n; ++j)
            if (bodies.kind[static_cast<std::size_t>(j)] == Kind::BlackHole) bhIdx_.push_back(j);
        if (!bhIdx_.empty()) {
            const float invC2 = 1.0f / (params.lightSpeed * params.lightSpeed);
            NBODY_PRAGMA(omp parallel for schedule(static) if (n > 2048))
            for (int i = 0; i < n; ++i) {
                for (int j : bhIdx_) {
                    if (j == i) continue;
                    const float dx = x[j] - x[i], dy = y[j] - y[i], dz = z[j] - z[i];
                    const float r2 = dx * dx + dy * dy + dz * dz + eps2;
                    const float rvx = vx[i] - vx[j], rvy = vy[i] - vy[j], rvz = vz[i] - vz[j];
                    const float hx = dy * rvz - dz * rvy;
                    const float hy = dz * rvx - dx * rvz;
                    const float hz = dx * rvy - dy * rvx;
                    const float h2 = hx * hx + hy * hy + hz * hz;
                    const float inv = 1.0f / std::sqrt(r2);
                    const float s = G * m[j] * inv * inv * inv * (3.0f * h2 * invC2 / r2);
                    ax[i] += dx * s;
                    ay[i] += dy * s;
                    az[i] += dz * s;
                }
            }
        }
    }
}

void Simulation::invalidate() {
    accelValid_ = false;
    accelUsable_ = false;
    baselineDirty_ = true;
}

void Simulation::resetClock() {
    time = 0;
    accumulator_ = 0;
    invalidate();
}

float Simulation::chooseStep() const {
    const float dt = params.dt;
    if (!params.adaptiveDt || bodies.size() < 2) return dt;
    const int n = static_cast<int>(bodies.size());
    const float soft = params.softening;
    // Few-body systems: the length scale is the nearest-neighbour distance (resolves hard
    // encounters); large N: the body's own size / softening length.
    const bool fewBody = n <= 64;
    float best = 1e30f; // min over L² / |a|²
    NBODY_PRAGMA(omp parallel for reduction(min : best) if (n > 2048))
    for (int i = 0; i < n; ++i) {
        const float a2 = bodies.ax[i] * bodies.ax[i] + bodies.ay[i] * bodies.ay[i] + bodies.az[i] * bodies.az[i];
        if (a2 <= 1e-12f) continue;
        float L = std::max(soft, bodies.radius[i] * 0.5f);
        if (fewBody) {
            float dmin2 = 1e30f;
            for (int j = 0; j < n; ++j) {
                if (j == i) continue;
                const float dx = bodies.px[j] - bodies.px[i], dy = bodies.py[j] - bodies.py[i],
                            dz = bodies.pz[j] - bodies.pz[i];
                dmin2 = std::min(dmin2, dx * dx + dy * dy + dz * dz);
            }
            L = std::max(std::sqrt(dmin2) + soft, 1e-4f);
        }
        best = std::min(best, (L * L) / a2);
    }
    if (best >= 1e29f) return dt;
    // h = eta * sqrt(L / |a|): the free-fall time across the relevant length scale.
    const float h = params.adaptiveEta * std::sqrt(std::sqrt(best));
    return std::clamp(h, dt / (fewBody ? 1024.0f : 64.0f), dt);
}

void Simulation::advance(float realDt, bool recordTrails) {
    stats_.steps = 0;
    stats_.lagging = false;
    stats_.frameMs = 0;
    if (params.paused || bodies.size() == 0) return;

    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    accumulator_ += static_cast<double>(std::min(realDt, 0.1f)) * params.timeScale;

    int steps = 0;
    const int maxSteps = std::max(1, params.maxStepsPerFrame);
    while (steps < maxSteps && !bodies.px.empty()) {
        if (!(currentKey() == lastKey_)) {
            if (keyInit_) baselineDirty_ = true; // physics changed: new energy baseline
            lastKey_ = currentKey();
            keyInit_ = true;
            accelValid_ = accelUsable_ = false;
        }
        if (!accelUsable_ && params.adaptiveDt) {
            const int n = static_cast<int>(bodies.size());
            computeAccel(n, bodies.px.data(), bodies.py.data(), bodies.pz.data(), bodies.vx.data(),
                         bodies.vy.data(), bodies.vz.data(), bodies.mass.data(), bodies.ax.data(),
                         bodies.ay.data(), bodies.az.data());
            accelValid_ = accelUsable_ = true;
        }
        const float h = chooseStep();
        if (accumulator_ < h) break;
        step(h);
        accumulator_ -= h;
        ++steps;
        stats_.lastH = h;
        const float ms = std::chrono::duration<float, std::milli>(Clock::now() - t0).count();
        if (ms > 14.0f) break; // keep the UI responsive
    }
    if (accumulator_ > static_cast<double>(params.dt) * 2.0) {
        stats_.lagging = true;
        accumulator_ = 0;
    }
    stats_.steps = steps;
    stats_.frameMs = std::chrono::duration<float, std::milli>(Clock::now() - t0).count();
    stats_.stepMs = steps > 0 ? stats_.frameMs / static_cast<float>(steps) : stats_.stepMs;

    if (steps > 0 && recordTrails)
        for (std::size_t i = 0; i < bodies.size(); ++i) bodies.recordTrail(i);
}

void Simulation::step(float h) {
    if (!(currentKey() == lastKey_)) {
        if (keyInit_) baselineDirty_ = true;
        lastKey_ = currentKey();
        keyInit_ = true;
        accelValid_ = accelUsable_ = false;
    }
    switch (params.integrator) {
    case Integrator::RK4: stepRK4(h); break;
    case Integrator::Yoshida4: stepYoshida(h); break;
    case Integrator::Verlet:
    default: stepVerlet(h); break;
    }
    time += h;
    resolveCollisions();
    if (params.tidalDisruption) tidalDisruption();
}

void Simulation::stepVerlet(float h) {
    // Kick–drift–kick leapfrog: one force evaluation per step (accelerations are cached).
    BodyStore& b = bodies;
    const int n = static_cast<int>(b.size());
    if (!accelValid_) {
        computeAccel(n, b.px.data(), b.py.data(), b.pz.data(), b.vx.data(), b.vy.data(), b.vz.data(),
                     b.mass.data(), b.ax.data(), b.ay.data(), b.az.data());
    }
    const float hh = 0.5f * h;
    for (int i = 0; i < n; ++i) {
        b.vx[i] += b.ax[i] * hh; b.vy[i] += b.ay[i] * hh; b.vz[i] += b.az[i] * hh;
        b.px[i] += b.vx[i] * h;  b.py[i] += b.vy[i] * h;  b.pz[i] += b.vz[i] * h;
    }
    computeAccel(n, b.px.data(), b.py.data(), b.pz.data(), b.vx.data(), b.vy.data(), b.vz.data(),
                 b.mass.data(), b.ax.data(), b.ay.data(), b.az.data());
    for (int i = 0; i < n; ++i) {
        b.vx[i] += b.ax[i] * hh; b.vy[i] += b.ay[i] * hh; b.vz[i] += b.az[i] * hh;
    }
    accelValid_ = accelUsable_ = true;
}

void Simulation::stepYoshida(float h) {
    BodyStore& b = bodies;
    const int n = static_cast<int>(b.size());
    for (int s = 0; s < 4; ++s) {
        const float c = kC[s] * h;
        for (int i = 0; i < n; ++i) {
            b.px[i] += b.vx[i] * c; b.py[i] += b.vy[i] * c; b.pz[i] += b.vz[i] * c;
        }
        if (s == 3) break;
        computeAccel(n, b.px.data(), b.py.data(), b.pz.data(), b.vx.data(), b.vy.data(), b.vz.data(),
                     b.mass.data(), b.ax.data(), b.ay.data(), b.az.data());
        const float d = kD[s] * h;
        for (int i = 0; i < n; ++i) {
            b.vx[i] += b.ax[i] * d; b.vy[i] += b.ay[i] * d; b.vz[i] += b.az[i] * d;
        }
    }
    accelValid_ = false; // cached accel is from the last kick, not the final positions
    accelUsable_ = true;
}

void Simulation::stepRK4(float h) {
    BodyStore& b = bodies;
    const int n = static_cast<int>(b.size());
    const auto sz = static_cast<std::size_t>(n);
    for (auto* v : {&x0_, &y0_, &z0_, &vx0_, &vy0_, &vz0_, &xt_, &yt_, &zt_, &vxt_, &vyt_, &vzt_})
        v->resize(sz);
    for (auto& k : k_) k.resize(sz);
    std::copy(b.px.begin(), b.px.end(), x0_.begin());
    std::copy(b.py.begin(), b.py.end(), y0_.begin());
    std::copy(b.pz.begin(), b.pz.end(), z0_.begin());
    std::copy(b.vx.begin(), b.vx.end(), vx0_.begin());
    std::copy(b.vy.begin(), b.vy.end(), vy0_.begin());
    std::copy(b.vz.begin(), b.vz.end(), vz0_.begin());

    float *k1x = k_[0].data(), *k1y = k_[1].data(), *k1z = k_[2].data();
    float *k2x = k_[3].data(), *k2y = k_[4].data(), *k2z = k_[5].data();
    float *k3x = k_[6].data(), *k3y = k_[7].data(), *k3z = k_[8].data();
    float *k4x = k_[9].data(), *k4y = k_[10].data(), *k4z = k_[11].data();
    const float* m = b.mass.data();

    computeAccel(n, x0_.data(), y0_.data(), z0_.data(), vx0_.data(), vy0_.data(), vz0_.data(), m, k1x, k1y, k1z);

    const float hh = 0.5f * h;
    for (int i = 0; i < n; ++i) {
        xt_[i] = x0_[i] + vx0_[i] * hh; yt_[i] = y0_[i] + vy0_[i] * hh; zt_[i] = z0_[i] + vz0_[i] * hh;
        vxt_[i] = vx0_[i] + k1x[i] * hh; vyt_[i] = vy0_[i] + k1y[i] * hh; vzt_[i] = vz0_[i] + k1z[i] * hh;
    }
    computeAccel(n, xt_.data(), yt_.data(), zt_.data(), vxt_.data(), vyt_.data(), vzt_.data(), m, k2x, k2y, k2z);

    for (int i = 0; i < n; ++i) {
        xt_[i] = x0_[i] + (vx0_[i] + k1x[i] * hh) * hh;
        yt_[i] = y0_[i] + (vy0_[i] + k1y[i] * hh) * hh;
        zt_[i] = z0_[i] + (vz0_[i] + k1z[i] * hh) * hh;
        vxt_[i] = vx0_[i] + k2x[i] * hh; vyt_[i] = vy0_[i] + k2y[i] * hh; vzt_[i] = vz0_[i] + k2z[i] * hh;
    }
    computeAccel(n, xt_.data(), yt_.data(), zt_.data(), vxt_.data(), vyt_.data(), vzt_.data(), m, k3x, k3y, k3z);

    for (int i = 0; i < n; ++i) {
        xt_[i] = x0_[i] + (vx0_[i] + k2x[i] * hh) * h;
        yt_[i] = y0_[i] + (vy0_[i] + k2y[i] * hh) * h;
        zt_[i] = z0_[i] + (vz0_[i] + k2z[i] * hh) * h;
        vxt_[i] = vx0_[i] + k3x[i] * h; vyt_[i] = vy0_[i] + k3y[i] * h; vzt_[i] = vz0_[i] + k3z[i] * h;
    }
    computeAccel(n, xt_.data(), yt_.data(), zt_.data(), vxt_.data(), vyt_.data(), vzt_.data(), m, k4x, k4y, k4z);

    const float h6 = h / 6.0f;
    for (int i = 0; i < n; ++i) {
        // Position stages use the stage velocities: v0, v0+k1 h/2, v0+k2 h/2, v0+k3 h.
        b.px[i] = x0_[i] + h6 * (6.0f * vx0_[i] + h * (k1x[i] + k2x[i] + k3x[i]));
        b.py[i] = y0_[i] + h6 * (6.0f * vy0_[i] + h * (k1y[i] + k2y[i] + k3y[i]));
        b.pz[i] = z0_[i] + h6 * (6.0f * vz0_[i] + h * (k1z[i] + k2z[i] + k3z[i]));
        b.vx[i] = vx0_[i] + h6 * (k1x[i] + 2 * k2x[i] + 2 * k3x[i] + k4x[i]);
        b.vy[i] = vy0_[i] + h6 * (k1y[i] + 2 * k2y[i] + 2 * k3y[i] + k4y[i]);
        b.vz[i] = vz0_[i] + h6 * (k1z[i] + 2 * k2z[i] + 2 * k3z[i] + k4z[i]);
        b.ax[i] = k4x[i]; b.ay[i] = k4y[i]; b.az[i] = k4z[i];
    }
    accelValid_ = false;
    accelUsable_ = true;
}

void Simulation::mergeInto(int keep, int eat) {
    BodyStore& b = bodies;
    const float mk = b.mass[keep], me = b.mass[eat];
    const float m = mk + me;
    const glm::vec3 vrel = b.vel(eat) - b.vel(keep);
    const float mu = mk * me / m;
    const float impact = 0.5f * mu * glm::dot(vrel, vrel);

    b.setVel(keep, (b.vel(keep) * mk + b.vel(eat) * me) / m);
    b.setPos(keep, (b.pos(keep) * mk + b.pos(eat) * me) / m);
    const float rk = b.radius[keep], re = b.radius[eat];
    b.radius[keep] = std::cbrt(rk * rk * rk + re * re * re);
    b.mass[keep] = m;

    const Kind kk = b.kind[keep], ke = b.kind[eat];
    SimEvent::Type type = SimEvent::Type::Merge;
    if (kk == Kind::BlackHole || ke == Kind::BlackHole) {
        type = SimEvent::Type::Swallow;
        b.kind[keep] = Kind::BlackHole;
        b.radius[keep] = std::max(rk, holeRadius(m) * 0.9f);
    } else if (kk == Kind::Star || ke == Kind::Star) {
        b.kind[keep] = Kind::Star;
        if (ke == Kind::Star && kk != Kind::Star) b.color[keep] = b.color[eat];
    } else {
        // Rocky bodies: mass-weighted colour blend.
        const glm::vec3 c = (BodyStore::unpackColor(b.color[keep]) * mk + BodyStore::unpackColor(b.color[eat]) * me) / m;
        b.color[keep] = BodyStore::packColor(c);
        if (b.kind[keep] == Kind::Debris && m > 0.4f) b.kind[keep] = Kind::Planet;
    }

    events.push_back({type, b.pos(keep), b.vel(keep),
                      type == SimEvent::Type::Swallow ? glm::vec3(1.0f, 0.55f, 0.2f)
                                                      : BodyStore::unpackColor(b.color[eat]),
                      impact, std::max(rk, re), b.name[keep], b.name[eat]});

    if (b.kind[keep] != Kind::Star && b.kind[keep] != Kind::BlackHole && m >= kStarIgnitionMass) {
        b.kind[keep] = Kind::Star;
        b.radius[keep] = std::max(b.radius[keep], starRadius(m));
        b.color[keep] = BodyStore::packColor(blackbodyColor(starTemperature(m)));
        events.push_back({SimEvent::Type::Ignition, b.pos(keep), b.vel(keep), {1.0f, 0.85f, 0.5f}, impact,
                          b.radius[keep], b.name[keep], {}});
    } else if (b.kind[keep] == Kind::Star && m >= kCollapseMass) {
        b.kind[keep] = Kind::BlackHole;
        b.radius[keep] = holeRadius(m);
        b.color[keep] = BodyStore::packColor(kindColor(Kind::BlackHole));
        events.push_back({SimEvent::Type::Collapse, b.pos(keep), b.vel(keep), {0.7f, 0.8f, 1.0f}, impact,
                          b.radius[keep] * 3.0f, b.name[keep], {}});
    }
    b.alive[static_cast<std::size_t>(eat)] = 0;
}

void Simulation::resolveCollisions() {
    BodyStore& b = bodies;
    const int n = static_cast<int>(b.size());
    if (n < 2) return;
    const float sense = params.collisionSensitivity;
    auto effR = [&](int i) {
        float r = b.radius[i];
        if (b.kind[i] == Kind::BlackHole) r = std::max(r, eventHorizon(b.mass[i], params.G, params.lightSpeed));
        return r * sense;
    };

    // Broad phase: sweep and prune along x — O(N log N) instead of O(N²).
    sweep_.resize(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) sweep_[i] = {b.px[i] - effR(i), i};
    std::sort(sweep_.begin(), sweep_.end());
    pairs_.clear();
    for (int a = 0; a < n; ++a) {
        const int i = sweep_[a].second;
        const float ri = effR(i);
        const float maxX = b.px[i] + ri;
        for (int c = a + 1; c < n && sweep_[c].first <= maxX; ++c) {
            const int j = sweep_[c].second;
            const float rj = effR(j);
            const float dx = b.px[j] - b.px[i], dy = b.py[j] - b.py[i], dz = b.pz[j] - b.pz[i];
            const float rr = ri + rj;
            if (dx * dx + dy * dy + dz * dz <= rr * rr) pairs_.emplace_back(i, j);
        }
    }
    if (pairs_.empty()) return;

    bool changed = false;
    for (auto [i, j] : pairs_) {
        if (!b.alive[static_cast<std::size_t>(i)] || !b.alive[static_cast<std::size_t>(j)]) continue;
        const glm::vec3 d = b.pos(j) - b.pos(i);
        const float d2 = glm::dot(d, d);
        const float minD = effR(i) + effR(j);
        if (d2 > minD * minD) continue;

        const bool hole = b.kind[i] == Kind::BlackHole || b.kind[j] == Kind::BlackHole;
        const bool star = b.kind[i] == Kind::Star || b.kind[j] == Kind::Star;
        const bool merge = hole || params.collisions == CollisionMode::Merge ||
                           (star && params.collisions != CollisionMode::None);
        if (merge) {
            int keep = b.mass[i] >= b.mass[j] ? i : j;
            if (b.kind[i] == Kind::BlackHole && b.kind[j] != Kind::BlackHole) keep = i;
            if (b.kind[j] == Kind::BlackHole && b.kind[i] != Kind::BlackHole) keep = j;
            mergeInto(keep, keep == i ? j : i);
            changed = true;
            continue;
        }
        if (params.collisions == CollisionMode::None || d2 < 1e-12f) continue;

        const float dist = std::sqrt(d2);
        const glm::vec3 nrm = d / dist;
        const float mi = b.mass[i], mj = b.mass[j];
        glm::vec3 vi = b.vel(i), vj = b.vel(j);
        const float rel = glm::dot(vi - vj, nrm);
        if (rel > 0.0f) {
            const float e = params.restitution;
            const float impulse = (1.0f + e) * rel / (1.0f / mi + 1.0f / mj);
            vi -= (impulse / mi) * nrm;
            vj += (impulse / mj) * nrm;
            b.setVel(i, vi);
            b.setVel(j, vj);
            if (rel > 0.4f) {
                const float mu = mi * mj / (mi + mj);
                events.push_back({SimEvent::Type::Bounce, b.pos(i) + nrm * b.radius[i], 0.5f * (vi + vj),
                                  0.5f * (BodyStore::unpackColor(b.color[i]) + BodyStore::unpackColor(b.color[j])),
                                  0.5f * mu * rel * rel * (1.0f - e * e), std::min(b.radius[i], b.radius[j]),
                                  b.name[i], b.name[j]});
            }
        }
        const float pen = minD - dist;
        const float inv = 1.0f / (mi + mj);
        b.setPos(i, b.pos(i) - nrm * pen * mj * inv);
        b.setPos(j, b.pos(j) + nrm * pen * mi * inv);
        changed = true;
    }
    if (changed) {
        b.compact();
        invalidate();
    }
}

void Simulation::tidalDisruption() {
    BodyStore& b = bodies;
    const int n = static_cast<int>(b.size());
    if (n < 2 || n > kMaxBodies - 16) return;

    // Heavy bodies that can tear things apart.
    heavy_.clear();
    for (int j = 0; j < n; ++j)
        if (b.mass[j] >= 4.0f) heavy_.push_back(j);
    if (heavy_.empty()) return;

    bool changed = false;
    std::uniform_real_distribution<float> U(-1.0f, 1.0f);
    for (int i = 0; i < n; ++i) {
        const Kind k = b.kind[i];
        if (k == Kind::BlackHole) continue;
        const float R = b.radius[i];
        const bool rocky = (k == Kind::Planet && R >= 0.12f) || (k == Kind::Debris && R >= 0.25f);
        const bool star = k == Kind::Star && R >= 0.25f;
        if (!rocky && !star) continue;
        for (int j : heavy_) {
            if (j == i || !b.alive[static_cast<std::size_t>(i)] || !b.alive[static_cast<std::size_t>(j)]) continue;
            if (b.size() + 8 > static_cast<std::size_t>(kMaxBodies)) break;
            if (star && b.kind[j] != Kind::BlackHole) continue; // only black holes shred stars
            const float M = b.mass[j], m = b.mass[i];
            if (M < 8.0f * m) continue;
            // Roche limit d = k R (M / m)^(1/3): k = 2.44 for fluid bodies (stars, gas giants),
            // k = 1.26 for rigid rocky bodies held together by material strength.
            const bool fluid = star || R >= 0.6f;
            const float roche = (fluid ? 2.44f : 1.26f) * R * std::cbrt(M / m);
            const glm::vec3 d = b.pos(i) - b.pos(j);
            const float dist = glm::length(d);
            float rj = b.radius[j];
            if (b.kind[j] == Kind::BlackHole) rj = std::max(rj, eventHorizon(M, params.G, params.lightSpeed));
            if (dist >= roche || dist <= rj + R) continue;

            // Shatter into 8 fragments (volume conserving: r' = R / 2).
            const glm::vec3 p = b.pos(i), v = b.vel(i);
            const glm::vec3 col = BodyStore::unpackColor(b.color[i]);
            const float shear = std::sqrt(params.G * M / (dist * dist * dist)); // tidal velocity gradient
            const float vesc = std::sqrt(2.0f * params.G * m / R);
            const std::string parent = b.name[i];
            const std::string fragName =
                parent.ends_with(" fragment") ? parent : parent + " fragment";
            b.alive[static_cast<std::size_t>(i)] = 0;
            for (int q = 0; q < 8; ++q) {
                glm::vec3 off((q & 1) ? 1.0f : -1.0f, (q & 2) ? 1.0f : -1.0f, (q & 4) ? 1.0f : -1.0f);
                off = off * (0.62f * R) + glm::vec3(U(rng_), U(rng_), U(rng_)) * (0.05f * R);
                const glm::vec3 radial = glm::normalize(d);
                const glm::vec3 dv = radial * glm::dot(off, radial) * shear * 2.0f +
                                     glm::vec3(U(rng_), U(rng_), U(rng_)) * (0.12f * vesc);
                const glm::vec3 c = glm::clamp(col * (0.8f + 0.25f * U(rng_)), glm::vec3(0), glm::vec3(1));
                b.add(p + off, v + dv, m / 8.0f, R * 0.5f, Kind::Debris, c, fragName);
            }
            events.push_back({SimEvent::Type::Disrupt, p, v, star ? glm::vec3(1.0f, 0.8f, 0.5f) : col,
                              0.5f * m * vesc * vesc, R, b.name[j], parent});
            changed = true;
        }
    }
    if (changed) {
        b.compact();
        invalidate();
    }
}

Diagnostics Simulation::computeDiagnostics() {
    Diagnostics d{};
    const BodyStore& b = bodies;
    const int n = static_cast<int>(b.size());
    if (n == 0) return d;
    glm::dvec3 com(0), P(0), L(0);
    double K = 0, M = 0;
    for (int i = 0; i < n; ++i) {
        const double m = b.mass[i];
        const glm::dvec3 v(b.vx[i], b.vy[i], b.vz[i]);
        const glm::dvec3 r(b.px[i], b.py[i], b.pz[i]);
        K += 0.5 * m * glm::dot(v, v);
        P += m * v;
        L += m * glm::cross(r, v);
        com += m * r;
        M += m;
    }
    const double eps2 = std::max(static_cast<double>(params.softening) * params.softening, 1e-6);
    double U = 0;
    if (n <= 4000) {
        NBODY_PRAGMA(omp parallel for reduction(+ : U) schedule(dynamic, 32) if (n > 768))
        for (int i = 0; i < n; ++i) {
            double u = 0;
            const double xi = b.px[i], yi = b.py[i], zi = b.pz[i];
            for (int j = i + 1; j < n; ++j) {
                const double dx = b.px[j] - xi, dy = b.py[j] - yi, dz = b.pz[j] - zi;
                u -= b.mass[j] / std::sqrt(dx * dx + dy * dy + dz * dz + eps2);
            }
            U += u * b.mass[i];
        }
        U *= params.G;
    } else {
        tree_.build(b.px.data(), b.py.data(), b.pz.data(), b.mass.data(), n);
        const float e2 = static_cast<float>(eps2);
        NBODY_PRAGMA(omp parallel for reduction(+ : U) schedule(dynamic, 64))
        for (int i = 0; i < n; ++i)
            U += 0.5 * b.mass[i] * tree_.potential(b.pos(i), params.G, e2, params.theta);
    }
    // With the 1PN term on, the conserved energy includes its potential
    // V = −G M m h² / (c² r³) (softened like the force), since h is conserved for a central force.
    if (params.grCorrection) {
        const double invC2 = 1.0 / (static_cast<double>(params.lightSpeed) * params.lightSpeed);
        for (int j = 0; j < n; ++j) {
            if (b.kind[static_cast<std::size_t>(j)] != Kind::BlackHole) continue;
            for (int i = 0; i < n; ++i) {
                if (i == j) continue;
                const glm::dvec3 r = glm::dvec3(b.pos(i) - b.pos(j));
                const glm::dvec3 v = glm::dvec3(b.vel(i) - b.vel(j));
                const glm::dvec3 h = glm::cross(r, v);
                const double r2 = glm::dot(r, r) + eps2;
                U -= params.G * b.mass[j] * b.mass[i] * glm::dot(h, h) * invC2 / (r2 * std::sqrt(r2));
            }
        }
    }
    d.kinetic = K;
    d.potential = U;
    d.energy = K + U;
    d.momentum = P;
    d.angularMomentum = L;
    d.totalMass = M;
    d.com = glm::vec3(com / M);
    d.virialRatio = U != 0 ? 2.0 * K / std::abs(U) : 0.0;
    if (baselineDirty_) {
        energy0_ = d.energy;
        baselineDirty_ = false;
    }
    d.energyDrift = energy0_ != 0 ? (d.energy - energy0_) / std::abs(energy0_) : 0.0;
    return d;
}

void Simulation::prepareFieldSampler(int maxBodies) {
    const int n = static_cast<int>(bodies.size());
    std::vector<int> idx(static_cast<std::size_t>(n));
    std::iota(idx.begin(), idx.end(), 0);
    const int k = std::min(n, maxBodies);
    if (k < n)
        std::nth_element(idx.begin(), idx.begin() + k, idx.end(),
                         [&](int a, int c) { return bodies.mass[a] > bodies.mass[c]; });
    // Bodies we skip still contribute: lump them into a single monopole at their COM.
    field_.clear();
    glm::vec3 restCom(0);
    float restMass = 0;
    for (int q = 0; q < n; ++q) {
        const int i = idx[static_cast<std::size_t>(q)];
        if (q < k)
            field_.emplace_back(bodies.pos(i), params.G * bodies.mass[i]);
        else {
            restCom += bodies.mass[i] * bodies.pos(i);
            restMass += bodies.mass[i];
        }
    }
    if (restMass > 0) field_.emplace_back(restCom / restMass, params.G * restMass);
}

float Simulation::fieldPotential(glm::vec3 p) const {
    const float eps2 = std::max(params.softening * params.softening, 0.04f);
    float pot = 0;
    for (const glm::vec4& f : field_) {
        const glm::vec3 d = p - glm::vec3(f);
        pot += f.w / std::sqrt(glm::dot(d, d) + eps2);
    }
    return pot;
}

void Simulation::predict(int steps, float h, int maxBodies, std::vector<std::vector<glm::vec3>>& out) {
    const int n = static_cast<int>(bodies.size());
    out.assign(static_cast<std::size_t>(n), {});
    if (n == 0 || n > maxBodies) {
        out.clear();
        return;
    }
    std::vector<float> x = bodies.px, y = bodies.py, z = bodies.pz;
    std::vector<float> vx = bodies.vx, vy = bodies.vy, vz = bodies.vz;
    std::vector<float> ax(static_cast<std::size_t>(n)), ay(ax), az(ax);
    const float* m = bodies.mass.data();
    for (auto& o : out) o.reserve(static_cast<std::size_t>(steps));
    computeAccel(n, x.data(), y.data(), z.data(), vx.data(), vy.data(), vz.data(), m, ax.data(), ay.data(), az.data());
    const float hh = 0.5f * h;
    for (int s = 0; s < steps; ++s) {
        for (int i = 0; i < n; ++i) {
            vx[i] += ax[i] * hh; vy[i] += ay[i] * hh; vz[i] += az[i] * hh;
            x[i] += vx[i] * h; y[i] += vy[i] * h; z[i] += vz[i] * h;
        }
        computeAccel(n, x.data(), y.data(), z.data(), vx.data(), vy.data(), vz.data(), m, ax.data(), ay.data(), az.data());
        for (int i = 0; i < n; ++i) {
            vx[i] += ax[i] * hh; vy[i] += ay[i] * hh; vz[i] += az[i] * hh;
            out[static_cast<std::size_t>(i)].emplace_back(x[i], y[i], z[i]);
        }
    }
}

int Simulation::dominantAttractor(int i) const {
    // The primary is the lightest heavier body whose Hill sphere contains us (so the Moon orbits
    // the Earth, not the Sun); otherwise the body that pulls hardest.
    const BodyStore& b = bodies;
    const int n = static_cast<int>(b.size());
    auto strongest = [&](int self, float minMass, int limit, std::vector<std::pair<float, int>>& out) {
        out.clear();
        const glm::vec3 p = b.pos(self);
        for (int j = 0; j < n; ++j) {
            if (j == self || b.mass[j] < minMass) continue;
            const glm::vec3 d = b.pos(j) - p;
            out.emplace_back(b.mass[j] / std::max(glm::dot(d, d), 1e-6f), j);
        }
        const auto k = std::min<std::size_t>(out.size(), static_cast<std::size_t>(limit));
        std::partial_sort(out.begin(), out.begin() + static_cast<std::ptrdiff_t>(k), out.end(),
                          [](auto& x, auto& y) { return x.first > y.first; });
        out.resize(k);
    };
    std::vector<std::pair<float, int>> cands, parent;
    strongest(i, b.mass[i], 8, cands);
    if (cands.empty()) return -1;
    int best = -1;
    for (const auto& [pull, c] : cands) {
        strongest(c, b.mass[c], 1, parent);
        if (parent.empty()) continue; // top-level body: no Hill sphere to test
        const int k = parent[0].second;
        const float rH = glm::length(b.pos(c) - b.pos(k)) * std::cbrt(b.mass[c] / (3.0f * b.mass[k]));
        if (glm::length(b.pos(i) - b.pos(c)) < rH && (best < 0 || b.mass[c] < b.mass[best])) best = c;
    }
    return best >= 0 ? best : cands[0].second;
}

OrbitInfo Simulation::orbitOf(int i) const {
    OrbitInfo o{};
    if (i < 0 || i >= static_cast<int>(bodies.size())) return o;
    const int j = dominantAttractor(i);
    if (j < 0) return o;
    const BodyStore& b = bodies;
    const float mu = params.G * (b.mass[i] + b.mass[j]);
    const glm::vec3 r = b.pos(i) - b.pos(j);
    const glm::vec3 v = b.vel(i) - b.vel(j);
    const float rl = glm::length(r);
    if (rl < 1e-5f) return o;
    const glm::vec3 h = glm::cross(r, v);
    const glm::vec3 e = glm::cross(v, h) / mu - r / rl;
    const float eps = 0.5f * glm::dot(v, v) - mu / rl;
    o.valid = true;
    o.primary = j;
    o.mu = mu;
    o.hVec = h;
    o.eccVec = e;
    o.eccentricity = glm::length(e);
    o.specificEnergy = eps;
    o.distance = rl;
    o.relSpeed = glm::length(v);
    o.escapeSpeed = std::sqrt(2.0f * mu / rl);
    o.circularSpeed = std::sqrt(mu / rl);
    const float hl = glm::length(h);
    o.inclinationDeg = hl > 0 ? glm::degrees(std::acos(std::clamp(h.y / hl, -1.0f, 1.0f))) : 0.0f;
    if (std::abs(eps) > 1e-8f) {
        o.semiMajor = -mu / (2.0f * eps);
        o.periapsis = o.semiMajor * (1.0f - o.eccentricity);
    } else {
        o.semiMajor = INFINITY;
        o.periapsis = hl * hl / (2.0f * mu); // parabolic
    }
    if (eps < 0 && o.eccentricity < 1.0f) {
        o.apoapsis = o.semiMajor * (1.0f + o.eccentricity);
        o.period = 6.2831853f * std::sqrt(o.semiMajor * o.semiMajor * o.semiMajor / mu);
        o.hillRadius = o.semiMajor * (1.0f - o.eccentricity) * std::cbrt(b.mass[i] / (3.0f * b.mass[j]));
    } else {
        o.apoapsis = INFINITY;
        o.period = INFINITY;
    }
    return o;
}

glm::vec3 Simulation::circularOrbitVelocity(glm::vec3 p, float mass, int* primaryOut) const {
    const BodyStore& b = bodies;
    int best = -1;
    float bestA = 0;
    for (int j = 0; j < static_cast<int>(b.size()); ++j) {
        const glm::vec3 d = b.pos(j) - p;
        const float a = b.mass[j] / std::max(glm::dot(d, d), 1e-6f);
        if (a > bestA) {
            bestA = a;
            best = j;
        }
    }
    if (primaryOut) *primaryOut = best;
    if (best < 0) return glm::vec3(0);
    const glm::vec3 rel = p - b.pos(best);
    const float r = glm::length(rel);
    if (r < 1e-4f) return b.vel(best);
    const float speed = std::sqrt(params.G * (b.mass[best] + mass) / r);
    // Prograde = counter-clockwise seen from +y (angular momentum along +y).
    glm::vec3 t = glm::cross(glm::vec3(0, 1, 0), rel / r);
    if (glm::length(t) < 1e-3f) t = glm::cross(glm::vec3(1, 0, 0), rel / r);
    return b.vel(best) + glm::normalize(t) * speed;
}

} // namespace nbody
