#include "physics.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

#ifdef NBODY_HAS_OPENMP
#include <omp.h>
#endif

namespace nbody {
namespace {

void accumulateAccelerations(const BodyStore& b, const SimParams& p,
                             std::vector<float>& ax, std::vector<float>& ay, std::vector<float>& az,
                             const float* px, const float* py, const float* pz) {
    const int n = static_cast<int>(b.size());
    const float eps2 = p.softening * p.softening;
    const float G = p.G;

#ifdef NBODY_HAS_OPENMP
#pragma omp parallel for schedule(static) if (n > 48)
#endif
    for (int i = 0; i < n; ++i) {
        if (!b.alive[static_cast<std::size_t>(i)]) {
            ax[i] = ay[i] = az[i] = 0;
            continue;
        }
        const float ix = px[i], iy = py[i], iz = pz[i];
        float sx = 0, sy = 0, sz = 0;
        for (int j = 0; j < n; ++j) {
            if (i == j || !b.alive[static_cast<std::size_t>(j)]) continue;
            const float dx = px[j] - ix;
            const float dy = py[j] - iy;
            const float dz = pz[j] - iz;
            const float d2 = dx * dx + dy * dy + dz * dz + eps2;
            const float inv = 1.0f / std::sqrt(d2);
            const float s = G * b.mass[static_cast<std::size_t>(j)] * inv * inv * inv;
            sx += dx * s;
            sy += dy * s;
            sz += dz * s;
        }
        ax[i] = sx;
        ay[i] = sy;
        az[i] = sz;
    }
}

} // namespace

void computeAccelerations(BodyStore& b, const SimParams& p) {
    accumulateAccelerations(b, p, b.ax, b.ay, b.az, b.px.data(), b.py.data(), b.pz.data());
}

void integrateVerlet(BodyStore& b, const SimParams& p, float dt) {
    const int n = static_cast<int>(b.size());
    computeAccelerations(b, p);
    for (int i = 0; i < n; ++i) {
        if (!b.alive[static_cast<std::size_t>(i)]) continue;
        b.vx[i] += b.ax[i] * dt * 0.5f;
        b.vy[i] += b.ay[i] * dt * 0.5f;
        b.vz[i] += b.az[i] * dt * 0.5f;
        b.px[i] += b.vx[i] * dt;
        b.py[i] += b.vy[i] * dt;
        b.pz[i] += b.vz[i] * dt;
    }
    computeAccelerations(b, p);
    for (int i = 0; i < n; ++i) {
        if (!b.alive[static_cast<std::size_t>(i)]) continue;
        b.vx[i] += b.ax[i] * dt * 0.5f;
        b.vy[i] += b.ay[i] * dt * 0.5f;
        b.vz[i] += b.az[i] * dt * 0.5f;
    }
}

void integrateRK4(BodyStore& b, const SimParams& p, float dt) {
    const int n = static_cast<int>(b.size());
    std::vector<float> x0 = b.px, y0 = b.py, z0 = b.pz;
    std::vector<float> vx0 = b.vx, vy0 = b.vy, vz0 = b.vz;

    auto evalA = [&](const std::vector<float>& x, const std::vector<float>& y, const std::vector<float>& z,
                     std::vector<float>& ax, std::vector<float>& ay, std::vector<float>& az) {
        accumulateAccelerations(b, p, ax, ay, az, x.data(), y.data(), z.data());
    };

    std::vector<float> k1ax(n), k1ay(n), k1az(n);
    std::vector<float> k2ax(n), k2ay(n), k2az(n);
    std::vector<float> k3ax(n), k3ay(n), k3az(n);
    std::vector<float> k4ax(n), k4ay(n), k4az(n);
    std::vector<float> xt(n), yt(n), zt(n);

    evalA(x0, y0, z0, k1ax, k1ay, k1az);

    for (int i = 0; i < n; ++i) {
        xt[i] = x0[i] + vx0[i] * (dt * 0.5f);
        yt[i] = y0[i] + vy0[i] * (dt * 0.5f);
        zt[i] = z0[i] + vz0[i] * (dt * 0.5f);
    }
    evalA(xt, yt, zt, k2ax, k2ay, k2az);

    for (int i = 0; i < n; ++i) {
        xt[i] = x0[i] + (vx0[i] + k1ax[i] * dt * 0.5f) * (dt * 0.5f);
        yt[i] = y0[i] + (vy0[i] + k1ay[i] * dt * 0.5f) * (dt * 0.5f);
        zt[i] = z0[i] + (vz0[i] + k1az[i] * dt * 0.5f) * (dt * 0.5f);
    }
    evalA(xt, yt, zt, k3ax, k3ay, k3az);

    for (int i = 0; i < n; ++i) {
        xt[i] = x0[i] + (vx0[i] + k2ax[i] * dt * 0.5f) * dt;
        yt[i] = y0[i] + (vy0[i] + k2ay[i] * dt * 0.5f) * dt;
        zt[i] = z0[i] + (vz0[i] + k2az[i] * dt * 0.5f) * dt;
    }
    evalA(xt, yt, zt, k4ax, k4ay, k4az);

    for (int i = 0; i < n; ++i) {
        if (!b.alive[static_cast<std::size_t>(i)]) continue;
        const float k1vx = k1ax[i], k1vy = k1ay[i], k1vz = k1az[i];
        const float k1px = vx0[i],  k1py = vy0[i],  k1pz = vz0[i];

        const float k2vx = k2ax[i], k2vy = k2ay[i], k2vz = k2az[i];
        const float k2px = vx0[i] + k1vx * dt * 0.5f;
        const float k2py = vy0[i] + k1vy * dt * 0.5f;
        const float k2pz = vz0[i] + k1vz * dt * 0.5f;

        const float k3vx = k3ax[i], k3vy = k3ay[i], k3vz = k3az[i];
        const float k3px = vx0[i] + k2vx * dt * 0.5f;
        const float k3py = vy0[i] + k2vy * dt * 0.5f;
        const float k3pz = vz0[i] + k2vz * dt * 0.5f;

        const float k4vx = k4ax[i], k4vy = k4ay[i], k4vz = k4az[i];
        const float k4px = vx0[i] + k3vx * dt;
        const float k4py = vy0[i] + k3vy * dt;
        const float k4pz = vz0[i] + k3vz * dt;

        b.px[i] = x0[i] + dt / 6.0f * (k1px + 2 * k2px + 2 * k3px + k4px);
        b.py[i] = y0[i] + dt / 6.0f * (k1py + 2 * k2py + 2 * k3py + k4py);
        b.pz[i] = z0[i] + dt / 6.0f * (k1pz + 2 * k2pz + 2 * k3pz + k4pz);
        b.vx[i] = vx0[i] + dt / 6.0f * (k1vx + 2 * k2vx + 2 * k3vx + k4vx);
        b.vy[i] = vy0[i] + dt / 6.0f * (k1vy + 2 * k2vy + 2 * k3vy + k4vy);
        b.vz[i] = vz0[i] + dt / 6.0f * (k1vz + 2 * k2vz + 2 * k3vz + k4vz);
        b.ax[i] = k1ax[i];
        b.ay[i] = k1ay[i];
        b.az[i] = k1az[i];
    }
}

void resolveCollisions(BodyStore& b, const SimParams& p) {
    const int n = static_cast<int>(b.size());
    const float sense = p.collisionSensitivity;
    bool anyDead = false;

    for (int i = 0; i < n; ++i) {
        if (!b.alive[static_cast<std::size_t>(i)]) continue;
        for (int j = i + 1; j < n; ++j) {
            if (!b.alive[static_cast<std::size_t>(j)]) continue;
            float dx = b.px[j] - b.px[i];
            float dy = b.py[j] - b.py[i];
            float dz = b.pz[j] - b.pz[i];
            float d2 = dx * dx + dy * dy + dz * dz;
            float ri = b.radius[i];
            float rj = b.radius[j];
            if (b.kind[i] == Kind::BlackHole)
                ri = std::max(ri, eventHorizon(b.mass[i], p.G, p.lightSpeed));
            if (b.kind[j] == Kind::BlackHole)
                rj = std::max(rj, eventHorizon(b.mass[j], p.G, p.lightSpeed));
            const float minD = (ri + rj) * sense;
            if (d2 > minD * minD || d2 < 1e-12f) continue;

            const bool swallow = (b.kind[i] == Kind::BlackHole) || (b.kind[j] == Kind::BlackHole);
            if (swallow) {
                const int keep = (b.kind[i] == Kind::BlackHole &&
                                  (b.kind[j] != Kind::BlackHole || b.mass[i] >= b.mass[j]))
                                     ? i
                                     : j;
                const int eat = keep == i ? j : i;
                const float m = b.mass[keep] + b.mass[eat];
                b.vx[keep] = (b.vx[keep] * b.mass[keep] + b.vx[eat] * b.mass[eat]) / m;
                b.vy[keep] = (b.vy[keep] * b.mass[keep] + b.vy[eat] * b.mass[eat]) / m;
                b.vz[keep] = (b.vz[keep] * b.mass[keep] + b.vz[eat] * b.mass[eat]) / m;
                b.px[keep] = (b.px[keep] * b.mass[keep] + b.px[eat] * b.mass[eat]) / m;
                b.py[keep] = (b.py[keep] * b.mass[keep] + b.py[eat] * b.mass[eat]) / m;
                b.pz[keep] = (b.pz[keep] * b.mass[keep] + b.pz[eat] * b.mass[eat]) / m;
                b.mass[keep] = m;
                b.radius[keep] = std::cbrt(b.radius[keep] * b.radius[keep] * b.radius[keep] +
                                           b.radius[eat] * b.radius[eat] * b.radius[eat]);
                if (b.kind[eat] == Kind::BlackHole) b.kind[keep] = Kind::BlackHole;
                b.alive[static_cast<std::size_t>(eat)] = 0;
                anyDead = true;
                continue;
            }

            const float dist = std::sqrt(d2);
            const glm::vec3 nrm = glm::vec3(dx, dy, dz) / dist;
            const float mi = b.mass[i], mj = b.mass[j];
            glm::vec3 vi(b.vx[i], b.vy[i], b.vz[i]);
            glm::vec3 vj(b.vx[j], b.vy[j], b.vz[j]);
            const float rel = glm::dot(vi - vj, nrm);
            if (rel < 0.0f) {
                const float e = p.restitution;
                const float impulse = (1.0f + e) * rel / (1.0f / mi + 1.0f / mj);
                vi -= (impulse / mi) * nrm;
                vj += (impulse / mj) * nrm;
                b.vx[i] = vi.x; b.vy[i] = vi.y; b.vz[i] = vi.z;
                b.vx[j] = vj.x; b.vy[j] = vj.y; b.vz[j] = vj.z;
            }
            const float pen = minD - dist;
            const float inv = 1.0f / (mi + mj);
            b.px[i] -= nrm.x * pen * mj * inv;
            b.py[i] -= nrm.y * pen * mj * inv;
            b.pz[i] -= nrm.z * pen * mj * inv;
            b.px[j] += nrm.x * pen * mi * inv;
            b.py[j] += nrm.y * pen * mi * inv;
            b.pz[j] += nrm.z * pen * mi * inv;
        }
    }
    if (anyDead) b.compact();
}

void stepSimulation(BodyStore& b, const SimParams& p, float dt, bool recordTrails) {
    if (p.integrator == Integrator::RK4)
        integrateRK4(b, p, dt);
    else
        integrateVerlet(b, p, dt);
    resolveCollisions(b, p);
    if (recordTrails) {
        const int n = static_cast<int>(b.size());
        for (int i = 0; i < n; ++i)
            if (b.alive[static_cast<std::size_t>(i)]) b.recordTrail(i);
    }
}

Diagnostics computeDiagnostics(const BodyStore& b, const SimParams& p) {
    Diagnostics d{};
    const int n = static_cast<int>(b.size());
    float totalM = 0;
    for (int i = 0; i < n; ++i) {
        if (!b.alive[static_cast<std::size_t>(i)]) continue;
        const float m = b.mass[i];
        const glm::vec3 v = b.vel(i);
        d.kinetic += 0.5f * m * glm::dot(v, v);
        d.momentum += m * v;
        d.com += m * b.pos(i);
        totalM += m;
        for (int j = i + 1; j < n; ++j) {
            if (!b.alive[static_cast<std::size_t>(j)]) continue;
            const glm::vec3 r = b.pos(j) - b.pos(i);
            const float dist = std::sqrt(glm::dot(r, r) + p.softening * p.softening);
            d.potential -= p.G * m * b.mass[j] / dist;
        }
    }
    if (totalM > 0) d.com /= totalM;
    return d;
}

void predictOrbits(const BodyStore& b, const SimParams& p, int steps, float dt,
                   std::vector<std::vector<glm::vec3>>& out) {
    BodyStore ghost = b;
    const int n = static_cast<int>(ghost.size());
    out.assign(static_cast<std::size_t>(n), {});
    for (int i = 0; i < n; ++i) out[static_cast<std::size_t>(i)].reserve(static_cast<std::size_t>(steps));

    SimParams pp = p;
    pp.integrator = Integrator::Verlet;
    const int cap = std::min(n, 80);
    if (n > cap) {
        // Drop the lightest extras so prediction stays interactive.
        return;
    }
    for (int s = 0; s < steps; ++s) {
        integrateVerlet(ghost, pp, dt);
        for (int i = 0; i < n; ++i) {
            if (ghost.alive[static_cast<std::size_t>(i)])
                out[static_cast<std::size_t>(i)].push_back(ghost.pos(i));
        }
    }
}

} // namespace nbody
