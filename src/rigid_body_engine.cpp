#include "rigid_body_engine.hpp"
#include "collision.hpp"
#include <glm/gtc/quaternion.hpp>
#include <algorithm>

namespace nbody {

RigidBodyEngine::RigidBodyEngine() {
    grid_ = std::make_unique<SpatialGrid>(2.0f);
}

void RigidBodyEngine::applyForces(CubeStore& b, const RigidBodyParams& p) {
    for (int i = 0; i < static_cast<int>(b.size()); ++i) {
        if (!b.alive[i] || b.asleep[i]) continue;
        b.ax[i] = p.gravity.x;
        b.ay[i] = p.gravity.y;
        b.az[i] = p.gravity.z;
    }
}

void RigidBodyEngine::integrate(CubeStore& b, const RigidBodyParams& p, float dt) {
    for (int i = 0; i < static_cast<int>(b.size()); ++i) {
        if (!b.alive[i] || b.asleep[i]) continue;
        b.vx[i] += b.ax[i] * dt;
        b.vy[i] += b.ay[i] * dt;
        b.vz[i] += b.az[i] * dt;
        b.px[i] += b.vx[i] * dt;
        b.py[i] += b.vy[i] * dt;
        b.pz[i] += b.vz[i] * dt;

        glm::vec3 omega{b.wx[i], b.wy[i], b.wz[i]};
        glm::quat q{b.qw[i], b.qx[i], b.qy[i], b.qz[i]};
        glm::quat spin{0, omega.x, omega.y, omega.z};
        glm::quat dq = 0.5f * spin * q;
        glm::quat newQ = glm::normalize(q + dq * dt);
        b.qx[i] = newQ.x; b.qy[i] = newQ.y; b.qz[i] = newQ.z; b.qw[i] = newQ.w;
    }
}

void RigidBodyEngine::updateSleepStates(CubeStore& b) {
    const float vLimit = 0.05f;
    const float wLimit = 0.05f;
    for (int i = 0; i < static_cast<int>(b.size()); ++i) {
        if (!b.alive[i]) continue;
        float v2 = b.vx[i]*b.vx[i] + b.vy[i]*b.vy[i] + b.vz[i]*b.vz[i];
        float w2 = b.wx[i]*b.wx[i] + b.wy[i]*b.wy[i] + b.wz[i]*b.wz[i];
        if (v2 < vLimit*vLimit && w2 < wLimit*wLimit) {
            b.sleepTimer[i]++;
            if (b.sleepTimer[i] >= 30) b.asleep[i] = 1;
        } else {
            b.sleepTimer[i] = 0;
            b.asleep[i] = 0;
        }
    }
}

void resolveCollision(CubeStore& b, int i, int j, const sat::CollisionInfo& info, float restitution) {
    glm::vec3 velI{b.vx[i], b.vy[i], b.vz[i]};
    glm::vec3 velJ{b.vx[j], b.vy[j], b.vz[j]};
    glm::vec3 relVel = velJ - velI;
    float velAlongNormal = glm::dot(relVel, info.normal);
    if (velAlongNormal > 0) return;

    float j_impulse = -(1.0f + restitution) * velAlongNormal;
    j_impulse /= (1.0f / b.mass[i] + 1.0f / b.mass[j]);
    glm::vec3 impulse = j_impulse * info.normal;

    b.vx[i] -= impulse.x / b.mass[i]; b.vy[i] -= impulse.y / b.mass[i]; b.vz[i] -= impulse.z / b.mass[i];
    b.vx[j] += impulse.x / b.mass[j]; b.vy[j] += impulse.y / b.mass[j]; b.vz[j] += impulse.z / b.mass[j];
}

void resolvePlaneCollision(CubeStore& b, int i, const sat::CollisionInfo& info, float restitution) {
    glm::vec3 velI{b.vx[i], b.vy[i], b.vz[i]};
    float velAlongNormal = glm::dot(velI, info.normal);
    if (velAlongNormal > 0) return;

    float j_impulse = -(1.0f + restitution) * velAlongNormal * b.mass[i];
    glm::vec3 impulse = j_impulse * info.normal;

    b.vx[i] += impulse.x / b.mass[i]; b.vy[i] += impulse.y / b.mass[i]; b.vz[i] += impulse.z / b.mass[i];
}

void RigidBodyEngine::step(CubeStore& b, const RigidBodyParams& p, float dt) {
    applyForces(b, p);
    integrate(b, p, dt);
    updateSleepStates(b);

    const int n = static_cast<int>(b.size());
    std::vector<glm::mat3> rotations(n);
    for(int i=0; i<n; ++i) {
        if(b.alive[i]) rotations[i] = glm::mat3_cast(glm::quat{b.qw[i], b.qx[i], b.qy[i], b.qz[i]});
    }

    const float slop = 0.01f;
    const float percent = 0.4f;
    sat::Plane ground{{0, 1, 0}, {0, 0, 0}};

    for(int i=0; i<n; ++i) {
        if(!b.alive[i] || b.asleep[i]) continue;
        sat::CollisionInfo info;
        if(sat::checkPlaneCollision({b.px[i], b.py[i], b.pz[i]}, rotations[i], {b.hx[i], b.hy[i], b.hz[i]}, ground, info)) {
            resolvePlaneCollision(b, i, info, p.restitution);
            b.py[i] += std::max(info.depth - slop, 0.0f) * percent;
        }
    }

    grid_->update(b);
    std::vector<int> nearby;
    for(int i=0; i<n; ++i) {
        if(!b.alive[i] || b.asleep[i]) continue;
        grid_->queryNearby(i, b, nearby);
        for(int j : nearby) {
            if(j <= i || !b.alive[j]) continue;
            sat::CollisionInfo info;
            if(sat::checkOBBCollision({b.px[i], b.py[i], b.pz[i]}, rotations[i], {b.hx[i], b.hy[i], b.hz[i]},
                                       {b.px[j], b.py[j], b.pz[j]}, rotations[j], {b.hx[j], b.hy[j], b.hz[j]}, info)) {
                b.asleep[j] = 0; b.sleepTimer[j] = 0;
                resolveCollision(b, i, j, info, p.restitution);
                float correctionMag = std::max(info.depth - slop, 0.0f) * percent;
                float totalMass = b.mass[i] + b.mass[j];
                glm::vec3 correction = info.normal * correctionMag;
                b.px[i] -= correction.x * (b.mass[j]/totalMass);
                b.py[i] -= correction.y * (b.mass[j]/totalMass);
                b.pz[i] -= correction.z * (b.mass[j]/totalMass);
                b.px[j] += correction.x * (b.mass[i]/totalMass);
                b.py[j] += correction.y * (b.mass[i]/totalMass);
                b.pz[j] += correction.z * (b.mass[i]/totalMass);
            }
        }
    }
}

} // namespace nbody
