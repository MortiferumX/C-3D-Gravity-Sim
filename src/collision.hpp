#pragma once

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <vector>
#include <cmath>

namespace nbody {
namespace sat {

struct CollisionInfo {
    glm::vec3 normal{0};
    float depth = 0.0f;
};

struct Plane {
    glm::vec3 normal;
    glm::vec3 point;
};

inline bool checkPlaneCollision(glm::vec3 pos, glm::mat3 rot, glm::vec3 halfExtents, const Plane& plane, CollisionInfo& info) {
    glm::vec3 axis = plane.normal;

    float r = std::abs(glm::dot(axis, rot[0] * halfExtents.x)) +
              std::abs(glm::dot(axis, rot[1] * halfExtents.y)) +
              std::abs(glm::dot(axis, rot[2] * halfExtents.z));

    float distance = glm::dot(pos - plane.point, axis);
    float penetration = r - distance;

    if (penetration >= -1e-5f) {
        info.normal = axis;
        info.depth = penetration;
        return true;
    }
    return false;
}

inline bool checkOBBCollision(glm::vec3 posA, glm::mat3 rotA, glm::vec3 halfA,
                               glm::vec3 posB, glm::mat3 rotB, glm::vec3 halfB,
                               CollisionInfo& info) {
    glm::vec3 axes[15];
    axes[0] = rotA[0]; axes[1] = rotA[1]; axes[2] = rotA[2];
    axes[3] = rotB[0]; axes[4] = rotB[1]; axes[5] = rotB[2];
    for(int i=0; i<3; ++i) {
        for(int j=0; j<3; ++j) {
            axes[6 + i*3 + j] = glm::cross(axes[i], axes[3+j]);
        }
    }

    float minOverlap = 1e30f;
    glm::vec3 bestAxis{0};

    for(int i=0; i<15; ++i) {
        glm::vec3 axis = axes[i];
        float len = glm::length(axis);
        if(len < 1e-6f) continue;
        axis /= len;

        glm::vec3 d = posB - posA;
        float distance = std::abs(glm::dot(d, axis));

        float rA = std::abs(glm::dot(axis, rotA[0]*halfA.x)) + std::abs(glm::dot(axis, rotA[1]*halfA.y)) + std::abs(glm::dot(axis, rotA[2]*halfA.z));
        float rB = std::abs(glm::dot(axis, rotB[0]*halfB.x)) + std::abs(glm::dot(axis, rotB[1]*halfB.y)) + std::abs(glm::dot(axis, rotB[2]*halfB.z));

        float overlap = (rA + rB) - distance;
        if(overlap < 0) return false;
        if(overlap < minOverlap) {
            minOverlap = overlap;
            bestAxis = axis;
        }
    }

    info.depth = minOverlap;
    glm::vec3 dir = posB - posA;
    info.normal = (glm::dot(dir, bestAxis) < 0) ? -bestAxis : bestAxis;

    return true;
}

} // namespace sat
} // namespace nbody
