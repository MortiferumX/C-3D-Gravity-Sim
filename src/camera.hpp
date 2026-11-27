#pragma once

#include <algorithm>
#include <cmath>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

namespace nbody {

struct Camera {
    glm::vec3 target{0.0f, 0.0f, 0.0f};
    float distance = 48.0f;
    float yaw = 0.55f;
    float pitch = 0.42f;
    float fovDeg = 55.0f;
    float nearZ = 0.05f;
    float farZ = 6000.0f;

    // Smoothed goals: input edits these, update() eases the real values toward them.
    glm::vec3 goalTarget{0.0f};
    float goalDistance = 48.0f;
    float goalYaw = 0.55f;
    float goalPitch = 0.42f;
    float autoRotate = 0.0f; // rad/s

    [[nodiscard]] glm::vec3 position() const {
        const float cp = std::cos(pitch);
        return target + glm::vec3(std::cos(yaw) * cp, std::sin(pitch), std::sin(yaw) * cp) * distance;
    }

    [[nodiscard]] glm::mat4 view() const { return glm::lookAt(position(), target, glm::vec3(0, 1, 0)); }

    [[nodiscard]] glm::mat4 projection(float aspect) const {
        return glm::perspective(glm::radians(fovDeg), aspect, nearZ, farZ);
    }

    void snap() {
        goalTarget = target;
        goalDistance = distance;
        goalYaw = yaw;
        goalPitch = pitch;
    }

    void update(float dt) {
        goalYaw += autoRotate * dt;
        const float k = 1.0f - std::exp(-dt * 12.0f);
        target += (goalTarget - target) * k;
        distance += (goalDistance - distance) * k;
        yaw += (goalYaw - yaw) * k;
        pitch += (goalPitch - pitch) * k;
        // Keep near plane proportional to distance for depth precision.
        nearZ = std::clamp(distance * 0.002f, 0.01f, 2.0f);
    }

    void orbit(float dx, float dy) {
        goalYaw += dx;
        goalPitch = std::clamp(goalPitch + dy, -1.52f, 1.52f);
    }

    void pan(float dx, float dy) {
        const glm::vec3 pos = position();
        glm::vec3 forward = glm::normalize(target - pos);
        glm::vec3 right = glm::normalize(glm::cross(forward, glm::vec3(0, 1, 0)));
        glm::vec3 up = glm::normalize(glm::cross(right, forward));
        const float s = distance * 0.0022f;
        goalTarget += (-right * dx + up * dy) * s;
    }

    void zoom(float wheel) { goalDistance = std::clamp(goalDistance * std::exp(-wheel * 0.15f), 0.6f, 2500.0f); }

    struct Ray {
        glm::vec3 origin;
        glm::vec3 dir;
    };

    [[nodiscard]] Ray pickRay(float mx, float my, float w, float h) const {
        const glm::mat4 inv = glm::inverse(projection(w / h) * view());
        auto unproject = [&](float z) {
            glm::vec4 ndc(mx / w * 2.0f - 1.0f, 1.0f - my / h * 2.0f, z, 1.0f);
            glm::vec4 world = inv * ndc;
            world /= world.w;
            return glm::vec3(world);
        };
        const glm::vec3 a = unproject(-1.0f);
        const glm::vec3 b = unproject(1.0f);
        return {a, glm::normalize(b - a)};
    }

    // Project world → screen pixels. Returns false if behind the camera.
    [[nodiscard]] bool project(glm::vec3 p, float w, float h, glm::vec2& out, float* depth = nullptr) const {
        const glm::vec4 c = projection(w / h) * view() * glm::vec4(p, 1.0f);
        if (c.w <= 1e-4f) return false;
        const glm::vec3 ndc = glm::vec3(c) / c.w;
        out = {(ndc.x * 0.5f + 0.5f) * w, (1.0f - (ndc.y * 0.5f + 0.5f)) * h};
        if (depth) *depth = c.w;
        return true;
    }

    [[nodiscard]] float pixelsPerUnitAt(float dist, float h) const {
        return h * 0.5f / std::tan(glm::radians(fovDeg) * 0.5f) / std::max(dist, 1e-4f);
    }

    static bool intersectPlane(const Ray& ray, glm::vec3 planePoint, glm::vec3 planeN, glm::vec3& hit) {
        const float denom = glm::dot(planeN, ray.dir);
        if (std::abs(denom) < 1e-6f) return false;
        const float t = glm::dot(planePoint - ray.origin, planeN) / denom;
        if (t < 0.0f) return false;
        hit = ray.origin + ray.dir * t;
        return true;
    }

    static bool intersectSphere(const Ray& ray, glm::vec3 c, float r, float& t) {
        const glm::vec3 oc = ray.origin - c;
        const float b = glm::dot(oc, ray.dir);
        const float cc = glm::dot(oc, oc) - r * r;
        const float disc = b * b - cc;
        if (disc < 0) return false;
        t = -b - std::sqrt(disc);
        if (t < 0) t = -b + std::sqrt(disc);
        return t >= 0;
    }
};

} // namespace nbody
