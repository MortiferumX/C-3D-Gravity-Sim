#pragma once

#include <algorithm>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

namespace nbody {

struct Camera {
    glm::vec3 target{0.0f, 0.0f, 0.0f};
    float distance = 42.0f;
    float yaw = 0.55f;
    float pitch = 0.42f;
    float fovDeg = 55.0f;
    float nearZ = 0.08f;
    float farZ = 4000.0f;

    [[nodiscard]] glm::vec3 position() const {
        const float cp = std::cos(pitch);
        return target + glm::vec3(std::cos(yaw) * cp, std::sin(pitch), std::sin(yaw) * cp) * distance;
    }

    [[nodiscard]] glm::mat4 view() const {
        return glm::lookAt(position(), target, glm::vec3(0, 1, 0));
    }

    [[nodiscard]] glm::mat4 projection(float aspect) const {
        return glm::perspective(glm::radians(fovDeg), aspect, nearZ, farZ);
    }

    void orbit(float dx, float dy) {
        yaw += dx;
        pitch = std::clamp(pitch + dy, -1.45f, 1.45f);
    }

    void pan(float dx, float dy) {
        const glm::vec3 pos = position();
        glm::vec3 forward = glm::normalize(target - pos);
        glm::vec3 right = glm::normalize(glm::cross(forward, glm::vec3(0, 1, 0)));
        glm::vec3 up = glm::normalize(glm::cross(right, forward));
        const float s = distance * 0.0025f;
        target += (-right * dx + up * dy) * s;
    }

    void zoom(float wheel) {
        distance = std::clamp(distance * std::exp(-wheel * 0.18f), 1.2f, 800.0f);
    }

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

    static bool intersectPlane(const Ray& ray, glm::vec3 planePoint, glm::vec3 planeN, glm::vec3& hit) {
        const float denom = glm::dot(planeN, ray.dir);
        if (std::abs(denom) < 1e-6f) return false;
        const float t = glm::dot(planePoint - ray.origin, planeN) / denom;
        if (t < 0.0f) return false;
        hit = ray.origin + ray.dir * t;
        return true;
    }
};

} // namespace nbody
