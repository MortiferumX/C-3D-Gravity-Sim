#pragma once

#include "types.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace nbody {

constexpr int kTrailLength = 256;

struct BodyStore {
    // Structure of Arrays — sequential scans stay in cache.
    std::vector<float> px, py, pz;
    std::vector<float> vx, vy, vz;
    std::vector<float> ax, ay, az;
    std::vector<float> mass, radius;
    std::vector<std::uint32_t> color;
    std::vector<Kind> kind;
    std::vector<std::uint8_t> alive;

    std::vector<std::vector<glm::vec3>> trail;
    std::vector<int> trailHead;
    std::vector<int> trailCount;

    [[nodiscard]] std::size_t size() const { return px.size(); }
    [[nodiscard]] int countAlive() const {
        return static_cast<int>(std::count(alive.begin(), alive.end(), std::uint8_t{1}));
    }

    void clear() {
        px.clear(); py.clear(); pz.clear();
        vx.clear(); vy.clear(); vz.clear();
        ax.clear(); ay.clear(); az.clear();
        mass.clear(); radius.clear();
        color.clear(); kind.clear(); alive.clear();
        trail.clear(); trailHead.clear(); trailCount.clear();
    }

    static std::uint32_t packColor(glm::vec3 c) {
        const auto u8 = [](float v) {
            return static_cast<std::uint32_t>(std::clamp(v, 0.0f, 1.0f) * 255.0f + 0.5f);
        };
        return u8(c.r) | (u8(c.g) << 8) | (u8(c.b) << 16) | (255u << 24);
    }

    static glm::vec3 unpackColor(std::uint32_t c) {
        return glm::vec3((c & 255) / 255.0f,
                         ((c >> 8) & 255) / 255.0f,
                         ((c >> 16) & 255) / 255.0f);
    }

    int add(glm::vec3 p, glm::vec3 v, float m, float r, Kind k, glm::vec3 rgb) {
        px.push_back(p.x); py.push_back(p.y); pz.push_back(p.z);
        vx.push_back(v.x); vy.push_back(v.y); vz.push_back(v.z);
        ax.push_back(0); ay.push_back(0); az.push_back(0);
        mass.push_back(m);
        radius.push_back(r);
        color.push_back(packColor(rgb));
        kind.push_back(k);
        alive.push_back(1);
        trail.emplace_back(kTrailLength, p);
        trailHead.push_back(0);
        trailCount.push_back(1);
        return static_cast<int>(px.size() - 1);
    }

    void recordTrail(int i) {
        auto& t = trail[static_cast<std::size_t>(i)];
        int& head = trailHead[static_cast<std::size_t>(i)];
        head = (head + 1) % kTrailLength;
        t[static_cast<std::size_t>(head)] = glm::vec3(px[i], py[i], pz[i]);
        trailCount[static_cast<std::size_t>(i)] = std::min(trailCount[i] + 1, kTrailLength);
    }

    void compact() {
        std::size_t w = 0;
        for (std::size_t i = 0; i < px.size(); ++i) {
            if (!alive[i]) continue;
            if (w != i) {
                px[w] = px[i]; py[w] = py[i]; pz[w] = pz[i];
                vx[w] = vx[i]; vy[w] = vy[i]; vz[w] = vz[i];
                ax[w] = ax[i]; ay[w] = ay[i]; az[w] = az[i];
                mass[w] = mass[i]; radius[w] = radius[i];
                color[w] = color[i]; kind[w] = kind[i]; alive[w] = 1;
                trail[w] = std::move(trail[i]);
                trailHead[w] = trailHead[i];
                trailCount[w] = trailCount[i];
            }
            ++w;
        }
        px.resize(w); py.resize(w); pz.resize(w);
        vx.resize(w); vy.resize(w); vz.resize(w);
        ax.resize(w); ay.resize(w); az.resize(w);
        mass.resize(w); radius.resize(w);
        color.resize(w); kind.resize(w); alive.resize(w);
        trail.resize(w); trailHead.resize(w); trailCount.resize(w);
    }

    [[nodiscard]] glm::vec3 pos(int i) const { return {px[i], py[i], pz[i]}; }
    [[nodiscard]] glm::vec3 vel(int i) const { return {vx[i], vy[i], vz[i]}; }
};

} // namespace nbody
