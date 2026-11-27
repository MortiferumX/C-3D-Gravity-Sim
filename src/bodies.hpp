#pragma once

#include "types.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace nbody {

constexpr int kTrailLength = 512; // ring-buffer capacity per body

struct BodyStore {
    // Structure of Arrays — sequential scans stay in cache and vectorise.
    std::vector<float> px, py, pz;
    std::vector<float> vx, vy, vz;
    std::vector<float> ax, ay, az;
    std::vector<float> mass, radius;
    std::vector<std::uint32_t> color;
    std::vector<Kind> kind;
    std::vector<std::uint8_t> alive;
    std::vector<std::uint32_t> id;    // stable identity across compaction
    std::vector<std::string> name;

    // Trails: one flat ring buffer, kTrailLength slots per body.
    std::vector<glm::vec3> trail;
    std::vector<int> trailHead;
    std::vector<int> trailCount;

    std::uint32_t nextId = 1;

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
        id.clear(); name.clear();
        trail.clear(); trailHead.clear(); trailCount.clear();
    }

    static std::uint32_t packColor(glm::vec3 c) {
        const auto u8 = [](float v) {
            return static_cast<std::uint32_t>(std::clamp(v, 0.0f, 1.0f) * 255.0f + 0.5f);
        };
        return u8(c.r) | (u8(c.g) << 8) | (u8(c.b) << 16) | (255u << 24);
    }

    static glm::vec3 unpackColor(std::uint32_t c) {
        return glm::vec3(static_cast<float>(c & 255) / 255.0f,
                         static_cast<float>((c >> 8) & 255) / 255.0f,
                         static_cast<float>((c >> 16) & 255) / 255.0f);
    }

    int add(glm::vec3 p, glm::vec3 v, float m, float r, Kind k, glm::vec3 rgb, std::string nm = {}) {
        px.push_back(p.x); py.push_back(p.y); pz.push_back(p.z);
        vx.push_back(v.x); vy.push_back(v.y); vz.push_back(v.z);
        ax.push_back(0); ay.push_back(0); az.push_back(0);
        mass.push_back(m);
        radius.push_back(r);
        color.push_back(packColor(rgb));
        kind.push_back(k);
        alive.push_back(1);
        const std::uint32_t newId = nextId++;
        id.push_back(newId);
        if (nm.empty()) nm = std::string(kindName(k)) + " #" + std::to_string(newId);
        name.push_back(std::move(nm));
        trail.insert(trail.end(), kTrailLength, p);
        trailHead.push_back(0);
        trailCount.push_back(1);
        return static_cast<int>(px.size() - 1);
    }

    [[nodiscard]] const glm::vec3* trailOf(std::size_t i) const { return trail.data() + i * kTrailLength; }

    void recordTrail(std::size_t i) {
        glm::vec3* t = trail.data() + i * kTrailLength;
        int& head = trailHead[i];
        head = (head + 1) % kTrailLength;
        t[head] = glm::vec3(px[i], py[i], pz[i]);
        trailCount[i] = std::min(trailCount[i] + 1, kTrailLength);
    }

    void resetTrail(std::size_t i) {
        trailCount[i] = 1;
        trail[i * kTrailLength + static_cast<std::size_t>(trailHead[i])] = pos(static_cast<int>(i));
    }

    [[nodiscard]] int indexOf(std::uint32_t bodyId) const {
        for (std::size_t i = 0; i < id.size(); ++i)
            if (id[i] == bodyId && alive[i]) return static_cast<int>(i);
        return -1;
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
                id[w] = id[i];
                name[w] = std::move(name[i]);
                std::copy_n(trail.begin() + static_cast<std::ptrdiff_t>(i * kTrailLength), kTrailLength,
                            trail.begin() + static_cast<std::ptrdiff_t>(w * kTrailLength));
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
        id.resize(w); name.resize(w);
        trail.resize(w * kTrailLength); trailHead.resize(w); trailCount.resize(w);
    }

    [[nodiscard]] glm::vec3 pos(int i) const { return {px[i], py[i], pz[i]}; }
    [[nodiscard]] glm::vec3 vel(int i) const { return {vx[i], vy[i], vz[i]}; }
    [[nodiscard]] glm::vec3 acc(int i) const { return {ax[i], ay[i], az[i]}; }
    void setPos(int i, glm::vec3 p) { px[i] = p.x; py[i] = p.y; pz[i] = p.z; }
    void setVel(int i, glm::vec3 v) { vx[i] = v.x; vy[i] = v.y; vz[i] = v.z; }
};

} // namespace nbody
