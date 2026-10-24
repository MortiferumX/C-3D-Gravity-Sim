#pragma once

#include <vector>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

namespace nbody {

struct CubeStore {
    std::vector<float> px, py, pz;
    std::vector<float> vx, vy, vz;
    std::vector<float> ax, ay, az;
    std::vector<float> mass;
    std::vector<float> qx, qy, qz, qw;
    std::vector<float> wx, wy, wz;
    std::vector<float> hx, hy, hz;
    std::vector<uint8_t> alive;
    std::vector<uint8_t> asleep;
    std::vector<int> sleepTimer;

    void add(glm::vec3 pos, glm::vec3 vel, float m, glm::vec3 size, glm::vec3 color) {
        px.push_back(pos.x); py.push_back(pos.y); pz.push_back(pos.z);
        vx.push_back(vel.x); vy.push_back(vel.y); vz.push_back(vel.z);
        ax.push_back(0); ay.push_back(0); az.push_back(0);
        mass.push_back(m);
        qx.push_back(0); qy.push_back(0); qz.push_back(0); qw.push_back(1);
        wx.push_back(0); wy.push_back(0); wz.push_back(0);
        hx.push_back(size.x * 0.5f); hy.push_back(size.y * 0.5f); hz.push_back(size.z * 0.5f);
        alive.push_back(1);
        asleep.push_back(0);
        sleepTimer.push_back(0);
    }

    void clear() {
        px.clear(); py.clear(); pz.clear();
        vx.clear(); vy.clear(); vz.clear();
        ax.clear(); ay.clear(); az.clear();
        mass.clear();
        qx.clear(); qy.clear(); qz.clear(); qw.clear();
        wx.clear(); wy.clear(); wz.clear();
        hx.clear(); hy.clear(); hz.clear();
        alive.clear();
        asleep.clear();
        sleepTimer.clear();
    }

    size_t size() const { return px.size(); }

    glm::mat4 getModelMatrix(int i) const {
        glm::vec3 pos{px[i], py[i], pz[i]};
        glm::quat ori{qw[i], qx[i], qy[i], qz[i]};
        glm::vec3 scale{hx[i]*2, hy[i]*2, hz[i]*2};

        glm::mat4 m = glm::translate(glm::mat4(1.0f), pos);
        m *= glm::mat4_cast(ori);
        m = glm::scale(m, scale);
        return m;
    }
};

} // namespace nbody
