#pragma once

#include "bodies.hpp"
#include "camera.hpp"
#include "gl_utils.hpp"
#include "physics.hpp"

#include <vector>

namespace nbody {

struct SpawnPreview {
    bool active = false;
    glm::vec3 origin{0};
    glm::vec3 velocity{0};
    SpawnConfig cfg{};
};

class Renderer {
public:
    void init();
    void shutdown();
    void resize(int w, int h);
    void draw(const BodyStore& bodies, const Camera& cam, const SimParams& params,
              const OverlayFlags& overlay, const SpawnPreview& spawn,
              const std::vector<std::vector<glm::vec3>>& predicted);

private:
    struct LineVert {
        glm::vec3 p;
        glm::vec3 c;
    };

    void drawBodies(const BodyStore& bodies, const glm::mat4& vp, const glm::vec3& eye);
    void drawDisks(const BodyStore& bodies, const glm::mat4& vp, const glm::vec3& eye);
    void appendVectors(const BodyStore& bodies, const OverlayFlags& overlay, const SimParams& params);
    void appendTrails(const BodyStore& bodies);
    void appendPredicted(const std::vector<std::vector<glm::vec3>>& predicted);
    void appendPotentialGrid(const BodyStore& bodies, const SimParams& params);
    void appendFloor();
    void appendSpawnArrow(const SpawnPreview& spawn);
    void flushLines(const glm::mat4& vp);

    int width_ = 1, height_ = 1;
    GLuint bodyProg_ = 0, lineProg_ = 0;
    Mesh sphere_{}, disk_{};
    GLuint instanceVbo_ = 0;
    GLuint lineVao_ = 0, lineVbo_ = 0;
    std::vector<LineVert> lines_;
};

} // namespace nbody
