#pragma once

#include "bodies.hpp"
#include "camera.hpp"
#include "gl_utils.hpp"
#include "physics.hpp"

#include <random>
#include <vector>

namespace nbody {

struct SpawnPreview {
    bool active = false;
    glm::vec3 origin{0};
    glm::vec3 velocity{0};
    SpawnConfig cfg{};
};

struct RenderInput {
    const Simulation* sim = nullptr;
    const Camera* cam = nullptr;
    const OverlayFlags* overlay = nullptr;
    const SpawnPreview* spawn = nullptr;
    const std::vector<std::vector<glm::vec3>>* predicted = nullptr;
    int selected = -1;
    const OrbitInfo* orbit = nullptr;
    float realTime = 0;
};

struct RenderStats {
    float gpuMs = 0;
    int particles = 0;
    int lineVerts = 0;
    int instances = 0;
    int msaa = 0;
};

class Renderer {
public:
    void init();
    void shutdown();
    void resize(int w, int h);
    void draw(const RenderInput& in);

    // Visual effects driven by simulation events.
    void emit(const std::vector<SimEvent>& events, float camDistance);
    void updateParticles(float dt, bool paused);
    void clearParticles() { particles_.clear(); }

    [[nodiscard]] const RenderStats& stats() const { return stats_; }

private:
    struct LineVert {
        glm::vec3 p;
        glm::vec4 c;
    };
    struct Particle {
        glm::vec3 pos, vel, color;
        float life, maxLife, size, drag;
        bool flash;
    };
    struct BodyInst {
        float px, py, pz, radius;
        float r, g, b, kind;
        float seed, spin, emissive, pad;
    };
    struct GlowInst {
        float px, py, pz, size;
        float r, g, b, a;
    };
    struct DiskInst {
        float px, py, pz, rin;
        float rout, beta, seed, intensity;
    };

    void createTargets();
    void destroyTargets();
    void buildStarfield();

    void drawSky(const glm::mat4& proj, const glm::mat4& view, float time);
    void drawBodies(const RenderInput& in, const glm::mat4& vp, const glm::vec3& eye);
    void drawDisks(const RenderInput& in, const glm::mat4& vp, const glm::vec3& eye);
    void drawGlows(const RenderInput& in, const glm::mat4& view, const glm::mat4& proj);
    void buildLines(const RenderInput& in);
    void appendTrails(const BodyStore& b, const OverlayFlags& o, int selected);
    void appendPredicted(const std::vector<std::vector<glm::vec3>>& predicted, const BodyStore& b);
    void appendPotentialGrid(const Simulation& sim, const Camera& cam);
    void appendOrbit(const BodyStore& b, int selected, const OrbitInfo& orbit);
    void appendVectors(const BodyStore& b, const OverlayFlags& o, const SimParams& p, const glm::vec3& eye);
    void appendFloor(const Camera& cam);
    void appendSpawnArrow(const SpawnPreview& spawn, const glm::vec3& eye);
    void flushLines(const glm::mat4& vp);
    void postProcess(const RenderInput& in, const glm::mat4& view, const glm::mat4& proj);
    void beginStrip() { stripFirst_.push_back(static_cast<GLint>(strips_.size())); }
    void endStrip() {
        const GLint first = stripFirst_.back();
        const GLsizei count = static_cast<GLsizei>(strips_.size()) - first;
        if (count < 2) {
            strips_.resize(static_cast<std::size_t>(first));
            stripFirst_.pop_back();
        } else {
            stripCount_.push_back(count);
        }
    }

    int width_ = 1, height_ = 1;
    int samples_ = 4;

    // Programs.
    GLuint bodyProg_ = 0, lineProg_ = 0, glowProg_ = 0, diskProg_ = 0, skyProg_ = 0, starProg_ = 0;
    GLuint downProg_ = 0, upProg_ = 0, compositeProg_ = 0;

    // Geometry.
    Mesh sphereHi_{}, sphereLo_{}, annulus_{}, quad_{};
    GLuint bodyVboHi_ = 0, bodyVboLo_ = 0, glowVbo_ = 0, diskVbo_ = 0;
    GLuint lineVao_ = 0, lineVbo_ = 0, stripVao_ = 0, stripVbo_ = 0;
    GLuint starVao_ = 0, starVbo_ = 0, emptyVao_ = 0;
    GLsizei starCount_ = 0;

    // Render targets.
    GLuint msaaFbo_ = 0, msaaColor_ = 0, msaaDepth_ = 0;
    GLuint resolveFbo_ = 0, sceneTex_ = 0, depthTex_ = 0;
    static constexpr int kBloomLevels = 6;
    GLuint bloomFbo_[kBloomLevels]{}, bloomTex_[kBloomLevels]{};
    int bloomW_[kBloomLevels]{}, bloomH_[kBloomLevels]{};

    // GPU timing.
    GLuint timer_[3]{};
    int timerFrame_ = 0;

    // CPU-side scratch.
    std::vector<LineVert> lines_, strips_;
    std::vector<GLint> stripFirst_;
    std::vector<GLsizei> stripCount_;
    std::vector<BodyInst> instHi_, instLo_;
    std::vector<GlowInst> glows_;
    std::vector<DiskInst> disks_;
    std::vector<Particle> particles_;
    std::vector<float> gridH_;
    std::mt19937 rng_{77};

    // Light list (stars & bright accretion disks).
    int lightCount_ = 0;
    glm::vec3 lightPos_[8]{};
    glm::vec3 lightCol_[8]{};

    RenderStats stats_{};
};

} // namespace nbody
