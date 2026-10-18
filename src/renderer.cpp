#include "renderer.hpp"

#include "gl_utils.hpp"

#include <cmath>
#include <glm/gtc/type_ptr.hpp>

namespace nbody {
namespace {

const char* kBodyVS = R"(#version 330 core
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNrm;
layout(location=2) in vec4 iPosRadius;
layout(location=3) in vec4 iColorKind;
uniform mat4 uVP;
uniform vec3 uEye;
out vec3 vNrm;
out vec3 vWorld;
out vec3 vColor;
out float vKind;
out vec3 vEye;
void main() {
    float r = iPosRadius.w;
    vec3 world = iPosRadius.xyz + aPos * r;
    vWorld = world;
    vNrm = aNrm;
    vColor = iColorKind.rgb;
    vKind = iColorKind.a;
    vEye = uEye;
    gl_Position = uVP * vec4(world, 1.0);
}
)";

const char* kBodyFS = R"(#version 330 core
in vec3 vNrm;
in vec3 vWorld;
in vec3 vColor;
in float vKind;
in vec3 vEye;
out vec4 frag;
void main() {
    vec3 n = normalize(vNrm);
    vec3 L = normalize(vec3(0.35, 0.85, 0.25));
    vec3 V = normalize(vEye - vWorld);
    float ndl = max(dot(n, L), 0.0);
    float spec = pow(max(dot(reflect(-L, n), V), 0.0), 32.0);
    vec3 col;
    if (vKind > 1.5) {
        float rim = pow(1.0 - max(dot(n, V), 0.0), 3.0);
        col = vec3(0.02, 0.02, 0.03) + vec3(0.8, 0.35, 0.1) * rim * 0.65;
    } else if (vKind > 0.5) {
        col = vColor * (0.55 + 0.65 * ndl) + vColor * spec * 0.35 + vColor * 0.25;
    } else {
        col = vColor * (0.18 + 0.82 * ndl) + vec3(0.9) * spec * 0.25;
    }
    frag = vec4(col, 1.0);
}
)";

const char* kLineVS = R"(#version 330 core
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aCol;
uniform mat4 uVP;
out vec3 vCol;
void main() {
    vCol = aCol;
    gl_Position = uVP * vec4(aPos, 1.0);
}
)";

const char* kLineFS = R"(#version 330 core
in vec3 vCol;
out vec4 frag;
void main() { frag = vec4(vCol, 1.0); }
)";

struct Instance {
    float px, py, pz, radius;
    float r, g, b, kind;
};

} // namespace

void Renderer::init() {
    bodyProg_ = linkProgram(kBodyVS, kBodyFS);
    lineProg_ = linkProgram(kLineVS, kLineFS);
    sphere_ = makeUvSphere(24, 16);
    disk_ = makeDisk(48);

    glGenBuffers(1, &instanceVbo_);
    glBindVertexArray(sphere_.vao);
    glBindBuffer(GL_ARRAY_BUFFER, instanceVbo_);
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(2, 4, GL_FLOAT, GL_FALSE, sizeof(Instance), nullptr);
    glVertexAttribDivisor(2, 1);
    glEnableVertexAttribArray(3);
    glVertexAttribPointer(3, 4, GL_FLOAT, GL_FALSE, sizeof(Instance),
                          reinterpret_cast<void*>(4 * sizeof(float)));
    glVertexAttribDivisor(3, 1);

    glBindVertexArray(disk_.vao);
    glBindBuffer(GL_ARRAY_BUFFER, instanceVbo_);
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(2, 4, GL_FLOAT, GL_FALSE, sizeof(Instance), nullptr);
    glVertexAttribDivisor(2, 1);
    glEnableVertexAttribArray(3);
    glVertexAttribPointer(3, 4, GL_FLOAT, GL_FALSE, sizeof(Instance),
                          reinterpret_cast<void*>(4 * sizeof(float)));
    glVertexAttribDivisor(3, 1);
    glBindVertexArray(0);

    glGenVertexArrays(1, &lineVao_);
    glGenBuffers(1, &lineVbo_);
    glBindVertexArray(lineVao_);
    glBindBuffer(GL_ARRAY_BUFFER, lineVbo_);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(LineVert), nullptr);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(LineVert),
                          reinterpret_cast<void*>(sizeof(glm::vec3)));
    glBindVertexArray(0);

    glEnable(GL_DEPTH_TEST);
    glEnable(GL_PROGRAM_POINT_SIZE);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
}

void Renderer::shutdown() {
    sphere_.destroy();
    disk_.destroy();
    if (instanceVbo_) glDeleteBuffers(1, &instanceVbo_);
    if (lineVbo_) glDeleteBuffers(1, &lineVbo_);
    if (lineVao_) glDeleteVertexArrays(1, &lineVao_);
    if (bodyProg_) glDeleteProgram(bodyProg_);
    if (lineProg_) glDeleteProgram(lineProg_);
}

void Renderer::resize(int w, int h) {
    width_ = std::max(w, 1);
    height_ = std::max(h, 1);
    glViewport(0, 0, width_, height_);
}

void Renderer::draw(const BodyStore& bodies, const Camera& cam, const SimParams& params,
                    const OverlayFlags& overlay, const SpawnPreview& spawn,
                    const std::vector<std::vector<glm::vec3>>& predicted) {
    glViewport(0, 0, width_, height_);
    glClearColor(0.017f, 0.018f, 0.028f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    const float aspect = static_cast<float>(width_) / static_cast<float>(height_);
    const glm::mat4 vp = cam.projection(aspect) * cam.view();
    const glm::vec3 eye = cam.position();

    lines_.clear();
    if (overlay.showGridFloor) appendFloor();
    if (overlay.potentialGrid) appendPotentialGrid(bodies, params);
    if (overlay.orbitTraces) appendTrails(bodies);
    if (overlay.predictedOrbits) appendPredicted(predicted);
    appendVectors(bodies, overlay, params);
    appendSpawnArrow(spawn);
    flushLines(vp);

    if (overlay.accretionDisks) drawDisks(bodies, vp, eye);
    drawBodies(bodies, vp, eye);
}

void Renderer::drawBodies(const BodyStore& bodies, const glm::mat4& vp, const glm::vec3& eye) {
    std::vector<Instance> inst;
    inst.reserve(bodies.size());
    for (std::size_t i = 0; i < bodies.size(); ++i) {
        if (!bodies.alive[i]) continue;
        const glm::vec3 c = BodyStore::unpackColor(bodies.color[i]);
        inst.push_back({bodies.px[i], bodies.py[i], bodies.pz[i], bodies.radius[i],
                        c.r, c.g, c.b, static_cast<float>(bodies.kind[i])});
    }
    if (inst.empty()) return;
    glUseProgram(bodyProg_);
    glUniformMatrix4fv(glGetUniformLocation(bodyProg_, "uVP"), 1, GL_FALSE, glm::value_ptr(vp));
    glUniform3fv(glGetUniformLocation(bodyProg_, "uEye"), 1, glm::value_ptr(eye));
    glBindBuffer(GL_ARRAY_BUFFER, instanceVbo_);
    glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(inst.size() * sizeof(Instance)), inst.data(),
                 GL_DYNAMIC_DRAW);
    glBindVertexArray(sphere_.vao);
    glDrawElementsInstanced(GL_TRIANGLES, sphere_.indexCount, GL_UNSIGNED_INT, nullptr,
                            static_cast<GLsizei>(inst.size()));
    glBindVertexArray(0);
}

void Renderer::drawDisks(const BodyStore& bodies, const glm::mat4& vp, const glm::vec3& eye) {
    std::vector<Instance> inst;
    for (std::size_t i = 0; i < bodies.size(); ++i) {
        if (!bodies.alive[i] || bodies.kind[i] != Kind::BlackHole) continue;
        inst.push_back({bodies.px[i], bodies.py[i], bodies.pz[i], bodies.radius[i] * 3.4f,
                        1.0f, 0.45f, 0.12f, 2.0f});
    }
    if (inst.empty()) return;
    glUseProgram(bodyProg_);
    glUniformMatrix4fv(glGetUniformLocation(bodyProg_, "uVP"), 1, GL_FALSE, glm::value_ptr(vp));
    glUniform3fv(glGetUniformLocation(bodyProg_, "uEye"), 1, glm::value_ptr(eye));
    glEnable(GL_POLYGON_OFFSET_FILL);
    glPolygonOffset(-1.0f, -1.0f);
    glBindBuffer(GL_ARRAY_BUFFER, instanceVbo_);
    glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(inst.size() * sizeof(Instance)), inst.data(),
                 GL_DYNAMIC_DRAW);
    glBindVertexArray(disk_.vao);
    glDrawElementsInstanced(GL_TRIANGLES, disk_.indexCount, GL_UNSIGNED_INT, nullptr,
                            static_cast<GLsizei>(inst.size()));
    glBindVertexArray(0);
    glDisable(GL_POLYGON_OFFSET_FILL);
}

void Renderer::appendVectors(const BodyStore& bodies, const OverlayFlags& overlay, const SimParams& params) {
    for (std::size_t i = 0; i < bodies.size(); ++i) {
        if (!bodies.alive[i]) continue;
        const glm::vec3 p = bodies.pos(static_cast<int>(i));
        if (overlay.velocityVectors) {
            const glm::vec3 v = bodies.vel(static_cast<int>(i));
            lines_.push_back({p, {0.35f, 0.95f, 0.55f}});
            lines_.push_back({p + v * 0.35f, {0.35f, 0.95f, 0.55f}});
        }
        if (overlay.forceVectors) {
            const glm::vec3 a{bodies.ax[i], bodies.ay[i], bodies.az[i]};
            const glm::vec3 f = a * bodies.mass[i];
            lines_.push_back({p, {1.0f, 0.35f, 0.2f}});
            lines_.push_back({p + f * (0.08f / std::max(params.G, 0.1f)), {1.0f, 0.55f, 0.15f}});
        }
    }
}

void Renderer::appendTrails(const BodyStore& bodies) {
    for (std::size_t i = 0; i < bodies.size(); ++i) {
        if (!bodies.alive[i] || bodies.trailCount[i] < 2) continue;
        const glm::vec3 col = BodyStore::unpackColor(bodies.color[i]) * 0.75f;
        const int count = bodies.trailCount[i];
        const int head = bodies.trailHead[i];
        for (int k = 1; k < count; ++k) {
            const int a = (head - count + k + kTrailLength) % kTrailLength;
            const int b = (head - count + k + 1 + kTrailLength) % kTrailLength;
            lines_.push_back({bodies.trail[i][static_cast<std::size_t>(a)], col});
            lines_.push_back({bodies.trail[i][static_cast<std::size_t>(b)], col});
        }
    }
}

void Renderer::appendPredicted(const std::vector<std::vector<glm::vec3>>& predicted) {
    const glm::vec3 col{0.85f, 0.75f, 0.25f};
    for (const auto& path : predicted) {
        for (std::size_t k = 1; k < path.size(); ++k) {
            lines_.push_back({path[k - 1], col * 0.45f});
            lines_.push_back({path[k], col});
        }
    }
}

void Renderer::appendPotentialGrid(const BodyStore& bodies, const SimParams& params) {
    constexpr int N = 36;
    constexpr float extent = 48.0f;
    constexpr float warp = 2.8f;
    auto sample = [&](float x, float z) {
        float pot = 0;
        for (std::size_t i = 0; i < bodies.size(); ++i) {
            if (!bodies.alive[i]) continue;
            const float dx = x - bodies.px[i];
            const float dy = 0.0f - bodies.py[i];
            const float dz = z - bodies.pz[i];
            const float d = std::sqrt(dx * dx + dy * dy + dz * dz + params.softening * params.softening);
            pot += params.G * bodies.mass[i] / d;
        }
        return glm::vec3(x, -warp * std::log(1.0f + pot * 0.08f), z);
    };
    const glm::vec3 col{0.18f, 0.32f, 0.48f};
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N - 1; ++j) {
            const float x0 = -extent + 2 * extent * (static_cast<float>(i) / (N - 1));
            const float z0 = -extent + 2 * extent * (static_cast<float>(j) / (N - 1));
            const float z1 = -extent + 2 * extent * (static_cast<float>(j + 1) / (N - 1));
            lines_.push_back({sample(x0, z0), col});
            lines_.push_back({sample(x0, z1), col});
            const float xa = -extent + 2 * extent * (static_cast<float>(j) / (N - 1));
            const float xb = -extent + 2 * extent * (static_cast<float>(j + 1) / (N - 1));
            const float z = -extent + 2 * extent * (static_cast<float>(i) / (N - 1));
            lines_.push_back({sample(xa, z), col});
            lines_.push_back({sample(xb, z), col});
        }
    }
}

void Renderer::appendFloor() {
    const glm::vec3 col{0.10f, 0.12f, 0.16f};
    constexpr float e = 80.0f;
    for (int i = -8; i <= 8; ++i) {
        const float t = static_cast<float>(i) * 10.0f;
        lines_.push_back({{-e, 0, t}, col});
        lines_.push_back({{e, 0, t}, col});
        lines_.push_back({{t, 0, -e}, col});
        lines_.push_back({{t, 0, e}, col});
    }
}

void Renderer::appendSpawnArrow(const SpawnPreview& spawn) {
    if (!spawn.active) return;
    const glm::vec3 a = spawn.origin;
    const glm::vec3 b = spawn.origin + spawn.velocity * 0.55f;
    lines_.push_back({a, {1, 1, 1}});
    lines_.push_back({b, {1.0f, 0.85f, 0.2f}});
}

void Renderer::flushLines(const glm::mat4& vp) {
    if (lines_.empty()) return;
    glUseProgram(lineProg_);
    glUniformMatrix4fv(glGetUniformLocation(lineProg_, "uVP"), 1, GL_FALSE, glm::value_ptr(vp));
    glBindVertexArray(lineVao_);
    glBindBuffer(GL_ARRAY_BUFFER, lineVbo_);
    glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(lines_.size() * sizeof(LineVert)), lines_.data(),
                 GL_DYNAMIC_DRAW);
    glDrawArrays(GL_LINES, 0, static_cast<GLsizei>(lines_.size()));
    glBindVertexArray(0);
}

} // namespace nbody
