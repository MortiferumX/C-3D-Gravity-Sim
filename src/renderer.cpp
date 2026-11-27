#include "renderer.hpp"

#include "shaders.hpp"

#include <algorithm>
#include <cmath>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <string>

#ifdef NBODY_HAS_OPENMP
#include <omp.h>
#endif

namespace nbody {
namespace {

constexpr int kMaxParticles = 60000;
constexpr std::size_t kTrailVertexBudget = 600000;

GLint U(GLuint prog, const char* name) { return glGetUniformLocation(prog, name); }

std::string withNoise(const char* body) {
    return std::string("#version 330 core\n") + shaders::kNoise + body;
}

void bindInstanceAttribs(GLuint vao, GLuint vbo, int floatsPerInstance, int firstLoc, int vec4Count) {
    glBindVertexArray(vao);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    const GLsizei stride = static_cast<GLsizei>(floatsPerInstance * sizeof(float));
    for (int k = 0; k < vec4Count; ++k) {
        const GLuint loc = static_cast<GLuint>(firstLoc + k);
        glEnableVertexAttribArray(loc);
        glVertexAttribPointer(loc, 4, GL_FLOAT, GL_FALSE, stride,
                              reinterpret_cast<void*>(static_cast<std::size_t>(k) * 4 * sizeof(float)));
        glVertexAttribDivisor(loc, 1);
    }
    glBindVertexArray(0);
}

template <class T>
void upload(GLuint vbo, const std::vector<T>& data) {
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    // Orphan + upload: lets the driver avoid stalling on buffers still in flight.
    glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(data.size() * sizeof(T)), nullptr, GL_STREAM_DRAW);
    glBufferSubData(GL_ARRAY_BUFFER, 0, static_cast<GLsizeiptr>(data.size() * sizeof(T)), data.data());
}

float hashf(std::uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16;
    return static_cast<float>(x & 0xFFFFFF) / static_cast<float>(0xFFFFFF);
}

float lightPower(float mass) { return 120.0f * std::pow(std::max(mass, 0.01f) / 100.0f, 0.75f); }

float starEmissive(float mass) { return 2.2f + 1.1f * std::log10(1.0f + mass); }

} // namespace

void Renderer::init() {
    bodyProg_ = linkProgram(shaders::kBodyVS, withNoise(shaders::kBodyFS).c_str());
    lineProg_ = linkProgram(shaders::kLineVS, shaders::kLineFS);
    glowProg_ = linkProgram(shaders::kGlowVS, shaders::kGlowFS);
    diskProg_ = linkProgram(shaders::kDiskVS, withNoise(shaders::kDiskFS).c_str());
    skyProg_ = linkProgram(shaders::kSkyVS, withNoise(shaders::kSkyFS).c_str());
    starProg_ = linkProgram(shaders::kStarVS, shaders::kStarFS);
    downProg_ = linkProgram(shaders::kFullscreenVS, shaders::kDownFS);
    upProg_ = linkProgram(shaders::kFullscreenVS, shaders::kUpFS);
    compositeProg_ = linkProgram(shaders::kFullscreenVS, withNoise(shaders::kCompositeFS).c_str());

    sphereHi_ = makeUvSphere(48, 32);
    sphereLo_ = makeUvSphere(12, 8);
    annulus_ = makeAnnulus(160, 24);
    quad_ = makeQuad();

    glGenBuffers(1, &bodyVboHi_);
    glGenBuffers(1, &bodyVboLo_);
    glGenBuffers(1, &glowVbo_);
    glGenBuffers(1, &diskVbo_);
    bindInstanceAttribs(sphereHi_.vao, bodyVboHi_, 12, 2, 3);
    bindInstanceAttribs(sphereLo_.vao, bodyVboLo_, 12, 2, 3);
    bindInstanceAttribs(quad_.vao, glowVbo_, 8, 2, 2);
    bindInstanceAttribs(annulus_.vao, diskVbo_, 8, 2, 2);

    auto makeLineVao = [](GLuint& vao, GLuint& vbo) {
        glGenVertexArrays(1, &vao);
        glGenBuffers(1, &vbo);
        glBindVertexArray(vao);
        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(LineVert), nullptr);
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, sizeof(LineVert), reinterpret_cast<void*>(sizeof(glm::vec3)));
        glBindVertexArray(0);
    };
    makeLineVao(lineVao_, lineVbo_);
    makeLineVao(stripVao_, stripVbo_);
    glGenVertexArrays(1, &emptyVao_);

    buildStarfield();

    GLint maxSamples = 0;
    glGetIntegerv(GL_MAX_SAMPLES, &maxSamples);
    samples_ = std::clamp(maxSamples, 0, 4);
    stats_.msaa = samples_;
    glGenQueries(3, timer_);

    glEnable(GL_PROGRAM_POINT_SIZE);
    createTargets();
}

void Renderer::buildStarfield() {
    struct StarV { float x, y, z, r, g, b, size; float pad; };
    std::vector<StarV> stars;
    std::uniform_real_distribution<float> U(0.0f, 1.0f);
    const glm::vec3 pole = glm::normalize(glm::vec3(0.25f, 0.9f, -0.35f));
    while (stars.size() < 9000) {
        const float z = U(rng_) * 2.0f - 1.0f;
        const float a = U(rng_) * 6.2831853f;
        const float s = std::sqrt(1.0f - z * z);
        const glm::vec3 d(s * std::cos(a), z, s * std::sin(a));
        // Concentrate toward the galactic band.
        const float lat = glm::dot(d, pole);
        if (U(rng_) > 0.25f + 0.75f * std::exp(-lat * lat / 0.03f)) continue;
        // Power-law brightness: many faint stars, few bright ones.
        const float mag = std::pow(U(rng_), 5.0f);
        const float temp = 2800.0f + 12000.0f * std::pow(U(rng_), 2.0f);
        const glm::vec3 c = blackbodyColor(temp) * (0.15f + 3.2f * mag);
        stars.push_back({d.x, d.y, d.z, c.r, c.g, c.b, 1.2f + 2.6f * mag, 0});
    }
    starCount_ = static_cast<GLsizei>(stars.size());
    glGenVertexArrays(1, &starVao_);
    glGenBuffers(1, &starVbo_);
    glBindVertexArray(starVao_);
    glBindBuffer(GL_ARRAY_BUFFER, starVbo_);
    glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(stars.size() * sizeof(StarV)), stars.data(), GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(StarV), nullptr);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, sizeof(StarV), reinterpret_cast<void*>(3 * sizeof(float)));
    glBindVertexArray(0);
}

void Renderer::createTargets() {
    destroyTargets();
    const int w = width_, h = height_;

    glGenFramebuffers(1, &msaaFbo_);
    glBindFramebuffer(GL_FRAMEBUFFER, msaaFbo_);
    glGenRenderbuffers(1, &msaaColor_);
    glBindRenderbuffer(GL_RENDERBUFFER, msaaColor_);
    if (samples_ > 0)
        glRenderbufferStorageMultisample(GL_RENDERBUFFER, samples_, GL_RGBA16F, w, h);
    else
        glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA16F, w, h);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, msaaColor_);
    glGenRenderbuffers(1, &msaaDepth_);
    glBindRenderbuffer(GL_RENDERBUFFER, msaaDepth_);
    if (samples_ > 0)
        glRenderbufferStorageMultisample(GL_RENDERBUFFER, samples_, GL_DEPTH_COMPONENT24, w, h);
    else
        glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, w, h);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, msaaDepth_);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE && samples_ > 0) {
        samples_ = 0;
        stats_.msaa = 0;
        createTargets();
        return;
    }

    glGenFramebuffers(1, &resolveFbo_);
    glBindFramebuffer(GL_FRAMEBUFFER, resolveFbo_);
    sceneTex_ = makeTexture2D(w, h, GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT, GL_LINEAR);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, sceneTex_, 0);
    depthTex_ = makeTexture2D(w, h, GL_DEPTH_COMPONENT24, GL_DEPTH_COMPONENT, GL_UNSIGNED_INT, GL_NEAREST);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, depthTex_, 0);

    int bw = std::max(w / 2, 1), bh = std::max(h / 2, 1);
    for (int i = 0; i < kBloomLevels; ++i) {
        bloomW_[i] = bw;
        bloomH_[i] = bh;
        bloomTex_[i] = makeTexture2D(bw, bh, GL_R11F_G11F_B10F, GL_RGB, GL_FLOAT, GL_LINEAR);
        glGenFramebuffers(1, &bloomFbo_[i]);
        glBindFramebuffer(GL_FRAMEBUFFER, bloomFbo_[i]);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, bloomTex_[i], 0);
        bw = std::max(bw / 2, 1);
        bh = std::max(bh / 2, 1);
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

void Renderer::destroyTargets() {
    if (msaaFbo_) glDeleteFramebuffers(1, &msaaFbo_);
    if (msaaColor_) glDeleteRenderbuffers(1, &msaaColor_);
    if (msaaDepth_) glDeleteRenderbuffers(1, &msaaDepth_);
    if (resolveFbo_) glDeleteFramebuffers(1, &resolveFbo_);
    if (sceneTex_) glDeleteTextures(1, &sceneTex_);
    if (depthTex_) glDeleteTextures(1, &depthTex_);
    for (int i = 0; i < kBloomLevels; ++i) {
        if (bloomFbo_[i]) glDeleteFramebuffers(1, &bloomFbo_[i]);
        if (bloomTex_[i]) glDeleteTextures(1, &bloomTex_[i]);
        bloomFbo_[i] = bloomTex_[i] = 0;
    }
    msaaFbo_ = msaaColor_ = msaaDepth_ = resolveFbo_ = sceneTex_ = depthTex_ = 0;
}

void Renderer::shutdown() {
    destroyTargets();
    sphereHi_.destroy();
    sphereLo_.destroy();
    annulus_.destroy();
    quad_.destroy();
    GLuint bufs[] = {bodyVboHi_, bodyVboLo_, glowVbo_, diskVbo_, lineVbo_, stripVbo_, starVbo_};
    glDeleteBuffers(7, bufs);
    GLuint vaos[] = {lineVao_, stripVao_, starVao_, emptyVao_};
    glDeleteVertexArrays(4, vaos);
    for (GLuint p : {bodyProg_, lineProg_, glowProg_, diskProg_, skyProg_, starProg_, downProg_, upProg_, compositeProg_})
        if (p) glDeleteProgram(p);
    glDeleteQueries(3, timer_);
}

void Renderer::resize(int w, int h) {
    w = std::max(w, 1);
    h = std::max(h, 1);
    if (w == width_ && h == height_ && msaaFbo_) return;
    width_ = w;
    height_ = h;
    createTargets();
}

// ───────────────────────────── particles ─────────────────────────────

void Renderer::emit(const std::vector<SimEvent>& events, float camDistance) {
    std::uniform_real_distribution<float> U(-1.0f, 1.0f);
    std::uniform_real_distribution<float> U01(0.0f, 1.0f);
    auto randDir = [&] {
        glm::vec3 d;
        do d = glm::vec3(U(rng_), U(rng_), U(rng_));
        while (glm::dot(d, d) > 1.0f || glm::dot(d, d) < 1e-4f);
        return glm::normalize(d);
    };
    const float sizeK = std::clamp(camDistance / 50.0f, 0.4f, 3.0f);
    for (const SimEvent& e : events) {
        if (static_cast<int>(particles_.size()) > kMaxParticles) break;
        const glm::vec3 hot = glm::mix(e.color, glm::vec3(1.0f, 0.85f, 0.6f), 0.5f);
        int count = 0;
        float speed = 1.0f, life = 1.2f, flashSize = e.scale * 4.0f, flashI = 6.0f;
        glm::vec3 flashCol = hot;
        switch (e.type) {
        case SimEvent::Type::Bounce:
            count = std::clamp(static_cast<int>(std::sqrt(e.energy) * 6.0f), 6, 80);
            speed = 1.5f + std::sqrt(e.energy) * 0.3f;
            life = 0.7f;
            flashSize = e.scale * 2.0f;
            flashI = 3.0f;
            break;
        case SimEvent::Type::Merge:
            count = std::clamp(static_cast<int>(std::sqrt(e.energy) * 10.0f), 20, 500);
            speed = 1.0f + std::min(std::sqrt(e.energy) * 0.4f, 8.0f);
            life = 1.6f;
            break;
        case SimEvent::Type::Swallow:
            count = std::clamp(static_cast<int>(std::sqrt(e.energy) * 6.0f), 30, 400);
            speed = 2.0f;
            life = 1.4f;
            flashCol = {1.0f, 0.6f, 0.3f};
            flashI = 10.0f;
            flashSize = e.scale * 6.0f;
            break;
        case SimEvent::Type::Disrupt:
            count = 600;
            speed = 1.8f;
            life = 2.6f;
            flashI = 8.0f;
            break;
        case SimEvent::Type::Ignition:
            count = 900;
            speed = 5.0f;
            life = 2.2f;
            flashCol = {1.0f, 0.9f, 0.7f};
            flashI = 30.0f;
            flashSize = e.scale * 14.0f;
            break;
        case SimEvent::Type::Collapse:
            count = 1500;
            speed = 9.0f;
            life = 3.0f;
            flashCol = {0.7f, 0.8f, 1.0f};
            flashI = 50.0f;
            flashSize = e.scale * 12.0f;
            break;
        }
        // A short, bright flash billboard.
        particles_.push_back({e.pos, e.vel, flashCol * flashI, 0.0f, 0.45f, std::max(flashSize, 0.6f), 0.0f, true});
        const bool shell = e.type == SimEvent::Type::Collapse || e.type == SimEvent::Type::Ignition;
        for (int k = 0; k < count; ++k) {
            glm::vec3 dir = randDir();
            if (shell && (k & 1)) dir.y *= 0.08f; // equatorial shock ring
            const float sp = speed * (0.25f + 0.75f * U01(rng_));
            const float t = U01(rng_);
            const glm::vec3 col = glm::mix(hot * 4.0f, e.color * 1.5f, t);
            particles_.push_back({e.pos + dir * e.scale * 0.5f, e.vel + glm::normalize(dir) * sp, col, 0.0f,
                                  life * (0.4f + 0.6f * U01(rng_)), (0.05f + 0.1f * U01(rng_)) * sizeK, 0.6f, false});
        }
    }
}

void Renderer::updateParticles(float dt, bool paused) {
    if (paused) return;
    std::size_t w = 0;
    for (std::size_t i = 0; i < particles_.size(); ++i) {
        Particle p = particles_[i];
        p.life += dt;
        if (p.life >= p.maxLife) continue;
        p.pos += p.vel * dt;
        p.vel *= std::exp(-p.drag * dt);
        particles_[w++] = p;
    }
    particles_.resize(w);
    stats_.particles = static_cast<int>(w);
}

// ───────────────────────────── frame ─────────────────────────────

void Renderer::draw(const RenderInput& in) {
    const Camera& cam = *in.cam;
    const OverlayFlags& ov = *in.overlay;
    const float aspect = static_cast<float>(width_) / static_cast<float>(height_);
    const glm::mat4 proj = cam.projection(aspect);
    const glm::mat4 view = cam.view();
    const glm::mat4 vp = proj * view;
    const glm::vec3 eye = cam.position();

    // GPU timer (read the query from two frames ago to avoid stalls).
    const int qi = timerFrame_ % 3;
    if (timerFrame_ >= 3) {
        GLuint64 ns = 0;
        GLint ready = 0;
        glGetQueryObjectiv(timer_[qi], GL_QUERY_RESULT_AVAILABLE, &ready);
        if (ready) {
            glGetQueryObjectui64v(timer_[qi], GL_QUERY_RESULT, &ns);
            stats_.gpuMs = stats_.gpuMs * 0.9f + 0.1f * static_cast<float>(ns) * 1e-6f;
        }
    }
    glBeginQuery(GL_TIME_ELAPSED, timer_[qi]);

    // Light list: brightest stars, plus black-hole accretion disks.
    {
        const BodyStore& b = in.sim->bodies;
        struct L { float power; glm::vec3 pos, col; };
        std::vector<L> ls;
        for (std::size_t i = 0; i < b.size(); ++i) {
            if (b.kind[i] == Kind::Star && b.mass[i] >= 1.0f)
                ls.push_back({lightPower(b.mass[i]), b.pos(static_cast<int>(i)), BodyStore::unpackColor(b.color[i])});
            else if (b.kind[i] == Kind::BlackHole && ov.accretionDisks)
                ls.push_back({lightPower(b.mass[i]) * 0.45f, b.pos(static_cast<int>(i)), {1.0f, 0.62f, 0.35f}});
        }
        std::sort(ls.begin(), ls.end(), [](const L& a, const L& c) { return a.power > c.power; });
        lightCount_ = std::min<int>(8, static_cast<int>(ls.size()));
        for (int i = 0; i < lightCount_; ++i) {
            lightPos_[i] = ls[static_cast<std::size_t>(i)].pos;
            lightCol_[i] = ls[static_cast<std::size_t>(i)].col * ls[static_cast<std::size_t>(i)].power;
        }
    }

    glBindFramebuffer(GL_FRAMEBUFFER, msaaFbo_);
    glViewport(0, 0, width_, height_);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    if (ov.starfield) drawSky(proj, view, in.realTime);

    glEnable(GL_DEPTH_TEST);
    glDepthMask(GL_TRUE);
    glDisable(GL_BLEND);
    drawBodies(in, vp, eye);

    // Transparent passes: no depth writes.
    glDepthMask(GL_FALSE);
    glEnable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ONE);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE);
    buildLines(in);
    flushLines(vp);

    glBlendFunc(GL_ONE, GL_ONE);
    drawGlows(in, view, proj);

    if (ov.accretionDisks) {
        // Drawn last and writing depth: the composite pass can then tell the near side of the
        // disk (in front of the hole, unlensed) from the far side (behind it, lensed).
        glDepthMask(GL_TRUE);
        drawDisks(in, vp, eye);
    }

    glDepthMask(GL_TRUE);
    glDisable(GL_BLEND);

    postProcess(in, view, proj);
    glEndQuery(GL_TIME_ELAPSED);
    ++timerFrame_;
}

void Renderer::drawSky(const glm::mat4& proj, const glm::mat4& view, float time) {
    glDisable(GL_DEPTH_TEST);
    glDepthMask(GL_FALSE);
    const glm::mat4 rotView = glm::mat4(glm::mat3(view));
    const glm::mat4 vpRot = proj * rotView;
    glUseProgram(skyProg_);
    glUniformMatrix4fv(U(skyProg_, "uInvVP"), 1, GL_FALSE, glm::value_ptr(glm::inverse(vpRot)));
    glUniform1f(U(skyProg_, "uTime"), time);
    glBindVertexArray(emptyVao_);
    glDrawArrays(GL_TRIANGLES, 0, 3);

    glEnable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ONE);
    glUseProgram(starProg_);
    glUniformMatrix4fv(U(starProg_, "uVP"), 1, GL_FALSE, glm::value_ptr(vpRot));
    glUniform1f(U(starProg_, "uTime"), time);
    glUniform1f(U(starProg_, "uScale"), std::max(1.0f, static_cast<float>(height_) / 1000.0f));
    glBindVertexArray(starVao_);
    glDrawArrays(GL_POINTS, 0, starCount_);
    glBindVertexArray(0);
    glDisable(GL_BLEND);
    glDepthMask(GL_TRUE);
    glEnable(GL_DEPTH_TEST);
}

void Renderer::drawBodies(const RenderInput& in, const glm::mat4& vp, const glm::vec3& eye) {
    const BodyStore& b = in.sim->bodies;
    const SimParams& p = in.sim->params;
    instHi_.clear();
    instLo_.clear();
    const float pxPerUnit = static_cast<float>(height_) * 0.5f / std::tan(glm::radians(in.cam->fovDeg) * 0.5f);
    // With lensing on, the composite pass draws the hole's shadow; a black sphere in the scene
    // would otherwise be magnified into a dark Einstein ring.
    const bool skipHoles = in.overlay->lensing && in.overlay->lensingStrength > 0.05f;
    for (std::size_t i = 0; i < b.size(); ++i) {
        const glm::vec3 c = BodyStore::unpackColor(b.color[i]);
        const Kind k = b.kind[i];
        if (k == Kind::BlackHole && skipHoles) continue;
        float r = b.radius[i];
        if (k == Kind::BlackHole) r = std::max(r, eventHorizon(b.mass[i], p.G, p.lightSpeed));
        const float seed = hashf(b.id[i]);
        const float spinRate = (k == Kind::Star ? 0.05f : 0.25f) * (0.5f + seed) / std::max(r, 0.2f);
        float extra = 0.0f;
        if (k == Kind::Star) extra = starEmissive(b.mass[i]);
        else if (k == Kind::Planet) extra = r >= 0.6f ? 1.0f : 0.0f; // gas giant flag
        const BodyInst inst{b.px[i], b.py[i], b.pz[i], r, c.r, c.g, c.b, static_cast<float>(k),
                            seed * 10.0f, in.realTime * spinRate + seed * 6.28f, extra, 0.0f};
        const float dist = glm::length(b.pos(static_cast<int>(i)) - eye);
        const float px = r / std::max(dist, 1e-3f) * pxPerUnit;
        (px < 6.0f ? instLo_ : instHi_).push_back(inst);
    }
    stats_.instances = static_cast<int>(b.size());
    if (instHi_.empty() && instLo_.empty()) return;

    glUseProgram(bodyProg_);
    glUniformMatrix4fv(U(bodyProg_, "uVP"), 1, GL_FALSE, glm::value_ptr(vp));
    glUniform3fv(U(bodyProg_, "uEye"), 1, glm::value_ptr(eye));
    glUniform1f(U(bodyProg_, "uTime"), in.realTime);
    glUniform1i(U(bodyProg_, "uLightCount"), lightCount_);
    glUniform3fv(U(bodyProg_, "uLightPos"), 8, glm::value_ptr(lightPos_[0]));
    glUniform3fv(U(bodyProg_, "uLightCol"), 8, glm::value_ptr(lightCol_[0]));

    if (!instHi_.empty()) {
        upload(bodyVboHi_, instHi_);
        glBindVertexArray(sphereHi_.vao);
        glDrawElementsInstanced(GL_TRIANGLES, sphereHi_.indexCount, GL_UNSIGNED_INT, nullptr,
                                static_cast<GLsizei>(instHi_.size()));
    }
    if (!instLo_.empty()) {
        upload(bodyVboLo_, instLo_);
        glBindVertexArray(sphereLo_.vao);
        glDrawElementsInstanced(GL_TRIANGLES, sphereLo_.indexCount, GL_UNSIGNED_INT, nullptr,
                                static_cast<GLsizei>(instLo_.size()));
    }
    glBindVertexArray(0);
}

void Renderer::drawDisks(const RenderInput& in, const glm::mat4& vp, const glm::vec3& eye) {
    const BodyStore& b = in.sim->bodies;
    const SimParams& p = in.sim->params;
    disks_.clear();
    for (std::size_t i = 0; i < b.size(); ++i) {
        if (b.kind[i] != Kind::BlackHole) continue;
        const float rs = schwarzschildRadius(b.mass[i], p.G, p.lightSpeed);
        const float rv = std::max(b.radius[i], eventHorizon(b.mass[i], p.G, p.lightSpeed));
        // Inner edge at the ISCO (3 r_s), but always clear of the drawn sphere.
        const float rin = std::max(3.0f * rs, rv * 1.6f);
        // Doppler β is computed for r_in = 3 r_s; scale if we had to push the disk outward.
        const float beta = std::sqrt(std::clamp(3.0f * rs / rin, 0.0f, 1.0f));
        disks_.push_back({b.px[i], b.py[i], b.pz[i], rin, rin * 4.0f, beta, hashf(b.id[i]) * 20.0f,
                          0.55f + 0.2f * std::log10(1.0f + b.mass[i])});
    }
    if (disks_.empty()) return;
    glUseProgram(diskProg_);
    glUniformMatrix4fv(U(diskProg_, "uVP"), 1, GL_FALSE, glm::value_ptr(vp));
    glUniform3fv(U(diskProg_, "uEye"), 1, glm::value_ptr(eye));
    glUniform1f(U(diskProg_, "uTime"), in.realTime);
    upload(diskVbo_, disks_);
    glBindVertexArray(annulus_.vao);
    glDrawElementsInstanced(GL_TRIANGLES, annulus_.indexCount, GL_UNSIGNED_INT, nullptr,
                            static_cast<GLsizei>(disks_.size()));
    glBindVertexArray(0);
}

void Renderer::drawGlows(const RenderInput& in, const glm::mat4& view, const glm::mat4& proj) {
    const BodyStore& b = in.sim->bodies;
    glows_.clear();
    for (std::size_t i = 0; i < b.size(); ++i) {
        if (b.kind[i] != Kind::Star) continue;
        const glm::vec3 c = BodyStore::unpackColor(b.color[i]);
        const float m = b.mass[i];
        const float r = b.radius[i];
        // Corona grows slowly with luminosity (L ∝ M^3.5).
        const float size = r * (2.0f + 0.5f * std::log1p(std::max(m, 0.0f) / 8.0f));
        const float I = m < 1.0f ? 0.18f + 1.2f * m : 0.9f;
        glows_.push_back({b.px[i], b.py[i], b.pz[i], std::max(size, 0.35f), c.r * I, c.g * I, c.b * I, 0.0f});
    }
    if (in.overlay->particles) {
        for (const Particle& p : particles_) {
            const float t = p.life / p.maxLife;
            float fade = (1.0f - t) * (1.0f - t);
            float size = p.size;
            if (p.flash) {
                fade = std::exp(-t * 5.0f);
                size *= 0.6f + 1.4f * t;
            }
            const glm::vec3 c = p.color * fade;
            glows_.push_back({p.pos.x, p.pos.y, p.pos.z, size, c.r, c.g, c.b, p.flash ? 0.0f : 1.0f});
        }
    }
    if (glows_.empty()) return;
    glUseProgram(glowProg_);
    glUniformMatrix4fv(U(glowProg_, "uView"), 1, GL_FALSE, glm::value_ptr(view));
    glUniformMatrix4fv(U(glowProg_, "uProj"), 1, GL_FALSE, glm::value_ptr(proj));
    upload(glowVbo_, glows_);
    glBindVertexArray(quad_.vao);
    glDrawElementsInstanced(GL_TRIANGLES, 6, GL_UNSIGNED_INT, nullptr, static_cast<GLsizei>(glows_.size()));
    glBindVertexArray(0);
}

// ───────────────────────────── lines ─────────────────────────────

void Renderer::buildLines(const RenderInput& in) {
    const OverlayFlags& o = *in.overlay;
    const BodyStore& b = in.sim->bodies;
    lines_.clear();
    strips_.clear();
    stripFirst_.clear();
    stripCount_.clear();
    const glm::vec3 eye = in.cam->position();
    if (o.showGridFloor) appendFloor(*in.cam);
    if (o.potentialGrid) appendPotentialGrid(*in.sim, *in.cam);
    if (o.orbitTraces) appendTrails(b, o, in.selected);
    if (o.predictedOrbits && in.predicted) appendPredicted(*in.predicted, b);
    if (o.osculatingOrbit && in.selected >= 0 && in.orbit && in.orbit->valid) appendOrbit(b, in.selected, *in.orbit);
    appendVectors(b, o, in.sim->params, eye);
    if (in.spawn) appendSpawnArrow(*in.spawn, eye);
    stats_.lineVerts = static_cast<int>(lines_.size() + strips_.size());
}

void Renderer::appendTrails(const BodyStore& b, const OverlayFlags& o, int selected) {
    const std::size_t n = b.size();
    if (n == 0) return;
    // Keep the vertex count bounded for very large N.
    const int budgetLen = static_cast<int>(std::min<std::size_t>(kTrailVertexBudget / n, kTrailLength));
    const int maxLen = std::min(o.trailLength, budgetLen);
    for (std::size_t i = 0; i < n; ++i) {
        const int len = static_cast<int>(i) == selected ? kTrailLength : maxLen;
        const int count = std::min(b.trailCount[i], len);
        if (count < 2) continue;
        glm::vec3 col = BodyStore::unpackColor(b.color[i]);
        if (b.kind[i] == Kind::BlackHole) col = {0.9f, 0.5f, 0.25f};
        const bool isSel = static_cast<int>(i) == selected;
        // Normalise brightness so dark bodies still leave visible, coloured trails.
        col = col / std::max(std::max(col.r, std::max(col.g, col.b)), 0.05f) * 0.8f;
        const float strength = (isSel ? 1.8f : 1.0f) * (b.kind[i] == Kind::Debris && !isSel ? 0.25f : 1.0f);
        const glm::vec3* t = b.trailOf(i);
        const int head = b.trailHead[i];
        const float a0 = 0.85f * o.trailFade * strength;
        const float inv = 1.0f / static_cast<float>(count - 1);
        beginStrip();
        for (int k = 0; k < count; ++k) {
            const int idx = (head - count + 1 + k + kTrailLength * 2) % kTrailLength;
            const float age = static_cast<float>(k) * inv; // 0 oldest → 1 newest
            strips_.push_back({t[idx], glm::vec4(col, age * age * a0)});
        }
        strips_.push_back({b.pos(static_cast<int>(i)), glm::vec4(col, 0.85f * o.trailFade * strength)});
        endStrip();
    }
}

void Renderer::appendPredicted(const std::vector<std::vector<glm::vec3>>& predicted, const BodyStore& b) {
    for (std::size_t i = 0; i < predicted.size() && i < b.size(); ++i) {
        const auto& path = predicted[i];
        if (path.size() < 2) continue;
        const glm::vec3 col = glm::mix(BodyStore::unpackColor(b.color[i]), glm::vec3(1.0f, 0.85f, 0.3f), 0.6f);
        beginStrip();
        strips_.push_back({b.pos(static_cast<int>(i)), glm::vec4(col, 0.7f)});
        for (std::size_t k = 0; k < path.size(); ++k) {
            const float t = static_cast<float>(k) / static_cast<float>(path.size());
            // Dashed look: alternate alpha every few samples.
            const float dash = ((k / 4) % 2 == 0) ? 1.0f : 0.25f;
            strips_.push_back({path[k], glm::vec4(col, 0.7f * (1.0f - t) * dash)});
        }
        endStrip();
    }
}

void Renderer::appendOrbit(const BodyStore& b, int selected, const OrbitInfo& o) {
    if (o.primary < 0 || o.primary >= static_cast<int>(b.size()) || selected >= static_cast<int>(b.size())) return;
    const glm::vec3 c = b.pos(o.primary);
    const float e = o.eccentricity;
    const float hl = glm::length(o.hVec);
    if (hl < 1e-6f) return;
    const glm::vec3 hN = o.hVec / hl;
    glm::vec3 P;
    if (e > 1e-4f)
        P = o.eccVec / e;
    else {
        const glm::vec3 r = b.pos(selected) - c;
        P = glm::normalize(r - hN * glm::dot(r, hN));
    }
    const glm::vec3 Q = glm::cross(hN, P);
    // Semi-latus rectum p = h² / μ = a (1 − e²).
    const float pRect = hl * hl / std::max(o.mu, 1e-6f);
    const glm::vec4 col(0.35f, 0.9f, 1.0f, 0.55f);
    const int segs = 256;
    float nuMax = 3.14159265f;
    if (e >= 1.0f) nuMax = std::acos(-1.0f / e) * 0.97f;
    beginStrip();
    for (int k = 0; k <= segs; ++k) {
        const float nu = -nuMax + 2.0f * nuMax * static_cast<float>(k) / static_cast<float>(segs);
        const float r = pRect / (1.0f + e * std::cos(nu));
        if (r < 0 || r > 4000.0f) continue;
        strips_.push_back({c + r * (std::cos(nu) * P + std::sin(nu) * Q), col});
    }
    endStrip();
    // Apsides markers and the line of apsides.
    const float q = pRect / (1.0f + e);
    const glm::vec3 peri = c + q * P;
    lines_.push_back({c, glm::vec4(0.35f, 0.9f, 1.0f, 0.15f)});
    lines_.push_back({peri, glm::vec4(0.35f, 0.9f, 1.0f, 0.35f)});
    auto cross3 = [&](glm::vec3 at, glm::vec4 cc, float s) {
        for (glm::vec3 ax : {P, Q, hN}) {
            lines_.push_back({at - ax * s, cc});
            lines_.push_back({at + ax * s, cc});
        }
    };
    cross3(peri, glm::vec4(1.0f, 0.6f, 0.3f, 0.9f), std::max(0.15f, q * 0.03f));
    if (e < 1.0f) {
        const glm::vec3 apo = c - pRect / (1.0f - e) * P;
        cross3(apo, glm::vec4(0.5f, 0.7f, 1.0f, 0.9f), std::max(0.15f, q * 0.03f));
        lines_.push_back({c, glm::vec4(0.35f, 0.9f, 1.0f, 0.15f)});
        lines_.push_back({apo, glm::vec4(0.35f, 0.9f, 1.0f, 0.15f)});
    }
}

void Renderer::appendPotentialGrid(const Simulation& sim, const Camera& cam) {
    constexpr int N = 96;
    const float extent = std::clamp(cam.distance * 1.3f, 30.0f, 600.0f);
    const float cell = 2.0f * extent / static_cast<float>(N - 1);
    // Snap to the grid cell so lines don't swim when the camera moves.
    const float cx = std::round(cam.target.x / cell) * cell;
    const float cz = std::round(cam.target.z / cell) * cell;
    const float warp = 2.8f * extent / 48.0f;
    const float k = 0.08f * 48.0f / extent;

    gridH_.resize(static_cast<std::size_t>(N * N));
    const bool parallel = sim.fieldSize() > 24;
#ifdef NBODY_HAS_OPENMP
#pragma omp parallel for schedule(static) if (parallel)
#endif
    for (int j = 0; j < N; ++j)
        for (int i = 0; i < N; ++i) {
            const float x = cx - extent + cell * static_cast<float>(i);
            const float z = cz - extent + cell * static_cast<float>(j);
            const float pot = sim.fieldPotential({x, 0.0f, z});
            gridH_[static_cast<std::size_t>(j * N + i)] = -warp * std::log(1.0f + pot * k);
        }
    auto vert = [&](int i, int j) {
        const float x = cx - extent + cell * static_cast<float>(i);
        const float z = cz - extent + cell * static_cast<float>(j);
        const float h = gridH_[static_cast<std::size_t>(j * N + i)];
        const float dx = (x - cx) / extent, dz = (z - cz) / extent;
        const float fade = std::clamp(1.0f - (dx * dx + dz * dz), 0.0f, 1.0f);
        const float deep = std::clamp(-h / (warp * 2.5f), 0.0f, 1.0f);
        const glm::vec3 col = glm::mix(glm::vec3(0.12f, 0.28f, 0.5f), glm::vec3(0.45f, 0.75f, 1.4f), deep);
        return LineVert{{x, h, z}, glm::vec4(col, 0.26f * fade * fade)};
    };
    for (int j = 0; j < N; j += 2) {
        beginStrip();
        for (int i = 0; i < N; ++i) strips_.push_back(vert(i, j));
        endStrip();
    }
    for (int i = 0; i < N; i += 2) {
        beginStrip();
        for (int j = 0; j < N; ++j) strips_.push_back(vert(i, j));
        endStrip();
    }
}

void Renderer::appendVectors(const BodyStore& b, const OverlayFlags& o, const SimParams& p, const glm::vec3& eye) {
    if (!o.velocityVectors && !o.forceVectors) return;
    auto arrow = [&](glm::vec3 from, glm::vec3 to, glm::vec3 col) {
        const glm::vec3 d = to - from;
        const float len = glm::length(d);
        if (len < 1e-4f) return;
        const glm::vec3 dir = d / len;
        glm::vec3 side = glm::cross(dir, glm::normalize(eye - to));
        if (glm::length(side) < 1e-4f) side = glm::vec3(0, 1, 0);
        side = glm::normalize(side);
        const float hs = std::min(len * 0.25f, 0.6f);
        lines_.push_back({from, glm::vec4(col, 0.4f)});
        lines_.push_back({to, glm::vec4(col, 0.95f)});
        lines_.push_back({to, glm::vec4(col, 0.95f)});
        lines_.push_back({to - dir * hs + side * hs * 0.5f, glm::vec4(col, 0.95f)});
        lines_.push_back({to, glm::vec4(col, 0.95f)});
        lines_.push_back({to - dir * hs - side * hs * 0.5f, glm::vec4(col, 0.95f)});
    };
    const std::size_t n = std::min<std::size_t>(b.size(), 2000);
    for (std::size_t i = 0; i < n; ++i) {
        const glm::vec3 pos = b.pos(static_cast<int>(i));
        if (o.velocityVectors) arrow(pos, pos + b.vel(static_cast<int>(i)) * 0.35f, {0.35f, 1.2f, 0.55f});
        if (o.forceVectors) {
            // Log-scaled acceleration so both tiny and huge forces stay readable.
            const glm::vec3 a = b.acc(static_cast<int>(i));
            const float al = glm::length(a);
            if (al > 1e-6f)
                arrow(pos, pos + a / al * std::log1p(al / std::max(p.G, 0.1f)) * 1.2f, {1.3f, 0.5f, 0.2f});
        }
    }
}

void Renderer::appendFloor(const Camera& cam) {
    const float step = std::pow(10.0f, std::floor(std::log10(std::max(cam.distance, 1.0f))));
    const float e = step * 10.0f;
    const float cx = std::round(cam.target.x / step) * step;
    const float cz = std::round(cam.target.z / step) * step;
    for (int i = -10; i <= 10; ++i) {
        const float t = static_cast<float>(i) * step;
        const float a = 0.22f * (1.0f - std::abs(static_cast<float>(i)) / 11.0f);
        const glm::vec4 col(0.3f, 0.35f, 0.45f, a);
        const glm::vec4 far(0.3f, 0.35f, 0.45f, 0.0f);
        lines_.push_back({{cx - e, 0, cz + t}, far});
        lines_.push_back({{cx, 0, cz + t}, col});
        lines_.push_back({{cx, 0, cz + t}, col});
        lines_.push_back({{cx + e, 0, cz + t}, far});
        lines_.push_back({{cx + t, 0, cz - e}, far});
        lines_.push_back({{cx + t, 0, cz}, col});
        lines_.push_back({{cx + t, 0, cz}, col});
        lines_.push_back({{cx + t, 0, cz + e}, far});
    }
}

void Renderer::appendSpawnArrow(const SpawnPreview& spawn, const glm::vec3& eye) {
    if (!spawn.active) return;
    const glm::vec3 a = spawn.origin;
    const glm::vec3 c = spawn.origin + spawn.velocity * 0.55f;
    lines_.push_back({a, glm::vec4(1.0f, 1.0f, 1.0f, 0.9f)});
    lines_.push_back({c, glm::vec4(1.4f, 1.1f, 0.3f, 1.0f)});
    // Ghost sphere outline (three great circles).
    const float r = spawn.cfg.radius;
    const glm::vec3 view = glm::normalize(eye - a);
    glm::vec3 u = glm::normalize(glm::cross(view, glm::vec3(0, 1, 0)));
    if (!std::isfinite(u.x)) u = glm::vec3(1, 0, 0);
    const glm::vec3 v = glm::cross(view, u);
    beginStrip();
    for (int k = 0; k <= 48; ++k) {
        const float t = static_cast<float>(k) / 48.0f * 6.2831853f;
        strips_.push_back({a + (u * std::cos(t) + v * std::sin(t)) * r * 1.15f, glm::vec4(spawn.cfg.color * 1.5f, 0.9f)});
    }
    endStrip();
}

void Renderer::flushLines(const glm::mat4& vp) {
    if (lines_.empty() && strips_.empty()) return;
    glUseProgram(lineProg_);
    glUniformMatrix4fv(U(lineProg_, "uVP"), 1, GL_FALSE, glm::value_ptr(vp));
    if (!strips_.empty()) {
        upload(stripVbo_, strips_);
        glBindVertexArray(stripVao_);
        glMultiDrawArrays(GL_LINE_STRIP, stripFirst_.data(), stripCount_.data(),
                          static_cast<GLsizei>(stripCount_.size()));
    }
    if (!lines_.empty()) {
        upload(lineVbo_, lines_);
        glBindVertexArray(lineVao_);
        glDrawArrays(GL_LINES, 0, static_cast<GLsizei>(lines_.size()));
    }
    glBindVertexArray(0);
}

// ───────────────────────────── post ─────────────────────────────

void Renderer::postProcess(const RenderInput& in, const glm::mat4& view, const glm::mat4& proj) {
    const OverlayFlags& ov = *in.overlay;
    // Resolve MSAA colour + depth.
    glBindFramebuffer(GL_READ_FRAMEBUFFER, msaaFbo_);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, resolveFbo_);
    glBlitFramebuffer(0, 0, width_, height_, 0, 0, width_, height_, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    glBlitFramebuffer(0, 0, width_, height_, 0, 0, width_, height_, GL_DEPTH_BUFFER_BIT, GL_NEAREST);

    glDisable(GL_DEPTH_TEST);
    glBindVertexArray(emptyVao_);

    // Bloom: progressive downsample, then tent-filtered additive upsample.
    if (ov.bloom) {
        glUseProgram(downProg_);
        glUniform1i(U(downProg_, "uSrc"), 0);
        glActiveTexture(GL_TEXTURE0);
        for (int i = 0; i < kBloomLevels; ++i) {
            const GLuint src = i == 0 ? sceneTex_ : bloomTex_[i - 1];
            const int sw = i == 0 ? width_ : bloomW_[i - 1];
            const int sh = i == 0 ? height_ : bloomH_[i - 1];
            glBindFramebuffer(GL_FRAMEBUFFER, bloomFbo_[i]);
            glViewport(0, 0, bloomW_[i], bloomH_[i]);
            glBindTexture(GL_TEXTURE_2D, src);
            glUniform2f(U(downProg_, "uTexel"), 1.0f / static_cast<float>(sw), 1.0f / static_cast<float>(sh));
            glUniform1i(U(downProg_, "uFirst"), i == 0 ? 1 : 0);
            glDrawArrays(GL_TRIANGLES, 0, 3);
        }
        glUseProgram(upProg_);
        glUniform1i(U(upProg_, "uSrc"), 0);
        glUniform1f(U(upProg_, "uRadius"), 1.0f);
        glEnable(GL_BLEND);
        glBlendFunc(GL_ONE, GL_ONE);
        for (int i = kBloomLevels - 1; i > 0; --i) {
            glBindFramebuffer(GL_FRAMEBUFFER, bloomFbo_[i - 1]);
            glViewport(0, 0, bloomW_[i - 1], bloomH_[i - 1]);
            glBindTexture(GL_TEXTURE_2D, bloomTex_[i]);
            glUniform2f(U(upProg_, "uTexel"), 1.0f / static_cast<float>(bloomW_[i]), 1.0f / static_cast<float>(bloomH_[i]));
            glDrawArrays(GL_TRIANGLES, 0, 3);
        }
        glDisable(GL_BLEND);
    }

    // Black-hole lens parameters in screen space.
    const Simulation& sim = *in.sim;
    const BodyStore& b = sim.bodies;
    const float tanHalf = std::tan(glm::radians(in.cam->fovDeg) * 0.5f);
    const float radToUv = 1.0f / (2.0f * tanHalf); // small-angle: uv-y units per radian
    glm::vec4 holes[8];
    float holeDepth[8];
    float holeRamp[8];
    int holeCount = 0;
    if (ov.lensing) {
        for (std::size_t i = 0; i < b.size() && holeCount < 8; ++i) {
            if (b.kind[i] != Kind::BlackHole) continue;
            const glm::vec4 vpos = view * glm::vec4(b.pos(static_cast<int>(i)), 1.0f);
            const float D = -vpos.z;
            if (D <= 0.5f) continue;
            const glm::vec4 clip = proj * vpos;
            const glm::vec2 uv = glm::vec2(clip) / clip.w * 0.5f + 0.5f;
            const float rs = schwarzschildRadius(b.mass[i], sim.params.G, sim.params.lightSpeed);
            // Einstein radius for a source at infinity: θ_E = sqrt(2 r_s / D)  (= sqrt(4GM / (c² D))).
            const float thetaE = std::sqrt(2.0f * rs / D) * ov.lensingStrength;
            // Shadow (photon capture) radius: b_c = (3√3 / 2) r_s.
            const float shadow = 2.598f * rs / D;
            const float rv = std::max(b.radius[i], eventHorizon(b.mass[i], sim.params.G, sim.params.lightSpeed));
            holes[holeCount] = {uv.x, uv.y, thetaE * radToUv, shadow * radToUv};
            holeDepth[holeCount] = D - rv;
            holeRamp[holeCount] = 4.0f * std::max(rv, 3.0f * rs);
            ++holeCount;
        }
    }

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glViewport(0, 0, width_, height_);
    glUseProgram(compositeProg_);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, sceneTex_);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, depthTex_);
    glActiveTexture(GL_TEXTURE2);
    glBindTexture(GL_TEXTURE_2D, bloomTex_[0]);
    glUniform1i(U(compositeProg_, "uScene"), 0);
    glUniform1i(U(compositeProg_, "uDepth"), 1);
    glUniform1i(U(compositeProg_, "uBloom"), 2);
    glUniform1f(U(compositeProg_, "uExposure"), ov.exposure);
    glUniform1f(U(compositeProg_, "uBloomStrength"), ov.bloom ? ov.bloomStrength * 0.12f : 0.0f);
    glUniform1f(U(compositeProg_, "uAspect"), static_cast<float>(width_) / static_cast<float>(height_));
    glUniform1f(U(compositeProg_, "uNear"), in.cam->nearZ);
    glUniform1f(U(compositeProg_, "uFar"), in.cam->farZ);
    glUniform1f(U(compositeProg_, "uTime"), in.realTime);
    glUniform1i(U(compositeProg_, "uHoleCount"), holeCount);
    glUniform1i(U(compositeProg_, "uShowSky"), ov.starfield ? 1 : 0);
    glUniformMatrix4fv(U(compositeProg_, "uInvVPRot"), 1, GL_FALSE,
                       glm::value_ptr(glm::inverse(proj * glm::mat4(glm::mat3(view)))));
    if (holeCount > 0) {
        glUniform4fv(U(compositeProg_, "uHole"), holeCount, glm::value_ptr(holes[0]));
        glUniform1fv(U(compositeProg_, "uHoleDepth"), holeCount, holeDepth);
        glUniform1fv(U(compositeProg_, "uHoleRamp"), holeCount, holeRamp);
    }
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glActiveTexture(GL_TEXTURE0);
    glBindVertexArray(0);
    glEnable(GL_DEPTH_TEST);
}

} // namespace nbody
