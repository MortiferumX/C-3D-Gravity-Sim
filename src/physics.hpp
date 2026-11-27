#pragma once

#include "bodies.hpp"
#include "octree.hpp"

#include <random>
#include <string>
#include <vector>

namespace nbody {

struct Diagnostics {
    double kinetic = 0;
    double potential = 0;
    double energy = 0;
    double energyDrift = 0;  // (E - E0) / |E0| since the last topology change
    double virialRatio = 0;  // 2K / |U|  (≈1 for a relaxed bound system)
    glm::dvec3 momentum{0};
    glm::dvec3 angularMomentum{0};
    glm::vec3 com{0};
    double totalMass = 0;
};

struct SimEvent {
    enum class Type { Merge, Swallow, Bounce, Disrupt, Ignition, Collapse };
    Type type;
    glm::vec3 pos;
    glm::vec3 vel;
    glm::vec3 color;
    float energy;   // impact energy (reduced-mass kinetic energy)
    float scale;    // characteristic radius
    std::string a, b;
};

struct StepStats {
    int steps = 0;          // steps taken last frame
    float lastH = 0;        // last step size used
    float stepMs = 0;       // wall time per step (ms)
    float frameMs = 0;      // wall time spent integrating last frame
    bool lagging = false;   // could not keep up with requested time scale
    bool usingTree = false;
    int treeNodes = 0;
};

// Orbital elements of a body relative to its dominant attractor.
struct OrbitInfo {
    bool valid = false;
    int primary = -1;
    float semiMajor = 0, eccentricity = 0, inclinationDeg = 0, period = 0;
    float periapsis = 0, apoapsis = 0, specificEnergy = 0, distance = 0, relSpeed = 0;
    float escapeSpeed = 0, circularSpeed = 0, hillRadius = 0, mu = 0;
    glm::vec3 eccVec{0}, hVec{0};
};

class Simulation {
public:
    BodyStore bodies;
    SimParams params;
    double time = 0;

    // Advance by realDt * timeScale simulated time using fixed/adaptive steps.
    void advance(float realDt, bool recordTrails);
    // Single integration step of size h (also resolves collisions).
    void step(float h);
    // Must be called after externally changing bodies (spawn, delete, preset).
    void invalidate();
    void resetClock();

    Diagnostics computeDiagnostics();
    [[nodiscard]] const StepStats& stats() const { return stats_; }

    // Approximate potential at p (G*sum m/r), used for the warp grid. Uses the heaviest bodies.
    void prepareFieldSampler(int maxBodies);
    [[nodiscard]] float fieldPotential(glm::vec3 p) const;
    [[nodiscard]] std::size_t fieldSize() const { return field_.size(); }

    void predict(int steps, float h, int maxBodies, std::vector<std::vector<glm::vec3>>& out);

    [[nodiscard]] int dominantAttractor(int i) const;
    [[nodiscard]] OrbitInfo orbitOf(int i) const;
    [[nodiscard]] glm::vec3 circularOrbitVelocity(glm::vec3 p, float mass, int* primaryOut = nullptr) const;

    std::vector<SimEvent> events; // consumers drain this

private:
    struct Key {
        float G, soft, c, theta;
        bool gr;
        Solver solver;
        bool operator==(const Key&) const = default;
    };

    void computeAccel(int n, const float* x, const float* y, const float* z, const float* vx,
                      const float* vy, const float* vz, const float* m, float* ax, float* ay, float* az);
    void stepVerlet(float h);
    void stepYoshida(float h);
    void stepRK4(float h);
    void resolveCollisions();
    void tidalDisruption();
    float chooseStep() const;
    [[nodiscard]] bool useTree(int n) const;
    [[nodiscard]] Key currentKey() const {
        return {params.G, params.softening, params.lightSpeed, params.theta, params.grCorrection, params.solver};
    }
    void mergeInto(int keep, int eat);

    Octree tree_;
    bool keyInit_ = false;
    bool accelValid_ = false;   // ax/ay/az exactly match current positions
    bool accelUsable_ = false;  // ax/ay/az are recent enough for step control & overlays
    Key lastKey_{};
    double accumulator_ = 0;
    double energy0_ = 0;
    bool baselineDirty_ = true;
    StepStats stats_{};
    std::mt19937 rng_{1234};

    // Scratch buffers (persist between steps to avoid allocations).
    std::vector<float> x0_, y0_, z0_, vx0_, vy0_, vz0_, xt_, yt_, zt_, vxt_, vyt_, vzt_;
    std::vector<float> k_[12];
    std::vector<int> bhIdx_, heavy_;
    std::vector<std::pair<float, int>> sweep_;
    std::vector<std::pair<int, int>> pairs_;

    // Field sampler (heaviest bodies only).
    std::vector<glm::vec4> field_;
};

} // namespace nbody
