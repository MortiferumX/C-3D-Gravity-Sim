#pragma once

#include "bodies.hpp"

#include <vector>

namespace nbody {

struct Diagnostics {
    float kinetic = 0;
    float potential = 0;
    glm::vec3 momentum{0};
    glm::vec3 com{0};
};

void computeAccelerations(BodyStore& b, const SimParams& p);
void integrateVerlet(BodyStore& b, const SimParams& p, float dt);
void integrateRK4(BodyStore& b, const SimParams& p, float dt);
void resolveCollisions(BodyStore& b, const SimParams& p);
void stepSimulation(BodyStore& b, const SimParams& p, float dt, bool recordTrails);
Diagnostics computeDiagnostics(const BodyStore& b, const SimParams& p);

// Forward Euler copies used for predicted orbital ribbons.
void predictOrbits(const BodyStore& b, const SimParams& p, int steps, float dt,
                   std::vector<std::vector<glm::vec3>>& out);

} // namespace nbody
