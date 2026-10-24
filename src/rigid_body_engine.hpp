#pragma once

#include "cube_store.hpp"
#include "spatial_grid.hpp"
#include "types.hpp"
#include <memory>

namespace nbody {

class RigidBodyEngine {
    std::unique_ptr<SpatialGrid> grid_;

public:
    RigidBodyEngine();
    void step(CubeStore& b, const RigidBodyParams& p, float dt);

private:
    void applyForces(CubeStore& b, const RigidBodyParams& p);
    void integrate(CubeStore& b, const RigidBodyParams& p, float dt);
    void updateSleepStates(CubeStore& b);
};

} // namespace nbody
