#pragma once

#include <vector>
#include <glm/glm.hpp>
#include "cube_store.hpp"

namespace nbody {

class SpatialGrid {
    float cellSize_;
    struct Cell {
        std::vector<int> indices;
    };
    // Use a simple 3D grid. For a professional implementation, a hash map would be better.
    // We'll use a fixed bounds for this simulation.
    static constexpr int GRID_SIZE = 64;
    static constexpr float WORLD_SIZE = 64.0f;
    Cell cells_[GRID_SIZE][GRID_SIZE][GRID_SIZE];

public:
    SpatialGrid(float cellSize) : cellSize_(cellSize) {}

    void update(const CubeStore& b) {
        for(int x=0; x<GRID_SIZE; ++x)
            for(int y=0; y<GRID_SIZE; ++y)
                for(int z=0; z<GRID_SIZE; ++z)
                    cells_[x][y][z].indices.clear();

        for(int i=0; i<static_cast<int>(b.size()); ++i) {
            if(!b.alive[i]) continue;
            int gx = (int)((b.px[i] + WORLD_SIZE/2) / cellSize_);
            int gy = (int)((b.py[i] + WORLD_SIZE/2) / cellSize_);
            int gz = (int)((b.pz[i] + WORLD_SIZE/2) / cellSize_);
            if(gx >= 0 && gx < GRID_SIZE && gy >= 0 && gy < GRID_SIZE && gz >= 0 && gz < GRID_SIZE) {
                cells_[gx][gy][gz].indices.push_back(i);
            }
        }
    }

    void queryNearby(int i, const CubeStore& b, std::vector<int>& nearby) {
        nearby.clear();
        int gx = (int)((b.px[i] + WORLD_SIZE/2) / cellSize_);
        int gy = (int)((b.py[i] + WORLD_SIZE/2) / cellSize_);
        int gz = (int)((b.pz[i] + WORLD_SIZE/2) / cellSize_);

        for(int x=gx-1; x<=gx+1; ++x) {
            for(int y=gy-1; y<=gy+1; ++y) {
                for(int z=gz-1; z<=gz+1; ++z) {
                    if(x >= 0 && x < GRID_SIZE && y >= 0 && y < GRID_SIZE && z >= 0 && z < GRID_SIZE) {
                        for(int idx : cells_[x][y][z].indices) {
                            if(idx != i) nearby.push_back(idx);
                        }
                    }
                }
            }
        }
    }
};

} // namespace nbody
