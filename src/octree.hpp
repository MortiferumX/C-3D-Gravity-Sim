#pragma once

#include <glm/glm.hpp>

#include <vector>

namespace nbody {

// Barnes–Hut octree with bucketed leaves. O(N log N) build, O(log N) per force query.
class Octree {
public:
    void build(const float* px, const float* py, const float* pz, const float* m, int n);

    // Gravitational acceleration at point p (Plummer softening eps2), multiplied by G.
    [[nodiscard]] glm::vec3 accel(glm::vec3 p, float G, float eps2, float theta) const;
    // Accelerations for every body using a leaf-grouped walk: one interaction list per bucket,
    // shared by all bodies inside it (much better cache use than per-body walks).
    void accelAll(float G, float eps2, float theta, float* ax, float* ay, float* az) const;
    // Gravitational potential at p (negative), multiplied by G.
    [[nodiscard]] float potential(glm::vec3 p, float G, float eps2, float theta) const;

    [[nodiscard]] int nodeCount() const { return static_cast<int>(nodes_.size()); }
    [[nodiscard]] int depth() const { return maxDepthSeen_; }

private:
    static constexpr int kLeafCapacity = 16;
    static constexpr int kMaxDepth = 24;

    struct Node {
        glm::vec3 center;
        float half;
        glm::vec3 com;
        float mass;
        float delta;   // |com - center|, makes the opening test safe for bodies inside the cell
        int child;     // index of first of 8 children, -1 for leaf
        int head;      // leaf: first body of linked list, -1 if empty
        int count;     // leaf: number of bodies
    };

    void insert(int body, int depthLimit);
    void subdivide(int node);
    [[nodiscard]] static int octant(const Node& n, glm::vec3 p) {
        return (p.x > n.center.x ? 1 : 0) | (p.y > n.center.y ? 2 : 0) | (p.z > n.center.z ? 4 : 0);
    }

    std::vector<Node> nodes_;
    std::vector<int> next_;   // per-body linked list inside leaves
    std::vector<int> depthOf_; // per-node depth
    std::vector<int> leaves_;  // indices of non-empty leaves
    const float *px_ = nullptr, *py_ = nullptr, *pz_ = nullptr, *m_ = nullptr;
    int maxDepthSeen_ = 0;
};

} // namespace nbody
