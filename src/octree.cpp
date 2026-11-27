#include "octree.hpp"

#include <algorithm>
#include <cmath>

namespace nbody {

void Octree::build(const float* px, const float* py, const float* pz, const float* m, int n) {
    px_ = px; py_ = py; pz_ = pz; m_ = m;
    nodes_.clear();
    depthOf_.clear();
    next_.assign(static_cast<std::size_t>(n), -1);
    maxDepthSeen_ = 0;
    if (n <= 0) return;

    glm::vec3 lo(px[0], py[0], pz[0]), hi = lo;
    for (int i = 1; i < n; ++i) {
        lo = glm::min(lo, glm::vec3(px[i], py[i], pz[i]));
        hi = glm::max(hi, glm::vec3(px[i], py[i], pz[i]));
    }
    const glm::vec3 c = 0.5f * (lo + hi);
    const float half = 0.5f * std::max({hi.x - lo.x, hi.y - lo.y, hi.z - lo.z}) * 1.0001f + 1e-3f;

    nodes_.reserve(static_cast<std::size_t>(n) / 2 + 16);
    nodes_.push_back({c, half, glm::vec3(0), 0.0f, 0.0f, -1, -1, 0});
    depthOf_.push_back(0);

    for (int i = 0; i < n; ++i) insert(i, kMaxDepth);

    // Children always have larger indices than parents → reverse sweep is post-order.
    for (int k = static_cast<int>(nodes_.size()) - 1; k >= 0; --k) {
        Node& nd = nodes_[static_cast<std::size_t>(k)];
        glm::vec3 wsum(0);
        float msum = 0;
        if (nd.child < 0) {
            for (int b = nd.head; b >= 0; b = next_[static_cast<std::size_t>(b)]) {
                wsum += m_[b] * glm::vec3(px_[b], py_[b], pz_[b]);
                msum += m_[b];
            }
        } else {
            for (int q = 0; q < 8; ++q) {
                const Node& ch = nodes_[static_cast<std::size_t>(nd.child + q)];
                wsum += ch.mass * ch.com;
                msum += ch.mass;
            }
        }
        nd.mass = msum;
        nd.com = msum > 0 ? wsum / msum : nd.center;
        nd.delta = glm::length(nd.com - nd.center);
    }
    leaves_.clear();
    for (int k = 0; k < static_cast<int>(nodes_.size()); ++k)
        if (nodes_[static_cast<std::size_t>(k)].child < 0 && nodes_[static_cast<std::size_t>(k)].count > 0)
            leaves_.push_back(k);
}

void Octree::accelAll(float G, float eps2, float theta, float* ax, float* ay, float* az) const {
    if (nodes_.empty()) return;
    const float invTheta = 1.0f / std::max(theta, 0.05f);
    const int nLeaves = static_cast<int>(leaves_.size());
#ifdef NBODY_HAS_OPENMP
#pragma omp parallel
#endif
    {
        // Interaction list in SoA form: far cells (monopoles) and near bodies share one list.
        std::vector<float> lx, ly, lz, lm;
        lx.reserve(2048); ly.reserve(2048); lz.reserve(2048); lm.reserve(2048);
        int stack[8 * kMaxDepth + 16];
        int members[kLeafCapacity * 64];
#ifdef NBODY_HAS_OPENMP
#pragma omp for schedule(dynamic, 8)
#endif
        for (int li = 0; li < nLeaves; ++li) {
            const Node& leaf = nodes_[static_cast<std::size_t>(leaves_[static_cast<std::size_t>(li)])];
            // Tight bounding sphere of the bucket's bodies.
            int cnt = 0;
            glm::vec3 lo(1e30f), hi(-1e30f);
            for (int b = leaf.head; b >= 0 && cnt < kLeafCapacity * 64; b = next_[static_cast<std::size_t>(b)]) {
                members[cnt++] = b;
                const glm::vec3 p(px_[b], py_[b], pz_[b]);
                lo = glm::min(lo, p);
                hi = glm::max(hi, p);
            }
            const glm::vec3 gc = 0.5f * (lo + hi);
            const float gr = 0.5f * glm::length(hi - lo);

            lx.clear(); ly.clear(); lz.clear(); lm.clear();
            int sp = 0;
            stack[sp++] = 0;
            while (sp > 0) {
                const Node& nd = nodes_[static_cast<std::size_t>(stack[--sp])];
                if (nd.mass <= 0) continue;
                const float open = 2.0f * nd.half * invTheta + nd.delta + gr;
                const glm::vec3 d = nd.com - gc;
                if (nd.child >= 0 && glm::dot(d, d) > open * open) {
                    lx.push_back(nd.com.x); ly.push_back(nd.com.y); lz.push_back(nd.com.z); lm.push_back(nd.mass);
                } else if (nd.child < 0) {
                    for (int b = nd.head; b >= 0; b = next_[static_cast<std::size_t>(b)]) {
                        lx.push_back(px_[b]); ly.push_back(py_[b]); lz.push_back(pz_[b]); lm.push_back(m_[b]);
                    }
                } else {
                    for (int q = 0; q < 8; ++q) stack[sp++] = nd.child + q;
                }
            }
            const int L = static_cast<int>(lx.size());
            const float* X = lx.data(); const float* Y = ly.data(); const float* Z = lz.data(); const float* M = lm.data();
            for (int k = 0; k < cnt; ++k) {
                const int i = members[k];
                const float ix = px_[i], iy = py_[i], iz = pz_[i];
                float sx = 0, sy = 0, sz = 0;
#ifdef NBODY_HAS_OPENMP
#pragma omp simd reduction(+ : sx, sy, sz)
#endif
                for (int j = 0; j < L; ++j) {
                    const float dx = X[j] - ix, dy = Y[j] - iy, dz = Z[j] - iz;
                    const float d2 = dx * dx + dy * dy + dz * dz + eps2;
                    const float inv = 1.0f / std::sqrt(d2);
                    const float s = M[j] * inv * inv * inv; // self term vanishes: dx = dy = dz = 0
                    sx += dx * s; sy += dy * s; sz += dz * s;
                }
                ax[i] = G * sx; ay[i] = G * sy; az[i] = G * sz;
            }
        }
    }
}

void Octree::insert(int body, int depthLimit) {
    const glm::vec3 p(px_[body], py_[body], pz_[body]);
    int node = 0;
    for (;;) {
        const Node& nd = nodes_[static_cast<std::size_t>(node)];
        if (nd.child >= 0) {
            node = nd.child + octant(nd, p);
            continue;
        }
        Node& leaf = nodes_[static_cast<std::size_t>(node)];
        next_[static_cast<std::size_t>(body)] = leaf.head;
        leaf.head = body;
        ++leaf.count;
        if (leaf.count > kLeafCapacity && depthOf_[static_cast<std::size_t>(node)] < depthLimit)
            subdivide(node);
        return;
    }
}

void Octree::subdivide(int node) {
    const int first = static_cast<int>(nodes_.size());
    const int d = depthOf_[static_cast<std::size_t>(node)] + 1;
    maxDepthSeen_ = std::max(maxDepthSeen_, d);
    {
        const Node parent = nodes_[static_cast<std::size_t>(node)];
        const float h = parent.half * 0.5f;
        for (int q = 0; q < 8; ++q) {
            const glm::vec3 off((q & 1) ? h : -h, (q & 2) ? h : -h, (q & 4) ? h : -h);
            nodes_.push_back({parent.center + off, h, glm::vec3(0), 0.0f, 0.0f, -1, -1, 0});
            depthOf_.push_back(d);
        }
    }
    Node& parent = nodes_[static_cast<std::size_t>(node)];
    int b = parent.head;
    parent.head = -1;
    parent.count = 0;
    parent.child = first;
    const Node pcopy = parent;
    while (b >= 0) {
        const int nx = next_[static_cast<std::size_t>(b)];
        const int ci = first + octant(pcopy, glm::vec3(px_[b], py_[b], pz_[b]));
        Node& ch = nodes_[static_cast<std::size_t>(ci)];
        next_[static_cast<std::size_t>(b)] = ch.head;
        ch.head = b;
        ++ch.count;
        b = nx;
    }
    for (int q = 0; q < 8; ++q) {
        const int ci = first + q;
        if (nodes_[static_cast<std::size_t>(ci)].count > kLeafCapacity && d < kMaxDepth) subdivide(ci);
    }
}

glm::vec3 Octree::accel(glm::vec3 p, float G, float eps2, float theta) const {
    if (nodes_.empty()) return glm::vec3(0);
    const float invTheta = 1.0f / std::max(theta, 0.05f);
    int stack[8 * kMaxDepth + 16];
    int sp = 0;
    stack[sp++] = 0;
    float sx = 0, sy = 0, sz = 0;
    while (sp > 0) {
        const Node& nd = nodes_[static_cast<std::size_t>(stack[--sp])];
        if (nd.mass <= 0) continue;
        if (nd.child < 0) {
            for (int b = nd.head; b >= 0; b = next_[static_cast<std::size_t>(b)]) {
                const float dx = px_[b] - p.x, dy = py_[b] - p.y, dz = pz_[b] - p.z;
                const float d2 = dx * dx + dy * dy + dz * dz + eps2;
                const float inv = 1.0f / std::sqrt(d2);
                const float s = m_[b] * inv * inv * inv;
                sx += dx * s; sy += dy * s; sz += dz * s;
            }
            continue;
        }
        const float dx = nd.com.x - p.x, dy = nd.com.y - p.y, dz = nd.com.z - p.z;
        const float r2 = dx * dx + dy * dy + dz * dz;
        const float open = 2.0f * nd.half * invTheta + nd.delta;
        if (r2 > open * open) {
            const float d2 = r2 + eps2;
            const float inv = 1.0f / std::sqrt(d2);
            const float s = nd.mass * inv * inv * inv;
            sx += dx * s; sy += dy * s; sz += dz * s;
        } else {
            for (int q = 0; q < 8; ++q) stack[sp++] = nd.child + q;
        }
    }
    return G * glm::vec3(sx, sy, sz);
}

float Octree::potential(glm::vec3 p, float G, float eps2, float theta) const {
    if (nodes_.empty()) return 0;
    const float invTheta = 1.0f / std::max(theta, 0.05f);
    int stack[8 * kMaxDepth + 16];
    int sp = 0;
    stack[sp++] = 0;
    float phi = 0;
    while (sp > 0) {
        const Node& nd = nodes_[static_cast<std::size_t>(stack[--sp])];
        if (nd.mass <= 0) continue;
        if (nd.child < 0) {
            for (int b = nd.head; b >= 0; b = next_[static_cast<std::size_t>(b)]) {
                const float dx = px_[b] - p.x, dy = py_[b] - p.y, dz = pz_[b] - p.z;
                const float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 == 0.0f) continue; // exclude self
                phi -= m_[b] / std::sqrt(d2 + eps2);
            }
            continue;
        }
        const glm::vec3 d = nd.com - p;
        const float r2 = glm::dot(d, d);
        const float open = 2.0f * nd.half * invTheta + nd.delta;
        if (r2 > open * open)
            phi -= nd.mass / std::sqrt(r2 + eps2);
        else
            for (int q = 0; q < 8; ++q) stack[sp++] = nd.child + q;
    }
    return G * phi;
}

} // namespace nbody
