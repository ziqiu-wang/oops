#include "MeshCollider.h"
#include "ContactModel.h"
#include <algorithm>
#include <cmath>

namespace oops {
namespace {
__global__ void meshKernel(const Particle* particles, const Vec3* omega, Vec3* forces, Vec3* torques,
    unsigned* flags, int count, const Vec3* corners, const int* cellStart, const int* cellItems, Vec3 origin,
    float cell, int nx, int ny, int nz, Settings settings, ContactParameters parameters, float friction) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const Particle p = particles[i];
    int x = int(floorf((p.position.x - origin.x) / cell));
    int y = int(floorf((p.position.y - origin.y) / cell));
    int z = int(floorf((p.position.z - origin.z) / cell));
    if (x < 0 || y < 0 || z < 0 || x >= nx || y >= ny || z >= nz) return;
    int c = (z * ny + y) * nx + x;

    Vec3 normals[8];
    float overlaps[8];
    int found = 0;
    for (int k = cellStart[c]; k < cellStart[c + 1]; ++k) {
        int t = cellItems[k];
        Vec3 a = corners[3 * t], b = corners[3 * t + 1], e = corners[3 * t + 2];
        Vec3 d = p.position - closestPoint(p.position, a, b, e);
        float distance = sqrtf(dot(d, d));
        float overlap = p.radius - distance;
        if (overlap <= 0.f) continue;
        Vec3 n = distance > 1e-9f ? d / distance : normalize(cross(b - a, e - a));
        bool merged = false;
        for (int j = 0; j < found && !merged; ++j)
            if (dot(n, normals[j]) > 0.95f) {
                if (overlap > overlaps[j]) normals[j] = n, overlaps[j] = overlap;
                merged = true;
            }
        if (!merged && found < 8) normals[found] = n, overlaps[found++] = overlap;
    }

    Vec3 w = omega ? omega[i] : Vec3(0.f);
    for (int j = 0; j < found; ++j) {
        if (settings.physics == Physics::Mochi) {
            float damping = parameters.dampingRatio * sqrtf(parameters.stiffness * p.mass);
            float push = parameters.stiffness * overlaps[j] - damping * dot(p.velocity, normals[j]);
            forces[i] += fmaxf(push, 0.f) * normals[j];
            continue;
        }
        auto r = evaluateContact(normals[j], overlaps[j], p.mass, p.velocity, p.radius * w, p.radius, 0.f,
                                 ContactState{}, settings, parameters, settings.dt, friction);
        forces[i] += r.force;
        torques[i] += r.torqueA;
        if (r.state.normalForce > 0.f) flags[i] = max(flags[i], 1u + r.state.sliding);
    }
}
}

void MeshCollider::set(const std::vector<TriangleMesh>& meshes, float margin) {
    std::vector<Vec3> corners;
    for (const auto& m : meshes)
        for (const auto& t : m.triangles)
            corners.insert(corners.end(), {m.vertices[t.a], m.vertices[t.b], m.vertices[t.c]});
    if (corners.empty()) {
        corners_.resize(0);
        cellStart_.resize(0);
        cellItems_.resize(0);
        return;
    }
    Vec3 lo(1e30f), hi(-1e30f);
    for (const Vec3& v : corners)
        for (int a = 0; a < 3; ++a) lo[a] = std::min(lo[a], v[a] - margin), hi[a] = std::max(hi[a], v[a] + margin);
    float largest = std::max(hi.x - lo.x, std::max(hi.y - lo.y, hi.z - lo.z));
    cell_ = std::max(2.f * margin, largest / 128.f);
    for (int a = 0; a < 3; ++a) dims_[a] = std::max(1, int(std::ceil((hi[a] - lo[a]) / cell_)));
    origin_ = lo;

    int triangles = int(corners.size() / 3);
    auto forEachCell = [&](int t, auto&& visit) {
        int from[3], to[3];
        for (int a = 0; a < 3; ++a) {
            float mn = std::min({corners[3 * t][a], corners[3 * t + 1][a], corners[3 * t + 2][a]}) - margin;
            float mx = std::max({corners[3 * t][a], corners[3 * t + 1][a], corners[3 * t + 2][a]}) + margin;
            from[a] = std::clamp(int((mn - lo[a]) / cell_), 0, dims_[a] - 1);
            to[a] = std::clamp(int((mx - lo[a]) / cell_), 0, dims_[a] - 1);
        }
        for (int z = from[2]; z <= to[2]; ++z)
            for (int y = from[1]; y <= to[1]; ++y)
                for (int x = from[0]; x <= to[0]; ++x) visit((z * dims_[1] + y) * dims_[0] + x);
    };
    std::vector<int> start(size_t(dims_[0]) * dims_[1] * dims_[2] + 1, 0);
    for (int t = 0; t < triangles; ++t) forEachCell(t, [&](int c) { ++start[c + 1]; });
    for (size_t c = 1; c < start.size(); ++c) start[c] += start[c - 1];
    std::vector<int> items(start.back()), fill(start.begin(), start.end() - 1);
    for (int t = 0; t < triangles; ++t) forEachCell(t, [&](int c) { items[fill[c]++] = t; });

    corners_.upload(corners);
    cellStart_.upload(start);
    cellItems_.upload(items);
}

void MeshCollider::apply(const Particle* particles, const Vec3* omega, Vec3* forces, Vec3* torques,
    unsigned* flags, int count, const Settings& settings) const {
    if (empty() || count == 0) return;
    Settings s = settings;
    if (s.physics == Physics::History) s.physics = Physics::NoHistory;
    float friction = s.wallFriction < 0.f ? s.friction : s.wallFriction;
    meshKernel<<<(count + 255) / 256, 256>>>(particles, omega, forces, torques, flags, count, corners_.data(),
        cellStart_.data(), cellItems_.data(), origin_, cell_, dims_[0], dims_[1], dims_[2], s, contactParameters(s),
        friction);
    cudaCheck(cudaGetLastError());
}
}
