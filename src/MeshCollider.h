#pragma once
#include "Mesh.h"
#include "CudaBuffer.h"

namespace oops {
class MeshCollider {
public:
    void set(const std::vector<TriangleMesh>& worldMeshes, float margin);
    void apply(const Particle* particles, const Vec3* omega, Vec3* forces, Vec3* torques, unsigned* flags,
               int count, const Settings& settings) const;
    bool empty() const { return cellStart_.size() == 0; }

private:
    DeviceBuffer<Vec3> corners_;
    DeviceBuffer<int> cellStart_, cellItems_;
    Vec3 origin_{0.f};
    float cell_ = 1.f;
    int dims_[3] = {0, 0, 0};
};
}
