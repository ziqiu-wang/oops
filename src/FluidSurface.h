#pragma once

#include "CudaBuffer.h"
#include "GpuData.h"

namespace oops {

class FluidSurface {
public:
    int build(const Particle* particles, int count, float spacing, const Water& water);
    const Vec3* vertices() const { return vertices_.data(); }
    const Vec3* normals() const { return normals_.data(); }
    int triangles() const { return triangles_; }

private:
    DeviceBuffer<int> bounds_{6};
    DeviceBuffer<float> sums_, field_, scratch_;
    DeviceBuffer<Vec3> vertices_, normals_;
    DeviceBuffer<unsigned> counter_{1};
    int triangles_ = 0;
};

}