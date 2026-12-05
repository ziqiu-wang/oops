#pragma once

#include "CudaBuffer.h"
#include "FluidModel.h"

namespace oops {

class FluidGrains {
public:
    void begin(Particle* grains, int grainCount, int fluidCount, bool locked);
    void project(Particle* fluid, Vec3* velocityOrigins, FluidWalls walls, bool swept);
    void exchangeMomentum(Particle* fluid, FluidWalls walls);

private:
    Particle* grains_ = nullptr;
    int grainCount_ = 0, fluidCount_ = 0;
    bool locked_ = false;
    DeviceBuffer<Vec3> grainStart_, normals_, grainImpulses_;
    DeviceBuffer<unsigned> fluidDegree_, grainDegree_;
};

} // namespace oops
