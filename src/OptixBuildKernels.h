#pragma once

#include "Types.h"
#include <cuda_runtime.h>
#include <optix_types.h>

namespace oops {

struct BvhChild {
    OptixTraversableHandle handle = 0;
    unsigned sbtOffset = 0;
};

struct BvhChildren {
    BvhChild entries[3]; // Particles, meshes, and gravel.
    unsigned count = 0;
};

void writeProxyBounds(OptixAabb* bounds, const Particle* particles, int count,
                      float neighborRadius, cudaStream_t stream);
void writeInstances(OptixInstance* instances, BvhChildren children, cudaStream_t stream);

} // namespace oops
