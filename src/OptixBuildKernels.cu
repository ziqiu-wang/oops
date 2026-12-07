#include "OptixBuildKernels.h"
#include "CudaBuffer.h"
#include <math_constants.h>

namespace oops {
namespace {

constexpr int blockSize = 128;

__global__ void proxyBounds(OptixAabb* bounds, const Particle* particles, int count, float neighborRadius) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const Particle& particle = particles[i];
    float radius = fmaxf(2.f * particle.radius, neighborRadius);
    Vec3 lower = particle.position - radius;
    Vec3 upper = particle.position + radius;
    bounds[i] = {
        nextafterf(lower.x, -CUDART_INF_F), nextafterf(lower.y, -CUDART_INF_F), nextafterf(lower.z, -CUDART_INF_F),
        nextafterf(upper.x, CUDART_INF_F), nextafterf(upper.y, CUDART_INF_F), nextafterf(upper.z, CUDART_INF_F)
    };
}

__global__ void instancesForChildren(OptixInstance* instances, BvhChildren children) {
    unsigned i = threadIdx.x;
    OptixInstance instance{};
    instance.transform[0] = instance.transform[5] = instance.transform[10] = 1.f;
    instance.instanceId = i;
    instance.sbtOffset = children.entries[i].sbtOffset;
    instance.visibilityMask = 255;
    instance.traversableHandle = children.entries[i].handle;
    instances[i] = instance;
}

} // namespace

void writeProxyBounds(OptixAabb* bounds, const Particle* particles, int count,
                      float neighborRadius, cudaStream_t stream) {
    proxyBounds<<<(count + blockSize - 1) / blockSize, blockSize, 0, stream>>>(bounds, particles, count, neighborRadius);
    cudaCheck(cudaGetLastError());
}

void writeInstances(OptixInstance* instances, BvhChildren children, cudaStream_t stream) {
    instancesForChildren<<<1, children.count, 0, stream>>>(instances, children);
    cudaCheck(cudaGetLastError());
}

} // namespace oops
