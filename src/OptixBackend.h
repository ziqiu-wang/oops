#pragma once

#include "CudaBuffer.h"
#include "GpuData.h"
#include <memory>
#include <vector>
#include <cuda_runtime.h>

namespace oops {

class OptixBackend {
public:
    OptixBackend(Particle* particles, int count, unsigned contactCapacity = 0);
    ~OptixBackend();
    OptixBackend(const OptixBackend&) = delete;
    OptixBackend& operator=(const OptixBackend&) = delete;

    void update(bool rebuild);
    void waitForCuda(); // Order default-stream physics before OWL's two streams.
    void setView(View view, const unsigned* contactFlags, RenderBoundaries boundaries);
    void setMaterial(const Material& material);
    void setWaterMaterial(const Material& material);
    void setDenoise(bool denoise);
    unsigned findContacts(const Settings& settings);
    void setNeighborRadius(float radius);
    unsigned findNeighbors(float radius);
    void accumulateForces(Vec3* forces, const Settings& settings);
    std::vector<Contact> contacts() const;
    const Contact* deviceContacts() const { return contacts_.data(); }
    std::vector<uint32_t> render(const Camera& camera, int width, int height, int samples);
    void renderTo(const Camera& camera, uint32_t* devicePixels, int width, int height, int samples);
    
    void resize(Particle* particles, int count);
    void setRenderParticles(Particle* particles, int count);
    void setMeshes(const std::vector<TriangleMesh>& meshes, const std::vector<Vec3>& colors);

    void setFluidSurface(const Vec3* vertices, const Vec3* normals, int triangles);
    void setWater(const Water& water, bool active);

    // stream for gpu timer measuring bvh rebuild and refit 
    cudaStream_t defaultStream() const { return nullptr; }

    // stream for query and render launches 
    cudaStream_t launchStream() const;

private:
    unsigned findPairs();
    void rebuildRenderWorld();
    struct Impl;
    std::unique_ptr<Impl> impl_;
    DeviceBuffer<Contact> contacts_;
    DeviceBuffer<unsigned> counter_{1};
    DeviceBuffer<uint32_t> pixels_;
    DeviceBuffer<float4> noisyPixels_;
    DeviceBuffer<float3> denoised_;
    DeviceBuffer<Vec3> normal_;
    LaunchData launch_;
    int particleCount_;
    unsigned initialCapacity_;
    unsigned contactCount_ = 0;
};

} // namespace oops
