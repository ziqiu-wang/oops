#pragma once

#include "FluidModel.h"
#include "CudaBuffer.h"

namespace oops {

class OptixBackend;
class FluidGrains;
class GridSearch;
FluidKernel makeFluidKernel(const Particle& particle, const Settings& settings);

struct FluidSample { float densityRatio; unsigned neighbors; };
struct FluidCorrection { Vec3 pressure, separation; };

class FluidSolver {
public:
    FluidSolver(const std::vector<Particle>& initial, const Settings& settings, OptixBackend& backend);
    void step(Particle* particles, const Settings& settings, OptixBackend& backend,
              bool rebuild, bool profile, Timings& timings, FluidGrains* grains, GridSearch* grid);
    void diagnostics(Diagnostics& result) const;
    bool validateNeighbors(Particle* particles, OptixBackend& backend, GridSearch* grid);
    void invalidateNeighbors() { neighborsValid_ = false; }

private:
    void refreshNeighbors(Particle* particles, OptixBackend& backend, bool rebuild,
                          bool profile, Timings& timings, GridSearch* grid);
    bool needsNeighbors(Particle* particles);

    int count_;
    FluidKernel kernel_;
    FluidWalls walls_{};
    float particleVolume_, margin_;
    unsigned builds_ = 0;
    bool neighborsValid_ = false;
    size_t pairCount_ = 0;
    DeviceBuffer<float> wallVolumes_, lambda_;
    DeviceBuffer<Vec3> velocityOrigins_, referencePositions_, velocities_;
    DeviceBuffer<FluidCorrection> corrections_;
    DeviceBuffer<FluidSample> samples_;
    DeviceBuffer<uint64_t> keys_;
    DeviceBuffer<unsigned> offsets_, moved_{1};
};

} // namespace oops
