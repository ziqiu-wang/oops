#pragma once

#include "CudaBuffer.h"
#include "Types.h"

namespace oops {

// Hashed uniform grid. Builds and queries use the CUDA default stream.
class GridSearch {
public:
    void build(const Particle* particles, int count, float cellWidth);
    unsigned findPairs(const Particle* particles, int count, float fluidRadius, bool strict = false);
    const DeviceBuffer<Contact>& pairs() const { return pairs_; }

private:
    float inverseWidth_ = 0.f;
    unsigned bucketMask_ = 0;
    DeviceBuffer<unsigned> counts_, offsets_, ids_;
    DeviceBuffer<int4> cells_; // xyz cell and the particle's slot within its hash bucket
    DeviceBuffer<unsigned char> scanScratch_;
    DeviceBuffer<Contact> pairs_;
    DeviceBuffer<unsigned> pairCount_{1};
};

} // namespace oops
