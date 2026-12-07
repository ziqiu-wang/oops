#include "GridSearch.h"
#include <cub/device/device_scan.cuh>
#include <algorithm>

namespace oops {
namespace {

constexpr int blockSize = 128;

__device__ int3 cellOf(Vec3 position, float inverseWidth) {
    return make_int3(__float2int_rd(position.x * inverseWidth),
                     __float2int_rd(position.y * inverseWidth),
                     __float2int_rd(position.z * inverseWidth));
}

__device__ unsigned bucketOf(int x, int y, int z, unsigned mask) {
    return ((unsigned(x) * 73856093u) ^ (unsigned(y) * 19349663u) ^ (unsigned(z) * 83492791u)) & mask;
}

__global__ void countBuckets(const Particle* particles, int count, float inverseWidth,
                             unsigned mask, unsigned* counts, int4* cells) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int3 cell = cellOf(particles[i].position, inverseWidth);
    unsigned slot = atomicAdd(counts + bucketOf(cell.x, cell.y, cell.z, mask), 1u);
    cells[i] = make_int4(cell.x, cell.y, cell.z, int(slot));
}

__global__ void scatterIds(const int4* cells, int count, unsigned mask,
                           const unsigned* offsets, unsigned* ids) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= unsigned(count)) return;
    int4 cell = cells[i];
    unsigned bucket = bucketOf(cell.x, cell.y, cell.z, mask);
    ids[offsets[bucket] + cell.w] = i;
}

__device__ bool touches(float radiusA, float radiusB, float distanceSquared, bool strict) {
    float sum = radiusA + radiusB;
    if (!strict) return distanceSquared <= sum * sum;
    // Radii are in particle-ID order here, as in the upstream proxy tie-break.
    float distance = sqrtf(distanceSquared);
    return sum - distance > 0.f && (2.f * radiusB - distance > 0.f ||
           (2.f * radiusA - distance > 0.f && 2.f * radiusB - distance < 0.f));
}

template<bool fluid>
__global__ void queryGrid(const Particle* particles, int count, float inverseWidth, unsigned mask,
                          const int4* cells, const unsigned* offsets, const unsigned* ids,
                          float fluidRadius, bool strict, Contact* pairs, unsigned capacity,
                          unsigned* pairCount) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= unsigned(count)) return;
    Vec3 position = particles[i].position;
    float radius = particles[i].radius;
    float reach = fluid ? fluidRadius : 2.f * radius;
    // Round the query box outward so a rounded contact on a cell boundary is included.
    float paddedReach = nextafterf(reach, CUDART_INF_F);
    Vec3 lowerBound(__fsub_rd(position.x, paddedReach), __fsub_rd(position.y, paddedReach),
                    __fsub_rd(position.z, paddedReach));
    Vec3 upperBound(__fadd_ru(position.x, paddedReach), __fadd_ru(position.y, paddedReach),
                    __fadd_ru(position.z, paddedReach));
    int3 lower = cellOf(lowerBound, inverseWidth);
    int3 upper = cellOf(upperBound, inverseWidth);
    for (int z = lower.z; z <= upper.z; ++z) {
        for (int y = lower.y; y <= upper.y; ++y) {
            for (int x = lower.x; x <= upper.x; ++x) {
                unsigned bucket = bucketOf(x, y, z, mask);
                for (unsigned k = offsets[bucket]; k < offsets[bucket + 1]; ++k) {
                    unsigned j = ids[k];
                    if (i == j) continue;
                    int4 cell = cells[j];
                    if (cell.x != x || cell.y != y || cell.z != z) continue;
                    float otherRadius = particles[j].radius;
                    // Let the larger grain own the pair, including when its smaller neighbor
                    // could not find it by searching out to twice its own radius.
                    if (!fluid && (otherRadius > radius || (otherRadius == radius && j < i))) continue;
                    Vec3 delta = particles[j].position - position;
                    float distanceSquared = dot(delta, delta);
                    unsigned a = fluid || i < j ? i : j;
                    unsigned b = fluid || i < j ? j : i;
                    bool hit = fluid ? distanceSquared <= fluidRadius * fluidRadius
                        : touches(a == i ? radius : otherRadius, a == i ? otherRadius : radius,
                                  distanceSquared, strict);
                    if (!hit) continue;
                    unsigned slot = atomicAdd(pairCount, 1u);
                    if (slot < capacity) pairs[slot] = {a, b};
                }
            }
        }
    }
}

} // namespace

void GridSearch::build(const Particle* particles, int count, float cellWidth) {
    if (cells_.size() != size_t(count)) {
        unsigned buckets = 1;
        while (buckets < unsigned(count)) buckets *= 2;
        bucketMask_ = buckets - 1;
        counts_.resize(size_t(buckets) + 1);
        offsets_.resize(counts_.size());
        cells_.resize(count);
        ids_.resize(count);
        size_t scratchBytes = 0;
        cudaCheck(cub::DeviceScan::ExclusiveSum(nullptr, scratchBytes, counts_.data(),
                                                offsets_.data(), counts_.size()));
        scanScratch_.resize(scratchBytes);
    }
    inverseWidth_ = 1.f / cellWidth;
    int blocks = (count + blockSize - 1) / blockSize;
    counts_.clear();
    countBuckets<<<blocks, blockSize>>>(particles, count, inverseWidth_, bucketMask_, counts_.data(), cells_.data());
    size_t scratchBytes = scanScratch_.size();
    cudaCheck(cub::DeviceScan::ExclusiveSum(scanScratch_.data(), scratchBytes, counts_.data(),
                                            offsets_.data(), counts_.size()));
    scatterIds<<<blocks, blockSize>>>(cells_.data(), count, bucketMask_, offsets_.data(), ids_.data());
}

unsigned GridSearch::findPairs(const Particle* particles, int count, float fluidRadius, bool strict) {
    if (!pairs_.size()) pairs_.resize(16 * size_t(count));
    int blocks = (count + blockSize - 1) / blockSize;
    for (;;) {
        pairCount_.clear();
        auto query = fluidRadius > 0.f ? queryGrid<true> : queryGrid<false>;
        query<<<blocks, blockSize>>>(particles, count, inverseWidth_, bucketMask_, cells_.data(),
                                    offsets_.data(), ids_.data(), fluidRadius, strict, pairs_.data(),
                                    unsigned(pairs_.size()), pairCount_.data());
        unsigned found = pairCount_.download()[0];
        if (found <= pairs_.size()) return found;
        pairs_.resize(std::max<size_t>(found, pairs_.size() * 2));
    }
}

} // namespace oops
