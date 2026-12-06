#include "FluidSolver.h"
#include "FluidGrains.h"
#include "OptixBackend.h"
#include "GridSearch.h"
#include <algorithm>
#include <chrono>
#include <thrust/binary_search.h>
#include <thrust/device_ptr.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/sort.h>
#include <thrust/unique.h>

namespace oops {
namespace {
constexpr int blockSize = 128;
using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point start, bool profile = false) {
    if (profile) cudaCheck(cudaDeviceSynchronize());
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

__global__ void predict(Particle* particles, Vec3* old, int count, Vec3 gravity, float dt, FluidWalls walls) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    auto& p = particles[i];
    old[i] = p.position;
    p.position = walls.project(p.position + dt * (p.velocity + dt * gravity));
}

__global__ void checkMovement(const Particle* particles, const Vec3* reference, int count,
                              float limitSquared, unsigned* moved) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    Vec3 delta = particles[i].position - reference[i];
    if (dot(delta, delta) >= limitSquared) atomicExch(moved, 1u);
}

__global__ void saveReference(const Particle* particles, Vec3* reference, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) reference[i] = particles[i].position;
}

__global__ void makeFluidKeys(const Contact* pairs, uint64_t* keys, unsigned count) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) keys[i] = (uint64_t(pairs[i].a) << 32) | pairs[i].b;
}

struct CompareRow {
    __both__ bool operator()(uint64_t key, unsigned row) const { return (key >> 32) < row; }
};

struct Neighbors {
    const unsigned* offsets;
    const uint64_t* keys;
};

__device__ Vec3 separationNormal(Vec3 delta, float distance, unsigned i, unsigned j) {
    if (distance > 0.f) return delta / distance;
    // Coincident centers have no geometric normal. Both threads choose the
    // same axis and opposite directions using the stable particle IDs.
    Vec3 normal(0.f);
    normal[(i ^ j) % 3] = i < j ? -1.f : 1.f;
    return normal;
}

__global__ void densityMultipliers(const Particle* particles, int count, Neighbors neighbors,
                                   FluidKernel kernel, FluidWalls walls, float volume, float* lambda) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    Vec3 position = particles[i].position;
    float density = volume * kernel.weight(Vec3(0.f));
    Vec3 selfGradient(0.f);
    float neighborGradientsSquared = 0.f;
    for (unsigned k = neighbors.offsets[i]; k < neighbors.offsets[i + 1]; ++k) {
        unsigned j = unsigned(neighbors.keys[k]);
        Vec3 delta = position - particles[j].position;
        density += volume * kernel.weight(delta);
        Vec3 gradient = volume * kernel.gradient(delta);
        selfGradient += gradient;
        neighborGradientsSquared += dot(gradient, gradient);
    }
    walls.nearby(position, kernel.radius, [&](int face, int u, int v, Vec3 delta) {
        float sampleVolume = walls.volume(face, u, v);
        density += sampleVolume * kernel.weight(delta);
        selfGradient += sampleVolume * kernel.gradient(delta);
    });
    // Density is expressed as a ratio to rest density. Only resist compression.
    // Fixed samples affect the fluid gradient but have no degrees of freedom.
    float compression = fmaxf(0.f, density - 1.0001f);
    float regularization = 0.01f / kernel.radiusSquared;
    lambda[i] = -compression / (neighborGradientsSquared + dot(selfGradient, selfGradient) + regularization);
}

__global__ void positionCorrections(const Particle* particles, int count, Neighbors neighbors,
                                    FluidKernel kernel, FluidWalls walls, float volume,
                                    const float* lambda, FluidCorrection* corrections) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    Vec3 position = particles[i].position;
    Vec3 pressure(0.f), separation(0.f);
    float minimumDistance = kernel.minimumSeparation();
    for (unsigned k = neighbors.offsets[i]; k < neighbors.offsets[i + 1]; ++k) {
        unsigned j = unsigned(neighbors.keys[k]);
        Vec3 delta = position - particles[j].position;
        pressure += (volume * (lambda[i] + lambda[j])) * kernel.gradient(delta);
        float squared = dot(delta, delta);
        if (squared < minimumDistance * minimumDistance) {
            float distance = sqrtf(squared);
            separation += (0.5f * (minimumDistance - distance)) * separationNormal(delta, distance, i, j);
        }
    }
    walls.nearby(position, kernel.radius, [&](int face, int u, int v, Vec3 delta) {
        pressure += (walls.volume(face, u, v) * lambda[i]) * kernel.gradient(delta);
    });
    // Limit conflicting separation corrections in unusually crowded neighborhoods.
    float length = sqrtf(dot(separation, separation));
    if (length > 0.5f * minimumDistance) separation *= 0.5f * minimumDistance / length;
    corrections[i] = {pressure, separation};
}

__global__ void applyCorrections(Particle* particles, Vec3* velocityOrigins,
                                 const FluidCorrection* corrections, int count, FluidWalls walls) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    Vec3 afterPressure = walls.project(particles[i].position + corrections[i].pressure);
    Vec3 separated = walls.project(afterPressure + corrections[i].separation);
    // Removing an existing overlap changes positions without adding launch speed.
    velocityOrigins[i] += separated - afterPressure;
    particles[i].position = separated;
}

__global__ void reconstructVelocities(const Particle* particles, const Vec3* old, Vec3* velocities,
                                     int count, float dt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) velocities[i] = (particles[i].position - old[i]) / dt;
}

__global__ void finishStep(Particle* particles, int count, Neighbors neighbors, FluidKernel kernel,
                           FluidWalls walls, float volume, const Vec3* velocities,
                           float smoothing, float wallSmoothing, FluidSample* samples) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    Vec3 position = particles[i].position;
    Vec3 velocity = velocities[i];
    Vec3 fluidChange(0.f);
    Vec3 contactChange(0.f);
    float fluidWeight = 0.f;
    unsigned closingContacts = 0;
    unsigned actualNeighbors = 0;
    float contactDistance = 1.001f * kernel.minimumSeparation();
    for (unsigned k = neighbors.offsets[i]; k < neighbors.offsets[i + 1]; ++k) {
        unsigned j = unsigned(neighbors.keys[k]);
        Vec3 delta = position - particles[j].position;
        float weight = volume * kernel.weight(delta);
        if (weight <= 0.f) continue;
        ++actualNeighbors;
        fluidWeight += weight;
        Vec3 relative = velocities[j] - velocity;
        float squared = dot(delta, delta);
        if (squared <= contactDistance * contactDistance) {
            Vec3 normal = separationNormal(delta, sqrtf(squared), i, j);
            float closingSpeed = dot(relative, normal);
            if (closingSpeed > 0.f) {
                // Equal masses split the closing velocity correction without a bounce.
                Vec3 closing = closingSpeed * normal;
                contactChange += 0.5f * closing;
                relative -= closing;
                ++closingContacts;
            }
        }
        fluidChange += weight * relative;
    }
    // Bound the total blend during unusually dense configurations.
    velocity += (smoothing / fmaxf(1.f, fluidWeight)) * fluidChange;
    if (closingContacts) velocity += contactChange / float(closingContacts);
    Vec3 wallDrag(0.f);
    float wallWeight = 0.f;
    walls.nearby(position, kernel.radius, [&](int face, int u, int v, Vec3 delta) {
        float weight = walls.volume(face, u, v) * kernel.weight(delta);
        Vec3 n = walls.normal(face);
        wallWeight += weight;
        wallDrag += weight * (velocity - dot(velocity, n) * n);
    });
    float density = fluidWeight + wallWeight + volume * kernel.weight(Vec3(0.f));
    if (wallSmoothing > 0.f && wallWeight > 0.f)
        velocity -= fminf(wallSmoothing / density, 1.f / wallWeight) * wallDrag;
    particles[i].velocity = walls.removeInwardVelocity(position, velocity);
    samples[i] = {density, actualNeighbors};
}
} // namespace

FluidKernel makeFluidKernel(const Particle& particle, const Settings& settings) {
    const auto& f = settings.fluid;
    const float spacing = f.spacing > 0.f ? f.spacing : std::cbrt(particle.mass / f.restDensity);
    FluidKernel kernel(2.f * spacing);
    if (!(kernel.radius > 0.f && std::isfinite(kernel.densityScale) && std::isfinite(kernel.gradientScale))
        || !(f.dt > 0.f && std::isfinite(f.dt)) || !(f.restDensity > 0.f && std::isfinite(f.restDensity))
        || !(f.neighborSkin >= 0.f && f.neighborSkin <= 1.f) || f.iterations < 1
        || !(f.smoothing >= 0.f && f.smoothing <= 1.f) || !(f.wallSmoothing >= 0.f && f.wallSmoothing <= 1.f))
        throw std::runtime_error("Invalid fluid timestep, spacing, density, iteration count or smoothing settings.");
    if (settings.boxWidth > 0.f && (settings.walls & ~4u) && settings.boxWidth <= spacing)
        throw std::runtime_error("Fluid spacing is too large for the container.");
    return kernel;
}

FluidSolver::FluidSolver(const std::vector<Particle>& initial, const Settings& settings, OptixBackend& backend)
    : count_(int(initial.size())), kernel_(makeFluidKernel(initial.front(), settings)),
      particleVolume_(initial.front().mass / (settings.fluid.restDensity * kernel_.latticeDensityRatio())),
      margin_(kernel_.radius * settings.fluid.neighborSkin), lambda_(count_), velocityOrigins_(count_),
      referencePositions_(count_), velocities_(count_), corrections_(count_), samples_(count_), offsets_(count_ + 1) {
    for (const Particle& p : initial) {
        if (!(p.mass > 0.f && std::abs(p.mass / initial.front().mass - 1.f) <= 1.e-5f))
            throw std::runtime_error("PBF input needs equal positive particle masses.");
    }
    const float spacing = 0.5f * kernel_.radius;
    walls_.clearance = 0.5f * spacing;
    walls_.width = settings.boxWidth;
    walls_.spacing = spacing;
    walls_.mask = settings.boxWidth > 0.f ? settings.walls : 0;
    if (walls_.mask && walls_.mask != 4) {
        walls_.side = int(std::ceil(walls_.width / spacing));
        walls_.spacing = walls_.width / walls_.side;
        int side = walls_.side;
        std::vector<float> volumes(6 * size_t(side) * side);
        for (int face = 0; face < 6; ++face) {
            if (!(walls_.mask & (1u << face))) continue;
            for (int v = 0; v < side; ++v) {
                for (int u = 0; u < side; ++u) {
                    float sum = 0.f;
                    walls_.nearby(walls_.sample(face, u, v), kernel_.radius,
                        [&](int, int, int, Vec3 delta) { sum += kernel_.weight(delta); });
                    volumes[(size_t(face) * side + v) * side + u] = 1.f / sum;
                }
            }
        }
        wallVolumes_.upload(volumes);
        walls_.volumes = wallVolumes_.data();
    } else if (walls_.mask == 4) {
        float sum = 0.f;
        walls_.nearby(walls_.sample(2, 0, 0), kernel_.radius,
            [&](int, int, int, Vec3 delta) { sum += kernel_.weight(delta); });
        walls_.floorVolume = 1.f / sum;
    }
    samples_.clear();
    backend.setNeighborRadius(kernel_.radius + margin_);
}

bool FluidSolver::needsNeighbors(Particle* particles) {
    if (!neighborsValid_ || margin_ == 0.f) return true;
    float halfMargin = 0.5f * margin_;
    moved_.clear();
    checkMovement<<<(count_ + blockSize - 1) / blockSize, blockSize>>>(particles,
        referencePositions_.data(), count_, halfMargin * halfMargin, moved_.data());
    return moved_.download()[0] != 0;
}

void FluidSolver::refreshNeighbors(Particle* particles, OptixBackend& backend, bool rebuild,
                                   bool profile, Timings& timings, GridSearch* grid) {
    float radius = kernel_.radius + margin_;
    auto start = Clock::now();
    if (grid) {
        grid->build(particles, count_, radius);
    } else {
        backend.waitForCuda();
        backend.update(rebuild);
    }
    timings.accel += elapsed(start, profile);
    start = Clock::now();
    unsigned pairs = grid ? grid->findPairs(particles, count_, radius) : backend.findNeighbors(radius);
    if (keys_.size() < pairs) keys_.resize(std::max<size_t>(pairs, keys_.size() * 2));
    pairCount_ = 0;
    if (pairs) {
        const Contact* contacts = grid ? grid->pairs().data() : backend.deviceContacts();
        makeFluidKeys<<<(pairs + blockSize - 1) / blockSize, blockSize>>>(contacts, keys_.data(), pairs);
        auto begin = thrust::device_pointer_cast(keys_.data());
        thrust::sort(begin, begin + pairs);
        // Flatten directed pairs into rows and discard duplicate traversal hits.
        auto end = thrust::unique(begin, begin + pairs);
        pairCount_ = end - begin;
        auto rows = thrust::make_counting_iterator(0u);
        thrust::lower_bound(begin, end, rows, rows + count_ + 1,
                            thrust::device_pointer_cast(offsets_.data()), CompareRow{});
    } else {
        offsets_.clear();
    }
    saveReference<<<(count_ + blockSize - 1) / blockSize, blockSize>>>(particles, referencePositions_.data(), count_);
    neighborsValid_ = true;
    ++builds_;
    timings.query += elapsed(start, profile);
}

void FluidSolver::step(Particle* particles, const Settings& settings, OptixBackend& backend,
                       bool rebuild, bool profile, Timings& timings, FluidGrains* grains, GridSearch* grid) {
    int blocks = (count_ + blockSize - 1) / blockSize;
    float dt = settings.fluid.dt;
    auto start = Clock::now();
    predict<<<blocks, blockSize>>>(particles, velocityOrigins_.data(), count_, settings.gravity, dt, walls_);
    timings.integrate += elapsed(start, profile);

    auto projectGrains = [&](bool swept) {
        if (!grains) return;
        auto started = Clock::now();
        grains->project(particles, velocityOrigins_.data(), walls_, swept);
        timings.coupling += elapsed(started, profile);
    };
    projectGrains(true);

    auto ensureNeighbors = [&] {
        auto start = Clock::now();
        bool refresh = rebuild || needsNeighbors(particles);
        timings.query += elapsed(start, profile);
        if (refresh) refreshNeighbors(particles, backend, rebuild, profile, timings, grid);
        rebuild = false;
        return Neighbors{offsets_.data(), keys_.data()};
    };
    for (int iteration = 0; iteration < settings.fluid.iterations; ++iteration) {
        Neighbors neighbors = ensureNeighbors();
        start = Clock::now();
        densityMultipliers<<<blocks, blockSize>>>(particles, count_, neighbors, kernel_, walls_, particleVolume_, lambda_.data());
        positionCorrections<<<blocks, blockSize>>>(particles, count_, neighbors, kernel_, walls_, particleVolume_,
                                                  lambda_.data(), corrections_.data());
        applyCorrections<<<blocks, blockSize>>>(particles, velocityOrigins_.data(), corrections_.data(), count_, walls_);
        timings.response += elapsed(start, profile);
        projectGrains(false);
    }
    Neighbors neighbors = ensureNeighbors();
    start = Clock::now();
    reconstructVelocities<<<blocks, blockSize>>>(particles, velocityOrigins_.data(), velocities_.data(), count_, dt);
    finishStep<<<blocks, blockSize>>>(particles, count_, neighbors, kernel_, walls_, particleVolume_, velocities_.data(),
                                    settings.fluid.smoothing, settings.fluid.wallSmoothing, samples_.data());
    cudaCheck(cudaGetLastError());
    timings.integrate += elapsed(start, profile);
    if (grains) {
        start = Clock::now();
        grains->exchangeMomentum(particles, walls_);
        timings.coupling += elapsed(start, profile);
    }
}

void FluidSolver::diagnostics(Diagnostics& result) const {
    result.neighborBuilds = builds_;
    for (const FluidSample& sample : samples_.download()) {
        float compression = std::max(0.f, sample.densityRatio - 1.f);
        result.meanCompression += compression / count_;
        result.maxCompression = std::max(result.maxCompression, compression);
        result.meanFluidNeighbors += float(sample.neighbors) / count_;
    }
}

bool FluidSolver::validateNeighbors(Particle* particles, OptixBackend& backend, GridSearch* grid) {
    Timings unused;
    if (needsNeighbors(particles)) refreshNeighbors(particles, backend, false, false, unused, grid);
    auto reference = referencePositions_.download();
    std::vector<Particle> current(count_);
    cudaCheck(cudaMemcpy(current.data(), particles, current.size() * sizeof(Particle), cudaMemcpyDeviceToHost));
    auto offsets = offsets_.download();
    auto keys = keys_.download(pairCount_);
    float radius = kernel_.radius + margin_;
    for (unsigned i = 0; i < current.size(); ++i) {
        unsigned k = offsets[i];
        for (unsigned j = 0; j < current.size(); ++j) {
            if (i == j) continue;
            Vec3 initial = reference[i] - reference[j];
            Vec3 delta = current[i].position - current[j].position;
            bool cached = k < offsets[i + 1] && unsigned(keys[k]) == j;
            if (cached != (dot(initial, initial) <= radius * radius)) return false;
            if (!cached && dot(delta, delta) < kernel_.radiusSquared) return false;
            if (cached) ++k;
        }
        if (k != offsets[i + 1]) return false;
    }
    return true;
}

} // namespace oops
