#include "FluidGrains.h"

namespace oops {
namespace {

constexpr int blockSize = 128;

__device__ float grainContactRadius(float radius, float fluidClearance) {
    return radius + fminf(fluidClearance, 0.2f * radius);
}

__global__ void saveGrainPositions(const Particle* grains, Vec3* start, int count) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < count) start[j] = grains[j].position;
}

__device__ float sweptContact(Vec3 start, Vec3 end, float radius) {
    Vec3 delta = end - start;
    float a = dot(delta, delta), b = dot(start, delta);
    float c = dot(start, start) - radius * radius;
    if (a <= 0.f || b >= 0.f || c < 0.f) return 2.f;
    float discriminant = b * b - a * c;
    if (discriminant <= 0.f) return 2.f;
    return c / (-b + sqrtf(discriminant));
}

// At a wall, finish the sphere projection along the available wall tangent.
__device__ Vec3 projectOutside(Vec3 p, Vec3 center, float radius, FluidWalls walls) {
    Vec3 projected = walls.project(p);
    Vec3 delta = projected - center;
    if (dot(delta, delta) >= radius * radius) return projected;
    Vec3 fixed(0.f), tangent = delta;
    for (int axis = 0; axis < 3; ++axis) {
        if (projected[axis] == p[axis]) continue;
        fixed[axis] = delta[axis];
        tangent[axis] = 0.f;
    }
    float tangentSquared = dot(tangent, tangent);
    if (tangentSquared <= 1.e-16f) {
        for (int axis = 0; axis < 3; ++axis) {
            if (projected[axis] != p[axis]) continue;
            tangent[axis] = 1.f;
            tangentSquared = 1.f;
            break;
        }
    }
    if (tangentSquared > 0.f) {
        float scale = sqrtf(fmaxf(0.f, radius * radius - dot(fixed, fixed)) / tangentSquared);
        projected = walls.project(center + fixed + scale * tangent);
    }
    return projected;
}

__global__ void projectGrains(Particle* fluid, const Particle* grains, const Vec3* grainStart,
                              Vec3* velocityOrigins, Vec3* normals, int fluidCount, int grainCount,
                              FluidWalls walls, bool swept) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= fluidCount) return;
    const Vec3 predicted = fluid[i].position;
    Vec3 position = predicted;
    Vec3* row = normals + size_t(i) * grainCount;
    const float clearance = 0.5f * walls.clearance;

    if (swept) {
        // Resolve the first impact on the original relative path before projecting overlaps.
        Vec3 origin = velocityOrigins[i];
        float first = 1.f;
        int hit = -1;
        Vec3 hitNormal(0.f);
        for (int j = 0; j < grainCount; ++j) {
            const Particle& grain = grains[j];
            float radius = grainContactRadius(grain.radius, clearance);
            Vec3 start = origin - grainStart[j], end = predicted - grain.position;
            float t = sweptContact(start, end, radius);
            if (t > first) continue;
            first = t;
            hit = j;
            hitNormal = normalize(start + t * (end - start));
        }
        if (hit >= 0) {
            const Particle& grain = grains[hit];
            float radius = grainContactRadius(grain.radius, clearance);
            position = predicted + fmaxf(0.f, radius - dot(predicted - grain.position, hitNormal)) * hitNormal;
            position = projectOutside(position, grain.position, radius, walls);
            row[hit] = hitNormal;
        }
    }

    for (int pass = 0; pass < 4; ++pass) {
        bool adjusted = false;
        for (int j = 0; j < grainCount; ++j) {
            const Particle& grain = grains[j];
            float radius = grainContactRadius(grain.radius, clearance);
            Vec3 delta = position - grain.position;
            float squared = dot(delta, delta);
            if (squared >= radius * radius) continue;
            Vec3 normal = squared > 0.f ? delta * rsqrtf(squared) : Vec3(0.f, 1.f, 0.f);
            position = projectOutside(grain.position + (radius * 1.00001f) * normal, grain.position, radius, walls);
            Vec3 contact = position - grain.position;
            row[j] = dot(contact, contact) > 0.f ? normalize(contact) : normal;
            adjusted = true;
        }
        if (!adjusted) break;
    }
    // Separate geometry without turning the correction into an outward velocity.
    velocityOrigins[i] += position - predicted;
    fluid[i].position = position;
}

__global__ void countContacts(const Vec3* normals, unsigned* fluidDegree, unsigned* grainDegree,
                              int fluidCount, int grainCount) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= fluidCount) return;
    const Vec3* row = normals + size_t(i) * grainCount;
    unsigned degree = 0;
    for (int j = 0; j < grainCount; ++j) {
        if (dot(row[j], row[j]) == 0.f) continue;
        ++degree;
        atomicAdd(grainDegree + j, 1u);
    }
    fluidDegree[i] = degree;
}

__global__ void exchangeImpulses(Particle* fluid, const Particle* grains, const Vec3* normals,
                                 const unsigned* fluidDegree, const unsigned* grainDegree,
                                 Vec3* grainImpulses, int fluidCount, int grainCount,
                                 bool locked, FluidWalls walls) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= fluidCount || fluidDegree[i] == 0) return;
    Particle& p = fluid[i];
    float inverseFluidMass = 1.f / p.mass;
    Vec3 total(0.f);
    const Vec3* row = normals + size_t(i) * grainCount;
    for (int j = 0; j < grainCount; ++j) {
        Vec3 normal = row[j];
        if (dot(normal, normal) == 0.f) continue;
        const Particle& grain = grains[j];
        float closing = -dot(p.velocity - (locked ? Vec3(0.f) : grain.velocity), normal);
        if (closing <= 0.f) continue;
        // Concurrent contacts share each particle's impulse budget. For one contact
        // this reduces to the usual zero-restitution two-body impulse.
        float inverseMass = fluidDegree[i] * inverseFluidMass + (locked ? 0.f : grainDegree[j] / grain.mass);
        Vec3 impulse = (closing / inverseMass) * normal;
        total += impulse;
        if (!locked) {
            atomicAdd(&grainImpulses[j].x, -impulse.x);
            atomicAdd(&grainImpulses[j].y, -impulse.y);
            atomicAdd(&grainImpulses[j].z, -impulse.z);
        }
    }
    p.velocity = walls.removeInwardVelocity(p.position, p.velocity + inverseFluidMass * total);
}

__global__ void applyGrainImpulses(Particle* grains, Vec3* impulses, int count) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= count) return;
    grains[j].velocity += impulses[j] / grains[j].mass;
    impulses[j] = Vec3(0.f);
}

} // namespace

void FluidGrains::begin(Particle* grains, int grainCount, int fluidCount, bool locked) {
    grains_ = grains;
    grainCount_ = grainCount;
    fluidCount_ = fluidCount;
    locked_ = locked;
    if (grainStart_.size() != size_t(grainCount)) {
        grainStart_.resize(grainCount);
        grainDegree_.resize(grainCount);
        grainImpulses_.resize(grainCount);
    }
    size_t pairs = size_t(fluidCount) * grainCount;
    if (normals_.size() != pairs) normals_.resize(pairs);
    if (fluidDegree_.size() != size_t(fluidCount)) fluidDegree_.resize(fluidCount);
    normals_.clear();
    saveGrainPositions<<<(grainCount + blockSize - 1) / blockSize, blockSize>>>(grains, grainStart_.data(), grainCount);
    cudaCheck(cudaGetLastError());
}

void FluidGrains::project(Particle* fluid, Vec3* velocityOrigins, FluidWalls walls, bool swept) {
    projectGrains<<<(fluidCount_ + blockSize - 1) / blockSize, blockSize>>>(fluid, grains_, grainStart_.data(),
        velocityOrigins, normals_.data(), fluidCount_, grainCount_, walls, swept);
    cudaCheck(cudaGetLastError());
}

void FluidGrains::exchangeMomentum(Particle* fluid, FluidWalls walls) {
    int fluidBlocks = (fluidCount_ + blockSize - 1) / blockSize;
    int grainBlocks = (grainCount_ + blockSize - 1) / blockSize;
    grainDegree_.clear();
    grainImpulses_.clear();
    countContacts<<<fluidBlocks, blockSize>>>(normals_.data(), fluidDegree_.data(), grainDegree_.data(),
                                             fluidCount_, grainCount_);
    for (int iteration = 0; iteration < 4; ++iteration) {
        exchangeImpulses<<<fluidBlocks, blockSize>>>(fluid, grains_, normals_.data(), fluidDegree_.data(),
            grainDegree_.data(), grainImpulses_.data(), fluidCount_, grainCount_, locked_, walls);
        if (!locked_)
            applyGrainImpulses<<<grainBlocks, blockSize>>>(grains_, grainImpulses_.data(), grainCount_);
    }
    cudaCheck(cudaGetLastError());
}

} // namespace oops
