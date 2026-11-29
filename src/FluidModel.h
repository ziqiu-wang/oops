#pragma once

#include "Types.h"
#include <cmath>

namespace oops {

struct FluidKernel {
    float radius, radiusSquared, densityScale, gradientScale;

    explicit FluidKernel(float h) : radius(h), radiusSquared(h * h),
        densityScale(315.f / (64.f * 3.14159265f * h * h * h)),
        gradientScale(-45.f / (3.14159265f * h * h * h * h)) {}

    inline __both__ float weight(Vec3 delta) const {
        float q = fmaxf(0.f, 1.f - dot(delta, delta) / radiusSquared);
        return densityScale * q * q * q;
    }

    inline __both__ Vec3 gradient(Vec3 delta) const {
        float squared = dot(delta, delta);
        if (squared <= 0.f || squared >= radiusSquared) return Vec3(0.f);
        float distance = sqrtf(squared);
        float q = 1.f - distance / radius;
        return (gradientScale * q * q / distance) * delta;
    }

    inline __both__ float minimumSeparation() const { return 0.35f * radius; }

    float latticeDensityRatio() const {
        // Support extends two grid spacings. The nonzero samples are the center,
        // six face neighbors, twelve edge neighbors, and eight corner neighbors.
        float s = 0.5f * radius;
        return s * s * s * (weight(Vec3(0.f)) + 6.f * weight(Vec3(s, 0.f, 0.f))
                            + 12.f * weight(Vec3(s, s, 0.f)) + 8.f * weight(Vec3(s)));
    }
};

// One regular sample layer per enabled face. Grid coordinates on a face
// are at cell centers, so adjacent faces never duplicate edge samples.
struct FluidWalls {
    unsigned mask;
    float width, spacing, clearance;
    int side; // Zero for the infinite floor.
    float floorVolume;
    const float* volumes;

    inline __both__ Vec3 normal(int face) const {
        Vec3 n(0.f);
        n[face / 2] = face % 2 ? -1.f : 1.f;
        return n;
    }

    inline __both__ Vec3 sample(int face, int u, int v) const {
        int axis = face / 2;
        Vec3 p;
        // Effective surface weights overfill a lattice at half-spacing clearance
        // with the sample layer on the plane. Offset the layer into the solid.
        float inset = 1.4f * clearance;
        p[axis] = face % 2 ? width + inset : -inset;
        p[(axis + 1) % 3] = (u + 0.5f) * spacing;
        p[(axis + 2) % 3] = (v + 0.5f) * spacing;
        return p;
    }

    // Each call uses a visitor compiled for that call's host or device context.
#if defined(__CUDACC__)
    #pragma nv_exec_check_disable
#endif
    template<class Visit> inline __both__ void nearby(Vec3 p, float h, Visit visit) const {
        for (int face = 0; face < 6; ++face) {
            if (!(mask & (1u << face))) continue;
            int axis = face / 2;
            if (fabsf(p[axis] - sample(face, 0, 0)[axis]) >= h) continue;
            float u = p[(axis + 1) % 3];
            float v = p[(axis + 2) % 3];
            int uMin = int(ceilf((u - h) / spacing - 0.5f));
            int uMax = int(floorf((u + h) / spacing - 0.5f));
            int vMin = int(ceilf((v - h) / spacing - 0.5f));
            int vMax = int(floorf((v + h) / spacing - 0.5f));
            if (side) {
                if (uMin < 0) uMin = 0;
                if (vMin < 0) vMin = 0;
                if (uMax >= side) uMax = side - 1;
                if (vMax >= side) vMax = side - 1;
            }
            for (int j = vMin; j <= vMax; ++j) {
                for (int i = uMin; i <= uMax; ++i) {
                    Vec3 delta = p - sample(face, i, j);
                    if (dot(delta, delta) < h * h) visit(face, i, j, delta);
                }
            }
        }
    }

    inline __both__ float volume(int face, int u, int v) const {
        return side ? volumes[(size_t(face) * side + v) * side + u] : floorVolume;
    }

    inline __both__ Vec3 project(Vec3 p) const {
        for (int axis = 0; axis < 3; ++axis) {
            if (mask & (1u << (2 * axis))) p[axis] = fmaxf(clearance, p[axis]);
            if (mask & (2u << (2 * axis))) p[axis] = fminf(width - clearance, p[axis]);
        }
        return p;
    }

    inline __both__ Vec3 removeInwardVelocity(Vec3 p, Vec3 velocity) const {
        for (int axis = 0; axis < 3; ++axis) {
            if ((mask & (1u << (2 * axis))) && p[axis] <= clearance)
                velocity[axis] = fmaxf(0.f, velocity[axis]);
            if ((mask & (2u << (2 * axis))) && p[axis] >= width - clearance)
                velocity[axis] = fminf(0.f, velocity[axis]);
        }
        return velocity;
    }
};

} // namespace oops
