#pragma once

#include "Types.h"
#include <optix_types.h>
#include "Mesh.h"

namespace oops {

struct GeometryData {
    Particle* particles;
    float neighborRadius;
    bool gravel;
};

struct MeshGeomData { Vec3* vertices; Triangle* triangles; Vec3 color; };
struct FluidGeomData { Vec3* vertices; const Vec3* normals; };

struct Camera {
    Vec3 origin, forward, right, up;
};

struct RenderBoundaries {
    float width = 0.f;
    unsigned walls = 0;
};

struct Material {
    float metallic = 0.f;
    float roughness = 0.5f;
    float transmission = 0.f;
    float ior = 1.5f;
    Vec3 absorption = Vec3(1.f);
    float tintStrength = 1.f;
    Vec3 baseColor = Vec3(0.65f, 0.38f, 0.16f);
};

struct Water {
    bool surface = true;
    int resolution = 128;
    float smoothing = 2.5f;
    float thickness = 0.6f;
    int blur = 1;
    float ior = 1.33f;
    float roughness = 0.02f;
    Vec3 absorption = Vec3(1.6f, 0.5f, 0.22f);
};

struct LaunchData {
    OptixTraversableHandle world = 0;
    Particle* particles = nullptr;
    Vec3* forces = nullptr;
    Contact* contacts = nullptr;
    unsigned* contactCount = nullptr;
    unsigned capacity = 0;
    bool emitContacts = false;
    float neighborRadius = 0.f;
    Settings settings;
    ContactParameters contact;
    uint32_t* pixels = nullptr;
    Camera camera;
    int samples = 4;
    View view = View::Path;
    const unsigned* contactFlags = nullptr;
    RenderBoundaries boundaries;
    Material material;
    bool mixedScene = false;
    Water water;
    bool waterSurface = false;
    bool denoise = false;
    float4* noisyPixels = nullptr; // non lossy raw pixel colors
    Vec3* normal = nullptr;
    Material waterMaterial;
};

} // namespace oops
