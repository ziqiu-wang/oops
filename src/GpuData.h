#pragma once

#include "Types.h"
#include <optix_types.h>

#define PI                3.1415926535897932384626422832795028841971f
#define TWO_PI            6.2831853071795864769252867665590057683943f
#define SQRT_OF_ONE_THIRD 0.5773502691896257645091487805019574556476f
#define EPSILON           0.0001f

namespace oops {

struct GeometryData { Particle* particles; };

struct Camera {
    Vec3 origin, forward, right, up;
};

// global material 
struct Material {
    float metallic = 0.f; // blend between dieletric and metal 
    float roughness = 0.5f; // blend between perfect mirror and matte reflection 
    float transmission = 0.8f; // blend between opaque and transmissive
    float ior = 1.5f; // default glass ior 
    Vec3 absorption = Vec3(0.f); // absorption coefficient for each color channel
    float tintStrength = 1.f; // scales variation in color 
    Vec3 baseColor = Vec3(0.65f, 0.38f, 0.16f); // material's main color 
};

struct LaunchData {
    OptixTraversableHandle world = 0;
    Particle* particles = nullptr;
    Vec3* forces = nullptr;
    Contact* contacts = nullptr;
    unsigned* contactCount = nullptr;
    unsigned capacity = 0;
    bool emitContacts = false;
    Settings settings;
    ContactParameters contact;
    uint32_t* pixels = nullptr;
    Camera camera;
    int samples = 4;
    View view = View::Path;
    const unsigned* contactFlags = nullptr;
    Material material;
};

} // namespace oops
