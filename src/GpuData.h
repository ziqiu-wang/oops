#pragma once

#include "Types.h"
#include <optix_types.h>
#include "Mesh.h"

namespace oops {

struct GeometryData { Particle* particles; float neighborRadius; };

struct MeshGeomData { Vec3* vertices; Triangle* triangles; Vec3 color; };

struct Camera {
    Vec3 origin, forward, right, up;
};

struct RenderBoundaries {
    float width = 0.f;
    unsigned walls = 0;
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
};

} // namespace oops
