#include "GpuData.h"
#include "Granular.h"
#include <owl/owl_device.h>
#include <optix_device.h>

using namespace oops;

DECLARE_OPTIX_LAUNCH_PARAMS(LaunchData)

OPTIX_BOUNDS_PROGRAM(proxyBounds)(const void* data, owl::box3f& bounds, int id) {
    const auto& geometry = *static_cast<const GeometryData*>(data);
    Particle p = geometry.particles[id];
    float radius = fmaxf(2.f * p.radius, geometry.neighborRadius);
    Vec3 lower = p.position - radius;
    Vec3 upper = p.position + radius;
    for (int axis = 0; axis < 3; ++axis) {
        lower[axis] = nextafterf(lower[axis], -CUDART_INF_F);
        upper[axis] = nextafterf(upper[axis], CUDART_INF_F);
    }
    bounds = owl::box3f(lower, upper);
}

__device__ void addForce(Vec3* destination, Vec3 force) {
    atomicAdd(&destination->x, force.x);
    atomicAdd(&destination->y, force.y);
    atomicAdd(&destination->z, force.z);
}

OPTIX_INTERSECT_PROGRAM(collision)() {
    const auto& data = optixLaunchParams;
    unsigned i = optixGetLaunchIndex().x;
    unsigned j = optixGetPrimitiveIndex();
    if (i == j) return;
    const Particle& a = data.particles[i];
    const Particle& b = data.particles[j];
    Vec3 difference = b.position - a.position;
    float d2 = dot(difference, difference);

    bool fluidQuery = data.neighborRadius > 0.f;
    if (fluidQuery) {
        if (d2 > data.neighborRadius * data.neighborRadius) return;
    } else if (data.settings.strictUpstream) {
        float distance = sqrtf(d2);
        if (!(2.f * b.radius - distance > 0.f
              && a.radius + b.radius - distance > 0.f
              && (i < j || 2.f * a.radius - distance < 0.f))) return;
    } else {
        float sum = a.radius + b.radius;
        if (d2 > sum * sum || d2 > 4.f * b.radius * b.radius) return;
        bool reverseSeesPair = d2 <= 4.f * a.radius * a.radius;
        if (reverseSeesPair && i > j) return;
    }

    if (data.emitContacts) {
        unsigned slot = atomicAdd(data.contactCount, 1u);
        if (slot < data.capacity)
            data.contacts[slot] = fluidQuery || i < j ? Contact{i, j} : Contact{j, i};
    } else {
        Vec3 force = contactForce(a, b, data.contact);
        addForce(data.forces + i, force);
        addForce(data.forces + j, -force);
    }
}

OPTIX_RAYGEN_PROGRAM(query)() {
    unsigned i = optixGetLaunchIndex().x;
    unsigned payload = i;
    owl::RayT<0, 2> ray(optixLaunchParams.particles[i].position,
                        Vec3(0.f, 0.f, 1.f), 0.f, 1.e-16f);
    owl::traceRay(optixLaunchParams.world, ray, payload, OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT);
}

struct SurfaceHit {
    Vec3 position, normal, albedo;
    float distance;
    bool found = false;
};

OPTIX_INTERSECT_PROGRAM(sphere)() {
    unsigned id = optixGetPrimitiveIndex();
    const Particle& p = optixLaunchParams.particles[id];
    Vec3 origin = optixGetObjectRayOrigin();
    Vec3 direction = optixGetObjectRayDirection();
    Vec3 offset = origin - p.position;
    float a = dot(direction, direction);
    float b = dot(offset, direction);
    float c = dot(offset, offset) - p.radius * p.radius;
    float discriminant = b * b - a * c;
    if (discriminant < 0.f) return;
    float root = sqrtf(discriminant);
    float t = (-b - root) / a;
    if (t <= optixGetRayTmin()) t = (-b + root) / a;
    if (t > optixGetRayTmin() && t < optixGetRayTmax()) optixReportIntersection(t, 0);
}

OPTIX_CLOSEST_HIT_PROGRAM(surface)() {
    auto& hit = owl::getPRD<SurfaceHit>();
    unsigned id = optixGetPrimitiveIndex();
    const Particle& p = optixLaunchParams.particles[id];
    Vec3 direction = optixGetWorldRayDirection();
    hit.distance = optixGetRayTmax();
    hit.position = Vec3(optixGetWorldRayOrigin()) + hit.distance * direction;
    hit.normal = normalize(hit.position - p.position);
    if (dot(hit.normal, direction) > 0.f) hit.normal = -hit.normal;
    float shade = float((id * 2654435761u) >> 24) / 255.f;
    hit.albedo = Vec3(0.65f + 0.2f * shade, 0.38f + 0.2f * shade, 0.16f + 0.18f * shade);
    if (optixLaunchParams.view == View::Speed) {
        float speed = fminf(1.f, length(p.velocity) / 0.5f);
        hit.albedo = (1.f - speed) * Vec3(0.1f, 0.3f, 0.9f) + speed * Vec3(1.f, 0.2f, 0.05f);
    } else if (optixLaunchParams.view == View::Contacts) {
        unsigned state = optixLaunchParams.contactFlags ? optixLaunchParams.contactFlags[id] : 0;
        hit.albedo = state == 2 ? Vec3(1.f, 0.35f, 0.05f)
                   : state == 1 ? Vec3(0.1f, 0.45f, 0.95f) : Vec3(0.65f);
    }
    hit.found = true;
}

OPTIX_CLOSEST_HIT_PROGRAM(meshSurface)() {
    auto& hit = owl::getPRD<SurfaceHit>();
    const auto& mesh = owl::getProgramData<MeshGeomData>();
    Triangle t = mesh.triangles[optixGetPrimitiveIndex()];
    Vec3 a = mesh.vertices[t.a], b = mesh.vertices[t.b], c = mesh.vertices[t.c];
    Vec3 direction = optixGetWorldRayDirection();
    hit.distance = optixGetRayTmax();
    hit.position = Vec3(optixGetWorldRayOrigin()) + hit.distance * direction;
    hit.normal = normalize(cross(b - a, c - a));
    if (dot(hit.normal, direction) > 0.f) hit.normal = -hit.normal;
    hit.albedo = mesh.color;
    hit.found = true;
}

OPTIX_MISS_PROGRAM(sky)() { owl::getPRD<SurfaceHit>().found = false; }

__device__ float randomFloat(unsigned& state) {
    state = state * 1664525u + 1013904223u;
    return float(state >> 8) * (1.f / 16777216.f);
}

__device__ Vec3 randomUnitVector(unsigned& state) {
    float z = 2.f * randomFloat(state) - 1.f;
    float phi = 6.283185307f * randomFloat(state);
    float r = sqrtf(fmaxf(0.f, 1.f - z * z));
    return Vec3(r * cosf(phi), z, r * sinf(phi));
}

__device__ Vec3 drawBoundaries(RenderBoundaries bounds, Vec3 origin, Vec3 direction,
                              float depth, float pixelAngle, Vec3 color) {
    constexpr unsigned floorBit = 1u << 2;
    const float width = bounds.width;
    const bool floorOnly = bounds.walls == floorBit;
    const Vec3 lineColor(0.22f, 0.30f, 0.40f);

    if ((bounds.walls & floorBit) && fabsf(direction.y) > 1.e-6f) {
        const float t = -origin.y / direction.y;
        const Vec3 p = origin + t * direction;
        if (t > 1.e-5f && t < depth
            && (floorOnly || (p.x >= 0.f && p.x <= width && p.z >= 0.f && p.z <= width))) {
            const float spacing = 0.1f * width;
            const float x = p.x / spacing, z = p.z / spacing;
            const float lineDistance = spacing * fminf(fabsf(x - roundf(x)), fabsf(z - roundf(z)));
            const float footprint = pixelAngle * t / fmaxf(fabsf(direction.y), 0.05f);
            const float grid = fmaxf(0.f, 1.f - lineDistance / (0.0015f * width + footprint))
                             * fminf(1.f, 0.25f * spacing / footprint);
            const Vec3 floorColor = (1.f - 0.45f * grid) * Vec3(0.73f, 0.78f, 0.84f)
                                  + (0.45f * grid) * lineColor;
            const float distance = length(p - Vec3(width * 0.5f, 0.f, width * 0.5f));
            const float alpha = floorOnly ? fminf(1.f, fmaxf(0.f, (3.5f - distance / width) / 2.5f)) : 1.f;
            color = (1.f - alpha) * color + alpha * floorColor;
            depth = t;
        }
    }
    if (floorOnly) return color;

    // Draw a line where the camera ray crosses an enabled face near one of its edges.
    float edge = 0.f;
    for (int face = 0; face < 6; ++face) {
        const int axis = face / 2;
        if (!(bounds.walls & (1u << face)) || fabsf(direction[axis]) <= 1.e-6f) continue;
        const float plane = face % 2 ? width : 0.f;
        const float t = (plane - origin[axis]) / direction[axis];
        if (t <= 1.e-5f || t > depth) continue;
        const Vec3 p = origin + t * direction;
        const float u = p[(axis + 1) % 3], v = p[(axis + 2) % 3];
        const float stroke = fmaxf(0.002f * width, 1.25f * pixelAngle * t);
        if (fminf(u, v) < -stroke || fmaxf(u, v) > width + stroke) continue;
        const float distance = fminf(fminf(fabsf(u), fabsf(width - u)), fminf(fabsf(v), fabsf(width - v)));
        edge = fmaxf(edge, 1.f - distance / stroke);
    }
    const float alpha = 0.72f * edge;
    return (1.f - alpha) * color + alpha * lineColor;
}

OPTIX_RAYGEN_PROGRAM(image)() {
    const auto& data = optixLaunchParams;
    auto index = optixGetLaunchIndex();
    auto size = optixGetLaunchDimensions();
    unsigned state = 1u + index.x + size.x * index.y;
    Vec3 color(0.f);
    const float pixelAngle = 2.f * length(data.camera.up) / size.y;
    int grid = int(ceilf(sqrtf(float(data.samples))));
    for (int sample = 0; sample < data.samples; ++sample) {
        float sx = data.view == View::Path ? randomFloat(state) : (sample % grid + 0.5f) / grid;
        float sy = data.view == View::Path ? randomFloat(state) : (sample / grid + 0.5f) / grid;
        float x = (2.f * (index.x + sx) / size.x - 1.f) * float(size.x) / size.y;
        float y = 1.f - 2.f * (index.y + sy) / size.y;
        Vec3 origin = data.camera.origin;
        const Vec3 cameraDirection = normalize(data.camera.forward + x * data.camera.right + y * data.camera.up);
        Vec3 direction = cameraDirection;
        Vec3 throughput(1.f);
        Vec3 sampleColor(0.f);
        float particleDepth = 1.e20f;
        for (int bounce = 0; bounce < 4; ++bounce) {
            SurfaceHit hit;
            owl::RayT<1, 2> ray(origin, direction, 1.e-5f, 1.e20f);
            owl::traceRay(data.world, ray, hit);
            if (!hit.found) {
                float t = 0.5f * (direction.y + 1.f);
                sampleColor = throughput * ((1.f - t) * Vec3(0.9f) + t * Vec3(0.45f, 0.65f, 0.95f));
                break;
            }
            if (bounce == 0) particleDepth = hit.distance;
            if (data.view != View::Path) {
                float light = 0.25f + 0.75f * fmaxf(0.f, dot(hit.normal, normalize(Vec3(1.f, 2.f, 1.f))));
                sampleColor = light * hit.albedo;
                break;
            }
            throughput *= hit.albedo;
            origin = hit.position + 1.e-5f * hit.normal;
            direction = normalize(hit.normal + randomUnitVector(state));
        }
        if (data.boundaries.walls)
            sampleColor = drawBoundaries(data.boundaries, data.camera.origin, cameraDirection,
                                         particleDepth, pixelAngle, sampleColor);
        color += sampleColor;
    }
    color /= float(data.samples);
    color = Vec3(sqrtf(color.x), sqrtf(color.y), sqrtf(color.z));
    data.pixels[index.x + size.x * index.y] = owl::make_rgba(color);
}
