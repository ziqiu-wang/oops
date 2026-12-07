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
    float t = 0.f;
    bool found = false;
    bool inside = false;
    bool mesh = false;
    bool fluid = false;
};

OPTIX_INTERSECT_PROGRAM(sphere)() {
    unsigned id = optixGetPrimitiveIndex();
    const Particle& p = owl::getProgramData<GeometryData>().particles[id];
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
    const auto& geometry = owl::getProgramData<GeometryData>();
    const Particle& p = geometry.particles[id];
    Vec3 direction = optixGetWorldRayDirection();
    hit.t = optixGetRayTmax();
    hit.position = Vec3(optixGetWorldRayOrigin()) + hit.t * direction;
    Vec3 outward = normalize(hit.position - p.position);
    hit.inside = dot(outward, direction) > 0.f;
    hit.normal = hit.inside ? -outward : outward;
    const Material& m = optixLaunchParams.material;
    float shade = float((id * 2654435761u) >> 24) / 255.f;
    hit.albedo = m.baseColor * (1.f + m.tintStrength * 0.6f * (shade - 0.5f));
    if (optixLaunchParams.mixedScene) {
        Vec3 color = geometry.gravel ? Vec3(0.66f, 0.29f, 0.09f) : Vec3(0.04f, 0.40f, 0.72f);
        hit.albedo = (0.8f + 0.4f * shade) * color;
    }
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
    hit.t = optixGetRayTmax();
    hit.position = Vec3(optixGetWorldRayOrigin()) + hit.t * direction;
    hit.normal = normalize(cross(b - a, c - a));
    if (dot(hit.normal, direction) > 0.f) hit.normal = -hit.normal;
    hit.albedo = mesh.color;
    hit.found = true;
    hit.mesh = true;
}

OPTIX_CLOSEST_HIT_PROGRAM(fluidSurface)() {
    auto& hit = owl::getPRD<SurfaceHit>();
    const auto& fluid = owl::getProgramData<FluidGeomData>();
    unsigned id = optixGetPrimitiveIndex();
    float2 bary = optixGetTriangleBarycentrics();
    Vec3 a = fluid.vertices[3 * id], b = fluid.vertices[3 * id + 1], c = fluid.vertices[3 * id + 2];
    Vec3 n = normalize((1.f - bary.x - bary.y) * fluid.normals[3 * id] + bary.x * fluid.normals[3 * id + 1]
                       + bary.y * fluid.normals[3 * id + 2]);
    Vec3 geometric = normalize(cross(b - a, c - a));
    if (dot(geometric, n) < 0.f) geometric = -geometric;
    Vec3 direction = optixGetWorldRayDirection();
    hit.t = optixGetRayTmax();
    hit.position = Vec3(optixGetWorldRayOrigin()) + hit.t * direction;
    hit.inside = dot(geometric, direction) > 0.f;
    hit.normal = hit.inside ? -n : n;
    if (dot(hit.normal, direction) > -1.e-3f) hit.normal = hit.inside ? -geometric : geometric;
    hit.albedo = optixLaunchParams.waterMaterial.baseColor;
    hit.found = true;
    hit.fluid = true;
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

struct BsdfSample { Vec3 dir, weight; bool refractive; };

constexpr float twoPi = 6.283185307f;
constexpr float sqrtOneThird = 0.577350269f;
constexpr float bsdfEpsilon = 1.e-4f;

__device__ void toTangent(Vec3 n, Vec3& t, Vec3& b) {
    Vec3 notNormal;
    if (fabsf(n.x) < sqrtOneThird) {
        notNormal = Vec3(1.f, 0.f, 0.f);
    }
    else if (fabsf(n.y) < sqrtOneThird) {
        notNormal = Vec3(0.f, 1.f, 0.f);
    }
    else {
        notNormal = Vec3(0.f, 0.f, 1.f);
    }
    t = normalize(cross(n, notNormal));
    b = normalize(cross(n, t));
}

__device__ float transFres(float r0, float cosine) {
    float k = 1.f - cosine;
    float e = k * k * k * k * k;
    return r0 + (1.f - r0) * e;
}

__device__ Vec3 opaqueFres(Vec3 r0, float cosine) {
    float k = 1.f - cosine;
    float e = k * k * k * k * k;
    return r0 + (1.f - r0) * e;
}

__device__ float smithG1(float c, float a) {
    return 2.f * c / (c + sqrtf(a * a + (1.f - a * a) * c * c));
}
__device__ Vec3 sampleGGXNorm(float alpha, float u1, float u2) {
    float a2 = alpha * alpha;

    float cosT = sqrtf((1.f - u1) / ((a2 - 1.f) * u1 + 1.f));
    cosT = fminf(fmaxf(cosT, 0.f), 1.f);
    float sinT = sqrtf(fmaxf(0.f, 1.f - cosT * cosT));

    float phi = twoPi * u2;

    return Vec3(sinT * cosf(phi), sinT * sinf(phi), cosT);
}

__device__ bool sampleMaterial(const Material& m, Vec3 baseColor, Vec3 n, Vec3 view, bool inside, unsigned& rng, BsdfSample& out) {
    out.refractive = false;

    // tangent frame
    Vec3 t, b;
    toTangent(n, t, b);
    Vec3 v(dot(view, t), dot(view, b), dot(view, n)); // view in tangent space
    if (v.z < bsdfEpsilon) return false;

    // microfacet normal
    float alpha = fmaxf(m.roughness * m.roughness, bsdfEpsilon);
    Vec3 mn = sampleGGXNorm(alpha, randomFloat(rng), randomFloat(rng));
    float VoM = dot(v, mn);
    if (VoM <= bsdfEpsilon || mn.z <= bsdfEpsilon) return false;
    Vec3 mw = mn.x * t + mn.y * b + mn.z * n; // world space microfacet normal

    // Shadowing and masking factor.
    float common = VoM / (v.z * mn.z);

    float pGlass = m.transmission * (1.f - m.metallic);
    bool glass = inside || randomFloat(rng) < pGlass; // can only get inside if glass material
    if (glass) {
        float n1 = inside ? m.ior : 1.f;
        float n2 = inside ? 1.f : m.ior;
        float eta = n1 / n2;

        // Snell's law -> not valid on total internal reflection
        float sin2T = eta * eta * (1.f - VoM * VoM);
        bool reflect = true;
        float cosT = 0.f;
        if (sin2T < 1.f) {
            cosT = sqrtf(1.f - sin2T);
            float r0 = (n1 - n2) / (n1 + n2);
            r0 *= r0;
            float F = transFres(r0, n1 > n2 ? cosT : VoM);
            reflect = randomFloat(rng) < F;
        }

        if (reflect) {
            out.dir = 2.f * VoM * mw - view;
            if (dot(out.dir, n) <= 0.f) return false;  // invalid reflection below surface
        }
        else {
            out.dir = normalize(eta * (-view) + (eta * VoM - cosT) * mw);
            out.refractive = true;
            if (dot(out.dir, n) >= 0.f) return false;
        }

        float RoN = fabsf(dot(out.dir, n));
        // fraction of facets visible from view dir + fraction visible from light dir
        float G = smithG1(v.z, alpha) * smithG1(RoN, alpha);
        out.weight = Vec3(G * common);
        return true;
    }

    // opaque
    float r0d = (m.ior - 1.f) / (m.ior + 1.f); // base reflectance of dieletric
    r0d *= r0d;
    // metal base reflectance is just base color itself
    Vec3 r0 = (1.f - m.metallic) * Vec3(r0d) + m.metallic * baseColor; // base reflectance
    Vec3 F = opaqueFres(r0, VoM);

    float fresLum = dot(F, Vec3(0.2126f, 0.7152f, 0.0722f)); // luminance of F
    float pSpec = m.metallic >= 1.f ? 1.f : fminf(fmaxf(fresLum, 0.05f), 0.95f);

    if (randomFloat(rng) < pSpec) { // specular lobe
        out.dir = 2.f * VoM * mw - view;
        float RoN = dot(out.dir, n);
        if (RoN <= 0.f) return false;
        float G = smithG1(v.z, alpha) * smithG1(RoN, alpha);
        out.weight = F * (G * common / pSpec);
    }
    else { // diffuse lobe
        out.dir = normalize(n + randomUnitVector(rng));
        out.weight = baseColor * (1.f - m.metallic) * (Vec3(1.f) - F) / (1.f - pSpec);
    }

    return true;
}

OPTIX_RAYGEN_PROGRAM(image)() {
    const auto& data = optixLaunchParams;
    const Material& mat = data.material;
    auto index = optixGetLaunchIndex();
    auto size = optixGetLaunchDimensions();
    unsigned state = 1u + index.x + size.x * index.y;
    Vec3 color(0.f);
    Vec3 normalSum(0.f);
    const float pixelAngle = 2.f * length(data.camera.up) / size.y;
    int grid = int(ceilf(sqrtf(float(data.samples))));
    const float diffuseWeight = (1.f - mat.transmission) * (1.f - mat.metallic);
    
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
        float surfaceDepth = 1.e20f;
        bool hitParticle = false;
        bool terminated = false;
        for (int bounce = 0; bounce < 8; ++bounce) {
            SurfaceHit hit;
            owl::RayT<1, 2> ray(origin, direction, 1.e-5f, 1.e20f);
            owl::traceRay(data.world, ray, hit);
            if (!hit.found) {
                float t = 0.5f * (direction.y + 1.f);
                sampleColor = throughput * ((1.f - t) * Vec3(0.9f) + t * Vec3(0.45f, 0.65f, 0.95f));
                terminated = true;
                break;
            }

            if (bounce == 0) {
                surfaceDepth = hit.t;
                Vec3 camNormal(dot(hit.normal, normalize(data.camera.right)),
                    dot(hit.normal, normalize(data.camera.up)),
                    dot(hit.normal, normalize(data.camera.forward)));
                normalSum += camNormal;
            }

            // if (hit.fluid) {
            //     float light = 0.25f + 0.75f * fmaxf(0.f, dot(hit.normal, normalize(Vec3(1.f, 2.f, 1.f))));
            //     sampleColor = throughput * light * Vec3(0.2f, 0.5f, 0.9f);
            //     terminated = true;
            //     break;
            // }

            if (data.view != View::Path) { 
                float light = 0.25f + 0.75f * fmaxf(0.f, dot(hit.normal, normalize(Vec3(1.f, 2.f, 1.f))));
                sampleColor = light * hit.albedo;
                terminated = true;
                break;
            }

            if (hit.mesh) {
                // Obstacles have their own opaque color.
                throughput *= hit.albedo;
                origin = hit.position + 1.e-5f * hit.normal;
                direction = normalize(hit.normal + randomUnitVector(state));
                continue;
            }

            hitParticle = true;
            const Material& m = hit.fluid ? data.waterMaterial : mat;
            // Attenuate by the distance traveled through the particle.
            if (hit.inside) {
                throughput *= Vec3(expf(-m.absorption.x * hit.t), expf(-m.absorption.y * hit.t), expf(-m.absorption.z * hit.t));
            }

            BsdfSample s;
            if (!sampleMaterial(m, hit.albedo, hit.normal, -direction, hit.inside, state, s)) {
                terminated = true;
                break;
            }
            throughput *= s.weight;

            float side = s.refractive ? -1.f : 1.f;
            origin = hit.position + side * bsdfEpsilon * hit.normal;
            direction = s.dir;
        }
        if (!terminated) sampleColor = throughput * Vec3(0.35f) * (hitParticle ? diffuseWeight : 1.f);
        if (data.boundaries.walls)
            sampleColor = drawBoundaries(data.boundaries, data.camera.origin, cameraDirection,
                                         surfaceDepth, pixelAngle, sampleColor);
        color += sampleColor;
    }
    color /= float(data.samples);
    if (data.denoise && data.view == View::Path) { // write raw colors to noisy buffer
        int px = index.x + size.x * index.y;
        data.noisyPixels[px] = make_float4(color.x, color.y, color.z, 1.f);
        data.normal[px] = normalSum / float(data.samples);
        return;
    }
    color = Vec3(sqrtf(color.x), sqrtf(color.y), sqrtf(color.z));
    // write to image buffer
    data.pixels[index.x + size.x * index.y] = owl::make_rgba(color); // packed 8-bit pixels
}
