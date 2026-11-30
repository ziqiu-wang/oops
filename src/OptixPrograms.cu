#include "GpuData.h"
#include "Granular.h"
#include <owl/owl_device.h>
#include <optix_device.h>

using namespace oops;

DECLARE_OPTIX_LAUNCH_PARAMS(LaunchData)

OPTIX_BOUNDS_PROGRAM(proxyBounds)(const void* data, owl::box3f& bounds, int id) {
    Particle p = static_cast<const GeometryData*>(data)->particles[id];
    Vec3 lower = p.position - 2.f * p.radius;
    Vec3 upper = p.position + 2.f * p.radius;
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

    if (data.settings.strictUpstream) {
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
            data.contacts[slot] = i < j ? Contact{i, j} : Contact{j, i};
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
    unsigned id = 0; // particle that was hit (useful if want to vary material for diff particles)
};

OPTIX_INTERSECT_PROGRAM(sphere)() { // did ray intersect with sphere 
    unsigned id = optixGetPrimitiveIndex();
    const Particle& p = optixLaunchParams.particles[id];
    Vec3 origin = optixGetObjectRayOrigin();
    Vec3 direction = optixGetObjectRayDirection();
    Vec3 offset = origin - p.position;
    float a = dot(direction, direction);
    float b = dot(offset, direction);
    float c = dot(offset, offset) - p.radius * p.radius;
    float discriminant = b * b - a * c;
    if (discriminant < 0.f) return; // sphere missed entirely 
    float root = sqrtf(discriminant);
    float t = (-b - root) / a; // test entry point 
    if (t <= optixGetRayTmin()) t = (-b + root) / a; // test exit point if ray started inside 
    if (t > optixGetRayTmin() && t < optixGetRayTmax()) optixReportIntersection(t, 0); // keep intersection if valid & closer
}

OPTIX_CLOSEST_HIT_PROGRAM(surface)() { // populate info about intersection 
    auto& hit = owl::getPRD<SurfaceHit>();
    unsigned id = optixGetPrimitiveIndex();
    const Particle& p = optixLaunchParams.particles[id];
    Vec3 direction = optixGetWorldRayDirection();
    hit.t = optixGetRayTmax();
    hit.id = id;
    hit.position = Vec3(optixGetWorldRayOrigin()) + optixGetRayTmax() * direction; // reconstruct intersection 
    // construct normal at intersection 
    Vec3 outward = normalize(hit.position - p.position);
    hit.inside = dot(outward, direction) > 0.f;
    hit.normal = hit.inside ? -outward : outward;
    // if (dot(hit.normal, direction) > 0.f) hit.normal = -hit.normal;
    // color from material instead
    const Material& m = optixLaunchParams.material;
    float shade = float((id * 2654435761u) >> 24) / 255.f; // varying shades of set base color
    // hit.albedo = m.baseColor + 0.2f * shade;
    hit.albedo = m.baseColor * (1.f + m.tintStrength * 0.6f * (shade - 0.5f));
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

struct BsdfSample { Vec3 dir, weight; bool refractive; };

// GGX sampling 
// each microfacent has normal h; roughness controls hwo much h scatters around true normal n
// in tangent space (local frame where n = z axis) 

__device__ void toTangent(Vec3 n, Vec3& t, Vec3& b) {
    Vec3 notNormal;
    if (fabsf(n.x) < SQRT_OF_ONE_THIRD) {
        notNormal = Vec3(1.f, 0.f, 0.f);
    }
    else if (fabsf(n.y) < SQRT_OF_ONE_THIRD) {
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

    float phi = TWO_PI * u2;

    return Vec3(sinT * cosf(phi), sinT * sinf(phi), cosT);
}

__device__ bool sampleMaterial(const Material& m, Vec3 baseColor, Vec3 n, Vec3 view, bool inside, unsigned& rng, BsdfSample& out) {
    out.refractive = false;

    // tangent frame
    Vec3 t, b;
    toTangent(n, t, b);
    Vec3 v(dot(view, t), dot(view, b), dot(view, n)); // view in tangent space
    if (v.z < EPSILON) return false; // hitting backside

    // microfacet normal
    float alpha = fmaxf(m.roughness * m.roughness, EPSILON); /// perceptual roughness
    Vec3 mn = sampleGGXNorm(alpha, randomFloat(rng), randomFloat(rng));
    float VoM = dot(v, mn);
    if (VoM <= EPSILON || mn.z <= EPSILON) return false; // facet faces away
    Vec3 mw = mn.x * t + mn.y * b + mn.z * n; // world space microfacet normal

    // shadowing/masking factor 
    float common = VoM / (v.z * mn.z);

    // lobe selection 
    float pGlass = m.transmission * (1.f - m.metallic);
    bool glass = inside || randomFloat(rng) < pGlass; // can only get inside if glass material
    // may want to render a smaller sphere to prevent issues from overlapping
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
        out.weight = Vec3(G * common); // surviving energy 
        return true;
    }

    // opaque
    float r0d = (m.ior - 1.f) / (m.ior + 1.f); // base reflectance of dieletric
    r0d *= r0d;
    // metal base reflectance is just base color itself
    Vec3 r0 = (1.f - m.metallic) * Vec3(r0d) + m.metallic * baseColor; // base reflectance
    Vec3 F = opaqueFres(r0, VoM);

    float fresLum = dot(F, Vec3(0.2126f, 0.7152f, 0.0722f)); // luminance of F
    float pSpec = m.metallic >= 1.f ? 1.f : fminf(fmaxf(pSpec, 0.05f), 0.95f); // probability of choosing specular lobe
    
    if (randomFloat(rng) < pSpec) { // specular lobe
        out.dir = 2.f * VoM * mw - view;
        float RoN = dot(out.dir, n);
        if (RoN <= EPSILON) return false;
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
    int grid = int(ceilf(sqrtf(float(data.samples))));
    const float tuneAmbient = (1.f - mat.transmission) * (1.f - mat.metallic); // shouldn't have ambient fallback for non-diffuse surfaces
    // make sure to up # max bounces to test transmissive materials 
    for (int sample = 0; sample < data.samples; ++sample) {
        float sx = data.view == View::Path ? randomFloat(state) : (sample % grid + 0.5f) / grid;
        float sy = data.view == View::Path ? randomFloat(state) : (sample / grid + 0.5f) / grid;
        float x = (2.f * (index.x + sx) / size.x - 1.f) * float(size.x) / size.y;
        float y = 1.f - 2.f * (index.y + sy) / size.y;
        Vec3 origin = data.camera.origin;
        Vec3 direction = normalize(data.camera.forward + x * data.camera.right + y * data.camera.up);
        Vec3 throughput(1.f);
        bool terminated = false;
        for (int bounce = 0; bounce < 8; ++bounce) {
            SurfaceHit hit;
            owl::RayT<1, 2> ray(origin, direction, 1.e-5f, 1.e20f);
            owl::traceRay(data.world, ray, hit);
            if (!hit.found) {
                float t = 0.5f * (direction.y + 1.f);
                color += throughput * ((1.f - t) * Vec3(0.9f) + t * Vec3(0.45f, 0.65f, 0.95f));
                terminated = true;
                break;
            }
            if (data.view != View::Path) {
                float light = 0.25f + 0.75f * fmaxf(0.f, dot(hit.normal, normalize(Vec3(1.f, 2.f, 1.f))));
                color += light * hit.albedo;
                terminated = true;
                break;
            }

            // Beer-Lambert absorption computed w/ dist travelled inside a sphere
            if (hit.inside) {
                throughput *= Vec3(expf(-mat.absorption.x * hit.t), expf(-mat.absorption.y * hit.t), expf(-mat.absorption.z * hit.t));
            }

            // sample based on material
            BsdfSample s;
            if (!sampleMaterial(mat, hit.albedo, hit.normal, -direction, hit.inside, state, s)) {
                terminated = true;
                break;
            }
            throughput *= s.weight;

            float side = s.refractive ? -1.f : 1.f;
            origin = hit.position + side * EPSILON * hit.normal; // nudge the ray
            direction = s.dir;

            //throughput *= hit.albedo;
            //origin = hit.position + 1.e-5f * hit.normal;
            //direction = normalize(hit.normal + randomUnitVector(state))
        }
        if (!terminated) color += throughput * Vec3(0.35f) * tuneAmbient;
    }
    color /= float(data.samples);
    color = Vec3(sqrtf(color.x), sqrtf(color.y), sqrtf(color.z));
    data.pixels[index.x + size.x * index.y] = owl::make_rgba(color);
}
