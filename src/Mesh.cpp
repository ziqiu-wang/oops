#include "Mesh.h"
#define TINYOBJLOADER_IMPLEMENTATION
#include <tiny_obj_loader.h>
#include <algorithm>
#include <stdexcept>
#include <cmath>

namespace oops {

namespace {
void triangle(TriangleMesh& m, Vec3 a, Vec3 b, Vec3 c) {
    uint32_t i = uint32_t(m.vertices.size());
    m.vertices.insert(m.vertices.end(), {a, b, c});
    m.triangles.push_back({i, i + 1, i + 2});
}
void quad(TriangleMesh& m, Vec3 a, Vec3 b, Vec3 c, Vec3 d) {
    triangle(m, a, b, c);
    triangle(m, a, c, d);
}
Vec3 ring(float radius, float y, float angle) { return Vec3(radius * std::cos(angle), y, radius * std::sin(angle)); }
}

TriangleMesh makeShape(MeshShape shape, float opening) {
    TriangleMesh m;
    const int n = 32;
    const float step = 6.2831853f / n;
    if (shape == MeshShape::Plane) {
        quad(m, Vec3(-0.5f, 0, -0.5f), Vec3(0.5f, 0, -0.5f), Vec3(0.5f, 0, 0.5f), Vec3(-0.5f, 0, 0.5f));
    } else if (shape == MeshShape::Box) {
        float b = -0.25f, t = 0.25f;
        quad(m, Vec3(-0.5f, b, -0.5f), Vec3(0.5f, b, -0.5f), Vec3(0.5f, b, 0.5f), Vec3(-0.5f, b, 0.5f));
        quad(m, Vec3(-0.5f, b, -0.5f), Vec3(0.5f, b, -0.5f), Vec3(0.5f, t, -0.5f), Vec3(-0.5f, t, -0.5f));
        quad(m, Vec3(-0.5f, b, 0.5f), Vec3(0.5f, b, 0.5f), Vec3(0.5f, t, 0.5f), Vec3(-0.5f, t, 0.5f));
        quad(m, Vec3(-0.5f, b, -0.5f), Vec3(-0.5f, b, 0.5f), Vec3(-0.5f, t, 0.5f), Vec3(-0.5f, t, -0.5f));
        quad(m, Vec3(0.5f, b, -0.5f), Vec3(0.5f, b, 0.5f), Vec3(0.5f, t, 0.5f), Vec3(0.5f, t, -0.5f));
    } else if (shape == MeshShape::Funnel) {
        float outlet = 0.5f * std::max(opening, 0.01f);
        for (int k = 0; k < n; ++k)
            quad(m, ring(0.5f, 0.3f, k * step), ring(0.5f, 0.3f, (k + 1) * step),
                 ring(outlet, -0.3f, (k + 1) * step), ring(outlet, -0.3f, k * step));
    } else {
        const int bands = 8;
        for (int i = 0; i < bands; ++i) {
            float p0 = 1.5707963f * i / bands, p1 = 1.5707963f * (i + 1) / bands;
            float r0 = 0.5f * std::cos(p0), r1 = 0.5f * std::cos(p1);
            float y0 = 0.25f - 0.5f * std::sin(p0), y1 = 0.25f - 0.5f * std::sin(p1);
            for (int k = 0; k < n; ++k) {
                if (i == bands - 1)
                    triangle(m, ring(r0, y0, k * step), ring(r0, y0, (k + 1) * step), Vec3(0.f, y1, 0.f));
                else
                    quad(m, ring(r0, y0, k * step), ring(r0, y0, (k + 1) * step), ring(r1, y1, (k + 1) * step),
                         ring(r1, y1, k * step));
            }
        }
    }
    return m;
}

TriangleMesh loadObj(const std::string& path, float fitSize) {
    tinyobj::ObjReaderConfig config;
    config.triangulate = true;
    tinyobj::ObjReader reader;
    if (!reader.ParseFromFile(path, config))
        throw std::runtime_error("Could not load " + path + ": " + reader.Error());

    TriangleMesh mesh;
    const auto& p = reader.GetAttrib().vertices;
    for (size_t i = 0; i + 2 < p.size(); i += 3) mesh.vertices.push_back(Vec3(p[i], p[i + 1], p[i + 2]));
    for (const auto& shape : reader.GetShapes())
        for (size_t i = 0; i + 2 < shape.mesh.indices.size(); i += 3)
            mesh.triangles.push_back({uint32_t(shape.mesh.indices[i].vertex_index),
                                      uint32_t(shape.mesh.indices[i + 1].vertex_index),
                                      uint32_t(shape.mesh.indices[i + 2].vertex_index)});
    if (mesh.triangles.empty()) throw std::runtime_error("No faces in " + path);

    Vec3 lo(1e30f), hi(-1e30f);
    for (const Vec3& v : mesh.vertices) {
        lo = Vec3(std::min(lo.x, v.x), std::min(lo.y, v.y), std::min(lo.z, v.z));
        hi = Vec3(std::max(hi.x, v.x), std::max(hi.y, v.y), std::max(hi.z, v.z));
    }
    Vec3 size = hi - lo;
    float largest = std::max(size.x, std::max(size.y, size.z));
    float scale = fitSize > 0.f && largest > 0.f ? fitSize / largest : 1.f;
    for (Vec3& v : mesh.vertices) v = (v - 0.5f * (lo + hi)) * scale;
    return mesh;
}

TriangleMesh placeMesh(TriangleMesh mesh, Vec3 position, Vec3 rotationDegrees) {
    Vec3 r = rotationDegrees * (3.14159265f / 180.f);
    for (Vec3& v : mesh.vertices) {
        v = Vec3(v.x, std::cos(r.x) * v.y - std::sin(r.x) * v.z, std::sin(r.x) * v.y + std::cos(r.x) * v.z);
        v = Vec3(std::cos(r.y) * v.x + std::sin(r.y) * v.z, v.y, -std::sin(r.y) * v.x + std::cos(r.y) * v.z);
        v = Vec3(std::cos(r.z) * v.x - std::sin(r.z) * v.y, std::sin(r.z) * v.x + std::cos(r.z) * v.y, v.z);
        v += position;
    }
    return mesh;
}

bool touchesMesh(const std::vector<TriangleMesh>& meshes, Vec3 p, float radius) {
    for (const auto& m : meshes)
        for (const auto& t : m.triangles) {
            Vec3 a = m.vertices[t.a], b = m.vertices[t.b], c = m.vertices[t.c];
            bool skip = false;
            for (int k = 0; k < 3; ++k)
                skip |= p[k] + radius < std::min({a[k], b[k], c[k]}) || p[k] - radius > std::max({a[k], b[k], c[k]});
            if (skip) continue;
            Vec3 d = p - closestPoint(p, a, b, c);
            if (dot(d, d) < radius * radius) return true;
        }
    return false;
}

}
