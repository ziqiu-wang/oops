#pragma once
#include "Types.h"
#include <string>
#include <vector>

namespace oops {
struct Triangle { uint32_t a, b, c; };
struct TriangleMesh {
    std::vector<Vec3> vertices;
    std::vector<Triangle> triangles;
};

enum class MeshShape { Plane, Box, Funnel, Bowl };

TriangleMesh loadObj(const std::string& path, float fitSize = 0.3f);

TriangleMesh makeShape(MeshShape shape, float opening);

TriangleMesh placeMesh(TriangleMesh mesh, Vec3 position, Vec3 rotationDegrees);

bool touchesMesh(const std::vector<TriangleMesh>& meshes, Vec3 p, float radius);

inline __both__ Vec3 closestPoint(Vec3 p, Vec3 a, Vec3 b, Vec3 c) {
    Vec3 ab = b - a, ac = c - a, ap = p - a;
    float d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0.f && d2 <= 0.f) return a;
    Vec3 bp = p - b;
    float d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0.f && d4 <= d3) return b;
    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.f && d1 >= 0.f && d3 <= 0.f) return a + d1 / (d1 - d3) * ab;
    Vec3 cp = p - c;
    float d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0.f && d5 <= d6) return c;
    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.f && d2 >= 0.f && d6 <= 0.f) return a + d2 / (d2 - d6) * ac;
    float va = d3 * d6 - d5 * d4;
    if (va <= 0.f && d4 - d3 >= 0.f && d5 - d6 >= 0.f) return b + (d4 - d3) / ((d4 - d3) + (d5 - d6)) * (c - b);
    float denom = 1.f / (va + vb + vc);
    return a + vb * denom * ab + vc * denom * ac;
}

}
