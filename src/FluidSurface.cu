#include "FluidSurface.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>

namespace oops {
namespace {

constexpr int blockSize = 256;

struct Grid {
    Vec3 origin;
    float cell;
    int nx, ny, nz;
    __device__ int at(int x, int y, int z) const { return (z * ny + y) * nx + x; }
    __device__ Vec3 point(int x, int y, int z) const { return origin + cell * Vec3(float(x), float(y), float(z)); }
};

int blocks(size_t count) { return int((count + blockSize - 1) / blockSize); }

__device__ int ordered(float f) {
    int i = __float_as_int(f);
    return i >= 0 ? i : i ^ 0x7fffffff;
}

float unordered(int i) {
    int bits = i >= 0 ? i : i ^ 0x7fffffff;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

__global__ void findBounds(const Particle* particles, int count, int* bounds) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    Vec3 p = particles[i].position;
    for (int a = 0; a < 3; ++a) {
        atomicMin(bounds + a, ordered(p[a]));
        atomicMax(bounds + 3 + a, ordered(p[a]));
    }
}

__global__ void splat(const Particle* particles, int count, Grid grid, float support, float* sums) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    Vec3 p = particles[i].position;
    Vec3 local = (p - grid.origin) / grid.cell;
    float reach = support / grid.cell;
    int x0 = max(0, int(ceilf(local.x - reach))), x1 = min(grid.nx - 1, int(floorf(local.x + reach)));
    int y0 = max(0, int(ceilf(local.y - reach))), y1 = min(grid.ny - 1, int(floorf(local.y + reach)));
    int z0 = max(0, int(ceilf(local.z - reach))), z1 = min(grid.nz - 1, int(floorf(local.z + reach)));
    float inverse = 1.f / (support * support);
    for (int z = z0; z <= z1; ++z)
        for (int y = y0; y <= y1; ++y)
            for (int x = x0; x <= x1; ++x) {
                Vec3 d = grid.point(x, y, z) - p;
                float s = 1.f - dot(d, d) * inverse;
                if (s <= 0.f) continue;
                float w = s * s * s;
                float* node = sums + 4 * size_t(grid.at(x, y, z));
                atomicAdd(node, w);
                atomicAdd(node + 1, w * p.x);
                atomicAdd(node + 2, w * p.y);
                atomicAdd(node + 3, w * p.z);
            }
}

__global__ void distanceField(const float* sums, Grid grid, float radius, float outside, float* field) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= grid.nx * grid.ny * grid.nz) return;
    const float* node = sums + 4 * size_t(n);
    if (node[0] < 1.e-6f) {
        field[n] = outside;
        return;
    }
    int x = n % grid.nx, y = (n / grid.nx) % grid.ny, z = n / (grid.nx * grid.ny);
    Vec3 center = Vec3(node[1], node[2], node[3]) / node[0];
    field[n] = fminf(length(grid.point(x, y, z) - center) - radius, outside);
}

__global__ void blur(const float* in, Grid grid, float* out) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= grid.nx * grid.ny * grid.nz) return;
    int x = n % grid.nx, y = (n / grid.nx) % grid.ny, z = n / (grid.nx * grid.ny);
    float sum = 2.f * in[n];
    sum += in[grid.at(max(x - 1, 0), y, z)] + in[grid.at(min(x + 1, grid.nx - 1), y, z)];
    sum += in[grid.at(x, max(y - 1, 0), z)] + in[grid.at(x, min(y + 1, grid.ny - 1), z)];
    sum += in[grid.at(x, y, max(z - 1, 0))] + in[grid.at(x, y, min(z + 1, grid.nz - 1))];
    out[n] = sum / 8.f;
}

__device__ Vec3 gradient(const float* field, Grid grid, int x, int y, int z) {
    return Vec3(field[grid.at(min(x + 1, grid.nx - 1), y, z)] - field[grid.at(max(x - 1, 0), y, z)],
                field[grid.at(x, min(y + 1, grid.ny - 1), z)] - field[grid.at(x, max(y - 1, 0), z)],
                field[grid.at(x, y, min(z + 1, grid.nz - 1))] - field[grid.at(x, y, max(z - 1, 0))]);
}

__global__ void triangulate(const float* field, Grid grid, Vec3* vertices, Vec3* normals,
                            unsigned* counter, unsigned capacity) {
    int cx = grid.nx - 1, cy = grid.ny - 1, cz = grid.nz - 1;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cx * cy * cz) return;
    int x = c % cx, y = (c / cx) % cy, z = c / (cx * cy);
    float v[8];
    int inside = 0;
    for (int k = 0; k < 8; ++k) {
        v[k] = field[grid.at(x + (k & 1), y + ((k >> 1) & 1), z + (k >> 2))];
        inside += v[k] < 0.f;
    }
    if (inside == 0 || inside == 8) return;
    Vec3 p[8], g[8];
    for (int k = 0; k < 8; ++k) {
        int px = x + (k & 1), py = y + ((k >> 1) & 1), pz = z + (k >> 2);
        p[k] = grid.point(px, py, pz);
        g[k] = gradient(field, grid, px, py, pz);
    }
    auto emit = [&](const int (&e)[3][2]) {
        unsigned slot = atomicAdd(counter, 1u);
        if (slot >= capacity) return;
        for (int k = 0; k < 3; ++k) {
            int a = e[k][0], b = e[k][1];
            float t = v[a] / (v[a] - v[b]);
            vertices[3 * slot + k] = p[a] + t * (p[b] - p[a]);
            Vec3 n = g[a] + t * (g[b] - g[a]);
            float len = length(n);
            normals[3 * slot + k] = len > 0.f ? n / len : Vec3(0.f, 1.f, 0.f);
        }
    };
    const int perms[6][2] = {{0, 1}, {0, 2}, {1, 0}, {1, 2}, {2, 0}, {2, 1}};
    for (const auto& perm : perms) {
        int q[4] = {0, 1 << perm[0], (1 << perm[0]) | (1 << perm[1]), 7};
        int in[4], out[4], ni = 0, no = 0;
        for (int k = 0; k < 4; ++k) {
            if (v[q[k]] < 0.f) in[ni++] = q[k];
            else out[no++] = q[k];
        }
        if (ni == 1) {
            int e[3][2] = {{in[0], out[0]}, {in[0], out[1]}, {in[0], out[2]}};
            emit(e);
        } else if (ni == 3) {
            int e[3][2] = {{out[0], in[0]}, {out[0], in[1]}, {out[0], in[2]}};
            emit(e);
        } else if (ni == 2) {
            int e0[3][2] = {{in[0], out[0]}, {in[0], out[1]}, {in[1], out[1]}};
            int e1[3][2] = {{in[0], out[0]}, {in[1], out[1]}, {in[1], out[0]}};
            emit(e0);
            emit(e1);
        }
    }
}

}

int FluidSurface::build(const Particle* particles, int count, float spacing, const Water& water) {
    triangles_ = 0;
    if (count == 0 || !(spacing > 0.f)) return 0;
    float support = water.smoothing * spacing, radius = water.thickness * spacing;
    bounds_.upload({INT_MAX, INT_MAX, INT_MAX, INT_MIN, INT_MIN, INT_MIN});
    findBounds<<<blocks(count), blockSize>>>(particles, count, bounds_.data());
    auto b = bounds_.download();
    float pad = support + radius + 2.f * spacing;
    Vec3 lo(unordered(b[0]) - pad, unordered(b[1]) - pad, unordered(b[2]) - pad);
    Vec3 hi(unordered(b[3]) + pad, unordered(b[4]) + pad, unordered(b[5]) + pad);
    Vec3 extent = hi - lo;
    Grid grid{lo, std::max(extent.x, std::max(extent.y, extent.z)) / std::max(water.resolution, 8), 0, 0, 0};
    size_t nodes = 0;
    for (;;) {
        grid.nx = int(std::ceil(extent.x / grid.cell)) + 1;
        grid.ny = int(std::ceil(extent.y / grid.cell)) + 1;
        grid.nz = int(std::ceil(extent.z / grid.cell)) + 1;
        nodes = size_t(grid.nx) * grid.ny * grid.nz;
        if (nodes <= (size_t(8) << 20)) break;
        grid.cell *= 1.1f;
    }
    if (sums_.size() < 4 * nodes) sums_.resize(4 * nodes);
    if (field_.size() < nodes) field_.resize(nodes), scratch_.resize(nodes);
    cudaCheck(cudaMemset(sums_.data(), 0, 4 * nodes * sizeof(float)));
    splat<<<blocks(count), blockSize>>>(particles, count, grid, support, sums_.data());
    distanceField<<<blocks(nodes), blockSize>>>(sums_.data(), grid, radius, support, field_.data());
    for (int pass = 0; pass < water.blur; ++pass) {
        blur<<<blocks(nodes), blockSize>>>(field_.data(), grid, scratch_.data());
        field_.swap(scratch_);
    }
    
    size_t cells = size_t(grid.nx - 1) * (grid.ny - 1) * (grid.nz - 1);
    if (vertices_.size() == 0) vertices_.resize(3 * 262144), normals_.resize(3 * 262144);
    for (;;) {
        unsigned capacity = unsigned(vertices_.size() / 3);
        counter_.clear();
        triangulate<<<blocks(cells), blockSize>>>(field_.data(), grid, vertices_.data(), normals_.data(),
                                                 counter_.data(), capacity);
        cudaCheck(cudaGetLastError());
        unsigned produced = counter_.download()[0];
        if (produced <= capacity) {
            triangles_ = int(produced);
            return triangles_;
        }
        size_t grown = 3 * size_t(produced + produced / 4);
        vertices_.resize(grown);
        normals_.resize(grown);
    }
}

}