#include "Scene.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>

namespace oops {

std::vector<Particle> makeScene(int count, const std::string& kind, unsigned seed) {
    std::mt19937 random(seed);
    std::uniform_real_distribution<float> uniform(0.f, 1.f);
    int side = int(std::ceil(std::cbrt(double(count))));
    float cell = 0.7f / side;
    if (kind == "column") {
        side = int(std::ceil(std::cbrt(double(count) / 3.)));
        cell = 0.26f / side;
    }
    std::vector<Particle> particles(count);
    for (int i = 0; i < count; ++i) {
        Vec3 grid(float(i % side), float((i / side) % side), float(i / (side * side)));
        Vec3 jitter(uniform(random) - 0.5f, uniform(random) - 0.5f, uniform(random) - 0.5f);
        auto& p = particles[i];
        p.position = Vec3(0.15f, 0.25f, 0.15f) + cell * (grid + Vec3(0.5f) + 0.15f * jitter);
        if (kind == "column") {
            grid = Vec3(float(i % side), float(i / (side * side)), float((i / side) % side));
            p.position = Vec3(0.37f, 0.005f, 0.37f) + cell * (grid + Vec3(0.5f) + 0.03f * jitter);
        }
        p.radius = cell * (kind == "mixed" ? 0.15f + 0.45f * uniform(random) : 0.4f);
        if (kind == "column") p.radius = cell * 0.46f;
        if (kind == "clustered") p.position = Vec3(0.5f) + 0.5f * (p.position - Vec3(0.5f));
        p.mass = 2500.f * (4.f / 3.f) * 3.14159265358979323846f
            * p.radius * p.radius * p.radius;
    }
    return particles;
}

std::vector<Particle> loadScene(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("Could not open scene: " + path);
    std::vector<Particle> particles;
    std::string line;
    while (std::getline(file, line)) {
        if (line.find_first_not_of(" \t\r") == std::string::npos || line[0] == '#') continue;
        Particle p;
        std::istringstream row(line);
        if (!(row >> p.position.x >> p.position.y >> p.position.z >> p.radius >> p.mass)
            || p.radius <= 0.f || p.mass <= 0.f)
            throw std::runtime_error("Expected: x y z radius mass [vx vy vz] in " + path);
        if (row >> p.velocity.x) {
            if (!(row >> p.velocity.y >> p.velocity.z))
                throw std::runtime_error("Velocity needs three components in " + path);
        }
        particles.push_back(p);
    }
    return particles;
}

std::vector<Particle> makeFluidScene(int count, bool pool, const Settings& settings) {
    int side = std::min(count, int(std::ceil(std::cbrt(double(count) * (pool ? 4. : 1.)))));
    int layers = 1 + (count - 1) / (side * side);
    float width = settings.boxWidth > 0.f ? settings.boxWidth : 1.f;
    float spacing = settings.fluid.spacing;
    if (!(spacing >= 0.f && std::isfinite(spacing)))
        throw std::runtime_error("Enter a nonnegative fluid spacing. Zero uses automatic spacing.");
    if (spacing == 0.f)
        spacing = width * std::min(0.04f, (pool ? 0.8f : 0.46f) / std::max(side, layers));
    if (settings.boxWidth > 0.f && settings.walls == 63
        && (spacing >= width || spacing * std::max(side, layers) > width))
        throw std::runtime_error("Fluid spacing and count do not fit inside the box.");

    float centered = 0.5f * (width - side * spacing);
    Vec3 origin(pool ? centered : 0.f, 0.f, centered);
    float mass = settings.fluid.restDensity * spacing * spacing * spacing;
    if (!(mass > 0.f && std::isfinite(mass)))
        throw std::runtime_error("Fluid spacing and density must give a finite positive particle mass.");
    std::vector<Particle> particles;
    particles.reserve(count);
    for (int i = 0; i < count; ++i) {
        Vec3 cell(float(i % side), float(i / (side * side)), float((i / side) % side));
        particles.push_back({origin + spacing * (cell + Vec3(0.5f)), 0.33f * spacing, Vec3(0.f), mass});
    }
    return particles;
}

std::vector<Particle> makeDamBreakGravel(const std::vector<Particle>& fluid, int count, const Settings& settings,
                                       float radius) {
    if (count < 1) return {};
    if (!(radius >= 0.f && std::isfinite(radius)))
        throw std::runtime_error("Enter a nonnegative grain radius. Zero uses automatic sizing.");
    float width = settings.boxWidth > 0.f ? settings.boxWidth : 1.f;
    float spacing = settings.fluid.spacing > 0.f ? settings.fluid.spacing
                                                 : std::cbrt(fluid.front().mass / settings.fluid.restDensity);
    if (radius == 0.f) radius = std::min(0.035f * width, 1.2f * spacing);
    float pitch = 2.02f * radius;
    float front = 0.f;
    for (const auto& particle : fluid) front = std::max(front, particle.position.x);
    float firstX = front + radius + 0.75f * spacing;

    int columns = std::min(6, count);
    int rows = std::min(4, (count + columns - 1) / columns);
    int base = columns * rows;
    float firstZ = 0.5f * width - 0.5f * (columns - 1) * pitch;
    if (firstX + (rows - 1) * pitch + radius >= width)
        throw std::runtime_error("Leave room beyond the water column. Reduce the grain radius, fluid spacing, or fluid particle count.");
    if (firstZ < radius)
        throw std::runtime_error("The gravel pile is too wide for the box. Reduce the grain radius.");
    if (2.f * radius + 0.0002f * width + ((count - 1) / base) * pitch >= width)
        throw std::runtime_error("The gravel pile is too tall for the box. Reduce the grain count or radius.");
    float mass = 2500.f * 4.188790205f * radius * radius * radius;
    if (!(mass > 0.f && std::isfinite(mass)))
        throw std::runtime_error("The grain radius must give a finite positive mass.");
    std::vector<Particle> grains;
    grains.reserve(count);
    for (int i = 0; i < count; ++i) {
        int slot = i % base;
        int row = slot / columns, column = slot % columns;
        Vec3 position(firstX + row * pitch, radius + 0.0002f * width + (i / base) * pitch, firstZ + column * pitch);
        grains.push_back({position, radius, Vec3(0.f), mass});
    }
    return grains;
}

void saveScene(const std::string& path, const std::vector<Particle>& particles) {
    std::ofstream file(path);
    if (!file) throw std::runtime_error("Could not write scene: " + path);
    file << std::setprecision(9);
    for (const auto& p : particles)
        file << p.position.x << ' ' << p.position.y << ' ' << p.position.z << ' '
             << p.radius << ' ' << p.mass << ' ' << p.velocity.x << ' '
             << p.velocity.y << ' ' << p.velocity.z << '\n';
}

namespace {
uint32_t expandBits(uint32_t value) {
    value = (value * 0x00010001u) & 0xFF0000FFu;
    value = (value * 0x00000101u) & 0x0F00F00Fu;
    value = (value * 0x00000011u) & 0xC30C30C3u;
    return (value * 0x00000005u) & 0x49249249u;
}
uint32_t mortonKey(Vec3 position) {
    uint32_t axis[3];
    for (int i = 0; i < 3; ++i)
        axis[i] = expandBits(uint32_t(std::clamp(position[i] * 1024.f, 0.f, 1023.f)));
    return 4 * axis[0] + 2 * axis[1] + axis[2];
}
}

void mortonSort(std::vector<Particle>& particles) {
    std::vector<size_t> order(particles.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        uint32_t ka = mortonKey(particles[a].position), kb = mortonKey(particles[b].position);
        return ka != kb ? ka > kb : a > b;
    });
    auto original = particles;
    for (size_t i = 0; i < order.size(); ++i) particles[i] = original[order[i]];
}

void saveSnapshot(const std::string& path, const std::vector<Particle>& particles,
                  const std::vector<Vec3>& forces, const std::vector<Contact>& contacts) {
    std::ofstream file(path);
    if (!file) throw std::runtime_error("Could not write snapshot: " + path);
    file << "id,x,y,z,radius,mass,vx,vy,vz,fx,fy,fz\n" << std::setprecision(9);
    for (size_t i = 0; i < particles.size(); ++i) {
        const auto& p = particles[i];
        const auto& f = forces[i];
        file << i << ',' << p.position.x << ',' << p.position.y << ',' << p.position.z
             << ',' << p.radius << ',' << p.mass << ',' << p.velocity.x << ','
             << p.velocity.y << ',' << p.velocity.z << ',' << f.x << ',' << f.y << ',' << f.z << '\n';
    }
    std::ofstream pairs(path + ".pairs");
    for (auto c : contacts) pairs << c.a << ' ' << c.b << '\n';
}

} // namespace oops
