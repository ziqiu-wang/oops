#include "Simulation.h"
#include "Scene.h"
#include <cmath>
#include <iostream>

using namespace oops;

namespace {
void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

Settings fluidSettings() {
    Settings s;
    s.physics = Physics::Fluid;
    s.walls = 0;
    s.gravity = Vec3(0.f);
    s.fluid.spacing = 0.05f;
    s.fluid.smoothing = 0.f;
    s.fluid.dt = 1.f / 256.f;
    return s;
}

Particle drop(float x, float y, float speed) {
    return {Vec3(x, y, 0.5f), 0.02f, Vec3(speed, 0.f, 0.f), 0.125f};
}

void neighborCache() {
    auto s = fluidSettings();
    // At first the pair is outside both the 0.10 support and the 0.12 candidate radius.
    // It closes the gap by 0.00195 per step, and eventually both particles move 0.01.
    std::vector<Particle> initial{drop(0.3f, 0.5f, 0.25f), drop(0.421f, 0.5f, -0.25f)};
    Simulation cached(initial, s, Response::Contacts, 1);
    require(cached.validateFluidNeighbors(), "initial excluded pair matches CPU oracle");
    auto cachedBuilds = cached.diagnostics().neighborBuilds;
    for (int step = 0; step < 5; ++step) cached.step();
    require(cached.diagnostics().neighborBuilds == cachedBuilds, "reuse while outside the margin threshold");
    for (int step = 0; step < 9; ++step) cached.step();
    auto stats = cached.diagnostics();
    require(stats.neighborBuilds > cachedBuilds, "cumulative movement triggers refresh");
    require(stats.meanFluidNeighbors == 1.f && cached.validateFluidNeighbors(), "approaching pair is found in both directions");

    auto cachedState = cached.particles();
    cached.settings.fluid.neighborSkin = 0.f;
    cached.upload(initial);
    for (int step = 0; step < 14; ++step) cached.step();
    auto freshState = cached.particles();
    require(length(cachedState[0].position - freshState[0].position) < 1.e-6f, "cache agrees with fresh queries");
    require(cached.diagnostics().neighborBuilds > stats.neighborBuilds, "cache saves actual searches");
}

void compression() {
    auto s = fluidSettings();
    s.walls = 63;
    auto initial = makeFluidScene(216, false, s);
    // Increase the mass consistently to impose an initially compressed block.
    for (auto& p : initial) p.mass *= 1.15f;
    s.fluid.iterations = 1;
    Simulation one(initial, s, Response::Contacts, 1);
    require(one.validateFluidNeighbors(), "directed neighbors and buffer growth match CPU oracle");
    one.step();
    s.fluid.iterations = 8;
    Simulation eight(initial, s);
    eight.step();
    require(eight.diagnostics().meanCompression < one.diagnostics().meanCompression,
            "more Jacobi iterations relieve bulk compression");
    require(eight.validateFluidNeighbors(), "neighbor cache is complete after corrections");
    for (auto p : eight.particles()) {
        for (int axis = 0; axis < 3; ++axis)
            require(p.position[axis] >= 0.025f && p.position[axis] <= 0.975f, "fluid remains inside walls");
    }
    eight.upload(initial);
    require(eight.steps == 0 && eight.diagnostics().neighborBuilds == 0, "reset clears fluid cache");
    eight.settings.physics = Physics::History;
    eight.upload(initial);
    eight.step();
    require(eight.wallStates().size() == 6 * initial.size(), "fluid-to-granular reset restores contact state");
}

void smoothing() {
    auto s = fluidSettings();
    s.fluid.smoothing = 0.5f;
    std::vector<Particle> initial{drop(0.3f, 0.5f, 1.f), drop(0.36f, 0.5f, -1.f)};
    Simulation pair(initial, s);
    pair.step();
    auto state = pair.particles();
    FluidKernel kernel(0.1f);
    float volume = 0.000125f / kernel.latticeDensityRatio();
    float weight = volume * kernel.weight(state[0].position - state[1].position);
    require(std::abs(state[0].velocity.x - (1.f - weight)) < 1.e-5f, "symmetric XSPH velocity update");
    require(std::abs(state[0].velocity.x + state[1].velocity.x) < 1.e-5f, "XSPH preserves pair momentum");

    s.walls = 4;
    s.gravity = Vec3(0.f, -9.81f, 0.f);
    std::vector<Particle> atFloor{drop(1.5f, 0.025f, 1.f)};
    Simulation slip(atFloor, s);
    slip.step();
    require(std::abs(slip.particles()[0].velocity.x - 1.f) < 1.e-6f, "wall drag defaults to zero");
    s.fluid.wallSmoothing = 0.5f;
    Simulation drag(atFloor, s);
    drag.step();
    auto floorParticle = drag.particles()[0];
    require(floorParticle.velocity.x > 0.f && floorParticle.velocity.x < 0.9f, "infinite floor slows tangential motion");
    require(floorParticle.position.y == 0.025f && floorParticle.velocity.y == 0.f, "floor blocks normal motion");
    Simulation high({drop(1.5f, 0.5f, 1.f)}, s);
    high.step();
    require(std::abs(high.particles()[0].velocity.x - 1.f) < 1.e-6f, "no drag away from the floor");
}

void separationAndStartup() {
    auto s = fluidSettings();
    std::vector<Particle> initial{drop(0.3f, 0.5f, 0.f), drop(0.3f, 0.5f, 0.f)};
    Simulation pair(initial, s);
    pair.step();
    auto separated = pair.particles();
    require(length(separated[0].position - separated[1].position) > 0.03f,
            "coincident particles separate even in a dilute fluid");
    require(pair.diagnostics().maximumSpeed < 1.e-4f, "separating resting samples adds no momentum");

    pair.upload({drop(0.3f, 0.5f, 0.25f), drop(0.336f, 0.5f, -0.25f)});
    pair.step();
    require(pair.diagnostics().maximumSpeed < 1.e-3f, "short-range contact stops closing motion without bouncing");

    s.walls = 63;
    s.fluid.spacing = 0.f;
    auto block = makeFluidScene(1024, false, s);
    Simulation dam(block, s);
    for (float dt : {0.004f, 0.0001f}) {
        dam.settings.fluid.dt = dt;
        dam.upload(block);
        dam.step();
        require(dam.diagnostics().maximumSpeed < 0.01f, "dam block starts at rest with gravity off");
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        std::string suite = argc > 1 ? argv[1] : "all";
        if (suite == "all" || suite == "neighbors") neighborCache();
        if (suite == "all" || suite == "compression") compression();
        if (suite == "all" || suite == "smoothing") smoothing();
        if (suite == "all" || suite == "startup") separationAndStartup();
        require(suite == "all" || suite == "neighbors" || suite == "compression" || suite == "smoothing" || suite == "startup",
                "expected neighbors, compression, smoothing or startup");
        std::cout << "PASS fluid tests (" << suite << ")\n";
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
