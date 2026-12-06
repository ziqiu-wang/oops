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
void gravelCoupling() {
    auto s = fluidSettings();
    s.fluid.dt = 0.002f;
    Particle water{Vec3(0.377f, 0.5f, 0.5f), 0.02f, Vec3(10.f, 0.f, 0.f), 0.125f};
    Particle grain{Vec3(0.45f, 0.5f, 0.5f), 0.05f, Vec3(0.f), 1.f};
    Simulation scene({water}, s);
    scene.setGravel({grain}, false);
    scene.step();
    auto liquid = scene.particles().front();
    auto solid = scene.gravelParticles().front();
    Vec3 momentum = water.mass * water.velocity;
    float kinetic = water.mass * dot(water.velocity, water.velocity);
    require(length(liquid.mass * liquid.velocity + solid.mass * solid.velocity - momentum) < 1.e-4f,
            "fluid-grain impact conserves linear momentum");
    require(solid.velocity.x > 0.f && length(liquid.velocity - solid.velocity) < 1.e-3f,
            "head-on impact transfers momentum and removes closing velocity");
    require(liquid.mass * dot(liquid.velocity, liquid.velocity) + solid.mass * dot(solid.velocity, solid.velocity) <= kinetic,
            "water-grain impulse adds no kinetic energy");
    require(fabsf(length(liquid.position - solid.position) - 1.2f * grain.radius) < 1.e-5f,
            "water stops at the capped grain clearance");

    // The particle's end point would be beyond the far side without a swept query.
    water.velocity.x = 100.f;
    scene.upload({water});
    scene.setGravel({grain}, true);
    scene.step();
    liquid = scene.particles().front();
    solid = scene.gravelParticles().front();
    require(liquid.position.x < grain.position.x - grain.radius && fabsf(liquid.velocity.x) < 1.e-3f,
            "fast fluid cannot tunnel through a locked grain");
    require(length(solid.position - grain.position) == 0.f && length(solid.velocity) == 0.f,
            "locked gravel is stationary");

    // A moving grain can also cross the original position of a stationary fluid sample.
    water.position.x = 0.52f;
    water.velocity.x = 0.f;
    grain.velocity.x = 100.f;
    scene.upload({water});
    scene.setGravel({grain}, false);
    scene.step();
    liquid = scene.particles().front();
    solid = scene.gravelParticles().front();
    require(liquid.position.x > solid.position.x + grain.radius && liquid.velocity.x > 0.f,
            "relative sweep catches fast gravel moving into the fluid");

    scene.view = View::Preview;
    auto image = scene.render(160, 120, 1);
    auto plane = placeMesh(makeShape(MeshShape::Plane, 0.f), Vec3(0.5f, 0.3f, 0.5f), Vec3(0.f));
    scene.setMeshes({plane});
    require(image != scene.render(160, 120, 1), "mesh renders alongside fluid and gravel");
    scene.setMeshes({});
    require(image == scene.render(160, 120, 1), "removing the mesh restores the mixed scene");
    scene.setGravel({}, false);
    require(!scene.hasGravel() && scene.gravelParticles().empty() && image != scene.render(160, 120, 1),
            "separate gravel geometry is rendered and can be removed");

    // Finish inside the old fluid-sized shell, but outside the capped shell of the small grain.
    water = drop(0.423f, 0.5f, 5.f);
    grain.radius = 0.01f;
    grain.velocity = Vec3(0.f);
    scene.upload({water});
    scene.setGravel({grain}, true);
    scene.step();
    liquid = scene.particles().front();
    require(fabsf(liquid.position.x - (water.position.x + s.fluid.dt * water.velocity.x)) < 1.e-5f &&
            length(liquid.velocity - water.velocity) < 1.e-3f,
            "small grains leave room for water outside the capped clearance");
}
} // namespace

int main(int argc, char** argv) {
    try {
        std::string suite = argc > 1 ? argv[1] : "all";
        if (suite == "all" || suite == "neighbors") neighborCache();
        if (suite == "all" || suite == "compression") compression();
        if (suite == "all" || suite == "smoothing") smoothing();
        if (suite == "all" || suite == "startup") separationAndStartup();
        if (suite == "all" || suite == "coupling") gravelCoupling();
        require(suite == "all" || suite == "neighbors" || suite == "compression" || suite == "smoothing"
                || suite == "startup" || suite == "coupling", "expected neighbors, compression, smoothing, startup or coupling");
        std::cout << "PASS fluid tests (" << suite << ")\n";
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
