#include "Reference.h"
#include "Scene.h"
#include "Simulation.h"
#include <iostream>

using namespace oops;

namespace {

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void granularPairs() {
    std::vector<Particle> initial{
        {Vec3(-0.25f, 0.f, 0.f), 0.125f, Vec3(0.f, 0.2f, 0.f)},
        {Vec3(0.f), 0.25f},
        {Vec3(0.375f, 0.f, 0.f), 0.125f},
        {Vec3(0.f, -0.125f, 0.f), 0.0625f},
        {Vec3(0.f, 0.f, 4.f), 0.125f},
    };
    Settings settings;
    settings.physics = Physics::History;
    settings.boxWidth = 0.f;
    settings.rollingResistance = true;
    for (bool strict : {false, true}) {
        settings.strictUpstream = strict;
        Simulation optix(initial, settings);
        Simulation grid(initial, settings, Response::Contacts, 0, NeighborSearch::Grid);
        auto expected = referenceContacts(initial, strict);
        require(grid.contacts() == expected && optix.contacts() == expected, "granular pairs differ from CPU");
        for (int step = 0; step < 16; ++step) {
            if (step == 4 || step == 10) {
                auto before = optix.contactStates();
                optix.setNeighborSearch(step == 4 ? NeighborSearch::Grid : NeighborSearch::Optix);
                auto after = optix.contactStates();
                require(optix.steps == step && before.size() == after.size(), "backend switch resets granular state");
                for (size_t i = 0; i < before.size(); ++i) {
                    require(before[i].key == after[i].key
                            && length(before[i].state.displacement - after[i].state.displacement) == 0.f
                            && length(before[i].state.rollingDisplacement - after[i].state.rollingDisplacement) == 0.f,
                            "backend switch resets friction history");
                }
                require(optix.contacts() == referenceContacts(optix.particles(), strict),
                        "switch leaves the active contact index stale");
            }
            optix.step();
            grid.step();
        }
        auto a = optix.particles();
        auto b = grid.particles();
        for (size_t i = 0; i < a.size(); ++i) {
            require(length(a[i].position - b[i].position) < 1.e-6f, "granular positions differ");
            require(length(a[i].velocity - b[i].velocity) < 1.e-4f, "granular velocities differ");
        }
    }
}

void fluidNeighbors() {
    Settings settings;
    settings.physics = Physics::Fluid;
    settings.fluid.neighborSkin = 0.4f;
    auto initial = makeFluidScene(216, false, settings);
    Simulation optix(initial, settings);
    Simulation grid(initial, settings, Response::Contacts, 0, NeighborSearch::Grid);
    require(grid.validateFluidNeighbors() && optix.validateFluidNeighbors(), "initial fluid neighbors differ from CPU");
    for (int step = 0; step < 48; ++step) {
        optix.step();
        grid.step();
        require(grid.validateFluidNeighbors(), "grid lost a fluid neighbor");
    }
    require(optix.validateFluidNeighbors(), "OptiX lost a fluid neighbor");
    require(grid.diagnostics().neighborBuilds == optix.diagnostics().neighborBuilds, "fluid refresh counts differ");
    auto a = optix.particles();
    auto b = grid.particles();
    for (size_t i = 0; i < a.size(); ++i) {
        require(length(a[i].position - b[i].position) < 1.e-6f, "fluid positions differ");
        require(length(a[i].velocity - b[i].velocity) < 1.e-4f, "fluid velocities differ");
    }
}

void switchMixedScene() {
    Settings settings;
    settings.physics = Physics::Fluid;
    settings.gravity = Vec3(0.f);
    auto water = makeFluidScene(1, false, settings);
    Simulation scene(water, settings);
    scene.setGravel(makeDamBreakGravel(water, 1, settings), false);
    scene.step();
    auto grain = scene.gravelParticles()[0];
    unsigned builds = scene.diagnostics().neighborBuilds;
    for (NeighborSearch method : {NeighborSearch::Grid, NeighborSearch::Optix}) {
        int step = scene.steps;
        scene.setNeighborSearch(method);
        require(scene.steps == step && scene.hasGravel() && scene.neighborSearch() == method,
                "backend switch resets the mixed scene");
        require(length(scene.gravelParticles()[0].position - grain.position) == 0.f,
                "backend switch moves the gravel");
        scene.step();
        require(scene.diagnostics().neighborBuilds == ++builds && scene.validateFluidNeighbors(),
                "fluid does not refresh its list on the new backend");
    }
}

} // namespace

int main() {
    try {
        granularPairs();
        fluidNeighbors();
        switchMixedScene();
        std::cout << "PASS search backend tests\n";
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
