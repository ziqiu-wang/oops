#include "Simulation.h"
#include "Reference.h"
#include "Scene.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <cuda_runtime.h>
#include <cstdio>
#include <iomanip>
#include "Window.h"
#include "Panel.h" // for custom imgui

using namespace oops;

namespace
{
    constexpr int defaultParticleCount = 4096;

    void help()
    {
        std::cout << "Mochi sphere simulation (CUDA + OptiX)\n"
                     "  --live [--display-every N]  Open the viewer (50 granular or 4 fluid steps per frame by default)\n"
                     "  --input FILE                x y z radius mass [vx vy vz]\n"
                     "  --particles N --scene mixed|uniform|clustered|column|dam-break|pool|dam-break-gravel --seed N\n"
                     "  --grains N --lock-gravel   Grain count (default 16) and fixed-gravel replay for dam-break-gravel\n"
                     "  --save-input FILE           Export the generated/input scene\n"
                     "  --steps N --warmup N        Defaults: 1000 steps, no warmup\n"
                     "  --response contacts|fused   Default: contacts\n"
                     "  --physics mochi|normal|nohistory|history|fluid  Default: mochi\n"
                     "  --search optix|grid         Contact/neighbor search for granular and PBF (default: optix)\n"
                     "  --friction F --wall-friction F --kt-ratio F --tangent-damping F\n"
                     "  --wall-friction F          Sliding coefficient; -1 inherits --friction (default)\n"
                     "  --fluid-spacing F --rest-density F --fluid-iterations N\n"
                     "  --fluid-smoothing F --wall-smoothing F --neighbor-skin F\n"
                     "  Fluid defaults: dam-break, dt 0.004, 4 iterations, smoothing 0.01, wall drag off\n"
                     "  Neighbor skin is a fraction of the support radius; 0 refreshes every pass\n"
                     "  --rolling                  Enable SDS history-based rolling resistance\n"
                     "  --rolling-friction F --kr-ratio F --rolling-damping F\n"
                     "  --walls box|floor|none      Default: box\n"
                     "  --view path|preview|speed|contacts --samples N\n"
                     "  --profile                  Synchronize phase timings (slower)\n"
                     "  --metrics FILE.csv         Final physical and runtime measurements\n"
                     "  --live-frames N             Close live viewer after N frames (0 = unlimited)\n"
                     "  --rebuild-every N           0 = refit only, 1 = always rebuild\n"
                     "  --adaptive-bvh              Choose granular BVH rebuilds from measured GPU costs\n"
                     "  --dt F --stiffness F --restitution F --box-width F\n"
                     "  --gravity X Y Z            Default: 0 -9.81 0\n"
                     "  --strict-upstream          Original strict boundary predicates\n"
                     "  --morton                   Original initial particle sorting\n"
                     "  --validate                 Compare pairs/forces or fluid neighbors with CPU and exit\n"
                     "  --snapshot FILE            CSV state and FILE.pairs\n"
                     "  --image FILE.png           Render the final state\n"
                     "  --render-every N --render-dir DIR   Export an image sequence\n"
                     "  --state-every N --state-dir DIR     Export matching particle states\n"
                     "  --timings FILE.csv         Phase and total wall times, excluding setup/warmup\n";
    }

    void parentDirectory(const std::string &path)
    {
        auto parent = std::filesystem::path(path).parent_path();
        if (!parent.empty())
            std::filesystem::create_directories(parent);
    }
}

int main(int argc, char **argv)
{
    using Clock = std::chrono::steady_clock;
    auto ms = [](Clock::time_point a, Clock::time_point b)
    {
        return std::chrono::duration<float, std::milli>(b - a).count();
    };
    auto smooth = [](float &value, float sample)
    { value = 0.9f * value + 0.1f * sample; };
    try
    {
        Settings settings;
        float timestep = settings.dt;
        bool customTimestep = false;
        Response response = Response::Contacts;
        NeighborSearch search = NeighborSearch::Optix;
        std::string input, saveInput, snapshot, image, timingFile;
        std::string scene, renderDir = "build/frames";
        std::string stateDir = "build/states";
        std::string metrics;
        View view = View::Path;
        bool customView = false;
        bool lockGravel = false;
        int gravelCount = 16;
        int samples = 4, liveFrames = 0;
        bool profile = false, adaptiveBvh = false;
        // for live output
        bool live = false;
        int displayEvery = 0;
        // original vars
        int count = defaultParticleCount, steps = 1000, warmup = 0, rebuildEvery = 0, renderEvery = 0;
        int stateEvery = 0;
        unsigned seed = 1;
        bool validate = false, morton = false;
        for (int i = 1; i < argc; ++i)
        {
            std::string option = argv[i];
            auto value = [&]() -> std::string
            {
                if (++i >= argc)
                    throw std::runtime_error("Missing value for " + option);
                return argv[i];
            };
            if (option == "--help" || option == "-h")
            {
                help();
                return 0;
            }
            else if (option == "--input")
                input = value();
            else if (option == "--particles")
                count = std::stoi(value());
            else if (option == "--scene")
                scene = value();
            else if (option == "--grains")
                gravelCount = std::stoi(value());
            else if (option == "--lock-gravel")
                lockGravel = true;
            else if (option == "--seed")
                seed = std::stoul(value());
            else if (option == "--steps")
                steps = std::stoi(value());
            else if (option == "--warmup")
                warmup = std::stoi(value());
            else if (option == "--rebuild-every")
                rebuildEvery = std::stoi(value());
            else if (option == "--dt") {
                timestep = std::stof(value());
                customTimestep = true;
            }
            else if (option == "--stiffness")
                settings.stiffness = std::stof(value());
            else if (option == "--restitution")
                settings.restitution = std::stof(value());
            else if (option == "--box-width")
                settings.boxWidth = std::stof(value());
            else if (option == "--gravity")
            {
                settings.gravity.x = std::stof(value());
                settings.gravity.y = std::stof(value());
                settings.gravity.z = std::stof(value());
            }
            else if (option == "--response")
            {
                auto mode = value();
                if (mode != "contacts" && mode != "fused")
                    throw std::runtime_error("Unknown response: " + mode);
                response = mode == "contacts" ? Response::Contacts : Response::Fused;
            }
            else if (option == "--physics") {
                auto mode = value();
                if (mode == "mochi") settings.physics = Physics::Mochi;
                else if (mode == "normal") settings.physics = Physics::Normal;
                else if (mode == "nohistory") settings.physics = Physics::NoHistory;
                else if (mode == "history") settings.physics = Physics::History;
                else if (mode == "fluid") settings.physics = Physics::Fluid;
                else throw std::runtime_error("Unknown physics: " + mode);
            }
            else if (option == "--friction") settings.friction = std::stof(value());
            else if (option == "--wall-friction") settings.wallFriction = std::stof(value());
            else if (option == "--fluid-spacing") settings.fluid.spacing = std::stof(value());
            else if (option == "--rest-density") settings.fluid.restDensity = std::stof(value());
            else if (option == "--fluid-iterations") settings.fluid.iterations = std::stoi(value());
            else if (option == "--fluid-smoothing") settings.fluid.smoothing = std::stof(value());
            else if (option == "--wall-smoothing") settings.fluid.wallSmoothing = std::stof(value());
            else if (option == "--neighbor-skin") settings.fluid.neighborSkin = std::stof(value());
            else if (option == "--kt-ratio") settings.tangentialStiffness = std::stof(value());
            else if (option == "--tangent-damping") settings.tangentialDamping = std::stof(value());
            else if (option == "--rolling") settings.rollingResistance = true;
            else if (option == "--rolling-friction") settings.rollingFriction = std::stof(value());
            else if (option == "--kr-ratio") settings.rollingStiffness = std::stof(value());
            else if (option == "--rolling-damping") settings.rollingDamping = std::stof(value());
            else if (option == "--walls") {
                auto walls = value();
                if (walls == "box") settings.walls = 63;
                else if (walls == "floor") settings.walls = 4;
                else if (walls == "none") settings.walls = 0;
                else throw std::runtime_error("Walls must be box, floor, or none.");
            }
            else if (option == "--view") {
                customView = true;
                auto mode = value();
                if (mode == "path") view = View::Path;
                else if (mode == "preview") view = View::Preview;
                else if (mode == "speed") view = View::Speed;
                else if (mode == "contacts") view = View::Contacts;
                else throw std::runtime_error("Unknown view: " + mode);
            }
            else if (option == "--samples") samples = std::stoi(value());
            else if (option == "--profile") profile = true;
            else if (option == "--search") {
                std::string method = value();
                if (method == "optix") search = NeighborSearch::Optix;
                else if (method == "grid") search = NeighborSearch::Grid;
                else throw std::runtime_error("Unknown search backend: " + method);
            }
            else if (option == "--adaptive-bvh") adaptiveBvh = true;
            else if (option == "--metrics") metrics = value();
            else if (option == "--live-frames") liveFrames = std::stoi(value());
            else if (option == "--save-input")
                saveInput = value();
            else if (option == "--snapshot")
                snapshot = value();
            else if (option == "--image")
                image = value();
            else if (option == "--timings")
                timingFile = value();
            else if (option == "--render-every")
                renderEvery = std::stoi(value());
            else if (option == "--render-dir")
                renderDir = value();
            else if (option == "--state-every")
                stateEvery = std::stoi(value());
            else if (option == "--state-dir")
                stateDir = value();
            else if (option == "--validate")
                validate = true;
            else if (option == "--morton")
                morton = true;
            else if (option == "--strict-upstream")
                settings.strictUpstream = true;
            // for live
            else if (option == "--live")
                live = true;
            else if (option == "--display-every") {
                displayEvery = std::stoi(value());
                if (displayEvery < 1) throw std::runtime_error("Display interval must be positive.");
            }
            else
                throw std::runtime_error("Unknown option: " + option);
        }
        bool startsFluid = settings.physics == Physics::Fluid;
        bool startsMixed = scene == "dam-break-gravel";
        if (startsMixed) {
            if (!startsFluid || !input.empty())
                throw std::runtime_error("The dam-break-gravel preset requires generated fluid (--physics fluid).");
            if (gravelCount < 1 || gravelCount > 256)
                throw std::runtime_error("Choose between 1 and 256 grains for dam-break-gravel.");
            settings.fluid.dt = 0.002f;
            if (!customView) view = View::Preview;
        }
        if (customTimestep) {
            if (startsFluid) settings.fluid.dt = timestep;
            else settings.dt = timestep;
        }
        if (count < 1 || steps < 0 || warmup < 0 || rebuildEvery < 0 || renderEvery < 0 || stateEvery < 0 || !(settings.timeStep() > 0.f && std::isfinite(settings.timeStep())) || !(settings.stiffness > 0.f) || !(settings.restitution >= 0.f && settings.restitution <= 1.f))
            throw std::runtime_error("Invalid particle count, timestep, or simulation parameter.");
        if (!(settings.friction >= 0.f) || !(settings.tangentialStiffness > 0.f)
            || !(settings.tangentialDamping >= 0.f) || samples < 1 || liveFrames < 0)
            throw std::runtime_error("Invalid friction, tangential parameter, or sample count.");
        if (settings.wallFriction != -1.f && !(settings.wallFriction >= 0.f && std::isfinite(settings.wallFriction)))
            throw std::runtime_error("Wall friction must be nonnegative or -1 to inherit grain friction.");
        if (!(settings.fluid.spacing >= 0.f && std::isfinite(settings.fluid.spacing))
            || !(settings.fluid.restDensity > 0.f && std::isfinite(settings.fluid.restDensity)))
            throw std::runtime_error("Fluid spacing must be nonnegative and rest density positive.");
        if (hasGranularContacts(settings.physics) && response != Response::Contacts)
            throw std::runtime_error("Granular physics requires --response contacts.");
        if (!(settings.rollingFriction >= 0.f) || !(settings.rollingStiffness > 0.f)
            || !(settings.rollingDamping >= 0.f))
            throw std::runtime_error("Rolling coefficient/damping must be nonnegative and k_r/k_n positive.");
        if (settings.rollingResistance && !hasGranularContacts(settings.physics) && !startsMixed)
            throw std::runtime_error("Rolling resistance requires granular physics or dam-break-gravel.");
        if (scene.empty()) scene = startsFluid ? "dam-break" : "mixed";
        bool fluidScene = scene == "dam-break" || scene == "pool" || startsMixed;
        if (!fluidScene && scene != "mixed" && scene != "uniform" && scene != "clustered" && scene != "column")
            throw std::runtime_error("Unknown scene: " + scene);
        if (fluidScene && !startsFluid)
            throw std::runtime_error("The dam-break and pool scenes require --physics fluid.");
        if (startsFluid && input.empty() && !fluidScene)
            throw std::runtime_error("Generated fluid scenes are dam-break, pool, and dam-break-gravel.");
        if (startsFluid && adaptiveBvh)
            throw std::runtime_error("--adaptive-bvh is for granular physics. Fluid uses its neighbor cache to schedule BVH updates.");
        if (search == NeighborSearch::Grid && (settings.physics == Physics::Mochi || adaptiveBvh || rebuildEvery))
            throw std::runtime_error("--search grid requires granular or fluid physics and uses its own index updates.");

        const int bvhSchedule = adaptiveBvh ? -1 : rebuildEvery;
        auto initial = !input.empty() ? loadScene(input)
            : startsFluid ? makeFluidScene(count, scene == "pool", settings) : makeScene(count, scene, seed);
        if (!saveInput.empty())
        {
            parentDirectory(saveInput);
            saveScene(saveInput, initial);
        }
        if (morton)
            mortonSort(initial);
        Simulation simulation(initial, settings, response, 0, search);
        if (startsMixed)
            simulation.setGravel(makeDamBreakGravel(initial, gravelCount, settings), lockGravel);
        simulation.view = view;
        simulation.profile = profile;
        double measuredWall = 0.;
        int measuredSteps = 0;

        if (validate && startsFluid) {
            bool correct = simulation.validateFluidNeighbors();
            std::cout << (search == NeighborSearch::Grid ? "CUDA grid" : "OptiX")
                      << " fluid neighbors vs CPU: " << (correct ? "PASS\n" : "FAIL\n");
            if (!correct) return 1;
        }
        else if (validate)
        {
            simulation.computeForces();
            auto actual = simulation.contacts();
            auto expected = referenceContacts(initial, settings.strictUpstream);
            auto forces = simulation.forces();
            auto reference = referenceForces(initial, settings);
            float maximumError = 0.f;
            bool correct = actual == expected;
            for (size_t i = 0; i < forces.size(); ++i)
            {
                for (int axis = 0; axis < 3; ++axis)
                {
                    float error = std::abs(forces[i][axis] - reference[i][axis]);
                    maximumError = std::max(maximumError, error);
                    correct &= error <= 0.001f + 0.00005f * std::abs(reference[i][axis]);
                }
            }
            std::cout << "CPU pairs: " << expected.size() << ", GPU pairs: " << actual.size()
                      << ", maximum force error: " << maximumError << '\n'
                      << (correct ? "PASS\n" : "FAIL\n");
            if (!correct)
                return 1;
        }
        else
        {
            for (int i = 0; i < warmup; ++i)
                simulation.step(bvhSchedule);
            cudaCheck(cudaDeviceSynchronize());
            simulation.timings = {};
            auto start = std::chrono::steady_clock::now();
            int stepCount = 0;

            auto afterStep = [&]()
            {
                ++stepCount;
                if (stateEvery && stepCount % stateEvery == 0)
                {
                    std::filesystem::create_directories(stateDir);
                    auto path = stateDir + "/state_" + std::to_string(stepCount);
                    saveScene(path + ".txt", simulation.particles());
                    if (simulation.hasGravel()) saveScene(path + ".gravel.txt", simulation.gravelParticles());
                }
                if (renderEvery && stepCount % renderEvery == 0)
                {
                    std::filesystem::create_directories(renderDir);
                    writeImage(renderDir + "/frame_" + std::to_string(stepCount) + ".png",
                               800, 600, simulation.render(800, 600, samples));
                }
            };

            if (live)
            {
                Window window(800, 600, "mochi");
                OrbitCamera orbit = simulation.defaultCamera();
                PanelState panel;
                panel.displayEvery = displayEvery ? displayEvery : (startsFluid ? 4 : 50);
                panel.adaptiveBvh = adaptiveBvh;
                panel.tab = startsMixed ? SceneTab::Interaction : startsFluid ? SceneTab::Fluid : SceneTab::Granular;
                panel.granular = settings;
                if (startsFluid) panel.granular.physics = Physics::Mochi;
                panel.fluid.settings = settings;
                panel.fluid.settings.physics = Physics::Fluid;
                panel.fluid.settings.rollingResistance = false;
                if (startsMixed) panel.fluid.settings.fluid.dt = FluidSettings{}.dt;
                panel.interaction.settings = settings;
                panel.interaction.settings.physics = Physics::Fluid;
                if (!startsMixed) panel.interaction.settings.fluid.dt = 0.002f;
                std::vector<Particle> granularInitial, fluidInput;
                panel.fluid.particleCount = startsFluid ? int(initial.size()) : defaultParticleCount;
                panel.interaction.particleCount = panel.fluid.particleCount;
                if (!startsFluid)
                    granularInitial = std::move(initial);
                else if (!input.empty()) {
                    fluidInput = std::move(initial);
                    panel.fluidInputCount = int(fluidInput.size());
                    panel.fluidPreset = FluidPreset::InputFile;
                } else if (scene == "pool")
                    panel.fluidPreset = FluidPreset::Pool;
                panel.gravelCount = gravelCount;
                panel.lockGravel = lockGravel;
                panel.view = int(view);
                panel.samples = samples;
                panel.profilePhases = profile;
                int displayed = 0;
                // ----- recording vars
                std::string recordDir;
                bool wasRecording = false;
                std::vector<uint32_t> frame;
                auto restart = [&](const std::vector<Particle>& particles, const Settings& next) {
                    const bool enteringFluid = next.physics == Physics::Fluid
                                            && simulation.settings.physics != Physics::Fluid;
                    const bool boxResized = next.boxWidth != simulation.settings.boxWidth;
                    simulation.settings = next;
                    if (next.physics == Physics::Mochi)
                        simulation.settings.rollingResistance = false;
                    simulation.response = next.physics == Physics::Mochi ? response : Response::Contacts;
                    simulation.resize(particles);
                    if (enteringFluid) panel.displayEvery = std::min(panel.displayEvery, 4);
                    if (boxResized) orbit = simulation.defaultCamera();
                    stepCount = 0;
                    panel.diagnostics = {};
                    panel.couplingMs = 0.f;
                    if (next.physics != Physics::Fluid) {
                        char status[96];
                        std::snprintf(status, sizeof(status), "%d grains, dt = %.6g s", int(particles.size()), next.dt);
                        panel.sceneStatus = status;
                    }
                };
                auto restartFluid = [&](FluidSceneControls& controls, bool mixed) {
                    Settings next = controls.settings;
                    controls.error.clear();
                    if (!std::isfinite(next.boxWidth)) {
                        controls.error = "Enter a finite box width.";
                        return;
                    }
                    if (!(next.fluid.restDensity > 0.f && std::isfinite(next.fluid.restDensity))) {
                        controls.error = "Enter a positive rest density.";
                        return;
                    }
                    if (mixed && !(next.stiffness > 0.f && std::isfinite(next.stiffness))) {
                        controls.error = "Enter a positive grain stiffness.";
                        return;
                    }
                    const bool loaded = !mixed && panel.fluidPreset == FluidPreset::InputFile;
                    const bool pool = !mixed && panel.fluidPreset == FluidPreset::Pool;
                    if (!loaded && controls.particleCount < 1) {
                        controls.error = "Enter a positive particle count.";
                        return;
                    }

                    std::vector<Particle> generated;
                    std::vector<Particle> grains;
                    const auto& particles = loaded ? fluidInput : generated;
                    try {
                        if (loaded)
                            next.fluid.spacing = settings.fluid.spacing;
                        else
                            generated = makeFluidScene(controls.particleCount, pool, next);
                        makeFluidKernel(particles.front(), next);
                        if (mixed)
                            grains = makeDamBreakGravel(particles, panel.gravelCount, next, panel.gravelRadius);
                    } catch (const std::runtime_error& error) {
                        controls.error = error.what();
                        return;
                    }
                    if (morton && !loaded) mortonSort(generated);
                    restart(particles, next);
                    if (!grains.empty()) {
                        simulation.setGravel(grains, panel.lockGravel);
                        //panel.view = int(View::Preview);
                        //simulation.view = View::Preview;
                    }
                };
                // -----
                while (!window.shouldClose())
                {
                    const float uiScale = window.beginUi(0.75f + 0.25f * panel.zoomIndex);
                    window.setLeftInset(drawPanel(simulation, panel, uiScale));
                    simulation.profile = panel.profilePhases;
                    simulation.view = View(panel.view);
                    if (panel.resetRequested)
                    {
                        panel.resetRequested = false;
                        if (panel.tab == SceneTab::Interaction) {
                            restartFluid(panel.interaction, true);
                        } else if (panel.tab == SceneTab::Fluid) {
                            restartFluid(panel.fluid, false);
                        } else {
                            if (granularInitial.empty()) {
                                granularInitial = makeScene(defaultParticleCount, "mixed", seed);
                                if (morton) mortonSort(granularInitial);
                            }
                            restart(granularInitial, panel.granular);
                        }
                    }
                    if (panel.applySceneRequested)
                    {
                        panel.applySceneRequested = false;
                        auto generated = makeScene(panel.scene, simulation.meshes());
                        if (generated.empty())
                        {
                            panel.sceneStatus = "No grains fit: check that the blocks are inside the box.";
                        }
                        else
                        {
                            granularInitial = std::move(generated);
                            panel.granular.boxWidth = panel.scene.boxWidth;
                            panel.granular.stiffness = panel.scene.stiffness;
                            panel.granular.dt = std::min(0.0004f, stableDt(granularInitial, panel.scene.stiffness));
                            restart(granularInitial, panel.granular);
                            orbit = simulation.defaultCamera();
                        }
                    }
                    if (panel.meshesChanged)
                    {
                        panel.meshesChanged = false;
                        std::vector<TriangleMesh> world;
                        std::vector<Vec3> colors;
                        for (const MeshItem &item : panel.meshes)
                        {
                            TriangleMesh mesh = item.local;
                            for (Vec3 &v : mesh.vertices)
                                v *= item.size;
                            world.push_back(placeMesh(mesh, item.position, item.rotation));
                            colors.push_back(item.color);
                        }
                        simulation.setMeshes(world, colors);
                    }
                    if (panel.recording && !wasRecording)
                    {
                        int take = 1;
                        while (std::filesystem::exists("out/recordings/take_" + std::to_string(take)))
                            ++take;
                        recordDir = "out/recordings/take_" + std::to_string(take);
                        std::filesystem::create_directories(recordDir);
                        panel.recordedFrames = 0;
                    }
                    wasRecording = panel.recording;

                    Timings before = simulation.timings;
                    auto t0 = Clock::now(); // start of physics time
                    // int stepsThisFrame = panel.paused ? (panel.stepOnce ? 1 : 0) : panel.displayEvery;
                    int stepsThisFrame = panel.paused
                        ? (panel.stepSubstep ? 1 : panel.stepOnce ? panel.displayEvery : 0) : panel.displayEvery;
                    panel.stepOnce = false;
                    panel.stepSubstep = false;

                    for (int i = 0; i < stepsThisFrame; ++i)
                    {
                        const bool adaptive = panel.adaptiveBvh && !simulation.usesGridSearch()
                                           && simulation.settings.physics != Physics::Fluid;
                        simulation.step(adaptive ? -1 : rebuildEvery);
                        afterStep();
                    }
                    if (panel.advancedStats)
                    {
                        cudaDeviceSynchronize();
                    }
                    panel.stepsThisFrame = stepsThisFrame;
                    auto t1 = Clock::now(); // end of physics time
                    orbit.update(window.input());
                    if (uint32_t *pixels = window.map())
                    {
                        simulation.renderTo(pixels, orbit.camera(), window.width(), window.height(), panel.samples);
                        if (panel.recording) {
                            frame.resize(size_t(window.width()) * window.height());
                            cudaMemcpy(frame.data(), pixels, frame.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost);
                            char name[32];
                            std::snprintf(name, sizeof(name), "/frame_%05d.png", panel.recordedFrames++);
                            writeImage(recordDir + name, window.width(), window.height(), frame);
                        }                   
                        window.unmap();
                    }
                    auto t2 = Clock::now();
                    window.present();
                    if (panel.advancedStats && displayed % 15 == 0) panel.diagnostics = simulation.diagnostics();
                    auto t3 = Clock::now();
                    float frameSeconds = ms(t0, t3) / 1000.f;
                    if (frameSeconds > 0.f)
                    {
                        smooth(panel.stepsPerSecond, stepsThisFrame / frameSeconds);
                        panel.realtimeFactor = panel.stepsPerSecond * simulation.settings.timeStep();
                    }
                    if (panel.advancedStats)
                    {
                        smooth(panel.physicsMs, ms(t0, t1));
                        smooth(panel.renderMs, ms(t1, t2));
                        smooth(panel.presentMs, ms(t2, t3));
                        panel.frameHistory[panel.historyIndex] = ms(t0, t3);
                        panel.historyIndex = (panel.historyIndex + 1) % 120;
                        if (stepsThisFrame > 0)
                        {
                            const Timings &now = simulation.timings;
                            float n = float(stepsThisFrame);
                            smooth(panel.accelMs, float(now.accel - before.accel) / n);
                            smooth(panel.queryMs, float(now.query - before.query) / n);
                            smooth(panel.responseMs, float(now.response - before.response) / n);
                            smooth(panel.integrateMs, float(now.integrate - before.integrate) / n);
                            smooth(panel.couplingMs, float(now.coupling - before.coupling) / n);
                        }
                    }
                    ++displayed;
                    if (liveFrames && displayed >= liveFrames) break;
                }
            }
            else
            {
                for (int i = 0; i < steps; ++i)
                {
                    simulation.step(bvhSchedule);
                    afterStep();
                }
            }

            cudaCheck(cudaDeviceSynchronize());
            double total = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - start)
                               .count();
            measuredWall = total;
            measuredSteps = stepCount;
            if (steps == 0 && warmup == 0)
                simulation.computeForces();
            const auto &t = simulation.timings;
            std::cout << simulation.particleCount() << " particles, " << stepCount << " measured steps\n"
                      << "accel=" << t.accel << " query=" << t.query << " response=" << t.response
                      << " integrate=" << t.integrate << " wall=" << total << " ms\n";
            if (simulation.hasGravel())
                std::cout << "Water-gravel coupling: " << t.coupling << " ms\n";
            if (adaptiveBvh)
                std::cout << "Adaptive BVH GPU time: " << t.bvh << " ms\n";
            if (!simulation.profile)
                std::cout << "Phase timers are asynchronous; use --profile for phase measurements.\n";
            if (!timingFile.empty())
            {
                parentDirectory(timingFile);
                std::ofstream csv(timingFile);
                if (!csv)
                    throw std::runtime_error("Could not write timings: " + timingFile);
                csv << "particles,steps,accel_ms,query_ms,response_ms,integrate_ms,wall_ms";
                if (simulation.hasGravel()) csv << ",coupling_ms";
                csv << '\n'
                    << simulation.particleCount() << ',' << stepCount << ',' << t.accel << ',' << t.query << ','
                    << t.response << ',' << t.integrate << ',' << total;
                if (simulation.hasGravel()) csv << ',' << t.coupling;
                csv << '\n';
            }
        }
        if (!snapshot.empty())
        {
            parentDirectory(snapshot);
            saveSnapshot(snapshot, simulation.particles(), simulation.forces(), simulation.contacts());
            simulation.saveGranularState(snapshot);
            if (simulation.hasGravel()) saveScene(snapshot + ".gravel.txt", simulation.gravelParticles());
        }
        if (!image.empty())
        {
            parentDirectory(image);
            writeImage(image, 800, 600, simulation.render(800, 600, samples));
        }
        if (!metrics.empty()) {
            parentDirectory(metrics);
            auto diagnostics = simulation.diagnostics();
            auto state = simulation.particles();
            float minX = state[0].position.x - state[0].radius, maxX = minX, height = 0.f;
            double centerY = 0., mass = 0.;
            for (auto p : state) {
                minX = std::min(minX, p.position.x - p.radius);
                maxX = std::max(maxX, p.position.x + p.radius);
                height = std::max(height, p.position.y + p.radius);
                centerY += p.mass * p.position.y;
                mass += p.mass;
            }
            std::ofstream csv(metrics);
            if (!csv) throw std::runtime_error("Could not write metrics: " + metrics);
            csv << "physics,particles,steps,dt,simulated_s,wall_ms,realtime_factor,contacts,sliding,max_speed,kinetic_energy,history_bytes,width_x,height,center_y,profiled,rolling,rolling_coefficient,kr_ratio,rolling_damping,max_spin,rolling_yielding,wall_friction,mean_compression,max_compression,mean_fluid_neighbors,neighbor_builds\n";
            float dt = simulation.settings.timeStep();
            float wallFriction = simulation.settings.wallFriction;
            csv << std::setprecision(10) << int(simulation.settings.physics) << ',' << state.size()
                << ',' << measuredSteps << ',' << dt << ',' << measuredSteps * double(dt)
                << ',' << measuredWall << ',' << (measuredWall > 0 ? measuredSteps * double(dt) * 1000. / measuredWall : 0.)
                << ',' << diagnostics.contacts << ',' << diagnostics.sliding << ',' << diagnostics.maximumSpeed
                << ',' << diagnostics.kineticEnergy << ',' << diagnostics.historyBytes << ',' << maxX - minX
                << ',' << height << ',' << centerY / mass << ',' << simulation.profile
                << ',' << simulation.settings.rollingResistance << ',' << simulation.settings.rollingFriction
                << ',' << simulation.settings.rollingStiffness << ',' << simulation.settings.rollingDamping
                << ',' << diagnostics.maximumAngularSpeed << ',' << diagnostics.rollingYielding
                << ',' << (wallFriction < 0.f ? simulation.settings.friction : wallFriction)
                << ',' << diagnostics.meanCompression << ',' << diagnostics.maxCompression
                << ',' << diagnostics.meanFluidNeighbors << ',' << diagnostics.neighborBuilds << '\n';
        }
        return 0;
    }
    catch (const std::exception &error)
    {
        std::cerr << "mochi: " << error.what() << '\n';
        return 1;
    }
}
