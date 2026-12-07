#include "Panel.h"
#include <algorithm>
#include <imgui.h>
#include <cstdio>

namespace oops
{

    namespace
    {
        void drawFpsOverlay(float uiScale)
        {
            const ImGuiViewport *vp = ImGui::GetMainViewport();
            const float pad = 10.f * uiScale;
            ImVec2 pos(vp->WorkPos.x + vp->WorkSize.x - pad, vp->WorkPos.y + pad);
            ImGui::SetNextWindowPos(pos, ImGuiCond_Always, ImVec2(1.f, 0.f));
            ImGui::SetNextWindowBgAlpha(0.35f);
            ImGui::Begin("##fps", nullptr,
                         ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                             ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing |
                             ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoInputs);
            ImGui::Text("%.1f fps", ImGui::GetIO().Framerate);
            ImGui::End();
        }

        void drawCustomMatSection(Material& material, bool pathTraced, const char* title = "Custom Material") {
            ImGui::SeparatorText(title);
            ImGui::BeginDisabled(!pathTraced);
            ImGui::PushItemWidth(-130.f);

            const ImGuiSliderFlags clamp = ImGuiSliderFlags_AlwaysClamp;
            ImGui::SliderFloat("Transmission", &material.transmission, 0.f, 1.f, "%.2f", clamp);
            ImGui::SliderFloat("Metallic", &material.metallic, 0.f, 1.f, "%.2f", clamp);
            ImGui::SliderFloat("Roughness", &material.roughness, 0.f, 1.f, "%.2f", clamp);
            ImGui::SliderFloat("IOR", &material.ior, 1.f, 2.5f, "%.2f", clamp);
            ImGui::ColorEdit3("Base color", &material.baseColor.x);
            ImGui::ColorEdit3("Absorption", &material.absorption.x);
            ImGui::SliderFloat("Per-grain variation", &material.tintStrength, 0.f, 1.f, "%.2f", clamp);

            ImGui::PopItemWidth();
            ImGui::EndDisabled();
            if (!pathTraced) ImGui::TextDisabled("Select the Path traced view to use these");
        }

        void drawWaterSection(Simulation &simulation)
        {
            Water &w = simulation.water;
            ImGui::PushID("water");
            ImGui::SeparatorText("Water");
            ImGui::Checkbox("Liquid surface", &w.surface);
            ImGui::BeginDisabled(!w.surface);
            ImGui::PushItemWidth(-130.f);
            const ImGuiSliderFlags clamp = ImGuiSliderFlags_AlwaysClamp;
            ImGui::SliderInt("Resolution", &w.resolution, 32, 256, "%d", clamp);
            ImGui::SliderFloat("Smoothness", &w.smoothing, 1.5f, 4.f, "%.2f", clamp);
            ImGui::SliderFloat("Thickness", &w.thickness, 0.3f, 1.2f, "%.2f", clamp);
            // ImGui::SliderInt("Blur passes", &w.blur, 0, 4, "%d", clamp);
            ImGui::PopItemWidth();
            ImGui::Text("%d triangles, %.1f ms", simulation.surfaceTriangles(), simulation.surfaceMs());
            ImGui::EndDisabled();
            ImGui::PopID();
        }

        const char *shapeNames[] = {"Box", "Sphere", "Cylinder"};

        void editBlock(Block &block)
        {
            int shape = int(block.shape);
            if (ImGui::Combo("Shape", &shape, shapeNames, 3))
                block.shape = Shape(shape);
            ImGui::DragFloat3("Center", &block.center.x, 0.005f, 0.f, 3.f, "%.3f");
            ImGui::DragFloat3("Size", &block.size.x, 0.005f, 0.01f, 3.f, "%.3f");
            ImGui::SliderFloat("Grain radius", &block.radius, 0.004f, 0.06f, "%.4f",
                               ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_AlwaysClamp);
            ImGui::SliderFloat("Size spread", &block.spread, 0.f, 0.8f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
            ImGui::DragFloat3("Velocity", &block.velocity.x, 0.05f, -10.f, 10.f, "%.2f");
        }

        void drawSceneSection(PanelState &state, float uiScale)
        {
            ImGui::SeparatorText("Scene");
            ImGui::PushItemWidth(-100.f * uiScale);

            static const std::vector<Preset> presets = scenePresets();
            const char *current = state.presetIndex >= 0 ? presets[state.presetIndex].name : "Custom";
            if (ImGui::BeginCombo("Preset", current))
            {
                for (int i = 0; i < int(presets.size()); ++i)
                {
                    if (ImGui::Selectable(presets[i].name, i == state.presetIndex))
                    {
                        state.presetIndex = i;
                        state.scene = presets[i].scene;
                        state.selectedBlock = 0;
                        state.applySceneRequested = true;
                    }
                }
                ImGui::EndCombo();
            }

            auto &blocks = state.scene.blocks;
            int total = 0;
            for (int i = 0; i < int(blocks.size()); ++i)
            {
                int estimate = estimateCount(blocks[i]);
                total += estimate;
                char label[64];
                std::snprintf(label, sizeof(label), "%d: %s (~%d grains)", i + 1, shapeNames[int(blocks[i].shape)], estimate);
                if (ImGui::Selectable(label, i == state.selectedBlock))
                    state.selectedBlock = i;
            }

            if (ImGui::Button("Add block"))
            {
                Block copy = blocks[state.selectedBlock];
                blocks.push_back(copy);
                state.selectedBlock = int(blocks.size()) - 1;
                state.presetIndex = -1;
            }
            ImGui::SameLine();
            ImGui::BeginDisabled(blocks.size() <= 1);
            if (ImGui::Button("Remove block"))
            {
                blocks.erase(blocks.begin() + state.selectedBlock);
                state.selectedBlock = std::min(state.selectedBlock, int(blocks.size()) - 1);
                state.presetIndex = -1;
            }
            ImGui::EndDisabled();

            ImGui::PushID(state.selectedBlock);
            editBlock(blocks[state.selectedBlock]);
            ImGui::PopID();

            ImGui::SliderFloat("Container size", &state.scene.boxWidth, 0.3f, 3.f, "%.2f m", ImGuiSliderFlags_AlwaysClamp);
            ImGui::TextDisabled("About %d grains in total", total);
            if (ImGui::Button("Apply scene"))
                state.applySceneRequested = true;
            if (!state.sceneStatus.empty())
                ImGui::TextWrapped("%s", state.sceneStatus.c_str());

            ImGui::PopItemWidth();
        }

        void drawWalls(Settings& settings)
        {
            int walls = settings.walls == 63 ? 0 : settings.walls == 4 ? 1 : 2;
            ImGui::Combo("Walls", &walls, "Box\0Floor only\0None\0");
            settings.walls = walls == 0 ? 63 : walls == 1 ? 4 : 0;
        }

        void drawFluidSettings(FluidSceneControls& scene, int inputCount, float uiScale)
        {
            FluidSettings& fluid = scene.settings.fluid;
            ImGui::PushItemWidth(145.f * uiScale);
            if (inputCount)
                ImGui::Text("%d particles in input file", inputCount);
            else {
                ImGui::InputInt("Fluid particles", &scene.particleCount, 0);
                ImGui::InputFloat("Spacing (0 = auto)", &fluid.spacing, 0.f, 0.f, "%.6g");
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("Initial center-to-center spacing in meters. Zero uses the preset's automatic spacing.");
            }
            ImGui::InputFloat("Box width (m)", &scene.settings.boxWidth, 0.f, 0.f, "%.6g");
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("A nonpositive width disables walls.");
            ImGui::InputFloat("Rest density (kg/m^3)", &fluid.restDensity, 0.f, 0.f, "%.6g");
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Target density. Generated scenes set particle mass from density and spacing.");
            ImGui::SliderFloat("Fluid timestep (s)", &fluid.dt, 0.0001f, 0.02f, "%.4f", ImGuiSliderFlags_AlwaysClamp);
            ImGui::SliderInt("Density iterations", &fluid.iterations, 1, 12, "%d", ImGuiSliderFlags_AlwaysClamp);
            ImGui::SliderFloat("Fluid smoothing", &fluid.smoothing, 0.f, 1.f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
            ImGui::SliderFloat("Wall smoothing", &fluid.wallSmoothing, 0.f, 1.f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Slows fluid motion along nearby walls.");
            ImGui::SliderFloat("Neighbor skin", &fluid.neighborSkin, 0.f, 1.f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Extra search radius as a fraction of the support radius. Zero refreshes every pass.");
            ImGui::PopItemWidth();
        }

        void drawGranularSettings(Settings& settings, bool mixed, float uiScale)
        {
            ImGui::PushItemWidth(145.f * uiScale);
            ImGui::SliderFloat(mixed ? "Max gravel timestep (s)" : "Timestep (s)", &settings.dt,
                               0.000001f, 0.001f, "%.6f", ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_AlwaysClamp);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("%s", mixed ? "Upper bound on each gravel substep."
                                             : "Apply scene estimates a timestep for the generated grains.");
            if (mixed)
                ImGui::InputFloat("Grain stiffness (N/m)", &settings.stiffness, 0.f, 0.f, "%.6g");
            ImGui::SliderFloat("Restitution", &settings.restitution, 0.f, 1.f);
            if (mixed || hasGranularContacts(settings.physics)) {
                ImGui::BeginDisabled(settings.physics == Physics::Normal);
                ImGui::SliderFloat("Particle friction", &settings.friction, 0.f, 1.5f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
                bool inherit = settings.wallFriction < 0.f;
                if (ImGui::Checkbox("Match particle friction at walls", &inherit))
                    settings.wallFriction = inherit ? -1.f : settings.friction;
                if (!inherit)
                    ImGui::SliderFloat("Wall friction", &settings.wallFriction, 0.f, 1.5f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
                ImGui::SliderFloat("k_t / k_n", &settings.tangentialStiffness, 0.05f, 1.f);
                ImGui::SliderFloat("Tangential damping", &settings.tangentialDamping, 0.f, 3.f);
                ImGui::EndDisabled();
                ImGui::SeparatorText("Rolling resistance");
                ImGui::Checkbox("Enable rolling resistance", &settings.rollingResistance);
                ImGui::BeginDisabled(!settings.rollingResistance);
                ImGui::SliderFloat("Rolling coefficient", &settings.rollingFriction, 0.f, 1.f,
                                   "%.3f", ImGuiSliderFlags_AlwaysClamp);
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("Torque limit: coefficient x normal load x effective radius.");
                ImGui::SliderFloat("k_r / k_n", &settings.rollingStiffness, 0.001f, 1.f,
                                   "%.3f", ImGuiSliderFlags_AlwaysClamp);
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("Rolling spring stiffness relative to normal stiffness.");
                ImGui::SliderFloat("Rolling damping", &settings.rollingDamping, 0.f, 2.f,
                                   "%.2f", ImGuiSliderFlags_AlwaysClamp);
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("Damping ratio of the relative angular mode.");
                ImGui::EndDisabled();
            }
            ImGui::PopItemWidth();
        }

        void drawSceneTabs(const Simulation& simulation, PanelState& state, float uiScale)
        {
            if (!ImGui::BeginTabBar("Scene modes", ImGuiTabBarFlags_FittingPolicyScroll))
                return;
            const SceneTab initial = state.tab;
            auto flags = [&](SceneTab tab) {
                return state.selectInitialTab && tab == initial ? ImGuiTabItemFlags_SetSelected : ImGuiTabItemFlags_None;
            };
            if (ImGui::BeginTabItem("Granular", nullptr, flags(SceneTab::Granular))) {
                state.tab = SceneTab::Granular;
                int physics = int(state.granular.physics);
                ImGui::Combo("Physics", &physics, "Mochi baseline\0Normal only\0Velocity friction\0History friction\0");
                state.granular.physics = Physics(physics);
                if (simulation.settings.physics != state.granular.physics ||
                    simulation.settings.dt != state.granular.dt ||
                    (hasGranularContacts(state.granular.physics) &&
                     simulation.settings.rollingResistance != state.granular.rollingResistance))
                    ImGui::TextDisabled("Reset to apply physics settings.");
                drawWalls(state.granular);
                drawGranularSettings(state.granular, false, uiScale);
                ImGui::EndTabItem();
            }
            if (ImGui::BeginTabItem("PBF Fluid", nullptr, flags(SceneTab::Fluid))) {
                state.tab = SceneTab::Fluid;
                auto& scene = state.fluid;
                int preset = int(state.fluidPreset);
                if (ImGui::Combo("Preset", &preset, state.fluidInputCount
                                ? "Dam break\0Pool\0Input file\0" : "Dam break\0Pool\0"))
                    state.fluidPreset = FluidPreset(preset);
                drawWalls(scene.settings);
                drawFluidSettings(scene, state.fluidPreset == FluidPreset::InputFile ? state.fluidInputCount : 0, uiScale);
                if (ImGui::Button("Apply fluid scene")) state.resetRequested = true;
                if (!scene.error.empty()) ImGui::TextWrapped("%s", scene.error.c_str());
                ImGui::EndTabItem();
            }
            if (ImGui::BeginTabItem("Granular + Fluid", nullptr, flags(SceneTab::Interaction))) {
                state.tab = SceneTab::Interaction;
                auto& scene = state.interaction;
                if (ImGui::Button("Apply interaction scene")) state.resetRequested = true;
                if (!scene.error.empty()) ImGui::TextWrapped("%s", scene.error.c_str());
                if (simulation.hasGravel()) {
                    int substeps = simulation.gravelSubsteps();
                    if (substeps)
                        ImGui::Text("Active gravel: %d substeps at %.3f ms", substeps,
                                    1000.f * simulation.settings.fluid.dt / substeps);
                    else
                        ImGui::TextUnformatted("Active gravel: locked");
                }
                drawWalls(scene.settings);
                if (ImGui::CollapsingHeader("Fluid (PBF)", ImGuiTreeNodeFlags_DefaultOpen))
                    drawFluidSettings(scene, 0, uiScale);
                if (ImGui::CollapsingHeader("Gravel (history friction)", ImGuiTreeNodeFlags_DefaultOpen)) {
                    ImGui::PushItemWidth(145.f * uiScale);
                    ImGui::SliderInt("Grains", &state.gravelCount, 1, 256, "%d", ImGuiSliderFlags_AlwaysClamp);
                    ImGui::InputFloat("Grain radius (0 = auto)", &state.gravelRadius, 0.f, 0.f, "%.6g");
                    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Radius in meters. Zero uses the preset's automatic size.");
                    ImGui::Checkbox("Lock gravel", &state.lockGravel);
                    ImGui::PopItemWidth();
                    drawGranularSettings(scene.settings, true, uiScale);
                }
                ImGui::EndTabItem();
            }
            state.selectInitialTab = false;
            ImGui::EndTabBar();
        }

        void drawMeshSection(PanelState &state, float uiScale)
        {
            ImGui::SeparatorText("Meshes");
            ImGui::PushID("mesh");
            ImGui::PushItemWidth(-100.f * uiScale);
            
            static const char *shapes[] = {"Plane", "Open box", "Funnel", "Bowl"};
            ImGui::Combo("Shape", &state.newShape, shapes, 4);
            ImGui::SameLine();
            if (ImGui::Button("Add"))
            {
                MeshItem item;
                item.path = shapes[state.newShape];
                item.shape = state.newShape;
                item.local = makeShape(MeshShape(item.shape), item.opening);
                state.meshes.push_back(item);
                state.selectedMesh = int(state.meshes.size()) - 1;
                state.meshesChanged = true;
            }
            if (!state.meshError.empty())
                ImGui::TextWrapped("%s", state.meshError.c_str());

            for (int i = 0; i < int(state.meshes.size()); ++i)
            {
                const std::string &path = state.meshes[i].path;
                std::string label = std::to_string(i + 1) + ": " + path.substr(path.find_last_of("/\\") + 1);
                if (ImGui::Selectable(label.c_str(), i == state.selectedMesh))
                    state.selectedMesh = i;
            }
            if (state.selectedMesh >= 0 && state.selectedMesh < int(state.meshes.size()))
            {
                MeshItem &mesh = state.meshes[state.selectedMesh];
                bool changed = ImGui::DragFloat3("Position", &mesh.position.x, 0.005f);
                changed |= ImGui::DragFloat3("Rotation", &mesh.rotation.x, 0.5f, -360.f, 360.f, "%.0f deg");
                changed |= ImGui::SliderFloat("Size", &mesh.size, 0.02f, 2.f, "%.2f m", ImGuiSliderFlags_Logarithmic);
                changed |= ImGui::ColorEdit3("Color", &mesh.color.x);
                if (mesh.shape == int(MeshShape::Funnel) && ImGui::SliderFloat("Outlet", &mesh.opening, 0.02f, 0.9f, "%.2f"))
                {
                    mesh.local = makeShape(MeshShape::Funnel, mesh.opening);
                    changed = true;
                }
                if (ImGui::Button("Remove"))
                {
                    state.meshes.erase(state.meshes.begin() + state.selectedMesh);
                    state.selectedMesh = std::min(state.selectedMesh, int(state.meshes.size()) - 1);
                    changed = true;
                }
                state.meshesChanged |= changed;
            }
            ImGui::PopItemWidth();
            ImGui::PopID();

            ImGui::InputText("OBJ path", state.meshPath, sizeof(state.meshPath));
            if (ImGui::Button("Load") && state.meshPath[0])
            {
                try
                {
                    MeshItem item;
                    item.path = state.meshPath;
                    item.path.erase(std::remove(item.path.begin(), item.path.end(), '"'), item.path.end());
                    item.local = loadObj(item.path, 1.f);
                    state.meshes.push_back(item);
                    state.selectedMesh = int(state.meshes.size()) - 1;
                    state.meshesChanged = true;
                    state.meshError.clear();
                }
                catch (const std::exception &error)
                {
                    state.meshError = error.what();
                }
            }
        }

    } // namespace

    float drawPanel(Simulation &simulation, PanelState &state, float uiScale)
    {
        // pausing from space regardless of open
        if (!ImGui::GetIO().WantCaptureKeyboard && ImGui::IsKeyPressed(ImGuiKey_Space, false))
        {
            state.paused = !state.paused;
        }
        // fps at top right
        if (state.showFps)
        {
            drawFpsOverlay(uiScale);
        }
        const ImGuiViewport *vp = ImGui::GetMainViewport();
        const ImGuiWindowFlags fixed = ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoTitleBar;

        if (!state.open)
        {
            ImGui::SetNextWindowPos(vp->WorkPos, ImGuiCond_Always);
            ImGui::Begin("##expand", nullptr, fixed | ImGuiWindowFlags_AlwaysAutoResize);
            if (ImGui::Button(">>"))
                state.open = true;
            ImGui::End();
            return 0.f;
        }

        const float width = std::min(320.f * uiScale, 0.65f * vp->WorkSize.x);
        ImGui::SetNextWindowPos(vp->WorkPos, ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(width, vp->WorkSize.y), ImGuiCond_Always);
        ImGui::Begin("Settings", nullptr, fixed);
        if (ImGui::Button("<<"))
            state.open = false;
        ImGui::SameLine();
        ImGui::TextUnformatted("Settings");
        ImGui::Separator();
        ImGui::Combo("Panel zoom", &state.zoomIndex, "75%\0" "100%\0" "125%\0" "150%\0");

        // playback buttons
        ImGui::SeparatorText("Playback");
        if (ImGui::Button(state.paused ? "Play" : "Pause", ImVec2(60.f * uiScale, 0)))
            state.paused = !state.paused;
        ImGui::SameLine();
        ImGui::BeginDisabled(!state.paused);
        if (ImGui::Button("Next frame"))
            state.stepOnce = true;
        ImGui::SameLine();
        if (ImGui::Button("1 step")) state.stepSubstep = true;
        ImGui::EndDisabled();
        ImGui::SameLine();
        if (ImGui::Button("Reset"))
            state.resetRequested = true;

        ImGui::SliderInt("Steps/frame", &state.displayEvery, 1, 500, "%d", ImGuiSliderFlags_AlwaysClamp);
        ImGui::Text("Sim time: %.3f s", simulation.steps * simulation.settings.timeStep());
        const bool fluid = simulation.settings.physics == Physics::Fluid;
        const bool mochi = simulation.settings.physics == Physics::Mochi;
        int search = int(simulation.usesGridSearch() ? NeighborSearch::Grid : NeighborSearch::Optix);
        ImGui::BeginDisabled(mochi);
        if (ImGui::Combo("Physics search", &search, "OptiX (RT cores)\0CUDA grid\0")) {
            simulation.setNeighborSearch(NeighborSearch(search));
            state.physicsMs = state.renderMs = state.presentMs = state.stepsPerSecond = state.realtimeFactor = 0.f;
            state.accelMs = state.queryMs = state.responseMs = state.integrateMs = state.couplingMs = 0.f;
            std::fill_n(state.frameHistory, 120, 0.f);
            state.historyIndex = 0;
        }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
            ImGui::SetTooltip(mochi ? "The original Mochi baseline uses OptiX."
                                    : "Switch search backends and keep the current simulation state.");
        ImGui::EndDisabled();
        const bool grid = simulation.usesGridSearch();
        ImGui::BeginDisabled(fluid || grid);
        ImGui::Checkbox("Adaptive BVH", &state.adaptiveBvh);
        if ((fluid || grid) && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
            ImGui::SetTooltip(grid ? "Physics search uses the CUDA grid."
                                  : "Fluid updates the BVH when its neighbor lists need refreshing.");
        ImGui::EndDisabled();

        drawSceneTabs(simulation, state, uiScale);
        ImGui::SeparatorText("Rendering");
        if (fluid && state.view == 3) state.view = int(View::Preview);
        ImGui::Combo("View", &state.view, fluid ? "Path traced\0Stable preview\0Particle speed\0"
                                            : "Path traced\0Stable preview\0Particle speed\0Contact state\0");
        ImGui::SliderInt("Samples", &state.samples, 1, 64);
        if (ImGui::Checkbox("OptiX Denoiser", &simulation.denoise)) {
            simulation.toggleDenoise();
        }
        ImGui::Checkbox("Show boundaries", &simulation.showBoundaries);
        drawCustomMatSection(simulation.material, state.view == int(View::Path));
        if (fluid) {
            drawWaterSection(simulation);
            ImGui::PushID("waterMaterial");
            drawCustomMatSection(simulation.waterMaterial, state.view == int(View::Path), "Water Material");
            ImGui::PopID();
        }
        if (state.view == 3)
            ImGui::TextWrapped("Blue: loaded contact; orange: sliding contact; gray: no loaded contact. Any sliding contact wins per grain.");

        ImGui::SeparatorText("Record");
        if (ImGui::Button(state.recording ? "Stop" : "Record", ImVec2(60.f * uiScale, 0)))
            state.recording = !state.recording;
        if (state.recording)
        {
            ImGui::SameLine();
            ImGui::TextColored(ImVec4(1.f, 0.3f, 0.3f, 1.f), "REC  %d frames", state.recordedFrames);
        }

        if (state.tab == SceneTab::Granular)
            drawSceneSection(state, uiScale);
        drawMeshSection(state, uiScale);

        // stat buttons
        ImGui::Checkbox("Show FPS", &state.showFps);
        ImGui::Checkbox("Advanced stats", &state.advancedStats);
        if (state.advancedStats)
        {
            ImGui::Indent();
            ImGui::Text("Physics: %.2f ms", state.physicsMs);
            if (simulation.hasGravel() && state.profilePhases)
                ImGui::Text("Water-gravel coupling: %.3f ms/step", state.couplingMs);
            ImGui::Text("Render:  %.2f ms", state.renderMs);
            ImGui::Text("UI+present: %.2f ms", state.presentMs);
            // ImGui::Text("Steps this frame: %d", state.stepsThisFrame);
            // ImGui::Text("Steps/s: %.0f", state.stepsPerSecond);
            ImGui::Text("Real-time: %.2fx", state.realtimeFactor);
            ImGui::Text("Max speed: %.5f", state.diagnostics.maximumSpeed);
            ImGui::Text("Kinetic energy: %.6f", state.diagnostics.kineticEnergy);
            if (fluid) {
                ImGui::Text("Compression: %.2f%% mean, %.2f%% max", 100.f * state.diagnostics.meanCompression,
                            100.f * state.diagnostics.maxCompression);
                ImGui::Text("Mean fluid neighbors: %.1f", state.diagnostics.meanFluidNeighbors);
                ImGui::Text("Neighbor searches: %u", state.diagnostics.neighborBuilds);
            } else {
                ImGui::Text("Contacts: %u (%u sliding)", state.diagnostics.contacts, state.diagnostics.sliding);
                ImGui::Text("Max spin: %.5f rad/s", state.diagnostics.maximumAngularSpeed);
                ImGui::Text("Rolling limit: %u contacts", state.diagnostics.rollingYielding);
                ImGui::Text("Contact storage: %.2f MiB", state.diagnostics.historyBytes / (1024. * 1024.));
            }
            ImGui::PlotLines("Frame ms", state.frameHistory, 120, state.historyIndex,
                             nullptr, 0.f, 50.f, ImVec2(0, 60.f * uiScale));
            ImGui::Checkbox("Profile phases (slower)", &state.profilePhases);
            if (state.profilePhases)
            {
                ImGui::Text("Per step: index %.3f", state.accelMs);
                ImGui::Text("          query %.3f", state.queryMs);
                ImGui::Text("          response %.3f", state.responseMs);
                ImGui::Text("          integrate %.3f", state.integrateMs);
            }
            else
            {
                ImGui::TextDisabled("(enable to measure per-step phases)");
            }
            ImGui::Unindent();
        }

        const float inset = ImGui::GetWindowWidth();
        ImGui::End();
        return inset;
    }

}
