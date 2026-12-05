#pragma once
#include "Simulation.h"
#include "Scene.h"

namespace oops
{

    enum class SceneTab { Granular, Fluid, Interaction };
    enum class FluidPreset { DamBreak, Pool, InputFile };

    struct FluidSceneControls
    {
        Settings settings;
        int particleCount = 0;
        std::string error;
    };

    struct MeshItem
    {
        std::string path;
        TriangleMesh local;
        int shape = -1;
        float opening = 0.2f; // for funnel
        float size = 0.5f;
        Vec3 position{0.5f, 0.5f, 0.5f};
        Vec3 rotation{0.f};
        Vec3 color{0.5f, 0.5f, 0.5f};
    };

    struct PanelState
    {
        int zoomIndex = 1;
        int displayEvery = 50;

        bool open = true;
        bool showFps = true; // iterations per second where one iteration includes [N physics steps] + [OptiX render] + [ImGui] + [present]

        bool profilePhases = false;
        bool advancedStats = false;
        float physicsMs = 0.f, renderMs = 0.f, presentMs = 0.f;
        float accelMs = 0.f, queryMs = 0.f, responseMs = 0.f, integrateMs = 0.f;
        float couplingMs = 0.f;
        int stepsThisFrame = 0;
        float frameHistory[120] = {};
        int historyIndex = 0;

        // more stats
        float stepsPerSecond = 0.f;
        float realtimeFactor = 0.f;

        // playback tools
        bool paused = false;
        bool stepOnce = false;
        bool stepSubstep = false;
        SceneTab tab = SceneTab::Granular;
        bool selectInitialTab = true;
        Settings granular;
        int view = 0, samples = 4;
        Diagnostics diagnostics;
        bool resetRequested = false;
        bool recording = false;
        int recordedFrames = 0;
        bool adaptiveBvh = false;

        // scene builder
        SceneDesc scene;
        int selectedBlock = 0;
        int presetIndex = -1;
        bool applySceneRequested = false;
        std::string sceneStatus;

        FluidPreset fluidPreset = FluidPreset::DamBreak;
        int fluidInputCount = 0;
        FluidSceneControls fluid, interaction;
        int gravelCount = 16;
        float gravelRadius = 0.f;
        bool lockGravel = false;

        std::vector<MeshItem> meshes;
        int selectedMesh = -1;
        char meshPath[260] = "";
        std::string meshError;
        bool meshesChanged = false;
        int newShape = 2;

    };

    float drawPanel(Simulation &simulation, PanelState &state, float uiScale);

}
