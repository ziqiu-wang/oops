#pragma once

#include "OptixBackend.h"
#include "OrbitCamera.h"
#include "ContactHistory.h"
#include "FluidSolver.h"
#include "FluidGrains.h"
#include "GpuTimer.h"
#include "bvhOptimizer.h"
#include "MeshCollider.h"
#include "FluidSurface.h"
#include "GridSearch.h"
#include <memory>

namespace oops {

class Simulation {
public:
    Simulation(const std::vector<Particle>& particles, Settings settings = {},
               Response response = Response::Contacts, unsigned contactCapacity = 0,
               NeighborSearch search = NeighborSearch::Optix);
    void computeForces();
    void step(int rebuildEvery = 0); // 0 = refit only, N = rebuild every N steps, -1 = adaptive granular BVH
    void upload(const std::vector<Particle>& particles); // Same count; resets dynamics.
    void resize(const std::vector<Particle>& particles); // any count, resets dynamics
    void setGravel(const std::vector<Particle>& grains, bool locked);
    bool hasGravel() const { return gravel_ != nullptr; }
    NeighborSearch neighborSearch() const { return grid_ ? NeighborSearch::Grid : NeighborSearch::Optix; }
    bool usesGridSearch() const { return grid_ && settings.physics != Physics::Mochi; }
    void setNeighborSearch(NeighborSearch search);
    int gravelSubsteps() const { return hasGravel() && !gravelLocked_ ? gravelSubsteps_ : 0; }
    std::vector<Particle> gravelParticles() const;
    size_t particleCount() const { return particles_.size(); }
    std::vector<Particle> particles() const { return particles_.download(); }
    std::vector<Vec3> forces() const { return forces_.download(); }
    std::vector<Contact> contacts();
    bool validateFluidNeighbors();
    std::vector<uint32_t> render(int width = 800, int height = 600, int samples = 4);
    void renderTo(uint32_t* devicePixels, const Camera& camera, int width = 800, int height = 600, int samples = 4);
    OrbitCamera defaultCamera() const;
    std::vector<Vec3> angularVelocities() const { return omega_.download(); }
    std::vector<Vec3> torques() const { return torques_.download(); }
    std::vector<StoredContact> contactStates() const { return history_.download(); }
    std::vector<ContactState> wallStates() const { return wallHistory_.download(); }
    Diagnostics diagnostics();
    void saveGranularState(const std::string& path) const;
    View view = View::Path;
    bool showBoundaries = true;
    Material material;
    Material waterMaterial{0.f, 0.02f, 1.f, 1.33f, Vec3(1.6f, 0.5f, 0.22f), 0.f, Vec3(0.35f, 0.6f, 0.9f)};
    void setMeshes(const std::vector<TriangleMesh>& worldMeshes, const std::vector<Vec3>& colors = {});
    const std::vector<TriangleMesh>& meshes() const { return meshList_; }
    void toggleDenoise();

    Water water;
    int surfaceTriangles() const { return surfaceShown_ ? surface_.triangles() : 0; }
    float surfaceMs() const { return surfaceMs_; }

    Settings settings;
    Response response;
    Timings timings;
    int steps = 0;

    bool denoise = false;
    bool profile = false;

private:
    DeviceBuffer<Particle> particles_;
    DeviceBuffer<Vec3> forces_, oldAccelerations_;
    DeviceBuffer<Vec3> omega_, torques_;
    DeviceBuffer<unsigned> contactFlags_;
    DeviceBuffer<ContactState> wallHistory_;
    ContactHistory history_;
    bool forcesReady_ = false;
    bool renderDirty_ = false;
    std::unique_ptr<GridSearch> grid_;
    float grainCellWidth_ = 0.f;
    std::unique_ptr<FluidSolver> fluid_;
    std::unique_ptr<Simulation> gravel_;
    FluidGrains coupling_;
    bool gravelLocked_ = false;
    int gravelSubsteps_ = 0;
    void granularForces(bool advance);
    void prepareRender();
    void updateAccel(int rebuildEvery);
    void beginQueryTimer();
    void endQueryTimer();
    void reportBvhCosts();

    // Adaptive BVH schedule. The GPU timers force a sync, so they only run when it is enabled.
    GpuTimer accelGpu_, queryGpu_;
    bvhOptimizer bvhOptimizer_;
    bool adaptiveBvh_ = false, lastRebuilt_ = false;
    float lastAccelMs_ = 0.f, lastQueryMs_ = 0.f;
    std::unique_ptr<OptixBackend> backend_;

    MeshCollider meshes_;
    std::vector<TriangleMesh> meshList_;
    void refreshMeshes();

    FluidSurface surface_;
    Water builtWater_;
    float fluidSpacing_ = 0.f, surfaceMs_ = 0.f;
    bool surfaceDirty_ = true, surfaceShown_ = false;
    void updateSurface(View display);

};

void writeImage(const std::string& path, int width, int height,
                const std::vector<uint32_t>& pixels);

} // namespace oops
