#include "Simulation.h"
#include "Granular.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>

namespace oops
{
    namespace
    {
        using Clock = std::chrono::steady_clock;
        double elapsed(Clock::time_point start)
        {
            return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        }

        void syncIf(bool on)
        {
            if (on)
                cudaDeviceSynchronize();
        }
    }

    Simulation::Simulation(const std::vector<Particle> &particles, Settings configuration,
                           Response mode, unsigned capacity, NeighborSearch search)
        : settings(configuration), response(mode), forces_(particles.size()),
          oldAccelerations_(particles.size())
    {
        if (particles.empty())
            throw std::runtime_error("A simulation needs at least one particle.");
        particles_.upload(particles);
        forces_.clear();
        oldAccelerations_.clear();
        backend_ = std::make_unique<OptixBackend>(particles_.data(), int(particles.size()), capacity);
        if (search == NeighborSearch::Grid) grid_ = std::make_unique<GridSearch>();
        if (settings.physics != Physics::Mochi) upload(particles);
    }

    void Simulation::computeForces()
    {
        if (fluid_) return;
        if (hasGranularContacts(settings.physics)) {
            // Preserve cached half-step forces. Inspection must not change the next kick.
            if (!forcesReady_) granularForces(false);
            return;
        }
        resetForces(particles_.data(), forces_.data(), int(particles_.size()), settings.gravity);
        syncIf(profile);
        auto start = Clock::now();
        beginQueryTimer();
        if (response == Response::Fused)
        {
            backend_->accumulateForces(forces_.data(), settings);
            endQueryTimer();
            syncIf(profile);
            timings.query += elapsed(start);
        }
        else
        {
            unsigned count = backend_->findContacts(settings);
            endQueryTimer();
            syncIf(profile);
            timings.query += elapsed(start);
            start = Clock::now();
            applyContacts(particles_.data(), forces_.data(), backend_->deviceContacts(), count, settings);
            syncIf(profile);
            timings.response += elapsed(start);
        }
        meshes_.apply(particles_.data(), nullptr, forces_.data(), nullptr, nullptr, int(particles_.size()), settings);
    }

        void Simulation::setMeshes(const std::vector<TriangleMesh> &worldMeshes, const std::vector<Vec3> &colors)
    {
        meshList_ = worldMeshes;
        backend_->setMeshes(meshList_, colors);
        refreshMeshes();
        if (gravel_) gravel_->setMeshes(worldMeshes, colors);
    }

    void Simulation::refreshMeshes()
    {
        float margin = 0.f;
        for (const auto &p : particles())
            margin = std::max(margin, p.radius);
        meshes_.set(meshList_, margin);
        forcesReady_ = false;
    }

    void Simulation::setGravel(const std::vector<Particle>& grains, bool locked)
    {
        if (grains.empty()) {
            if (gravel_) backend_->setRenderParticles(nullptr, 0);
            gravel_.reset();
            return;
        }
        if (!fluid_ || !(settings.dt > 0.f && std::isfinite(settings.dt)))
            throw std::runtime_error("Gravel coupling requires fluid physics and a positive grain timestep.");
        Settings granular = settings;
        granular.physics = Physics::History;
        gravelSubsteps_ = std::max(1, int(std::ceil(double(settings.fluid.dt) / settings.dt - 1.e-5)));
        granular.dt = settings.fluid.dt / gravelSubsteps_;
        auto next = std::make_unique<Simulation>(grains, granular, Response::Contacts, 0,
            grid_ ? NeighborSearch::Grid : NeighborSearch::Optix);
        backend_->setRenderParticles(nullptr, 0);
        gravel_ = std::move(next);
        gravelLocked_ = locked;
        if (!meshList_.empty()) gravel_->setMeshes(meshList_, {});
        backend_->setRenderParticles(gravel_->particles_.data(), int(grains.size()));
    }

    std::vector<Particle> Simulation::gravelParticles() const
    {
        return gravel_ ? gravel_->particles() : std::vector<Particle>{};
    }

    void Simulation::setNeighborSearch(NeighborSearch search)
    {
        if (search == neighborSearch()) return;
        cudaCheck(cudaDeviceSynchronize());
        if (search == NeighborSearch::Grid)
            grid_ = std::make_unique<GridSearch>();
        else
            grid_.reset();
        adaptiveBvh_ = false;
        bvhOptimizer_ = bvhOptimizer{};
        if (fluid_) {
            fluid_->invalidateNeighbors();
        } else if (!grid_ && hasGranularContacts(settings.physics)) {
            // The grid can advance positions without updating the OptiX tree.
            backend_->waitForCuda();
            backend_->update(false);
            renderDirty_ = false;
        }
        if (gravel_) gravel_->setNeighborSearch(search);
    }

    void Simulation::step(int rebuildEvery)
    {
        if (usesGridSearch()) rebuildEvery = 0;
        if (fluid_) {
            ++steps;
            if (gravel_) {
                gravel_->profile = profile;
                auto start = Clock::now();
                coupling_.begin(gravel_->particles_.data(), int(gravel_->particleCount()),
                                int(particleCount()), gravelLocked_);
                syncIf(profile);
                timings.coupling += elapsed(start);
                if (!gravelLocked_) {
                    Timings before = gravel_->timings;
                    for (int substep = 0; substep < gravelSubsteps_; ++substep) gravel_->step(rebuildEvery);
                    timings.integrate += gravel_->timings.integrate - before.integrate;
                    timings.accel += gravel_->timings.accel - before.accel;
                    timings.query += gravel_->timings.query - before.query;
                    timings.response += gravel_->timings.response - before.response;
                }
            }
            fluid_->step(particles_.data(), settings, *backend_, rebuildEvery > 0 && steps % rebuildEvery == 0,
                         profile, timings, gravel_ ? &coupling_ : nullptr, grid_.get());
            if (gravel_ && !gravelLocked_) gravel_->forcesReady_ = false;
            renderDirty_ = true;
            surfaceDirty_ = true;
            return;
        }
        if (hasGranularContacts(settings.physics)) {
            computeForces();
            auto start = Clock::now();
            kickDrift(particles_.data(), omega_.data(), forces_.data(), torques_.data(),
                      int(particles_.size()), settings.dt, true);
            syncIf(profile);
            timings.integrate += elapsed(start);
            ++steps;
            if (grid_) {
                renderDirty_ = true;
            } else {
                updateAccel(rebuildEvery);
            }
            granularForces(true);
            reportBvhCosts();
            start = Clock::now();
            kickDrift(particles_.data(), omega_.data(), forces_.data(), torques_.data(),
                      int(particles_.size()), settings.dt, false);
            syncIf(profile);
            timings.integrate += elapsed(start);
            return;
        }
        auto start = Clock::now();
        integrate(particles_.data(), forces_.data(), oldAccelerations_.data(),
                  int(particles_.size()), settings);
        syncIf(profile);
        timings.integrate += elapsed(start);
        ++steps;
        updateAccel(rebuildEvery);
        computeForces();
        reportBvhCosts();
    }

    void Simulation::updateAccel(int rebuildEvery)
    {
        adaptiveBvh_ = rebuildEvery < 0;
        lastRebuilt_ = adaptiveBvh_ ? bvhOptimizer_.rebuild() : rebuildEvery > 0 && steps % rebuildEvery == 0;
        backend_->waitForCuda();
        auto start = Clock::now();
        if (adaptiveBvh_)
            accelGpu_.begin(backend_->launchStream());
        backend_->update(lastRebuilt_);
        if (adaptiveBvh_)
        {
            accelGpu_.end(backend_->launchStream());
            lastAccelMs_ = accelGpu_.elapsedTime();
            timings.bvh += lastAccelMs_;
        }
        syncIf(profile);
        timings.accel += elapsed(start);
    }

    void Simulation::beginQueryTimer()
    {
        if (adaptiveBvh_)
            queryGpu_.begin(backend_->launchStream());
    }

    void Simulation::endQueryTimer()
    {
        if (!adaptiveBvh_)
            return;
        queryGpu_.end(backend_->launchStream());
        lastQueryMs_ = queryGpu_.elapsedTime();
    }

    void Simulation::reportBvhCosts()
    {
        if (adaptiveBvh_)
            bvhOptimizer_.update(lastRebuilt_, lastAccelMs_, lastQueryMs_);
    }

    void Simulation::upload(const std::vector<Particle> &particles)
    {
        if (particles.size() != particles_.size())
            throw std::runtime_error("upload() keeps particle IDs and count fixed.");
        setGravel({}, false);
        if (settings.physics == Physics::Fluid)
            fluid_ = std::make_unique<FluidSolver>(particles, settings, *backend_);
        else {
            fluid_.reset();
            backend_->setNeighborRadius(0.f);
        }
        renderDirty_ = false;
        surfaceDirty_ = true;
        fluidSpacing_ = settings.fluid.spacing > 0.f ? settings.fluid.spacing : std::cbrt(particles[0].mass / settings.fluid.restDensity);
        particles_.upload(particles);
        if (!meshList_.empty())
            refreshMeshes();
        forces_.clear();
        oldAccelerations_.clear();
        history_.reset();
        bvhOptimizer_ = bvhOptimizer{};
        adaptiveBvh_ = false;
        forcesReady_ = false;
        if (hasGranularContacts(settings.physics)) {
            if (response != Response::Contacts)
                throw std::runtime_error("Granular physics requires --response contacts.");
            omega_.resize(particles.size());
            torques_.resize(particles.size());
            contactFlags_.resize(particles.size());
            wallHistory_.resize(6 * particles.size());
            omega_.clear();
            torques_.clear();
            contactFlags_.clear();
            wallHistory_.clear();
            float largestRadius = 0.f;
            double radiusSum = 0.;
            for (const auto& particle : particles) {
                largestRadius = std::max(largestRadius, particle.radius);
                radiusSum += particle.radius;
            }
            // Use the usual grain diameter without giving large grains a huge stencil.
            grainCellWidth_ = std::max(largestRadius, float(2. * radiusSum / particles.size()));
        }
        backend_->waitForCuda();
        backend_->update(true);
        steps = 0;
        timings = {};
        if (hasGranularContacts(settings.physics)) {
            computeForces();
            cudaCheck(cudaDeviceSynchronize());
            timings = {};
        }
    }

    void Simulation::resize(const std::vector<Particle> &particles)
    {
        if (particles.empty()) {
            throw std::runtime_error("Simulation needs at least one particle.");
        }
        if (particles.size() == particles_.size()) {
            upload(particles);
            return;
        }
        cudaDeviceSynchronize(); // the GPU must finish with the old buffers before they are freed
        particles_.upload(particles);
        forces_.resize(particles.size());
        oldAccelerations_.resize(particles.size());
        backend_->resize(particles_.data(), int(particles.size()));
        upload(particles); // resizes friction state and resets the dynamics
    }

    std::vector<Contact> Simulation::contacts()
    {
        if (fluid_) return {};
        if (grid_ && hasGranularContacts(settings.physics)) {
            int count = int(particles_.size());
            grid_->build(particles_.data(), count, grainCellWidth_);
            unsigned found = grid_->findPairs(particles_.data(), count, 0.f, settings.strictUpstream);
            auto pairs = grid_->pairs().download(found);
            std::sort(pairs.begin(), pairs.end());
            return pairs;
        }
        if (settings.physics != Physics::Mochi) backend_->waitForCuda();
        backend_->findContacts(settings);
        return backend_->contacts();
    }

    bool Simulation::validateFluidNeighbors() {
        return fluid_->validateNeighbors(particles_.data(), *backend_, grid_.get());
    }

    OrbitCamera Simulation::defaultCamera() const
    {
        float scale = settings.boxWidth > 0.f ? settings.boxWidth : 1.f;
        Vec3 target = scale * Vec3(0.5f, 0.35f, 0.5f);
        Vec3 eye = scale * Vec3(1.8f, 1.35f, 1.95f);
        if (settings.walls == 4) eye = target + 2.5f * (eye - target);
        return OrbitCamera(eye, target, 0.45f);
    }

    void Simulation::prepareRender() {
        View display = fluid_ && view == View::Contacts ? View::Preview : view;
        unsigned visibleWalls = showBoundaries && settings.boxWidth > 0.f ? settings.walls : 0;
        backend_->setView(display, hasGranularContacts(settings.physics) ? contactFlags_.data() : nullptr,
                          {settings.boxWidth, visibleWalls});
        backend_->setMaterial(material);
        backend_->setWaterMaterial(waterMaterial);
        updateSurface(display);
        backend_->waitForCuda();
        if (renderDirty_) {
            backend_->update(false);
            renderDirty_ = false;
        }
    }

    void Simulation::updateSurface(View display)
    {
        bool show = fluid_ && water.surface && (display == View::Path || display == View::Preview);
        Water scaled = water;
        scaled.absorption = water.absorption / (settings.boxWidth > 0.f ? settings.boxWidth : 1.f);
        backend_->setWater(scaled, show);
        if (!show) {
            if (surfaceShown_) backend_->setFluidSurface(nullptr, nullptr, -1);
            surfaceShown_ = false;
            return;
        }
        bool reshaped = builtWater_.resolution != water.resolution || builtWater_.smoothing != water.smoothing
                     || builtWater_.thickness != water.thickness || builtWater_.blur != water.blur;
        if (surfaceShown_ && !surfaceDirty_ && !reshaped) return;
        auto start = Clock::now();
        surface_.build(particles_.data(), int(particles_.size()), fluidSpacing_, water);
        backend_->setFluidSurface(surface_.vertices(), surface_.normals(), surface_.triangles());
        surfaceMs_ = float(elapsed(start));
        builtWater_ = water;
        surfaceDirty_ = false;
        surfaceShown_ = true;
    }

    std::vector<uint32_t> Simulation::render(int width, int height, int samples)
    {
        prepareRender();
        return backend_->render(defaultCamera().camera(), width, height, samples);
    }

    void Simulation::renderTo(uint32_t *devicePixels, const Camera &camera,
                              int width, int height, int samples)
    {
        prepareRender();
        backend_->renderTo(camera, devicePixels, width, height, samples);
    }

    void Simulation::granularForces(bool advance) {
        int count = int(particles_.size());
        resetGranular(particles_.data(), forces_.data(), torques_.data(), contactFlags_.data(),
                      count, settings.gravity);
        if (grid_) {
            syncIf(profile);
            auto start = Clock::now();
            grid_->build(particles_.data(), count, grainCellWidth_);
            syncIf(profile);
            timings.accel += elapsed(start);
        }
        auto start = Clock::now();
        beginQueryTimer();
        unsigned pairs = grid_ ? grid_->findPairs(particles_.data(), count, 0.f, settings.strictUpstream)
                               : backend_->findContacts(settings);
        endQueryTimer();
        timings.query += elapsed(start);
        start = Clock::now();
        history_.apply(particles_.data(), omega_.data(), forces_.data(), torques_.data(),
                       contactFlags_.data(), grid_ ? grid_->pairs().data() : backend_->deviceContacts(),
                       pairs, settings, advance);
        applyWalls(particles_.data(), omega_.data(), forces_.data(), torques_.data(),
                   contactFlags_.data(), wallHistory_.data(), count, settings, advance);
        meshes_.apply(particles_.data(), omega_.data(), forces_.data(), torques_.data(), contactFlags_.data(), count, settings);
        syncIf(profile);
        timings.response += elapsed(start);
        forcesReady_ = true;
    }

    Diagnostics Simulation::diagnostics() {
        Diagnostics result;
        auto state = particles();
        bool granular = hasGranularContacts(settings.physics);
        auto angular = granular ? omega_.download() : std::vector<Vec3>{};
        for (size_t i = 0; i < state.size(); ++i) {
            const auto& p = state[i];
            float speed2 = dot(p.velocity, p.velocity);
            result.maximumSpeed = std::max(result.maximumSpeed, std::sqrt(speed2));
            result.kineticEnergy += 0.5 * p.mass * speed2;
            if (granular)
            {
                result.kineticEnergy += 0.2 * p.mass * p.radius * p.radius * dot(angular[i], angular[i]);
                result.maximumAngularSpeed = std::max(result.maximumAngularSpeed, length(angular[i]));
            }
        }
        auto addState = [&](const ContactState& contact) {
            if (contact.normalForce > 0.f) {
                ++result.contacts;
                result.sliding += contact.sliding;
                result.rollingYielding += contact.rollingYielding;
            }
        };
        if (fluid_) fluid_->diagnostics(result);
        else if (settings.physics == Physics::Mochi) result.contacts = unsigned(contacts().size());
        else {
            for (auto contact : contactStates()) addState(contact.state);
            for (auto contact : wallStates()) addState(contact);
            result.historyBytes = history_.bytes() + wallHistory_.size() * sizeof(ContactState);
        }
        return result;
    }

    void Simulation::saveGranularState(const std::string& path) const {
        if (!hasGranularContacts(settings.physics)) return;
        auto angular = angularVelocities();
        auto torque = torques();
        std::ofstream rotation(path + ".rotation.csv");
        if (!rotation) throw std::runtime_error("Could not write angular state: " + path);
        rotation << "id,wx,wy,wz,tx,ty,tz\n" << std::setprecision(9);
        for (size_t i = 0; i < angular.size(); ++i)
            rotation << i << ',' << angular[i].x << ',' << angular[i].y << ',' << angular[i].z
                     << ',' << torque[i].x << ',' << torque[i].y << ',' << torque[i].z << '\n';
        auto writeContact = [](std::ostream& out, unsigned a, unsigned b, const ContactState& c) {
            out << a << ',' << b << ',' << c.displacement.x << ',' << c.displacement.y << ','
                << c.displacement.z << ',' << c.tangentialForce.x << ',' << c.tangentialForce.y
                << ',' << c.tangentialForce.z << ',' << c.normalForce << ',' << c.sliding
                << ',' << c.rollingDisplacement.x << ',' << c.rollingDisplacement.y << ',' << c.rollingDisplacement.z
                << ',' << c.rollingTorque.x << ',' << c.rollingTorque.y << ',' << c.rollingTorque.z
                << ',' << c.rollingYielding << '\n';
        };
        std::ofstream pairs(path + ".contacts.csv"), walls(path + ".walls.csv");
        if (!pairs || !walls) throw std::runtime_error("Could not write contact state: " + path);
        const char* header = "a,b,sx,sy,sz,ftx,fty,ftz,fn,sliding,rsx,rsy,rsz,rtx,rty,rtz,rolling_yielding\n";
        pairs << header << std::setprecision(9);
        walls << header << std::setprecision(9);
        for (auto contact : contactStates())
            writeContact(pairs, unsigned(contact.key >> 32), unsigned(contact.key), contact.state);
        auto wall = wallStates();
        for (size_t i = 0; i < wall.size(); ++i)
            if (wall[i].normalForce > 0.f) writeContact(walls, unsigned(i / 6), unsigned(i % 6), wall[i]);
    }

    void Simulation::toggleDenoise() {
        backend_->setDenoise(denoise);
    }

} // namespace oops
