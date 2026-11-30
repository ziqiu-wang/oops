#include "OptixBackend.h"
#include "Granular.h"
#include <cuda.h>
#include <owl/owl.h>
#include <algorithm>

extern "C" char OptixPrograms_ptx[];

namespace oops {

struct OptixBackend::Impl {
    OWLContext context;
    OWLGroup geometryGroup, world;
    OWLGeom geometry;
    OWLRayGen query, image;
    OWLParams params;
    cudaEvent_t cudaReady, accelReady;

    Impl(Particle* particles, int count) {
        context = owlContextCreate(nullptr, 1);
        cudaCheck(cudaEventCreateWithFlags(&cudaReady, cudaEventDisableTiming));
        cudaCheck(cudaEventCreateWithFlags(&accelReady, cudaEventDisableTiming));
        owlContextSetRayTypeCount(context, 2);
        OWLModule module = owlModuleCreate(context, OptixPrograms_ptx);
        OWLVarDecl geometryVars[] = {
            {"particles", OWL_RAW_POINTER, OWL_OFFSETOF(GeometryData, particles)},
            {"neighborRadius", OWL_FLOAT, OWL_OFFSETOF(GeometryData, neighborRadius)},
            {nullptr}
        };
        OWLGeomType type = owlGeomTypeCreate(context, OWL_GEOMETRY_USER,
                                             sizeof(GeometryData), geometryVars, -1);
        owlGeomTypeSetBoundsProg(type, module, "proxyBounds");
        owlGeomTypeSetIntersectProg(type, 0, module, "collision");
        owlGeomTypeSetIntersectProg(type, 1, module, "sphere");
        owlGeomTypeSetClosestHit(type, 1, module, "surface");
        OWLVarDecl noVars[] = {{nullptr}};
        query = owlRayGenCreate(context, module, "query", 0, noVars, -1);
        image = owlRayGenCreate(context, module, "image", 0, noVars, -1);
        OWLMissProg miss = owlMissProgCreate(context, module, "sky", 0, noVars, -1);
        owlMissProgSet(context, 1, miss);
        OWLVarDecl paramsVars[] = {{"data", OWL_USER_TYPE(LaunchData), 0}, {nullptr}};
        params = owlParamsCreate(context, sizeof(LaunchData), paramsVars, -1);
        owlBuildPrograms(context);

        geometry = owlGeomCreate(context, type);
        owlGeomSetPrimCount(geometry, count);
        owlGeomSetPointer(geometry, "particles", particles);
        owlGeomSet1f(geometry, "neighborRadius", 0.f);
        unsigned flags = OPTIX_BUILD_FLAG_ALLOW_UPDATE | OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
        geometryGroup = owlUserGeomGroupCreate(context, 1, &geometry, flags);
        owlGroupBuildAccel(geometryGroup);
        world = owlInstanceGroupCreate(context, 1, &geometryGroup, nullptr, nullptr,
                                       OWL_MATRIX_FORMAT_OWL, flags);
        owlGroupBuildAccel(world);
        owlBuildPipeline(context);
        owlBuildSBT(context);
    }
    ~Impl() {
        owlContextDestroy(context);
        cudaEventDestroy(cudaReady);
        cudaEventDestroy(accelReady);
    }

    void run(OWLRayGen program, const LaunchData& data, int width, int height) {
        owlParamsSetRaw(params, "data", &data);
        owlLaunch2D(program, width, height, params);
    }
};

OptixBackend::OptixBackend(Particle* particles, int count, unsigned capacity)
    : impl_(std::make_unique<Impl>(particles, count)), particleCount_(count),
      initialCapacity_(capacity ? capacity : std::max(1, count * 16)) {
    launch_.particles = particles;
    launch_.world = owlGroupGetTraversable(impl_->world, 0);
}

OptixBackend::~OptixBackend() = default;

// for custom scene
void OptixBackend::resize(Particle* particles, int count) {
    owlGeomSetPrimCount(impl_->geometry, count);
    owlGeomSetPointer(impl_->geometry, "particles", particles);
    owlGroupBuildAccel(impl_->geometryGroup);
    owlGroupBuildAccel(impl_->world);
    owlBuildSBT(impl_->context);
    particleCount_ = count;
    launch_.particles = particles;
    launch_.world = owlGroupGetTraversable(impl_->world, 0);
}

void OptixBackend::waitForCuda() {
    auto contextStream = owlContextGetStream(impl_->context, 0);
    auto launchStream = owlParamsGetCudaStream(impl_->params, 0);
    cudaCheck(cudaEventRecord(impl_->cudaReady, nullptr));
    cudaCheck(cudaStreamWaitEvent(contextStream, impl_->cudaReady));
    cudaCheck(cudaStreamWaitEvent(launchStream, impl_->cudaReady));
    cudaCheck(cudaEventRecord(impl_->accelReady, contextStream));
    cudaCheck(cudaStreamWaitEvent(launchStream, impl_->accelReady));
}

void OptixBackend::setView(View view, const unsigned* contactFlags, RenderBoundaries boundaries) {
    launch_.view = view;
    launch_.contactFlags = contactFlags;
    launch_.boundaries = boundaries;
}

void OptixBackend::update(bool rebuild) {
    if (rebuild) {
        owlGroupBuildAccel(impl_->geometryGroup);
        owlGroupBuildAccel(impl_->world);
    } else {
        owlGroupRefitAccel(impl_->geometryGroup);
        owlGroupRefitAccel(impl_->world);
    }
    launch_.world = owlGroupGetTraversable(impl_->world, 0);
}

unsigned OptixBackend::findContacts(const Settings& settings) {
    launch_.settings = settings;
    return findPairs();
}

void OptixBackend::setNeighborRadius(float radius) {
    owlGeomSet1f(impl_->geometry, "neighborRadius", radius);
}

unsigned OptixBackend::findNeighbors(float radius) {
    launch_.neighborRadius = radius;
    unsigned count = findPairs();
    launch_.neighborRadius = 0.f;
    return count;
}

unsigned OptixBackend::findPairs() {
    if (contacts_.size() == 0) contacts_.resize(initialCapacity_);
    launch_.emitContacts = true;
    launch_.contactCount = counter_.data();
    for (;;) {
        counter_.clear();
        launch_.contacts = contacts_.data();
        launch_.capacity = static_cast<unsigned>(contacts_.size());
        impl_->run(impl_->query, launch_, particleCount_, 1);
        contactCount_ = counter_.download()[0];
        if (contactCount_ <= contacts_.size()) return contactCount_;
        contacts_.resize(std::max<size_t>(contactCount_, contacts_.size() * 2));
    }
}

void OptixBackend::accumulateForces(Vec3* forces, const Settings& settings) {
    launch_.settings = settings;
    launch_.contact = contactParameters(settings);
    launch_.emitContacts = false;
    launch_.forces = forces;
    impl_->run(impl_->query, launch_, particleCount_, 1);
}

std::vector<Contact> OptixBackend::contacts() const {
    auto result = contacts_.download(contactCount_);
    std::sort(result.begin(), result.end());
    return result;
}

void OptixBackend::renderTo(const Camera& camera, uint32_t* devicePixels,
                            int width, int height, int samples) {
    launch_.pixels = devicePixels;
    launch_.camera = camera;
    launch_.samples = samples;
    impl_->run(impl_->image, launch_, width, height);
}

std::vector<uint32_t> OptixBackend::render(const Camera& camera, int width,
                                          int height, int samples) {
    if (pixels_.size() != size_t(width) * height) pixels_.resize(size_t(width) * height);
    renderTo(camera, pixels_.data(), width, height, samples);
    return pixels_.download();
}

cudaStream_t OptixBackend::launchStream() const {
    return static_cast<cudaStream_t>(owlParamsGetCudaStream(impl_->params, 0));
}

} // namespace oops
