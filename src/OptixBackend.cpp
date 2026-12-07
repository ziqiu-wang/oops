#include "OptixBackend.h"
#include "Granular.h"
#include "Denoise.h"
#include <cuda.h>
#include <owl/owl.h>
#include <algorithm>
#include <optix_stubs.h>
#include <optix_function_table_definition.h>

extern "C" char OptixPrograms_ptx[];

namespace oops {

struct OptixBackend::Impl {
    OWLContext context;
    OWLGroup geometryGroup, world;
    OWLGeom geometry;
    OWLGeomType particleType, meshType, fluidType;
    OWLGeom fluid = nullptr;
    OWLGroup fluidGroup = nullptr;
    OWLBuffer fluidVertices = nullptr, fluidIndices = nullptr;
    size_t fluidCapacity = 0;
    const Vec3* fluidNormals = nullptr;
    OWLGroup meshGroup = nullptr, renderWorld = nullptr;
    OWLGeom gravel = nullptr;
    OWLGroup gravelGroup = nullptr;
    std::vector<OWLGeom> meshGeoms;
    std::vector<OWLBuffer> meshBuffers;
    OWLRayGen query, image;
    OWLParams params;
    cudaEvent_t cudaReady, accelReady;
    OptixDenoiser denoiser = nullptr;
    int dnWidth = 0, dnHeight = 0;
    CUdeviceptr denoiserState = 0, scratch = 0;
    size_t denoiserStateBytes = 0, scratchBytes = 0;
    

    Impl(Particle* particles, int count) {
        context = owlContextCreate(nullptr, 1);
        cudaCheck(cudaEventCreateWithFlags(&cudaReady, cudaEventDisableTiming));
        cudaCheck(cudaEventCreateWithFlags(&accelReady, cudaEventDisableTiming));
        owlContextSetRayTypeCount(context, 2);
        OWLModule module = owlModuleCreate(context, OptixPrograms_ptx);
        OWLVarDecl geometryVars[] = {
            {"particles", OWL_RAW_POINTER, OWL_OFFSETOF(GeometryData, particles)},
            {"neighborRadius", OWL_FLOAT, OWL_OFFSETOF(GeometryData, neighborRadius)},
            {"gravel", OWL_BOOL, OWL_OFFSETOF(GeometryData, gravel)},
            {nullptr}
        };
        particleType = owlGeomTypeCreate(context, OWL_GEOMETRY_USER, sizeof(GeometryData), geometryVars, -1);
        owlGeomTypeSetBoundsProg(particleType, module, "proxyBounds");
        owlGeomTypeSetIntersectProg(particleType, 0, module, "collision");
        owlGeomTypeSetIntersectProg(particleType, 1, module, "sphere");
        owlGeomTypeSetClosestHit(particleType, 1, module, "surface");
        OWLVarDecl fluidVars[] = {
            {"vertices", OWL_BUFPTR, OWL_OFFSETOF(FluidGeomData, vertices)},
            {"normals", OWL_RAW_POINTER, OWL_OFFSETOF(FluidGeomData, normals)},
            {nullptr}
        };
        fluidType = owlGeomTypeCreate(context, OWL_TRIANGLES, sizeof(FluidGeomData), fluidVars, -1);
        owlGeomTypeSetClosestHit(fluidType, 1, module, "fluidSurface");
        OWLVarDecl meshVars[] = {
            {"vertices", OWL_BUFPTR, OWL_OFFSETOF(MeshGeomData, vertices)},
            {"triangles", OWL_BUFPTR, OWL_OFFSETOF(MeshGeomData, triangles)},
            {"color", OWL_FLOAT3, OWL_OFFSETOF(MeshGeomData, color)},
            {nullptr}
        };
        meshType = owlGeomTypeCreate(context, OWL_TRIANGLES, sizeof(MeshGeomData), meshVars, -1);
        owlGeomTypeSetClosestHit(meshType, 1, module, "meshSurface");
        OWLVarDecl noVars[] = {{nullptr}};
        query = owlRayGenCreate(context, module, "query", 0, noVars, -1);
        image = owlRayGenCreate(context, module, "image", 0, noVars, -1);
        OWLMissProg miss = owlMissProgCreate(context, module, "sky", 0, noVars, -1);
        owlMissProgSet(context, 1, miss);
        OWLVarDecl paramsVars[] = {{"data", OWL_USER_TYPE(LaunchData), 0}, {nullptr}};
        params = owlParamsCreate(context, sizeof(LaunchData), paramsVars, -1);
        owlBuildPrograms(context);

        geometry = owlGeomCreate(context, particleType);
        owlGeomSetPrimCount(geometry, count);
        owlGeomSetPointer(geometry, "particles", particles);
        owlGeomSet1f(geometry, "neighborRadius", 0.f);
        owlGeomSet1b(geometry, "gravel", false);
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
        if (denoiser) optixDenoiserDestroy(denoiser);
        if (denoiserState) cudaFree(reinterpret_cast<void*>(denoiserState));
        if (scratch) cudaFree(reinterpret_cast<void*>(scratch));
        owlContextDestroy(context);
        cudaEventDestroy(cudaReady);
        cudaEventDestroy(accelReady);
    }

    void run(OWLRayGen program, const LaunchData& data, int width, int height) {
        owlParamsSetRaw(params, "data", &data);
        owlLaunch2D(program, width, height, params);
    }

    void createDenoiser() {
        if (denoiser) return; // already created 
        static bool optixReady = false;
        if (!optixReady) {
            if (optixInit() != OPTIX_SUCCESS) throw std::runtime_error("optixInit failed");
            optixReady = true;
        }
        OptixDenoiserOptions opt{};
        // use guides?
        opt.guideAlbedo = 0;
        opt.guideNormal = 1;
        OptixResult r = optixDenoiserCreate(owlContextGetOptixContext(context, 0), OPTIX_DENOISER_MODEL_KIND_HDR, &opt, &denoiser);
        if (r != OPTIX_SUCCESS) throw std::runtime_error("optixDenoiserCreate failed");
    }

    void setupDenoiser(int w, int h) {
        if (w == dnWidth && h == dnHeight) return;

        // else set up for current image size 

        cudaCheck(cudaDeviceSynchronize()); 
        // since CUdeviceptr is an integer & need pointer for cudaFree
        if (denoiserState) cudaFree(reinterpret_cast<void*>(denoiserState)); 
        if (scratch) cudaFree(reinterpret_cast<void*>(scratch));

        // compute GPU memory resources needed to execute denoiser
        OptixDenoiserSizes returnSizes;
        if (optixDenoiserComputeMemoryResources(denoiser, w, h, &returnSizes) != OPTIX_SUCCESS)
            throw std::runtime_error("optixDenoiserComputeMemoryResources failed");

        denoiserStateBytes = returnSizes.stateSizeInBytes;
        scratchBytes = returnSizes.withoutOverlapScratchSizeInBytes;
        cudaCheck(cudaMalloc(reinterpret_cast<void**>(&denoiserState), denoiserStateBytes));
        cudaCheck(cudaMalloc(reinterpret_cast<void**>(&scratch), scratchBytes));

        cudaStream_t stream = owlParamsGetCudaStream(params, 0);
        if (optixDenoiserSetup(denoiser, stream, w, h, denoiserState, denoiserStateBytes, scratch, scratchBytes) != OPTIX_SUCCESS)
            throw std::runtime_error("optixDenoiserSetup failed");

        dnWidth = w;
        dnHeight = h;
    }

    void invokeDenoiser(int w, int h, CUdeviceptr noisy, CUdeviceptr normal, CUdeviceptr denoised) {

        cudaStream_t stream = owlParamsGetCudaStream(params, 0);

        OptixDenoiserParams dnParams{}; // default params

        OptixDenoiserGuideLayer dnGuides{};
        // albedo, normal
        OptixImage2D normalImg{};
        normalImg.data = normal;
        normalImg.width = w;
        normalImg.height = h;
        normalImg.pixelStrideInBytes = 12;
        normalImg.rowStrideInBytes = w * 12;
        normalImg.format = OPTIX_PIXEL_FORMAT_FLOAT3;

        dnGuides.normal = normalImg;

        OptixDenoiserLayer dnLayer{};
        OptixImage2D noisyImg{};
        noisyImg.data = noisy;
        noisyImg.width = w;
        noisyImg.height = h;
        noisyImg.pixelStrideInBytes = 16;
        noisyImg.rowStrideInBytes = w * 16;
        noisyImg.format = OPTIX_PIXEL_FORMAT_FLOAT4;

        OptixImage2D denoisedImg{};
        denoisedImg.data = denoised;
        denoisedImg.width = w;
        denoisedImg.height = h;
        denoisedImg.pixelStrideInBytes = 12;
        denoisedImg.rowStrideInBytes = w * 12;
        denoisedImg.format = OPTIX_PIXEL_FORMAT_FLOAT3;

        dnLayer.input = noisyImg;
        dnLayer.output = denoisedImg;

        OptixResult r = optixDenoiserInvoke(denoiser, stream, &dnParams,
            denoiserState, denoiserStateBytes,
            &dnGuides, &dnLayer, 1, 0, 0, scratch, scratchBytes);

        if (r != OPTIX_SUCCESS) throw std::runtime_error("optixDenoiserInvoke failed!");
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

void OptixBackend::setMeshes(const std::vector<TriangleMesh>& meshes, const std::vector<Vec3>& colors) {
    auto& m = *impl_;
    if (m.renderWorld) owlGroupRelease(m.renderWorld);
    if (m.meshGroup) owlGroupRelease(m.meshGroup);
    for (OWLGeom geom : m.meshGeoms) owlGeomRelease(geom);
    for (OWLBuffer buffer : m.meshBuffers) owlBufferRelease(buffer);
    m.renderWorld = m.meshGroup = nullptr;
    m.meshGeoms.clear();
    m.meshBuffers.clear();
    for (size_t i = 0; i < meshes.size(); ++i) {
        const TriangleMesh& mesh = meshes[i];
        if (mesh.triangles.empty()) continue;
        OWLBuffer vertices = owlDeviceBufferCreate(m.context, OWL_FLOAT3, mesh.vertices.size(), mesh.vertices.data());
        OWLBuffer triangles = owlDeviceBufferCreate(m.context, OWL_UINT3, mesh.triangles.size(), mesh.triangles.data());
        OWLGeom geom = owlGeomCreate(m.context, m.meshType);
        owlTrianglesSetVertices(geom, vertices, mesh.vertices.size(), sizeof(Vec3), 0);
        owlTrianglesSetIndices(geom, triangles, mesh.triangles.size(), sizeof(Triangle), 0);
        owlGeomSetBuffer(geom, "vertices", vertices);
        owlGeomSetBuffer(geom, "triangles", triangles);
        Vec3 color = i < colors.size() ? colors[i] : Vec3(0.62f, 0.66f, 0.72f);
        owlGeomSet3f(geom, "color", color.x, color.y, color.z);
        m.meshGeoms.push_back(geom);
        m.meshBuffers.push_back(vertices);
        m.meshBuffers.push_back(triangles);
    }
    if (!m.meshGeoms.empty()) {
        m.meshGroup = owlTrianglesGeomGroupCreate(m.context, m.meshGeoms.size(), m.meshGeoms.data());
        owlGroupBuildAccel(m.meshGroup);
    }
    rebuildRenderWorld();
}

void OptixBackend::setRenderParticles(Particle* particles, int count) {
    auto& m = *impl_;
    if (!m.gravelGroup && count == 0) return;
    if (m.renderWorld) owlGroupRelease(m.renderWorld);
    m.renderWorld = nullptr;
    if (m.gravelGroup) {
        owlGroupRelease(m.gravelGroup);
        owlGeomRelease(m.gravel);
        m.gravelGroup = nullptr;
    }
    if (count) {
        m.gravel = owlGeomCreate(m.context, m.particleType);
        owlGeomSetPrimCount(m.gravel, count);
        owlGeomSetPointer(m.gravel, "particles", particles);
        owlGeomSet1f(m.gravel, "neighborRadius", 0.f);
        owlGeomSet1b(m.gravel, "gravel", true);
        constexpr unsigned flags = OPTIX_BUILD_FLAG_ALLOW_UPDATE | OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
        m.gravelGroup = owlUserGeomGroupCreate(m.context, 1, &m.gravel, flags);
        owlGroupBuildAccel(m.gravelGroup);
    }
    launch_.mixedScene = count != 0;
    rebuildRenderWorld();
}

void OptixBackend::setFluidSurface(const Vec3* vertices, const Vec3* normals, int triangles) {
    auto& m = *impl_;
    if (triangles < 0) {
        if (!m.fluidGroup) return;
        if (m.renderWorld) owlGroupRelease(m.renderWorld);
        m.renderWorld = nullptr;
        owlGroupRelease(m.fluidGroup);
        owlGeomRelease(m.fluid);
        m.fluidGroup = nullptr;
        m.fluid = nullptr;
        rebuildRenderWorld();
        return;
    }
    size_t count = std::max(triangles, 1);
    bool changed = false;
    if (3 * count > m.fluidCapacity) {
        if (m.fluidVertices) owlBufferRelease(m.fluidVertices), owlBufferRelease(m.fluidIndices);
        m.fluidCapacity = 3 * (count + count / 2);
        std::vector<uint32_t> indices(m.fluidCapacity);
        for (size_t i = 0; i < indices.size(); ++i) indices[i] = uint32_t(i);
        m.fluidVertices = owlDeviceBufferCreate(m.context, OWL_FLOAT3, m.fluidCapacity, nullptr);
        m.fluidIndices = owlDeviceBufferCreate(m.context, OWL_UINT3, m.fluidCapacity / 3, indices.data());
        changed = true;
    }
    auto* target = static_cast<Vec3*>(const_cast<void*>(owlBufferGetPointer(m.fluidVertices, 0)));
    if (triangles > 0)
        cudaCheck(cudaMemcpy(target, vertices, 3 * count * sizeof(Vec3), cudaMemcpyDeviceToDevice));
    else
        cudaCheck(cudaMemset(target, 0, 3 * sizeof(Vec3)));
    cudaCheck(cudaDeviceSynchronize());
    if (!m.fluid) {
        m.fluid = owlGeomCreate(m.context, m.fluidType);
        changed = true;
    }
    owlTrianglesSetVertices(m.fluid, m.fluidVertices, 3 * count, sizeof(Vec3), 0);
    owlTrianglesSetIndices(m.fluid, m.fluidIndices, count, 3 * sizeof(uint32_t), 0);
    if (changed || normals != m.fluidNormals) {
        owlGeomSetBuffer(m.fluid, "vertices", m.fluidVertices);
        owlGeomSetPointer(m.fluid, "normals", normals);
        m.fluidNormals = normals;
        changed = true;
    }
    if (!m.fluidGroup) {
        m.fluidGroup = owlTrianglesGeomGroupCreate(m.context, 1, &m.fluid, OPTIX_BUILD_FLAG_PREFER_FAST_BUILD);
        owlGroupBuildAccel(m.fluidGroup);
        if (m.renderWorld) owlGroupRelease(m.renderWorld);
        m.renderWorld = nullptr;
        rebuildRenderWorld();
        return;
    }
    owlGroupBuildAccel(m.fluidGroup);
    if (changed) owlBuildSBT(m.context);
}

void OptixBackend::setWater(const Water& water, bool active) {
    launch_.water = water;
    launch_.waterSurface = active;
}

void OptixBackend::rebuildRenderWorld() {
    auto& m = *impl_;
    OWLGroup children[4];
    int count = 0;
    if (!m.fluidGroup) children[count++] = m.geometryGroup;
    if (m.meshGroup) children[count++] = m.meshGroup;
    if (m.gravelGroup) children[count++] = m.gravelGroup;
    if (m.fluidGroup) children[count++] = m.fluidGroup;
    if (count > 1 || m.fluidGroup) {
        m.renderWorld = owlInstanceGroupCreate(m.context, count, children, nullptr, nullptr,
                                               OWL_MATRIX_FORMAT_OWL, OPTIX_BUILD_FLAG_PREFER_FAST_TRACE);
        owlGroupBuildAccel(m.renderWorld);
    }
    owlBuildSBT(m.context);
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

void OptixBackend::setMaterial(const Material& material) {
    launch_.material = material;
}

void OptixBackend::setWaterMaterial(const Material& material) {
    launch_.waterMaterial = material;
}

void OptixBackend::setDenoise(bool denoise) {
    launch_.denoise = denoise;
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

    // 
    size_t n = size_t(width * height);
    if (noisyPixels_.size() != n) {
        noisyPixels_.resize(n);
        denoised_.resize(n);
        normal_.resize(n);
    }
    launch_.noisyPixels = noisyPixels_.data();
    launch_.normal = normal_.data();
    
    if (launch_.denoise && launch_.view == View::Path) { // if enabled 
        impl_->createDenoiser();
        impl_->setupDenoiser(width, height);
    }
    
    LaunchData data = launch_;
    if (impl_->renderWorld) {
        if (impl_->gravelGroup) owlGroupRefitAccel(impl_->gravelGroup);
        owlGroupBuildAccel(impl_->renderWorld);
        data.world = owlGroupGetTraversable(impl_->renderWorld, 0);
    }
    impl_->run(impl_->image, data, width, height);

    if (data.denoise && launch_.view == View::Path) {
        impl_->invokeDenoiser(width, height,
            reinterpret_cast<CUdeviceptr>(noisyPixels_.data()), 
            reinterpret_cast<CUdeviceptr>(normal_.data()),
            reinterpret_cast<CUdeviceptr>(denoised_.data()));
        displayDenoised(denoised_.data(), devicePixels, width * height, launchStream());
    }
   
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
