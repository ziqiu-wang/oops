cmake_minimum_required(VERSION 3.24)
set(CMAKE_POLICY_VERSION_MINIMUM 3.5) # GLEW's older CMake project, including CMake 4.
set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING "CUDA architectures")
project(OOPS LANGUAGES C CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

add_subdirectory(external/owl EXCLUDE_FROM_ALL)
find_package(CUDAToolkit REQUIRED)

include(FetchContent)
find_package(OpenGL REQUIRED)

set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_DOCS     OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL        OFF CACHE BOOL "" FORCE)
FetchContent_Declare(glfw
    GIT_REPOSITORY https://github.com/glfw/glfw.git
    GIT_TAG 3.4)

set(ONLY_LIBS ON CACHE BOOL "" FORCE)
set(glew-cmake_BUILD_SHARED OFF CACHE BOOL "" FORCE)
FetchContent_Declare(glew
    GIT_REPOSITORY https://github.com/Perlmint/glew-cmake.git
    GIT_TAG glew-cmake-2.2.0)

FetchContent_Declare(imgui
    GIT_REPOSITORY https://github.com/ocornut/imgui.git
    GIT_TAG v1.91.5)

FetchContent_Declare(tinyobjloader
    GIT_REPOSITORY https://github.com/tinyobjloader/tinyobjloader.git
    GIT_TAG v2.0.0rc13
    SOURCE_SUBDIR header-only)

FetchContent_MakeAvailable(glfw glew imgui tinyobjloader)

add_library(imgui STATIC
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    ${imgui_SOURCE_DIR}/imgui_demo.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp)
target_include_directories(imgui PUBLIC ${imgui_SOURCE_DIR} ${imgui_SOURCE_DIR}/backends)
target_link_libraries(imgui PUBLIC glfw OpenGL::GL)

add_library(oops_common src/Scene.cpp src/Reference.cpp src/CustomScene.cpp src/Mesh.cpp)
target_include_directories(oops_common PUBLIC src external/owl/include)
target_include_directories(oops_common PRIVATE ${tinyobjloader_SOURCE_DIR})

embed_ptx(OUTPUT_TARGET mochi_ptx
    PTX_LINK_LIBRARIES owl::owl
    SOURCES src/OptixPrograms.cu)

add_library(oops_gpu src/OptixBackend.cpp src/OptixBuildKernels.cu src/Granular.cu src/ContactHistory.cu src/FluidSolver.cu
    src/FluidGrains.cu src/FluidSurface.cu src/Simulation.cpp src/Render.cpp src/MeshCollider.cu src/GridSearch.cu src/Denoise.cu)
target_link_libraries(oops_gpu PUBLIC oops_common owl::owl CUDA::cudart PRIVATE mochi_ptx stb_image)

add_library(oops_window src/Window.cpp)
target_include_directories(oops_window PUBLIC src)
target_link_libraries(oops_window PUBLIC glfw libglew_static OpenGL::GL CUDA::cudart imgui)

add_library(oops_panel src/Panel.cpp)
target_include_directories(oops_panel PUBLIC src)
target_link_libraries(oops_panel PUBLIC oops_gpu imgui)

add_executable(test_window tests/test_window.cpp)
target_link_libraries(test_window PRIVATE oops_window)

add_executable(mochi src/main.cpp)
target_link_libraries(mochi PRIVATE oops_gpu oops_window oops_panel)

include(CTest)
if(BUILD_TESTING)
    add_executable(mochi_tests tests/validation.cpp)
    target_link_libraries(mochi_tests PRIVATE oops_gpu)
    add_test(NAME mochi_cpu COMMAND mochi_tests --cpu-only)
    add_test(NAME mochi_gpu COMMAND mochi_tests)
    add_executable(granular_tests tests/granular.cpp)
    target_link_libraries(granular_tests PRIVATE oops_gpu)
    add_test(NAME granular_cpu COMMAND granular_tests --cpu-only)
    add_test(NAME granular_gpu COMMAND granular_tests)
    add_executable(fluid_tests tests/fluid.cpp)
    target_link_libraries(fluid_tests PRIVATE oops_gpu)
    add_test(NAME fluid_gpu COMMAND fluid_tests)
    add_executable(search_tests tests/search.cpp)
    target_link_libraries(search_tests PRIVATE oops_gpu)
    add_test(NAME search_gpu COMMAND search_tests)
endif()

option(MOCHI_BUILD_UPSTREAM "Build a harness around the authors' original kernels" OFF)
if(MOCHI_BUILD_UPSTREAM)
    set(MOCHI_UPSTREAM_DIR "${CMAKE_SOURCE_DIR}/build/reference/mochi" CACHE PATH "Fetched Mochi source")
    include(tools/upstream.cmake)
endif()
