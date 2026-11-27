cmake_minimum_required(VERSION 3.20)
project(nbody-gravity LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(SFML 3 REQUIRED COMPONENTS Window System)
find_package(OpenGL REQUIRED)
find_package(GLEW REQUIRED)
find_package(glm REQUIRED)
find_package(OpenMP)

set(IMGUI_DIR ${CMAKE_SOURCE_DIR}/third_party/imgui)

add_executable(nbody-gravity
    src/main.cpp
    src/physics.cpp
    src/octree.cpp
    src/renderer.cpp
    src/ui.cpp
    src/imgui_sfml.cpp
    ${IMGUI_DIR}/imgui.cpp
    ${IMGUI_DIR}/imgui_draw.cpp
    ${IMGUI_DIR}/imgui_tables.cpp
    ${IMGUI_DIR}/imgui_widgets.cpp
    ${IMGUI_DIR}/backends/imgui_impl_opengl3.cpp
)

target_include_directories(nbody-gravity PRIVATE
    src
    ${IMGUI_DIR}
    ${IMGUI_DIR}/backends
)

target_compile_definitions(nbody-gravity PRIVATE
    GLM_FORCE_SILENT_WARNINGS
    NBODY_FONT_DIR="${IMGUI_DIR}/misc/fonts"
)

target_compile_options(nbody-gravity PRIVATE
    -Wall -Wextra -Wpedantic
    $<$<CONFIG:Release>:-O3 -march=native -ffast-math>
)

target_link_libraries(nbody-gravity PRIVATE
    SFML::Window
    SFML::System
    OpenGL::GL
    GLEW::GLEW
    glm::glm
)

if(OpenMP_CXX_FOUND)
    target_link_libraries(nbody-gravity PRIVATE OpenMP::OpenMP_CXX)
    target_compile_definitions(nbody-gravity PRIVATE NBODY_HAS_OPENMP=1)
endif()

install(TARGETS nbody-gravity RUNTIME DESTINATION bin)
