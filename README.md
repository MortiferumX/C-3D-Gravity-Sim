# 3D N-Body Gravity Engine

A C++20 Newtonian n-body simulator with a real 3D OpenGL view, SFML 3 windowing, and an ImGui control panel.

Bodies live in a structure-of-arrays layout. Gravity uses a cache-friendly O(N²) force loop (OpenMP when available). Integration is **velocity Verlet** by default, with optional **RK4**. Softening keeps forces finite at zero separation. Black holes swallow on event-horizon contact; other bodies collide with configurable restitution.

## Arch / CachyOS

```bash
sudo pacman -S --needed gcc cmake sfml glm glew
```

Dear ImGui is vendored under `third_party/imgui`.

### CMake (recommended)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
./build/nbody-gravity
```

### g++ one-liner

From the repo root, after the packages above are installed:

```bash
g++ -std=c++20 -O3 -march=native -ffast-math -fopenmp \
  src/main.cpp src/physics.cpp src/renderer.cpp src/imgui_sfml.cpp \
  third_party/imgui/imgui.cpp third_party/imgui/imgui_draw.cpp \
  third_party/imgui/imgui_tables.cpp third_party/imgui/imgui_widgets.cpp \
  third_party/imgui/backends/imgui_impl_opengl3.cpp \
  -Isrc -Ithird_party/imgui -Ithird_party/imgui/backends \
  -DNBODY_HAS_OPENMP=1 \
  $(pkg-config --cflags --libs sfml-window sfml-system glew gl) \
  -o nbody-gravity
./nbody-gravity
```

## Controls

| Input | Action |
| --- | --- |
| Left drag | Spawn at the cursor ray ∩ camera target plane; drag sets initial velocity |
| Right drag | Orbit camera |
| Middle drag | Pan |
| Wheel | Zoom |
| WASD / QE | Move look-at target |
| Space | Pause |
| 1–5 | Presets |
| C | Clear |
| Esc | Quit |

The sidebar exposes G, dt, substeps, softening, collision sensitivity, restitution, overlays (force / velocity / traces / predicted orbits / spacetime warp grid), and spawn mass/kind.
