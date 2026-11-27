# 3D N-Body Gravity Engine

A C++20 Newtonian (plus optional post-Newtonian) n-body simulator with an HDR OpenGL renderer, SFML 3
windowing and a Dear ImGui HUD.

## Physics

- **Integrators:** kick–drift–kick velocity Verlet (one force evaluation per step; accelerations are
  cached between steps), 4th-order symplectic **Yoshida**, and classic **RK4**.
- **Time stepping:** fixed-step accumulator decoupled from frame rate (`Speed` = simulated time per
  real second), plus an optional adaptive step `h = η·sqrt(L/|a|)` for close encounters. If the
  simulation can't keep up it drops into slow motion and the HUD flags it.
- **Gravity solvers:** a branch-free, SIMD + OpenMP direct O(N²) sum, and a **Barnes–Hut octree**
  (bucketed leaves, grouped tree walk, ~0.2 % force error at θ = 0.6) chosen automatically for large N.
- **Plummer softening** `F = G m₁m₂ r / (r² + ε²)^{3/2}`, used the same way in forces, potential
  energy and diagnostics.
- **General relativity (optional):** the Schwarzschild 1PN term `a·(1 + 3h²/(c²r²))` around black
  holes. It reproduces the perihelion advance `6πGM / (c²a(1−e²))` in the weak-field limit, and its
  potential is included in the energy diagnostics.
- **Collisions:** sweep-and-prune broad phase (O(N log N)) with three modes: perfectly inelastic
  **merge** (conserves momentum, volume and centre of mass), **bounce** with restitution, or pass-through.
  Black holes swallow anything that crosses `r_s = 2GM/c²`; stars absorb planets.
- **Stellar evolution events:** merged planets above 12 mass units ignite into stars, and stars above
  350 collapse into black holes.
- **Tidal disruption:** bodies inside the Roche limit `d = k·R·(M/m)^{1/3}` shatter into fragments
  (k = 2.44 for fluid stars and gas giants, 1.26 for rigid rocky planets). Black holes shred stars.
- **Diagnostics:** kinetic/potential/total energy with relative drift `ΔE/E₀`, linear and angular
  momentum, virial ratio `2K/|U|`, all accumulated in double precision.
- **Orbital elements** of the selected body relative to its primary (found via Hill spheres, so the
  Moon orbits the Earth): a, e, i, period, periapsis/apoapsis, escape and circular speed, Hill radius,
  and the GR advance per orbit.

## Rendering

- HDR (RGBA16F, 4× MSAA) → physically based bloom (13-tap downsample with Karis average, tent
  upsample) → ACES tonemap, vignette and dither.
- **Gravitational lensing** in screen space: a point-mass thin lens `β = θ − θ_E²/θ` with
  `θ_E = sqrt(2 r_s / D)`, the photon-capture shadow `b = (3√3/2) r_s`, a photon ring, and depth-aware
  so foreground objects aren't lensed.
- **Accretion disks**: Shakura–Sunyaev temperature profile `T ∝ r^{-3/4}(1 − sqrt(r_in/r))^{1/4}`
  from the ISCO (3 r_s), relativistic Doppler beaming `D⁴` and gravitational redshift, blackbody colour,
  and turbulence advected at the Keplerian rate.
- Stars: blackbody colour from mass, limb darkening `I(μ) = 1 − 0.6(1 − μ)`, animated granulation and
  coronas. Up to 8 stars (and bright disks) light the scene.
- Procedural planets (oceans, continents, clouds, ice caps; banded gas giants), atmospheric rims,
  rocky debris.
- Starfield and procedural nebula, fading coloured trails, dashed predicted paths, the osculating
  Kepler conic with apsides, a potential-well warp grid, and particle effects for collisions,
  swallowing, disruptions, ignitions and collapses.

## HUD

A status bar (time, speed, bodies, fps, solver), a tabbed control panel (Scenes / Physics / Spawn /
View), an inspector for the selected body, a diagnostics panel with energy-drift plots and a
CPU/GPU timing breakdown, body labels, event toasts and a keyboard reference (F1).

## Build (Arch / CachyOS)

```bash
sudo pacman -S --needed gcc cmake sfml glm glew
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
./build/nbody-gravity
```

Dear ImGui (and the Roboto / Cousine fonts it ships with) is vendored under `third_party/imgui`.

### Command line

```
nbody-gravity [--preset 1-10] [--select NAME] [--distance D] [--pitch P] [--yaw Y]
              [--no-hud] [--no-vsync] [--frames N --screenshot out.png]
```

`--frames` + `--screenshot` renders N frames, saves a PNG and prints average frame / physics / GPU times.

## Controls

| Input | Action |
| --- | --- |
| Left drag (empty space) | Spawn a body; drag length sets velocity |
| Shift + left click | Spawn on a circular orbit around the dominant attractor |
| Left click / double click | Select body / select and follow |
| Right drag · Middle drag · Wheel | Orbit · Pan · Zoom (smoothed) |
| WASD / QE | Move camera target |
| Space / N | Pause / single step |
| `,` `.` | Slower / faster time |
| 1–9, 0 | Scenes (Earth + Black Hole, Binary, Solar System, Cluster, Figure-8, Spiral Galaxy, Galaxy Collision, Trojans, Pythagorean 3-Body, GR Precession) |
| R / C | Reload scene / clear |
| F / Home | Follow selection / reset camera |
| Tab / Shift+Tab | Cycle selection |
| Delete | Remove selected body |
| T / P / G | Toggle trails / predicted paths / warp grid |
| H | Hide HUD |
| F12 | Save screenshot (PNG) |
| F1 | Help |
| Esc | Deselect, then quit |
