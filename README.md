# OOPS: OmniOptiXParticleSim

**A GPU sandbox for grains and fluids with selectable RT-core search.**

Drop a pile of gravel, release a column of water-like fluid, or send the wave into the gravel and watch both move. You can build your own scenes, tune the materials, and choose how the GPU finds contacts and neighbors. The **OptiX backend** uses NVIDIA's ray-tracing cores for physics search. The **CUDA grid** runs that search on the GPU's general-purpose cores.

<div align="center">
  <table>
    <tr>
      <td align="center">
        <img src="img/mixed_scene.gif" width="800" alt="Granular-Fluid Mixed Scene"><br>
      </td>
    </tr>
  </table>
</div>

*Demo video here*

## Why build it?

We wanted to build a simulation tool where the user can customize particle materials and experiment with various scene settings. You can rerun the same scene with different grain sizes, sliding friction, or rolling resistance and see how the pile spreads. Change fluid spacing, smoothing, or wall drag and see what happens to the wave. You can also tune the fluid and gravel independently in a mixed scene. The path-traced view also has controls for color, roughness, and transparency.

To make those experiments faster, we added simulation optimizations and let you choose the search backend that performs best for your scene. A simulator needs to answer “what's close enough to interact?” over and over. In a pile, nearby grains collide and rub against each other. In a fluid, neighbors determine how strongly a compressed region pushes out. With thousands of moving particles, finding those neighbors can take as much time as working out what they do.

Mochi gave us the starting idea. If two spheres touch, the smaller center must lie within twice the larger sphere's radius. Mochi uses that `2r` guarantee to turn a contact search into very short rays that RT cores can help answer. We use the same guarantee to design our CUDA grid and extend Mochi's RT search to feed history-based sliding and rolling friction and to find neighbors for Position Based Fluids (PBF). That gives us two backends to compare while running the same physics. [Mochi paper](https://arxiv.org/html/2604.23520v1#S3) · [Original Mochi code](https://github.com/MDurgaKeerthi/Mochi-DCD-on-RT)

## Build and run

We tested on Windows with Visual Studio 2022, an NVIDIA RTX GPU, CUDA Toolkit 13.3, and driver 616.92. Install the Visual Studio C++ desktop tools and CMake 3.24 or newer. The OWL submodule supplies the OptiX 8 headers. CMake fetches the viewer and OBJ-loading dependencies during configuration.

```powershell
git clone --recurse-submodules https://github.com/ziqiu-wang/oops.git
cd oops
cmake -S . -B build/app -G "Visual Studio 17 2022" -A x64
cmake --build build/app --config Release --parallel
```

### Choose a physics search backend

| Launch option | Contact and neighbor search | Good starting point |
| --- | --- | --- |
| `--search optix` (default) | OptiX uses RT cores to traverse the particle BVH. | Large granular scenes or scenes with widely varying grain sizes. |
| `--search grid` | CUDA kernels bin and search particles on the GPU's general-purpose cores. | Small uniform-grain scenes. It is also worth comparing with OptiX in fluid and mixed scenes. |

In the viewer, open **Playback → Physics search** to switch backends while the simulation is running or paused. Use `--search` to set the initial choice or select it for a headless run. The choice applies to the extended granular solvers and PBF, including grain–grain and fluid–fluid searches in a mixed scene. A switch keeps the scene, simulation time, particle motion, and friction history. The viewer clears its advanced timing averages so the new samples start with the new backend.

The original Mochi baseline (`--physics mochi`) uses OptiX and locks the selector. **CUDA grid** switches the physics search to CUDA kernels. The app still initializes OptiX, and the viewer uses it to render with either choice.

### Viewer

Run these commands from the repository root. Each opens the corresponding tab.

```powershell
$app = ".\build\app\bin\Release\mochi.exe"

# A granular column with history friction and rolling resistance
& $app --live --physics history --scene column --particles 4096 --rolling --search grid --view preview --samples 1

# The same scene with RT-accelerated physics search
& $app --live --physics history --scene column --particles 4096 --rolling --search optix --view preview --samples 1

# A dam break with water
& $app --live --physics fluid --scene dam-break --particles 4096 --view preview --samples 1

# Water pushing gravel. Add --lock-gravel for a fixed bed.
& $app --live --physics fluid --scene dam-break-gravel --particles 4096 --grains 16 --samples 1
```

### Headless runs, checks, and exports

Leave out `--live` to run a fixed number of simulation steps. Particle input files have one particle per line with `x y z radius mass` and optionally `vx vy vz`. PBF inputs require equal positive masses. `--help` lists all options.

```powershell
# Run a headless dam break with OptiX physics search
& $app --physics fluid --scene dam-break --particles 4096 --steps 120 --dt 0.004 --neighbor-skin 0.2 --search optix

# Run the same fluid scene with the CUDA grid
& $app --physics fluid --scene dam-break --particles 4096 --steps 120 --dt 0.004 --neighbor-skin 0.2 --search grid

# Render the final state of a mixed scene
& $app --physics fluid --scene dam-break-gravel --particles 4096 --grains 16 --steps 320 --image build/mixed.png

# Compare GPU collision pairs and baseline forces against a CPU reference
& $app --physics mochi --scene mixed --particles 128 --validate

# Run the CPU and GPU test suites
ctest --test-dir build/app -C Release --output-on-failure
```

Use `--save-input` to keep an initial state for repeat runs and `--state-every` or `--render-every` for sequences. Mixed snapshots include a separate gravel state file.

## What you can do in the viewer

Left-drag in the viewport to orbit, right-drag to pan, and scroll to zoom. Select a scene tab to edit its settings, then use that tab's **Apply** button or **Reset** to start it.

### Playback and search

| Control | What it changes |
| --- | --- |
| **Panel zoom**| Scale the settings panel from 75% to 150%. |
| **Play / Pause** | Run or freeze the simulation. **Space** also toggles playback. |
| **Next frame** | While paused, advance the number of steps set by **Steps/frame**. |
| **1 step** | While paused, advance one solver step. In a mixed scene, this is one fluid step and all its gravel substeps. |
| **Reset** | Restart the selected scene and apply its pending physics settings. Use the same initial scene and reset for each backend to compare the same part of the motion. |
| **Steps/frame** | Number of solver steps between displayed frames. Raising it advances more simulated time per frame and gives the GPU more work per frame. |
| **Physics search** | Switch between **OptiX (RT cores)** and **CUDA grid** while keeping the current simulation state. The Mochi baseline uses OptiX and locks this control. |
| **Adaptive BVH** | In OptiX granular modes, let the simulator choose when to rebuild the search tree based on measured update and query costs. Fluid schedules updates through its neighbor cache. |

### Granular

<div align="center">
  <table>
    <tr>
      <td align="center">
        <img src="img/granular_friction.gif" width="800" alt="Granular Friction Scene"><br>
      </td>
    </tr>
  </table>
</div>

#### Granular material controls

Choose a contact model under **Physics** and press **Reset** to apply the material settings.

| Physics option | What it does |
| --- | --- |
| **Mochi baseline** | Uses Mochi's reference-style normal contact force and integration. |
| **Normal only** | Pushes overlapping grains apart and damps their motion along the contact normal. It uses the extended solver's kick–drift–kick integration. |
| **Velocity friction** | Resists sliding based on how fast the two surfaces are slipping right now. |
| **History friction** | Also builds up a tangential spring from the relative motion over the life of each contact. This lets a resting contact retain a friction force. |

| Control | What it changes |
| --- | --- |
| **Walls** | Choose **Box** for all six container faces, **Floor only** for the bottom plane, or **None** for an open scene. |
| **Timestep (s)** | Simulated time advanced in one granular step. Smaller steps resolve impacts more finely and take more steps to cover the same time. |
| **Restitution** | Controls bounce through normal contact damping. Lower values dissipate more energy on impact. A value of 1 removes normal contact damping. The Mochi baseline uses a separate fixed bounce setting for the container walls. |
| **Particle friction** | Caps the sliding friction force between two grains relative to how hard they press together. Higher values let a contact resist more sliding. |
| **Match particle friction at walls** | Use the same sliding coefficient for grain–grain and grain–boundary contacts. Clear it to set **Wall friction** separately. |
| **Wall friction** | Caps sliding friction between grains and the floor, container walls, or mesh obstacles. |
| **k_t / k_n** | Tangential spring stiffness divided by normal spring stiffness. In History friction, a larger value builds up more sideways force for the same accumulated slip, up to the friction limit. |
| **Tangential damping** | Scales how strongly a contact resists sideways motion as it happens. In Velocity friction and History friction, a value of 1 uses the same damping coefficient as the normal contact. With restitution set to 1, that coefficient is zero. |
| **Enable rolling resistance** | Adds a torque that resists relative rolling across an active contact. Available in Normal only, Velocity friction, and History friction. |
| **Rolling coefficient** | Caps the rolling torque based on the normal load and effective contact radius. Higher values let the contact resist more rolling. |
| **k_r / k_n** | Rolling spring stiffness divided by normal spring stiffness. A larger value builds up resistance faster as the grains roll against each other. |
| **Rolling damping** | Damps the relative rolling motion. Higher values dissipate more energy as the rolling spring moves. |

#### Granular scene builder

<div align="center">
  <img src="docs/assets/custom_scene.png" alt="Custom scene">
</div>

| Control | What it changes |
| --- | --- |
| **Preset** | Load and apply **Cube drop**, **Column collapse**, **Dam break**, **Two blocks**, or **Meteor**. Select a block in the list to edit it. |
| **Add block / Remove block** | Copy or delete the selected group of grains. Move a copy with **Center** to place it in a different part of the scene. |
| **Shape** | Spawn grains in a **Box**, **Sphere**, or **Cylinder**. |
| **Center / Size** | Set the block's position and its width, height, and depth in meters. Different dimensions stretch a sphere or cylinder. |
| **Grain radius** | Sets the largest grain radius in the block and the spacing of the starting layout. Smaller grains usually give you more particles in the same block. |
| **Size spread** | Sets how much smaller randomized grains can be. At zero, all grains use the chosen radius. A spread of 0.3 gives radii from 70% to 100% of that value. |
| **Velocity** | Starting velocity of the grains in the block along X, Y, and Z, in meters per second. |
| **Container size** | Sets the width of the simulation box and the region where the scene builder can place grains. |
| **Apply scene** | Generate the grains from the block settings and choose a starting timestep from grain mass and stiffness. To override it, change **Timestep** afterward and use **Reset**. |

### PBF Fluid

<div align="center">
  <table>
    <tr>
      <td align="center" width="50%">
        <img src="docs/assets/fluid-tab.png" width="100%" alt="PBF Fluid tab showing a dam-break scene with fluid solver controls">
        <br>
        <sub><b>Fluid tab</b> – dam-break scene with solver controls</sub>
      </td>
      <td align="center" width="50%">
        <img src="img/pbf_scene.gif" width="100%" alt="Position Based Fluids dam break">
        <br>
        <sub><b>Position Based Fluids</b> – dam-break simulation</sub>
      </td>
    </tr>
  </table>
</div>

Use **Apply fluid scene** or **Reset** to run these settings.

| Control | What it changes |
| --- | --- |
| **Preset** | Start with a **Dam break** column or a shallow **Pool**. **Input file** is available when you launch with fluid particles supplied through `--input`. |
| **Walls / Box width (m)** | Choose a box, floor, or open space and set the container width. A nonpositive width disables the container walls. |
| **Fluid particles** | Set how many fluid particles a generated scene starts with. An input scene uses the count in the file. |
| **Spacing (0 = auto)** | Sets the initial center-to-center spacing in a generated scene. The density solver uses a support radius of twice the spacing. Zero lets the preset choose the spacing. For loaded scenes, the viewer uses the launch settings or infers spacing from particle mass and rest density. |
| **Rest density (kg/m^3)** | Sets the density target. A generated fluid uses it with spacing to determine mass per particle. Loaded particles keep their supplied masses. |
| **Fluid timestep (s)** | Simulated time per fluid step. Larger steps advance the scene faster for a given number of steps and can make fast motion or impacts harder to resolve. |
| **Density iterations** | Number of passes that push compressed regions apart each step. More iterations give the solver more chances to reduce compression and cost more per step. |
| **Fluid smoothing** | Blends nearby fluid velocities. Higher values damp small differences in motion and can make the flow look thicker. |
| **Wall smoothing** | Slows fluid motion parallel to nearby container walls. Zero leaves that tangential damping off. |
| **Neighbor skin** | Adds extra search distance as a fraction of the support radius. A larger skin can let lists survive longer at the cost of more candidates per pass. Zero refreshes the list every pass. |

### Granular + Fluid


The **Fluid (PBF)** controls work as described above. **Gravel (history friction)** also has the granular restitution, sliding friction, and rolling controls. Use **Apply interaction scene** or **Reset** to apply both sets of settings.

| Gravel control | What it changes |
| --- | --- |
| **Grains** | Sets how many gravel particles start beside the fluid, from 1 to 256. |
| **Grain radius (0 = auto)** | Sets the gravel radius in meters. Zero takes the smaller of 1.2 times the fluid spacing and 3.5% of the box width. |
| **Lock gravel** | Holds the gravel in place while the fluid still interacts with it. |
| **Max gravel timestep (s)** | Caps the size of a gravel substep. The solver divides each fluid step into equal gravel substeps at or below this cap and shows the actual count and size under **Active gravel**. |
| **Grain stiffness (N/m)** | Sets how strongly overlapping grains push apart. Stiffer grains overlap less under the same load and generally need smaller substeps. |

<div align="center">
  <table>
    <tr>
      <td align="center" width="50%">
        <img src="img/locked_gravel.gif" width="100%" alt="Mixed scene with locked gravel">
        <sub>Mixed Scene with Locked Gravel</sub>
      </td>
      <td align="center" width="50%">
        <img src="img/mixed_scene.gif" width="100%" alt="Mixed scene with loose gravel">
        <sub>Mixed Scene with Loose Gravel</sub>
      </td>
    </tr>
  </table>
</div>

*Same initial state and camera at 0.64 s of simulated time. The locked bed deflects the wave. Free gravel is carried across the box.*

### Rendering and appearance

| Control | What it changes |
| --- | --- |
| **View** | **Path traced** traces light paths for material effects. **Stable Preview** uses fixed samples and simple lighting for interactive viewing. **Particle speed** colors slower particles blue and faster ones orange-red. **Contact state** colors grains blue when they carry a contact load, orange if any contact is sliding, and gray otherwise. |
| **Samples** | Sets samples per pixel. More samples can reduce jagged edges or noise and increase rendering time. |
| **Show boundaries** | Shows or hides the drawn container guides. Use **Walls** to change which surfaces participate in physics. |
| **OptiX Denoiser** | Cleans up noise in the **Path traced** view using NVIDIA's AI denoiser, so fewer samples per pixel give a smoother image. It has no effect in the other views. |

Use **Path traced** to edit the **Custom Material** controls.

<div align="center">
  <table>
    <tr>
      <td align="center" width="25%">
        <img src="img/water.png" width="100%" alt="Water material render">
        <br>
        <sub><b>Water</b></sub>
      </td>
      <td align="center" width="25%">
        <img src="img/diff_ior.png" width="100%" alt="Render with a different index of refraction">
        <br>
        <sub><b>Different IOR</b></sub>
      </td>
      <td align="center" width="25%">
        <img src="img/metallic.png" width="100%" alt="Metallic material render">
        <br>
        <sub><b>Metallic</b></sub>
      </td>
      <td align="center" width="25%">
        <img src="img/diffuse.png" width="100%" alt="Diffuse material render">
        <br>
        <sub><b>Diffuse</b></sub>
      </td>
    </tr>
  </table>
</div>

| Material control | What it changes |
| --- | --- |
| **Transmission** | Increases the share of light that can pass through a particle. It has the most visible effect on nonmetallic particles. |
| **Metallic** | Shifts the surface from diffuse color toward colored, metal-like reflections. |
| **Roughness** | Controls how sharp the reflections are. Lower values give sharper highlights and higher values make them blurrier. |
| **IOR** | Index of refraction. Controls how much light reflects at the surface and how strongly transmitted light bends. |
| **Base color** | Sets the main surface color. |
| **Absorption** | Controls how quickly each color channel fades as light travels through the particle. Longer paths absorb more light. |
| **Per-grain variation** | Varies the brightness of the base color from particle to particle. |

In fluid scenes, the **Water** section builds a smooth liquid surface from the particles. Select **Path traced** or **Stable Preview** to see it. In the other views the particles are drawn directly. **Water Material** has the same controls as Custom Material, applied to the liquid.

| Water control | What it changes |
| --- | --- |
| **Liquid surface** | Draws the reconstructed surface instead of individual particles. |
| **Resolution** | Number of grid cells along the longest side of the fluid, from 32 to 256. Higher values capture finer detail and take longer to build. |
| **Smoothness** | How far each particle's influence reaches, as a multiple of particle spacing. Higher values give a smoother, blobbier surface. |
| **Thickness** | Pushes the surface outward from the weighted particle centers, as a multiple of particle spacing. Higher values give a fuller surface. |
| **Triangles / ms** | Size of the current mesh and the time taken to rebuild it. |

### Mesh obstacles

<div align="center">
  <table>
    <tr>
      <td align="center" width="50%">
        <img src="docs/assets/custom_mesh.png" width="100%" alt="Custom mesh obstacles in a granular scene">
        <br>
        <sub><b>Custom mesh</b> – obstacles in a granular scene</sub>
      </td>
      <td align="center" width="50%">
        <img src="docs/assets/obj_loading.png" width="100%" alt="A loaded OBJ mesh in the scene">
        <br>
        <sub><b>OBJ loading</b> – a loaded mesh in the scene</sub>
      </td>
    </tr>
  </table>
</div>

Meshes are visible in all modes. Grains, including gravel in mixed scenes, collide with them. The fluid uses the container and gravel as boundaries and passes through the mesh triangles.

| Control | What it changes |
| --- | --- |
| **Shape / Add** | Add a **Plane**, **Open box**, **Funnel**, or **Bowl**. Select an obstacle in the list to edit it. |
| **OBJ path / Load** | Type a path to a Wavefront OBJ mesh and add it to the scene. |
| **Position / Rotation / Size** | Move the selected obstacle in meters, rotate it in degrees, or scale it uniformly. |
| **Color** | Changes the selected obstacle's appearance. |
| **Outlet** | Changes the width of the bottom opening on a built-in funnel relative to its top. |
| **Remove** | Deletes the selected obstacle. |

### Recording and stats

| Control | What it changes |
| --- | --- |
| **Record / Stop** | Start or stop saving a PNG image sequence in `out/recordings/`. |
| **Show FPS** | Toggles the frame-rate overlay. |
| **Advanced stats** | Shows physics, rendering, and presentation time per frame, plus the real-time factor and a frame-time plot. It also shows granular contact and spin stats or fluid compression and neighbor stats. |
| **Profile phases (slower)** | Shows timing per solver step for index updates, queries, response, and integration. Mixed scenes also show fluid–gravel work. Profiling adds GPU synchronization, so turn it off when comparing normal playback speed. |

## How it works

```mermaid
flowchart LR
    A["Particle state on GPU"] --> B["OptiX queries particle BVH"]
    A --> C["CUDA queries nearby grid cells"]
    B --> D["GPU checks exact distances"]
    C --> D
    D --> E["Granular contact response or PBF density solve"]
    E --> A
    A --> F["OptiX renders particles and scene meshes"]
    F --> G["OpenGL viewer or PNG output"]
```

### Two searches built on the same guarantee

Two touching grains are at most the sum of their radii apart. That sum fits within twice the larger radius, so a 3 cm grain only needs to consider smaller grain centers within 6 cm. The final check still uses the actual radii of both grains. The two backends use that guarantee in different ways. [Mochi algorithm](https://arxiv.org/html/2604.23520v1#S3)

- **OptiX.** We build a bounding-volume hierarchy (BVH) over boxes around each grain's `2r` proxy. A short ray from each grain acts like a point query. The small grain's ray can find the large grain's proxy, and RT cores handle tree traversal and box tests. GPU shader code checks the exact distance and removes duplicate pairs. The Mochi baseline can apply normal forces during the query. Our extension can emit the pairs for contact history or query fixed-radius fluid neighborhoods for PBF.

- **CUDA grid.** We count entries in hashed cells, use a GPU prefix sum to reserve space, and store each bucket's particle IDs together. The larger grain searches nearby cells out to twice its own radius. Equal-radius pairs use particle IDs to pick one owner. The grid checks the exact distance before writing the pair. The cell width is the larger of the mean grain diameter and the largest radius. That keeps the search around each large grain manageable, and a very large outlier can still crowd small grains into the same cells. For PBF, the grid uses the fluid neighbor search radius as its cell width.

We write the particle boxes on the GPU and call OptiX directly to update the BVH. The particle tree, build scratch space, and small top-level tree reuse their GPU buffers. For physics search, that top-level tree contains one instance. We rebuild it after updating the particle tree so its bounds stay current. The update and query run on the same CUDA stream, with a CUDA event to wait for particle positions from the solver. OWL still sets up and launches the OptiX programs.

**Refitting** refreshes the bounds while keeping the tree structure. A full **rebuild** can organize the tree better after substantial motion. The adaptive granular option measures update and query costs to decide when a rebuild is worth it. Fluid uses the neighbor cache to decide when it needs another search.

### Granular friction and rolling resistance

<div align="center">
  <table>
    <tr>
      <td align="center" width="50%">
        <img src="img/granular_scene.gif" width="100%" alt="Granular scene with basic Mochi physics (no friction)">
        <sub>Granular Scene with Basic Mochi Physics (No Friction)</sub>
      </td>
      <td align="center" width="50%">
        <img src="img/granular_friction.gif" width="100%" alt="Granular scene with history friction">
        <sub>Granular Scene with History Friction</sub>
      </td>
    </tr>
  </table>
</div>

```mermaid
flowchart LR
    A["Update velocities halfway"] --> B["Move the grains"]
    B --> C["Find contacts at new positions"]
    C --> D["Compute forces and torques"]
    D --> E["Finish updating velocities"]
```

The first half-update uses the forces and torques already on the grains. After they move, the chosen search backend finds the overlapping pairs at their new positions. A normal spring pushes those pairs apart, and damping controls how much they bounce. Once contacts and gravity have been added up, the second half-update finishes both linear and angular velocities.

History friction stores how far a pair has moved sideways at its contact. The GPU sorts pairs by their two particle IDs so it can look up that displacement on the next step. A spring resists the accumulated displacement up to the sliding limit, and the stored state expires when the contact ends. Rolling resistance keeps its own displacement and applies a torque that opposes relative rolling. Box walls can keep contact history, while mesh obstacles use velocity-based sliding friction. [LAMMPS granular models](https://docs.lammps.org/pair_granular.html)

### Position Based Fluids

```mermaid
flowchart LR
    A["Predict positions"] --> B["Check neighbor cache"]
    B --> C["Estimate density"]
    C --> D["Correct positions"]
    D -->|More iterations| B
    D -->|Done| E["Reconstruct velocities"]
    E --> F["Apply smoothing and wall drag"]
```

PBF predicts where particles will move under their current velocity and gravity. Each iteration estimates density using nearby fluid particles and fixed wall samples. Our density correction acts only in compressed regions, pushing crowded particles apart. The GPU computes corrections from a shared set of positions, then applies them together so each particle sees the same state during that pass. Wall samples contribute to density near the boundary, and a position constraint keeps particles inside the container. [Position Based Fluids](https://mmacklin.com/pbf_sig_preprint.pdf) · [Sampled particle boundaries](https://cgl.ethz.ch/publications/papers/paperSol12.php)

After the iterations, the solver reconstructs velocities from the corrected motion. It accounts for short-range overlap cleanup separately to keep that correction from launching particles apart. Fluid smoothing blends nearby velocities, and wall smoothing damps motion along the container.

As an optimization, we implemented **neighbor skin** for PBF. Searching again on every density iteration would mean updating the index, running the queries, and organizing the results each time. Instead, we search a little farther than the physical support radius and cache those extra candidates. A skin of 0.2 extends the search radius by 20%. Each pass checks the current distance and uses only the neighbors within the physical radius. We track displacement from the positions at the last refresh and rebuild the list when any particle moves more than half the extra margin. Two particles can each move toward the other, so the half-margin rule keeps the cached list complete. Both backends use the same rule. A larger skin tends to save refreshes and adds more candidates for each pass to check.

### Fluid and gravel together

```mermaid
flowchart LR
    A["Save grain positions"] --> B["Advance gravel in smaller substeps"]
    B --> C["Predict fluid motion and check for impacts"]
    C --> D["Correct density and separate overlaps"]
    D --> E["Update velocities and exchange impulses"]
```

The two solvers share a timestep interval. The granular solver divides it into smaller substeps while the fluid solver takes one step. We save the grain positions before they move, then compare their motion with the predicted fluid paths. This swept check can catch hits between the start and end of the interval. After each density pass, we also push fluid particle centers out of overlapping grains. We cap the extra clearance at 20% of the grain radius to limit competing corrections around closely packed grains.

At the end of the fluid step, closing contacts exchange equal-and-opposite impulses along the contact normal. The changed gravel velocities feed into the next granular substeps. Locked gravel acts as a fixed boundary. The selected backend handles searches within each material, and a separate CUDA pass scans fluid–grain pairs for coupling.

### Mesh obstacles

Meshes are loaded from OBJ files with tinyobjloader or generated as built-in shapes, then scaled, rotated, and placed in the scene. For collisions, we build a uniform grid over the triangles on the CPU whenever a mesh changes, padding each triangle by the largest grain radius so a grain only needs to check the triangles in its own cell. On the GPU, one thread per grain finds the closest point on each nearby triangle, merges contacts with nearly identical normals so a grain on a shared edge isn't pushed twice, and applies the same contact model used for the container walls. For drawing, the meshes are triangle geometry in the render scene, so they hide the particles and container guides behind them correctly. When a granular scene is generated, positions that would overlap a mesh are skipped, so grains never start inside an obstacle.

### Rendering the liquid surface

Drawing thousands of separate spheres looks like beads, not water. When **Liquid surface** is on, we rebuild a triangle mesh from the fluid particles and render that instead.

| Particles | Liquid surface, Stable Preview | Liquid surface, Path traced |
| :---: | :---: | :---: |
| ![The splash drawn as individual particles](docs/assets/liquid-mesh-sidebyside0.png) | ![The same splash as a reconstructed opaque surface](docs/assets/liquid-mesh-sidebyside1.png) | ![The same splash as transparent path-traced water](docs/assets/liquid-mesh-sidebyside2.png) |

*These show the same moment of a dam-break splash simulation, but with different views. The reconstructed surface turns the particles into a continuous liquid with round droplets, and the Water Material makes it transparent in the Path traced view.*

```mermaid
flowchart LR
    A["Fluid particles"] --> B["Splat weights onto a grid"]
    B --> C["Signed distance field"]
    C --> D["Blur"]
    D --> E["Extract triangles"]
    E --> F["OptiX renders the mesh"]
    F --> G["Optional denoise"]
```

**Distance field.** We follow the surface reconstruction in [Zhu and Bridson's sand-as-fluid paper](https://www.cs.ubc.ca/~rbridson/docs/zhu-siggraph05-sandfluid.pdf). Each particle adds a smooth weight to the grid nodes within its support radius (**Smoothness** × spacing). At each node we divide the weighted sum of particle positions by the total weight to get a local average center. The field value is the node's distance to that center minus a radius (**Thickness** × spacing), so negative values are inside the liquid. Nodes with no nearby particles get a fixed outside value. Averaging positions this way avoids the bumpy look of simply summing spheres. A light blur pass smooths what is left.

**Triangle extraction.** Each grid cell that the zero level crosses produces triangles. Each cell is split into six tetrahedra ([marching tetrahedra](https://paulbourke.net/geometry/polygonise/), a variant of marching cubes that needs no lookup table), and vertices are placed where the field crosses zero along cell edges. Normals come from the field's gradient, so shading stays smooth. One GPU thread handles each cell, and the triangle buffers grow if a frame produces more than expected.

**Rendering.** The mesh is added to the OptiX scene as triangle geometry. In **Path traced**, it uses the same material model as the grains with the separate **Water Material** settings, so transmission, IOR, roughness, and absorption control how light refracts through and is tinted by the liquid. **Stable Preview** shows the surface as an opaque shape in the water's base color. The mesh is rebuilt only when the particles have moved or a surface setting has changed.

### OptiX denoiser

<div align="center">
  <table>
    <tr>
      <td align="center" width="33%">
        <img src="img/no_denoise.png" width="100%" alt="Path-traced render without denoising, 4 samples per pixel">
        <br>
        <sub><b>No denoise</b> – 4 samples</sub>
      </td>
      <td align="center" width="33%">
        <img src="img/denoised.png" width="100%" alt="Path-traced render with the OptiX denoiser, 4 samples per pixel">
        <br>
        <sub><b>Denoised</b> – 4 samples</sub>
      </td>
      <td align="center" width="33%">
        <img src="img/inc_samples.png" width="100%" alt="Path-traced render without denoising, 46 samples per pixel">
        <br>
        <sub><b>More samples</b> – 46 samples</sub>
      </td>
    </tr>
  </table>
</div>

Path tracing at low sample counts is fast but noisy. With **OptiX Denoiser** on, the Path traced view writes its raw colors and surface normals to separate buffers and runs NVIDIA's AI denoiser on them. The result is converted to 8-bit pixels for display. This lets you keep **Samples** low for interactive use without a grainy image, which is necessary for rendering in real-time. The denoiser is created on first use and set up again whenever the viewport size changes.

## Performance and validation

We benchmarked the Release build with direct OptiX BVH updates on an RTX 5080 Laptop GPU, driver 616.92, CUDA 13.3, and Visual Studio 2022. We ran both backends on the same scenes and report medians from three trials, with observed ranges where shown. Headless timing covers the simulation loop after setup and warmup, with rendering off. Synchronized phase measurements are separate from the end-to-end runs.

For live measurements, we set the window size and averaged 70 frames after a 10-frame warmup. We synchronized at the end of physics to separate it from rendering. The frame timer ran from the start of physics through presentation, after applying the panel controls.

**FPS** counts displayed frames per second. **Real-time factor** measures simulated seconds per wall-clock second, so **1×** means the simulation keeps pace with real time. For example, six 6 ms fluid steps advance 36 ms per frame, and about 28 FPS is enough for 1×. We use end-to-end timings to judge speed and synchronized phase timings to identify bottlenecks.

### OptiX vs CUDA grid

**Start with the grid for small, uniform-grain columns. Try OptiX for large beds or widely varying grain sizes.** The two backends were close in our 65K-grain column and early fluid runs. The grid has a cheap index update, while OptiX can reject spatially distant particles without checking every entry in a crowded cell. Total runtime includes both the search and the physics that follows it.

![Grid-to-OptiX wall-time ratios for granular presets, early and late PBF, equal-radius beds, and sand with one stone. The dashed 1× line marks equal time.](docs/assets/search-crossover.png)

#### Small and medium scenes

| Workload | OptiX | CUDA grid | Faster backend |
| --- | ---: | ---: | --- |
| Uniform column, 4,096 grains | 284.2 ms | 167.0 ms | Grid, 1.70× |
| Uniform column, 16,384 grains | 343.7 ms | 235.1 ms | Grid, 1.46× |
| Uniform column, 65,536 grains | 471.0 ms | 463.7 ms | Grid, 1.02× |
| Mixed-radius preset, 16,384 grains | 275.2 ms | 225.0 ms | Grid, 1.22× |
| Mixed-radius preset, 65,536 grains | 467.1 ms | 469.8 ms | OptiX, 1.01× |
| Early PBF dam break, 4,096 particles | 188.8 ms | 181.8 ms | Grid, 1.04× |
| Early PBF dam break, 16,384 particles | 312.8 ms | 302.0 ms | Grid, 1.04× |
| Early PBF dam break, 32,768 particles | 478.9 ms | 479.2 ms | Near tie |
| Late PBF dam break, 16,384 particles | 239.5 ms | 167.9 ms | Grid, 1.43× |

The grid's clearest lead among these granular presets was on the smaller uniform columns. At **65,536 grains**, both presets finished within **2%**. In the synchronized profile of that column, OptiX took **75 ms** to update the index and **85 ms** to query it. The grid took **32 ms** and **162 ms**, respectively. Faster queries helped OptiX make up for the cost of updating its index.

Early PBF timings were within **4%**. At **32,768 particles**, both backends ran the 0.48-second simulation window in about **479 ms**, just at real time headless. The grid gained a clearer lead in the late fluid window. Both backends refreshed the neighbor lists equally often in each matched run.

#### Large scenes and wide grain sizes

We widened a bed of equal-radius grains while keeping grain size, spacing, and bed height fixed. The grid led at **65,536 grains**, the two were close at **262,144**, and OptiX led at roughly **one million** and beyond in this sweep. At five million grains, OptiX took **16% less time** end to end, advancing **3 ms** of simulation in **1.83 s**. In a separate profile of that bed, OptiX saved about **206 ms** on queries and spent about **40 ms** more on index updates. Contact response took the largest share of time for both backends.

Particle count and size spread are separate reasons for the result to flip. In a **24,576-grain** test, we placed one stone among small grains, kept the grain count fixed, and varied the stone's radius. The grid won with equal radii. At **12:1 and 24:1**, the one large grain made the single-level grid cells much wider. Small grains then had many more candidates to sift through. OptiX sizes each proxy independently, so this scene let its faster search more than pay for refitting. A grid with separate cell sizes for coarse and fine grains would be another baseline for that case.

| Workload | OptiX | CUDA grid | Faster backend |
| --- | ---: | ---: | --- |
| Equal-radius bed, 65,536 grains | 35.9 ms | 31.9 ms | Grid, 1.13× |
| Equal-radius bed, 262,144 grains | 82.1 ms | 84.3 ms | OptiX, 1.03× |
| Equal-radius bed, 1,048,576 grains | 292.8 ms | 325.6 ms | OptiX, 1.11× |
| Equal-radius bed, 2,005,056 grains | 752.4 ms | 811.2 ms | OptiX, 1.08× |
| Equal-radius bed, 5,017,600 grains | 1,826.7 ms | 2,185.9 ms | OptiX, 1.20× |
| Sand and stone, 1:1 radius ratio | 59.1 ms | 39.6 ms | Grid, 1.50× |
| Sand and stone, 12:1 radius ratio | 49.7 ms | 726.6 ms | OptiX, 14.6× |
| Sand and stone, 24:1 radius ratio | 62.0 ms | 1,039.0 ms | OptiX, 16.8× |

The numbers are solver wall times on shared inputs, with rendering off. All granular cases used History friction with rolling resistance and a **0.1 ms** step. The column and mixed-radius presets measured **800 steps after 300 warmup steps**, the equal-radius beds **30 after 12**, and sand and stone **120 after 30**. The dam-break benchmarks used **120 steps at 4 ms**, four density iterations, and a **0.2 skin**, after 12 early or 900 late warmup steps. Both backends refreshed fluid neighbor lists equally often in the matched cases. The profiles include a separate synchronized measurement of the phases. Scale, grain sizes, and packing all affected the outcome, so treat the crossover in the chart as a result for these scenes.

### How our grid compares with Taichi

The Taichi hash map from the Mochi paper uses cells **four times the largest grain radius**. It scans eight cells per grain, counts and stores candidates in separate passes, then tests for contact when applying forces. Our grid uses the Mochi-inspired `2r` reach per grain, which lets us use smaller cells for typical grains, and checks distance before writing a contact. Both hash maps count and pack particle IDs into buckets. The paper's dense-grid baseline uses a bounded cell array. [Taichi hash-map source](https://github.com/MDurgaKeerthi/Mochi-DCD-on-RT/blob/59e7d3c320e1c8a145e8f25f43e2d9e722616b1d/taichi/taichi_hashmap.py) · [Taichi dense-grid example](https://docs.taichi-lang.org/blog/acclerate-collision-detection-with-taichi)

We ran the published hash-map search in Taichi 1.7.4 on the CUDA backend and added a final exact check so both searches returned the same contact list. Each run rebuilt the index and searched the same fixed 24,576-grain snapshot 20 times after 12 warmup searches. This times search and exact pair output at a fixed scene state. Integration and force response have their own timings in the full solver benchmarks above.

| Largest-to-smallest radius | OOPS CUDA grid | Taichi hash map | Taichi candidates written | Exact contacts in both |
| --- | ---: | ---: | ---: | ---: |
| 1:1 | 0.11 ms | 10.96 ms | 524,647 | 58,445 |
| 12:1 | 7.36 ms | 32.77 ms | 193,689,954 | 55,295 |
| 24:1 | 8.33 ms | 42.80 ms | 301,977,600 | 70,476 |

These are medians of three runs, in synchronized wall time per search. The Taichi times include host-side dispatch. In a separate profile, Taichi's GPU kernel time alone was **2.38, 21.86, and 30.75 ms**, respectively. Our grid was faster on these snapshots and wrote far fewer pairs. The radius rule, cell size, prefix sum, and early distance check all differ, so the measured gap is for the full search implementations. Our single-level grid still slowed sharply as the stone got larger, which is where the OptiX backend paid off in the full solver.

### Granular BVH and fluid neighbor skin

![Measured OptiX BVH policies beside the CUDA grid, with PBF skin sweeps for both backends](docs/assets/spatial-search.png)

In a separate before-and-after test on the **65,536-grain column**, calling OptiX directly reduced the synchronized BVH phase from **434 ms to 75 ms** and lowered headless solver time by **43%**. Most of that gain came from removing buffer allocation and device-wide waits from the BVH update path.

With direct OptiX on a **16,384-grain column**, refitting the particle tree took **338 ms** for the full run, rebuilding every 20 or 80 steps took **345–346 ms**, and adaptive scheduling took **341 ms**. The OptiX policies finished within **3%** of each other in this scene. Grid took **238 ms** on the same input. On the 4,096-grain preset in this sweep, adaptive OptiX took **258 ms** and grid took **154 ms**. All runs used history friction, rolling resistance, and 800 steps at 0.1 ms after 300 warmup steps.

The **PBF** sweep measured the first 120 steps of a dam break, using a 4 ms step and four density iterations. At **16,384 particles**, going from zero skin to **0.4** cut runtime from **746 to 265 ms** for OptiX and **619 to 257 ms** for grid. Both went from **600** list refreshes to **126**. At **0.6**, both dropped to **95** refreshes and ran a little slower because each pass had more candidates to check. At **4,096 particles**, **0.6** was fastest among the settings we tried for both backends.

### Where the time goes

![Paired phase timings for OptiX and CUDA grid in representative granular, fluid, and mixed runs](docs/assets/solver-phases.png)

- **Granular.** In the 16,384-grain profile, index updates and contact search took about **148 ms with OptiX** and **94 ms with grid**. Applying contact forces and updating the history took about **155 ms** with either backend.
- **Fluid.** In the early 4,096-particle dam break at skin 0.2, the profile took **220 ms with OptiX** and **191 ms with grid**. Neighbor work includes cache checks, search, sorting the candidate pairs, and organizing them by particle. It took most of the time early on. After 3.6 simulated seconds of warmup, the profiles took **100 ms** and **98 ms**, and the density solve took about as long as the neighbor work.
- **Mixed.** With 4,096 fluid particles and 256 moving grains of radius 1 cm, each **2 ms** fluid step ran **20** gravel substeps at **0.1 ms**. Over 160 profiled fluid steps, OptiX took **1.12 s** and grid took **0.89 s**. Locking the grains brought those times to **0.29 s** and **0.28 s**. Coupling still took about **91 ms** in both configurations. Much of the difference between search backends came from repeatedly finding grain contacts in the moving case.

![Headless real-time factors for both search backends across three granular, fluid, and mixed workloads](docs/assets/scaling.png)

At 16,384 particles, the granular column reached **0.24× real time with OptiX** and **0.34× with grid** headless. The fluid-only dam break at skin 0.2 reached **1.54×** and **1.62×**. With 4,096 fluid particles, 256 moving grains, and the small timesteps above, headless performance was **0.27×** and **0.43×**. The viewer results include the cost of drawing and presenting each frame.

### Render resolution and real-time settings

![Viewer frame phases for OptiX and grid physics search at three viewport resolutions](docs/assets/render-resolution.png)

We tested **640×360**, **960×540**, and **1280×720** render viewports with the panel collapsed. Each sweep kept the camera, scene, solver settings, and **one sample per pixel** fixed. Both backends use OptiX for drawing. In the grid-backed granular viewer, the render phase also refits the particle BVH for the displayed frame.

For **4,096 fluid particles**, quadrupling the pixels raised Stable Preview's render time from about **1.0 ms to 1.5–1.6 ms** with either backend. Path-traced render time rose from about **3.4 ms to 6.1–6.2 ms**. At **1280×720**, Stable Preview reached **107 FPS with OptiX search** and **116 FPS with grid search**. Path tracing reached **70 and 72 FPS**, with drawing taking a larger share of the frame.

In the **4,096-grain column**, the grid-backed viewer stayed near **110 FPS** across the resolution sweep and OptiX stayed near **75 FPS**. The tuned mixed scene reached **47 FPS with OptiX** and **67 FPS with grid** at the largest viewport. Physics took most of the frame in both preview scenes, so changing resolution had a smaller effect there than in path-traced fluid.

#### Tested viewer settings

These runs used **Stable Preview**, **one sample**, and the normal 800×600 window with the panel open, leaving a **480×600** render viewport. The mixed runs used 16 moving grains with automatic radius.

| Scene | Timesteps and solver settings | Steps/frame | OptiX FPS / real time | Grid FPS / real time |
| --- | --- | ---: | ---: | ---: |
| 1,024 grains, column, History + rolling | 0.4 ms grain step | 64 | 49 / **1.26×** | 91 / **2.32×** |
| 4,096 fluid particles | 4 ms fluid step, 4 iterations, skin 0.2 | 4 | 114 / **1.83×** | 122 / **1.95×** |
| 4,096 fluid particles + 16 grains | 2 ms fluid step, 0.1 ms gravel cap, 4 iterations, skin 0.2 | 4 | 35 / **0.28×** | 59 / **0.47×** |
| 2,048 fluid particles + 16 grains | 6 ms fluid step, 0.75 ms gravel cap, 4 iterations, skin 0.2 | 6 | 48 / **1.73×** | 70 / **2.51×** |
| 4,096 fluid particles + 16 grains | 6 ms fluid step, 1 ms gravel cap, 3 iterations, skin 0.35 | 6 | 48 / **1.75×** | 73 / **2.61×** |

The default mixed case advances just **8 ms per frame** and takes **80 gravel substeps** to get there. Even at 59 FPS with grid, it advances less than half a simulated second per wall-clock second. The last row advances **36 ms per frame** with **36 gravel substeps**, so both backends keep pace in that preview. Bigger fluid steps and fewer density iterations can increase compression. Check the timestep again when grain size, stiffness, or resolution changes.

### Liquid surface and mesh obstacles

We measured these separately on an **RTX 2060 (6 GB)** with driver 616.92, CUDA 13.4, and a Release build. Each value averages 20 rendered frames or 300 solver steps from a single run.

#### Surface reconstruction

Surface build time per frame in a PBF dam break after 150 steps. The build covers splatting, the distance field, triangle extraction, copying the mesh into OptiX, and building its BVH.

| Fluid particles | Resolution 64 | Resolution 128 (default) | Resolution 256 |
| --- | ---: | ---: | ---: |
| 4,096 | 1.9 ms (71K triangles) | 9.0 ms (296K) | 24.1 ms (531K) |
| 16,384 | 2.5 ms (95K) | 12.2 ms (401K) | 29.4 ms (724K) |
| 65,536 | 2.5 ms (83K) | 13.0 ms (505K) | 66.5 ms (993K) |

Resolution matters much more than particle count. The grid spans the fluid's bounding box, so the cost follows how many grid cells the surface crosses. At 64 the build stays near **2–2.5 ms** at every size we tried, and at the default 128 it takes about **9–13 ms**. The surface is only rebuilt when the particles move or a surface setting changes, so a paused scene does not pay this cost.

#### Render cost with the surface

16,384 fluid particles, resolution 128, 1280×720, one sample per pixel.

| View | Total render | Surface build | Drawing |
| --- | ---: | ---: | ---: |
| Stable Preview, particles | 7.3 ms | — | 7.3 ms |
| Stable Preview, liquid surface | 13.4 ms | 11.2 ms | 2.2 ms |
| Path traced, particles | 41.2 ms | — | 41.2 ms |
| Path traced, liquid surface | 10.2 ms | 7.2 ms | 3.0 ms |
| Path traced, liquid surface + denoiser | 29.3 ms | 7.4 ms | 22.0 ms |

In **Stable Preview**, the surface adds about **6 ms** per frame, almost all of it rebuilding the mesh. Drawing the triangles is cheaper than drawing 16,384 spheres. In **Path traced**, the surface is about **4× cheaper** than drawing particles. RT cores intersect triangles in hardware, while each particle sphere runs a software intersection program at every bounce. The **OptiX Denoiser** added about **19 ms** per frame at 1280×720 on this GPU.

#### Mesh obstacles

Collision stays cheap during the simulation: in a 16,384-grain history-friction column, the built-in presets added about **15–25%** to a solver step and a 180,000-triangle mesh added about **56%**, because each grain only checks the triangles in its own grid cell. The slow part is **Apply scene** with a detailed mesh. The spawn check tests every new grain against every triangle on the CPU, so generating ~14,000 grains took about **6 s** next to a 20,000-triangle mesh and about **54 s** next to 180,000 triangles.

### Comparison with original Mochi (OptiX)

![Original Mochi and OOPS evaluated at the same simulated time and replayed with the original renderer](docs/assets/mochi-comparison.png)

We ran both baselines on the same seeded 4,096-sphere scene for **4,000 measured steps** at 0.1 ms after **200 warmup steps**. We used the original normal-contact settings, matching Morton order, strict collision predicates, and BVH refitting. The Windows upstream port used the authors' collision and integration kernels. Rendering was disabled for the timing runs, and the figure shows a separate replay at **0.42 simulated seconds** using the same original renderer on both states. [Original source](https://github.com/MDurgaKeerthi/Mochi-DCD-on-RT/tree/59e7d3c320e1c8a145e8f25f43e2d9e722616b1d)

With **fused response**, OptiX finds an overlapping particle pair, computes the contact force, and adds it to both particles in the same GPU pass. This is how original Mochi handles contacts. With **contact-list response**, OptiX writes the overlapping pairs to a list, and a separate CUDA pass reads that list and applies the same forces. The pair list also gives extensions like history friction a way to track each contact across timesteps.

| Baseline | Median wall time | Range across three runs |
| --- | ---: | ---: |
| Original Mochi | 1.059 s | 0.958–1.066 s |
| OOPS with fused response | 0.809 s | 0.802–0.843 s |
| OOPS with contact-list response | 1.016 s | 0.941–1.025 s |

The OOPS fused baseline took about **24% less time** than the original Windows port on this case. The figure compares the overall scene after 4,200 steps. Individual grain paths can diverge when floating-point forces accumulate in a different order, so the final results may not look exactly the same.


## References

- Mandarapu et al., *Rethinking Collision Detection on GPU Ray Tracing Architecture*, 2026. [Paper](https://arxiv.org/abs/2604.23520) · [Original implementation](https://github.com/MDurgaKeerthi/Mochi-DCD-on-RT/tree/59e7d3c320e1c8a145e8f25f43e2d9e722616b1d)
- Hu and Bao, *GPU-Accelerated Collision Detection and Taichi DEM Optimization Challenge*, 2022. [Taichi's grid example](https://docs.taichi-lang.org/blog/acclerate-collision-detection-with-taichi)
- Macklin and Müller, *Position Based Fluids*, SIGGRAPH 2013. [Paper](https://mmacklin.com/pbf_sig_preprint.pdf)
- Akinci et al., *Versatile Rigid-Fluid Coupling for Incompressible SPH*, SIGGRAPH 2012. [Paper and project](https://cgl.ethz.ch/publications/papers/paperSol12.php)
- LAMMPS. [Granular contact models](https://docs.lammps.org/pair_granular.html) · [Tangential models](https://docs.lammps.org/granular_tangential_models.html) · [Rolling models](https://docs.lammps.org/granular_rolling_models.html)
- NVIDIA. [OptiX programming guide](https://raytracing-docs.nvidia.com/optix8/guide/optix_guide.241022.LTR.pdf) · [OWL OptiX wrapper](https://github.com/NVIDIA/OWL)
- Zhu and Bridson, *Animating Sand as a Fluid*, SIGGRAPH 2005. [Paper](https://www.cs.ubc.ca/~rbridson/docs/zhu-siggraph05-sandfluid.pdf)
- Lorensen and Cline, *Marching Cubes: A High Resolution 3D Surface Construction Algorithm*, SIGGRAPH 1987.
- Doi and Koide, *An Efficient Method of Triangulating Equi-Valued Surfaces by Using Tetrahedral Cells*, IEICE Transactions, 1991.
- Bourke, *Polygonising a Scalar Field*. [Marching cubes and marching tetrahedra](https://paulbourke.net/geometry/polygonise/)
- NVIDIA. [OptiX programming guide: AI-accelerated denoiser](https://raytracing-docs.nvidia.com/optix8/guide/optix_guide.241022.LTR.pdf)
- tinyobjloader. [Wavefront OBJ loader](https://github.com/tinyobjloader/tinyobjloader)
